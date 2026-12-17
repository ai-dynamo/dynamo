// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The actor's loop: one turn per command, capacity wake or timer.

use super::*;

impl<
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
> SchedulerQueueActor<P, C, Sel>
{
    /// Runs one turn per command, capacity wake, or due time until every sender is gone.
    pub(super) async fn run(mut self) {
        let mut commands_since_cleanup = 0usize;
        let capacity_updates = Arc::clone(&self.capacity_updates);
        let mut affinity_recheck = tokio::time::interval(AFFINITY_RECHECK_INTERVAL);
        affinity_recheck.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            self.turn_prepared.begin_turn();
            // The refresh completion triggers a drain. An overdue timer during the
            // refresh would wake the actor repeatedly without promoting anything.
            let promotion = self
                .pending
                .next_promotion()
                .filter(|_| !self.refresh_is_running());
            let expiry = self.pending.next_expiry();
            let due_at = expiry
                .into_iter()
                .chain(self.gate_recheck_at)
                .chain(promotion)
                .min();
            let has_affinity_backlog = self.pending.has_affinity_backlog();
            let command = tokio::select! {
                command = self.commands.next() => command,
                _ = affinity_recheck.tick(), if has_affinity_backlog => {
                    self.pending.recheck_affinity_lanes();
                    self.handle_update(None);
                    continue;
                }
                _ = capacity_updates.notified() => {
                    // A waiting command drains the dropped leases itself.
                    let drain_cleanup = self.commands.is_empty();
                    if drain_cleanup {
                        commands_since_cleanup = 0;
                    }
                    let cleanup_ready = drain_cleanup && self.drain_cleanup();
                    self.handle_update(cleanup_ready.then_some(RecheckScope::All));
                    continue;
                }
                _ = async {
                    if let Some(due_at) = due_at {
                        tokio::time::sleep_until(due_at).await;
                    }
                }, if due_at.is_some() => {
                    // A class deadline expires its roots, which unblocks their lanes on its own;
                    // only the gate's hold timer re-asks the lanes it holds.
                    let now = Instant::now();
                    let gate_due = self.gate_recheck_at.is_some_and(|at| at <= now);
                    if !gate_due && expiry.is_none_or(|at| at > now)
                        && !self.pending.poll_promotion(now)
                    {
                        continue;
                    }
                    if gate_due {
                        self.gate_recheck_at = None;
                    }
                    self.handle_update(gate_due.then_some(RecheckScope::All));
                    continue;
                }
            };
            let Some(command) = command else { break };
            commands_since_cleanup += 1;
            let drain_cleanup = self.commands.is_empty() || commands_since_cleanup == 256;
            if drain_cleanup {
                commands_since_cleanup = 0;
            }
            self.handle_command(command, drain_cleanup);
        }
        self.drain_cleanup();

        for entry in self.pending.drain() {
            let mut request = entry.into_payload().request;
            request.respond(Err(KvSchedulerError::SubscriberShutdown));
        }
    }

    /// Applies one command, drains the work it made ready, and then answers it.
    pub(super) fn handle_command(&mut self, command: AdmissionCommand, drain_cleanup: bool) {
        match command {
            AdmissionCommand::Enqueue {
                request,
                ingress_priority,
                eligibility_refresh,
                attempt_tx,
                block_hashes,
                prepared,
                queue_metadata,
                lease,
                ack_tx,
            } => {
                let lifecycle_transfer = lease
                    .as_ref()
                    .and_then(|lease| lease.transfer.as_ref().map(Arc::clone));
                // Released entries leave before the arrival's class limits count them.
                let cleanup_ready = drain_cleanup && self.drain_cleanup();
                let enqueue_ready = self.handle_enqueue(
                    request,
                    ingress_priority,
                    attempt_tx,
                    lifecycle_transfer,
                    block_hashes,
                    prepared,
                    queue_metadata,
                    eligibility_refresh,
                );
                if cleanup_ready {
                    self.handle_update(Some(RecheckScope::All));
                } else if enqueue_ready {
                    // An arrival that entered the queue or was booked. Blocked lanes are
                    // rechecked only when a capacity change was recorded, so an older held
                    // session competes with later shared arrivals once anything changed.
                    self.handle_update(None);
                }
                let _ = ack_tx.send(lease);
            }
            AdmissionCommand::SelectWithoutAdmission {
                request,
                eligibility_refresh,
                resp_tx,
            } => {
                let result = self.select_without_admission_inner_with_refresh(
                    request,
                    Instant::now(),
                    eligibility_refresh.as_ref(),
                );
                if drain_cleanup && self.drain_cleanup() {
                    self.handle_update(Some(RecheckScope::All));
                }
                let _ = resp_tx.send(result);
            }
            AdmissionCommand::PolicyConfig { update, response } => {
                // A cancelled or timed-out caller must not leave a queued mutation behind.
                if !response.is_closed() {
                    let result = match update {
                        Some(update) => {
                            let result = self.selector.update_runtime_config(update);
                            if result.is_ok() {
                                // A replacement may need fewer inputs; prepare what it reads.
                                self.candidate_preparer
                                    .store(self.selector.candidate_preparer().map(Arc::new));
                            }
                            result
                        }
                        None => self.selector.runtime_config(),
                    };
                    let _ = response.send(result);
                }
                if drain_cleanup && self.drain_cleanup() {
                    self.handle_update(Some(RecheckScope::All));
                }
            }
            AdmissionCommand::Update { ack_tx } => {
                if drain_cleanup {
                    self.drain_cleanup();
                }
                self.handle_update(Some(RecheckScope::All));
                let _ = ack_tx.send(());
            }
            AdmissionCommand::Cleanup => {
                if self.drain_cleanup() {
                    self.handle_update(Some(RecheckScope::All));
                }
            }
        }
    }
}
