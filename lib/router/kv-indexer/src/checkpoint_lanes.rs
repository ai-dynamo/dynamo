// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event lanes of the recurrent checkpoint table.
//!
//! [`KvCacheGroupResidency`] changes with tagged KV events, clears and worker
//! removals. The task that delivers one only queues it: a lane, an OS thread
//! with a FIFO queue, applies it, as [`crate::ThreadPoolIndexer`] does for the
//! attention indexes.
//!
//! An owner's changes all take one lane, so they are applied in the order
//! they were queued. A worker's lane is picked by its id, so that one lane
//! holds every rank of the worker; a cache owner's by its digest.
//!
//! A routing decision's predicted checkpoint is not an event and takes no
//! lane. The thread that routes the request records it in a map of its own
//! ([`KvCacheGroupResidency::predict_checkpoint`]), and the worker's lane
//! drops it with the worker's checkpoints.
//!
//! Other threads change the attention indexes, so the task that delivers
//! two changes orders them. A lookup reads a rank the table does not list
//! as a dense worker and credits its whole attention prefix. The store that
//! lists a rank is therefore applied before the task delivers the rank's
//! attention blocks (`CheckpointLanes::admit`), and a removal unlists the
//! rank after its attention blocks are gone (`Indexer::remove_worker`). A
//! dump lists its checkpoint stores last, so a recovery that replays one
//! into a serving router delivers them first (`Indexer::replay_dump`). It
//! queues them all and waits once (`CheckpointLanes::admit_replayed`).
//!
//! The lanes start with the first tagged event or declared owner. A fleet
//! without hybrid workers starts none and queues nothing: its table stays
//! empty, so a clear or a removal has nothing to do there.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashSet;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::approximate_lru::await_lane_reply;
use crate::kv_cache_groups::{cleared_owners, presence_owner};
use crate::prelude::{
    KvCacheEventData, ResidencyOwner, ResidencyOwnerKeyExt, RouterEvent, WorkerId, WorkerWithDpRank,
};
use crate::{KvCacheGroupResidency, KvRouterError, panic_payload_message};

enum Task {
    /// A tagged `Stored` or `Removed`.
    Event(RouterEvent),
    /// The owners of one call that take this lane.
    Declare(Vec<ResidencyOwner>),
    Clear(ResidencyOwner),
    RemoveWorker(WorkerId),
    RemoveWorkerRanks(Vec<WorkerWithDpRank>),
    AllowWorkerRank(WorkerWithDpRank),
    RetiredRanks(oneshot::Sender<FxHashSet<WorkerWithDpRank>>),
    /// Answered once the lane has applied everything queued before it.
    Barrier(oneshot::Sender<()>),
    /// Stops the lane until the test releases it or ends its thread.
    #[cfg(test)]
    Hold(std::sync::mpsc::Receiver<()>),
}

struct Lane {
    tasks: flume::Sender<Task>,
    /// Cancelled when the lane's thread exits, also by a panic.
    exited: CancellationToken,
}

impl Lane {
    fn spawn(index: usize, table: Arc<KvCacheGroupResidency>) -> Self {
        let (tasks, queued) = flume::unbounded::<Task>();
        let exited = CancellationToken::new();
        let thread_exited = exited.clone();
        std::thread::Builder::new()
            .name(format!("kv-ckpt-{index}"))
            .spawn(move || {
                let _exited = thread_exited.drop_guard();
                let applied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    apply_queued(&table, &queued)
                }));
                if let Err(panic_payload) = applied {
                    tracing::error!(
                        lane = index,
                        panic_message = %panic_payload_message(&*panic_payload),
                        "Checkpoint lane panicked; its thread is now dead"
                    );
                }
            })
            .expect("failed to spawn a checkpoint lane thread");
        Self { tasks, exited }
    }

    fn send(&self, task: Task) -> Result<(), KvRouterError> {
        self.tasks
            .send(task)
            .map_err(|_| KvRouterError::IndexerOffline)
    }
}

/// The most queued tasks a lane holds ahead of their turn, to see which
/// owners their events register. It bounds what one registration reads.
const REGISTRATION_LOOKAHEAD: usize = 4096;

/// Runs until the lanes are dropped.
fn apply_queued(table: &KvCacheGroupResidency, queued: &flume::Receiver<Task>) {
    // Tasks taken off the queue ahead of their turn, in the order they were
    // queued.
    let mut ahead: VecDeque<Task> = VecDeque::new();
    // Keep only the identities of retired hybrid ranks. The layout and its
    // checkpoints are gone, and a new declaration or source can reuse the rank.
    let mut retired = FxHashSet::default();
    while let Some(task) = ahead.pop_front().or_else(|| queued.recv().ok()) {
        match task {
            Task::Event(event) => {
                // An event that registers its owner publishes a registry
                // snapshot, and a burst of first events would publish one
                // per owner. A replayed dump queues such a burst
                // (`CheckpointLanes::admit_replayed`), and so do tasks that
                // announce their owners at once. The owners that the queued
                // events register go into the same snapshot. That
                // registers them ahead of their events; a queued retirement
                // still unlists its owner before any later store is applied.
                table.apply_registering(&event, |owner| {
                    let can_register = |owner: ResidencyOwner| {
                        owner
                            .as_worker()
                            .is_none_or(|rank| !retired.contains(&rank))
                    };
                    if !can_register(owner) {
                        return None;
                    }
                    let room = REGISTRATION_LOOKAHEAD.saturating_sub(ahead.len());
                    ahead.extend(queued.try_iter().take(room));
                    Some(
                        ahead
                            .iter()
                            .filter_map(|task| match task {
                                Task::Event(event) => registered_owner(event),
                                _ => None,
                            })
                            .filter(|&owner| can_register(owner))
                            .collect(),
                    )
                });
            }
            Task::Declare(owners) => {
                for worker in owners.iter().filter_map(|owner| owner.as_worker()) {
                    retired.remove(&worker);
                }
                table.declare_layouts(&owners);
            }
            Task::Clear(owner) => table.clear_checkpoints(owner),
            Task::RemoveWorker(worker_id) => table.remove_worker_with(worker_id, |worker| {
                retired.insert(worker);
            }),
            Task::RemoveWorkerRanks(workers) => {
                retired.extend(
                    workers
                        .iter()
                        .copied()
                        .filter(|&rank| table.is_hybrid(rank)),
                );
                table.remove_worker_ranks(&workers);
            }
            Task::AllowWorkerRank(worker) => {
                retired.remove(&worker);
            }
            Task::RetiredRanks(reply) => {
                let _ = reply.send(retired.clone());
            }
            Task::Barrier(applied) => {
                // The waiter may have gone.
                let _ = applied.send(());
            }
            #[cfg(test)]
            Task::Hold(released) => {
                // Dropping the sender releases the lane. A message ends the
                // lane's thread with its tasks queued, as a panic does.
                if released.recv().is_ok() {
                    return;
                }
            }
        }
    }
}

/// Completes once the lanes have applied what was queued before it. Empty
/// when nothing was queued; dropping it waits for nothing.
#[derive(Default)]
pub(crate) struct LaneBarrier {
    replies: Vec<(oneshot::Receiver<()>, CancellationToken)>,
}

impl LaneBarrier {
    fn after(&mut self, lane: &Lane) -> Result<(), KvRouterError> {
        let (applied, reply) = oneshot::channel();
        lane.send(Task::Barrier(applied))?;
        self.replies.push((reply, lane.exited.clone()));
        Ok(())
    }

    pub(crate) async fn wait(self) -> Result<(), KvRouterError> {
        for (reply, exited) in self.replies {
            await_lane_reply(reply, &exited).await?;
        }
        Ok(())
    }
}

/// The owner that an event registers if the table does not list it: of the
/// events that change an owner's presence, only a `Stored` registers it.
/// The lookahead asks this of every task it holds, so the event's kind is
/// checked before its owner is resolved.
fn registered_owner(event: &RouterEvent) -> Option<ResidencyOwner> {
    if !matches!(event.event.data, KvCacheEventData::Stored(_)) {
        return None;
    }
    presence_owner(event)
}

/// The checkpoint table and the lanes that apply its changes.
pub(crate) struct CheckpointLanes {
    table: Arc<KvCacheGroupResidency>,
    lane_count: usize,
    lanes: OnceLock<Box<[Lane]>>,
}

impl CheckpointLanes {
    pub(crate) fn new(table: Arc<KvCacheGroupResidency>, lane_count: usize) -> Self {
        assert!(lane_count > 0, "checkpoint lanes must be non-zero");
        Self {
            table,
            lane_count,
            lanes: OnceLock::new(),
        }
    }

    /// The table, for lookups. Its changes go through the lanes.
    pub(crate) fn table(&self) -> &KvCacheGroupResidency {
        &self.table
    }

    /// `None` until a change was queued: the table is empty until then.
    fn started(&self) -> Option<&[Lane]> {
        self.lanes.get().map(|lanes| &**lanes)
    }

    fn start(&self) -> &[Lane] {
        self.lanes.get_or_init(|| {
            (0..self.lane_count)
                .map(|index| Lane::spawn(index, self.table.clone()))
                .collect()
        })
    }

    fn lane_index(&self, owner: ResidencyOwner) -> usize {
        let key = match owner {
            ResidencyOwner::Worker(worker) => worker.worker_id,
            ResidencyOwner::CacheOwner(_) => u64::from_be_bytes(
                owner.compact_key().digest()[..8]
                    .try_into()
                    .expect("residency owner digest is 16 bytes"),
            ),
        };
        (key % self.lane_count as u64) as usize
    }

    fn lane<'a>(&self, lanes: &'a [Lane], owner: ResidencyOwner) -> &'a Lane {
        &lanes[self.lane_index(owner)]
    }

    fn group_by_lane<T: Copy>(
        &self,
        items: &[T],
        owner: impl Fn(T) -> ResidencyOwner,
    ) -> Vec<Vec<T>> {
        let mut grouped = vec![Vec::new(); self.lane_count];
        for &item in items {
            grouped[self.lane_index(owner(item))].push(item);
        }
        grouped
    }

    /// Queue the event's part in checkpoint presence.
    ///
    /// A tagged event belongs to presence alone, so `None` comes back in its
    /// place: the event was queued on its owner's lane, or dropped because
    /// the table keeps nothing for its group kind or owner. An untagged event
    /// comes back for the attention indexes; an untagged clear also clears
    /// the checkpoints of the owners it names.
    ///
    /// The barrier completes once the lanes have applied a clear, or a
    /// `Stored` of an owner that lookups do not read as hybrid yet. That
    /// store lists the owner as hybrid. Until then a lookup reads the
    /// owner's attention blocks as a dense worker's, so the caller waits
    /// before it delivers them. The barrier is empty for any other event: an
    /// owner waits once, for the store that announces it, and not at all
    /// once a declaration has listed it.
    pub(crate) fn admit(
        &self,
        event: RouterEvent,
    ) -> (Option<RouterEvent>, Result<LaneBarrier, KvRouterError>) {
        let is_clear = matches!(&event.event.data, KvCacheEventData::Cleared);
        if event.kv_cache_group.is_none() {
            let cleared = if is_clear {
                self.clear_event(&event)
            } else {
                Ok(LaneBarrier::default())
            };
            return (Some(event), cleared);
        }
        let Some(owner) = presence_owner(&event) else {
            return (None, Ok(LaneBarrier::default()));
        };
        if is_clear {
            return (None, self.clear_event(&event));
        }
        // Only a store lists its owner, and almost every store is of an
        // owner that is listed already.
        let lists_owner = matches!(&event.event.data, KvCacheEventData::Stored(_))
            && !self.table.reads_as_hybrid(owner);
        let lane = self.lane(self.start(), owner);
        let mut barrier = LaneBarrier::default();
        let mut queued = lane.send(Task::Event(event));
        if lists_owner && queued.is_ok() {
            queued = barrier.after(lane);
        }
        (None, queued.map(|()| barrier))
    }

    pub(crate) async fn retired_worker_ranks(
        &self,
    ) -> Result<FxHashSet<WorkerWithDpRank>, KvRouterError> {
        let lanes = self.started().unwrap_or_default();
        let mut replies = Vec::with_capacity(lanes.len());
        for lane in lanes {
            let (reply, ranks) = oneshot::channel();
            lane.send(Task::RetiredRanks(reply))?;
            replies.push((ranks, &lane.exited));
        }
        let mut retired = FxHashSet::default();
        for (ranks, exited) in replies {
            retired.extend(await_lane_reply(ranks, exited).await?);
        }
        Ok(retired)
    }

    /// Queue the tagged events of a replayed dump. The barrier completes
    /// once the lanes have applied them all.
    ///
    /// Unlike [`Self::admit`], no store is waited for on its own: a lane
    /// finds the first stores of the dump's owners queued together and
    /// registers those owners with one registry snapshot (`apply_queued`).
    /// The caller waits for the barrier before it delivers the dump's
    /// attention blocks, and every owner the dump lists is hybrid by then.
    ///
    /// Each event is otherwise queued or dropped as [`Self::admit`] does it.
    /// The caller passes tagged events only.
    pub(crate) fn admit_replayed(
        &self,
        events: impl IntoIterator<Item = RouterEvent>,
    ) -> Result<LaneBarrier, KvRouterError> {
        let mut barrier = LaneBarrier::default();
        let mut took = vec![false; self.lane_count];
        for event in events {
            debug_assert!(event.kv_cache_group.is_some());
            let Some(owner) = presence_owner(&event) else {
                continue;
            };
            if matches!(&event.event.data, KvCacheEventData::Cleared) {
                barrier.replies.extend(self.clear_event(&event)?.replies);
                continue;
            }
            let index = self.lane_index(owner);
            self.start()[index].send(Task::Event(event))?;
            took[index] = true;
        }
        let lanes = self.started().unwrap_or_default();
        for (lane, _) in lanes.iter().zip(took).filter(|(_, took)| *took) {
            barrier.after(lane)?;
        }
        Ok(barrier)
    }

    fn clear_event(&self, event: &RouterEvent) -> Result<LaneBarrier, KvRouterError> {
        let mut barrier = LaneBarrier::default();
        let Some(lanes) = self.started() else {
            return Ok(barrier);
        };
        for owner in cleared_owners(event).into_iter().flatten() {
            let lane = self.lane(lanes, owner);
            lane.send(Task::Clear(owner))?;
            barrier.after(lane)?;
        }
        Ok(barrier)
    }

    /// See [`KvCacheGroupResidency::declare_layouts`]. A declaration is
    /// queued behind its owner's earlier changes, so that it does not
    /// overtake a removal of the same owner. Each lane takes its owners as
    /// one task, so it publishes one registry snapshot for the call.
    pub(crate) fn declare(&self, owners: &[ResidencyOwner]) {
        if owners.is_empty() {
            return;
        }
        let lanes = self.start();
        let per_lane = self.group_by_lane(owners, |owner| owner);
        for (index, (lane, owners)) in lanes.iter().zip(per_lane).enumerate() {
            if owners.is_empty() {
                continue;
            }
            let count = owners.len();
            if let Err(error) = lane.send(Task::Declare(owners)) {
                tracing::error!(
                    %error,
                    lane = index,
                    owners = count,
                    "Failed to queue a recurrent layout declaration"
                );
            }
        }
    }

    /// Queue a clear of a worker rank's checkpoints. The barrier completes
    /// once the rank's lane has applied it.
    pub(crate) fn clear_worker(
        &self,
        worker: WorkerWithDpRank,
    ) -> Result<LaneBarrier, KvRouterError> {
        let owner = ResidencyOwner::worker(worker);
        self.queue_with_barrier(owner, Task::Clear(owner))
    }

    /// Queue the retirement of every rank of a worker. The barrier completes
    /// once the worker's lane has applied it.
    pub(crate) fn remove_worker(&self, worker_id: WorkerId) -> Result<LaneBarrier, KvRouterError> {
        // Every rank of the worker has the lane its id picks.
        let any_rank = ResidencyOwner::worker(WorkerWithDpRank::new(worker_id, 0));
        self.queue_with_barrier(any_rank, Task::RemoveWorker(worker_id))
    }

    /// Queue the retirement of one rank of a worker. The barrier completes
    /// once the rank's lane has applied it.
    pub(crate) fn remove_worker_rank(
        &self,
        worker: WorkerWithDpRank,
    ) -> Result<LaneBarrier, KvRouterError> {
        self.queue_with_barrier(
            ResidencyOwner::worker(worker),
            Task::RemoveWorkerRanks(vec![worker]),
        )
    }

    /// Retire discovered ranks with one task and one barrier per lane.
    pub(crate) fn remove_worker_ranks(
        &self,
        workers: &[WorkerWithDpRank],
    ) -> Result<LaneBarrier, KvRouterError> {
        let mut barrier = LaneBarrier::default();
        if let Some(lanes) = self.started().filter(|_| !workers.is_empty()) {
            let per_lane = self.group_by_lane(workers, ResidencyOwner::worker);
            for (lane, ranks) in lanes
                .iter()
                .zip(per_lane)
                .filter(|(_, ranks)| !ranks.is_empty())
            {
                lane.send(Task::RemoveWorkerRanks(ranks))?;
                barrier.after(lane)?;
            }
        }
        Ok(barrier)
    }

    /// Reopen a rank before a replacement source starts publishing.
    pub(crate) fn allow_worker_rank(&self, worker: WorkerWithDpRank) -> Result<(), KvRouterError> {
        if let Some(lanes) = self.started() {
            self.lane(lanes, ResidencyOwner::worker(worker))
                .send(Task::AllowWorkerRank(worker))?;
        }
        Ok(())
    }

    fn queue_with_barrier(
        &self,
        owner: ResidencyOwner,
        task: Task,
    ) -> Result<LaneBarrier, KvRouterError> {
        let mut barrier = LaneBarrier::default();
        if let Some(lanes) = self.started() {
            let lane = self.lane(lanes, owner);
            lane.send(task)?;
            barrier.after(lane)?;
        }
        Ok(barrier)
    }

    /// A barrier that completes once the owners' lanes have applied what was
    /// queued before this call. A replay of events that are not in a dump's
    /// order ends with it: most of their checkpoint events are only queued,
    /// and a lane that ends with one of them queued fails the barrier.
    pub(crate) fn applied(&self, owners: &[ResidencyOwner]) -> Result<LaneBarrier, KvRouterError> {
        let mut barrier = LaneBarrier::default();
        let Some(lanes) = self.started() else {
            return Ok(barrier);
        };
        let mut waited = vec![false; lanes.len()];
        for &owner in owners {
            let index = self.lane_index(owner);
            if !std::mem::replace(&mut waited[index], true) {
                barrier.after(&lanes[index])?;
            }
        }
        Ok(barrier)
    }

    /// Stop the owner's lane behind what it has queued, until the sender
    /// that comes back is dropped. A message on the sender ends the lane's
    /// thread instead.
    #[cfg(test)]
    pub(crate) fn hold(&self, owner: ResidencyOwner) -> std::sync::mpsc::Sender<()> {
        let (release, released) = std::sync::mpsc::channel();
        self.lane(self.start(), owner)
            .send(Task::Hold(released))
            .unwrap();
        release
    }

    /// Wait until every lane has applied what was queued before this call.
    pub(crate) async fn flush(&self) -> Result<(), KvRouterError> {
        let mut barrier = LaneBarrier::default();
        for lane in self.started().unwrap_or_default() {
            barrier.after(lane)?;
        }
        barrier.wait().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheEvent, KvCacheGroupKind, KvCacheGroupTag,
        KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData, LocalBlockHash, StorageTier,
    };

    const DEVICE: StorageTier = StorageTier::Device;

    fn lanes(lane_count: usize) -> CheckpointLanes {
        CheckpointLanes::new(Arc::new(KvCacheGroupResidency::new()), lane_count)
    }

    fn event(worker: WorkerWithDpRank, data: KvCacheEventData) -> RouterEvent {
        RouterEvent::with_storage_tier(
            worker.worker_id,
            KvCacheEvent {
                event_id: 1,
                dp_rank: worker.dp_rank,
                data,
            },
            DEVICE,
        )
    }

    fn tagged(event: RouterEvent) -> RouterEvent {
        event.with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    }

    fn stored(hash: u64) -> KvCacheEventData {
        KvCacheEventData::Stored(KvCacheStoreData {
            parent_hash: None,
            start_position: None,
            blocks: vec![KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(hash),
                tokens_hash: LocalBlockHash(0),
                mm_extra_info: None,
            }],
        })
    }

    fn removed(hash: u64) -> KvCacheEventData {
        KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![ExternalSequenceBlockHash(hash)],
        })
    }

    fn has_checkpoint(lanes: &CheckpointLanes, worker: WorkerWithDpRank, hash: u64) -> bool {
        let mut held = false;
        lanes.table().device_records().visit(
            ExternalSequenceBlockHash(hash),
            u64::MAX,
            |workers| held = workers.contains(&worker),
        );
        held
    }

    /// Queue an event that checkpoint presence consumes.
    fn consume(lanes: &CheckpointLanes, event: RouterEvent) -> LaneBarrier {
        let (passed_on, queued) = lanes.admit(event);
        assert!(passed_on.is_none());
        queued.unwrap()
    }

    /// Queue an event that goes on to the attention indexes.
    fn pass_on(lanes: &CheckpointLanes, event: RouterEvent) -> LaneBarrier {
        let (passed_on, queued) = lanes.admit(event);
        assert!(passed_on.is_some());
        queued.unwrap()
    }

    /// A fleet without hybrid workers pays for no thread and queues nothing:
    /// its events pass through, and its clears and removals return at once.
    #[tokio::test]
    async fn a_fleet_without_checkpoints_starts_no_lane() {
        let lanes = lanes(2);
        let worker = WorkerWithDpRank::new(7, 0);

        assert!(
            pass_on(&lanes, event(worker, stored(11)))
                .replies
                .is_empty()
        );
        assert!(
            pass_on(&lanes, event(worker, KvCacheEventData::Cleared))
                .replies
                .is_empty()
        );
        assert!(lanes.clear_worker(worker).unwrap().replies.is_empty());
        assert!(lanes.remove_worker_rank(worker).unwrap().replies.is_empty());
        assert!(
            lanes
                .remove_worker(worker.worker_id)
                .unwrap()
                .replies
                .is_empty()
        );
        lanes.flush().await.unwrap();

        // A tagged event the table keeps nothing for is dropped, not queued.
        let mut unknown = tagged(event(worker, stored(11)));
        unknown.kv_cache_group.as_mut().unwrap().kind = KvCacheGroupKind::Unknown;
        assert!(consume(&lanes, unknown.clone()).replies.is_empty());
        assert!(lanes.admit_replayed([unknown]).unwrap().replies.is_empty());

        assert!(lanes.started().is_none());
        assert!(!lanes.table().is_active());
    }

    /// The delivering task only queues a change. The owner's lane applies its
    /// changes in the order they were queued, whatever queued them: a tagged
    /// event, an untagged clear, a declaration or a removal.
    #[tokio::test]
    async fn an_owner_s_changes_are_applied_in_the_order_they_were_queued() {
        let lanes = lanes(2);
        let worker = WorkerWithDpRank::new(7, 0);
        let sibling = WorkerWithDpRank::new(7, 1);
        let other = WorkerWithDpRank::new(8, 0);

        // A removal queued before a declaration does not undo it.
        lanes.declare(&[ResidencyOwner::worker(other)]);
        let removed_first = lanes.remove_worker(other.worker_id).unwrap();
        lanes.declare(&[ResidencyOwner::worker(other)]);
        removed_first.wait().await.unwrap();

        for hash in 0..1_000 {
            consume(&lanes, tagged(event(worker, stored(hash))));
        }
        consume(&lanes, tagged(event(worker, removed(1))));
        // An untagged clear names the worker rank, not its sibling.
        consume(&lanes, tagged(event(sibling, stored(5))));
        let cleared = pass_on(&lanes, event(worker, KvCacheEventData::Cleared));
        consume(&lanes, tagged(event(worker, stored(2_000))));

        lanes.flush().await.unwrap();
        cleared.wait().await.unwrap();
        assert!((0..1_000).all(|hash| !has_checkpoint(&lanes, worker, hash)));
        assert!(has_checkpoint(&lanes, worker, 2_000));
        assert!(has_checkpoint(&lanes, sibling, 5));
        assert!(lanes.table().is_hybrid(other));
    }

    /// One call declares a fleet: each lane takes its owners as one task,
    /// and a call that names no owner starts no lane.
    #[tokio::test]
    async fn a_declaration_of_many_owners_is_one_task_per_lane() {
        let lanes = lanes(2);
        lanes.declare(&[]);
        assert!(lanes.started().is_none());

        // Workers 0 and 2 take the first lane, 1 and 3 the second; every
        // rank of a worker takes its worker's lane.
        let ranks: Vec<WorkerWithDpRank> = (0..4)
            .flat_map(|id| (0..2).map(move |rank| WorkerWithDpRank::new(id, rank)))
            .collect();
        let owners: Vec<ResidencyOwner> =
            ranks.iter().copied().map(ResidencyOwner::worker).collect();
        lanes.declare(&owners);
        lanes.flush().await.unwrap();
        assert!(ranks.iter().all(|&worker| lanes.table().is_hybrid(worker)));
        // Two snapshots were published, one per lane: the one before the
        // current one lists the four ranks of the lane that went first.
        assert_eq!(lanes.table().replaced_snapshot_workers(), Some(4));
    }

    /// A burst of first events registers its owners with one registry
    /// snapshot. The tasks are still applied in the order they were queued:
    /// a removal unlists its worker, and late stores cannot register it
    /// again. A queued `Removed` event registers no owner.
    #[test]
    fn a_burst_of_first_events_registers_its_owners_with_one_snapshot() {
        // No lane starts: the test applies what it queues.
        let lanes = lanes(1);
        let table = lanes.table();
        let workers: Vec<WorkerWithDpRank> =
            (0..8).map(|id| WorkerWithDpRank::new(id, 0)).collect();
        let apply = |queue: Vec<Task>| {
            let (tasks, queued) = flume::unbounded();
            for task in queue {
                assert!(tasks.send(task).is_ok());
            }
            drop(tasks);
            apply_queued(table, &queued);
        };

        apply(
            workers
                .iter()
                .zip(1..)
                .map(|(&worker, hash)| Task::Event(tagged(event(worker, stored(hash)))))
                .collect(),
        );
        for (&worker, hash) in workers.iter().zip(1..) {
            assert!(table.is_hybrid(worker) && has_checkpoint(&lanes, worker, hash));
        }
        // One publish: the snapshot before the current one lists no worker.
        assert_eq!(table.replaced_snapshot_workers(), Some(0));

        let late = WorkerWithDpRank::new(9, 0);
        apply(vec![
            Task::Event(tagged(event(late, stored(20)))),
            Task::Event(tagged(event(workers[0], removed(1)))),
            Task::RemoveWorkerRanks(vec![workers[1]]),
            Task::Event(tagged(event(workers[1], stored(21)))),
        ]);
        assert!(has_checkpoint(&lanes, late, 20));
        assert!(table.is_hybrid(workers[0]) && !has_checkpoint(&lanes, workers[0], 1));
        assert!(!table.is_hybrid(workers[1]));
        assert!(!has_checkpoint(&lanes, workers[1], 21));
        // The removal replaced the snapshot that still listed the retired rank.
        assert_eq!(table.replaced_snapshot_workers(), Some(9));

        // Lookahead from another rank's first store must also skip a retired
        // rank, even when there are several queued stores for it.
        let another = WorkerWithDpRank::new(10, 0);
        let fresh = WorkerWithDpRank::new(11, 0);
        apply(vec![
            Task::Declare(vec![ResidencyOwner::worker(fresh)]),
            Task::RemoveWorkerRanks(vec![fresh]),
            Task::Event(tagged(event(another, stored(30)))),
            Task::Event(tagged(event(fresh, stored(31)))),
            Task::Event(tagged(event(fresh, stored(32)))),
        ]);
        assert!(has_checkpoint(&lanes, another, 30));
        assert!(!table.is_hybrid(fresh));
        assert!(!has_checkpoint(&lanes, fresh, 31));
        assert!(!has_checkpoint(&lanes, fresh, 32));
        assert_eq!(table.replaced_snapshot_workers(), Some(8));

        // Only a store registers its owner. A removal of a worker the table
        // does not list, queued behind another worker's first store, does
        // not list it: a rank that was just unlisted may still have events
        // of its publisher in the lane.
        let first = WorkerWithDpRank::new(12, 0);
        let gone = WorkerWithDpRank::new(13, 0);
        apply(vec![
            Task::Event(tagged(event(first, stored(40)))),
            Task::Event(tagged(event(gone, removed(7)))),
        ]);
        assert!(table.is_hybrid(first) && has_checkpoint(&lanes, first, 40));
        assert!(!table.is_hybrid(gone));
    }

    /// A replayed dump's tagged events are queued with no wait between
    /// them, so a lane lists the dump's owners with one registry snapshot.
    /// They are applied, in the dump's order, when the one barrier returns.
    #[tokio::test]
    async fn a_replayed_dump_lists_its_owners_with_one_snapshot() {
        let lanes = lanes(2);
        // Even worker ids take the first lane, and the dump names no other.
        let workers: Vec<WorkerWithDpRank> = (0..16)
            .step_by(2)
            .map(|id| WorkerWithDpRank::new(id, 0))
            .collect();
        let mut dump: Vec<RouterEvent> = workers
            .iter()
            .zip(1..)
            .map(|(&worker, hash)| tagged(event(worker, stored(hash))))
            .collect();
        // A later event of an owner the dump lists, and an event the table
        // keeps nothing for.
        dump.push(tagged(event(workers[0], removed(1))));
        let mut unknown = tagged(event(workers[1], stored(99)));
        unknown.kv_cache_group.as_mut().unwrap().kind = KvCacheGroupKind::Unknown;
        dump.push(unknown);

        // The lane is stopped, so it finds the whole dump queued.
        let held = lanes.hold(ResidencyOwner::worker(workers[0]));
        let applied = lanes.admit_replayed(dump).unwrap();
        // One barrier, on the one lane the dump took.
        assert_eq!(applied.replies.len(), 1);
        assert!(!lanes.table().is_active());
        drop(held);
        applied.wait().await.unwrap();

        let table = lanes.table();
        assert!(workers.iter().all(|&worker| table.is_hybrid(worker)));
        assert!(!has_checkpoint(&lanes, workers[0], 1));
        for (&worker, hash) in workers.iter().zip(1..).skip(1) {
            assert!(has_checkpoint(&lanes, worker, hash));
        }
        assert!(!has_checkpoint(&lanes, workers[1], 99));
        // One publish: the snapshot before the current one lists no worker.
        assert_eq!(table.replaced_snapshot_workers(), Some(0));

        // A tagged clear is applied when the barrier returns, as the rest.
        let clear = tagged(event(workers[2], KvCacheEventData::Cleared));
        let cleared = lanes.admit_replayed([clear]).unwrap();
        assert_eq!(cleared.replies.len(), 1);
        cleared.wait().await.unwrap();
        assert!(table.is_hybrid(workers[2]) && !has_checkpoint(&lanes, workers[2], 3));
    }

    /// The store that lists an owner is applied when its wait returns, so
    /// the task that delivers it can then deliver the owner's attention
    /// blocks. Every later event of the owner is only queued, and so is a
    /// declared owner's first store.
    #[tokio::test(start_paused = true)]
    async fn the_store_that_lists_an_owner_is_waited_for() {
        let lanes = lanes(2);
        let worker = WorkerWithDpRank::new(7, 0);
        let declared = WorkerWithDpRank::new(8, 0);
        // An announcement: a tagged store that names no checkpoint.
        let announcement = || {
            let KvCacheEventData::Stored(mut data) = stored(0) else {
                unreachable!()
            };
            data.blocks.clear();
            tagged(event(worker, KvCacheEventData::Stored(data)))
        };

        let held = lanes.hold(ResidencyOwner::worker(worker));
        let listing = consume(&lanes, announcement());
        assert_eq!(listing.replies.len(), 1);
        let mut listed = tokio::spawn(listing.wait());
        // The lane has not applied the store, and the wait has not returned.
        // The clock is paused: the timeout ends once the wait is parked.
        let waited = tokio::time::timeout(std::time::Duration::from_millis(100), &mut listed);
        assert!(waited.await.is_err());
        assert!(!lanes.table().is_hybrid(worker));
        drop(held);
        listed.await.unwrap().unwrap();
        assert!(lanes.table().is_hybrid(worker));

        // The owner is listed: nothing more of it is waited for.
        assert!(consume(&lanes, announcement()).replies.is_empty());
        assert!(
            consume(&lanes, tagged(event(worker, stored(11))))
                .replies
                .is_empty()
        );
        assert!(
            consume(&lanes, tagged(event(worker, removed(11))))
                .replies
                .is_empty()
        );

        // A removal of an owner the table does not list registers nothing,
        // and a declared owner's first store finds it listed.
        assert!(
            consume(&lanes, tagged(event(declared, removed(12))))
                .replies
                .is_empty()
        );
        lanes.declare(&[ResidencyOwner::worker(declared)]);
        lanes.flush().await.unwrap();
        assert!(
            consume(&lanes, tagged(event(declared, stored(12))))
                .replies
                .is_empty()
        );
        lanes.flush().await.unwrap();
        assert!(has_checkpoint(&lanes, declared, 12));
    }

    /// A clear, a rank reset and a removal are complete when their wait
    /// returns: no flush is needed to see them.
    #[tokio::test]
    async fn a_clear_and_a_removal_are_applied_when_their_wait_returns() {
        let lanes = lanes(3);
        let worker = WorkerWithDpRank::new(7, 0);
        let sibling = WorkerWithDpRank::new(7, 1);

        consume(&lanes, tagged(event(worker, stored(11))));
        pass_on(&lanes, event(worker, KvCacheEventData::Cleared))
            .wait()
            .await
            .unwrap();
        assert!(!has_checkpoint(&lanes, worker, 11));
        assert!(lanes.table().is_hybrid(worker));

        // A tagged clear is consumed, and waits the same way.
        consume(&lanes, tagged(event(worker, stored(12))));
        consume(&lanes, tagged(event(worker, KvCacheEventData::Cleared)))
            .wait()
            .await
            .unwrap();
        assert!(!has_checkpoint(&lanes, worker, 12));

        consume(&lanes, tagged(event(worker, stored(13))));
        lanes.clear_worker(worker).unwrap().wait().await.unwrap();
        assert!(!has_checkpoint(&lanes, worker, 13));

        consume(&lanes, tagged(event(sibling, stored(14))));
        let removed = lanes.remove_worker_rank(worker).unwrap();
        removed.wait().await.unwrap();
        assert!(!lanes.table().is_hybrid(worker));
        assert!(has_checkpoint(&lanes, sibling, 14));

        // A whole-worker removal reaches every rank through one lane.
        lanes.declare(&[ResidencyOwner::worker(worker)]);
        consume(&lanes, tagged(event(worker, stored(15))));
        let removed = lanes.remove_worker(worker.worker_id).unwrap();
        removed.wait().await.unwrap();
        assert!(!lanes.table().is_hybrid(worker));
        assert!(!lanes.table().is_hybrid(sibling));
        assert!(!lanes.table().is_active());
    }

    #[tokio::test]
    async fn a_late_store_cannot_register_a_removed_worker_again() {
        let lanes = lanes(1);
        let rank = WorkerWithDpRank::new(7, 0);
        let sibling = WorkerWithDpRank::new(7, 1);
        consume(&lanes, tagged(event(rank, stored(11))));
        consume(&lanes, tagged(event(sibling, stored(12))));
        lanes.remove_worker(7).unwrap().wait().await.unwrap();

        consume(&lanes, tagged(event(rank, stored(13))));
        lanes
            .admit_replayed([tagged(event(sibling, stored(14)))])
            .unwrap()
            .wait()
            .await
            .unwrap();
        assert!(!lanes.table().is_active());

        lanes.declare(&[ResidencyOwner::worker(rank)]);
        consume(&lanes, tagged(event(rank, stored(15))));
        lanes.flush().await.unwrap();
        assert!(has_checkpoint(&lanes, rank, 15));
        assert!(!has_checkpoint(&lanes, rank, 13));
        assert!(!lanes.table().is_hybrid(sibling));

        lanes.allow_worker_rank(sibling).unwrap();
        consume(&lanes, tagged(event(sibling, stored(16))));
        lanes.flush().await.unwrap();
        assert!(has_checkpoint(&lanes, sibling, 16));
        assert!(!has_checkpoint(&lanes, sibling, 14));
    }
}
