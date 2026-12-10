// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recovery policy for realtime transcription, separate from frontend transport.
//!
//! [`RealtimeRecovery`] combines the shared migration attempt budget and error
//! classifier with a realtime replay deadline. The [`journal`] module documents
//! how unfinished turns are retained, replayed, and reconciled with client output.

use std::time::Duration;

use dynamo_protocols::types::realtime::{
    DynamoRealtimeClientEvent, RealtimeClientEventSessionUpdate, RealtimeServerEvent,
};
use tokio::time::Instant;

use super::{AttemptBudget, is_migratable};

mod journal;
use journal::Journal;

const RECOVERY_TIMEOUT: Duration = Duration::from_secs(5);

/// A realtime worker's stream ended while its turn can still be recovered.
#[derive(Debug, thiserror::Error)]
#[error("realtime worker stream ended unexpectedly")]
pub struct UnexpectedEnd;

/// Recovery policy for one realtime session: retry budget, replay journal and deadline.
pub struct RealtimeRecovery {
    journal: Option<Journal>,
    attempts: AttemptBudget,
    deadline: Option<Instant>,
}

impl RealtimeRecovery {
    /// Start recovery for `session` with at most `migration_limit` retries.
    pub fn new(session: &RealtimeClientEventSessionUpdate, migration_limit: u32) -> Self {
        Self {
            journal: (migration_limit > 0)
                .then(|| Journal::new(session))
                .flatten(),
            attempts: AttemptBudget::new(migration_limit),
            deadline: None,
        }
    }

    /// Take one retry from the budget.
    pub fn start_attempt(&mut self) -> anyhow::Result<()> {
        self.attempts
            .take()
            .map(|_| ())
            .ok_or_else(|| anyhow::anyhow!("realtime migration limit exhausted"))
    }

    /// Turn a retryable failure into the next replay event, or return the error.
    pub fn retry(&mut self, error: anyhow::Error) -> anyhow::Result<DynamoRealtimeClientEvent> {
        let is_retryable = is_migratable(error.as_ref()) || error.is::<UnexpectedEnd>();
        let Some(journal) = self.journal.as_mut().filter(|j| j.can_recover()) else {
            return Err(error);
        };
        if !is_retryable || !self.attempts.has_remaining() {
            return Err(error);
        }
        let recovery_end = *self
            .deadline
            .get_or_insert_with(|| Instant::now() + RECOVERY_TIMEOUT);
        anyhow::ensure!(Instant::now() < recovery_end, "realtime recovery timed out");
        tracing::info!(
            attempt = self.attempts.next(),
            "Recovering realtime transcription worker"
        );
        journal
            .start_replay()
            .ok_or_else(|| anyhow::anyhow!("realtime replay unavailable"))
    }

    /// When the recovery window ends, while one is open.
    pub fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    /// Whether the session is replaying its journal.
    pub fn is_replaying(&self) -> bool {
        self.deadline.is_some()
    }

    /// The next event to replay, while a recovery is in progress.
    pub fn next_replay(&mut self) -> anyhow::Result<Option<DynamoRealtimeClientEvent>> {
        let Some(deadline) = self.deadline else {
            return Ok(None);
        };
        let journal = self
            .journal
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("realtime replay unavailable"))?;
        let event = journal.next_replay();
        if event.is_none() && !journal.waiting_for_session {
            if journal.can_recover() {
                let elapsed = RECOVERY_TIMEOUT - deadline.saturating_duration_since(Instant::now());
                tracing::info!(
                    attempt = self.attempts.last(),
                    elapsed_ms = elapsed.as_millis(),
                    "Realtime transcription worker recovered"
                );
            }
            self.deadline = None;
        }
        Ok(event)
    }

    /// Record a client event in the replay journal.
    pub fn record(&mut self, event: &DynamoRealtimeClientEvent) {
        if let Some(journal) = self.journal.as_mut() {
            journal.record(event);
        }
    }

    /// Reconcile a server event with the replay journal; `false` drops it.
    pub fn reconcile(&mut self, event: &mut RealtimeServerEvent) -> anyhow::Result<bool> {
        match self.journal.as_mut() {
            Some(journal) => journal.reconcile(event).map_err(anyhow::Error::msg),
            None => Ok(true),
        }
    }

    /// Check the ended stream; an unfinished recoverable turn is `UnexpectedEnd`.
    pub fn stream_ended(&self) -> anyhow::Result<()> {
        if self.journal.as_ref().is_some_and(Journal::can_recover) {
            Err(UnexpectedEnd.into())
        } else {
            Ok(())
        }
    }
}
