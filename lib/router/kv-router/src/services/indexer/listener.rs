// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use dynamo_kv_events::cursor::{CursorObservation, CursorState};
use dynamo_kv_events::event::KvCacheEventData;
use dynamo_kv_events::placement::PlacementEvent;
use dynamo_kv_events::zmq_wire::{
    EventDedupFilter, EventDedupPolicy, RawKvEvent, ZmqEventNormalizer, decode_event_batch,
};
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};

use super::backend::Indexer;
use super::registry::ListenerRecord;
use crate::services::common::zmq::{
    MultipartMessage, ZmqSocket, connect_dealer_socket, connect_sub_socket,
};

const WATERMARK_UNSET: u64 = u64::MAX;

fn cursor_from_watermark(watermark: u64) -> CursorState {
    if watermark == WATERMARK_UNSET {
        CursorState::Initial
    } else {
        CursorState::Live(watermark)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReplayRecoveryFailureReason {
    Empty,
    StartedAfterRequested,
    NonContiguous,
    EndedBeforeTarget,
}

impl ReplayRecoveryFailureReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::StartedAfterRequested => "started_after_requested",
            Self::NonContiguous => "non_contiguous",
            Self::EndedBeforeTarget => "ended_before_target",
        }
    }
}

struct ReplayRecoveryProgress {
    start_seq: u64,
    end_seq: u64,
    first_replayed: Option<u64>,
    last_replayed: Option<u64>,
    expected_next: u64,
    replayed: u64,
    non_contiguous: bool,
}

impl ReplayRecoveryProgress {
    fn new(start_seq: u64, end_seq: u64) -> Self {
        Self {
            start_seq,
            end_seq,
            first_replayed: None,
            last_replayed: None,
            expected_next: start_seq,
            replayed: 0,
            non_contiguous: false,
        }
    }

    fn record_batch(&mut self, seq: u64) {
        if self.first_replayed.is_none() {
            self.first_replayed = Some(seq);
        }
        if seq != self.expected_next {
            self.non_contiguous = true;
        }
        self.expected_next = seq.saturating_add(1);
        self.last_replayed = Some(seq);
        self.replayed += 1;
    }

    fn failure_reason(&self) -> Option<ReplayRecoveryFailureReason> {
        if self.start_seq >= self.end_seq {
            return None;
        }
        if self.replayed == 0 {
            return Some(ReplayRecoveryFailureReason::Empty);
        }
        if self
            .first_replayed
            .is_some_and(|first| first > self.start_seq)
        {
            return Some(ReplayRecoveryFailureReason::StartedAfterRequested);
        }
        if self.non_contiguous {
            return Some(ReplayRecoveryFailureReason::NonContiguous);
        }
        if self
            .last_replayed
            .is_some_and(|last| last < self.end_seq - 1)
        {
            return Some(ReplayRecoveryFailureReason::EndedBeforeTarget);
        }
        None
    }

    fn replayed(&self) -> u64 {
        self.replayed
    }

    fn warn_if_incomplete(&self, worker_id: WorkerId, dp_rank: u32) {
        let Some(reason) = self.failure_reason() else {
            return;
        };

        let reason = reason.as_str();
        let start_seq = self.start_seq;
        let end_seq = self.end_seq;
        let replayed = self.replayed;
        let first_replayed_display = self
            .first_replayed
            .map(|seq| seq.to_string())
            .unwrap_or_else(|| "none".to_string());
        let last_replayed_display = self
            .last_replayed
            .map(|seq| seq.to_string())
            .unwrap_or_else(|| "none".to_string());
        tracing::warn!(
            worker_id,
            dp_rank,
            requested_start = start_seq,
            requested_end = end_seq,
            first_replayed = ?self.first_replayed,
            last_replayed = ?self.last_replayed,
            replayed,
            reason,
            "Replay incomplete: requested=[{start_seq},{end_seq}), first={}, last={}, replayed={replayed}, reason={reason}",
            first_replayed_display,
            last_replayed_display,
        );
    }
}

/// vLLM reports each cached copy of a block, so one eviction must not unindex it.
/// SGLang reports one removal per block, so its sources use `SetLike` and skip the
/// counts. Returns `None` when a removal has no block left to report.
fn apply_block_refcounts(
    dedup: &mut EventDedupFilter,
    policy: EventDedupPolicy,
    mut placement_event: PlacementEvent,
) -> Option<PlacementEvent> {
    // The ZMQ normalizer builds only `Placement::local_worker` placements (the `Worker`
    // domain), so the source's policy covers every event here. If it ever emits
    // `CacheOwner` events, pick the policy per domain, as the dynamo-llm publisher's
    // state agent does.
    let tier = placement_event.placement.tier;
    let domain = placement_event.placement.residency_domain;
    let dp_rank = placement_event.event.dp_rank;
    placement_event.event.data = match placement_event.event.data {
        KvCacheEventData::Stored(data) => {
            dedup.track_store_in_domain(dp_rank, tier, domain, policy, &data);
            KvCacheEventData::Stored(data)
        }
        KvCacheEventData::Removed(data) => KvCacheEventData::Removed(
            dedup.filter_remove_in_domain(dp_rank, tier, domain, policy, data)?,
        ),
        KvCacheEventData::Cleared => {
            dedup.clear_rank_domain(dp_rank, domain, policy);
            KvCacheEventData::Cleared
        }
    };
    Some(placement_event)
}

/// Test hook: parks one listener inside `apply_live_batch`, after the first event of batch
/// `seq` reached the indexer.
#[cfg(test)]
pub(super) struct BatchGate {
    pub(super) seq: u64,
    pub(super) reached: Option<tokio::sync::oneshot::Sender<()>>,
    pub(super) resume: Option<tokio::sync::oneshot::Receiver<()>>,
    /// Dropped with the listener loop, which is how a test sees the listener exit.
    pub(super) _alive: tokio::sync::oneshot::Sender<()>,
}

struct ListenerLoop {
    worker_id: WorkerId,
    dp_rank: u32,
    indexer: Indexer,
    cancel: CancellationToken,
    live_socket: ZmqSocket,
    /// Dialed per replay: an idle DEALER per worker rank would hold a ZMQ socket for each
    /// source for its whole life, while replays only happen at startup and on gaps.
    replay_endpoint: Option<String>,
    watermark: Arc<AtomicU64>,
    snapshot_bootstrap_first_batch: Arc<std::sync::atomic::AtomicBool>,
    normalizer: ZmqEventNormalizer,
    dedup: EventDedupFilter,
    dedup_policy: EventDedupPolicy,
    messages_processed: u64,
    #[cfg(test)]
    gate: Option<BatchGate>,
}

impl ListenerLoop {
    #[expect(clippy::too_many_arguments)]
    fn new(
        worker_id: WorkerId,
        dp_rank: u32,
        block_size: u32,
        engine_owned_mm_identity: bool,
        idempotent_stores: bool,
        indexer: Indexer,
        cancel: CancellationToken,
        live_socket: ZmqSocket,
        replay_endpoint: Option<String>,
        watermark: Arc<AtomicU64>,
        snapshot_bootstrap_first_batch: Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        Self {
            worker_id,
            dp_rank,
            indexer,
            cancel,
            live_socket,
            replay_endpoint,
            watermark,
            snapshot_bootstrap_first_batch,
            normalizer: ZmqEventNormalizer::new(block_size)
                .with_engine_owned_mm_identity(engine_owned_mm_identity),
            dedup: EventDedupFilter::new(),
            dedup_policy: if idempotent_stores {
                EventDedupPolicy::SetLike
            } else {
                EventDedupPolicy::RefCounted
            },
            messages_processed: 0,
            #[cfg(test)]
            gate: None,
        }
    }

    #[cfg(test)]
    fn with_gate(mut self, gate: Option<BatchGate>) -> Self {
        self.gate = gate;
        self
    }

    /// Parks here until the test resumes the listener. A cancelled listener drops this
    /// future, and the gate with it.
    #[cfg(test)]
    async fn park_at_gate(&mut self, seq: u64) {
        let Some(gate) = self.gate.as_mut().filter(|gate| gate.seq == seq) else {
            return;
        };
        if let Some(reached) = gate.reached.take() {
            let _ = reached.send(());
        }
        if let Some(resume) = gate.resume.take() {
            let _ = resume.await;
        }
    }

    fn cursor(&self) -> CursorState {
        cursor_from_watermark(self.watermark.load(Ordering::Acquire))
    }

    /// Normalizes one engine event, applies the source's block refcounts and indexes what is
    /// left. The live and replay paths both call it, so they share one refcount table.
    /// Returns whether an event reached the indexer.
    async fn apply_raw_event(
        &mut self,
        raw_event: RawKvEvent,
        seq: u64,
        effective_dp_rank: u32,
        path: &str,
    ) -> Result<bool, String> {
        let Some(placement_event) = self.normalizer.normalize(
            raw_event,
            seq,
            WorkerWithDpRank::new(self.worker_id, effective_dp_rank),
        ) else {
            return Ok(false);
        };
        let Some(placement_event) =
            apply_block_refcounts(&mut self.dedup, self.dedup_policy, placement_event)
        else {
            return Ok(false);
        };
        let router_event = placement_event
            .into_router_event()
            .expect("local worker placement must convert to router event");
        self.indexer
            .apply_event_routed(router_event)
            .await
            .map_err(|error| {
                format!(
                    "failed to apply {path} event for worker {} dp_rank {}: {error}",
                    self.worker_id, self.dp_rank
                )
            })?;
        Ok(true)
    }

    async fn replay_gap(&mut self, start_seq: u64, end_seq: u64) -> Result<u64, String> {
        tracing::info!(
            self.worker_id,
            self.dp_rank,
            start_seq,
            end_seq,
            "Requesting replay from engine"
        );

        let Some(replay_endpoint) = self.replay_endpoint.as_deref() else {
            tracing::warn!(
                self.worker_id,
                self.dp_rank,
                gap_size = end_seq.saturating_sub(start_seq),
                "No replay endpoint configured; batches lost"
            );
            return Ok(0);
        };
        if self.cancel.is_cancelled() {
            return Ok(0);
        }
        let mut replay_socket = match connect_dealer_socket(replay_endpoint) {
            Ok(socket) => socket,
            Err(error) => {
                tracing::error!(
                    self.worker_id,
                    self.dp_rank,
                    error = %error,
                    "Failed to connect replay socket to {replay_endpoint}"
                );
                return Ok(0);
            }
        };

        let worker_id = self.worker_id;
        let dp_rank = self.dp_rank;

        let req_frames = vec![Vec::new(), start_seq.to_be_bytes().to_vec()];
        if let Err(error) = replay_socket.send_multipart(req_frames).await {
            tracing::error!(worker_id, dp_rank, error = %error, "Failed to send replay request");
            return Ok(0);
        }

        let mut replay_progress = ReplayRecoveryProgress::new(start_seq, end_seq);
        loop {
            let msg = tokio::select! {
                _ = self.cancel.cancelled() => break,
                result = replay_socket.recv_multipart() => {
                    match result {
                        Ok(msg) => msg,
                        Err(error) => {
                            tracing::error!(worker_id, dp_rank, error = %error, "Replay recv error");
                            break;
                        }
                    }
                }
            };
            // DEALER strips the ROUTER identity. vLLM includes the PUB topic;
            // SGLang sends only the delimiter, sequence number, and payload.
            let (seq_bytes, payload) = match msg.as_slice() {
                [_, seq, payload] | [_, _, seq, payload] => (seq, payload),
                _ => {
                    tracing::warn!(
                        worker_id,
                        dp_rank,
                        "Unexpected replay frame count: {}",
                        msg.len()
                    );
                    break;
                }
            };
            if payload.is_empty() {
                break;
            }

            if seq_bytes.len() != 8 {
                tracing::warn!(
                    worker_id,
                    dp_rank,
                    "Invalid replay seq length: {}",
                    seq_bytes.len()
                );
                break;
            }
            let seq = u64::from_be_bytes(seq_bytes[..8].try_into().expect("length checked above"));

            let Ok(batch) = decode_event_batch(payload) else {
                tracing::warn!(worker_id, dp_rank, seq, "Failed to decode replayed batch");
                continue;
            };

            let effective_dp_rank = batch
                .data_parallel_rank
                .map_or(dp_rank, |rank| rank.cast_unsigned());
            for raw_event in batch.events {
                self.apply_raw_event(raw_event, seq, effective_dp_rank, "replayed")
                    .await?;
            }
            self.watermark.store(seq, Ordering::Release);
            replay_progress.record_batch(seq);
        }

        replay_progress.warn_if_incomplete(worker_id, dp_rank);

        let replayed = replay_progress.replayed();
        tracing::info!(worker_id, dp_rank, replayed, "Replay complete");
        Ok(replayed)
    }

    async fn handle_gap(&mut self, seq: u64) -> Result<(), String> {
        let observation = self.cursor().observe(seq);
        if matches!(observation, CursorObservation::Initial { .. })
            && self
                .snapshot_bootstrap_first_batch
                .swap(false, Ordering::AcqRel)
        {
            tracing::debug!(
                self.worker_id,
                self.dp_rank,
                seq,
                "Establishing live cursor from first batch after peer snapshot"
            );
            return Ok(());
        }

        match observation {
            CursorObservation::Initial { got } if got > 0 => {
                tracing::warn!(
                    self.worker_id,
                    self.dp_rank,
                    expected = 0,
                    got,
                    "Gap detected: expected seq 0, got {got}"
                );
                self.replay_gap(0, got).await?;
            }
            CursorObservation::Gap { expected, got } => {
                tracing::warn!(
                    self.worker_id,
                    self.dp_rank,
                    expected,
                    got,
                    "Gap detected: expected seq {expected}, got {got}"
                );
                self.replay_gap(expected, got).await?;
            }
            CursorObservation::Initial { .. }
            | CursorObservation::Contiguous { .. }
            | CursorObservation::Stale { .. } => {}
        }
        Ok(())
    }

    async fn apply_live_batch(&mut self, seq: u64, payload: &[u8]) -> Result<(), String> {
        let batch = match decode_event_batch(payload) {
            Ok(batch) => batch,
            Err(error) => {
                tracing::warn!(
                    self.worker_id,
                    self.dp_rank,
                    "Failed to decode KvEventBatch: {error}"
                );
                return Ok(());
            }
        };

        let effective_dp_rank = batch
            .data_parallel_rank
            .map_or(self.dp_rank, |rank| rank.cast_unsigned());
        #[cfg(test)]
        let mut first_event = true;
        for raw_event in batch.events {
            if self
                .apply_raw_event(raw_event, seq, effective_dp_rank, "live")
                .await?
            {
                self.messages_processed += 1;
            }
            #[cfg(test)]
            if std::mem::take(&mut first_event) {
                self.park_at_gate(seq).await;
            }
        }
        self.watermark.store(seq, Ordering::Release);
        Ok(())
    }

    async fn handle_message(&mut self, msg: MultipartMessage) -> Result<(), String> {
        if msg.len() != 3 {
            tracing::warn!(
                self.worker_id,
                self.dp_rank,
                "Unexpected ZMQ frame count: {}",
                msg.len()
            );
            return Ok(());
        }

        let seq_bytes = msg.get(1).expect("frame count checked above");
        if seq_bytes.len() != 8 {
            tracing::warn!(
                self.worker_id,
                self.dp_rank,
                "Invalid sequence number length: {}",
                seq_bytes.len()
            );
            return Ok(());
        }

        let seq = u64::from_be_bytes(seq_bytes[..8].try_into().expect("length checked above"));
        self.handle_gap(seq).await?;

        if matches!(self.cursor().observe(seq), CursorObservation::Stale { .. }) {
            return Ok(());
        }

        let payload = msg.get(2).expect("frame count checked above");
        self.apply_live_batch(seq, payload).await
    }

    async fn drain_buffered(&mut self) -> Result<(), String> {
        while let Some(message) = self
            .live_socket
            .try_recv_multipart()
            .map_err(|error| format!("ZMQ buffered recv failed: {error}"))?
        {
            self.handle_message(message).await?;
        }
        Ok(())
    }

    async fn run(mut self) -> Result<(), String> {
        loop {
            let msg = tokio::select! {
                biased;

                _ = self.cancel.cancelled() => {
                    tracing::info!(
                        self.worker_id,
                        self.dp_rank,
                        self.messages_processed,
                        "ZMQ listener exiting after cancellation"
                    );
                    return Ok(());
                }

                result = self.live_socket.recv_multipart() => {
                    match result {
                        Ok(msg) => msg,
                        Err(error) => {
                            return Err(format!(
                                "ZMQ recv failed for worker {} dp_rank {}: {error}",
                                self.worker_id,
                                self.dp_rank,
                            ));
                        }
                    }
                }
            };

            self.handle_message(msg).await?;
        }
    }
}

/// Spawns one listener attempt. Joining the returned handle also joins `previous`, the
/// attempt this one replaces: this one waits for it before it runs.
///
/// Cancelling `cancel` (a pause) stops the attempt between batches. Retiring the record
/// drops it at its next await point, also in the middle of a batch or a replay request.
#[must_use = "a deregistration joins this handle before it removes the worker"]
pub(super) fn spawn_zmq_listener(
    worker_id: WorkerId,
    dp_rank: u32,
    record: Arc<ListenerRecord>,
    ready: watch::Receiver<bool>,
    generation: u64,
    cancel: CancellationToken,
    previous: Option<JoinHandle<()>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        // Outside the select below: retiring must not skip waiting for the old attempt.
        if let Some(previous) = previous
            && let Err(error) = previous.await
        {
            tracing::error!(
                worker_id,
                dp_rank,
                %error,
                "Previous ZMQ listener attempt ended abnormally"
            );
        }

        let retired = record.retired();
        let result = tokio::select! {
            biased;
            _ = retired.cancelled() => {
                tracing::info!(worker_id, dp_rank, "ZMQ listener exiting after deregistration");
                Ok(())
            }
            // Dropped mid-send, the event is not queued (mpsc send is cancel safe); one
            // already queued stays ahead of the removal enqueued after the join.
            result = run_listener(
                worker_id,
                dp_rank,
                record.clone(),
                ready,
                generation,
                cancel,
            ) => result,
        };
        if let Err(error) = result {
            tracing::error!(worker_id, dp_rank, error = %error, "ZMQ listener failed");
            record.try_mark_failed(generation, error);
        }
    })
}

async fn run_listener(
    worker_id: WorkerId,
    dp_rank: u32,
    record: Arc<ListenerRecord>,
    mut ready: watch::Receiver<bool>,
    generation: u64,
    cancel: CancellationToken,
) -> Result<(), String> {
    let endpoint = record.endpoint().to_string();
    let replay_endpoint = record.replay_endpoint().map(str::to_string);
    let block_size = record.block_size();
    let engine_owned_mm_identity = record.engine_owned_mm_identity();
    let idempotent_stores = record.idempotent_stores();
    let indexer = record.indexer();
    let watermark = record.watermark();
    let snapshot_bootstrap_first_batch = record.snapshot_bootstrap_first_batch();

    tracing::info!(worker_id, dp_rank, endpoint, "ZMQ listener starting");

    if cancel.is_cancelled() {
        return Ok(());
    }

    // TODO: Size and monitor the ZMQ receive high-water mark for peer recovery.
    // A slow dump can overflow this socket-only buffer and lose post-snapshot events.
    let socket = connect_sub_socket(&endpoint)
        .map_err(|e| format!("failed to connect ZMQ SUB socket to {endpoint}: {e}"))?;

    if !record.try_mark_buffering(generation) {
        return Ok(());
    }

    tokio::select! {
        _ = cancel.cancelled() => return Ok(()),
        result = ready.wait_for(|&value| value) => {
            result.map_err(|_| "ready channel closed before signaling".to_string())?;
        }
    }

    if cancel.is_cancelled() || !record.is_current_attempt(generation) {
        return Ok(());
    }

    if !record.try_mark_catching_up(generation) {
        tracing::debug!(
            worker_id,
            dp_rank,
            "Listener attempt is stale before catch-up; exiting"
        );
        return Ok(());
    }

    let mut listener = ListenerLoop::new(
        worker_id,
        dp_rank,
        block_size,
        engine_owned_mm_identity,
        idempotent_stores,
        indexer,
        cancel,
        socket,
        replay_endpoint,
        watermark,
        snapshot_bootstrap_first_batch,
    );
    // Take the test gate before draining buffered messages: a batch published
    // while the readiness gate was closed may already be queued on the socket.
    #[cfg(test)]
    {
        listener = listener.with_gate(record.take_batch_gate());
    }
    listener.drain_buffered().await?;
    listener
        .indexer
        .flush_pending()
        .await
        .map_err(|error| format!("failed to flush buffered indexer events: {error}"))?;
    if !record.try_mark_active(generation) {
        return Ok(());
    }

    tracing::info!(worker_id, dp_rank, "ZMQ listener ready, starting recv loop");
    listener.run().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::indexer::backend::create_indexer;
    use dynamo_kv_hashing::routing::compute_block_hash_for_seq;
    use std::time::Duration;

    fn batch<T: serde::Serialize>(event: T) -> Vec<u8> {
        rmp_serde::to_vec(&(0.0_f64, vec![event], Some(0_i32))).unwrap()
    }

    /// Answers one replay request with `batches`, numbered from 0, then the end marker.
    fn spawn_replay_server(
        context: &zmq::Context,
        batches: Vec<Vec<u8>>,
        include_topic: bool,
    ) -> (
        String,
        std::sync::mpsc::Sender<()>,
        tokio::task::JoinHandle<()>,
    ) {
        let router = context.socket(zmq::ROUTER).unwrap();
        router.set_linger(0).unwrap();
        router.set_rcvtimeo(5000).unwrap();
        router.set_sndtimeo(5000).unwrap();
        router.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = router.get_last_endpoint().unwrap().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let server = tokio::task::spawn_blocking(move || {
            let request = router.recv_multipart(0).unwrap();
            assert_eq!(&request[1..], &[vec![], 0_u64.to_be_bytes().to_vec()]);
            let replies = batches
                .into_iter()
                .enumerate()
                .map(|(seq, payload)| ((seq as u64).to_be_bytes().to_vec(), payload))
                .chain([(u64::MAX.to_be_bytes().to_vec(), vec![])]);
            for (seq, payload) in replies {
                let mut frames = vec![request[0].clone(), vec![]];
                if include_topic {
                    frames.push(b"kv-events".to_vec());
                }
                frames.extend([seq, payload]);
                router.send_multipart(frames, 0).unwrap();
            }
            // Keep the socket open until the client consumes the queued replies.
            done_rx.recv().unwrap();
        });
        (endpoint, done_tx, server)
    }

    #[rstest::rstest]
    #[case::sglang(false)]
    #[case::vllm(true)]
    #[tokio::test]
    async fn replay_accepts_engine_framing(#[case] include_topic: bool) {
        let context = zmq::Context::new();
        let batches = (0_u64..2)
            .map(|seq| {
                batch((
                    "BlockStored",
                    vec![seq + 100],
                    if seq == 0 { None } else { Some(100_u64) },
                    vec![1_u32 + seq as u32; 4],
                    4_usize,
                    Option::<u64>::None,
                    "GPU",
                ))
            })
            .collect();
        let (endpoint, done_tx, server) = spawn_replay_server(&context, batches, include_topic);
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let live_socket =
            connect_sub_socket(&publisher.get_last_endpoint().unwrap().unwrap()).unwrap();
        let indexer = create_indexer(4, 1);
        let watermark = Arc::new(AtomicU64::new(WATERMARK_UNSET));
        let cancel = CancellationToken::new();
        let mut listener = ListenerLoop::new(
            1,
            0,
            4,
            false,
            false,
            indexer.clone(),
            cancel.clone(),
            live_socket,
            Some(endpoint),
            watermark.clone(),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let replayed = tokio::time::timeout(Duration::from_secs(5), listener.replay_gap(0, 2))
            .await
            .expect("replay completion marker")
            .unwrap();
        done_tx.send(()).unwrap();
        server.await.unwrap();
        assert_eq!(replayed, 2);
        assert_eq!(watermark.load(Ordering::Acquire), 1);
        indexer.dump_events().await.expect("flush indexer");
        let hashes = compute_block_hash_for_seq(&[1, 1, 1, 1, 2, 2, 2, 2], 4, Default::default());
        let matches = indexer.find_matches(hashes).await.unwrap();
        assert_eq!(matches.scores.get(&WorkerWithDpRank::new(1, 0)), Some(&2));
        cancel.cancel();
    }

    fn test_listener(
        context: &zmq::Context,
        indexer: Indexer,
        replay_endpoint: Option<String>,
        idempotent_stores: bool,
    ) -> (ListenerLoop, zmq::Socket) {
        let publisher = context.socket(zmq::PUB).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let live_socket =
            connect_sub_socket(&publisher.get_last_endpoint().unwrap().unwrap()).unwrap();
        let listener = ListenerLoop::new(
            1,
            0,
            4,
            false,
            idempotent_stores,
            indexer,
            CancellationToken::new(),
            live_socket,
            replay_endpoint,
            Arc::new(AtomicU64::new(WATERMARK_UNSET)),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        (listener, publisher)
    }

    fn store_block() -> Vec<u8> {
        batch((
            "BlockStored",
            vec![100_u64],
            Option::<u64>::None,
            vec![1_u32; 4],
            4_usize,
            Option::<u64>::None,
            "GPU",
        ))
    }

    fn remove_block() -> Vec<u8> {
        batch(("BlockRemoved", vec![100_u64], "GPU"))
    }

    async fn indexed_blocks(indexer: &Indexer) -> Option<u32> {
        indexer.dump_events().await.expect("flush indexer");
        let hashes = compute_block_hash_for_seq(&[1, 1, 1, 1], 4, Default::default());
        let matches = indexer.find_matches(hashes).await.unwrap();
        matches.scores.get(&WorkerWithDpRank::new(1, 0)).copied()
    }

    #[tokio::test]
    async fn block_stays_indexed_until_its_last_copy_is_removed() {
        let context = zmq::Context::new();
        let indexer = create_indexer(4, 1);
        let (mut listener, _publisher) = test_listener(&context, indexer.clone(), None, false);

        let batches = [store_block(), store_block(), remove_block()];
        for (seq, payload) in batches.iter().enumerate() {
            listener
                .apply_live_batch(seq as u64, payload)
                .await
                .unwrap();
        }
        assert_eq!(indexed_blocks(&indexer).await, Some(1));

        listener.apply_live_batch(3, &remove_block()).await.unwrap();
        assert_eq!(indexed_blocks(&indexer).await, None);
    }

    /// SGLang sends one remove per block however many times it stored it.
    #[tokio::test]
    async fn idempotent_source_unindexes_a_block_on_its_only_remove() {
        let context = zmq::Context::new();
        let indexer = create_indexer(4, 1);
        let (mut listener, _publisher) = test_listener(&context, indexer.clone(), None, true);

        let batches = [store_block(), store_block(), remove_block()];
        for (seq, payload) in batches.iter().enumerate() {
            listener
                .apply_live_batch(seq as u64, payload)
                .await
                .unwrap();
        }
        assert_eq!(indexed_blocks(&indexer).await, None);
    }

    #[rstest::rstest]
    #[case::refcounted(false, Some(1))]
    #[case::idempotent(true, None)]
    #[tokio::test]
    async fn replay_counts_copies_like_the_live_path(
        #[case] idempotent_stores: bool,
        #[case] expected: Option<u32>,
    ) {
        let context = zmq::Context::new();
        let batches = vec![store_block(), store_block(), remove_block()];
        let (endpoint, done_tx, server) = spawn_replay_server(&context, batches, false);
        let indexer = create_indexer(4, 1);
        let (mut listener, _publisher) =
            test_listener(&context, indexer.clone(), Some(endpoint), idempotent_stores);

        let replayed = tokio::time::timeout(Duration::from_secs(5), listener.replay_gap(0, 3))
            .await
            .expect("replay completion marker")
            .unwrap();
        done_tx.send(()).unwrap();
        server.await.unwrap();

        assert_eq!(replayed, 3);
        assert_eq!(indexed_blocks(&indexer).await, expected);
    }

    /// Replay and live events share one refcount table, so copies stored during a replay
    /// count toward later live removes.
    #[tokio::test]
    async fn live_removes_count_copies_stored_during_replay() {
        let context = zmq::Context::new();
        let batches = vec![store_block(), store_block()];
        let (endpoint, done_tx, server) = spawn_replay_server(&context, batches, false);
        let indexer = create_indexer(4, 1);
        let (mut listener, _publisher) =
            test_listener(&context, indexer.clone(), Some(endpoint), false);

        let replayed = tokio::time::timeout(Duration::from_secs(5), listener.replay_gap(0, 2))
            .await
            .expect("replay completion marker")
            .unwrap();
        done_tx.send(()).unwrap();
        server.await.unwrap();
        assert_eq!(replayed, 2);

        listener.apply_live_batch(2, &remove_block()).await.unwrap();
        assert_eq!(indexed_blocks(&indexer).await, Some(1));

        listener.apply_live_batch(3, &remove_block()).await.unwrap();
        assert_eq!(indexed_blocks(&indexer).await, None);
    }
}
