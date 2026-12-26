// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::future::{self, Future};
use std::sync::{Condvar, Mutex, mpsc as std_mpsc};
use std::time::Duration;

use rustc_hash::FxHashMap;
use tokio::sync::mpsc;

use super::*;
use crate::NoopSequencePublisher;
use crate::wire::{ActiveSequenceEvent, ActiveSequenceEventData, PrefillLoadHint};
use dynamo_kv_hashing::routing::{
    BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
};

/// Verifies that a positive expiry override is accepted.
#[test]
fn active_request_expiry_duration_override_uses_positive_seconds() {
    let lookup =
        |key: &str| (key == DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS).then(|| "3600".to_string());

    assert_eq!(
        active_request_expiry_duration_from_lookup(lookup),
        Duration::from_secs(3600)
    );
}

/// Verifies that absent and invalid expiry overrides use the shared default.
#[test]
fn active_request_expiry_duration_override_falls_back_to_default() {
    assert_eq!(
        active_request_expiry_duration_from_lookup(|_| None),
        DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION
    );
    for value in ["", "abc", "0"] {
        let lookup =
            |key: &str| (key == DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS).then(|| value.to_string());
        assert_eq!(
            active_request_expiry_duration_from_lookup(lookup),
            DEFAULT_ACTIVE_REQUEST_EXPIRY_DURATION
        );
    }
}

fn make_sequences() -> ActiveSequencesMultiWorker<NoopSequencePublisher> {
    ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        false,
        0,
        "test",
    )
}

fn make_multi_sequences() -> ActiveSequencesMultiWorker<NoopSequencePublisher> {
    ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32)), (2_u64, (0_u32, 1_u32))]),
        false,
        0,
        "test",
    )
}

fn make_multi_sequences_with_block_size(
    block_size: usize,
) -> ActiveSequencesMultiWorker<NoopSequencePublisher> {
    ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        block_size,
        HashMap::from([(1_u64, (0_u32, 1_u32)), (2_u64, (0_u32, 1_u32))]),
        false,
        0,
        "test",
    )
}

fn naive_potential_loads(
    sequences: &ActiveSequencesMultiWorker<NoopSequencePublisher>,
    token_sequence: Option<&[SequenceHash]>,
    prefill_token_deltas: &PrefillTokenDeltas,
    decay_now: Instant,
) -> (
    FxHashMap<WorkerWithDpRank, usize>,
    FxHashMap<WorkerWithDpRank, usize>,
) {
    let table = sequences.workers.read();
    let mut potential_blocks = FxHashMap::default();
    let mut potential_tokens = FxHashMap::default();
    for slot in &table.slots {
        let seq = slot.sequences.read();
        let overlap_depth = token_sequence.map_or(0, |query| {
            let active_hashes = seq.active_prompt_hashes();
            query
                .iter()
                .position(|hash| !active_hashes.contains(hash))
                .unwrap_or(query.len())
        });
        let new_blocks =
            token_sequence.map_or(0, |query| query.len().saturating_sub(overlap_depth));
        let added_tokens = prefill_token_deltas.tokens_for(slot.worker);
        potential_blocks.insert(slot.worker, seq.active_blocks() + new_blocks);
        potential_tokens.insert(slot.worker, seq.active_tokens(decay_now) + added_tokens);
    }
    (potential_blocks, potential_tokens)
}

fn seq_hashes_for_tokens_with_block_size(
    tokens: &[u32],
    block_size: u32,
    lora_name: Option<&str>,
) -> Vec<SequenceHash> {
    let block_hashes = compute_block_hash_for_seq(
        tokens,
        block_size,
        BlockHashOptions {
            lora_name,
            ..Default::default()
        },
    );
    compute_seq_hash_for_block(&block_hashes)
}

fn tracking_hint(tokens: usize) -> Option<PrefillLoadHint> {
    Some(PrefillLoadHint {
        initial_effective_prefill_tokens: tokens,
        expected_prefill_duration: None,
    })
}

fn modeled_hint(tokens: usize, duration_secs: u64) -> Option<PrefillLoadHint> {
    Some(PrefillLoadHint {
        initial_effective_prefill_tokens: tokens,
        expected_prefill_duration: Some(Duration::from_secs(duration_secs)),
    })
}

fn active_request_count(
    sequences: &ActiveSequencesMultiWorker<NoopSequencePublisher>,
    worker: WorkerWithDpRank,
) -> usize {
    sequences
        .active_request_counts()
        .get(&worker)
        .copied()
        .unwrap_or(0)
}

struct VecSubscriber {
    events: VecDeque<anyhow::Result<ActiveSequenceEvent>>,
}

impl SequenceSubscriber for VecSubscriber {
    fn next_event(
        &mut self,
    ) -> impl Future<Output = Option<anyhow::Result<ActiveSequenceEvent>>> + Send {
        future::ready(self.events.pop_front())
    }

    fn poll_next_event(
        &mut self,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<anyhow::Result<ActiveSequenceEvent>>> {
        Poll::Ready(self.events.pop_front())
    }
}

struct ChannelSubscriber {
    rx: mpsc::UnboundedReceiver<anyhow::Result<ActiveSequenceEvent>>,
}

impl SequenceSubscriber for ChannelSubscriber {
    async fn next_event(&mut self) -> Option<anyhow::Result<ActiveSequenceEvent>> {
        self.rx.recv().await
    }

    fn poll_next_event(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<anyhow::Result<ActiveSequenceEvent>>> {
        self.rx.poll_recv(cx)
    }
}

struct CancelOnPollSubscriber {
    event: Option<anyhow::Result<ActiveSequenceEvent>>,
    cancel_token: CancellationToken,
}

impl SequenceSubscriber for CancelOnPollSubscriber {
    fn next_event(
        &mut self,
    ) -> impl Future<Output = Option<anyhow::Result<ActiveSequenceEvent>>> + Send {
        future::ready(self.event.take())
    }

    fn poll_next_event(
        &mut self,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<anyhow::Result<ActiveSequenceEvent>>> {
        self.cancel_token.cancel();
        Poll::Pending
    }
}

#[derive(Default)]
struct RecordingPublisherState {
    events: Mutex<Vec<ActiveSequenceEventData>>,
    published: Mutex<Vec<ActiveSequenceEvent>>,
    single_loads: Mutex<Vec<SchedulerLoadSnapshot>>,
    load_batches: Mutex<Vec<Vec<SchedulerLoadSnapshot>>>,
    observations: Mutex<Vec<(WorkerWithDpRank, LocalWorkerLoad)>>,
    registered: Mutex<Vec<WorkerWithDpRank>>,
    removed: Mutex<Vec<WorkerWithDpRank>>,
}

impl RecordingPublisherState {
    fn load_batches(&self) -> Vec<Vec<SchedulerLoadSnapshot>> {
        self.load_batches.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.events.lock().unwrap().clear();
        self.published.lock().unwrap().clear();
        self.single_loads.lock().unwrap().clear();
        self.load_batches.lock().unwrap().clear();
        self.observations.lock().unwrap().clear();
        self.registered.lock().unwrap().clear();
        self.removed.lock().unwrap().clear();
    }
}

struct RecordingPublisher {
    state: Arc<RecordingPublisherState>,
}

impl SequencePublisher for RecordingPublisher {
    fn enqueue_event(&self, event: ActiveSequenceEvent) -> anyhow::Result<()> {
        self.state.events.lock().unwrap().push(event.data.clone());
        self.state.published.lock().unwrap().push(event);
        Ok(())
    }

    fn publish_scheduler_load(&self, snapshot: SchedulerLoadSnapshot) {
        self.state.single_loads.lock().unwrap().push(snapshot);
    }

    fn publish_scheduler_load_batch(&self, snapshots: Vec<SchedulerLoadSnapshot>) {
        self.state.load_batches.lock().unwrap().push(snapshots);
    }

    fn observe_load(&self, worker: &WorkerWithDpRank, _worker_type: &str, load: LocalWorkerLoad) {
        self.state
            .observations
            .lock()
            .unwrap()
            .push((*worker, load));
    }

    fn observe_worker_registered(&self, worker: &WorkerWithDpRank, _worker_type: &str) {
        self.state.registered.lock().unwrap().push(*worker);
    }

    fn observe_worker_removed(&self, worker: &WorkerWithDpRank, _worker_type: &str) {
        self.state.removed.lock().unwrap().push(*worker);
    }
}

struct BlockingPublisher {
    blocked_worker_id: u64,
    entered: std_mpsc::Sender<()>,
    release: Arc<(Mutex<bool>, Condvar)>,
}

impl SequencePublisher for BlockingPublisher {
    fn enqueue_event(&self, _event: ActiveSequenceEvent) -> anyhow::Result<()> {
        Ok(())
    }

    fn publish_scheduler_load(&self, _snapshot: SchedulerLoadSnapshot) {}

    fn publish_scheduler_load_batch(&self, snapshots: Vec<SchedulerLoadSnapshot>) {
        if !snapshots
            .iter()
            .any(|snapshot| snapshot.worker.worker_id == self.blocked_worker_id)
        {
            return;
        }

        self.entered.send(()).unwrap();
        let (released, ready) = &*self.release;
        let mut released = released.lock().unwrap();
        while !*released {
            released = ready.wait(released).unwrap();
        }
    }

    fn observe_load(&self, _: &WorkerWithDpRank, _: &str, _: LocalWorkerLoad) {}
}

fn make_recording_sequences(
    workers: HashMap<u64, (u32, u32)>,
) -> (
    ActiveSequencesMultiWorker<RecordingPublisher>,
    Arc<RecordingPublisherState>,
) {
    let state = Arc::new(RecordingPublisherState::default());
    let sequences = ActiveSequencesMultiWorker::new(
        RecordingPublisher {
            state: Arc::clone(&state),
        },
        4,
        workers,
        true,
        0,
        "test",
    );
    (sequences, state)
}

fn make_recording_sequences_without_replica_sync(
    workers: HashMap<u64, (u32, u32)>,
) -> (
    ActiveSequencesMultiWorker<RecordingPublisher>,
    Arc<RecordingPublisherState>,
) {
    let state = Arc::new(RecordingPublisherState::default());
    let sequences = ActiveSequencesMultiWorker::new(
        RecordingPublisher {
            state: Arc::clone(&state),
        },
        4,
        workers,
        false,
        0,
        "test",
    );
    (sequences, state)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObservedReplicaLeaseEvent {
    Admitted(SchedulerBookingDescriptor),
    Progressed(SchedulerBookingDescriptor),
    Completed(SchedulerBookingDescriptor),
}

#[derive(Default)]
struct RecordingReplicaLeaseObserver {
    events: Mutex<Vec<ObservedReplicaLeaseEvent>>,
}

impl ReplicaRequestLeaseObserver for RecordingReplicaLeaseObserver {
    fn admitted(&self, booking: SchedulerBookingDescriptor) {
        self.events
            .lock()
            .unwrap()
            .push(ObservedReplicaLeaseEvent::Admitted(booking));
    }

    fn progressed(&self, booking: &SchedulerBookingDescriptor) {
        self.events
            .lock()
            .unwrap()
            .push(ObservedReplicaLeaseEvent::Progressed(booking.clone()));
    }

    fn completed(&self, booking: &SchedulerBookingDescriptor) {
        self.events
            .lock()
            .unwrap()
            .push(ObservedReplicaLeaseEvent::Completed(booking.clone()));
    }
}

#[test]
fn replica_lifecycle_uses_one_local_attempt_generation() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let observer = Arc::new(RecordingReplicaLeaseObserver::default());
    assert!(sequences.set_replica_request_lease_observer(observer.clone()));

    sequences.apply_replica_batch(vec![
        replica_add("req-1", worker, vec![1, 2, 3]),
        replica_mark("req-1", worker),
        replica_free("req-1", worker),
    ]);

    let events = observer.events.lock().unwrap();
    assert_eq!(events.len(), 3);
    let ObservedReplicaLeaseEvent::Admitted(admitted) = &events[0] else {
        panic!("first replica lease event must be admission");
    };
    assert_eq!(
        events[1],
        ObservedReplicaLeaseEvent::Progressed(admitted.clone())
    );
    assert_eq!(
        events[2],
        ObservedReplicaLeaseEvent::Completed(admitted.clone())
    );
}

#[test]
fn worker_topology_observes_registered_and_removed_workers() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 2))]));
    assert_eq!(
        *state.registered.lock().unwrap(),
        vec![WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(1, 1)]
    );

    state.clear();
    sequences
        .register_worker(WorkerDpRange::new(2, 0, 1))
        .unwrap();
    assert_eq!(
        *state.registered.lock().unwrap(),
        vec![WorkerWithDpRank::new(2, 0)]
    );

    state.clear();
    sequences.unregister_worker(1).unwrap();
    assert_eq!(
        *state.removed.lock().unwrap(),
        vec![WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(1, 1)]
    );
}

fn replica_add(
    request_id: impl Into<String>,
    worker: WorkerWithDpRank,
    token_sequence: Vec<SequenceHash>,
) -> ActiveSequenceEvent {
    ActiveSequenceEvent {
        request_id: request_id.into(),
        worker,
        data: ActiveSequenceEventData::AddRequest {
            token_sequence: Some(token_sequence),
            track_prefill_tokens: true,
            expected_output_tokens: None,
            prefill_load_hint: tracking_hint(12),
        },
        router_id: 99,
        origin: Default::default(),
    }
}

fn replica_free(
    request_id: impl Into<String>,
    payload_worker: WorkerWithDpRank,
) -> ActiveSequenceEvent {
    ActiveSequenceEvent {
        request_id: request_id.into(),
        worker: payload_worker,
        data: ActiveSequenceEventData::Free,
        router_id: 99,
        origin: Default::default(),
    }
}

fn replica_mark(
    request_id: impl Into<String>,
    payload_worker: WorkerWithDpRank,
) -> ActiveSequenceEvent {
    ActiveSequenceEvent {
        request_id: request_id.into(),
        worker: payload_worker,
        data: ActiveSequenceEventData::MarkPrefillCompleted,
        router_id: 99,
        origin: Default::default(),
    }
}

fn local_sequence_request(request_id: &str, worker: WorkerWithDpRank) -> SequenceRequest {
    SequenceRequest {
        request_id: request_id.to_string(),
        token_sequence: Some(vec![1, 2, 3]),
        track_prefill_tokens: true,
        expected_output_tokens: None,
        prefill_load_hint: tracking_hint(12),
        worker,
    }
}

#[test]
fn active_sequence_publish_enqueues_lifecycle_in_order() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "ordered".to_string();

    sequences
        .add_request(local_sequence_request(&request_id, worker), Instant::now())
        .unwrap();
    sequences
        .mark_prefill_completed(&request_id, Instant::now())
        .unwrap();
    sequences.publish_prefill_completed(&request_id);
    sequences.free(&request_id, Instant::now()).unwrap();

    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [
            ActiveSequenceEventData::AddRequest { .. },
            ActiveSequenceEventData::MarkPrefillCompleted,
            ActiveSequenceEventData::Free,
        ]
    ));
}

#[test]
fn active_sequence_publish_skips_enqueue_when_replica_sync_disabled() {
    let state = Arc::new(RecordingPublisherState::default());
    let sequences = ActiveSequencesMultiWorker::new(
        RecordingPublisher {
            state: Arc::clone(&state),
        },
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        false,
        0,
        "test",
    );
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "disabled".to_string();

    sequences
        .add_request(local_sequence_request(&request_id, worker), Instant::now())
        .unwrap();
    sequences
        .mark_prefill_completed(&request_id, Instant::now())
        .unwrap();
    sequences.publish_prefill_completed(&request_id);
    sequences.free(&request_id, Instant::now()).unwrap();

    assert!(state.events.lock().unwrap().is_empty());
}

#[test]
fn duplicate_local_lifecycle_mutations_are_quiet_noops() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "quiet".to_string();
    let now = Instant::now();

    sequences
        .add_request(local_sequence_request(&request_id, worker), now)
        .unwrap();
    assert_eq!(
        sequences.mark_prefill_completed(&request_id, now).unwrap(),
        LifecycleMutationOutcome::Applied
    );
    state.clear();

    assert_eq!(
        sequences.mark_prefill_completed(&request_id, now).unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert!(state.events.lock().unwrap().is_empty());
    assert!(state.single_loads.lock().unwrap().is_empty());
    assert!(state.observations.lock().unwrap().is_empty());

    sequences.publish_prefill_completed(&request_id);
    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [ActiveSequenceEventData::MarkPrefillCompleted]
    ));
    assert!(state.single_loads.lock().unwrap().is_empty());
    assert!(state.observations.lock().unwrap().is_empty());
    state.clear();

    assert_eq!(
        sequences.free(&request_id, now).unwrap(),
        LifecycleMutationOutcome::Applied
    );
    state.clear();
    assert_eq!(
        sequences.free(&request_id, now).unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert!(state.events.lock().unwrap().is_empty());
    assert!(state.single_loads.lock().unwrap().is_empty());
    assert!(state.observations.lock().unwrap().is_empty());
}

#[test]
fn free_if_worker_publishes_only_after_removing_the_booking() {
    let worker = WorkerWithDpRank::new(1, 0);
    let wrong_worker = WorkerWithDpRank::new(2, 0);
    let (sequences, state) = make_recording_sequences(HashMap::from([
        (worker.worker_id, (0, 1)),
        (wrong_worker.worker_id, (0, 1)),
    ]));
    let request_id = "targeted-free".to_string();
    let now = Instant::now();
    sequences
        .add_request(local_sequence_request(&request_id, worker), now)
        .unwrap();
    state.clear();

    assert_eq!(
        sequences
            .free_if_worker(&request_id, wrong_worker, now)
            .unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert!(state.events.lock().unwrap().is_empty());

    assert_eq!(
        sequences.free_if_worker(&request_id, worker, now).unwrap(),
        LifecycleMutationOutcome::Applied
    );
    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [ActiveSequenceEventData::Free]
    ));
}

#[test]
fn stale_attempt_cleanup_cannot_free_reused_request_id() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let request_id = "reused-request-id".to_string();
    let now = Instant::now();

    let first_attempt = sequences
        .add_request_admitted(local_sequence_request(&request_id, worker), now)
        .unwrap();
    assert_eq!(
        sequences
            .free_if_booking(&request_id, worker, first_attempt, now)
            .unwrap(),
        LifecycleMutationOutcome::Applied
    );

    let replacement_attempt = sequences
        .add_request_admitted(local_sequence_request(&request_id, worker), now)
        .unwrap();
    assert_ne!(first_attempt, replacement_attempt);
    state.clear();
    assert_eq!(
        sequences
            .mark_prefill_completed_if_booking(&request_id, worker, first_attempt, now)
            .unwrap(),
        PrefillCompletion::Unchanged
    );
    assert_eq!(
        sequences
            .add_output_blocks_if_booking(&request_id, worker, first_attempt, 3, None)
            .unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert_eq!(
        sequences
            .free_if_booking(&request_id, worker, first_attempt, now)
            .unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert_eq!(sequences.request_worker(&request_id), Some(worker));
    assert!(state.events.lock().unwrap().is_empty());

    assert_eq!(
        sequences
            .mark_prefill_completed_if_booking(&request_id, worker, replacement_attempt, now)
            .unwrap(),
        PrefillCompletion::LoadReleased
    );
    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [ActiveSequenceEventData::MarkPrefillCompleted]
    ));

    assert_eq!(
        sequences
            .free_if_booking(&request_id, worker, replacement_attempt, now)
            .unwrap(),
        LifecycleMutationOutcome::Applied
    );
    assert_eq!(sequences.request_worker(&request_id), None);
}

#[test]
fn attempt_expiry_is_local_and_fenced_from_replacement_state() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let request_id = "locally-expired-request".to_string();
    let now = Instant::now();

    let expired_attempt = sequences
        .add_request_admitted(local_sequence_request(&request_id, worker), now)
        .unwrap();
    state.clear();
    assert_eq!(
        sequences
            .expire_if_booking(&request_id, worker, expired_attempt, now)
            .unwrap(),
        LifecycleMutationOutcome::Applied
    );
    assert_eq!(sequences.request_worker(&request_id), None);
    assert!(state.events.lock().unwrap().is_empty());

    let replacement_attempt = sequences
        .add_request_admitted(local_sequence_request(&request_id, worker), now)
        .unwrap();
    state.clear();
    assert_eq!(
        sequences
            .expire_if_booking(&request_id, worker, expired_attempt, now)
            .unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert_eq!(sequences.request_worker(&request_id), Some(worker));
    assert!(state.events.lock().unwrap().is_empty());

    assert_eq!(
        sequences
            .free_if_booking(&request_id, worker, replacement_attempt, now)
            .unwrap(),
        LifecycleMutationOutcome::Applied
    );
    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [ActiveSequenceEventData::Free]
    ));
}

#[test]
fn remote_mark_is_accepted_without_router_replica_sync() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) =
        make_recording_sequences_without_replica_sync(HashMap::from([(1, (0, 1))]));
    let request_id = "worker-mark".to_string();
    sequences
        .add_request(local_sequence_request(&request_id, worker), Instant::now())
        .unwrap();
    publisher.clear();

    let mut remote_free = replica_free(&request_id, worker);
    remote_free.router_id = 99;
    sequences.apply_replica_batch(vec![remote_free]);
    assert_eq!(sequences.active_tokens(Instant::now())[&worker], 12);
    assert_eq!(sequences.remote_state_update_count(), 0);

    // A shipped worker's mark: no origin field, and its own id as `router_id`.
    let mut remote_mark = replica_mark(&request_id, worker);
    remote_mark.router_id = worker.worker_id;
    sequences.apply_replica_batch(vec![remote_mark]);
    assert_eq!(sequences.active_tokens(Instant::now())[&worker], 0);
    assert_eq!(sequences.remote_state_update_count(), 1);
    assert!(publisher.load_batches().is_empty());
}

#[test]
fn local_sequence_lifecycle_publishes_concrete_scheduler_snapshots() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "scheduler-load".to_string();

    sequences
        .add_request(local_sequence_request(&request_id, worker), Instant::now())
        .unwrap();
    sequences.free(&request_id, Instant::now()).unwrap();

    let loads = state.single_loads.lock().unwrap();
    assert_eq!(loads.len(), 2);
    assert_eq!(loads[0].worker, worker);
    assert!(loads[0].active_decode_blocks > 0);
    assert_eq!(loads[1].worker, worker);
    assert_eq!(loads[1].active_decode_blocks, 0);
    assert_eq!(loads[1].active_prefill_tokens, 0);
}

#[test]
fn output_blocks_observe_load_once_without_publishing_or_replication() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "output".to_string();

    let attempt_id = sequences
        .add_request_admitted(local_sequence_request(&request_id, worker), Instant::now())
        .unwrap();
    state.clear();

    assert_eq!(
        sequences
            .add_output_blocks_if_booking(&request_id, worker, attempt_id, 0, Some(0.0))
            .unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert!(state.observations.lock().unwrap().is_empty());
    assert_eq!(sequences.active_blocks().get(&worker), Some(&3));
    assert_eq!(
        sequences
            .add_output_blocks_if_booking(&request_id, worker, attempt_id, 5, Some(0.5))
            .unwrap(),
        LifecycleMutationOutcome::Applied
    );

    assert!(state.events.lock().unwrap().is_empty());
    assert!(state.single_loads.lock().unwrap().is_empty());
    let observations = state.observations.lock().unwrap();
    assert_eq!(observations.len(), 1);
    assert_eq!(observations[0].0, worker);
    assert_eq!(observations[0].1.active_blocks, 4);
    assert_eq!(sequences.active_blocks().get(&worker), Some(&4));
    assert!(state.load_batches.lock().unwrap().is_empty());
    drop(observations);

    state.clear();
    sequences.add_output_block(&request_id, None).unwrap();

    assert!(state.events.lock().unwrap().is_empty());
    assert!(state.single_loads.lock().unwrap().is_empty());
    let observations = state.observations.lock().unwrap();
    assert_eq!(observations.len(), 1);
    assert_eq!(observations[0].0, worker);
    assert_eq!(observations[0].1.active_blocks, 5);
    assert_eq!(sequences.active_blocks().get(&worker), Some(&5));
    assert!(state.load_batches.lock().unwrap().is_empty());
}

#[test]
fn active_sequence_publish_failure_logs_are_aggregated() {
    let limiter = SequencePublishFailureLogLimiter::default();
    let now = Instant::now();

    assert_eq!(limiter.record_full(now), Some(1));
    assert_eq!(limiter.record_full(now + Duration::from_secs(1)), None);
    assert_eq!(
        limiter.record_full(now + SEQUENCE_PUBLISH_FAILURE_LOG_INTERVAL),
        Some(2)
    );

    assert_eq!(limiter.record_unexpected_closed(now), Some(1));
    assert_eq!(
        limiter.record_unexpected_closed(now + Duration::from_secs(1)),
        None
    );
    assert_eq!(
        limiter.record_unexpected_closed(
            now + SEQUENCE_PUBLISH_FAILURE_LOG_INTERVAL + Duration::from_secs(1)
        ),
        Some(2)
    );

    assert!(limiter.record_shutdown_closed());
    assert!(!limiter.record_shutdown_closed());
}

#[tokio::test]
async fn same_id_conflicts_across_workers() {
    let sequences = make_multi_sequences();
    let decay_now = Instant::now();
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);

    let req = |worker| SequenceRequest {
        request_id: "req-1".to_string(),
        token_sequence: Some(vec![1, 2, 3]),
        track_prefill_tokens: false,
        expected_output_tokens: None,
        prefill_load_hint: None,
        worker,
    };

    sequences.add_request(req(worker_a), decay_now).unwrap();
    let err = sequences
        .add_request(req(worker_b), decay_now)
        .expect_err("a request ID already booked on another worker must conflict");
    assert!(
        matches!(err, SequenceError::DuplicateRequest { .. }),
        "expected DuplicateRequest, got {err:?}"
    );
    assert_eq!(active_request_count(&sequences, worker_a), 1);
    assert_eq!(active_request_count(&sequences, worker_b), 0);
    assert_eq!(sequences.request_worker("req-1"), Some(worker_a));
}

#[tokio::test]
async fn worker_targeted_cleanup_ignores_a_different_owner() {
    let sequences = make_multi_sequences();
    let decay_now = Instant::now();
    let booked_worker = WorkerWithDpRank::new(2, 0);

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-1".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker: booked_worker,
            },
            decay_now,
        )
        .unwrap();

    sequences
        .free_if_worker(&"req-1".to_string(), WorkerWithDpRank::new(1, 0), decay_now)
        .unwrap();

    assert_eq!(active_request_count(&sequences, booked_worker), 1);
    assert_eq!(sequences.request_worker("req-1"), Some(booked_worker));
}

#[test]
fn free_nonanchor_modeled_prefill_applies_anchor_credit() {
    let sequences = make_sequences();
    let worker = WorkerWithDpRank::new(1, 0);
    let start = Instant::now();
    let later = "later".to_string();

    sequences
        .add_request(
            SequenceRequest {
                request_id: "oldest".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: modeled_hint(100, 10),
                worker,
            },
            start,
        )
        .unwrap();
    sequences
        .add_request(
            SequenceRequest {
                request_id: later.clone(),
                token_sequence: Some(vec![4, 5, 6]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: modeled_hint(40, 4),
                worker,
            },
            start,
        )
        .unwrap();

    let completion_time = start + Duration::from_secs(5);
    assert_eq!(
        sequences
            .active_tokens(completion_time)
            .get(&worker)
            .copied(),
        Some(90)
    );

    sequences.free(&later, completion_time).unwrap();
    assert_eq!(active_request_count(&sequences, worker), 1);

    assert_eq!(
        sequences
            .active_tokens(completion_time)
            .get(&worker)
            .copied(),
        Some(90)
    );
}

#[test]
fn reprojection_refuses_once_a_rank_is_added_or_removed() {
    let sequences = make_multi_sequences();
    let worker = WorkerWithDpRank::new(1, 0);
    let now = Instant::now();
    let mut projections = FxHashMap::default();
    let version = sequences.project_worker_loads_into(None, now, &mut projections, None);
    let reproject = |projections: &mut FxHashMap<_, _>| {
        sequences.reproject_worker_loads(None, now, &[worker], version, projections, None)
    };

    // A booking changes the rank's load, not the set of ranks.
    sequences
        .add_request(
            SequenceRequest {
                request_id: "req".to_string(),
                token_sequence: Some(vec![1, 2]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            },
            now,
        )
        .unwrap();
    assert!(reproject(&mut projections));
    assert_eq!(projections[&worker].active_requests, 1);

    sequences
        .register_worker(WorkerDpRange::new(3, 0, 1))
        .unwrap();
    assert!(!reproject(&mut projections));
    // Removing it again does not bring the projected set of ranks back.
    sequences.unregister_worker(3).unwrap();
    assert!(!reproject(&mut projections));
}

#[test]
fn block_membership_index_matches_naive_loads_with_output_blocks_and_prefill_updates() {
    let sequences = make_multi_sequences();
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);
    let decay_now = Instant::now();

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-a".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: tracking_hint(12),
                worker: worker_a,
            },
            decay_now,
        )
        .unwrap();
    sequences
        .add_output_block(&"req-a".to_string(), Some(0.5))
        .unwrap();
    sequences
        .mark_prefill_completed(&"req-a".to_string(), decay_now)
        .unwrap();

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-b".to_string(),
                token_sequence: Some(vec![1, 2, 4]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: tracking_hint(12),
                worker: worker_b,
            },
            decay_now,
        )
        .unwrap();

    let prompt = vec![1, 2, 3, 5];
    let mut deltas = FxHashMap::default();
    deltas.insert(worker_a, 8);
    deltas.insert(worker_b, 12);
    let prefill_token_deltas = PrefillTokenDeltas::new(16, deltas);
    let expected =
        naive_potential_loads(&sequences, Some(&prompt), &prefill_token_deltas, decay_now);

    let actual = sequences.potential_blocks_and_tokens_at::<false>(
        Some(&prompt),
        &prefill_token_deltas,
        decay_now,
    );
    let projections = sequences.project_worker_loads(Some(&prompt), decay_now);

    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1, expected.1);
    assert_eq!(
        projections.get(&worker_a).copied(),
        Some(WorkerLoadProjection {
            active_prefill_tokens: 0,
            active_decode_blocks: 2,
            active_requests: 1,
            additional_active_blocks: 1,
        })
    );
    assert_eq!(
        projections.get(&worker_b).copied(),
        Some(WorkerLoadProjection {
            active_prefill_tokens: 12,
            active_decode_blocks: 3,
            active_requests: 1,
            additional_active_blocks: 2,
        })
    );
}

#[test]
fn potential_blocks_use_prefix_membership_not_set_membership() {
    let sequences = make_sequences();
    let worker = WorkerWithDpRank::new(1, 0);
    let decay_now = Instant::now();

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-a".to_string(),
                token_sequence: Some(vec![1, 2, 4, 5]),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            },
            decay_now,
        )
        .unwrap();

    let (potential_blocks, _, _) = sequences.potential_blocks_and_tokens_at::<false>(
        Some(&[1, 2, 3, 5]),
        &PrefillTokenDeltas::none(),
        decay_now,
    );

    assert_eq!(potential_blocks.get(&worker).copied(), Some(6));
}

#[test]
fn unit_block_size_repeated_tokens_preserve_membership_and_trim() {
    let sequences = make_multi_sequences_with_block_size(1);
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);
    let decay_now = Instant::now();
    let prompt_a = seq_hashes_for_tokens_with_block_size(&[7_u32, 7, 7], 1, None);
    let prompt_b = seq_hashes_for_tokens_with_block_size(&[7_u32, 7, 8], 1, None);

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-a".to_string(),
                token_sequence: Some(prompt_a.clone()),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker: worker_a,
            },
            decay_now,
        )
        .unwrap();
    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-b".to_string(),
                token_sequence: Some(prompt_b.clone()),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker: worker_b,
            },
            decay_now,
        )
        .unwrap();

    let expected = naive_potential_loads(
        &sequences,
        Some(&prompt_b),
        &PrefillTokenDeltas::none(),
        decay_now,
    );
    let actual = sequences.potential_blocks_and_tokens_at::<false>(
        Some(&prompt_b),
        &PrefillTokenDeltas::none(),
        decay_now,
    );
    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1, expected.1);
    assert_eq!(actual.0.get(&worker_a).copied(), Some(4));
    assert_eq!(actual.0.get(&worker_b).copied(), Some(3));

    sequences.free(&"req-b".to_string(), decay_now).unwrap();

    let expected_after_free = naive_potential_loads(
        &sequences,
        Some(&prompt_b),
        &PrefillTokenDeltas::none(),
        decay_now,
    );
    let actual_after_free = sequences.potential_blocks_and_tokens_at::<false>(
        Some(&prompt_b),
        &PrefillTokenDeltas::none(),
        decay_now,
    );
    assert_eq!(actual_after_free.0, expected_after_free.0);
    assert_eq!(actual_after_free.1, expected_after_free.1);
    assert_eq!(actual_after_free.0.get(&worker_a).copied(), Some(4));
    assert_eq!(actual_after_free.0.get(&worker_b).copied(), Some(3));

    sequences.free(&"req-a".to_string(), decay_now).unwrap();
    sequences.assert_completely_drained(decay_now);
}

#[tokio::test(start_paused = true)]
async fn force_expiry_clears_block_membership_index() {
    let sequences = make_multi_sequences();
    let worker = WorkerWithDpRank::new(1, 0);

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-1".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: tracking_hint(12),
                worker,
            },
            Instant::now(),
        )
        .unwrap();

    tokio::time::advance(Duration::from_secs(331)).await;
    sequences.force_expire_requests_across_all_workers();

    assert!(sequences.request_index.is_empty());
    assert!(sequences.prompt_registry.is_block_index_empty());
    assert_eq!(sequences.active_blocks().get(&worker).copied(), Some(0));
    assert_eq!(active_request_count(&sequences, worker), 0);
}

#[tokio::test(start_paused = true)]
async fn oldest_request_age_is_that_of_the_oldest_request_left() {
    // A fixed expiry above the 250 s below, whatever the environment sets.
    let sequences = ActiveSequencesMultiWorker::new_with_options(
        NoopSequencePublisher,
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        false,
        0,
        "test",
        SequenceTrackerOptions {
            replica_worker_policy: ReplicaWorkerPolicy::LazyRegister,
            expiry_duration: Some(Duration::from_secs(300)),
        },
    );
    let worker = WorkerWithDpRank::new(1, 0);
    assert_eq!(sequences.oldest_request_age(worker, Instant::now()), None);

    for (request_id, admitted_after) in [("freed", 0), ("oldest-left", 100), ("newest", 100)] {
        tokio::time::advance(Duration::from_secs(admitted_after)).await;
        sequences
            .add_request(
                unloaded_sequence_request(request_id, worker),
                Instant::now(),
            )
            .unwrap();
    }
    sequences
        .free(&"freed".to_string(), Instant::now())
        .unwrap();

    // Not the freed request's age (250 s), and not the newest request's (50 s).
    tokio::time::advance(Duration::from_secs(50)).await;
    assert_eq!(
        sequences.oldest_request_age(worker, Instant::now()),
        Some(Duration::from_secs(150))
    );
    // The expiry scans on the two later adds removed nothing, and a free is not an expiry.
    assert_eq!(sequences.expired_requests(), 0);
}

#[tokio::test(start_paused = true)]
async fn every_expiry_path_counts_the_requests_it_removes() {
    type Sequences = ActiveSequencesMultiWorker<RecordingPublisher>;
    type Expire = fn(&Sequences, WorkerWithDpRank);
    let worker = WorkerWithDpRank::new(1, 0);
    let paths: [(&str, Expire); 3] = [
        ("sweep", |sequences, _| {
            sequences.force_expire_requests_across_all_workers()
        }),
        ("local add", |sequences, worker| {
            sequences
                .add_request(unloaded_sequence_request("next", worker), Instant::now())
                .unwrap();
        }),
        ("replica add", |sequences, worker| {
            sequences.apply_replica_batch(vec![replica_add("next", worker, vec![1, 2, 3])])
        }),
    ];
    for (path, expire) in paths {
        let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
        sequences
            .add_request(
                unloaded_sequence_request("never-freed", worker),
                Instant::now(),
            )
            .unwrap();
        // Past the expiry the tracker was built with, and past its 30 s check interval.
        tokio::time::advance(active_request_expiry_duration() + Duration::from_secs(31)).await;

        expire(&sequences, worker);

        assert_eq!(sequences.expired_requests(), 1, "{path}");
        assert_eq!(sequences.request_worker("never-freed"), None, "{path}");
    }
}

#[tokio::test(start_paused = true)]
async fn disabled_expiry_requires_explicit_cleanup_for_all_workers() {
    let sequences = ActiveSequencesMultiWorker::new_without_expiry(
        NoopSequencePublisher,
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        false,
        0,
        "test",
    );
    let initial_worker = WorkerWithDpRank::new(1, 0);
    let dynamic_worker = WorkerWithDpRank::new(2, 0);
    sequences
        .register_worker(WorkerDpRange::new(2, 0, 1))
        .unwrap();

    for (request_id, token_sequence, worker) in [
        ("initial", vec![1, 2], initial_worker),
        ("dynamic", vec![3], dynamic_worker),
    ] {
        sequences
            .add_request(
                SequenceRequest {
                    request_id: request_id.to_string(),
                    token_sequence: Some(token_sequence),
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: tracking_hint(4),
                    worker,
                },
                Instant::now(),
            )
            .unwrap();
    }

    tokio::time::advance(Duration::from_secs(331)).await;
    sequences.force_expire_requests_across_all_workers();

    assert_eq!(active_request_count(&sequences, initial_worker), 1);
    assert_eq!(active_request_count(&sequences, dynamic_worker), 1);
    assert_eq!(sequences.active_blocks().get(&initial_worker), Some(&2));
    assert_eq!(sequences.active_blocks().get(&dynamic_worker), Some(&1));

    let now = Instant::now();
    sequences.free(&"initial".to_string(), now).unwrap();
    sequences.free(&"dynamic".to_string(), now).unwrap();
    sequences.assert_completely_drained(now);
}

#[tokio::test(start_paused = true)]
async fn expiry_then_immediate_readd_preserves_block_membership() {
    let sequences = make_sequences();
    let worker = WorkerWithDpRank::new(1, 0);

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-1".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: tracking_hint(12),
                worker,
            },
            Instant::now(),
        )
        .unwrap();

    tokio::time::advance(Duration::from_secs(331)).await;

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-2".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: tracking_hint(12),
                worker,
            },
            Instant::now(),
        )
        .unwrap();

    assert!(!sequences.prompt_registry.is_block_index_empty());
    assert_eq!(sequences.active_blocks().get(&worker).copied(), Some(3));

    let expected = naive_potential_loads(
        &sequences,
        Some(&[1, 2, 3]),
        &PrefillTokenDeltas::none(),
        Instant::now(),
    );
    let actual = sequences.potential_blocks_and_tokens_at::<false>(
        Some(&[1, 2, 3]),
        &PrefillTokenDeltas::none(),
        Instant::now(),
    );
    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1, expected.1);
}

#[tokio::test(start_paused = true)]
async fn replica_sync_coalesces_latest_load_wake_and_cleanup() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let subscriber = VecSubscriber {
        events: VecDeque::from(vec![
            Ok(replica_add("req-1", worker, vec![1, 2, 3])),
            Ok(replica_add("req-2", worker, vec![4, 5, 6])),
            Ok(replica_mark("req-2", worker)),
            Ok(replica_free("req-1", worker)),
        ]),
    };

    sequences
        .run_replica_sync(subscriber, CancellationToken::new())
        .await
        .unwrap();

    let batches = publisher.load_batches();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 1);
    assert_eq!(batches[0][0].worker, worker);
    assert_eq!(batches[0][0].active_decode_blocks, 3);
    assert_eq!(batches[0][0].active_prefill_tokens, 0);
    assert_eq!(sequences.remote_state_update_count(), 1);
    assert_eq!(sequences.prompt_registry.cleanup_attempts(), 1);
    assert_eq!(sequences.request_index.worker_for("req-2"), Some(worker));
    assert_eq!(sequences.request_index.worker_for("req-1"), None);
    assert_eq!(
        sequences.active_request_counts().get(&worker).copied(),
        Some(1)
    );
}

#[test]
fn replica_batches_apply_concurrently_to_independent_workers() {
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);
    let (entered_tx, entered_rx) = std_mpsc::channel();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let sequences = Arc::new(ActiveSequencesMultiWorker::new(
        BlockingPublisher {
            blocked_worker_id: worker_a.worker_id,
            entered: entered_tx,
            release: Arc::clone(&release),
        },
        4,
        HashMap::from([(1, (0, 1)), (2, (0, 1))]),
        true,
        0,
        "test",
    ));

    let source_a = {
        let sequences = Arc::clone(&sequences);
        std::thread::spawn(move || {
            sequences.apply_replica_batch(vec![replica_add("source-a", worker_a, vec![1, 2, 3])]);
        })
    };
    entered_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("source A should block inside tracker batch flush");

    let (source_b_done_tx, source_b_done_rx) = std_mpsc::channel();
    let source_b = {
        let sequences = Arc::clone(&sequences);
        std::thread::spawn(move || {
            sequences.apply_replica_batch(vec![replica_add("source-b", worker_b, vec![4, 5, 6])]);
            source_b_done_tx.send(()).unwrap();
        })
    };
    let source_b_completed = source_b_done_rx
        .recv_timeout(Duration::from_secs(1))
        .is_ok();

    let (released, ready) = &*release;
    *released.lock().unwrap() = true;
    ready.notify_all();
    source_a.join().unwrap();
    source_b.join().unwrap();

    assert!(
        source_b_completed,
        "source B should apply while source A remains blocked"
    );
    assert_eq!(
        sequences.request_index.worker_for("source-a"),
        Some(worker_a)
    );
    assert_eq!(
        sequences.request_index.worker_for("source-b"),
        Some(worker_b)
    );
}

#[tokio::test]
async fn replica_sync_mark_only_batch_does_not_publish_load() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));

    sequences
        .run_replica_sync(
            VecSubscriber {
                events: VecDeque::from(vec![Ok(replica_add("req-1", worker, vec![1, 2, 3]))]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    publisher.clear();
    let wake_count_before = sequences.remote_state_update_count();
    sequences
        .run_replica_sync(
            VecSubscriber {
                events: VecDeque::from(vec![
                    Ok(replica_mark("req-1", worker)),
                    Ok(replica_mark("req-1", worker)),
                ]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert!(publisher.load_batches().is_empty());
    assert_eq!(sequences.remote_state_update_count(), wake_count_before + 1);
}

fn unloaded_sequence_request(request_id: &str, worker: WorkerWithDpRank) -> SequenceRequest {
    SequenceRequest {
        track_prefill_tokens: false,
        prefill_load_hint: None,
        ..local_sequence_request(request_id, worker)
    }
}

fn last_observed_load(
    state: &RecordingPublisherState,
    worker: WorkerWithDpRank,
) -> Option<LocalWorkerLoad> {
    state
        .observations
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|(observed, _)| *observed == worker)
        .map(|(_, load)| *load)
}

#[test]
fn observed_load_counts_requests_per_dp_rank_and_phase() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 2))]));
    let rank_0 = WorkerWithDpRank::new(1, 0);
    let rank_1 = WorkerWithDpRank::new(1, 1);
    let now = Instant::now();

    for (request_id, worker) in [("decoding", rank_0), ("queued", rank_0), ("other", rank_1)] {
        sequences
            .add_request(local_sequence_request(request_id, worker), now)
            .unwrap();
    }
    sequences
        .mark_prefill_completed(&"decoding".to_string(), now)
        .unwrap();

    let rank_0_load = last_observed_load(&state, rank_0).unwrap();
    assert_eq!(
        (rank_0_load.active_requests, rank_0_load.prefill_requests),
        (2, 1)
    );
    let rank_1_load = last_observed_load(&state, rank_1).unwrap();
    assert_eq!(
        (rank_1_load.active_requests, rank_1_load.prefill_requests),
        (1, 1)
    );

    sequences.free(&"other".to_string(), now).unwrap();
    assert_eq!(
        last_observed_load(&state, rank_1),
        Some(LocalWorkerLoad::default())
    );
}

#[test]
fn phase_only_prefill_completion_publishes_event_without_publishing_load() {
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let now = Instant::now();
    sequences
        .add_request(unloaded_sequence_request("local", worker), now)
        .unwrap();
    let attempt_id = sequences
        .add_request_admitted(unloaded_sequence_request("booked", worker), now)
        .unwrap();
    state.clear();

    assert_eq!(
        sequences
            .mark_prefill_completed(&"local".to_string(), now)
            .unwrap(),
        LifecycleMutationOutcome::NoChange
    );
    assert_eq!(
        sequences
            .mark_prefill_completed_if_booking(&"booked".to_string(), worker, attempt_id, now)
            .unwrap(),
        PrefillCompletion::PhaseChanged
    );

    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [ActiveSequenceEventData::MarkPrefillCompleted]
    ));
    assert!(state.single_loads.lock().unwrap().is_empty());
    let prefill_counts: Vec<_> = state
        .observations
        .lock()
        .unwrap()
        .iter()
        .map(|(_, load)| (load.active_requests, load.prefill_requests))
        .collect();
    assert_eq!(prefill_counts, vec![(2, 1), (2, 0)]);
}

#[test]
fn peer_moves_phase_only_booking_completion_to_decode() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (origin, origin_state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let peer_state = Arc::new(RecordingPublisherState::default());
    let peer = ActiveSequencesMultiWorker::new(
        RecordingPublisher {
            state: Arc::clone(&peer_state),
        },
        4,
        HashMap::from([(1, (0, 1))]),
        true,
        1,
        "test",
    );
    let forward_to_peer = || {
        let events = std::mem::take(&mut *origin_state.published.lock().unwrap());
        peer.apply_replica_batch(events);
        let load = last_observed_load(&peer_state, worker).unwrap();
        (load.active_requests, load.prefill_requests)
    };
    let now = Instant::now();

    let attempt_id = origin
        .add_request_admitted(unloaded_sequence_request("req-1", worker), now)
        .unwrap();
    assert_eq!(forward_to_peer(), (1, 1));

    assert_eq!(
        origin
            .mark_prefill_completed_if_booking(&"req-1".to_string(), worker, attempt_id, now)
            .unwrap(),
        PrefillCompletion::PhaseChanged
    );
    assert_eq!(forward_to_peer(), (1, 0));
}

#[test]
fn replica_phase_only_mark_observes_without_waking_scheduler() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let observer = Arc::new(RecordingReplicaLeaseObserver::default());
    assert!(sequences.set_replica_request_lease_observer(observer.clone()));
    let mut add = replica_add("req-1", worker, vec![1, 2, 3]);
    add.data = ActiveSequenceEventData::AddRequest {
        token_sequence: Some(vec![1, 2, 3]),
        track_prefill_tokens: false,
        expected_output_tokens: None,
        prefill_load_hint: None,
    };
    sequences.apply_replica_batch(vec![add]);
    state.clear();
    let wake_count_before = sequences.remote_state_update_count();

    // The first mark changes the phase; the repeat is the owner's keepalive.
    sequences.apply_replica_batch(vec![replica_mark("req-1", worker)]);
    sequences.apply_replica_batch(vec![replica_mark("req-1", worker)]);

    assert!(state.load_batches().is_empty());
    assert_eq!(sequences.remote_state_update_count(), wake_count_before);
    let load = last_observed_load(&state, worker).unwrap();
    assert_eq!((load.active_requests, load.prefill_requests), (1, 0));
    let booking = sequences.request_booking("req-1").unwrap();
    assert_eq!(
        observer.events.lock().unwrap()[1..],
        [
            ObservedReplicaLeaseEvent::Progressed(booking.clone()),
            ObservedReplicaLeaseEvent::Progressed(booking),
        ]
    );

    // A peer's repeated mark for a booking this router made is not progress.
    let now = Instant::now();
    let attempt_id = sequences
        .add_request_admitted(local_sequence_request("local", worker), now)
        .unwrap();
    sequences
        .mark_prefill_completed_if_booking(&"local".to_string(), worker, attempt_id, now)
        .unwrap();
    sequences.apply_replica_batch(vec![replica_mark("local", worker)]);
    assert_eq!(observer.events.lock().unwrap().len(), 3);
}

fn is_prefill_completed(
    sequences: &ActiveSequencesMultiWorker<RecordingPublisher>,
    request_id: &str,
) -> bool {
    let worker = sequences.request_worker(request_id).unwrap();
    let table = sequences.workers.read();
    table.slots[table.index[&worker]]
        .sequences
        .read()
        .is_prefill_completed(&request_id.to_string())
}

#[test]
fn replica_mark_applies_only_to_a_mirror_of_its_router() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    sequences
        .add_request(local_sequence_request("local", worker), Instant::now())
        .unwrap();
    sequences.apply_replica_batch(vec![replica_add("mirrored", worker, vec![4, 5, 6])]);

    // Router 98 booked the same ids for its own requests; its marks are about those.
    let mut other_router_marks = vec![
        replica_mark("local", worker),
        replica_mark("mirrored", worker),
    ];
    for mark in &mut other_router_marks {
        mark.router_id = 98;
    }
    sequences.apply_replica_batch(other_router_marks);
    assert!(!is_prefill_completed(&sequences, "local"));
    assert!(!is_prefill_completed(&sequences, "mirrored"));

    // A worker's mark, and the mark of the router a mirror came from, still apply.
    sequences.apply_replica_batch(vec![
        from_worker(replica_mark("local", worker)),
        replica_mark("mirrored", worker),
    ]);
    assert!(is_prefill_completed(&sequences, "local"));
    assert!(is_prefill_completed(&sequences, "mirrored"));
}

#[test]
fn keepalive_publishes_mark_only_for_own_live_booking_past_prefill() {
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "req-1".to_string();
    let now = Instant::now();
    let (sequences, state) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let attempt_id = sequences
        .add_request_admitted(local_sequence_request(&request_id, worker), now)
        .unwrap();
    let booking = sequences.request_booking(&request_id).unwrap();
    sequences.apply_replica_batch(vec![
        replica_add("mirrored", worker, vec![4, 5, 6]),
        replica_mark("mirrored", worker),
    ]);
    let mirrored = sequences.request_booking("mirrored").unwrap();
    state.clear();

    // Still in prefill: the mark would move the request to decode on peers.
    sequences.publish_prefill_keepalive_if_booking(&booking);
    // Mirrored and past prefill: only the router that made a booking sends for it.
    sequences.publish_prefill_keepalive_if_booking(&mirrored);
    assert!(state.events.lock().unwrap().is_empty());

    sequences
        .mark_prefill_completed_if_booking(&request_id, worker, attempt_id, now)
        .unwrap();
    state.clear();
    sequences.publish_prefill_keepalive_if_booking(&booking);
    assert!(matches!(
        state.events.lock().unwrap().as_slice(),
        [ActiveSequenceEventData::MarkPrefillCompleted]
    ));

    sequences
        .free_if_booking(&request_id, worker, attempt_id, now)
        .unwrap();
    state.clear();
    sequences.publish_prefill_keepalive_if_booking(&booking);
    assert!(state.events.lock().unwrap().is_empty());
}

#[test]
fn replica_events_for_a_superseded_attempt_leave_the_new_booking() {
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "req-1".to_string();
    let now = Instant::now();
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    sequences.apply_replica_batch(vec![replica_add("req-1", worker, vec![1, 2, 3])]);
    let mirror = sequences.request_index.booking_for("req-1").unwrap();
    let mirror_booking = sequences.request_booking("req-1").unwrap();

    // After the replica task read `mirror`, the reaper expires it and a local
    // admission books the same id on the same worker.
    sequences
        .expire_if_booking(&request_id, worker, mirror.attempt_id, now)
        .unwrap();
    sequences
        .add_request(local_sequence_request("req-1", worker), now)
        .unwrap();
    let rebooked = sequences.request_index.booking_for("req-1");

    sequences.apply_prefill_completed(&mirror_booking, now, true, &mut Default::default());
    assert!(!is_prefill_completed(&sequences, "req-1"));
    sequences.free_replica_booking(&request_id, mirror, now, &mut Default::default());

    assert_eq!(sequences.request_index.booking_for("req-1"), rebooked);
    assert_eq!(sequences.active_request_counts()[&worker], 1);
    assert_eq!(sequences.active_blocks()[&worker], 3);
}

#[test]
fn worker_free_before_a_retry_add_drops_the_stale_mirror() {
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1)), (2, (0, 1))]));
    // The owner expired this booking without a `Free`, then retried on worker B.
    sequences.apply_replica_batch(vec![replica_add("req-1", worker_a, vec![1, 2, 3])]);

    // The retry finishes on B before its Add arrives here.
    sequences.apply_replica_batch(vec![from_worker(replica_free("req-1", worker_b))]);
    assert_eq!(sequences.request_worker("req-1"), Some(worker_a));
    sequences.apply_replica_batch(vec![replica_add("req-1", worker_b, vec![4, 5, 6])]);

    assert_eq!(sequences.request_worker("req-1"), None);
    assert_eq!(sequences.active_request_counts()[&worker_a], 0);
    assert_eq!(sequences.active_request_counts()[&worker_b], 0);
}

#[test]
fn worker_free_held_against_an_earlier_booking_does_not_skip_a_later_add() {
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1)), (2, (0, 1))]));
    // The request moved from A to B; the first attempt's worker `Free` arrives late.
    sequences.apply_replica_batch(vec![replica_add("req-1", worker_b, vec![1, 2, 3])]);
    sequences.apply_replica_batch(vec![from_worker(replica_free("req-1", worker_a))]);

    // B ends, and the request moves back to A.
    sequences.apply_replica_batch(vec![
        replica_free("req-1", worker_b),
        replica_add("req-1", worker_a, vec![4, 5, 6]),
    ]);

    assert_eq!(sequences.request_worker("req-1"), Some(worker_a));
    assert_eq!(sequences.active_request_counts()[&worker_a], 1);
}

#[test]
fn replica_add_replaces_only_a_mirror_from_the_same_router() {
    let worker_a = WorkerWithDpRank::new(1, 0);
    let worker_b = WorkerWithDpRank::new(2, 0);
    let (sequences, publisher) =
        make_recording_sequences(HashMap::from([(worker_a.worker_id, (0, 1))]));
    let observer = Arc::new(RecordingReplicaLeaseObserver::default());
    assert!(sequences.set_replica_request_lease_observer(observer.clone()));
    sequences.apply_replica_batch(vec![replica_add("req-1", worker_a, vec![1, 2, 3])]);
    let first = sequences.request_booking("req-1").unwrap();
    publisher.clear();
    let wake_count = sequences.remote_state_update_count();
    let cleanup_count = sequences.prompt_registry.cleanup_attempts();

    // Another router's Add for the same id is ignored without side effects.
    let mut other_router_add = replica_add("req-1", worker_b, vec![4, 5, 6]);
    other_router_add.router_id = 98;
    sequences.apply_replica_batch(vec![other_router_add]);

    assert_eq!(sequences.request_booking("req-1"), Some(first.clone()));
    assert_eq!(sequences.active_blocks()[&worker_a], 3);
    assert!(!sequences.active_blocks().contains_key(&worker_b));
    assert_eq!(sequences.num_workers(), 1);
    assert!(publisher.load_batches().is_empty());
    assert_eq!(sequences.remote_state_update_count(), wake_count);
    assert_eq!(sequences.prompt_registry.cleanup_attempts(), cleanup_count);

    // The same router's Add frees the stale mirror, then books the new attempt.
    sequences.apply_replica_batch(vec![replica_add("req-1", worker_b, vec![4, 5, 6])]);

    let second = sequences.request_booking("req-1").unwrap();
    assert_eq!(second.worker, worker_b);
    assert_eq!(sequences.active_blocks()[&worker_a], 0);
    assert_eq!(sequences.active_blocks()[&worker_b], 3);
    assert_eq!(
        *observer.events.lock().unwrap(),
        [
            ObservedReplicaLeaseEvent::Admitted(first.clone()),
            ObservedReplicaLeaseEvent::Completed(first),
            ObservedReplicaLeaseEvent::Admitted(second),
        ]
    );

    sequences.apply_replica_batch(vec![replica_free("req-1", worker_b)]);
    assert_eq!(sequences.request_booking("req-1"), None);
    assert_eq!(sequences.active_blocks()[&worker_b], 0);

    // A replica Add never displaces a local booking.
    sequences
        .add_request(local_sequence_request("local", worker_a), Instant::now())
        .unwrap();
    sequences.apply_replica_batch(vec![replica_add("local", worker_b, vec![7, 8, 9])]);
    assert_eq!(sequences.request_worker("local"), Some(worker_a));
    assert_eq!(sequences.active_blocks()[&worker_b], 0);
}

#[test]
fn replica_mark_rejects_stale_worker_without_side_effects() {
    let worker = WorkerWithDpRank::new(1, 0);
    let stale_worker = WorkerWithDpRank::new(2, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([
        (worker.worker_id, (0, 1)),
        (stale_worker.worker_id, (0, 1)),
    ]));
    sequences.apply_replica_batch(vec![replica_add("req-1", worker, vec![1, 2, 3])]);
    publisher.clear();
    let wake_count = sequences.remote_state_update_count();

    sequences.apply_replica_batch(vec![replica_mark("req-1", stale_worker)]);

    assert_eq!(sequences.active_tokens(Instant::now())[&worker], 12);
    assert!(publisher.load_batches().is_empty());
    assert_eq!(sequences.remote_state_update_count(), wake_count);
}

#[test]
fn replica_duplicate_free_applies_side_effects_once() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) =
        make_recording_sequences(HashMap::from([(worker.worker_id, (0, 1))]));
    sequences.apply_replica_batch(vec![replica_add("req-1", worker, vec![1, 2, 3])]);
    publisher.clear();
    let wake_count = sequences.remote_state_update_count();
    let cleanup_count = sequences.prompt_registry.cleanup_attempts();

    sequences.apply_replica_batch(vec![
        replica_free("req-1", worker),
        replica_free("req-1", worker),
    ]);

    let batches = publisher.load_batches();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 1);
    assert_eq!(sequences.remote_state_update_count(), wake_count + 1);
    assert_eq!(
        sequences.prompt_registry.cleanup_attempts(),
        cleanup_count + 1
    );
    assert_eq!(sequences.request_index.worker_for("req-1"), None);
}

fn from_worker(mut event: ActiveSequenceEvent) -> ActiveSequenceEvent {
    event.origin = crate::wire::ActiveSequenceEventOrigin::Worker;
    event
}

fn load_of(
    sequences: &ActiveSequencesMultiWorker<RecordingPublisher>,
    worker: WorkerWithDpRank,
) -> (usize, usize, usize) {
    let now = Instant::now();
    (
        sequences.active_request_counts()[&worker],
        sequences.active_blocks()[&worker],
        sequences.active_tokens(now)[&worker],
    )
}

#[test]
fn worker_events_before_admission_are_applied() {
    let worker = WorkerWithDpRank::new(1, 0);
    let other_worker = WorkerWithDpRank::new(2, 0);
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1)), (2, (0, 1))]));

    sequences.apply_replica_batch(vec![
        from_worker(replica_free("freed", worker)),
        from_worker(replica_mark("prefilled-then-freed", worker)),
        from_worker(replica_free("prefilled-then-freed", worker)),
        from_worker(replica_mark("prefilled", worker)),
        // Only a worker's own events, for its own requests, are held.
        replica_free("router-freed", worker),
        from_worker(replica_free("other-worker", other_worker)),
    ]);
    sequences.apply_replica_batch(vec![
        replica_add("freed", worker, vec![1, 2, 3]),
        replica_add("prefilled-then-freed", worker, vec![13, 14, 15]),
        replica_add("prefilled", worker, vec![4, 5, 6]),
        replica_add("router-freed", worker, vec![7, 8, 9]),
        replica_add("other-worker", worker, vec![10, 11, 12]),
    ]);

    assert_eq!(sequences.request_index.worker_for("freed"), None);
    assert_eq!(
        sequences.request_index.worker_for("prefilled-then-freed"),
        None
    );
    // "prefilled" books decoding; the other two book prefill load.
    assert_eq!(load_of(&sequences, worker), (3, 9, 24));
}

#[tokio::test(start_paused = true)]
async fn pending_worker_events_expire() {
    let worker = WorkerWithDpRank::new(1, 0);
    for event in [replica_free("stale", worker), replica_mark("stale", worker)] {
        let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
        sequences.apply_replica_batch(vec![from_worker(event)]);
        tokio::time::advance(Duration::from_secs(31)).await;
        sequences.apply_replica_batch(vec![replica_add("stale", worker, vec![1, 2, 3])]);

        assert_eq!(load_of(&sequences, worker), (1, 3, 12));
    }
}

#[tokio::test(start_paused = true)]
async fn replica_sync_free_rejects_stale_worker() {
    let worker = WorkerWithDpRank::new(1, 0);
    let wrong_payload_worker = WorkerWithDpRank::new(2, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([
        (1_u64, (0_u32, 1_u32)),
        (2_u64, (0_u32, 1_u32)),
    ]));
    let subscriber = VecSubscriber {
        events: VecDeque::from(vec![
            Ok(replica_add("req-1", worker, vec![1, 2, 3])),
            Ok(replica_free("req-1", wrong_payload_worker)),
        ]),
    };

    sequences
        .run_replica_sync(subscriber, CancellationToken::new())
        .await
        .unwrap();

    let batches = publisher.load_batches();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 1);
    assert_eq!(batches[0][0].worker, worker);
    assert_eq!(batches[0][0].active_decode_blocks, 3);
    assert_eq!(sequences.active_blocks().get(&worker).copied(), Some(3));
    assert_eq!(
        sequences
            .active_blocks()
            .get(&wrong_payload_worker)
            .copied(),
        Some(0)
    );
    assert_eq!(sequences.request_index.worker_for("req-1"), Some(worker));
}

#[tokio::test(start_paused = true)]
async fn replica_sync_batch_cap_splits_deferred_side_effects() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let events = (0..300)
        .map(|i| Ok(replica_add(format!("req-{i}"), worker, vec![i])))
        .collect();

    sequences
        .run_replica_sync(VecSubscriber { events }, CancellationToken::new())
        .await
        .unwrap();

    let batches = publisher.load_batches();
    assert_eq!(batches.len(), 2);
    assert!(batches.iter().all(|batch| batch.len() == 1));
    assert_eq!(sequences.prompt_registry.cleanup_attempts(), 2);
    assert_eq!(sequences.remote_state_update_count(), 0);
}

#[tokio::test(start_paused = true)]
async fn replica_sync_keeps_draining_after_a_capped_batch() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, _publisher) =
        make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let events = (0..300)
        .map(|i| Ok(replica_add(format!("req-{i}"), worker, vec![i])))
        .collect();

    let mut sync = std::pin::pin!(
        sequences.run_replica_sync(VecSubscriber { events }, CancellationToken::new())
    );
    let first_poll = future::poll_fn(|cx| Poll::Ready(sync.as_mut().poll(cx))).await;

    assert!(matches!(first_poll, Poll::Ready(Ok(()))));
    assert_eq!(sequences.request_index.worker_for("req-299"), Some(worker));
}

#[tokio::test]
async fn replica_sync_flushes_sparse_event_without_waiting_for_another() {
    let worker = WorkerWithDpRank::new(1, 0);
    let state = Arc::new(RecordingPublisherState::default());
    let sequences = Arc::new(ActiveSequencesMultiWorker::new(
        RecordingPublisher {
            state: Arc::clone(&state),
        },
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        true,
        0,
        "test",
    ));
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel_token = CancellationToken::new();
    sequences.start_replica_sync(ChannelSubscriber { rx }, cancel_token.clone());

    tx.send(Ok(replica_add("req-1", worker, vec![1, 2, 3])))
        .unwrap();

    tokio::time::timeout(Duration::from_millis(250), async {
        loop {
            if state.load_batches.lock().unwrap().len() == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    cancel_token.cancel();
}

#[tokio::test]
async fn replica_sync_receive_error_flushes_applied_prefix() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let subscriber = VecSubscriber {
        events: VecDeque::from(vec![
            Ok(replica_add("req-1", worker, vec![1, 2, 3])),
            Err(anyhow::anyhow!("synthetic receive error")),
        ]),
    };

    sequences
        .run_replica_sync(subscriber, CancellationToken::new())
        .await
        .unwrap();

    let batches = publisher.load_batches();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 1);
    assert_eq!(sequences.request_index.worker_for("req-1"), Some(worker));
}

#[tokio::test(start_paused = true)]
async fn replica_sync_cancellation_flushes_applied_prefix() {
    let worker = WorkerWithDpRank::new(1, 0);
    let (sequences, publisher) = make_recording_sequences(HashMap::from([(1_u64, (0_u32, 1_u32))]));
    let cancel_token = CancellationToken::new();
    let subscriber = CancelOnPollSubscriber {
        event: Some(Ok(replica_add("req-1", worker, vec![1, 2, 3]))),
        cancel_token: cancel_token.clone(),
    };

    sequences
        .run_replica_sync(subscriber, cancel_token)
        .await
        .unwrap();

    let batches = publisher.load_batches();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 1);
    assert_eq!(sequences.request_index.worker_for("req-1"), Some(worker));
}

#[tokio::test]
async fn replica_sync_add_and_free_keep_block_membership_consistent() {
    let sequences = ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        true,
        0,
        "test",
    );
    let worker = WorkerWithDpRank::new(1, 0);
    let subscriber = VecSubscriber {
        events: VecDeque::from(vec![
            Ok(ActiveSequenceEvent {
                request_id: "req-1".to_string(),
                worker,
                data: ActiveSequenceEventData::AddRequest {
                    token_sequence: Some(vec![1, 2, 3]),
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: tracking_hint(12),
                },
                router_id: 99,
                origin: Default::default(),
            }),
            Ok(ActiveSequenceEvent {
                request_id: "req-1".to_string(),
                worker,
                data: ActiveSequenceEventData::Free,
                router_id: 99,
                origin: Default::default(),
            }),
        ]),
    };

    sequences
        .run_replica_sync(subscriber, CancellationToken::new())
        .await
        .unwrap();

    assert!(sequences.request_index.is_empty());
    assert!(sequences.prompt_registry.is_block_index_empty());
    assert_eq!(sequences.active_blocks().get(&worker).copied(), Some(0));
    assert_eq!(active_request_count(&sequences, worker), 0);
}

#[tokio::test(start_paused = true)]
async fn replica_sync_nonanchor_free_applies_receive_time_anchor_credit() {
    let sequences = ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        4,
        HashMap::from([(1_u64, (0_u32, 1_u32))]),
        true,
        0,
        "test",
    );
    let worker = WorkerWithDpRank::new(1, 0);
    let later = "later".to_string();

    sequences
        .run_replica_sync(
            VecSubscriber {
                events: VecDeque::from(vec![
                    Ok(ActiveSequenceEvent {
                        request_id: "oldest".to_string(),
                        worker,
                        data: ActiveSequenceEventData::AddRequest {
                            token_sequence: Some(vec![1, 2, 3]),
                            track_prefill_tokens: true,
                            expected_output_tokens: None,
                            prefill_load_hint: modeled_hint(100, 10),
                        },
                        router_id: 99,
                        origin: Default::default(),
                    }),
                    Ok(ActiveSequenceEvent {
                        request_id: later.clone(),
                        worker,
                        data: ActiveSequenceEventData::AddRequest {
                            token_sequence: Some(vec![4, 5, 6]),
                            track_prefill_tokens: true,
                            expected_output_tokens: None,
                            prefill_load_hint: modeled_hint(40, 4),
                        },
                        router_id: 99,
                        origin: Default::default(),
                    }),
                ]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    tokio::time::advance(Duration::from_secs(5)).await;
    let completion_time = Instant::now();
    assert_eq!(
        sequences
            .active_tokens(completion_time)
            .get(&worker)
            .copied(),
        Some(90)
    );

    sequences
        .run_replica_sync(
            VecSubscriber {
                events: VecDeque::from(vec![Ok(ActiveSequenceEvent {
                    request_id: later,
                    worker,
                    data: ActiveSequenceEventData::Free,
                    router_id: 99,
                    origin: Default::default(),
                })]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(
        sequences
            .active_tokens(completion_time)
            .get(&worker)
            .copied(),
        Some(90)
    );
}

#[tokio::test]
async fn replica_sync_add_lazily_registers_missing_worker() {
    let sequences =
        ActiveSequencesMultiWorker::new(NoopSequencePublisher, 4, HashMap::new(), true, 0, "test");
    let worker = WorkerWithDpRank::new(1, 0);
    let subscriber = VecSubscriber {
        events: VecDeque::from(vec![Ok(ActiveSequenceEvent {
            request_id: "req-1".to_string(),
            worker,
            data: ActiveSequenceEventData::AddRequest {
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: tracking_hint(12),
            },
            router_id: 99,
            origin: Default::default(),
        })]),
    };

    sequences
        .run_replica_sync(subscriber, CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(sequences.num_workers(), 1);
    assert_eq!(sequences.request_index.worker_for("req-1"), Some(worker));
    assert!(!sequences.prompt_registry.is_block_index_empty());
    assert_eq!(sequences.active_blocks().get(&worker).copied(), Some(3));
}

#[tokio::test]
async fn replica_sync_require_registered_drops_missing_worker() {
    let sequences = ActiveSequencesMultiWorker::new_with_replica_worker_policy(
        NoopSequencePublisher,
        4,
        HashMap::new(),
        true,
        0,
        "test",
        ReplicaWorkerPolicy::RequireRegistered,
    );
    let worker = WorkerWithDpRank::new(1, 0);

    sequences
        .run_replica_sync(
            VecSubscriber {
                events: VecDeque::from(vec![Ok(replica_add("req-1", worker, vec![1, 2, 3]))]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(sequences.num_workers(), 0);
    assert_eq!(sequences.request_index.worker_for("req-1"), None);
    assert!(sequences.prompt_registry.is_block_index_empty());
}

#[test]
fn worker_removal_then_readd_starts_with_empty_registry_state() {
    let sequences = make_sequences();
    let worker = WorkerWithDpRank::new(1, 0);
    let decay_now = Instant::now();

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-1".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            },
            decay_now,
        )
        .unwrap();

    assert_eq!(active_request_count(&sequences, worker), 1);
    sequences.reconcile_workers([]).unwrap();
    assert!(sequences.prompt_registry.is_block_index_empty());
    assert!(sequences.active_blocks().is_empty());
    assert!(!sequences.active_request_counts().contains_key(&worker));
    assert!(sequences.request_index.is_empty());

    sequences
        .reconcile_workers([WorkerDpRange::new(1, 0, 1)])
        .unwrap();
    assert_eq!(sequences.active_blocks().get(&worker).copied(), Some(0));
    assert_eq!(active_request_count(&sequences, worker), 0);
    assert!(sequences.prompt_registry.is_block_index_empty());
}

#[test]
fn strict_add_after_worker_removal_cannot_recreate_worker() {
    let sequences = Arc::new(make_sequences());
    let worker = WorkerWithDpRank::new(1, 0);
    let ready = Arc::new(std::sync::Barrier::new(2));
    let proceed = Arc::new(std::sync::Barrier::new(2));
    let add_sequences = Arc::clone(&sequences);
    let add_ready = Arc::clone(&ready);
    let add_proceed = Arc::clone(&proceed);

    let add = std::thread::spawn(move || {
        add_ready.wait();
        add_proceed.wait();
        add_sequences.add_request_if_registered(
            SequenceRequest {
                request_id: "req-1".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            },
            Instant::now(),
        )
    });

    ready.wait();
    sequences.reconcile_workers([]).unwrap();
    proceed.wait();
    let result = add.join().unwrap();

    assert!(
        matches!(result, Err(SequenceError::WorkerNotFound { worker: missing }) if missing == worker)
    );
    assert_eq!(sequences.num_workers(), 0);
    assert!(sequences.request_index.is_empty());
    assert!(sequences.prompt_registry.is_block_index_empty());
}

#[test]
fn free_cleans_stale_request_mapping_when_worker_slot_is_missing() {
    let sequences = make_sequences();
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "stale-request".to_string();

    sequences
        .request_index
        .set_request(request_id.clone(), worker);
    {
        let mut table = sequences.workers.write();
        *table = WorkerTable::new(sequences.block_size, &HashMap::new());
    }

    sequences.free(&request_id, Instant::now()).unwrap();

    assert!(sequences.request_index.is_empty());
}

#[test]
fn explicit_decay_time_drives_multi_worker_load_queries_consistently() {
    let sequences = make_sequences();
    let worker = WorkerWithDpRank::new(1, 0);
    let start = Instant::now();

    sequences
        .add_request(
            SequenceRequest {
                request_id: "req-1".to_string(),
                token_sequence: Some(vec![1, 2, 3]),
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: Some(PrefillLoadHint {
                    initial_effective_prefill_tokens: 100,
                    expected_prefill_duration: Some(Duration::from_secs(10)),
                }),
                worker,
            },
            start,
        )
        .unwrap();

    let decay_now = start + Duration::from_secs(5);
    let active_tokens = sequences.active_tokens(decay_now);
    assert_eq!(active_tokens.get(&worker).copied(), Some(50));

    let (_, potential_tokens, _) = sequences.potential_blocks_and_tokens_at::<false>(
        None,
        &PrefillTokenDeltas::none(),
        decay_now,
    );
    assert_eq!(potential_tokens.get(&worker).copied(), Some(50));

    assert!(
        sequences.any_worker_matches_active_tokens(decay_now, |candidate, tokens| {
            candidate == worker && tokens == 50
        })
    );
}

fn decoding_request(
    sequences: &ActiveSequencesMultiWorker<RecordingPublisher>,
    request_id: &RequestId,
    worker: WorkerWithDpRank,
    now: Instant,
) -> AttemptId {
    let attempt = sequences
        .add_request_admitted(local_sequence_request(request_id, worker), now)
        .unwrap();
    sequences
        .mark_prefill_completed_if_booking(request_id, worker, attempt, now)
        .unwrap();
    sequences
        .update_output_if_booking(
            request_id,
            worker,
            attempt,
            0,
            None,
            Some(DecodeProgressUpdate::observed(128, 8)),
        )
        .unwrap();
    attempt
}

#[test]
fn decode_progress_uses_existing_booking_without_load_publication() {
    let (sequences, publisher) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "raw-progress".to_string();
    let now = Instant::now();
    let attempt = decoding_request(&sequences, &request_id, worker, now);
    // Progress-only updates must leave the independently published load snapshot alone.
    sequences.prompt_registry.replace_worker_load_state(
        worker,
        WorkerLoadSnapshot {
            active_blocks: 17,
            active_requests: 23,
            ..Default::default()
        },
    );
    let load_before = sequences.worker_load_reader(now).get(worker).unwrap();
    publisher.clear();
    assert_eq!(
        sequences
            .decode_progress_for(worker)
            .unwrap()
            .remaining_token_budget(),
        120
    );
    assert_eq!(
        sequences
            .update_output_if_booking(
                &request_id,
                worker,
                attempt,
                0,
                None,
                Some(DecodeProgressUpdate::observed(128, 9)),
            )
            .unwrap(),
        LifecycleMutationOutcome::Applied
    );
    let progress = sequences.decode_progress_for(worker).unwrap();
    assert_eq!(progress.remaining_token_budget(), 119);
    assert_eq!(progress.observed_requests(), 1);
    assert_eq!(
        sequences.worker_load_reader(now).get(worker),
        Some(load_before)
    );
    assert!(publisher.events.lock().unwrap().is_empty());
    assert!(publisher.single_loads.lock().unwrap().is_empty());
    assert!(publisher.observations.lock().unwrap().is_empty());
    assert!(publisher.load_batches.lock().unwrap().is_empty());
    sequences
        .free_if_booking(&request_id, worker, attempt, now)
        .unwrap();
    assert!(sequences.decode_progress_for(worker).is_none());
}

#[test]
fn decode_progress_is_incomplete_for_unobserved_or_prefilling_owners() {
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let now = Instant::now();
    decoding_request(&sequences, &"a".to_string(), worker, now);
    assert!(sequences.decode_progress_for(worker).is_some());
    let pending = "b".to_string();
    sequences
        .add_request_admitted(local_sequence_request(&pending, worker), now)
        .unwrap();
    assert!(sequences.decode_progress_for(worker).is_none());
    sequences.mark_prefill_completed(&pending, now).unwrap();
    assert!(sequences.decode_progress_for(worker).is_none());
    sequences.free(&pending, now).unwrap();
    assert!(sequences.decode_progress_for(worker).is_some());
}

#[test]
fn decode_progress_follows_mirrored_lifecycle_changes() {
    let (sequences, _) = make_recording_sequences(HashMap::from([(1, (0, 1))]));
    let worker = WorkerWithDpRank::new(1, 0);
    let request_id = "local-owner".to_string();
    let now = Instant::now();
    decoding_request(&sequences, &request_id, worker, now);
    assert!(sequences.decode_progress_for(worker).is_some());
    sequences.apply_replica_batch(vec![replica_add("mirrored", worker, vec![10])]);
    assert!(sequences.decode_progress_for(worker).is_none());
    let progress = sequences.partial_decode_progress_for(worker).unwrap();
    assert_eq!(
        (progress.observed_requests(), progress.unknown_requests()),
        (1, 1)
    );
    sequences.apply_replica_batch(vec![replica_mark("mirrored", worker)]);
    assert!(sequences.decode_progress_for(worker).is_none());
    assert_eq!(
        sequences
            .partial_decode_progress_for(worker)
            .unwrap()
            .unknown_requests(),
        1
    );
    sequences.apply_replica_batch(vec![replica_free("mirrored", worker)]);
    assert!(sequences.decode_progress_for(worker).is_some());
    assert_eq!(
        sequences
            .partial_decode_progress_for(worker)
            .unwrap()
            .unknown_requests(),
        0
    );
}
