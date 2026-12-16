// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::input::PromptRequest;
use super::reservations::{
    Reservation, ReservationClaim, ReservationIndexObserver, sweep_reservation_index,
};
use super::*;
use crate::config::RouterConfig;
use crate::kv_hints::{KvCopySource, KvTransferCandidateSource, kv_copy_locations};
use crate::protocols::RoutingConstraints;
use crate::replication::HostReplicaChannels;
use crate::test_utils::{test_core_with, test_router_config};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, decode_event_batch};
use dynamo_kv_hints::KvSourceLocationsPayload;
use dynamo_kv_indexer::RemotePrimary;
use dynamo_kv_indexer::ResidencyOwnerKeyExt;
use dynamo_kv_indexer::testing::store_event;
use dynamo_session_affinity::SessionAffinityMode;
use dynamo_slot_tracker::{ActiveSequenceEvent, ActiveSequenceEventData};
use dynamo_worker_selection::experimental::resident_blocks::{
    CacheOwnerCapacity, RESIDENT_BLOCKS, ResidentBlocksByRow,
};
use dynamo_worker_selection::host::SelectionConfigHostExt;
use dynamo_worker_selection::{
    WorkerInputView, WorkerInputs, WorkerPicker, WorkerSelectionPolicyError, WorkerSelectionRequest,
};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::sleep;
use std::time::Duration;
use tokio::sync::mpsc;

fn test_config(use_kv_events: bool) -> RouterConfig {
    test_router_config(use_kv_events, None)
}

fn local_core(config: RouterConfig) -> SelectionCore {
    local_core_with(config, 1, CancellationToken::new())
}

fn local_core_with(
    config: RouterConfig,
    indexer_threads: usize,
    cancel_token: CancellationToken,
) -> SelectionCore {
    test_core_with(
        config,
        indexer_threads,
        cancel_token,
        default_hints(),
        None,
        WorkerType::Aggregated,
        None,
    )
}

/// Stands in for the builtin `kv_fetch` hint policy, which hosts install as the default hint
/// policy: it sends committed copies and best-effort fetches as `kv.fetch@1.0`.
struct TestFetch;

impl crate::hint_policy::HintPolicy for TestFetch {
    fn required_worker_inputs(&self) -> dynamo_worker_selection::WorkerInputs {
        dynamo_worker_selection::WorkerInputs::KV_COPY
    }

    fn commitments(&self) -> crate::hint_policy::Commitments {
        crate::hint_policy::Commitments::KV_COPY
    }

    fn build_hints(
        &self,
        context: &crate::hint_policy::HintContext<'_>,
    ) -> Result<Vec<dynamo_kv_hints::KvHintAction>, crate::hint_policy::HintPolicyError> {
        let committed = context.committed_kv_copy();
        let Some(copy) = committed.or(context.kv_copy_source()) else {
            return Ok(Vec::new());
        };
        let Some(locations) = context.kv_copy_locations(copy) else {
            return match committed {
                Some(_) => Err(crate::hint_policy::HintPolicyError::new(
                    "the copy source is no longer reachable",
                )),
                None => Ok(Vec::new()),
            };
        };
        let payload = KvSourceLocationsPayload {
            source_control_endpoint: locations.source_address().to_string(),
            block_hashes: locations.chain()[..locations.source_prefix_blocks()].to_vec(),
        };
        let mut fields: std::collections::BTreeMap<String, serde_json::Value> =
            serde_json::from_value(serde_json::to_value(payload).unwrap()).unwrap();
        if let Some(tier) = locations.source_tier() {
            fields.insert("source_tier".into(), serde_json::json!(tier));
        }
        Ok(vec![dynamo_kv_hints::KvHintAction::unnumbered(
            "kv.fetch", "1.0", fields,
        )])
    }
}

/// [`TestFetch`] as every role's default hint policy, as hosts register `kv_fetch`.
fn default_hints() -> SelectionHost {
    use crate::hint_policy::{HintPolicyConstructor, HintPolicyFactory};

    let fetch = || {
        vec![(
            Arc::from("kv_fetch"),
            HintPolicyConstructor::shared(TestFetch),
        )]
    };
    host_with_hints(HintPolicyFactory::from_roles([
        (WorkerType::Aggregated, fetch(), true),
        (WorkerType::Prefill, fetch(), true),
        (WorkerType::Decode, fetch(), true),
        (WorkerType::Encode, fetch(), true),
    ]))
}
fn core_with(
    config: RouterConfig,
    host: SelectionHost,
    policy_factory: Option<WorkerSelectionPolicyFactory>,
    worker_type: WorkerType,
    affinity: Option<SessionAffinityConfig>,
) -> SelectionCore {
    test_core_with(
        config,
        1,
        CancellationToken::new(),
        host,
        policy_factory,
        worker_type,
        affinity,
    )
}

fn core_with_host(host: SelectionHost) -> SelectionCore {
    core_with_host_and_policy(host, None)
}

fn core_with_host_and_policy(
    host: SelectionHost,
    policy_factory: Option<WorkerSelectionPolicyFactory>,
) -> SelectionCore {
    core_with(
        test_config(false),
        host,
        policy_factory,
        WorkerType::Aggregated,
        None,
    )
}

fn replay_reservation(selection_id: &str) -> ReservationRequest {
    ReservationRequest {
        model_name: "model".to_string(),
        routing_group: "default".to_string(),
        selection_id: selection_id.to_string(),
        worker_id: None,
        dp_rank: None,
        prompt: PromptRequest::default(),
        router_config_override: None,
        expected_output_tokens: None,
        effective_prefill_tokens: None,
        track_prefill_tokens: None,
    }
}

fn worker(worker_id: WorkerId) -> WorkerRequest {
    WorkerRequest {
        worker_id,
        model_name: "model".to_string(),
        routing_group: "default".to_string(),
        endpoint: Some(format!("http://worker-{worker_id}:8000")),
        kv_events_endpoint: None,
        kv_events_endpoints: HashMap::new(),
        replay_endpoint: None,
        block_size: Some(4),
        data_parallel_start_rank: None,
        data_parallel_size: None,
        max_num_batched_tokens: Some(1024),
        total_kv_blocks: None,
        max_num_seqs: None,
        cache_owner_capacity_blocks: None,
        stable_routing_id: None,
        lookahead_tokens: None,
        taints: HashSet::new(),
        topology_domains: HashMap::new(),
        kv_transfer_domain: None,
        kv_transfer_enforcement: None,
        kv_transfer_preferred_weight: None,
        router_hint_worker_type: None,
        router_hint_native_ids_worker_type: None,
        router_hint_source_control_endpoints: HashMap::new(),
        router_hint_remote_fetch_capabilities: HashMap::new(),
        kv_event_source_mode: None,
        engine_owned_mm_identity: None,
        mm_request_cache_scope: None,
        idempotent_stores: None,
    }
}

fn worker_with_kv_events(worker_id: WorkerId) -> WorkerRequest {
    WorkerRequest {
        kv_events_endpoint: Some("tcp://127.0.0.1:5557".to_string()),
        ..worker(worker_id)
    }
}

fn prompt() -> PromptRequest {
    PromptRequest {
        token_ids: Some(vec![1, 2, 3, 4]),
        mm_routing_info: None,
        block_mm_infos: None,
        block_hashes: None,
        sequence_hashes: None,
        isl_tokens: None,
        lora_name: None,
        cache_namespace: None,
        lookahead_tokens: None,
    }
}

fn select_request() -> SelectRequest {
    SelectRequest {
        model_name: "model".to_string(),
        routing_group: "default".to_string(),
        selection_id: None,
        prompt: prompt(),
        router_config_override: None,
        expected_output_tokens: None,
        priority_jump: None,
        strict_priority: None,
        session_id: None,
        session_context: None,
        affinity_target: None,
        pinned_worker: None,
        allowed_worker_ids: None,
        routing_constraints: RoutingConstraints::default(),
        advisory: false,
    }
}

fn reserve_request(selection_id: &str) -> SelectAndReserveRequest {
    SelectAndReserveRequest {
        model_name: "model".to_string(),
        routing_group: "default".to_string(),
        selection_id: Some(selection_id.to_string()),
        prompt: prompt(),
        router_config_override: None,
        expected_output_tokens: None,
        priority_jump: None,
        strict_priority: None,
        session_id: None,
        session_context: None,
        affinity_target: None,
        pinned_worker: None,
        allowed_worker_ids: None,
        routing_constraints: RoutingConstraints::default(),
    }
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while !condition() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

async fn wait_for_pending_selection(core: &SelectionCore) {
    wait_until("pending selection", || {
        core.loads(Some("model"), Some("default"))[0].pending_count == 1
    })
    .await;
}

fn assert_shutdown_error(error: SelectionError) {
    assert!(matches!(
        error,
        SelectionError::NotReady(message)
            if message == "selection service is shutting down"
    ));
}

fn default_key() -> RoutingPartitionId {
    RoutingPartitionId::new("model", "default")
}

/// A core whose queue threshold is zero, so a second booking queues behind
/// the first.
fn saturated_core() -> Arc<SelectionCore> {
    let config = test_router_config(false, Some(0.0));
    Arc::new(local_core(config))
}

fn lease_operation<'a>(
    prompt: PromptView<'a>,
    request_id: &str,
    track_active_blocks: bool,
) -> SelectionOperation<'a> {
    SelectionOperation {
        key: default_key(),
        prompt,
        router_config_override: None,
        expected_output_tokens: None,
        priority_jump: 0.0,
        strict_priority: 0,
        policy_class: None,
        session_context: None,
        session: SessionBinding::None,
        affinity_target: None,
        pinned_worker: None,
        allowed_worker_ids: None,
        routing_constraints: RoutingConstraints::default(),
        admission: SelectionAdmission::Lease {
            request_id: request_id.to_string(),
        },
        track_active_blocks,
        return_routing_hashes: false,
        replay_id: None,
    }
}

#[test]
fn parent_cancel_cancels_core() {
    let parent = CancellationToken::new();
    let core = local_core_with(test_config(false), 1, parent.clone());

    assert!(!core.cancel_token.is_cancelled());
    parent.cancel();
    assert!(core.cancel_token.is_cancelled());
}

#[tokio::test]
async fn selection_setup_uses_worker_type_label() {
    for (worker_type, expected_label) in [
        (WorkerType::Prefill, "prefill"),
        (WorkerType::Decode, "decode"),
        (WorkerType::Encode, "encode"),
        (WorkerType::Aggregated, "aggregated"),
    ] {
        let core = core_with(
            test_config(false),
            SelectionHost::default(),
            None,
            worker_type,
            None,
        );

        core.upsert_worker(worker(1)).await.expect("worker upsert");
        let entry = core.entry(&default_key()).expect("selection entry");
        assert_eq!(
            entry.scheduler.worker_type(),
            expected_label,
            "{worker_type}"
        );
    }
}

async fn wait_for_overlap(
    core: &SelectionCore,
    request: impl Fn() -> SelectRequest,
) -> SelectResponse {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let response = core.select(request()).await.expect("select");
            if response.overlap.longest_matched > 0 {
                return response;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("approximate indexer never credited the booked prompt")
}

#[rstest::rstest]
#[case::text(false)]
#[case::multimodal_only(true)]
#[tokio::test]
async fn bookings_populate_the_approximate_primary_without_kv_events(
    #[case] multimodal_only: bool,
) {
    // use_kv_events=false: the primary is approximate and bookings feed it.
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.upsert_worker(worker(2)).await.expect("worker upsert");

    // Query-only selection records nothing.
    let first = core.select(select_request()).await.expect("select");
    assert_eq!(first.overlap.longest_matched, 0);

    // select_and_reserve records the routed prefix for the chosen worker.
    let booked = core
        .select_and_reserve(reserve_request("booked"))
        .await
        .expect("reserve");
    let credited = wait_for_overlap(&core, || {
        let mut request = select_request();
        request.allowed_worker_ids = Some(HashSet::from([booked.worker_id]));
        request
    })
    .await;
    assert_eq!(credited.worker_id, booked.worker_id);
    assert_eq!(credited.overlap.longest_matched, 4);

    // The cached replay path records too, on a different prompt.
    let prompt_b = || PromptRequest {
        token_ids: Some(vec![5, 6, 7, 8]),
        ..PromptRequest::default()
    };
    let mut request = select_request();
    request.prompt = prompt_b();
    request.selection_id = Some("cached".to_string());
    request.allowed_worker_ids = Some(HashSet::from([2]));
    core.select(request).await.expect("select");
    core.create_reservation(replay_reservation("cached"))
        .await
        .expect("cached reservation");
    let credited = wait_for_overlap(&core, || {
        let mut request = select_request();
        request.prompt = prompt_b();
        request.allowed_worker_ids = Some(HashSet::from([2]));
        request
    })
    .await;
    assert_eq!(credited.worker_id, 2);

    // And the explicit reservation form.
    let prompt_c = || {
        serde_json::from_value::<PromptRequest>(if multimodal_only {
            serde_json::json!({"mm_routing_info": {"routing_token_ids": [9, 10, 11, 12]}})
        } else {
            serde_json::json!({"token_ids": [9, 10, 11, 12]})
        })
        .expect("valid wire prompt")
    };
    core.create_reservation(ReservationRequest {
        worker_id: Some(1),
        prompt: prompt_c(),
        ..replay_reservation("explicit")
    })
    .await
    .expect("explicit reservation");
    let credited = wait_for_overlap(&core, || {
        let mut request = select_request();
        request.prompt = prompt_c();
        request.allowed_worker_ids = Some(HashSet::from([1]));
        request
    })
    .await;
    assert_eq!(credited.worker_id, 1);
    assert_eq!(credited.overlap.longest_matched, 4);
}

#[tokio::test]
async fn unreachable_remote_indexer_is_reported_not_ready() {
    use dynamo_kv_indexer::{KvRouterError, TieredMatchDetails};
    struct OfflineRemote;
    #[async_trait::async_trait]
    impl RemotePrimary for OfflineRemote {
        async fn find_matches_by_tier(
            &self,
            _: Vec<LocalBlockHash>,
            _: bool,
        ) -> anyhow::Result<TieredMatchDetails> {
            Err(KvRouterError::IndexerOffline.into())
        }

        async fn record_routing_decision(
            &self,
            _: WorkerWithDpRank,
            _: RoutingDecisionHashes,
        ) -> anyhow::Result<()> {
            anyhow::bail!("event-driven remote primary must not receive routing decisions")
        }

        fn use_kv_events(&self) -> bool {
            true
        }
    }

    struct OfflineIngress;
    #[async_trait::async_trait]
    impl KvEventIngress for OfflineIngress {
        fn open(&self, _: &IndexRegistry, _: &RoutingPartitionId, _: u32) -> Indexer {
            Indexer::Remote {
                recurrent_layouts: Default::default(),
                primary: Arc::new(OfflineRemote),
                approx: None,
                primary_records_routing_decisions: false,
            }
        }
    }

    let core = core_with(
        test_config(true),
        SelectionHost {
            cache: HostCache {
                index: KvIndexSource::Owned(Arc::new(OfflineIngress)),
                shared: None,
            },
            ..SelectionHost::default()
        },
        None,
        WorkerType::Aggregated,
        None,
    );
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let error = core
        .select(select_request())
        .await
        .expect_err("offline indexer");
    assert!(matches!(
        error,
        SelectionError::Indexer(KvRouterError::IndexerOffline)
    ));
    assert_eq!(error.status_code(), 503);
}

fn host_with_hints(policies: crate::hint_policy::HintPolicyFactory) -> SelectionHost {
    SelectionHost {
        hints: HostHints {
            policies: Some(policies),
        },
        ..SelectionHost::default()
    }
}

/// Two event-driven workers; worker 1 holds every block of an 8-token
/// prompt. `configure` adjusts each registration before upsert.
async fn hint_fixture(
    configure: impl Fn(&mut WorkerRequest),
) -> (SelectionCore, Arc<SelectionEntry>, Vec<u32>) {
    hint_fixture_with(test_config(true), 8, configure).await
}

/// Like [`hint_fixture`], with a `prompt_tokens`-token prompt and `config`.
async fn hint_fixture_with(
    config: RouterConfig,
    prompt_tokens: u32,
    configure: impl Fn(&mut WorkerRequest),
) -> (SelectionCore, Arc<SelectionEntry>, Vec<u32>) {
    hint_fixture_on(local_core(config), prompt_tokens, configure).await
}

/// Like [`hint_fixture`], with `host`'s hint policies and an optional worker-selection policy.
async fn hint_policy_fixture(
    host: SelectionHost,
    policy_factory: Option<WorkerSelectionPolicyFactory>,
    configure: impl Fn(&mut WorkerRequest),
) -> (SelectionCore, Arc<SelectionEntry>, Vec<u32>) {
    let core = core_with(
        test_config(true),
        host,
        policy_factory,
        WorkerType::Aggregated,
        None,
    );
    hint_fixture_on(core, 8, configure).await
}

async fn hint_fixture_on(
    core: SelectionCore,
    prompt_tokens: u32,
    configure: impl Fn(&mut WorkerRequest),
) -> (SelectionCore, Arc<SelectionEntry>, Vec<u32>) {
    use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
    use dynamo_kv_indexer::KvIndexerInterface;

    for worker_id in [1, 2] {
        let mut request = worker_with_kv_events(worker_id);
        configure(&mut request);
        core.upsert_worker(request).await.expect("worker upsert");
    }
    let entry = core.entry(&default_key()).expect("entry");
    let tokens: Vec<u32> = (1..=prompt_tokens).collect();
    let hashes: Vec<u64> = compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default())
        .into_iter()
        .map(|hash| hash.0)
        .collect();
    entry
        .indexer
        .apply_event_routed(store_event(1, 0, 1, &[], &hashes, StorageTier::Device))
        .await
        .unwrap();
    if let Indexer::Single { primary, .. } = &entry.indexer {
        let _ = primary.flush().await;
    }
    (core, entry, tokens)
}

fn hint_capable(request: &mut WorkerRequest) {
    request.router_hint_worker_type = Some("decode".to_string());
    request.router_hint_source_control_endpoints =
        HashMap::from([(0, format!("tcp://worker-{}:9000", request.worker_id))]);
}

async fn reserve_pinned(
    core: &SelectionCore,
    selection_id: &str,
    tokens: &[u32],
    worker_id: WorkerId,
) -> SelectResponse {
    let mut request = reserve_request(selection_id);
    request.prompt = PromptRequest {
        token_ids: Some(tokens.to_vec()),
        ..PromptRequest::default()
    };
    request.pinned_worker = Some(WorkerWithDpRank::new(worker_id, 0));
    core.select_and_reserve(request).await.expect("reserve")
}

#[tokio::test]
async fn booked_selection_attaches_router_hint_from_a_better_source() {
    let (core, entry, tokens) = hint_fixture(hint_capable).await;
    assert!(entry.indexer.supports_kv_transfer_chain_retention());

    // Booking on worker 2: worker 1 is a same-role source with a longer prefix.
    let response = reserve_pinned(&core, "to-worker-2", &tokens, 2).await;
    let hint = response.kv_hint.expect("router hint for worker 2");
    assert_eq!(hint.message_id, "to-worker-2");
    assert_eq!(hint.actions[0].action_type, "kv.fetch");
    let payload: KvSourceLocationsPayload =
        serde_json::from_value(serde_json::to_value(&hint.actions[0].payload).unwrap()).unwrap();
    assert_eq!(payload.source_control_endpoint, "tcp://worker-1:9000");
    assert_eq!(payload.block_hashes.len(), 2);

    // Booking on worker 1 itself: nothing holds a longer prefix.
    let response = reserve_pinned(&core, "to-worker-1", &tokens, 1).await;
    assert!(response.kv_hint.is_none());

    // Query-only selections never carry a hint.
    let mut request = select_request();
    request.prompt = PromptRequest {
        token_ids: Some(tokens.clone()),
        ..PromptRequest::default()
    };
    request.pinned_worker = Some(WorkerWithDpRank::new(2, 0));
    let response = core.select(request).await.expect("select");
    assert!(response.kv_hint.is_none());
}

/// Two hint-capable workers fed only canonical events from the request-scoped
/// normalizer: `hint_fixture` seeds legacy IDs, and a CRTC worker reset
/// deliberately retains those structural edges.
struct NativeHintFixture {
    core: SelectionCore,
    entry: Arc<SelectionEntry>,
    normalizer: ZmqEventNormalizer,
    threads: usize,
}

impl NativeHintFixture {
    async fn new(threads: usize) -> Self {
        let core = local_core_with(test_config(true), threads, CancellationToken::new());
        for worker_id in [1, 2] {
            let mut request = worker_with_kv_events(worker_id);
            hint_capable(&mut request);
            request.engine_owned_mm_identity = Some(true);
            request.mm_request_cache_scope = Some(true);
            core.upsert_worker(request).await.expect("worker upsert");
        }
        let entry = core.entry(&default_key()).expect("entry");
        let normalizer = ZmqEventNormalizer::new(4)
            .with_engine_owned_mm_identity(true)
            .with_mm_request_cache_scope(true);
        Self {
            core,
            entry,
            normalizer,
            threads,
        }
    }

    async fn apply(&mut self, worker: WorkerId, wire: serde_json::Value) {
        let bytes = rmp_serde::to_vec_named(&(0.0, vec![wire], None::<i32>)).unwrap();
        let raw = decode_event_batch(&bytes).unwrap().events.remove(0);
        let event = self
            .normalizer
            .normalize(raw, 1, WorkerWithDpRank::new(worker, 0))
            .unwrap()
            .into_router_event()
            .unwrap();
        self.entry.indexer.try_apply_event(event).await.unwrap();
    }

    /// Books the prompt on worker 2 and returns the IDs it fetches from worker 1.
    async fn fetched_ids(&self, selection_id: &str, tokens: &[u32]) -> Vec<u64> {
        self.entry.indexer.dump_events().await.unwrap();
        let response = reserve_pinned(&self.core, selection_id, tokens, 2).await;
        let hint = response.kv_hint.unwrap_or_else(|| {
            panic!(
                "fetch hint: threads={}, selection={selection_id}",
                self.threads
            )
        });
        let payload: KvSourceLocationsPayload =
            serde_json::from_value(serde_json::to_value(&hint.actions[0].payload).unwrap())
                .unwrap();
        assert_eq!(payload.source_control_endpoint, "tcp://worker-1:9000");
        payload.block_hashes.iter().map(|id| id.0).collect()
    }
}

#[tokio::test]
async fn booked_hint_uses_live_native_ids_after_normalization() {
    for threads in [1, 2] {
        let mut fixture = NativeHintFixture::new(threads).await;
        let tokens: Vec<u32> = (1..=8).collect();
        let original = [(1u64 << 63) + 11, (1u64 << 63) + 12];
        let alias = [21u64, 22];
        for ids in [&original, &alias] {
            let wire = serde_json::json!({
                "type": "BlockStored", "block_hashes": ids,
                "parent_block_hash": null, "token_ids": tokens,
                "block_size": 4, "lora_id": null,
            });
            fixture.apply(1, wire).await;
        }
        assert_eq!(fixture.fetched_ids("native-first", &tokens).await, original);
        let removed = serde_json::json!({"type": "BlockRemoved", "block_hashes": original});
        fixture.apply(1, removed).await;
        assert_eq!(fixture.fetched_ids("native-alias", &tokens).await, alias);
        fixture.core.shutdown();
    }
}

#[tokio::test]
async fn booked_hint_keeps_fetchable_suffix_after_source_prefix_eviction() {
    for threads in [1, 2] {
        let mut fixture = NativeHintFixture::new(threads).await;
        let tokens: Vec<u32> = (1..=8).collect();
        let source = serde_json::json!({
            "type": "BlockStored", "block_hashes": [101, 102],
            "parent_block_hash": null, "token_ids": tokens,
            "block_size": 4, "medium": "CPU",
        });
        fixture.apply(1, source).await;
        let target = serde_json::json!({
            "type": "BlockStored", "block_hashes": [201],
            "parent_block_hash": null, "token_ids": tokens[..4],
            "block_size": 4,
        });
        fixture.apply(2, target).await;
        let evict = serde_json::json!({
            "type": "BlockRemoved", "block_hashes": [101], "medium": "CPU",
        });
        fixture.apply(1, evict).await;
        // The target's own prefix lets worker 1's surviving suffix continue it.
        assert_eq!(
            fixture.fetched_ids("fetch-suffix", &tokens).await,
            [201, 102]
        );
        fixture.core.shutdown();
    }
}

/// Worker 1 holds the whole prompt but is busy; idle worker 2 could copy it.
/// The default policy gives copies no credit, whatever the shared-cache
/// multiplier, so busy worker 1 still wins and needs no copy.
#[tokio::test]
async fn the_default_policy_gives_copies_no_credit() {
    for multiplier in [0.0, 0.5] {
        let expected_worker = 1;
        let mut config = test_config(true);
        config.selection = config
            .selection
            .with_shared_cache_multiplier(Some(multiplier))
            .with_overlap_score_credit_decay(0.0);
        let (core, _entry, tokens) = hint_fixture_with(config, 32, hint_capable).await;
        // Busy worker 1 (12 prefill tokens, 3 decode blocks) costs 3 + 11 = 14.
        // Worker 2 costs 8 + 8 = 16; copy credit would have lowered it to 12.
        reserve_pinned(&core, "load", &(100..112).collect::<Vec<_>>(), 1).await;
        let mut request = reserve_request("prompt");
        request.prompt = PromptRequest {
            token_ids: Some(tokens),
            ..PromptRequest::default()
        };
        let response = core.select_and_reserve(request).await.expect("reserve");

        assert_eq!(
            response.worker_id, expected_worker,
            "multiplier={multiplier}"
        );
        assert!(response.kv_hint.is_none(), "multiplier={multiplier}");
        core.shutdown();
    }
}

#[tokio::test]
async fn state_agent_workers_are_not_router_hint_sources() {
    let (core, _entry, tokens) = hint_fixture(|request| {
        hint_capable(request);
        if request.worker_id == 1 {
            request.kv_event_source_mode = Some("state_agent_v2".to_string());
        }
    })
    .await;
    // Worker 1 holds the prefix but reports through a state agent.
    let response = reserve_pinned(&core, "to-worker-2", &tokens, 2).await;
    assert!(response.kv_hint.is_none());
}

/// A cache owner (KVCR instance) in one shared test pool, told apart by `slot`.
fn cache_owner(slot: u8) -> dynamo_router_protocol::identity::CacheOwnerId {
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };
    CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        ),
        StableDpSlotId::new([slot; 16], IdentitySource::Explicit),
    )
}

#[tokio::test]
async fn fetch_continuation_books_one_source_from_each_actual_local_frontier() {
    use dynamo_kv_events::event::RouterEvent;
    use dynamo_kv_hashing::ExternalSequenceBlockHash;
    use dynamo_kv_hashing::routing::{
        BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
    };
    use dynamo_kv_indexer::{
        ResidencyProjection, ResidencyRoutingSnapshot, RouterHintSourceMetadata,
    };

    let tokens: Vec<_> = (0..80).collect();
    let local = compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default());
    let hashes: Vec<_> = local.iter().map(|hash| hash.0).collect();
    let sequence: Vec<_> = compute_seq_hash_for_block(&local)
        .into_iter()
        .map(ExternalSequenceBlockHash)
        .collect();
    let core = local_core(test_config(true));
    for id in [1, 2, 3, 4, 5, 7] {
        let mut worker = worker_with_kv_events(id);
        worker.router_hint_worker_type = Some("decode".to_string());
        core.upsert_worker(worker).await.unwrap();
    }
    let entry = core.entry(&default_key()).unwrap();
    for (id, blocks, tier) in [
        (1, 10, StorageTier::Device),
        (2, 15, StorageTier::Device),
        (3, 10, StorageTier::HostPinned),
        (5, 20, StorageTier::Device),
        (7, 5, StorageTier::Device),
    ] {
        entry
            .indexer
            .apply_event_routed(store_event(id, 0, 1, &[], &hashes[..blocks], tier))
            .await
            .unwrap();
    }
    entry
        .indexer
        .apply_event_routed(store_event(
            7,
            0,
            2,
            &hashes[..5],
            &hashes[5..10],
            StorageTier::HostPinned,
        ))
        .await
        .unwrap();
    let mut sources = Vec::new();
    for (id, start, end) in [(11, 10, 15), (12, 15, 20), (13, 0, 5)] {
        let event = store_event(
            id,
            0,
            1,
            &hashes[..start],
            &hashes[start..end],
            StorageTier::HostPinned,
        );
        entry
            .indexer
            .apply_event_routed(RouterEvent::with_cache_owner(
                id,
                event.event,
                StorageTier::HostPinned,
                cache_owner(id as u8),
            ))
            .await
            .unwrap();
        sources.push((
            cache_owner(id as u8),
            RouterHintSourceMetadata {
                source_control_endpoint: format!("tcp://source-{id}:9000"),
                worker_type: "decode".to_string(),
                topology_domains: HashMap::new(),
                remote_fetch_capabilities: Default::default(),
            },
            None,
        ));
    }
    entry
        .indexer
        .set_residency_routing_snapshot(ResidencyRoutingSnapshot::new(
            ResidencyProjection::default(),
            sources,
        ));
    entry.indexer.dump_events().await.unwrap();
    for (target, source, end) in [
        (1, 11, 15),
        (2, 12, 20),
        (3, 11, 15),
        (4, 13, 5),
        (7, 11, 15),
    ] {
        let response = reserve_pinned(&core, &format!("target-{target}"), &tokens, target).await;
        let hint = response.kv_hint.unwrap();
        let payload: KvSourceLocationsPayload =
            serde_json::from_value(serde_json::to_value(&hint.actions[0].payload).unwrap())
                .unwrap();
        assert_eq!(
            payload.source_control_endpoint,
            format!("tcp://source-{source}:9000")
        );
        assert_eq!(payload.block_hashes, sequence[..end]);
    }
    let fully_cached = reserve_pinned(&core, "fully-cached", &tokens, 5).await;
    assert!(fully_cached.kv_hint.is_none());
    core.shutdown();
}

#[tokio::test]
async fn disk_opt_in_cannot_retain_hints_with_an_approximate_primary() {
    use dynamo_kv_indexer::RemoteFetchCapabilities;

    let capture = crate::disk_hint_diagnostics::capture::Capture::default();
    let _subscriber = tracing::subscriber::set_default(capture.clone());
    let mut config = test_config(false);
    config.disk_kv_transfer_hints = true;
    let (core, entry, tokens) = hint_fixture_with(config, 12, |request| {
        hint_capable(request);
        request.router_hint_remote_fetch_capabilities.insert(
            0,
            RemoteFetchCapabilities {
                disk: ["adapter.v1".to_string()].into_iter().collect(),
            },
        );
    })
    .await;
    assert!(!entry.indexer.supports_kv_transfer_chain_retention());
    let response = reserve_pinned(&core, "approximate-index", &tokens, 2).await;
    assert!(response.kv_hint.is_none());
    capture.assert_decision("lookup", "rejected", "unsupported_lookup");
    capture.assert_request_id("lookup", "approximate-index");
}

#[tokio::test]
async fn router_hint_needs_capable_workers() {
    let (core, _entry, tokens) = hint_fixture(|_| {}).await;
    let response = reserve_pinned(&core, "plain", &tokens, 2).await;
    assert!(response.kv_hint.is_none());
}

/// The partition's hint-capability flag follows catalog membership: set by
/// the upsert that adds a capable worker, cleared by the delete that removes
/// the last one, unaffected by other partitions. Deleted workers leave the
/// catalog instead of lingering as `Unschedulable`.
#[tokio::test]
async fn hint_capability_tracks_catalog_membership() {
    use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
    use dynamo_kv_indexer::KvIndexerInterface;

    let (core, entry, tokens) = hint_fixture(|_| {}).await;
    let hashes: Vec<u64> = compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default())
        .into_iter()
        .map(|hash| hash.0)
        .collect();
    let seed_worker_1 = || async {
        entry
            .indexer
            .apply_event_routed(store_event(1, 0, 1, &[], &hashes, StorageTier::Device))
            .await
            .unwrap();
        if let Indexer::Single { primary, .. } = &entry.indexer {
            let _ = primary.flush().await;
        }
    };
    let capable = |worker_id: WorkerId| {
        let mut request = worker_with_kv_events(worker_id);
        hint_capable(&mut request);
        request
    };
    let flag = || entry.hint_capable_workers.load(Ordering::Relaxed);

    assert!(!flag());
    let response = reserve_pinned(&core, "before", &tokens, 2).await;
    assert!(response.kv_hint.is_none());

    // A capable worker in another partition does not flip this one.
    let mut other = capable(9);
    other.routing_group = "group-b".to_string();
    core.upsert_worker(other).await.expect("group-b upsert");
    assert!(!flag());

    // Re-registering both workers with hint capability enables hints.
    core.upsert_worker(capable(1)).await.expect("upsert 1");
    core.upsert_worker(capable(2)).await.expect("upsert 2");
    seed_worker_1().await;
    let response = reserve_pinned(&core, "enabled", &tokens, 2).await;
    assert!(
        response.kv_hint.is_some(),
        "capable partition attaches hints"
    );
    assert!(flag());

    // Deleting the capable workers clears the flag and drops their records.
    core.delete_worker(1).await.expect("delete 1");
    assert!(flag(), "worker 2 is still capable");
    assert_eq!(core.list_workers(None, None).len(), 2, "1 left the catalog");
    core.delete_worker(2).await.expect("delete 2");
    assert!(!flag());
    assert_eq!(
        core.list_workers(None, None).len(),
        1,
        "only group-b remains"
    );
    assert!(core.list_workers(Some("model"), Some("default")).is_empty());

    // Non-capable replacements keep the flag clear and hints off.
    core.upsert_worker(worker_with_kv_events(1))
        .await
        .expect("plain upsert 1");
    core.upsert_worker(worker_with_kv_events(2))
        .await
        .expect("plain upsert 2");
    seed_worker_1().await;
    assert!(!flag());
    let response = reserve_pinned(&core, "after", &tokens, 2).await;
    assert!(response.kv_hint.is_none());

    // Re-adding capable workers restores hints.
    core.upsert_worker(capable(1))
        .await
        .expect("upsert 1 again");
    core.upsert_worker(capable(2))
        .await
        .expect("upsert 2 again");
    seed_worker_1().await;
    assert!(flag());
    let response = reserve_pinned(&core, "restored", &tokens, 2).await;
    assert!(
        response.kv_hint.is_some(),
        "re-added capable worker restores hints"
    );
}

#[tokio::test]
async fn event_driven_indexer_does_not_record_bookings() {
    let core = local_core(test_config(true));
    core.upsert_worker(worker_with_kv_events(1))
        .await
        .expect("worker upsert");
    core.select_and_reserve(reserve_request("booked"))
        .await
        .expect("reserve");
    core.free_reservation("booked").await.expect("free");
    for _ in 0..3 {
        let response = core.select(select_request()).await.expect("select");
        assert_eq!(response.overlap.longest_matched, 0);
        tokio::task::yield_now().await;
    }
}

/// Picker that records what worker selection saw and always takes row 0.
struct CapturingPicker {
    observed: Arc<parking_lot::Mutex<Vec<SelectionObservation>>>,
}

#[derive(Debug, Clone)]
struct SelectionObservation {
    session_context: Option<SessionContext>,
    affinity_target: Option<WorkerAffinityTarget>,
    shared_beyond_device_blocks: Vec<u32>,
    /// Per row: worker, cache-owner blocks, cache-owner capacity.
    cache_owner: Vec<(WorkerId, Option<u64>, Option<u64>)>,
    /// Per row: worker, advertised `max_num_seqs`.
    max_num_seqs: Vec<(WorkerId, Option<u64>)>,
}

impl dynamo_worker_selection::WorkerPicker for CapturingPicker {
    fn required_worker_inputs(&self) -> dynamo_worker_selection::WorkerInputs {
        dynamo_worker_selection::WorkerInputs::CACHE | RESIDENT_BLOCKS
    }

    fn pick(
        &self,
        request: &dynamo_worker_selection::WorkerSelectionRequest<'_>,
        input: dynamo_worker_selection::WorkerInputView<'_>,
    ) -> Result<usize, crate::types::WorkerSelectionPolicyError> {
        self.observed.lock().push(SelectionObservation {
            session_context: request.info().session_context().cloned(),
            affinity_target: request.affinity_target(),
            shared_beyond_device_blocks: input
                .cache()
                .expect("CACHE inputs requested")
                .iter()
                .map(|cache| {
                    cache.shared_hits().map_or(0, |hits| {
                        hits.hits_beyond(cache.device_overlap_blocks().round().max(0.0) as u32)
                    })
                })
                .collect(),
            cache_owner: (0..input.len())
                .map(|row| {
                    let info = input.info(row).expect("row in range");
                    (
                        info.worker().worker_id,
                        input.cache_owner_blocks(row),
                        info.cache_owner_capacity_blocks(),
                    )
                })
                .collect(),
            max_num_seqs: (0..input.len())
                .map(|row| {
                    let info = input.info(row).expect("row in range");
                    (info.worker().worker_id, info.max_num_seqs())
                })
                .collect(),
        });
        Ok(0)
    }
}

fn capturing_policy_factory() -> (
    WorkerSelectionPolicyFactory,
    Arc<parking_lot::Mutex<Vec<SelectionObservation>>>,
) {
    let observed = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let factory_observed = Arc::clone(&observed);
    let factory: WorkerSelectionPolicyFactory = Arc::new(move |context| {
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            Vec::new(),
            Box::new(CapturingPicker {
                observed: Arc::clone(&factory_observed),
            }),
        )
    });
    (factory, observed)
}

/// KVCR occupancy reaches a policy through the real path: the worker catalog carries the
/// advertised capacity, and the partition's lower-tier index lends the owner's live count.
#[tokio::test]
async fn picker_reads_cache_owner_occupancy() {
    use dynamo_kv_events::event::RouterEvent;
    use dynamo_kv_indexer::{ResidencyProjection, ResidencyRoutingSnapshot};

    let (factory, observed) = capturing_policy_factory();
    let core = core_with(
        test_config(true),
        SelectionHost::default(),
        Some(factory),
        WorkerType::Aggregated,
        None,
    );
    for id in [1, 2] {
        core.upsert_worker(WorkerRequest {
            cache_owner_capacity_blocks: Some(1024),
            ..worker_with_kv_events(id)
        })
        .await
        .unwrap();
    }
    // Worker 1's KVCR instance holds two blocks; worker 2 has none attached.
    let entry = core.entry(&default_key()).unwrap();
    let event = store_event(1, 0, 1, &[], &[11, 12], StorageTier::HostPinned);
    entry
        .indexer
        .apply_event_routed(RouterEvent::with_cache_owner(
            1,
            event.event,
            StorageTier::HostPinned,
            cache_owner(1),
        ))
        .await
        .unwrap();
    entry
        .indexer
        .set_residency_routing_snapshot(ResidencyRoutingSnapshot::new(
            ResidencyProjection::new([(cache_owner(1), WorkerWithDpRank::new(1, 0))]).unwrap(),
            Vec::new(),
        ));
    entry.indexer.dump_events().await.unwrap();

    core.select(select_request()).await.unwrap();
    let mut seen = observed.lock()[0].cache_owner.clone();
    seen.sort_unstable();
    assert_eq!(seen, [(1, Some(2), Some(1024)), (2, None, Some(1024))]);
    core.shutdown();
}

/// An advertised `max_num_seqs` reaches a policy through the real path: the registration, the
/// worker catalog, and the scheduler config a row's `WorkerInfo` is read from.
#[tokio::test]
async fn picker_reads_max_num_seqs_from_the_worker_catalog() {
    let (factory, observed) = capturing_policy_factory();
    let core = core_with_host_and_policy(SelectionHost::default(), Some(factory));
    core.upsert_worker(WorkerRequest {
        max_num_seqs: Some(64),
        ..worker(1)
    })
    .await
    .unwrap();
    core.upsert_worker(worker(2)).await.unwrap();

    core.select(select_request()).await.unwrap();
    let mut seen = observed.lock()[0].max_num_seqs.clone();
    seen.sort_unstable();
    assert_eq!(seen, [(1, Some(64)), (2, None)]);
    core.shutdown();
}

/// `PATCH /workers/{id}` updates `max_num_seqs` as it does the other advertised capacities,
/// and a patch that omits it leaves the value unchanged.
#[tokio::test]
async fn patched_max_num_seqs_reaches_the_picker() {
    let (factory, observed) = capturing_policy_factory();
    let core = core_with_host_and_policy(SelectionHost::default(), Some(factory));
    core.upsert_worker(WorkerRequest {
        max_num_seqs: Some(64),
        ..worker(1)
    })
    .await
    .unwrap();

    for (patch, expected) in [
        (serde_json::json!({"max_num_seqs": 128}), Some(128)),
        (serde_json::json!({"total_kv_blocks": 4096}), Some(128)),
    ] {
        core.patch_worker(1, serde_json::from_value(patch).expect("worker patch"))
            .await
            .expect("patch worker");
        core.select(select_request()).await.unwrap();
        let seen = observed
            .lock()
            .last()
            .expect("a selection")
            .max_num_seqs
            .clone();
        assert_eq!(seen, [(1, expected)]);
    }
    core.shutdown();
}

#[rstest::rstest]
#[case(false)]
#[case(true)]
#[tokio::test]
async fn wire_explicit_pin_suppresses_affinity_context(#[case] reserve: bool) {
    let (factory, observed) = capturing_policy_factory();
    let core = core_with_host_and_policy(SelectionHost::default(), Some(factory));
    core.upsert_worker(worker(1)).await.unwrap();
    let target = WorkerWithDpRank::new(1, 0);

    for pinned in [true, false] {
        let response = if reserve {
            let mut request = reserve_request(if pinned { "explicit" } else { "affinity" });
            request.pinned_worker = pinned.then_some(target);
            request.affinity_target = Some(target.into());
            core.select_and_reserve(request).await.unwrap()
        } else {
            let mut request = select_request();
            request.pinned_worker = pinned.then_some(target);
            request.affinity_target = Some(target.into());
            core.select(request).await.unwrap()
        };
        assert_eq!(response.worker_id, target.worker_id);
        assert_eq!(response.dp_rank, target.dp_rank);
    }

    let observations = observed.lock();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[0].affinity_target, None);
    assert_eq!(observations[1].affinity_target, Some(target.into()));
}

#[tokio::test]
async fn wire_explicit_pin_does_not_report_affinity_overlap_loss() {
    let (core, entry, tokens) = hint_fixture(|_| {}).await;
    let (events_tx, mut events_rx) = mpsc::unbounded_channel();
    assert!(
        entry
            .scheduler
            .set_non_max_overlap_selection_observer(Arc::new(move |request_id, event| {
                events_tx.send((request_id.to_owned(), event)).unwrap();
            }))
    );
    let target = WorkerWithDpRank::new(2, 0);

    let mut request = reserve_request("explicit");
    request.prompt.token_ids = Some(tokens.clone());
    request.pinned_worker = Some(target);
    request.affinity_target = Some(target.into());
    let response = core.select_and_reserve(request).await.unwrap();
    assert_eq!(response.worker_id, target.worker_id);

    // Embedded hosts still forward a session-derived pin with its affinity target.
    let prompt = PromptRequest {
        token_ids: Some(tokens),
        ..PromptRequest::default()
    };
    let mut operation = lease_operation(prompt.view(), "affinity", true);
    operation.pinned_worker = Some(target);
    operation.affinity_target = Some(target.into());
    let SelectionOutcome::Selected(selected) = core.run_selection(operation).await.result.unwrap()
    else {
        panic!("affinity selection was rejected");
    };
    assert_eq!(selected.response.best_worker, target);
    assert_eq!(selected.response.selected_raw_cached_tokens, Some(0));
    assert_eq!(selected.response.max_raw_cached_tokens, Some(8));

    let (request_id, event) = tokio::time::timeout(Duration::from_secs(2), events_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(request_id, "affinity");
    assert_eq!(event.highest_overlap_worker, WorkerWithDpRank::new(1, 0));
    assert_eq!(event.selected_worker, target);
    assert!(event.overlap_blocks_lost() > 0.0);
    assert!(
        tokio::time::timeout(Duration::from_millis(200), events_rx.recv())
            .await
            .is_err()
    );
}

/// Picker that declares `inputs`, records the resident block count of row 0, and takes it.
struct ResidentBlocksRecorder {
    inputs: WorkerInputs,
    observed: Arc<parking_lot::Mutex<Vec<Option<u64>>>>,
}

impl WorkerPicker for ResidentBlocksRecorder {
    fn required_worker_inputs(&self) -> WorkerInputs {
        self.inputs
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        self.observed.lock().push(input.resident_blocks(0));
        Ok(0)
    }
}

fn resident_blocks_core(
    inputs: WorkerInputs,
) -> (SelectionCore, Arc<parking_lot::Mutex<Vec<Option<u64>>>>) {
    let observed = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let factory_observed = Arc::clone(&observed);
    let factory: WorkerSelectionPolicyFactory = Arc::new(move |context| {
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            Vec::new(),
            Box::new(ResidentBlocksRecorder {
                inputs,
                observed: Arc::clone(&factory_observed),
            }),
        )
    });
    let core = core_with(
        test_config(true),
        SelectionHost::default(),
        Some(factory),
        WorkerType::Aggregated,
        None,
    );
    (core, observed)
}

#[tokio::test]
async fn declaring_policy_reads_live_resident_blocks() {
    let (core, observed) =
        resident_blocks_core(WorkerInputs::CACHE | WorkerInputs::RESIDENT_BLOCKS);
    core.upsert_worker(worker_with_kv_events(1))
        .await
        .expect("worker upsert");
    let entry = core.entry(&default_key()).expect("entry");
    entry
        .indexer
        .apply_event_routed(store_event(
            1,
            0,
            1,
            &[],
            &[11, 12, 13],
            StorageTier::Device,
        ))
        .await
        .unwrap();
    entry.indexer.flush().await;

    core.select(select_request()).await.expect("select");
    assert_eq!(observed.lock().last(), Some(&Some(3)));
}

#[tokio::test]
async fn only_a_declaring_policy_tracks_resident_blocks() {
    let indexer = dynamo_kv_indexer::create_indexer(16, 1);
    let key = default_key();
    let track = |inputs| super::workers::track_resident_blocks(&key, inputs, &indexer);
    assert!(track(WorkerInputs::CACHE | WorkerInputs::LOAD).is_none());
    assert!(track(WorkerInputs::CACHE | WorkerInputs::RESIDENT_BLOCKS).is_some());
}

#[tokio::test]
async fn partition_rejects_resident_blocks_without_cache() {
    let (core, _) = resident_blocks_core(WorkerInputs::RESIDENT_BLOCKS);
    let record = core
        .upsert_worker(worker_with_kv_events(1))
        .await
        .expect("worker upsert");
    assert_eq!(record.lifecycle, WorkerLifecycle::Incomplete);
    assert!(
        record
            .not_schedulable_reasons
            .iter()
            .any(|reason| reason.contains("WorkerInputs::CACHE")),
        "{:?}",
        record.not_schedulable_reasons
    );
    assert!(
        core.index_registry.get_indexer(&default_key()).is_none(),
        "a rejected partition opened an indexer"
    );
}

// Keep clock- and poll-order tests independent of the native indexer thread.
struct ReadyIndexer;
#[async_trait::async_trait]
impl RemotePrimary for ReadyIndexer {
    async fn find_matches_by_tier(
        &self,
        _: Vec<LocalBlockHash>,
        _: bool,
    ) -> anyhow::Result<TieredMatchDetails> {
        Ok(TieredMatchDetails::default())
    }
    async fn record_routing_decision(
        &self,
        _: WorkerWithDpRank,
        _: RoutingDecisionHashes,
    ) -> anyhow::Result<()> {
        Ok(())
    }
    fn use_kv_events(&self) -> bool {
        true
    }
}
struct ReadyIngress;
#[async_trait::async_trait]
impl KvEventIngress for ReadyIngress {
    fn open(&self, _: &IndexRegistry, _: &RoutingPartitionId, _: u32) -> Indexer {
        Indexer::Remote {
            recurrent_layouts: Default::default(),
            primary: Arc::new(ReadyIndexer),
            approx: None,
            primary_records_routing_decisions: false,
        }
    }
}

type SharedCacheCalls = Arc<parking_lot::Mutex<Vec<(Vec<u32>, u32, Option<String>)>>>;

/// Shared cache that reports every block as a hit and records each query.
struct RecordingSharedCache {
    calls: SharedCacheCalls,
}

#[async_trait::async_trait]
impl SharedKvCache for RecordingSharedCache {
    async fn check_blocks(
        &self,
        tokens: &[u32],
        block_size: u32,
        cache_namespace: Option<&str>,
    ) -> Result<SharedCacheHits, dynamo_kv_indexer::KvRouterError> {
        self.calls.lock().push((
            tokens.to_vec(),
            block_size,
            cache_namespace.map(str::to_string),
        ));
        let blocks = (tokens.len() / block_size as usize) as u32;
        Ok(SharedCacheHits::from_hits(&vec![true; blocks as usize]))
    }
}

#[tokio::test]
async fn explicit_adapter_reservation_preserves_booking_without_demand_labels() {
    let (outbound_tx, mut outbound_rx) = mpsc::channel(16);
    let (inbound_tx, inbound_rx) = mpsc::channel(16);
    let channels = parking_lot::Mutex::new(Some(HostReplicaChannels {
        outbound: Some(outbound_tx),
        inbound_tx,
        inbound_rx,
        process_id: 7,
        ingress_observer: None,
    }));
    let core = core_with_host(SelectionHost {
        replication: HostReplication {
            channels: Some(Arc::new(move |_| channels.lock().take())),
            ..HostReplication::default()
        },
        ..SelectionHost::default()
    });
    core.upsert_worker(worker(2)).await.unwrap();
    let name = "dynamo-lora-legacy-alias";
    let mut prompt = prompt();
    prompt.lora_name = Some(name.into());
    core.create_reservation(ReservationRequest {
        worker_id: Some(2),
        prompt,
        ..replay_reservation("explicit-accounting")
    })
    .await
    .unwrap();
    let added = tokio::time::timeout(Duration::from_secs(5), outbound_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        added.data,
        ActiveSequenceEventData::AddRequest { .. }
    ));
    assert!(
        serde_json::to_value(&added)
            .unwrap()
            .get("lora_name")
            .is_none()
    );
    let scheduler = &core.entry(&default_key()).unwrap().scheduler;
    assert!(scheduler.has_request("explicit-accounting"));
    core.free_reservation("explicit-accounting").await.unwrap();
    let freed = tokio::time::timeout(Duration::from_secs(5), outbound_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(freed.data, ActiveSequenceEventData::Free));
    assert!(
        serde_json::to_value(&freed)
            .unwrap()
            .get("lora_name")
            .is_none()
    );
    assert!(!scheduler.has_request("explicit-accounting"));
}

#[tokio::test]
async fn eligibility_refresh_preserves_adapter_hash_isolation_and_reservation_replay() {
    for replay in [false, true] {
        let (outbound_tx, mut outbound_rx) = mpsc::channel(16);
        let (inbound_tx, inbound_rx) = mpsc::channel(16);
        let channels = parking_lot::Mutex::new(Some(HostReplicaChannels {
            outbound: Some(outbound_tx),
            inbound_tx,
            inbound_rx,
            process_id: 7,
            ingress_observer: None,
        }));
        let core = core_with_host(SelectionHost {
            replication: HostReplication {
                channels: Some(Arc::new(move |_| channels.lock().take())),
                ..HostReplication::default()
            },
            ..SelectionHost::default()
        });
        core.upsert_worker(worker(1)).await.unwrap();
        core.upsert_worker(worker(2)).await.unwrap();
        let mut prompt = prompt();
        let base_hashes = prompt.view().block_hashes_for_indexer(4, 0).unwrap();
        prompt.lora_name = Some("dynamo-lora-legacy-alias".into());
        let expected_hashes = prompt.view().block_hashes_for_indexer(4, 0).unwrap();
        assert_ne!(expected_hashes, base_hashes);
        let mut operation = lease_operation(prompt.view(), "accounting", true);
        operation.return_routing_hashes = true;
        operation.admission = if replay {
            SelectionAdmission::Query {
                request_id: Some("accounting".into()),
            }
        } else {
            SelectionAdmission::Book {
                selection_id: "accounting".into(),
            }
        };
        operation.replay_id = replay.then(|| "accounting".into());
        let refresh: crate::types::RequestEligibilityRefresh =
            Arc::new(|_| Some(Arc::new(HashSet::from([2]))));
        let SelectionOutcome::Selected(selected) = core
            .run_selection_with_refresh(operation, true, Some(refresh))
            .await
            .result
            .unwrap()
        else {
            panic!("selection must succeed");
        };
        assert_eq!(selected.response.best_worker.worker_id, 2);
        assert_eq!(selected.routing_hashes, Some(expected_hashes));
        if replay {
            assert!(outbound_rx.try_recv().is_err());
            core.create_reservation(replay_reservation("accounting"))
                .await
                .unwrap();
        }
        let added = tokio::time::timeout(Duration::from_secs(5), outbound_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            added.data,
            ActiveSequenceEventData::AddRequest { .. }
        ));
        assert!(
            serde_json::to_value(&added)
                .unwrap()
                .get("lora_name")
                .is_none()
        );
        let scheduler = &core.entry(&default_key()).unwrap().scheduler;
        assert!(scheduler.has_request("accounting"));
        core.free_reservation("accounting").await.unwrap();
        let freed = tokio::time::timeout(Duration::from_secs(5), outbound_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(freed.data, ActiveSequenceEventData::Free));
        assert!(
            serde_json::to_value(&freed)
                .unwrap()
                .get("lora_name")
                .is_none()
        );
        assert!(!scheduler.has_request("accounting"));
    }
}

#[rstest::rstest]
#[case::shutdown(true)]
#[case::completes(false)]
#[tokio::test(start_paused = true)]
async fn shutdown_interrupts_shared_cache_wait(#[case] shutdown: bool) {
    #[derive(Default)]
    struct PausedSharedCache {
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl SharedKvCache for PausedSharedCache {
        async fn check_blocks(
            &self,
            _: &[u32],
            _: u32,
            _: Option<&str>,
        ) -> Result<SharedCacheHits, dynamo_kv_indexer::KvRouterError> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(SharedCacheHits::from_hits(&[false]))
        }
    }

    let shared = Arc::new(PausedSharedCache::default());
    let core = Arc::new(core_with_host(SelectionHost {
        cache: HostCache {
            index: KvIndexSource::Owned(Arc::new(ReadyIngress)),
            shared: Some(shared.clone()),
        },
        ..SelectionHost::default()
    }));
    core.upsert_worker(worker(1)).await.unwrap();
    let entry = core.entry(&default_key()).unwrap();
    let request = {
        let core = core.clone();
        tokio::spawn(async move {
            core.select_and_reserve(reserve_request("shared-wait"))
                .await
        })
    };
    tokio::time::timeout(Duration::from_secs(1), shared.entered.notified())
        .await
        .expect("request did not reach the shared-cache wait");
    assert!(!entry.scheduler.has_request("shared-wait"));
    assert!(core.reservation_index.read().contains_key("shared-wait"));
    if shutdown {
        core.shutdown();
    } else {
        shared.release.notify_one();
    }
    let result = tokio::time::timeout(Duration::from_secs(1), request)
        .await
        .expect("request did not finish after shutdown or shared-cache release")
        .unwrap();
    if shutdown {
        assert!(matches!(
            result,
            Err(SelectionError::Scheduler(
                KvSchedulerError::SubscriberShutdown
            ))
        ));
        assert!(core.reservation_index.read().get("shared-wait").is_none());
        assert!(!entry.scheduler.has_request("shared-wait"));
    } else {
        result.expect("live request should complete normally");
        core.free_reservation("shared-wait").await.unwrap();
    }
}

#[tokio::test]
async fn shared_cache_hits_reach_worker_selection() {
    let calls: SharedCacheCalls = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let (factory, observed) = capturing_policy_factory();
    let core = core_with_host_and_policy(
        SelectionHost {
            cache: HostCache {
                shared: Some(Arc::new(RecordingSharedCache {
                    calls: Arc::clone(&calls),
                })),
                ..HostCache::default()
            },
            ..SelectionHost::default()
        },
        Some(factory),
    );
    core.upsert_worker(worker(1)).await.expect("worker upsert");

    let mut request = select_request();
    request.prompt.cache_namespace = Some("tenant-a".to_string());
    core.select(request).await.expect("select");

    assert_eq!(
        calls.lock().as_slice(),
        &[(vec![1, 2, 3, 4], 4, Some("tenant-a".to_string()))]
    );
    let observations = observed.lock().clone();
    assert_eq!(observations.len(), 1);
    // One block in the prompt, no device overlap, so the whole prompt is a
    // shared-cache hit beyond the device prefix.
    assert_eq!(observations[0].shared_beyond_device_blocks, vec![1]);

    // Load projection does not consult the shared cache.
    core.potential_loads(PotentialLoadsRequest {
        model_name: "model".to_string(),
        routing_group: "default".to_string(),
        prompt: prompt(),
        router_config_override: None,
    })
    .await
    .expect("potential loads");
    assert_eq!(calls.lock().len(), 1);

    // Prompts without raw tokens cannot be checked against the shared cache.
    let mut request = select_request();
    request.prompt = PromptRequest {
        token_ids: None,
        block_hashes: Some(vec![11]),
        sequence_hashes: Some(vec![101]),
        isl_tokens: Some(4),
        ..PromptRequest::default()
    };
    core.select(request).await.expect("select");
    assert_eq!(calls.lock().len(), 1);
    assert_eq!(observed.lock()[1].shared_beyond_device_blocks, vec![0]);

    // Shared-cache keys carry no adapter, so a LoRA request skips the lookup.
    let mut request = select_request();
    request.prompt.lora_name = Some("adapter-a".to_string());
    core.select(request).await.expect("select");
    assert_eq!(calls.lock().len(), 1);
    assert_eq!(observed.lock()[2].shared_beyond_device_blocks, vec![0]);
}

#[tokio::test]
async fn session_context_reaches_worker_selection() {
    use super::super::types::SelectionSessionContext;

    let (factory, observed) = capturing_policy_factory();
    let core = core_with_host_and_policy(SelectionHost::default(), Some(factory));
    core.upsert_worker(worker(1)).await.expect("worker upsert");

    let agent_headers = Arc::new(std::collections::BTreeMap::from([(
        "x-claude-code-request-class".to_string(),
        vec!["subagent".to_string(), "future-class".to_string()],
    )]));
    let session_context = SelectionSessionContext {
        session_id: "child-session".to_string(),
        parent_session_id: Some("root-session".to_string()),
        session_final: Some(true),
        input_trigger: Some(super::super::types::SelectionInputTrigger::ToolResult),
        agent_headers: Some(Arc::clone(&agent_headers)),
    };
    let mut request = select_request();
    request.session_id = Some("ignored-legacy".to_string());
    request.session_context = Some(session_context.clone());
    core.select(request).await.expect("select");

    let mut request = reserve_request("structured-session-reservation");
    request.session_context = Some(session_context);
    core.select_and_reserve(request)
        .await
        .expect("select and reserve with headers");

    let mut request = reserve_request("legacy-session-reservation");
    request.session_id = Some("legacy-only".to_string());
    core.select_and_reserve(request)
        .await
        .expect("select and reserve");

    let observations = observed.lock();
    for observation in &observations[..2] {
        let context = observation
            .session_context
            .as_ref()
            .expect("structured session context");
        assert_eq!(context.session_id(), "child-session");
        assert_eq!(context.parent_session_id(), Some("root-session"));
        assert_eq!(context.session_final(), Some(true));
        assert_eq!(
            context.input_trigger(),
            Some(crate::types::WorkerSelectionInputTrigger::ToolResult)
        );
        assert!(std::ptr::eq(
            context.agent_headers(),
            agent_headers.as_ref()
        ));
    }

    let legacy = observations[2]
        .session_context
        .as_ref()
        .expect("legacy session context");
    assert_eq!(legacy.session_id(), "legacy-only");
    assert_eq!(legacy.parent_session_id(), None);
    assert!(legacy.agent_headers().is_empty());
}

#[tokio::test]
async fn full_affinity_table_routes_without_pinning() {
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let entry = core.entry(&default_key()).expect("entry");
    let table = SessionAffinity::with_config(SessionAffinityConfig {
        max_entries: 1,
        max_session_id_bytes: 256,
        ..SessionAffinityConfig::new(Duration::from_secs(60))
    })
    .expect("affinity table");
    assert!(entry.affinity.set(table).is_ok());

    for (selection_id, session_id) in [("first", "s1"), ("second", "s2")] {
        let mut request = reserve_request(selection_id);
        request.session_id = Some(session_id.to_string());
        core.select_and_reserve(request)
            .await
            .expect("a full affinity table must not fail selection");
    }
    assert_eq!(
        core.reservation_index
            .read()
            .values()
            .filter(|r| r._affinity_lease.is_some())
            .count(),
        1
    );
}

/// Both `HostLoad` providers reach the scheduler; their semantics are pinned
/// by the `scheduling::queue` unit tests.
#[tokio::test]
async fn injected_load_providers_restrict_selection() {
    let available: Arc<parking_lot::Mutex<Option<Arc<HashSet<WorkerId>>>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let provider_state = Arc::clone(&available);
    let core = core_with_host(SelectionHost {
        load: HostLoad {
            available_workers: Some(Arc::new(move || provider_state.lock().clone())),
            overloaded_workers: Some(Arc::new(|| Some(Arc::new(HashSet::from([1]))))),
            ..HostLoad::default()
        },
        ..SelectionHost::default()
    });
    for worker_id in [1, 2, 3] {
        core.upsert_worker(worker(worker_id))
            .await
            .expect("worker upsert");
    }

    // The overloaded worker is excluded while availability is unrestricted.
    for _ in 0..4 {
        let response = core.select(select_request()).await.expect("select");
        assert_ne!(response.worker_id, 1);
    }
    // The availability provider narrows the remaining candidates.
    for only in [2, 3] {
        *available.lock() = Some(Arc::new(HashSet::from([only])));
        for _ in 0..4 {
            let response = core.select(select_request()).await.expect("select");
            assert_eq!(response.worker_id, only);
        }
    }
}

#[rstest::rstest]
#[case(1)]
#[case(2)]
#[tokio::test]
async fn selection_sees_cache_after_last_worker_replacement(#[case] indexer_threads: usize) {
    let core = local_core_with(test_config(true), indexer_threads, CancellationToken::new());
    let key = default_key();
    let request = || {
        let mut request = select_request();
        request.prompt.token_ids = None;
        request.prompt.block_hashes = Some(vec![11]);
        request.prompt.sequence_hashes = Some(vec![101]);
        request.prompt.isl_tokens = Some(4);
        request
    };

    // Exercise an in-place update, then removing the last worker and adding a new one.
    // An in-place update whose listener endpoints are unchanged keeps the rank's
    // listener and index rows; only a replacement starts from an empty cache.
    for (worker_id, cached_before_store) in [(1, 0), (1, 4), (2, 0)] {
        if worker_id == 2 {
            core.delete_worker(1).await.expect("delete last worker");
        }
        core.upsert_worker(worker_with_kv_events(worker_id))
            .await
            .expect("worker upsert");
        assert_eq!(
            core.select(request()).await.unwrap().overlap.gpu,
            cached_before_store
        );

        // Write through the registry used by listeners, not the selector's saved reference.
        let indexer = core
            .index_registry
            .get_indexer(&key)
            .unwrap()
            .indexer
            .clone();
        indexer
            .apply_event_routed(store_event(
                worker_id,
                0,
                1,
                &[],
                &[11],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        indexer.dump_events().await.expect("flush indexer");
        let selected = core.select(request()).await.expect("select cached worker");
        assert_eq!(selected.worker_id, worker_id);
        assert_eq!(selected.overlap.gpu, 4);
    }
    core.shutdown();
}

#[tokio::test]
async fn shutdown_reports_not_ready_and_rejects_new_work() {
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    assert!(core.ready().ready);

    core.shutdown();

    let ready = core.ready();
    assert!(!ready.ready);
    assert_eq!(ready.schedulable_workers, 1);

    let upsert_error = core
        .upsert_worker(worker(2))
        .await
        .expect_err("upsert should fail after shutdown");
    assert_shutdown_error(upsert_error);

    let patch = serde_json::from_value(serde_json::json!({
        "endpoint": "http://worker-1:9000"
    }))
    .expect("worker patch");
    let patch_error = core
        .patch_worker(1, patch)
        .await
        .expect_err("patch should fail after shutdown");
    assert_shutdown_error(patch_error);

    let select_error = core
        .select(select_request())
        .await
        .expect_err("selection should fail after shutdown");
    assert_shutdown_error(select_error);

    let reservation_error = core
        .create_reservation(ReservationRequest {
            worker_id: Some(1),
            prompt: prompt(),
            ..replay_reservation("res-after-shutdown")
        })
        .await
        .expect_err("reservation should fail after shutdown");
    assert_shutdown_error(reservation_error);

    assert_eq!(core.list_workers(None, None).len(), 1);
    assert_eq!(core.loads(None, None).len(), 1);
    let deleted = tokio::time::timeout(Duration::from_secs(5), core.delete_worker(1))
        .await
        .expect("delete must not wait for a stopped config monitor")
        .expect("delete should remain available after shutdown");
    assert_eq!(deleted.lifecycle, WorkerLifecycle::Unschedulable);
}

#[tokio::test]
async fn queued_selection_errors_on_shutdown() {
    let core = saturated_core();

    let record = core.upsert_worker(worker(1)).await.expect("worker upsert");
    assert_eq!(record.lifecycle, WorkerLifecycle::Schedulable);
    core.select_and_reserve(reserve_request("res-a"))
        .await
        .expect("initial reservation");

    let queued_core = core.clone();
    let queued = tokio::spawn(async move { queued_core.select(select_request()).await });
    wait_for_pending_selection(&core).await;

    core.shutdown();
    let err = tokio::time::timeout(Duration::from_secs(1), queued)
        .await
        .expect("queued selection timed out")
        .expect("queued selection task panicked")
        .expect_err("queued selection should fail");

    assert!(matches!(
        err,
        SelectionError::Scheduler(KvSchedulerError::SubscriberShutdown)
    ));
}

#[tokio::test]
async fn uncached_selection_stays_uncached_after_queue_refresh_deadline() {
    let shared_queries = SharedCacheCalls::default();
    let mut config = test_router_config(false, Some(0.0));
    config.selection = config.selection.with_shared_cache_multiplier(Some(0.0));
    let mut host = SelectionHost::default();
    host.cache.shared = Some(Arc::new(RecordingSharedCache {
        calls: Arc::clone(&shared_queries),
    }));
    let core = Arc::new(core_with(config, host, None, WorkerType::Aggregated, None));
    core.upsert_worker(worker(1)).await.unwrap();
    let mut held = reserve_request("held");
    held.prompt.token_ids = Some((1..=8).collect());
    assert_eq!(
        core.select_and_reserve(held)
            .await
            .unwrap()
            .effective_prefill_tokens,
        8
    );
    let input = prompt();
    let block_hashes = input.view().block_hashes_for_indexer(4, 0).unwrap();
    let entry = core.entry(&default_key()).unwrap();
    assert!(entry.indexer.supports_overlap_refresh());
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let cached = entry
                .indexer
                .find_tiered_matches(block_hashes.clone())
                .await
                .unwrap();
            if cached
                .device
                .overlap_scores
                .scores
                .get(&WorkerWithDpRank::new(1, 0))
                == Some(&1)
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(shared_queries.lock().len(), 1);
    let refresh_after = crate::overlap_refresh::read_overlap_refresh_after()
        .expect("overlap refresh must be enabled for this regression");
    tokio::time::pause();
    let queued_core = Arc::clone(&core);
    let queued = tokio::spawn(async move {
        let input = prompt();
        let mut operation = lease_operation(input.view(), "uncached", true);
        operation.return_routing_hashes = true;
        queued_core
            .run_selection_with_cache_credit(operation, false)
            .await
            .result
            .unwrap()
    });
    wait_for_pending_selection(&core).await;
    tokio::time::advance(refresh_after + Duration::from_secs(1)).await;
    tokio::time::resume();
    core.free_reservation("held").await.unwrap();
    let SelectionOutcome::Selected(selected) = tokio::time::timeout(Duration::from_secs(1), queued)
        .await
        .unwrap()
        .unwrap()
    else {
        panic!("queued request rejected");
    };
    assert_eq!(selected.response.cached_tokens, 0);
    assert_eq!(selected.effective_prefill_tokens, 4);
    assert_eq!(
        selected.routing_hashes.as_deref(),
        Some(block_hashes.as_slice())
    );
    assert!(selected.kv_hint.is_none());
    assert!(selected.shared_cache_hits.is_none());
    assert_eq!(shared_queries.lock().len(), 1);
    drop(selected);
    wait_until("uncached booking release", || {
        !entry.scheduler.has_request("uncached")
    })
    .await;
    core.shutdown();
}

#[tokio::test]
async fn booking_is_freed_when_selected_worker_drained_while_queued() {
    let core = saturated_core();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let entry = core.entry(&default_key()).expect("entry");
    core.select_and_reserve(reserve_request("res-a"))
        .await
        .expect("initial reservation");

    let queued_core = core.clone();
    let queued = tokio::spawn(async move {
        queued_core
            .select_and_reserve(reserve_request("queued"))
            .await
    });
    wait_for_pending_selection(&core).await;
    // First half of `delete_worker`: the worker drains while the request waits.
    core.catalog
        .set_lifecycle(1, WorkerLifecycle::Draining, Vec::new());
    core.free_reservation("res-a").await.expect("free res-a");

    let err = tokio::time::timeout(Duration::from_secs(2), queued)
        .await
        .expect("queued selection timed out")
        .expect("task panicked")
        .expect_err("drained worker is not schedulable");
    assert!(
        matches!(&err, SelectionError::Internal(m) if m.contains("no longer schedulable")),
        "{err:?}"
    );
    wait_until("booking release", || !entry.scheduler.has_request("queued")).await;
}

/// The embedded host dispatches by worker id, so a worker that drains
/// while the request queues still comes back selected: the transport
/// reports the departure and migration takes over.
#[tokio::test]
async fn lease_admission_keeps_a_selection_whose_worker_drained_while_queued() {
    let core = saturated_core();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let entry = core.entry(&default_key()).expect("entry");
    core.select_and_reserve(reserve_request("res-a"))
        .await
        .expect("initial reservation");

    let queued_core = core.clone();
    let queued = tokio::spawn(async move {
        let req = reserve_request("queued");
        let run = queued_core
            .run_selection(lease_operation(req.prompt.view(), "queued", false))
            .await;
        match run.result {
            Ok(SelectionOutcome::Selected(selected)) => (
                selected.response.best_worker.worker_id,
                selected.endpoint,
                selected.booking.is_some(),
            ),
            Ok(SelectionOutcome::QueueRejected { .. }) => panic!("queue rejected"),
            Err(error) => panic!("lease selection failed: {error:?}"),
        }
    });
    wait_for_pending_selection(&core).await;
    core.catalog
        .set_lifecycle(1, WorkerLifecycle::Draining, Vec::new());
    core.free_reservation("res-a").await.expect("free res-a");

    let (worker_id, endpoint, leased) = tokio::time::timeout(Duration::from_secs(2), queued)
        .await
        .expect("queued selection timed out")
        .expect("task panicked");
    assert_eq!(worker_id, 1);
    assert_eq!(endpoint, None);
    assert!(leased, "lease admission returns the booking's lease");
    // The lease was dropped with the selection, so the booking is gone.
    wait_until("booking release", || !entry.scheduler.has_request("queued")).await;
}

/// A `Lease` admission hands the booking to the host: no index row, no
/// booked hashes, and nothing recorded into the approximate primary that
/// `Book` feeds.
#[tokio::test]
async fn lease_admission_installs_no_index_row_and_records_nothing() {
    let core = local_core(test_config(false));
    core.upsert_worker(WorkerRequest {
        total_kv_blocks: Some(2048),
        ..worker(1)
    })
    .await
    .expect("worker upsert");
    let key = default_key();
    let entry = core.entry(&key).expect("entry");

    let req = reserve_request("leased");
    let run = core
        .run_selection(lease_operation(req.prompt.view(), "leased", true))
        .await;
    let Ok(SelectionOutcome::Selected(selected)) = run.result else {
        panic!("lease selection failed");
    };
    assert!(entry.scheduler.has_request("leased"));
    assert!(
        core.reservation_index.read().is_empty(),
        "a lease admission installs no index row"
    );
    assert!(
        selected.booking.is_some(),
        "the booking's handle goes to the host"
    );
    assert!(selected.sequence_hashes.is_none());
    assert!(selected.routing_hashes.is_none());
    assert!(selected.endpoint.is_none());
    assert!(selected.total_kv_blocks.is_none());
    // Nothing was recorded for the leased prompt: once the indexer has
    // applied everything enqueued so far, a query restricted to the booked
    // worker sees no cached blocks.
    entry.indexer.flush().await;
    let mut probe = select_request();
    probe.allowed_worker_ids = Some(HashSet::from([1]));
    let probe = core.select(probe).await.expect("select");
    assert_eq!(
        probe.overlap.longest_matched, 0,
        "a lease admission records nothing into the indexer"
    );

    drop(selected);
    wait_until("booking release", || !entry.scheduler.has_request("leased")).await;
}

#[tokio::test]
async fn dropped_selection_future_frees_its_booking() {
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let key = default_key();
    let entry = core.entry(&key).expect("entry");

    // Drive the selection by hand so the actor's response is delivered but
    // never consumed: poll until the booking exists, then drop the future.
    let mut selection = Box::pin(core.select_and_reserve(reserve_request("dropped")));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    wait_until("scheduler booking", || {
        if entry.scheduler.has_request("dropped") {
            return true;
        }
        assert!(
            selection.as_mut().poll(&mut context).is_pending(),
            "selection completed before the booking was observed"
        );
        false
    })
    .await;
    assert!(
        core.reservation_index
            .read()
            .get("dropped")
            .is_some_and(|reservation| reservation.booking.is_none()),
        "the id is claimed while its booking is in flight"
    );
    drop(selection);

    wait_until("booking release", || {
        !entry.scheduler.has_request("dropped")
    })
    .await;
    assert!(core.reservation_index.read().get("dropped").is_none());
}

#[rstest::rstest]
#[case::lookup_shutdown(true, false, true, false)]
#[case::lookup_completes(true, false, false, false)]
#[case::record_shutdown(false, false, true, false)]
#[case::record_completes(false, false, false, false)]
#[case::explicit_record_shutdown(false, true, true, false)]
#[case::explicit_record_completes(false, true, false, false)]
#[case::record_error(false, false, false, true)]
#[case::explicit_record_error(false, true, false, true)]
#[tokio::test(start_paused = true)]
async fn shutdown_interrupts_indexer_waits(
    #[case] block_lookup: bool,
    #[case] explicit: bool,
    #[case] shutdown: bool,
    #[case] record_error: bool,
) {
    struct PausedIndexer {
        block_lookup: bool,
        record_error: bool,
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl RemotePrimary for PausedIndexer {
        async fn find_matches_by_tier(
            &self,
            _: Vec<LocalBlockHash>,
            _: bool,
        ) -> anyhow::Result<TieredMatchDetails> {
            if self.block_lookup {
                self.entered.notify_one();
                self.release.notified().await;
            }
            Ok(TieredMatchDetails::default())
        }

        async fn record_routing_decision(
            &self,
            _: WorkerWithDpRank,
            _: RoutingDecisionHashes,
        ) -> anyhow::Result<()> {
            if !self.block_lookup {
                self.entered.notify_one();
                self.release.notified().await;
            }
            if self.record_error {
                anyhow::bail!("injected routing-record failure");
            }
            Ok(())
        }

        fn use_kv_events(&self) -> bool {
            false
        }
    }

    struct PausedIngress(Arc<PausedIndexer>);
    #[async_trait::async_trait]
    impl KvEventIngress for PausedIngress {
        fn open(&self, _: &IndexRegistry, _: &RoutingPartitionId, _: u32) -> Indexer {
            Indexer::Remote {
                recurrent_layouts: Default::default(),
                primary: self.0.clone(),
                approx: None,
                primary_records_routing_decisions: true,
            }
        }
    }

    let indexer = Arc::new(PausedIndexer {
        block_lookup,
        record_error,
        entered: tokio::sync::Notify::new(),
        release: tokio::sync::Notify::new(),
    });
    let core = Arc::new(core_with(
        test_config(false),
        SelectionHost {
            cache: HostCache {
                index: KvIndexSource::Owned(Arc::new(PausedIngress(indexer.clone()))),
                shared: None,
            },
            ..SelectionHost::default()
        },
        None,
        WorkerType::Aggregated,
        None,
    ));
    core.upsert_worker(worker(1)).await.unwrap();
    let entry = core.entry(&default_key()).unwrap();
    let request = {
        let core = core.clone();
        tokio::spawn(async move {
            if explicit {
                core.create_reservation(ReservationRequest {
                    worker_id: Some(1),
                    prompt: prompt(),
                    ..replay_reservation("in-flight")
                })
                .await
                .map(|_| ())
            } else {
                core.select_and_reserve(reserve_request("in-flight"))
                    .await
                    .map(|_| ())
            }
        })
    };
    tokio::time::timeout(Duration::from_secs(1), indexer.entered.notified())
        .await
        .expect("request did not reach the indexer wait");
    assert_eq!(entry.scheduler.has_request("in-flight"), !block_lookup);
    assert!(core.reservation_index.read().contains_key("in-flight"));

    if shutdown {
        core.shutdown();
    } else {
        indexer.release.notify_one();
    }
    let result = tokio::time::timeout(Duration::from_secs(1), request)
        .await
        .expect("request did not finish after shutdown or indexer release")
        .unwrap();
    if shutdown {
        assert!(matches!(
            result,
            Err(SelectionError::Scheduler(
                KvSchedulerError::SubscriberShutdown
            ))
        ));
        wait_until("cancelled booking release", || {
            !entry.scheduler.has_request("in-flight")
        })
        .await;
        assert!(core.reservation_index.read().get("in-flight").is_none());
    } else {
        result.expect("live request should complete normally");
        assert!(entry.scheduler.has_request("in-flight"));
        core.free_reservation("in-flight").await.unwrap();
    }
}

/// The routing-decision record is an await between the booking (and the
/// session commit) and the index install; the armed lease, not lock
/// discipline, covers it. Dropping the run there frees the booking and
/// releases the id claim.
#[tokio::test]
async fn dropped_book_selection_during_routing_record_frees_booking_and_claim() {
    use dynamo_kv_indexer::RemotePrimary;
    use dynamo_kv_indexer::TieredMatchDetails;
    struct PausedRecord {
        entered: AtomicBool,
        release: tokio::sync::Notify,
    }
    #[async_trait::async_trait]
    impl RemotePrimary for PausedRecord {
        async fn find_matches_by_tier(
            &self,
            _: Vec<LocalBlockHash>,
            _: bool,
        ) -> anyhow::Result<TieredMatchDetails> {
            Ok(TieredMatchDetails::default())
        }
        async fn record_routing_decision(
            &self,
            _: WorkerWithDpRank,
            _: RoutingDecisionHashes,
        ) -> anyhow::Result<()> {
            self.entered.store(true, Ordering::Release);
            self.release.notified().await;
            Ok(())
        }
        fn use_kv_events(&self) -> bool {
            false
        }
    }
    struct PausedRecordIngress(Arc<PausedRecord>);
    #[async_trait::async_trait]
    impl KvEventIngress for PausedRecordIngress {
        fn open(&self, _: &IndexRegistry, _: &RoutingPartitionId, _: u32) -> Indexer {
            Indexer::Remote {
                recurrent_layouts: Default::default(),
                primary: self.0.clone(),
                approx: None,
                primary_records_routing_decisions: true,
            }
        }
    }
    let record = Arc::new(PausedRecord {
        entered: AtomicBool::new(false),
        release: tokio::sync::Notify::new(),
    });
    let core = core_with(
        test_config(false),
        SelectionHost {
            cache: HostCache {
                index: KvIndexSource::Owned(Arc::new(PausedRecordIngress(record.clone()))),
                shared: None,
            },
            ..SelectionHost::default()
        },
        None,
        WorkerType::Aggregated,
        Some(
            SessionAffinityConfig::new(Duration::from_secs(10))
                .with_mode(SessionAffinityMode::Hard),
        ),
    );
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let key = default_key();
    let entry = core.entry(&key).expect("entry");

    // Poll by hand until the booking exists and the record is awaited.
    let mut selection = Box::pin(core.select_and_reserve(session_reservation("recording", "s")));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    wait_until("routing record entered", || {
        if record.entered.load(Ordering::Acquire) {
            return true;
        }
        assert!(
            selection.as_mut().poll(&mut context).is_pending(),
            "selection completed before the routing record was entered"
        );
        false
    })
    .await;
    assert!(entry.scheduler.has_request("recording"));
    assert!(
        core.reservation_index
            .read()
            .get("recording")
            .is_some_and(|reservation| reservation.booking.is_none()),
        "the id is still a claim while the record is in flight"
    );
    assert_eq!(
        bound_worker(&core, "s"),
        Some(1),
        "the session commits before the record"
    );
    drop(selection);

    wait_until("booking release", || {
        !entry.scheduler.has_request("recording")
    })
    .await;
    assert!(
        core.reservation_index.read().get("recording").is_none(),
        "the claim is released with the booking"
    );
}

#[tokio::test]
async fn same_selection_id_in_two_partitions_is_a_conflict() {
    let core = local_core(test_config(false));
    for (worker_id, routing_group) in [(1, "group-a"), (2, "group-b")] {
        let mut request = worker(worker_id);
        request.routing_group = routing_group.to_string();
        core.upsert_worker(request).await.expect("worker upsert");
    }
    let mut first = reserve_request("shared");
    first.routing_group = "group-a".to_string();
    core.select_and_reserve(first).await.expect("first booking");

    let mut second = reserve_request("shared");
    second.routing_group = "group-b".to_string();
    let err = core
        .select_and_reserve(second)
        .await
        .expect_err("a live id cannot be booked again");
    assert!(matches!(err, SelectionError::Conflict(_)), "{err:?}");

    let (entry, _) = core
        .indexed_booking("shared")
        .expect("first booking indexed");
    assert_eq!(entry.key.routing_group, "group-a");
    assert!(entry.scheduler.has_request("shared"));
    assert!(
        !core
            .entry(&RoutingPartitionId::new("model", "group-b"))
            .expect("entry")
            .scheduler
            .has_request("shared")
    );
}

#[tokio::test]
async fn explicit_reservation_of_a_live_id_is_a_conflict() {
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(reserve_request("taken"))
        .await
        .expect("booking");
    let err = core
        .create_reservation(ReservationRequest {
            worker_id: Some(1),
            prompt: prompt(),
            ..replay_reservation("taken")
        })
        .await
        .expect_err("explicit booking of a live id");
    assert!(matches!(err, SelectionError::Conflict(_)), "{err:?}");
}

#[test]
fn index_observer_replaces_stale_and_claimed_rows_of_its_partition() {
    use crate::types::AttemptId;
    let index = Arc::new(RwLock::new(HashMap::new()));
    let partition = default_key();
    let observer = ReservationIndexObserver {
        index: Arc::clone(&index),
        partition: partition.clone(),
        host: None,
    };
    let booking = |attempt: u64| SchedulerBookingDescriptor {
        request_id: "shared".to_string(),
        worker: WorkerWithDpRank::new(1, 0),
        attempt_id: AttemptId::for_testing(attempt),
    };
    let row =
        |partition: &RoutingPartitionId, booking: Option<SchedulerBookingDescriptor>| Reservation {
            partition: partition.clone(),
            claim_id: booking.is_none().then_some(0),
            booking,
            _affinity_lease: None,
        };

    // A stale row (its booking expired before the sweep ran) yields to the mirror.
    index
        .write()
        .insert("shared".to_string(), row(&partition, Some(booking(1))));
    observer.admitted(booking(2));
    assert_eq!(index.read()["shared"].booking, Some(booking(2)));

    // A completion for the replaced booking leaves the live mirror alone.
    observer.completed(&booking(1));
    assert!(index.read().contains_key("shared"));
    observer.completed(&booking(2));
    assert!(!index.read().contains_key("shared"));

    // A claim whose local booking is about to fail also yields, and dropping
    // that claim keeps the mirror.
    let claim = ReservationClaim {
        index: &index,
        selection_id: "shared".to_string(),
        claim_id: 0,
        armed: true,
    };
    index
        .write()
        .insert("shared".to_string(), row(&partition, None));
    observer.admitted(booking(3));
    drop(claim);
    assert_eq!(index.read()["shared"].booking, Some(booking(3)));

    // Another partition's row is never replaced.
    let other = RoutingPartitionId::new("model", "other");
    index
        .write()
        .insert("shared".to_string(), row(&other, Some(booking(4))));
    observer.admitted(booking(5));
    assert_eq!(index.read()["shared"].booking, Some(booking(4)));
}

#[tokio::test]
async fn index_observer_releases_displaced_affinity_after_unlock() {
    use crate::types::AttemptId;
    use dynamo_session_affinity::{AffinityReplicaSink, AffinityVersion};

    struct UnlockedIndexSink {
        index: Arc<ReservationIndex>,
        published: AtomicBool,
    }

    impl AffinityReplicaSink for UnlockedIndexSink {
        fn publish(&self, _: &str, _: WorkerAffinityTarget, _: AffinityVersion) {
            assert!(self.index.try_write().is_some(), "index must be unlocked");
            self.published.store(true, Ordering::Relaxed);
        }
    }

    let core = core_with_session_affinity();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(session_reservation("shared", "s"))
        .await
        .expect("local booking");
    let (entry, booking) = core.indexed_booking("shared").expect("indexed booking");
    // A scheduler release that bypasses the core leaves a stale indexed lease.
    entry.scheduler.free_if_booking(&booking).await.unwrap();
    let table = entry.affinity.get().expect("affinity table");
    let sink = Arc::new(UnlockedIndexSink {
        index: Arc::clone(&core.reservation_index),
        published: AtomicBool::new(false),
    });
    assert!(table.enable_replication(1, sink.clone()));
    let replacement = SchedulerBookingDescriptor {
        attempt_id: AttemptId::for_testing(999),
        ..booking
    };
    let observer = ReservationIndexObserver {
        index: Arc::clone(&core.reservation_index),
        partition: default_key(),
        host: None,
    };
    observer.admitted(replacement.clone());

    assert!(sink.published.load(Ordering::Relaxed));
    assert_eq!(table.lease_count("s"), Some(0));
    assert_eq!(
        core.reservation_index.read()["shared"].booking,
        Some(replacement)
    );
}

#[rstest::rstest]
#[tokio::test]
async fn replaced_claim_cannot_remove_or_overwrite_a_new_reservation(
    #[values("drop", "pending", "installed")] replacement: &str,
) {
    use crate::types::AttemptId;
    let core = local_core(test_config(false));
    let key = default_key();
    core.upsert_worker(worker(1)).await.unwrap();
    let other_key = RoutingPartitionId::new("model", "other");
    core.upsert_worker(WorkerRequest {
        routing_group: other_key.routing_group.clone(),
        ..worker(2)
    })
    .await
    .unwrap();
    // Both partitions have registered slots before the controlled race.
    for key in [&key, &other_key] {
        let mut warm = reserve_request("warm");
        warm.routing_group = key.routing_group.clone();
        core.select_and_reserve(warm).await.unwrap();
        core.free_reservation("warm").await.unwrap();
    }
    let old = core.claim_reservation("shared", &key).unwrap();
    let observer = ReservationIndexObserver {
        index: Arc::clone(&core.reservation_index),
        partition: key.clone(),
        host: None,
    };
    let peer = SchedulerBookingDescriptor {
        request_id: "shared".to_string(),
        worker: WorkerWithDpRank::new(1, 0),
        attempt_id: AttemptId::for_testing(999),
    };
    observer.admitted(peer.clone());
    observer.completed(&peer);
    let new = core.claim_reservation("shared", &other_key).unwrap();
    let request = |worker_id| SequenceRequest {
        request_id: "shared".to_string(),
        worker: WorkerWithDpRank::new(worker_id, 0),
        token_sequence: Some(vec![1, 2]),
        track_prefill_tokens: false,
        expected_output_tokens: None,
        prefill_load_hint: None,
    };
    let old_entry = core.entry(&key).unwrap();
    let new_entry = core.entry(&other_key).unwrap();
    let new_id = new.claim_id;
    let mut new = Some(new);
    if replacement == "installed" {
        let booking = new_entry
            .scheduler
            .add_request_if_registered_guarded(request(2))
            .unwrap();
        new.take().unwrap().install(booking, None).unwrap();
    }
    if replacement != "drop" {
        let booking = old_entry
            .scheduler
            .add_request_if_registered_guarded(request(1))
            .unwrap();
        assert!(matches!(
            old.install(booking, None),
            Err(SelectionError::Conflict(_))
        ));
        wait_until("stale booking released", || {
            !old_entry.scheduler.has_request("shared")
        })
        .await;
    } else {
        drop(old);
    }
    if let Some(new) = new {
        assert_eq!(
            core.reservation_index.read()["shared"].claim_id,
            Some(new_id)
        );
        let booking = new_entry
            .scheduler
            .add_request_if_registered_guarded(request(2))
            .unwrap();
        new.install(booking, None).unwrap();
    }
    assert_eq!(core.indexed_booking("shared").unwrap().0.key, other_key);
    core.free_reservation("shared").await.unwrap();
    assert!(!new_entry.scheduler.has_request("shared"));
    assert!(core.reservation_index.read().is_empty());
}

#[tokio::test]
async fn free_of_an_in_flight_reservation_is_not_found() {
    let core = saturated_core();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(reserve_request("res-a"))
        .await
        .expect("initial reservation");
    let queued_core = core.clone();
    let queued = tokio::spawn(async move {
        queued_core
            .select_and_reserve(reserve_request("queued"))
            .await
    });
    wait_for_pending_selection(&core).await;

    // A free racing the in-flight booking neither frees nor evicts it.
    let err = core
        .free_reservation("queued")
        .await
        .expect_err("in-flight id is not a reservation yet");
    assert!(matches!(err, SelectionError::NotFound(_)), "{err:?}");
    assert!(core.reservation_index.read().contains_key("queued"));

    core.free_reservation("res-a").await.expect("free res-a");
    tokio::time::timeout(Duration::from_secs(2), queued)
        .await
        .expect("queued selection timed out")
        .expect("task panicked")
        .expect("queued selection books");
    core.free_reservation("queued").await.expect("free queued");
    assert!(core.reservation_index.read().is_empty());
}

#[tokio::test]
async fn prefill_complete_is_idempotent_for_a_live_booking() {
    let mut config = test_config(false);
    config.track_prefill_tokens = true;
    let core = local_core(config);
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(reserve_request("live"))
        .await
        .expect("booking");
    core.prefill_complete("live").await.expect("first mark");
    core.prefill_complete("live")
        .await
        .expect("a repeated mark on a live booking is not an error");
    let (entry, _) = core.indexed_booking("live").expect("still indexed");
    assert!(entry.scheduler.has_request("live"));
    core.free_reservation("live").await.expect("free");
}

#[tokio::test]
async fn repeated_affinity_invalidation_yields_and_preserves_new_bindings() {
    use dynamo_session_affinity::AffinityVersion;
    use std::future::Future;

    for cancel in [false, true] {
        let mut core = core_with_session_affinity();
        core.upsert_worker(worker(1)).await.unwrap();
        let key = default_key();
        let entry = core.entry(&key).unwrap();
        let table = entry.affinity.get().unwrap().clone();
        let unavailable = WorkerAffinityTarget::new(2, Some(0));
        table.apply_replica_update(
            "s".into(),
            unavailable,
            AffinityVersion {
                sequence: 1,
                writer_id: 99,
            },
        );
        let invalidations = Arc::new(AtomicUsize::new(0));
        core.after_affinity_invalidation = Some(Arc::new({
            let table = table.clone();
            let invalidations = invalidations.clone();
            move || {
                let count = invalidations.fetch_add(1, Ordering::SeqCst) + 1;
                // A finite burst also makes a missing yield fail instead of hanging the test.
                if count <= 64 {
                    table.apply_replica_update(
                        "s".into(),
                        unavailable,
                        AffinityVersion {
                            sequence: count as u64 + 1,
                            writer_id: 99,
                        },
                    );
                }
            }
        }));
        let mut pending =
            Box::pin(core.select_and_reserve(session_reservation("invalidation", "s")));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(pending.as_mut().poll(&mut context).is_pending());
        assert_eq!(invalidations.load(Ordering::SeqCst), 32);
        if cancel {
            core.cancel_token.cancel();
            assert!(matches!(
                pending.await,
                Err(SelectionError::Scheduler(
                    KvSchedulerError::SubscriberShutdown
                ))
            ));
        } else {
            let healthy = WorkerAffinityTarget::new(1, Some(0));
            table.apply_replica_update(
                "s".into(),
                healthy,
                AffinityVersion {
                    sequence: 100,
                    writer_id: 99,
                },
            );
            let selected = pending.await.unwrap();
            assert_eq!(selected.worker_id, healthy.worker_id);
            core.free_reservation("invalidation").await.unwrap();
            assert_eq!(invalidations.load(Ordering::SeqCst), 32);
        }
    }
}

#[tokio::test]
async fn early_peer_accounting_follows_host_policy_without_granting_eligibility() {
    for policy in [
        ReplicaWorkerPolicy::LazyRegister,
        ReplicaWorkerPolicy::RequireRegistered,
    ] {
        let (outbound_tx, _outbound_rx) = mpsc::channel(16);
        let (inbound_tx, inbound_rx) = mpsc::channel(16);
        let channels = parking_lot::Mutex::new(Some(HostReplicaChannels {
            outbound: Some(outbound_tx),
            inbound_tx: inbound_tx.clone(),
            inbound_rx,
            process_id: 7,
            ingress_observer: None,
        }));
        let core = core_with_host(SelectionHost {
            replication: HostReplication {
                channels: Some(Arc::new(move |_| channels.lock().take())),
                replica_worker_policy: policy,
                ..HostReplication::default()
            },
            ..SelectionHost::default()
        });
        core.upsert_worker(worker(1)).await.unwrap();
        core.select_and_reserve(reserve_request("warm"))
            .await
            .unwrap();
        core.free_reservation("warm").await.unwrap();
        for (request_id, worker_id) in [("early", 2), ("barrier", 1)] {
            inbound_tx
                .send(ActiveSequenceEvent {
                    request_id: request_id.to_string(),
                    worker: WorkerWithDpRank::new(worker_id, 0),
                    data: ActiveSequenceEventData::AddRequest {
                        token_sequence: Some(vec![1, 2]),
                        track_prefill_tokens: false,
                        expected_output_tokens: None,
                        prefill_load_hint: None,
                    },
                    router_id: 99,
                    origin: Default::default(),
                })
                .await
                .unwrap();
        }
        wait_until("peer batch applied", || {
            core.indexed_booking("barrier").is_some()
        })
        .await;
        assert_eq!(
            core.indexed_booking("early").is_some(),
            policy == ReplicaWorkerPolicy::LazyRegister
        );
        assert!(
            !core
                .catalog
                .is_schedulable(WorkerAffinityTarget::new(2, None), &default_key())
        );
        let mut request = select_request();
        request.allowed_worker_ids = Some(HashSet::from([2]));
        assert!(
            core.select(request).await.is_err(),
            "accounting alone made worker 2 selectable"
        );
        core.upsert_worker(worker(2)).await.unwrap();
        core.select_and_reserve(reserve_request("after-discovery"))
            .await
            .unwrap();
        assert_eq!(
            core.indexed_booking("early").is_some(),
            policy == ReplicaWorkerPolicy::LazyRegister
        );
    }
}

#[tokio::test]
async fn mirrored_replica_bookings_are_indexed_until_freed() {
    let (outbound_tx, _outbound_rx) = mpsc::channel(16);
    let (inbound_tx, inbound_rx) = mpsc::channel(16);
    let channels = parking_lot::Mutex::new(Some(HostReplicaChannels {
        outbound: Some(outbound_tx),
        inbound_tx: inbound_tx.clone(),
        inbound_rx,
        process_id: 7,
        ingress_observer: None,
    }));
    let core = core_with_host(SelectionHost {
        replication: HostReplication {
            channels: Some(Arc::new(move |_| channels.lock().take())),
            ..HostReplication::default()
        },
        ..SelectionHost::default()
    });
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    // Replica events for a worker the scheduler has not registered yet are
    // dropped; the first local booking registers it.
    core.select_and_reserve(reserve_request("warm"))
        .await
        .expect("warm booking");
    core.free_reservation("warm").await.expect("free warm");
    let entry = core.entry(&default_key()).expect("entry");
    let peer_event = |request_id: &str, data| ActiveSequenceEvent {
        request_id: request_id.to_string(),
        worker: WorkerWithDpRank::new(1, 0),
        data,
        router_id: 99,
        origin: Default::default(),
    };
    let add = |request_id: &str| {
        peer_event(
            request_id,
            ActiveSequenceEventData::AddRequest {
                token_sequence: Some(vec![1, 2]),
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
            },
        )
    };

    inbound_tx.send(add("peer-a")).await.expect("send");
    inbound_tx.send(add("peer-b")).await.expect("send");
    wait_until("mirrored bookings indexed", || {
        core.indexed_booking("peer-a").is_some() && core.indexed_booking("peer-b").is_some()
    })
    .await;

    // A lifecycle call on a mirrored booking resolves through the index.
    core.free_reservation("peer-a")
        .await
        .expect("free mirrored");
    assert!(!entry.scheduler.has_request("peer-a"));
    assert!(core.indexed_booking("peer-a").is_none());

    // The peer freeing its own booking removes the mirror.
    inbound_tx
        .send(peer_event("peer-b", ActiveSequenceEventData::Free))
        .await
        .expect("send");
    wait_until("mirror removed", || {
        core.indexed_booking("peer-b").is_none()
    })
    .await;
    assert!(!entry.scheduler.has_request("peer-b"));
}

#[tokio::test]
async fn lifecycle_operations_resolve_through_the_index() {
    let mut config = test_config(false);
    config.track_prefill_tokens = true;
    let core = local_core(config);

    for (worker_id, routing_group) in [(1, "group-a"), (2, "group-b")] {
        let mut request = worker(worker_id);
        request.routing_group = routing_group.to_string();
        core.upsert_worker(request).await.expect("worker upsert");
    }

    let entries = core.initialized_entries();
    assert_eq!(entries.len(), 2);
    let target = &entries[1];
    let target_group = target.key.routing_group.clone();
    let target_worker = *target
        .workers_tx
        .borrow()
        .keys()
        .next()
        .expect("target worker");

    let mut request = reserve_request("later-entry-reservation");
    request.routing_group = target_group.clone();
    core.select_and_reserve(request)
        .await
        .expect("reserve in later entry");

    let load = || {
        core.loads(Some("model"), Some(&target_group))[0]
            .loads
            .iter()
            .find(|load| load.worker_id == target_worker)
            .expect("target load")
            .potential_prefill_tokens
    };
    assert_eq!(load(), 4);

    core.prefill_complete("later-entry-reservation")
        .await
        .expect("complete prefill in later entry");
    assert_eq!(load(), 0);

    core.free_reservation("later-entry-reservation")
        .await
        .expect("free reservation in later entry");
    assert!(matches!(
        core.add_output_block("later-entry-reservation", None),
        Err(SelectionError::NotFound(_))
    ));
}

#[tokio::test]
async fn advisory_select_reports_worker_load_and_busy_evaluation() {
    let mut config = test_config(false);
    config.conditional_disagg.prefill_busy_threshold = Some(0.5);
    config.conditional_disagg.decode_busy_threshold = Some(0.0);
    let core = local_core(config);
    let mut request = worker(1);
    request.total_kv_blocks = Some(1000);
    core.upsert_worker(request).await.expect("worker upsert");
    // The scheduler's watch task initializes worker load tracking asynchronously.
    wait_until("worker load tracking", || {
        !core.loads(Some("model"), Some("default"))[0]
            .loads
            .is_empty()
    })
    .await;

    // Admitted (queued) select: decode evaluation comes from the catalog's
    // total_kv_blocks; no load snapshot is taken.
    let response = core.select(select_request()).await.expect("select");
    assert!(response.potential_decode_blocks > 0);
    assert_eq!(
        response.decode_busy,
        Some(true),
        "threshold 0.0 is always exceeded"
    );
    assert!(response.worker_load.is_none());

    // Advisory select: same decode evaluation plus the projected load.
    let mut request = select_request();
    request.advisory = true;
    let response = core.select(request).await.expect("advisory select");
    assert!(response.potential_decode_blocks > 0);
    assert_eq!(response.decode_busy, Some(true));
    let load = response.worker_load.expect("advisory load");
    assert_eq!(load.total_kv_blocks, Some(1000));
    assert_eq!(load.prefill_token_capacity, 1024);
    assert_eq!(load.active_prefill_tokens, 0);
    assert_eq!(load.prefill_busy, Some(false));

    // Advisory selection does not book.
    assert!(core.reservation_index.read().is_empty());
    assert_eq!(
        core.loads(Some("model"), Some("default"))[0].loads[0].potential_prefill_tokens,
        0
    );
}

#[tokio::test]
async fn busy_evaluation_is_absent_without_thresholds_or_capacity() {
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    let mut request = select_request();
    request.advisory = true;
    let response = core.select(request).await.expect("advisory select");
    assert_eq!(response.decode_busy, None);
    let load = response.worker_load.expect("advisory load");
    assert_eq!(load.total_kv_blocks, None);
    assert_eq!(load.prefill_busy, None);
}

#[tokio::test]
async fn reservation_index_tracks_bookings_until_freed() {
    let core = local_core(test_config(false));
    for (worker_id, routing_group) in [(1, "group-a"), (2, "group-b")] {
        let mut request = worker(worker_id);
        request.routing_group = routing_group.to_string();
        core.upsert_worker(request).await.expect("worker upsert");
    }
    let key_b = RoutingPartitionId::new("model", "group-b");

    // select_and_reserve records the booking's partition.
    let mut request = reserve_request("booked");
    request.routing_group = "group-b".to_string();
    core.select_and_reserve(request).await.expect("reserve");
    assert_eq!(
        core.reservation_index
            .read()
            .get("booked")
            .map(|r| &r.partition),
        Some(&key_b)
    );
    assert_eq!(
        core.indexed_booking("booked")
            .expect("indexed booking")
            .0
            .key,
        key_b
    );

    // The explicit reservation path records too.
    let mut request = select_request();
    request.routing_group = "group-b".to_string();
    request.selection_id = Some("cached".to_string());
    core.select(request).await.expect("select");
    assert!(core.reservation_index.read().get("cached").is_none());
    core.create_reservation(ReservationRequest {
        routing_group: "group-b".to_string(),
        ..replay_reservation("cached")
    })
    .await
    .expect("cached reservation");
    assert_eq!(
        core.reservation_index
            .read()
            .get("cached")
            .map(|r| &r.partition),
        Some(&key_b)
    );

    // Lifecycle calls still resolve, and free drops the index entry.
    core.prefill_complete("booked")
        .await
        .expect("prefill complete");
    core.free_reservation("booked").await.expect("free");
    assert!(core.reservation_index.read().get("booked").is_none());
    core.free_reservation("cached").await.expect("free");
    assert!(core.reservation_index.read().is_empty());

    // Unknown ids fall back to the full scan and stay unindexed.
    assert!(matches!(
        core.prefill_complete("never-booked").await,
        Err(SelectionError::NotFound(_))
    ));
    assert!(core.reservation_index.read().is_empty());
}

#[tokio::test]
async fn reservation_index_sweep_drops_bookings_released_out_of_band() {
    let core = local_core(test_config(false));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(reserve_request("live"))
        .await
        .expect("reserve live");
    core.select_and_reserve(reserve_request("stale"))
        .await
        .expect("reserve stale");
    assert_eq!(core.reservation_index.read().len(), 2);
    assert_eq!(
        sweep_reservation_index(&core.entries, &core.reservation_index),
        0
    );

    // Release directly through the scheduler, as force-expiry would.
    let entry = core.entry(&default_key()).expect("entry");
    entry.scheduler.free("stale").await.expect("scheduler free");

    assert_eq!(
        sweep_reservation_index(&core.entries, &core.reservation_index),
        1
    );
    let index = core.reservation_index.read();
    assert_eq!(index.len(), 1);
    assert!(index.contains_key("live"));
}

#[tokio::test(flavor = "current_thread")]
async fn lifecycle_lookup_does_not_nest_reservation_index_inside_entries() {
    // Three parties: a sweep holding `entries` and wanting `reservation_index`,
    // a lifecycle call, and a partition creation queued on `entries.write()`.
    let core = Arc::new(local_core(test_config(false)));
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(reserve_request("live"))
        .await
        .expect("reserve live");
    let deadline = Instant::now() + Duration::from_secs(5);

    let sweep_entries = core.entries.read();
    let writer = {
        let core = Arc::clone(&core);
        std::thread::spawn(move || {
            core.entries
                .write()
                .entry(RoutingPartitionId::new("other", "default"))
                .or_insert_with(|| Arc::new(OnceCell::new()));
        })
    };
    while core.entries.try_read().is_some() {
        assert!(Instant::now() < deadline, "partition writer never queued");
        std::thread::yield_now();
    }
    let lifecycle_started = Arc::new(AtomicBool::new(false));
    let lifecycle = {
        let core = Arc::clone(&core);
        let started = Arc::clone(&lifecycle_started);
        std::thread::spawn(move || {
            started.store(true, Ordering::Release);
            core.indexed_booking("live").is_some()
        })
    };
    while !lifecycle_started.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "lifecycle thread never started");
        std::thread::yield_now();
    }
    sleep(Duration::from_millis(50));

    // With the index guard held across `entries.read()` this never acquires.
    drop(
        core.reservation_index
            .try_write_for(Duration::from_secs(2))
            .expect("reservation index must not be held by a blocked lifecycle call"),
    );
    drop(sweep_entries);
    writer.join().expect("partition writer");
    assert!(lifecycle.join().expect("lifecycle lookup"));
}

#[tokio::test(flavor = "current_thread")]
async fn queued_selection_returns_refreshed_overlap_snapshot() {
    let core = saturated_core();

    for worker_id in [1, 2] {
        let mut request = worker(worker_id);
        request.max_num_batched_tokens = Some(8);
        core.upsert_worker(request).await.expect("worker upsert");
    }
    let key = default_key();
    let entry = core.entry(&key).expect("entry");
    entry
        .indexer
        .apply_event_routed(store_event(1, 0, 1, &[], &[11], StorageTier::Device))
        .await
        .unwrap();
    entry.indexer.dump_events().await.expect("flush indexer");

    for worker_id in [1, 2] {
        core.create_reservation(ReservationRequest {
            worker_id: Some(worker_id),
            dp_rank: Some(0),
            prompt: PromptRequest {
                sequence_hashes: Some(vec![1, 2]),
                isl_tokens: Some(8),
                ..PromptRequest::default()
            },
            effective_prefill_tokens: Some(8),
            ..replay_reservation(&format!("occupy-{worker_id}"))
        })
        .await
        .expect("occupy worker");
    }

    let queued_core = Arc::clone(&core);
    let queued = tokio::spawn(async move {
        queued_core
            .select_and_reserve(SelectAndReserveRequest {
                prompt: PromptRequest {
                    block_hashes: Some(vec![11, 12]),
                    sequence_hashes: Some(vec![101, 102]),
                    isl_tokens: Some(8),
                    ..PromptRequest::default()
                },
                ..reserve_request("refresh-selection")
            })
            .await
    });
    wait_for_pending_selection(&core).await;

    entry
        .indexer
        .apply_event_routed(store_event(2, 0, 1, &[], &[11, 12], StorageTier::Device))
        .await
        .unwrap();
    entry.indexer.dump_events().await.expect("flush indexer");
    // Freeze time only after async setup so background timers cannot expire the fixture.
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(11)).await;
    // Let the real-thread indexer respond without paused-time auto-advance.
    tokio::time::resume();
    core.free_reservation("occupy-2")
        .await
        .expect("release worker 2");

    let response = queued.await.expect("selection task").expect("selection");
    assert_eq!(response.worker_id, 2);
    assert_eq!(response.effective_prefill_tokens, 0);
    assert_eq!(response.overlap.gpu, 8);
    assert_eq!(response.overlap.cpu, 8);
    assert_eq!(response.overlap.disk, 8);
    assert_eq!(response.overlap.dp, HashMap::from([("0".to_string(), 8)]));
}

fn core_with_session_affinity_mode(mode: SessionAffinityMode) -> SelectionCore {
    core_with(
        test_config(false),
        SelectionHost::default(),
        None,
        WorkerType::Aggregated,
        Some(SessionAffinityConfig::new(Duration::from_secs(10)).with_mode(mode)),
    )
}

fn core_with_session_affinity() -> SelectionCore {
    core_with_session_affinity_mode(SessionAffinityMode::Hard)
}

/// The worker `session_id` is bound to; panics if the partition has no
/// affinity table, so `None` means unbound rather than unconfigured.
fn bound_worker(core: &SelectionCore, session_id: &str) -> Option<WorkerId> {
    let entry = core.entry(&default_key()).expect("default partition");
    let table = entry.affinity.get().expect("affinity table configured");
    table
        .query_target(session_id, None)
        .expect("query")
        .map(|target| target.worker_id)
}

fn session_reservation(selection_id: &str, session_id: &str) -> SelectAndReserveRequest {
    let mut request = reserve_request(selection_id);
    request.session_id = Some(session_id.to_string());
    request
}

/// Two workers, session `s` bound by booking `r1` (already freed).
async fn bound_session(mode: SessionAffinityMode) -> (SelectionCore, SelectResponse) {
    let core = core_with_session_affinity_mode(mode);
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.upsert_worker(worker(2)).await.expect("worker upsert");
    let first = core
        .select_and_reserve(session_reservation("r1", "s"))
        .await
        .expect("first booking");
    core.free_reservation("r1").await.expect("free");
    (core, first)
}

#[tokio::test]
async fn departed_session_worker_reinitializes_the_session() {
    let (core, first) = bound_session(SessionAffinityMode::Hard).await;
    core.delete_worker(first.worker_id).await.expect("delete");

    let second = core
        .select_and_reserve(session_reservation("r2", "s"))
        .await
        .expect("session must move off a departed worker");
    assert_ne!(second.worker_id, first.worker_id);
    assert_eq!(bound_worker(&core, "s"), Some(second.worker_id));
}

#[rstest::rstest]
#[case::removed_rank(Some(1))]
#[case::retained_rank(Some(0))]
#[case::worker_only(None)]
#[tokio::test]
async fn session_dp_rank_shrink_rebinds_only_removed_targets(
    #[case] dp_rank: Option<u32>,
    #[values(false, true)] after_hold: bool,
) {
    let core = core_with_session_affinity();
    let key = default_key();
    core.upsert_worker(WorkerRequest {
        data_parallel_size: Some(2),
        ..worker(1)
    })
    .await
    .expect("worker upsert");
    let entry = core.entry(&key).expect("default partition");
    let table = entry.affinity.get().expect("affinity table");
    let target = WorkerAffinityTarget::new(1, dp_rank);
    drop(
        table
            .commit(table.acquire("s", None).await.expect("hold"), target)
            .expect("bind session"),
    );

    let mut request = Box::pin(core.select_and_reserve(session_reservation("r1", "s")));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    if after_hold {
        // Take the hold, then shrink before the scheduler actor can run.
        assert!(request.as_mut().poll(&mut context).is_pending());
        let mut record = core.catalog.get(1).expect("worker");
        record.data_parallel_size = Some(1);
        core.catalog.replace(record);
        core.publish_scheduler_config(&key);
    } else {
        core.patch_worker(
            1,
            serde_json::from_value(serde_json::json!({"data_parallel_size": 1}))
                .expect("worker patch"),
        )
        .await
        .expect("shrink worker");
        assert!(request.as_mut().poll(&mut context).is_pending());
        assert_eq!(
            table.query_target("s", None).expect("query"),
            (dp_rank != Some(1)).then_some(target),
            "only a removed target must be invalidated before scheduling",
        );
    }

    let response = request.await.expect("rank removal is not a client fault");
    assert_eq!((response.worker_id, response.dp_rank), (1, 0));
    assert_eq!(
        table.query_target("s", None).expect("query"),
        Some(WorkerAffinityTarget::new(1, dp_rank.map(|_| 0))),
    );
    core.free_reservation("r1").await.expect("free booking");
    wait_until("session lease release", || {
        lease_count(&core, "s") == Some(0)
    })
    .await;
}

#[tokio::test]
async fn session_worker_departing_after_the_hold_reinitializes_the_session() {
    let (core, first) = bound_session(SessionAffinityMode::Hard).await;
    let key = default_key();

    // One poll takes the hold (the bound worker still passes the check)
    // and hands the request to the scheduler actor, which has not run yet.
    let mut second = Box::pin(core.select_and_reserve(session_reservation("r2", "s")));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(second.as_mut().poll(&mut context).is_pending());
    core.catalog
        .set_lifecycle(first.worker_id, WorkerLifecycle::Draining, Vec::new());
    core.publish_scheduler_config(&key);

    let second = second
        .await
        .expect("a departure after the hold is not a client fault");
    assert_ne!(second.worker_id, first.worker_id);
    assert_eq!(bound_worker(&core, "s"), Some(second.worker_id));
}

#[tokio::test]
async fn concurrent_holds_on_a_departed_worker_both_land_on_the_replacement() {
    let table = SessionAffinity::with_config(SessionAffinityConfig::new(Duration::from_secs(60)))
        .expect("affinity table");
    let departed = WorkerAffinityTarget::new(1, Some(0));
    let replacement = WorkerAffinityTarget::new(2, Some(0));
    let Hold::Initialize(init) = table.acquire("s", None).await.expect("acquire") else {
        panic!("fresh session must initialize");
    };
    drop(
        table
            .commit(Hold::Initialize(init), departed)
            .expect("bind"),
    );
    let (
        Hold::Bound {
            lease: mut first, ..
        },
        Hold::Bound {
            lease: mut second, ..
        },
    ) = (
        table.acquire("s", None).await.expect("first hold"),
        table.acquire("s", None).await.expect("second hold"),
    )
    else {
        panic!("both requests hold the departed binding");
    };

    // Both requests notice the departure, as `hold_session` does: the first
    // invalidation drops the binding, the second is a no-op release.
    first.invalidate();
    second.invalidate();
    let leases = [
        table.commit(
            table.acquire("s", None).await.expect("re-acquire"),
            replacement,
        ),
        table.commit(
            table.acquire("s", None).await.expect("re-acquire"),
            replacement,
        ),
    ];
    for lease in leases {
        drop(lease.expect("both requests bind to the replacement"));
    }
    assert_eq!(
        table.query_target("s", None).expect("query"),
        Some(replacement)
    );
}

/// Leases on session `s` in the default partition's table.
fn lease_count(core: &SelectionCore, session_id: &str) -> Option<usize> {
    let entry = core.entry(&default_key()).expect("default partition");
    let table = entry.affinity.get().expect("affinity table configured");
    table.lease_count(session_id)
}

/// r2 holds the departed binding when r3 re-initializes the session; r2's
/// successful booking binds the replacement immediately. r3 can later join
/// the same target, and the binding stays alive until both requests finish.
#[tokio::test]
async fn failover_commit_behind_an_initializing_hold_keeps_a_lease() {
    let (core, first) = bound_session(SessionAffinityMode::Hard).await;
    let key = default_key();
    let replacement = if first.worker_id == 1 { 2 } else { 1 };
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());

    // r2 takes `Bound{w1}` and is queued in the scheduler actor.
    let mut r2 = Box::pin(core.select_and_reserve(session_reservation("r2", "s")));
    assert!(r2.as_mut().poll(&mut context).is_pending());
    core.catalog
        .set_lifecycle(first.worker_id, WorkerLifecycle::Draining, Vec::new());
    core.publish_scheduler_config(&key);

    // r3 sees w1 unschedulable, invalidates the binding, and holds
    // `Initialize` for as long as it sits in the actor unpolled.
    let mut r3 = Box::pin(core.select_and_reserve(session_reservation("r3", "s")));
    assert!(r3.as_mut().poll(&mut context).is_pending());
    assert_eq!(bound_worker(&core, "s"), None, "r3 is initializing");
    assert_eq!(lease_count(&core, "s"), Some(0));

    // r2's `Hard` commit fails, the worker departed, and `try_acquire` finds
    // r3's initialization: r2 joins it.
    let r2 = r2
        .await
        .expect("a departure after the hold is not a client fault");
    assert_eq!(r2.worker_id, replacement);
    assert_eq!(bound_worker(&core, "s"), Some(replacement));
    assert_eq!(
        lease_count(&core, "s"),
        Some(2),
        "r2 and the queued initializer both keep the binding alive"
    );

    let r3 = r3.await.expect("r3 binds the replacement");
    assert_eq!(r3.worker_id, replacement);
    assert_eq!(bound_worker(&core, "s"), Some(replacement));
    assert_eq!(lease_count(&core, "s"), Some(2));

    core.free_reservation("r3").await.expect("free r3");
    wait_until("r3 lease release", || lease_count(&core, "s") == Some(1)).await;
    assert_eq!(bound_worker(&core, "s"), Some(replacement));

    core.free_reservation("r2").await.expect("free r2");
    wait_until("r2 lease release", || lease_count(&core, "s") == Some(0)).await;
    // Idle, not gone: the binding lasts until the TTL.
    assert_eq!(bound_worker(&core, "s"), Some(replacement));
    let entry = core.entry(&key).expect("default partition");
    entry.affinity.get().expect("table").expire_for_test("s");
    assert_eq!(bound_worker(&core, "s"), None);
}

#[rstest::rstest]
#[case::initializer_cancelled(false)]
#[case::initializer_selects_another_worker(true)]
#[tokio::test]
async fn joined_failover_preserves_the_successful_bookings_binding(#[case] commit_other: bool) {
    let (core, first) = bound_session(SessionAffinityMode::Hard).await;
    let key = default_key();
    let replacement = if first.worker_id == 1 { 2 } else { 1 };
    core.upsert_worker(worker(3)).await.expect("third worker");
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());

    let mut r2_request = session_reservation("r2", "s");
    r2_request.allowed_worker_ids = Some(HashSet::from([replacement]));
    let mut r2 = Box::pin(core.select_and_reserve(r2_request));
    assert!(r2.as_mut().poll(&mut context).is_pending());
    core.catalog
        .set_lifecycle(first.worker_id, WorkerLifecycle::Draining, Vec::new());
    core.publish_scheduler_config(&key);

    let mut r3_request = session_reservation("r3", "s");
    r3_request.allowed_worker_ids = Some(HashSet::from([3]));
    let mut r3 = Box::pin(core.select_and_reserve(r3_request));
    assert!(r3.as_mut().poll(&mut context).is_pending());
    assert_eq!(bound_worker(&core, "s"), None);

    let r2 = r2.await.expect("successful failover booking");
    assert_eq!(r2.worker_id, replacement);
    if commit_other {
        assert!(
            matches!(r3.await, Err(SelectionError::BadRequest(_))),
            "Hard affinity must reject the conflicting initializer"
        );
    } else {
        drop(r3);
    }
    assert_eq!(bound_worker(&core, "s"), Some(replacement));
    assert_eq!(lease_count(&core, "s"), Some(1));
    assert!(!core.reservation_index.read().contains_key("r3"));
    let entry = core.entry(&key).expect("entry");
    wait_until("initializer booking rollback", || {
        !entry.scheduler.has_request("r3")
    })
    .await;
    core.free_reservation("r2").await.expect("free r2");
    wait_until("successful booking release", || {
        lease_count(&core, "s") == Some(0)
    })
    .await;
}

#[tokio::test]
async fn late_failover_mismatch_preserves_the_committed_replacement() {
    let (core, first) = bound_session(SessionAffinityMode::Hard).await;
    core.upsert_worker(worker(3)).await.expect("third worker");
    let key = default_key();
    let entry = core.entry(&key).expect("entry");
    let table = entry.affinity.get().expect("affinity table");
    let old_hold = core.hold_session(table, "s", &key).await.unwrap().unwrap();
    core.catalog
        .set_lifecycle(first.worker_id, WorkerLifecycle::Draining, Vec::new());
    let replacement = if first.worker_id == 1 { 2 } else { 1 };
    let new_hold = core.hold_session(table, "s", &key).await.unwrap().unwrap();
    let lease = core
        .commit_session(
            table,
            new_hold,
            "s",
            WorkerWithDpRank::new(replacement, 0),
            &key,
        )
        .expect("bind replacement");
    let result = core.commit_session(table, old_hold, "s", WorkerWithDpRank::new(3, 0), &key);
    assert!(matches!(result, Err(SelectionError::BadRequest(_))));
    assert_eq!(bound_worker(&core, "s"), Some(replacement));
    assert_eq!(lease_count(&core, "s"), Some(1));
    drop(lease);
    assert_eq!(lease_count(&core, "s"), Some(0));
}

#[tokio::test]
async fn two_phase_reservation_binds_the_session() {
    let core = core_with_session_affinity();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.upsert_worker(worker(2)).await.expect("worker upsert");
    let mut request = select_request();
    request.selection_id = Some("pending".to_string());
    request.session_id = Some("s".to_string());
    let selected = core.select(request).await.expect("select");
    assert_eq!(bound_worker(&core, "s"), None, "select alone binds nothing");

    core.create_reservation(replay_reservation("pending"))
        .await
        .expect("replay booking");
    assert_eq!(bound_worker(&core, "s"), Some(selected.worker_id));
    core.free_reservation("pending").await.expect("free");

    // The binding steers the session's next selection.
    let mut request = select_request();
    request.session_id = Some("s".to_string());
    assert_eq!(
        core.select(request).await.expect("select").worker_id,
        selected.worker_id
    );
}

#[tokio::test]
async fn two_phase_replay_rejects_a_worker_the_session_left() {
    let core = core_with_session_affinity();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.upsert_worker(worker(2)).await.expect("worker upsert");
    let mut request = select_request();
    request.selection_id = Some("pending".to_string());
    request.session_id = Some("s".to_string());
    let cached = core.select(request).await.expect("select");
    // Another request binds the session elsewhere before the replay.
    let other = if cached.worker_id == 1 { 2 } else { 1 };
    let mut request = session_reservation("r1", "s");
    request.allowed_worker_ids = Some(HashSet::from([other]));
    core.select_and_reserve(request)
        .await
        .expect("bind elsewhere");
    core.free_reservation("r1").await.expect("free");

    let err = core
        .create_reservation(replay_reservation("pending"))
        .await
        .expect_err("hard affinity rejects the stale cached worker");
    assert!(matches!(err, SelectionError::BadRequest(_)), "{err:?}");
    let entry = core.entry(&default_key()).expect("entry");
    wait_until("rejected booking release", || {
        !entry.scheduler.has_request("pending")
    })
    .await;
    assert!(core.reservation_index.read().is_empty());
}

#[tokio::test]
async fn failed_replay_preserves_a_newer_cached_selection() {
    let core = core_with_session_affinity();
    for id in [1, 2] {
        core.upsert_worker(worker(id)).await.expect("worker upsert");
    }
    let request = |worker_id| {
        let mut request = select_request();
        request.selection_id = Some("pending".to_string());
        request.session_id = Some("s".to_string());
        request.allowed_worker_ids = Some(HashSet::from([worker_id]));
        request
    };
    core.select(request(1)).await.expect("first select");

    let entry = core.entry(&default_key()).expect("entry");
    let table = entry.affinity.get().expect("affinity table");
    let initializer = table.acquire("s", None).await.expect("initializer");
    let mut replay = Box::pin(core.create_reservation(replay_reservation("pending")));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(replay.as_mut().poll(&mut context).is_pending());

    assert_eq!(core.select(request(2)).await.expect("refresh").worker_id, 2);
    let _lease = table
        .commit(initializer, WorkerAffinityTarget::new(2, Some(0)))
        .expect("bind elsewhere");
    assert!(matches!(replay.await, Err(SelectionError::BadRequest(_))));
    wait_until("rejected booking release", || {
        !entry.scheduler.has_request("pending")
    })
    .await;

    let replacement = core
        .create_reservation(replay_reservation("pending"))
        .await
        .expect("new selection survives the old replay failure");
    assert_eq!(replacement.worker_id, 2);
}

#[tokio::test(start_paused = true)]
async fn free_releases_reservation_and_affinity_without_actor_progress() {
    let config = test_router_config(false, Some(0.0));
    let core = core_with(
        config,
        SelectionHost::default(),
        None,
        WorkerType::Aggregated,
        Some(SessionAffinityConfig::new(Duration::from_secs(1))),
    );
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.select_and_reserve(session_reservation("r1", "s"))
        .await
        .expect("booking");
    let entry = core.entry(&default_key()).expect("entry");

    // An unpolled free must leave the live booking and its lease untouched.
    drop(core.free_reservation("r1"));
    assert!(entry.scheduler.has_request("r1"));
    assert_eq!(lease_count(&core, "s"), Some(1));

    let mut freeing = Box::pin(core.free_reservation("r1"));
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(matches!(
        freeing.as_mut().poll(&mut context),
        std::task::Poll::Ready(Ok(()))
    ));
    assert!(!entry.scheduler.has_request("r1"));
    // No actor poll was needed to release state and its owner metadata.
    drop(freeing);
    assert!(!core.reservation_index.read().contains_key("r1"));
    assert_eq!(lease_count(&core, "s"), Some(0));

    tokio::time::advance(Duration::from_secs(2)).await;
    assert_eq!(bound_worker(&core, "s"), None);
    core.select_and_reserve(session_reservation("r1", "s"))
        .await
        .expect("completed cleanup must not prevent ID reuse");
}

#[tokio::test]
async fn worker_free_releases_the_local_booking_without_republishing() {
    let (outbound_tx, mut outbound_rx) = mpsc::channel(16);
    let (inbound_tx, inbound_rx) = mpsc::channel(16);
    let channels = parking_lot::Mutex::new(Some(HostReplicaChannels {
        outbound: Some(outbound_tx),
        inbound_tx: inbound_tx.clone(),
        inbound_rx,
        process_id: 1,
        ingress_observer: None,
    }));
    let core = core_with(
        test_config(false),
        SelectionHost {
            replication: HostReplication {
                channels: Some(Arc::new(move |_| channels.lock().take())),
                ..HostReplication::default()
            },
            ..SelectionHost::default()
        },
        None,
        WorkerType::Aggregated,
        Some(SessionAffinityConfig::new(Duration::from_secs(10))),
    );
    core.upsert_worker(worker(1)).await.unwrap();
    core.select_and_reserve(session_reservation("r1", "s"))
        .await
        .unwrap();
    assert!(matches!(
        outbound_rx.recv().await.unwrap().data,
        ActiveSequenceEventData::AddRequest { .. }
    ));
    let entry = core.entry(&default_key()).unwrap();

    inbound_tx
        .send(ActiveSequenceEvent {
            request_id: "r1".to_string(),
            worker: WorkerWithDpRank::new(1, 0),
            data: ActiveSequenceEventData::Free,
            router_id: 1,
            origin: dynamo_slot_tracker::host::ActiveSequenceEventOrigin::Worker,
        })
        .await
        .unwrap();
    wait_until("worker free", || {
        !entry.scheduler.has_request("r1") && !core.reservation_index.read().contains_key("r1")
    })
    .await;
    assert_eq!(lease_count(&core, "s"), Some(0));
    assert_eq!(bound_worker(&core, "s"), Some(1));
    assert!(outbound_rx.try_recv().is_err());
}

#[tokio::test]
async fn hard_mode_rejects_dispatch_away_from_a_live_binding() {
    let (core, first) = bound_session(SessionAffinityMode::Hard).await;
    let other = if first.worker_id == 1 { 2 } else { 1 };

    // Steering cannot reach the bound worker, so selection lands elsewhere.
    let mut request = session_reservation("r2", "s");
    request.allowed_worker_ids = Some(HashSet::from([other]));
    let err = core
        .select_and_reserve(request)
        .await
        .expect_err("hard affinity rejects a dispatch away from the binding");
    assert!(matches!(err, SelectionError::BadRequest(_)), "{err:?}");
    let entry = core.entry(&default_key()).expect("entry");
    wait_until("rejected booking release", || {
        !entry.scheduler.has_request("r2")
    })
    .await;
    assert!(core.reservation_index.read().is_empty());
    assert_eq!(bound_worker(&core, "s"), None, "stale binding is dropped");

    // The session's next request re-initializes.
    let mut request = session_reservation("r3", "s");
    request.allowed_worker_ids = Some(HashSet::from([other]));
    let third = core.select_and_reserve(request).await.expect("rebind");
    assert_eq!(third.worker_id, other);
    assert_eq!(bound_worker(&core, "s"), Some(other));
}

#[tokio::test]
async fn soft_mode_follows_custom_policy() {
    // Bind to an eligible worker different from the custom policy's choice.
    let (policy, _) = capturing_policy_factory();
    let core = core_with(
        test_config(false),
        SelectionHost::default(),
        Some(policy),
        WorkerType::Aggregated,
        Some(
            SessionAffinityConfig::new(Duration::from_secs(10))
                .with_mode(SessionAffinityMode::Soft),
        ),
    );
    for id in [1, 2] {
        core.upsert_worker(worker(id)).await.unwrap();
    }
    let preferred = core.select(select_request()).await.unwrap().worker_id;
    let bound = if preferred == 1 { 2 } else { 1 };
    core.dispatch_affinity_event(AffinityBindingEvent {
        partition: default_key(),
        session_id: "s".to_string(),
        worker_id: bound,
        dp_rank: Some(0),
        sequence: 1,
        writer_id: 99,
    });
    assert_eq!(bound_worker(&core, "s"), Some(bound));
    let next = core
        .select_and_reserve(session_reservation("next-turn", "s"))
        .await
        .unwrap();
    assert_eq!(next.worker_id, preferred);
    assert_eq!(bound_worker(&core, "s"), Some(preferred));
}

#[tokio::test]
async fn replicated_binding_steers_a_new_session_and_frees_with_the_booking() {
    let core = core_with_session_affinity();
    core.upsert_worker(worker(1)).await.expect("worker upsert");
    core.upsert_worker(worker(2)).await.expect("worker upsert");

    core.dispatch_affinity_event(AffinityBindingEvent {
        partition: default_key(),
        session_id: "chat-b".to_string(),
        worker_id: 2,
        dp_rank: Some(0),
        sequence: 1,
        writer_id: 99,
    });
    let response = core
        .select_and_reserve(session_reservation("r2", "chat-b"))
        .await
        .expect("booking");
    assert_eq!(response.worker_id, 2);
    assert!(
        core.reservation_index
            .read()
            .get("r2")
            .unwrap()
            ._affinity_lease
            .is_some()
    );
    core.free_reservation("r2").await.expect("free");
    assert!(core.reservation_index.read().is_empty());
}

#[tokio::test]
async fn expired_booking_releases_affinity_lease() {
    let core = core_with_session_affinity();
    core.upsert_worker(worker(1)).await.unwrap();
    core.select_and_reserve(session_reservation("abandoned", "session"))
        .await
        .unwrap();
    let key = default_key();
    core.entry(&key)
        .unwrap()
        .scheduler
        .free("abandoned")
        .await
        .unwrap();
    assert_eq!(
        sweep_reservation_index(&core.entries, &core.reservation_index),
        1
    );
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(11)).await;
    assert_eq!(bound_worker(&core, "session"), None);
}

#[tokio::test]
async fn partition_sessions_keep_independent_bindings() {
    let core = core_with_session_affinity();
    core.upsert_worker(worker(1)).await.unwrap();
    let first = core
        .select_and_reserve(session_reservation("first", "shared-session"))
        .await
        .unwrap();
    core.upsert_worker(worker(2)).await.unwrap();
    let mut other = worker(3);
    other.routing_group = "other".to_string();
    core.upsert_worker(other).await.unwrap();
    let mut request = session_reservation("other", "shared-session");
    request.routing_group = "other".to_string();
    assert_eq!(core.select_and_reserve(request).await.unwrap().worker_id, 3);
    assert_eq!(bound_worker(&core, "shared-session"), Some(first.worker_id));
    let again = core
        .select_and_reserve(session_reservation("again", "shared-session"))
        .await
        .unwrap();
    assert_eq!(again.worker_id, first.worker_id);
}

#[tokio::test(start_paused = true)]
async fn host_lease_manager_owns_expiry() {
    use crate::queue::SchedulerBookingDescriptor;
    struct HostLeases;
    impl ReplicaRequestLeaseObserver for HostLeases {
        fn admitted(&self, _: SchedulerBookingDescriptor) {}
        fn progressed(&self, _: &SchedulerBookingDescriptor) {}
        fn completed(&self, _: &SchedulerBookingDescriptor) {}
    }
    for host_owned in [false, true] {
        let core = core_with_host(SelectionHost {
            replication: HostReplication {
                request_leases: host_owned
                    .then(|| Arc::new(HostLeases) as Arc<dyn ReplicaRequestLeaseObserver>),
                ..HostReplication::default()
            },
            ..SelectionHost::default()
        });
        core.upsert_worker(worker(1)).await.unwrap();
        core.select_and_reserve(reserve_request("live"))
            .await
            .unwrap();
        tokio::task::yield_now().await;
        tokio::time::advance(active_request_expiry_duration() * 3).await;
        tokio::task::yield_now().await;
        let entry = core.entry(&default_key()).unwrap();
        assert_eq!(entry.scheduler.has_request("live"), host_owned);
        if host_owned {
            core.free_reservation("live").await.unwrap();
            assert!(!entry.scheduler.has_request("live"));
        }
    }
}

#[tokio::test]
async fn loads_and_inspect_loads_filter_and_order_partitions() {
    let core = core_with_host(SelectionHost::default());
    for (worker_id, model_name, routing_group) in [
        (1, "model-b", "default"),
        (2, "model-a", "group-b"),
        (3, "model-a", "group-a"),
    ] {
        core.upsert_worker(WorkerRequest {
            model_name: model_name.to_string(),
            routing_group: routing_group.to_string(),
            ..worker(worker_id)
        })
        .await
        .unwrap();
    }
    let partitions = |model_name, routing_group| -> Vec<(String, String)> {
        let loads = core
            .loads(model_name, routing_group)
            .into_iter()
            .map(|partition| (partition.model_name, partition.routing_group));
        let inspected = core
            .inspect_loads(model_name, routing_group)
            .into_iter()
            .map(|partition| (partition.model_name, partition.routing_group));
        let loads: Vec<_> = loads.collect();
        assert_eq!(loads, inspected.collect::<Vec<_>>());
        loads
    };
    let named =
        |model_name: &str, routing_group: &str| (model_name.to_string(), routing_group.to_string());

    assert_eq!(
        partitions(None, None),
        [
            named("model-a", "group-a"),
            named("model-a", "group-b"),
            named("model-b", "default"),
        ]
    );
    assert_eq!(
        partitions(Some("model-a"), None),
        [named("model-a", "group-a"), named("model-a", "group-b")]
    );
    assert_eq!(
        partitions(None, Some("group-b")),
        [named("model-a", "group-b")]
    );
    assert!(partitions(Some("model-b"), Some("group-a")).is_empty());
}

#[tokio::test(start_paused = true)]
async fn inspect_loads_reports_oldest_request_age_and_expired_requests() {
    let core = core_with_host(SelectionHost::default());
    core.upsert_worker(worker(1)).await.unwrap();
    let inspect = || {
        let partition = core.inspect_loads(Some("model"), Some("default")).remove(0);
        (
            partition.loads[0].load.active_requests,
            partition.loads[0].oldest_request_age_secs,
            partition.expired_requests,
        )
    };
    assert_eq!(inspect(), (0, None, 0));

    core.select_and_reserve(reserve_request("never-freed"))
        .await
        .unwrap();
    tokio::time::advance(Duration::from_secs(40)).await;
    assert_eq!(inspect(), (1, Some(40), 0));

    // The periodic sweep removes the request once it is past the expiry age.
    tokio::task::yield_now().await;
    tokio::time::advance(active_request_expiry_duration() * 3).await;
    tokio::task::yield_now().await;
    assert_eq!(inspect(), (0, None, 1));
}

#[tokio::test]
async fn catalog_updates_commit_in_order_without_exposing_candidates() {
    struct PausedUpdate {
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
        detaches: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl KvEventIngress for PausedUpdate {
        fn open(
            &self,
            index: &IndexRegistry,
            key: &RoutingPartitionId,
            block_size: u32,
        ) -> Indexer {
            index.get_or_create_indexer(key.clone(), block_size)
        }
        async fn reconcile(
            &self,
            previous: Option<&WorkerCatalogRecord>,
            _: &WorkerCatalogRecord,
        ) -> Result<(), SelectionError> {
            if previous.is_some() {
                self.entered.notify_one();
                self.release.notified().await;
            }
            Ok(())
        }
        async fn detach(&self, _: &WorkerCatalogRecord) {
            self.detaches.fetch_add(1, Ordering::SeqCst);
        }
    }
    let ingress = Arc::new(PausedUpdate {
        entered: tokio::sync::Notify::new(),
        release: tokio::sync::Notify::new(),
        detaches: AtomicUsize::new(0),
    });
    let mut core = core_with_host(SelectionHost {
        cache: HostCache {
            index: KvIndexSource::Owned(ingress.clone()),
            shared: None,
        },
        ..SelectionHost::default()
    });
    core.listens_for_kv_events = true;
    core.upsert_worker(worker(1)).await.unwrap();
    core.select_and_reserve(reserve_request("live"))
        .await
        .unwrap();
    let mut updated = worker(1);
    updated.max_num_batched_tokens = Some(2048);
    let update = core.upsert_worker(updated);
    tokio::pin!(update);
    tokio::select! {
        _ = &mut update => panic!("update should pause before committing"),
        _ = ingress.entered.notified() => {}
    }
    let committed = core.catalog.get(1).unwrap();
    assert_eq!(committed.lifecycle, WorkerLifecycle::Schedulable);
    assert_eq!(committed.max_num_batched_tokens, Some(1024));
    let entry = core.entry(&committed.key()).unwrap();
    assert!(entry.scheduler.has_request("live"));
    let deletion = core.delete_worker(1);
    tokio::pin!(deletion);
    assert!(
        std::future::Future::poll(
            deletion.as_mut(),
            &mut std::task::Context::from_waker(std::task::Waker::noop())
        )
        .is_pending()
    );
    ingress.release.notify_one();
    assert_eq!(update.await.unwrap().max_num_batched_tokens, Some(2048));
    // A capacity update must not temporarily withdraw this worker; only the
    // pending deletion detaches it.
    assert_eq!(
        ingress.detaches.load(Ordering::SeqCst),
        0,
        "capacity update detached the worker"
    );
    assert!(entry.scheduler.has_request("live"));
    assert_eq!(
        deletion.await.unwrap().lifecycle,
        WorkerLifecycle::Unschedulable
    );
    assert_eq!(
        ingress.detaches.load(Ordering::SeqCst),
        1,
        "deletion detaches the worker"
    );
    wait_until("booking release", || !entry.scheduler.has_request("live")).await;
}

/// The hint a booking on `target` gets: selection's source choice, then the
/// post-pick payload.
fn transfer_hint_for_selection(
    configs: &HashMap<WorkerId, SelectionWorkerConfig>,
    target: WorkerWithDpRank,
    target_cached_prefix_blocks: u32,
    candidates: Option<&KvTransferCandidates>,
) -> Option<KvSourceLocationsPayload> {
    let candidates = candidates?;
    let local = target_cached_prefix_blocks as usize;
    let target_keys = configs
        .get(&target.worker_id)?
        .kv_transfer_keys()
        .target()?;
    let scope = crate::kv_hints::KvTransferScope::of([(target_keys, local)]);
    let source = crate::kv_hints::KvTransferSourceSummary::new(
        crate::kv_hints::resolve_transfer_sources(candidates, configs, &scope),
        scope,
    )
    .source_for(target, target_keys, local)?;
    fetch_payload(
        configs,
        KvCopySource::new(target, source, local),
        candidates,
    )
}

/// The `kv.fetch` payload for `copy`: every block from 0 through the source's prefix.
fn fetch_payload(
    configs: &HashMap<WorkerId, SelectionWorkerConfig>,
    copy: KvCopySource,
    candidates: &KvTransferCandidates,
) -> Option<KvSourceLocationsPayload> {
    let locations = kv_copy_locations(configs, candidates, &copy, None)?;
    Some(KvSourceLocationsPayload {
        source_control_endpoint: locations.source_address().to_string(),
        block_hashes: locations.chain()[..locations.source_prefix_blocks()].to_vec(),
    })
}

fn hint_config(worker_type: &str, endpoints: &[(u32, &str)]) -> SelectionWorkerConfig {
    SelectionWorkerConfig {
        endpoint: "http://worker:8000".to_string(),
        data_parallel_start_rank: 0,
        data_parallel_size: endpoints.len().max(1) as u32,
        max_num_batched_tokens: None,
        total_kv_blocks: None,
        max_num_seqs: None,
        cache_owner_capacity_blocks: None,
        stable_routing_id: None,
        lookahead_tokens: None,
        taints: HashSet::new(),
        topology_domains: HashMap::new(),
        kv_transfer_domain: None,
        kv_transfer_enforcement: None,
        kv_transfer_preferred_weight: None,
        router_hint_worker_type: Some(worker_type.to_string()),
        router_hint_source_control_endpoints: endpoints
            .iter()
            .map(|(rank, endpoint)| (*rank, endpoint.to_string()))
            .collect(),
        router_hint_remote_fetch_capabilities: HashMap::new(),
        kv_event_source_mode: None,
        kv_transfer_keys: Default::default(),
    }
}

fn hint_candidates(
    hashes: &[u64],
    owners: Vec<(KvTransferCandidateSource, usize)>,
) -> KvTransferCandidates {
    KvTransferCandidates {
        block_hashes: hashes
            .iter()
            .map(|h| dynamo_kv_hashing::ExternalSequenceBlockHash(*h))
            .collect(),
        owner_prefix_blocks: owners,
        source_intervals: Vec::new(),
        local_disk_prefix_blocks: Default::default(),
        routing_snapshot: None,
    }
}

#[test]
fn hint_source_endpoint_follows_the_source_dp_rank() {
    let configs = HashMap::from([(
        7,
        hint_config(
            "prefill",
            &[(0, "tcp://127.0.0.1:23280"), (1, "tcp://127.0.0.1:23281")],
        ),
    )]);
    let candidates = hint_candidates(&[101, 102], vec![(WorkerWithDpRank::new(7, 1).into(), 2)]);
    let hint =
        transfer_hint_for_selection(&configs, WorkerWithDpRank::new(7, 0), 0, Some(&candidates));
    assert_eq!(
        hint.map(|payload| payload.source_control_endpoint),
        Some("tcp://127.0.0.1:23281".to_string())
    );
}

#[test]
fn hint_source_must_share_the_target_worker_type() {
    let configs = HashMap::from([
        (7, hint_config("prefill", &[(0, "tcp://127.0.0.1:23280")])),
        (8, hint_config("prefill", &[(0, "tcp://127.0.0.1:23281")])),
        (9, hint_config("decode", &[(0, "tcp://127.0.0.1:23282")])),
        (10, hint_config("decode", &[(0, "tcp://127.0.0.1:23283")])),
    ]);
    let candidates = hint_candidates(
        &[101, 102, 103],
        vec![
            (WorkerWithDpRank::new(8, 0).into(), 2),
            (WorkerWithDpRank::new(9, 0).into(), 3),
        ],
    );
    // The longer decode prefix is skipped for a prefill target.
    let prefill =
        transfer_hint_for_selection(&configs, WorkerWithDpRank::new(7, 0), 0, Some(&candidates))
            .expect("prefill hint");
    assert_eq!(prefill.source_control_endpoint, "tcp://127.0.0.1:23281");
    assert_eq!(prefill.block_hashes.len(), 2);
    let decode =
        transfer_hint_for_selection(&configs, WorkerWithDpRank::new(10, 0), 0, Some(&candidates))
            .expect("decode hint");
    assert_eq!(decode.source_control_endpoint, "tcp://127.0.0.1:23282");
    assert_eq!(decode.block_hashes.len(), 3);
}

#[test]
fn hint_resolves_a_persistent_cache_owner_over_a_state_agent_worker() {
    use dynamo_kv_events::residency::ResidencyOwner;
    use dynamo_kv_indexer::{
        ResidencyProjection, ResidencyRoutingSnapshot, RouterHintSourceMetadata,
    };
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };
    let mut stale = hint_config("prefill", &[(0, "tcp://stale-worker:23280")]);
    stale.kv_event_source_mode = Some("state_agent_v2".to_string());
    let configs = HashMap::from([(7, hint_config("prefill", &[])), (8, stale)]);
    let owner = CacheOwnerId::new(
        PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        ),
        StableDpSlotId::new([4; 16], IdentitySource::Explicit),
    );
    let mut candidates = hint_candidates(
        &[101, 102],
        vec![
            (
                KvTransferCandidateSource::Worker(WorkerWithDpRank::new(8, 0)),
                2,
            ),
            (
                KvTransferCandidateSource::CacheOwner(
                    ResidencyOwner::cache_owner(owner).compact_key(),
                ),
                2,
            ),
        ],
    );
    candidates.routing_snapshot = Some(Arc::new(ResidencyRoutingSnapshot::new(
        ResidencyProjection::default(),
        [(
            owner,
            RouterHintSourceMetadata {
                source_control_endpoint: "tcp://persistent-owner:23280".to_string(),
                worker_type: "prefill".to_string(),
                topology_domains: Default::default(),
                remote_fetch_capabilities: Default::default(),
            },
            None,
        )],
    )));
    let hint =
        transfer_hint_for_selection(&configs, WorkerWithDpRank::new(7, 0), 0, Some(&candidates))
            .expect("hint");
    assert_eq!(hint.source_control_endpoint, "tcp://persistent-owner:23280");
}

const ISLAND_DOMAIN: &str = "rdma-island";

fn island_config(endpoint: &str, island: &str) -> SelectionWorkerConfig {
    let mut config = hint_config("prefill", &[(0, endpoint)]);
    config.topology_domains = HashMap::from([(ISLAND_DOMAIN.to_string(), island.to_string())]);
    config.kv_transfer_domain = Some(ISLAND_DOMAIN.to_string());
    config.kv_transfer_enforcement = Some(dynamo_kv_hints::KvTransferEnforcement::Required);
    config
}

fn hint_endpoint(
    configs: &HashMap<WorkerId, SelectionWorkerConfig>,
    candidates: &KvTransferCandidates,
) -> Option<String> {
    transfer_hint_for_selection(configs, WorkerWithDpRank::new(7, 0), 0, Some(candidates))
        .map(|hint| hint.source_control_endpoint)
}

#[test]
fn hint_source_must_share_the_target_island() {
    let mut configs = HashMap::from([
        (7, island_config("tcp://target:23280", "a")),
        (8, island_config("tcp://same-island:23280", "a")),
        (9, island_config("tcp://other-island:23280", "b")),
        (10, hint_config("prefill", &[(0, "tcp://unlabeled:23280")])),
    ]);
    let cross_island: Vec<(KvTransferCandidateSource, usize)> = vec![
        (WorkerWithDpRank::new(9, 0).into(), 3),
        (WorkerWithDpRank::new(10, 0).into(), 3),
    ];
    let mut all = cross_island.clone();
    all.push((WorkerWithDpRank::new(8, 0).into(), 2));
    let all = hint_candidates(&[101, 102, 103], all);
    let cross_island = hint_candidates(&[101, 102, 103], cross_island);

    // Longer prefixes in another island, or in none, are skipped.
    assert_eq!(
        hint_endpoint(&configs, &all).as_deref(),
        Some("tcp://same-island:23280")
    );
    // Without a same-island source there is no hint, and the target recomputes.
    assert_eq!(hint_endpoint(&configs, &cross_island), None);
    // A target without a transfer domain is not filtered. Published configs
    // are replaced, never edited, so their derived keys stay current.
    let mut target = island_config("tcp://target:23280", "a");
    target.kv_transfer_domain = None;
    configs.insert(7, target);
    assert_eq!(
        hint_endpoint(&configs, &cross_island).as_deref(),
        Some("tcp://other-island:23280")
    );
}

#[test]
fn preferred_island_falls_back_to_a_cross_island_source() {
    let mut target = island_config("tcp://target:23280", "a");
    target.kv_transfer_enforcement = Some(dynamo_kv_hints::KvTransferEnforcement::Preferred);
    let configs = HashMap::from([
        (7, target),
        (8, island_config("tcp://same-island:23280", "a")),
        (9, island_config("tcp://other-island:23280", "b")),
    ]);
    let both = hint_candidates(
        &[101, 102, 103],
        vec![
            (WorkerWithDpRank::new(8, 0).into(), 2),
            (WorkerWithDpRank::new(9, 0).into(), 3),
        ],
    );
    let cross_island = hint_candidates(
        &[101, 102, 103],
        vec![(WorkerWithDpRank::new(9, 0).into(), 3)],
    );

    assert_eq!(
        hint_endpoint(&configs, &both).as_deref(),
        Some("tcp://same-island:23280")
    );
    assert_eq!(
        hint_endpoint(&configs, &cross_island).as_deref(),
        Some("tcp://other-island:23280")
    );
}

#[test]
fn continuation_island_preference_uses_only_sources_reachable_from_local_depth() {
    use dynamo_kv_indexer::KvTransferSourceInterval;

    let mut candidates = hint_candidates(&[101, 102, 103, 104], Vec::new());
    candidates.source_intervals = vec![
        KvTransferSourceInterval {
            source: WorkerWithDpRank::new(8, 0).into(),
            start: 2,
            end: 4,
        },
        KvTransferSourceInterval {
            source: WorkerWithDpRank::new(9, 0).into(),
            start: 1,
            end: 3,
        },
    ];
    for preferred in [false, true] {
        let mut target = island_config("tcp://target:23280", "a");
        if preferred {
            target.kv_transfer_enforcement =
                Some(dynamo_kv_hints::KvTransferEnforcement::Preferred);
        }
        let configs = HashMap::from([
            (7, target),
            (8, island_config("tcp://same:23280", "a")),
            (9, island_config("tcp://cross:23280", "b")),
        ]);
        let hint = |local| {
            transfer_hint_for_selection(
                &configs,
                WorkerWithDpRank::new(7, 0),
                local,
                Some(&candidates),
            )
            .map(|hint| (hint.source_control_endpoint, hint.block_hashes.len()))
        };
        assert_eq!(hint(0), None);
        assert_eq!(
            hint(1),
            preferred.then(|| ("tcp://cross:23280".to_string(), 3))
        );
        assert_eq!(hint(2), Some(("tcp://same:23280".to_string(), 4)));
    }
}

#[test]
fn cache_owner_island_is_published_or_taken_from_its_attached_worker() {
    use dynamo_kv_events::residency::ResidencyOwner;
    use dynamo_kv_indexer::{
        ResidencyProjection, ResidencyRoutingSnapshot, RouterHintSourceMetadata,
    };
    use dynamo_router_protocol::identity::{
        CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
        RoutingScopeId, StableDpSlotId,
    };
    let owner = |slot: u8| {
        CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([slot; 16], IdentitySource::Explicit),
        )
    };
    let source = |owner| {
        KvTransferCandidateSource::CacheOwner(ResidencyOwner::cache_owner(owner).compact_key())
    };
    let metadata = |endpoint: &str, island: Option<&str>| RouterHintSourceMetadata {
        source_control_endpoint: endpoint.to_string(),
        worker_type: "prefill".to_string(),
        topology_domains: island
            .map(|island| (ISLAND_DOMAIN.to_string(), island.to_string()))
            .into_iter()
            .collect(),
        remote_fetch_capabilities: Default::default(),
    };
    let configs = HashMap::from([
        (7, island_config("tcp://target:23280", "a")),
        (8, island_config("tcp://attached-worker:23280", "a")),
    ]);
    let (other_island, unlabeled, published, inherited, partial) =
        (owner(4), owner(5), owner(6), owner(7), owner(8));
    let mut partial_metadata = metadata("tcp://partial:23280", None);
    partial_metadata
        .topology_domains
        .insert("zone".to_string(), "z1".to_string());
    let snapshot = Arc::new(ResidencyRoutingSnapshot::new(
        ResidencyProjection::default(),
        [
            (
                other_island,
                metadata("tcp://other-island:23280", Some("b")),
                None,
            ),
            (unlabeled, metadata("tcp://unlabeled:23280", None), None),
            (
                published,
                metadata("tcp://published:23280", Some("a")),
                None,
            ),
            (
                inherited,
                metadata("tcp://inherited:23280", None),
                Some(WorkerWithDpRank::new(8, 0)),
            ),
            (partial, partial_metadata, Some(WorkerWithDpRank::new(8, 0))),
        ],
    ));
    let hint = |owners: &[(CacheOwnerId, usize)]| {
        let mut candidates = hint_candidates(
            &[101, 102, 103, 104],
            owners
                .iter()
                .map(|(owner, blocks)| (source(*owner), *blocks))
                .collect(),
        );
        candidates.routing_snapshot = Some(snapshot.clone());
        hint_endpoint(&configs, &candidates)
    };

    // Owners in another island, or in none, are skipped despite longer prefixes.
    // An owner that publishes topology without the domain is in none, even
    // when attached to a same-island worker.
    assert_eq!(
        hint(&[
            (other_island, 4),
            (unlabeled, 4),
            (partial, 4),
            (published, 2),
            (inherited, 3)
        ])
        .as_deref(),
        Some("tcp://inherited:23280")
    );
    assert_eq!(
        hint(&[(other_island, 4), (unlabeled, 4), (published, 2)]).as_deref(),
        Some("tcp://published:23280")
    );
    assert_eq!(hint(&[(other_island, 4), (unlabeled, 4)]), None);
}

#[tokio::test]
async fn deleting_worker_releases_booking_before_same_id_returns() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let core = local_core(test_config(false));
        core.upsert_worker(worker(1)).await.unwrap();
        core.select_and_reserve(reserve_request("old"))
            .await
            .unwrap();
        let entry = core.entry(&default_key()).unwrap();
        let old = core.indexed_booking("old").unwrap().1;
        assert!(entry.scheduler.has_booking(&old));

        // With no event ingress, both catalog operations can finish without
        // yielding. A watch-only consumer can miss the intervening removal.
        core.delete_worker(1).await.unwrap();
        core.upsert_worker(worker(1)).await.unwrap();
        assert!(
            !entry.scheduler.has_booking(&old),
            "completed deletion left a booking on the replacement worker"
        );
        assert!(core.prefill_complete("old").await.is_err());
        core.select_and_reserve(reserve_request("old"))
            .await
            .unwrap();
        let fresh = core.indexed_booking("old").unwrap().1;
        assert_ne!(old.attempt_id, fresh.attempt_id);
        assert!(!entry.scheduler.has_booking(&old));
        assert_eq!(
            entry.scheduler.free_if_booking(&old).await.unwrap(),
            LifecycleMutationOutcome::NoChange
        );
        assert!(entry.scheduler.has_booking(&fresh));
        core.free_reservation("old").await.unwrap();
        assert!(core.loads(None, None).iter().all(|p| p.pending_count == 0
            && p.loads.iter().all(|w| w.active_requests == 0
                && w.potential_prefill_tokens == 0
                && w.potential_decode_blocks == 0)));
        core.shutdown();
    })
    .await
    .expect("worker deletion deadline");
}

#[tokio::test]
async fn cancelled_worker_delete_is_finished_before_re_registration() {
    struct PausedDetach {
        calls: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl KvEventIngress for PausedDetach {
        fn open(
            &self,
            index: &IndexRegistry,
            key: &RoutingPartitionId,
            block_size: u32,
        ) -> Indexer {
            index.get_or_create_indexer(key.clone(), block_size)
        }
        async fn detach(&self, _: &WorkerCatalogRecord) {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                std::future::pending::<()>().await;
            }
        }
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        let ingress = Arc::new(PausedDetach {
            calls: AtomicUsize::new(0),
        });
        let core = core_with_host(SelectionHost {
            cache: HostCache {
                index: KvIndexSource::Owned(ingress.clone()),
                shared: None,
            },
            ..SelectionHost::default()
        });
        core.upsert_worker(worker(1)).await.unwrap();
        core.select_and_reserve(reserve_request("old"))
            .await
            .unwrap();
        let entry = core.entry(&default_key()).unwrap();
        let old = core.indexed_booking("old").unwrap().1;
        {
            let deletion = core.delete_worker(1);
            tokio::pin!(deletion);
            let pending = std::future::poll_fn(|cx| {
                std::task::Poll::Ready(
                    std::future::Future::poll(deletion.as_mut(), cx).is_pending(),
                )
            })
            .await;
            assert!(pending, "deletion must wait for the paused indexer detach");
            assert_eq!(ingress.calls.load(Ordering::SeqCst), 1);
        }
        assert_eq!(
            core.catalog.get(1).unwrap().lifecycle,
            WorkerLifecycle::Draining
        );
        core.upsert_worker(worker(1)).await.unwrap();
        assert!(
            !entry.scheduler.has_booking(&old),
            "cancelled deletion left a booking on the replacement worker"
        );
        assert_eq!(ingress.calls.load(Ordering::SeqCst), 2);
        core.select(select_request()).await.unwrap();
        assert!(core.free_reservation("old").await.is_err());
        core.select_and_reserve(reserve_request("old"))
            .await
            .unwrap();
        core.free_reservation("old").await.unwrap();
        assert!(core.loads(None, None).iter().all(|p| p.pending_count == 0
            && p.loads.iter().all(|w| w.active_requests == 0
                && w.potential_prefill_tokens == 0
                && w.potential_decode_blocks == 0)));
        core.shutdown();
    })
    .await
    .expect("cancelled worker deletion deadline");
}

#[tokio::test]
async fn overflowing_worker_dp_range_does_not_poison_batch() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let core = local_core(test_config(false));
        let mut invalid = worker(1);
        invalid.data_parallel_start_rank = Some(u32::MAX);
        invalid.data_parallel_size = Some(1);
        let mut results = core.upsert_workers(vec![invalid, worker(2)]).await;
        let error = results.remove(0).expect_err("overflowing DP range");
        assert_eq!(
            error.status_code(),
            400,
            "error={error:?}, catalog={:?}",
            core.list_workers(None, None)
        );
        assert!(core.catalog.get(1).is_none());
        assert_eq!(results.remove(0).unwrap().worker_id, 2);
        assert_eq!(core.select(select_request()).await.unwrap().worker_id, 2);
        core.shutdown();
    })
    .await
    .expect("invalid worker batch deadline");
}

#[tokio::test]
async fn overflowing_worker_dp_range_patch_preserves_live_worker() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let core = local_core(test_config(false));
        core.upsert_worker(worker(1)).await.unwrap();
        core.select_and_reserve(reserve_request("live"))
            .await
            .unwrap();
        let entry = core.entry(&default_key()).unwrap();
        let booking = core.indexed_booking("live").unwrap().1;
        let patch = serde_json::from_value(serde_json::json!({
            "data_parallel_start_rank": u32::MAX,
            "data_parallel_size": 1
        }))
        .unwrap();
        let error = core.patch_worker(1, patch).await.unwrap_err();
        assert_eq!(error.status_code(), 400, "{error:?}");
        assert_eq!(core.catalog.get(1).unwrap().dp_start(), 0);
        assert!(entry.scheduler.has_booking(&booking));
        assert_eq!(core.select(select_request()).await.unwrap().worker_id, 1);
        core.free_reservation("live").await.unwrap();
        core.shutdown();
    })
    .await
    .expect("invalid worker patch deadline");
}

fn core_with_binding_stream(
    writer_id: u64,
) -> (SelectionCore, mpsc::Receiver<AffinityBindingEvent>) {
    core_with(
        test_config(false),
        SelectionHost::default(),
        None,
        WorkerType::Aggregated,
        Some(
            SessionAffinityConfig::new(Duration::from_secs(10))
                .with_mode(SessionAffinityMode::Soft),
        ),
    )
    .with_session_binding_publisher(writer_id)
}

#[tokio::test(start_paused = true)]
async fn host_stream_publishes_bindings_and_refreshes() {
    let (source, mut updates) = core_with_binding_stream(11);
    let (peer, mut peer_updates) = core_with_binding_stream(22);
    for core in [&source, &peer] {
        core.upsert_worker(worker(1)).await.unwrap();
    }
    source
        .select_and_reserve(session_reservation("turn", "s"))
        .await
        .unwrap();
    let binding = updates.try_recv().expect("commit publishes synchronously");
    assert_eq!(binding.partition, default_key());
    assert_eq!(binding.writer_id, 11);
    assert_eq!(binding.worker_id, 1);
    peer.dispatch_affinity_event(binding.clone());
    assert_eq!(bound_worker(&peer, "s"), Some(1));
    assert!(peer_updates.try_recv().is_err(), "imports must not echo");
    assert!(peer.reservation_index.read().is_empty());
    assert_eq!(lease_count(&peer, "s"), Some(0));

    // Shared frontend semantics: only the origin has an active lease. Release
    // restores a peer that expired during a request longer than the idle TTL.
    tokio::time::advance(Duration::from_secs(11)).await;
    assert_eq!(bound_worker(&source, "s"), Some(1));
    assert_eq!(bound_worker(&peer, "s"), None);
    source.free_reservation("turn").await.unwrap();
    let refresh = updates.try_recv().unwrap();
    assert_eq!(refresh.version(), binding.version());
    peer.dispatch_affinity_event(refresh);
    tokio::time::advance(Duration::from_secs(9)).await;
    assert_eq!(bound_worker(&source, "s"), Some(1));
    assert_eq!(bound_worker(&peer, "s"), Some(1));
    tokio::time::advance(Duration::from_secs(2)).await;
    assert_eq!(bound_worker(&source, "s"), None);
    assert_eq!(bound_worker(&peer, "s"), None);
    assert!(peer_updates.try_recv().is_err());
}

#[tokio::test]
async fn peer_bindings_converge_by_version() {
    let (source, mut source_updates) = core_with_binding_stream(11);
    let (peer, mut peer_updates) = core_with_binding_stream(22);
    for core in [&source, &peer] {
        for id in [1, 2, 3] {
            core.upsert_worker(worker(id)).await.unwrap();
        }
    }
    for (core, id) in [(&source, 1), (&peer, 2)] {
        let mut request = session_reservation("first", "s");
        request.allowed_worker_ids = Some(HashSet::from([id]));
        core.select_and_reserve(request).await.unwrap();
    }
    let mut first = source_updates.try_recv().unwrap();
    let mut concurrent = peer_updates.try_recv().unwrap();
    let sequence = first.sequence.max(concurrent.sequence);
    first.sequence = sequence;
    concurrent.sequence = sequence;
    for (core, events) in [
        (&source, [&first, &concurrent]),
        (&peer, [&concurrent, &first]),
    ] {
        for event in events {
            core.dispatch_affinity_event(event.clone());
        }
        assert_eq!(
            bound_worker(core, "s"),
            Some(2),
            "host writer id breaks sequence ties"
        );
    }
    let mut request = session_reservation("rebind", "s");
    request.allowed_worker_ids = Some(HashSet::from([3]));
    source.select_and_reserve(request).await.unwrap();
    let newer = source_updates.try_recv().unwrap();
    assert!(newer.version() > concurrent.version());
    peer.dispatch_affinity_event(newer);
    peer.free_reservation("first").await.unwrap();
    assert_eq!(bound_worker(&peer, "s"), Some(3));
    // A stale version cannot displace the newer binding.
    peer.dispatch_affinity_event(first);
    assert_eq!(bound_worker(&peer, "s"), Some(3));
}

mod hint_policies {
    use super::*;
    use crate::hint_policy::{
        Commitments, HintContext, HintPolicy, HintPolicyConstructor, HintPolicyError,
        HintPolicyFactory, KvHintAction,
    };
    use dynamo_worker_selection::{
        WorkerCandidates, WorkerInputView, WorkerInputs, WorkerPicker, WorkerScorer,
        WorkerSelectionPolicyError, WorkerSelectionRequest,
    };

    /// Scores each worker by its negated device overlap, so cache reuse wins.
    struct DeviceOverlapScorer;

    impl WorkerScorer for DeviceOverlapScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                *cost = -candidate
                    .cache()
                    .map_or(0.0, |cache| cache.device_overlap_blocks());
            }
            Ok(())
        }
    }

    /// The lowest cost wins; ties go to the lowest worker ID.
    struct LowestCostPicker;

    impl WorkerPicker for LowestCostPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            Ok(input
                .candidates()
                .iter()
                .enumerate()
                .min_by(|(_, left), (_, right)| {
                    left.cost()
                        .total_cmp(&right.cost())
                        .then_with(|| left.worker().cmp(&right.worker()))
                })
                .map(|(row, _)| row)
                .unwrap_or(0))
        }
    }

    fn overlap_policy() -> Option<WorkerSelectionPolicyFactory> {
        Some(Arc::new(|context| {
            WorkerSelectionPolicy::new(
                context.worker_type().as_str(),
                vec![Box::new(DeviceOverlapScorer)],
                Box::new(LowestCostPicker),
            )
        }))
    }

    fn hints_with(policies: Vec<(&str, HintPolicyConstructor)>) -> SelectionHost {
        host_with_hints(
            HintPolicyFactory::for_all_roles(
                policies
                    .into_iter()
                    .map(|(name, constructor)| (name.to_string(), constructor)),
            )
            .unwrap(),
        )
    }

    fn hints(policies: Vec<(&str, Recorder)>) -> SelectionHost {
        host_with_hints(
            HintPolicyFactory::for_all_roles(
                policies.into_iter().map(|(name, policy)| {
                    (name.to_string(), HintPolicyConstructor::shared(policy))
                }),
            )
            .unwrap(),
        )
    }

    /// Records how often it runs, and emits one action naming the booked worker and prompt length.
    #[derive(Clone)]
    struct Recorder {
        calls: Arc<AtomicUsize>,
    }

    impl Recorder {
        fn new() -> Self {
            Self {
                calls: Arc::default(),
            }
        }
    }

    impl HintPolicy for Recorder {
        fn build_hints(
            &self,
            context: &HintContext<'_>,
        ) -> Result<Vec<KvHintAction>, HintPolicyError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![KvHintAction::unnumbered(
                "test.record",
                "1",
                [
                    (
                        "worker_id".to_string(),
                        serde_json::json!(context.worker().worker_id),
                    ),
                    (
                        "isl_tokens".to_string(),
                        serde_json::json!(context.isl_tokens()),
                    ),
                ]
                .into(),
            )])
        }
    }

    /// The recorder's action in `hint`.
    fn recorded(hint: &KvHint) -> &KvHintAction {
        hint.actions
            .iter()
            .find(|action| action.action_type == "test.record")
            .expect("the recorder's action")
    }

    fn prompt_of(tokens: &[u32]) -> PromptRequest {
        PromptRequest {
            token_ids: Some(tokens.to_vec()),
            ..PromptRequest::default()
        }
    }

    async fn reserve(core: &SelectionCore, id: &str, tokens: &[u32]) -> SelectResponse {
        let mut request = reserve_request(id);
        request.prompt = prompt_of(tokens);
        core.select_and_reserve(request).await.expect("reserve")
    }

    #[tokio::test]
    async fn a_booking_runs_its_hint_policy_once_and_a_preview_never_does() {
        let recorder = Recorder::new();
        let (core, _entry, tokens) = hint_policy_fixture(
            hints(vec![("record", recorder.clone())]),
            None,
            hint_capable,
        )
        .await;
        let mut preview = select_request();
        preview.prompt = prompt_of(&tokens);
        preview.pinned_worker = Some(WorkerWithDpRank::new(2, 0));
        assert!(core.select(preview).await.unwrap().kv_hint.is_none());
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 0);

        let response = reserve_pinned(&core, "to-worker-2", &tokens, 2).await;
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 1);
        let hint = response.kv_hint.expect("composed hint");
        let actions: Vec<_> = hint
            .actions
            .iter()
            .map(|action| format!("{}:{}", action.action_id, action.action_type))
            .collect();
        // Configured policies replace the default `kv_fetch`; the stage numbers their actions.
        assert_eq!(actions, ["a1:test.record"]);
        assert_eq!(hint.message_id, "to-worker-2");
        assert_eq!(hint.actions[0].payload["worker_id"], serde_json::json!(2));
    }

    #[tokio::test]
    async fn workers_without_router_hint_get_no_hint() {
        let recorder = Recorder::new();
        let (core, _entry, tokens) =
            hint_policy_fixture(hints(vec![("record", recorder.clone())]), None, |_| {}).await;
        let response = reserve_pinned(&core, "to-worker-2", &tokens, 2).await;
        assert!(response.kv_hint.is_none());
        // The stage skips the policies of a worker that can't receive their hints.
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn replayed_reservations_run_hint_policies_for_the_booked_worker() {
        let recorder = Recorder::new();
        let (core, _entry, tokens) = hint_policy_fixture(
            hints(vec![("record", recorder.clone())]),
            overlap_policy(),
            hint_capable,
        )
        .await;
        let mut select = select_request();
        select.selection_id = Some("two-phase".to_string());
        select.prompt = prompt_of(&tokens);
        let selected = core.select(select).await.expect("select");
        assert_eq!(selected.worker_id, 1);
        assert!(selected.kv_hint.is_none());
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 0);

        let reserved = core
            .create_reservation(replay_reservation("two-phase"))
            .await
            .expect("reserve");
        assert_eq!(reserved.worker_id, 1);
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 1);
        let hint = reserved.kv_hint.expect("the booked worker's actions");
        assert_eq!(hint.message_id, "two-phase");
        // Only the configured policy runs.
        assert_eq!(hint.actions.len(), 1);
        assert_eq!(hint.actions[0].action_id, "a1");
        assert_eq!(hint.actions[0].payload["worker_id"], serde_json::json!(1));
        assert_eq!(
            hint.actions[0].payload["isl_tokens"],
            serde_json::json!(tokens.len())
        );
    }

    #[tokio::test]
    async fn concurrent_bookings_get_their_own_context() {
        let (core, _entry, _tokens) = hint_policy_fixture(
            hints(vec![("record", Recorder::new())]),
            overlap_policy(),
            hint_capable,
        )
        .await;
        let core = Arc::new(core);
        let bookings = (1..=8usize).map(|blocks| {
            let core = Arc::clone(&core);
            tokio::spawn(async move {
                let tokens: Vec<u32> = (1..=(4 * blocks) as u32).collect();
                let id = format!("booking-{blocks}");
                (tokens.len(), reserve(&core, &id, &tokens).await)
            })
        });
        for booking in futures_util::future::join_all(bookings).await {
            let (isl_tokens, response) = booking.unwrap();
            let hint = response.kv_hint.expect("recorded action");
            let recorded = recorded(&hint);
            // Each booking's actions carry its own prompt and its own booked worker.
            assert_eq!(
                recorded.payload["isl_tokens"],
                serde_json::json!(isl_tokens)
            );
            assert_eq!(
                recorded.payload["worker_id"],
                serde_json::json!(response.worker_id)
            );
        }
    }

    /// Prefers the worker with the longest copy offer. Reading `KV_COPY` commits the selected
    /// worker to its offer.
    struct CopyOfferScorer;

    impl WorkerScorer for CopyOfferScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::KV_COPY
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                *cost = -candidate
                    .kv_copy()
                    .and_then(|copy| copy.source_prefix_blocks())
                    .map_or(0.0, f64::from);
            }
            Ok(())
        }
    }

    fn copy_policy() -> Option<WorkerSelectionPolicyFactory> {
        Some(Arc::new(|context| {
            WorkerSelectionPolicy::new(
                context.worker_type().as_str(),
                vec![Box::new(CopyOfferScorer)],
                Box::new(LowestCostPicker),
            )
        }))
    }

    /// Sends the committed copy, or nothing when `silent`.
    #[derive(Clone)]
    struct CopySender {
        silent: bool,
    }

    impl HintPolicy for CopySender {
        fn commitments(&self) -> Commitments {
            Commitments::KV_COPY
        }

        fn build_hints(
            &self,
            context: &HintContext<'_>,
        ) -> Result<Vec<KvHintAction>, HintPolicyError> {
            let Some(copy) = context.committed_kv_copy() else {
                return Ok(Vec::new());
            };
            if self.silent {
                return Ok(Vec::new());
            }
            let locations = context
                .kv_copy_locations(copy)
                .ok_or_else(|| HintPolicyError::new("the source left"))?;
            Ok(vec![KvHintAction::unnumbered(
                "test.copy",
                "1",
                [
                    (
                        "source".to_string(),
                        serde_json::json!(locations.source_address()),
                    ),
                    (
                        "blocks".to_string(),
                        serde_json::json!(locations.source_prefix_blocks()),
                    ),
                ]
                .into(),
            )])
        }
    }

    #[tokio::test]
    async fn a_committed_copy_goes_to_its_consumer() {
        let (core, _entry, tokens) = hint_policy_fixture(
            hints_with(vec![(
                "copy",
                HintPolicyConstructor::shared(CopySender { silent: false }),
            )]),
            copy_policy(),
            hint_capable,
        )
        .await;
        // Worker 2 can copy both blocks from worker 1, so the scorer picks it and commits it.
        let response = reserve(&core, "copy", &tokens).await;
        assert_eq!(response.worker_id, 2);
        let hint = response.kv_hint.expect("the committed copy");
        let actions: Vec<_> = hint
            .actions
            .iter()
            .map(|action| format!("{}:{}", action.action_id, action.action_type))
            .collect();
        assert_eq!(actions, ["a1:test.copy"]);
        assert_eq!(
            hint.actions[0].payload["source"],
            serde_json::json!("tcp://worker-1:9000")
        );
        assert_eq!(hint.actions[0].payload["blocks"], serde_json::json!(2));
    }

    #[tokio::test]
    async fn an_unsent_committed_copy_fails_and_releases_the_booking() {
        let (core, _entry, tokens) = hint_policy_fixture(
            hints_with(vec![(
                "copy",
                HintPolicyConstructor::shared(CopySender { silent: true }),
            )]),
            copy_policy(),
            hint_capable,
        )
        .await;
        for _ in 0..2 {
            let mut request = reserve_request("copy");
            request.prompt = prompt_of(&tokens);
            let error = core
                .select_and_reserve(request)
                .await
                .expect_err("the committed copy went unsent");
            // The second attempt reuses the ID, so the first released its claim.
            assert!(
                error
                    .to_string()
                    .contains("did not send the committed KV copy"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn a_reservation_sends_the_copy_its_selection_committed() {
        let (core, _entry, tokens) = hint_policy_fixture(
            hints_with(vec![(
                "copy",
                HintPolicyConstructor::shared(CopySender { silent: false }),
            )]),
            copy_policy(),
            hint_capable,
        )
        .await;
        let mut select = select_request();
        select.selection_id = Some("two-phase".to_string());
        select.prompt = prompt_of(&tokens);
        // Worker 2 can copy both blocks from worker 1, so the scorer picks it and commits it.
        let selected = core.select(select).await.expect("select");
        assert_eq!(selected.worker_id, 2);

        let reserved = core
            .create_reservation(replay_reservation("two-phase"))
            .await
            .expect("reservation");
        assert_eq!(reserved.worker_id, 2);
        let hint = reserved.kv_hint.expect("the copy committed at select");
        let actions: Vec<_> = hint
            .actions
            .iter()
            .map(|action| format!("{}:{}", action.action_id, action.action_type))
            .collect();
        assert_eq!(actions, ["a1:test.copy"]);
        assert_eq!(
            hint.actions[0].payload["source"],
            serde_json::json!("tcp://worker-1:9000")
        );
        assert_eq!(hint.actions[0].payload["blocks"], serde_json::json!(2));
    }

    #[tokio::test]
    async fn a_committed_copy_whose_source_left_books_without_it() {
        let (core, _entry, tokens) = hint_policy_fixture(
            hints_with(vec![(
                "copy",
                HintPolicyConstructor::shared(CopySender { silent: false }),
            )]),
            copy_policy(),
            hint_capable,
        )
        .await;
        let mut select = select_request();
        select.selection_id = Some("source-left".to_string());
        select.prompt = prompt_of(&tokens);
        // Worker 2 can copy both blocks from worker 1, so the scorer picks it and commits it.
        let selected = core.select(select).await.expect("select");
        assert_eq!(selected.worker_id, 2);

        // Worker 1 stops serving as a source before the reservation books worker 2.
        let mut source = worker_with_kv_events(1);
        hint_capable(&mut source);
        source.router_hint_source_control_endpoints.clear();
        core.upsert_worker(source).await.expect("worker upsert");

        let reserved = core
            .create_reservation(replay_reservation("source-left"))
            .await
            .expect("the booking proceeds without the copy, as main proceeds without a fetch");
        assert_eq!(reserved.worker_id, 2);
        assert!(reserved.kv_hint.is_none());
    }

    #[rstest::rstest]
    #[case::contiguous_local_ssd(false, false)]
    #[case::gap_in_local_ssd(true, false)]
    #[case::disk_owner_withdrawn_after_selection(false, true)]
    #[tokio::test]
    async fn disk_hint_extends_a_local_ssd_prefix(#[case] gap: bool, #[case] withdraw_owner: bool) {
        use dynamo_kv_events::event::RouterEvent;
        use dynamo_kv_hashing::routing::{
            BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
        };
        use dynamo_kv_indexer::{
            DiskHintSourceIdentity, RemoteFetchCapabilities, ResidencyProjection,
            ResidencyRoutingSnapshot, ResolvedDiskHintSource, RouterHintSourceMetadata,
        };
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };

        let a = WorkerWithDpRank::new(1, 0);
        let b = WorkerWithDpRank::new(2, 0);
        let pool = PoolId::new(
            IndexerDomainId::new(
                CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                RoutingScopeId::new([2; 16], IdentitySource::Explicit),
            ),
            ClusterId::new(3),
        );
        let a_owner =
            CacheOwnerId::new(pool, StableDpSlotId::new([4; 16], IdentitySource::Explicit));
        let b_owner =
            CacheOwnerId::new(pool, StableDpSlotId::new([5; 16], IdentitySource::Explicit));
        let b_endpoint = "tcp://b:9000";
        let disk_protocol = RemoteFetchCapabilities {
            disk: ["adapter.v1".to_string()].into_iter().collect(),
        };
        let mut config = test_config(true);
        config.disk_kv_transfer_hints = true;
        let core = core_with(
            config,
            default_hints(),
            copy_policy(),
            WorkerType::Aggregated,
            None,
        );
        let mut a_request = worker_with_kv_events(a.worker_id);
        a_request.block_size = Some(16);
        hint_capable(&mut a_request);
        a_request
            .router_hint_remote_fetch_capabilities
            .insert(a.dp_rank, disk_protocol.clone());
        core.upsert_worker(a_request).await.unwrap();
        let mut b_request = worker_with_kv_events(b.worker_id);
        b_request.block_size = Some(16);
        core.upsert_worker(b_request).await.unwrap();

        let entry = core.entry(&default_key()).unwrap();
        let b_source = ResolvedDiskHintSource::new(
            DiskHintSourceIdentity {
                cache_owner_id: b_owner,
                publisher_id: 10,
                attachment_generation: 1,
                readiness_epoch: 1,
            },
            b,
            RouterHintSourceMetadata {
                source_control_endpoint: b_endpoint.into(),
                worker_type: "decode".into(),
                topology_domains: HashMap::new(),
                remote_fetch_capabilities: disk_protocol,
            },
        )
        .unwrap();
        let snapshot = |projection| {
            ResidencyRoutingSnapshot::from_projection(projection)
                .with_disk_hint_sources([b_source.clone()])
        };
        entry.indexer.set_residency_routing_snapshot(snapshot(
            ResidencyProjection::new([(a_owner, a), (b_owner, b)]).unwrap(),
        ));

        let tokens: Vec<_> = (0..1024).collect();
        let local_hashes = compute_block_hash_for_seq(&tokens, 16, BlockHashOptions::default());
        let hashes: Vec<_> = local_hashes.iter().map(|hash| hash.0).collect();
        entry
            .indexer
            .apply_event_routed(store_event(
                a.worker_id,
                a.dp_rank,
                1,
                &[],
                &hashes[..20],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();

        let tail_start = if gap { 31 } else { 30 };
        let a_disk_ranges = [20..30, tail_start..40];
        for (event_id, (worker, owner, range)) in a_disk_ranges
            .into_iter()
            .map(|range| (a, a_owner, range))
            .chain([(b, b_owner, 40..56)])
            .enumerate()
        {
            let event = store_event(
                worker.worker_id,
                worker.dp_rank,
                event_id as u64 + 2,
                &hashes[..range.start],
                &hashes[range],
                StorageTier::Disk,
            );
            entry
                .indexer
                .apply_event_routed(RouterEvent::with_cache_owner(
                    worker.worker_id,
                    event.event,
                    StorageTier::Disk,
                    owner,
                ))
                .await
                .unwrap();
        }
        entry.indexer.dump_events().await.unwrap();

        let select_id = "disk-after-local-disk";
        let mut preview = select_request();
        preview.selection_id = Some(select_id.into());
        preview.prompt = prompt_of(&tokens);
        preview.allowed_worker_ids = Some(HashSet::from([a.worker_id]));
        let selected = core.select(preview).await.unwrap();
        assert_eq!(selected.worker_id, a.worker_id);

        let (pending, _) = core
            .selection_cache
            .peek(&default_key(), select_id, Instant::now())
            .unwrap();
        assert_eq!(
            pending
                .kv_copy
                .as_ref()
                .map(|copy| copy.copy.additional_blocks()),
            (!gap).then_some(16)
        );
        if withdraw_owner {
            entry.indexer.set_residency_routing_snapshot(snapshot(
                ResidencyProjection::new([(b_owner, b)]).unwrap(),
            ));
        }
        let reserved = core
            .create_reservation(replay_reservation(select_id))
            .await
            .unwrap();
        assert_eq!(reserved.worker_id, a.worker_id);
        if gap || withdraw_owner {
            assert!(reserved.kv_hint.is_none());
        } else {
            let hint = reserved
                .kv_hint
                .expect("B's SSD extends A's contiguous prefix");
            assert_eq!(hint.actions.len(), 1);
            let action = &hint.actions[0];
            assert_eq!(action.action_type, "kv.fetch");
            assert_eq!(action.action_version, "1.0");
            assert_eq!(action.payload["source_tier"], "ssd");
            let payload: KvSourceLocationsPayload =
                serde_json::from_value(serde_json::to_value(&action.payload).unwrap()).unwrap();
            assert_eq!(payload.source_control_endpoint, b_endpoint);
            let expected: Vec<_> = compute_seq_hash_for_block(&local_hashes[..56])
                .into_iter()
                .map(dynamo_kv_hashing::ExternalSequenceBlockHash)
                .collect();
            assert_eq!(payload.block_hashes, expected);
        }
    }

    #[tokio::test]
    async fn disk_reservation_rechecks_attachment_publication_and_exact_receiver() {
        use dynamo_kv_events::{event::RouterEvent, residency::ResidencyOwner};
        use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
        use dynamo_kv_indexer::{
            DiskHintSourceIdentity, RemoteFetchCapabilities, ResidencyProjection,
            ResidencyRoutingSnapshot, ResolvedDiskHintSource, RouterHintSourceMetadata,
        };
        use dynamo_router_protocol::identity::{
            CacheOwnerId, CacheSemanticsId, ClusterId, IdentitySource, IndexerDomainId, PoolId,
            RoutingScopeId, StableDpSlotId,
        };

        let capture = crate::disk_hint_diagnostics::capture::Capture::default();
        let _subscriber = tracing::subscriber::set_default(capture.clone());

        let source = WorkerWithDpRank::new(1, 2);
        let target = WorkerWithDpRank::new(2, 5);
        let owner = CacheOwnerId::new(
            PoolId::new(
                IndexerDomainId::new(
                    CacheSemanticsId::new([1; 16], IdentitySource::Explicit),
                    RoutingScopeId::new([2; 16], IdentitySource::Explicit),
                ),
                ClusterId::new(3),
            ),
            StableDpSlotId::new([4; 16], IdentitySource::Explicit),
        );
        let protocols = RemoteFetchCapabilities {
            disk: ["adapter.v1".to_string()].into_iter().collect(),
        };
        let scope_name = "zone";
        let zone = "local";
        let legacy_endpoint = "tcp://dram:9000";
        let disk_endpoint = "tcp://disk:9001";
        let metadata = |endpoint: &str, zone: &str, protocols| RouterHintSourceMetadata {
            source_control_endpoint: endpoint.into(),
            worker_type: "decode".into(),
            topology_domains: HashMap::from([(scope_name.to_string(), zone.to_string())]),
            remote_fetch_capabilities: protocols,
        };
        let snapshot = |generation, epoch, zone| {
            ResidencyRoutingSnapshot::new(
                ResidencyProjection::new([(owner, source)]).unwrap(),
                [(
                    owner,
                    metadata(legacy_endpoint, zone, Default::default()),
                    Some(source),
                )],
            )
            .with_disk_hint_sources(ResolvedDiskHintSource::new(
                DiskHintSourceIdentity {
                    cache_owner_id: owner,
                    publisher_id: 10,
                    attachment_generation: generation,
                    readiness_epoch: epoch,
                },
                source,
                metadata(disk_endpoint, zone, protocols.clone()),
            ))
        };
        let mut config = test_config(true);
        config.disk_kv_transfer_hints = true;
        let core = core_with(
            config,
            default_hints(),
            copy_policy(),
            WorkerType::Aggregated,
            None,
        );
        let mut source_request = worker_with_kv_events(source.worker_id);
        source_request.data_parallel_start_rank = Some(source.dp_rank);
        core.upsert_worker(source_request).await.unwrap();
        let receiver = |capabilities| {
            let mut request = worker_with_kv_events(target.worker_id);
            request.data_parallel_start_rank = Some(target.dp_rank - 1);
            request.data_parallel_size = Some(2);
            request.router_hint_worker_type = Some("decode".to_string());
            request.topology_domains = HashMap::from([(scope_name.to_string(), zone.to_string())]);
            request.kv_transfer_domain = Some(scope_name.to_string());
            request.router_hint_remote_fetch_capabilities = capabilities;
            request
        };
        core.upsert_worker(receiver(HashMap::from([(
            target.dp_rank,
            protocols.clone(),
        )])))
        .await
        .unwrap();
        let entry = core.entry(&default_key()).unwrap();
        entry
            .indexer
            .set_residency_routing_snapshot(snapshot(1, 1, zone));
        let tokens: Vec<_> = (0..12).collect();
        let block_hashes = compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default());
        let hashes: Vec<_> = block_hashes.iter().map(|hash| hash.0).collect();
        for (tier, blocks) in [(StorageTier::HostPinned, 1), (StorageTier::Disk, 3)] {
            let event = store_event(
                source.worker_id,
                source.dp_rank,
                1,
                &[],
                &hashes[..blocks],
                tier,
            );
            entry
                .indexer
                .apply_event_routed(RouterEvent::with_cache_owner(
                    source.worker_id,
                    event.event,
                    tier,
                    owner,
                ))
                .await
                .unwrap();
        }
        entry.indexer.dump_events().await.unwrap();

        let disk_choice = KvTransferCandidateSource::DiskCacheOwner(
            ResidencyOwner::cache_owner(owner).compact_key(),
        );
        let preview = |id: &str| {
            let mut request = select_request();
            request.selection_id = Some(id.to_string());
            request.prompt = prompt_of(&tokens);
            request.allowed_worker_ids = Some(HashSet::from([target.worker_id]));
            request
        };
        for id in [
            "unreadable",
            "same-generation",
            "new-generation",
            "wrong-island",
            "downgrade",
        ] {
            let selected = core.select(preview(id)).await.unwrap();
            // The scorer selected the only rank that can take the three-block offer.
            assert_eq!(
                WorkerWithDpRank::new(selected.worker_id, selected.dp_rank),
                target
            );
        }
        capture.assert_decision("lookup", "matched", "");
        capture.assert_decision("lookup", "candidate_retained", "");
        let (retained, _) = core
            .selection_cache
            .peek(&default_key(), "same-generation", Instant::now())
            .unwrap();
        let pending = retained.kv_copy.as_ref().unwrap();
        assert_eq!(pending.copy.source(), disk_choice);
        assert_eq!(pending.copy.target(), target);
        let source_publication = pending
            .candidates
            .routing_snapshot
            .as_ref()
            .unwrap()
            .disk_hint_source(ResidencyOwner::cache_owner(owner).compact_key())
            .unwrap();
        assert_eq!(source_publication.identity.cache_owner_id, owner);
        assert_eq!(source_publication.worker, source);
        assert_eq!(
            source_publication.metadata.topology_domains[scope_name],
            zone
        );
        assert_eq!(pending.copy.additional_blocks(), 3);

        let input = prompt_of(&tokens);
        let mut operation = lease_operation(input.view(), "cache-bypassed", true);
        operation.pinned_worker = Some(target);
        let SelectionOutcome::Selected(bypassed) = core
            .run_selection_with_cache_credit(operation, false)
            .await
            .result
            .unwrap()
        else {
            panic!("cache-bypassed request was rejected");
        };
        assert!(bypassed.kv_hint.is_none());
        assert!(bypassed.response.kv_transfer_candidates.is_none());

        // The incompatible sibling can use the owner's HostPinned coverage.
        let mut fallback = reserve_request("legacy-fallback");
        fallback.prompt = prompt_of(&tokens);
        fallback.pinned_worker = Some(WorkerWithDpRank::new(target.worker_id, target.dp_rank - 1));
        let fallback = core.select_and_reserve(fallback).await.unwrap();
        let payload = &fallback.kv_hint.unwrap().actions[0].payload;
        assert_eq!(payload["source_control_endpoint"], legacy_endpoint);
        assert_eq!(payload["block_hashes"].as_array().unwrap().len(), 1);
        capture.assert_decision("selection", "rejected", "unsupported_receiver");
        capture.assert_request_id("selection", "legacy-fallback");

        for (id, current) in [
            ("unreadable", ResidencyRoutingSnapshot::default()),
            ("same-generation", snapshot(1, 2, zone)),
            ("new-generation", snapshot(2, 3, zone)),
            ("wrong-island", snapshot(1, 1, "remote")),
        ] {
            capture.clear();
            entry.indexer.set_residency_routing_snapshot(current);
            let reserved = core
                .create_reservation(replay_reservation(id))
                .await
                .unwrap();
            assert_eq!(reserved.worker_id, target.worker_id);
            assert!(reserved.kv_hint.is_none(), "{id}");
            let reason = if id == "wrong-island" {
                "incompatible_topology"
            } else {
                "stale_owner"
            };
            capture.assert_decision("booking", "rejected", reason);
        }
        capture.clear();
        entry
            .indexer
            .set_residency_routing_snapshot(snapshot(1, 2, zone));
        core.select(preview("fresh-lookup")).await.unwrap();
        let fresh = core
            .create_reservation(replay_reservation("fresh-lookup"))
            .await
            .unwrap();
        assert_eq!(
            fresh.kv_hint.unwrap().actions[0].payload["source_control_endpoint"],
            disk_endpoint,
        );
        capture.assert_decision("booking", "emitted", "");
        capture.assert_request_id("booking", "fresh-lookup");

        entry
            .indexer
            .set_residency_routing_snapshot(snapshot(1, 1, zone));
        core.upsert_worker(receiver(HashMap::from([(
            target.dp_rank - 1,
            protocols.clone(),
        )])))
        .await
        .unwrap();
        let reserved = core
            .create_reservation(replay_reservation("downgrade"))
            .await
            .unwrap();
        assert_eq!(reserved.worker_id, target.worker_id);
        assert!(reserved.kv_hint.is_none());
        capture.assert_decision("booking", "rejected", "unsupported_receiver");

        capture.clear();
        core.upsert_worker(receiver(HashMap::from([(
            target.dp_rank,
            RemoteFetchCapabilities {
                disk: ["different.v1".to_string()].into_iter().collect(),
            },
        )])))
        .await
        .unwrap();
        let mut incompatible = reserve_request("wrong-protocol");
        incompatible.prompt = prompt_of(&tokens);
        incompatible.pinned_worker = Some(target);
        let reserved = core.select_and_reserve(incompatible).await.unwrap();
        assert_eq!(
            reserved.kv_hint.unwrap().actions[0].payload["source_control_endpoint"],
            legacy_endpoint,
        );
        capture.assert_decision("selection", "rejected", "incompatible_protocol");

        capture.clear();
        entry
            .indexer
            .set_residency_routing_snapshot(snapshot(1, 1, zone).with_disk_hint_sources([]));
        let mut unsupported = reserve_request("unsupported-source");
        unsupported.prompt = prompt_of(&tokens);
        unsupported.pinned_worker = Some(target);
        core.select_and_reserve(unsupported).await.unwrap();
        capture.assert_decision("lookup", "rejected", "unsupported_source");
    }

    #[tokio::test]
    async fn a_committing_selection_needs_a_copy_consumer() {
        let core = core_with(
            test_config(true),
            hints(vec![("record", Recorder::new())]),
            copy_policy(),
            WorkerType::Aggregated,
            None,
        );
        let record = core
            .upsert_worker(worker_with_kv_events(1))
            .await
            .expect("upsert");
        assert!(
            record.not_schedulable_reasons.iter().any(|reason| reason
                .contains("none of the hints in worker_selection.aggregated.hints sends them")),
            "{record:?}"
        );
    }
}
