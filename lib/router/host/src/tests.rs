// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
use dynamo_kv_router::plugins::worker_selection::{
    WorkerCandidate, WorkerCapacity, WorkerFilter, WorkerInputView, WorkerPicker,
    WorkerSelectionPolicyError, WorkerSelectionRequest,
};
use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use tokio::sync::watch;

use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;

#[test]
fn all_filtered_workers_map_to_unavailable() {
    let error = map_scheduler_error(KvSchedulerError::AllEligibleWorkersFiltered);
    let dynamo_error = error
        .downcast_ref::<DynamoError>()
        .expect("filtered workers should produce a DynamoError");

    assert_eq!(dynamo_error.error_type(), ErrorType::Unavailable);

    let error = map_scheduler_error(KvSchedulerError::NoEndpoints);
    let dynamo_error = dynamo_error::http::find_canonical_error_in_chain(error.as_ref())
        .expect("no eligible worker should produce a DynamoError");
    assert_eq!(dynamo_error.error_type(), ErrorType::Unavailable);
    assert_eq!(
        dynamo_error.message(),
        "no endpoints available to route work"
    );
    assert!(matches!(
        dynamo_error::http::http_action_for_error(dynamo_error),
        dynamo_error::http::ClientErrorAction::Respond { status, .. } if status.as_u16() == 503
    ));

    let error = map_scheduler_error(KvSchedulerError::AllEligibleWorkersOverloaded);
    let dynamo_error = error
        .downcast_ref::<DynamoError>()
        .expect("overloaded workers should produce a DynamoError");

    assert_eq!(dynamo_error.error_type(), ErrorType::ResourceExhausted);
}

#[test]
fn unknown_policy_class_maps_to_invalid_argument() {
    let error = map_scheduler_error(KvSchedulerError::UnknownPolicyClass("missing".to_string()));
    let dynamo_error = error
        .downcast_ref::<DynamoError>()
        .expect("an unknown policy class should produce a DynamoError");

    assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
    assert_eq!(dynamo_error.message(), "unknown policy class \"missing\"");
    assert_eq!(dynamo_error.reason().as_str(), "request.invalid_argument");
    // The refusal context displays as the error and leaves it the one hosts classify.
    assert!(error.downcast_ref::<UnknownPolicyClassRefusal>().is_some());
    assert_eq!(error.to_string(), dynamo_error.to_string());
    assert_eq!(
        dynamo_error::http::find_canonical_error_in_chain(error.as_ref()),
        Some(dynamo_error)
    );
}

#[test]
fn queue_deadline_keeps_its_reason_through_serialization() {
    let error = map_scheduler_error(KvSchedulerError::DeadlineExceeded);
    let error = error.downcast_ref::<DynamoError>().unwrap();
    let decoded: DynamoError =
        serde_json::from_value(serde_json::to_value(error).unwrap()).unwrap();
    assert_eq!(decoded.class(), ErrorType::DeadlineExceeded);
    assert_eq!(decoded.reason().as_str(), "router.queue_deadline_exceeded");
    assert!(dynamo_error::request_deadline_exceeded(&decoded));
}

#[test]
fn worker_selection_receives_complete_session_context() {
    use dynamo_frontend_protocols::worker::preprocessor::{AgentContext, InputTrigger};
    use dynamo_router_protocol::session::WorkerSelectionInputTrigger;

    let context = AgentContext {
        session_id: "child-session".into(),
        parent_session_id: Some("root-session".into()),
        session_final: Some(true),
        agent_headers: std::collections::BTreeMap::from([(
            "x-claude-code-compaction".into(),
            vec!["future-trigger".into()],
        )])
        .into(),
        input_trigger: Some(InputTrigger::ToolResult),
    };

    let selection_context = to_worker_selection_session_context(&context);

    assert_eq!(selection_context.session_id(), "child-session");
    assert_eq!(selection_context.parent_session_id(), Some("root-session"));
    assert_eq!(selection_context.session_final(), Some(true));
    assert_eq!(
        selection_context.agent_headers(),
        context.agent_headers.as_ref()
    );
    assert_eq!(
        selection_context.input_trigger(),
        Some(WorkerSelectionInputTrigger::ToolResult)
    );
}

#[test]
fn keyed_tracking_requires_nonempty_model_name() {
    assert!(resolve_tracking_model_name(TrackingHashAlgorithm::KeyedXxh3V1, None).is_err());
    assert!(resolve_tracking_model_name(TrackingHashAlgorithm::KeyedXxh3V1, Some("")).is_err());
    assert_eq!(
        resolve_tracking_model_name(TrackingHashAlgorithm::KeyedXxh3V1, Some("model-a")).unwrap(),
        "model-a"
    );
}

#[test]
fn public_tracking_preserves_optional_model_name() {
    assert_eq!(
        resolve_tracking_model_name(TrackingHashAlgorithm::PublicXxh3V1, None).unwrap(),
        ""
    );
    assert_eq!(
        resolve_tracking_model_name(TrackingHashAlgorithm::PublicXxh3V1, Some("")).unwrap(),
        ""
    );
}

#[test]
fn kv_event_source_requirement_matrix() {
    for role in [
        None,
        Some(WorkerType::Aggregated),
        Some(WorkerType::Prefill),
        Some(WorkerType::Decode),
        Some(WorkerType::Encode),
    ] {
        for inputs in [
            WorkerInputs::LOAD,
            WorkerInputs::CACHE | WorkerInputs::LOAD,
            WorkerInputs::KV_COPY | WorkerInputs::LOAD,
        ] {
            for overlap_score_credit in [0.0, 1.0, 2.0] {
                for use_kv_events in [false, true] {
                    for use_remote_indexer in [false, true] {
                        for conditional_disagg_enabled in [false, true] {
                            let config = KvRouterConfig {
                                overlap_score_credit,
                                use_kv_events,
                                use_remote_indexer,
                                conditional_disagg_enabled,
                                ..Default::default()
                            };
                            let reads_index = inputs.contains(WorkerInputs::CACHE)
                                || inputs.contains(WorkerInputs::KV_COPY);
                            let expected = if !reads_index || !use_kv_events || use_remote_indexer {
                                KvEventSourceRequirement::NotRequired
                            } else if role.is_none() {
                                KvEventSourceRequirement::Unknown
                            } else if role == Some(WorkerType::Decode) && conditional_disagg_enabled
                            {
                                KvEventSourceRequirement::ConditionalDisaggDecodeCache
                            } else {
                                KvEventSourceRequirement::CacheAwareRouting
                            };
                            let actual = KvEventSourceRequirement::derive(role, &config, inputs);
                            assert_eq!(actual, expected);
                            assert_eq!(
                                actual.should_subscribe(),
                                reads_index && use_kv_events && !use_remote_indexer,
                            );
                        }
                    }
                }
            }
        }
    }
}

struct FakeSharedCache {
    hits: Option<dynamo_worker_selection::host::SharedCacheHits>,
    should_error: bool,
}

#[async_trait]
impl SharedKvCache for FakeSharedCache {
    async fn check_blocks(
        &self,
        _tokens: &[u32],
        _block_size: u32,
        _cache_namespace: Option<&str>,
    ) -> Result<dynamo_worker_selection::host::SharedCacheHits, KvRouterError> {
        if self.should_error {
            Err(KvRouterError::IndexerOffline)
        } else {
            Ok(self.hits.clone().unwrap_or_default())
        }
    }
}

/// Picks a fixed worker after checking the shared-cache hits the router
/// projected into the candidate table.
struct FixedPicker {
    expected_shared_blocks: Option<u32>,
    worker: WorkerWithDpRank,
}

impl WorkerPicker for FixedPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE | WorkerInputs::LOAD
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let row = input
            .candidates()
            .iter()
            .position(|candidate| candidate.worker() == self.worker)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("fixed worker not eligible"))?;
        let cache = input.cache().unwrap().get(row).unwrap();
        let shared = cache
            .shared_hits()
            .map(|hits| hits.hits_beyond(cache.device_overlap_blocks().round().max(0.0) as u32))
            .filter(|blocks| *blocks > 0);
        assert_eq!(shared, self.expected_shared_blocks);
        Ok(row)
    }
}

struct RejectAll;

impl WorkerFilter for RejectAll {
    fn keep(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        _candidate: WorkerCandidate<'_>,
    ) -> Result<bool, WorkerSelectionPolicyError> {
        Ok(false)
    }
}

struct LoadOnlyPicker;

impl WorkerPicker for LoadOnlyPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        _input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        unreachable!("capability construction test does not select a worker")
    }
}

struct DeclaredInputsPicker(WorkerInputs);

impl WorkerPicker for DeclaredInputsPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        self.0
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        _input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        unreachable!("capability construction test does not select a worker")
    }
}

fn fixed_policy(
    expected_shared_blocks: Option<u32>,
    worker: WorkerWithDpRank,
) -> SelectionPolicySource {
    SelectionPolicySource::Factory(Arc::new(move |_context| {
        WorkerSelectionPolicy::new(
            "decode",
            Vec::new(),
            Box::new(FixedPicker {
                expected_shared_blocks,
                worker,
            }),
        )
    }))
}

fn picker_policy(
    picker: impl Fn() -> Box<dyn WorkerPicker> + Send + Sync + 'static,
) -> SelectionPolicySource {
    SelectionPolicySource::Factory(Arc::new(move |_context| {
        WorkerSelectionPolicy::new("decode", Vec::new(), picker())
    }))
}

async fn make_test_component(name: &str) -> dynamo_runtime::component::Component {
    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
        .await
        .unwrap();
    let namespace = drt.namespace(format!("test-ns-{name}")).unwrap();
    namespace
        .component(format!("test-component-{name}"))
        .unwrap()
}

async fn make_router_without_membership(worker_role: Option<WorkerType>) -> Result<KvRouter> {
    make_router(
        "role-aware-subscription",
        HashMap::from([(7, ModelRuntimeConfig::default())]),
        16,
        picker_policy(|| Box::new(LoadOnlyPicker)),
        None,
        worker_role,
        "decode",
        KvRouterConfig {
            skip_initial_worker_wait: true,
            router_event_threads: 1,
            ..Default::default()
        },
    )
    .await
}

#[tokio::test]
async fn classifier_context_tracks_capacity_and_registered_ranks() {
    let mut router = make_router_without_membership(Some(WorkerType::Decode))
        .await
        .unwrap();
    let (tx, workers) = watch::channel(HashMap::from([
        (
            7,
            ModelRuntimeConfig {
                total_kv_blocks: Some(100),
                max_num_batched_tokens: Some(8192),
                data_parallel_start_rank: 2,
                data_parallel_size: 2,
                ..Default::default()
            },
        ),
        (8, ModelRuntimeConfig::default()),
    ]));
    router.workers_with_configs = workers;
    let context = router.request_classifier_context();
    assert_eq!(context.block_size(), 16);
    let mut snapshot = context.workers();
    snapshot.sort_by_key(WorkerInfo::worker);
    let advertised = WorkerCapacity::new(Some(8192), Some(100));
    assert_eq!(
        snapshot,
        vec![
            WorkerInfo::new(WorkerWithDpRank::new(7, 2), advertised),
            WorkerInfo::new(WorkerWithDpRank::new(7, 3), advertised),
            WorkerInfo::new(WorkerWithDpRank::new(8, 0), WorkerCapacity::default()),
        ]
    );
    tx.send(HashMap::from([(
        8,
        ModelRuntimeConfig {
            total_kv_blocks: Some(200),
            ..Default::default()
        },
    )]))
    .unwrap();
    assert_eq!(
        context.workers(),
        vec![WorkerInfo::new(
            WorkerWithDpRank::new(8, 0),
            WorkerCapacity::new(None, Some(200)),
        )]
    );
    tx.send(HashMap::new()).unwrap();
    assert!(context.workers().is_empty());
}

#[tokio::test]
async fn cache_inputs_control_indexer_and_subscription() {
    for role in [None, Some(WorkerType::Aggregated), Some(WorkerType::Decode)] {
        for use_kv_events in [false, true] {
            for overlap_score_credit in [0.0, 1.0] {
                for wants_cache in [false, true] {
                    let policy = if wants_cache {
                        fixed_policy(None, WorkerWithDpRank::from_worker_id(7))
                    } else {
                        picker_policy(|| Box::new(LoadOnlyPicker))
                    };
                    let result = make_router(
                        "cache-input-gate",
                        HashMap::from([(7, ModelRuntimeConfig::default())]),
                        16,
                        policy,
                        None,
                        role,
                        "decode",
                        KvRouterConfig {
                            use_kv_events,
                            overlap_score_credit,
                            conditional_disagg_enabled: true,
                            skip_initial_worker_wait: true,
                            router_event_threads: 1,
                            ..Default::default()
                        },
                    )
                    .await;
                    if wants_cache && use_kv_events {
                        // No membership watch was provided: reaching subscription setup is
                        // required even for zero scoring credit and decode/unknown roles.
                        let error = result.err().expect("CACHE needs a source membership watch");
                        assert!(
                            error
                                .to_string()
                                .contains("KV source membership watch is required")
                        );
                    } else {
                        let router = result.unwrap();
                        assert_eq!(matches!(router.indexer, Indexer::None), !wants_cache);
                        assert!(
                            !router
                                .ingress
                                .as_ref()
                                .is_some_and(|ingress| ingress.has_subscription())
                        );
                        router.cancellation_token.cancel();
                    }
                }
            }
        }
    }
}

/// A worker advertising what `RecurrentKvLayout.runtime_metadata()` in
/// `components/src/dynamo/vllm/cache_info.py` publishes. The worker's unit
/// tests pin the same JSON, and the Python binding parses it the same way.
fn vllm_hybrid_worker(dp_size: u32) -> ModelRuntimeConfig {
    let layout: serde_json::Value =
        serde_json::from_str(r#"{"recurrent_groups": [0, 1]}"#).unwrap();
    let mut config = ModelRuntimeConfig {
        data_parallel_size: dp_size,
        ..Default::default()
    };
    config
        .set_engine_specific("kv_cache_group_layout_v1", layout)
        .unwrap();
    config
}

/// One reconciler pass with nothing declared before it, and applied: a
/// declaration is queued on the worker's checkpoint lane, and a dump
/// waits for the lanes.
async fn reconcile_recurrent_layouts(
    indexer: &Indexer,
    workers: &HashMap<WorkerId, ModelRuntimeConfig>,
) {
    for worker in recurrent_rank_changes(workers, &mut HashMap::new()).undeclared {
        indexer.declare_recurrent_layout(worker);
    }
    indexer
        .dump_events()
        .await
        .expect("the dump waits for the checkpoint lanes");
}

/// A pass declares what earlier passes did not and names the ranks that
/// are gone, and a worker that left and returned is declared again.
#[test]
fn a_reconciler_pass_declares_what_is_new_and_names_what_left() {
    let mut seen = RecurrentRanksSeen::new();
    let mut workers = HashMap::from([
        (7, vllm_hybrid_worker(2)),
        (8, ModelRuntimeConfig::default()),
    ]);
    // (undeclared, departed)
    let mut pass = |workers: &HashMap<WorkerId, ModelRuntimeConfig>| {
        let mut changes = recurrent_rank_changes(workers, &mut seen);
        changes.undeclared.sort();
        changes.departed.sort();
        (changes.undeclared, changes.departed)
    };
    let ranks = |worker_id, ranks: std::ops::Range<u32>| -> Vec<WorkerWithDpRank> {
        ranks
            .map(|rank| WorkerWithDpRank::new(worker_id, rank))
            .collect()
    };
    assert_eq!(pass(&workers), (ranks(7, 0..2), vec![]));
    assert_eq!(pass(&workers), (vec![], vec![]));

    workers.insert(9, vllm_hybrid_worker(1));
    assert_eq!(pass(&workers), (ranks(9, 0..1), vec![]));

    // A worker that left: its ranks are gone, once.
    workers.remove(&7);
    assert_eq!(pass(&workers), (vec![], ranks(7, 0..2)));
    assert_eq!(pass(&workers), (vec![], vec![]));
    workers.insert(7, vllm_hybrid_worker(2));
    assert_eq!(pass(&workers), (ranks(7, 0..2), vec![]));

    // A worker with fewer ranks: the one it dropped is gone.
    workers.insert(7, vllm_hybrid_worker(1));
    assert_eq!(pass(&workers), (ranks(7, 0..1), ranks(7, 1..2)));

    // A worker that comes back with other ranks and no recurrent group:
    // the rank it declared is gone.
    let dense = ModelRuntimeConfig {
        data_parallel_size: 3,
        ..Default::default()
    };
    workers.insert(7, dense);
    assert_eq!(pass(&workers), (vec![], ranks(7, 0..1)));
    assert_eq!(pass(&workers), (vec![], vec![]));

    // A dense worker that leaves was never declared.
    workers.remove(&8);
    assert_eq!(pass(&workers), (vec![], vec![]));
}

/// A dense worker is remembered, so a later pass does not read its
/// layout again; it is forgotten when it leaves.
#[test]
fn a_reconciler_pass_reads_a_dense_worker_s_layout_once() {
    let mut seen = RecurrentRanksSeen::new();
    let mut workers = HashMap::from([(8, ModelRuntimeConfig::default())]);
    let changes = recurrent_rank_changes(&workers, &mut seen);
    assert!(changes.undeclared.is_empty() && changes.departed.is_empty());
    assert_eq!(seen.get(&8), Some(&None));

    // Under the same worker id the layout is not read a second time.
    workers.insert(8, vllm_hybrid_worker(1));
    let changes = recurrent_rank_changes(&workers, &mut seen);
    assert!(changes.undeclared.is_empty() && changes.departed.is_empty());

    workers.remove(&8);
    workers.insert(9, ModelRuntimeConfig::default());
    let changes = recurrent_rank_changes(&workers, &mut seen);
    assert!(changes.undeclared.is_empty() && changes.departed.is_empty());
    assert!(!seen.contains_key(&8));

    workers.insert(8, vllm_hybrid_worker(1));
    let changes = recurrent_rank_changes(&workers, &mut seen);
    assert_eq!(changes.undeclared, vec![WorkerWithDpRank::new(8, 0)]);
    assert!(changes.departed.is_empty());
}

/// The reconciler retires a departed rank on a remote primary's layout
/// table, which no worker removal reaches.
#[tokio::test]
async fn the_reconciler_retires_a_departed_rank_on_a_remote_primary() {
    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_kv_indexer::host::{RemotePrimary, TieredMatchDetails};

    /// The reconciler asks the primary nothing.
    struct IdlePrimary;
    #[async_trait]
    impl RemotePrimary for IdlePrimary {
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

    async fn until(what: &str, holds: impl Fn() -> bool) {
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !holds() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{what}"));
    }

    let stays = WorkerWithDpRank::new(7, 0);
    let leaves = WorkerWithDpRank::new(9, 0);
    let (sender, workers) = watch::channel(HashMap::from([
        (7, vllm_hybrid_worker(1)),
        (9, vllm_hybrid_worker(1)),
    ]));
    let layouts = Arc::new(dynamo_kv_indexer::KvCacheGroupResidency::new());
    let cancellation = CancellationToken::new();
    start_recurrent_layout_reconciler(
        Indexer::Remote {
            recurrent_layouts: layouts.clone(),
            primary: Arc::new(IdlePrimary),
            approx: None,
            primary_records_routing_decisions: false,
        },
        workers,
        cancellation.clone(),
    );
    until("the first pass declares both workers", || {
        layouts.is_hybrid(stays) && layouts.is_hybrid(leaves)
    })
    .await;

    sender.send_modify(|workers| {
        workers.remove(&leaves.worker_id);
    });
    until("the departed worker stops being hybrid", || {
        !layouts.is_hybrid(leaves)
    })
    .await;
    assert!(layouts.is_hybrid(stays));
    cancellation.cancel();
}

fn is_hybrid(indexer: &Indexer, worker: WorkerWithDpRank) -> bool {
    match indexer {
        Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } => {
            lower_tier.group_residency().is_hybrid(worker)
        }
        _ => false,
    }
}

#[tokio::test]
async fn advertised_recurrent_layout_declares_every_rank_of_the_worker_hybrid() {
    let indexer = dynamo_kv_indexer::create_indexer(16, 1);
    let workers = HashMap::from([
        (7, vllm_hybrid_worker(2)),
        (8, ModelRuntimeConfig::default()),
    ]);
    reconcile_recurrent_layouts(&indexer, &workers).await;
    for rank in 0..2 {
        assert!(is_hybrid(&indexer, WorkerWithDpRank::new(7, rank)));
    }
    assert!(!is_hybrid(&indexer, WorkerWithDpRank::new(8, 0)));
}

#[tokio::test]
async fn approximate_router_leaves_an_advertised_hybrid_worker_dense() {
    let worker = WorkerWithDpRank::from_worker_id(7);
    let workers = HashMap::from([(7, vllm_hybrid_worker(1))]);
    let router = make_router(
        "recurrent-layout-approximate",
        workers.clone(),
        16,
        fixed_policy(None, worker),
        None,
        Some(WorkerType::Decode),
        "decode",
        KvRouterConfig {
            use_kv_events: false,
            skip_initial_worker_wait: true,
            router_event_threads: 1,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    // Time for a reconciler's first pass, had one been started. No
    // checkpoint event can arrive here, so a hybrid worker would lose the
    // credit of every prefix the router records for it.
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert!(!is_hybrid(&router.indexer, worker));
    // The declaration would have applied to this index.
    reconcile_recurrent_layouts(&router.indexer, &workers).await;
    assert!(is_hybrid(&router.indexer, worker));
    router.cancellation_token.cancel();
}

#[tokio::test]
async fn builtin_load_only_modes_skip_indexing_and_subscriptions() {
    for role in [WorkerType::Aggregated, WorkerType::Decode] {
        let router = make_router(
            "builtin-load-only",
            HashMap::from([(7, ModelRuntimeConfig::default())]),
            2,
            SelectionPolicySource::Registry,
            None,
            Some(role),
            role.default_selector_label(),
            KvRouterConfig {
                overlap_score_credit: if role == WorkerType::Decode { 1.0 } else { 0.0 },
                use_kv_events: role == WorkerType::Decode,
                router_assume_kv_reuse: false,
                skip_initial_worker_wait: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(
            !router
                .required_worker_inputs()
                .contains(WorkerInputs::CACHE)
        );
        assert!(matches!(router.indexer, Indexer::None));
        assert!(
            !router
                .ingress
                .as_ref()
                .is_some_and(|ingress| ingress.has_subscription())
        );
        let tokens = vec![11, 12, 13, 14];
        for _ in 0..2 {
            router
                .record_routing_decision(
                    TokensWithHashes::new(tokens.clone(), 2),
                    WorkerWithDpRank::from_worker_id(7),
                )
                .await
                .unwrap();
            let FindBestMatchOutcome::Routed { cached_tokens, .. } =
                find_best_match(&router, &tokens, false).await.unwrap()
            else {
                panic!("load-only request must route");
            };
            assert_eq!(cached_tokens, 0);
            assert_eq!(
                router
                    .prefill_load_hint_for(tokens.len(), cached_tokens, true)
                    .unwrap()
                    .initial_effective_prefill_tokens,
                tokens.len()
            );
        }
        router.cancellation_token.cancel();
    }
}

#[tokio::test]
async fn indexer_features_require_declared_cache_inputs() {
    for feature in ["serve_indexer", "enable_session_prefix_index"] {
        let config = KvRouterConfig {
            serve_indexer: feature == "serve_indexer",
            enable_session_prefix_index: feature == "enable_session_prefix_index",
            overlap_score_credit: 0.0,
            ..Default::default()
        };
        config.validate().unwrap();
        let source = picker_policy(|| Box::new(LoadOnlyPicker));
        let error = source
            .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
            .err()
            .expect("host features must not enable undeclared cache input");
        assert!(error.to_string().contains(feature));
        assert!(error.to_string().contains("WorkerInputs::CACHE"));
        fixed_policy(None, WorkerWithDpRank::from_worker_id(7))
            .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
            .expect("CACHE allows indexer features even with zero scoring credit");
    }
}

#[tokio::test]
async fn resident_blocks_require_declared_cache_input() {
    let config = KvRouterConfig::default();
    let error = picker_policy(|| Box::new(DeclaredInputsPicker(RESIDENT_BLOCKS)))
        .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
        .err()
        .expect("without CACHE there is no indexer to count blocks");
    assert!(error.to_string().contains("RESIDENT_BLOCKS"));
    assert!(error.to_string().contains("WorkerInputs::CACHE"));
    picker_policy(|| Box::new(DeclaredInputsPicker(RESIDENT_BLOCKS | WorkerInputs::CACHE)))
        .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
        .expect("CACHE starts the indexer the counts come from");
}

#[tokio::test]
async fn load_only_selector_skips_cache_inputs() {
    let router = make_router(
        "load-only-capability",
        HashMap::from([(7, ModelRuntimeConfig::default())]),
        16,
        picker_policy(|| Box::new(LoadOnlyPicker)),
        Some(Arc::new(FakeSharedCache {
            hits: None,
            should_error: false,
        })),
        Some(WorkerType::Prefill),
        "prefill",
        KvRouterConfig {
            skip_initial_worker_wait: true,
            router_event_threads: 1,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(router.required_worker_inputs(), WorkerInputs::LOAD);
    assert!(matches!(router.indexer, Indexer::None));
    assert!(
        !router
            .ingress
            .as_ref()
            .is_some_and(|ingress| ingress.has_subscription())
    );
    assert!(router.shared_cache.is_none());
    assert!(matches!(
        router.dump_events().await,
        Err(KvRouterError::Unsupported(message)) if message == "event dumping requires a KV indexer"
    ));
}

/// One router over `workers`, no KV event subscription; `role` is the
/// worker role and its metric label.
#[allow(clippy::too_many_arguments)]
async fn make_router(
    name: &str,
    workers: HashMap<WorkerId, ModelRuntimeConfig>,
    block_size: u32,
    policy: SelectionPolicySource,
    shared_cache: Option<Arc<dyn SharedKvCache>>,
    worker_role: Option<WorkerType>,
    metric_label: &'static str,
    config: KvRouterConfig,
) -> Result<KvRouter> {
    make_router_with_watch(
        name,
        workers,
        block_size,
        policy,
        shared_cache,
        worker_role,
        metric_label,
        config,
    )
    .await
    .map(|(router, _tx)| router)
}

/// [`make_router`] that also hands back the worker-config watch sender.
#[allow(clippy::too_many_arguments)]
async fn make_router_with_watch(
    name: &str,
    workers: HashMap<WorkerId, ModelRuntimeConfig>,
    block_size: u32,
    policy: SelectionPolicySource,
    shared_cache: Option<Arc<dyn SharedKvCache>>,
    worker_role: Option<WorkerType>,
    metric_label: &'static str,
    config: KvRouterConfig,
) -> Result<(
    KvRouter,
    watch::Sender<HashMap<WorkerId, ModelRuntimeConfig>>,
)> {
    let component = make_test_component(name).await;
    let endpoint = component.endpoint("backend");
    let client = endpoint.client().await?;
    let (tx, rx) = watch::channel(workers);
    let router = KvRouter::new_with_worker_role(
        endpoint,
        client,
        rx,
        None,
        block_size,
        policy,
        Some(config),
        None,
        worker_role,
        metric_label,
        None,
        0,
        shared_cache,
        None,
    )
    .await?;
    Ok((router, tx))
}

/// Workers that appear on the config watch after construction become
/// routable even when the router did not wait for an initial worker.
#[tokio::test]
async fn skip_initial_worker_wait_still_monitors_worker_config_updates() {
    let (router, tx) = make_router_with_watch(
        "skip-initial-worker-watch",
        HashMap::from([(0, ModelRuntimeConfig::default())]),
        2,
        SelectionPolicySource::Registry,
        None,
        Some(WorkerType::Decode),
        "decode",
        KvRouterConfig {
            skip_initial_worker_wait: true,
            use_kv_events: false,
            router_track_active_blocks: false,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    // Catalog upserts reach the scheduler's slots asynchronously.
    async fn wait_for_worker(router: &KvRouter, worker_id: WorkerId) -> Vec<PotentialLoad> {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let loads = router
                    .get_potential_loads(&[1, 2, 3, 4], None, None, None, None)
                    .await
                    .unwrap();
                if loads.iter().any(|load| load.worker_id == worker_id) {
                    return loads;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("worker {worker_id} never became routable"))
    }
    assert_eq!(wait_for_worker(&router, 0).await.len(), 1);

    tx.send(HashMap::from([
        (0, ModelRuntimeConfig::default()),
        (1, ModelRuntimeConfig::default()),
    ]))
    .unwrap();
    assert_eq!(wait_for_worker(&router, 1).await.len(), 2);
}

/// Three default-config workers under the registry policy, with
/// `router_track_active_blocks` on so bookings send tracking hashes.
pub(super) async fn tracked_router(name: &str) -> KvRouter {
    // Prefill load decays with wall time and would let near-ties flip
    // between two runs microseconds apart.
    let config = KvRouterConfig {
        use_kv_events: false,
        router_track_prefill_tokens: false,
        skip_initial_worker_wait: true,
        ..Default::default()
    };
    let workers = (0..3)
        .map(|worker_id| (worker_id, ModelRuntimeConfig::default()))
        .collect();
    make_router(
        name,
        workers,
        2,
        SelectionPolicySource::Registry,
        None,
        None,
        "decode",
        config,
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn lora_demand_follows_public_booking_ownership_without_replica_sync() {
    use crate::lora_demand::LoraDemand;
    use dynamo_lora::{LoadEstimator, LoraFilter, LoraRoutingTable, LoraStateTracker};

    let mut router = tracked_router("lora-demand-public-paths").await;
    assert!(!router.kv_router_config.router_replica_sync);
    let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
    let tracker = LoraStateTracker::new();
    tracker.handle_mdc_addition(
        WorkerWithDpRank::new(0, 0),
        &dynamo_model_card::model_card::LoraInfo {
            name: "dyn-lora-legacy-alias".into(),
            max_gpu_lora_count: Some(4),
        },
    );
    router.admission_policy = Some(crate::lora_routing::LoraKvPolicy::kv(
        Arc::new(LoraFilter::new(LoraRoutingTable::new(), tracker)),
        Some(demand.clone()),
    ));
    async fn select(router: &KvRouter, id: &str, tracked: bool) -> AdmittedFindBestMatchOutcome {
        router
            .find_best_match_details_with_policy_class_admitted(
                Some(id),
                &[1, 2],
                None,
                None,
                tracked,
                false,
                Some("dyn-lora-legacy-alias".into()),
                None,
                0.0,
                0,
                None,
                None,
                None,
                None,
                None,
                RoutingConstraints::default(),
            )
            .await
            .unwrap()
    }
    let query = select(&router, "query", false).await;
    assert!(query.booking.is_none());
    assert!(demand.estimator.get_raw_arrival_counts().is_empty());

    let abandoned = select(&router, "abandoned", true).await;
    assert_eq!(
        demand.estimator.get_inflight_counts()["dyn-lora-legacy-alias"],
        1
    );
    drop(abandoned);
    assert!(demand.estimator.get_inflight_counts().is_empty());

    let (_, booking) = select(&router, "enrolled", true).await.into_parts();
    router
        .enroll_public_request_attempt(booking.unwrap(), None)
        .await
        .unwrap();
    assert_eq!(
        demand.estimator.get_inflight_counts()["dyn-lora-legacy-alias"],
        1
    );
    router.free("enrolled").await.unwrap();
    assert!(demand.estimator.get_inflight_counts().is_empty());

    router
        .add_request(
            "explicit".into(),
            &[1, 2],
            None,
            0,
            None,
            WorkerWithDpRank::new(0, 0),
            Some("dyn-lora-legacy-alias".into()),
            None,
            None,
        )
        .await;
    assert_eq!(
        demand.estimator.get_inflight_counts()["dyn-lora-legacy-alias"],
        1
    );
    router.free("explicit").await.unwrap();
    assert!(demand.estimator.get_inflight_counts().is_empty());
    assert_eq!(
        demand.estimator.get_raw_arrival_counts()["dyn-lora-legacy-alias"],
        3
    );
    for name in ["unregistered", "dyn-lora-runtime-key"] {
        router
            .add_request(
                name.into(),
                &[1, 2],
                None,
                0,
                None,
                WorkerWithDpRank::new(0, 0),
                Some(name.into()),
                None,
                None,
            )
            .await;
        router.free(name).await.unwrap();
        assert!(!demand.estimator.get_raw_arrival_counts().contains_key(name));
    }
    router.cancellation_token.cancel();
}

#[rstest::rstest]
#[case::single(1)]
#[case::concurrent(4)]
#[tokio::test]
async fn direct_kv_index_uses_the_configured_event_threads(#[case] threads: u32) {
    let component = make_test_component(&format!("direct-kv-threads-{threads}")).await;
    let endpoint = component.endpoint("backend");
    let client = endpoint.client().await.unwrap();
    let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
    let parent_token = component.drt().child_token();
    let router = KvRouter::new_with_worker_role_and_scheduler_load(
        endpoint,
        client,
        workers,
        None,
        2,
        SelectionPolicySource::Registry,
        Some(KvRouterConfig {
            router_event_threads: threads,
            skip_initial_worker_wait: true,
            ..Default::default()
        }),
        None,
        None,
        "decode",
        None,
        0,
        None,
        None,
        SchedulerLoadSender::disabled(parent_token.child_token()),
        parent_token,
        true,
    )
    .await
    .unwrap();
    assert!(router.ingress.is_none());
    // One thread is the single-threaded index, which the selection
    // service's default of four would not build.
    assert_eq!(
        matches!(router.indexer, Indexer::Concurrent { .. }),
        threads > 1
    );
    assert_eq!(
        matches!(router.indexer, Indexer::Single { .. }),
        threads == 1
    );
}

#[tokio::test]
async fn direct_kv_events_reject_a_served_index() {
    let component = make_test_component("direct-kv-served").await;
    let endpoint = component.endpoint("backend");
    let client = endpoint.client().await.unwrap();
    let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
    let parent_token = component.drt().child_token();
    let rejected = KvRouter::new_with_worker_role_and_scheduler_load(
        endpoint,
        client,
        workers,
        None,
        2,
        fixed_policy(None, WorkerWithDpRank::from_worker_id(7)),
        Some(KvRouterConfig {
            serve_indexer: true,
            skip_initial_worker_wait: true,
            ..Default::default()
        }),
        None,
        Some(WorkerType::Decode),
        "decode",
        Some("served-model".to_string()),
        0,
        None,
        None,
        SchedulerLoadSender::disabled(parent_token.child_token()),
        parent_token,
        true,
    )
    .await
    .err()
    .expect("a served index nothing can reach must be rejected");
    assert!(rejected.to_string().contains("serve_indexer"), "{rejected}");
}

#[rstest::rstest]
#[case::single(1)]
#[case::concurrent(4)]
#[tokio::test]
async fn direct_kv_index_records_sessions_and_counts_events(#[case] threads: u32) {
    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_indexer::host::{KvIndexerMetrics, METRIC_EVENT_STORED};
    use indexer::KvIndexerMetricsExt as _;

    let component = make_test_component(&format!("direct-kv-index-{threads}")).await;
    let endpoint = component.endpoint("backend");
    let client = endpoint.client().await.unwrap();
    let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
    let parent_token = component.drt().child_token();
    // The counters every frontend index in this process reports to.
    let stored = KvIndexerMetrics::from_component(&component)
        .kv_cache_events_applied
        .with_label_values(&[METRIC_EVENT_STORED, dynamo_kv_indexer::METRIC_STATUS_OK]);
    let router = KvRouter::new_with_worker_role_and_scheduler_load(
        endpoint,
        client,
        workers,
        None,
        2,
        fixed_policy(None, WorkerWithDpRank::from_worker_id(7)),
        Some(KvRouterConfig {
            enable_session_prefix_index: true,
            router_event_threads: threads,
            skip_initial_worker_wait: true,
            ..Default::default()
        }),
        None,
        Some(WorkerType::Decode),
        "decode",
        None,
        0,
        None,
        None,
        SchedulerLoadSender::disabled(parent_token.child_token()),
        parent_token,
        true,
    )
    .await
    .unwrap();
    assert!(router.ingress.is_none());

    // A store for a session, as a listener applies it to the index.
    let session_index = router.session_prefix_index.as_ref().unwrap();
    let worker = WorkerWithDpRank::new(7, 0);
    let hashes = compute_block_hash_for_seq(&[11, 12, 13, 14], 2, BlockHashOptions::default());
    let stored_before = stored.get();
    router
        .indexer
        .try_apply_event(
            indexer::test_util::store_event(
                7,
                0,
                1,
                &[],
                &hashes.iter().map(|hash| hash.0).collect::<Vec<_>>(),
                StorageTier::Device,
            )
            .with_session_id("seed"),
        )
        .await
        .unwrap();

    // The index records the session, which the selection core's own
    // index does not.
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while session_index
            .get_session_block_lineage("seed", worker, None)
            .unwrap()
            .is_empty()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the direct index must record the session's blocks");
    // And it counts the store on the component's counters. Other tests in
    // this process share them, so only a lower bound can be checked.
    assert!(stored.get() > stored_before);
}

#[rstest::rstest]
#[case::single(1)]
#[case::concurrent(2)]
#[tokio::test]
async fn session_prefix_tracking_survives_shared_core_selection(#[case] threads: u32) {
    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_hashing::ExternalSequenceBlockHash;

    let component = make_test_component("session-prefix-core").await;
    let endpoint = component.endpoint("backend");
    let client = endpoint.client().await.unwrap();
    let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
    let membership = dynamo_state_sync::membership::KvSourceMembershipCoordinator::start(
        endpoint.id(),
        workers.clone(),
        component.drt().discovery(),
    )
    .subscribe();
    let router = KvRouter::new_with_worker_role(
        endpoint,
        client,
        workers,
        Some(membership),
        2,
        fixed_policy(None, WorkerWithDpRank::from_worker_id(7)),
        Some(KvRouterConfig {
            enable_session_prefix_index: true,
            router_event_threads: threads,
            router_temperature: 0.0,
            overlap_score_credit: 0.0,
            skip_initial_worker_wait: true,
            ..Default::default()
        }),
        None,
        Some(WorkerType::Decode),
        "decode",
        None,
        0,
        None,
        None,
    )
    .await
    .unwrap();
    assert!(
        router
            .ingress
            .as_ref()
            .is_some_and(|ingress| ingress.has_subscription())
    );
    let session_index = router.session_prefix_index.as_ref().unwrap();
    let worker = WorkerWithDpRank::new(7, 0);
    let tokens = [11, 12, 13, 14];
    let hashes = compute_block_hash_for_seq(&tokens, 2, BlockHashOptions::default());
    let expected = RoutingDecisionHashes::from_local_hashes(hashes.clone())
        .sequence_hashes
        .into_iter()
        .map(ExternalSequenceBlockHash)
        .collect::<Vec<_>>();
    router
        .indexer
        .try_apply_event(
            indexer::test_util::store_event(
                7,
                0,
                1,
                &[],
                &hashes.iter().map(|hash| hash.0).collect::<Vec<_>>(),
                StorageTier::Device,
            )
            .with_session_id("seed"),
        )
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while session_index
            .get_session_block_lineage("seed", worker, None)
            .unwrap()
            .is_empty()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    for (session, admission, update_states, return_hashes) in [
        (
            "advisory",
            FindBestMatchAdmission::WithoutAdmission,
            false,
            false,
        ),
        ("query", FindBestMatchAdmission::WithAdmission, false, false),
        ("booked", FindBestMatchAdmission::WithAdmission, true, true),
    ] {
        let selected = router
            .find_best_match_details_with_policy_class_inner(
                Some(session),
                &tokens,
                None,
                None,
                update_states,
                return_hashes,
                None,
                None,
                0.0,
                0,
                None,
                Some(dynamo_router_protocol::session::SessionContext::new(
                    session.into(),
                    None,
                    None,
                    None,
                )),
                None,
                None,
                None,
                None,
                RoutingConstraints::default(),
                admission,
                Default::default(),
                false,
            )
            .await
            .unwrap();
        let FindBestMatchOutcome::Routed { routing_hashes, .. } = selected.outcome else {
            panic!("session request should route");
        };
        assert_eq!(routing_hashes.is_some(), return_hashes);
    }
    // The last match observes all earlier queued session updates.
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while session_index
            .get_session_block_lineage("booked", worker, None)
            .unwrap()
            .is_empty()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    for session in ["seed", "query", "booked"] {
        assert_eq!(
            session_index
                .get_session_block_lineage(session, worker, None)
                .unwrap(),
            vec![expected.clone()],
        );
    }
    assert!(
        session_index
            .get_session_block_lineage("advisory", worker, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(session_index.session_count(), 3);
}

/// Advisory best-match query with default routing arguments.
async fn find_best_match(
    router: &KvRouter,
    tokens: &[u32],
    return_routing_hashes: bool,
) -> anyhow::Result<FindBestMatchOutcome> {
    router
        .find_best_match_details_with_policy_class(
            None,
            tokens,
            None,
            None,
            false,
            return_routing_hashes,
            None,
            None,
            0.0,
            0,
            None,
            None,
            None,
            None,
            None,
            RoutingConstraints::default(),
        )
        .await
}

/// Worker 1 has served prefix A and worker 2 prefix B, so every corpus
/// prompt has one unambiguous best worker.
async fn seed_golden_prefixes(router: &KvRouter) {
    for (worker_id, tokens) in [(1u64, golden_prefix(1)), (2, golden_prefix(2))] {
        router
            .record_routing_decision(
                TokensWithHashes::new(tokens.clone(), 2),
                WorkerWithDpRank::from_worker_id(worker_id),
            )
            .await
            .unwrap();
        // The approximate index applies recordings asynchronously; wait
        // until a query sees the whole prefix.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let FindBestMatchOutcome::Routed {
                    worker,
                    overlap_blocks,
                    ..
                } = find_best_match(router, &tokens, false).await.unwrap()
                else {
                    panic!("seeding query must route");
                };
                if worker.worker_id == worker_id && overlap_blocks == 8 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("seeded prefix became visible");
    }
}

fn golden_prefix(seed: u32) -> Vec<u32> {
    (0..16).map(|i| seed * 100 + i).collect()
}

/// Prompts sharing 4, 2, 8 (then continuing past it), 8, and 8 blocks
/// with a seeded prefix. Partial matches come first so they are scored
/// against the seeded index alone, before bookings add decode load.
fn golden_corpus() -> Vec<Vec<u32>> {
    let a = golden_prefix(1);
    let b = golden_prefix(2);
    vec![
        a[..8].to_vec(),
        b[..4].iter().copied().chain(900..912).collect(),
        a.iter().copied().chain(1_000..1_008).collect(),
        a,
        b,
    ]
}

#[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct GoldenDecision {
    worker_id: WorkerId,
    dp_rank: u32,
    overlap_blocks: u32,
    cached_tokens: usize,
    potential_decode_blocks: u64,
}

impl GoldenDecision {
    fn from_outcome(outcome: &FindBestMatchOutcome) -> Self {
        match outcome {
            FindBestMatchOutcome::Routed {
                worker,
                overlap_blocks,
                cached_tokens,
                potential_decode_blocks,
                ..
            } => Self {
                worker_id: worker.worker_id,
                dp_rank: worker.dp_rank,
                overlap_blocks: *overlap_blocks,
                cached_tokens: *cached_tokens,
                potential_decode_blocks: *potential_decode_blocks,
            },
            FindBestMatchOutcome::QueueRejected { rejection } => {
                panic!("golden corpus must not be queue rejected: {rejection:?}")
            }
        }
    }
}

const GOLDEN_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/selection_golden/aggregated_tracked.json"
);

/// The selection procedure, run over the corpus with tracked bookings, must
/// match the frozen trace. Regenerate it with `SELECTION_GOLDEN_UPDATE=1`
/// only for an intended behavior change.
#[tokio::test]
async fn selection_matches_frozen_frontend_trace() {
    let router = tracked_router("golden").await;
    seed_golden_prefixes(&router).await;
    let mut trace = Vec::new();
    for (index, tokens) in golden_corpus().iter().enumerate() {
        let context_id = format!("golden-{index}");
        let admitted = router
            .find_best_match_details_with_policy_class_inner(
                Some(&context_id),
                tokens,
                None,
                None,
                true,
                true,
                None,
                None,
                0.0,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
                RoutingConstraints::default(),
                FindBestMatchAdmission::WithAdmission,
                Default::default(),
                false,
            )
            .await
            .unwrap();
        let FindBestMatchOutcome::Routed { routing_hashes, .. } = &admitted.outcome else {
            panic!("golden corpus must route");
        };
        assert!(routing_hashes.is_some(), "routing hashes were requested");
        trace.push(GoldenDecision::from_outcome(&admitted.outcome));
        // Keep the booking: later rows are scored against its load.
        let booking = admitted
            .booking
            .map(|booking| booking.commit().0)
            .expect("tracked selection carries its booking handle");
        assert_eq!(booking.request_id, context_id);
    }

    if std::env::var_os("SELECTION_GOLDEN_UPDATE").is_some() {
        std::fs::write(
            GOLDEN_PATH,
            serde_json::to_string_pretty(&trace).unwrap() + "\n",
        )
        .unwrap();
    }
    let golden: Vec<GoldenDecision> =
        serde_json::from_str(&std::fs::read_to_string(GOLDEN_PATH).unwrap()).unwrap();
    assert_eq!(
        trace, golden,
        "selection drifted from the frozen frontend trace"
    );
}

/// A lease released before `set_scheduler` is a wiring bug: it logs and
/// leaves the booking alone. After `set_scheduler`, the release reaches
/// the scheduler's booking cleanup.
#[tokio::test]
async fn request_lease_manager_releases_bookings_only_once_scheduler_is_set() {
    use dynamo_slot_tracker::host::SchedulerBookingDescriptor;

    let router = tracked_router("lease-manager").await;
    let worker = WorkerWithDpRank::from_worker_id(1);
    let scheduler = router.selection.scheduler();
    let book = |request_id: &'static str| async move {
        let attempt_id = scheduler
            .add_request_admitted(SequenceRequest {
                request_id: request_id.to_string(),
                token_sequence: None,
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            })
            .await
            .expect("booking");
        SchedulerBookingDescriptor {
            request_id: request_id.to_string(),
            worker,
            attempt_id,
        }
    };
    let cancel = CancellationToken::new();
    let manager = request_lease::RequestLeaseManager::new(cancel.child_token());

    let before = manager.register_local(book("before").await, None);
    drop(before);
    assert!(
        router.selection.scheduler().has_request("before"),
        "no scheduler to release through yet"
    );

    manager.set_scheduler(router.selection.scheduler().booking_cleanup());
    let after = manager.register_local(book("after").await, None);
    after.finish().await;
    assert!(!router.selection.scheduler().has_request("after"));
    assert!(router.selection.scheduler().has_request("before"));
    cancel.cancel();
}

/// A public enrollment cancelled while its routing update is in flight
/// frees the booking through the detached enrollment's drop.
#[tokio::test]
async fn enroll_public_request_attempt_cancelled_during_routing_update_frees_booking() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_kv_indexer::host::{RemotePrimary, TieredMatchDetails};

    /// Records park until `release` is notified.
    struct PausedRecord {
        entered: AtomicBool,
        release: tokio::sync::Notify,
    }
    #[async_trait]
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

    let mut router = tracked_router("enroll").await;
    let record = Arc::new(PausedRecord {
        entered: AtomicBool::new(false),
        release: tokio::sync::Notify::new(),
    });
    router.indexer = Indexer::Remote {
        recurrent_layouts: Arc::new(dynamo_kv_indexer::KvCacheGroupResidency::new()),
        primary: record.clone(),
        approx: None,
        primary_records_routing_decisions: true,
    };
    let router = router;
    let prompt = golden_prefix(1);
    let outcome = router
        .find_best_match_details_with_policy_class_inner(
            Some("cancelled"),
            &prompt,
            None,
            None,
            true,
            false,
            None,
            None,
            0.0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            RoutingConstraints::default(),
            FindBestMatchAdmission::WithAdmission,
            Default::default(),
            false,
        )
        .await
        .unwrap();
    let admitted = outcome;
    let booking = admitted
        .booking
        .expect("tracked selection carries its booking handle");

    // Park the routing update after `register_detached` has run.
    let mut enroll = Box::pin(
        router.enroll_public_request_attempt(booking, Some(TokensWithHashes::new(prompt, 2))),
    );
    assert!(futures::poll!(&mut enroll).is_pending());
    assert!(
        record.entered.load(Ordering::Acquire),
        "routing update is in flight"
    );
    assert!(router.selection.scheduler().has_request("cancelled"));
    drop(enroll);
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while router.selection.scheduler().has_request("cancelled") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled enrollment released its booking");
}

/// Two default-config workers, deterministic scoring, untracked bookings.
async fn make_test_router(
    policy: SelectionPolicySource,
    shared_cache: Option<Arc<dyn SharedKvCache>>,
) -> KvRouter {
    let config = KvRouterConfig {
        overlap_score_credit: 0.0,
        router_temperature: 0.0,
        use_kv_events: false,
        router_track_active_blocks: false,
        shared_cache_multiplier: Some(0.5),
        skip_initial_worker_wait: true,
        ..Default::default()
    };
    let workers = HashMap::from([
        (0, ModelRuntimeConfig::default()),
        (1, ModelRuntimeConfig::default()),
    ]);
    make_router(
        "shared-cache-router",
        workers,
        2,
        policy,
        shared_cache,
        None,
        "decode",
        config,
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn queued_lora_requests_refresh_registration_without_widening_constraints() {
    use dynamo_lora::state_tracker::LoraWorkerProjection;
    use dynamo_lora::{LoraFilter, LoraReplicaConfig, LoraRoutingTable, LoraStateTracker};
    use dynamo_model_card::model_card::LoraInfo;

    let tracker = LoraStateTracker::new();
    let publish = |loaded: &[u64]| {
        tracker.replace_endpoint_projection(
            [1, 2]
                .into_iter()
                .map(|id| {
                    (
                        WorkerWithDpRank::new(id, 0),
                        LoraWorkerProjection {
                            capacity: 4,
                            loras: loaded
                                .contains(&id)
                                .then(|| LoraInfo {
                                    name: "adapter".into(),
                                    max_gpu_lora_count: Some(4),
                                })
                                .into_iter()
                                .collect(),
                            is_registration_required: true,
                        },
                    )
                })
                .collect(),
        );
    };
    let routing = LoraRoutingTable::new();
    routing.update_allocation(
        "adapter".into(),
        LoraReplicaConfig {
            lora_name: "adapter".into(),
            replica_factor: 1,
            replica_set: vec![WorkerWithDpRank::new(1, 0)],
            updated_at: Instant::now(),
            is_active: false,
        },
    );
    let component = make_test_component("queued-lora-router").await;
    let endpoint = component.endpoint("backend");
    let client = endpoint.client().await.unwrap();
    let (_tx, workers) = watch::channel(
        [1, 2]
            .into_iter()
            .map(|id| (id, ModelRuntimeConfig::default()))
            .collect(),
    );
    let router = KvRouter::new(
        endpoint,
        client,
        workers,
        None,
        2,
        SelectionPolicySource::Registry,
        Some(KvRouterConfig {
            overlap_score_credit: 0.0,
            router_temperature: 0.0,
            use_kv_events: false,
            router_track_active_blocks: false,
            skip_initial_worker_wait: true,
            router_queue_threshold: Some(0.0),
            ..Default::default()
        }),
        None,
        "decode",
        None,
        0,
        None,
        Some(Arc::new(LoraFilter::new(routing, tracker.clone()))),
    )
    .await
    .unwrap();
    let route = |id, lora_name, pinned_worker, allowed_worker_ids| {
        router.find_best_match_details_with_policy_class(
            Some(id),
            &[1, 2],
            None,
            None,
            true,
            false,
            lora_name,
            None,
            0.0,
            0,
            None,
            None,
            None,
            pinned_worker,
            allowed_worker_ids,
            RoutingConstraints::default(),
        )
    };

    for (pin, allowed, retained, expected) in [
        (None, Some(HashSet::from([1, 2])), vec![2], Some(2)),
        (Some(WorkerWithDpRank::new(1, 0)), None, vec![2], None),
        (None, Some(HashSet::from([1])), vec![2], None),
        (None, None, vec![], None),
    ] {
        publish(&[1, 2]);
        for (id, worker) in [("busy-a", 1), ("busy-b", 2)] {
            route(id, None, Some(WorkerWithDpRank::new(worker, 0)), None)
                .await
                .unwrap();
        }
        let queued = route("queued", Some("adapter".into()), pin, allowed);
        tokio::pin!(queued);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            tokio::select! {
                _ = &mut queued => panic!("request bypassed queue"),
                _ = async {
                    while router.pending_count() != 1 {
                        tokio::task::yield_now().await;
                    }
                } => {}
            }
        })
        .await
        .unwrap();

        publish(&retained);
        router.mark_prefill_completed("busy-a").await.unwrap();
        if expected.is_some() {
            assert_eq!(router.pending_count(), 1, "remaining replica is still busy");
        }
        router.mark_prefill_completed("busy-b").await.unwrap();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), queued)
            .await
            .unwrap();
        match expected {
            Some(id) => {
                assert!(
                    matches!(result.unwrap(), FindBestMatchOutcome::Routed { worker, .. } if worker.worker_id == id)
                );
                router.free("queued").await.unwrap();
            }
            None => assert_eq!(
                result
                    .err()
                    .expect("no eligible worker")
                    .downcast_ref::<DynamoError>()
                    .map(|error| (error.error_type(), error.message())),
                Some((
                    ErrorType::Unavailable,
                    "no endpoints available to route work"
                ))
            ),
        }
        assert_eq!(router.pending_count(), 0);
        for id in ["busy-a", "busy-b"] {
            router.free(id).await.unwrap();
        }
    }
}

/// Picks worker 0 and records which construction it belongs to. Its
/// required inputs differ by tag so the router's probed inputs identify
/// the instance they were read from.
struct TaggedPicker {
    tag: usize,
    picked_tag: Arc<parking_lot::Mutex<Option<usize>>>,
}

impl WorkerPicker for TaggedPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        if self.tag == 1 {
            WorkerInputs::LOAD
        } else {
            WorkerInputs::CACHE | WorkerInputs::LOAD
        }
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        *self.picked_tag.lock() = Some(self.tag);
        input
            .candidates()
            .iter()
            .position(|candidate| candidate.worker() == WorkerWithDpRank::from_worker_id(0))
            .ok_or_else(|| WorkerSelectionPolicyError::failed("worker 0 not eligible"))
    }
}

/// The prepared wrapper hands its parked instance to the embedded
/// partition key for a named model too, and a `Prepared` source is not
/// probed again.
#[test]
fn prepared_policy_matches_the_named_model_partition_and_is_not_reprepared() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let constructions = Arc::new(AtomicUsize::new(0));
    let counting: WorkerSelectionPolicyFactory = {
        let constructions = Arc::clone(&constructions);
        Arc::new(move |context| {
            constructions.fetch_add(1, Ordering::SeqCst);
            dynamo_router_policies::default_policy(context.selection_config().clone(), "decode")
        })
    };
    let config = KvRouterConfig::default();
    let prepared = PreparedSelectionPolicy::prepare(
        counting,
        &config,
        WorkerType::Decode,
        Some("named-model"),
    )
    .expect("prepare");
    assert_eq!(constructions.load(Ordering::SeqCst), 1);
    let inputs = prepared.inputs();

    // The first call for the embedded key takes the parked instance.
    let key = embedded::embedded_partition_key(Some("named-model"));
    let _served = (prepared.factory)(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        WorkerType::Decode,
        key.as_ref(),
    ));
    assert_eq!(
        constructions.load(Ordering::SeqCst),
        1,
        "parked instance served"
    );
    // Another partition constructs its own.
    let other = dynamo_router_protocol::identity::RoutingPartitionId::new(
        "other-model",
        DEFAULT_ROUTING_GROUP,
    );
    let _other = (prepared.factory)(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&config),
        WorkerType::Decode,
        other.as_ref(),
    ));
    assert_eq!(constructions.load(Ordering::SeqCst), 2);

    // Preparing an already prepared source is a passthrough.
    let again = SelectionPolicySource::Prepared(prepared)
        .prepare(&config, WorkerType::Decode, "decode", Some("named-model"))
        .expect("prepare");
    assert_eq!(again.inputs(), inputs, "inputs carried through unchanged");
    assert_eq!(constructions.load(Ordering::SeqCst), 2, "no second probe");
}

/// The factory runs once for the router's partition, and the instance
/// whose inputs the router read is the instance that serves selections.
#[tokio::test]
async fn policy_factory_runs_once_and_the_probed_instance_serves() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let constructions = Arc::new(AtomicUsize::new(0));
    let picked_tag = Arc::new(parking_lot::Mutex::new(None));
    let counting = {
        let constructions = Arc::clone(&constructions);
        let picked_tag = Arc::clone(&picked_tag);
        SelectionPolicySource::Factory(Arc::new(move |_context| {
            let tag = constructions.fetch_add(1, Ordering::SeqCst) + 1;
            WorkerSelectionPolicy::new(
                "decode",
                Vec::new(),
                Box::new(TaggedPicker {
                    tag,
                    picked_tag: Arc::clone(&picked_tag),
                }),
            )
        }))
    };

    let router = make_test_router(counting, None).await;
    assert_eq!(
        constructions.load(Ordering::SeqCst),
        1,
        "factory must run once for the router's partition"
    );
    assert_eq!(router.required_worker_inputs(), WorkerInputs::LOAD);

    let FindBestMatchOutcome::Routed { worker, .. } =
        find_best_match(&router, &[11, 12], false).await.unwrap()
    else {
        panic!("expected routed outcome");
    };
    assert_eq!(worker, WorkerWithDpRank::from_worker_id(0));
    assert_eq!(
        *picked_tag.lock(),
        Some(1),
        "the probed instance must serve the partition"
    );
    assert_eq!(constructions.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_find_best_match_passes_shared_cache_hits_to_scheduler() {
    let router = make_test_router(
        fixed_policy(Some(2), WorkerWithDpRank::from_worker_id(1)),
        Some(Arc::new(FakeSharedCache {
            #[allow(clippy::single_range_in_vec_init)]
            hits: Some(dynamo_worker_selection::host::SharedCacheHits::from_ranges(
                vec![0..2],
            )),
            should_error: false,
        })),
    )
    .await;

    let FindBestMatchOutcome::Routed {
        worker,
        overlap_blocks,
        ..
    } = find_best_match(&router, &[11, 12, 21, 22], false)
        .await
        .unwrap()
    else {
        panic!("expected routed outcome");
    };

    assert_eq!(worker, WorkerWithDpRank::from_worker_id(1));
    assert_eq!(overlap_blocks, 0);
}

#[tokio::test]
async fn test_find_best_match_ignores_shared_cache_errors() {
    let router = make_test_router(
        fixed_policy(None, WorkerWithDpRank::from_worker_id(0)),
        Some(Arc::new(FakeSharedCache {
            hits: None,
            should_error: true,
        })),
    )
    .await;

    let FindBestMatchOutcome::Routed {
        worker,
        overlap_blocks,
        ..
    } = find_best_match(&router, &[11, 12, 21, 22], false)
        .await
        .unwrap()
    else {
        panic!("expected routed outcome");
    };

    assert_eq!(worker, WorkerWithDpRank::from_worker_id(0));
    assert_eq!(overlap_blocks, 0);
}

#[tokio::test]
async fn test_find_best_match_maps_overload_to_resource_exhausted() {
    let router = make_test_router(SelectionPolicySource::Registry, None).await;
    router.client.set_overloaded_instances(&[0, 1]);

    let Err(error) = find_best_match(&router, &[11, 12], false).await else {
        panic!("overloaded pool must not route");
    };
    assert!(dynamo_runtime::error::match_error_chain(
        error.as_ref(),
        &[ErrorType::ResourceExhausted],
        &[]
    ));
    assert!(
        error
            .to_string()
            .contains("all eligible workers are overloaded")
    );

    router.client.set_overloaded_instances(&[]);
    assert!(find_best_match(&router, &[11, 12], false).await.is_ok());
}

#[tokio::test]
async fn test_find_best_match_maps_filtered_workers_to_unavailable() {
    let policy = SelectionPolicySource::Factory(Arc::new(|_context| {
        WorkerSelectionPolicy::new_with_filters(
            "decode",
            vec![Box::new(RejectAll)],
            Vec::new(),
            Box::new(LoadOnlyPicker),
        )
    }));
    let router = make_test_router(policy, None).await;

    let Err(err) = find_best_match(&router, &[11, 12], false).await else {
        panic!("filtered workers must not route");
    };

    assert!(dynamo_runtime::error::match_error_chain(
        err.as_ref(),
        &[dynamo_runtime::error::ErrorType::Unavailable],
        &[]
    ));
}

#[tokio::test]
async fn test_find_best_match_details_returns_routing_hashes_when_requested() {
    let router = make_test_router(
        fixed_policy(None, WorkerWithDpRank::from_worker_id(0)),
        None,
    )
    .await;
    let tokens = [11, 12, 21, 22];

    let outcome = find_best_match(&router, &tokens, true).await.unwrap();

    let FindBestMatchOutcome::Routed {
        routing_hashes: Some(hashes),
        ..
    } = outcome
    else {
        panic!("expected routed outcome with routing hashes");
    };
    let expected_local = compute_block_hash_for_seq(
        &tokens,
        2,
        BlockHashOptions {
            block_mm_infos: None,
            lora_name: None,
            cache_namespace: None,
            lookahead_tokens: Some(0),
        },
    );
    let expected_sequence = compute_seq_hash_for_block(&expected_local);

    assert_eq!(hashes.local_hashes, expected_local);
    assert_eq!(hashes.sequence_hashes, expected_sequence);
}

#[tokio::test]
async fn test_get_overlap_scores_returns_tiered_rows_and_shared_hits() {
    let router = make_test_router(
        fixed_policy(None, WorkerWithDpRank::from_worker_id(0)),
        Some(Arc::new(FakeSharedCache {
            #[allow(clippy::single_range_in_vec_init)]
            hits: Some(dynamo_worker_selection::host::SharedCacheHits::from_ranges(
                vec![0..2],
            )),
            should_error: false,
        })),
    )
    .await;

    let scores = router
        .get_overlap_scores(&[11, 12, 21, 22], None, None, None, true)
        .await
        .unwrap();

    assert_eq!(scores.block_size, 2);
    assert_eq!(scores.num_blocks, 2);
    assert!(scores.shared_cache.enabled);
    assert_eq!(scores.shared_cache.total_hit_blocks, 2);
    assert_eq!(scores.shared_cache.ranges, vec![(0, 2)]);
    assert_eq!(scores.shared_cache.error, None);
    assert_eq!(scores.workers.len(), 2);

    for worker in scores.workers {
        assert_eq!(worker.device_blocks, 0);
        assert_eq!(worker.host_pinned_blocks, 0);
        assert_eq!(worker.disk_blocks, 0);
        assert_eq!(worker.host_pinned_extension_blocks, 0);
        assert_eq!(worker.disk_extension_blocks, 0);
        assert_eq!(worker.shared_beyond_device_blocks, Some(2));
    }

    // Shared-cache keys carry no adapter, so a LoRA request reports no shared hits.
    let scores = router
        .get_overlap_scores(&[11, 12, 21, 22], None, Some("adapter-a"), None, true)
        .await
        .unwrap();
    assert!(scores.shared_cache.enabled);
    assert_eq!(scores.shared_cache.total_hit_blocks, 0);
    assert!(
        scores
            .workers
            .iter()
            .all(|worker| worker.shared_beyond_device_blocks.is_none())
    );
}

#[tokio::test]
async fn client_availability_distinguishes_startup_from_last_worker_removal() {
    use dynamo_scheduler::host::{RoutingEligibility, WorkerEligibilityError, WorkerIdSet};

    const DECODE_WORKER: u64 = 1;
    const PREFILL_WORKER: u64 = 2;
    const PREFILL_PEER: u64 = 3;

    let component = make_test_component("availability-lifecycle").await;
    let decode = component.endpoint("decode").client().await.unwrap();
    let prefill = component.endpoint("prefill").client().await.unwrap();

    assert!(
        prefill.available_instance_ids().is_none(),
        "startup without a discovered worker is uninitialized"
    );

    decode.override_discovered_instances(vec![DECODE_WORKER]);
    prefill.override_discovered_instances(vec![PREFILL_WORKER, PREFILL_PEER]);

    // Keep scheduler candidates stale so every transition below is decided
    // by the Client's hard-availability snapshot alone.
    let workers = HashMap::from([
        (DECODE_WORKER, ModelRuntimeConfig::default()),
        (PREFILL_WORKER, ModelRuntimeConfig::default()),
        (PREFILL_PEER, ModelRuntimeConfig::default()),
    ]);
    let constraints = RoutingConstraints::default();
    let validate = |available: &HashSet<u64>, worker: u64| {
        let available: WorkerIdSet = available.iter().copied().collect();
        let pinned = WorkerWithDpRank::from_worker_id(worker);
        RoutingEligibility::new(None, None, Some(pinned), &constraints)
            .with_available_workers(Some(&available))
            .validate_worker_rank(&workers, pinned)
            .map(|_| ())
    };

    let available = prefill.available_instance_ids().unwrap();
    assert!(validate(available.as_ref(), PREFILL_WORKER).is_ok());

    prefill.override_discovered_instances(vec![PREFILL_PEER]);
    let available = prefill.available_instance_ids().unwrap();
    assert_eq!(
        validate(available.as_ref(), PREFILL_WORKER).unwrap_err(),
        WorkerEligibilityError::WorkerNotRoutable {
            worker_id: PREFILL_WORKER
        }
    );
    assert!(
        decode
            .available_instance_ids()
            .unwrap()
            .contains(&DECODE_WORKER),
        "prefill removal must not alter decode availability"
    );

    prefill.override_discovered_instances(Vec::new());
    let available = prefill
        .available_instance_ids()
        .expect("last-worker removal is authoritative after discovery initialized");
    assert!(available.is_empty());
    assert_eq!(
        validate(available.as_ref(), PREFILL_PEER).unwrap_err(),
        WorkerEligibilityError::WorkerNotRoutable {
            worker_id: PREFILL_PEER
        }
    );

    prefill.override_discovered_instances(vec![PREFILL_WORKER, PREFILL_PEER]);
    let available = prefill.available_instance_ids().unwrap();
    assert!(validate(available.as_ref(), PREFILL_WORKER).is_ok());
}
