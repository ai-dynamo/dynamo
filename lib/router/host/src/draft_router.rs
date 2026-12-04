// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional draft selection for the verifier of a speculative decoding request.
//!
//! A draft worker takes no requests. The verifier that a request goes to opens
//! the draft session itself, so the frontend only has to decide which draft
//! the verifier uses and to tell it. [`DraftRouter`] selects a live draft
//! worker of the model's namespace for each request and names it in the
//! request's KV hint, as a [`SPECDEC_DRAFT_ACTION_TYPE`] action. When the
//! draft declares a topology domain, the router also constrains the request to
//! the verifiers of that domain value, because only those can reach the draft.
//!
//! The hint and the constraint are for the verifier. A leg of the request that
//! goes to a worker of another role drops them with [`release_from_draft`].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use arc_swap::ArcSwapOption;
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use dynamo_frontend_protocols::worker::llm_backend::{LLMEngineOutput, PreprocessedRequest};
use dynamo_kv_hints::{
    KvHint, KvHintAction, SPECDEC_DRAFT_ACTION_TYPE, SPECDEC_DRAFT_ACTION_VERSION,
};
use dynamo_model_card::local_model::runtime_config::{DraftEndpoint, topology_taint};
use dynamo_runtime::{
    engine::EngineContextGuard,
    pipeline::{Context, ManyOut, Operator, ServerStreamingEngine, SingleIn, async_trait},
    protocols::annotated::Annotated,
};
use dynamo_scheduler::host::RoutingConstraints;
use dynamo_state_sync::runtime_configs::{RuntimeConfigWatch, runtime_config_watch};

use crate::worker_set_target::{WorkerSetTarget, WorkerSetTargetId};

/// The live draft workers of the worker set that discovery selected.
struct DraftBinding {
    target_id: WorkerSetTargetId,
    /// The runtime configs of the live workers of the draft endpoint.
    configs: RuntimeConfigWatch,
    /// The workers that discovery admitted to the set. `None` admits each
    /// live worker of the endpoint.
    admitted_ids: Option<watch::Receiver<Vec<u64>>>,
}

/// The draft worker selected for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SelectedDraft {
    worker_id: u64,
    endpoint: DraftEndpoint,
    /// The topology domain and value that the draft declared, if any.
    island: Option<(String, String)>,
}

/// Forward-only operator that names a draft worker to the verifier of a request.
///
/// The router is present on the token pipeline of each decode and aggregated
/// worker set, and it is a passthrough until discovery supplies a draft
/// endpoint for the same model and namespace. It selects round-robin among the
/// live draft workers. It books nothing on them: a draft that is at its
/// session limit refuses the session at the verifier.
///
/// A request for which no draft is live passes through without a hint, and
/// the verifier then uses the draft of its own configuration.
pub struct DraftRouter {
    binding: ArcSwapOption<DraftBinding>,
    target: Mutex<Option<WorkerSetTargetId>>,
    target_tx: Option<watch::Sender<Option<WorkerSetTarget>>>,
    cancel_token: CancellationToken,
    next: AtomicUsize,
    model_name: String,
    namespace: String,
}

impl Drop for DraftRouter {
    fn drop(&mut self) {
        self.cancel_token.cancel();
    }
}

impl DraftRouter {
    /// Create a permanently-disabled passthrough router.
    pub fn disabled() -> Arc<Self> {
        Arc::new(Self {
            binding: ArcSwapOption::empty(),
            target: Mutex::new(None),
            target_tx: None,
            cancel_token: CancellationToken::new(),
            next: AtomicUsize::new(0),
            model_name: String::new(),
            namespace: String::new(),
        })
    }

    /// Create a discovery-driven router.
    pub fn new(model_name: String, namespace: String) -> Arc<Self> {
        Self::new_inner(model_name, namespace, None)
    }

    pub fn new_with_task_guard(
        model_name: String,
        namespace: String,
        task_guard: EngineContextGuard,
    ) -> Arc<Self> {
        Self::new_inner(model_name, namespace, Some(task_guard))
    }

    fn new_inner(
        model_name: String,
        namespace: String,
        task_guard: Option<EngineContextGuard>,
    ) -> Arc<Self> {
        let cancel_token = CancellationToken::new();
        let (target_tx, target_rx) = watch::channel(None);
        let router = Arc::new(Self {
            binding: ArcSwapOption::empty(),
            target: Mutex::new(None),
            target_tx: Some(target_tx),
            cancel_token: cancel_token.clone(),
            next: AtomicUsize::new(0),
            model_name,
            namespace,
        });

        let router_weak = Arc::downgrade(&router);
        tokio::spawn(async move {
            let _task_guard = task_guard;
            Self::drive_target(router_weak, target_rx, cancel_token).await;
        });

        router
    }

    async fn build(
        target: WorkerSetTarget,
        cancel_token: CancellationToken,
    ) -> Result<DraftBinding> {
        let target_id = target.id();
        let configs = runtime_config_watch(target.endpoint(), cancel_token).await?;
        let admitted_ids = match target {
            WorkerSetTarget::Committed(target) => Some(target.admitted_ids),
            WorkerSetTarget::Legacy(_) => None,
        };
        Ok(DraftBinding {
            target_id,
            configs,
            admitted_ids,
        })
    }

    /// Follow the desired draft endpoint: watch the runtime configs of its
    /// workers, and publish them as the binding that requests select from.
    async fn drive_target(
        router: std::sync::Weak<Self>,
        mut target_rx: watch::Receiver<Option<WorkerSetTarget>>,
        cancel_token: CancellationToken,
    ) {
        loop {
            let target = target_rx.borrow_and_update().clone();
            let bound = router.upgrade().is_some_and(|router| {
                router
                    .binding
                    .load()
                    .as_ref()
                    .map(|binding| &binding.target_id)
                    == target.as_ref().map(WorkerSetTarget::id).as_ref()
            });
            let Some(target) = target.filter(|_| !bound) else {
                tokio::select! {
                    biased;
                    _ = cancel_token.cancelled() => return,
                    changed = target_rx.changed() => {
                        if changed.is_err() {
                            return;
                        }
                    }
                }
                continue;
            };
            let target_id = target.id();
            let endpoint_id = target.endpoint().id();
            let build = Self::build(target, cancel_token.child_token());
            tokio::pin!(build);
            let result = tokio::select! {
                biased;
                _ = cancel_token.cancelled() => return,
                changed = target_rx.changed() => {
                    if changed.is_err() {
                        return;
                    }
                    continue;
                }
                result = &mut build => result,
            };

            let Some(router) = router.upgrade() else {
                return;
            };
            match result {
                Ok(binding) => {
                    // Target changes publish under this lock; a binding for a
                    // target that is no longer the desired one is dropped.
                    let current_target = router.target.lock();
                    if current_target.as_ref() != Some(&target_id) {
                        continue;
                    }
                    router.binding.store(Some(Arc::new(binding)));
                    drop(current_target);
                    tracing::info!(
                        model = %router.model_name,
                        namespace = %router.namespace,
                        %endpoint_id,
                        "Draft router target activated"
                    );
                }
                Err(error) => {
                    tracing::error!(
                        %error,
                        model = %router.model_name,
                        namespace = %router.namespace,
                        %endpoint_id,
                        "Failed to activate draft router target"
                    );
                    drop(router);
                    tokio::select! {
                        biased;
                        _ = cancel_token.cancelled() => return,
                        changed = target_rx.changed() => {
                            if changed.is_err() {
                                return;
                            }
                        }
                        _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
                    }
                }
            }
        }
    }

    /// Update the desired draft endpoint. Clearing is synchronous, so requests
    /// stop naming the workers of a removed endpoint before the new catalog is
    /// published.
    pub fn set_target(&self, target: Option<WorkerSetTarget>) {
        let target_id = target.as_ref().map(WorkerSetTarget::id);
        let mut current = self.target.lock();
        if *current == target_id {
            return;
        }
        *current = target_id.clone();
        let reuses_binding = target_id.is_some()
            && self
                .binding
                .load()
                .as_ref()
                .is_some_and(|binding| Some(&binding.target_id) == target_id.as_ref());
        if !reuses_binding {
            self.binding.store(None);
        }
        if let Some(target_tx) = &self.target_tx {
            target_tx.send_replace(target);
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn target_endpoint_id(&self) -> Option<dynamo_runtime::protocols::EndpointId> {
        self.target_tx
            .as_ref()
            .and_then(|tx| tx.borrow().as_ref().map(|target| target.endpoint().id()))
    }

    /// The next live draft worker, round-robin in worker ID order; `None`
    /// when the router has no target or no draft worker is live.
    fn select(&self) -> Option<SelectedDraft> {
        let binding = self.binding.load();
        let binding = binding.as_ref()?;
        let admitted_ids = binding
            .admitted_ids
            .as_ref()
            .map(|admitted_ids| admitted_ids.borrow().clone());
        let configs = binding.configs.borrow();
        let mut drafts = configs
            .iter()
            .filter(|(worker_id, _)| {
                admitted_ids
                    .as_ref()
                    .is_none_or(|admitted_ids| admitted_ids.contains(worker_id))
            })
            .filter_map(|(worker_id, config)| {
                let endpoint = match config.draft_endpoint() {
                    Ok(endpoint) => endpoint?,
                    Err(error) => {
                        tracing::warn!(
                            worker_id,
                            %error,
                            "Draft worker published an invalid draft endpoint; skipping it"
                        );
                        return None;
                    }
                };
                // The domain that the worker selected for locality, as a
                // prefill worker selects the domain of its KV transfer.
                let island = config.kv_transfer_domain.as_ref().and_then(|domain| {
                    let value = config.topology_domains.get(domain)?;
                    Some((domain.clone(), value.clone()))
                });
                Some(SelectedDraft {
                    worker_id: *worker_id,
                    endpoint,
                    island,
                })
            })
            .collect::<Vec<_>>();
        if drafts.is_empty() {
            return None;
        }
        drafts.sort_unstable_by_key(|draft| draft.worker_id);
        let index = self.next.fetch_add(1, Ordering::Relaxed) % drafts.len();
        Some(drafts.swap_remove(index))
    }
}

/// Context key of the [`DraftIslandTaint`] of a request.
const DRAFT_ISLAND_TAINT_CONTEXT_KEY: &str = "dynamo.draft_island_taint";

/// The taint that [`DraftRouter`] added to the required taints of a request,
/// for the island of its draft. The request context holds it, so that
/// [`release_from_draft`] removes only that taint.
struct DraftIslandTaint(String);

/// Make `leg`, a copy of a request that came through [`DraftRouter`], a
/// request for a worker that is not the verifier: remove the draft action and
/// the island constraint. `source` is the context of the request.
///
/// An island is a draft with the verifiers that can reach it. A verifier
/// prefill worker can send its KV to each verifier, so that pool is outside
/// the islands, and its engine has no use for the draft.
pub(crate) fn release_from_draft<T: Send + Sync + 'static>(
    leg: &mut PreprocessedRequest,
    source: &Context<T>,
) {
    if let Some(hint) = leg.kv_hint.as_mut() {
        hint.actions
            .retain(|action| action.action_type != SPECDEC_DRAFT_ACTION_TYPE);
        if hint.actions.is_empty() {
            leg.kv_hint = None;
        }
    }
    let Ok(Some(taint)) = source.get_optional::<DraftIslandTaint>(DRAFT_ISLAND_TAINT_CONTEXT_KEY)
    else {
        return;
    };
    let Some(routing) = leg.routing.as_mut() else {
        return;
    };
    if let Some(constraints) = routing.routing_constraints.as_mut() {
        constraints.required_taints.remove(&taint.0);
        if constraints.is_empty() {
            routing.routing_constraints = None;
        }
    }
}

/// Name `draft` to the verifier of `request`, and keep the request on the
/// verifiers that can reach it. Returns the taint that this call added to the
/// required taints of the request.
fn name_draft(
    request: &mut PreprocessedRequest,
    request_id: &str,
    draft: &SelectedDraft,
) -> Option<DraftIslandTaint> {
    let mut payload = BTreeMap::from([
        // A decimal string: a worker ID is above the integers that the JSON
        // and protobuf number types hold exactly.
        ("worker_id".to_string(), draft.worker_id.to_string().into()),
        (
            "session_endpoint".to_string(),
            draft.endpoint.session_endpoint.clone().into(),
        ),
        (
            "transport_endpoint".to_string(),
            draft.endpoint.transport_endpoint.clone().into(),
        ),
    ]);
    let mut island_taint = None;
    if let Some((domain, value)) = &draft.island {
        payload.insert("island".to_string(), value.clone().into());
        let taint = topology_taint(domain, value);
        // A taint that the request required already stays on each leg.
        if request
            .routing_mut()
            .routing_constraints
            .get_or_insert_with(RoutingConstraints::default)
            .required_taints
            .insert(taint.clone())
        {
            island_taint = Some(DraftIslandTaint(taint));
        }
    }

    let hint = request
        .kv_hint
        .get_or_insert_with(|| KvHint::for_request(request_id));
    // A request that comes through again, after a migration for example, has
    // the draft of its earlier attempt.
    hint.actions
        .retain(|action| action.action_type != SPECDEC_DRAFT_ACTION_TYPE);
    let action = KvHintAction::unnumbered(
        SPECDEC_DRAFT_ACTION_TYPE,
        SPECDEC_DRAFT_ACTION_VERSION,
        payload,
    );
    if let Err(error) = hint.append_numbered(vec![action]) {
        tracing::warn!(request_id, %error, "The KV hint has no room for the draft action");
    }
    island_taint
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
    > for DraftRouter
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let (mut request, mut context) = request.into_parts();
        if !request.is_probe
            && let Some(draft) = self.select()
        {
            let request_id = context.id().to_string();
            tracing::debug!(
                request_id,
                draft_worker_id = draft.worker_id,
                session_endpoint = %draft.endpoint.session_endpoint,
                island = ?draft.island,
                "Selected a draft worker"
            );
            if let Some(taint) = name_draft(&mut request, &request_id, &draft) {
                context.insert(DRAFT_ISLAND_TAINT_CONTEXT_KEY, taint);
            }
        }
        next.generate(context.map(|_| request)).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use dynamo_model_card::local_model::runtime_config::{
        DRAFT_ENDPOINT_RUNTIME_KEY, ModelRuntimeConfig,
    };
    use dynamo_runtime::protocols::EndpointId;

    use super::*;

    fn draft_config(host: &str, island: Option<&str>) -> ModelRuntimeConfig {
        let mut config = ModelRuntimeConfig::default();
        config
            .set_engine_specific(
                DRAFT_ENDPOINT_RUNTIME_KEY,
                DraftEndpoint {
                    session_endpoint: format!("{host}:49121"),
                    transport_endpoint: format!("{host}:49120"),
                },
            )
            .unwrap();
        if let Some(island) = island {
            config
                .topology_domains
                .insert("lpu-island".to_string(), island.to_string());
            config.kv_transfer_domain = Some("lpu-island".to_string());
        }
        config
    }

    /// A router bound to `configs`, as `drive_target` binds it. The sender
    /// keeps the watch open.
    fn bound_router(
        configs: HashMap<u64, ModelRuntimeConfig>,
        admitted_ids: Option<Vec<u64>>,
    ) -> (
        Arc<DraftRouter>,
        watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
        Option<watch::Sender<Vec<u64>>>,
    ) {
        let router = DraftRouter::disabled();
        let (configs_tx, configs) = watch::channel(configs);
        let (admitted_tx, admitted_ids) = admitted_ids.map(watch::channel).unzip();
        router.binding.store(Some(Arc::new(DraftBinding {
            target_id: WorkerSetTargetId::Legacy(EndpointId::from("ns.draft.generate")),
            configs,
            admitted_ids,
        })));
        (router, configs_tx, admitted_tx)
    }

    fn request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    #[test]
    fn a_router_without_a_target_selects_nothing() {
        assert_eq!(DraftRouter::disabled().select(), None);
    }

    #[test]
    fn selects_round_robin_among_the_live_admitted_draft_workers() {
        let configs = HashMap::from([
            (30, draft_config("10.0.0.3", None)),
            (10, draft_config("10.0.0.1", None)),
            // Admitted, but it published no draft endpoint.
            (20, ModelRuntimeConfig::default()),
            // A draft that discovery did not admit to the set.
            (40, draft_config("10.0.0.4", None)),
        ]);
        let (router, configs_tx, _admitted_tx) = bound_router(configs, Some(vec![10, 20, 30]));

        let selected = (0..4)
            .map(|_| router.select().unwrap().worker_id)
            .collect::<Vec<_>>();
        assert_eq!(selected, [10, 30, 10, 30]);

        // A worker that leaves discovery leaves the selection.
        configs_tx.send_modify(|configs| {
            configs.remove(&10);
        });
        assert_eq!(router.select().unwrap().worker_id, 30);
        configs_tx.send_modify(HashMap::clear);
        assert_eq!(router.select(), None);
    }

    #[test]
    fn names_the_draft_in_the_hint_and_keeps_the_request_in_its_island() {
        let (router, _configs_tx, _) = bound_router(
            HashMap::from([(
                7587893940424129537,
                draft_config("10.0.0.9", Some("rack8-c11")),
            )]),
            None,
        );
        let draft = router.select().unwrap();
        assert_eq!(
            draft.island,
            Some(("lpu-island".to_string(), "rack8-c11".to_string()))
        );

        let mut request = request();
        request.kv_hint = Some(KvHint::new(
            "req-1",
            vec![KvHintAction {
                action_id: "a1".to_string(),
                action_type: "kv.fetch".to_string(),
                action_version: "1.0".to_string(),
                payload: BTreeMap::new(),
            }],
        ));
        let taint = name_draft(&mut request, "req-1", &draft).unwrap();
        assert_eq!(taint.0, "dynamo.topology/lpu-island=rack8-c11");
        // The same request, routed again.
        assert!(name_draft(&mut request, "req-1", &draft).is_none());

        let hint = request.kv_hint.as_ref().unwrap();
        assert_eq!(hint.message_id, "req-1");
        let [fetch, action] = hint.actions.as_slice() else {
            panic!("expected two actions, got {:?}", hint.actions);
        };
        assert_eq!(fetch.action_type, "kv.fetch");
        assert_eq!(action.action_id, "a2");
        assert_eq!(action.action_type, "specdec.draft");
        assert_eq!(action.action_version, "1.0");
        assert_eq!(
            serde_json::to_value(&action.payload).unwrap(),
            serde_json::json!({
                "worker_id": "7587893940424129537",
                "session_endpoint": "10.0.0.9:49121",
                "transport_endpoint": "10.0.0.9:49120",
                "island": "rack8-c11",
            })
        );
        assert_eq!(
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.routing_constraints.as_ref())
                .unwrap()
                .required_taints,
            HashSet::from(["dynamo.topology/lpu-island=rack8-c11".to_string()])
        );
    }

    #[test]
    fn a_leg_for_another_role_drops_the_draft_and_its_island() {
        let (router, _configs_tx, _) = bound_router(
            HashMap::from([(1, draft_config("10.0.0.9", Some("rack8-c11")))]),
            None,
        );
        let draft = router.select().unwrap();
        let mut request = request();
        request.routing_mut().routing_constraints = Some(RoutingConstraints {
            required_taints: HashSet::from(["user.required".to_string()]),
            preferred_taints: HashMap::new(),
        });
        let mut context = Context::new(());
        let taint = name_draft(&mut request, "req-3", &draft).unwrap();
        context.insert(DRAFT_ISLAND_TAINT_CONTEXT_KEY, taint);

        let mut prefill = request.clone();
        release_from_draft(&mut prefill, &context);
        assert!(prefill.kv_hint.is_none());
        assert_eq!(
            prefill
                .routing
                .as_ref()
                .and_then(|routing| routing.routing_constraints.as_ref())
                .unwrap()
                .required_taints,
            HashSet::from(["user.required".to_string()])
        );

        // The request for the verifier keeps the two.
        assert_eq!(request.kv_hint.as_ref().unwrap().actions.len(), 1);
        assert!(
            request
                .routing
                .as_ref()
                .and_then(|routing| routing.routing_constraints.as_ref())
                .unwrap()
                .required_taints
                .contains("dynamo.topology/lpu-island=rack8-c11")
        );

        // An island that the request required itself stays on each leg.
        let mut request = self::request();
        request.routing_mut().routing_constraints = Some(RoutingConstraints {
            required_taints: HashSet::from(["dynamo.topology/lpu-island=rack8-c11".to_string()]),
            preferred_taints: HashMap::new(),
        });
        assert!(name_draft(&mut request, "req-4", &draft).is_none());
        let mut prefill = request.clone();
        release_from_draft(&mut prefill, &Context::new(()));
        assert!(
            prefill
                .routing
                .as_ref()
                .and_then(|routing| routing.routing_constraints.as_ref())
                .is_some()
        );
    }

    #[test]
    fn a_draft_without_a_topology_domain_adds_no_constraint() {
        let (router, _configs_tx, _) =
            bound_router(HashMap::from([(1, draft_config("10.0.0.9", None))]), None);
        let draft = router.select().unwrap();
        let mut request = request();
        assert!(name_draft(&mut request, "req-2", &draft).is_none());

        let hint = request.kv_hint.as_ref().unwrap();
        assert_eq!(hint.message_id, "req-2");
        assert_eq!(hint.actions.len(), 1);
        assert!(!hint.actions[0].payload.contains_key("island"));
        assert!(request.routing.is_none());
    }

    #[tokio::test]
    async fn clearing_the_target_drops_the_binding() {
        let router = DraftRouter::new("model".to_string(), "ns".to_string());
        let (configs_tx, configs) =
            watch::channel(HashMap::from([(1, draft_config("10.0.0.9", None))]));
        router.binding.store(Some(Arc::new(DraftBinding {
            target_id: WorkerSetTargetId::Legacy(EndpointId::from("ns.draft.generate")),
            configs,
            admitted_ids: None,
        })));
        *router.target.lock() = Some(WorkerSetTargetId::Legacy(EndpointId::from(
            "ns.draft.generate",
        )));
        assert!(router.select().is_some());

        router.set_target(None);
        assert_eq!(router.select(), None);
        drop(configs_tx);
    }
}
