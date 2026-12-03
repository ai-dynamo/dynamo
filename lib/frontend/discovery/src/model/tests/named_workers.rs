// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selection and readiness for a request that names its worker.

use super::*;

/// Build a serving WorkerSet whose `unready_ids` are discovered but unready, so out of automatic
/// routing: they are dispatchable and absent from the routable instance watcher.
fn ws_with_unready(
    namespace: &str,
    worker_type: WorkerType,
    needs: Vec<Vec<WorkerType>>,
    routable_ids: Vec<u64>,
    unready_ids: Vec<u64>,
) -> (
    Arc<WorkerSet>,
    watch::Sender<Vec<u64>>,
    watch::Sender<dynamo_runtime::component::DispatchableInstances>,
) {
    ws_with_unready_keyed(
        namespace,
        &format!("mdc-{namespace}"),
        worker_type,
        needs,
        routable_ids,
        unready_ids,
    )
}

/// [`ws_with_unready`] with `mdcsum` naming the WorkerSet, to tell apart two sets of one
/// namespace.
fn ws_with_unready_keyed(
    namespace: &str,
    mdcsum: &str,
    worker_type: WorkerType,
    needs: Vec<Vec<WorkerType>>,
    routable_ids: Vec<u64>,
    unready_ids: Vec<u64>,
) -> (
    Arc<WorkerSet>,
    watch::Sender<Vec<u64>>,
    watch::Sender<dynamo_runtime::component::DispatchableInstances>,
) {
    let mut card = ModelDeploymentCard::default();
    card.worker_type = Some(worker_type);
    card.needs = needs;
    let mut ids = [routable_ids.clone(), unready_ids.clone()].concat();
    ids.sort_unstable();
    let (routable_tx, routable_rx) = watch::channel(routable_ids);
    let (dispatch_tx, dispatch_rx) = watch::channel(
        dynamo_runtime::component::DispatchableInstances::new(ids, unready_ids),
    );
    let mut ws = WorkerSet::new(namespace.to_string(), mdcsum.to_string(), card);
    ws.set_instance_watcher(routable_rx);
    ws.set_dispatch_watcher(dispatch_rx);
    if worker_type != WorkerType::Prefill {
        ws.chat_engine = Some(make_test_chat_engine());
    }
    (Arc::new(ws), routable_tx, dispatch_tx)
}

fn namespace_of(ws: &WorkerSet) -> Option<String> {
    ws.chat_engine.as_ref().map(|_| ws.namespace().to_string())
}

fn named(worker: u64) -> NamedWorkers {
    NamedWorkers {
        worker: Some(worker),
        prefill: None,
    }
}

/// A worker set whose workers are all unready is discovered and has its pipeline, but it
/// must draw no automatic request and must not make the model look ready.
#[test]
fn unready_workers_add_no_weight_and_no_readiness() {
    let model = Model::new("llama".to_string());
    let (old, _old_routable, _old_dispatch) =
        ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1], vec![]);
    let (new, _new_routable, _new_dispatch) =
        ws_with_unready("new", WorkerType::Aggregated, vec![], vec![], vec![7]);
    model.add_worker_set("old".to_string(), old);
    model.add_worker_set("new".to_string(), new);

    assert!(model.is_workers_ready("old"));
    assert!(!model.is_workers_ready("new"));
    for _ in 0..200 {
        assert_eq!(
            model.select_worker_set_with(namespace_of).as_deref(),
            Some("old")
        );
    }

    model.remove_worker_set("old");
    assert!(!model.has_ready_workers());
    assert!(!model.is_ready_to_serve());
    assert!(!model.is_displayable());
    assert!(model.get_chat_engine_with_parsing().is_err());
}

/// A request that names an unready worker is served by the worker set that owns it, whatever
/// the weights say, and a worker that turns ready joins automatic selection.
#[test]
fn a_named_unready_worker_selects_the_worker_set_that_owns_it() {
    let model = Model::new("llama".to_string());
    let (old, _old_routable, _old_dispatch) =
        ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1, 2, 3], vec![]);
    let (new, new_routable, new_dispatch) =
        ws_with_unready("new", WorkerType::Aggregated, vec![], vec![], vec![7]);
    model.add_worker_set("old".to_string(), old);
    model.add_worker_set("new".to_string(), new);

    for _ in 0..50 {
        assert_eq!(
            model
                .select_worker_set_for(named(7), namespace_of)
                .as_deref(),
            Some("new")
        );
        // A routable worker is named the same way.
        assert_eq!(
            model
                .select_worker_set_for(named(2), namespace_of)
                .as_deref(),
            Some("old")
        );
        // A name no worker set owns is selected as usual; the routing host rejects it.
        assert_eq!(
            model
                .select_worker_set_for(named(99), namespace_of)
                .as_deref(),
            Some("old")
        );
    }

    // With only the unready worker set left, the model serves the named request alone.
    model.remove_worker_set("old");
    assert!(!model.has_ready_workers());
    assert!(model.has_ready_workers_for(named(7)));
    assert!(!model.has_ready_workers_for(named(99)));
    assert!(!model.has_ready_workers_for(NamedWorkers::default()));
    assert!(model.get_named_chat_engine_with_parsing(named(7)).is_ok());
    assert!(model.get_named_chat_engine_with_parsing(named(99)).is_err());

    // Ready: the worker becomes routable and the set takes automatic requests.
    new_routable.send(vec![7]).unwrap();
    new_dispatch
        .send(dynamo_runtime::component::DispatchableInstances::new(
            vec![7],
            vec![],
        ))
        .unwrap();
    assert!(model.has_ready_workers());
    assert_eq!(
        model.select_worker_set_with(namespace_of).as_deref(),
        Some("new")
    );
}

/// Two WorkerSets of one namespace: the request goes to the one that owns the named
/// worker, not to its larger sibling, which would reject a worker it does not know.
#[test]
fn a_named_worker_selects_its_worker_set_within_a_namespace() {
    let model = Model::new("llama".to_string());
    let (large, _large_routable, _large_dispatch) = ws_with_unready_keyed(
        "ns",
        "large",
        WorkerType::Aggregated,
        vec![],
        vec![1, 2, 3],
        vec![],
    );
    let (unready, _unready_routable, _unready_dispatch) = ws_with_unready_keyed(
        "ns",
        "unready",
        WorkerType::Aggregated,
        vec![],
        vec![],
        vec![7],
    );
    model.add_worker_set("ns:large".to_string(), large);
    model.add_worker_set("ns:unready".to_string(), unready);
    let mdcsum_of = |ws: &WorkerSet| ws.chat_engine.as_ref().map(|_| ws.mdcsum().to_string());

    for _ in 0..50 {
        assert_eq!(
            model.select_worker_set_for(named(7), mdcsum_of).as_deref(),
            Some("unready")
        );
        assert_eq!(
            model.select_worker_set_for(named(2), mdcsum_of).as_deref(),
            Some("large")
        );
        // Automatic selection never reaches the unready set.
        assert_eq!(
            model.select_worker_set_with(mdcsum_of).as_deref(),
            Some("large")
        );
    }
}

/// The prefill hop of a decode WorkerSet, standing in for its `PrefillRouter`. It reports
/// the group it is bound to, which topology reconciliation sets and clears.
struct PrefillHop(parking_lot::Mutex<Option<String>>);

impl dynamo_router_host::prefill_router::PrefillRouterLifecycle for PrefillHop {
    fn set_target(&self, _: Option<dynamo_router_host::worker_set_target::WorkerSetTarget>) {}

    fn targets_group(&self, group_id: &str, _: &dynamo_runtime::protocols::EndpointId) -> bool {
        self.0.lock().as_deref() == Some(group_id)
    }

    fn available_worker_ids_for(
        &self,
        _: &str,
        _: &dynamo_runtime::protocols::EndpointId,
    ) -> Option<std::collections::HashSet<u64>> {
        None
    }
}

/// A component to give Prefill WorkerSets their committed endpoints.
async fn topology_component(
    namespace: &str,
) -> (
    dynamo_runtime::Runtime,
    dynamo_runtime::component::Component,
) {
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let component = distributed
        .namespace(namespace.to_string())
        .unwrap()
        .component("workers".to_string())
        .unwrap();
    (runtime, component)
}

/// Commit `prefill` as a topology target and bind the prefill hop of `decode` to it, as
/// topology reconciliation does for one decode and one prefill WorkerSet of a namespace.
fn bind_prefill_hop(
    decode: &mut Arc<WorkerSet>,
    prefill: &mut Arc<WorkerSet>,
    endpoint: dynamo_runtime::component::Endpoint,
) -> Arc<PrefillHop> {
    let group = endpoint.id().to_string();
    let card = Arc::new(prefill.card().clone());
    Arc::get_mut(prefill).unwrap().set_topology_target(
        dynamo_router_host::worker_set_target::CommittedWorkerSetTarget {
            endpoint,
            group: group.clone(),
            generation: 1,
            card,
            admitted_ids: watch::channel(Vec::new()).1,
            excludes_images: false,
        },
    );
    let hop = Arc::new(PrefillHop(parking_lot::Mutex::new(Some(group))));
    Arc::get_mut(decode).unwrap().prefill_router = Some(hop.clone());
    hop
}

const PREFILL_ONLY: NamedWorkers = NamedWorkers {
    worker: None,
    prefill: Some(8),
};
const DECODE_AND_PREFILL: NamedWorkers = NamedWorkers {
    worker: Some(7),
    prefill: Some(8),
};

/// A named worker is served only by a namespace that is complete for that request: the
/// unready workers of a WorkerSet count only when the request names one of them, because
/// the other worker types are selected automatically.
#[tokio::test]
async fn a_named_worker_needs_a_namespace_that_is_complete_for_its_request() {
    let (runtime, component) = topology_component("named-complete").await;
    let model = Model::new("llama".to_string());
    let (mut decode, decode_routable, decode_dispatch) = ws_with_unready(
        "new",
        WorkerType::Decode,
        vec![vec![WorkerType::Prefill]],
        vec![],
        vec![7],
    );
    let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready(
        "new",
        WorkerType::Prefill,
        vec![vec![WorkerType::Decode]],
        vec![],
        vec![8],
    );
    let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
    model.add_worker_set("new".to_string(), decode);

    // Decode alone: the namespace has no prefill worker, unready or not.
    assert!(!model.has_ready_workers_for(named(7)));
    assert_eq!(model.select_worker_set_for(named(7), namespace_of), None);

    model.add_worker_set("new:prefill".to_string(), prefill);
    assert!(!model.is_workers_ready("new"));

    // Naming one of the two unready workers leaves the other to automatic selection, which
    // skips it.
    for one_named in [named(7), PREFILL_ONLY] {
        assert!(!model.has_ready_workers_for(one_named));
        assert_eq!(model.select_worker_set_for(one_named, namespace_of), None);
    }

    // Naming both reaches the pair.
    assert!(model.has_ready_workers_for(DECODE_AND_PREFILL));
    assert_eq!(
        model
            .select_worker_set_for(DECODE_AND_PREFILL, namespace_of)
            .as_deref(),
        Some("new")
    );
    // The generic worker ID next to the decode one names no prefill worker, so the unready
    // prefill worker is left to automatic selection.
    let generic = NamedWorkers::from_nvext(Some(&dynamo_frontend_protocols::nvext::NvExt {
        decode_worker_id: Some(7),
        backend_instance_id: Some(8),
        ..Default::default()
    }));
    assert_eq!(generic, named(7));
    assert!(!model.has_ready_workers_for(generic));

    // With the decode worker ready, naming the unready prefill worker is enough, and
    // the request is served by the namespace's decode WorkerSet.
    decode_routable.send(vec![7]).unwrap();
    decode_dispatch
        .send(dynamo_runtime::component::DispatchableInstances::new(
            vec![7],
            vec![],
        ))
        .unwrap();
    assert!(!model.has_ready_workers());
    assert!(model.has_ready_workers_for(PREFILL_ONLY));
    assert_eq!(
        model
            .select_worker_set_for(PREFILL_ONLY, namespace_of)
            .as_deref(),
        Some("new")
    );
    runtime.shutdown();
}

/// A request that names a prefill worker is served only by a pipeline whose prefill hop
/// is bound to that worker's WorkerSet. An aggregated WorkerSet of the namespace has no
/// prefill hop, and a decode WorkerSet whose prefill target is cleared forwards to its
/// backend: either would answer without the named worker.
#[tokio::test]
async fn a_named_prefill_worker_needs_a_pipeline_that_reaches_it() {
    let (runtime, component) = topology_component("named-prefill-hop").await;
    let model = Model::new("llama".to_string());
    let (aggregated, _aggregated_routable, _aggregated_dispatch) = ws_with_unready_keyed(
        "ns",
        "aggregated",
        WorkerType::Aggregated,
        vec![],
        vec![9],
        vec![],
    );
    let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready_keyed(
        "ns",
        "decode",
        WorkerType::Decode,
        vec![vec![WorkerType::Prefill]],
        vec![7],
        vec![],
    );
    let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready_keyed(
        "ns",
        "prefill",
        WorkerType::Prefill,
        vec![vec![WorkerType::Decode]],
        vec![],
        vec![8],
    );
    let hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
    model.add_worker_set("ns:aggregated".to_string(), aggregated);
    model.add_worker_set("ns:decode".to_string(), decode);
    model.add_worker_set("ns:prefill".to_string(), prefill);
    let mdcsum_of = |ws: &WorkerSet| ws.chat_engine.as_ref().map(|_| ws.mdcsum().to_string());

    assert!(model.has_ready_workers_for(PREFILL_ONLY));
    for _ in 0..200 {
        assert_eq!(
            model
                .select_worker_set_for(PREFILL_ONLY, mdcsum_of)
                .as_deref(),
            Some("decode")
        );
    }
    // An aggregated worker named next to the prefill worker cannot reach the latter.
    let aggregated_and_prefill = NamedWorkers {
        worker: Some(9),
        prefill: Some(8),
    };
    assert!(!model.has_ready_workers_for(aggregated_and_prefill));

    // Topology reconciliation clears the decode WorkerSet's prefill target while the
    // namespace has more than one Prefill WorkerSet. The request is then refused, not
    // forwarded to a pipeline that skips the named worker.
    *hop.0.lock() = None;
    for unreachable in [PREFILL_ONLY, DECODE_AND_PREFILL] {
        assert!(!model.has_ready_workers_for(unreachable));
        assert_eq!(model.select_worker_set_for(unreachable, mdcsum_of), None);
        assert!(matches!(
            model.get_named_chat_engine_with_parsing(unreachable),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
    }
    runtime.shutdown();
}

/// A request that names a worker of a namespace that cannot serve it is refused. Another
/// namespace that is ready must not answer in its place: a controller reads the response
/// as the named worker's.
#[tokio::test]
async fn a_named_worker_is_not_served_by_another_namespace() {
    let (runtime, component) = topology_component("named-no-fallback").await;
    let model = Model::new("llama".to_string());
    let (old, _old_routable, _old_dispatch) =
        ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1], vec![]);
    let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready(
        "new",
        WorkerType::Decode,
        vec![vec![WorkerType::Prefill]],
        vec![],
        vec![7],
    );
    let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready_keyed(
        "new",
        "mdc-new-prefill",
        WorkerType::Prefill,
        vec![vec![WorkerType::Decode]],
        vec![],
        vec![8],
    );
    let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
    model.add_worker_set("old".to_string(), old);
    model.add_worker_set("new".to_string(), decode);
    model.add_worker_set("new:prefill".to_string(), prefill);
    assert!(model.has_ready_workers());

    // Naming one worker of the unready pair leaves the other to automatic selection, so
    // `new` cannot serve the request. `old` is ready and is not a substitute.
    for one_named in [named(7), PREFILL_ONLY] {
        assert!(!model.has_ready_workers_for(one_named));
        assert_eq!(model.select_worker_set_for(one_named, namespace_of), None);
        assert!(matches!(
            model.get_named_chat_engine_with_parsing(one_named),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
    }

    // A decode worker and a prefill worker of two namespaces are not one pipeline.
    let across_namespaces = NamedWorkers {
        worker: Some(1),
        prefill: Some(8),
    };
    assert!(!model.has_ready_workers_for(across_namespaces));

    for _ in 0..50 {
        // Naming both workers reaches the pair.
        assert_eq!(
            model
                .select_worker_set_for(DECODE_AND_PREFILL, namespace_of)
                .as_deref(),
            Some("new")
        );
        // A name no WorkerSet owns is still selected as any other request.
        assert_eq!(
            model
                .select_worker_set_for(named(99), namespace_of)
                .as_deref(),
            Some("old")
        );
    }
    runtime.shutdown();
}

/// A request that names a prefill worker is refused when no WorkerSet owns that worker,
/// for example once the worker has left. An aggregated worker named next to it would
/// answer alone, and so would any ready aggregated WorkerSet.
#[tokio::test]
async fn a_named_prefill_worker_that_no_worker_set_owns_is_refused() {
    let (runtime, component) = topology_component("named-prefill-gone").await;
    let model = Model::new("llama".to_string());
    let (aggregated, _aggregated_routable, _aggregated_dispatch) =
        ws_with_unready("a", WorkerType::Aggregated, vec![], vec![], vec![7]);
    let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready(
        "b",
        WorkerType::Decode,
        vec![vec![WorkerType::Prefill]],
        vec![1],
        vec![],
    );
    let (mut prefill, _prefill_routable, prefill_dispatch) = ws_with_unready_keyed(
        "b",
        "mdc-b-prefill",
        WorkerType::Prefill,
        vec![vec![WorkerType::Decode]],
        vec![],
        vec![8],
    );
    let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
    model.add_worker_set("a".to_string(), aggregated);
    model.add_worker_set("b".to_string(), decode);
    model.add_worker_set("b:prefill".to_string(), prefill);

    // Worker 8 is owned, in another namespace than worker 7.
    assert!(!model.has_ready_workers_for(DECODE_AND_PREFILL));

    // Worker 8 leaves and its WorkerSet stays registered. The request is still refused.
    prefill_dispatch
        .send(dynamo_runtime::component::DispatchableInstances::default())
        .unwrap();
    for unreachable in [DECODE_AND_PREFILL, PREFILL_ONLY] {
        assert!(!model.has_ready_workers_for(unreachable));
        assert_eq!(model.select_worker_set_for(unreachable, namespace_of), None);
        assert!(matches!(
            model.get_named_chat_engine_with_parsing(unreachable),
            Err(ModelManagerError::ModelUnavailable(_))
        ));
    }

    // A request that names only the aggregated worker is served, by either field.
    let generic = NamedWorkers::from_nvext(Some(&dynamo_frontend_protocols::nvext::NvExt {
        backend_instance_id: Some(7),
        ..Default::default()
    }));
    assert_eq!(generic, named(7));
    assert_eq!(
        model
            .select_worker_set_for(generic, namespace_of)
            .as_deref(),
        Some("a")
    );
    runtime.shutdown();
}

/// An instance ID belongs to a runtime, so the WorkerSets of two endpoints of one runtime
/// own the same worker. A request that names it is served by the one that has the
/// requested endpoint, whichever the search meets first.
#[test]
fn a_named_worker_is_served_by_the_worker_set_with_the_requested_endpoint() {
    let only = |mdcsum: &'static str| {
        move |ws: &WorkerSet| (ws.mdcsum() == mdcsum).then(|| mdcsum.to_string())
    };
    // The search order follows the map's hash seed, which differs from model to model.
    for _ in 0..32 {
        let model = Model::new("llama".to_string());
        let (chat, _chat_routable, _chat_dispatch) = ws_with_unready_keyed(
            "ns",
            "chat",
            WorkerType::Aggregated,
            vec![],
            vec![],
            vec![7],
        );
        let (completions, _completions_routable, _completions_dispatch) = ws_with_unready_keyed(
            "ns",
            "completions",
            WorkerType::Aggregated,
            vec![],
            vec![],
            vec![7],
        );
        model.add_worker_set("ns:chat".to_string(), chat);
        model.add_worker_set("ns:completions".to_string(), completions);

        assert!(model.has_ready_workers_for(named(7)));
        for endpoint in ["chat", "completions"] {
            assert_eq!(
                model
                    .select_worker_set_for(named(7), only(endpoint))
                    .as_deref(),
                Some(endpoint)
            );
        }
    }
}

/// A worker that local fault detection has inhibited keeps its owner. A request that names it
/// is refused there: it is not selected among the other worker sets, whose routing host would
/// reject the worker as unknown, and the model does not report a worker it lacks.
#[test]
fn a_named_worker_that_fault_detection_inhibited_keeps_its_owner() {
    use dynamo_runtime::component::DispatchableInstances;

    let model = Model::new("llama".to_string());
    let (old, _old_routable, _old_dispatch) =
        ws_with_unready("old", WorkerType::Aggregated, vec![], vec![1], vec![]);
    let (new, _new_routable, new_dispatch) =
        ws_with_unready("new", WorkerType::Aggregated, vec![], vec![], vec![7]);
    model.add_worker_set("old".to_string(), old);
    model.add_worker_set("new".to_string(), new.clone());
    assert_eq!(
        model
            .select_worker_set_for(named(7), namespace_of)
            .as_deref(),
        Some("new")
    );

    // Fault detection inhibits worker 7: discovered, and not dispatchable until it ends.
    new_dispatch
        .send(DispatchableInstances::new(vec![], vec![]).with_inhibited(vec![7]))
        .unwrap();
    assert!(new.owns_worker(7) && !new.has_dispatchable_worker(7));
    assert!(model.has_ready_workers());
    assert!(!model.has_ready_workers_for(named(7)));
    for _ in 0..50 {
        assert_eq!(model.select_worker_set_for(named(7), namespace_of), None);
    }
    assert!(matches!(
        model.get_named_chat_engine_with_parsing(named(7)),
        Err(ModelManagerError::ModelUnavailable(_))
    ));
    // A request that names no worker, or one nothing owns, is selected as before.
    assert_eq!(
        model.select_worker_set_with(namespace_of).as_deref(),
        Some("old")
    );
    assert_eq!(
        model
            .select_worker_set_for(named(99), namespace_of)
            .as_deref(),
        Some("old")
    );

    // The only ready namespace has no chat engine. The named worker is still unavailable,
    // not unknown.
    model.remove_worker_set("old");
    let mut card = ModelDeploymentCard::default();
    card.worker_type = Some(WorkerType::Aggregated);
    let (_other_routable, other_routable_rx) = watch::channel(vec![9]);
    let mut other = WorkerSet::new("other".to_string(), "mdc-other".to_string(), card);
    other.set_instance_watcher(other_routable_rx);
    model.add_worker_set("other".to_string(), Arc::new(other));
    assert!(model.has_ready_workers());
    assert!(!model.has_ready_workers_for(named(7)));
    assert!(matches!(
        model.get_named_chat_engine_with_parsing(named(7)),
        Err(ModelManagerError::ModelUnavailable(_))
    ));

    // The inhibition ends, and the owner serves the request again.
    new_dispatch
        .send(DispatchableInstances::new(vec![7], vec![7]))
        .unwrap();
    assert!(model.has_ready_workers_for(named(7)));
    assert_eq!(
        model
            .select_worker_set_for(named(7), namespace_of)
            .as_deref(),
        Some("new")
    );
}

/// A decode and a prefill endpoint of one runtime share an instance ID. Naming the worker
/// for one phase does not count its unready workers for the other phase, which is selected
/// automatically.
#[tokio::test]
async fn an_unready_worker_counts_only_for_the_phase_the_request_names() {
    let (runtime, component) = topology_component("named-phase").await;
    let model = Model::new("llama".to_string());
    let (mut decode, _decode_routable, _decode_dispatch) = ws_with_unready(
        "new",
        WorkerType::Decode,
        vec![vec![WorkerType::Prefill]],
        vec![],
        vec![7],
    );
    let (mut prefill, _prefill_routable, _prefill_dispatch) = ws_with_unready_keyed(
        "new",
        "mdc-new-prefill",
        WorkerType::Prefill,
        vec![vec![WorkerType::Decode]],
        vec![],
        vec![7],
    );
    let _hop = bind_prefill_hop(&mut decode, &mut prefill, component.endpoint("prefill"));
    model.add_worker_set("new".to_string(), decode);
    model.add_worker_set("new:prefill".to_string(), prefill);

    let prefill_only = NamedWorkers {
        worker: None,
        prefill: Some(7),
    };
    for one_phase in [named(7), prefill_only] {
        assert!(!model.has_ready_workers_for(one_phase));
        assert_eq!(model.select_worker_set_for(one_phase, namespace_of), None);
    }
    let both_phases = NamedWorkers {
        worker: Some(7),
        prefill: Some(7),
    };
    assert!(model.has_ready_workers_for(both_phases));
    assert_eq!(
        model
            .select_worker_set_for(both_phases, namespace_of)
            .as_deref(),
        Some("new")
    );
    runtime.shutdown();
}

#[test]
fn named_workers_follow_the_routing_header_merge() {
    use dynamo_frontend_protocols::nvext::{
        HEADER_PREFILL_INSTANCE_ID, HEADER_WORKER_INSTANCE_ID, NvExt,
        apply_header_routing_overrides,
    };

    let nvext = NvExt {
        backend_instance_id: Some(1),
        decode_worker_id: Some(2),
        prefill_worker_id: Some(3),
        ..Default::default()
    };
    // The decode worker wins over the generic backend instance, as it does when routing.
    assert_eq!(
        NamedWorkers::from_nvext(Some(&nvext)),
        NamedWorkers {
            worker: Some(2),
            prefill: Some(3),
        }
    );
    // The generic backend instance names the decode or aggregated worker. It names no
    // prefill worker, even next to a decode worker ID.
    let backend_only = NvExt {
        backend_instance_id: Some(1),
        ..Default::default()
    };
    assert_eq!(NamedWorkers::from_nvext(Some(&backend_only)), named(1));
    let decode_and_backend = NvExt {
        backend_instance_id: Some(8),
        decode_worker_id: Some(7),
        ..Default::default()
    };
    assert_eq!(
        NamedWorkers::from_nvext(Some(&decode_and_backend)),
        named(7)
    );
    assert!(NamedWorkers::from_nvext(None).is_empty());

    // Headers override the body. The worker header names no prefill worker either.
    let mut headers = http::HeaderMap::new();
    headers.insert(HEADER_WORKER_INSTANCE_ID, "7".parse().unwrap());
    assert_eq!(
        NamedWorkers::from_request(Some(&nvext), &headers, true),
        NamedWorkers {
            worker: Some(7),
            prefill: Some(3),
        }
    );
    assert_eq!(
        NamedWorkers::from_request(Some(&backend_only), &headers, true),
        named(7)
    );
    let worker_header = headers.clone();
    headers.insert(HEADER_PREFILL_INSTANCE_ID, "8".parse().unwrap());
    assert_eq!(
        NamedWorkers::from_request(None, &headers, true),
        NamedWorkers {
            worker: Some(7),
            prefill: Some(8),
        }
    );
    // Nothing is named when client nvext is disabled.
    assert!(NamedWorkers::from_request(Some(&nvext), &headers, false).is_empty());

    // The workers named before the header merge are the workers named after it.
    let mut prefill_header = http::HeaderMap::new();
    prefill_header.insert(HEADER_PREFILL_INSTANCE_ID, "8".parse().unwrap());
    let bodies = [
        None,
        Some(nvext),
        Some(backend_only),
        Some(decode_and_backend),
    ];
    for headers in [
        http::HeaderMap::new(),
        worker_header,
        prefill_header,
        headers,
    ] {
        for body in &bodies {
            let merged = apply_header_routing_overrides(body.clone(), &headers);
            assert_eq!(
                NamedWorkers::from_request(body.as_ref(), &headers, true),
                NamedWorkers::from_nvext(merged.as_ref()),
                "headers {headers:?}, body {body:?}"
            );
        }
    }
}

/// A WorkerSet that follows only the routable instances treats them as dispatchable too, so a
/// worker that counts for automatic requests can also be named. An in-process engine follows no
/// instances and has no worker to name.
#[test]
fn a_worker_set_without_a_dispatch_watcher_reads_its_routable_workers() {
    let mut card = ModelDeploymentCard::default();
    card.worker_type = Some(WorkerType::Aggregated);

    let (_routable_tx, routable_rx) = watch::channel(vec![7]);
    let mut discovered = WorkerSet::new("ns".to_string(), "mdc".to_string(), card.clone());
    discovered.set_instance_watcher(routable_rx);
    assert_eq!(discovered.worker_count(), 1);
    assert_eq!(discovered.dispatchable_worker_count(), 1);
    assert!(discovered.has_dispatchable_worker(7));
    assert!(!discovered.has_dispatchable_worker(8));
    assert!(discovered.is_discovered());

    let in_process = WorkerSet::new("local".to_string(), "mdc".to_string(), card);
    assert_eq!(in_process.worker_count(), 1);
    assert!(!in_process.has_dispatchable_worker(7));
    assert!(!in_process.is_discovered());
}

/// A request that names a worker no WorkerSet owns goes to a discovered WorkerSet, whose routing
/// host rejects the name. An in-process engine cannot check the name, so it does not answer for
/// that worker.
#[test]
fn an_unowned_named_worker_is_not_answered_by_an_in_process_engine() {
    let model = Model::new("m".to_string());
    let mut card = ModelDeploymentCard::default();
    card.worker_type = Some(WorkerType::Aggregated);
    let mut in_process = WorkerSet::new("__local_chat_m".to_string(), "mdc".to_string(), card);
    in_process.chat_engine = Some(make_test_chat_engine());
    model.add_worker_set("__local_chat_m".into(), Arc::new(in_process));

    // A request that names no worker is served, and the model is ready for one that does.
    assert!(model.get_chat_engine_with_parsing().is_ok());
    assert!(model.has_ready_workers_for(named(999)));
    assert!(matches!(
        model.get_named_chat_engine_with_parsing(named(999)),
        Err(ModelManagerError::UnknownWorker { worker: 999, .. })
    ));

    // A discovered WorkerSet takes the request. Its routing host checks the name.
    let (discovered, _routable_tx, _dispatch_tx) =
        ws_with_unready("ns", WorkerType::Aggregated, vec![], vec![7], vec![]);
    model.add_worker_set("ns".into(), discovered);
    assert!(model.get_named_chat_engine_with_parsing(named(999)).is_ok());
}
