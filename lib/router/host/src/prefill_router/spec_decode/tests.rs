// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::time::Duration;

use dynamo_frontend_protocols::worker::llm_backend::{LLMEngineOutput, PreprocessedRequest};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::router_config::RouterConfig;
use dynamo_model_card::spec_decode::draft_decoder_taint;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::Endpoint,
    discovery::{DiscoverySpec, EventTransportKind},
    distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, RouterMode, SingleIn,
        network::Ingress,
    },
    protocols::annotated::Annotated,
    storage::kv,
};

use super::*;
use crate::prefill_router::{PrefillRouterLifecycle, provider::TestEndpointProvider};
use crate::{SelectionPolicySource, session_affinity::SessionAffinityMode};

const TARGET_BLOCK_SIZE: u32 = 16;
const DRAFT_BLOCK_SIZE: u32 = 32;

struct Worker;

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, anyhow::Error>
    for Worker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(
                LLMEngineOutput::stop(),
            )])),
            request.context(),
        ))
    }
}

fn draft_card(draft_decoder: Option<&str>) -> ModelDeploymentCard {
    let mut card = ModelDeploymentCard::with_name_only("draft-model");
    card.kv_cache_block_size = DRAFT_BLOCK_SIZE;
    card.router_config = Some(RouterConfig::new(
        RouterMode::KV,
        KvRouterConfig {
            use_kv_events: false,
            ..Default::default()
        },
    ));
    if let Some(draft_decoder) = draft_decoder {
        card.runtime_config
            .taints
            .insert(draft_decoder_taint(draft_decoder));
    }
    card
}

fn router(drt: &DistributedRuntime, namespace: &str) -> Arc<PrefillRouter> {
    PrefillRouter::new_with_selection_policy(
        None,
        Arc::new(TestEndpointProvider::default()),
        RouterMode::RoundRobin,
        false,
        TARGET_BLOCK_SIZE,
        None,
        SelectionPolicySource::Registry,
        None,
        None,
        SessionAffinityMode::Hard,
        "target-model".into(),
        namespace.into(),
        LoadThresholdHandle::new(Default::default()),
        drt.child_token(),
        None,
        None,
    )
}

fn decoders(paired_with: &[(u64, &str)]) -> (TargetDecoders, DecoderControls) {
    let (live_tx, live) = watch::channel(paired_with.iter().map(|(id, _)| *id).collect());
    let (configs_tx, configs) = watch::channel(decoder_configs(paired_with));
    (
        TargetDecoders {
            endpoint_id: EndpointId::from("test.decoders.generate"),
            live,
            configs,
            context_length: Some(4096),
            takes_release: true,
            sampling_defaults: SamplingDefaults::default(),
        },
        DecoderControls {
            live_tx,
            configs_tx,
        },
    )
}

fn decoder_configs(paired_with: &[(u64, &str)]) -> HashMap<u64, ModelRuntimeConfig> {
    paired_with
        .iter()
        .map(|(id, draft_decoder)| {
            let mut config = ModelRuntimeConfig::default();
            config.taints.insert(draft_decoder_taint(draft_decoder));
            (*id, config)
        })
        .collect()
}

struct DecoderControls {
    live_tx: watch::Sender<Vec<u64>>,
    configs_tx: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
}

/// A link to one draft set. The caller keeps the admission sender: the set's client treats a
/// closed admission as no admitted worker.
fn link(
    order: SpecDecodeOrder,
    stage: DraftStage,
    endpoint: &Endpoint,
    generation: u64,
    admitted: &[u64],
) -> (SpecDecodeLink, watch::Sender<Vec<u64>>) {
    let (admissions, admitted_ids) = watch::channel(admitted.to_vec());
    let link = SpecDecodeLink {
        order,
        draft_model: "draft-model".into(),
        sets: vec![DraftSetTarget {
            stage,
            target: CommittedWorkerSetTarget {
                endpoint: endpoint.clone(),
                group: endpoint.id().to_string(),
                generation,
                card: Arc::new(draft_card(None)),
                admitted_ids,
                excludes_images: false,
            },
        }],
    };
    (link, admissions)
}

async fn wait_for(what: &str, condition: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// Start one worker per card on `component`, each in its own runtime, and return the endpoint
/// and the worker ids.
async fn start_workers(
    runtime: &Runtime,
    config: &impl Fn() -> DistributedConfig,
    namespace: &str,
    component: &str,
    cards: Vec<ModelDeploymentCard>,
    keep: &mut Vec<Box<dyn std::any::Any>>,
) -> (Endpoint, Vec<u64>) {
    let mut ids = Vec::new();
    for card in cards {
        let drt = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace)
            .unwrap()
            .component(component)
            .unwrap()
            .endpoint("generate");
        let handle = endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(Worker)).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        ids.push(handle.instance().id());
        drt.discovery()
            .register(
                DiscoverySpec::from_model(
                    namespace.into(),
                    component.into(),
                    "generate".into(),
                    &card,
                )
                .unwrap(),
            )
            .await
            .unwrap();
        keep.push(Box::new(handle));
        keep.push(Box::new(drt));
    }
    let drt = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();
    let endpoint = drt
        .namespace(namespace)
        .unwrap()
        .component(component)
        .unwrap()
        .endpoint("generate");
    keep.push(Box::new(drt));
    (endpoint, ids)
}

/// Discovery links draft sets into a target's router. Each linked set gets its own binding,
/// keyed by the draft model and built from the draft's card; unlinking drops it at once; and a
/// Topology B target is ready only while a live adapter is paired with a live target decoder.
#[tokio::test]
async fn linked_draft_sets_bind_and_decide_session_readiness() {
    // Workers serve over the process-global request plane, which other Tokio tests' runtimes
    // can tear down; run in a child process, as the committed prefill test does.
    const TEST: &str = concat!(
        module_path!(),
        "::linked_draft_sets_bind_and_decide_session_readiness"
    );
    let test_name = TEST.split_once("::").unwrap().1;
    if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", test_name, "--nocapture"])
            .env("DYNAMO_ROUTING_HOP_TEST", test_name)
            .env("RUST_MIN_STACK", (4 * 1024 * 1024).to_string())
            .env("DYN_TCP_RPC_HOST", "127.0.0.1")
            .env("DYN_TCP_RPC_PORT", "0")
            .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
            .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(60), child.output())
            .await
            .expect("the spec-decode subprocess must finish within its deadline")
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let runtime = Runtime::from_current().unwrap();
    let store = tempfile::tempdir().unwrap();
    let config = || DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
        nats_config: None,
        request_plane: RequestPlaneMode::Tcp,
        response_plane: None,
        event_transport_kind: EventTransportKind::Zmq,
    };
    let namespace = format!("spec-decode-link-{}", uuid::Uuid::new_v4());
    let mut keep = Vec::new();
    let (prefill, prefill_ids) = start_workers(
        &runtime,
        &config,
        &namespace,
        "draft_prefill",
        vec![draft_card(None)],
        &mut keep,
    )
    .await;
    let (adapters, adapter_ids) = start_workers(
        &runtime,
        &config,
        &namespace,
        "adapter",
        vec![draft_card(Some("dd-1")), draft_card(Some("dd-2"))],
        &mut keep,
    )
    .await;
    let drt = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();

    let (decode_first, _prefill_admission) = link(
        SpecDecodeOrder::DecodeFirst,
        DraftStage::Prefill,
        &prefill,
        1,
        &prefill_ids,
    );

    // A router that is never enabled ignores links.
    let plain = router(&drt, &namespace);
    assert!(!PrefillRouterLifecycle::set_spec_decode_link(
        plain.as_ref(),
        Some(decode_first.clone())
    ));
    assert_eq!(
        PrefillRouterLifecycle::spec_decode_ready(plain.as_ref()),
        None
    );
    assert!(plain.draft_bindings().order().is_none());

    // Topology A: the draft prefill set binds with the draft's own block size.
    let target = router(&drt, &namespace);
    let (target_decoders, controls) = decoders(&[(10, "dd-2")]);
    target.enable_spec_decode(target_decoders, SpecDecodeSettings::default());
    assert_eq!(target.spec_decode_ready(), None, "not linked yet");
    assert!(target.set_spec_decode_link(Some(decode_first.clone())));
    assert!(
        !target.set_spec_decode_link(Some(decode_first)),
        "the same link is not a change"
    );
    assert_eq!(target.spec_decode_ready(), Some(true));
    wait_for("the draft prefill binding", || {
        target.draft_bindings().stage(DraftStage::Prefill).is_some()
    })
    .await;
    let bindings = target.draft_bindings();
    assert_eq!(bindings.order(), Some(SpecDecodeOrder::DecodeFirst));
    assert_eq!(bindings.draft_model(), Some("draft-model"));
    let draft_prefill = bindings.stage(DraftStage::Prefill).unwrap();
    assert_eq!(draft_prefill.binding.endpoint_id, prefill.id());
    assert_eq!(
        draft_prefill
            .binding
            .router
            .kv_router_if_enabled()
            .expect("the draft card selects KV routing")
            .block_size(),
        DRAFT_BLOCK_SIZE,
        "the draft set keeps its own KV index"
    );
    wait_for("the draft prefill worker", || {
        draft_prefill.live_worker_ids() == HashSet::from([prefill_ids[0]])
    })
    .await;
    assert!(
        target.binding().is_none(),
        "the target's own prefill hop is untouched"
    );

    // Unlinking drops the binding at once.
    assert!(target.set_spec_decode_link(None));
    assert!(target.draft_bindings().stage(DraftStage::Prefill).is_none());
    assert_eq!(target.spec_decode_ready(), None);

    // Topology B: ready only while a live adapter is paired with a live target decoder.
    let (session, _adapter_admission) = link(
        SpecDecodeOrder::Session,
        DraftStage::Adapter,
        &adapters,
        1,
        &adapter_ids,
    );
    assert!(target.set_spec_decode_link(Some(session)));
    wait_for("a paired adapter", || {
        target.spec_decode_ready() == Some(true)
    })
    .await;
    let bindings = target.draft_bindings();
    let adapter = bindings.stage(DraftStage::Adapter).unwrap();
    assert_eq!(adapter.binding.endpoint_id, adapters.id());
    // A card without a block gives no capability.
    assert!(!adapter.cache_salt);
    assert_eq!(adapter.release_timeout, None);

    controls
        .configs_tx
        .send_replace(decoder_configs(&[(10, "dd-3")]));
    assert_eq!(
        target.spec_decode_ready(),
        Some(false),
        "no live adapter serves the decoder's draft decoder"
    );
    controls
        .configs_tx
        .send_replace(decoder_configs(&[(10, "dd-3"), (11, "dd-1")]));
    assert_eq!(
        target.spec_decode_ready(),
        Some(false),
        "decoder 11 is not live"
    );
    controls.live_tx.send_replace(vec![10, 11]);
    assert_eq!(target.spec_decode_ready(), Some(true));

    // A new committed generation of the adapter set rebinds it; until then the target is not
    // ready. Its card's block gives the set's capabilities.
    let (mut rebound, _rebound_admission) = link(
        SpecDecodeOrder::Session,
        DraftStage::Adapter,
        &adapters,
        2,
        &adapter_ids[..1],
    );
    let mut card = draft_card(None);
    card.disagg_spec_decode = Some(serde_json::json!({
        "version": 1,
        "cache_salt": true,
        "release_timeout_secs": 660,
    }));
    rebound.sets[0].target.card = Arc::new(card);
    assert!(target.set_spec_decode_link(Some(rebound)));
    assert_eq!(target.spec_decode_ready(), Some(false));
    wait_for("the rebound adapter set", || {
        target.spec_decode_ready() == Some(true)
    })
    .await;
    let bindings = target.draft_bindings();
    let adapter = bindings.stage(DraftStage::Adapter).unwrap();
    assert!(adapter.cache_salt);
    assert_eq!(adapter.release_timeout, Some(Duration::from_secs(660)));
    controls.live_tx.send_replace(vec![10]);
    assert_eq!(
        target.spec_decode_ready(),
        Some(false),
        "the only admitted adapter serves dd-1, whose decoder left"
    );

    // Dropping the router stops its driver.
    let task_state = Arc::downgrade(&target.activation_task_state);
    let weak = Arc::downgrade(&target);
    drop(target);
    tokio::time::timeout(Duration::from_secs(5), async {
        while weak.strong_count() != 0 || task_state.strong_count() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the spec-decode driver retained its PrefillRouter");
}
