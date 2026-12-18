// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional multimodal encoder hop for token-serving pipelines.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use anyhow::{Context as _, Result};
use arc_swap::ArcSwapOption;
use futures::StreamExt;
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use dynamo_runtime::{
    engine::AsyncEngineContextProvider,
    error::{DynamoError, ErrorClass},
    pipeline::{
        Context, ManyOut, Operator, PushRouter, ResponseStream, RouterMode, ServerStreamingEngine,
        SingleIn, async_trait,
    },
    protocols::{EndpointId, annotated::Annotated, maybe_error::MaybeError},
};

use crate::worker_set_target::{RouterTargetState, WorkerSetTarget, WorkerSetTargetId};
use dynamo_frontend_protocols::worker::{
    FinishReason,
    llm_backend::{LLMEngineOutput, PreprocessedRequest},
    preprocessor::{ENCODER_RESULT_RELEASE_SUPPORTED, MultimodalData, TraceLink},
};

mod cleanup;
use cleanup::EncoderResultCleanup;

type EncodePushRouter = PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>;

pub(crate) struct EncoderResultReleaseSupported(pub(crate) bool);

pub(super) const INLINE_ENCODER_FALLBACK: &str = "inline_encoder_fallback";
pub(super) struct InlineEncoderFallback;

struct EncoderBinding {
    target_id: WorkerSetTargetId,
    router: Arc<EncodePushRouter>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum EncoderLifecycleState {
    Pending = 0,
    Active = 1,
    Unavailable = 2,
}

impl EncoderLifecycleState {
    fn load(value: u8) -> Self {
        match value {
            0 => Self::Pending,
            1 => Self::Active,
            2 => Self::Unavailable,
            value => panic!("invalid encoder lifecycle state: {value}"),
        }
    }
}

/// Forward-only operator that optionally runs a multimodal Encode worker.
///
/// The router is present on every token pipeline but remains a passthrough
/// until discovery supplies an Encode endpoint for the same model namespace.
/// Encode workers are selected round-robin independently of the downstream
/// token router mode; they do not participate in KV-aware routing.
pub struct EncoderRouter {
    binding: ArcSwapOption<EncoderBinding>,
    target: Mutex<Option<WorkerSetTargetId>>,
    target_tx: Option<watch::Sender<Option<WorkerSetTarget>>>,
    cancel_token: CancellationToken,
    lifecycle: AtomicU8,
    needs_encoder: AtomicBool,
    model_name: String,
    namespace: String,
    router_mode: RouterMode,
}

impl Drop for EncoderRouter {
    fn drop(&mut self) {
        self.cancel_token.cancel();
    }
}

impl EncoderRouter {
    pub fn inspect_target(&self, inspect: &dyn Fn(RouterTargetState<'_>) -> bool) -> bool {
        let current_target = self.target.lock();
        if current_target.is_none() {
            return inspect(RouterTargetState::Absent);
        }
        // Activation and target changes publish under the same lock.
        if self.lifecycle_state() != EncoderLifecycleState::Active {
            return inspect(RouterTargetState::Pending);
        }
        match &self.target_tx {
            Some(target_tx) => inspect(RouterTargetState::Active(target_tx.borrow().as_ref())),
            None => inspect(RouterTargetState::Active(None)),
        }
    }

    /// Returns `None` when this router does not target the group, and an empty
    /// set when it targets the endpoint but its binding is not yet available.
    pub fn available_worker_ids_for(
        &self,
        group_id: &str,
        endpoint: &EndpointId,
    ) -> Option<std::collections::HashSet<u64>> {
        // Target changes and activation publish binding/lifecycle under this same lock.
        let target_id = self.target.lock();
        let binding = self.binding.load();
        let binding_matches = binding.as_ref().is_some_and(|binding| {
            &binding.router.client.endpoint.id() == endpoint
                && binding.target_id.matches_group(group_id, endpoint)
        });
        let target_matches = self.target_tx.as_ref().map(|target_tx| {
            target_tx.borrow().as_ref().is_some_and(|target| {
                &target.endpoint().id() == endpoint
                    && target_id
                        .as_ref()
                        .is_some_and(|id| id.matches_group(group_id, endpoint))
            })
        });
        if !target_matches.unwrap_or(binding_matches) {
            return None;
        }
        Some(
            if self.cancel_token.is_cancelled()
                || self.lifecycle_state() != EncoderLifecycleState::Active
            {
                std::collections::HashSet::new()
            } else {
                binding
                    .as_ref()
                    .filter(|binding| {
                        &binding.router.client.endpoint.id() == endpoint
                            && binding.target_id.matches_group(group_id, endpoint)
                    })
                    .map(|binding| {
                        binding
                            .router
                            .client
                            .available_instance_ids()
                            .map(|ids| ids.as_ref().clone())
                            .unwrap_or_default()
                    })
                    .unwrap_or_default()
            },
        )
    }

    /// Create a permanently-disabled passthrough router.
    pub fn disabled() -> Arc<Self> {
        Arc::new(Self {
            binding: ArcSwapOption::empty(),
            target: Mutex::new(None),
            target_tx: None,
            cancel_token: CancellationToken::new(),
            lifecycle: AtomicU8::new(EncoderLifecycleState::Pending as u8),
            needs_encoder: AtomicBool::new(false),
            model_name: String::new(),
            namespace: String::new(),
            router_mode: RouterMode::KV,
        })
    }

    /// Create a discovery-driven router with KV query-only semantics.
    pub fn new(model_name: String, namespace: String) -> Arc<Self> {
        Self::new_inner(model_name, namespace, RouterMode::KV, None)
    }

    pub fn new_with_task_guard(
        model_name: String,
        namespace: String,
        router_mode: RouterMode,
        task_guard: dynamo_runtime::engine::EngineContextGuard,
    ) -> Arc<Self> {
        Self::new_inner(model_name, namespace, router_mode, Some(task_guard))
    }

    fn new_inner(
        model_name: String,
        namespace: String,
        router_mode: RouterMode,
        task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
    ) -> Arc<Self> {
        let cancel_token = CancellationToken::new();
        let (target_tx, target_rx) = watch::channel(None);
        let router = Arc::new(Self {
            binding: ArcSwapOption::empty(),
            target: Mutex::new(None),
            target_tx: Some(target_tx),
            cancel_token: cancel_token.clone(),
            lifecycle: AtomicU8::new(EncoderLifecycleState::Pending as u8),
            needs_encoder: AtomicBool::new(false),
            model_name,
            namespace,
            router_mode,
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
    ) -> Result<EncoderBinding> {
        let target_id = target.id();
        let client = target.client(cancel_token).await?;
        let router = EncodePushRouter::from_client_with_options(
            client,
            RouterMode::RoundRobin,
            crate::plugins::push_router_options(),
        )
        .await?;
        Ok(EncoderBinding {
            target_id,
            router: Arc::new(router),
        })
    }

    async fn drive_target(
        router: std::sync::Weak<Self>,
        mut target_rx: watch::Receiver<Option<WorkerSetTarget>>,
        cancel_token: CancellationToken,
    ) {
        loop {
            let target = target_rx.borrow_and_update().clone();
            let Some(target) = target else {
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
            let reuses_binding = router.upgrade().is_some_and(|router| {
                router
                    .binding
                    .load_full()
                    .is_some_and(|binding| binding.target_id == target_id)
                    && router.lifecycle_state() == EncoderLifecycleState::Active
            });
            if reuses_binding {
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
            }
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
                    let current_target = router.target.lock();
                    if current_target.as_ref() != Some(&target_id) {
                        continue;
                    }
                    router.binding.store(Some(Arc::new(binding)));
                    router
                        .lifecycle
                        .store(EncoderLifecycleState::Active as u8, Ordering::Release);
                    drop(current_target);
                    tracing::info!(
                        model = %router.model_name,
                        namespace = %router.namespace,
                        %endpoint_id,
                        "Encoder router target activated"
                    );
                }
                Err(error) => {
                    if router.target.lock().as_ref() != Some(&target_id) {
                        continue;
                    }
                    tracing::error!(
                        %error,
                        model = %router.model_name,
                        namespace = %router.namespace,
                        %endpoint_id,
                        "Failed to activate encoder router target"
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

    fn lifecycle_state(&self) -> EncoderLifecycleState {
        EncoderLifecycleState::load(self.lifecycle.load(Ordering::Acquire))
    }

    pub fn set_needs_encoder(&self, needs_encoder: bool) {
        self.needs_encoder.store(needs_encoder, Ordering::Release);
    }

    pub fn needs_encoder(&self) -> bool {
        self.needs_encoder.load(Ordering::Acquire)
    }

    fn unavailable(&self, message: &str) -> anyhow::Error {
        DynamoError::builder()
            .class(ErrorClass::WorkerUnavailable)
            .message(format!(
                "Required encoder for model {} in namespace {}: {message}",
                self.model_name, self.namespace
            ))
            .build()
            .into()
    }

    /// Update the desired Encode endpoint. Clearing is synchronous so requests
    /// holding an older catalog snapshot stop using a removed endpoint before
    /// the new catalog is published.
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
                .load_full()
                .is_some_and(|binding| Some(&binding.target_id) == target_id.as_ref());
        let lifecycle = if target.is_none() {
            EncoderLifecycleState::Unavailable
        } else if reuses_binding {
            EncoderLifecycleState::Active
        } else {
            self.binding.store(None);
            EncoderLifecycleState::Pending
        };
        self.lifecycle.store(lifecycle as u8, Ordering::Release);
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

    fn should_encode(&self, request: &PreprocessedRequest) -> bool {
        !(request.is_probe
            || (self.router_mode.is_kv_routing()
                && request.get_annotation_value("query_instance_id").is_some()))
            && request.encoder_result.is_none()
            && request.multi_modal_data.as_ref().is_some_and(|media| {
                media.values().any(|items| !items.is_empty())
                    && !media
                        .values()
                        .flatten()
                        .any(|item| matches!(item, MultimodalData::Json(_)))
            })
    }

    async fn consume_encode_stream(
        mut response: ManyOut<Annotated<LLMEngineOutput>>,
        mut cleanup: Option<(&mut EncoderResultCleanup, &str)>,
    ) -> Result<(serde_json::Value, Option<TraceLink>)> {
        let mut terminal = None;
        while let Some(item) = response.next().await {
            if let Some(error) = item.err() {
                return Err(anyhow::anyhow!(error)).context("Encode worker returned an error");
            }
            let Some(output) = item.data else {
                continue;
            };
            if output.finish_reason.is_some() {
                if let Some((cleanup, model)) = cleanup.as_mut() {
                    cleanup.observe(model, &output)?;
                }
                terminal = Some(output);
            }
        }

        let terminal = terminal.context("Encode worker stream ended without a terminal chunk")?;
        let result = terminal
            .encoder_result
            .map(|result| *result)
            .filter(serde_json::Value::is_object)
            .context("Encode worker terminal is missing an object-shaped encoder_result")?;
        Ok((result, terminal.worker_trace_link.map(|link| *link)))
    }
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
    > for EncoderRouter
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let (mut request, mut context) = request.into_parts();
        if !self.should_encode(&request) {
            return next.generate(context.map(|_| request)).await;
        }
        let needs_encoder = self.needs_encoder();
        if self.lifecycle_state() != EncoderLifecycleState::Active {
            if needs_encoder {
                return Err(self.unavailable("no active encoder is available"));
            }
            return next.generate(context.map(|_| request)).await;
        }
        let binding = self.binding.load_full();
        crate::lora_routing::check_stage(&request, dynamo_lora::policy::Stage::Encoder)?;
        let mut encode_request = request.clone();
        if let Some(routing) = &mut encode_request.routing {
            routing.backend_instance_id = None;
            routing.prefill_worker_id = None;
            routing.decode_worker_id = None;
            routing.dp_rank = None;
            routing.prefill_dp_rank = None;
        }
        let encode_context = Context::with_id_and_metadata(
            encode_request,
            context.id().to_string(),
            context.metadata().clone(),
        );
        let excluded_encoders = request
            .migration_state
            .as_ref()
            .map(|state| state.excluded_encoder_worker_ids())
            .unwrap_or_default();
        let mut resolved_worker = None;
        let encode_result = async {
            let binding = binding
                .ok_or_else(|| self.unavailable("encoder binding changed during activation"))?;
            let (route, response) = binding
                .router
                .select_and_dispatch_with_pinned_route_excluding(
                    encode_context,
                    &excluded_encoders,
                    &mut resolved_worker,
                )
                .await
                .map_err(|error| {
                    if error
                        .downcast_ref::<dynamo_runtime::pipeline::NoUntriedInstances>()
                        .is_some()
                        && let Some(exhausted) = request
                            .migration_state
                            .as_ref()
                            .and_then(|state| state.encoder_exhausted_error())
                    {
                        anyhow::Error::new(exhausted)
                    } else {
                        error
                    }
                })?;
            let mut cleanup = EncoderResultCleanup {
                route,
                request: None,
            };
            let (result, link) =
                Self::consume_encode_stream(response, Some((&mut cleanup, &request.model))).await?;
            Ok::<_, anyhow::Error>((result, link, cleanup))
        }
        .await;

        let cleanup = match encode_result {
            Ok((encoder_result, worker_link, cleanup)) => {
                context.insert(
                    ENCODER_RESULT_RELEASE_SUPPORTED,
                    EncoderResultReleaseSupported(cleanup.request.is_some()),
                );
                request.encoder_result = Some(encoder_result);
                request.migration_link = worker_link;
                cleanup
            }
            Err(error) => {
                if let (Some(worker_id), Some(state)) =
                    (resolved_worker, request.migration_state.as_ref())
                {
                    let typed_error = error
                        .chain()
                        .find_map(|cause| cause.downcast_ref::<DynamoError>().cloned());
                    state.record_encoder_failure(worker_id, typed_error);
                }
                if self.needs_encoder() {
                    return Err(error.context("Required encoder hop failed"));
                }
                tracing::error!(
                    %error,
                    model = %self.model_name,
                    namespace = %self.namespace,
                    "Encoder hop failed; falling back to downstream inline encoding"
                );
                context.insert(INLINE_ENCODER_FALLBACK, InlineEncoderFallback);
                return next.generate(context.map(|_| request)).await;
            }
        };
        let mut response = next.generate(context.map(|_| request)).await?;
        let response_context = response.context();
        let stream = async_stream::stream! {
            let mut cleanup = cleanup;
            while cleanup.request.is_some() {
                let Some(item) = response.next().await else {
                    return;
                };
                if item.data.as_ref().is_some_and(|output| {
                    !output.token_ids.is_empty()
                        || matches!(output.finish_reason, Some(FinishReason::EoS | FinishReason::Length | FinishReason::Stop))
                }) {
                    // Tokens or successful completion prove the consumer claimed the handoff.
                    cleanup.request = None;
                }
                if item.err().is_some() || item.data.as_ref().is_some_and(|output| {
                    matches!(output.finish_reason, Some(FinishReason::Error(_) | FinishReason::Cancelled))
                }) {
                    cleanup.release();
                }
                yield item;
            }
            while let Some(item) = response.next().await {
                yield item;
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), response_context))
    }
}

#[cfg(test)]
mod tests {
    mod epd;

    use std::{
        collections::{HashMap, HashSet},
        sync::{Mutex, atomic::AtomicUsize},
        time::Duration,
    };

    use futures::stream;
    use serde_json::json;

    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        discovery::EventTransportKind,
        distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
        engine::{AsyncEngine, AsyncEngineContextProvider},
        pipeline::{Error, ResponseStream, context::Controller, network::Ingress},
        storage::kv,
    };

    use crate::worker_set_target::CommittedWorkerSetTarget;
    use dynamo_frontend_protocols::worker::preprocessor::MultimodalData;
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::model_card::ModelDeploymentCard;

    use super::*;

    fn stream_of(items: Vec<Annotated<LLMEngineOutput>>) -> ManyOut<Annotated<LLMEngineOutput>> {
        ResponseStream::new(
            Box::pin(stream::iter(items)),
            Arc::new(Controller::default()),
        )
    }

    #[derive(Default)]
    struct CaptureEngine {
        request: Mutex<Option<PreprocessedRequest>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for CaptureEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> std::result::Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            self.request
                .lock()
                .unwrap()
                .replace(request.content().clone());
            Ok(ResponseStream::new(
                Box::pin(stream::empty()),
                request.context(),
            ))
        }
    }

    #[test]
    fn opaque_json_skips_the_encoder_even_when_mixed_with_media() {
        let mut request = multimodal_request();
        assert!(EncoderRouter::disabled().should_encode(&request));
        Arc::make_mut(request.multi_modal_data.as_mut().unwrap()).insert(
            "chemistry".into(),
            vec![MultimodalData::Json(serde_json::json!({"atoms":["C"]}))],
        );
        assert!(!EncoderRouter::disabled().should_encode(&request));
    }

    fn multimodal_request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1, 2, 3])
            .multi_modal_data(Some(HashMap::from([(
                "image".to_string(),
                vec![MultimodalData::RawUrl(
                    "data:image/png;base64,cGF5bG9hZA==".to_string(),
                )],
            )])))
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap()
    }

    struct EncodeWorker(u64, Arc<AtomicUsize>);

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for EncodeWorker
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            self.1.fetch_add(1, Ordering::SeqCst);
            let output = LLMEngineOutput::encode_terminal(
                json!({"worker_id": self.0}).as_object().unwrap().clone(),
            );
            Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated::from_data(output)])),
                request.context(),
            ))
        }
    }

    async fn encoded_worker(router: &EncoderRouter) -> Option<u64> {
        let downstream = Arc::new(CaptureEngine::default());
        router
            .generate(SingleIn::new(multimodal_request()), downstream.clone())
            .await
            .unwrap();
        downstream
            .request
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .encoder_result
            .and_then(|result| result["worker_id"].as_u64())
    }

    #[tokio::test]
    async fn committed_encoder_admission_survives_membership_changes_and_endpoint_reuse() {
        // Each request-plane server needs a live runtime for its process-wide
        // accept loop, independent of the surrounding test harness's runtimes.
        const TEST: &str = concat!(
            module_path!(),
            "::committed_encoder_admission_survives_membership_changes_and_endpoint_reuse"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_ROUTING_HOP_TEST", test_name)
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("encoder subprocess must finish within its deadline")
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
        let namespace = format!("encoder-admission-{}", uuid::Uuid::new_v4());
        let mut workers = Vec::new();
        let mut runtimes = Vec::new();
        let encode_calls = Arc::new(AtomicUsize::new(0));
        for _ in 0..3 {
            let drt = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let endpoint = drt
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("encode");
            let worker = endpoint
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(EncodeWorker(
                        drt.connection_id(),
                        encode_calls.clone(),
                    )))
                    .unwrap(),
                )
                .start_with_registration()
                .await
                .unwrap();
            workers.push(worker);
            runtimes.push(drt);
        }
        let drt = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("encode");
        let raw_client = endpoint.client().await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut instances = raw_client.instance_source.as_ref().clone();
            while instances.borrow_and_update().len() != 3 {
                instances.changed().await.unwrap();
            }
        })
        .await
        .expect("all three workers must be visible in raw discovery");
        let ids: Vec<_> = workers
            .iter()
            .map(|worker| worker.instance().id())
            .collect();
        let (admissions, admitted_ids) = watch::channel(vec![ids[0]]);
        let card = Arc::new(ModelDeploymentCard::with_name_only("model"));
        let group_id = endpoint.id().to_string();
        let target = |generation, admitted_ids| {
            WorkerSetTarget::Committed(CommittedWorkerSetTarget {
                endpoint: endpoint.clone(),
                group: endpoint.id().to_string(),
                generation,
                card: card.clone(),
                admitted_ids,
                excludes_images: false,
            })
        };
        let router = EncoderRouter::new("model".into(), namespace);
        router.set_target(Some(target(1, admitted_ids)));
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(worker) = encoded_worker(&router).await {
                    assert_eq!(worker, ids[0]);
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("committed encoder must activate");
        assert_eq!(
            router.available_worker_ids_for(&group_id, &endpoint.id()),
            Some(HashSet::from([ids[0]]))
        );
        assert!(
            router
                .available_worker_ids_for("other-group", &endpoint.id())
                .is_none()
        );
        let calls_before = encode_calls.load(Ordering::SeqCst);
        let downstream = Arc::new(CaptureEngine::default());
        let mut runtime_request = multimodal_request();
        runtime_request
            .routing_mut()
            .runtime_lora
            .lora_resolution_version = Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION);
        let result = router
            .generate(SingleIn::new(runtime_request.clone()), downstream.clone())
            .await;
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("runtime LoRA must not dispatch to an encoder"),
        };
        assert!(dynamo_runtime::error::match_error_chain(
            error.as_ref(),
            &[dynamo_runtime::error::ErrorType::InvalidArgument],
            &[]
        ));
        assert!(
            error
                .to_string()
                .contains("runtime_lora_encoder_unsupported")
        );
        assert_eq!(encode_calls.load(Ordering::SeqCst), calls_before);
        assert!(downstream.request.lock().unwrap().is_none());

        runtime_request.multi_modal_data = None;
        router
            .generate(SingleIn::new(runtime_request), downstream.clone())
            .await
            .unwrap();
        assert_eq!(encode_calls.load(Ordering::SeqCst), calls_before);
        let text_request = downstream.request.lock().unwrap().take().unwrap();
        assert_eq!(
            text_request
                .routing
                .unwrap()
                .runtime_lora
                .lora_resolution_version,
            Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION)
        );
        assert!(text_request.encoder_result.is_none());
        assert_eq!(encoded_worker(&router).await, Some(ids[0]));
        assert_eq!(encode_calls.load(Ordering::SeqCst), calls_before + 1);
        for _ in 0..6 {
            assert_eq!(encoded_worker(&router).await, Some(ids[0]));
        }

        admissions.send_replace(vec![ids[0], ids[1]]);
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut seen = HashSet::new();
            while seen.len() < 2 {
                let worker = encoded_worker(&router).await.unwrap();
                assert!(
                    ids[..2].contains(&worker),
                    "rejected encoder received a request"
                );
                seen.insert(worker);
            }
        })
        .await
        .expect("compatible members must become reachable through the admission channel");

        let retired = router.binding.load_full().unwrap();
        admissions.send_replace(Vec::new());
        drop(admissions);
        router.set_target(None);
        assert!(
            router
                .available_worker_ids_for(&group_id, &endpoint.id())
                .is_none()
        );
        let (_successor_admissions, successor_ids) = watch::channel(vec![ids[2]]);
        router.set_target(Some(target(2, successor_ids)));
        assert_eq!(
            router.available_worker_ids_for(&group_id, &endpoint.id()),
            Some(HashSet::new())
        );
        assert!(
            router
                .available_worker_ids_for("other-group", &endpoint.id())
                .is_none()
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(worker) = encoded_worker(&router).await {
                    assert_eq!(worker, ids[2]);
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("same-endpoint successor must activate with its own admission");
        assert_eq!(
            router.available_worker_ids_for(&group_id, &endpoint.id()),
            Some(HashSet::from([ids[2]]))
        );
        for _ in 0..6 {
            assert_eq!(encoded_worker(&router).await, Some(ids[2]));
        }
        assert!(
            tokio::time::timeout(
                Duration::from_secs(5),
                retired
                    .router
                    .generate(SingleIn::new(multimodal_request()),)
            )
            .await
            .expect("retired admission must fail promptly")
            .is_err()
        );

        drop(router);
        for worker in workers {
            worker.shutdown().await.unwrap();
        }
        runtime.shutdown();
    }

    #[tokio::test]
    async fn binding_availability_tracks_local_inhibition_and_cancellation() {
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
        use std::collections::HashSet;

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let endpoint = distributed
            .namespace("encoder-availability")
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let router = EncoderRouter::disabled();
        assert!(
            router
                .available_worker_ids_for("legacy", &endpoint.id())
                .is_none()
        );
        let binding = Arc::new(
            EncoderRouter::build(
                WorkerSetTarget::Legacy(endpoint.clone()),
                CancellationToken::new(),
            )
            .await
            .unwrap(),
        );
        binding
            .router
            .client
            .override_discovered_instances(vec![1, 2]);
        router.binding.store(Some(binding.clone()));
        router
            .lifecycle
            .store(EncoderLifecycleState::Active as u8, Ordering::Release);
        assert_eq!(
            router.available_worker_ids_for("legacy", &endpoint.id()),
            Some(HashSet::from([1, 2]))
        );
        binding.router.client.report_instance_down(1);
        assert_eq!(
            router.available_worker_ids_for("legacy", &endpoint.id()),
            Some(HashSet::from([2]))
        );
        let mut other = endpoint.id();
        other.name = "other".into();
        assert!(router.available_worker_ids_for("legacy", &other).is_none());
        router.cancel_token.cancel();
        assert_eq!(
            router.available_worker_ids_for("legacy", &endpoint.id()),
            Some(HashSet::new())
        );
        runtime.shutdown();
    }

    #[tokio::test]
    async fn binding_availability_waits_for_rebind_publication() {
        use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
        use std::{sync::mpsc, time::Duration};

        let runtime = Runtime::from_current().unwrap();
        let distributed =
            DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
                .await
                .unwrap();
        let component = distributed
            .namespace("encoder-rebind")
            .unwrap()
            .component("workers")
            .unwrap();
        let original = component.endpoint("original");
        let replacement = Arc::new(
            EncoderRouter::build(
                WorkerSetTarget::Legacy(component.endpoint("replacement")),
                CancellationToken::new(),
            )
            .await
            .unwrap(),
        );
        let router = EncoderRouter::disabled();
        let binding = Arc::new(
            EncoderRouter::build(
                WorkerSetTarget::Legacy(original.clone()),
                CancellationToken::new(),
            )
            .await
            .unwrap(),
        );
        binding.router.client.override_discovered_instances(vec![1]);
        router.binding.store(Some(binding));
        router
            .lifecycle
            .store(EncoderLifecycleState::Active as u8, Ordering::Release);
        let mut target = router.target.lock();
        *target = Some(WorkerSetTargetId::Legacy(original.id()));
        let (started_tx, started_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        let reader_router = router.clone();
        let reader = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            result_tx
                .send(reader_router.available_worker_ids_for("legacy", &original.id()))
                .unwrap();
        });
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(
            result_rx.recv_timeout(Duration::from_millis(100)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        *target = Some(replacement.target_id.clone());
        router.binding.store(Some(replacement));
        router
            .lifecycle
            .store(EncoderLifecycleState::Active as u8, Ordering::Release);
        drop(target);
        assert_eq!(
            result_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            None
        );
        reader.join().unwrap();
        runtime.shutdown();
    }

    #[tokio::test]
    async fn pending_activation_does_not_keep_router_alive() {
        let router = EncoderRouter::new("model".into(), "namespace".into());
        let weak = Arc::downgrade(&router);

        drop(router);

        assert!(weak.upgrade().is_none());
    }

    #[tokio::test]
    async fn encoder_failure_falls_back_to_downstream() {
        let router = EncoderRouter::disabled();
        router
            .lifecycle
            .store(EncoderLifecycleState::Active as u8, Ordering::Release);
        let downstream = Arc::new(CaptureEngine::default());
        let next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            downstream.clone();

        let _response = router
            .generate(SingleIn::new(multimodal_request()), next)
            .await
            .expect("encoder failure should fall through to downstream");

        let request = downstream
            .request
            .lock()
            .unwrap()
            .take()
            .expect("downstream must receive the original request");
        assert!(request.encoder_result.is_none());
        assert!(request.multi_modal_data.is_some());
    }

    #[tokio::test]
    async fn consumes_object_shaped_encode_terminal() {
        let output = LLMEngineOutput::encode_terminal(
            json!({"schema_version": 1}).as_object().unwrap().clone(),
        );
        let (result, _) = EncoderRouter::consume_encode_stream(
            stream_of(vec![Annotated::from_data(output)]),
            None,
        )
        .await
        .unwrap();
        assert_eq!(result, json!({"schema_version": 1}));
    }

    #[tokio::test]
    async fn rejects_terminal_without_encoder_result() {
        let result = EncoderRouter::consume_encode_stream(
            stream_of(vec![Annotated::from_data(LLMEngineOutput::stop())]),
            None,
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn required_encoder_excludes_failed_encode_workers_across_migration_retries() {
        use dynamo_runtime::{
            component::Instance,
            error::{ErrorReason, ErrorType},
            pipeline::{AddressedRequest, ManyIn, PushRouterOptions, StreamingDispatch},
        };

        struct CancelFirstEncoder {
            attempts: Mutex<Vec<u64>>,
        }

        #[async_trait]
        impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for CancelFirstEncoder {
            async fn generate(
                &self,
                request: SingleIn<AddressedRequest<PreprocessedRequest>>,
            ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
                let (addressed, context) = request.transfer(());
                let (_, _, instance) = addressed.into_parts();
                let worker_id = instance.expect("selected encoder instance").id();
                let mut attempts = self.attempts.lock().unwrap();
                let attempt = attempts.len();
                attempts.push(worker_id);
                drop(attempts);
                if attempt == 0 {
                    return Err(DynamoError::builder()
                        .error_type(ErrorType::Unavailable)
                        .reason(ErrorReason::new("backend.dispatch_cancelled").unwrap())
                        .message("Generate: CANCELLED")
                        .build()
                        .into());
                }
                let output = LLMEngineOutput::encode_terminal(
                    json!({"schema_version": 1}).as_object().unwrap().clone(),
                );
                Ok(ResponseStream::new(
                    Box::pin(stream::iter([Annotated::from_data(output)])),
                    context.context(),
                ))
            }

            async fn generate_bidirectional(
                &self,
                _instance: Instance,
                _address: String,
                _input: ManyIn<PreprocessedRequest>,
            ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
                unreachable!("unary only")
            }
        }

        struct LinkedEncoder {
            encoder: Arc<EncoderRouter>,
            next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        }

        #[async_trait]
        impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
            for LinkedEncoder
        {
            async fn generate(
                &self,
                request: SingleIn<PreprocessedRequest>,
            ) -> std::result::Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
                self.encoder.generate(request, self.next.clone()).await
            }
        }

        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let make_drt = || async {
            let config = DistributedConfig {
                discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(
                    store.path().to_path_buf(),
                )),
                nats_config: None,
                request_plane: RequestPlaneMode::Tcp,
                response_plane: None,
                event_transport_kind: EventTransportKind::Zmq,
            };
            DistributedRuntime::new(runtime.clone(), config)
                .await
                .unwrap()
        };
        let router_drt = make_drt().await;
        let w1_drt = make_drt().await;
        let w2_drt = make_drt().await;
        let ep = |drt: &DistributedRuntime| {
            drt.namespace("enc-mig-excl".to_string())
                .unwrap()
                .component("encode".to_string())
                .unwrap()
                .endpoint("generate")
        };
        ep(&w1_drt).register_endpoint_instance().await.unwrap();
        ep(&w2_drt).register_endpoint_instance().await.unwrap();
        let client = ep(&router_drt)
            .client_with_inhibited_duration(Duration::from_secs(60))
            .await
            .unwrap();
        let mut avail = client.instance_avail_watcher();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if avail.borrow_and_update().len() == 2 {
                    return;
                }
                avail.changed().await.unwrap();
            }
        })
        .await
        .expect("both encoder workers must become routable");

        let dispatch = Arc::new(CancelFirstEncoder {
            attempts: Mutex::new(Vec::new()),
        });
        let push_router = Arc::new(
            PushRouter::from_client_with_options(
                client.clone(),
                RouterMode::Random,
                PushRouterOptions {
                    dispatch: Some(dispatch.clone()),
                    ..crate::plugins::push_router_options()
                },
            )
            .await
            .unwrap(),
        );
        let encoder = EncoderRouter::new("model".into(), "enc-mig-excl".into());
        encoder.needs_encoder.store(true, Ordering::Release);
        encoder.binding.store(Some(Arc::new(EncoderBinding {
            target_id: WorkerSetTargetId::Legacy(ep(&router_drt).id()),
            router: push_router,
        })));
        encoder
            .lifecycle
            .store(EncoderLifecycleState::Active as u8, Ordering::Release);

        let downstream = Arc::new(CaptureEngine::default());
        let next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            downstream.clone();
        let migration = crate::migration::Migration::new(
            1,
            None,
            "test".to_string(),
            Arc::new(dynamo_metrics::request::Metrics::new()),
        );
        let pipeline: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(LinkedEncoder { encoder, next });

        let _responses: Vec<_> = migration
            .generate(SingleIn::new(multimodal_request()), pipeline)
            .await
            .unwrap()
            .collect()
            .await;

        let attempts = dispatch.attempts.lock().unwrap().clone();
        assert_eq!(attempts.len(), 2);
        assert_ne!(attempts[0], attempts[1]);
        assert_eq!(
            client.instance_ids_avail().len(),
            2,
            "single dispatch cancellation must keep both encoders routable"
        );
        let forwarded = downstream.request.lock().unwrap().take().unwrap();
        assert!(
            forwarded.encoder_result.is_some(),
            "second encoder attempt must supply encoder_result"
        );
        assert!(
            forwarded
                .migration_state
                .as_ref()
                .unwrap()
                .excluded_worker_ids()
                .is_empty(),
            "encoder exclusions must not exclude downstream decode workers"
        );

        runtime.shutdown();
    }
}
