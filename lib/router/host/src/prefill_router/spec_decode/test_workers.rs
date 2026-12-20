// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process workers for the speculative-decoding routing tests, each behind a round-robin
//! routing host of one worker, and the helpers both topologies' tests share.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::Result;
use dynamo_admission::RequestClassifierRuntime;
use dynamo_frontend_protocols::{
    request_state::migration::MigrationState,
    worker::llm_backend::{LLMEngineOutput, PreprocessedRequest},
};
use dynamo_kv_router::{config::KvRouterConfig, plugins::request_classifier::RequestClassifier};
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::{Client, Endpoint, Instance},
    distributed::DistributedConfig,
    error::{BackendError, DynamoError, ErrorClass},
    pipeline::{
        AddressedRequest, AsyncEngineContext, AsyncEngineContextProvider, Error, ManyIn, ManyOut,
        ResponseStream, RouterMode, SingleIn, StreamingDispatch, async_trait,
    },
    protocols::{EndpointId, annotated::Annotated, maybe_error::MaybeError},
};
use dynamo_scheduler::host::RoutingConstraints;
use dynamo_state_sync::{
    load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext},
    runtime_configs::RuntimeConfigWatch,
};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::watch;
use uuid::Uuid;

use crate::{
    KvRouter, LlmDispatch, RoutingHost, SelectionPolicySource,
    prefill_router::{
        PrefillBinding, PrefillEndpointProvider, PrefillKvRouterArgs, PrefillWorkerInfo,
        provider::TestEndpointProvider,
    },
    worker_set_target::WorkerSetTargetId,
};

pub(super) const TARGET: &str = "target-model";
pub(super) const DRAFT: &str = "draft-model";

pub(super) const IMAGE_TOKEN: u32 = 99;

pub(super) async fn within<F: Future>(future: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(5), future)
        .await
        .expect("timed out")
}

/// A request one worker got: the leg, its context, the request.
pub(super) type Got = (
    &'static str,
    Arc<dyn AsyncEngineContext>,
    PreprocessedRequest,
);

/// Every worker's record of the requests it got.
#[derive(Clone, Default)]
pub(super) struct Legs(Arc<Mutex<Vec<Got>>>);

impl Legs {
    pub(super) fn record(
        &self,
        leg: &'static str,
        context: Arc<dyn AsyncEngineContext>,
        request: PreprocessedRequest,
    ) {
        self.0.lock().unwrap().push((leg, context, request));
    }

    /// The legs dispatched, in name order: prefills run at once.
    pub(super) fn names(&self) -> Vec<&'static str> {
        let mut names: Vec<_> = self.0.lock().unwrap().iter().map(|got| got.0).collect();
        names.sort();
        names
    }

    pub(super) fn get(&self, leg: &str) -> (Arc<dyn AsyncEngineContext>, PreprocessedRequest) {
        let legs = self.0.lock().unwrap();
        let (_, context, request) = legs
            .iter()
            .find(|got| got.0 == leg)
            .unwrap_or_else(|| panic!("no {leg} leg"));
        (context.clone(), request.clone())
    }

    /// Wait until the context of every leg but `except` is stopped.
    pub(super) async fn stopped_but(&self, except: &[&str]) {
        let contexts: Vec<_> = self
            .0
            .lock()
            .unwrap()
            .iter()
            .filter(|got| !except.contains(&got.0))
            .map(|got| got.1.clone())
            .collect();
        within(async {
            for context in contexts {
                context.stopped().await;
            }
        })
        .await;
    }
}

pub(super) fn tokens(ids: Vec<u32>) -> Annotated<LLMEngineOutput> {
    Annotated::from_data(LLMEngineOutput {
        token_ids: ids,
        ..Default::default()
    })
}

pub(super) fn frame(params: Value) -> Annotated<LLMEngineOutput> {
    Annotated::from_data(LLMEngineOutput {
        disaggregated_params: Some(Box::new(params)),
        ..Default::default()
    })
}

pub(super) fn disconnected(what: &str) -> DynamoError {
    DynamoError::builder()
        .class(ErrorClass::Backend(BackendError::Disconnected))
        .message(format!("{what} disconnected"))
        .build()
}

/// What a prefill worker does.
#[derive(Clone, Copy)]
pub(super) enum Prefill {
    /// One output, then an end.
    Succeed,
    /// An error item.
    Fail,
    /// Nothing until stopped, then an end with no output.
    Hold,
    /// As `Succeed` after this long, or as `Hold` if stopped first.
    After(Duration),
}

struct PrefillWorker {
    leg: &'static str,
    legs: Legs,
    prefill: Prefill,
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for PrefillWorker {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.into_parts();
        let context = context.context();
        self.legs
            .record(self.leg, context.clone(), addressed.into_parts().0);
        let (prefill, stopped) = (self.prefill, context.clone());
        let outputs = async_stream::stream! {
            match prefill {
                Prefill::Succeed => yield frame(json!({})),
                Prefill::Fail => yield Annotated::from_err(disconnected("prefill")),
                Prefill::Hold => stopped.stopped().await,
                Prefill::After(delay) => tokio::select! {
                    _ = tokio::time::sleep(delay) => yield frame(json!({})),
                    _ = stopped.stopped() => {}
                },
            }
        };
        Ok(ResponseStream::new(Box::pin(outputs), context))
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        anyhow::bail!("bidirectional dispatch is unused in these tests")
    }
}

/// An endpoint with one worker registered, and a client that sees it.
async fn endpoint_with_worker() -> (DistributedRuntime, Endpoint, Client) {
    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime, DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = distributed
        .namespace(format!("spec-decode-{}", Uuid::new_v4()))
        .unwrap()
        .component("worker".to_string())
        .unwrap()
        .endpoint("generate");
    endpoint.register_endpoint_instance().await.unwrap();
    let client = endpoint.client().await.unwrap();
    within(async {
        let mut instances = client.instance_source.as_ref().clone();
        while instances.borrow_and_update().is_empty() {
            instances.changed().await.unwrap();
        }
    })
    .await;
    (distributed, endpoint, client)
}

/// A round-robin routing host over one worker that `dispatch` serves.
pub(super) async fn host(
    source: RouterLoadSource,
    dispatch: LlmDispatch,
) -> (EndpointId, Arc<RoutingHost>) {
    let (distributed, endpoint, client) = endpoint_with_worker().await;
    let load_context = RoutingLoadContext::start(
        client.clone(),
        source,
        LoadThresholdHandle::new(Default::default()),
        &distributed.child_token(),
        None,
    )
    .await
    .unwrap();
    let host = RoutingHost::builder(client, RouterMode::RoundRobin)
        .load_context(load_context)
        .dispatch(dispatch)
        .build()
        .await
        .unwrap();
    (endpoint.id(), Arc::new(host))
}

pub(super) async fn prefill_binding(
    leg: &'static str,
    legs: &Legs,
    prefill: Prefill,
) -> Arc<PrefillBinding> {
    let worker = PrefillWorker {
        leg,
        legs: legs.clone(),
        prefill,
    };
    let (endpoint_id, router) = host(RouterLoadSource::Prefill, Arc::new(worker)).await;
    Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(endpoint_id.clone()),
        endpoint_id,
        router,
        prefill_router_mode: RouterMode::RoundRobin,
        encoder_result_requires_prefill: false,
        owns_request_classifier: false,
    })
}

/// A prefill worker behind a KV routing host whose router runs `classifier`, with the classes
/// of `policy_file`: the binding an activated target's prefill hop has when it owns the
/// classifier, and the runtime the classifier runs in.
pub(super) async fn classified_prefill_binding(
    leg: &'static str,
    legs: &Legs,
    prefill: Prefill,
    classifier: Box<dyn RequestClassifier>,
    policy_file: String,
) -> (Arc<PrefillBinding>, Arc<RequestClassifierRuntime>) {
    let (_distributed, endpoint, client) = endpoint_with_worker().await;
    let worker_id = client.instance_source.borrow()[0].id();
    let (_configs, workers) =
        watch::channel(HashMap::from([(worker_id, ModelRuntimeConfig::default())]));
    let config = KvRouterConfig {
        skip_initial_worker_wait: true,
        use_kv_events: false,
        router_track_active_blocks: false,
        router_track_output_blocks: false,
        router_policy_config: Some(policy_file),
        ..Default::default()
    };
    let router = KvRouter::new(
        endpoint.clone(),
        client.clone(),
        workers,
        None,
        16,
        SelectionPolicySource::Registry,
        Some(config),
        None,
        "prefill",
        None,
        0,
        None,
        None,
    )
    .await
    .unwrap();
    router.install_request_classifier(classifier).unwrap();
    let runtime = router.request_classifier_runtime().unwrap();
    let worker: LlmDispatch = Arc::new(PrefillWorker {
        leg,
        legs: legs.clone(),
        prefill,
    });
    let host = RoutingHost::builder(client, RouterMode::KV)
        .kv_router(Arc::new(router))
        .dispatch(worker)
        .build()
        .await
        .unwrap();
    let endpoint_id = endpoint.id();
    let binding = Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(endpoint_id.clone()),
        endpoint_id,
        router: Arc::new(host),
        prefill_router_mode: RouterMode::KV,
        encoder_result_requires_prefill: false,
        owns_request_classifier: true,
    });
    (binding, runtime)
}

/// A test provider whose KV-transfer constraints can differ per worker: those set for a
/// worker, else those `endpoints` holds for its whole endpoint.
#[derive(Default)]
pub(super) struct ZonedProvider {
    pub(super) endpoints: TestEndpointProvider,
    workers: Mutex<HashMap<(EndpointId, u64), RoutingConstraints>>,
    /// Whether every prefill worker advertises that it can stop a prefill at any time.
    cancel_anytime: AtomicBool,
}

impl ZonedProvider {
    pub(super) fn set_worker_kv_transfer(
        &self,
        endpoint: EndpointId,
        worker: u64,
        constraints: RoutingConstraints,
    ) {
        self.workers
            .lock()
            .unwrap()
            .insert((endpoint, worker), constraints);
    }

    pub(super) fn set_cancel_anytime(&self, supported: bool) {
        self.cancel_anytime.store(supported, Ordering::Relaxed);
    }

    fn worker_kv_transfer(&self, endpoint: &EndpointId, worker: u64) -> Option<RoutingConstraints> {
        self.workers
            .lock()
            .unwrap()
            .get(&(endpoint.clone(), worker))
            .cloned()
    }
}

#[async_trait]
impl PrefillEndpointProvider for ZonedProvider {
    async fn get_or_create_runtime_config_watcher(
        &self,
        endpoint: &Endpoint,
    ) -> Result<RuntimeConfigWatch> {
        self.endpoints
            .get_or_create_runtime_config_watcher(endpoint)
            .await
    }

    fn prefill_worker_info(&self, endpoint: &EndpointId, worker: u64) -> Result<PrefillWorkerInfo> {
        let mut info = self.endpoints.prefill_worker_info(endpoint, worker)?;
        if let Some(constraints) = self.worker_kv_transfer(endpoint, worker) {
            info.kv_transfer_constraints = Some(constraints);
        }
        info.supports_cancel_anytime |= self.cancel_anytime.load(Ordering::Relaxed);
        Ok(info)
    }

    fn kv_transfer_constraints(
        &self,
        endpoint: &EndpointId,
        worker: u64,
    ) -> Result<Option<RoutingConstraints>> {
        match self.worker_kv_transfer(endpoint, worker) {
            Some(constraints) => Ok(Some(constraints)),
            None => self.endpoints.kv_transfer_constraints(endpoint, worker),
        }
    }

    async fn kv_chooser_for_with_policy_and_client(
        &self,
        args: PrefillKvRouterArgs,
    ) -> Result<Arc<KvRouter>> {
        self.endpoints
            .kv_chooser_for_with_policy_and_client(args)
            .await
    }
}

/// A request as Migration sends it.
pub(super) fn incoming() -> PreprocessedRequest {
    let mut request = PreprocessedRequest::builder()
        .model(TARGET.to_string())
        .token_ids(vec![1, IMAGE_TOKEN, 2])
        .stop_conditions(Default::default())
        .sampling_options(Default::default())
        .output_options(Default::default())
        .build()
        .unwrap();
    request.stop_conditions.max_tokens = Some(16);
    request.migration_state = Some(MigrationState::default());
    request
}

pub(super) async fn token_ids(output: ManyOut<Annotated<LLMEngineOutput>>) -> Vec<Vec<u32>> {
    output
        .map(|item| item.data.expect("an error item").token_ids)
        .collect()
        .await
}

/// The request's failure, before or after its first output: its message, and whether
/// Migration can retry it.
pub(super) async fn failure(result: Result<ManyOut<Annotated<LLMEngineOutput>>>) -> (String, bool) {
    match result {
        Ok(mut output) => {
            let error = output.next().await.unwrap().err().expect("not an error");
            assert!(output.next().await.is_none());
            (error.to_string(), crate::migration::is_migratable(&error))
        }
        Err(error) => (
            format!("{error:#}"),
            crate::migration::is_migratable(error.as_ref()),
        ),
    }
}

/// The reason of the first `DynamoError` in the chain.
pub(super) fn reason(error: &anyhow::Error) -> String {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<DynamoError>())
        .map(|error| error.reason().to_string())
        .unwrap_or_else(|| panic!("no reason: {error:#}"))
}
