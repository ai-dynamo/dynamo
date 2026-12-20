// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use serde::{Deserialize, Serialize};

use super::{PushRouter, PushRouterOptions, RouterMode};
use crate::{
    DistributedRuntime, Runtime,
    component::{Client, Instance},
    discovery::EndpointInstanceId,
    distributed::DistributedConfig,
    engine::{AsyncEngineContext, Data},
    error::DynamoError,
    pipeline::{
        AddressedRequest, Error, ManyIn, ManyOut, ResponseStream, SingleIn, StreamingDispatch,
        context::Controller,
    },
    protocols::maybe_error::MaybeError,
    routing_policy::{InstanceSelector, ModeSelectors},
};

/// A stand-in for the router-mode plugins, which own and test the real algorithms. It
/// rotates through the instances, or takes the least loaded (first on ties) when it reads
/// load, so these tests exercise transport, occupancy and fallback.
pub(super) struct TestSelector {
    reads_load: bool,
    cursor: AtomicUsize,
}

impl TestSelector {
    pub(super) fn new(reads_load: bool) -> Self {
        Self {
            reads_load,
            cursor: AtomicUsize::new(0),
        }
    }
}

impl InstanceSelector for TestSelector {
    fn reads_active_requests(&self) -> bool {
        self.reads_load
    }

    fn select_instance(
        &self,
        instance_ids: &[u64],
        active_requests: &dyn Fn(u64) -> u64,
        _device_type: &dyn Fn(u64) -> Option<crate::component::DeviceType>,
        preview: bool,
    ) -> Option<u64> {
        if self.reads_load {
            return instance_ids
                .iter()
                .copied()
                .min_by_key(|id| active_requests(*id));
        }
        let cursor = if preview {
            self.cursor.load(Ordering::Relaxed)
        } else {
            self.cursor.fetch_add(1, Ordering::Relaxed)
        };
        instance_ids.get(cursor % instance_ids.len()).copied()
    }
}

pub(super) fn test_selectors() -> ModeSelectors {
    Arc::new(|mode| {
        mode.picks_with_selector().then(|| {
            Arc::new(TestSelector::new(mode.requires_occupancy())) as Arc<dyn InstanceSelector>
        })
    })
}

impl<T, U> PushRouter<T, U>
where
    T: Data + Serialize,
    U: Data + for<'de> Deserialize<'de> + MaybeError,
{
    pub(super) async fn for_test(client: Client, router_mode: RouterMode) -> anyhow::Result<Self> {
        Self::from_client_with_options(
            client,
            router_mode,
            PushRouterOptions {
                selectors: Some(test_selectors()),
                ..PushRouterOptions::default()
            },
        )
        .await
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct TestResponse {
    pub(super) error: Option<DynamoError>,
}

impl MaybeError for TestResponse {
    fn from_err(err: impl std::error::Error + 'static) -> Self {
        Self {
            error: Some(DynamoError::from(
                Box::new(err) as Box<dyn std::error::Error + 'static>
            )),
        }
    }

    fn err(&self) -> Option<DynamoError> {
        self.error.clone()
    }
}

/// A `StreamingDispatch` that records what the router hands the seam, so the
/// test can assert a *caller-supplied* dispatch (not just the default
/// `TransportDispatch`) receives the selected address/instance and the
/// discovery lifecycle events.
#[derive(Default)]
pub(super) struct RecordingDispatch {
    pub(super) unary: Mutex<Vec<(u64, String, Option<u64>)>>,
    pub(super) bidi: Mutex<Vec<(String, u64)>>,
    pub(super) added: Mutex<Vec<u64>>,
    pub(super) removed: Mutex<Vec<u64>>,
}

impl RecordingDispatch {
    pub(super) fn canned_stream() -> ManyOut<TestResponse> {
        let ctx: Arc<dyn AsyncEngineContext> = Arc::new(Controller::default());
        ResponseStream::new(
            Box::pin(tokio_stream::iter(vec![TestResponse { error: None }])),
            ctx,
        )
    }
}

#[async_trait::async_trait]
impl<T> StreamingDispatch<T, TestResponse> for RecordingDispatch
where
    T: Data + Serialize + Into<u64>,
{
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<T>>,
    ) -> Result<ManyOut<TestResponse>, Error> {
        let (addressed, _ctx) = request.transfer(());
        let (payload, address, instance) = addressed.into_parts();
        self.unary
            .lock()
            .unwrap()
            .push((payload.into(), address, instance.map(|i| i.id())));
        Ok(Self::canned_stream())
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        address: String,
        _input: ManyIn<T>,
    ) -> Result<ManyOut<TestResponse>, Error> {
        self.bidi.lock().unwrap().push((address, instance.id()));
        Ok(Self::canned_stream())
    }

    async fn on_instance_removed(&self, id: &EndpointInstanceId) {
        self.removed.lock().unwrap().push(id.instance_id);
    }

    async fn on_instance_added(&self, id: &EndpointInstanceId) {
        self.added.lock().unwrap().push(id.instance_id);
    }
}

pub(super) async fn options_test_client(namespace: &str) -> (Client, Runtime) {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace(namespace.to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("test_endpoint".to_string());
    let client = endpoint.client().await.unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    client.wait_for_instances().await.unwrap();
    (client, rt)
}

pub(super) async fn options_test_client_with_inhibited_duration(
    namespace: &str,
    inhibited_duration: std::time::Duration,
) -> (Client, Runtime) {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace(namespace.to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("test_endpoint".to_string());
    let client = endpoint
        .client_with_inhibited_duration(inhibited_duration)
        .await
        .unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    client.wait_for_routable_instances().await.unwrap();
    (client, rt)
}

/// Poll a predicate until it holds or a short deadline elapses; discovery
/// events reach the watcher's spawned task asynchronously.
pub(super) async fn poll_until(mut pred: impl FnMut() -> bool) -> bool {
    for _ in 0..200 {
        if pred() {
            return true;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    pred()
}
