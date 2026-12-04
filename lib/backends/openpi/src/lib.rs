// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct WebSocket transport for OpenPI action policies.

mod engine;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context as _, ensure};
use dynamo_backend_common::direct::{
    DirectEngineLifecycle, DirectEngineSpec, ProbeError, supervise_direct_engine,
};
use dynamo_frontend_protocols::types::{ActionFrame, ActionResponse};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::model_type::{ModelInput, ModelType};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::component::Instance;
use dynamo_runtime::discovery::DiscoveryInstance;
use dynamo_runtime::engine::{AsyncEngine, async_trait};
use dynamo_runtime::error::{DynamoError, ErrorType};
use dynamo_runtime::pipeline::{AddressedRequest, ManyIn, ManyOut, SingleIn, StreamingDispatch};
use tracing::Instrument;
use url::Url;

use engine::DirectOpenPiEngine;

fn error(kind: ErrorType, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(kind)
        .message(message)
        .build()
}

struct ActionDispatch(HashMap<u64, Arc<DirectOpenPiEngine>>);

struct OpenPiReplica {
    engine: Arc<DirectOpenPiEngine>,
    records: [DiscoveryInstance; 2],
}

#[async_trait]
impl DirectEngineLifecycle for OpenPiReplica {
    type Serving = ();

    async fn start(&self) -> Result<((), [DiscoveryInstance; 2]), ProbeError> {
        self.engine.probe().await.map_err(ProbeError::NotServing)?;
        self.engine.ready.store(true, Ordering::Relaxed);
        Ok(((), self.records.clone()))
    }

    async fn engine_lost(&self, _: &()) -> DynamoError {
        self.engine.engine_lost().await
    }

    async fn cleanup(&self, _: ()) {
        self.engine.ready.store(false, Ordering::Relaxed);
    }
}

type Responses = ManyOut<ActionResponse>;

#[async_trait]
impl StreamingDispatch<ActionFrame, ActionResponse> for ActionDispatch {
    async fn generate(
        &self,
        _: SingleIn<AddressedRequest<ActionFrame>>,
    ) -> anyhow::Result<Responses> {
        Err(error(
            ErrorType::InvalidArgument,
            "OpenPI requires a bidirectional action stream",
        )
        .into())
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        _: String,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<Responses> {
        self.0
            .get(&instance.id())
            .filter(|engine| engine.ready.load(Ordering::Relaxed))
            .ok_or_else(|| error(ErrorType::WorkerUnavailable, "OpenPI engine is not serving"))?
            .generate(input)
            .await
    }
}

/// Publish the configured replicas as one action policy. OpenPI provides server-first
/// metadata on each client connection and has no model discovery RPC.
pub async fn serve_direct(
    drt: &DistributedRuntime,
    namespace: String,
    model_name: &str,
    urls: Vec<String>,
) -> anyhow::Result<()> {
    ensure!(
        drt.discovery_is_process_local(),
        "OpenPI direct mode requires in-process discovery"
    );
    ensure!(
        !urls.is_empty(),
        "OpenPI direct mode requires an --engine-url"
    );
    let mut card = ModelDeploymentCard::with_name_only(model_name);
    card.worker_type = Some(WorkerType::Aggregated);
    card.model_input = ModelInput::Text;
    card.model_type = ModelType::Actions;
    let mut engines = HashMap::with_capacity(urls.len());
    let mut replicas = Vec::with_capacity(urls.len());
    for value in urls {
        let url = Url::parse(&value).context("invalid OpenPI --engine-url")?;
        ensure!(
            matches!(url.scheme(), "ws" | "wss")
                && url.has_host()
                && url.username().is_empty()
                && url.password().is_none()
                && url.fragment().is_none(),
            "OpenPI --engine-url must be a ws:// or wss:// URL without credentials or a fragment"
        );
        // URL paths (including trailing slashes) and queries select the policy route.
        let id = dynamo_runtime::discovery::hash_pod_name(url.as_str());
        let engine = Arc::new(DirectOpenPiEngine::new(&url)?);
        ensure!(
            engines.insert(id, engine.clone()).is_none(),
            "OpenPI engine URL is listed twice"
        );
        let spec = DirectEngineSpec { url: url.into() };
        let (endpoint, model) = spec.discovery_records(
            id,
            namespace.clone(),
            "openpi".into(),
            "generate".into(),
            &card,
        )?;
        replicas.push((
            spec,
            OpenPiReplica {
                engine,
                records: [endpoint, model],
            },
        ));
    }
    drt.register_direct_dispatch::<ActionFrame, ActionResponse>(Arc::new(ActionDispatch(engines)))?;
    let drain = dynamo_runtime::config::http_graceful_shutdown_timeout();
    for (spec, replica) in replicas {
        tokio::spawn(supervise_direct_engine(drt.clone(), spec, replica, drain).in_current_span());
    }
    Ok(())
}
