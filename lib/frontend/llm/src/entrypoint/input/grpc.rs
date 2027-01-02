// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use async_trait::async_trait;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::local_model::LocalModel;
use dynamo_runtime::DistributedRuntime;

use crate::{
    entrypoint::EngineConfig,
    frontend_input::{
        FrontendInput, FrontendRouteExtension, InProcessModelName, InputHost, InputSetup,
        run_frontend_input,
    },
    grpc::service::kserve::{
        GrpcTuningConfig, KserveTransport, has_kserve_ready_model, model_readiness_for_metrics,
    },
};

/// The port the system routes are served on when `--grpc-metrics-port` is unset.
const DEFAULT_HTTP_METRICS_PORT: u16 = 8788;

/// Build and run a KServe gRPC service.
pub async fn run(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
) -> anyhow::Result<()> {
    run_with_options(
        distributed_runtime,
        engine_config,
        RouterPlugins::default(),
        Vec::new(),
    )
    .await
}

pub(crate) async fn run_with_options(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
    plugins: RouterPlugins,
    route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    run_frontend_input(
        GrpcInput,
        distributed_runtime,
        engine_config,
        plugins,
        route_extensions,
    )
    .await
}

/// The KServe gRPC server as a frontend input.
struct GrpcInput;

#[async_trait]
impl FrontendInput for GrpcInput {
    fn name(&self) -> &'static str {
        "grpc"
    }

    fn configure(&self, config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
        anyhow::ensure!(
            !dynamo_runtime::config::env_is_truthy("DYN_ENABLE_RL"),
            "RL worker discovery is not supported by the KServe gRPC frontend"
        );
        let template = config.request_template();
        setup.model_readiness = Some(model_readiness_for_metrics(template.as_ref()));
        setup
            .host_system_routes(
                "0.0.0.0",
                config
                    .http_metrics_port()
                    .unwrap_or(DEFAULT_HTTP_METRICS_PORT),
                move |manager| {
                    has_kserve_ready_model(&manager.catalog_snapshot(), template.as_ref())
                },
            )
            .in_process_model_name(InProcessModelName::Service)
            .disable_rl_worker_discovery();
        Ok(())
    }

    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
        let transport = KserveTransport::new(
            &host.frontend(),
            "0.0.0.0".to_string(),
            host.config().http_port(),
            host.config().request_template(),
            GrpcTuningConfig::from_env(),
        );
        transport.run(host.lifecycle().shutdown_token()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_discovery::engines::make_echo_engine;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};
    use std::time::Duration;

    #[tokio::test]
    async fn hosted_kserve_metrics_exclude_chat_only_readiness() {
        use crate::frontend_input::{FrontendCore, FrontendCoreConfig};
        use axum::{body::Body, http::Request};
        use dynamo_discovery::engines::StreamingEngineAdapter;
        use http_body_util::BodyExt;
        use std::sync::Arc;
        use tower::ServiceExt;

        let config = LocalModelBuilder::default()
            .model_name(Some("test".to_string()))
            .build()
            .await
            .unwrap();
        let mut setup = InputSetup::default();
        GrpcInput.configure(&config, &mut setup).unwrap();
        let core = FrontendCore::new(FrontendCoreConfig {
            model_readiness: setup.model_readiness,
            ..Default::default()
        })
        .unwrap();
        let engine = Arc::new(StreamingEngineAdapter::new(make_echo_engine()));
        core.catalog()
            .add_chat_completions_model("chat-only", "chat", engine.clone())
            .unwrap();
        core.catalog()
            .add_completions_model("completions", "completions", engine)
            .unwrap();

        let response = core
            .handle()
            .build_system_routes(&[])
            .unwrap()
            .router
            .with_state::<()>(Arc::new(|| false))
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert!(response.status().is_success());
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let body = std::str::from_utf8(&body).unwrap();
        for (model, ready) in [("chat-only", 0), ("completions", 1)] {
            let sample = format!("dynamo_frontend_model_ready{{model=\"{model}\"}} {ready}");
            assert!(body.lines().any(|line| line == sample), "missing {sample}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn metrics_bind_failure_shuts_down_dynamic_and_in_process_runtimes() {
        for dynamic in [true, false] {
            let occupied = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let model = Box::new(
                LocalModelBuilder::default()
                    .model_name(Some("bind-failure".to_string()))
                    .http_port(0)
                    .http_metrics_port(Some(occupied.local_addr().unwrap().port()))
                    .build()
                    .await
                    .unwrap(),
            );
            let engine_config = if dynamic {
                EngineConfig::Dynamic {
                    model,
                    chat_engine_factory: None,
                    prefill_load_estimator: None,
                }
            } else {
                EngineConfig::InProcessText {
                    engine: make_echo_engine(),
                    model,
                }
            };
            let drt = DistributedRuntime::new(
                Runtime::from_current().unwrap(),
                DistributedConfig::process_local(),
            )
            .await
            .unwrap();
            let shutdown = drt.primary_token();

            let error = tokio::time::timeout(Duration::from_secs(5), run(drt, engine_config))
                .await
                .expect("gRPC run must return after a metrics-port bind failure")
                .expect_err("the occupied metrics port must prevent server startup");
            assert!(
                error.to_string().contains("already in use"),
                "expected a metrics bind error (dynamic={dynamic}), got {error:#}"
            );
            tokio::time::timeout(Duration::from_secs(5), shutdown.cancelled())
                .await
                .expect("metrics bind failure must initiate runtime shutdown");
        }
    }
}
