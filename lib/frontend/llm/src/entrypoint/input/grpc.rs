// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use dynamo_discovery::EngineRequirements;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::request_template::RequestTemplate;
use dynamo_runtime::DistributedRuntime;

use crate::{
    entrypoint::{
        EngineConfig,
        ingress::{
            FrontendRouteExtension, IngressContext, IngressModelName, IngressRequirements,
            IngressSystemRoutes, IngressTransport, run_ingress_with_plugins,
        },
    },
    grpc::service::kserve::{GrpcTuningConfig, KserveTransport, has_kserve_ready_model},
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
    let model = engine_config.local_model();
    let input = GrpcInput {
        port: model.http_port(),
        metrics_port: model
            .http_metrics_port()
            .unwrap_or(DEFAULT_HTTP_METRICS_PORT),
        request_template: model.request_template(),
    };
    run_ingress_with_plugins(
        input,
        distributed_runtime,
        engine_config,
        None,
        plugins,
        route_extensions,
    )
    .await
}

/// The KServe gRPC server as a frontend input.
struct GrpcInput {
    port: u16,
    metrics_port: u16,
    request_template: Option<RequestTemplate>,
}

impl IngressTransport for GrpcInput {
    fn name(&self) -> &'static str {
        "grpc"
    }

    fn requirements(&self) -> anyhow::Result<IngressRequirements> {
        anyhow::ensure!(
            !dynamo_runtime::config::env_is_truthy("DYN_ENABLE_RL"),
            "RL worker discovery is not supported by the KServe gRPC frontend"
        );
        let template = self.request_template.clone();
        let mut requirements = IngressRequirements::new(EngineRequirements::standard());
        requirements.system_routes = IngressSystemRoutes::HostServed {
            address: ([0, 0, 0, 0], self.metrics_port).into(),
            readiness: Some(Arc::new(move |view| {
                has_kserve_ready_model(view.0, template.as_ref())
            })),
        };
        requirements.model_name = IngressModelName::Service;
        requirements.enable_rl_worker_discovery = false;
        requirements.enable_chat_engine_factory = false;
        Ok(requirements)
    }

    async fn run(self, context: IngressContext) -> anyhow::Result<()> {
        let frontend = context.frontend();
        let transport = KserveTransport::new(
            frontend,
            "0.0.0.0".to_string(),
            self.port,
            self.request_template,
            GrpcTuningConfig::from_env(),
        );
        transport.run(frontend.lifecycle().shutdown_token()).await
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
