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
    grpc::service::kserve::{GrpcTuningConfig, KserveTransport},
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
        setup
            .host_system_routes(
                "0.0.0.0",
                config
                    .http_metrics_port()
                    .unwrap_or(DEFAULT_HTTP_METRICS_PORT),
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

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn bad_shadow_tap_config_stops_a_dynamic_frontend_at_startup() {
        let config = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            config.path(),
            "schema_version: 1\ntaps:\n  - {name: t, capture: request, filters: [nope]}\n",
        )
        .unwrap();
        let model = Box::new(
            LocalModelBuilder::default()
                .model_name(Some("bad-taps".to_string()))
                .http_port(0)
                .build()
                .await
                .unwrap(),
        );
        let engine_config = EngineConfig::Dynamic {
            model,
            chat_engine_factory: None,
            prefill_load_estimator: None,
        };
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();

        let started = dynamo_shadow::TEST_CONFIG_PATH.scope(
            Some(config.path().to_path_buf()),
            tokio::time::timeout(Duration::from_secs(5), run(drt, engine_config)),
        );
        let error = started
            .await
            .expect("a bad tap config must stop startup, not leave the server running")
            .expect_err("an unknown filter name is a config error");
        assert!(format!("{error:#}").contains("nope"), "got {error:#}");
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn shadow_tap_config_is_an_error_for_a_text_engine() {
        let config = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            config.path(),
            "schema_version: 1\ntaps:\n  - {name: t, capture: request}\n",
        )
        .unwrap();
        let model = Box::new(
            LocalModelBuilder::default()
                .model_name(Some("text-engine".to_string()))
                .http_port(0)
                .build()
                .await
                .unwrap(),
        );
        let engine_config = EngineConfig::InProcessText {
            engine: make_echo_engine(),
            model,
        };
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();

        let started = dynamo_shadow::TEST_CONFIG_PATH.scope(
            Some(config.path().to_path_buf()),
            tokio::time::timeout(Duration::from_secs(5), run(drt, engine_config)),
        );
        let error = started
            .await
            .expect("a tap config that cannot take effect must stop startup")
            .expect_err("a text engine has no tokenized request to mirror");
        assert!(
            format!("{error:#}").contains("text engine"),
            "got {error:#}"
        );
    }
}
