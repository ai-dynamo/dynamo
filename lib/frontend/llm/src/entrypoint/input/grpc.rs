// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    entrypoint::{EngineConfig, input::common},
    grpc::service::kserve,
};
use dynamo_discovery::{ModelManager, ModelWatcher, engines::StreamingEngineAdapter};
use dynamo_frontend_protocols::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_metrics::request::Metrics;
use dynamo_model_card::{
    local_model::{NativeParserOverrides, runtime_config::TokenizerBackend},
    router_config::RouterConfig,
};
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::namespace::NamespaceFilter;

/// Build and run an KServe gRPC service
pub async fn run(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
) -> anyhow::Result<()> {
    // A dynamic engine builds its pipelines in the background watcher, where a
    // bad tap config would leave models unregistered behind a running server.
    super::reject_shadow_taps_for_text_engine(&engine_config)?;
    dynamo_shadow::taps(&distributed_runtime).await?;

    let router_config = engine_config.local_model().router_config();
    dynamo_router_host::plugins::RouterPluginBuilder::default()
        .validate_config(&router_config.kv_router_config)?;
    dynamo_router_host::check_hint_policies_route_on_kv_path(
        router_config.router_mode,
        &router_config.kv_router_config,
        &dynamo_router_host::EVERY_ROLE,
    )?;

    let mut grpc_service_builder = kserve::KserveService::builder()
        .port(engine_config.local_model().http_port()) // [WIP] generalize port..
        .metrics_prefix(engine_config.local_model().metrics_prefix())
        .http_cancel_token(Some(distributed_runtime.primary_token()))
        .runtime(Some(distributed_runtime.clone()))
        .namespace(engine_config.local_model().namespace().map(str::to_owned))
        .with_request_template(engine_config.local_model().request_template());

    // Set HTTP metrics port if provided (for parallel test execution)
    if let Some(http_metrics_port) = engine_config.local_model().http_metrics_port() {
        grpc_service_builder = grpc_service_builder.http_metrics_port(http_metrics_port);
    }

    let grpc_service = match engine_config {
        EngineConfig::Dynamic {
            ref model,
            ref prefill_load_estimator,
            ..
        } => {
            let grpc_service = grpc_service_builder.build()?;
            let router_config = model.router_config();
            let migration_limit = model.migration_limit();
            let migration_max_seq_len = model.migration_max_seq_len();
            // Listen for models registering themselves, add them to gRPC service
            let namespace_filter = NamespaceFilter::from_namespace_and_prefix(
                model.namespace(),
                model.namespace_prefix(),
            );
            let local_model_path =
                (!model.path().as_os_str().is_empty()).then(|| model.path().to_path_buf());
            run_watcher(
                distributed_runtime.clone(),
                grpc_service.state().manager_clone(),
                router_config.clone(),
                migration_limit,
                migration_max_seq_len,
                namespace_filter,
                prefill_load_estimator.clone(),
                local_model_path,
                model.metrics_prefix(),
                model.runtime_config().tokenizer_backend,
                model.runtime_config().tokenizer_fallback_enabled,
                model.native_parser_overrides().clone(),
            )
            .await?;
            grpc_service
        }
        EngineConfig::InProcessText { engine, model, .. } => {
            let grpc_service = grpc_service_builder.build()?;
            let engine = Arc::new(StreamingEngineAdapter::new(engine));
            let manager = grpc_service.model_manager();
            let checksum = model.card().mdcsum();
            manager.add_completions_model(model.service_name(), checksum, engine.clone())?;
            manager.add_chat_completions_model(model.service_name(), checksum, engine)?;
            grpc_service
        }
        EngineConfig::InProcessTokens {
            engine: inner_engine,
            model,
            ..
        } => {
            let grpc_service = grpc_service_builder.build()?;
            let manager = grpc_service.model_manager();
            let checksum = model.card().mdcsum();

            let tokenizer = model.card().tokenizer()?;
            let chat_pipeline = common::build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(
                model.card(),
                inner_engine.clone(),
                tokenizer.clone(),
                dynamo_shadow::taps(&distributed_runtime).await?,
            )
            .await?;
            manager.add_chat_completions_model(model.service_name(), checksum, chat_pipeline)?;

            let cmpl_pipeline = common::build_completions_pipeline(
                model.card(),
                inner_engine,
                tokenizer,
                dynamo_shadow::taps(&distributed_runtime).await?,
            )?;
            manager.add_completions_model(model.service_name(), checksum, cmpl_pipeline)?;
            grpc_service
        }
    };

    // Run both HTTP (for metrics) and gRPC servers concurrently
    let http_service = grpc_service.http_service().clone();
    let _graceful_task = distributed_runtime.register_graceful_task();
    let shutdown_token = distributed_runtime.child_token();

    // Wait for both servers to complete, propagating the first error if any occurs
    // Both tasks should run indefinitely until cancelled by the shutdown token
    let join_result = tokio::try_join!(
        grpc_service.run(shutdown_token.clone()),
        http_service.run(shutdown_token)
    );

    // Initiate runtime shutdown if either server exits, including bind
    // failures, for both discovery-backed and in-process engines.
    distributed_runtime.shutdown();

    join_result?;
    Ok(())
}

/// Spawns a task that watches for new models in store,
/// and registers them with the ModelManager so that the HTTP service can use them.
#[allow(clippy::too_many_arguments)]
async fn run_watcher(
    runtime: DistributedRuntime,
    model_manager: Arc<ModelManager>,
    router_config: RouterConfig,
    migration_limit: u32,
    migration_max_seq_len: Option<u32>,
    namespace_filter: NamespaceFilter,
    prefill_load_estimator: Option<Arc<dyn dynamo_scheduler::host::PrefillLoadEstimator>>,
    local_model_path: Option<PathBuf>,
    metrics_prefix: Option<String>,
    tokenizer_backend: Option<TokenizerBackend>,
    tokenizer_fallback_enabled: Option<bool>,
    native_parser_overrides: NativeParserOverrides,
) -> anyhow::Result<()> {
    // Start the LoRA allocation controller when LoRA serving is enabled (mirrors http.rs;
    // additionally gated on DYN_LORA_ALLOCATION_ENABLED inside start_lora_controller). Without
    // this, gRPC LoRA deployments would never get dynamic placement (N3).
    if dynamo_lora::lora_serving_enabled() {
        let _controller_handle = model_manager.start_lora_controller(runtime.primary_token());
    }

    // Create metrics for migration tracking (not exposed via /metrics in gRPC mode)
    let metrics = Arc::new(Metrics::new_with_prefix(metrics_prefix));
    let mut watch_obj = ModelWatcher::new(
        runtime.clone(),
        model_manager,
        router_config,
        migration_limit,
        migration_max_seq_len,
        None,
        prefill_load_estimator,
        metrics,
    );
    watch_obj.set_local_model_path(local_model_path);
    watch_obj.set_tokenizer_backend(tokenizer_backend);
    watch_obj.set_tokenizer_fallback_enabled(tokenizer_fallback_enabled);
    watch_obj.set_native_parser_overrides(native_parser_overrides);
    tracing::debug!("Waiting for remote model");
    let discovery = runtime.discovery();
    let discovery_stream = discovery
        .list_and_watch(
            namespace_filter.model_query(),
            Some(runtime.primary_token()),
        )
        .await?;

    // [gluo NOTE] This is different from http::run_watcher where it alters the HTTP service
    // endpoint being exposed, gRPC doesn't have the same concept as the KServe service
    // only has one kind of inference endpoint.

    // Pass the discovery stream to the watcher
    let watch_obj = Arc::new(watch_obj);
    let _watcher_task = tokio::spawn(async move {
        watch_obj.watch(discovery_stream, namespace_filter).await;
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_discovery::engines::make_echo_engine;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};
    use std::time::Duration;

    #[tokio::test]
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
