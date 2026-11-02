// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_v14 as tonic;

use std::collections::HashSet;
use std::num::NonZeroU32;
use std::sync::Arc;

use async_trait::async_trait;
use dynamo_backend_common::structural_tag::{StructuralTagFlag, resolve_structural_tag};
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig, HttpEndpoint};
use dynamo_backend_common::{
    AsyncEngineContext, DisaggregationMode, DynamoError, GenerateContext, KvEventSource, LLMEngine,
    LLMEngineOutput, LLMEngineOutputExt, ModelInput, RlAdminBaseUrl, WorkerConfig,
};
use dynamo_backend_common::error::cannot_connect;
use dynamo_lora::{LoRADownloader, lora_serving_enabled};
use dynamo_runtime::component::Endpoint;
use futures::stream::BoxStream;
use serde_json::{Map, Value, json};
use tokio::sync::OnceCell;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::client::{self, CONTROL_SERVICE, INFERENCE_SERVICE, VllmClient};
use crate::convert::{
    MooncakeBootstrap, ResponseState, build_generate_request_with_handoff,
    consume_reasoning_parser_args, data_parallel_rank, request_has_multimodal_input,
    require_proto_0_6_controls,
};
use crate::lora::{self, build_downloader, parse_load_lora, parse_lora_name, resolve_source_path};
use crate::model::DiscoveredModel;
use crate::proto as pb;

/// The vLLM KV-transfer connector the engine runs (`--kv-transfer-config`'s
/// `kv_connector`). Connectors disagree on who builds the PD handoff:
/// NixlConnector's prefill terminal response carries the decode-side
/// parameters, while MooncakeConnector's never does, so the engine allocates
/// a per-request transfer_id and publishes the handoff itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
pub enum KvConnector {
    #[default]
    Nixl,
    Mooncake,
}

#[derive(Clone, Debug)]
pub(crate) struct MooncakeSetup {
    /// Host the decode worker uses to reach this pod's bootstrap server.
    pub host: String,
    /// Bootstrap server port, shared with the engine's
    /// VLLM_MOONCAKE_BOOTSTRAP_PORT.
    pub port: u16,
}

pub struct VllmEngine {
    endpoint: GrpcEndpoint,
    model: DiscoveredModel,
    mode: DisaggregationMode,
    transport: GrpcTransportConfig,
    client: OnceCell<VllmClient>,
    runtime_endpoint: OnceCell<Endpoint>,
    lora_downloader: OnceCell<LoRADownloader>,
    is_lora_enabled: bool,
    is_hot_swap_requested: bool,
    lifecycle: lora::LoraLifecycle,
    routing_image_token_id: OnceCell<Option<u32>>,
    cancel: CancellationToken,
    /// Cancelled once vLLM stops serving after `start`, with the reason set first.
    lost: CancellationToken,
    lost_reason: Arc<std::sync::OnceLock<String>>,
    /// vLLM's reasoning parser decides when Dynamo's tool grammars apply, so
    /// they exclude the reasoning phase; set by `from_discovered`.
    engine_gates_reasoning: bool,
    /// Set when a prefill worker runs `--kv-connector MooncakeConnector`.
    mooncake_setup: Option<MooncakeSetup>,
    /// The engine's Mooncake identity, resolved from its local bootstrap
    /// server in `start`.
    mooncake: OnceCell<MooncakeBootstrap>,
}

fn cancelled(state: &ResponseState) -> LLMEngineOutput {
    LLMEngineOutput::cancelled()
        .with_usage(state.completion_usage(state.reported_completion_tokens(), None))
}

/// What [`VllmEngine::connect`] needs beyond what vLLM reports about itself.
#[derive(Clone, Debug)]
pub struct VllmEngineOptions {
    /// vLLM's native gRPC server.
    pub endpoint: GrpcEndpoint,
    pub transport: GrpcTransportConfig,
    /// Controller-routable vLLM HTTP base URL for RL compatibility operations.
    pub http_endpoint: Option<HttpEndpoint>,
    /// Total RL process world size, for vLLM versions that omit it from gRPC
    /// metadata. It includes tensor, pipeline, prefill-context, and data
    /// parallelism.
    pub rl_world_size: Option<NonZeroU32>,
    /// An explicit structural-tag setting. When unset, structural tags are on
    /// for vLLM versions that compile them.
    pub structural_tag: Option<StructuralTagFlag>,
    /// The engine's KV-transfer connector. Only prefill workers behave
    /// differently: Mooncake needs the engine to drive the PD handoff because
    /// vLLM never returns kv_transfer_params.
    pub kv_connector: KvConnector,
    /// Host the decode worker uses to reach this pod's Mooncake bootstrap
    /// server, typically injected from `status.podIP`. Required when a prefill
    /// worker runs `KvConnector::Mooncake`.
    pub mooncake_bootstrap_host: Option<String>,
    /// Mooncake bootstrap server port, shared with the engine's
    /// VLLM_MOONCAKE_BOOTSTRAP_PORT.
    pub mooncake_bootstrap_port: u16,
    /// The caller's worker settings, including its disaggregation role, which
    /// vLLM does not report. [`VllmEngine::connect`] replaces `model_name`
    /// and `served_model_name` with what vLLM reports, sets `model_input` to
    /// `Tokens`, and replaces a disaggregated role's `component` with that
    /// role's and `rl_metadata` with vLLM's (unset unless `enable_rl`). An
    /// encode worker has `enable_kv_routing` off. `structural_tag` comes from
    /// the option above, not from this field.
    pub worker: WorkerConfig,
}

/// vLLM's default VLLM_MOONCAKE_BOOTSTRAP_PORT.
pub const DEFAULT_MOONCAKE_BOOTSTRAP_PORT: u16 = 8998;

impl VllmEngineOptions {
    /// Options for vLLM's gRPC server at `endpoint`, with default transport and
    /// worker settings.
    pub fn new(endpoint: GrpcEndpoint) -> Self {
        Self {
            endpoint,
            transport: GrpcTransportConfig::default(),
            http_endpoint: None,
            rl_world_size: None,
            structural_tag: None,
            kv_connector: KvConnector::Nixl,
            mooncake_bootstrap_host: None,
            mooncake_bootstrap_port: DEFAULT_MOONCAKE_BOOTSTRAP_PORT,
            worker: WorkerConfig::default(),
        }
    }

    /// Reject settings this engine cannot serve, before contacting vLLM.
    pub fn validate(&self) -> Result<(), DynamoError> {
        // Reject a bad transport before runtime connections; the actual
        // engine deadline starts only when discovery starts.
        self.transport.validate()?;
        self.rl_admin_base_url()?;
        Ok(())
    }

    fn rl_admin_base_url(&self) -> Result<Option<RlAdminBaseUrl>, DynamoError> {
        self.http_endpoint
            .as_ref()
            .map(|endpoint| {
                RlAdminBaseUrl::parse(endpoint.as_str()).map_err(|error| {
                    client::invalid_argument(format!(
                        "invalid RL admin endpoint derived from `http_endpoint` (`--vllm-http-endpoint` on the sidecar): {error}"
                    ))
                })
            })
            .transpose()
    }
}

impl VllmEngine {
    pub(crate) fn new(
        endpoint: GrpcEndpoint,
        model: DiscoveredModel,
        mode: DisaggregationMode,
        transport: GrpcTransportConfig,
    ) -> Self {
        Self {
            is_lora_enabled: lora_serving_enabled() && model.supports_lora(),
            is_hot_swap_requested: is_hot_swap_requested(),
            endpoint,
            model,
            mode,
            transport,
            client: OnceCell::new(),
            runtime_endpoint: OnceCell::new(),
            lora_downloader: OnceCell::new(),
            lifecycle: lora::LoraLifecycle::default(),
            routing_image_token_id: OnceCell::new(),
            cancel: CancellationToken::new(),
            lost: CancellationToken::new(),
            lost_reason: Arc::default(),
            engine_gates_reasoning: false,
            mooncake_setup: None,
            mooncake: OnceCell::new(),
        }
    }

    /// Ask vLLM what it serves, then build the engine and the worker
    /// configuration that serves it. Waits for vLLM to answer, up to
    /// `transport.startup_deadline`.
    pub async fn connect(options: VllmEngineOptions) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        let endpoint = &options.endpoint;
        let transport = options.transport;
        let bootstrap_deadline = client::startup_deadline(transport.startup_deadline)?;
        tracing::info!(%endpoint, startup_deadline = ?transport.startup_deadline,
            "Discovering vLLM model metadata");
        let model = bootstrap_discover(endpoint, transport, bootstrap_deadline).await?;
        Self::from_discovered(options, model)
    }

    fn from_discovered(
        options: VllmEngineOptions,
        model: DiscoveredModel,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        let rl_admin_base_url = options.rl_admin_base_url()?;
        let VllmEngineOptions {
            endpoint,
            transport,
            http_endpoint: _,
            rl_world_size,
            structural_tag,
            kv_connector,
            mooncake_bootstrap_host,
            mooncake_bootstrap_port,
            worker,
        } = options;
        let dynamo_reasoning_parser = worker.reasoning_parser.is_some();
        let dynamo_parsers = dynamo_reasoning_parser || worker.tool_call_parser.is_some();
        let proto_version = match model.proto_version() {
            "" => "unreported",
            version => version,
        };
        // vLLM's reasoning parser decides when structured output starts, and
        // needs Dynamo's per-request reasoning gate to decide correctly. Older
        // servers can't receive the gate, and they would reject every request
        // that carries it.
        if dynamo_parsers
            && let Some(parser) = model.reasoning_parser()
            && !model.reports_proto_0_6()
        {
            return Err(client::invalid_argument(format!(
                "vLLM runs reasoning parser `{parser}`, but its gRPC server (vllm-proto {proto_version}) predates 0.6.0 and cannot receive Dynamo's reasoning gate; start vllm-rs with `--reasoning-parser none` or upgrade vLLM"
            )));
        }
        match model.reasoning_parser() {
            None if dynamo_parsers => {
                let advice = if model.reports_proto_0_6() {
                    "start vllm-rs with `--reasoning-parser <name>`, or drop `--reasoning-parser none` so vllm-rs picks the model's parser (its default, `auto`)"
                } else {
                    "upgrade to a vLLM gRPC server that reports vllm-proto 0.6.0 or later and start it with `--reasoning-parser <name>`"
                };
                tracing::warn!(
                    proto_version,
                    "vLLM runs no reasoning parser, so tool and structured-output grammars apply from the first generated token and thinking budgets are rejected. To let the engine gate grammars on reasoning, {advice}"
                );
            }
            // The frontend sends the gate only from its own reasoning parser.
            Some(parser) if !dynamo_reasoning_parser => tracing::warn!(
                parser,
                "vLLM runs a reasoning parser, but Dynamo has none, so per-request thinking settings never reach vLLM. vLLM then guesses from the prompt alone when reasoning ends before it applies tool-call and structured-output grammars, and the guess can be wrong. For models that don't emit think tags, such as Qwen3-Coder, the grammar may never apply and tool calls come back unconstrained. For models whose thinking mode depends on chat-template settings, the grammar can start too early and cut reasoning short. Set `worker.reasoning_parser` (`--dyn-reasoning-parser` on the sidecar) to this model's Dynamo reasoning parser, or, if the model doesn't reason, start vllm-rs with `--reasoning-parser none`"
            ),
            _ => {}
        }
        let rl_world_size = rl_world_size.map(|world_size| world_size.get());
        // vLLM does not report its role, so the caller's is used.
        let mode = worker.disaggregation_mode;
        if mode.is_encode() && !model.supports_multimodal {
            return Err(client::invalid_argument(format!(
                "encode mode requires a multimodal engine; `{}` does not advertise multimodal support",
                model.served_name
            )));
        }
        let rl_metadata = worker
            .enable_rl
            .then(|| model.rl_worker_metadata(rl_admin_base_url, rl_world_size))
            .transpose()?;
        let mut engine = Self::new(endpoint, model.clone(), mode, transport);
        engine.engine_gates_reasoning =
            model.reports_proto_0_6() && model.reasoning_parser().is_some();
        if kv_connector == KvConnector::Nixl && mooncake_bootstrap_host.is_some() {
            tracing::warn!(
                "mooncake_bootstrap_host is ignored without `KvConnector::Mooncake` (`--kv-connector MooncakeConnector`)"
            );
        }
        engine.mooncake_setup = match (kv_connector, mode) {
            (KvConnector::Nixl, _) => None,
            (KvConnector::Mooncake, DisaggregationMode::Prefill) => Some(MooncakeSetup {
                host: mooncake_bootstrap_host
                    .filter(|host| !host.is_empty())
                    .ok_or_else(|| {
                        client::invalid_argument(
                            "MooncakeConnector in prefill mode requires \
                             `mooncake_bootstrap_host` (typically injected from `status.podIP`; \
                             `--mooncake-bootstrap-host` / DYN_VLLM_MOONCAKE_BOOTSTRAP_HOST on the sidecar)",
                        )
                    })?,
                port: mooncake_bootstrap_port,
            }),
            (KvConnector::Mooncake, _) => {
                tracing::warn!(
                    mode = %mode,
                    "`KvConnector::Mooncake` (`--kv-connector MooncakeConnector`) only changes prefill workers; this mode needs no handoff changes"
                );
                None
            }
        };
        // TODO: Remove this version check and default to `true` once the sidecar drops vLLM < 0.33.
        let structural_tag =
            resolve_structural_tag(structural_tag.as_ref(), model.compiles_structural_tags());
        let config = WorkerConfig {
            component: mode.registration_component(&worker.component).to_string(),
            model_name: model.source.clone(),
            served_model_name: Some(model.served_name.clone()),
            model_input: ModelInput::Tokens,
            structural_tag,
            // An encode worker has no KV cache to route on; the other roles
            // keep the caller's setting.
            enable_kv_routing: worker.enable_kv_routing && !mode.is_encode(),
            rl_metadata,
            ..worker
        };
        Ok((engine, config))
    }

    fn started_client(&self) -> Result<&VllmClient, DynamoError> {
        self.client
            .get()
            .ok_or_else(|| client::engine_shutdown("vLLM sidecar is not started"))
    }

    fn ready_endpoint(&self) -> Result<&Endpoint, DynamoError> {
        self.runtime_endpoint
            .get()
            .ok_or_else(|| client::engine_shutdown("vLLM sidecar runtime endpoint is not ready"))
    }

    fn is_lora_enabled(&self) -> bool {
        self.is_lora_enabled
    }

    #[cfg(test)]
    pub(crate) fn with_lora_enabled(mut self, enabled: bool) -> Self {
        self.is_lora_enabled = enabled && self.model.supports_lora();
        self
    }

    #[cfg(test)]
    pub(crate) fn with_hot_swap_requested(mut self, requested: bool) -> Self {
        self.is_hot_swap_requested = requested;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_mooncake_setup(mut self, setup: MooncakeSetup) -> Self {
        self.mooncake_setup = Some(setup);
        self
    }

    async fn native_inventory(&self) -> Result<Vec<pb::LoraAdapter>, DynamoError> {
        let adapters = self
            .started_client()?
            .list_loras()
            .await
            .map_err(client::LoraRpcError::into_dynamo)?;
        crate::lora::validate_inventory(adapters)
    }

    fn rl_updates(&self) -> Vec<String> {
        let Some(capabilities) = self.model.rl_capabilities() else {
            return Vec::new();
        };
        let mut updates = vec!["update_weight_version".to_string()];
        if capabilities.weight_transfer_enabled {
            updates.extend([
                "init_weight_transfer_engine".to_string(),
                "start_weight_update".to_string(),
                "update_weights".to_string(),
                "finish_weight_update".to_string(),
            ]);
            if capabilities.draft_weight_updates_enabled {
                updates.push("start_draft_weight_update".to_string());
            }
        }
        updates
    }

    async fn lora_updates(&self) -> Vec<String> {
        if !self.is_lora_enabled() {
            return Vec::new();
        }
        if let Err(error) = self.reconcile_loaded_loras().await {
            tracing::warn!(
                %error,
                "LoRA restart reconciliation failed; serving the base model without \
                 republished adapters. Reconciliation is retried on the next lifecycle call."
            );
        }
        vec![
            lora::LOAD_LORA.to_string(),
            lora::UNLOAD_LORA.to_string(),
            lora::LIST_LORAS.to_string(),
        ]
    }

    async fn lora_engine_update(&self, update: &str, body: Value) -> Result<Value, DynamoError> {
        let lora_name = body
            .get("lora_name")
            .and_then(Value::as_str)
            .map(str::to_string);
        let result = if !self.is_lora_enabled() {
            Err(client::invalid_argument(
                "LoRA lifecycle is not available: it requires DYN_LORA_ENABLED and a vLLM \
                 server advertising LoRA support with max_loras > 0",
            ))
        } else {
            if let Err(error) = self.reconcile_loaded_loras().await {
                tracing::warn!(%error, "LoRA reconciliation is still failing; continuing with the requested operation");
            }
            match update {
                lora::LOAD_LORA => self.load_lora(&body).await,
                lora::UNLOAD_LORA => self.unload_lora(&body).await,
                lora::LIST_LORAS => self.list_loras().await,
                _ => Err(client::invalid_argument(format!(
                    "unsupported engine update: {update}"
                ))),
            }
        };
        Ok(match result {
            Ok(response) => response,
            Err(error) => json!({
                "status": "error",
                "message": error.to_string(),
                "lora_name": lora_name,
            }),
        })
    }

    async fn reconcile_loaded_loras(&self) -> Result<(), DynamoError> {
        let mut state = self.lifecycle.updates.lock().await;
        if state.is_reconciled {
            return Ok(());
        }
        let endpoint = self.ready_endpoint()?;
        self.unpublish_pending_loras(endpoint, &mut state).await?;
        let adapters = self.native_inventory().await?;
        for adapter in &adapters {
            lora::validate_adapter_name(
                &adapter.lora_name,
                |name| self.model.is_base_model_name(name),
                &adapters,
            )?;
        }
        let mut records = std::collections::BTreeSet::new();
        for adapter in &adapters {
            self.ensure_published(endpoint, adapter, &mut state).await?;
            records.insert(adapter.lora_name.clone());
        }
        state
            .pending_unpublish
            .extend(self.lifecycle.replace_published(records).await);
        self.unpublish_pending_loras(endpoint, &mut state).await?;
        state.is_reconciled = true;
        Ok(())
    }

    async fn load_lora(&self, body: &Value) -> Result<Value, DynamoError> {
        let request = parse_load_lora(body)?;
        let client = self.started_client()?;
        let endpoint = self.ready_endpoint()?;
        let mut state = self.lifecycle.updates.lock().await;
        let is_reconciled = std::mem::replace(&mut state.is_reconciled, false);
        let _guard = self
            .lifecycle
            .adapter_lock(&request.name)
            .await
            .write_owned()
            .await;

        self.unpublish_pending_loras(endpoint, &mut state).await?;
        let loaded = self.native_inventory().await?;
        lora::validate_adapter_name(
            &request.name,
            |name| self.model.is_base_model_name(name),
            &loaded,
        )?;
        let existing = loaded
            .iter()
            .find(|adapter| adapter.lora_name == request.name);

        if let Some(existing) = existing {
            if self.is_hot_swap_requested {
                return Err(client::invalid_argument(format!(
                    "LoRA adapter `{}` is already loaded; hot swap is not supported by the \
                     gRPC backend. Load new weights under a different name.",
                    request.name
                )));
            }
            self.ensure_published(endpoint, existing, &mut state)
                .await?;
            state.is_reconciled = is_reconciled;
            tracing::info!(
                lora_name = %existing.lora_name,
                lora_id = existing.lora_id,
                "LoRA adapter already loaded"
            );
            return Ok(json!({
                "status": "success",
                "message": format!("LoRA adapter '{}' already loaded", existing.lora_name),
                "lora_name": existing.lora_name,
                "lora_id": existing.lora_id,
                "hot_swap": false,
            }));
        }

        if loaded.len() >= self.model.max_loras() as usize {
            return Err(client::invalid_argument(format!(
                "LoRA capacity exceeded: at most {} adapter(s) may be loaded",
                self.model.max_loras()
            )));
        }

        let downloader = self
            .lora_downloader
            .get_or_try_init(|| async { build_downloader() })
            .await?;
        tracing::info!(lora_name = %request.name, uri = %request.uri, "resolving LoRA source");
        let source_path = resolve_source_path(downloader, &request.uri).await?;
        let source_path_arg = source_path.to_string_lossy().to_string();

        let adapter = match client
            .load_lora(request.name.clone(), source_path_arg)
            .await
        {
            Ok(response) => self.expect_adapter(response.adapter, &request.name)?,
            Err(error) if error.is_definitive() => {
                if error.code == tonic::Code::AlreadyExists {
                    let observed = self.find_loaded(&request.name).await?.ok_or_else(|| {
                        client::protocol_error(format!(
                            "LoadLora reported `{}` as already loaded but ListLoras does not \
                             report it",
                            request.name
                        ))
                    })?;
                    self.ensure_published(endpoint, &observed, &mut state)
                        .await?;
                    state.is_reconciled = is_reconciled;
                    return Ok(json!({
                        "status": "success",
                        "message": format!("LoRA adapter '{}' already loaded", observed.lora_name),
                        "lora_name": observed.lora_name,
                        "lora_id": observed.lora_id,
                        "hot_swap": false,
                    }));
                }
                return Err(error.into_dynamo());
            }
            Err(error) => {
                tracing::warn!(%error, lora_name = %request.name, "LoadLora outcome is ambiguous; reconciling");
                match self.find_loaded(&request.name).await? {
                    Some(observed)
                        if std::path::Path::new(&observed.source_path) == source_path =>
                    {
                        observed
                    }
                    Some(observed) => {
                        return Err(client::protocol_error(format!(
                            "LoRA adapter `{}` is loaded from `{}` but this load requested `{}`; \
                             vLLM and Dynamo disagree about adapter state",
                            request.name,
                            observed.source_path,
                            source_path.display()
                        )));
                    }
                    None => return Err(error.into_dynamo()),
                }
            }
        };

        if let Err(error) = self.ensure_published(endpoint, &adapter, &mut state).await {
            tracing::error!(%error, lora_name = %adapter.lora_name, "failed to publish LoRA discovery record; rolling back the native load");
            if let Err(cleanup_error) = self.unpublish_pending_loras(endpoint, &mut state).await {
                tracing::warn!(%cleanup_error, lora_name = %adapter.lora_name, "failed to remove LoRA discovery record during rollback");
            }
            self.rollback_loaded_adapter(client, &adapter).await;
            self.lifecycle.forget(&adapter.lora_name).await;
            return Err(error);
        }
        state.is_reconciled = is_reconciled;

        tracing::info!(lora_name = %adapter.lora_name, lora_id = adapter.lora_id, "loaded LoRA adapter");
        Ok(json!({
            "status": "success",
            "message": format!("LoRA adapter '{}' loaded successfully", adapter.lora_name),
            "lora_name": adapter.lora_name,
            "lora_id": adapter.lora_id,
            "hot_swap": false,
        }))
    }

    async fn unload_lora(&self, body: &Value) -> Result<Value, DynamoError> {
        let lora_name = parse_lora_name(body)?;
        let client = self.started_client()?;
        let endpoint = self.ready_endpoint()?;
        let mut state = self.lifecycle.updates.lock().await;
        let is_reconciled = std::mem::replace(&mut state.is_reconciled, false);
        let _guard = self
            .lifecycle
            .adapter_lock(&lora_name)
            .await
            .write_owned()
            .await;

        let loaded = client
            .list_loras()
            .await
            .map_err(client::LoraRpcError::into_dynamo)?;
        let Some(existing) = loaded
            .iter()
            .find(|adapter| adapter.lora_name == lora_name)
            .cloned()
        else {
            let available: Vec<&str> = loaded
                .iter()
                .map(|adapter| adapter.lora_name.as_str())
                .collect();
            return Err(client::invalid_argument(format!(
                "LoRA adapter '{lora_name}' not found. Available LoRAs: {available:?}"
            )));
        };

        // Stop routing new requests before unloading the adapter.
        let is_published = self.lifecycle.is_published(&lora_name).await;
        state.pending_unpublish.insert(lora_name.clone());
        lora::unpublish_lora_model(endpoint, &lora_name).await?;
        state.pending_unpublish.remove(&lora_name);
        self.lifecycle.forget(&lora_name).await;

        let removed = match client.unload_lora(lora_name.clone()).await {
            Ok(response) => self.expect_adapter(response.adapter, &lora_name)?,
            Err(error) if error.is_definitive() && error.code == tonic::Code::NotFound => {
                existing.clone()
            }
            Err(error) => {
                let is_definitive = error.is_definitive();
                let still_loaded = if is_definitive {
                    Some(existing.clone())
                } else {
                    tracing::warn!(%error, %lora_name, "UnloadLora outcome is ambiguous; reconciling");
                    client
                        .list_loras()
                        .await
                        .map_err(client::LoraRpcError::into_dynamo)?
                        .into_iter()
                        .find(|adapter| adapter.lora_name == lora_name)
                };
                match still_loaded {
                    Some(observed) => {
                        if is_published {
                            self.restore_unloaded_adapter(endpoint, &observed, &mut state)
                                .await;
                        }
                        return Err(error.into_dynamo());
                    }
                    None => existing.clone(),
                }
            }
        };

        state.is_reconciled = is_reconciled;
        tracing::info!(%lora_name, lora_id = removed.lora_id, "unloaded LoRA adapter");
        Ok(json!({
            "status": "success",
            "message": format!("LoRA adapter '{lora_name}' unloaded successfully"),
            "lora_name": lora_name,
            "lora_id": removed.lora_id,
        }))
    }

    async fn list_loras(&self) -> Result<Value, DynamoError> {
        let adapters = self.native_inventory().await?;
        let loras: Map<String, Value> = adapters
            .into_iter()
            .map(|adapter| (adapter.lora_name, json!(adapter.lora_id)))
            .collect();
        Ok(json!({
            "status": "success",
            "count": loras.len(),
            "loras": loras,
        }))
    }

    async fn admit_lora_request(&self, lora_name: &str) -> Result<lora::LoraGuard, DynamoError> {
        if !self.model.supports_lora() {
            return Err(client::invalid_argument(format!(
                "request selected LoRA adapter `{lora_name}` but this vLLM server did not \
                 advertise LoRA support"
            )));
        }
        // Hold admission until vLLM resolves the adapter for the request.
        let guard = self
            .lifecycle
            .adapter_lock(lora_name)
            .await
            .read_owned()
            .await;
        if !self.lifecycle.is_published(lora_name).await {
            return Err(client::invalid_argument(format!(
                "unknown model or LoRA adapter: '{lora_name}'"
            )));
        }
        Ok(guard)
    }

    async fn find_loaded(&self, lora_name: &str) -> Result<Option<pb::LoraAdapter>, DynamoError> {
        Ok(self
            .native_inventory()
            .await?
            .into_iter()
            .find(|adapter| adapter.lora_name == lora_name))
    }

    fn expect_adapter(
        &self,
        adapter: Option<pb::LoraAdapter>,
        lora_name: &str,
    ) -> Result<pb::LoraAdapter, DynamoError> {
        let adapter = adapter.ok_or_else(|| {
            client::protocol_error(format!(
                "vLLM returned no adapter identity for LoRA `{lora_name}`"
            ))
        })?;
        if adapter.lora_name != lora_name {
            return Err(client::protocol_error(format!(
                "vLLM returned adapter `{}` for LoRA `{lora_name}`",
                adapter.lora_name
            )));
        }
        if adapter.lora_id <= 0 {
            return Err(client::protocol_error(format!(
                "vLLM returned a non-positive id {} for LoRA `{lora_name}`",
                adapter.lora_id
            )));
        }
        Ok(adapter)
    }

    async fn ensure_published(
        &self,
        endpoint: &Endpoint,
        adapter: &pb::LoraAdapter,
        state: &mut lora::LoraUpdateState,
    ) -> Result<(), DynamoError> {
        state.pending_unpublish.insert(adapter.lora_name.clone());
        lora::publish_lora_model(endpoint, adapter, self.model.max_loras()).await?;
        state.pending_unpublish.remove(&adapter.lora_name);
        self.lifecycle.mark_published(&adapter.lora_name).await;
        Ok(())
    }

    async fn unpublish_pending_loras(
        &self,
        endpoint: &Endpoint,
        state: &mut lora::LoraUpdateState,
    ) -> Result<(), DynamoError> {
        while let Some(name) = state.pending_unpublish.first().cloned() {
            lora::unpublish_lora_model(endpoint, &name).await?;
            state.pending_unpublish.remove(&name);
            self.lifecycle.forget(&name).await;
        }
        Ok(())
    }

    async fn rollback_loaded_adapter(&self, client: &VllmClient, adapter: &pb::LoraAdapter) {
        match client.unload_lora(adapter.lora_name.clone()).await {
            Ok(_) => tracing::info!(
                lora_name = %adapter.lora_name,
                "rolled back the native LoRA load"
            ),
            Err(error) => tracing::error!(
                %error,
                lora_name = %adapter.lora_name,
                "failed to roll back the native LoRA load; the adapter still occupies GPU capacity"
            ),
        }
    }

    async fn restore_unloaded_adapter(
        &self,
        endpoint: &Endpoint,
        adapter: &pb::LoraAdapter,
        state: &mut lora::LoraUpdateState,
    ) {
        match self.ensure_published(endpoint, adapter, state).await {
            Ok(()) => {
                tracing::info!(
                    lora_name = %adapter.lora_name,
                    "restored the LoRA discovery record after a failed unload"
                );
            }
            Err(error) => tracing::error!(
                %error,
                lora_name = %adapter.lora_name,
                "failed to restore the LoRA discovery record; the adapter is loaded but unroutable"
            ),
        }
    }

    async fn unpublish_all_loras(&self) {
        let mut state = self.lifecycle.updates.lock().await;
        state.is_reconciled = false;
        let Ok(endpoint) = self.ready_endpoint() else {
            return;
        };
        state
            .pending_unpublish
            .extend(self.lifecycle.published_names().await);
        for name in state.pending_unpublish.clone() {
            match lora::unpublish_lora_model(endpoint, &name).await {
                Ok(_) => {
                    state.pending_unpublish.remove(&name);
                    self.lifecycle.forget(&name).await;
                }
                Err(error) => {
                    tracing::warn!(%error, lora_name = %name, "failed to unpublish LoRA discovery record during shutdown");
                }
            }
        }
    }
}

#[async_trait]
impl LLMEngine for VllmEngine {
    async fn start(
        &self,
        _worker_id: u64,
    ) -> Result<dynamo_backend_common::EngineConfig, DynamoError> {
        if self.client.initialized() {
            return Err(client::engine_shutdown("vLLM sidecar has already started"));
        }
        tracing::info!(
            endpoint = %self.endpoint,
            connections = self.transport.connections,
            mode = %self.mode,
            "connecting to vLLM gRPC"
        );
        let startup_deadline = client::startup_deadline(self.transport.startup_deadline)?;
        let client = VllmClient::connect(&self.endpoint, self.transport, startup_deadline).await?;
        client
            .wait_for_services(
                &[CONTROL_SERVICE, INFERENCE_SERVICE],
                startup_deadline,
                self.transport.retry_interval,
            )
            .await?;
        let (model, server) = client.discover(startup_deadline).await?;
        let observed = DiscoveredModel::from_proto(model, server)?;
        self.model.ensure_startup_compatible(&observed)?;
        let mut engine_config = observed.engine_config(!self.mode.is_encode())?;
        if self.engine_gates_reasoning {
            // vLLM applies the tool grammar after reasoning ends, so the
            // frontend must not include a second reasoning phase in it.
            engine_config.runtime_data.insert(
                dynamo_model_card::local_model::runtime_config::TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY.to_string(),
                Value::Bool(true),
            );
        }
        let routing_image_token_id =
            resolve_routing_image_token_id(&observed, startup_deadline).await;
        self.routing_image_token_id
            .set(routing_image_token_id)
            .map_err(|_| client::engine_shutdown("vLLM sidecar has already started"))?;
        let connection_count = client.connection_count();
        let health = client.health_channel();
        self.client
            .set(client)
            .map_err(|_| client::engine_shutdown("vLLM sidecar has already started"))?;
        if let Some(setup) = &self.mooncake_setup {
            let bootstrap = resolve_mooncake_bootstrap(setup, startup_deadline).await?;
            tracing::info!(
                remote_bootstrap_addr = %bootstrap.remote_bootstrap_addr,
                engine_id = %bootstrap.engine_id,
                "Resolved the engine's Mooncake bootstrap identity"
            );
            self.mooncake
                .set(bootstrap)
                .map_err(|_| client::engine_shutdown("vLLM sidecar has already started"))?;
        }
        tracing::info!(
            endpoint = %self.endpoint,
            connections = connection_count,
            model = %observed.source,
            served_model_name = %observed.served_name,
            mode = %self.mode,
            "vLLM gRPC services are ready"
        );
        let (stop, lost) = (self.cancel.child_token(), self.lost.clone());
        let reason = Arc::clone(&self.lost_reason);
        let open_timeout = self.transport.connect_attempt_timeout;
        tokio::spawn(async move {
            tokio::select! {
                _ = stop.cancelled() => {}
                why = client::watch_health(health, open_timeout) => {
                    let _ = reason.set(why);
                    lost.cancel();
                }
            }
        });
        Ok(engine_config)
    }

    async fn generate(
        &self,
        request: dynamo_backend_common::PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        if request_has_multimodal_input(&request) && !self.model.supports_multimodal {
            return Err(client::invalid_argument(format!(
                "model `{}` does not advertise multimodal support",
                self.model.served_name
            )));
        }
        let client = self
            .client
            .get()
            .ok_or_else(|| client::engine_shutdown("vLLM sidecar is not started"))?;
        let request_id = ctx.id().to_string();
        let mut request = request;
        if !self.model.reports_proto_0_6()
            && consume_reasoning_parser_args(&mut request.extra_args)
            && let Some(parser) = self.model.reasoning_parser()
        {
            // Without the settings, vLLM's parser guesses from the prompt where
            // reasoning ends. Nothing reads them when vLLM runs no parser.
            return Err(client::invalid_argument(format!(
                "vLLM runs reasoning parser `{parser}`, but its gRPC server predates vllm-proto 0.6.0 and cannot receive this request's reasoning settings; start vllm-rs with `--reasoning-parser none` or upgrade vLLM"
            )));
        }
        // Fail on the prefill leg too, before it computes KV that decode would
        // reject. Encode never samples.
        let checks_controls = !self.mode.is_encode();
        if checks_controls
            && request.stop_conditions.max_thinking_tokens.is_some()
            && self.model.reports_proto_0_6()
            && self.model.reasoning_parser().is_none()
        {
            // The native gRPC path skips vLLM's frontend check and would
            // otherwise ignore the budget.
            return Err(client::invalid_argument(
                "max_thinking_tokens requires vLLM to run a reasoning parser",
            ));
        }
        let mooncake = if self.mode.is_prefill() {
            self.mooncake.get().map(MooncakeBootstrap::new_handoff)
        } else {
            None
        };
        let mut state = ResponseState::new(&request, self.mode);
        if let Some(handoff) = mooncake.clone() {
            state = state.with_mooncake(handoff);
        }
        let data_parallel_rank = data_parallel_rank(&request, self.mode);
        let mut proto_request =
            build_generate_request_with_handoff(request, request_id, self.mode, mooncake.as_ref())?;
        if checks_controls && !self.model.reports_proto_0_6() {
            require_proto_0_6_controls(&proto_request, self.model.proto_version())?;
        }
        proto_request.model.clone_from(&self.model.served_name);
        if self.model.is_base_model_name(&proto_request.lora_name) {
            // Routers may address the base model by name through the adapter field.
            proto_request.lora_name.clear();
        }
        let submit = async {
            let _admission = if proto_request.lora_name.is_empty() {
                None
            } else {
                Some(self.admit_lora_request(&proto_request.lora_name).await?)
            };
            client
                .generate_stream(proto_request, data_parallel_rank)
                .await
        };
        let defer_request_cancellation = self.mode.is_decode();
        let stopped_ctx = ctx.inner_arc();
        let shutdown = self.cancel.child_token();
        let mut request_cancellation = Box::pin(async move { stopped_ctx.stopped().await });
        let mut shutdown_cancellation = Box::pin(async move { shutdown.cancelled().await });
        let stream = tokio::select! {
            biased;
            _ = shutdown_cancellation.as_mut() => None,
            // Decode must reach vLLM so NIXL can release transferred KV.
            _ = request_cancellation.as_mut(), if !defer_request_cancellation => None,
            result = submit => Some(result?),
        };
        let Some(mut stream) = stream else {
            let output = cancelled(&state);
            return Ok(Box::pin(futures::stream::once(async move { Ok(output) })));
        };

        Ok(Box::pin(async_stream::stream! {
            let mut request_cancelled = false;
            let mut first_token_observed = false;
            loop {
                let message = if request_cancelled {
                    tokio::select! {
                        biased;
                        _ = shutdown_cancellation.as_mut() => None,
                        message = stream.message() => Some(message),
                    }
                } else {
                    tokio::select! {
                        biased;
                        _ = shutdown_cancellation.as_mut() => None,
                        _ = request_cancellation.as_mut() => {
                            if defer_request_cancellation && !first_token_observed {
                                request_cancelled = true;
                                continue;
                            }
                            None
                        }
                        message = stream.message() => Some(message),
                    }
                };

                let Some(message) = message else {
                    yield Ok(cancelled(&state));
                    break;
                };
                match message {
                    Ok(Some(response)) => {
                        let response_has_token = response
                            .outputs
                            .as_ref()
                            .is_some_and(|output| output.num_tokens > 0);
                        let transfer_completed = response.outputs.as_ref().is_some_and(|output| {
                            output.num_tokens > 0 || output.finish_info.is_some()
                        });
                        match state.convert(response) {
                            Ok(Some(output)) => {
                                first_token_observed |= response_has_token;
                                if request_cancelled && transfer_completed {
                                    // Dropping this stream aborts only this request.
                                    if first_token_observed {
                                        ctx.notify_first_token();
                                    }
                                    yield Ok(cancelled(&state));
                                    break;
                                }
                                let terminal = output.finish_reason.is_some();
                                yield Ok(output);
                                if terminal {
                                    break;
                                }
                            }
                            Ok(None) => {}
                            Err(error) if request_cancelled => {
                                tracing::warn!(
                                    %error,
                                    "vLLM response conversion failed after request cancellation"
                                );
                                yield Ok(cancelled(&state));
                                break;
                            }
                            Err(error) => {
                                yield Err(error);
                                break;
                            }
                        }
                    }
                    Ok(None) if request_cancelled => {
                        tracing::warn!(
                            "vLLM GenerateStream ended before transfer completion after request cancellation"
                        );
                        yield Ok(cancelled(&state));
                        break;
                    }
                    Ok(None) => {
                        yield Err(client::stream_incomplete(
                            "vLLM GenerateStream ended before a terminal response",
                        ));
                        break;
                    }
                    Err(status) if request_cancelled => {
                        tracing::warn!(
                            %status,
                            "vLLM GenerateStream failed before transfer completion after request cancellation"
                        );
                        yield Ok(cancelled(&state));
                        break;
                    }
                    Err(status) => {
                        yield Err(client::stream_status_to_dynamo("GenerateStream", status));
                        break;
                    }
                }
            }
        }))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        let Some(client) = self.client.get() else {
            return;
        };
        if let Err(error) = client.abort(ctx.id().to_string()).await {
            // Escaped: the message embeds the engine's gRPC status text, so raw
            // newlines from the peer could forge separate log records.
            tracing::warn!(
                request_id = ctx.id(),
                error = %error.to_string().escape_debug(),
                "vLLM Control.Abort failed"
            );
        }
    }

    async fn supported_controls(&self) -> Result<Vec<String>, DynamoError> {
        let Some(capabilities) = self.model.rl_capabilities() else {
            return Ok(Vec::new());
        };
        let mut controls = vec![
            "pause_generation".to_string(),
            "resume_generation".to_string(),
            "is_paused".to_string(),
            "is_sleeping".to_string(),
            "get_weight_version".to_string(),
        ];
        if capabilities.sleep_mode_enabled {
            controls.extend(["sleep".to_string(), "wake_up".to_string()]);
        }
        Ok(controls)
    }

    fn validate_engine_control(&self, control: &str, body: &Value) -> Result<(), DynamoError> {
        let body = request_object(body)?;
        match control {
            "pause_generation" => {
                pause_mode(body, "pause_generation")?;
                optional_bool(body, "clear_cache")?;
            }
            "sleep" => {
                sleep_level(body)?;
                pause_mode(body, "sleep")?;
            }
            "wake_up" => {
                wake_tags(body)?;
            }
            _ => {}
        }
        Ok(())
    }

    async fn engine_control(&self, control: String, body: Value) -> Result<Value, DynamoError> {
        if !self.supported_controls().await?.contains(&control) {
            return Ok(unsupported("control", &control));
        }
        let body = request_object(&body)?;
        let mut grpc = self.started_client()?.control_client();
        match control.as_str() {
            "pause_generation" => {
                let mode = pause_mode(body, "pause_generation")?;
                let clear_cache = optional_bool(body, "clear_cache")?;
                grpc.pause_generation(crate::proto::PauseGenerationRequest {
                    mode: mode as i32,
                    clear_cache,
                })
                .await
                .map_err(|status| client::status_to_dynamo("PauseGeneration", status))?;
                Ok(json!({"status": "paused"}))
            }
            "resume_generation" => {
                grpc.resume_generation(crate::proto::ResumeGenerationRequest {})
                    .await
                    .map_err(|status| client::status_to_dynamo("ResumeGeneration", status))?;
                let sleeping = if self
                    .model
                    .rl_capabilities()
                    .is_some_and(|capabilities| capabilities.sleep_mode_enabled)
                {
                    grpc_is_sleeping(&mut grpc).await?
                } else {
                    false
                };
                if sleeping {
                    Ok(json!({"status": "resumed", "is_sleeping": true}))
                } else {
                    Ok(json!({"status": "resumed"}))
                }
            }
            "is_paused" => {
                let response = grpc
                    .is_paused(crate::proto::IsPausedRequest {})
                    .await
                    .map_err(|status| client::status_to_dynamo("IsPaused", status))?
                    .into_inner();
                Ok(json!({"is_paused": response.paused}))
            }
            "sleep" => {
                let level = sleep_level(body)?;
                let mode = pause_mode(body, "sleep")?;
                grpc.sleep(crate::proto::SleepRequest {
                    level,
                    mode: mode as i32,
                })
                .await
                .map_err(|status| client::status_to_dynamo("Sleep", status))?;
                Ok(json!({"status": "sleeping"}))
            }
            "wake_up" => {
                let tags = wake_tags(body)?;
                grpc.wake_up(crate::proto::WakeUpRequest { tags })
                    .await
                    .map_err(|status| client::status_to_dynamo("WakeUp", status))?;
                if grpc_is_sleeping(&mut grpc).await? {
                    Ok(json!({"status": "partially_awake", "is_sleeping": true}))
                } else {
                    Ok(json!({"status": "awake"}))
                }
            }
            "is_sleeping" => Ok(json!({"is_sleeping": grpc_is_sleeping(&mut grpc).await?})),
            "get_weight_version" => {
                let response = grpc
                    .get_weight_version(crate::proto::GetWeightVersionRequest {})
                    .await
                    .map_err(|status| client::status_to_dynamo("GetWeightVersion", status))?
                    .into_inner();
                Ok(json!({"weight_version": response.weight_version}))
            }
            _ => Ok(unsupported("control", &control)),
        }
    }

    async fn supported_updates(&self) -> Result<Vec<String>, DynamoError> {
        let mut updates = self.lora_updates().await;
        updates.extend(self.rl_updates());
        Ok(updates)
    }

    async fn engine_update(&self, update: String, body: Value) -> Result<Value, DynamoError> {
        if crate::lora::is_lora_update(&update) {
            return self.lora_engine_update(&update, body).await;
        }
        if !self.rl_updates().contains(&update) {
            return Ok(unsupported("update", &update));
        }
        let body = request_object(&body)?;
        let mut grpc = self.started_client()?.control_client();
        match update.as_str() {
            "init_weight_transfer_engine" => {
                let init_info_json = required_object_json(body, "init_info")?;
                grpc.init_weight_transfer_engine(crate::proto::InitWeightTransferEngineRequest {
                    init_info_json,
                })
                .await
                .map_err(|status| client::status_to_dynamo("InitWeightTransferEngine", status))?;
                Ok(json!({"message": "Weight transfer initialized"}))
            }
            "start_weight_update" => {
                grpc.start_weight_update(crate::proto::StartWeightUpdateRequest {})
                    .await
                    .map_err(|status| client::status_to_dynamo("StartWeightUpdate", status))?;
                Ok(json!({"message": "Weight update started"}))
            }
            "start_draft_weight_update" => {
                grpc.start_draft_weight_update(crate::proto::StartDraftWeightUpdateRequest {})
                    .await
                    .map_err(|status| client::status_to_dynamo("StartDraftWeightUpdate", status))?;
                Ok(json!({"message": "Draft weight update started"}))
            }
            "update_weights" => {
                let update_info_json = required_object_json(body, "update_info")?;
                grpc.update_weights(crate::proto::UpdateWeightsRequest { update_info_json })
                    .await
                    .map_err(|status| client::status_to_dynamo("UpdateWeights", status))?;
                Ok(json!({"message": "Weights updated"}))
            }
            "finish_weight_update" => {
                let weight_version = optional_string(body, "weight_version")?;
                grpc.finish_weight_update(crate::proto::FinishWeightUpdateRequest {
                    weight_version,
                })
                .await
                .map_err(|status| client::status_to_dynamo("FinishWeightUpdate", status))?;
                Ok(json!({"message": "Weight update finished"}))
            }
            "update_weight_version" => {
                let weight_version = required_string(body, "new_version")?;
                grpc.update_weight_version(crate::proto::UpdateWeightVersionRequest {
                    weight_version: weight_version.clone(),
                })
                .await
                .map_err(|status| client::status_to_dynamo("UpdateWeightVersion", status))?;
                Ok(json!({"success": true, "new_version": weight_version}))
            }
            _ => Ok(unsupported("update", &update)),
        }
    }

    async fn on_endpoint_ready(&self, endpoint: Endpoint) -> Result<(), DynamoError> {
        self.runtime_endpoint.set(endpoint).map_err(|_| {
            client::engine_shutdown("vLLM sidecar runtime endpoint was already initialized")
        })
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.unpublish_all_loras().await;
        self.cancel.cancel();
        Ok(())
    }

    async fn engine_lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        let reason = self.lost_reason.get().map_or("unknown", String::as_str);
        client::engine_shutdown(format!("vLLM engine lost: {reason}"))
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        let client = self
            .client
            .get()
            .ok_or_else(|| client::engine_shutdown("vLLM sidecar is not started"))?;
        let expected_dp_range = self.model.data_parallel_range();
        let expected_dp_size = expected_dp_range.end - expected_dp_range.start;
        let mut ranks = HashSet::new();
        let mut sources = Vec::new();
        let reported_sources = client.kv_event_sources().await?;
        if reported_sources.is_empty() {
            return Ok(Vec::new());
        }
        let image_token_id = self.routing_image_token_id.get().copied().flatten();
        for source in reported_sources {
            if source.transport != "zmq" {
                tracing::warn!(
                    transport = %source.transport,
                    endpoint = %source.endpoint,
                    "Skipping unsupported vLLM KV-event transport"
                );
                continue;
            }
            let dp_rank = source.data_parallel_rank.ok_or_else(|| {
                client::protocol_error(
                    "GetKvEventSources returned a ZMQ source without data_parallel_rank",
                )
            })?;
            if !expected_dp_range.contains(&dp_rank) {
                return Err(client::protocol_error(format!(
                    "GetKvEventSources returned rank {dp_rank}, outside the expected local range {expected_dp_range:?}",
                )));
            }
            if !ranks.insert(dp_rank) {
                return Err(client::protocol_error(format!(
                    "GetKvEventSources returned duplicate rank {dp_rank}",
                )));
            }
            if source.endpoint.trim().is_empty() {
                return Err(client::protocol_error(
                    "GetKvEventSources returned a ZMQ source without an endpoint",
                ));
            }
            sources.push(KvEventSource::Zmq {
                heartbeat_timeout: None,
                endpoint: zmq_connect_endpoint(&source.endpoint, &self.endpoint),
                topic: source.topic,
                dp_rank,
                image_token_id,
                idempotent_stores: false,
            });
        }
        if ranks.len() != expected_dp_size as usize {
            return Err(client::protocol_error(format!(
                "GetKvEventSources returned ZMQ sources for {} of {expected_dp_size} local data-parallel ranks; KV routing requires one source for every local rank",
                ranks.len()
            )));
        }
        Ok(sources)
    }
}

#[cfg(feature = "mm-routing")]
const MM_ROUTING_CONFIG_FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

#[cfg(feature = "mm-routing")]
fn routing_config_fetch_deadline(now: Instant, startup_deadline: Instant) -> Instant {
    now.checked_add(MM_ROUTING_CONFIG_FETCH_TIMEOUT)
        .map_or(startup_deadline, |deadline| deadline.min(startup_deadline))
}

#[cfg(feature = "mm-routing")]
async fn resolve_routing_image_token_id(
    model: &DiscoveredModel,
    startup_deadline: Instant,
) -> Option<u32> {
    use dynamo_model_card::local_model::LocalModel;
    use dynamo_preprocessor::mm_routing::image::resolve_exact_routing_image_token_id;
    use std::path::PathBuf;
    use tokio::time::timeout_at;

    if !model.supports_multimodal {
        return None;
    }

    let source_path = PathBuf::from(&model.source);
    let model_dir = if source_path.is_dir() {
        source_path
    } else {
        let fetch_deadline = routing_config_fetch_deadline(Instant::now(), startup_deadline);
        let fetched = timeout_at(fetch_deadline, LocalModel::fetch(&model.source, true))
            .await
            .unwrap_or_else(|_| Err(anyhow::anyhow!("model configuration fetch timed out")));
        match fetched {
            Ok(path) => path,
            Err(error) => {
                tracing::warn!(
                    model = %model.source,
                    fetch_timeout_secs = MM_ROUTING_CONFIG_FETCH_TIMEOUT.as_secs(),
                    %error,
                    "Unable to fetch model configuration; exact multimodal KV routing is disabled"
                );
                return None;
            }
        }
    };
    let image_token_id = resolve_exact_routing_image_token_id(&model.source, &model_dir);
    match image_token_id {
        Some(image_token_id) => tracing::info!(
            model = %model.source,
            image_token_id,
            "Resolved image placeholder token for multimodal KV routing"
        ),
        None => tracing::warn!(
            model = %model.source,
            model_dir = %model_dir.display(),
            "Exact multimodal routing prerequisites are unavailable; source metadata will omit the image token"
        ),
    }
    image_token_id
}

#[cfg(not(feature = "mm-routing"))]
async fn resolve_routing_image_token_id(
    _model: &DiscoveredModel,
    _startup_deadline: Instant,
) -> Option<u32> {
    None
}

#[cfg(all(test, feature = "mm-routing"))]
mod mm_routing_tests {
    use super::*;

    #[test]
    fn config_fetch_deadline_is_capped_independently_of_startup() {
        let now = Instant::now();
        let long_startup_deadline = now
            .checked_add(std::time::Duration::from_secs(30 * 60))
            .expect("test startup deadline");
        assert_eq!(
            routing_config_fetch_deadline(now, long_startup_deadline),
            now.checked_add(MM_ROUTING_CONFIG_FETCH_TIMEOUT)
                .expect("test config fetch deadline")
        );

        let short_startup_deadline = now
            .checked_add(std::time::Duration::from_secs(5))
            .expect("test startup deadline");
        assert_eq!(
            routing_config_fetch_deadline(now, short_startup_deadline),
            short_startup_deadline
        );
    }
}

fn zmq_connect_endpoint(endpoint: &str, grpc_endpoint: &GrpcEndpoint) -> String {
    let port = endpoint
        .strip_prefix("tcp://*:")
        .or_else(|| endpoint.strip_prefix("tcp://0.0.0.0:"))
        .or_else(|| endpoint.strip_prefix("tcp://[::]:"));
    let Some(port) = port else {
        return endpoint.to_string();
    };

    format!("tcp://{}:{port}", grpc_endpoint.authority_host())
}

fn unsupported(kind: &str, name: &str) -> Value {
    json!({
        "status": "error",
        "message": format!("unsupported engine {kind}: {name}"),
    })
}

async fn grpc_is_sleeping(
    grpc: &mut crate::proto::control_client::ControlClient<tonic::transport::Channel>,
) -> Result<bool, DynamoError> {
    grpc.is_sleeping(crate::proto::IsSleepingRequest {})
        .await
        .map_err(|status| client::status_to_dynamo("IsSleeping", status))
        .map(|response| response.into_inner().sleeping)
}

fn request_object(body: &Value) -> Result<&Map<String, Value>, DynamoError> {
    body.as_object()
        .ok_or_else(|| client::invalid_argument("engine request body must be a JSON object"))
}

fn optional_bool(body: &Map<String, Value>, field: &str) -> Result<Option<bool>, DynamoError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(client::invalid_argument(format!(
            "`{field}` must be a boolean"
        ))),
    }
}

fn optional_u32(body: &Map<String, Value>, field: &str) -> Result<Option<u32>, DynamoError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| client::invalid_argument(format!("`{field}` must be a uint32"))),
    }
}

fn sleep_level(body: &Map<String, Value>) -> Result<Option<u32>, DynamoError> {
    let level = optional_u32(body, "level")?;
    if level.is_some_and(|level| level > 2) {
        return Err(client::invalid_argument(
            "`level` must be one of 0, 1, or 2",
        ));
    }
    Ok(level)
}

fn optional_string(body: &Map<String, Value>, field: &str) -> Result<Option<String>, DynamoError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(client::invalid_argument(format!(
            "`{field}` must be a string"
        ))),
    }
}

fn required_string(body: &Map<String, Value>, field: &str) -> Result<String, DynamoError> {
    optional_string(body, field)?
        .filter(|value| !value.is_empty())
        .ok_or_else(|| client::invalid_argument(format!("missing non-empty `{field}` string")))
}

fn pause_mode(
    body: &Map<String, Value>,
    operation: &str,
) -> Result<crate::proto::PauseMode, DynamoError> {
    match optional_string(body, "mode")?.as_deref().unwrap_or("abort") {
        "abort" => Ok(crate::proto::PauseMode::Abort),
        "wait" => Ok(crate::proto::PauseMode::Wait),
        "keep" => Ok(crate::proto::PauseMode::Keep),
        value => Err(client::invalid_argument(format!(
            "{operation} mode must be abort, wait, or keep; got `{value}`"
        ))),
    }
}

fn optional_strings(
    body: &Map<String, Value>,
    field: &str,
) -> Result<Option<Vec<String>>, DynamoError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value.as_str().map(ToString::to_string).ok_or_else(|| {
                    client::invalid_argument(format!("`{field}` must contain only strings"))
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        Some(_) => Err(client::invalid_argument(format!(
            "`{field}` must be an array of strings"
        ))),
    }
}

fn wake_tags(body: &Map<String, Value>) -> Result<Vec<String>, DynamoError> {
    let tags = optional_strings(body, "tags")?.unwrap_or_default();
    if let Some(tag) = tags
        .iter()
        .find(|tag| !matches!(tag.as_str(), "weights" | "kv_cache" | "scheduling"))
    {
        return Err(client::invalid_argument(format!(
            "wake_up tag must be weights, kv_cache, or scheduling; got `{tag}`"
        )));
    }
    Ok(tags)
}

fn required_object_json(body: &Map<String, Value>, field: &str) -> Result<Vec<u8>, DynamoError> {
    let value = body
        .get(field)
        .and_then(Value::as_object)
        .ok_or_else(|| client::invalid_argument(format!("missing `{field}` JSON object")))?;
    serde_json::to_vec(value)
        .map_err(|error| client::invalid_argument(format!("invalid `{field}`: {error}")))
}

const MOONCAKE_QUERY_RETRY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

/// Read the engine's Mooncake engine_id from its local bootstrap server.
///
/// The engine never reports the id over gRPC; the bootstrap server starts
/// with the engine and answers `GET /query` with it. Retry like the gRPC
/// startup wait because the server can lag gRPC readiness.
async fn resolve_mooncake_bootstrap(
    setup: &MooncakeSetup,
    startup_deadline: Instant,
) -> Result<MooncakeBootstrap, DynamoError> {
    let http = reqwest::Client::new();
    let query = format!("http://127.0.0.1:{}/query", setup.port);
    let mut last_error = String::new();
    while Instant::now() < startup_deadline {
        match query_mooncake_engine_id(&http, &query).await {
            Ok(engine_id) => {
                return Ok(MooncakeBootstrap {
                    remote_bootstrap_addr: format!("http://{}:{}", setup.host, setup.port),
                    engine_id,
                });
            }
            Err(error) => {
                tracing::debug!(%query, %error, "Mooncake bootstrap server is not ready; retrying");
                last_error = error;
                tokio::time::sleep(MOONCAKE_QUERY_RETRY_INTERVAL).await;
            }
        }
    }
    Err(cannot_connect(format!(
        "Mooncake bootstrap server at {query} did not report an engine_id \
         before the startup deadline: {last_error}"
    )))
}

async fn query_mooncake_engine_id(http: &reqwest::Client, query: &str) -> Result<String, String> {
    let body: Value = http
        .get(query)
        .send()
        .await
        .and_then(|response| response.error_for_status())
        .map_err(|error| error.to_string())?
        .json()
        .await
        .map_err(|error| error.to_string())?;
    body.get("engine_id")
        .and_then(Value::as_str)
        .or_else(|| {
            body.as_object()?
                .values()
                .find_map(|entry| entry.get("engine_id").and_then(Value::as_str))
        })
        .filter(|engine_id| !engine_id.is_empty())
        .map(str::to_string)
        .ok_or_else(|| format!("response is missing a non-empty engine_id: {body}"))
}

async fn bootstrap_discover(
    endpoint: &GrpcEndpoint,
    transport: GrpcTransportConfig,
    startup_deadline: Instant,
) -> Result<DiscoveredModel, DynamoError> {
    let bootstrap_transport = GrpcTransportConfig {
        connections: std::num::NonZeroUsize::MIN,
        ..transport
    };
    let client = VllmClient::connect(endpoint, bootstrap_transport, startup_deadline).await?;
    client
        .wait_for_services(
            &[CONTROL_SERVICE],
            startup_deadline,
            transport.retry_interval,
        )
        .await?;
    let (model, server) = client.discover(startup_deadline).await?;
    DiscoveredModel::from_proto(model, server)
}

fn is_hot_swap_requested() -> bool {
    dynamo_runtime::config::env_is_truthy("DYN_LORA_HOTSWAP_ENABLED")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::{minimal_request, model_info, server_info};

    use dynamo_backend_common::{BackendError, ErrorType};
    use dynamo_model_card::local_model::runtime_config::{StructuralTagConfig, StructuralTagScope};

    fn base_options() -> VllmEngineOptions {
        VllmEngineOptions::new(GrpcEndpoint::parse("127.0.0.1:12345", "--grpc-endpoint").unwrap())
    }

    fn options(mode: &str) -> VllmEngineOptions {
        let mut options = base_options();
        options.worker = WorkerConfig {
            namespace: "test-namespace".into(),
            component: "configured-component".into(),
            endpoint: "tokens".into(),
            disaggregation_mode: mode.parse().unwrap(),
            custom_jinja_template: Some("local-template.jinja".into()),
            ..WorkerConfig::default()
        };
        options
    }

    fn worker(mode: &str) -> (VllmEngine, WorkerConfig) {
        let mut info = model_info();
        info.supports_multimodal = true;
        let model = DiscoveredModel::from_proto(info, server_info()).unwrap();
        VllmEngine::from_discovered(options(mode), model).unwrap()
    }

    #[test]
    fn worker_defaults_omit_parsers_and_preserve_encode_options() {
        for mode in ["aggregated", "prefill", "decode", "encode"] {
            let (_, config) = worker(mode);
            assert!(config.tool_call_parser.is_none());
            assert!(config.reasoning_parser.is_none());
            if mode == "encode" {
                assert_eq!(config.namespace, "test-namespace");
                assert_eq!(config.component, "encode");
                assert_eq!(config.endpoint, "tokens");
                assert_eq!(
                    config.custom_jinja_template.as_deref(),
                    Some(std::path::Path::new("local-template.jinja"))
                );
                assert_eq!(config.model_name, "model-source");
                assert_eq!(config.served_model_name.as_deref(), Some("served-model"));
                assert!(!config.enable_kv_routing);
                assert_eq!(config.disaggregation_mode.as_str(), "encode");
            }
        }
    }

    #[test]
    fn kv_routing_follows_the_caller_except_for_encode() {
        for mode in ["aggregated", "prefill", "decode", "encode"] {
            for enabled in [true, false] {
                let mut options = options(mode);
                options.worker.enable_kv_routing = enabled;
                let mut info = model_info();
                info.supports_multimodal = true;
                let model = DiscoveredModel::from_proto(info, server_info()).unwrap();
                let (_, config) = VllmEngine::from_discovered(options, model).unwrap();
                assert_eq!(
                    config.enable_kv_routing,
                    enabled && mode != "encode",
                    "{mode}, caller set {enabled}"
                );
            }
        }
    }

    #[test]
    fn worker_advertises_configured_parsers() {
        let mut options = base_options();
        options.worker.tool_call_parser = Some("qwen3_coder".into());
        options.worker.reasoning_parser = Some("qwen3".into());
        options.validate().unwrap();
        // Native parser names differ from the explicit Dynamo configuration.
        let model = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
        let (_, config) = VllmEngine::from_discovered(options, model).unwrap();
        assert_eq!(config.tool_call_parser.as_deref(), Some("qwen3_coder"));
        assert_eq!(config.reasoning_parser.as_deref(), Some("qwen3"));
    }

    #[test]
    fn engine_reasoning_parser_with_dynamo_parsers_requires_proto_0_6() {
        let mut old_server = server_info();
        old_server.proto_version.clear();
        // The fixture engine runs vLLM's `deepseek_r1` reasoning parser.
        // (Dynamo reasoning parser, Dynamo tool-call parser)
        for (dyn_flags, server, expected) in [
            (
                (Some("qwen3"), None),
                old_server.clone(),
                Err("predates 0.6.0"),
            ),
            (
                (None, Some("qwen3_coder")),
                old_server.clone(),
                Err("predates 0.6.0"),
            ),
            // Without a Dynamo reasoning parser, startup only warns.
            ((None, Some("qwen3_coder")), server_info(), Ok(true)),
            ((Some("qwen3"), None), server_info(), Ok(true)),
            ((None, None), server_info(), Ok(true)),
            ((None, None), old_server, Ok(false)),
        ] {
            let mut options = base_options();
            options.worker.reasoning_parser = dyn_flags.0.map(str::to_string);
            options.worker.tool_call_parser = dyn_flags.1.map(str::to_string);
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            match (VllmEngine::from_discovered(options, model), expected) {
                (Ok((engine, _)), Ok(gates)) => assert_eq!(engine.engine_gates_reasoning, gates),
                (Err(error), Err(expected)) => {
                    assert!(
                        error.to_string().contains(expected),
                        "{dyn_flags:?}: {error}"
                    )
                }
                (result, expected) => panic!(
                    "{dyn_flags:?}: expected {expected:?}, got error {:?}",
                    result.err()
                ),
            }
        }
    }

    #[test]
    fn zero_retry_interval_is_rejected() {
        let mut options = base_options();
        options.transport.retry_interval = std::time::Duration::ZERO;
        let error = options.validate().unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("retry_interval"), "{error}");
    }

    #[test]
    fn structural_tags_default_on_from_vllm_0_33() {
        let always_on = StructuralTagConfig {
            scope: StructuralTagScope::Always,
            ..Default::default()
        };
        // `--dyn-structural-tag` is `StructuralTagFlag(Some(always_on))`;
        // `--dyn-structural-tag false` is `StructuralTagFlag(None)`.
        for (flags, engine_version, expected) in [
            (None, "0.33.0", true),
            (None, "0.33.0rc1.dev649+gc3fd4ff44", true),
            (None, "0.32.0", false),
            (None, "", false),
            (
                Some(StructuralTagFlag(Some(always_on.clone()))),
                "0.32.0",
                true,
            ),
            (Some(StructuralTagFlag(None)), "0.33.0", false),
        ] {
            let mut options = base_options();
            options.structural_tag = flags.clone();
            let mut server = server_info();
            server.engine_version = engine_version.to_string();
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            let (_, config) = VllmEngine::from_discovered(options, model).unwrap();
            assert_eq!(
                config.structural_tag.is_some(),
                expected,
                "{flags:?} {engine_version:?}"
            );
        }
    }

    #[test]
    fn old_server_without_engine_reasoning_parser_runs_degraded() {
        let mut server = server_info();
        server.proto_version.clear();
        let mut info = model_info();
        info.reasoning_parser.clear();
        let mut options = base_options();
        options.worker.reasoning_parser = Some("qwen3".into());
        let model = DiscoveredModel::from_proto(info, server).unwrap();
        let (engine, config) = VllmEngine::from_discovered(options, model).unwrap();
        assert!(!engine.engine_gates_reasoning);
        assert_eq!(config.reasoning_parser.as_deref(), Some("qwen3"));
    }

    #[test]
    fn mooncake_prefill_requires_a_bootstrap_host() {
        let model = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
        let mut missing = options("prefill");
        missing.kv_connector = KvConnector::Mooncake;
        let error = VllmEngine::from_discovered(missing, model.clone())
            .err()
            .expect("Mooncake prefill without a bootstrap host must fail");
        assert!(
            error.to_string().contains("mooncake_bootstrap_host"),
            "{error}"
        );

        let mut with_host = options("prefill");
        with_host.kv_connector = KvConnector::Mooncake;
        with_host.mooncake_bootstrap_host = Some("10.0.0.1".to_string());
        let (engine, _) = VllmEngine::from_discovered(with_host, model).unwrap();
        let setup = engine.mooncake_setup.expect("Mooncake setup");
        assert_eq!(setup.host, "10.0.0.1");
        assert_eq!(setup.port, 8998);
    }

    #[test]
    fn mooncake_connector_is_ignored_outside_prefill_mode() {
        for mode in ["aggregated", "decode"] {
            let mut opts = options(mode);
            opts.kv_connector = KvConnector::Mooncake;
            let model = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
            let (engine, _) = VllmEngine::from_discovered(opts, model).unwrap();
            assert!(engine.mooncake_setup.is_none(), "{mode}");
        }
    }

    #[test]
    fn encode_requires_multimodal_model() {
        let model = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
        let error = VllmEngine::from_discovered(options("encode"), model)
            .err()
            .expect("encode requires media");
        assert!(error.to_string().contains("requires a multimodal engine"));
    }

    #[tokio::test]
    async fn draft_updates_require_both_native_capabilities() {
        for flags in [
            None,
            Some((false, false)),
            Some((false, true)),
            Some((true, false)),
            Some((true, true)),
        ] {
            let mut server = server_info();
            match flags {
                None => server.rl_capabilities = None,
                Some((transfer, draft)) => {
                    let capabilities = server.rl_capabilities.as_mut().unwrap();
                    capabilities.weight_transfer_enabled = transfer;
                    capabilities.draft_weight_updates_enabled = draft;
                }
            }
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            let (engine, _) = VllmEngine::from_discovered(options("aggregated"), model).unwrap();
            let supported = flags == Some((true, true));
            assert_eq!(
                engine
                    .supported_updates()
                    .await
                    .unwrap()
                    .iter()
                    .any(|name| name == "start_draft_weight_update"),
                supported,
                "capabilities: {flags:?}"
            );
            assert!(engine.client.get().is_none());
            if !supported {
                assert_eq!(
                    engine
                        .engine_update("start_draft_weight_update".into(), serde_json::json!({}))
                        .await
                        .unwrap(),
                    serde_json::json!({
                        "status": "error",
                        "message": "unsupported engine update: start_draft_weight_update"
                    }),
                    "capabilities: {flags:?}"
                );
                assert!(engine.client.get().is_none());
            }
        }
    }

    #[test]
    fn worker_options_and_model_identity_are_preserved() {
        for (mode, component) in [
            ("aggregated", "configured-component"),
            ("prefill", "prefill"),
            ("decode", "backend"),
        ] {
            let (_, config) = worker(mode);
            assert_eq!(config.namespace, "test-namespace");
            assert_eq!(config.component, component);
            assert_eq!(config.endpoint, "tokens");
            assert_eq!(
                config.custom_jinja_template.as_deref(),
                Some(std::path::Path::new("local-template.jinja"))
            );
            assert_eq!(config.model_name, "model-source");
            assert_eq!(config.served_model_name.as_deref(), Some("served-model"));
            assert!(config.enable_kv_routing);
            assert_eq!(
                config.disaggregation_mode.as_str(),
                if mode == "aggregated" { "agg" } else { mode }
            );
        }
    }

    #[tokio::test]
    async fn unstarted_generation_fails_and_cleanup_is_idempotent() {
        let (engine, _) = worker("aggregated");
        let context = GenerateContext::new(dynamo_backend_common::testing::mock_context(), None);
        let error = engine
            .generate(minimal_request(), context)
            .await
            .err()
            .expect("unstarted engine");
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        engine.cleanup().await.unwrap();
        engine.cleanup().await.unwrap();
        assert!(engine.cancel.is_cancelled());
    }
}
