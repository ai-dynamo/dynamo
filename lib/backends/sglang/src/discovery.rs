// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed discovery from SGLang's metadata RPCs, and the engine's view of one
//! Rust-server listener.

use dynamo_backend_common::{DisaggregationMode, DynamoError};

use crate::client::{self, LocalKvEventSource, NodeMetadata};
use crate::node::NodeTable;
use crate::proto as pb;

/// Metadata exposed by the discovery RPCs.
#[derive(Clone, Debug)]
pub(crate) struct Discovery {
    pub model_path: String,
    pub tokenizer_path: String,
    pub served_model_name: Option<String>,
    pub max_model_len: Option<u32>,
    pub model_info: pb::GetModelInfoResponse,
    /// GetServerInfo without `deployment_info`, which moves to its own field.
    pub server_info: pb::GetServerInfoResponse,
    pub deployment_info: pb::DeploymentInfo,
}

pub(crate) fn parse_discovery(
    model: pb::GetModelInfoResponse,
    mut server_info: pb::GetServerInfoResponse,
    models: Vec<pb::ModelCard>,
) -> Result<Discovery, DynamoError> {
    let deployment_info = server_info
        .deployment_info
        .take()
        .ok_or_else(|| client::protocol_error("GetServerInfo missing deployment_info"))?;
    // Generate responses are forwarded as token deltas. Accepting cumulative
    // output here would duplicate tokens and inflate completion usage.
    if !server_info.incremental_streaming_output {
        return Err(client::invalid_argument(
            "SGLang sidecar requires incremental streaming output; restart the SGLang server \
             with --incremental-streaming-output to prevent duplicated tokens and inflated \
             completion-token counts",
        ));
    }
    let model_path = [&model.model_path, &server_info.model_path]
        .into_iter()
        .find(|path| !path.trim().is_empty())
        .cloned()
        .ok_or_else(|| {
            client::protocol_error("SGLang GetModelInfo returned an empty model_path")
        })?;
    let tokenizer_path = Some(&model.tokenizer_path)
        .filter(|path| !path.trim().is_empty())
        .unwrap_or(&model_path)
        .clone();

    let primary = models
        .iter()
        .find(|candidate| candidate.root == model_path || candidate.id == model_path)
        .or_else(|| models.first());
    let served_model_name = Some(&server_info.served_model_name)
        .filter(|name| !name.is_empty())
        .cloned()
        .or_else(|| {
            primary
                .map(|card| card.id.as_str())
                .filter(|name| !name.is_empty() && *name != model_path)
                .map(str::to_string)
        });
    // Zero is proto3's unset value; SGLang always reports a context length.
    let max_model_len = primary
        .map(|card| card.max_model_len)
        .filter(|len| *len > 0)
        .and_then(|len| u32::try_from(len).ok())
        .or(Some(server_info.max_context_length).filter(|len| *len > 0));

    Ok(Discovery {
        model_path,
        tokenizer_path,
        served_model_name,
        max_model_len,
        model_info: model,
        server_info,
        deployment_info,
    })
}

/// One listener's discovery metadata as the engine consumes it.
///
/// A `Result` field holds a reported value that is validated only when the
/// engine resolves it, so startup fails at that point rather than during
/// discovery.
#[derive(Clone, Debug)]
pub(crate) struct EngineInfo {
    pub model_path: String,
    pub tokenizer_path: String,
    pub served_model_name: Option<String>,
    /// Request context limit, preferring the served model card.
    pub context_length: Option<u32>,
    pub disaggregation_mode: DisaggregationMode,
    /// Reported prefill bootstrap port, validated only for prefill workers.
    pub disaggregation_bootstrap_port: Option<u64>,
    /// Server host, the preferred prefill bootstrap host when routable.
    pub host: Option<String>,
    /// Rendezvous address, whose host is the next bootstrap host candidate.
    pub dist_init_addr: Option<String>,
    /// Engine-side parser names, omitted when empty.
    pub reasoning_parser: Option<String>,
    pub tool_call_parser: Option<String>,
    pub skip_tokenizer_init: bool,
    /// The launch's preferred sampling defaults, as raw JSON.
    pub preferred_sampling_params: Option<String>,
    /// Native HTTP port, when the server reports one.
    pub http_port: Option<Result<u16, DynamoError>>,
    /// The DP rank this listener serves.
    pub dp_rank: u32,
    /// Every DP rank of the deployment, at least one.
    pub dp_size: u32,
    /// The node's listeners, as this listener reports them.
    pub table: NodeTable,
    pub page_size: Option<u32>,
    /// Decode context-parallel size, at least one.
    pub dcp_size: u32,
    pub max_total_num_tokens: Option<u64>,
    pub max_prefill_tokens: Option<u64>,
    pub max_num_seqs: Option<u64>,
    pub speculative_algorithm: Option<String>,
    /// Output slots each request reserves for speculative draft tokens.
    /// `None` when the reserve is unknown: an EAGLE server that reports zero
    /// predates the field, since EAGLE reserves at least one slot.
    pub num_reserved_tokens: Option<u32>,
    /// Whether SGLang truncates over-long requests instead of rejecting them.
    pub allow_auto_truncate: bool,
    /// Host-cache tokens published as native offloading capacity.
    pub native_offloading_capacity: Option<u64>,
    /// The engine's KV-event publishers, authoritative even when empty.
    pub kv_events: Result<NodeMetadata, DynamoError>,
}

pub(crate) fn disaggregation_mode(mode: &str) -> Result<DisaggregationMode, DynamoError> {
    match mode {
        "null" | "agg" | "aggregated" => Ok(DisaggregationMode::Aggregated),
        "prefill" => Ok(DisaggregationMode::Prefill),
        "decode" => Ok(DisaggregationMode::Decode),
        mode => Err(client::protocol_error(format!(
            "unsupported SGLang disaggregation_mode `{mode}`"
        ))),
    }
}

/// Same predicate as SGLang's `SpeculativeAlgorithm.is_eagle()`, which is
/// what switches its radix cache (and so its KV events) to bigram keys.
/// `NEXTN` covers older builds that don't normalize it to `EAGLE`.
pub(crate) fn sglang_eagle_enabled(speculative_algorithm: Option<&str>) -> bool {
    speculative_algorithm
        .map(str::trim)
        .is_some_and(|algorithm| {
            matches!(
                algorithm.to_ascii_uppercase().as_str(),
                "EAGLE" | "EAGLE3" | "FROZEN_KV_MTP" | "NEXTN"
            )
        })
}

/// HF `model_type`s whose SGLang prefix tree keeps recurrent (Mamba or linear
/// attention) state, mirroring `mambaish_config` in SGLang's
/// `configs/hybrid_arch.py`. Families that are hybrid only for some
/// checkpoints are decided by their layer layout instead.
const RECURRENT_STATE_MODEL_TYPES: &[&str] = &[
    "qwen3_next",
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "interns2_preview",
    "jet_nemotron",
    "jet_vlm",
    "falcon_h1",
    "nemotron_h",
    "lfm2",
    "lfm2_moe",
    "lfm2_vl",
    "zaya",
    "mamba",
    "mamba2",
    "falcon_mamba",
    "kimi_linear",
    "glm5_next",
    // Short-convolution state on every checkpoint (`mamba2_config`).
    "inkling_model",
    "inkling_mm_model",
];

/// Per-layer kinds that carry recurrent state rather than a KV cache.
const RECURRENT_LAYER_TYPES: &[&str] = &[
    "linear_attention",
    "mamba",
    "mamba2",
    "conv",
    "short_conv",
    "kda",
    "lightning",
];

/// MiniCPM-SALA names its per-layer mixers in `mixer_types`; SGLang treats the
/// lightning-attention spellings as linear-attention layers.
const LIGHTNING_MIXER_TYPES: &[&str] = &["lightning", "lightning_attn", "lightning-attn"];

/// Whether SGLang's prefix tree for this model holds recurrent state.
///
/// SGLang keys such a tree by single tokens even under EAGLE
/// (`UnifiedTreeCore.is_eagle = is_eagle and TREE_STATE not in families`), so
/// its KV events stay unigram and the router must not hash bigrams for it.
pub(crate) fn config_has_recurrent_state(config: &serde_json::Value) -> bool {
    let nested = ["text_config", "llm_config", "language_config"]
        .iter()
        .filter_map(|key| config.get(*key));
    std::iter::once(config).chain(nested).any(|config| {
        let model_type = config.get("model_type").and_then(|v| v.as_str());
        let layer_types = config
            .get("layer_types")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str());
        let mixer_types = config
            .get("mixer_types")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str());
        let hybrid_pattern = config
            .get("hybrid_override_pattern")
            .and_then(|v| v.as_str());
        model_type.is_some_and(|t| RECURRENT_STATE_MODEL_TYPES.contains(&t))
            || layer_types
                .into_iter()
                .any(|kind| RECURRENT_LAYER_TYPES.contains(&kind))
            || mixer_types
                .into_iter()
                .any(|kind| LIGHTNING_MIXER_TYPES.contains(&kind))
            || hybrid_pattern.is_some_and(|pattern| pattern.contains('M'))
            || bailing_has_linear_layers(config)
            || granite_defaults_to_mamba(model_type, config)
    })
}

/// SGLang derives Bailing's `linear_layer_ids` from `layer_group_size`: an
/// integer `g` puts full attention on every `g`-th layer and linear attention
/// on the rest, and a list marks linear-attention layers with 1.
fn bailing_has_linear_layers(config: &serde_json::Value) -> bool {
    if let Some(ids) = config.get("linear_layer_ids").and_then(|v| v.as_array()) {
        return !ids.is_empty();
    }
    match config.get("layer_group_size") {
        Some(serde_json::Value::Number(size)) => size.as_u64().is_some_and(|size| size > 1),
        Some(serde_json::Value::Array(schedule)) => {
            schedule.iter().any(|layer| layer.as_u64() == Some(1))
        }
        _ => false,
    }
}

/// Granite hybrid without `layer_types` gets SGLang's default layout, which is
/// mostly Mamba; an explicit list is classified by its entries.
fn granite_defaults_to_mamba(model_type: Option<&str>, config: &serde_json::Value) -> bool {
    model_type == Some("granitemoehybrid") && config.get("layer_types").is_none_or(|v| v.is_null())
}

/// Reads `config.json` from the model directory (or the tokenizer directory),
/// `None` when neither is a readable local checkpoint.
pub(crate) fn read_model_config(paths: &[&str]) -> Option<serde_json::Value> {
    paths.iter().find_map(|dir| {
        let text = std::fs::read_to_string(std::path::Path::new(dir).join("config.json")).ok()?;
        serde_json::from_str(&text).ok()
    })
}

pub(crate) fn is_deepseek_v4_architecture(architecture: &str) -> bool {
    matches!(
        architecture,
        "DeepseekV4ForCausalLM" | "DeepseekV4ForCausalLMNextN" | "DeepseekV4ForCausalLMDSpark"
    )
}

/// Host-cache tokens SGLang allocates from `hicache_ratio` when it does not
/// report the realized capacity.
pub(crate) fn estimated_hicache_host_tokens(
    device_tokens: u64,
    page_size: u64,
    ratio: f64,
    deepseek_v4: bool,
) -> Option<u64> {
    if deepseek_v4 {
        // Compatibility with SGLang's current DSV4 host allocator. Prefer the
        // reported capacity once SGLang exposes it.
        let device_pages = device_tokens
            .checked_add(page_size.checked_sub(1)?)?
            .checked_div(page_size)?;
        let host_pages = device_pages as f64 * ratio;
        if !host_pages.is_finite() || host_pages >= u64::MAX as f64 {
            return None;
        }
        (host_pages as u64).checked_mul(page_size)
    } else {
        let unaligned_tokens = device_tokens as f64 * ratio;
        if !unaligned_tokens.is_finite() || unaligned_tokens >= u64::MAX as f64 {
            return None;
        }
        (unaligned_tokens as u64)
            .checked_div(page_size)?
            .checked_add(1)?
            .checked_mul(page_size)
    }
}

/// Capacity a hierarchical cache adds beyond device KV under its write policy.
pub(crate) fn hicache_offloading_capacity(
    device_tokens: u64,
    write_policy: &str,
    host_tokens: u64,
) -> Option<u64> {
    if host_tokens == 0 {
        return None;
    }
    match write_policy {
        "write_back" => Some(host_tokens),
        "write_through" => host_tokens
            .checked_sub(device_tokens)
            .filter(|tokens| *tokens > 0),
        _ => None,
    }
}

/// Map one listener's typed discovery to the engine's view. Fails when its
/// node's listener table is unusable (see [`NodeTable::from_discovery`]).
pub(crate) fn engine_info(discovery: Discovery) -> Result<EngineInfo, DynamoError> {
    let Discovery {
        model_path,
        tokenizer_path,
        served_model_name,
        max_model_len,
        model_info,
        server_info,
        deployment_info: deployment,
    } = discovery;
    let table = NodeTable::from_discovery(&server_info, &deployment)?;
    // max_running_requests is launch-wide. SGLang splits it across
    // attention-DP ranks, and each replica-DP rank takes all of it; dp_size
    // counts attention-DP ranks.
    let max_num_seqs = deployment.max_running_requests.map(|requests| {
        if deployment.enable_dp_attention {
            (requests / u64::from(deployment.dp_size.max(1))).max(1)
        } else {
            requests
        }
    });
    // An empty string is proto3's unset value.
    let disaggregation_mode =
        disaggregation_mode(match server_info.disaggregation_mode.as_str() {
            "" => "null",
            mode => mode,
        })?;
    let non_empty = |value: &Option<String>| value.clone().filter(|entry| !entry.is_empty());

    Ok(EngineInfo {
        model_path,
        tokenizer_path,
        served_model_name,
        context_length: max_model_len,
        disaggregation_mode,
        disaggregation_bootstrap_port: deployment.disaggregation_bootstrap_port.map(u64::from),
        host: Some(server_info.host.clone()).filter(|host| !host.is_empty()),
        // The rendezvous names node 0. A Rust-server prefill listener on any
        // other node serves its bootstrap registry on its own node.
        dist_init_addr: deployment
            .dist_init_addr
            .clone()
            .filter(|_| deployment.node_rank == 0),
        reasoning_parser: non_empty(&model_info.reasoning_parser),
        tool_call_parser: non_empty(&model_info.tool_call_parser),
        skip_tokenizer_init: server_info.skip_tokenizer_init,
        preferred_sampling_params: model_info.preferred_sampling_params.clone(),
        http_port: http_port(server_info.port),
        dp_rank: deployment.dp_rank.unwrap_or(0),
        dp_size: deployment.dp_size.max(1),
        table,
        page_size: deployment.page_size,
        dcp_size: deployment.dcp_size.max(1),
        max_total_num_tokens: server_info.max_total_num_tokens,
        max_prefill_tokens: Some(deployment.max_prefill_tokens).filter(|tokens| *tokens > 0),
        max_num_seqs,
        speculative_algorithm: deployment.speculative_algorithm.clone(),
        num_reserved_tokens: draft_reserve(
            server_info.num_reserved_tokens,
            deployment.speculative_algorithm.as_deref(),
        ),
        allow_auto_truncate: server_info.allow_auto_truncate,
        native_offloading_capacity: hicache_native_offloading_capacity(
            &server_info,
            &deployment,
            &model_info.architectures,
        ),
        kv_events: kv_events(&deployment),
    })
}

/// The reported draft-token reserve. Zero is proto3's unset value too, and
/// EAGLE reserves at least one slot, so an EAGLE server reporting zero
/// predates the field and its reserve is unknown.
fn draft_reserve(reported: u64, speculative_algorithm: Option<&str>) -> Option<u32> {
    if reported == 0 && sglang_eagle_enabled(speculative_algorithm) {
        return None;
    }
    u32::try_from(reported).ok()
}

/// Zero is proto3's unset value: the server serves no native HTTP API.
fn http_port(port: u32) -> Option<Result<u16, DynamoError>> {
    (port != 0).then(|| {
        u16::try_from(port).map_err(|_| {
            client::protocol_error(format!(
                "SGLang GetServerInfo.port must be in 1..=65535, got {port}"
            ))
        })
    })
}

/// The realized host-cache capacity when SGLang reports it, else the
/// estimate from `hicache_ratio`.
fn hicache_native_offloading_capacity(
    server_info: &pb::GetServerInfoResponse,
    deployment: &pb::DeploymentInfo,
    architectures: &[String],
) -> Option<u64> {
    let device_tokens = server_info
        .max_total_num_tokens
        .filter(|tokens| *tokens > 0)?;
    let policy = deployment.hicache_write_policy.as_deref()?;
    if !matches!(policy, "write_back" | "write_through") {
        return None;
    }
    let host_tokens = match deployment.hicache_host_total_tokens {
        Some(tokens) => tokens,
        None => {
            if !deployment.enable_hierarchical_cache
                || deployment.hicache_size != 0
                || deployment.dcp_size.max(1) > 1
            {
                return None;
            }
            let page_size = u64::from(deployment.page_size.filter(|size| *size > 0)?);
            let ratio = deployment
                .hicache_ratio
                .filter(|ratio| ratio.is_finite() && *ratio > 0.0)?;
            estimated_hicache_host_tokens(
                device_tokens,
                page_size,
                ratio,
                architectures
                    .iter()
                    .any(|architecture| is_deepseek_v4_architecture(architecture)),
            )?
        }
    };
    hicache_offloading_capacity(device_tokens, policy, host_tokens)
}

/// This listener's KV-event publishers, validated now and resolved against
/// the registration at start. Its own DP rank is checked with the node's
/// listener table.
fn kv_events(deployment: &pb::DeploymentInfo) -> Result<NodeMetadata, DynamoError> {
    let metadata = NodeMetadata::new(
        deployment.node_rank,
        deployment.nnodes,
        deployment.dp_size,
        deployment.dist_init_addr.clone(),
        deployment
            .kv_event_sources
            .iter()
            .map(|source| LocalKvEventSource {
                dp_rank: source.dp_rank,
                endpoint: source.endpoint.clone(),
                topic: source.topic.clone(),
                block_size: source.block_size,
            })
            .collect(),
    )
    .map_err(|error| client::protocol_error(error.to_string()))?;
    Ok(metadata)
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::{BackendError, DisaggregationMode, ErrorType};

    use super::*;

    #[test]
    fn recurrent_state_is_detected_like_sglang_mambaish_config() {
        use serde_json::json;
        let recurrent = [
            json!({"model_type": "qwen3_next"}),
            json!({"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"}}),
            json!({"text_config": {"layer_types": ["full_attention", "linear_attention"]}}),
            json!({"model_type": "nemotron_h", "hybrid_override_pattern": "M-M*"}),
            json!({"model_type": "granitemoehybrid", "layer_types": ["mamba", "attention"]}),
            json!({"llm_config": {"hybrid_override_pattern": "MEM*"}}),
            json!({"model_type": "bailing_hybrid", "linear_layer_ids": [0, 1]}),
            // Published Bailing checkpoints carry only `layer_group_size`.
            json!({"model_type": "bailing_hybrid", "layer_group_size": 8}),
            json!({"model_type": "bailing_hybrid", "layer_group_size": [1, 0, 1, 0]}),
            // Granite without `layer_types` takes SGLang's mostly-Mamba default.
            json!({"model_type": "granitemoehybrid"}),
            json!({"model_type": "granitemoehybrid", "layer_types": null}),
            // Inkling keeps short-convolution state; its fields name neither layer kind.
            json!({"model_type": "inkling_mm_model", "text_config": {"model_type": "inkling_model", "use_sconv": true}}),
            json!({"model_type": "inkling_model"}),
            // MiniCPM-SALA lists its linear layers under `mixer_types`.
            json!({"model_type": "minicpm_sala", "mixer_types": ["minicpm4", "lightning-attn"]}),
            json!({"model_type": "minicpm_sala", "mixer_types": ["lightning"]}),
        ];
        for config in recurrent {
            assert!(config_has_recurrent_state(&config), "{config}");
        }
        let attention_only = [
            json!({"model_type": "llama"}),
            json!({"model_type": "gemma4", "text_config": {"layer_types": ["sliding_attention", "full_attention"]}}),
            json!({"model_type": "granitemoehybrid", "layer_types": ["attention"]}),
            json!({"model_type": "bailing_hybrid", "linear_layer_ids": []}),
            json!({"model_type": "bailing_hybrid", "layer_group_size": 1}),
            json!({"model_type": "bailing_hybrid", "layer_group_size": [0, 0]}),
            json!({"model_type": "minicpm_sala"}),
            json!({"model_type": "minicpm_sala", "mixer_types": ["minicpm4"]}),
            json!({"model_type": "deepseek_v3"}),
        ];
        for config in attention_only {
            assert!(!config_has_recurrent_state(&config), "{config}");
        }
    }

    fn server_info() -> pb::GetServerInfoResponse {
        pb::GetServerInfoResponse {
            incremental_streaming_output: true,
            deployment_info: Some(pb::DeploymentInfo {
                nnodes: 1,
                dp_size: 1,
                dcp_size: 1,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn model_info() -> pb::GetModelInfoResponse {
        pb::GetModelInfoResponse {
            model_path: "model".into(),
            ..Default::default()
        }
    }

    fn info(
        update: impl FnOnce(&mut pb::GetServerInfoResponse),
    ) -> Result<EngineInfo, DynamoError> {
        let mut server = server_info();
        update(&mut server);
        engine_info(parse_discovery(model_info(), server, Vec::new())?)
    }

    fn assert_invalid_argument(error: DynamoError, message: &str) {
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "{error}"
        );
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn discovery_requires_incremental_streaming() {
        let error = info(|server| server.incremental_streaming_output = false).unwrap_err();
        assert_invalid_argument(error, "--incremental-streaming-output");
    }

    #[test]
    fn typed_fields_map_to_the_engine_view() {
        let model = pb::GetModelInfoResponse {
            model_path: "model".into(),
            tokenizer_path: "tokenizer".into(),
            ..Default::default()
        };
        let mut server = server_info();
        server.disaggregation_mode = "prefill".into();
        server
            .deployment_info
            .as_mut()
            .unwrap()
            .max_running_requests = Some(256);
        let card = pb::ModelCard {
            id: "alias".into(),
            root: "model".into(),
            max_model_len: 4096,
            ..Default::default()
        };
        let info = engine_info(parse_discovery(model, server, vec![card]).unwrap()).unwrap();
        assert_eq!(info.tokenizer_path, "tokenizer");
        assert_eq!(info.served_model_name.as_deref(), Some("alias"));
        assert_eq!(info.context_length, Some(4096));
        assert_eq!(info.disaggregation_mode, DisaggregationMode::Prefill);
        assert_eq!(info.max_num_seqs, Some(256));
    }

    #[test]
    fn hicache_prefers_the_realized_host_capacity() {
        let info = info(|server| {
            server.max_total_num_tokens = Some(8192);
            let deployment = server.deployment_info.as_mut().unwrap();
            deployment.enable_hierarchical_cache = true;
            deployment.hicache_write_policy = Some("write_back".into());
            deployment.hicache_host_total_tokens = Some(20_000);
        })
        .unwrap();
        assert_eq!(info.native_offloading_capacity, Some(20_000));
    }

    #[test]
    fn replica_dp_keeps_the_launch_wide_max_num_seqs() {
        let info = info(|server| {
            server.port = 30_000;
            let deployment = server.deployment_info.as_mut().unwrap();
            deployment.dp_size = 4;
            deployment.dp_rank = Some(0);
            deployment.max_running_requests = Some(256);
            deployment.node_listeners = vec![pb::NodeRustListener {
                port_offset: 0,
                dp_rank: 0,
                http_port: 30_000,
                grpc_port: Some(30_010),
            }];
        })
        .unwrap();
        assert_eq!(info.max_num_seqs, Some(256));
    }
}
