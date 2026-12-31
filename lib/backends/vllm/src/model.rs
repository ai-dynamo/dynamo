// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ops::Range;

use dynamo_backend_common::{
    DynamoError, EngineConfig, LlmRegistration, RlAdminBaseUrl, RlWorkerMetadata,
};
use dynamo_model_card::local_model::runtime_config::{
    TOKEN_BUDGET_RUNTIME_KEY, TokenBudget, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
};
use pep440_rs::Version;

use crate::client;
use crate::proto as pb;

const SUPPORTED_API_VERSION: &str = "vllm";
/// First schema that reports `ServerInfo.proto_version`. Earlier servers can't
/// be told apart, so all of them are treated as unable to read the 0.5
/// generation controls: the reasoning gate, thinking budgets, forbidden token
/// sequences, and explicit sampling zeros.
const PROTO_0_6: (u64, u64, u64) = (0, 6, 0);

#[derive(Clone, Debug, Eq, PartialEq)]
struct ModelIdentity {
    source: String,
    served_name: String,
    aliases: Vec<String>,
    reasoning_parser: Option<String>,
    tool_call_parser: Option<String>,
    supports_lora: bool,
    max_loras: u32,
    supports_multimodal: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct DiscoveredModel {
    pub source: String,
    pub served_name: String,
    pub supports_multimodal: bool,
    identity: ModelIdentity,
    reads_kv_hint_json: bool,
    server: pb::ServerInfo,
    data_parallel_range: Range<u32>,
}

impl DiscoveredModel {
    pub(crate) fn from_proto(
        model: pb::ModelInfo,
        server: pb::ServerInfo,
    ) -> Result<Self, DynamoError> {
        if server.api_version != SUPPORTED_API_VERSION {
            return Err(client::protocol_error(format!(
                "unsupported Control API version `{}`; expected `{SUPPORTED_API_VERSION}`",
                server.api_version
            )));
        }
        let data_parallel_range = if let Some(parallelism) = server.parallelism.as_ref() {
            local_data_parallel_range(
                parallelism.data_parallel_size,
                parallelism.data_parallel_rank,
                parallelism.data_parallel_size_local,
            )?
        } else {
            0..1
        };
        let source = required("model_id", model.model_id)?;
        let served_name = required("served_model_name", model.served_model_name)?;
        if !model.supports_token_ids_input {
            return Err(client::protocol_error(
                "the discovered model does not support token-ID input",
            ));
        }
        let reasoning_parser = nonempty(model.reasoning_parser);
        let tool_call_parser = nonempty(model.tool_call_parser);
        let supports_lora = model.supports_lora;
        let max_loras = server.max_loras;
        let identity = ModelIdentity {
            source: source.clone(),
            served_name: served_name.clone(),
            aliases: model.served_model_aliases,
            reasoning_parser: reasoning_parser.clone(),
            tool_call_parser: tool_call_parser.clone(),
            supports_lora,
            max_loras,
            supports_multimodal: model.supports_multimodal,
        };
        Ok(Self {
            source,
            served_name,
            supports_multimodal: model.supports_multimodal,
            identity,
            // vLLM 0.34 and 0.35 also report proto 0.7.0 but lack payload_json.
            reads_kv_hint_json: server
                .engine_version
                .parse::<Version>()
                .is_ok_and(|version| version.only_release() >= Version::new([0, 36])),
            server,
            data_parallel_range,
        })
    }

    pub(crate) fn ensure_startup_compatible(&self, observed: &Self) -> Result<(), DynamoError> {
        if self.identity != observed.identity {
            return Err(client::protocol_error(format!(
                "model identity changed between bootstrap and startup: expected {:?}, observed {:?}",
                self.identity, observed.identity
            )));
        }
        if self.server.parallelism != observed.server.parallelism {
            return Err(client::protocol_error(format!(
                "parallelism changed between bootstrap and startup: expected {:?}, observed {:?}",
                self.server.parallelism, observed.server.parallelism
            )));
        }
        if self.server.rl_capabilities != observed.server.rl_capabilities {
            return Err(client::protocol_error(format!(
                "RL capabilities changed between bootstrap and startup: expected {:?}, observed {:?}",
                self.server.rl_capabilities, observed.server.rl_capabilities
            )));
        }
        if self.reports_proto_0_6() != observed.reports_proto_0_6() {
            return Err(client::protocol_error(format!(
                "vllm-proto 0.6 support changed between bootstrap and startup: `{}` became `{}`",
                self.server.proto_version, observed.server.proto_version
            )));
        }
        Ok(())
    }

    pub(crate) fn reasoning_parser(&self) -> Option<&str> {
        self.identity.reasoning_parser.as_deref()
    }

    /// The `vllm-proto` schema version vLLM reports; empty before 0.6.0.
    pub(crate) fn proto_version(&self) -> &str {
        &self.server.proto_version
    }

    /// Whether vLLM confirms it reads the vllm-proto 0.5 generation controls.
    pub(crate) fn reports_proto_0_6(&self) -> bool {
        parse_proto_version(&self.server.proto_version).is_some_and(|version| version >= PROTO_0_6)
    }

    /// Whether vLLM reports version 0.33 or later, including its pre-releases and
    /// nightlies, whose gRPC server compiles structural tags with xgrammar
    /// (vllm-project/vllm#61892).
    pub(crate) fn compiles_structural_tags(&self) -> bool {
        self.server
            .engine_version
            .parse::<Version>()
            .is_ok_and(|version| version.only_release() >= Version::new([0, 33]))
    }

    pub(crate) fn reads_kv_hint_json(&self) -> bool {
        self.reads_kv_hint_json
    }

    pub(crate) fn rl_capabilities(&self) -> Option<&pb::RlCapabilities> {
        self.server.rl_capabilities.as_ref()
    }

    pub(crate) fn rl_worker_metadata(
        &self,
        admin_base_url: Option<RlAdminBaseUrl>,
        configured_world_size: Option<u32>,
    ) -> Result<RlWorkerMetadata, DynamoError> {
        let parallelism = self.server.parallelism.as_ref().ok_or_else(|| {
            client::protocol_error("RL discovery requires vLLM parallelism metadata")
        })?;
        let tensor_parallel_size = nonzero(parallelism.tensor_parallel_size)
            .ok_or_else(|| client::protocol_error("vLLM reports a tensor-parallel size of zero"))?;
        let pipeline_parallel_size =
            nonzero(parallelism.pipeline_parallel_size).ok_or_else(|| {
                client::protocol_error("vLLM reports a pipeline-parallel size of zero")
            })?;
        let data_parallel_size = nonzero(parallelism.data_parallel_size)
            .ok_or_else(|| client::protocol_error("vLLM reports a data-parallel size of zero"))?;
        let expected_minimum_world_size = tensor_parallel_size
            .checked_mul(pipeline_parallel_size)
            .ok_or_else(|| client::protocol_error("vLLM reports an invalid RL world size"))?;
        let world_size = match u32::try_from(parallelism.world_size).ok().and_then(nonzero) {
            Some(engine_world_size) => {
                if engine_world_size % expected_minimum_world_size != 0 {
                    return Err(client::protocol_error(
                        "vLLM reports an engine world size that is not divisible by TP * PP",
                    ));
                }
                engine_world_size
                    .checked_mul(data_parallel_size)
                    .ok_or_else(|| {
                        client::protocol_error("vLLM reports an invalid RL world size")
                    })?
            }
            None if parallelism.world_size == 0 => {
                let world_size = configured_world_size.ok_or_else(|| {
                    client::invalid_argument(
                        "`rl_world_size` (`--vllm-rl-world-size` on the sidecar) is required when vLLM omits engine world size from gRPC metadata",
                    )
                })?;
                let expected_total_world_size = expected_minimum_world_size
                    .checked_mul(data_parallel_size)
                    .ok_or_else(|| {
                        client::protocol_error("vLLM reports an invalid RL world size")
                    })?;
                if world_size % expected_total_world_size != 0 {
                    return Err(client::invalid_argument(
                        "`rl_world_size` (`--vllm-rl-world-size` on the sidecar) must be divisible by TP * PP * DP",
                    ));
                }
                world_size
            }
            None => {
                return Err(client::protocol_error(
                    "vLLM reports an invalid engine world size",
                ));
            }
        };
        RlWorkerMetadata::new(world_size, admin_base_url)
            .map_err(|error| client::protocol_error(error.to_string()))
    }

    /// The KV hash lookahead to register, logged once. `configured` is
    /// `--vllm-hash-lookahead-tokens`, used only when vLLM does not report its own; a missing
    /// lookahead warns only when the worker routes on KV.
    pub(crate) fn hash_lookahead(
        &self,
        configured: Option<u32>,
        kv_routing: bool,
    ) -> HashLookahead {
        let hash_lookahead = HashLookahead::resolve(
            self.server.num_hash_lookahead_tokens,
            configured,
            kv_routing,
        );
        hash_lookahead.log();
        hash_lookahead
    }

    pub(crate) fn engine_config(
        &self,
        enable_kv_routing: bool,
        hash_lookahead: HashLookahead,
    ) -> Result<EngineConfig, DynamoError> {
        let parallelism = self.server.parallelism.as_ref();
        let kv_cache_block_size = if enable_kv_routing {
            self.kv_cache_block_size()?
        } else {
            None
        };
        Ok(EngineConfig {
            model: self.source.clone(),
            served_model_name: Some(self.served_name.clone()),
            model_aliases: self.identity.aliases.clone(),
            runtime_data: [
                (
                    dynamo_lora::LORA_REQUIRES_REGISTRATION.to_string(),
                    serde_json::Value::Bool(true),
                ),
                (
                    VLLM_INFERENCE_V1_GENERATE_CAPABILITY.to_string(),
                    serde_json::Value::Bool(true),
                ),
            ]
            .into_iter()
            .chain(nonzero(self.server.max_model_len).map(|combined_limit| {
                (
                    TOKEN_BUDGET_RUNTIME_KEY.to_string(),
                    // vLLM rejects prompt overflow but caps oversized output budgets.
                    serde_json::to_value(TokenBudget {
                        combined_limit,
                        reject_prompt_overflow: true,
                        reject_total_overflow: false,
                    })
                    .expect("token budget is serializable"),
                )
            }))
            .collect(),
            llm: Some(LlmRegistration {
                context_length: nonzero(self.server.max_model_len),
                kv_cache_block_size,
                total_kv_blocks: enable_kv_routing
                    .then(|| self.total_kv_blocks_per_rank())
                    .flatten(),
                max_num_seqs: nonzero(self.server.max_running_requests),
                max_num_batched_tokens: nonzero(self.server.max_batched_tokens),
                max_gpu_lora_count: self.supports_lora().then_some(self.max_loras()),
                data_parallel_size: parallelism.map(|_| self.data_parallel_size_local()),
                data_parallel_start_rank: parallelism.map(|_| self.data_parallel_range.start),
                hash_lookahead_tokens: hash_lookahead.tokens(),
                ..Default::default()
            }),
        })
    }

    fn kv_cache_block_size(&self) -> Result<Option<u32>, DynamoError> {
        let Some(block_size) = self.server.effective_attention_block_size else {
            return Ok(nonzero(self.server.kv_block_size));
        };
        let block_size = u32::try_from(block_size)
            .ok()
            .and_then(nonzero)
            .ok_or_else(|| {
                client::protocol_error(format!(
                    "invalid effective_attention_block_size {block_size}; KV routing requires a nonzero size that fits u32"
                ))
            })?;
        Ok(Some(block_size))
    }

    pub(crate) fn data_parallel_range(&self) -> &Range<u32> {
        &self.data_parallel_range
    }

    fn data_parallel_size_local(&self) -> u32 {
        self.data_parallel_range.end - self.data_parallel_range.start
    }

    pub(crate) fn supports_lora(&self) -> bool {
        self.identity.supports_lora && self.identity.max_loras > 0
    }

    pub(crate) fn max_loras(&self) -> u32 {
        self.identity.max_loras
    }

    pub(crate) fn is_base_model_name(&self, name: &str) -> bool {
        name == self.identity.source
            || name == self.identity.served_name
            || self.identity.aliases.iter().any(|alias| alias == name)
    }

    fn total_kv_blocks_per_rank(&self) -> Option<u64> {
        let total_kv_blocks = nonzero(self.server.total_kv_blocks)?;
        let data_parallel_size = u64::from(self.data_parallel_size_local());
        // Control reports total KV blocks across the frontend's local DP engines.
        let per_rank = total_kv_blocks / data_parallel_size;

        if per_rank == 0 {
            tracing::warn!(
                total_kv_blocks,
                data_parallel_size,
                "vLLM reported fewer total KV blocks than DP ranks; publishing one block per rank"
            );
            return Some(1);
        }

        if total_kv_blocks % data_parallel_size != 0 {
            tracing::warn!(
                total_kv_blocks,
                data_parallel_size,
                per_rank,
                "vLLM aggregate KV blocks are not divisible by DP ranks; publishing floor per-rank capacity"
            );
        }

        Some(per_rank)
    }
}

// A zero local size means unknown, including metadata from older Control servers.
fn local_data_parallel_range(
    global_size: u32,
    start: u32,
    local_size: u32,
) -> Result<Range<u32>, DynamoError> {
    if global_size == 0 {
        return Err(client::protocol_error(
            "vLLM reports a data-parallel size of zero",
        ));
    }
    let local_size = match local_size {
        0 if start == 0 => {
            if global_size > 1 {
                tracing::warn!(
                    global_size,
                    "vLLM omits data_parallel_size_local; assuming this frontend hosts the entire DP group. Hybrid deployments require a vLLM build that reports local DP size to avoid registering unhosted ranks and underestimating per-rank KV capacity"
                );
            }
            global_size
        }
        0 => {
            return Err(client::protocol_error(format!(
                "vLLM reports data_parallel_rank {start} without data_parallel_size_local; hybrid rank ownership requires the local-size Control field"
            )));
        }
        size => size,
    };
    let end = start
        .checked_add(local_size)
        .filter(|&end| end <= global_size)
        .ok_or_else(|| {
            client::protocol_error(format!(
                "vLLM reports an invalid local data-parallel range: start {start}, local size {local_size}, global size {global_size}"
            ))
        })?;
    Ok(start..end)
}

fn required(field: &str, value: String) -> Result<String, DynamoError> {
    if value.trim().is_empty() {
        return Err(client::protocol_error(format!(
            "Control returned an empty {field}"
        )));
    }
    Ok(value)
}

fn nonempty(value: String) -> Option<String> {
    (!value.trim().is_empty()).then_some(value)
}

/// Parse `major.minor.patch`, ignoring semver pre-release and build suffixes.
fn parse_proto_version(version: &str) -> Option<(u64, u64, u64)> {
    let core = version.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let mut next = || parts.next()?.parse::<u64>().ok();
    let version = (next()?, next()?, next()?);
    parts.next().is_none().then_some(version)
}

/// Where the KV hash lookahead `L` comes from. With speculative decoding and prefix
/// caching, vLLM hashes blocks over `block_size + L` tokens; the router must use the same `L`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HashLookahead {
    /// vLLM reported `L`, and no different value was configured.
    Reported(u32),
    /// vLLM reported `L`, which wins over a different configured value: vLLM's own value is the
    /// one its block hashes use.
    ReportedOverConfigured { reported: u32, configured: u32 },
    /// vLLM did not report `L`, so the configured value is used.
    Configured(u32),
    /// vLLM did not report `L` and none was configured, so 0 is registered, with a warning:
    /// under speculative decoding the router would match no cached blocks.
    Unknown,
    /// As [`Self::Unknown`], but KV routing is off, so the lookahead does not matter.
    Unrouted,
}

impl HashLookahead {
    fn resolve(reported: Option<u32>, configured: Option<u32>, enable_kv_routing: bool) -> Self {
        match (reported, configured) {
            (Some(reported), Some(configured)) if reported != configured => {
                Self::ReportedOverConfigured {
                    reported,
                    configured,
                }
            }
            (Some(reported), _) => Self::Reported(reported),
            (None, Some(configured)) => Self::Configured(configured),
            (None, None) if enable_kv_routing => Self::Unknown,
            (None, None) => Self::Unrouted,
        }
    }

    fn tokens(self) -> u32 {
        match self {
            Self::Reported(tokens)
            | Self::ReportedOverConfigured {
                reported: tokens, ..
            }
            | Self::Configured(tokens) => tokens,
            Self::Unknown | Self::Unrouted => 0,
        }
    }

    fn log(self) {
        match self {
            Self::Reported(_) | Self::Unrouted => {}
            Self::ReportedOverConfigured {
                reported,
                configured,
            } => tracing::warn!(
                reported,
                configured,
                "vLLM reports its KV hash lookahead, so `--vllm-hash-lookahead-tokens` is ignored; the sidecar registers vLLM's value"
            ),
            Self::Configured(tokens) => tracing::info!(
                hash_lookahead_tokens = tokens,
                "vLLM does not report its KV hash lookahead; registering the value from `--vllm-hash-lookahead-tokens`"
            ),
            // vLLM before 0.36 does not report it (vllm-project/vllm#72932).
            Self::Unknown => tracing::warn!(
                "vLLM does not report its KV hash lookahead (vLLM before 0.36), so the sidecar registers 0. If vLLM runs EAGLE, EAGLE3 or MTP speculative decoding with prefix caching, KV-aware routing will match no cached blocks. Set `--vllm-hash-lookahead-tokens` (or `DYN_VLLM_HASH_LOOKAHEAD_TOKENS`) to vLLM's `num_hash_lookahead_tokens`, or to 0 to silence this warning"
            ),
        }
    }
}

fn nonzero<T>(value: T) -> Option<T>
where
    T: Default + PartialEq,
{
    (value != T::default()).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixtures::{model_info, server_info};
    use serde_json::json;

    #[test]
    fn engine_config_advertises_supported_capabilities() {
        let model =
            DiscoveredModel::from_proto(model_info(), server_info()).expect("valid discovery");
        assert_eq!(
            model
                .engine_config(true, HashLookahead::Unrouted)
                .unwrap()
                .runtime_data
                .get("vllm_inference_v1_generate"),
            Some(&json!(true))
        );
        assert_eq!(
            model
                .engine_config(true, HashLookahead::Unrouted)
                .unwrap()
                .runtime_data
                .get(dynamo_lora::LORA_REQUIRES_REGISTRATION),
            Some(&json!(true))
        );
        // The frontend rejects over-long prompts itself only when this budget is published.
        assert_eq!(
            model
                .engine_config(true, HashLookahead::Unrouted)
                .unwrap()
                .runtime_data
                .get(TOKEN_BUDGET_RUNTIME_KEY),
            Some(&json!({
                "combined_limit": 8192,
                "reject_prompt_overflow": true,
                "reject_total_overflow": false,
            }))
        );
    }

    #[test]
    fn rl_worker_metadata_identifies_zero_parallelism_dimensions() {
        for (dimension, expected) in [
            ("tensor", "tensor-parallel size of zero"),
            ("pipeline", "pipeline-parallel size of zero"),
        ] {
            let mut server = server_info();
            let parallelism = server.parallelism.as_mut().expect("parallelism metadata");
            match dimension {
                "tensor" => parallelism.tensor_parallel_size = 0,
                "pipeline" => parallelism.pipeline_parallel_size = 0,
                _ => unreachable!(),
            }
            let model = DiscoveredModel::from_proto(model_info(), server).expect("valid discovery");
            let error = model.rl_worker_metadata(None, None).unwrap_err();
            assert!(error.to_string().contains(expected));
        }
    }

    #[test]
    fn discovery_rejects_zero_data_parallelism() {
        let mut server = server_info();
        server
            .parallelism
            .as_mut()
            .expect("parallelism metadata")
            .data_parallel_size = 0;

        let error = DiscoveredModel::from_proto(model_info(), server)
            .expect_err("zero data parallelism must fail discovery");

        assert!(error.to_string().contains("data-parallel size of zero"));
    }

    #[test]
    fn startup_compatibility_tracks_proto_0_6_support() {
        let bootstrap = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
        for (version, compatible) in [("0.6.1", true), ("", false)] {
            let mut server = server_info();
            server.proto_version = version.to_string();
            let observed = DiscoveredModel::from_proto(model_info(), server).unwrap();
            assert_eq!(
                bootstrap.ensure_startup_compatible(&observed).is_ok(),
                compatible,
                "{version}"
            );
        }
    }

    #[test]
    fn kv_hint_json_starts_at_vllm_0_36() {
        // `server_info()` reports vllm-proto 0.7.0, as vLLM 0.35.0 does.
        for (engine_version, expected) in
            [("0.35.0", false), ("0.36.0rc0", true), ("test-vllm", false)]
        {
            let mut server = server_info();
            server.engine_version = engine_version.to_string();
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            assert_eq!(model.reads_kv_hint_json(), expected, "{engine_version}");
        }
    }

    #[test]
    fn startup_compatibility_rejects_parallelism_change() {
        let bootstrap = DiscoveredModel::from_proto(model_info(), server_info())
            .expect("valid bootstrap discovery");

        for dimension in ["tensor", "pipeline", "local_dp"] {
            let mut changed_server = server_info();
            let parallelism = changed_server
                .parallelism
                .as_mut()
                .expect("parallelism metadata");
            match dimension {
                "tensor" => parallelism.tensor_parallel_size += 1,
                "pipeline" => parallelism.pipeline_parallel_size += 1,
                "local_dp" => parallelism.data_parallel_size_local = 1,
                _ => unreachable!(),
            }
            let observed = DiscoveredModel::from_proto(model_info(), changed_server)
                .expect("valid startup discovery");

            assert!(
                bootstrap.ensure_startup_compatible(&observed).is_err(),
                "{dimension} parallelism change should be rejected"
            );
        }
    }

    #[test]
    fn discovery_rejects_incompatible_model_metadata() {
        let mut unsupported_api = server_info();
        unsupported_api.api_version = "unsupported".to_string();

        let mut missing_served_name = model_info();
        missing_served_name.served_model_name.clear();

        let mut unsupported_input = model_info();
        unsupported_input.supports_token_ids_input = false;

        for (case, model, server) in [
            ("unsupported API", model_info(), unsupported_api),
            ("missing served name", missing_served_name, server_info()),
            ("unsupported input", unsupported_input, server_info()),
        ] {
            assert!(
                DiscoveredModel::from_proto(model, server).is_err(),
                "{case} metadata should be rejected"
            );
        }
    }

    #[test]
    fn proto_0_6_requires_a_reported_version() {
        for (version, supported) in [
            ("", false),
            ("0.5.0", false),
            ("0.6", false),
            ("not-a-version", false),
            ("0.6.0", true),
            ("0.6.1-rc.1", true),
            ("1.0.0", true),
        ] {
            let mut server = server_info();
            server.proto_version = version.to_string();
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            assert_eq!(model.reports_proto_0_6(), supported, "{version}");
        }
    }

    #[test]
    fn discovery_rejects_nonzero_dp_start_without_local_size() {
        let mut server = server_info();
        let parallelism = server.parallelism.as_mut().unwrap();
        parallelism.data_parallel_size = 8;
        parallelism.data_parallel_rank = 4;
        assert!(DiscoveredModel::from_proto(model_info(), server).is_err());
    }

    #[test]
    fn engine_config_handles_zero_and_inexact_aggregate_kv_capacity() {
        for (aggregate_blocks, expected_per_rank_blocks) in [(0, None), (4097, Some(2048))] {
            let mut server = server_info();
            server.total_kv_blocks = aggregate_blocks;

            let model = DiscoveredModel::from_proto(model_info(), server)
                .expect("valid discovery metadata");
            let registration = model
                .engine_config(true, HashLookahead::Unrouted)
                .unwrap()
                .llm
                .expect("LLM registration");

            assert_eq!(
                registration.total_kv_blocks, expected_per_rank_blocks,
                "aggregate blocks {aggregate_blocks}"
            );
        }
    }

    #[test]
    fn discovered_aliases_lora_and_legacy_parallelism_are_preserved() {
        let model = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
        let config = model.engine_config(true, HashLookahead::Unrouted).unwrap();
        assert_eq!(config.model_aliases, vec!["model-alias"]);
        for name in ["model-source", "served-model", "model-alias"] {
            assert!(model.is_base_model_name(name));
        }
        assert!(!model.is_base_model_name("other-adapter"));
        assert!(model.supports_lora());
        let llm = config.llm.unwrap();
        assert_eq!(llm.max_gpu_lora_count, Some(4));
        let mut info = model_info();
        info.supports_lora = false;
        let server = pb::ServerInfo {
            api_version: "vllm".into(),
            ..Default::default()
        };
        let model = DiscoveredModel::from_proto(info, server).unwrap();
        let llm = model
            .engine_config(true, HashLookahead::Unrouted)
            .unwrap()
            .llm
            .unwrap();
        assert_eq!(llm.max_gpu_lora_count, None);
        assert_eq!(
            (llm.data_parallel_size, llm.data_parallel_start_rank),
            (None, None)
        );
        assert!(!model.supports_lora());
    }

    #[test]
    fn incompatible_bootstrap_identity_and_capabilities_fail_closed() {
        let baseline = DiscoveredModel::from_proto(model_info(), server_info()).unwrap();
        let model_changes: &[fn(&mut pb::ModelInfo)] = &[
            |m| m.model_id = "changed".into(),
            |m| m.served_model_name = "changed".into(),
            |m| m.served_model_aliases.push("changed".into()),
            |m| m.reasoning_parser = "changed".into(),
            |m| m.tool_call_parser = "changed".into(),
            |m| m.supports_lora = false,
        ];
        for change in model_changes {
            let mut info = model_info();
            change(&mut info);
            let observed = DiscoveredModel::from_proto(info, server_info()).unwrap();
            assert!(
                baseline
                    .ensure_startup_compatible(&observed)
                    .unwrap_err()
                    .to_string()
                    .contains("identity changed")
            );
        }
        let mut server = server_info();
        server.rl_capabilities = None;
        let observed = DiscoveredModel::from_proto(model_info(), server).unwrap();
        assert!(
            baseline
                .ensure_startup_compatible(&observed)
                .unwrap_err()
                .to_string()
                .contains("RL capabilities changed")
        );
    }

    #[test]
    fn missing_model_identity_is_rejected() {
        assert!(
            DiscoveredModel::from_proto(
                {
                    let mut info = model_info();
                    info.model_id.clear();
                    info
                },
                server_info()
            )
            .is_err()
        );
    }

    #[test]
    fn local_dp_ownership_requires_a_valid_unambiguous_range() {
        for (global, start, local, expected) in [(2, 0, 0, 0..2), (8, 0, 4, 0..4), (8, 4, 4, 4..8)]
        {
            assert_eq!(
                local_data_parallel_range(global, start, local).unwrap(),
                expected
            );
        }
        for (global, start, local) in [
            (0, 0, 0),
            (8, 4, 0),
            (8, 0, 9),
            (8, 4, 5),
            (u32::MAX, u32::MAX - 1, 4),
        ] {
            assert!(
                local_data_parallel_range(global, start, local).is_err(),
                "invalid range: {start} + {local} of {global}"
            );
        }
    }

    #[test]
    fn model_identity_and_limits_are_preserved() {
        let config = DiscoveredModel::from_proto(model_info(), server_info())
            .unwrap()
            .engine_config(true, HashLookahead::Unrouted)
            .unwrap();
        assert_eq!(config.model, "model-source");
        assert_eq!(config.served_model_name.as_deref(), Some("served-model"));
        let llm = config.llm.expect("LLM registration");
        assert_eq!(llm.context_length, Some(8192));
        assert_eq!(llm.kv_cache_block_size, Some(16));
        assert_eq!(llm.max_num_seqs, Some(128));
        assert_eq!(llm.max_num_batched_tokens, Some(2048));
    }

    #[test]
    fn missing_optional_limits_are_not_invented() {
        let llm = DiscoveredModel::from_proto(
            model_info(),
            pb::ServerInfo {
                api_version: "vllm".into(),
                ..Default::default()
            },
        )
        .unwrap()
        .engine_config(true, HashLookahead::Unrouted)
        .unwrap()
        .llm
        .expect("LLM registration");
        assert_eq!(
            (
                llm.context_length,
                llm.kv_cache_block_size,
                llm.max_num_seqs,
                llm.max_num_batched_tokens,
            ),
            (None, None, None, None)
        );
    }

    #[test]
    fn logical_block_size_and_per_rank_capacity_are_registered() {
        let mut server = server_info();
        server.effective_attention_block_size = Some(64);
        let llm = DiscoveredModel::from_proto(model_info(), server)
            .unwrap()
            .engine_config(true, HashLookahead::Unrouted)
            .unwrap()
            .llm
            .expect("LLM registration");
        assert_eq!(llm.kv_cache_block_size, Some(64));
        assert_eq!(llm.total_kv_blocks, Some(2048));
        assert_eq!(llm.data_parallel_size, Some(2));
        assert_eq!(llm.data_parallel_start_rank, Some(0));
    }

    #[test]
    fn registers_the_reported_hash_lookahead() {
        // (reported by vLLM, `--vllm-hash-lookahead-tokens`, registered)
        for (reported, configured, registered) in [
            (Some(2), None, 2),
            (Some(2), Some(2), 2),
            (Some(2), Some(3), 2),
            (None, Some(3), 3),
            (None, Some(0), 0),
            (None, None, 0),
        ] {
            let mut server = server_info();
            server.num_hash_lookahead_tokens = reported;
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            let llm = model
                .engine_config(true, model.hash_lookahead(configured, true))
                .unwrap()
                .llm
                .expect("LLM registration");
            assert_eq!(
                llm.hash_lookahead_tokens, registered,
                "{reported:?} {configured:?}"
            );
        }
    }

    #[test]
    fn hash_lookahead_names_its_source() {
        use HashLookahead::*;
        // (reported by vLLM, `--vllm-hash-lookahead-tokens`, KV routing, resolved)
        for (reported, configured, kv_routing, expected) in [
            (Some(2), None, true, Reported(2)),
            (Some(2), Some(2), true, Reported(2)),
            (
                Some(2),
                Some(3),
                true,
                ReportedOverConfigured {
                    reported: 2,
                    configured: 3,
                },
            ),
            (None, Some(3), true, Configured(3)),
            (None, Some(0), true, Configured(0)),
            // The only case that warns about a missing lookahead.
            (None, None, true, Unknown),
            (None, None, false, Unrouted),
            (None, Some(3), false, Configured(3)),
        ] {
            assert_eq!(
                HashLookahead::resolve(reported, configured, kv_routing),
                expected,
                "{reported:?} {configured:?} {kv_routing}"
            );
        }
    }

    #[test]
    fn engine_config_uses_effective_attention_block_size() {
        for (case, dcp, physical, reported, expected) in [
            ("DCP=1", 1, 16, Some(16), Ok(Some(16))),
            ("DCP=2", 2, 16, Some(32), Ok(Some(32))),
            ("engine is authoritative", 2, 16, Some(64), Ok(Some(64))),
            ("legacy DCP=1", 1, 16, None, Ok(Some(16))),
            ("legacy DCP=2", 2, 16, None, Ok(Some(16))),
            ("legacy unknown size", 1, 0, None, Ok(None)),
            ("zero", 1, 16, Some(0), Err("nonzero size")),
            (
                "overflow",
                1,
                16,
                Some(u64::from(u32::MAX) + 1),
                Err("fits u32"),
            ),
        ] {
            let mut server = server_info();
            server
                .parallelism
                .as_mut()
                .unwrap()
                .decode_context_parallel_size = dcp;
            server.kv_block_size = physical;
            server.effective_attention_block_size = reported;
            let model = DiscoveredModel::from_proto(model_info(), server).unwrap();
            let result = model.engine_config(true, HashLookahead::Unrouted);
            match expected {
                Ok(size) => {
                    let registration = result.unwrap().llm.unwrap();
                    assert_eq!(registration.kv_cache_block_size, size, "{case}");
                    assert_eq!(registration.total_kv_blocks, Some(2048), "{case}");
                }
                Err(message) => {
                    assert!(result.unwrap_err().to_string().contains(message), "{case}")
                }
            }
            let registration = model
                .engine_config(false, HashLookahead::Unrouted)
                .unwrap()
                .llm
                .unwrap();
            assert_eq!(
                registration.kv_cache_block_size, None,
                "{case}: KV routing disabled"
            );
            assert_eq!(
                registration.total_kv_blocks, None,
                "{case}: KV routing disabled"
            );
        }
    }
}
