// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared Dynamo-to-AISimulate engine configuration boundary.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aisim_core::engine::{
    Backend, EngineConfig, EngineFactory, FittedIterationTiming, IterationMs, RankWork,
    TimingModel, TimingModelConfig, WorkerType,
};
use aisim_core::replay::{ReplayEngineConfig, ReplayEngineFactory, ReplayRoleConfig};
use aisim_core::{
    BackendKind, EstimationMode, ForwardPassMetrics, ForwardPassPerfModel,
    ForwardPassPerfModelConfig, ForwardPassRegressionWorkloadKind, ForwardPassWorkerType,
    ScheduledRequestMetrics,
};
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::Value;

use crate::common::perf_model::PerfModel;
use crate::common::protocols::MockerConfig;

/// Fully materialized rank configuration and its optional process-local
/// external timing provider.
pub(crate) struct EngineComponents {
    pub(crate) args: MockerConfig,
    pub(crate) rank: EngineConfig,
    pub(crate) timing: Option<Arc<dyn TimingModel>>,
}

/// Normalize Dynamo mock-engine arguments and materialize the neutral engine
/// rank contract.
///
/// Attention-DP size remains a grouped-engine concern and is intentionally not
/// copied into [`EngineConfig`].
pub(crate) fn engine_components(
    args: MockerConfig,
    emit_kv_events: bool,
    emit_kv_token_ids: bool,
) -> Result<EngineComponents> {
    let args = args
        .normalized()
        .context("invalid Mocker engine arguments")?;
    let mut rank = args.engine.engine.clone();
    rank.emit_kv_events = emit_kv_events;
    rank.emit_kv_token_ids = emit_kv_token_ids;
    let timing = match args.perf_model.as_ref() {
        PerfModel::Polynomial => None,
        PerfModel::Fixed {
            prefill_ms,
            decode_ms,
        } => {
            rank.timing_model = TimingModelConfig::Fixed {
                prefill_ms: *prefill_ms,
                decode_ms: *decode_ms,
            };
            None
        }
        PerfModel::Interpolated { .. } | PerfModel::Ais { .. } => {
            rank.timing_model = TimingModelConfig::External {
                provider: "dynamo_perf_model".to_string(),
                config: Value::Null,
            };
            Some(Arc::new(DynamoPerfTimingModel {
                inner: Arc::clone(&args.perf_model),
            }) as Arc<dyn TimingModel>)
        }
    };
    Ok(EngineComponents { args, rank, timing })
}

/// Engine components for one offline Replay role. Measured DCP timing
/// receives the exact scheduler totals for the entire iteration. A fitted
/// AIS estimator (`fpm_regression` or `fpm_learned`) whose stores can price every pass the
/// role runs is priced by AISimulate's own iteration timing: one forward-pass
/// query per pass, mixed passes and per-request detail included, as
/// AISimulate's engine replay prices it. One that lacks a store the role
/// needs, such as a model tuned from profiler points that never mix prefill
/// and decode, keeps the callback, which prices a mixed pass as a prefill plus
/// a separate decode pass.
fn offline_replay_components(args: &MockerConfig) -> Result<EngineComponents> {
    let mut components = engine_components(args.clone(), false, false)?;
    let config = components.args.engine.performance_config()?;
    let dcp = config.as_ref().and_then(|config| config.dcp);
    let striped = dcp.is_some_and(|width| width > 1);
    if let Some(config) = &config
        && let Some(width) = dcp.filter(|width| *width > 1)
    {
        validate_dcp_geometry(&components.args, config, width)?;
    }
    let PerfModel::Ais { callback } = components.args.perf_model.as_ref() else {
        ensure!(
            !striped,
            "DCP replay requires a materialized AIS timing model"
        );
        return Ok(components);
    };
    let Some(model) = callback.forward_pass_model() else {
        ensure!(!striped, "DCP replay requires a canonical AIS timing model");
        return Ok(components);
    };
    let Some(provenance) = model.provenance() else {
        ensure!(!striped, "DCP timing model has no provenance");
        return Ok(components);
    };
    if dcp.is_some() {
        ensure!(
            provenance.config.dcp == dcp,
            "DCP timing model must match the replay decode context size"
        );
        let role = replay_role(components.args.worker_type);
        let model_role = provenance.config.worker_type;
        ensure!(
            model_role == role,
            "the DCP timing model is for the {} role, but this engine is {}",
            role_name(model_role),
            role_name(role)
        );
        if provenance.selected_estimation_mode == EstimationMode::FpmInterpolation {
            let prices_iteration = !provenance.config.decoder_replay
                && components.args.decode_speedup_ratio == 1.0
                && components.args.aic_nextn.unwrap_or(0) == 0;
            if prices_iteration {
                components.timing = Some(Arc::new(FpmIterationTiming(model)));
            } else {
                ensure!(
                    !striped,
                    "DCP interpolation requires autoregressive decoding, decoder_replay=false and decode_speedup_ratio=1"
                );
            }
            return Ok(components);
        }
    }
    if !matches!(
        provenance.selected_estimation_mode,
        EstimationMode::FpmRegression | EstimationMode::FpmLearned
    ) {
        return Ok(components);
    }
    // `from_model` takes the role from the model's identity; AISimulate
    // leaves checking it against the engine's role to the embedder.
    let role = replay_role(components.args.worker_type);
    let model_role = provenance.config.worker_type;
    ensure!(
        model_role == role,
        "the fitted AIS model is for the {} role, but this engine is {}",
        role_name(model_role),
        role_name(role),
    );
    let missing = missing_iteration_stores(
        &model,
        role,
        &provenance.config.backend,
        components.args.dp_size,
    );
    if !missing.is_empty() {
        // A retune sweep sets up a replay per candidate and window; say it once
        // at info, then at debug.
        static LOGGED: AtomicBool = AtomicBool::new(false);
        let missing = missing.join(", ");
        let message = "the fitted AIS model lacks workload stores this role needs, \
                       so offline replay keeps callback pricing";
        if LOGGED.swap(true, Ordering::Relaxed) {
            tracing::debug!(role = role_name(role), missing_stores = %missing, "{message}");
        } else {
            tracing::info!(role = role_name(role), missing_stores = %missing, "{message}");
        }
    } else {
        // The cause goes into the message itself: Python shows only the
        // outermost error of a chain.
        let timing = FittedIterationTiming::from_model(model).map_err(|error| {
            anyhow!(
                "invalid fitted AIS timing for the {} role: {error:#}",
                role_name(role)
            )
        })?;
        timing
            .require_replay_role(
                components.args.dp_size,
                components.args.decode_speedup_ratio,
            )
            .map_err(|error| {
                anyhow!(
                    "fitted AIS timing cannot serve the {} role: {error:#}",
                    role_name(role)
                )
            })?;
        components.timing = Some(Arc::new(timing));
    }
    Ok(components)
}

fn validate_dcp_geometry(
    args: &MockerConfig,
    timing: &ForwardPassPerfModelConfig,
    width: u32,
) -> Result<()> {
    let backend = match args.backend {
        Backend::Vllm => BackendKind::Vllm,
        Backend::Sglang => BackendKind::Sglang,
        Backend::Trtllm => BackendKind::Trtllm,
    };
    ensure!(
        timing.backend == backend,
        "DCP timing must match the replay backend"
    );
    ensure!(
        args.tensor_parallel_size.is_multiple_of(width as usize),
        "DCP must divide the replay tensor parallel size"
    );
    ensure!(
        timing.cp_size.unwrap_or(1) == 1,
        "DCP replay requires prefill context parallelism of one"
    );
    ensure!(
        args.num_gpu_blocks_is_explicit,
        "DCP replay requires an explicit num_gpu_blocks"
    );
    let logical_block_size = u32::try_from(args.block_size)
        .context("DCP logical block_size exceeds the router's u32 range")?;
    ensure!(
        timing.kv_block_size == Some(logical_block_size),
        "DCP timing and replay must declare the same logical block_size"
    );
    ensure!(
        args.backend != Backend::Vllm || logical_block_size.is_multiple_of(width),
        "vLLM logical block_size must be a multiple of DCP"
    );
    ensure!(
        args.kv_cache_groups.is_empty(),
        "DCP replay does not support grouped KV cache geometry"
    );
    ensure!(
        args.prefix_match_unit
            .is_none_or(|unit| unit == args.block_size),
        "DCP replay prefix_match_unit must equal the logical block_size"
    );
    Ok(())
}

/// The stores of [`iteration_stores`] that `model` has not made ready, in
/// readiness-report order, as AISimulate names them: the store and why it is
/// not ready, e.g. `contains_locally_mixed (insufficient_data)`.
fn missing_iteration_stores(
    model: &ForwardPassPerfModel,
    role: ForwardPassWorkerType,
    backend: &BackendKind,
    attention_dp: u32,
) -> Vec<String> {
    fn wire_name(value: impl serde::Serialize + std::fmt::Debug) -> String {
        match serde_json::to_value(&value) {
            Ok(Value::String(name)) => name,
            _ => format!("{value:?}"),
        }
    }
    let required = iteration_stores(role, backend, attention_dp);
    model
        .readiness_report()
        .stores
        .into_iter()
        .filter(|store| !store.ready && required.contains(&store.workload_kind))
        .map(|store| match store.not_ready_reason {
            Some(reason) => format!("{} ({})", wire_name(store.workload_kind), wire_name(reason)),
            None => wire_name(store.workload_kind),
        })
        .collect()
}

/// The workload stores `FittedIterationTiming` requires to price every pass a
/// `role` engine with `attention_dp` ranks runs, as AISimulate's
/// `require_iteration_stores` lists them: the role's pure stores, and for an
/// aggregated engine locally mixed passes unless the backend is SGLang, and
/// cross-rank passes when attention DP is above one.
fn iteration_stores(
    role: ForwardPassWorkerType,
    backend: &BackendKind,
    attention_dp: u32,
) -> Vec<ForwardPassRegressionWorkloadKind> {
    use ForwardPassRegressionWorkloadKind::*;
    match role {
        ForwardPassWorkerType::Prefill => vec![PurePrefill],
        ForwardPassWorkerType::Decode => vec![PureDecode],
        ForwardPassWorkerType::Aggregated => {
            let mut stores = vec![PurePrefill, PureDecode];
            if !matches!(backend, BackendKind::Sglang) {
                stores.push(ContainsLocallyMixed);
            }
            if attention_dp > 1 {
                stores.push(CrossRankAggregated);
            }
            stores
        }
    }
}

fn replay_role(worker_type: WorkerType) -> ForwardPassWorkerType {
    match worker_type {
        WorkerType::Aggregated => ForwardPassWorkerType::Aggregated,
        WorkerType::Prefill => ForwardPassWorkerType::Prefill,
        WorkerType::Decode => ForwardPassWorkerType::Decode,
    }
}

fn role_name(role: ForwardPassWorkerType) -> &'static str {
    match role {
        ForwardPassWorkerType::Aggregated => "aggregated",
        ForwardPassWorkerType::Prefill => "prefill",
        ForwardPassWorkerType::Decode => "decode",
    }
}

pub(crate) fn engine_factory(
    rank: EngineConfig,
    timing: Option<Arc<dyn TimingModel>>,
) -> Result<EngineFactory> {
    match timing {
        Some(timing) => EngineFactory::with_timing_model(rank, timing),
        None => EngineFactory::new(rank),
    }
}

fn replay_tensor_parallel_size(args: &MockerConfig) -> Result<u32> {
    u32::try_from(args.tensor_parallel_size)
        .context("Mocker tensor-parallel size exceeds the Replay contract")
}

/// Materialize the serializable engine descriptor and process-local timing
/// provider used by one aggregated Replay invocation.
pub(crate) fn aggregated_replay_setup(
    args: &MockerConfig,
) -> Result<(ReplayEngineConfig, ReplayEngineFactory)> {
    let components = offline_replay_components(args)?;
    let config = ReplayEngineConfig {
        kv_eviction_policy: Default::default(),
        dp_size: components.args.dp_size,
        tensor_parallel_size: replay_tensor_parallel_size(&components.args)?,
        // Mocker does not currently configure prefill context parallelism.
        prefill_context_parallel_size: 1,
        // Mocker arguments reach this boundary with a concrete capacity,
        // whether authored directly or supplied by the Dynamo planner.
        num_gpu_blocks_is_explicit: Some(true),
        rank: components.rank,
        prefill: None,
        decode: None,
    };
    let factory = match components.timing {
        Some(timing) => ReplayEngineFactory::with_timing_model(timing),
        None => ReplayEngineFactory::new(),
    };
    Ok((config, factory))
}

/// Materialize one role's descriptor and its process-local timing provider.
fn replay_role_setup(
    args: &MockerConfig,
) -> Result<(ReplayRoleConfig, Option<Arc<dyn TimingModel>>)> {
    let components = offline_replay_components(args)?;
    let timing = components.timing.clone();
    Ok((role_descriptor(components)?, timing))
}

fn role_descriptor(components: EngineComponents) -> Result<ReplayRoleConfig> {
    Ok(ReplayRoleConfig {
        dp_size: components.args.dp_size,
        tensor_parallel_size: replay_tensor_parallel_size(&components.args)?,
        prefill_context_parallel_size: 1,
        num_gpu_blocks_is_explicit: Some(true),
        rank: components.rank,
    })
}

/// The role descriptor AISim sizes a KV-capacity load from. Sizing reads no timing, so this
/// leaves the role's timing provider, and the checks on a fitted model, to the replay's setup.
pub(crate) fn replay_role_config(args: &MockerConfig) -> Result<ReplayRoleConfig> {
    role_descriptor(engine_components(args.clone(), false, false)?)
}

/// Materialize role-specific descriptors and timing providers for one
/// disaggregated Replay invocation.
pub(crate) fn disaggregated_replay_setup(
    prefill_args: &MockerConfig,
    decode_args: &MockerConfig,
) -> Result<(ReplayEngineConfig, ReplayEngineFactory)> {
    let (prefill_role, prefill_timing) = replay_role_setup(prefill_args)?;
    let (decode_role, decode_timing) = replay_role_setup(decode_args)?;
    let config = ReplayEngineConfig {
        kv_eviction_policy: Default::default(),
        dp_size: prefill_role.dp_size,
        tensor_parallel_size: prefill_role.tensor_parallel_size,
        prefill_context_parallel_size: prefill_role.prefill_context_parallel_size,
        num_gpu_blocks_is_explicit: Some(true),
        rank: prefill_role.rank.clone(),
        prefill: Some(prefill_role),
        decode: Some(decode_role),
    };
    Ok((
        config,
        ReplayEngineFactory::with_optional_role_timing_models(prefill_timing, decode_timing),
    ))
}

struct DynamoPerfTimingModel {
    inner: Arc<PerfModel>,
}

/// Match the whole-model path of AISimulate's `AicTimingModel::rank_query`.
struct FpmIterationTiming(Arc<ForwardPassPerfModel>);

impl TimingModel for FpmIterationTiming {
    fn predict_prefill_ms(&self, _: usize, _: usize, _: usize) -> Result<f64> {
        anyhow::bail!("DCP interpolation requires whole-iteration replay timing")
    }

    fn predict_decode_ms(&self, _: usize, _: usize, _: usize, _: usize) -> Result<f64> {
        anyhow::bail!("DCP interpolation requires whole-iteration replay timing")
    }

    fn prices_phases(&self) -> bool {
        false
    }

    fn predict_iteration_ms(&self, ranks: &[RankWork]) -> Result<Option<IterationMs>> {
        let metrics = ranks
            .iter()
            .map(|rank| {
                let mut scheduled = ScheduledRequestMetrics::default();
                if let Some(prefill) = &rank.prefill
                    && prefill.totals.batch_size > 0
                    && prefill.totals.new_tokens > 0
                {
                    scheduled.num_prefill_requests = prefill.totals.batch_size.try_into()?;
                    scheduled.sum_prefill_tokens = prefill.totals.new_tokens.try_into()?;
                    scheduled.sum_prefill_kv_tokens = prefill.totals.prefix_tokens.try_into()?;
                }
                if let Some(decode) = &rank.decode
                    && decode.batch_size > 0
                {
                    // The scheduler counts the current token. FPM indexes past logical KV.
                    let past_kv = decode
                        .active_kv_tokens
                        .checked_sub(decode.batch_size)
                        .context("DCP decode context must include one current token per request")?;
                    scheduled.num_decode_requests = decode.batch_size.try_into()?;
                    scheduled.sum_decode_kv_tokens =
                        past_kv.min(decode.kv_bound_tokens).try_into()?;
                }
                Ok(ForwardPassMetrics {
                    dp_rank: rank.dp_rank,
                    scheduled_requests: scheduled,
                    ..Default::default()
                })
            })
            .collect::<Result<Vec<_>>>()
            .context("invalid DCP replay iteration metrics")?;
        let duration = self
            .0
            .estimate_forward_pass_time_ms(&metrics)?
            .context("AIS timing model has no estimate for the DCP iteration")?;
        Ok(Some(IterationMs::new(duration)))
    }
}

impl TimingModel for DynamoPerfTimingModel {
    fn predict_prefill_ms(
        &self,
        batch_size: usize,
        mean_isl: usize,
        mean_prefix: usize,
    ) -> Result<f64> {
        self.inner
            .predict_prefill_time(batch_size, mean_isl, mean_prefix)
    }

    fn predict_decode_ms(
        &self,
        batch_size: usize,
        active_kv_tokens: usize,
        mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> Result<f64> {
        self.inner.predict_decode_time(
            batch_size,
            active_kv_tokens,
            mean_context_length,
            total_kv_tokens,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use aisim_core::engine::generalized::EngineIdentity;
    use aisim_core::replay::WorkerStage;
    use ndarray_interp::InterpolateError;

    use super::*;
    use crate::common::perf_model::{AisCallback, DecodeInterpolator, PrefillInterpolator};
    use crate::common::protocols::NativeHostOffloadConfig;
    use aisim_core::engine::generalized::SchedulerCommand;
    use aisim_core::engine::{Backend, Command, Engine, Request, SglangSchedulePolicy};

    struct EchoPrefill;

    impl PrefillInterpolator for EchoPrefill {
        fn interp(&self, x: f64) -> std::result::Result<f64, InterpolateError> {
            Ok(x)
        }
    }

    struct EchoDecode;

    impl DecodeInterpolator for EchoDecode {
        fn interp(&self, x: f64, y: f64) -> std::result::Result<f64, InterpolateError> {
            Ok(x + y)
        }
    }

    struct EchoAis;

    impl AisCallback for EchoAis {
        fn predict_prefill(
            &self,
            batch_size: usize,
            _effective_isl: usize,
            _prefix: usize,
        ) -> Result<f64> {
            Ok(batch_size as f64)
        }

        fn predict_decode(&self, batch_size: usize, _isl: usize, _osl: usize) -> Result<f64> {
            Ok(batch_size as f64)
        }
    }

    #[test]
    fn vllm_defaults_materialize_once_at_the_shared_boundary() {
        let mut args = MockerConfig::from_value(serde_json::json!({})).unwrap();
        args.kv_transfer_bytes_per_token = Some(4096);
        args.kv_cache_bytes_per_token = Some(1024);
        let components = engine_components(args, true, true).unwrap();

        assert_eq!(components.args.block_size, 64);
        assert_eq!(components.rank.backend, Backend::Vllm);
        assert_eq!(components.rank.block_size, 64);
        assert_eq!(components.rank.kv_transfer_bytes_per_token, Some(4096));
        assert_eq!(components.rank.kv_cache_bytes_per_token, Some(1024));
        assert!(components.rank.emit_kv_events);
        assert!(components.rank.emit_kv_token_ids);
        assert_eq!(components.rank.timing_model, TimingModelConfig::Polynomial);
        assert!(components.timing.is_none());
    }

    #[test]
    fn replay_json_keeps_transfer_and_cache_geometry_independent() {
        let args: MockerConfig = serde_json::from_value(serde_json::json!({
            "engine": {
                "kv_transfer_bytes_per_token": 4096,
                "kv_cache_bytes_per_token": 1024,
            }
        }))
        .unwrap();
        let components = engine_components(args, false, false).unwrap();
        assert_eq!(components.rank.kv_transfer_bytes_per_token, Some(4096));
        assert_eq!(components.rank.kv_cache_bytes_per_token, Some(1024));
    }

    #[test]
    fn dcp_replay_rejects_missing_or_inconsistent_logical_cache_geometry() {
        let raw = serde_json::json!({
            "tensor_parallel_size": 4,
            "engine": {
                "block_size": 128,
                "num_gpu_blocks": 16,
                "timing_model": {"type": "external", "provider": "ais", "config": {
                    "model": "test/model", "system": "test-gpu", "backend": "vllm",
                    "backend_version": "test-version", "worker_type": "aggregated",
                    "tp": 4, "dcp": 2, "kv_block_size": 128
                }}
            }
        });
        let mut args = MockerConfig::from_value(raw).unwrap();
        args.block_size = 64;
        let error = aggregated_replay_setup(&args).err().unwrap();
        assert!(error.to_string().contains("same logical block_size"));

        args.block_size = 128;
        args.num_gpu_blocks_is_explicit = false;
        let error = aggregated_replay_setup(&args).err().unwrap();
        assert!(error.to_string().contains("explicit num_gpu_blocks"));
    }

    #[test]
    fn native_host_offload_preserves_explicit_cache_geometry() {
        let mut args = MockerConfig::from_value(serde_json::json!({
            "engine": {
                "kv_transfer_bytes_per_token": 4096,
                "kv_cache_bytes_per_token": 2048,
                "native_host_offload": NativeHostOffloadConfig::new(8)
            }
        }))
        .unwrap();
        args.kv_transfer_bytes_per_token = Some(8192);
        let components = engine_components(args, false, false).unwrap();
        assert_eq!(components.rank.kv_cache_bytes_per_token, Some(2048));
        assert_eq!(components.rank.kv_transfer_bytes_per_token, Some(8192));
    }

    #[test]
    fn backend_specific_fields_match_the_engine_contract() {
        let sglang = MockerConfig::from_json_str(
            r#"{"engine": {"sglang": {"schedule_policy": "lpm", "max_prefill_tokens": 512, "chunked_prefill_size": 256, "clip_max_new_tokens": 128, "schedule_conservativeness": 0.5}, "backend": "sglang", "block_size": 8}}"#,
        )
        .unwrap();
        let components = engine_components(sglang, false, false).unwrap();
        assert_eq!(components.rank.backend, Backend::Sglang);
        assert_eq!(components.rank.block_size, 8);
        assert_eq!(
            components.rank.sglang.schedule_policy,
            SglangSchedulePolicy::Lpm
        );
        assert_eq!(components.rank.sglang.chunked_prefill_size, 256);

        let trtllm = MockerConfig::from_json_str(r#"{"engine": {"backend": "trtllm"}}"#).unwrap();
        let components = engine_components(trtllm, false, false).unwrap();
        assert_eq!(components.rank.backend, Backend::Trtllm);
        assert_eq!(components.rank.block_size, 32);
    }

    #[test]
    fn polynomial_builds_replay_and_live_engines_without_an_external_provider() {
        let args = MockerConfig::from_value(serde_json::json!({})).unwrap();
        let components = engine_components(args.clone(), false, false).unwrap();
        assert_eq!(components.rank.timing_model, TimingModelConfig::Polynomial);
        assert!(components.timing.is_none());

        engine_factory(components.rank, components.timing)
            .unwrap()
            .build(EngineIdentity::new(0), NonZeroU32::MIN)
            .unwrap();

        let (config, replay_factory) = aggregated_replay_setup(&args).unwrap();
        assert_eq!(config.rank.timing_model, TimingModelConfig::Polynomial);
        replay_factory
            .role_factory(&config, WorkerStage::Aggregated, false)
            .unwrap()
            .build(0)
            .unwrap();
    }

    #[test]
    fn public_fixed_timing_materializes_as_builtin_engine_timing() {
        let args = MockerConfig::from_json_str(
            r#"{"engine": {"timing_model": {"type": "fixed", "prefill_ms": 2.5, "decode_ms": 0.5}, "backend": "vllm"}}"#,
        )
        .unwrap();
        let components = engine_components(args, false, false).unwrap();

        assert_eq!(
            components.rank.timing_model,
            TimingModelConfig::Fixed {
                prefill_ms: 2.5,
                decode_ms: 0.5,
            }
        );
        assert!(components.timing.is_none());
    }

    #[test]
    fn npz_and_ais_models_use_the_external_timing_adapter() {
        let models = [
            PerfModel::Interpolated {
                prefill_interp: Arc::new(EchoPrefill),
                decode_interp: Arc::new(EchoDecode),
            },
            PerfModel::from_ais_callback(Arc::new(EchoAis)),
        ];

        for model in models {
            let mut args = MockerConfig::from_value(serde_json::json!({})).unwrap();
            args.perf_model = Arc::new(model);
            let components = engine_components(args, false, false).unwrap();

            assert!(matches!(
                components.rank.timing_model,
                TimingModelConfig::External { ref provider, .. }
                    if provider == "dynamo_perf_model"
            ));
            let timing = components.timing.as_ref().map(Arc::clone);
            assert!(timing.is_some());
            engine_factory(components.rank, timing)
                .unwrap()
                .build(EngineIdentity::new(0), NonZeroU32::MIN)
                .unwrap();
        }
    }

    #[test]
    fn disaggregated_roles_resolve_builtin_and_external_timing_independently() {
        let prefill_args = MockerConfig::from_value(serde_json::json!({})).unwrap();
        let mut decode_args = MockerConfig::from_value(serde_json::json!({})).unwrap();
        decode_args.perf_model = Arc::new(PerfModel::from_ais_callback(Arc::new(EchoAis)));

        let (config, factory) = disaggregated_replay_setup(&prefill_args, &decode_args).unwrap();
        let prefill = config.prefill.as_ref().unwrap();
        let decode = config.decode.as_ref().unwrap();
        assert_eq!(prefill.rank.timing_model, TimingModelConfig::Polynomial);
        assert!(matches!(
            decode.rank.timing_model,
            TimingModelConfig::External { ref provider, .. }
                if provider == "dynamo_perf_model"
        ));

        factory
            .role_factory(&config, WorkerStage::Prefill, false)
            .unwrap()
            .build(0)
            .unwrap();
        factory
            .role_factory(&config, WorkerStage::Decode, false)
            .unwrap()
            .build(0)
            .unwrap();
    }

    /// A callback that prices every query at 1 ms and carries `model`.
    struct FittedEcho(Arc<ForwardPassPerfModel>);

    impl AisCallback for FittedEcho {
        fn predict_prefill(&self, _: usize, _: usize, _: usize) -> Result<f64> {
            Ok(1.0)
        }

        fn predict_decode(&self, _: usize, _: usize, _: usize) -> Result<f64> {
            Ok(1.0)
        }

        fn forward_pass_model(&self) -> Option<Arc<ForwardPassPerfModel>> {
            Some(Arc::clone(&self.0))
        }
    }

    /// Mocker arguments whose AIS callback carries an aggregated vLLM learned
    /// model: pure prefill 10 ms, pure decode 5 ms, and, when `mixed`, a pass
    /// that computes both 7 ms. The callback prices every query at 1 ms. The
    /// artifact lives in `dir`.
    fn fitted_ais_args(dir: &std::path::Path, mixed: bool) -> MockerConfig {
        let artifact = dir.join("learned.json");
        let store = |ms: f64| serde_json::json!({"baseline": ms, "trees": []});
        let mut stores = serde_json::json!({
            "pure_prefill": store(10.0),
            "pure_decode": store(5.0),
        });
        if mixed {
            stores["contains_locally_mixed"] = store(7.0);
        }
        std::fs::write(
            &artifact,
            serde_json::json!({
                "schema": "aic_fpm_learned_forward_perf", "schema_version": 1,
                "worker_type": "aggregated", "target": "ms",
                "features": ["num_decode_requests"], "metadata": {},
                "stores": stores,
            })
            .to_string(),
        )
        .unwrap();
        let config = serde_json::json!({
            "model": "test/model", "system": "test-gpu", "backend": "vllm",
            "backend_version": "test-version", "worker_type": "aggregated",
            "estimation_mode": "fpm_learned",
            "estimator_config": {
                "fpm_learned": {"artifact_path": artifact, "adaptation": "frozen"},
                "correction": {"enabled": false},
            },
        });
        let model =
            ForwardPassPerfModel::best_available(serde_json::from_value(config.clone()).unwrap())
                .unwrap();
        let mut args = MockerConfig::from_value(serde_json::json!({
            "engine": {"timing_model": {"type": "external", "provider": "ais", "config": config}}
        }))
        .unwrap();
        args.perf_model = Arc::new(PerfModel::from_ais_callback(Arc::new(FittedEcho(
            Arc::new(model),
        ))));
        args
    }

    #[test]
    fn offline_replay_prices_a_fitted_ais_mixed_pass_as_one_query() {
        let dir = tempfile::tempdir().unwrap();
        let args = fitted_ais_args(dir.path(), true);

        let (config, factory) = aggregated_replay_setup(&args).unwrap();
        let mut engine = factory
            .role_factory(&config, WorkerStage::Aggregated, false)
            .unwrap()
            .build(0)
            .unwrap();
        let submit = |engine: &mut Engine, id: u128, now_ms: f64| {
            let request = Request {
                request_id: uuid::Uuid::from_u128(id),
                tokens: (0..40).collect(),
                max_output_tokens: 4,
                output_token_ids: None,
                session_id: None,
                cache_salt: None,
                images: Vec::new(),
                kv_hint: None,
            };
            engine
                .apply_command_effects(SchedulerCommand::new(0, Command::Submit(request)), now_ms)
                .unwrap();
        };
        // The second prompt arrives while the first decodes, so one pass mixes.
        submit(&mut engine, 1, 0.0);
        let (mut now_ms, mut mixed_passes) = (0.0, 0);
        for pass in 0.. {
            assert!(pass < 32, "the engine never idled");
            if pass == 1 {
                submit(&mut engine, 2, now_ms);
            }
            let Some(started) = engine.execute_pass(now_ms).unwrap() else {
                break;
            };
            let completed = engine
                .complete_pass(started.pass_id, started.end_ms)
                .unwrap();
            let work = &completed.effects.by_rank[0].effects.forward_pass_metrics;
            let expected_ms = match (work.num_prefill_requests > 0, work.num_decode_requests > 0) {
                (true, true) => {
                    mixed_passes += 1;
                    7.0
                }
                (true, false) => 10.0,
                (false, _) => 5.0,
            };
            assert_eq!(
                started.end_ms - now_ms,
                expected_ms,
                "pass {pass}: {work:?}"
            );
            now_ms = started.end_ms;
        }
        assert_eq!(mixed_passes, 1);
    }

    #[test]
    fn offline_replay_refuses_a_fitted_ais_model_with_a_decode_speedup() {
        let dir = tempfile::tempdir().unwrap();
        let mut args = fitted_ais_args(dir.path(), true);
        args.decode_speedup_ratio = 2.0;

        // `{}` shows only the outermost error, as the Python binding does, so
        // the role and AISimulate's reason must both be in it.
        let error = aggregated_replay_setup(&args).err().unwrap().to_string();
        assert!(
            error.contains("fitted AIS timing cannot serve the aggregated role: ")
                && error.contains("decode_speedup_ratio"),
            "{error}"
        );
    }

    #[test]
    fn offline_replay_refuses_a_fitted_ais_model_built_for_another_role() {
        let dir = tempfile::tempdir().unwrap();
        let prefill_args = MockerConfig::from_value(serde_json::json!({
            "engine": {"worker_type": "prefill"}
        }))
        .unwrap();
        // The configured identity says decode, so the launch check passes,
        // but the callback's model was built for an aggregated engine.
        let mut decode_args = fitted_ais_args(dir.path(), true);
        decode_args.worker_type = WorkerType::Decode;
        let TimingModelConfig::External { config, .. } =
            &mut decode_args.engine.engine.timing_model
        else {
            panic!("the fixture configures an external AIS timing model");
        };
        config["worker_type"] = serde_json::json!("decode");

        let error = format!(
            "{:#}",
            disaggregated_replay_setup(&prefill_args, &decode_args)
                .err()
                .unwrap()
        );
        assert!(
            error.contains(
                "the fitted AIS model is for the aggregated role, but this engine is decode"
            ),
            "{error}"
        );
    }

    #[test]
    fn offline_replay_keeps_the_callback_for_a_fitted_ais_model_without_mixed_passes() {
        // Like a model tuned from profiler points: no locally mixed store, so
        // AISimulate's iteration timing cannot price an aggregated vLLM pass.
        let dir = tempfile::tempdir().unwrap();
        let args = fitted_ais_args(dir.path(), false);

        let (config, factory) = aggregated_replay_setup(&args).unwrap();
        let mut engine = factory
            .role_factory(&config, WorkerStage::Aggregated, false)
            .unwrap()
            .build(0)
            .unwrap();
        let request = Request {
            request_id: uuid::Uuid::from_u128(1),
            tokens: (0..40).collect(),
            max_output_tokens: 4,
            output_token_ids: None,
            session_id: None,
            cache_salt: None,
            images: Vec::new(),
            kv_hint: None,
        };
        engine
            .apply_command_effects(SchedulerCommand::new(0, Command::Submit(request)), 0.0)
            .unwrap();
        let prefill = engine.execute_pass(0.0).unwrap().unwrap();

        // The callback prices the prefill pass at 1 ms; the fitted store would
        // price it at 10 ms.
        assert_eq!(prefill.end_ms, 1.0);
    }

    #[test]
    fn missing_iteration_stores_names_the_stores_an_aggregated_role_lacks() {
        let model = |mixed: bool, dir: &std::path::Path| {
            let args = fitted_ais_args(dir, mixed);
            let PerfModel::Ais { callback } = args.perf_model.as_ref() else {
                panic!("the fixture configures an AIS callback");
            };
            callback.forward_pass_model().unwrap()
        };
        let (with_mixed, without_mixed) =
            (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let complete = model(true, with_mixed.path());
        let profiled = model(false, without_mixed.path());
        let aggregated = ForwardPassWorkerType::Aggregated;

        assert!(missing_iteration_stores(&complete, aggregated, &BackendKind::Vllm, 1).is_empty());
        assert_eq!(
            missing_iteration_stores(&profiled, aggregated, &BackendKind::Vllm, 1),
            ["contains_locally_mixed (untrained_forest_store)"]
        );
        // SGLang never computes prefill and decode in one pass.
        assert!(
            missing_iteration_stores(&profiled, aggregated, &BackendKind::Sglang, 1).is_empty()
        );
        // Attention DP above one also needs cross-rank passes.
        assert_eq!(
            missing_iteration_stores(&complete, aggregated, &BackendKind::Vllm, 2),
            ["cross_rank_aggregated (untrained_forest_store)"]
        );
    }
}
