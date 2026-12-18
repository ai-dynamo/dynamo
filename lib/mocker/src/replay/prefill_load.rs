// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prefill load estimation from the replayed engine's own timing.
//!
//! A router that decays in-flight prefill needs the expected prefill duration
//! of each request it admits. In replay the engines' timing is known, so the
//! router can use it instead of a separate perf model.

use std::sync::Arc;
use std::time::Duration;

use aisim_core::engine::{Backend, EngineConfig, TimingModel, TimingModelConfig};
use aisim_core::{ForwardPassMetrics, ForwardPassPerfModel};
use anyhow::{Context, Result, ensure};
use dynamo_scheduler::host::PrefillLoadEstimator;

use super::ReplayPrefillLoadEstimator;
use crate::common::perf_model::PerfModel;
use crate::common::protocols::MockerConfig;
use crate::engine_adapter::offline_replay_components;

/// Build a prefill load estimator that prices a request the way the offline
/// replay engine described by `args` prices it on an idle worker: one pass per
/// prefill chunk, scaled by the engine's speedup ratio, plus SGLang's serial
/// batch-selection time per pass.
pub fn engine_prefill_load_estimator(args: &MockerConfig) -> Result<ReplayPrefillLoadEstimator> {
    let components = offline_replay_components(args)?;
    let rank = &components.rank;
    let timing = match components.timing {
        Some(timing) if timing.prices_phases() => PassTiming::External(timing),
        // A fitted AIS model prices whole iterations only.
        Some(_) => {
            let PerfModel::Ais { callback } = components.args.perf_model.as_ref() else {
                anyhow::bail!("iteration timing without a fitted AIS model");
            };
            let model = callback
                .forward_pass_model()
                .context("iteration timing without a fitted AIS model")?;
            PassTiming::Fitted {
                model,
                attention_dp: components.args.dp_size.max(1) as usize,
            }
        }
        None => match &rank.timing_model {
            TimingModelConfig::Polynomial => PassTiming::Polynomial,
            TimingModelConfig::Fixed { prefill_ms, .. } => PassTiming::Fixed(*prefill_ms),
            TimingModelConfig::External { provider, .. } => {
                anyhow::bail!("timing provider '{provider}' is not materialized")
            }
        },
    };
    ensure!(
        rank.speedup_ratio.is_finite() && rank.speedup_ratio >= 0.0,
        "speedup_ratio must be finite and non-negative, got {}",
        rank.speedup_ratio
    );
    let pass_overhead_ms = match rank.backend {
        Backend::Sglang => rank.sglang.scheduler_select_time_ms,
        Backend::Vllm | Backend::Trtllm => 0.0,
    };
    Ok(Arc::new(EnginePrefillLoadEstimator {
        timing,
        chunk_tokens: prefill_chunk_tokens(rank),
        speedup_ratio: rank.speedup_ratio,
        pass_overhead_ms,
    }))
}

/// Tokens one pass computes for a lone prefill request.
fn prefill_chunk_tokens(rank: &EngineConfig) -> usize {
    let chunk = match rank.backend {
        // `max_prefill_tokens` limits admission after a request, not its chunk.
        Backend::Sglang => rank.sglang.chunked_prefill_size,
        Backend::Vllm | Backend::Trtllm if rank.enable_chunked_prefill => {
            rank.max_num_batched_tokens
        }
        Backend::Vllm | Backend::Trtllm => usize::MAX,
    };
    chunk.max(1)
}

enum PassTiming {
    Polynomial,
    Fixed(f64),
    External(Arc<dyn TimingModel>),
    /// A fitted AIS model, queried with the forward-pass metrics the replay
    /// engine sends it for a pass that computes one prefill chunk.
    Fitted {
        model: Arc<ForwardPassPerfModel>,
        attention_dp: usize,
    },
}

impl PassTiming {
    fn prefill_pass_ms(&self, new_tokens: usize, prefix_tokens: usize) -> Result<f64> {
        match self {
            // aisim-core keeps its polynomial private; the engine-parity test
            // below fails if the two drift apart.
            Self::Polynomial => {
                let tokens = new_tokens as f64;
                Ok(4.209989e-07 * tokens * tokens + 1.518344e-02 * tokens + 1.650142e+01)
            }
            Self::Fixed(prefill_ms) => Ok(*prefill_ms),
            Self::External(timing) => {
                timing.predict_prefill_totals_ms(1, new_tokens, prefix_tokens)
            }
            // aisim-core builds this query privately; the fitted engine-parity
            // test below fails if the two drift apart. A model that reads no
            // per-request detail ignores it.
            Self::Fitted {
                model,
                attention_dp,
            } => {
                let mut ranks = vec![ForwardPassMetrics::default(); *attention_dp];
                for (dp_rank, metrics) in ranks.iter_mut().enumerate() {
                    metrics.dp_rank = u32::try_from(dp_rank)?;
                }
                let scheduled = &mut ranks[0].scheduled_requests;
                scheduled.num_prefill_requests = 1;
                scheduled.sum_prefill_tokens = u32::try_from(new_tokens)?;
                scheduled.sum_prefill_kv_tokens = u32::try_from(prefix_tokens)?;
                scheduled.extend_lengths = Some(vec![new_tokens as u64]);
                scheduled.past_kv_lengths = Some(vec![prefix_tokens as u64]);
                model
                    .estimate_forward_pass_time_ms(&ranks)
                    .context("fitted AIS prefill prediction failed")?
                    .context("the fitted AIS model has no estimate for a prefill pass")
            }
        }
    }
}

struct EnginePrefillLoadEstimator {
    timing: PassTiming,
    chunk_tokens: usize,
    speedup_ratio: f64,
    /// Serial time after each pass's forward, not scaled by the speedup ratio.
    pass_overhead_ms: f64,
}

impl PrefillLoadEstimator for EnginePrefillLoadEstimator {
    fn predict_prefill_duration(
        &self,
        batch_size: usize,
        effective_isl: usize,
        prefix: usize,
    ) -> Result<Duration> {
        let mut remaining = batch_size.saturating_mul(effective_isl);
        let mut computed = prefix;
        let mut total_ms = 0.0;
        let mut passes = 0usize;
        while remaining > 0 {
            let chunk = remaining.min(self.chunk_tokens);
            let pass_ms = self.timing.prefill_pass_ms(chunk, computed)?;
            ensure!(
                pass_ms.is_finite() && pass_ms >= 0.0,
                "prefill timing returned invalid duration {pass_ms}ms"
            );
            total_ms += pass_ms;
            computed += chunk;
            remaining -= chunk;
            passes += 1;
        }
        if self.speedup_ratio > 0.0 {
            total_ms /= self.speedup_ratio;
        }
        total_ms += self.pass_overhead_ms * passes as f64;
        Ok(Duration::try_from_secs_f64(total_ms / 1_000.0)?)
    }
}

#[cfg(test)]
mod tests {
    use uuid::Uuid;

    use super::*;
    use crate::common::perf_model::{AisCallback, PerfModel};
    use crate::common::protocols::DirectRequest;
    use crate::replay::simulate_trace_requests;

    fn args(engine: serde_json::Value) -> MockerConfig {
        MockerConfig::from_value(serde_json::json!({ "engine": engine })).unwrap()
    }

    fn lone_request_ttft_ms(args: &MockerConfig, prompt_tokens: usize) -> f64 {
        let request = DirectRequest {
            tokens: (0..prompt_tokens as u32).collect(),
            max_output_tokens: 1,
            uuid: Some(Uuid::from_u128(1)),
            arrival_timestamp_ms: Some(0.0),
            ..Default::default()
        };
        let report = simulate_trace_requests(args.clone(), vec![request], 1, 1.0).unwrap();
        assert_eq!(report.request_counts.completed_requests, 1);
        report.latency.ttft.mean_ms
    }

    fn predicted_ms(args: &MockerConfig, prompt_tokens: usize) -> f64 {
        engine_prefill_load_estimator(args)
            .unwrap()
            .predict_prefill_duration(1, prompt_tokens, 0)
            .unwrap()
            .as_secs_f64()
            * 1_000.0
    }

    /// The engine's per-pass overhead makes a chunked prompt cost more than
    /// one pass, so this shows the configured chunk size took effect.
    fn assert_chunked(chunked: &MockerConfig, prompt_tokens: usize) {
        let one_pass = args(serde_json::json!({ "max_num_batched_tokens": null }));
        assert!(predicted_ms(chunked, prompt_tokens) > predicted_ms(&one_pass, prompt_tokens));
    }

    fn assert_matches_engine(args: MockerConfig, prompt_tokens: usize) {
        let measured = lone_request_ttft_ms(&args, prompt_tokens);
        let predicted = predicted_ms(&args, prompt_tokens);
        assert!(
            (measured - predicted).abs() <= 1e-6 * measured.max(1.0),
            "engine TTFT {measured}ms, estimator {predicted}ms"
        );
    }

    #[test]
    fn polynomial_estimate_matches_engine_for_chunked_prefill() {
        let args = args(serde_json::json!({
            "block_size": 16,
            "max_num_batched_tokens": 256
        }));
        assert_chunked(&args, 1_000);
        assert_matches_engine(args, 1_000);
    }

    #[test]
    fn polynomial_estimate_matches_engine_for_a_single_pass() {
        let args = args(serde_json::json!({ "block_size": 16, "speedup_ratio": 2.0 }));
        assert_matches_engine(args, 1_000);
    }

    #[test]
    fn polynomial_estimate_matches_sglang_engine_for_chunked_prefill() {
        let args = args(serde_json::json!({
            "backend": "sglang",
            "block_size": 16,
            "num_gpu_blocks": 512,
            "sglang": { "chunked_prefill_size": 256 }
        }));
        assert_chunked(&args, 1_000);
        assert_matches_engine(args, 1_000);
    }

    #[test]
    fn sglang_estimate_includes_batch_selection_time() {
        let args = args(serde_json::json!({
            "backend": "sglang",
            "block_size": 16,
            "num_gpu_blocks": 512,
            "sglang": { "chunked_prefill_size": 256, "scheduler_select_time_ms": 5.0 }
        }));
        assert_matches_engine(args, 1_000);
    }

    #[test]
    fn fixed_estimate_matches_engine() {
        let args = args(serde_json::json!({
            "block_size": 16,
            "max_num_batched_tokens": 256,
            "timing_model": { "type": "fixed", "prefill_ms": 7.0, "decode_ms": 3.0 }
        }));
        assert_matches_engine(args, 1_000);
    }

    #[test]
    fn sglang_max_prefill_tokens_does_not_cap_a_lone_chunk() {
        let args = args(serde_json::json!({
            "backend": "sglang",
            "block_size": 16,
            "num_gpu_blocks": 512,
            "timing_model": { "type": "fixed", "prefill_ms": 7.0, "decode_ms": 3.0 },
            "sglang": {
                "chunked_prefill_size": 2048,
                "max_prefill_tokens": 256,
                "scheduler_select_time_ms": 0.0
            }
        }));
        assert_eq!(predicted_ms(&args, 1_024), 7.0);
        assert_matches_engine(args, 1_024);
    }

    #[test]
    fn fitted_estimate_matches_engine() {
        let dir = tempfile::tempdir().unwrap();
        let args = crate::engine_adapter::tests::fitted_ais_args(dir.path(), true);
        assert_eq!(predicted_ms(&args, 40), 10.0);
        assert_matches_engine(args, 40);
    }

    #[test]
    fn tiny_speedup_ratio_is_an_error_not_a_panic() {
        let args = args(serde_json::json!({ "speedup_ratio": 1e-300 }));
        let estimator = engine_prefill_load_estimator(&args).unwrap();
        assert!(estimator.predict_prefill_duration(1, 1_000, 0).is_err());
    }

    /// Prices a pass by the tokens it computes and the KV it reads, so a
    /// wrong chunk prefix shows up in the estimate.
    struct LinearAis;

    impl AisCallback for LinearAis {
        fn predict_prefill(&self, batch_size: usize, isl: usize, prefix: usize) -> Result<f64> {
            Ok(2.0 + 0.01 * (batch_size * isl) as f64 + 0.001 * prefix as f64)
        }

        fn predict_decode(&self, _: usize, _: usize, _: usize) -> Result<f64> {
            Ok(1.0)
        }
    }

    #[test]
    fn external_estimate_matches_engine_for_chunked_prefill() {
        let mut args = args(serde_json::json!({
            "block_size": 16,
            "max_num_batched_tokens": 256
        }));
        args.perf_model = Arc::new(PerfModel::from_ais_callback(Arc::new(LinearAis)));
        assert_matches_engine(args, 1_000);
    }

    #[test]
    fn cached_prefix_only_prices_new_tokens() {
        let args = args(serde_json::json!({ "max_num_batched_tokens": 256 }));
        let estimator = engine_prefill_load_estimator(&args).unwrap();
        let cold = estimator.predict_prefill_duration(1, 512, 0).unwrap();
        let warm = estimator.predict_prefill_duration(1, 512, 4_096).unwrap();
        assert_eq!(cold, warm);
        assert_eq!(
            estimator.predict_prefill_duration(1, 0, 4_096).unwrap(),
            Duration::ZERO
        );
    }
}
