// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use anyhow::{Result, bail};
use dynamo_kv_router::config::KvRouterConfig;

use super::online;
use super::validate::{
    validate_offline_disagg_replay_args, validate_offline_replay_args,
    validate_online_concurrency_args, validate_online_replay_args,
};
use super::{
    OfflineDisaggReplayConfig, ReplayCaptureOptions, ReplayPrefillLoadEstimator, ReplayRouterMode,
    ReplayWorkerArtifacts, SlaThresholds, TraceSimulationReport,
};
use crate::common::protocols::{DirectRequest, MockerConfig};
use crate::loadgen::{AgenticTrace, Trace, TraceFileFormat, load_weka_agentic_graph};
use crate::scheduler::RouterEventVisibility;

/// Replay artifact KV-event timestamp visibility override.
///
/// This is intended for parity tests that need to normalize event visibility
/// across mock engines while leaving each engine's production default intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayKvEventVisibility {
    PassStart,
    PassEnd,
}

impl From<ReplayKvEventVisibility> for RouterEventVisibility {
    fn from(visibility: ReplayKvEventVisibility) -> Self {
        match visibility {
            ReplayKvEventVisibility::PassStart => Self::PassStart,
            ReplayKvEventVisibility::PassEnd => Self::PassEnd,
        }
    }
}

fn load_trace_from_file(
    trace_path: &Path,
    trace_block_size: usize,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
) -> Result<Trace> {
    match trace_format {
        TraceFileFormat::Mooncake | TraceFileFormat::MooncakeDelta => {
            Trace::from_mooncake(trace_path, trace_block_size)
        }
        TraceFileFormat::AgenticMooncake | TraceFileFormat::Weka => bail!(
            "{} trace format must be loaded as an agentic workload",
            trace_format.as_str()
        ),
        TraceFileFormat::AppliedComputeAgentic => Trace::from_applied_compute_agentic(
            trace_path,
            trace_block_size,
            trace_shared_prefix_ratio,
            trace_num_prefix_groups,
        ),
        TraceFileFormat::Dynamo => {
            bail!("Dynamo request traces must be loaded through the multi-file replay path")
        }
        other => bail!(
            "trace format '{}' is not supported by Dynamo replay",
            other.as_str()
        ),
    }
}

fn load_agentic_trace_from_file(
    trace_path: &Path,
    trace_block_size: usize,
    trace_format: TraceFileFormat,
    arrival_speedup_ratio: f64,
) -> Result<AgenticTrace> {
    let trace = match trace_format {
        TraceFileFormat::AgenticMooncake => AgenticTrace::from_agentic_mooncake(trace_path)?,
        TraceFileFormat::Weka => load_weka_agentic_graph(
            trace_path,
            (trace_block_size != 0).then_some(trace_block_size),
        )?,
        _ => bail!("{} is not an agentic trace format", trace_format.as_str()),
    };
    trace
        .normalize_starts()
        .speed_up_timing(arrival_speedup_ratio)
}

fn is_agentic_trace_format(trace_format: TraceFileFormat) -> bool {
    matches!(
        trace_format,
        TraceFileFormat::AgenticMooncake | TraceFileFormat::Weka
    )
}

fn trace_accumulates_session_deltas(trace_format: TraceFileFormat) -> bool {
    trace_format == TraceFileFormat::MooncakeDelta
}

fn online_replay_options(
    record_per_request: bool,
    sla: SlaThresholds,
) -> online::OnlineReplayOptions {
    online::OnlineReplayOptions {
        record_per_request,
        sla,
    }
}

fn online_replay_config(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    options: online::OnlineReplayOptions,
) -> online::OnlineReplayConfig {
    online::OnlineReplayConfig::new(
        args,
        router_config,
        prefill_load_estimator,
        num_workers,
        router_mode,
        options,
    )
}

fn single_turn_trace_requests(
    trace_format: TraceFileFormat,
    trace: &Trace,
) -> Result<Option<Vec<DirectRequest>>> {
    // Dynamo request traces retain compact prompt hashes in WorkloadDriver and
    // materialize only ready requests. The legacy Mooncake path predates that
    // representation and is intentionally unchanged here.
    if matches!(
        trace_format,
        TraceFileFormat::Mooncake | TraceFileFormat::MooncakeDelta
    ) && trace.is_single_turn()
    {
        // The timestamped request path expects every request to carry an
        // arrival timestamp; without this guard a trace missing
        // `first_arrival_timestamp_ms` would panic in
        // `normalize_trace_requests` instead of returning a clear error.
        trace.validate_for_trace_mode()?;
        Ok(Some(trace.to_single_turn_requests()?))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_loaded_trace_with_router_mode_and_options_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_with_router_mode_and_options_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    let trace = trace
        .normalize_session_starts()?
        .speed_up_timing(arrival_speedup_ratio)?;
    trace.validate_for_trace_mode()?;
    let emit_session_metadata = !trace.is_single_turn();
    crate::replay::offline::simulate_trace_workload_with_scaling_policy(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        false,
        emit_session_metadata,
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )
}

/// Run an offline loaded trace with execution-local capture and determinism.
///
/// This is the explicit, thread-safe seam used by canonical replay tooling;
/// ordinary callers should use [`simulate_loaded_trace_with_router_mode_and_options`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_with_router_mode_and_capture_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    capture_options: ReplayCaptureOptions,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    let trace = trace
        .normalize_session_starts()?
        .speed_up_timing(arrival_speedup_ratio)?;
    trace.validate_for_trace_mode()?;
    let emit_session_metadata = !trace.is_single_turn();
    crate::replay::offline::simulate_trace_workload_with_capture_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        emit_session_metadata,
        capture_options,
        max_sim_time_ms,
        sla,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_disagg_with_router_mode_and_options(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_loaded_trace_disagg_with_router_mode_and_options_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        arrival_speedup_ratio,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_disagg_with_router_mode_and_options_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    let trace = trace
        .normalize_session_starts()?
        .speed_up_timing(arrival_speedup_ratio)?;
    trace.validate_for_trace_mode()?;
    let emit_session_metadata = !trace.is_single_turn();
    crate::replay::offline::simulate_trace_workload_disagg_with_scaling_policy(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        false,
        emit_session_metadata,
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )
}

/// Disaggregated counterpart to
/// [`simulate_loaded_trace_with_router_mode_and_capture_options`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_disagg_with_router_mode_and_capture_options(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    capture_options: ReplayCaptureOptions,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    let trace = trace
        .normalize_session_starts()?
        .speed_up_timing(arrival_speedup_ratio)?;
    trace.validate_for_trace_mode()?;
    let emit_session_metadata = !trace.is_single_turn();
    crate::replay::offline::simulate_trace_workload_disagg_with_capture_options(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        emit_session_metadata,
        capture_options,
        max_sim_time_ms,
        sla,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_live_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_loaded_trace_live_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        false,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_loaded_trace_live_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_replay_args(&args, num_workers)?;
    let trace = trace
        .normalize_session_starts()?
        .speed_up_timing(arrival_speedup_ratio)?;
    trace.validate_for_trace_mode()?;
    let emit_session_metadata = !trace.is_single_turn();
    online::simulate_trace_workload(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        trace,
        emit_session_metadata,
    )
}

pub fn generate_trace_worker_artifacts_offline(
    args: MockerConfig,
    trace: Trace,
) -> Result<ReplayWorkerArtifacts> {
    let args = args.normalized()?;
    crate::replay::offline::generate_trace_worker_artifacts(args, trace)
}

/// Generate offline replay artifacts with a test visibility override for KV events.
pub fn generate_trace_worker_artifacts_offline_with_kv_event_visibility(
    args: MockerConfig,
    trace: Trace,
    visibility: ReplayKvEventVisibility,
) -> Result<ReplayWorkerArtifacts> {
    let args = args.normalized()?;
    crate::replay::offline::generate_trace_worker_artifacts_with_visibility(
        args,
        trace,
        Some(visibility.into()),
    )
}

pub fn simulate_trace_file(
    args: MockerConfig,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
) -> Result<TraceSimulationReport> {
    simulate_trace_file_with_router_mode(
        args,
        None,
        None,
        trace_path,
        trace_block_size,
        num_workers,
        arrival_speedup_ratio,
        ReplayRouterMode::RoundRobin,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_file_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_trace_file_with_router_mode_and_format(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        TraceFileFormat::Mooncake,
        0.0,
        0,
        false,
        None,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_file_with_router_mode_and_format(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_file_with_router_mode_and_format_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
        record_per_request,
        max_sim_time_ms,
        None,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_file_with_router_mode_and_format_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    if is_agentic_trace_format(trace_format) {
        let trace = load_agentic_trace_from_file(
            trace_path,
            trace_block_size,
            trace_format,
            arrival_speedup_ratio,
        )?;
        return crate::replay::offline::simulate_agentic_trace_workload(
            args,
            router_config,
            prefill_load_estimator,
            trace,
            num_workers,
            router_mode,
            record_per_request,
            max_sim_time_ms,
            agentic_lanes,
            super::AgenticReplayOptions::default(),
            sla,
            scaling_policy,
            telemetry,
        );
    }
    if trace_format == TraceFileFormat::AppliedComputeAgentic {
        bail!(
            "applied_compute_agentic trace format requires replay_concurrency because source traces do not contain first-turn timestamps"
        );
    }
    let trace = load_trace_from_file(
        trace_path,
        trace_block_size,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
    )?
    .normalize_session_starts()?
    .speed_up_timing(arrival_speedup_ratio)?;
    let report = if let Some(requests) = single_turn_trace_requests(trace_format, &trace)? {
        crate::replay::offline::simulate_trace_with_scaling_policy(
            args,
            router_config,
            prefill_load_estimator,
            requests,
            num_workers,
            1.0,
            router_mode,
            record_per_request,
            max_sim_time_ms,
            sla,
            scaling_policy,
            telemetry,
        )?
    } else {
        crate::replay::offline::simulate_trace_workload_with_scaling_policy(
            args,
            router_config,
            prefill_load_estimator,
            trace,
            num_workers,
            router_mode,
            trace_accumulates_session_deltas(trace_format),
            true,
            record_per_request,
            max_sim_time_ms,
            sla,
            scaling_policy,
            telemetry,
        )?
    };
    Ok(report)
}

pub fn simulate_trace_file_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_trace_file_disagg_with_router_mode_and_format(
        config,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        arrival_speedup_ratio,
        router_mode,
        TraceFileFormat::Mooncake,
        0.0,
        0,
        false,
        None,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_file_disagg_with_router_mode_and_format(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_file_disagg_with_router_mode_and_format_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        arrival_speedup_ratio,
        router_mode,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
        record_per_request,
        max_sim_time_ms,
        None,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_file_disagg_with_router_mode_and_format_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    if is_agentic_trace_format(trace_format) {
        let trace = load_agentic_trace_from_file(
            trace_path,
            trace_block_size,
            trace_format,
            arrival_speedup_ratio,
        )?;
        return crate::replay::offline::simulate_agentic_trace_workload_disagg(
            config,
            router_config,
            prefill_load_estimator,
            trace,
            router_mode,
            record_per_request,
            max_sim_time_ms,
            agentic_lanes,
            super::AgenticReplayOptions::default(),
            sla,
            scaling_policy,
            telemetry,
        );
    }
    if trace_format == TraceFileFormat::AppliedComputeAgentic {
        bail!(
            "applied_compute_agentic trace format requires replay_concurrency because source traces do not contain first-turn timestamps"
        );
    }
    let trace = load_trace_from_file(
        trace_path,
        trace_block_size,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
    )?
    .normalize_session_starts()?
    .speed_up_timing(arrival_speedup_ratio)?;
    let report = if let Some(requests) = single_turn_trace_requests(trace_format, &trace)? {
        crate::replay::offline::simulate_trace_disagg_with_scaling_policy(
            config,
            router_config,
            prefill_load_estimator,
            requests,
            1.0,
            router_mode,
            record_per_request,
            max_sim_time_ms,
            sla,
            scaling_policy,
            telemetry,
        )?
    } else {
        crate::replay::offline::simulate_trace_workload_disagg_with_scaling_policy(
            config,
            router_config,
            prefill_load_estimator,
            trace,
            router_mode,
            trace_accumulates_session_deltas(trace_format),
            true,
            record_per_request,
            max_sim_time_ms,
            sla,
            scaling_policy,
            telemetry,
        )?
    };
    Ok(report)
}

pub fn simulate_trace_live_file(
    args: MockerConfig,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_file_with_router_mode(
        args,
        None,
        None,
        trace_path,
        trace_block_size,
        num_workers,
        arrival_speedup_ratio,
        ReplayRouterMode::RoundRobin,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_live_file_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_file_with_router_mode_and_format(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        TraceFileFormat::Mooncake,
        0.0,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_live_file_with_router_mode_and_format(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_file_with_router_mode_and_format_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
        false,
        None,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_live_file_with_router_mode_and_format_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_replay_args(&args, num_workers)?;
    if is_agentic_trace_format(trace_format) {
        anyhow::ensure!(
            args.g3_offload.is_none(),
            "agentic replay does not support G3"
        );
        anyhow::ensure!(
            args.native_host_offload.is_none(),
            "agentic host offload requires offline backend=vllm"
        );
        let trace = load_agentic_trace_from_file(
            trace_path,
            trace_block_size,
            trace_format,
            arrival_speedup_ratio,
        )?;
        return online::simulate_agentic_trace_workload(
            online_replay_config(
                args,
                router_config,
                prefill_load_estimator,
                num_workers,
                router_mode,
                online_replay_options(record_per_request, sla),
            ),
            trace,
            agentic_lanes,
        );
    }
    if trace_format == TraceFileFormat::AppliedComputeAgentic {
        bail!(
            "applied_compute_agentic trace format requires replay_concurrency because source traces do not contain first-turn timestamps"
        );
    }
    if trace_accumulates_session_deltas(trace_format) {
        bail!("mooncake-delta trace format is not supported for online replay");
    }
    let trace = load_trace_from_file(
        trace_path,
        trace_block_size,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
    )?
    .normalize_session_starts()?
    .speed_up_timing(arrival_speedup_ratio)?;
    let config = online_replay_config(
        args,
        router_config,
        prefill_load_estimator,
        num_workers,
        router_mode,
        online_replay_options(record_per_request, sla),
    );
    if let Some(requests) = single_turn_trace_requests(trace_format, &trace)? {
        online::simulate_trace_requests(config, requests, 1.0)
    } else {
        online::simulate_trace_workload(config, trace, true)
    }
}

pub fn simulate_trace_requests(
    args: MockerConfig,
    requests: Vec<DirectRequest>,
    num_workers: usize,
    arrival_speedup_ratio: f64,
) -> Result<TraceSimulationReport> {
    simulate_trace_requests_with_router_mode(
        args,
        None,
        None,
        requests,
        num_workers,
        arrival_speedup_ratio,
        ReplayRouterMode::RoundRobin,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_requests_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_requests_with_router_mode_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        requests,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        false,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_requests_with_router_mode_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;

    let report = crate::replay::offline::simulate_trace_with_scaling_policy(
        args,
        router_config,
        prefill_load_estimator,
        requests,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        record_per_request,
        None,
        sla,
        scaling_policy,
        telemetry,
    )?;
    Ok(report)
}

pub fn simulate_trace_requests_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_requests_disagg_with_router_mode_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        requests,
        arrival_speedup_ratio,
        router_mode,
        false,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_requests_disagg_with_router_mode_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;

    let report = crate::replay::offline::simulate_trace_disagg_with_scaling_policy(
        config,
        router_config,
        prefill_load_estimator,
        requests,
        arrival_speedup_ratio,
        router_mode,
        record_per_request,
        None,
        sla,
        scaling_policy,
        telemetry,
    )?;
    Ok(report)
}

pub fn simulate_trace_live_requests(
    args: MockerConfig,
    requests: Vec<DirectRequest>,
    num_workers: usize,
    arrival_speedup_ratio: f64,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_requests_with_router_mode(
        args,
        None,
        None,
        requests,
        num_workers,
        arrival_speedup_ratio,
        ReplayRouterMode::RoundRobin,
    )
}

pub fn simulate_trace_live_requests_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_requests_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        requests,
        num_workers,
        arrival_speedup_ratio,
        router_mode,
        false,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_live_requests_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    num_workers: usize,
    arrival_speedup_ratio: f64,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_replay_args(&args, num_workers)?;
    if requests.is_empty() {
        bail!("trace replay requires at least one request");
    }

    online::simulate_trace_requests(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        requests,
        arrival_speedup_ratio,
    )
}

pub fn simulate_concurrency_file(
    args: MockerConfig,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_file_with_router_mode(
        args,
        None,
        None,
        trace_path,
        trace_block_size,
        max_in_flight,
        num_workers,
        ReplayRouterMode::RoundRobin,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_file_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_file_with_router_mode_and_format(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        max_in_flight,
        num_workers,
        router_mode,
        TraceFileFormat::Mooncake,
        0.0,
        0,
        false,
        None,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_file_with_router_mode_and_format(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_file_with_router_mode_and_format_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        max_in_flight,
        num_workers,
        router_mode,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_file_with_router_mode_and_format_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    // TODO(aisimulate): enforce request-level max_in_flight for Workload inputs;
    // agentic_lanes limits plays and is not a substitute for a request cap.
    if is_agentic_trace_format(trace_format) {
        bail!(
            "{} trace format is not supported with replay_concurrency",
            trace_format.as_str()
        );
    }
    let trace = load_trace_from_file(
        trace_path,
        trace_block_size,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
    )?;
    let report = crate::replay::offline::simulate_concurrency_workload_with_scaling_policy(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        num_workers,
        router_mode,
        trace_accumulates_session_deltas(trace_format),
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )?;
    Ok(report)
}

pub fn simulate_concurrency_file_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_file_disagg_with_router_mode_and_format(
        config,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        max_in_flight,
        router_mode,
        TraceFileFormat::Mooncake,
        0.0,
        0,
        false,
        None,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_file_disagg_with_router_mode_and_format(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_file_disagg_with_router_mode_and_format_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        max_in_flight,
        router_mode,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_file_disagg_with_router_mode_and_format_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    // TODO(aisimulate): enforce request-level max_in_flight for Workload inputs;
    // agentic_lanes limits plays and is not a substitute for a request cap.
    if is_agentic_trace_format(trace_format) {
        bail!(
            "{} trace format is not supported with replay_concurrency",
            trace_format.as_str()
        );
    }
    let trace = load_trace_from_file(
        trace_path,
        trace_block_size,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
    )?;
    let report = crate::replay::offline::simulate_concurrency_workload_disagg_with_scaling_policy(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        router_mode,
        trace_accumulates_session_deltas(trace_format),
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )?;
    Ok(report)
}

pub fn simulate_concurrency_live_file(
    args: MockerConfig,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_file_with_router_mode(
        args,
        None,
        None,
        trace_path,
        trace_block_size,
        max_in_flight,
        num_workers,
        ReplayRouterMode::RoundRobin,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_live_file_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_file_with_router_mode_and_format(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        max_in_flight,
        num_workers,
        router_mode,
        TraceFileFormat::Mooncake,
        0.0,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_live_file_with_router_mode_and_format(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_file_with_router_mode_and_format_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace_path,
        trace_block_size,
        max_in_flight,
        num_workers,
        router_mode,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
        false,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_live_file_with_router_mode_and_format_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace_path: &Path,
    trace_block_size: usize,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    trace_format: TraceFileFormat,
    trace_shared_prefix_ratio: f64,
    trace_num_prefix_groups: usize,
    record_per_request: bool,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_concurrency_args(&args, num_workers, max_in_flight)?;
    if is_agentic_trace_format(trace_format) {
        bail!(
            "{} trace format requires online trace mode and is not supported with replay_concurrency",
            trace_format.as_str()
        );
    }
    if trace_accumulates_session_deltas(trace_format) {
        bail!("mooncake-delta trace format is not supported for online replay");
    }
    let trace = load_trace_from_file(
        trace_path,
        trace_block_size,
        trace_format,
        trace_shared_prefix_ratio,
        trace_num_prefix_groups,
    )?;
    online::simulate_concurrency_workload(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        trace,
        max_in_flight,
    )
}

pub fn simulate_concurrency_live_requests(
    args: MockerConfig,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_requests_with_router_mode(
        args,
        None,
        None,
        requests,
        max_in_flight,
        num_workers,
        ReplayRouterMode::RoundRobin,
    )
}

pub fn simulate_concurrency_live_requests_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_requests_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        requests,
        max_in_flight,
        num_workers,
        router_mode,
        false,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_live_requests_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_concurrency_args(&args, num_workers, max_in_flight)?;
    if requests.is_empty() {
        bail!("concurrency replay requires at least one request");
    }

    online::simulate_concurrency_requests(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        requests,
        max_in_flight,
    )
}

pub fn simulate_concurrency_requests(
    args: MockerConfig,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_requests_with_router_mode(
        args,
        None,
        None,
        requests,
        max_in_flight,
        num_workers,
        ReplayRouterMode::RoundRobin,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_requests_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_requests_with_router_mode_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        requests,
        max_in_flight,
        num_workers,
        router_mode,
        false,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_requests_with_router_mode_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    if requests.is_empty() {
        bail!("concurrency replay requires at least one request");
    }

    crate::replay::offline::simulate_concurrency_with_scaling_policy(
        args,
        router_config,
        prefill_load_estimator,
        requests,
        max_in_flight,
        num_workers,
        router_mode,
        record_per_request,
        None,
        sla,
        scaling_policy,
        telemetry,
    )
}

pub fn simulate_concurrency_requests_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_requests_disagg_with_router_mode_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        requests,
        max_in_flight,
        router_mode,
        false,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_requests_disagg_with_router_mode_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    requests: Vec<DirectRequest>,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    if requests.is_empty() {
        bail!("concurrency replay requires at least one request");
    }

    crate::replay::offline::simulate_concurrency_disagg_with_scaling_policy(
        config,
        router_config,
        prefill_load_estimator,
        requests,
        max_in_flight,
        router_mode,
        record_per_request,
        None,
        sla,
        scaling_policy,
        telemetry,
    )
}

pub fn simulate_trace_workload(
    args: MockerConfig,
    trace: Trace,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_trace_workload_with_router_mode(
        args,
        None,
        None,
        trace,
        num_workers,
        ReplayRouterMode::RoundRobin,
        SlaThresholds::default(),
    )
}

pub fn simulate_trace_workload_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_workload_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        false,
        None,
        sla,
    )
}

#[allow(clippy::too_many_arguments)]
fn simulate_trace_workload_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_workload_with_router_mode_and_options_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        /* accumulate_session_deltas */ false,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_workload_with_router_mode_and_options_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    accumulate_session_deltas: bool,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    let report = crate::replay::offline::simulate_trace_workload_with_scaling_policy(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        accumulate_session_deltas,
        true,
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )?;
    Ok(report)
}

pub fn simulate_trace_workload_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_workload_disagg_with_router_mode_and_options(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        false,
        None,
        sla,
    )
}

#[allow(clippy::too_many_arguments)]
fn simulate_trace_workload_disagg_with_router_mode_and_options(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_trace_workload_disagg_with_router_mode_and_options_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        /* accumulate_session_deltas */ false,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_workload_disagg_with_router_mode_and_options_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    router_mode: ReplayRouterMode,
    accumulate_session_deltas: bool,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    let report = crate::replay::offline::simulate_trace_workload_disagg_with_scaling_policy(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        accumulate_session_deltas,
        true,
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )?;
    Ok(report)
}

pub fn simulate_trace_live_workload(
    args: MockerConfig,
    trace: Trace,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_workload_with_router_mode(
        args,
        None,
        None,
        trace,
        num_workers,
        ReplayRouterMode::RoundRobin,
    )
}

pub fn simulate_trace_live_workload_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_trace_live_workload_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        false,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_trace_live_workload_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_replay_args(&args, num_workers)?;
    online::simulate_trace_workload(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        trace,
        true,
    )
}

pub fn simulate_concurrency_workload(
    args: MockerConfig,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_workload_with_router_mode(
        args,
        None,
        None,
        trace,
        max_in_flight,
        num_workers,
        ReplayRouterMode::RoundRobin,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_workload_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_workload_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        num_workers,
        router_mode,
        false,
        None,
        sla,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_workload_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_workload_with_router_mode_and_options_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        num_workers,
        router_mode,
        /* accumulate_session_deltas */ false,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_workload_with_router_mode_and_options_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    accumulate_session_deltas: bool,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    crate::replay::offline::simulate_concurrency_workload_with_scaling_policy(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        num_workers,
        router_mode,
        accumulate_session_deltas,
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )
}

pub fn simulate_concurrency_workload_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_workload_disagg_with_router_mode_and_options(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        router_mode,
        false,
        None,
        sla,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_workload_disagg_with_router_mode_and_options(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_workload_disagg_with_router_mode_and_options_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        router_mode,
        /* accumulate_session_deltas */ false,
        record_per_request,
        max_sim_time_ms,
        sla,
        super::ReplayRuntimeObservers::default(),
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_workload_disagg_with_router_mode_and_options_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    router_mode: ReplayRouterMode,
    accumulate_session_deltas: bool,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    crate::replay::offline::simulate_concurrency_workload_disagg_with_scaling_policy(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        router_mode,
        accumulate_session_deltas,
        record_per_request,
        max_sim_time_ms,
        sla,
        scaling_policy,
        telemetry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_agentic_trace_workload_with_router_mode_and_telemetry(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        sla,
        None,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_with_router_mode_and_telemetry(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    telemetry: Option<super::ReplayTelemetryOptions>,
) -> Result<TraceSimulationReport> {
    simulate_agentic_trace_workload_with_router_mode_and_runtime_observers(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        sla,
        super::ReplayRuntimeObservers {
            scaling_policy: None,
            telemetry,
        },
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_with_router_mode_and_runtime_observers(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    simulate_agentic_trace_workload_with_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        sla,
        observers,
        super::AgenticReplayOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_with_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
    agentic_options: super::AgenticReplayOptions,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let args = args.normalized()?;
    validate_offline_replay_args(&args)?;
    crate::replay::offline::simulate_agentic_trace_workload(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        num_workers,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        agentic_options,
        sla,
        scaling_policy,
        telemetry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_disagg_with_router_mode(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    simulate_agentic_trace_workload_disagg_with_router_mode_and_telemetry(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        sla,
        None,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_disagg_with_router_mode_and_telemetry(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    telemetry: Option<super::ReplayTelemetryOptions>,
) -> Result<TraceSimulationReport> {
    simulate_agentic_trace_workload_disagg_with_router_mode_and_runtime_observers(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        sla,
        super::ReplayRuntimeObservers {
            scaling_policy: None,
            telemetry,
        },
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_disagg_with_router_mode_and_runtime_observers(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
) -> Result<TraceSimulationReport> {
    simulate_agentic_trace_workload_disagg_with_options(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        sla,
        observers,
        super::AgenticReplayOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_workload_disagg_with_options(
    config: OfflineDisaggReplayConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    max_sim_time_ms: Option<f64>,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
    observers: super::ReplayRuntimeObservers,
    agentic_options: super::AgenticReplayOptions,
) -> Result<TraceSimulationReport> {
    let super::ReplayRuntimeObservers {
        scaling_policy,
        telemetry,
    } = observers;
    let config = config.normalized()?;
    validate_offline_disagg_replay_args(&config)?;
    crate::replay::offline::simulate_agentic_trace_workload_disagg(
        config,
        router_config,
        prefill_load_estimator,
        trace,
        router_mode,
        record_per_request,
        max_sim_time_ms,
        agentic_lanes,
        agentic_options,
        sla,
        scaling_policy,
        telemetry,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_agentic_trace_live_workload_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: AgenticTrace,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    agentic_lanes: Option<usize>,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    anyhow::ensure!(
        args.g3_offload.is_none(),
        "agentic replay does not support G3"
    );
    anyhow::ensure!(
        args.native_host_offload.is_none(),
        "agentic host offload requires offline backend=vllm"
    );
    let args = args.normalized()?;
    validate_online_replay_args(&args, num_workers)?;
    online::simulate_agentic_trace_workload(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        trace,
        agentic_lanes,
    )
}

pub fn simulate_concurrency_live_workload(
    args: MockerConfig,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_workload_with_router_mode(
        args,
        None,
        None,
        trace,
        max_in_flight,
        num_workers,
        ReplayRouterMode::RoundRobin,
    )
}

pub fn simulate_concurrency_live_workload_with_router_mode(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
) -> Result<TraceSimulationReport> {
    simulate_concurrency_live_workload_with_router_mode_and_options(
        args,
        router_config,
        prefill_load_estimator,
        trace,
        max_in_flight,
        num_workers,
        router_mode,
        false,
        SlaThresholds::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_concurrency_live_workload_with_router_mode_and_options(
    args: MockerConfig,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    trace: Trace,
    max_in_flight: usize,
    num_workers: usize,
    router_mode: ReplayRouterMode,
    record_per_request: bool,
    sla: SlaThresholds,
) -> Result<TraceSimulationReport> {
    let args = args.normalized()?;
    validate_online_concurrency_args(&args, num_workers, max_in_flight)?;
    online::simulate_concurrency_workload(
        online_replay_config(
            args,
            router_config,
            prefill_load_estimator,
            num_workers,
            router_mode,
            online_replay_options(record_per_request, sla),
        ),
        trace,
        max_in_flight,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::protocols::{EngineType, NativeHostOffloadConfig, WorkerType};
    use crate::loadgen::{SessionTrace, TurnTrace};
    use crate::replay::ReplayRuntimeObservers;
    use aisim_core::replay::{
        ForwardPassSnapshot, ReplayRequestPool, ReplayScalingDecision, ReplayScalingPolicy,
        ReplayScalingSnapshot,
    };
    use aisim_core::replay::{PerRequestRecord, PerRequestRoutingRecord, ReplayRoutingOutcome};
    use rstest::rstest;
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::io::Write;
    use std::rc::Rc;
    use tempfile::NamedTempFile;
    use uuid::Uuid;

    fn replay_test_args() -> MockerConfig {
        MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 4,
                "num_gpu_blocks": 128,
                "max_num_batched_tokens": 64,
                "max_num_seqs": 8,
                "speedup_ratio": 1000.0
            }
        }))
        .unwrap()
    }

    fn disagg_test_config() -> OfflineDisaggReplayConfig {
        OfflineDisaggReplayConfig {
            prefill_args: MockerConfig::from_value(serde_json::json!({
                "engine": {
                    "worker_type": WorkerType::Prefill,
                    "block_size": 4
                }
            }))
            .unwrap(),
            decode_args: MockerConfig::from_value(serde_json::json!({
                "engine": {
                    "worker_type": WorkerType::Decode,
                    "block_size": 4
                }
            }))
            .unwrap(),
            num_prefill_workers: 1,
            num_decode_workers: 1,
        }
    }

    fn single_turn_dynamo_trace(first_arrival_timestamp_ms: Option<f64>) -> Trace {
        Trace {
            block_size: 4,
            sessions: vec![SessionTrace {
                session_id: "request_1".to_string(),
                first_arrival_timestamp_ms,
                turns: vec![TurnTrace {
                    input_length: 4,
                    max_output_tokens: 1,
                    hash_ids: vec![1],
                    delay_after_previous_ms: 0.0,
                    synthetic_session_id: true,
                    ..Default::default()
                }],
            }],
        }
    }

    fn multi_turn_dynamo_trace() -> Trace {
        Trace {
            block_size: 4,
            sessions: vec![SessionTrace {
                session_id: "session_1".to_string(),
                first_arrival_timestamp_ms: Some(0.0),
                turns: vec![
                    TurnTrace {
                        input_length: 4,
                        max_output_tokens: 1,
                        hash_ids: vec![1],
                        delay_after_previous_ms: 0.0,
                        ..Default::default()
                    },
                    TurnTrace {
                        input_length: 8,
                        max_output_tokens: 1,
                        hash_ids: vec![1, 2],
                        delay_after_previous_ms: 0.0,
                        ..Default::default()
                    },
                ],
            }],
        }
    }

    #[test]
    fn loaded_dynamo_trace_preserves_request_metadata_contract() {
        let report = simulate_loaded_trace_with_router_mode_and_options(
            replay_test_args(),
            None,
            None,
            single_turn_dynamo_trace(Some(0.0)),
            2,
            1.0,
            ReplayRouterMode::RoundRobin,
            true,
            None,
            SlaThresholds::default(),
        )
        .unwrap();

        assert_eq!(report.per_request.len(), 1);
        assert_eq!(report.per_request[0].session_id, None);
        assert_eq!(report.per_request[0].turn_index, None);
    }

    #[test]
    fn loaded_single_turn_trace_keeps_authored_session_identity() {
        let mut trace = single_turn_dynamo_trace(Some(0.0));
        trace.sessions[0].session_id = "authored-session".to_owned();
        trace.sessions[0].turns[0].synthetic_session_id = false;
        let report = simulate_loaded_trace_with_router_mode_and_options(
            replay_test_args(),
            None,
            None,
            trace,
            2,
            1.0,
            ReplayRouterMode::RoundRobin,
            true,
            None,
            SlaThresholds::default(),
        )
        .unwrap();
        assert_eq!(
            report.per_request[0].session_id.as_deref(),
            Some("authored-session")
        );
    }

    /// A hybrid engine with an explicit `prefix_match_unit` cannot export engine KV events, so it
    /// replays, aggregated and disaggregated, behind a KV router that does not read them.
    #[test]
    fn hybrid_prefix_match_unit_replays_behind_a_router_without_kv_events() {
        let hybrid = |worker_type: WorkerType| {
            MockerConfig::from_value(serde_json::json!({
                "engine": {
                    "worker_type": worker_type,
                    "block_size": 64,
                    "num_gpu_blocks": 64,
                    "kv_cache_bytes_per_token": 16,
                    "state_cache": {"bytes_per_request": 1500},
                    "prefix_match_unit": 64,
                    "max_num_seqs": 4,
                    "max_num_batched_tokens": 256,
                },
            }))
            .unwrap()
        };
        let router = || {
            Some(KvRouterConfig {
                use_kv_events: false,
                ..KvRouterConfig::default()
            })
        };
        let requests = || {
            (1..=2)
                .map(|uuid| DirectRequest {
                    tokens: (0..128).collect(),
                    max_output_tokens: 2,
                    uuid: Some(Uuid::from_u128(uuid)),
                    arrival_timestamp_ms: Some(0.0),
                    ..DirectRequest::default()
                })
                .collect()
        };
        let aggregated = crate::replay::offline::simulate_trace_with_scaling_policy(
            hybrid(WorkerType::Aggregated),
            router(),
            None,
            requests(),
            2,
            1.0,
            ReplayRouterMode::KvRouter,
            true,
            None,
            SlaThresholds::default(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(aggregated.per_request.len(), 2);
        let disaggregated = crate::replay::offline::simulate_trace_disagg_with_scaling_policy(
            OfflineDisaggReplayConfig {
                prefill_args: hybrid(WorkerType::Prefill),
                decode_args: hybrid(WorkerType::Decode),
                num_prefill_workers: 1,
                num_decode_workers: 1,
            },
            router(),
            None,
            requests(),
            1.0,
            ReplayRouterMode::KvRouter,
            true,
            None,
            SlaThresholds::default(),
            None,
            None,
        )
        .unwrap();
        assert_eq!(disaggregated.per_request.len(), 2);
    }

    #[test]
    fn kv_event_lag_reaches_offline_kv_router_replay() {
        let args = MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 4,
                "num_gpu_blocks": 128,
                "max_num_batched_tokens": 64,
                "max_num_seqs": 8,
            },
        }))
        .unwrap();
        let router_config = KvRouterConfig {
            overlap_score_credit: 100.0,
            overlap_score_credit_decay: 0.0,
            router_temperature: 0.0,
            ..KvRouterConfig::default()
        };
        let request = |session_id: &str, arrival_ms, last_hash, max_output_tokens| SessionTrace {
            session_id: session_id.to_string(),
            first_arrival_timestamp_ms: Some(arrival_ms),
            turns: vec![TurnTrace {
                input_length: 32,
                max_output_tokens,
                hash_ids: (1..8).chain([last_hash]).collect(),
                ..Default::default()
            }],
        };
        // Request 2 shares request 1's first seven blocks and arrives at 400 ms, well after request
        // 1's prefill published them (~17 ms) and well before its decode ends (~800 ms).
        let trace = Trace {
            block_size: 4,
            sessions: vec![request("first", 0.0, 8, 64), request("second", 400.0, 9, 2)],
        };
        let run = || {
            simulate_loaded_trace_with_router_mode_and_options(
                args.clone(),
                Some(router_config.clone()),
                None,
                trace.clone(),
                2,
                1.0,
                ReplayRouterMode::KvRouter,
                true,
                None,
                SlaThresholds::default(),
            )
            .unwrap()
        };
        // The first request's worker is a random tie between two idle workers, so compare
        // placement relative to it rather than raw worker ids.
        let summary = |report: TraceSimulationReport| {
            let mut records = report.per_request;
            records.sort_by(|left, right| left.arrival_time_ms.total_cmp(&right.arrival_time_ms));
            let first_worker = records[0].routing_history[0].logical_worker_id;
            let requests = records
                .iter()
                .map(|record| {
                    let route = &record.routing_history[0];
                    (
                        route.logical_worker_id == first_worker,
                        route.reported_overlap_tokens,
                        record.reused_input_tokens,
                        record.ttft_ms,
                        record.e2e_latency_ms,
                    )
                })
                .collect::<Vec<_>>();
            (requests, report.prefix_cache_reused_ratio)
        };

        let synchronous = summary(run());
        assert_eq!(
            summary(crate::replay::with_kv_event_lag_ms(0.0, run).unwrap()),
            synchronous
        );
        let (requests, reuse_ratio) = &synchronous;
        assert!(requests[1].0, "fresh KV events should attract request 2");
        assert_eq!(requests[1].1, Some(28));
        assert!(*reuse_ratio > 0.0);

        let (requests, reuse_ratio) =
            summary(crate::replay::with_kv_event_lag_ms(10_000.0, run).unwrap());
        assert!(!requests[1].0, "request 1's load should repel request 2");
        assert_eq!(requests[1].1, Some(0));
        assert_eq!(requests[1].2, 0);
        assert_eq!(reuse_ratio, 0.0);
    }

    /// A `CanonicalV1` scope makes offline KV-router replay reproducible: two replays of one trace
    /// and configuration produce the same canonical report, routing included, for tie-breaking and
    /// sampling routers in both topologies.
    #[test]
    fn canonical_scope_reproduces_kv_router_replay() {
        use crate::replay::{
            CanonicalReplayCoverage, CanonicalReplayRecord, ReplayDeterminism, ReplayScope,
        };

        // Three prefix groups arriving faster than requests finish, so selection sees ties
        // between idle workers as well as overlap and load.
        let trace = Trace {
            block_size: 4,
            sessions: (0..48u32)
                .map(|index| SessionTrace {
                    session_id: format!("request_{index}"),
                    first_arrival_timestamp_ms: Some(index as f64 * 3.0),
                    turns: vec![TurnTrace {
                        input_length: 32,
                        max_output_tokens: 4 + index as usize % 5,
                        hash_ids: (0..4)
                            .map(|block| 100 * (index % 3) + block)
                            .chain((4..8).map(|block| 1_000 + 8 * index + block))
                            .collect(),
                        ..Default::default()
                    }],
                })
                .collect(),
        };
        let disagg = OfflineDisaggReplayConfig {
            num_prefill_workers: 3,
            num_decode_workers: 3,
            ..disagg_test_config()
        };
        let sla = SlaThresholds {
            ttft_ms: Some(50.0),
            itl_ms: Some(10.0),
            e2e_ms: None,
        };
        let capture = ReplayCaptureOptions {
            capture_per_request: true,
            ..Default::default()
        };
        let canonical_line = |report: &TraceSimulationReport| {
            let coverage = CanonicalReplayCoverage::from_report(report, capture);
            let empty = serde_json::json!({});
            let line = CanonicalReplayRecord::build(report, empty.clone(), &coverage, empty)
                .unwrap()
                .into_json_line()
                .unwrap();
            String::from_utf8(line).unwrap()
        };

        for router_temperature in [0.0, 0.5] {
            let router_config = KvRouterConfig {
                router_temperature,
                ..KvRouterConfig::default()
            };
            for disaggregated in [false, true] {
                let replay = |determinism| {
                    let scope = ReplayScope {
                        determinism,
                        ..Default::default()
                    };
                    crate::replay::with_replay_scope(scope, || {
                        if disaggregated {
                            simulate_loaded_trace_disagg_with_router_mode_and_options(
                                disagg.clone(),
                                Some(router_config.clone()),
                                None,
                                trace.clone(),
                                1.0,
                                ReplayRouterMode::KvRouter,
                                true,
                                None,
                                sla,
                            )
                        } else {
                            simulate_loaded_trace_with_router_mode_and_options(
                                replay_test_args(),
                                Some(router_config.clone()),
                                None,
                                trace.clone(),
                                4,
                                1.0,
                                ReplayRouterMode::KvRouter,
                                true,
                                None,
                                sla,
                            )
                        }
                    })
                    .unwrap()
                    .unwrap()
                };
                let label = format!("temperature={router_temperature} disagg={disaggregated}");
                let first = replay(ReplayDeterminism::CanonicalV1);
                assert_eq!(first.per_request.len(), 48, "{label}");
                assert!(first.goodput.is_some(), "{label}");
                let first_line = canonical_line(&first);
                assert_eq!(
                    canonical_line(&replay(ReplayDeterminism::CanonicalV1)),
                    first_line,
                    "{label}"
                );
                // Outside a canonical scope, request IDs stay random.
                assert_ne!(
                    canonical_line(&replay(ReplayDeterminism::Random)),
                    first_line,
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn loaded_dynamo_online_trace_preserves_request_metadata_contract() {
        let report = simulate_loaded_trace_live_with_router_mode_and_options(
            replay_test_args(),
            None,
            None,
            single_turn_dynamo_trace(Some(0.0)),
            2,
            1.0,
            ReplayRouterMode::RoundRobin,
            true,
            SlaThresholds::default(),
        )
        .unwrap();

        assert_eq!(report.per_request.len(), 1);
        assert_eq!(report.per_request[0].session_id, None);
        assert_eq!(report.per_request[0].turn_index, None);
        assert!(report.per_request[0].decode_worker_idx.is_some());
    }

    #[test]
    fn loaded_multi_turn_dynamo_online_trace_preserves_session_metadata() {
        let report = simulate_loaded_trace_live_with_router_mode_and_options(
            replay_test_args(),
            None,
            None,
            multi_turn_dynamo_trace(),
            2,
            1.0,
            ReplayRouterMode::RoundRobin,
            true,
            SlaThresholds::default(),
        )
        .unwrap();

        assert_eq!(report.per_request.len(), 2);
        assert_eq!(
            report.per_request[0].session_id.as_deref(),
            Some("session_1")
        );
        assert_eq!(report.per_request[0].turn_index, Some(0));
        assert_eq!(
            report.per_request[1].session_id.as_deref(),
            Some("session_1")
        );
        assert_eq!(report.per_request[1].turn_index, Some(1));
    }

    #[test]
    fn loaded_dynamo_disagg_trace_validates_timestamps() {
        let error = simulate_loaded_trace_disagg_with_router_mode_and_options(
            disagg_test_config(),
            None,
            None,
            single_turn_dynamo_trace(None),
            1.0,
            ReplayRouterMode::RoundRobin,
            false,
            None,
            SlaThresholds::default(),
        )
        .unwrap_err();

        assert!(error.to_string().contains("first_arrival_timestamp_ms"));
    }

    #[rstest]
    fn single_target_kv_router_replays_trace_and_concurrency(
        #[values(EngineType::Vllm, EngineType::Sglang, EngineType::Trtllm)] engine_type: EngineType,
    ) {
        let mut args = replay_test_args();
        args.backend = engine_type;
        let trace_report = simulate_trace_requests_with_router_mode(
            args.clone(),
            None,
            None,
            attention_dp_requests(8, 10.0),
            1,
            1.0,
            ReplayRouterMode::KvRouter,
            SlaThresholds::default(),
        )
        .unwrap();
        let concurrency_report = simulate_concurrency_requests_with_router_mode(
            args,
            None,
            None,
            attention_dp_requests(8, 10.0),
            4,
            1,
            ReplayRouterMode::KvRouter,
            SlaThresholds::default(),
        )
        .unwrap();
        assert_eq!(trace_report.request_counts.completed_requests, 8);
        assert_eq!(concurrency_report.request_counts.completed_requests, 8);
    }

    #[test]
    fn offline_replay_delegates_invalid_topology_to_aisimulate() {
        let assert_invalid_spec = |error: anyhow::Error, message: &str| {
            assert!(
                matches!(
                    error.downcast_ref::<aisim_core::replay::ReplayError>(),
                    Some(aisim_core::replay::ReplayError::InvalidSpec(_))
                ),
                "expected native AISimulate validation, got {error:#}"
            );
            assert!(error.to_string().contains(message), "{error:#}");
        };
        for (workers, concurrency, message) in [
            (0, 1, "aggregated pool must start with at least one worker"),
            (1, 0, "max_in_flight must be positive"),
        ] {
            let error = simulate_concurrency_requests(
                replay_test_args(),
                attention_dp_requests(1, 0.0),
                concurrency,
                workers,
            )
            .unwrap_err();
            assert_invalid_spec(error, message);
        }
        for (prefill, decode, concurrency, message) in [
            (0, 1, 1, "prefill pool must start with at least one worker"),
            (1, 0, 1, "decode pool must start with at least one worker"),
            (1, 1, 0, "max_in_flight must be positive"),
        ] {
            let mut config = disagg_test_config();
            config.num_prefill_workers = prefill;
            config.num_decode_workers = decode;
            let error = simulate_concurrency_requests_disagg_with_router_mode(
                config,
                None,
                None,
                attention_dp_requests(1, 0.0),
                concurrency,
                ReplayRouterMode::RoundRobin,
                SlaThresholds::default(),
            )
            .unwrap_err();
            assert_invalid_spec(error, message);
        }
    }

    #[test]
    fn offline_request_entrypoints_still_reject_empty_workloads() {
        let errors = [
            simulate_trace_requests_with_router_mode(
                replay_test_args(),
                None,
                None,
                vec![],
                1,
                1.0,
                ReplayRouterMode::RoundRobin,
                SlaThresholds::default(),
            )
            .unwrap_err(),
            simulate_trace_requests_disagg_with_router_mode(
                disagg_test_config(),
                None,
                None,
                vec![],
                1.0,
                ReplayRouterMode::RoundRobin,
                SlaThresholds::default(),
            )
            .unwrap_err(),
            simulate_concurrency_requests(replay_test_args(), vec![], 1, 1).unwrap_err(),
            simulate_concurrency_requests_disagg_with_router_mode(
                disagg_test_config(),
                None,
                None,
                vec![],
                1,
                ReplayRouterMode::RoundRobin,
                SlaThresholds::default(),
            )
            .unwrap_err(),
        ];
        for error in errors {
            assert!(error.to_string().contains("requires at least one"));
        }
    }

    /// The smallest pool in which an SGLang destination accepts the 8-token prompt of the
    /// handoff conformance fixture: its 2 blocks plus 128 blocks for the 512 decode tokens
    /// SGLang reserves per handoff by default.
    const HANDOFF_CONFORMANCE_POOL_BLOCKS: usize = 130;

    #[rstest]
    fn offline_handoff_conformance_supports_native_backends(
        #[values(EngineType::Vllm, EngineType::Sglang, EngineType::Trtllm)] engine_type: EngineType,
        #[values(
            crate::common::protocols::KvTransferTimingMode::FullPrompt,
            crate::common::protocols::KvTransferTimingMode::DestinationMissing
        )]
        transfer_timing: crate::common::protocols::KvTransferTimingMode,
    ) {
        crate::replay::run_offline_handoff_conformance(
            engine_type,
            transfer_timing,
            HANDOFF_CONFORMANCE_POOL_BLOCKS,
        )
        .unwrap()
        .validate()
        .unwrap();
    }

    #[rstest]
    fn offline_handoff_conformance_runs_the_default_sglang_decode_reservation(
        #[values(
            crate::common::protocols::KvTransferTimingMode::FullPrompt,
            crate::common::protocols::KvTransferTimingMode::DestinationMissing
        )]
        transfer_timing: crate::common::protocols::KvTransferTimingMode,
    ) {
        // One block below the fixture's pool the prompt and the 512 reserved decode tokens
        // no longer fit. An SGLang destination then refuses the handoff, unless the
        // fixture lowers the reservation.
        let one_block_short = HANDOFF_CONFORMANCE_POOL_BLOCKS - 1;
        assert!(
            crate::replay::run_offline_handoff_conformance(
                EngineType::Sglang,
                transfer_timing,
                one_block_short,
            )
            .is_err()
        );
        // vLLM reserves nothing, so the smaller pool alone does not stop a handoff.
        crate::replay::run_offline_handoff_conformance(
            EngineType::Vllm,
            transfer_timing,
            one_block_short,
        )
        .unwrap()
        .validate()
        .unwrap();
    }

    const PREFILL_DP_SIZE: u32 = 2;
    const DECODE_DP_SIZE: u32 = 4;

    type RankSet = BTreeSet<(usize, u32)>;

    fn attention_dp_disagg_config(
        prefill_engine: EngineType,
        decode_engine: EngineType,
    ) -> OfflineDisaggReplayConfig {
        let role_args = |engine_type, worker_type: WorkerType, dp_size: u32| {
            MockerConfig::from_value(serde_json::json!({
                "dp_size": dp_size,
                "engine": {
                    "backend": engine_type,
                    "worker_type": worker_type,
                    "block_size": 4,
                    // Large enough for the 512 decode tokens SGLang reserves per handoff.
                    "num_gpu_blocks": 256,
                    "speedup_ratio": 1000.0
                }
            }))
            .unwrap()
        };
        OfflineDisaggReplayConfig {
            prefill_args: role_args(prefill_engine, WorkerType::Prefill, PREFILL_DP_SIZE),
            decode_args: role_args(decode_engine, WorkerType::Decode, DECODE_DP_SIZE),
            num_prefill_workers: 1,
            num_decode_workers: 1,
        }
    }

    /// vLLM args whose G1 holds exactly one 10-token request (3 blocks), so
    /// any later request on the same rank evicts the previous prompt. Decode
    /// steps are slow so a two-token request keeps its worker busy for ~100 ms.
    fn host_offload_args(host_offload: Option<NativeHostOffloadConfig>) -> MockerConfig {
        MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 4,
                "num_gpu_blocks": 3,
                "max_num_batched_tokens": 64,
                "max_num_seqs": 1,
                "kv_cache_bytes_per_token": 1024,
                "native_host_offload": host_offload,
                "timing_model": {
                    "type": "fixed",
                    "prefill_ms": 1.0,
                    "decode_ms": 100.0
                }
            }
        }))
        .unwrap()
    }

    fn prompt_request(id: u128, first_token: u32, arrival_ms: f64, output: usize) -> DirectRequest {
        DirectRequest {
            tokens: (first_token..first_token + 10).collect(),
            max_output_tokens: output,
            uuid: Some(Uuid::from_u128(id)),
            arrival_timestamp_ms: Some(arrival_ms),
            ..Default::default()
        }
    }

    fn replay_with_records(
        args: MockerConfig,
        requests: Vec<DirectRequest>,
        num_workers: usize,
    ) -> TraceSimulationReport {
        replay_with_router_config(args, None, requests, num_workers)
    }

    fn replay_with_router_config(
        args: MockerConfig,
        router_config: Option<KvRouterConfig>,
        requests: Vec<DirectRequest>,
        num_workers: usize,
    ) -> TraceSimulationReport {
        simulate_trace_requests_with_router_mode_and_runtime_observers(
            args,
            router_config,
            None,
            requests,
            num_workers,
            1.0,
            ReplayRouterMode::KvRouter,
            true,
            SlaThresholds::default(),
            ReplayRuntimeObservers::default(),
        )
        .unwrap()
    }

    fn record(report: &TraceSimulationReport, id: u128) -> &PerRequestRecord {
        let uuid = Uuid::from_u128(id).to_string();
        report
            .per_request
            .iter()
            .find(|record| record.uuid == uuid)
            .expect("request record")
    }

    /// A finishes on one worker, B pins the other, then C evicts A from the
    /// first worker's G1. A's repeat has no G1 copy anywhere, and when it
    /// arrives both workers are decoding: C (3 blocks) on A's worker, the
    /// shorter B (2 blocks) on the other, so load alone prefers B's worker.
    fn evicted_prefix_requests() -> Vec<DirectRequest> {
        vec![
            prompt_request(1, 0, 0.0, 1),
            // B pins the other worker (one slow decode step) while A runs.
            DirectRequest {
                tokens: (1_000..1_005).collect(),
                max_output_tokens: 2,
                uuid: Some(Uuid::from_u128(2)),
                arrival_timestamp_ms: Some(0.5),
                ..Default::default()
            },
            // C lands on A's idle worker, evicts A from that worker's G1, and
            // is still decoding when A repeats.
            prompt_request(3, 2_000, 20.0, 2),
            prompt_request(4, 0, 50.0, 1),
        ]
    }

    fn route(report: &TraceSimulationReport, id: u128) -> PerRequestRoutingRecord {
        let history = &record(report, id).routing_history;
        assert_eq!(history.len(), 1);
        history[0].clone()
    }

    #[test]
    fn without_host_offload_the_repeat_follows_load() {
        let report = replay_with_records(host_offload_args(None), evicted_prefix_requests(), 2);
        assert_eq!(report.request_counts.completed_requests, 4);
        assert_eq!(
            route(&report, 4).logical_worker_id,
            route(&report, 2).logical_worker_id
        );
    }

    #[test]
    fn dp_rank_local_host_offload_routes_repeat_to_the_owning_worker() {
        let host_offload = NativeHostOffloadConfig::new(64).with_bandwidths(0.0, 0.0);
        let report = replay_with_records(
            host_offload_args(Some(host_offload)),
            evicted_prefix_requests(),
            2,
        );
        assert_eq!(report.request_counts.completed_requests, 4);
        assert_ne!(
            route(&report, 1).logical_worker_id,
            route(&report, 2).logical_worker_id
        );
        assert_eq!(
            route(&report, 3).logical_worker_id,
            route(&report, 1).logical_worker_id
        );
        // Only A's first worker holds A, in its private G2. The router sees it
        // through HostPinned events and sends the repeat there.
        let repeat_route = route(&report, 4);
        assert_eq!(
            repeat_route.logical_worker_id,
            route(&report, 1).logical_worker_id
        );
        // Two G2 blocks at the default host_cache_hit_weight of 0.75 score 1.5,
        // rounded like the production router's overlap metric.
        assert_eq!(repeat_route.best_available_overlap_blocks, Some(2));
        assert_eq!(repeat_route.selected_overlap_blocks, Some(2));
        let repeat = record(&report, 4);
        assert_eq!(repeat.first_admission_g1_reused_input_tokens, Some(0));
        assert_eq!(repeat.first_admission_host_reused_input_tokens, Some(8));
    }

    #[test]
    fn cluster_shared_host_offload_is_scored_by_kv_router() {
        let host_offload = NativeHostOffloadConfig::new(64)
            .with_bandwidths(0.0, 0.0)
            .cluster_shared("test-kv-layout");
        let requests = evicted_prefix_requests();

        let report = replay_with_records(host_offload_args(Some(host_offload)), requests, 2);
        assert_eq!(report.request_counts.completed_requests, 4);
        assert_ne!(
            route(&report, 1).logical_worker_id,
            route(&report, 2).logical_worker_id
        );
        assert_eq!(
            route(&report, 3).logical_worker_id,
            route(&report, 1).logical_worker_id
        );
        let repeat = record(&report, 4);
        assert_eq!(repeat.first_admission_g1_reused_input_tokens, Some(0));
        assert_eq!(repeat.first_admission_host_reused_input_tokens, Some(8));
        // The router saw A only through HostPinned events: two shared G2 blocks
        // at 0.75 score 1.5 blocks, rounded to 2 for best, selected and tokens.
        let repeat_route = route(&report, 4);
        assert_eq!(repeat_route.best_available_overlap_blocks, Some(2));
        assert_eq!(repeat_route.selected_overlap_blocks, Some(2));
        assert_eq!(repeat_route.reported_overlap_tokens, Some(8));
    }

    /// `evicted_prefix_requests` on ranks whose G2 and KVCR-owned memory each
    /// hold one prompt: C pushes A out of G1 and both on A's worker, and KVCR
    /// writes A to that rank's disk.
    #[test]
    fn kvcr_disk_residency_routes_repeat_to_the_owning_worker() {
        let mut args = host_offload_args(Some(
            NativeHostOffloadConfig::new(2).with_bandwidths(0.0, 0.0),
        ));
        args.engine.kvcr = Some(
            serde_json::from_value(serde_json::json!({
                "local_g2": {"num_blocks": 2, "copy_bandwidth_gbps": 0.0},
                "g3": {
                    "num_blocks": 8,
                    "latency_to_first_byte_ms": 0.0,
                    "read_bandwidth_gbps": 0.0,
                    "write_bandwidth_gbps": 0.0
                }
            }))
            .unwrap(),
        );
        // Host credit is off, so only the Disk events of A's worker can score the repeat.
        let router_config = KvRouterConfig {
            host_cache_hit_weight: 0.0,
            disk_cache_hit_weight: 1.0,
            ..KvRouterConfig::default()
        };
        let report =
            replay_with_router_config(args, Some(router_config), evicted_prefix_requests(), 2);
        assert_eq!(report.request_counts.completed_requests, 4);
        let repeat_route = route(&report, 4);
        assert_eq!(
            repeat_route.logical_worker_id,
            route(&report, 1).logical_worker_id
        );
        assert_eq!(repeat_route.selected_overlap_blocks, Some(2));
    }

    /// Six one-second-apart copies of one 10-token prompt (two complete
    /// 4-token blocks), in the cache namespaces `a, a, b, none, none, c`.
    fn cache_salt_requests() -> Vec<DirectRequest> {
        [Some("a"), Some("a"), Some("b"), None, None, Some("c")]
            .into_iter()
            .enumerate()
            .map(|(index, cache_salt)| DirectRequest {
                cache_salt: cache_salt.map(str::to_owned),
                ..prompt_request(index as u128 + 1, 1, index as f64 * 1_000.0, 1)
            })
            .collect()
    }

    fn cache_salt_args(worker_type: WorkerType) -> MockerConfig {
        MockerConfig::from_value(serde_json::json!({
            "engine": {
                "backend": EngineType::Sglang,
                "worker_type": worker_type,
                "block_size": 4,
                "num_gpu_blocks": 512,
                "speedup_ratio": 1000.0
            }
        }))
        .unwrap()
    }

    /// Asserts, for each of `cache_salt_requests`, the best and the selected
    /// overlap in blocks that the KV router of `pool` saw, and the prompt
    /// tokens the engine reused at admission.
    fn assert_cache_salt_namespaces(report: &TraceSimulationReport, pool: ReplayRequestPool) {
        assert_eq!(report.request_counts.completed_requests, 6);
        let observed = (1..=6)
            .map(|id| {
                let record = record(report, id);
                let route = record
                    .routing_history
                    .iter()
                    .find(|route| route.pool == pool)
                    .expect("request was routed in the pool");
                (
                    route.best_available_overlap_blocks,
                    route.selected_overlap_blocks,
                    record.first_admission_reused_input_tokens,
                )
            })
            .collect::<Vec<_>>();
        let cold = (Some(0), Some(0), 0);
        let warm = (Some(2), Some(2), 8);
        assert_eq!(
            observed,
            [
                cold, // a: first use of the namespace
                warm, // a: same salt
                cold, // b: a's blocks are another namespace
                cold, // unsalted: no salted block is visible
                warm, // unsalted: as before cache salts existed
                cold, // c: the unsalted blocks are another namespace
            ]
        );
    }

    /// The SGLang engine hashes a salted prompt in its own cache namespace and
    /// publishes those hashes. A request list reaches the KV router without
    /// precomputed hashes, so the router has to derive the same identities.
    #[test]
    fn offline_kv_router_sees_engine_cache_salt_namespaces() {
        let report = replay_with_records(
            cache_salt_args(WorkerType::Aggregated),
            cache_salt_requests(),
            1,
        );
        assert_cache_salt_namespaces(&report, ReplayRequestPool::Agg);
    }

    /// The prefill pool's router indexes its engines' KV events the same way.
    #[test]
    fn offline_disagg_prefill_router_sees_engine_cache_salt_namespaces() {
        let report = simulate_trace_requests_disagg_with_router_mode_and_runtime_observers(
            OfflineDisaggReplayConfig {
                prefill_args: cache_salt_args(WorkerType::Prefill),
                decode_args: cache_salt_args(WorkerType::Decode),
                num_prefill_workers: 1,
                num_decode_workers: 1,
            },
            None,
            None,
            cache_salt_requests(),
            1.0,
            ReplayRouterMode::KvRouter,
            true,
            SlaThresholds::default(),
            ReplayRuntimeObservers::default(),
        )
        .unwrap();
        assert_cache_salt_namespaces(&report, ReplayRequestPool::Prefill);
    }

    fn attention_dp_requests(count: u32, spacing_ms: f64) -> Vec<DirectRequest> {
        (0..count)
            .map(|index| DirectRequest {
                tokens: vec![index; 16],
                max_output_tokens: 2,
                uuid: Some(Uuid::from_u128(u128::from(index) + 1)),
                arrival_timestamp_ms: Some(f64::from(index) * spacing_ms),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn offline_replay_queue_limit_counts_worker_endpoints() {
        let mut policy = NamedTempFile::new().unwrap();
        writeln!(
            policy,
            "policy_classes:
  - name: standard
    quantum: 1
    queue_policy: fcfs
    prefill_busy_threshold_frac: 0.0
    request_queue_limit_per_worker: 1"
        )
        .unwrap();
        let args = MockerConfig::from_value(serde_json::json!({
            "dp_size": 2,
            "engine": {
                "block_size": 4,
                "num_gpu_blocks": 128,
                "max_num_batched_tokens": 64,
                "max_num_seqs": 8,
                "timing_model": {"type": "fixed", "prefill_ms": 100.0, "decode_ms": 1.0}
            }
        }))
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..KvRouterConfig::default()
        };
        let replay = |count| {
            simulate_trace_requests_with_router_mode_and_runtime_observers(
                args.clone(),
                Some(config.clone()),
                None,
                attention_dp_requests(count, 0.0),
                2,
                1.0,
                ReplayRouterMode::KvRouter,
                true,
                SlaThresholds::default(),
                ReplayRuntimeObservers::default(),
            )
        };
        let report = replay(6).unwrap();
        let queued = report
            .per_request
            .iter()
            .filter(|request| request.routing_history[0].outcome == ReplayRoutingOutcome::Queued)
            .count();
        assert_eq!(report.per_request.len(), 6);
        assert_eq!(queued, 2);
        let error = replay(7).expect_err("both endpoint queue slots are occupied");
        assert!(
            format!("{error:#}").contains("queue requests limit reached (current=2, limit=2)"),
            "{error:#}"
        );
    }

    fn routed_ranks_per_pool(
        report: &TraceSimulationReport,
        router_mode: ReplayRouterMode,
    ) -> (RankSet, RankSet) {
        let mut prefill = BTreeSet::new();
        let mut decode = BTreeSet::new();
        for record in &report.per_request {
            for (pool, dp_size, seen) in [
                (ReplayRequestPool::Prefill, PREFILL_DP_SIZE, &mut prefill),
                (ReplayRequestPool::Decode, DECODE_DP_SIZE, &mut decode),
            ] {
                let mut routes = record.routing_history.iter().filter(|r| r.pool == pool);
                let route = routes.next().expect("one route per pool");
                assert!(routes.next().is_none(), "{pool:?} routed more than once");
                let worker = route.logical_worker_id.expect("logical worker id");
                let dp_rank = route.dp_rank.expect("dp rank");
                assert!(dp_rank < dp_size, "{pool:?} dp_rank {dp_rank} out of range");
                if router_mode == ReplayRouterMode::KvRouter {
                    // KvRouterPlacement hands AISimulate worker * dp_size + dp_rank as
                    // the scheduler id; the report must round-trip it to the same rank.
                    assert_eq!(
                        route.scheduler_id,
                        Some(worker * dp_size as usize + dp_rank as usize)
                    );
                }
                seen.insert((worker, dp_rank));
            }
        }
        (prefill, decode)
    }

    fn all_ranks(workers: usize, dp_size: u32) -> RankSet {
        (0..workers)
            .flat_map(|worker| (0..dp_size).map(move |rank| (worker, rank)))
            .collect()
    }

    #[rstest]
    #[case::round_robin(ReplayRouterMode::RoundRobin)]
    #[case::kv_router(ReplayRouterMode::KvRouter)]
    fn disagg_attention_dp_uses_native_backend_support(
        #[case] router_mode: ReplayRouterMode,
        #[values(EngineType::Vllm, EngineType::Sglang, EngineType::Trtllm)]
        prefill_engine: EngineType,
        #[values(EngineType::Vllm, EngineType::Sglang, EngineType::Trtllm)]
        decode_engine: EngineType,
    ) {
        let result = simulate_trace_requests_disagg_with_router_mode_and_runtime_observers(
            attention_dp_disagg_config(prefill_engine, decode_engine),
            None,
            None,
            attention_dp_requests(8, 10.0),
            1.0,
            router_mode,
            true,
            SlaThresholds::default(),
            ReplayRuntimeObservers::default(),
        );
        if prefill_engine != decode_engine {
            // The pinned native engine owns this restriction; Dynamo must not
            // reject it earlier using a second backend support matrix.
            let error = result.unwrap_err();
            assert!(matches!(
                error.downcast_ref::<aisim_core::replay::ReplayError>(),
                Some(aisim_core::replay::ReplayError::Invariant(_))
            ));
            assert!(error.to_string().contains("matching backend engine types"));
            return;
        }
        let report = result.unwrap();
        assert_eq!(report.request_counts.completed_requests, 8);
        assert_eq!(report.per_request.len(), 8);
        let (prefill, decode) = routed_ranks_per_pool(&report, router_mode);
        // KV routing breaks load ties by hash order, so only round-robin coverage is
        // deterministic.
        if router_mode == ReplayRouterMode::RoundRobin {
            assert_eq!(prefill, all_ranks(1, PREFILL_DP_SIZE));
            assert_eq!(decode, all_ranks(1, DECODE_DP_SIZE));
        }
    }

    #[rstest]
    #[case::round_robin(ReplayRouterMode::RoundRobin)]
    #[case::kv_router(ReplayRouterMode::KvRouter)]
    fn disagg_attention_dp_scale_up_keeps_rank_identity(
        #[case] router_mode: ReplayRouterMode,
        #[values(EngineType::Vllm, EngineType::Sglang, EngineType::Trtllm)] engine_type: EngineType,
    ) {
        const SCALE_UP_AT_MS: f64 = 50.0;
        // Idle FPM samples emit once per second, so a recheck more than a second after
        // scale-up carries every active rank of both workers regardless of traffic.
        const RECHECK_AT_MS: f64 = 1_100.0;

        struct ScaleUpOnce {
            ticks: Rc<RefCell<Vec<(RankSet, RankSet)>>>,
        }

        impl ReplayScalingPolicy for ScaleUpOnce {
            fn initial_tick_ms(&mut self) -> anyhow::Result<f64> {
                Ok(SCALE_UP_AT_MS)
            }

            fn on_tick(
                &mut self,
                snapshot: ReplayScalingSnapshot,
            ) -> anyhow::Result<ReplayScalingDecision> {
                let ranks = |fpm: &[(usize, ForwardPassSnapshot)]| {
                    fpm.iter().map(|(worker, s)| (*worker, s.dp_rank)).collect()
                };
                self.ticks
                    .borrow_mut()
                    .push((ranks(&snapshot.prefill_fpm), ranks(&snapshot.decode_fpm)));
                let is_first = snapshot.tick_ordinal == 0;
                Ok(ReplayScalingDecision {
                    target_prefill: is_first.then_some(2),
                    target_decode: is_first.then_some(2),
                    next_tick_ms: is_first.then_some(RECHECK_AT_MS),
                })
            }
        }

        let ticks = Rc::new(RefCell::new(Vec::new()));
        // Arrivals span 0..1125 ms: most route after the scale-up, and the replay
        // outlives the recheck tick.
        let report = simulate_trace_requests_disagg_with_router_mode_and_runtime_observers(
            attention_dp_disagg_config(engine_type, engine_type),
            None,
            None,
            attention_dp_requests(16, 75.0),
            1.0,
            router_mode,
            true,
            SlaThresholds::default(),
            ReplayRuntimeObservers {
                scaling_policy: Some(Box::new(ScaleUpOnce {
                    ticks: Rc::clone(&ticks),
                })),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(report.request_counts.completed_requests, 16);
        let ticks = ticks.borrow();
        let [before, after] = ticks.as_slice() else {
            panic!("expected two scaling ticks, got {}", ticks.len());
        };
        assert_eq!(before.0, all_ranks(1, PREFILL_DP_SIZE));
        assert_eq!(before.1, all_ranks(1, DECODE_DP_SIZE));
        assert_eq!(after.0, all_ranks(2, PREFILL_DP_SIZE));
        assert_eq!(after.1, all_ranks(2, DECODE_DP_SIZE));

        let (prefill, decode) = routed_ranks_per_pool(&report, router_mode);
        assert!(prefill.is_subset(&all_ranks(2, PREFILL_DP_SIZE)));
        assert!(decode.is_subset(&all_ranks(2, DECODE_DP_SIZE)));
        if router_mode == ReplayRouterMode::RoundRobin {
            assert_eq!(prefill, all_ranks(2, PREFILL_DP_SIZE));
            assert_eq!(decode, all_ranks(2, DECODE_DP_SIZE));
        }
    }

    #[rstest]
    #[case::vllm(EngineType::Vllm)]
    #[case::trtllm(EngineType::Trtllm)]
    fn native_g1_runs_through_offline_replay_entrypoint(#[case] engine_type: EngineType) {
        let args = MockerConfig::from_value(serde_json::json!({
            "engine": {
                "backend": engine_type,
                "block_size": 4,
                "num_gpu_blocks": 16,
                "max_num_batched_tokens": 16,
                "max_num_seqs": 2,
                "enable_prefix_caching": true,
                "enable_chunked_prefill": true,
                "speedup_ratio": 1000.0
            }
        }))
        .unwrap();
        let requests = [11_u128, 22]
            .into_iter()
            .enumerate()
            .map(|(index, uuid)| DirectRequest {
                tokens: (0..8).collect(),
                max_output_tokens: 2,
                output_token_ids: Some(vec![100, 101]),
                uuid: Some(Uuid::from_u128(uuid)),
                dp_rank: 0,
                arrival_timestamp_ms: Some(index as f64 * 100.0),
                ..Default::default()
            })
            .collect();

        // This public API normalizes/validates args and then executes the
        // deterministic aggregated replay runtime used by offline replay.
        let report = simulate_trace_requests(args, requests, 1, 1.0).unwrap();

        assert_eq!(report.request_counts.num_requests, 2);
        assert_eq!(report.request_counts.completed_requests, 2);
        assert_eq!(report.request_counts.total_output_tokens, 4);
        assert!(
            report.first_admission_prefix_cache_reused_ratio > 0.0,
            "second identical prompt should reuse native G1 prefix blocks"
        );
    }

    #[test]
    fn disagg_sglang_fails_a_handoff_into_a_pool_smaller_than_its_decode_reservation() {
        // 131 blocks of 4 tokens: one block short of a 16-token prompt plus the
        // 512 decode tokens that an SGLang destination reserves for each handoff
        // by default.
        let role_args = |worker_type: WorkerType| {
            MockerConfig::from_value(serde_json::json!({
                "engine": {
                    "backend": EngineType::Sglang,
                    "worker_type": worker_type,
                    "block_size": 4,
                    "num_gpu_blocks": 131,
                    "speedup_ratio": 1000.0
                }
            }))
            .unwrap()
        };
        let report = simulate_trace_requests_disagg_with_router_mode_and_runtime_observers(
            OfflineDisaggReplayConfig {
                prefill_args: role_args(WorkerType::Prefill),
                decode_args: role_args(WorkerType::Decode),
                num_prefill_workers: 1,
                num_decode_workers: 1,
            },
            None,
            None,
            attention_dp_requests(2, 10.0),
            1.0,
            ReplayRouterMode::RoundRobin,
            true,
            SlaThresholds::default(),
            ReplayRuntimeObservers::default(),
        )
        .unwrap();

        assert_eq!(report.request_counts.completed_requests, 0);
        assert_eq!(report.per_request.len(), 2);
        assert!(report.per_request.iter().all(|record| {
            record.terminal_status == aisim_core::replay::ReplayTerminalStatus::Failed
        }));
    }

    #[test]
    fn one_worker_sglang_rejects_a_request_that_cannot_fit() {
        let args = MockerConfig::from_value(serde_json::json!({
            "engine": {
                "backend": EngineType::Sglang,
                "block_size": 4,
                "num_gpu_blocks": 1,
                "speedup_ratio": 1000.0,
                "sglang": {
                    "chunked_prefill_size": 8
                }
            }
        }))
        .unwrap();
        let request = DirectRequest {
            tokens: vec![1; 8],
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(1)),
            dp_rank: 0,
            arrival_timestamp_ms: Some(0.0),
            ..Default::default()
        };

        // SGLang refuses the request at admission, so the replay ends instead
        // of stalling on a request that can never run.
        let report = simulate_trace_requests_with_router_mode_and_runtime_observers(
            args,
            None,
            None,
            vec![request],
            1,
            1.0,
            ReplayRouterMode::RoundRobin,
            true,
            SlaThresholds::default(),
            ReplayRuntimeObservers::default(),
        )
        .unwrap();

        assert_eq!(report.request_counts.num_requests, 1);
        assert_eq!(report.request_counts.completed_requests, 0);
        assert_eq!(report.per_request.len(), 1);
        assert_eq!(
            report.per_request[0].terminal_status,
            aisim_core::replay::ReplayTerminalStatus::Rejected
        );
    }

    #[test]
    fn agentic_mooncake_trace_file_loads_and_scales_timing() {
        let mut file = NamedTempFile::new().unwrap();
        writeln!(
            file,
            "{}",
            serde_json::json!({
                "schema": "dynamo.agentic_mooncake",
                "version": 2,
                "block_size": 4,
                "hash_id_scope": "local",
                "source": {"format": "test", "digest": "scaled-timing"}
            })
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            serde_json::json!({
                "request_id": "r1",
                "play_id": "play",
                "session_id": "root",
                "model": "model",
                "not_before_ms": 100.0,
                "input_length": 4,
                "output_length": 1,
                "hash_ids": [1],
                "dependencies": []
            })
        )
        .unwrap();
        writeln!(
            file,
            "{}",
            serde_json::json!({
                "request_id": "r2",
                "play_id": "play",
                "session_id": "dependent",
                "model": "model",
                "not_before_ms": 130.0,
                "input_length": 4,
                "output_length": 1,
                "hash_ids": [1],
                "dependencies": [{
                    "request_id": "r1",
                    "trigger": "completion",
                    "delay_ms": 16.0,
                    "relation": "sequence"
                }]
            })
        )
        .unwrap();

        let trace =
            load_agentic_trace_from_file(file.path(), 4, TraceFileFormat::AgenticMooncake, 2.0)
                .unwrap();

        assert_eq!(trace.nodes()[0].not_before_ms(), 0.0);
        assert_eq!(trace.nodes()[1].not_before_ms(), 15.0);
        assert_eq!(trace.nodes()[1].dependencies()[0].delay_ms, 8.0);

        for engine_type in [EngineType::Vllm, EngineType::Sglang] {
            let mut args = replay_test_args();
            args.backend = engine_type;
            if engine_type == EngineType::Sglang {
                args.sglang.chunked_prefill_size = 64;
            }
            let report = simulate_agentic_trace_workload_with_router_mode(
                args,
                None,
                None,
                trace.clone(),
                1,
                ReplayRouterMode::RoundRobin,
                true,
                None,
                Some(1),
                SlaThresholds::default(),
            )
            .unwrap();
            assert_eq!(report.request_counts.completed_requests, 2);
            let trajectories = report.trajectories.unwrap();
            assert_eq!(trajectories.total, 1);
            assert_eq!(trajectories.completed, 1);
            assert_eq!(trajectories.incomplete, 0);
            assert!(trajectories.e2e.max_ms > 0.0);
        }

        let report = simulate_trace_live_file_with_router_mode_and_format_and_options(
            replay_test_args(),
            None,
            None,
            file.path(),
            4,
            2,
            2.0,
            ReplayRouterMode::KvRouter,
            TraceFileFormat::AgenticMooncake,
            0.0,
            0,
            true,
            None,
            SlaThresholds::default(),
        )
        .unwrap();
        assert_eq!(report.request_counts.completed_requests, 2);
        assert_eq!(report.per_request.len(), 2);
    }

    #[test]
    fn single_turn_legacy_trace_formats_use_request_path() {
        let trace = Trace {
            block_size: 4,
            sessions: vec![
                SessionTrace {
                    session_id: "request_1".to_string(),
                    first_arrival_timestamp_ms: Some(0.0),
                    turns: vec![TurnTrace {
                        input_length: 4,
                        max_output_tokens: 1,
                        hash_ids: vec![1],
                        delay_after_previous_ms: 0.0,
                        ..Default::default()
                    }],
                },
                SessionTrace {
                    session_id: "request_2".to_string(),
                    first_arrival_timestamp_ms: Some(0.0),
                    turns: vec![TurnTrace {
                        input_length: 4,
                        max_output_tokens: 1,
                        hash_ids: vec![2],
                        delay_after_previous_ms: 0.0,
                        ..Default::default()
                    }],
                },
            ],
        };

        for trace_format in [TraceFileFormat::Mooncake, TraceFileFormat::MooncakeDelta] {
            let requests = single_turn_trace_requests(trace_format, &trace)
                .unwrap()
                .expect("single-turn traces should become request traces");

            assert_eq!(requests.len(), 2);
            assert_eq!(requests[0].arrival_timestamp_ms, Some(0.0));
            assert_eq!(requests[1].arrival_timestamp_ms, Some(0.0));
        }

        assert!(
            single_turn_trace_requests(TraceFileFormat::Dynamo, &trace)
                .unwrap()
                .is_none(),
            "Dynamo traces must retain compact prompts in the workload path"
        );
    }

    #[test]
    fn single_turn_request_trace_formats_without_timestamps_are_rejected() {
        let trace = Trace {
            block_size: 4,
            sessions: vec![SessionTrace {
                session_id: "request_1".to_string(),
                first_arrival_timestamp_ms: None,
                turns: vec![TurnTrace {
                    input_length: 4,
                    max_output_tokens: 1,
                    hash_ids: vec![1],
                    delay_after_previous_ms: 0.0,
                    ..Default::default()
                }],
            }],
        };

        for trace_format in [TraceFileFormat::Mooncake, TraceFileFormat::MooncakeDelta] {
            let err = single_turn_trace_requests(trace_format, &trace)
                .expect_err("missing first_arrival_timestamp_ms must error before reaching the timestamped request path");
            assert!(
                err.to_string().contains("first_arrival_timestamp_ms"),
                "expected validation error to mention first_arrival_timestamp_ms, got {err}",
            );
        }
    }

    #[test]
    fn weka_trace_uses_aisimulate_ingestion_and_preserves_source_evidence() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.json");
        std::fs::write(
            &source,
            serde_json::to_vec(&serde_json::json!({
                "id": "play",
                "models": ["model", "other-model"],
                "block_size": 4,
                "hash_id_scope": "local",
                "requests": [
                    {"t": 1.0, "type": "s", "model": "model", "in": 4, "out": 1, "hash_ids": [1], "api_time": 0.2},
                    {"t": 1.4, "type": "s", "model": "other-model", "in": 8, "out": 0, "hash_ids": [1, 2]}
                ]
            }))
            .unwrap(),
        )
        .unwrap();

        let trace = load_agentic_trace_from_file(&source, 0, TraceFileFormat::Weka, 2.0).unwrap();

        assert_eq!(trace.source().format, "weka");
        assert_eq!(trace.block_size(), 4);
        assert_eq!(trace.node_count(), 2);
        assert_eq!(trace.nodes()[0].source_play_ordinal(), Some(0));
        assert_eq!(trace.nodes()[0].recorded_api_time_ms(), Some(200.0));
        assert_eq!(trace.nodes()[1].recorded_api_time_ms(), None);
        assert_eq!(trace.nodes()[1].max_output_tokens(), 0);
        assert_eq!(trace.nodes()[0].not_before_ms(), 0.0);
        assert_eq!(trace.nodes()[1].not_before_ms(), 200.0);
        assert_eq!(trace.nodes()[1].dependencies()[0].delay_ms, 100.0);
        assert_eq!(
            trace.identity().source_models,
            ["model".to_string(), "other-model".to_string()]
        );

        let error =
            load_agentic_trace_from_file(&source, 512, TraceFileFormat::Weka, 1.0).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Weka source block size 4 does not match configured block size 512")
        );
    }
}
