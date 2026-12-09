// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo-owned Router/Planner composition for the shared AISimulate Replayer.

use aisim_core::replay::{
    AggregatedRoundRobinPlacement, NoEngineEvents, NoReplayMetadata, PoolRoundRobinPlacement,
    ReplayComposition, ReplayDeterminism, ReplayEngineObservation, ReplayScalingPolicy, ReplaySpec,
    WorkerTopology,
};
use anyhow::{Context, Result, bail};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_router_protocol::WorkerType;
use dynamo_scheduler::host::RouterPrefillLoadModel;
use std::collections::HashSet;
use std::marker::PhantomData;

use super::{KvReplayMetadata, KvRouterPlacement};
use crate::common::protocols::MockerConfig;
use crate::replay::offline::extensions::kv_events::{
    NoRouterEventObservation, RouterEventBatch, RouterEventObservation,
};
use crate::replay::{ConversationAffinityConfig, ReplayPrefillLoadEstimator, ReplayRouterControls};

/// Round-robin placement with an optional Dynamo Planner scaling policy.
pub(in crate::replay) struct RoundRobinReplayComposition {
    affinity_enabled: bool,
    scaling_policy: Option<Box<dyn ReplayScalingPolicy>>,
    scaling_enabled: bool,
}

impl RoundRobinReplayComposition {
    pub(in crate::replay) fn new(scaling_policy: Option<Box<dyn ReplayScalingPolicy>>) -> Self {
        Self {
            affinity_enabled: crate::replay::replay_scope()
                .conversation_affinity
                .is_some(),
            scaling_enabled: scaling_policy.is_some(),
            scaling_policy,
        }
    }
}

impl ReplayComposition for RoundRobinReplayComposition {
    type Metadata = NoReplayMetadata;
    type Observation = NoEngineEvents;
    type AggregatedPlacement = AggregatedRoundRobinPlacement<()>;
    type DisaggregatedPlacement = PoolRoundRobinPlacement<()>;

    fn validate_spec(&self, spec: &ReplaySpec) -> aisim_core::replay::ReplayResult<()> {
        if spec.adapters.placement.provider != "round_robin" {
            return Err(aisim_core::replay::ReplayError::InvalidSpec(format!(
                "round-robin composition received placement provider {:?}",
                spec.adapters.placement.provider
            )));
        }
        validate_adapter_descriptors(spec, "round_robin", self.scaling_enabled)?;
        if self.affinity_enabled {
            return Err(aisim_core::replay::ReplayError::InvalidSpec(
                "conversation affinity requires the Dynamo KV router".into(),
            ));
        }
        Ok(())
    }

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> Result<Self::AggregatedPlacement> {
        Ok(AggregatedRoundRobinPlacement::new(dp_size, topology))
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> Result<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        Ok((
            PoolRoundRobinPlacement::new(prefill_topology),
            PoolRoundRobinPlacement::new(decode_topology),
        ))
    }

    fn take_scaling_policy(&mut self) -> anyhow::Result<Option<Box<dyn ReplayScalingPolicy>>> {
        Ok(self.scaling_policy.take())
    }
}

enum KvTopologyConfig {
    Aggregated {
        args: Box<MockerConfig>,
        num_workers: usize,
    },
    Disaggregated {
        prefill_args: Box<MockerConfig>,
        decode_args: Box<MockerConfig>,
        num_prefill_workers: usize,
        num_decode_workers: usize,
    },
}

/// KV-aware placement plus an optional Dynamo Planner scaling policy. `O` selects which engine KV
/// events the router observes.
pub(in crate::replay) struct KvReplayComposition<O = RouterEventObservation> {
    topology: KvTopologyConfig,
    conversation_affinity: Option<ConversationAffinityConfig>,
    router_config: Option<KvRouterConfig>,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    scaling_policy: Option<Box<dyn ReplayScalingPolicy>>,
    scaling_enabled: bool,
    /// Set by the Replayer from its capture options. Only an explicit
    /// [`ReplayDeterminism::CanonicalV1`] seeds the selectors; seeded selection breaks ties in
    /// stable worker order.
    determinism: ReplayDeterminism,
    /// Captured from [`crate::replay::ReplayScope`] at construction.
    kv_event_lag_ms: f64,
    /// Captured from [`crate::replay::ReplayScope`] at construction. Each placement registers its
    /// selector control here under its worker type.
    router_controls: Option<ReplayRouterControls>,
    /// Captured from [`crate::replay::ReplayScope`] at construction.
    router_plugins: Option<RouterPluginRegistry>,
    observation: PhantomData<O>,
}

impl KvReplayComposition {
    pub(in crate::replay) fn aggregated(
        args: MockerConfig,
        num_workers: usize,
        router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
        scaling_policy: Option<Box<dyn ReplayScalingPolicy>>,
    ) -> Self {
        let scaling_enabled = scaling_policy.is_some();
        let scope = crate::replay::replay_scope();
        Self {
            topology: KvTopologyConfig::Aggregated {
                args: Box::new(args),
                num_workers,
            },
            conversation_affinity: scope.conversation_affinity,
            router_config,
            prefill_load_estimator,
            scaling_policy,
            scaling_enabled,
            determinism: ReplayDeterminism::Random,
            kv_event_lag_ms: scope.kv_event_lag_ms,
            router_controls: scope.router_controls,
            router_plugins: scope.router_plugins,
            observation: PhantomData,
        }
    }

    pub(in crate::replay) fn disaggregated(
        prefill_args: MockerConfig,
        decode_args: MockerConfig,
        num_prefill_workers: usize,
        num_decode_workers: usize,
        router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
        scaling_policy: Option<Box<dyn ReplayScalingPolicy>>,
    ) -> Self {
        let scaling_enabled = scaling_policy.is_some();
        let scope = crate::replay::replay_scope();
        Self {
            topology: KvTopologyConfig::Disaggregated {
                prefill_args: Box::new(prefill_args),
                decode_args: Box::new(decode_args),
                num_prefill_workers,
                num_decode_workers,
            },
            conversation_affinity: scope.conversation_affinity,
            router_config,
            prefill_load_estimator,
            scaling_policy,
            scaling_enabled,
            determinism: ReplayDeterminism::Random,
            kv_event_lag_ms: scope.kv_event_lag_ms,
            router_controls: scope.router_controls,
            router_plugins: scope.router_plugins,
            observation: PhantomData,
        }
    }

    pub(in crate::replay) fn reads_engine_kv_events(&self) -> bool {
        self.router_config
            .as_ref()
            .is_none_or(|config| config.use_kv_events)
    }

    /// The same composition for a router without KV events: its engines export none, so engine
    /// settings that cannot export them (an explicit `prefix_match_unit`) still replay.
    pub(in crate::replay) fn without_engine_kv_events(
        self,
    ) -> KvReplayComposition<NoRouterEventObservation> {
        KvReplayComposition {
            topology: self.topology,
            conversation_affinity: self.conversation_affinity,
            router_config: self.router_config,
            prefill_load_estimator: self.prefill_load_estimator,
            scaling_policy: self.scaling_policy,
            scaling_enabled: self.scaling_enabled,
            determinism: self.determinism,
            kv_event_lag_ms: self.kv_event_lag_ms,
            router_controls: self.router_controls,
            router_plugins: self.router_plugins,
            observation: PhantomData,
        }
    }
}

impl<O> KvReplayComposition<O> {
    fn register_router_control(&self, worker_type: WorkerType, placement: &KvRouterPlacement) {
        if let Some(controls) = &self.router_controls {
            controls.register(worker_type, placement.selector_control());
        }
    }
}

impl<O: ReplayEngineObservation<Batch = RouterEventBatch>> ReplayComposition
    for KvReplayComposition<O>
{
    type Metadata = KvReplayMetadata;
    type Observation = O;
    type AggregatedPlacement = KvRouterPlacement;
    type DisaggregatedPlacement = KvRouterPlacement;

    fn validate_spec(&self, spec: &ReplaySpec) -> aisim_core::replay::ReplayResult<()> {
        if spec.adapters.placement.provider != "dynamo_kv_router" {
            return Err(aisim_core::replay::ReplayError::InvalidSpec(format!(
                "Dynamo KV composition received placement provider {:?}",
                spec.adapters.placement.provider
            )));
        }
        validate_adapter_descriptors(spec, "dynamo_kv_router", self.scaling_enabled)?;
        if self.conversation_affinity.is_some() && self.scaling_enabled {
            return Err(aisim_core::replay::ReplayError::InvalidSpec(
                "conversation affinity requires static worker pools".into(),
            ));
        }
        Ok(())
    }

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> Result<Self::AggregatedPlacement> {
        let KvTopologyConfig::Aggregated { args, num_workers } = &self.topology else {
            bail!("disaggregated Router composition used for aggregated replay");
        };
        validate_runtime_topology("aggregated", args, *num_workers, dp_size, &topology)?;
        let placement = KvRouterPlacement::new_with_selector_seed(
            args,
            self.router_config.take(),
            self.prefill_load_estimator.take(),
            &topology,
            self.determinism.selector_seed(),
            WorkerType::Aggregated,
            self.router_plugins.as_ref(),
        )?
        .with_kv_event_lag_ms(self.kv_event_lag_ms)?
        .with_conversation_affinity(self.conversation_affinity)?;
        self.register_router_control(WorkerType::Aggregated, &placement);
        Ok(placement)
    }

    fn create_disaggregated_placements(
        &mut self,
        prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> Result<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        let KvTopologyConfig::Disaggregated {
            prefill_args,
            decode_args,
            num_prefill_workers,
            num_decode_workers,
        } = &self.topology
        else {
            bail!("aggregated Router composition used for disaggregated replay");
        };
        validate_runtime_topology(
            "prefill",
            prefill_args,
            *num_prefill_workers,
            prefill_dp_size,
            &prefill_topology,
        )?;
        validate_runtime_topology(
            "decode",
            decode_args,
            *num_decode_workers,
            decode_dp_size,
            &decode_topology,
        )?;
        let router_config = self.router_config.take();
        let prefill = KvRouterPlacement::new_with_selector_seed(
            prefill_args,
            Some(derive_prefill_router_config(
                prefill_args,
                router_config.clone(),
            )),
            self.prefill_load_estimator.take(),
            &prefill_topology,
            self.determinism.selector_seed(),
            WorkerType::Prefill,
            self.router_plugins.as_ref(),
        )
        .context("constructing prefill KV Router placement")?
        .with_kv_event_lag_ms(self.kv_event_lag_ms)?
        .with_conversation_affinity(self.conversation_affinity)?;
        let decode = KvRouterPlacement::new_with_selector_seed(
            decode_args,
            Some(derive_decode_router_config(decode_args, router_config)),
            None,
            &decode_topology,
            self.determinism.selector_seed(),
            WorkerType::Decode,
            self.router_plugins.as_ref(),
        )
        .context("constructing decode KV Router placement")?
        .with_kv_event_lag_ms(self.kv_event_lag_ms)?
        .with_conversation_affinity(self.conversation_affinity)?;
        self.register_router_control(WorkerType::Prefill, &prefill);
        self.register_router_control(WorkerType::Decode, &decode);
        Ok((prefill, decode))
    }

    fn take_scaling_policy(&mut self) -> anyhow::Result<Option<Box<dyn ReplayScalingPolicy>>> {
        Ok(self.scaling_policy.take())
    }

    fn set_determinism(
        &mut self,
        determinism: ReplayDeterminism,
    ) -> aisim_core::replay::ReplayResult<()> {
        self.determinism = determinism;
        Ok(())
    }
}

fn validate_adapter_descriptors(
    spec: &ReplaySpec,
    expected_placement: &str,
    scaling_enabled: bool,
) -> aisim_core::replay::ReplayResult<()> {
    if spec.adapters.placement.provider != expected_placement {
        return Err(aisim_core::replay::ReplayError::InvalidSpec(format!(
            "composition requires placement provider {expected_placement:?}, got {:?}",
            spec.adapters.placement.provider
        )));
    }
    if !spec.adapters.placement.config.is_null() {
        return Err(aisim_core::replay::ReplayError::InvalidSpec(format!(
            "placement provider {expected_placement:?} received an unused config descriptor"
        )));
    }

    let expected_scaling = if scaling_enabled {
        "dynamo_planner"
    } else {
        "none"
    };
    if spec.adapters.scaling.provider != expected_scaling {
        return Err(aisim_core::replay::ReplayError::InvalidSpec(format!(
            "composition requires scaling provider {expected_scaling:?}, got {:?}",
            spec.adapters.scaling.provider
        )));
    }
    if !spec.adapters.scaling.config.is_null() {
        return Err(aisim_core::replay::ReplayError::InvalidSpec(format!(
            "scaling provider {expected_scaling:?} received an unused config descriptor"
        )));
    }
    Ok(())
}

fn validate_runtime_topology(
    stage: &str,
    args: &MockerConfig,
    expected_workers: usize,
    dp_size: u32,
    topology: &[WorkerTopology],
) -> Result<()> {
    let configured_dp = args.dp_size.max(1);
    if dp_size != configured_dp {
        bail!(
            "{stage} Replay topology DP size {dp_size} disagrees with Dynamo engine DP size {configured_dp}"
        );
    }
    if topology.len() != expected_workers {
        bail!(
            "{stage} Replay topology has {} logical workers but Dynamo composition was configured for {expected_workers}",
            topology.len()
        );
    }

    let expected_ranks = usize::try_from(dp_size).context("Replay DP size does not fit usize")?;
    let mut scheduler_ids = HashSet::new();
    for (expected_worker_id, worker) in topology.iter().enumerate() {
        if worker.worker_id != expected_worker_id {
            bail!(
                "{stage} Replay topology worker IDs must be contiguous: expected {expected_worker_id}, got {}",
                worker.worker_id
            );
        }
        if worker.scheduler_ids.len() != expected_ranks {
            bail!(
                "{stage} Replay worker {} exposes {} scheduler ranks; expected DP size {dp_size}",
                worker.worker_id,
                worker.scheduler_ids.len()
            );
        }
        for scheduler_id in &worker.scheduler_ids {
            if !scheduler_ids.insert(*scheduler_id) {
                bail!("{stage} Replay topology repeats scheduler ID {scheduler_id}");
            }
        }
    }
    Ok(())
}

fn base_router_config(
    args: &MockerConfig,
    router_config: Option<KvRouterConfig>,
) -> KvRouterConfig {
    let mut config = router_config.unwrap_or_default();
    if let Some(policy) = args.runtime.router_queue_policy {
        config.router_queue_policy = policy;
    }
    config
}

pub(in crate::replay) fn derive_prefill_router_config(
    args: &MockerConfig,
    router_config: Option<KvRouterConfig>,
) -> KvRouterConfig {
    let mut config = base_router_config(args, router_config);
    config.router_track_active_blocks = false;
    config
}

pub(in crate::replay) fn derive_decode_router_config(
    args: &MockerConfig,
    router_config: Option<KvRouterConfig>,
) -> KvRouterConfig {
    let mut config = base_router_config(args, router_config);
    config.overlap_score_credit = 0.0;
    config.router_assume_kv_reuse = false;
    config.router_track_prefill_tokens = false;
    config.router_prefill_load_model = RouterPrefillLoadModel::None;
    config
}

struct ObservingKvReplayComposition<O> {
    inner: KvReplayComposition<O>,
    observations: aisim_core::fleet::RequestObservations,
}

impl<O: ReplayEngineObservation<Batch = RouterEventBatch>> ReplayComposition
    for ObservingKvReplayComposition<O>
{
    type Metadata = KvReplayMetadata;
    type Observation = O;
    type AggregatedPlacement = aisim_core::fleet::ObservingPlacement<KvRouterPlacement>;
    type DisaggregatedPlacement = aisim_core::fleet::ObservingPlacement<KvRouterPlacement>;

    fn validate_spec(&self, spec: &ReplaySpec) -> aisim_core::replay::ReplayResult<()> {
        self.inner.validate_spec(spec)
    }

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> Result<Self::AggregatedPlacement> {
        let placement = self
            .inner
            .create_aggregated_placement(dp_size, topology.clone())?;
        Ok(aisim_core::fleet::ObservingPlacement::new(
            placement,
            &topology,
            std::sync::Arc::clone(&self.observations),
            true,
        ))
    }

    fn create_disaggregated_placements(
        &mut self,
        prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> Result<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        let (prefill, decode) = self.inner.create_disaggregated_placements(
            prefill_dp_size,
            prefill_topology.clone(),
            decode_dp_size,
            decode_topology.clone(),
        )?;
        Ok((
            aisim_core::fleet::ObservingPlacement::new(
                prefill,
                &prefill_topology,
                std::sync::Arc::clone(&self.observations),
                false,
            ),
            aisim_core::fleet::ObservingPlacement::new(
                decode,
                &decode_topology,
                std::sync::Arc::clone(&self.observations),
                true,
            ),
        ))
    }

    fn take_scaling_policy(&mut self) -> anyhow::Result<Option<Box<dyn ReplayScalingPolicy>>> {
        self.inner.take_scaling_policy()
    }

    fn set_determinism(
        &mut self,
        _determinism: ReplayDeterminism,
    ) -> aisim_core::replay::ReplayResult<()> {
        // Fleet replays drive Replayer via an external workload source (which
        // requires `ReplayDeterminism::Random` on `ReplayCaptureOptions` so
        // request UUIDs are preserved), while keeping the KV router selector
        // deterministically seeded via `CanonicalV1`.
        self.inner.set_determinism(ReplayDeterminism::CanonicalV1)
    }
}

fn mocker_config_from_fleet_engine(
    engine: &aisim_core::fleet::PoolEngineConfig,
    worker_type: aisim_core::engine::WorkerType,
) -> Result<MockerConfig> {
    let parallelism = engine.parallelism.clone().unwrap_or_default();
    let mut rank = engine.rank_config();
    rank.worker_type = worker_type;
    let launch = aisim_core::engine::EngineLaunchConfig {
        engine: rank,
        dp_size: parallelism.attention_data.max(1),
        tensor_parallel_size: parallelism.tensor.max(1) as usize,
        startup_time: (engine.startup_delay_ms > 0.0).then_some(engine.startup_delay_ms / 1000.0),
        num_gpu_blocks_is_explicit: true,
        ..aisim_core::engine::EngineLaunchConfig::default()
    };
    MockerConfig {
        engine: launch,
        ..MockerConfig::default()
    }
    .normalized()
}

/// Run one fleet pool generation on AISim's `Replayer` using Dynamo's KV-aware
/// [`KvReplayComposition`] as the pool's local router, while preserving
/// real-time `worker_id` and `reused_input_tokens` observations for streaming
/// Parquet output.
pub fn run_fleet_kv_pool_replay(
    mut req: aisim_core::fleet::PoolReplayRequest,
) -> Result<aisim_core::ReplayReport> {
    req.spec.adapters.placement = aisim_core::replay::ProviderSpec {
        provider: "dynamo_kv_router".into(),
        config: serde_json::Value::Null,
    };
    req.spec.adapters.scaling = aisim_core::replay::ProviderSpec {
        provider: "dynamo_planner".into(),
        config: serde_json::Value::Null,
    };

    let mut router_config = KvRouterConfig::default();
    if !req.engine.kv_cache.prefix_caching {
        router_config.use_kv_events = false;
    }

    let composition = match req.engine.mode {
        aisim_core::fleet::EngineMode::Aggregated => {
            let args = mocker_config_from_fleet_engine(
                &req.engine,
                aisim_core::engine::WorkerType::Aggregated,
            )?;
            KvReplayComposition::aggregated(
                args,
                req.engine.decode_workers(),
                Some(router_config),
                None,
                Some(req.scaling),
            )
        }
        aisim_core::fleet::EngineMode::Disaggregated => {
            let prefill_args = mocker_config_from_fleet_engine(
                &req.engine,
                aisim_core::engine::WorkerType::Prefill,
            )?;
            let decode_args = mocker_config_from_fleet_engine(
                &req.engine,
                aisim_core::engine::WorkerType::Decode,
            )?;
            KvReplayComposition::disaggregated(
                prefill_args,
                decode_args,
                req.engine.prefill_workers(),
                req.engine.decode_workers(),
                Some(router_config),
                None,
                Some(req.scaling),
            )
        }
    };

    let factory = req.factory;
    if composition.reads_engine_kv_events() {
        let observing = ObservingKvReplayComposition {
            inner: composition,
            observations: req.observations,
        };
        Ok(
            aisim_core::replay::Replayer::with_composition(req.spec, factory, observing)?
                .with_capture_options(req.capture_opts)
                .with_telemetry_observer(req.telemetry_interval_ms, req.telemetry_observer)?
                .run_with_source(req.source)?,
        )
    } else {
        let observing = ObservingKvReplayComposition {
            inner: composition.without_engine_kv_events(),
            observations: req.observations,
        };
        Ok(
            aisim_core::replay::Replayer::with_composition(req.spec, factory, observing)?
                .with_capture_options(req.capture_opts)
                .with_telemetry_observer(req.telemetry_interval_ms, req.telemetry_observer)?
                .run_with_source(req.source)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aisim_core::replay::{ProviderSpec, ReplayAdapters, ReplayTopology, WorkerPoolSpec};

    use crate::common::protocols::DirectRequest;
    use crate::replay::ReplayRouterMode;

    fn spec(scaling: ProviderSpec) -> ReplaySpec {
        ReplaySpec {
            version: 1,
            topology: ReplayTopology::Aggregated {
                workers: WorkerPoolSpec::default(),
            },
            engine: serde_json::Value::Null,
            adapters: ReplayAdapters {
                placement: ProviderSpec::round_robin(),
                scaling,
            },
            max_sim_time_ms: None,
            max_in_flight: None,
            record_per_request: false,
            sla: Default::default(),
            encoder: None,
            requests: Vec::new(),
        }
    }

    #[test]
    fn injected_scaling_policy_must_match_serializable_descriptor() {
        let composition = RoundRobinReplayComposition::new(None);
        let error = composition
            .validate_spec(&spec(ProviderSpec {
                provider: "dynamo_planner".into(),
                config: serde_json::Value::Null,
            }))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires scaling provider \"none\"")
        );
        let composition = crate::replay::with_replay_scope(
            crate::replay::ReplayScope {
                conversation_affinity: Some(Default::default()),
                ..Default::default()
            },
            || RoundRobinReplayComposition::new(None),
        )
        .unwrap();
        // Validation must retain the setting after its construction scope ends.
        assert!(
            composition
                .validate_spec(&spec(ProviderSpec::no_scaling()))
                .unwrap_err()
                .to_string()
                .contains("requires the Dynamo KV router")
        );
    }

    #[test]
    fn runtime_topology_must_match_dynamo_dp_and_worker_shape() {
        let args = MockerConfig::from_value(serde_json::json!({"dp_size":2})).unwrap();
        let error = validate_runtime_topology(
            "aggregated",
            &args,
            1,
            2,
            &[WorkerTopology {
                worker_id: 0,
                scheduler_ids: vec![0],
                router_hint: false,
            }],
        )
        .unwrap_err();
        assert!(error.to_string().contains("expected DP size 2"));
    }

    #[test]
    fn native_vllm_kv_router_does_not_observe_blocks_before_pass_completion() {
        let args = MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 64,
                "num_gpu_blocks": 64,
                "max_num_seqs": 4,
                "max_num_batched_tokens": 256,
                "speedup_ratio": 0.001
            }
        }))
        .unwrap();
        let router_config = KvRouterConfig {
            // If the first pass were published at pass start, this deliberately
            // strong credit would route the matching mid-pass request back to
            // the busy worker that owns those still-incomplete blocks.
            overlap_score_credit: 100.0,
            overlap_score_credit_decay: 0.0,
            router_temperature: 0.0,
            ..KvRouterConfig::default()
        };
        let shared_prompt = vec![7; 128];
        let request = |uuid, arrival_timestamp_ms| DirectRequest {
            tokens: shared_prompt.clone(),
            max_output_tokens: 2,
            uuid: Some(uuid::Uuid::from_u128(uuid)),
            arrival_timestamp_ms: Some(arrival_timestamp_ms),
            ..DirectRequest::default()
        };
        let report = crate::replay::offline::entrypoints::simulate_trace_with_scaling_policy(
            args,
            Some(router_config),
            None,
            vec![request(1, 0.0), request(2, 1.0)],
            2,
            1.0,
            ReplayRouterMode::KvRouter,
            true,
            None,
            Default::default(),
            None,
            None,
        )
        .unwrap();

        let first = report
            .per_request
            .iter()
            .find(|record| record.uuid == uuid::Uuid::from_u128(1).to_string())
            .unwrap();
        let mid_pass = report
            .per_request
            .iter()
            .find(|record| record.uuid == uuid::Uuid::from_u128(2).to_string())
            .unwrap();
        let first_route = first.routing_history.first().unwrap();
        let mid_pass_route = mid_pass.routing_history.first().unwrap();
        assert_ne!(
            mid_pass_route.logical_worker_id, first_route.logical_worker_id,
            "a request arriving before the first pass completed consumed its KV events"
        );
        assert_eq!(mid_pass_route.reported_overlap_tokens, Some(0));
    }

    fn lag_scope(kv_event_lag_ms: f64) -> crate::replay::ReplayScope {
        crate::replay::ReplayScope {
            kv_event_lag_ms,
            ..Default::default()
        }
    }

    #[test]
    fn kv_event_lag_hides_a_finished_requests_blocks_until_due() {
        let args = MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 64,
                "num_gpu_blocks": 64,
                "max_num_seqs": 4,
                "max_num_batched_tokens": 256,
            },
        }))
        .unwrap();
        let router_config = KvRouterConfig {
            overlap_score_credit: 100.0,
            overlap_score_credit_decay: 0.0,
            router_temperature: 0.0,
            ..KvRouterConfig::default()
        };
        let shared_prompt = vec![7; 128];
        let request = |uuid, arrival_timestamp_ms| DirectRequest {
            tokens: shared_prompt.clone(),
            max_output_tokens: 2,
            uuid: Some(uuid::Uuid::from_u128(uuid)),
            arrival_timestamp_ms: Some(arrival_timestamp_ms),
            ..DirectRequest::default()
        };
        // Request 2 arrives 10 s after request 1, long after it finished. Request 1's cached
        // blocks attract it unless the KV event lag exceeds that gap.
        let routes = |lag_ms: f64| {
            let report = crate::replay::with_replay_scope(lag_scope(lag_ms), || {
                crate::replay::offline::entrypoints::simulate_trace_with_scaling_policy(
                    args.clone(),
                    Some(router_config.clone()),
                    None,
                    vec![request(1, 0.0), request(2, 10_000.0)],
                    2,
                    1.0,
                    ReplayRouterMode::KvRouter,
                    true,
                    None,
                    Default::default(),
                    None,
                    None,
                )
            })
            .unwrap()
            .unwrap();
            [1, 2].map(|uuid| {
                let record = report
                    .per_request
                    .iter()
                    .find(|record| record.uuid == uuid::Uuid::from_u128(uuid).to_string())
                    .unwrap();
                let route = record.routing_history.first().unwrap();
                (route.logical_worker_id, route.reported_overlap_tokens)
            })
        };

        for lag_ms in [0.0, 5_000.0] {
            let [first, second] = routes(lag_ms);
            assert_eq!(second.0, first.0, "lag {lag_ms} ms");
            assert!(second.1.is_some_and(|tokens| tokens > 0), "lag {lag_ms} ms");
        }

        let [_, stale_second] = routes(60_000.0);
        assert_eq!(stale_second.1, Some(0));
    }

    #[test]
    fn kv_event_lag_reaches_both_disaggregated_routers() {
        let topology = || {
            vec![WorkerTopology {
                worker_id: 0,
                scheduler_ids: vec![0],
                router_hint: false,
            }]
        };
        let mut composition = crate::replay::with_replay_scope(lag_scope(25.0), || {
            KvReplayComposition::disaggregated(
                MockerConfig::default(),
                MockerConfig::default(),
                1,
                1,
                None,
                None,
                None,
            )
        })
        .unwrap();
        let (prefill, decode) = composition
            .create_disaggregated_placements(1, topology(), 1, topology())
            .unwrap();
        assert_eq!(prefill.router.kv_event_lag_ms, 25.0);
        assert_eq!(decode.router.kv_event_lag_ms, 25.0);
    }

    #[test]
    fn only_prefill_placements_carry_kv_fetch_hints() {
        use super::super::tests::{
            fetch_hint, kv_fetch_target, occupy_worker_1, place_now, target_prefix_in_g2, topology,
            with_kv_fetch_hints,
        };
        let hinted = Some(with_kv_fetch_hints(KvRouterConfig::default()));

        let args =
            MockerConfig::from_value(serde_json::json!({"engine": {"block_size": 64}})).unwrap();
        let mut composition =
            KvReplayComposition::disaggregated(args.clone(), args, 2, 2, hinted, None, None);
        let (mut prefill, mut decode) = composition
            .create_disaggregated_placements(1, topology(2, 1, true), 1, topology(2, 1, true))
            .unwrap();

        occupy_worker_1(&mut prefill, 0);
        prefill
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        let placed = place_now(&mut prefill, &kv_fetch_target(1), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(1)));

        // Decode workers accept hints too, but replay feeds no decode-pool KV events to
        // the decode router, so it computes no copy sources. Decode balances the two
        // targets over both workers, so one lands away from worker 1's G2 prefix unhinted.
        assert!(!decode.router.indexer.retain_kv_transfer_chain);
        decode
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        let placed = [1, 2].map(|uuid| place_now(&mut decode, &kv_fetch_target(uuid), 0.0));
        assert!(placed.iter().any(|placement| placement.scheduler_id == 0));
        assert!(placed.iter().all(|placement| placement.kv_hints.is_none()));
    }

    #[test]
    fn aggregated_placements_carry_kv_fetch_hints() {
        use super::super::tests::{
            fetch_hint, kv_fetch_target, occupy_worker_1, place_now, target_prefix_in_g2, topology,
            with_kv_fetch_hints,
        };
        let hinted = Some(with_kv_fetch_hints(KvRouterConfig::default()));

        let args =
            MockerConfig::from_value(serde_json::json!({"engine": {"block_size": 64}})).unwrap();
        let mut composition = KvReplayComposition::aggregated(args, 2, hinted, None, None);
        let mut placement = composition
            .create_aggregated_placement(1, topology(2, 1, true))
            .unwrap();

        occupy_worker_1(&mut placement, 0);
        placement
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(1)));
    }

    fn retune_router_config() -> KvRouterConfig {
        KvRouterConfig {
            overlap_score_credit: 1.5,
            overlap_score_credit_decay: 0.3,
            prefill_load_scale: 2.0,
            decode_active_request_weight: 0.4,
            host_cache_hit_weight: 0.5,
            disk_cache_hit_weight: 0.2,
            shared_cache_multiplier: Some(0.3),
            router_temperature: 0.7,
            ..KvRouterConfig::default()
        }
    }

    fn single_worker_topology() -> Vec<WorkerTopology> {
        vec![WorkerTopology {
            worker_id: 0,
            scheduler_ids: vec![0],
            router_hint: false,
        }]
    }

    fn registry_scope(registry: &ReplayRouterControls) -> crate::replay::ReplayScope {
        crate::replay::ReplayScope {
            router_controls: Some(registry.clone()),
            ..Default::default()
        }
    }

    fn registered_parameters(
        registry: &ReplayRouterControls,
    ) -> Vec<(WorkerType, serde_json::Map<String, serde_json::Value>)> {
        registry
            .runtime_configs()
            .unwrap()
            .into_iter()
            .map(|(worker_type, config)| {
                assert_eq!(config.revision(), 0);
                (worker_type, config.parameters().clone())
            })
            .collect()
    }

    /// The registered replay selectors start from the same resolved parameters a live router
    /// reports for each role, so a desired map computed with `startup_policy_parameters` is a
    /// no-op at the first tick.
    #[test]
    fn registered_router_controls_match_startup_policy_parameters() {
        use dynamo_router_policies::startup_policy_parameters;

        let config = retune_router_config();
        let registry = ReplayRouterControls::new();
        let mut composition = crate::replay::with_replay_scope(registry_scope(&registry), || {
            KvReplayComposition::aggregated(
                MockerConfig::default(),
                1,
                Some(config.clone()),
                None,
                None,
            )
        })
        .unwrap();
        assert!(
            registry.runtime_configs().unwrap().is_empty(),
            "registration happens at placement"
        );
        composition
            .create_aggregated_placement(1, single_worker_topology())
            .unwrap();
        assert_eq!(
            registered_parameters(&registry),
            [(
                WorkerType::Aggregated,
                startup_policy_parameters(
                    &dynamo_worker_selection::host::SelectionConfig::from(&config),
                    WorkerType::Aggregated
                )
            )]
        );

        let registry = ReplayRouterControls::new();
        let mut composition = crate::replay::with_replay_scope(registry_scope(&registry), || {
            KvReplayComposition::disaggregated(
                MockerConfig::default(),
                MockerConfig::default(),
                1,
                1,
                Some(config.clone()),
                None,
                None,
            )
        })
        .unwrap();
        composition
            .create_disaggregated_placements(
                1,
                single_worker_topology(),
                1,
                single_worker_topology(),
            )
            .unwrap();
        // Decode registers as a plain decode router (zero cache credits), as live decode does.
        assert_eq!(
            registered_parameters(&registry),
            [
                (
                    WorkerType::Prefill,
                    startup_policy_parameters(
                        &dynamo_worker_selection::host::SelectionConfig::from(&config),
                        WorkerType::Prefill
                    )
                ),
                (
                    WorkerType::Decode,
                    startup_policy_parameters(
                        &dynamo_worker_selection::host::SelectionConfig::from(&config),
                        WorkerType::Decode
                    )
                ),
            ]
        );
    }

    #[test]
    fn kv_composition_uses_only_explicit_canonical_determinism() {
        let mut composition =
            KvReplayComposition::aggregated(MockerConfig::default(), 1, None, None, None);
        assert_eq!(composition.determinism.selector_seed(), None);

        composition
            .set_determinism(ReplayDeterminism::CanonicalV1)
            .unwrap();

        assert_eq!(
            composition.determinism.selector_seed(),
            Some(aisim_core::replay::CANONICAL_SELECTOR_SEED)
        );
    }
}
