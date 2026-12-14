// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive imbalance policy: rewrites the router weights from pool-level load imbalance.

mod controller;
mod math;
mod scorer;
mod state;
mod ticker;

use std::sync::Arc;
use std::time::Duration;

use dynamo_kv_router::plugins::worker_selection::*;

/// YAML `parameters:` for one policy instance. The cost reproduces the default policy's device-cache
/// and load terms; with these defaults the weights stay at baseline while the load is even and no
/// worker is full, so picks match the default policy's whenever the terms it omits (lower-tier and
/// shared cache hits, credit decay, per-request weight overrides) are inactive. Weights only move
/// once the smoothed imbalance passes `enter_threshold` or a worker is full, which is judged
/// against `slot_capacity` or, without it, the worker's advertised `max_num_seqs`.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Parameters {
    /// Control loop period in milliseconds; must be positive.
    #[serde(default = "default_interval_ms")]
    pub(crate) interval_ms: u64,
    /// Weight of the previous smoothed imbalance in the moving average, in `0..=1`.
    /// Higher values react more slowly to a change in load.
    #[serde(default = "default_smoothing")]
    pub(crate) smoothing: f64,
    /// Smoothed imbalance at which the split is 0.5, in `0..=1`.
    #[serde(default = "default_sigmoid_midpoint")]
    pub(crate) sigmoid_midpoint: f64,
    /// Steepness of the sigmoid that maps imbalance to split; must be positive.
    #[serde(default = "default_sigmoid_slope")]
    pub(crate) sigmoid_slope: f64,
    /// How far both load weights rise at full split (`1 + gain`); finite and non-negative.
    #[serde(default = "default_gain")]
    pub(crate) gain: f64,
    /// Active-request weight added at full split, in KV blocks per in-flight request; finite and
    /// non-negative. Scaling by `gain` keeps a baseline of 0 (the router default) at 0, and only this
    /// term counts in-flight requests (sequence slots) rather than KV blocks. 0 restores pure scaling.
    /// Among workers that advertise different `max_num_seqs` it counts a worker's requests relative
    /// to its slots.
    #[serde(default = "default_spread_active_request_weight")]
    pub(crate) spread_active_request_weight: f64,
    /// Minimum cycles in the current state before engaging or disengaging again; 0 disables the dwell.
    #[serde(default = "default_dwell_cycles")]
    pub(crate) dwell_cycles: u32,
    /// Age in milliseconds after which the loop stops reading the last load sample and holds its
    /// state until the scorer publishes a new one; must be at least `interval_ms`. A gap between
    /// requests does not drain the weights: the next request's sample does, if the pool is even.
    #[serde(default = "default_stale_after_ms")]
    pub(crate) stale_after_ms: u64,
    /// Smoothed imbalance above which the loop engages, in `0..=1`.
    #[serde(default = "default_enter_threshold")]
    pub(crate) enter_threshold: f64,
    /// Smoothed imbalance below which the loop disengages, in `0..=1` and below `enter_threshold`.
    #[serde(default = "default_exit_threshold")]
    pub(crate) exit_threshold: f64,
    /// Sequence slots per worker (the engine's `max_num_seqs`); when set, it overrides the
    /// advertised value for every worker. Absent uses each worker's advertised
    /// `WorkerInfo::max_num_seqs()`, disabling the saturation rule only for workers that do not
    /// report it. The standalone EPP registers workers without one, so it needs this set. The
    /// advertised value is an estimate: set this when a worker serves fewer requests at once.
    #[serde(default)]
    pub(crate) slot_capacity: Option<u32>,
    /// Fraction of a worker's sequence slots (`slot_capacity`, or its advertised `max_num_seqs`)
    /// at which that worker counts as full, in `0..=1` and above 0.
    /// A full worker engages the loop, and while a worker is full the loop does not disengage and
    /// keeps at least its engage-level split: a pool that is full but even has a low imbalance, and
    /// the affinity weights then send the next wave to a worker without a free slot.
    #[serde(default = "default_saturation_hold")]
    pub(crate) saturation_hold: f64,
    /// Baseline cache credit; absent falls back to the router configuration.
    #[serde(default)]
    pub(crate) overlap_score_credit: Option<f64>,
    /// Baseline prefill load scale; absent falls back to the router configuration.
    #[serde(default)]
    pub(crate) prefill_load_scale: Option<f64>,
    /// Baseline active-request weight; absent falls back to the router configuration.
    #[serde(default)]
    pub(crate) decode_active_request_weight: Option<f64>,
    /// Baseline picker temperature; absent falls back to the router configuration.
    #[serde(default)]
    pub(crate) router_temperature: Option<f64>,
}

fn default_interval_ms() -> u64 {
    250
}
fn default_smoothing() -> f64 {
    0.3
}
fn default_sigmoid_midpoint() -> f64 {
    0.5
}
fn default_sigmoid_slope() -> f64 {
    10.0
}
fn default_gain() -> f64 {
    4.0
}
fn default_spread_active_request_weight() -> f64 {
    4000.0
}
fn default_dwell_cycles() -> u32 {
    4
}
fn default_stale_after_ms() -> u64 {
    5_000
}
fn default_enter_threshold() -> f64 {
    0.6
}
fn default_exit_threshold() -> f64 {
    0.4
}
fn default_saturation_hold() -> f64 {
    0.85
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            interval_ms: default_interval_ms(),
            smoothing: default_smoothing(),
            sigmoid_midpoint: default_sigmoid_midpoint(),
            sigmoid_slope: default_sigmoid_slope(),
            gain: default_gain(),
            spread_active_request_weight: default_spread_active_request_weight(),
            dwell_cycles: default_dwell_cycles(),
            stale_after_ms: default_stale_after_ms(),
            enter_threshold: default_enter_threshold(),
            exit_threshold: default_exit_threshold(),
            slot_capacity: None,
            saturation_hold: default_saturation_hold(),
            overlap_score_credit: None,
            prefill_load_scale: None,
            decode_active_request_weight: None,
            router_temperature: None,
        }
    }
}

impl Parameters {
    pub(crate) fn validate(&self) -> Result<(), String> {
        fn unit(name: &str, v: f64) -> Result<(), String> {
            if v.is_finite() && (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} must be within 0..=1, got {v}"))
            }
        }
        if self.interval_ms == 0 {
            return Err("interval_ms must be positive".into());
        }
        if self.stale_after_ms < self.interval_ms {
            return Err(format!(
                "stale_after_ms must be at least interval_ms ({}), got {}",
                self.interval_ms, self.stale_after_ms
            ));
        }
        unit("smoothing", self.smoothing)?;
        unit("sigmoid_midpoint", self.sigmoid_midpoint)?;
        if !(self.sigmoid_slope.is_finite() && self.sigmoid_slope > 0.0) {
            return Err("sigmoid_slope must be positive".into());
        }
        if !(self.gain.is_finite() && self.gain >= 0.0) {
            return Err("gain must be a finite non-negative number".into());
        }
        if !(self.spread_active_request_weight.is_finite()
            && self.spread_active_request_weight >= 0.0)
        {
            return Err(format!(
                "spread_active_request_weight must be a finite non-negative number, got {}",
                self.spread_active_request_weight
            ));
        }
        unit("enter_threshold", self.enter_threshold)?;
        unit("exit_threshold", self.exit_threshold)?;
        if self.exit_threshold >= self.enter_threshold {
            return Err("exit_threshold must be lower than enter_threshold".into());
        }
        if self.slot_capacity == Some(0) {
            return Err("slot_capacity must be positive".into());
        }
        unit("saturation_hold", self.saturation_hold)?;
        if self.saturation_hold == 0.0 {
            return Err("saturation_hold must be above 0".into());
        }
        for (name, v) in [
            ("overlap_score_credit", self.overlap_score_credit),
            ("prefill_load_scale", self.prefill_load_scale),
            (
                "decode_active_request_weight",
                self.decode_active_request_weight,
            ),
            ("router_temperature", self.router_temperature),
        ] {
            if let Some(v) = v
                && !(v.is_finite() && v >= 0.0)
            {
                return Err(format!(
                    "{name} must be a finite non-negative number, got {v}"
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn interval(&self) -> Duration {
        Duration::from_millis(self.interval_ms)
    }

    pub(crate) fn stale_after(&self) -> Duration {
        Duration::from_millis(self.stale_after_ms)
    }

    /// In-flight requests at which a worker counts as full: `saturation_hold` of its sequence
    /// slots, which are `slot_capacity` when the YAML sets it and the worker's `advertised`
    /// `max_num_seqs` otherwise. `None` when neither is known, so that worker is never full.
    pub(crate) fn saturation_requests(&self, advertised: Option<u64>) -> Option<f64> {
        self.slot_capacity
            .map(u64::from)
            .or(advertised)
            .map(|slots| slots as f64 * self.saturation_hold)
    }

    /// The baseline cost weights and temperature: the router configuration with any overrides
    /// from the YAML applied.
    pub(crate) fn baseline(&self, config: &SelectionConfig) -> (math::WeightSet, f64) {
        (
            math::WeightSet {
                overlap_score_credit: self
                    .overlap_score_credit
                    .unwrap_or(config.overlap_score_credit()),
                prefill_load_scale: self
                    .prefill_load_scale
                    .unwrap_or(config.prefill_load_scale()),
                decode_active_request_weight: self
                    .decode_active_request_weight
                    .unwrap_or(config.decode_active_request_weight()),
            },
            self.router_temperature
                .unwrap_or(config.router_temperature()),
        )
    }
}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let params: Parameters = parameters.deserialize()?;
    params
        .validate()
        .map_err(WorkerSelectionPolicyProviderError::new)?;

    Ok(Arc::new(move |context| {
        let (set, temperature) = params.baseline(context.selection_config());
        let baseline = state::Weights::baseline(set);
        let shared = Arc::new(state::SharedState::new(baseline));
        let controller = controller::Controller::new(&params, baseline);
        // No need to keep the handle: the task stops on its own once this policy is dropped.
        let _ = ticker::start(Arc::clone(&shared), controller, params.interval());
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            vec![Box::new(scorer::AdaptiveScorer::new(
                Arc::clone(&shared),
                &params,
            ))],
            picker(SoftmaxPicker::new(temperature)),
        )
    }))
}

/// The picker of every adaptive-imbalance policy: `softmax`, set to honor a request's temperature
/// override. The tests build their seeded picker here too, so they cover this setting.
fn picker(softmax: SoftmaxPicker) -> Box<dyn WorkerPicker> {
    Box::new(softmax.with_request_temperature_override(true))
}

/// Register the `adaptive-imbalance` policy type.
pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection("adaptive-imbalance", Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{
        CaseWorker, SelectionCase, SelectionCaseError, registered_policy,
    };
    use dynamo_kv_router::plugins::worker_selection::*;

    use super::*;

    #[test]
    fn defaults_are_valid() {
        assert!(Parameters::default().validate().is_ok());
    }

    #[test]
    fn rejects_bad_parameters() {
        let d = Parameters::default;
        let cases = [
            (
                "zero sigmoid_slope",
                Parameters {
                    sigmoid_slope: 0.0,
                    ..d()
                },
            ),
            (
                "exit_threshold above enter_threshold",
                Parameters {
                    exit_threshold: 0.7,
                    ..d()
                },
            ),
            ("negative gain", Parameters { gain: -1.0, ..d() }),
            (
                "negative spread_active_request_weight",
                Parameters {
                    spread_active_request_weight: -1.0,
                    ..d()
                },
            ),
            (
                "stale_after_ms below interval_ms",
                Parameters {
                    interval_ms: 250,
                    stale_after_ms: 100,
                    ..Parameters::default()
                },
            ),
            (
                "zero interval_ms",
                Parameters {
                    interval_ms: 0,
                    ..d()
                },
            ),
            (
                "NaN smoothing",
                Parameters {
                    smoothing: f64::NAN,
                    ..d()
                },
            ),
            (
                "smoothing above 1",
                Parameters {
                    smoothing: 1.5,
                    ..d()
                },
            ),
            (
                "negative smoothing",
                Parameters {
                    smoothing: -0.1,
                    ..d()
                },
            ),
            (
                "zero slot_capacity",
                Parameters {
                    slot_capacity: Some(0),
                    ..d()
                },
            ),
            (
                "zero saturation_hold",
                Parameters {
                    saturation_hold: 0.0,
                    ..d()
                },
            ),
            (
                "saturation_hold above 1",
                Parameters {
                    saturation_hold: 1.5,
                    ..d()
                },
            ),
        ];
        for (name, params) in cases {
            assert!(params.validate().is_err(), "{name} must be rejected");
        }
    }

    fn parse(yaml: &str) -> Result<Parameters, String> {
        let params: Parameters = serde_yaml::from_str(yaml).map_err(|e| e.to_string())?;
        params.validate()?;
        Ok(params)
    }

    #[test]
    fn yaml_parameters_accept_defaults_and_reject_bad_values() {
        assert!(parse("{}").is_ok(), "empty mapping uses defaults");
        assert!(parse("sigmoid_slope: -1").is_err());
        assert!(
            parse("gane: 3").is_err(),
            "deny_unknown_fields must reject typos"
        );

        let with_baseline = parse("overlap_score_credit: 0.5\nrouter_temperature: 0.2")
            .expect("baseline overrides are optional parameters");
        let (set, temperature) = with_baseline.baseline(&SelectionConfig::default());
        assert_eq!(set.overlap_score_credit, 0.5);
        assert_eq!(temperature, 0.2);
        assert_eq!(
            set.prefill_load_scale,
            SelectionConfig::default().prefill_load_scale(),
            "absent overrides inherit the router configuration"
        );

        assert!(
            parse("prefill_load_scale: -1").is_err(),
            "baseline overrides must be finite and non-negative"
        );
    }

    #[test]
    fn yaml_spread_active_request_weight_has_a_default_and_an_override() {
        assert_eq!(parse("{}").unwrap().spread_active_request_weight, 4000.0);
        assert_eq!(
            parse("spread_active_request_weight: 128")
                .unwrap()
                .spread_active_request_weight,
            128.0
        );
        assert!(parse("spread_active_request_weight: .nan").is_err());
    }

    #[test]
    fn yaml_slot_capacity_overrides_the_advertised_slots_in_the_full_threshold() {
        let defaults = parse("{}").unwrap();
        assert_eq!(defaults.slot_capacity, None);
        assert_eq!(defaults.saturation_requests(None), None);
        assert_eq!(defaults.saturation_requests(Some(64)), Some(64.0 * 0.85));

        let held = parse("slot_capacity: 32").unwrap();
        assert_eq!(held.saturation_requests(None), Some(32.0 * 0.85));
        assert_eq!(
            held.saturation_requests(Some(64)),
            Some(32.0 * 0.85),
            "the YAML value wins over the advertised one"
        );
        let custom = parse("slot_capacity: 32\nsaturation_hold: 0.5").unwrap();
        assert_eq!(custom.saturation_requests(None), Some(16.0));
        assert!(parse("slot_capacity: -1").is_err());
    }

    /// Fixed picker seed, so sampled picks are the same on every run.
    const PICKER_SEED: u64 = 42;

    /// The router's default baseline with `decode_active_request_weight` 1.0, so that a
    /// worker's in-flight requests count in its cost, and the given temperature.
    fn load_aware_baseline(temperature: f64) -> (math::WeightSet, f64) {
        let (set, _) = Parameters {
            decode_active_request_weight: Some(1.0),
            ..Parameters::default()
        }
        .baseline(&SelectionConfig::default());
        (set, temperature)
    }

    /// The adaptive scorer and picker wired into a policy, plus the state they share, with the
    /// default parameters apart from the publish interval.
    fn adaptive_policy(
        baseline: (math::WeightSet, f64),
        interval: Duration,
    ) -> (Arc<state::SharedState>, WorkerSelectionPolicy) {
        adaptive_policy_with_view_ttl(baseline, interval, Parameters::default().stale_after())
    }

    fn adaptive_policy_with_view_ttl(
        baseline: (math::WeightSet, f64),
        interval: Duration,
        view_ttl: Duration,
    ) -> (Arc<state::SharedState>, WorkerSelectionPolicy) {
        adaptive_policy_for(
            baseline,
            &Parameters {
                interval_ms: interval.as_millis() as u64,
                stale_after_ms: view_ttl.as_millis() as u64,
                ..Parameters::default()
            },
        )
    }

    fn adaptive_policy_for(
        (set, temperature): (math::WeightSet, f64),
        params: &Parameters,
    ) -> (Arc<state::SharedState>, WorkerSelectionPolicy) {
        let shared = Arc::new(state::SharedState::new(state::Weights::baseline(set)));
        let policy = WorkerSelectionPolicy::new(
            "test",
            vec![Box::new(scorer::AdaptiveScorer::new(
                Arc::clone(&shared),
                params,
            ))],
            picker(SoftmaxPicker::with_seed(temperature, PICKER_SEED)),
        );
        (shared, policy)
    }

    fn case_with_loads(loads: &[(WorkerId, usize)]) -> SelectionCase {
        loads
            .iter()
            .fold(SelectionCase::new(16, 16), |case, &(id, active)| {
                case.worker(
                    id,
                    CaseWorker::new()
                        .total_kv_blocks(1024)
                        .active_requests(active),
                )
            })
    }

    fn sorted_sample(shared: &state::SharedState) -> Vec<f64> {
        let mut observed = shared.load_snapshot().active_requests.clone();
        observed.sort_by(f64::total_cmp);
        observed
    }

    #[test]
    fn registers_policy_and_validates_parameters() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();

        let policy = registered_policy(
            &registry,
            "adaptive-imbalance",
            "decode_active_request_weight: 1.0\nrouter_temperature: 0.0",
            WorkerType::Aggregated,
        )
        .unwrap();
        let selected = case_with_loads(&[(29, 0), (41, 2)])
            .select(&policy)
            .unwrap();
        assert_eq!(selected, WorkerWithDpRank::from_worker_id(29));

        assert!(matches!(
            registered_policy(
                &registry,
                "adaptive-imbalance",
                "slot_capacity: 0",
                WorkerType::Aggregated,
            ),
            Err(WorkerSelectionPolicyRegistryError::Provider { .. })
        ));
    }

    #[test]
    fn selects_the_less_loaded_worker_and_publishes_load() {
        let (shared, policy) =
            adaptive_policy(load_aware_baseline(0.0), Parameters::default().interval());

        let selected = case_with_loads(&[(29, 0), (41, 2)])
            .select(&policy)
            .unwrap();
        assert_eq!(selected, WorkerWithDpRank::from_worker_id(29));
        assert_eq!(
            sorted_sample(&shared),
            vec![0.0, 2.0],
            "the scorer feeds the loop's load sample"
        );
    }

    #[test]
    fn scorer_publishes_each_observed_worker_with_its_advertised_max_num_seqs() {
        // No `slot_capacity` in the YAML: the loop needs each worker's advertised value.
        let (shared, policy) = adaptive_policy_for(load_aware_baseline(0.0), &parse("{}").unwrap());

        let worker = || CaseWorker::new().total_kv_blocks(1024);
        SelectionCase::new(16, 16)
            .worker(1, worker().max_num_seqs(32).active_requests(30))
            .worker(2, worker().max_num_seqs(64).active_requests(5))
            .worker(3, worker().active_requests(7))
            .worker(4, worker().max_num_seqs(128).without_load_observation())
            .select(&policy)
            .unwrap();

        let snapshot = shared.load_snapshot();
        assert_eq!(
            snapshot.active_requests.len(),
            snapshot.slot_capacities.len()
        );
        let mut published: Vec<_> = snapshot
            .active_requests
            .iter()
            .copied()
            .zip(snapshot.slot_capacities.iter().copied())
            .collect();
        published.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(
            published,
            vec![(5.0, Some(64)), (7.0, None), (30.0, Some(32))],
            "each observed worker's load is paired with its own capacity; worker 4 has no load \
             observation, so it must not count as an idle worker"
        );
    }

    #[test]
    fn scorer_publishes_no_capacities_when_the_yaml_sets_slot_capacity() {
        let (shared, policy) = adaptive_policy_for(
            load_aware_baseline(0.0),
            &parse("slot_capacity: 32").unwrap(),
        );

        let worker = || CaseWorker::new().total_kv_blocks(1024).max_num_seqs(32);
        SelectionCase::new(16, 16)
            .worker(1, worker().active_requests(30))
            .worker(2, worker().active_requests(5))
            .select(&policy)
            .unwrap();

        let snapshot = shared.load_snapshot();
        assert_eq!(sorted_sample(&shared), vec![5.0, 30.0]);
        assert!(
            snapshot.slot_capacities.is_empty(),
            "the YAML value overrides the advertised ones, so the scorer publishes none: {:?}",
            snapshot.slot_capacities
        );
    }

    #[test]
    fn engaged_spread_picks_the_emptier_worker_when_capacities_differ() {
        // 32 of 32 slots against 40 of 64: by request count alone the full worker looks emptier.
        let full = WorkerWithDpRank::from_worker_id(1);
        let roomy = WorkerWithDpRank::from_worker_id(2);
        let worker = || CaseWorker::new().total_kv_blocks(1024);
        let case = SelectionCase::new(16, 16)
            .worker(1, worker().max_num_seqs(32).active_requests(32))
            .worker(2, worker().max_num_seqs(64).active_requests(40));

        // A YAML `slot_capacity` counts every worker as that size, so it spreads by request count.
        for (yaml, expected) in [("{}", roomy), ("slot_capacity: 32", full)] {
            let params = parse(yaml).unwrap();
            let (set, _) = load_aware_baseline(0.0);
            let (shared, policy) = adaptive_policy_for((set, 0.0), &params);
            // The first request publishes the sample. One tick then engages on the full worker and
            // publishes the weights, as the ticker does.
            case.select(&policy).unwrap();
            let mut controller =
                controller::Controller::new(&params, state::Weights::baseline(set));
            let update = controller
                .tick(&shared.load_snapshot(), std::time::Instant::now())
                .expect("a full worker engages the loop");
            assert!(update.saturated, "{yaml}");
            shared.publish_weights(update.weights);

            assert_eq!(case.select(&policy).unwrap(), expected, "{yaml}");
        }
    }

    #[test]
    fn preferred_taint_scales_the_cost_as_in_the_default_policy() {
        let (_, policy) =
            adaptive_policy(load_aware_baseline(0.0), Parameters::default().interval());

        // Costs 1 (prefill) for the idle worker and 1 + 1 (prefill + one active request) for the
        // preferred one; the preference multiplies the latter by exp(-tanh(1)) ≈ 0.47, so it wins.
        let selected = SelectionCase::new(16, 16)
            .preferred_taint("fast", 1.0)
            .worker(
                41,
                CaseWorker::new().total_kv_blocks(1024).active_requests(0),
            )
            .worker(
                29,
                CaseWorker::new()
                    .total_kv_blocks(1024)
                    .taint("fast")
                    .active_requests(1),
            )
            .select(&policy)
            .unwrap();
        assert_eq!(selected, WorkerWithDpRank::from_worker_id(29));
    }

    #[test]
    fn load_sample_is_published_at_most_once_per_interval() {
        let (shared, policy) = adaptive_policy(load_aware_baseline(0.0), Duration::from_secs(3600));

        case_with_loads(&[(1, 1), (2, 2)]).select(&policy).unwrap();
        let first = shared.load_snapshot();
        case_with_loads(&[(1, 7), (2, 9)]).select(&policy).unwrap();
        let second = shared.load_snapshot();

        assert!(
            Arc::ptr_eq(&first, &second),
            "the second request lands inside the interval and must not publish"
        );
        assert_eq!(
            sorted_sample(&shared),
            vec![1.0, 2.0],
            "the first request publishes immediately"
        );
    }

    #[test]
    fn single_worker_request_does_not_replace_a_pool_sample() {
        let (shared, policy) = adaptive_policy(
            load_aware_baseline(0.0),
            // Zero interval: any request with a valid sample would publish.
            Duration::ZERO,
        );
        case_with_loads(&[(1, 1), (2, 9)]).select(&policy).unwrap();
        let pool_sample = shared.load_snapshot();

        assert_eq!(
            case_with_loads(&[(1, 4)]).select(&policy).unwrap(),
            WorkerWithDpRank::from_worker_id(1)
        );
        assert!(
            Arc::ptr_eq(&pool_sample, &shared.load_snapshot()),
            "a one-worker candidate set must not overwrite the two-worker sample"
        );

        case_with_loads(&[(1, 3), (2, 5)]).select(&policy).unwrap();
        assert_eq!(
            sorted_sample(&shared),
            vec![3.0, 5.0],
            "the next two-worker request still publishes"
        );
    }

    #[test]
    fn restricted_requests_do_not_replace_the_pool_sample() {
        let (shared, policy) = adaptive_policy(
            load_aware_baseline(0.0),
            // Zero interval: any request with a valid sample would publish.
            Duration::ZERO,
        );
        // The hotspot: two workers carry all the load.
        let hot = [(1, 20), (2, 20), (3, 0), (4, 0)];

        for round in 0..3 {
            case_with_loads(&hot).select(&policy).unwrap();
            assert_eq!(sorted_sample(&shared), vec![0.0, 0.0, 20.0, 20.0]);
            let pool_sample = shared.load_snapshot();

            // A request allowed only on the two hot workers sees [20, 20], which reads as balanced.
            case_with_loads(&hot)
                .allowed_worker_ids([1, 2])
                .select(&policy)
                .unwrap();
            assert!(
                Arc::ptr_eq(&pool_sample, &shared.load_snapshot()),
                "round {round}: a restricted request must not replace the pool sample"
            );
        }

        // An unrestricted request after the restricted ones still publishes.
        case_with_loads(&[(1, 5), (2, 6), (3, 7), (4, 8)])
            .select(&policy)
            .unwrap();
        assert_eq!(sorted_sample(&shared), vec![5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn a_smaller_pool_publishes_again_once_the_larger_view_expires() {
        let (shared, policy) = adaptive_policy_with_view_ttl(
            load_aware_baseline(0.0),
            Duration::ZERO,
            Duration::from_millis(20),
        );
        case_with_loads(&[(1, 1), (2, 2), (3, 3)])
            .select(&policy)
            .unwrap();

        // Worker 3 leaves the pool. Only the expiry is checked here: a slow runner can only overshoot
        // the sleep. restricted_requests_do_not_replace_the_pool_sample covers the time before it.
        std::thread::sleep(Duration::from_millis(40));
        case_with_loads(&[(1, 4), (2, 5)]).select(&policy).unwrap();
        assert_eq!(
            sorted_sample(&shared),
            vec![4.0, 5.0],
            "after the view TTL the smaller pool is the new reference"
        );
    }

    #[test]
    fn per_request_temperature_override_wins_over_the_baseline_temperature() {
        // Baseline temperature 5 on normalized gaps 0, 0.5, 1 gives pick odds of roughly 37/33/30 %.
        // With PICKER_SEED the 20 sampled picks are fixed and include busier workers.
        let (_shared, policy) =
            adaptive_policy(load_aware_baseline(5.0), Parameters::default().interval());
        let idle = WorkerWithDpRank::from_worker_id(1);
        let loads = [(1, 0), (2, 1), (3, 2)];

        // One case for every draw: each case holds its workers in a freshly seeded map, so a new
        // case per draw would reorder the rows and a picker stuck on one row would look like sampling.
        let case = case_with_loads(&loads);
        let sampled: Vec<_> = (0..20).map(|_| case.select(&policy).unwrap()).collect();
        assert!(
            sampled.iter().any(|w| *w != sampled[0]),
            "without an override the baseline temperature samples: {sampled:?}"
        );

        let override_case = case.router_temperature_override(0.0);
        for _ in 0..20 {
            assert_eq!(
                override_case.select(&policy).unwrap(),
                idle,
                "override 0 must be a deterministic argmin"
            );
        }
    }

    /// The host rejects an empty candidate set before calling the picker, so the picker's own
    /// empty check is a fallback that this harness cannot reach.
    #[test]
    fn no_eligible_worker_is_an_error() {
        let (_shared, policy) = adaptive_policy(
            Parameters::default().baseline(&SelectionConfig::default()),
            Parameters::default().interval(),
        );
        let result = SelectionCase::new(16, 16).select(&policy);
        assert!(
            matches!(result, Err(SelectionCaseError::NoWorker(_))),
            "{:?}",
            result.err()
        );
    }
}
