// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Demand-input simulations, not event transport or delivery guarantees.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DemandMode {
    Global,
    LocalOnly,
    Zero,
}

fn demand_config() -> SimConfig {
    SimConfig {
        num_backends: 4,
        slots_per_backend: 2,
        total_loras: 6,
        total_ticks: 12,
        ..Default::default()
    }
}

fn skewed_ingress(config: &SimConfig) -> Vec<Vec<LoraLoadSchedule>> {
    let loads = [
        [70, 2, 2, 30, 1, 1],
        [1, 20, 1, 1, 10, 1],
        [1, 1, 10, 1, 1, 5],
    ];
    loads
        .into_iter()
        .map(|frontend_loads| {
            (0..config.total_loras)
                .map(|adapter| LoraLoadSchedule {
                    lora_name: format!("demand-{adapter}"),
                    active_window: (0, config.total_ticks),
                    peak_load: 0,
                    ramp_up: 0,
                    steady: 0,
                    ramp_down: 0,
                    per_tick_loads: Some(
                        (0..config.total_ticks)
                            .map(|tick| {
                                frontend_loads[(adapter + tick / 4) % config.total_loras] + tick % 2
                            })
                            .collect(),
                    ),
                })
                .collect()
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
struct DemandView {
    placements: Vec<PlacementSnapshot>,
    arrivals: HashMap<String, u64>,
    inflight: HashMap<String, usize>,
    candidates: Vec<Vec<u64>>,
}

struct SimFrontend {
    estimator: Arc<LoadEstimator>,
    routing: LoraRoutingTable,
    controller: LoraController,
    filter: LoraFilter,
}

impl SimFrontend {
    fn new(
        algorithm: AllocationAlgorithmType,
        state: &LoraStateTracker,
        config: &SimConfig,
    ) -> Self {
        let routing = LoraRoutingTable::new();
        let estimator = Arc::new(LoadEstimator::with_config(
            LoadEstimatorConfig::from_controller_timestep(
                config.timestep_secs,
                config.rate_window_multiplier,
            ),
        ));
        let controller = LoraController::new(
            LoraAllocationConfig {
                enabled: true,
                algorithm,
                timestep_secs: config.timestep_secs,
                rate_window_multiplier: config.rate_window_multiplier,
                scale_down_cooldown_ticks: config.scale_down_cooldown_ticks,
                ..Default::default()
            },
            routing.clone(),
            state.clone(),
            estimator.clone(),
        );
        let filter = LoraFilter::new(routing.clone(), state.clone());
        Self {
            estimator,
            routing,
            controller,
            filter,
        }
    }

    fn view(&self, adapters: &[LoraLoadSchedule], available: &[u64], now: Instant) -> DemandView {
        let mut placements: Vec<_> = self
            .routing
            .snapshot_configs()
            .into_iter()
            .map(|(lora_name, config)| {
                let mut workers = config.replica_set;
                workers.sort_unstable_by_key(|worker| (worker.worker_id, worker.dp_rank));
                PlacementSnapshot {
                    lora_name,
                    replica_factor: config.replica_factor,
                    is_active: config.is_active,
                    workers,
                }
            })
            .collect();
        placements.sort_unstable_by(|left, right| left.lora_name.cmp(&right.lora_name));
        DemandView {
            placements,
            arrivals: self.estimator.get_raw_arrival_counts_at(now),
            inflight: self.estimator.get_inflight_counts(),
            candidates: adapters
                .iter()
                .map(|adapter| {
                    self.filter
                        .filter_worker_ids_for_lora(Some(&adapter.lora_name), available)
                })
                .collect(),
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct PhysicalTotals {
    loads: usize,
    unloads: usize,
    requests: usize,
    hits: usize,
}

struct DemandTick {
    views: Vec<DemandView>,
    physical: PhysicalTotals,
}

fn apply_ingress(
    frontends: &[SimFrontend],
    mode: DemandMode,
    ingress: &[Vec<LoraLoadSchedule>],
    tick: usize,
    now: Instant,
    is_arrival: bool,
) {
    let update: fn(&LoadEstimator, &str, Instant) = if is_arrival {
        LoadEstimator::increment_load_at
    } else {
        LoadEstimator::decrement_load_at
    };
    for (source, schedules) in ingress.iter().enumerate() {
        for (target, frontend) in frontends.iter().enumerate() {
            if mode == DemandMode::Zero || (mode == DemandMode::LocalOnly && target != source) {
                continue;
            }
            for schedule in schedules {
                for _ in 0..schedule.load_at_tick(tick) {
                    update(&frontend.estimator, &schedule.lora_name, now);
                }
            }
        }
    }
}

fn simulate_demand(
    algorithm: AllocationAlgorithmType,
    mode: DemandMode,
    frontend_count: usize,
    config: &SimConfig,
    ingress: &[Vec<LoraLoadSchedule>],
    base: Instant,
) -> Vec<DemandTick> {
    let workers: Vec<_> = (0..config.num_backends)
        .map(|worker| WorkerWithDpRank::new(worker as u64, 0))
        .collect();
    let available: Vec<_> = workers.iter().map(|worker| worker.worker_id).collect();
    let state = LoraStateTracker::new();
    for worker in &workers {
        state.set_worker_capacity(*worker, config.slots_per_backend as u32);
    }
    let mut residency = ResidencyModel::new(&workers);
    let mut frontends: Vec<_> = (0..frontend_count)
        .map(|_| SimFrontend::new(algorithm, &state, config))
        .collect();
    (0..config.total_ticks)
        .map(|tick| {
            let now = base + Duration::from_secs(tick as u64 * config.timestep_secs);
            apply_ingress(&frontends, mode, ingress, tick, now, true);
            for frontend in &mut frontends {
                frontend.controller.recompute_now_at(now);
            }
            let views = frontends
                .iter()
                .map(|frontend| frontend.view(&ingress[0], &available, now))
                .collect();
            let physical = ingress.iter().enumerate().fold(
                PhysicalTotals::default(),
                |total, (source, schedules)| {
                    let frontend = &frontends[if frontend_count == 1 { 0 } else { source }];
                    let served = residency.serve_tick(
                        schedules,
                        tick,
                        &frontend.filter,
                        &workers,
                        &state,
                        config.slots_per_backend,
                    );
                    PhysicalTotals {
                        loads: total.loads + served.adapter_loads,
                        unloads: total.unloads + served.adapter_unloads,
                        requests: total.requests + served.requests,
                        hits: total.hits + served.hits,
                    }
                },
            );
            apply_ingress(&frontends, mode, ingress, tick, now, false);
            assert!(
                frontends
                    .iter()
                    .all(|frontend| frontend.estimator.get_inflight_counts().is_empty())
            );
            DemandTick { views, physical }
        })
        .collect()
}

#[derive(Debug, Default)]
struct DemandReport {
    disagreeing_ticks: usize,
    frontend_placement_differences: usize,
    replica_budget_differences: usize,
    peak_union_assignments: usize,
    peak_union_overcommit: usize,
    non_nested_global_placements: usize,
}

fn union_usage(tick: &DemandTick, slots_per_backend: usize) -> (usize, usize) {
    let assignments: HashSet<_> = tick
        .views
        .iter()
        .flat_map(|view| &view.placements)
        .flat_map(|placement| {
            placement
                .workers
                .iter()
                .map(move |worker| (placement.lora_name.as_str(), *worker))
        })
        .collect();
    let mut per_worker = HashMap::<WorkerWithDpRank, usize>::new();
    for (_, worker) in &assignments {
        *per_worker.entry(*worker).or_default() += 1;
    }
    let overcommit = per_worker
        .values()
        .map(|used| used.saturating_sub(slots_per_backend))
        .sum();
    (assignments.len(), overcommit)
}

fn non_nested_placements(view: &DemandView, reference: &DemandView) -> usize {
    view.placements
        .iter()
        .filter(|placement| {
            reference
                .placements
                .iter()
                .find(|other| other.lora_name == placement.lora_name)
                .is_some_and(|other| {
                    !placement
                        .workers
                        .iter()
                        .all(|worker| other.workers.contains(worker))
                        && !other
                            .workers
                            .iter()
                            .all(|worker| placement.workers.contains(worker))
                })
        })
        .count()
}

fn physical_totals(trace: &[DemandTick]) -> PhysicalTotals {
    trace
        .iter()
        .fold(PhysicalTotals::default(), |total, tick| PhysicalTotals {
            loads: total.loads + tick.physical.loads,
            unloads: total.unloads + tick.physical.unloads,
            requests: total.requests + tick.physical.requests,
            hits: total.hits + tick.physical.hits,
        })
}

fn report_demand(
    algorithm: AllocationAlgorithmType,
    mode: DemandMode,
    trace: &[DemandTick],
    shared: &[DemandTick],
    config: &SimConfig,
) -> DemandReport {
    let mut report = DemandReport::default();
    for (tick, reference) in trace.iter().zip(shared) {
        report.disagreeing_ticks += usize::from(
            !tick
                .views
                .windows(2)
                .all(|pair| pair[0].placements == pair[1].placements),
        );
        for (view, expected) in tick.views.iter().zip(&reference.views) {
            report.frontend_placement_differences +=
                usize::from(view.placements != expected.placements);
            report.replica_budget_differences += usize::from(
                !view
                    .placements
                    .iter()
                    .map(|placement| (&placement.lora_name, placement.replica_factor))
                    .eq(expected
                        .placements
                        .iter()
                        .map(|placement| (&placement.lora_name, placement.replica_factor))),
            );
            report.non_nested_global_placements += non_nested_placements(view, expected);
        }
        let (union, overcommit) = union_usage(tick, config.slots_per_backend);
        report.peak_union_assignments = report.peak_union_assignments.max(union);
        report.peak_union_overcommit = report.peak_union_overcommit.max(overcommit);
    }
    let physical = physical_totals(trace);
    let baseline = physical_totals(shared);
    let churn_delta =
        (physical.loads + physical.unloads) as i64 - (baseline.loads + baseline.unloads) as i64;
    let hit_rate = physical.hits as f64 / physical.requests.max(1) as f64;
    let hit_rate_gap = hit_rate - baseline.hits as f64 / baseline.requests.max(1) as f64;
    println!(
        "demand_simulation algorithm={algorithm:?} mode={mode:?} {report:?} physical={physical:?} churn_delta={churn_delta} hit_rate={hit_rate:.6} hit_rate_gap={hit_rate_gap:.6}"
    );
    report
}

#[test]
fn test_shared_multifrontend_demand_matches_single_controller() {
    let config = demand_config();
    let ingress = skewed_ingress(&config);
    let base = Instant::now();
    for algorithm in [
        AllocationAlgorithmType::Hrw,
        AllocationAlgorithmType::MinCostFlow,
    ] {
        let reference = simulate_demand(algorithm, DemandMode::Global, 1, &config, &ingress, base);
        let shared = simulate_demand(algorithm, DemandMode::Global, 3, &config, &ingress, base);
        for (tick, (actual, expected)) in shared.iter().zip(&reference).enumerate() {
            for (frontend, view) in actual.views.iter().enumerate() {
                assert_eq!(
                    view, &expected.views[0],
                    "{algorithm:?} tick={tick} frontend={frontend}"
                );
            }
            assert_eq!(
                actual.physical, expected.physical,
                "{algorithm:?} tick={tick}"
            );
        }
        assert!(shared.iter().any(|tick| tick.physical.loads > 0));
    }
}

#[test]
fn test_skewed_local_and_zero_demand_differ_from_shared_demand() {
    let config = demand_config();
    let ingress = skewed_ingress(&config);
    let base = Instant::now();
    for algorithm in [
        AllocationAlgorithmType::Hrw,
        AllocationAlgorithmType::MinCostFlow,
    ] {
        let shared = simulate_demand(algorithm, DemandMode::Global, 3, &config, &ingress, base);
        let local = simulate_demand(algorithm, DemandMode::LocalOnly, 3, &config, &ingress, base);
        let zero = simulate_demand(algorithm, DemandMode::Zero, 3, &config, &ingress, base);
        let local_report =
            report_demand(algorithm, DemandMode::LocalOnly, &local, &shared, &config);
        report_demand(algorithm, DemandMode::Global, &shared, &shared, &config);
        report_demand(algorithm, DemandMode::Zero, &zero, &shared, &config);

        assert!(local_report.disagreeing_ticks > 0, "{algorithm:?}");
        assert!(local_report.replica_budget_differences > 0, "{algorithm:?}");
        assert!(zero.iter().any(|tick| tick.physical.requests > 0));
        assert!(
            zero.iter()
                .any(|tick| tick.views.iter().any(|view| !view.placements.is_empty()))
        );
        for tick in zero {
            for view in tick.views {
                assert!(view.arrivals.is_empty());
                assert!(view.inflight.is_empty());
                assert!(view.placements.iter().all(|placement| !placement.is_active));
            }
        }
    }
}
