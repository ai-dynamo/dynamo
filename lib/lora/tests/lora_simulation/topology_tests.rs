// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn snapshot_routing_table(routing_table: &LoraRoutingTable) -> AllocationSnapshot {
    routing_table
        .list_loras()
        .into_iter()
        .filter_map(|lora_name| {
            routing_table
                .get_config(&lora_name)
                .map(|config| (lora_name, config.replica_set))
        })
        .collect()
}

fn run_controller_topology_change(
    algorithm: AllocationAlgorithmType,
    num_workers: usize,
    slots_per_worker: usize,
    num_loras: usize,
    load_per_lora: usize,
    mutate: impl FnOnce(&LoraStateTracker),
) -> (AllocationSnapshot, (usize, usize)) {
    let alloc_config = LoraAllocationConfig {
        enabled: true,
        algorithm,
        timestep_secs: 1,
        scale_down_cooldown_ticks: 0,
        rate_window_multiplier: 5,
        ..Default::default()
    };
    let routing_table = LoraRoutingTable::new();
    let state_tracker = LoraStateTracker::new();
    let load_estimator = Arc::new(LoadEstimator::new());
    let mut controller = LoraController::new(
        alloc_config,
        routing_table.clone(),
        state_tracker.clone(),
        load_estimator.clone(),
    );

    for i in 0..num_workers {
        state_tracker
            .set_worker_capacity(WorkerWithDpRank::new(i as u64, 0), slots_per_worker as u32);
    }
    for i in 0..num_loras {
        let name = format!("lora-{i}");
        for _ in 0..load_per_lora {
            load_estimator.increment_load(&name);
        }
    }
    controller.recompute_now();
    let before = snapshot_routing_table(&routing_table);

    mutate(&state_tracker);
    controller.recompute_now();
    let after = snapshot_routing_table(&routing_table);
    let churn = compute_churn(&before, &after);
    (after, churn)
}

fn print_topology_churn_table(
    title: &str,
    hrw_churn: (usize, usize),
    random_churn: (usize, usize),
    mcf_churn: (usize, usize),
) {
    println!("\n{}", "=".repeat(72));
    println!("{title}");
    println!("{}", "=".repeat(72));
    println!(
        "  {:>12}  {:>8}  {:>8}  {:>8}",
        "Metric", "HRW", "Random", "MCF"
    );
    println!("  {:->12}  {:->8}  {:->8}  {:->8}", "", "", "", "");
    println!(
        "  {:>12}  {:>8}  {:>8}  {:>8}",
        "Target Adds", hrw_churn.0, random_churn.0, mcf_churn.0
    );
    println!(
        "  {:>12}  {:>8}  {:>8}  {:>8}",
        "Target Removes", hrw_churn.1, random_churn.1, mcf_churn.1
    );
    println!(
        "  {:>12}  {:>8}  {:>8}  {:>8}",
        "Total",
        hrw_churn.0 + hrw_churn.1,
        random_churn.0 + random_churn.1,
        mcf_churn.0 + mcf_churn.1
    );
    println!();
}

#[test]
fn test_simulation_worker_addition() {
    // Test that adding a worker causes minimal churn with HRW/MCF vs Random
    let num_workers: usize = 3;
    let num_loras: usize = 4;
    let slots_per_worker: usize = 4;
    let load_per_lora: usize = 5;

    let add_worker = |tracker: &LoraStateTracker| {
        tracker.set_worker_capacity(
            WorkerWithDpRank::new(num_workers as u64, 0),
            slots_per_worker as u32,
        );
    };
    let (_, hrw_churn) = run_controller_topology_change(
        AllocationAlgorithmType::Hrw,
        num_workers,
        slots_per_worker,
        num_loras,
        load_per_lora,
        add_worker,
    );
    let (_, mcf_churn) = run_controller_topology_change(
        AllocationAlgorithmType::MinCostFlow,
        num_workers,
        slots_per_worker,
        num_loras,
        load_per_lora,
        add_worker,
    );

    let random_churn = {
        let workers: Vec<WorkerWithDpRank> = (0..num_workers)
            .map(|i| WorkerWithDpRank::new(i as u64, 0))
            .collect();
        let mut rng = RandomAllocator::new(42);
        let active_loads: Vec<_> = (0..num_loras)
            .map(|i| (format!("lora-{i}"), load_per_lora))
            .collect();
        let before = compute_random_snapshot(&mut rng, &active_loads, &workers, slots_per_worker);

        let mut new_workers = workers;
        new_workers.push(WorkerWithDpRank::new(num_workers as u64, 0));
        let after =
            compute_random_snapshot(&mut rng, &active_loads, &new_workers, slots_per_worker);

        compute_churn(&before, &after)
    };

    print_topology_churn_table(
        &format!(
            "Worker Addition Churn (3 → 4 workers, {num_loras} LoRAs, {slots_per_worker} slots/worker)"
        ),
        hrw_churn,
        random_churn,
        mcf_churn,
    );

    let hrw_total = hrw_churn.0 + hrw_churn.1;
    let mcf_total = mcf_churn.0 + mcf_churn.1;
    assert!(
        hrw_total <= num_loras * 2,
        "HRW worker addition churn ({hrw_total}) should be bounded by 2x num_loras ({})",
        num_loras * 2
    );
    assert!(
        mcf_total <= num_loras * 2,
        "MCF worker addition churn ({mcf_total}) should be bounded by 2x num_loras ({})",
        num_loras * 2
    );
}

#[test]
fn test_simulation_worker_removal() {
    // Test that removing a worker causes minimal churn with HRW vs Random vs MCF
    let num_workers: usize = 5;
    let num_loras: usize = 6;
    let slots_per_worker: usize = 4;
    let load_per_lora: usize = 3;
    let removed_worker_id: u64 = 2;

    let remove_worker = |tracker: &LoraStateTracker| {
        tracker.handle_worker_removal(WorkerWithDpRank::new(removed_worker_id, 0));
    };
    let (hrw_after, hrw_churn) = run_controller_topology_change(
        AllocationAlgorithmType::Hrw,
        num_workers,
        slots_per_worker,
        num_loras,
        load_per_lora,
        remove_worker,
    );
    let (mcf_after, mcf_churn) = run_controller_topology_change(
        AllocationAlgorithmType::MinCostFlow,
        num_workers,
        slots_per_worker,
        num_loras,
        load_per_lora,
        remove_worker,
    );

    for (algo_label, after) in [("HRW", &hrw_after), ("MCF", &mcf_after)] {
        for (lora_name, workers) in after {
            for w in workers {
                assert!(
                    w.worker_id != removed_worker_id,
                    "{algo_label}: Removed worker {removed_worker_id} should not be in replica set for {lora_name}"
                );
            }
        }
    }

    let random_churn = {
        let workers: Vec<WorkerWithDpRank> = (0..num_workers)
            .map(|i| WorkerWithDpRank::new(i as u64, 0))
            .collect();
        let mut rng = RandomAllocator::new(42);
        let active_loads: Vec<_> = (0..num_loras)
            .map(|i| (format!("lora-{i}"), load_per_lora))
            .collect();
        let before = compute_random_snapshot(&mut rng, &active_loads, &workers, slots_per_worker);

        let remaining_workers: Vec<WorkerWithDpRank> = workers
            .into_iter()
            .filter(|w| w.worker_id != removed_worker_id)
            .collect();
        let after = compute_random_snapshot(
            &mut rng,
            &active_loads,
            &remaining_workers,
            slots_per_worker,
        );

        compute_churn(&before, &after)
    };

    print_topology_churn_table(
        &format!(
            "Worker Removal Churn ({num_workers} → {} workers, {num_loras} LoRAs, {slots_per_worker} slots/worker)",
            num_workers - 1
        ),
        hrw_churn,
        random_churn,
        mcf_churn,
    );

    let hrw_total = hrw_churn.0 + hrw_churn.1;
    let mcf_total = mcf_churn.0 + mcf_churn.1;
    assert!(
        hrw_total <= num_loras * 2,
        "HRW worker removal churn ({hrw_total}) should be bounded by 2x num_loras ({})",
        num_loras * 2
    );
    assert!(
        mcf_total <= num_loras * 2,
        "MCF worker removal churn ({mcf_total}) should be bounded by 2x num_loras ({})",
        num_loras * 2
    );
}
