// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{fs, process::Command};

use gp_harness::{
    build_naive_baseline_plan, default_heterogeneous_inventory, default_multi_tier_sla,
};
use gp_sim::SimulationResult;
use gp_traffic::{SyntheticTraceGenerator, SyntheticWorkloadConfig, write_jsonl, write_parquet};

#[test]
fn simulate_scores_frozen_plans_from_jsonl_and_parquet() {
    let dir = tempfile::tempdir().unwrap();
    let plan_path = dir.path().join("plan.json");
    let inventory_path = dir.path().join("inventory.json");
    let sla_path = dir.path().join("sla.json");
    let out_path = dir.path().join("results/sim.json");
    let jsonl_path = dir.path().join("traffic.jsonl");
    let parquet_path = dir.path().join("traffic.parquet");
    let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
        num_requests: 10,
        ..Default::default()
    })
    .unwrap();
    let inventory = default_heterogeneous_inventory();
    let plan = build_naive_baseline_plan(&inventory, &records[0].model);
    fs::write(&plan_path, serde_json::to_vec(&plan).unwrap()).unwrap();
    fs::write(&inventory_path, serde_json::to_vec(&inventory).unwrap()).unwrap();
    fs::write(
        &sla_path,
        serde_json::to_vec(&default_multi_tier_sla()).unwrap(),
    )
    .unwrap();
    write_jsonl(&jsonl_path, &records).unwrap();
    write_parquet(&parquet_path, &records).unwrap();

    let simulate = |traffic: &std::path::Path| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gp-run"));
        cmd.arg("simulate")
            .arg("--plan")
            .arg(&plan_path)
            .arg("--inventory")
            .arg(&inventory_path)
            .arg("--sla")
            .arg(&sla_path)
            .arg("--traffic")
            .arg(traffic);
        cmd
    };

    let jsonl = simulate(&jsonl_path).output().unwrap();
    assert!(jsonl.status.success(), "{:?}", jsonl);
    let jsonl_result: SimulationResult = serde_json::from_slice(&jsonl.stdout).unwrap();
    assert_eq!(jsonl_result.scorecard.plan_id, plan.plan_id);
    assert_eq!(jsonl_result.scorecard.total_requests, 10);
    assert_eq!(jsonl_result.unroutable_count, 0);

    let parquet = simulate(&parquet_path)
        .args(["--timing-mode", "polynomial", "--out"])
        .arg(&out_path)
        .output()
        .unwrap();
    assert!(parquet.status.success(), "{:?}", parquet);
    assert!(parquet.stdout.is_empty());
    let parquet_result: SimulationResult =
        serde_json::from_slice(&fs::read(out_path).unwrap()).unwrap();
    assert_eq!(parquet_result.scorecard, jsonl_result.scorecard);

    #[cfg(not(feature = "aisim-python"))]
    {
        let sol = simulate(&parquet_path)
            .args(["--timing-mode", "sol"])
            .output()
            .unwrap();
        assert!(!sol.status.success());
        assert!(String::from_utf8_lossy(&sol.stderr).contains("--features aisim-python"));
    }
}
