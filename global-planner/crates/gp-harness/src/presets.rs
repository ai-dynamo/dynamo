// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Open-source default fleet presets, naive baseline plan builder, and agent
//! system prompt.

use std::collections::{BTreeMap, BTreeSet};

use gp_schema::{
    CostFunctionConfig, FleetInventory, FleetPlan, GpuSku, PoolSpec, PoolTopology, RoutingPolicy,
    ServingBackend, SkuCapacity, SlaSpec, TierSlaTarget, VirtualPoolId, WorkerGroupSpec,
};
use gp_sim::map_sku_to_aisim_system;

/// Default heterogeneous 32-GPU open inventory (16x GB300 + 16x H200).
pub fn default_heterogeneous_inventory() -> FleetInventory {
    FleetInventory {
        skus: vec![
            SkuCapacity {
                sku: GpuSku::new("GB300").expect("valid SKU"),
                count: 16,
                region: None,
                gpus_per_node: Some(4),
            },
            SkuCapacity {
                sku: GpuSku::new("H200").expect("valid SKU"),
                count: 16,
                region: None,
                gpus_per_node: Some(8),
            },
        ],
    }
}

/// Default 3-tier SLA specification (`realtime`, `interactive`, `batch`).
pub fn default_multi_tier_sla() -> SlaSpec {
    SlaSpec {
        tiers: vec![
            TierSlaTarget {
                tier: "realtime".to_owned(),
                max_ttft_ms: 350.0,
                max_tpot_ms: 25.0,
                target_goodrate: 0.95,
                priority_weight: 3.0,
            },
            TierSlaTarget {
                tier: "interactive".to_owned(),
                max_ttft_ms: 900.0,
                max_tpot_ms: 45.0,
                target_goodrate: 0.90,
                priority_weight: 2.0,
            },
            TierSlaTarget {
                tier: "batch".to_owned(),
                max_ttft_ms: 6_000.0,
                max_tpot_ms: 120.0,
                target_goodrate: 0.85,
                priority_weight: 1.0,
            },
        ],
        default_tier: "interactive".to_owned(),
    }
}

/// Builds a naive single aggregated pool baseline strictly within `inventory`
/// (places all traffic onto one unspecialized BF16 pool, preferring H100,
/// then H200, then A100, with available count and SKU name as tie-breakers).
pub fn build_naive_baseline_plan(inventory: &FleetInventory, model: &str) -> FleetPlan {
    let totals = inventory.total_by_sku();

    let preference = |sku: &GpuSku| match map_sku_to_aisim_system(sku).as_str() {
        "h100_sxm" | "h100_pcie" => 0,
        "h200_sxm" => 1,
        "a100_sxm" | "a100_pcie" => 2,
        _ => 3,
    };
    let (chosen_sku, avail) = totals
        .iter()
        .min_by(|(a_sku, a_count), (b_sku, b_count)| {
            preference(a_sku)
                .cmp(&preference(b_sku))
                .then_with(|| b_count.cmp(a_count))
                .then_with(|| a_sku.as_str().cmp(b_sku.as_str()))
        })
        .map(|(k, &v)| (k.clone(), v))
        .expect("validated inventory has at least one SKU");

    let tp: u32 = if avail >= 8 {
        8
    } else if avail >= 4 {
        4
    } else if avail >= 2 {
        2
    } else {
        1
    };
    let replicas = (avail / u64::from(tp)).max(1) as u32;
    let mut regions = inventory.skus.iter().filter(|s| s.sku == chosen_sku);
    let first_region = regions.next().and_then(|s| s.region.as_ref());
    let region = first_region
        .filter(|region| regions.all(|s| s.region.as_ref() == Some(*region)))
        .cloned();

    let shared = VirtualPoolId::new("baseline-shared").expect("valid virtual pool id");
    FleetPlan {
        plan_id: "baseline-naive-single-pool".to_owned(),
        description: Some(format!(
            "Naive unspecialized single aggregated pool on {chosen_sku} ({replicas}x TP={tp}, BF16)"
        )),
        pools: vec![PoolSpec {
            virtual_pool_id: shared.clone(),
            model: model.to_owned(),
            region,
            backend: ServingBackend::Vllm,
            topology: PoolTopology::Aggregated {
                sku: chosen_sku,
                workers: WorkerGroupSpec {
                    replicas,
                    tensor_parallel_size: tp,
                    pipeline_parallel_size: 1,
                    data_parallel_size: 1,
                    expert_parallel_size: None,
                    max_num_seqs: Some(128),
                    max_num_batched_tokens: Some(16_384),
                    kv_block_size: Some(64),
                    gpu_memory_utilization: Some(0.90),
                    enable_prefix_caching: true,
                    precision: Some("bf16".to_owned()),
                },
            },
            description: Some("Unspecialized baseline pool".to_owned()),
            capabilities: BTreeSet::new(),
        }],
        routing_policy: RoutingPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            rules: vec![],
            fallback_virtual_pool: shared,
            fallback_spillover_virtual_pools: vec![],
            default_cost_function: CostFunctionConfig::default(),
        },
        virtual_pool_bindings: vec![],
    }
}

/// System prompt instructing LLM agents (both Claude Code and RustAgentHarness)
/// on the planning workflow, hard invariants, and evaluation metrics.
pub fn planner_system_prompt() -> String {
    "You are the Agentic Global Planner for an LLM inference fleet.\n\
Your goal is to design and submit an optimal heterogeneous FleetPlan (virtual pools, GPU SKU allocations, aggregated vs. disaggregated prefill/decode topologies, and arrival-time RoutingPolicy) for the observed traffic workload.\n\n\
Hard invariants:\n\
1. Fixed GPU inventory conservation: never exceed available GPUs per SKU or region.\n\
2. Arrival-time-only routing: predicates may only inspect ArrivalContext observables (model, org_id, app_id, region, sla_tier, input_tokens, max_tokens, stream, has_session, prefix_reuse, request_params) and static org_lists/app_lists. Never reference output_tokens, reasoning_tokens, or realized latencies.\n\
3. 100% traffic coverage: every request must route to a defined virtual pool or fallback_virtual_pool.\n\
4. Evaluation metrics: maximize Goodrate and Throughput while minimizing TTFT (P90, P95) and TPOT (P90, P95) globally and per SLA tier.\n\n\
Recommended workflow:\n\
1. Call `describe_environment` to inspect fixed FleetInventory, SlaSpec, and active TimeWindow.\n\
2. Call `profile_traffic` and/or `query_traffic_sql` to discover workload regimes, org_priors, prefix reuse, and drift.\n\
3. Construct specialized candidate FleetPlans (isolating realtime/agentic vs. disaggregated heavy reasoning vs. cold long-context batch) and optionally call `generate_pool_grid`.\n\
4. Call `sweep_pool_configs` or `simulate_fleet_plan` to evaluate candidates in-process with aisim-core.\n\
5. Call `audit_routing_policy` to verify 100% coverage and zero arrival-time leakage.\n\
6. Call `submit_fleet_plan` with your best validated plan."
        .to_owned()
}
