// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core schemas, validation invariants, and deterministic JSON Schema
//! generation for the Agentic Global Planner.
//!
//! Shared runtime control-plane types (`RoutingPolicy`, `Predicate`,
//! `ArrivalContext`, `CostFunctionConfig`, `VirtualPoolBinding`,
//! `RolloutPhase`, `PolicyVersion`, `RoutingPolicyDocument`,
//! `PutRoutingPolicyRequest`, `RoutingPolicyResponse`, `ReplicaPolicyStatus`)
//! are defined in `dynamo-global-common` and re-exported here so GDS, Global
//! Router, Global Frontend, and Global Planner share one source of truth.

mod error;
mod inventory;
mod plan;
mod pool_spec;
mod scorecard;
mod sla;

pub use dynamo_global_common::{
    ArrivalContext, Capacity, CostFunctionConfig, MAX_IDENTIFIER_LEN, MAX_PREDICATE_DEPTH,
    NumericOp, ParamValue, PolicyCasConflict, PolicyVersion, PoolId, PoolIdDeriver, PoolKey,
    PoolKeyError, PoolLocation, Predicate, PutRoutingPolicyRequest, ReplicaPolicyStatus, RolloutId,
    RolloutPhase, RouterReplicaId, RoutingDecision, RoutingMatch, RoutingPolicy,
    RoutingPolicyDocument, RoutingPolicyDocumentError, RoutingPolicyError, RoutingPolicyResponse,
    RoutingRule, V1PoolIdDeriver, VirtualPoolBinding, VirtualPoolBindingError, VirtualPoolId,
    WEIGHT_SUM_EPSILON, validate_virtual_pool_bindings,
};
pub use error::SchemaValidationError;
pub use inventory::{FleetInventory, GpuSku, InventoryUsage, SkuCapacity};
pub use plan::FleetPlan;
pub use pool_spec::{PoolSpec, PoolTopology, ServingBackend, WorkerGroupSpec};
pub use scorecard::{
    LatencyPercentiles, RoutingAuditSummary, Scorecard, ThroughputMetrics, TierScorecard,
};
pub use sla::{SlaSpec, TierSlaTarget};

/// Generates a deterministic JSON Schema value for any planner or tool type.
pub fn json_schema_for<T: schemars::JsonSchema>() -> serde_json::Value {
    let schema = schemars::schema_for!(T);
    serde_json::to_value(&schema).expect("schemars::Schema always serializes to JSON")
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    fn sku(name: &str) -> GpuSku {
        GpuSku::new(name).unwrap()
    }

    fn vp(name: &str) -> VirtualPoolId {
        VirtualPoolId::new(name).unwrap()
    }

    fn sample_inventory() -> FleetInventory {
        FleetInventory {
            skus: vec![
                SkuCapacity {
                    sku: sku("GB300"),
                    count: 16,
                    region: None,
                    gpus_per_node: Some(4),
                },
                SkuCapacity {
                    sku: sku("B200"),
                    count: 16,
                    region: None,
                    gpus_per_node: Some(8),
                },
                SkuCapacity {
                    sku: sku("H200"),
                    count: 8,
                    region: None,
                    gpus_per_node: Some(8),
                },
            ],
        }
    }

    fn sample_sla() -> SlaSpec {
        SlaSpec {
            tiers: vec![
                TierSlaTarget {
                    tier: "realtime".to_owned(),
                    max_ttft_ms: 250.0,
                    max_tpot_ms: 20.0,
                    target_goodrate: 0.99,
                    priority_weight: 3.0,
                },
                TierSlaTarget {
                    tier: "interactive".to_owned(),
                    max_ttft_ms: 800.0,
                    max_tpot_ms: 40.0,
                    target_goodrate: 0.95,
                    priority_weight: 2.0,
                },
                TierSlaTarget {
                    tier: "batch".to_owned(),
                    max_ttft_ms: 5000.0,
                    max_tpot_ms: 100.0,
                    target_goodrate: 0.90,
                    priority_weight: 1.0,
                },
            ],
            default_tier: "interactive".to_owned(),
        }
    }

    fn sample_plan() -> FleetPlan {
        let fast = vp("fast-interactive");
        let reasoning = vp("reasoning-disagg");
        let fallback = vp("general-fallback");

        FleetPlan {
            plan_id: "plan-001".to_owned(),
            description: Some(
                "Split realtime interactive, disaggregated reasoning, and fallback".to_owned(),
            ),
            pools: vec![
                PoolSpec {
                    virtual_pool_id: fast.clone(),
                    model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    region: None,
                    backend: ServingBackend::Vllm,
                    topology: PoolTopology::Aggregated {
                        sku: sku("GB300"),
                        workers: WorkerGroupSpec {
                            replicas: 2,
                            tensor_parallel_size: 4,
                            pipeline_parallel_size: 1,
                            data_parallel_size: 1,
                            expert_parallel_size: None,
                            max_num_seqs: Some(128),
                            max_num_batched_tokens: Some(8192),
                            kv_block_size: Some(64),
                            gpu_memory_utilization: Some(0.9),
                            enable_prefix_caching: true,
                            precision: Some("fp8".to_owned()),
                        },
                    },
                    description: Some("Low-latency interactive pool".to_owned()),
                    capabilities: BTreeSet::from(["prefix_caching".to_owned()]),
                },
                PoolSpec {
                    virtual_pool_id: reasoning.clone(),
                    model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    region: None,
                    backend: ServingBackend::Sglang,
                    topology: PoolTopology::Disaggregated {
                        prefill_sku: sku("GB300"),
                        prefill: WorkerGroupSpec {
                            replicas: 2,
                            tensor_parallel_size: 4,
                            pipeline_parallel_size: 1,
                            data_parallel_size: 1,
                            expert_parallel_size: None,
                            max_num_seqs: Some(64),
                            max_num_batched_tokens: Some(16384),
                            kv_block_size: Some(64),
                            gpu_memory_utilization: Some(0.9),
                            enable_prefix_caching: true,
                            precision: Some("fp8".to_owned()),
                        },
                        decode_sku: sku("B200"),
                        decode: WorkerGroupSpec {
                            replicas: 2,
                            tensor_parallel_size: 8,
                            pipeline_parallel_size: 1,
                            data_parallel_size: 1,
                            expert_parallel_size: None,
                            max_num_seqs: Some(256),
                            max_num_batched_tokens: Some(4096),
                            kv_block_size: Some(64),
                            gpu_memory_utilization: Some(0.92),
                            enable_prefix_caching: true,
                            precision: Some("fp8".to_owned()),
                        },
                        kv_transfer_bandwidth_gbps: Some(400.0),
                    },
                    description: Some("Heterogeneous P/D reasoning pool".to_owned()),
                    capabilities: BTreeSet::from(["disagg".to_owned()]),
                },
                PoolSpec {
                    virtual_pool_id: fallback.clone(),
                    model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    region: None,
                    backend: ServingBackend::Generic,
                    topology: PoolTopology::Aggregated {
                        sku: sku("H200"),
                        workers: WorkerGroupSpec {
                            replicas: 1,
                            tensor_parallel_size: 8,
                            pipeline_parallel_size: 1,
                            data_parallel_size: 1,
                            expert_parallel_size: None,
                            max_num_seqs: Some(128),
                            max_num_batched_tokens: Some(8192),
                            kv_block_size: Some(32),
                            gpu_memory_utilization: Some(0.9),
                            enable_prefix_caching: true,
                            precision: Some("bf16".to_owned()),
                        },
                    },
                    description: Some("General fallback pool".to_owned()),
                    capabilities: BTreeSet::new(),
                },
            ],
            routing_policy: RoutingPolicy {
                org_lists: BTreeMap::from([(
                    "heavy_reasoning".to_owned(),
                    BTreeSet::from(["org-alpha".to_owned()]),
                )]),
                app_lists: BTreeMap::new(),
                rules: vec![
                    RoutingRule {
                        id: "realtime".to_owned(),
                        description: None,
                        predicate: Predicate::SlaTierEq {
                            value: "realtime".to_owned(),
                        },
                        target_virtual_pool: fast.clone(),
                        spillover_virtual_pools: vec![fallback.clone()],
                        cost_function_override: None,
                    },
                    RoutingRule {
                        id: "reasoning".to_owned(),
                        description: None,
                        predicate: Predicate::OrgInList {
                            list: "heavy_reasoning".to_owned(),
                        },
                        target_virtual_pool: reasoning.clone(),
                        spillover_virtual_pools: vec![fallback.clone()],
                        cost_function_override: None,
                    },
                ],
                fallback_virtual_pool: fallback.clone(),
                fallback_spillover_virtual_pools: vec![],
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![
                VirtualPoolBinding {
                    virtual_pool_id: fast,
                    physical_pool: PoolKey::new("us-east", "dynamo", "fast-v1").unwrap(),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: reasoning,
                    physical_pool: PoolKey::new("us-east", "dynamo", "reasoning-v1").unwrap(),
                    rollout_id: Some(RolloutId::new("rollout-7").unwrap()),
                    phase: RolloutPhase::Draining,
                    weight: 0.7,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: vp("reasoning-disagg"),
                    physical_pool: PoolKey::new("us-east", "dynamo", "reasoning-v2").unwrap(),
                    rollout_id: Some(RolloutId::new("rollout-7").unwrap()),
                    phase: RolloutPhase::Canary,
                    weight: 0.3,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: fallback,
                    physical_pool: PoolKey::new("us-east", "dynamo", "fallback-v1").unwrap(),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
            ],
        }
    }

    #[test]
    fn valid_heterogeneous_plan_passes_conservation_sla_and_doc_compilation() {
        let inventory = sample_inventory();
        let sla = sample_sla();
        let plan = sample_plan();

        let usage = plan.validate_with_sla(&inventory, &sla).unwrap();
        assert_eq!(usage.total_available_gpus, 40);
        assert_eq!(usage.total_allocated_gpus, 40);
        assert_eq!(usage.allocated_by_sku[&sku("GB300")], 16);
        assert_eq!(usage.allocated_by_sku[&sku("B200")], 16);
        assert_eq!(usage.allocated_by_sku[&sku("H200")], 8);
        assert_eq!(usage.unallocated_by_sku[&sku("GB300")], 0);

        let doc = plan.to_routing_policy_document().unwrap();
        doc.validate().unwrap();
    }

    #[test]
    fn rejects_gpu_over_allocation_and_unknown_sku() {
        let inventory = sample_inventory();

        // Over-allocate GB300 (16 available, request 20).
        let mut over = sample_plan();
        if let PoolTopology::Aggregated { workers, .. } = &mut over.pools[0].topology {
            workers.replicas = 3; // 3 * 4 = 12 + 8 from disagg prefill = 20 > 16
        }
        assert!(matches!(
            over.validate(&inventory),
            Err(SchemaValidationError::GpuOverAllocated {
                requested: 20,
                available: 16,
                ..
            })
        ));

        // Unknown SKU not in inventory.
        let mut unknown = sample_plan();
        if let PoolTopology::Aggregated { sku: pool_sku, .. } = &mut unknown.pools[2].topology {
            *pool_sku = sku("H100");
        }
        assert!(matches!(
            unknown.validate(&inventory),
            Err(SchemaValidationError::UnknownGpuSku { .. })
        ));
    }

    #[test]
    fn enforces_regional_inventory_conservation() {
        let regional_inventory = FleetInventory {
            skus: vec![
                SkuCapacity {
                    sku: sku("B200"),
                    count: 8,
                    region: Some("us-east".to_owned()),
                    gpus_per_node: Some(8),
                },
                SkuCapacity {
                    sku: sku("B200"),
                    count: 8,
                    region: Some("us-west".to_owned()),
                    gpus_per_node: Some(8),
                },
            ],
        };

        let make_plan = |region_a: Option<&str>, region_b: Option<&str>| FleetPlan {
            plan_id: "regional-plan".to_owned(),
            description: None,
            pools: vec![
                PoolSpec {
                    virtual_pool_id: vp("east"),
                    model: "Qwen/Qwen3-32B".to_owned(),
                    region: region_a.map(str::to_owned),
                    backend: ServingBackend::Vllm,
                    topology: PoolTopology::Aggregated {
                        sku: sku("B200"),
                        workers: WorkerGroupSpec {
                            replicas: 1,
                            tensor_parallel_size: 8,
                            pipeline_parallel_size: 1,
                            data_parallel_size: 1,
                            expert_parallel_size: None,
                            max_num_seqs: None,
                            max_num_batched_tokens: None,
                            kv_block_size: None,
                            gpu_memory_utilization: None,
                            enable_prefix_caching: true,
                            precision: None,
                        },
                    },
                    description: None,
                    capabilities: BTreeSet::new(),
                },
                PoolSpec {
                    virtual_pool_id: vp("west"),
                    model: "Qwen/Qwen3-32B".to_owned(),
                    region: region_b.map(str::to_owned),
                    backend: ServingBackend::Vllm,
                    topology: PoolTopology::Aggregated {
                        sku: sku("B200"),
                        workers: WorkerGroupSpec {
                            replicas: 1,
                            tensor_parallel_size: 8,
                            pipeline_parallel_size: 1,
                            data_parallel_size: 1,
                            expert_parallel_size: None,
                            max_num_seqs: None,
                            max_num_batched_tokens: None,
                            kv_block_size: None,
                            gpu_memory_utilization: None,
                            enable_prefix_caching: true,
                            precision: None,
                        },
                    },
                    description: None,
                    capabilities: BTreeSet::new(),
                },
            ],
            routing_policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: vec![RoutingRule {
                    id: "east-region".to_owned(),
                    description: None,
                    predicate: Predicate::RegionEq {
                        value: "us-east".to_owned(),
                    },
                    target_virtual_pool: vp("east"),
                    spillover_virtual_pools: vec![vp("west")],
                    cost_function_override: None,
                }],
                fallback_virtual_pool: vp("west"),
                fallback_spillover_virtual_pools: vec![],
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![],
        };

        // 8 in us-east + 8 in us-west succeeds.
        make_plan(Some("us-east"), Some("us-west"))
            .validate(&regional_inventory)
            .unwrap();

        // Putting both 8-GPU pools in us-east exceeds us-east's 8-GPU budget.
        assert!(matches!(
            make_plan(Some("us-east"), Some("us-east")).validate(&regional_inventory),
            Err(SchemaValidationError::GpuOverAllocated {
                requested: 16,
                available: 8,
                ..
            })
        ));

        // Omitting region when inventory is strictly regional fails.
        assert!(matches!(
            make_plan(None, Some("us-west")).validate(&regional_inventory),
            Err(SchemaValidationError::InvalidPoolConfig {
                field: "region",
                ..
            })
        ));
    }

    #[test]
    fn validates_sla_and_rejects_unknown_tier_in_policy() {
        let inventory = sample_inventory();
        let mut sla = sample_sla();
        sla.validate().unwrap();
        assert!(sla.meets_sla(Some("realtime"), 200.0, 15.0));
        assert!(!sla.meets_sla(Some("realtime"), 300.0, 15.0));
        // Unknown/absent tier falls back to default_tier ("interactive").
        assert!(sla.meets_sla(None, 700.0, 35.0));

        // Policy referencing a typo tier fails validate_with_sla.
        let mut plan = sample_plan();
        plan.routing_policy.rules[0].predicate = Predicate::SlaTierEq {
            value: "realtim".to_owned(),
        };
        assert!(matches!(
            plan.validate_with_sla(&inventory, &sla),
            Err(SchemaValidationError::UnknownSlaTierInPolicy { .. })
        ));

        // Invalid default tier fails SlaSpec::validate.
        sla.default_tier = "missing".to_owned();
        assert!(matches!(
            sla.validate(),
            Err(SchemaValidationError::UnknownDefaultSlaTier { .. })
        ));
    }

    #[test]
    fn validates_scorecard_and_excludes_goodput_per_gpu() {
        let scorecard = Scorecard {
            plan_id: "plan-001".to_owned(),
            total_requests: 1000,
            good_requests: 960,
            goodrate: 0.96,
            throughput: ThroughputMetrics {
                requests_per_sec: 120.5,
                output_tokens_per_sec: 28_400.0,
                total_tokens_per_sec: 95_200.0,
            },
            ttft: LatencyPercentiles {
                p90_ms: 180.0,
                p95_ms: 230.0,
            },
            tpot: LatencyPercentiles {
                p90_ms: 14.5,
                p95_ms: 18.2,
            },
            per_tier: BTreeMap::from([(
                "realtime".to_owned(),
                TierScorecard {
                    tier: "realtime".to_owned(),
                    total_requests: 400,
                    good_requests: 396,
                    goodrate: 0.99,
                    throughput: ThroughputMetrics {
                        requests_per_sec: 48.0,
                        output_tokens_per_sec: 9_600.0,
                        total_tokens_per_sec: 32_000.0,
                    },
                    ttft: LatencyPercentiles {
                        p90_ms: 120.0,
                        p95_ms: 160.0,
                    },
                    tpot: LatencyPercentiles {
                        p90_ms: 11.0,
                        p95_ms: 14.0,
                    },
                    meets_sla_target: true,
                },
            )]),
            routing_audit: Some(RoutingAuditSummary {
                total_requests: 1000,
                coverage_ratio: 1.0,
                fallback_ratio: 0.12,
                requests_by_virtual_pool: BTreeMap::from([
                    (vp("fast-interactive"), 400),
                    (vp("reasoning-disagg"), 480),
                    (vp("general-fallback"), 120),
                ]),
                leakage_violations: 0,
            }),
        };
        scorecard.validate().unwrap();

        // JSON schema properties for Scorecard / TierScorecard / ThroughputMetrics
        // must never expose goodput/GPU fields.
        let scorecard_schema = json_schema_for::<Scorecard>();
        let prop_names = collect_property_names(&scorecard_schema);
        assert!(
            !prop_names
                .iter()
                .any(|name| name.to_ascii_lowercase().contains("goodput")),
            "Scorecard schema unexpectedly exposes goodput property: {prop_names:?}"
        );

        // Invalid p90 > p95 is rejected.
        let mut bad = scorecard.clone();
        bad.ttft.p90_ms = 300.0;
        assert!(matches!(
            bad.validate(),
            Err(SchemaValidationError::InvalidScorecard { field: "ttft", .. })
        ));

        // good_requests > total_requests is rejected.
        let mut bad_counts = scorecard.clone();
        bad_counts.good_requests = bad_counts.total_requests + 1;
        assert!(matches!(
            bad_counts.validate(),
            Err(SchemaValidationError::InvalidScorecard {
                field: "good_requests",
                ..
            })
        ));

        // Mismatched per_tier key is rejected.
        let mut bad_tier_key = scorecard;
        let card = bad_tier_key.per_tier.remove("realtime").unwrap();
        bad_tier_key.per_tier.insert("wrong-key".to_owned(), card);
        assert!(matches!(
            bad_tier_key.validate(),
            Err(SchemaValidationError::TierKeyMismatch { .. })
        ));
    }

    fn collect_property_names(value: &serde_json::Value) -> Vec<String> {
        let mut names = Vec::new();
        if let Some(obj) = value.as_object() {
            if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
                names.extend(props.keys().cloned());
            }
            for child in obj.values() {
                names.extend(collect_property_names(child));
            }
        } else if let Some(arr) = value.as_array() {
            for item in arr {
                names.extend(collect_property_names(item));
            }
        }
        names
    }

    #[test]
    fn generates_deterministic_json_schemas_for_all_tool_facing_types() {
        let schemas = [
            ("FleetInventory", json_schema_for::<FleetInventory>()),
            ("SlaSpec", json_schema_for::<SlaSpec>()),
            ("PoolSpec", json_schema_for::<PoolSpec>()),
            ("FleetPlan", json_schema_for::<FleetPlan>()),
            ("Scorecard", json_schema_for::<Scorecard>()),
            ("RoutingPolicy", json_schema_for::<RoutingPolicy>()),
            ("ArrivalContext", json_schema_for::<ArrivalContext>()),
            ("Predicate", json_schema_for::<Predicate>()),
            (
                "VirtualPoolBinding",
                json_schema_for::<VirtualPoolBinding>(),
            ),
            (
                "RoutingPolicyDocument",
                json_schema_for::<RoutingPolicyDocument>(),
            ),
            (
                "PutRoutingPolicyRequest",
                json_schema_for::<PutRoutingPolicyRequest>(),
            ),
            (
                "RoutingPolicyResponse",
                json_schema_for::<RoutingPolicyResponse>(),
            ),
            (
                "ReplicaPolicyStatus",
                json_schema_for::<ReplicaPolicyStatus>(),
            ),
        ];

        for (name, schema) in &schemas {
            assert!(
                schema.is_object(),
                "schema for {name} should be a JSON object"
            );
            assert!(
                schema.get("$schema").is_some() || schema.get("type").is_some(),
                "schema for {name} missing top-level schema metadata"
            );
        }

        // Determinism check: repeated generation produces byte-identical JSON.
        assert_eq!(
            serde_json::to_string(&json_schema_for::<FleetPlan>()).unwrap(),
            serde_json::to_string(&json_schema_for::<FleetPlan>()).unwrap()
        );

        // ArrivalContext schema properties must not expose post-generation fields.
        let arrival_props = collect_property_names(&json_schema_for::<ArrivalContext>());
        for forbidden in [
            "output_tokens",
            "reasoning_tokens",
            "realized_ttft_ms",
            "realized_tpot_ms",
            "realized_latency_ms",
        ] {
            assert!(
                !arrival_props.iter().any(|p| p == forbidden),
                "ArrivalContext schema unexpectedly exposes property {forbidden}"
            );
        }

        // PoolKey schema inside VirtualPoolBinding serializes as object with 3 fields.
        let pool_key_schema = json_schema_for::<PoolKey>();
        let props = pool_key_schema["properties"].as_object().unwrap();
        assert!(props.contains_key("cluster_id"));
        assert!(props.contains_key("namespace"));
        assert!(props.contains_key("dgd_name"));
    }

    #[test]
    fn validates_binding_completeness_and_worker_group_invariants() {
        let inventory = sample_inventory();

        // Offline simulation plan without physical bindings validates cleanly,
        // while compiling to a live RoutingPolicyDocument requires bindings.
        let mut offline_plan = sample_plan();
        offline_plan.virtual_pool_bindings.clear();
        offline_plan.validate(&inventory).unwrap();
        assert!(matches!(
            offline_plan.to_routing_policy_document(),
            Err(SchemaValidationError::NoVirtualPoolBindings)
        ));

        // Partial bindings (missing one defined pool) fail validation.
        let mut partial = sample_plan();
        partial.virtual_pool_bindings.pop();
        assert!(matches!(
            partial.validate(&inventory),
            Err(SchemaValidationError::MissingPoolBinding { .. })
        ));

        // Binding targeting a pool not in FleetPlan.pools fails validation.
        let mut dangling = sample_plan();
        dangling.virtual_pool_bindings.push(VirtualPoolBinding {
            virtual_pool_id: vp("ghost-pool"),
            physical_pool: PoolKey::new("us-east", "dynamo", "ghost-v1").unwrap(),
            rollout_id: None,
            phase: RolloutPhase::Active,
            weight: 1.0,
            preserve_sticky_sessions: true,
        });
        assert!(matches!(
            dangling.validate(&inventory),
            Err(SchemaValidationError::BindingUnknownPool { .. })
        ));

        // Invalid expert_parallel_size (does not divide TP * DP) fails validation.
        let mut bad_ep = sample_plan();
        if let PoolTopology::Aggregated { workers, .. } = &mut bad_ep.pools[0].topology {
            workers.expert_parallel_size = Some(3); // TP=4, DP=1 -> 4 % 3 != 0
        }
        assert!(matches!(
            bad_ep.validate(&inventory),
            Err(SchemaValidationError::InvalidPoolConfig {
                field: "expert_parallel_size",
                ..
            })
        ));
    }

    #[test]
    fn fleet_plan_serde_round_trip() {
        let plan = sample_plan();
        let json = serde_json::to_string_pretty(&plan).unwrap();
        let decoded: FleetPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(plan, decoded);
    }
}
