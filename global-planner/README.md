<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agentic Global Planner

A 100% Rust **Agentic Global Planner** for Dynamo that queries global inference
traffic, synthesizes heterogeneous GPU fleet partitions, engine configurations,
and arrival-time routing policies, evaluates candidates in-process with
`aisim-core`, and orchestrates zero-downtime policy rollouts and rolling DGD
replacements through the Global Discovery Service (GDS) and Global Router.

## Core Design Principles

- **Fixed heterogeneous GPU inventory:** Counts per GPU SKU (e.g., `GB300`,
  `B200`, `H200`) are fixed. The planner carves existing GPUs across pools and
  never adds or removes total fleet capacity.
- **100% traffic coverage & arrival-time-only routing:** Every `RoutingPolicy`
  includes a mandatory fallback virtual pool and inspects only observables known
  at request arrival (`org_id`, `app_id`, `region`, `sla_tier`, `input_tokens`,
  `max_tokens`, `stream`, `has_session`, `prefix_reuse`, request parameters, and
  static org/app lists). Post-generation fields (`output_tokens`,
  `reasoning_tokens`, realized latency) are unrepresentable in the predicate AST.
- **Scorecard objectives (global and per SLA tier):** Throughput, Goodrate
  (fraction of requests meeting TTFT & TPOT SLA targets), TTFT (P90, P95), and
  TPOT (P90, P95).
- **Dual-harness architecture:** Supports both Claude Code (via a thin stdio MCP
  server `gp-mcp`) and a custom Rust agent harness over the exact same
  deterministic tool core, JSON Schemas (`serde` + `schemars`), and trajectory
  scorer.
- **Zero-downtime rolling DGD replacement:** Decouples logical
  `virtual_pool_id` (targeted by routing rules) from physical DGD coordinates
  (`<cluster>/<namespace>/<dgd>`), enabling canary ramps, sticky-session
  preservation, instant rollback (`w = 0.0`), and clean draining.

## Crate Layout

```text
global-planner/
├── README.md
└── crates/
    ├── gp-schema/    # FleetInventory, SlaSpec, PoolSpec, FleetPlan, Scorecard,
    │                 # re-exported arrival-time RoutingPolicy & VirtualPoolBinding
    ├── gp-traffic/   # Unified TrafficSource trait (DataFusion Parquet/JSONL + live),
    │                 # guarded SQL tool, traffic profiler, synthetic trace generator
    ├── gp-sim/       # Arrival-time routing evaluator, in-process aisim-core fleet
    │                 # simulator, parallel rayon sweeper, global & per-tier Scorecard
    ├── gp-tools/     # Harness-agnostic Tool trait, JSON Schema registry, trajectory log
    ├── gp-mcp/       # Thin stdio MCP server binary (`gp-mcp`) over gp-tools
    ├── gp-harness/   # `gp-run`: Claude Code & custom Rust harnesses, train/test eval
    └── gp-rollout/   # Rolling DGD replacement orchestrator via GDS & Global Router
```

Shared runtime control-plane types (`RoutingPolicy`, `Predicate`,
`ArrivalContext`, `CostFunctionConfig`, `VirtualPoolBinding`, `RolloutPhase`,
`PolicyVersion`, `RoutingPolicyDocument`, `PutRoutingPolicyRequest`,
`RoutingPolicyResponse`, `ReplicaPolicyStatus`) live in `dynamo-global-common`
(`lib/global/common`) and are re-exported by `gp-schema` so GDS, Global Router,
Global Frontend, and Global Planner share a single source of truth with no
circular dependencies.
