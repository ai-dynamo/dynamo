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

## CLI Quickstart

### `gp-run` (Planner Harness & Rolling-Window Evaluator)

```bash
# Run an offline planning session with the built-in heuristic agent
cargo run --locked -p gp-harness --bin gp-run -- run \
  --harness heuristic \
  --trajectory /tmp/gp-run.trajectory.jsonl

# Run a 2-fold rolling-window train/test out-of-sample evaluation (zero test leakage)
cargo run --locked -p gp-harness --bin gp-run -- eval \
  --num-folds 2 \
  --synthetic-requests 300 \
  --synthetic-duration-secs 120 \
  --trajectory-dir /tmp/gp-eval \
  --out /tmp/gp-eval/report.json

# Generate a deterministic multi-regime drifting synthetic trace (JSONL or Parquet)
cargo run --locked -p gp-harness --bin gp-run -- generate-synthetic \
  --out /tmp/traffic.parquet \
  --seed 42 --num-requests 500 --duration-secs 300

# Export JSON Schemas for FleetInventory, SlaSpec, FleetPlan, RoutingPolicyDocument,
# SimulationResult, RollingEvalReport, and all 9 planner tools
cargo run --locked -p gp-harness --bin gp-run -- dump-schemas
```

Additional `gp-run run --harness` modes: `openai` (with `--openai-base-url` / `--model` / `--api-key`), `claude-strict-mcp` (restricting Claude Code exclusively to `mcp__gp__*`), and `claude-open`.

Score a frozen plan without running an agent:

```bash
gp-run simulate --plan plan.json --inventory inventory.json --sla sla.json \
  --traffic holdout.parquet --out simulation.json
```

Omit `--out` to write the `SimulationResult` JSON to stdout. The Rust planning
harnesses expose the frozen plan as `plan` and the tool-calling transcript as
`conversation` in `gp-run run` output.

Both `gp-run` and `gp-mcp` default to pure-Rust `--timing-mode polynomial`.
To select `sol`, `hybrid`, `silicon`, or `empirical`, install the AISim Python
SDK from the same release as the workspace's `aisim-core` dependency. Make its
performance data and Python modules available at runtime, then build with the
`aisim-python` feature:

```bash
PYO3_PYTHON=python3 cargo build --locked -p gp-harness -p gp-mcp --features aisim-python
```

The selected mode applies to both direct simulation and planner tools unless
the tool caller explicitly overrides the timing backend.

### `gp-mcp` (Stdio MCP Server)

```bash
# Start the stdio JSON-RPC 2.0 MCP server over the 9 deterministic gp-tools
cargo run --locked -p gp-mcp --bin gp-mcp -- \
  --synthetic-seed 42 \
  --synthetic-requests 300 \
  --synthetic-duration-secs 60 \
  --trajectory /tmp/gp-mcp.trajectory.jsonl
```

Pass `--inventory <path.json>`, `--sla <path.json>`, `--traffic <path.{parquet,jsonl}>`, and optional `--window-start-ms` / `--window-end-ms` to serve an existing trace with strict train-window clamping.

