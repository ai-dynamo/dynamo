<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Global Router Gym

**Experimental.** Evaluate NVIDIA Dynamo's Global Router across **virtual-clock replay** (AISim + Dynamo), **deployed Mocker**, and **real hardware** using one shared scenario specification (`ScenarioSpec`) and a decoupled execution target (`ExecutionTarget`).

## Architecture

A scenario describes *what* is being evaluated without hardcoding *where* or *how* it runs:

```text
ScenarioSpec (topology + fleet + global_router + tenants + traffic + events + objectives)
        +
ExecutionTarget (virtual_replay | deployed_mocker | real_hardware)
        ↓
Capability Validator (fail-fast by default; explicit skip override recorded in report)
        ↓
Execution Backend (AISim fleet replay | AIPerf + Infra Adapter)
        ↓
EvalReport (metrics, per-tenant/per-pool slices, objective pass/fail, skipped events)
```

### Design Highlights

- **Network model (`topology.network`):** Captures RTT, jitter, shared inter-region bandwidth (`bandwidth_gbps`), per-connection throughput caps (`per_conn_mbps`), and optional egress costs for virtual-clock simulation. Live deployments measure real network latency.
- **Multi-replica Global Router modeling:** Models per-ingress replica groups, per-replica `InFlightTracker` and `CachedAffinityStore`, Relay reporting windows, and `memory` / `dynamodb` / `dynamodb_mrec` affinity stores to surface herding, stale telemetry, and cross-region split-brain effects.
- **Multi-model tenants:** Top-level `tenants[]` with per-stream `model` bindings supporting `fixed`, `from_trace` (per-turn model switching), and `mixture`.
- **AIPerf-native workload sources:** Reuses AIPerf public/custom/synthetic dataset specifications directly (`exgentic_v2`, `tracelab`, `bailian_trace`, `mooncake_trace`, `h_cua_perf`, `agentic_code`, etc.).
- **Fail-fast capability validation:** Unsupported `(execution_mode, event_type)` or feature combinations fail validation by default unless `unsupported_events: skip` is explicitly set in `ExecutionTarget`, in which case skipped events are recorded in the report.

## Quick Start

```bash
cd gyms/global-router-gym
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e '.[test]'

# List bundled starter scenarios
.venv/bin/global-router-gym list-scenarios

# Validate a scenario against a target
.venv/bin/global-router-gym validate \
  scenarios/07_isp_multi_tenant_multi_region.yaml \
  --target targets/virtual_replay.example.yaml

# Run unit tests
.venv/bin/pytest
```
