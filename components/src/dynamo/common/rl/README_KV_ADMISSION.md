<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KV-Aware RL Session Admission Router (`dynamo.common.rl.kv_admission_router`)

This guide explains how to integrate `DynamoRLRayRouter` into Ray-based RL rollout frameworks (such as `verl` or custom multi-turn agentic rollout harnesses) with **zero core framework modifications** and **no external NATS/etcd services**.

## Overview

In multi-turn agentic RL (50+ turns/trajectory, 100K+ tokens/session, colocated train/infer sleep-wake cycles), `DynamoRLRayRouter` sits between the rollout harness and the inference worker pool (SGLang or vLLM):

1. **Turn-1 vs Turn-2..N separation**: Only brand-new (Turn-1) trajectories queue when workers are at KV capacity. Already-admitted sessions (Turn 2..N) bypass the queue and route directly to their affinity-pinned worker.
2. **Engine-KV-calibrated per-worker capacity (anti-siphoning)**: Polls each worker's Prometheus `/metrics` (`sglang:token_usage` / `sglang:mamba_usage` or `vllm:gpu_cache_usage_perc`), estimates the cluster-wide average KV footprint per active session `k_bar = sum(kv) / sum(active)`, and sets each worker's session limit directly from `floor(kv_target / max(k_bar, k_local))`.
3. **Colocate sleep / wake-up re-prefill protection**: Automatically freezes `k_bar` and holds Turn-1 admission during policy-update sleep and wake-up re-prefill bursts while letting in-flight Turn-2..N resumes pass immediately.
4. **In-process Dynamo `SelectionService`**: Uses `dynamo._core.SelectionService` for worker cataloging, hard session affinity, per-turn reservation tracking, and optional RadixTree prefix-overlap tie-breaking (gracefully falls back to pure-Python MPC if `dynamo._core` is unavailable).

---

## Integration Guide (3 Steps)

### Step 1: Load the Router via `router_config_path`

Point your RL rollout config to [`examples/dynamo_router.yaml`](examples/dynamo_router.yaml) (no changes needed to your core trainer or router loader):

```bash
# Example Hydra override (verl-compatible)
actor_rollout_ref.rollout.router_config_path=/path/to/examples/dynamo_router.yaml
actor_rollout_ref.rollout.max_num_seqs=128
```

Ensure the Dynamo Python source directory (or installed `ai-dynamo` package) is on `PYTHONPATH`:

```bash
export PYTHONPATH="/path/to/dynamo/components/src:${PYTHONPATH}"
```

Set your rollout harness's client concurrency high enough (e.g., `max_num_seqs * num_replicas`) so Dynamo—not a static client semaphore—controls admission dynamically.

### Step 2: Notify Session Completion (`release_session`)

Standard turn-level load-balancer hooks (`acquire_server` / `release_server`) only signal individual LLM turns, whereas a multi-turn agent keeps KV cache resident while executing external tools between turns.

Call `release_session(session_id)` once when a trajectory finishes or aborts (typically ~5 lines in your rollout task wrapper or session manager):

```python
try:
    result = await run_agent_trajectory(session_id=session_id, ...)
finally:
    # Fire-and-forget release so Dynamo frees the active slot immediately
    # and wakes the next queued Turn-1 trajectory.
    if hasattr(router_handle, "release_session"):
        router_handle.release_session.remote(session_id)
```

> **Fallback when `release_session` cannot be wired**: If your harness cannot emit explicit session-end notifications, reduce `session_idle_ttl_secs` (e.g., `90.0`–`120.0`) in `dynamo_router.yaml` so idle completed sessions are automatically reaped by the background poller.

### Step 3: Client Request Timeout for Queued Turn-1 Requests

Because queued Turn-1 requests wait inside `acquire_server()` until a worker has KV headroom (and may span a colocated policy-update sleep window), make sure your rollout client's per-request HTTP/API timeout (`api_timeout_s`) exceeds:

```
max_turn1_queue_wait + policy_update_sleep_duration + single_turn_generation_time
```

For long-horizon rollouts (e.g., 2–3 hour steps with ~30 min colocated `update_actor` sleep), setting `api_timeout_s: 10800.0` (3h) prevents spurious client timeouts.

---

## Key Configuration Parameters

| Parameter | Default | Description |
|---|---:|---|
| `kv_target` | `0.72` | Steady-state per-worker KV target (sweet spot is typically `0.68`–`0.75`). |
| `hard_block_kv` | `0.82` | Immediately pause Turn-1 admission to any worker whose live or lookahead KV exceeds this threshold. |
| `emergency_kv` | `0.88` | Emergency target clamp (`active * 0.85`) on severe KV spike or retraction. |
| `mamba_high_water` | `0.80` | State-pool guard for hybrid Attention + Mamba/GDN models (`sglang:mamba_usage`). |
| `max_sessions_per_worker` | `128` | Hard upper bound per worker; match to engine `max_num_seqs` / `max_running_requests`. |
| `use_selection_service` | `true` | Enable in-process Rust `dynamo._core.SelectionService`. Set `false` for pure-Python mode. |
| `use_kv_events` | `false` | Keep `false` to operate without NATS/etcd KV event streams (uses live `/metrics` instead). |
| `enable_prompt_overlap` | `false` | Set `true` to pass `prompt_ids` into Rust RadixTree `overlap_scores()` for long shared Turn-1 prefixes. |

---

## Verification & Unit Tests

Run the unit and live Rust `SelectionService` integration test suite (requires `pytest`; Rust integration test runs automatically when `dynamo._core` is installed and skips cleanly otherwise):

```bash
PYTHONPATH=components/src pytest -c /dev/null -v \
  components/src/dynamo/common/rl/tests/test_kv_admission_router.py
```

The test suite verifies:
- SGLang & vLLM Prometheus `/metrics` parsing (including `sglang:mamba_usage`);
- Even cold-start distribution and zero head-of-line blocking for Turn 2..N;
- Cancellation safety (no slot leaks when queued Turn-1 tasks are cancelled);
- Anti-siphoning Lookahead KV behavior when one worker's KV dips temporarily;
- Heavy-worker isolation without AIMD integral windup or transient `q=2..3` false backoffs;
- Colocated sleep & wake-up re-prefill `k_bar` freezing;
- Live in-process Rust `dynamo._core.SelectionService` integration.
