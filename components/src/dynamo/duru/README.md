<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Duru fairness plugin

Duru runs fairness accounting and admission policy in Dynamo's Rust router. It
reuses the native ThunderAgent reservation ledger for program capacity, placement,
and pause/resume transitions.

Requests pass through the Dynamo frontend and Rust router to a vLLM worker.
The router uses the agent's prompt history, returned token count, and offline
calibration to update the fairness scores used for admission and worker
scheduling. Workers report accepted steps for diagnostics and lifecycle tracking.

## Configuration

Use a source build with the builtin `duru` classifier.
The current local socket transport does not support a cross-node or disaggregated
accounting session.

Create a fresh private directory with mode `0700`, and give the frontend and every
worker the same `DURU_IPC_DIR`. Each worker needs its own `DURU_WORK_DIR`; every
worker shares the logical `DURU_SCORES` channel configured below. These names
identify Unix sockets.

Save a router-policy YAML file, replacing the paths and `runtime_contract` with
the measured deployment's values:

```yaml
policy_classes:
  - name: default
    queue_policy: fcfs
    quantum: 1
request_classifier:
  type: duru
  parameters:
    alpha: 1.0
    thunderagent:
      buffer_per_program: 100
      pause_threshold: 0.95
      pause_target: 0.80
      resume_hysteresis: 0.10
    accounting:
      ipc_dir: /local/duru-ipc
      ledgers:
        - /local/worker-0/compact-work.jsonl
      scores: /local/duru-scores
      calibration: /local/calibration.json
      runtime_contract:
        model: your-model
      capacity: 1
      dispatch_ack_timeout_seconds: 5.0
worker_selection:
  aggregated: thunderagent
```

Start the frontend with that policy file and start each aggregated worker with the
same discovery configuration. For the single worker in the example YAML, use the
following commands in separate shells. Set `MODEL_PATH` to the model used for
calibration and export the same private `DURU_IPC_DIR` in both shells.

```bash
python3 -m dynamo.frontend --router-mode kv --router-policy-config duru.yaml \
  --router-session-affinity-ttl-secs 1800 --router-session-affinity-mode soft
```

```bash
DURU_ACCOUNTING_TRANSPORT=memory DURU_SCORES=/local/duru-scores \
DURU_WORK_DIR=/local/worker-0 \
python3 -m dynamo.vllm --model "$MODEL_PATH" \
  --scheduler-cls dynamo.duru.worker.DuruScheduler
```

For each additional replica, set a distinct `DURU_WORK_DIR` and add
`<DURU_WORK_DIR>/compact-work.jsonl` to `accounting.ledgers`. In memory mode
this path names the worker's event channel. The worker registers the model with
Dynamo discovery. Send requests through the frontend so the backend can bind
the router's request ID before vLLM rewrites it.

Set `accounting.capacity` to the number of aggregated workers that can each
accept and serve a full request. For example, two workers that each use TP=2 and PP=2 give a capacity
of 2 on eight GPUs. The accounting runtime takes this count from configuration.
Each participating vLLM scheduler needs a distinct ledger channel. For data
parallelism, count each independently routable DP rank and give its scheduler
a separate `DURU_WORK_DIR`; the worker adapter uses the directory as supplied.
Calibrate one worker with the same parallel layout used for serving and supply
its measured runtime contract. See [calibration](calibration/README.md).

Use FCFS or WSPT classes for score ordering. Explicit deadlines, strict-priority
tiers, and class budgets retain their existing precedence. EDF classes keep their
deadline order and ignore Duru queue scores.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | `1.0` | Allow a pending request's soft reservation exception when its fresh score reaches this threshold. `null` disables exceptions. |
| `thunderagent` | Native defaults | Reservation-ledger settings. Duru disables timeout-forced admission and reasoning-phase pressure marking. |
| `accounting.score_wait_timeout_seconds` | `30` | Bound the wait for a fresh accounting snapshot. The timer starts at the first request or healthy snapshot. Fresh snapshots reset it. On expiry, waiting and new requests receive HTTP 503 until the accounting service is restarted. |
| `accounting.dispatch_ack_timeout_seconds` | Disabled | Log a per-request warning when delivery is uncertain and the acknowledgement is late. |
| `accounting.record_events` | Disabled | Create a validation JSONL trace containing observations, snapshots, and a `stream_end` record with completion status. The destination must not already exist. |
| `accounting.record_snapshot_interval_seconds` | `0` | Minimum interval between audit snapshots∂ |

## Accounting and lifecycle

**Fairness score.** A group’s score is `U = E/W`. Its entitlement `E` grows at
`min(k, G/N)`, where `G` is worker capacity, `N` is the number of groups with
outstanding requests, and `k` is the number of distinct agents in the group
with an outstanding request. Queue time counts. Overlapping calls from one
agent count once, and tool gaps earn no entitlement.

**Standalone work.** At arrival, Duru matches the prompt against that agent’s
completed turns for the same model, adapter, and cache namespace, including
tokens returned before cancellation. The first returned token charges calibrated
prefill for the uncached suffix. Each later token adds one decode step. A call
that returns no tokens adds no work. Duru uses this logical history regardless
of shared GPU cache state.

An agent starts cold. After **30 idle minutes** from its last outstanding call’s
completion, its next call starts cold again across all namespaces. Child calls
do not refresh the parent’s history. Later turns can reuse the new prefix, and
the group keeps its accumulated `E` and `W`.

**Accounting records.** Before the first measured work, Duru estimates the next
five solo iterations. Admission exceptions require a valid score from a snapshot
at most two seconds old.

**Session lifecycle.** Use the same session ID for all of an agent’s LLM calls.
If `main` starts a child called `search`, open `main` with its first LLM call.
Then send `search`’s call to that frontend with `main` as its parent. A call
without a session ID gets its own one-call session.

Send `session_final` when that agent is done. It cancels any remaining calls
for that agent and returns once the router has recorded their outcomes. It
generates no tokens and can be retried. If delivery was uncertain, Duru keeps
the request ID for a late worker report. Once the whole group has closed,
using the same session ID starts a new agent.

**Recovery and shutdown.** Missing or stale scores hold admission. Accounting
failure returns HTTP 503 to queued and new requests. Dispatched work can drain
and session cleanup remains available. Restart accounting with fresh channels
after a failure or worker restart. On shutdown, drain requests and close worker
feeds first. The frontend waits up to five seconds for their `stream_end`
records.

## Implementation and tests

| Component | Responsibility |
|---|---|
| [Rust Duru module](../../../../lib/router/plugins/builtin/src/duru/) | Typed observations, calibration planning and measurement, ordered E/W accounting, snapshots, classifier, and alpha eligibility. |
| [Native ThunderAgent](../../../../lib/router/plugins/builtin/src/thunderagent/) | Program reservations, capacity estimates, placement, and lifecycle transitions. |
| [worker.py](worker.py) | Forward vLLM scheduler callbacks to the native engine bindings. |
| [Rust worker support](../../../../lib/router/plugins/builtin/src/duru/worker.rs) | Bounded event publication, ordered clock updates, and immutable score snapshots. |
| [Engine bindings](../../../../lib/bindings/python/rust/duru.rs) | Queue ranking and accepted-work capture through the vLLM callback wrapper. |
| [calibration/](calibration/README.md) | Offline measurement and artifact construction. |

Focused tests cover accounting, IPC, admission, calibration, and engine callbacks.
Build the current runtime bindings before running the engine-adapter tests:

```bash
cargo test -p dynamo-router-policies --lib duru::
cargo test -p dynamo-router-policies --test duru_gate --test duru_protocol
cargo test -p dynamo-admission --lib session_control_waits
cargo test -p dynamo-router-host --lib -- control_stream classifier_unavailable
python3 -m pytest components/src/dynamo/duru/tests
```

See the [Duru proposal](https://github.com/ai-dynamo/dynamo/issues/19503) for the
design discussion and implementation plan.

## Citation

If you use Duru in your research, please cite *Towards Fair Resource Sharing in
Agentic LLM Serving* (2026). [Paper](https://arxiv.org/abs/2611.23558v1) ·
[BibTeX citation](https://arxiv.org/bibtex/2611.23558)
