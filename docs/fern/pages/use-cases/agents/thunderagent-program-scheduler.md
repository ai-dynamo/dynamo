---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Schedule Agents with ThunderAgent
subtitle: Schedule whole agent runs, and pause idle ones at tool boundaries, to protect KV cache
---

By the end of this guide, the frontend schedules each agent session as one program. It pauses sessions that are waiting on tools when KV cache is under pressure, and resumes them when there is room.

<Note>
ThunderAgent is experimental. Dynamo includes a native plugin that ports the scheduler from the [ThunderAgent](https://arxiv.org/abs/2602.13692) paper (Kang et al., 2026). It runs inside the frontend and is enabled through router-policy YAML.
</Note>

![Agent sessions feed the ThunderAgent program scheduler in the frontend. Under KV cache pressure it defers the next turn of sessions waiting on tools and resumes them when there is room.](../../../assets/img/thunderagent-scheduling.svg)

## When to Use It

Agentic workloads (SWE-bench, browser-use, anything with a tool loop) make many short LLM calls separated by non-GPU work: `docker exec`, `pytest`, `curl`, waiting on a subagent. Between turns the agent's KV cache stays resident, holding blocks while doing nothing. A request-level router (vLLM's, SGLang's, Dynamo's stock `KvRouter`) sees each turn but not the agent behind it, which costs you two ways:

- **Cache-occupancy blowup.** With N agents at step K, the working set is `N × step_K_context`, most of it idle between turns. The engine evicts useful blocks under pressure or refuses admission, and every next turn pays a re-prefill tax.
- **No tool-boundary backpressure.** The router can't defer a hot session at a natural pause point — it can only cancel in-flight requests or queue them, both worse than waiting until the agent is between turns.

If your agents run few concurrent sessions, or KV cache is never under pressure, you do not need this. Start with [session affinity](session-affinity.md) and [priority](priority-scheduling.mdx).

## Native Frontend Plugin

To implement your own admission policy, see [Write an Admission Control Plugin](../../developer-guide/knowledge-base/modular-components/router/custom-admission-control.md).

Use this path for aggregated serving through `dynamo.frontend`. It requires a Dynamo build that includes the `thunderagent` builtin plugin; older wheels and images do not recognize that type. The plugin is included in the builtin catalog without a separate ThunderAgent build feature. Admission behavior remains unchanged until the plugin is selected in YAML.

Custom catalogs that already register `thunderagent` must remove that registration; duplicate type names fail startup.

Save the following as `thunderagent.yaml`:

```yaml
request_classifier:
  type: thunderagent
worker_selection:
  aggregated: thunderagent
```

Start the frontend against your existing aggregated workers, using the same discovery configuration as the workers:

```bash
python3 -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config thunderagent.yaml \
  --router-session-affinity-ttl-secs 1800 \
  --router-session-affinity-mode soft
```

Send a stable `X-Dynamo-Session-ID` on every turn of an agent's reasoning and tool-use chain. Dynamo also accepts the [native agent headers](session-ids.mdx#native-agent-headers). Requests without session context pass through admission unchanged. At the end of a session, a dedicated minimal request with `X-Dynamo-Session-Final: true` releases the retained program state; otherwise idle retention expires it.

Select both plugin roles. The classifier records each session request and owns the program table. The router's policy queue keeps the waiting turns, one lane per session, and asks the plugin's dispatch gate before each turn leaves the queue: a turn of an admitted program goes at once with its program's worker as the preferred target; a turn of a paused or new program goes when a worker/rank has room for the program, and is held in its own lane otherwise. A held turn blocks only its session. The worker selector honors the target if it is eligible, falling back to the least-loaded eligible candidate otherwise. Soft session affinity allows this repacking; hard affinity would constrain the request before the selector can move it. The `Sent` event records the worker actually selected.

![A request with a session ID reaches the ThunderAgent classifier, which records it into the Dynamo policy queue, one lane per session. Before each turn leaves the queue, the ThunderAgent dispatch gate says go, with a preferred worker, or hold. The worker selector then picks a worker. The aggregated worker sends progress and lifecycle events back to the classifier.](../../../assets/img/thunderagent-request-flow.svg)

The gate uses each worker/rank's published GPU KV-block capacity and a logical token estimate from active and retained programs. Each completed turn settles the ledger: a program whose rank is over the pause threshold is paused, smallest first, down to the pause target, and paused programs that fit under the resume ceiling are resumed and wake the queue. There is no background tick: the queue is rechecked when a turn ends, when a worker's capacity changes, when an idle program's retention expires, and when a held turn reaches its forced-dispatch time. A program past its retention stops counting toward room at once and leaves the ledger at the next dispatch or turn end. This estimate is not physical KV occupancy and does not deduplicate shared prefixes or include host/offload capacity. Running generation is allowed to finish.

### Native Plugin Parameters

Set admission parameters under `request_classifier.parameters`. Leave worker-selection parameters empty. Unknown parameter names and invalid values fail startup.

| Parameter | Default | Meaning |
|---|---|---|
| `pause_threshold` | `0.95` | Per-worker usage fraction that starts pausing programs. |
| `pause_target` | `0.80` | Usage fraction the pause cycle drains toward. |
| `resume_hysteresis` | `0.10` | Headroom below the pause threshold required for normal resume. |
| `resume_timeout_seconds` | `1800` | Longest a queued turn is held for room before it is dispatched anyway, onto its pin or the rank with the most room. This does not reject the request. |
| `session_retention_seconds` | `1800` | Retention period for an idle, continuing program. |
| `non_tool_retention_seconds` | Unset | Optional shorter retention after a native single-choice chat reply ends with `stop`. Set a positive value at most `session_retention_seconds`. |
| `acting_token_weight` | `1` | Capacity weight while the agent is doing tool work. |
| `acting_decay_tau_seconds` | `1` | Acting-token decay half-life used for forced-dispatch placement. |
| `buffer_per_program` | `100` | Token headroom reserved for each active program. |
| `max_tracked_requests` | `10000` | Independent limits on tracked requests and retained programs. Requests fail classification at the request limit. At the program limit a new session evicts the idle program that has been acting longest, or runs untracked when every program is busy. |
| `class_aware` | `false` | Rank programs by the policy class of their latest turn. Pauses take lower classes first, and a held turn of a higher class may pause idle programs of lower classes on one worker until it fits. Programs mid-turn are not paused. |

Set `non_tool_retention_seconds` for workloads where users usually wait longer than tools before sending another turn. At the shorter deadline, a confirmed `stop` lets the gate reclaim the idle program's logical reservation. Other reply outcomes and replies with no confirmed finish reason at that check use the regular retention deadline. If both retention periods are equal, the regular deadline applies. A program with a queued or in-flight turn is ineligible for idle expiration.

The default hold timeout permits waits of roughly 30 minutes under pressure. Set client deadlines to match the workload's acceptable wait. A held turn still spends its policy class's waiting budget: a class with controlled delay rejects it at its due time. By default the gate does not know about classes, so give agentic traffic a class without a budget or with one longer than the hold timeout. Router policy classes and queues still apply to every turn; the gate only decides when a queued turn may leave.

With `class_aware: true`, a class ranks by its position in `policy_classes`, first highest. This is the one place where the order of the list matters; deficit round robin does not prefer a class by its position. When no worker has room for the first turn of a new or paused program, the gate looks for a worker where pausing idle programs of lower classes makes room. If it finds one, the turn goes there and the gate pauses those programs, lowest class first and smallest first, until the turn fits. Programs of the same or a higher class keep their seats, and so do programs mid-turn and programs on other workers than a pinned turn's pin. A paused program with a turn waiting resumes only through the gate, which makes room for the larger of its retained context and that turn's input. A higher class with a short controlled-delay budget can then get a seat before its deadline. Controlled delay still rejects a turn that finds no seat by then. The same order applies when a worker crosses `pause_threshold`: lower classes are paused first, then the smallest program within a class. A turn that the router admits without asking the gate counts as the first class, so it is never paused for a class.

Program state is local to each frontend's router instance. This is not a cluster-wide admission budget; keep a session's turns on the same frontend when using multiple replicas. The native plugin has been exercised with aggregated vLLM workers. Standalone EPP and disaggregated deployment guidance are outside this example.

The native plugin's classifier and worker selector register together in Dynamo's builtin catalog. It does not expose the Python prototype's soft-demotion controls, priority boosts, host-cache budget, or separate status endpoints described in [ThunderAgent Python Router](thunderagent-python-router.md).

### Native Plugin Logs

The plugin logs its hold timeout, tracking limit, and `class_aware` setting at INFO when admission is enabled.

To see ledger changes, enable DEBUG for the `thunderagent` log target before starting the frontend:

```bash
export DYN_LOG='info,thunderagent=debug'
```

Each lifecycle event that changes the ledger reports counts of active, paused, and marked-for-pause programs, turns in flight, and tracked requests. Events that change nothing are silent. With `class_aware: true`, a turn that pauses lower-class programs to take a seat logs `ThunderAgent paused lower-class programs for a higher-class turn`, with the turn's request ID and class rank, the worker, and the number of programs paused. A pause past `pause_threshold` does not log this line. Log snapshots use stored counts without scanning programs or requests, and log emission happens after releasing the ledger lock.

## Python Router Prototype

An older standalone Python implementation, `dynamo.thunderagent_router`, schedules with the same idea but runs as its own router service with different flags and observability endpoints. Use the native plugin above for new deployments. See [ThunderAgent Python Router](thunderagent-python-router.md) for the prototype.

## Next

- [Maintain session affinity](session-affinity.md) explains the soft affinity mode this plugin relies on.
- [Write an admission control plugin](../../developer-guide/knowledge-base/modular-components/router/custom-admission-control.md) shows how to build your own policy.
