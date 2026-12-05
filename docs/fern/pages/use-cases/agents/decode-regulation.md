---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Decode Regulation
subtitle: Keep interactive requests on deadline while agentic workloads load the same vLLM workers
---

> [!NOTE]
> Decode regulation is available for vLLM workers only and is off by default. Its environment variables, defaults and metric names may change in future releases.

Decode regulation is an opt-in vLLM scheduler policy. While agentic workloads and interactive users share a worker, it defers some agent decodes by one step at a time so that each step finishes fast enough for interactive requests to meet an end-to-end deadline. Deferred requests keep their KV cache and their place in the running batch. When the batch already fits the deadline, the policy does nothing.

Regulation is by priority, not by workload type: any traffic below the interactive priority is regulated the same way, whether it comes from agents, batch jobs or offline evaluation.

The policy builds on published work: per-step admission of extra decodes against a step-time predictor within a slack budget, with a progress guarantee for every request ([TAPER](https://arxiv.org/abs/2605.06914), [HyGen](https://arxiv.org/abs/2501.14808)), and a target computed from each real-time request's remaining deadline ([BROS](https://arxiv.org/abs/2504.09590)).

## The Problem

Agentic workloads, such as coding, research and browsing agents, keep many long-context sessions in the decode batch at once, and agent frameworks add subagents on top. Each decode step reads every running request's KV cache, so step time grows with the number of running requests and their total context. An interactive request that joins this batch gets its first token on time but then waits for every step:

- In an overload test with 32–36 Claude Code agents on MiniMax-M2.7 with stock vLLM, about 90% of interactive requests missed a deadline of 3× the unloaded inter-token latency, and nearly all of them had an on-time first token. Their median inter-token latency was 28–32 ms against an 18.48 ms budget.
- Request priority does not help. Router and engine priority order requests that are waiting; they do not change which running requests decode in a step. See [Prioritize Requests](priority-scheduling.mdx).

## How It Works

Every scheduler step, over the running requests in the decode phase:

1. **Classify.** Requests with priority at or above `DYN_DECODE_REGULATION_PRIORITY_MIN` are interactive and are never deferred. Every other request is regulated. The scheduler reads the priority and agent session ID that Dynamo passes to vLLM with every request, so classification works the same with Dynamo's tokenizer, `--use-vllm-tokenizer` and token-in, token-out requests.
2. **Set the step target.** With `DYN_DECODE_REGULATION_DEADLINE` set, each interactive request gets the per-token time it can still afford:

   ```text
   tau = margin × (arrival + ttft_ms + per_token_ms × max_tokens − now) / (max_tokens − generated)
   ```

   The step target is the smallest `tau` among running interactive requests. A request already past its deadline, or sent without `max_tokens`, gets the fixed `DYN_DECODE_REGULATION_TAU_INTERACTIVE_MS` instead: protecting a late request harder cannot bring it back on time, and would hold back every regulated request until it finishes. Without `DYN_DECODE_REGULATION_DEADLINE`, every interactive request gets the fixed target.
3. **Predict step time** as `bias × (a + b × n + c × L)`, where `n` is the number of decodes in the step and `L` their total context in tokens. `a, b, c` come from `DYN_DECODE_REGULATION_COEFFS`; `bias` tracks the ratio of measured to predicted time on decode-only steps.
4. **Choose decodes.** If no interactive request is decoding, or every running decode fits the target, all of them run. Otherwise interactive requests run, plus any regulated request that has gone `K − 1` steps without decoding, whether regulation deferred it or vLLM left it out of the step. The remaining regulated requests are added longest-deferred first, then smallest context first, while the predicted step stays within the target. The rest skip this step.
5. **Fail open.** If `bias` stays pinned at its 0.5 or 2.0 limit for `DYN_DECODE_REGULATION_FAILSAFE_STEPS` decode-only steps, the coefficients do not fit this deployment. Regulation turns off and the worker schedules like stock vLLM until it restarts.

```mermaid
flowchart LR
    A[Running decodes] --> B{Interactive request decoding, and batch over target?}
    B -->|No| C[All decode]
    B -->|Yes| D[Interactive and forced requests decode]
    D --> E[Add regulated requests while the step fits]
    E --> F[Others skip one step]
```

Because the target comes from each request's remaining deadline, a request with time to spare protects less than one that is behind. Taking the deadline at `max_tokens` keeps it valid for any shorter reply. With a very large `max_tokens`, the target approaches `margin × per_token_ms`.

A skip is one step long. vLLM's own scheduling loop passes over the request for that step; the request stays in the running set, so preemption, the running-request cap and the KV cache work as they do without regulation.

## Enable Decode Regulation

Interactive requests are identified by priority. Clients send `nvext.agent_hints.priority`, or the `x-dynamo-request-priority` header:

```json
{
    "model": "MiniMaxAI/MiniMax-M2.7",
    "messages": [
        { "role": "user", "content": "Explain the difference between a mutex and a semaphore." }
    ],
    "max_tokens": 256,
    "nvext": {
        "agent_hints": {
            "priority": 1
        }
    }
}
```

Agent and other background traffic sends no priority, or a lower one. Set `max_tokens` on interactive requests: the deadline is computed from it.

Start each vLLM worker with regulation enabled. The deadline below allows 500 ms to the first token and 18.48 ms per output token after it:

```bash
export DYN_DECODE_REGULATION_MODE=class_blind
export DYN_DECODE_REGULATION_PRIORITY_MIN=1
export DYN_DECODE_REGULATION_DEADLINE=500,18.48
export DYN_DECODE_REGULATION_COEFFS=6.4013,0.227066,0.000016055   # fit for your deployment
python3 -m dynamo.vllm --model MiniMaxAI/MiniMax-M2.7 --tensor-parallel-size 4
```

Setting `DYN_DECODE_REGULATION_MODE` selects Dynamo's `DecodeRegulationScheduler`. Do not also pass a different `--scheduler-cls`; the worker refuses to start with both.

Choose the deadline from the unloaded latency of the model on your hardware. A per-token budget of about 3× the unloaded inter-token latency leaves regulated requests room to decode; a budget close to the unloaded latency forces regulation on almost every step.

## Calibrate the Step-Time Model

The coefficients above were fitted for MiniMax-M2.7 with tensor parallelism 4 and an FP8 KV cache on H200. Fit your own for any other model, GPU or parallelism:

1. Run the worker in observe mode with a trace under representative load. Observe mode makes every decision but skips nothing:

   ```bash
   export DYN_DECODE_REGULATION_MODE=observe
   export DYN_DECODE_REGULATION_PRIORITY_MIN=1
   export DYN_DECODE_REGULATION_TRACE=/tmp/decode-regulation-trace.jsonl
   rm -f "$DYN_DECODE_REGULATION_TRACE"  # the trace appends; start each calibration fresh
   ```

   The fail-open guard doesn't act in observe mode, so the trace keeps recording even when the current coefficients are far off.

2. Fit the coefficients from the trace:

   ```bash
   python3 -m dynamo.vllm.decode_regulation_fit /tmp/decode-regulation-trace.jsonl*
   ```

   The tool reports the fit error by batch size, then prints an `export DYN_DECODE_REGULATION_COEFFS=a,b,c` line to use.

Observe mode is also a way to see what regulation would do before enabling it: its log lines and metrics report the steps it would engage and the decodes it would skip.

After enabling regulation, check the `step_time_bias` metric. Values near 1.0 mean the coefficients fit. The bias corrects errors up to 2× either way; persistent values near 0.5 or 2.0 mean the coefficients need refitting, and the fail-open guard will turn regulation off.

## Configuration

Set these on the vLLM worker.

| Environment variable | Default | Description |
|---|---|---|
| `DYN_DECODE_REGULATION_MODE` | `off` | `off`, `observe` (decide and report, never skip) or `class_blind` (regulate). Boolean values also work: `true` means `class_blind` and `false` means `off`. |
| `DYN_DECODE_REGULATION_PRIORITY_MIN` | unset | Requests with priority at or above this value are interactive. Unset: a request is interactive unless it carries an agent session ID that does not start with `DYN_DECODE_REGULATION_INTERACTIVE_PREFIX`. |
| `DYN_DECODE_REGULATION_INTERACTIVE_PREFIX` | `interactive-` | Agent session IDs with this prefix are interactive. Used only when `DYN_DECODE_REGULATION_PRIORITY_MIN` is unset. |
| `DYN_DECODE_REGULATION_DEADLINE` | unset | `ttft_ms,per_token_ms` of the interactive end-to-end deadline. Unset: the fixed per-token target below. |
| `DYN_DECODE_REGULATION_SLACK_MARGIN` | `0.9` | Share of the remaining deadline the target plans on, above 0 and at most 1. Lower values protect more. |
| `DYN_DECODE_REGULATION_TAU_INTERACTIVE_MS` | `18.48` | Fixed per-token target, used when `DYN_DECODE_REGULATION_DEADLINE` is unset. |
| `DYN_DECODE_REGULATION_K` | `4` | A regulated request that has gone `K − 1` steps without decoding is never deferred. |
| `DYN_DECODE_REGULATION_RHO` | `0.8` | Share of the remaining step budget that regulated requests may fill, from 0 to 1. |
| `DYN_DECODE_REGULATION_COEFFS` | MiniMax-M2.7, TP4, H200 | `a,b,c` of the step-time model, in ms, with `L` in tokens. The worker logs a warning at startup while this is unset. |
| `DYN_DECODE_REGULATION_PREFILL_COEFFS` | `0,0` | `q,p`: a step that also carries `P` prefill tokens takes `q + p × P` ms longer. |
| `DYN_DECODE_REGULATION_MAX_OPP_CTX` | `0` | Cap, in tokens, on the total context of regulated requests added to a step. `0`: no cap. |
| `DYN_DECODE_REGULATION_FAILSAFE_STEPS` | `200` | Decode-only steps with the bias at its limit before regulation turns off. `0` disables the guard. Not applied in observe mode. |
| `DYN_DECODE_REGULATION_TRACE` | unset | Path for a per-step JSONL trace. With data parallelism, rank `r` above 0 writes `<path>.dp<r>`. |
| `DYN_DECODE_REGULATION_LOG_S` | `10` | Seconds between summary log lines. |

Regulation turns itself off, with a warning, when the worker uses pipeline parallelism or speculative decoding, or when the installed vLLM no longer has the scheduler internals it relies on. The worker then serves with stock vLLM scheduling.

## Observability

At startup the worker logs the active settings:

```text
decode_regulation mode=class_blind coeffs=(6.4013, 0.227066, 1.6055e-05) tau=18.48 ms rho=0.80 K=4 guard=0 deadline=(500.0, 18.48) margin=0.90
```

Every `DYN_DECODE_REGULATION_LOG_S` seconds it logs a summary of the interval:

```text
decode_regulation steps=1830 interactive=2410 regulated=61200 engaged=1090 skipped=11800 skip_share=21.4% forced=420 max_skip_run=3 pred_err_p50=2.6% bias=1.041 decide_p50/p99=88/190us
```

- `steps`, `engaged`: scheduler steps, and steps where the batch did not fit the target.
- `interactive`, `regulated`: decode request-steps of each class.
- `skipped`, `skip_share`: regulated request-steps deferred, and their share of regulated request-steps in engaged steps.
- `forced`, `max_skip_run`: request-steps run because of the `K` bound, and the longest run of consecutive skips.
- `pred_err_p50`, `bias`: median step-time prediction error and the current bias.
- `decide_p50/p99`: time spent choosing the step's decodes.

The line ends with `DISABLED` after the fail-open guard trips, and the worker logs a warning naming the bias.

The worker's `/metrics` endpoint exposes the same counts, labeled by `model` and `dp_rank`. Set `DYN_SYSTEM_PORT` to enable the endpoint.

| Metric | Type | Description |
|---|---|---|
| `dynamo_component_decode_regulation_steps_total` | counter | Scheduler steps evaluated. |
| `dynamo_component_decode_regulation_engaged_steps_total` | counter | Steps where the batch did not fit the target. |
| `dynamo_component_decode_regulation_interactive_total` | counter | Interactive decode request-steps. |
| `dynamo_component_decode_regulation_regulated_total` | counter | Regulated decode request-steps. |
| `dynamo_component_decode_regulation_skipped_total` | counter | Regulated request-steps deferred. |
| `dynamo_component_decode_regulation_forced_total` | counter | Request-steps run because of the `K` bound. |
| `dynamo_component_decode_regulation_decision_seconds_total` | counter | Time spent choosing decodes. |
| `dynamo_component_decode_regulation_enabled` | gauge | `1` while regulating, `0` after the fail-open guard trips. |
| `dynamo_component_decode_regulation_step_time_bias` | gauge | Measured over predicted step time. |

`skipped_total / regulated_total` is the share of regulated decode work deferred. `engaged_steps_total / steps_total` is how often the worker ran over the target.

## Measured Effect

Measured so far with coding agents only. MiniMax-M2.7 on 4 H200 GPUs with NVLink (tensor parallelism 4, FP8 KV cache), vLLM 0.34.0 with async scheduling, Claude Code 2.1.336 agents on SWE-bench Verified tasks, and one interactive request every 2 s on average with `max_tokens` 64 and Dynamo priority 1. Deadline: 500 ms plus 18.48 ms per token after the first. Regulation used `DYN_DECODE_REGULATION_MODE=class_blind`, `DYN_DECODE_REGULATION_PRIORITY_MIN=1`, `DYN_DECODE_REGULATION_DEADLINE=500,18.48` and the defaults for every other setting.

Each value is the mean over three runs (two for priority scheduling at 24 and 28 agents), with the range in parentheses. Tasks per hour is measured until 80% of the tasks finish.

At normal load, with 24 or 28 agents on 64 tasks:

| Agents | Configuration | Interactive requests on deadline | Agent tasks per hour | Agent task time, p90 | Tasks solved |
|---|---|---|---|---|---|
| 24 | Stock vLLM | 55% (45–67%) | 248 (236–266) | 8.1 min (7.1–9.1) | 48.3 of 64 |
| 24 | vLLM `--scheduling-policy priority` | 65% (64–67%) | 249 (237–261) | 7.4 min (6.2–8.5) | 47.0 of 64 |
| 24 | Decode regulation | 95% (95–96%) | 252 (223–280) | 7.4 min (6.4–8.5) | 45.7 of 64 |
| 28 | Stock vLLM | 52% (41–67%) | 290 (278–311) | 7.5 min (7.0–8.1) | 48.0 of 64 |
| 28 | vLLM `--scheduling-policy priority` | 38% (26–50%) | 265 (241–288) | 8.5 min (7.7–9.3) | 48.5 of 64 |
| 28 | Decode regulation | 91% (90–92%) | 269 (250–283) | 8.7 min (7.7–9.7) | 47.0 of 64 |

Regulation deferred 4–5% of agent decode steps at 24 agents and cost no measurable agent throughput. At 28 agents it deferred 10–13% and cost 7% of agent throughput on average (from 12% to none across the three runs), against an 11% spread in tasks per hour between identical stock runs.

The overload test ran 32 or 36 agents on 96 tasks, so the agents stay busy for the whole measurement. Here stock vLLM keeps fewer than one interactive request in ten on deadline; a deployment would normally scale out before reaching this point.

| Agents | Configuration | Interactive requests on deadline | Agent tasks per hour | Agent task time, p90 | Tasks solved |
|---|---|---|---|---|---|
| 32 | Stock vLLM | 10% (4–16%) | 293 (273–313) | 10.2 min (8.0–12.5) | 64.7 of 96 |
| 32 | vLLM `--scheduling-policy priority` | 8% (5–10%) | 260 (250–279) | 10.2 min (9.3–11.9) | 68.3 of 96 |
| 32 | Decode regulation | 88% (86–90%) | 250 (229–278) | 12.0 min (11.0–13.6) | 65.3 of 96 |
| 36 | Stock vLLM | 9% (6–15%) | 295 (280–320) | 9.7 min (8.6–10.6) | 66.3 of 96 |
| 36 | vLLM `--scheduling-policy priority` | 9% (8–10%) | 284 (278–293) | 10.3 min (10.0–10.5) | 66.3 of 96 |
| 36 | Decode regulation | 83% (78–88%) | 244 (229–270) | 14.1 min (11.7–15.4) | 62.7 of 96 |

Regulation kept more than four in five interactive requests on deadline. Once the worker is past capacity, that takes decode time from the agents: regulation deferred 15–22% of agent decode steps and cost 15% and 17% of agent throughput at 32 and 36 agents, against a 12–13% spread between identical stock runs, or 4% and 14% against priority scheduling. Without regulation, the way to protect interactive requests at this load is another replica.

Tasks solved per run stayed within run-to-run variation at every load, but regulation solved fewer than stock in most paired runs, so these runs do not rule out a small effect. Some tasks did not run in any configuration, because their task images could not be unpacked under rootless Podman.

Two choices matter for the agents' cost. A fixed per-token target (`DYN_DECODE_REGULATION_DEADLINE` unset) protects every step as if an interactive request were about to miss: in an earlier version it reached 97% on deadline but cut agent throughput to 173 tasks per hour, with a 14.0 min task p90. An earlier version that also regulated agents while no interactive request was running deferred 20% of agent decode steps instead of about 4%.

### Tuning

The defaults leave headroom against step-time variation, and that headroom is what keeps interactive requests on deadline. In the overload test at 36 agents:

- `DYN_DECODE_REGULATION_SLACK_MARGIN=1.0` with `DYN_DECODE_REGULATION_RHO=1.0` planned each step on the full remaining budget. Interactive requests on deadline fell to 25–29% over two runs, and agent throughput stayed within the range of the defaults.
- `DYN_DECODE_REGULATION_K=2`, which never defers a request two steps in a row, brought agent task p90 to 10.5 min, close to stock, with 73% of interactive requests on deadline and no change in throughput, in one run.

Keep the defaults to protect interactive requests. Lower `K` when worst-case agent task time matters more than interactive attainment.

## Limitations

- The in-process vLLM worker only. The vLLM sidecar (`vllm-rs`), SGLang and TensorRT-LLM need their own adapters.
- One deadline per worker. Requests cannot set their own deadline.
- Not supported with pipeline parallelism or speculative decoding.
- The decision runs in Python on every step. It costs about 1.3 µs per running request, under 1% of step time on the reference deployment.

## Related Pages

- [Prioritize Requests](priority-scheduling.mdx)
- [Agent Hints](../../developer-guide/additional-resources/nvidia-request-extensions-nvext.md#agent-hints)
- [Identify Agent Sessions](session-ids.mdx)
- [Schedule Agents with ThunderAgent](thunderagent-program-scheduler.md)
