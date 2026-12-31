<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scheduling agent sessions with Dynamo

This example serves several customer tiers on one deployment. You write what each tier is promised, and a router plugin, the session scheduler, decides who runs now, who waits, and who is told the system is full.

It also shows how to use Dynamo as a framework for problems like this. The scheduler is one plugin on an interface that you can build on too.

> [!WARNING]
> **Experimental.** The plugin interface, the policy keys, the metrics and the log fields can change between builds.

**It needs a KV pool that all prefill workers share,** such as Mooncake. Without one, use another scheduler.

| You want to | Read |
| --- | --- |
| See it run in a few minutes, with no GPU | [Quickstart](docs/quickstart.md) |
| Understand how it decides | [How it works](docs/how-it-works.md) |
| Deploy it on a cluster | [Deployment](docs/deployment.md) |
| Connect a gateway or a client | [Headers and hints](docs/client-contract.md) |
| Look up or tune a setting | [Configuration](docs/configuration.md) |
| Read its metrics, dashboard and logs | [Monitoring](docs/monitoring.md) |
| Compare it with Dynamo's other schedulers, and see what each user got | [Compare schedulers](docs/compare-schedulers.md) |
| Find out what is wrong | [Troubleshooting](docs/troubleshooting.md) |
| Build a scheduler of your own | [The plugin surface](docs/plugin-surface.md) |
| Change this scheduler | The rest of this page, then [`DESIGN.md`](../../lib/router/plugins/session-scheduler/DESIGN.md) |

## The problems

A shared pool serves many tenants, and sometimes there is not enough of it. Then somebody has to answer four questions:

| Question | Why it is hard for agent sessions |
| --- | --- |
| Who gets served when not everybody fits? | A session is many requests over a long time. Letting everybody in makes everybody late. |
| How do you keep a promise to a tier? | The promise is about each turn's first token and its pace, but the decision is made when the session comes in. |
| What is fair within a tier? | A session with twenty subagents should not get twenty times the service. Somebody who has been served should not keep others out for ever. |
| What gives way? | Best-effort work should fill the room the promised tiers leave, and hand it back when they need it. |

The answers depend on what you sell, so they do not belong inside the router.

## What Dynamo gives you

A plugin linked into Dynamo's router can see each request, its session, the worker pools and the engines' work. It can order, hold, admit or refuse requests, and pick their workers. Dynamo keeps the parts every scheduler needs: discovery, KV-aware routing, queues, the transfer between prefill and decode, retries and metrics.

[The plugin surface](docs/plugin-surface.md) lists what a plugin can see and do, what else each part is good for, and how to write a small plugin of your own.

## The session scheduler is one solution

The session scheduler is a complete solution on that surface, and a worked example of using it. It answers the four questions like this:

| Question | Its answer |
| --- | --- |
| Who gets served? | It gives seats to families: a session and its subagents. A family without a seat waits, or gets a plain HTTP 429. |
| How is a promise kept? | A new seat must fit the KV and the forecast of first-token time and decode pace, on top of the promises already made. |
| What is fair? | Every limit counts families. In a tier that does not fit, families take turns at safe stopping points. |
| What gives way? | The class without a goal, by as much as the promised classes need. Decode workers can be set aside for it while there is room. |

## What it promises

You write the promises in the policy file, per tier. The names and the number of tiers are yours; `gold`, `silver` and `bronze` are only the example.

| Promise | Key | When it holds |
| --- | --- | --- |
| A share of the tier's turns meets the time to first token (TTFT) and inter-token latency (ITL) targets | `on_time`, with `slo_ttft_ms` and `slo_itl_ms` of the policy class | For families that were let in, while the tier has enough capacity and the forecast is right. The speed table and engine settings must match your engines. |
| A family waits at most this long for its next turn | `max_wait_s` on a `cycle` tier | While the tier has enough capacity |
| A new family is not left waiting for ever | `max_wait_s` on every tier | The first request gets a 429 at the limit, or at once in a tier that refuses early |
| Someone who lost a seat to the scheduler can come back to the line | `keep_place_s` absent | Until the frontend restarts |

`when_full` says what a tier does when more users want to run than fit: `protect` keeps the seats of those who are in, `cycle` makes families take turns, and `share` gives seats up to others and to higher tiers sooner.

**The wait limit has a condition.** When a protected tier nearly fills the pool, it takes the seats of the tier below. The lower tier's limit is then a target, and waits can pass it. No setting fixes that, because the capacity is not there. The gauge `rotation_bound_broken` turns 1 when the forecast is over the limit even without a new family. Treat it as the signal to add workers. A limit of a few minutes can also be passed while the seats first fill after a start.

## Which policy to start from

The example policy files are in [`policies/`](../../lib/router/plugins/session-scheduler/policies). They differ in their targets:

| File name ends in | Targets of the `standard` class |
| --- | --- |
| `t2s20.yaml` | First token in 2 s, 20 ms between tokens |
| `t8s40.yaml` | First token in 8 s, 40 ms between tokens |

Copy the one nearer to what you sell, then change three things: the promises under `tiers`, the facts under `engine_and_cache`, and the speed table. The speed table and the cache facts in the files are for one model on one GPU type. Used on another, they give wrong forecasts. For a first look without GPUs, use the small file in the [Quickstart](docs/quickstart.md#write-the-policy-file).

Leave `advanced` out until you have measured a reason. Write a new file for each change, so that you can go back.

## Where things are

| Part | Where |
| --- | --- |
| Guides | [`docs/`](docs) |
| Cluster manifests | [`kubernetes/`](kubernetes), explained in [Deployment](docs/deployment.md#deploy-on-kubernetes) |
| How to play a test case on GPUs, and score it | [Run a case on a cluster](docs/run-a-case-on-a-cluster.md) |
| Grafana dashboard | [`observability/`](observability/README.md) |
| Scorer, and the report of what each user got, for a simulated or live run | [`scoring/`](scoring/README.md) |
| Simulated runs | [`simulation/`](simulation/README.md) |
| The plugin, with its policy file format and modules | [`lib/router/plugins/session-scheduler`](../../lib/router/plugins/session-scheduler/README.md) |
| The path of a turn, step by step with the file for each | The top of [`src/lib.rs`](../../lib/router/plugins/session-scheduler/src/lib.rs) |
| Design, invariants with their tests, known limits | [`DESIGN.md`](../../lib/router/plugins/session-scheduler/DESIGN.md) |
| The classifier interface and what runs it | [`lib/router/admission/src/classifier`](../../lib/router/admission/src/classifier) |
| What a plugin imports | [`lib/router/kv-router/src/plugins`](../../lib/router/kv-router/src/plugins) |
| Where the router fills the interface in | [`lib/router/host/src`](../../lib/router/host/src) |

Most inputs of the plugin sit behind a small trait or struct in `inputs.rs`. That is the place to look when the interface changes, and it is why the scheduler can be tested without a router.

## Build and test

The plugin is a normal crate in the workspace. From the root of the repository:

```bash
cargo test -p dynamo-session-scheduler
cargo clippy -p dynamo-session-scheduler --all-targets -- -D warnings
cargo fmt --check
```

To run it in a frontend, build the Python bindings as in [Building from source](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md). The default features include `custom-policy`, which links the plugins Dynamo ships.

Add a test for each change of behavior. [`DESIGN.md`](../../lib/router/plugins/session-scheduler/DESIGN.md#9-invariants-and-their-tests) lists the invariants and the test that guards each one.

## Run it

1. **Mock workers.** The [Quickstart](docs/quickstart.md) runs the frontend with `dynamo.mocker`, with no GPU. Use it to check headers, seats, holds, refusals, logs and metrics.
2. **GPUs.** [Deployment](docs/deployment.md) has the cluster manifests, and lists what the engines, the cache and the frontend must be set to. Check it before each run: a wrong setting looks like a bad policy. [Run a case on a cluster](docs/run-a-case-on-a-cluster.md) then plays one of the simulated cases against it.
3. **Simulation.** The [suites](simulation/README.md) describe the cases to compare policies on. They run this scheduler or [another one](docs/compare-schedulers.md). Offline replay runs the scheduler itself, on simulated engines and simulated time. Some cells of the larger suite wait for parts that do not exist yet, which `run_suite.py --dry-run` lists.

The client must send a session ID on every request, should say when a session ends, and can send hints. [Headers and hints](docs/client-contract.md) is the contract. A load generator that sends single requests without sessions does not test this scheduler. The [`session-scheduler` branch of AIPerf](https://github.com/callanjfox/aiperf/tree/session-scheduler) replays sessions and sends these headers.

## Judge a run

Change one thing at a time, and compare with a run of the same users on the current best policy. Write down what you expect first.

1. **Leave out the start.** Seats fill in the first minutes. Score from about minute 15, and run for an hour or more.
2. **Score it.** [`score.py`](scoring/README.md) reads the goals, targets and wait limits from the run's own policy file. Its guide has a small example run with the expected report.
3. **Read four views per tier, never a bare "on time".** [Reading attainment](docs/monitoring.md#reading-attainment) explains offered turns, admitted turns, offered families and admitted families. The pass mark is admitted turns at the tier's `on_time` goal. Always show offered turns beside it, so that refusing users cannot hide.
4. **Check the waits against the limits.** Look at how many waits passed `max_wait_s`, and at the longest, both for a first seat and between turns. Count the families that were refused and never let in.
5. **Report best-effort work as a trade.** It has no pass mark, but say what it lost.
6. **Compare output.** Give all tokens, and the tokens of turns that were on time.
7. **Look at single users.** A good average can hide a session with a very bad time. [`experience.py`](scoring/README.md#what-each-user-got) lists the users with the worst time, compares two runs user by user, and prints everything that happened to one user. [`odd_finder.py`](../../lib/router/plugins/session-scheduler/tools/odd_finder.py) looks for known kinds of trouble in the logs of a live run. It does not read the cells of the simulation suite: use `experience.py` for those. The top of the file says which logs it expects:

   ```bash
   python3 -I lib/router/plugins/session-scheduler/tools/odd_finder.py <run-dir> \
     --frontend <run-dir>/frontend.log --policy <run-dir>/live.policy.yaml
   ```

8. **Repeat with other users.** One run can be luck. Use several schedules before you change a default.

The router sees only requests that clients sent. A client that waits for a refused turn does not send its next one, so under overload the router's offered view looks better than what users felt. The scorer adds the turns that users still owed when you give it the users' schedule.

## Terms

| Term | Meaning |
| --- | --- |
| Turn | One request. A refused turn and its retries are one turn. |
| Session, family | A session is one agent's chain of turns. A family is a session and its subagents. |
| Tier, class | The tier is what the tenant bought. The class carries the latency targets. |
| Seat | Permission for a family to run turns. |
| Lobby | The families that wait for a seat. |
| Prefill, decode | The two kinds of worker. Prefill reads the prompt, decode writes the answer. |
| KV | The model's memory of a prompt, kept so that the next turn does not read it again. |
| HBM, DRAM | GPU memory, and the host memory below it. |
| HOT, TOTAL | The two KV budgets: turns in flight on the decode GPUs, and every seated family's context. |
| Slot | One of the requests a decode worker can run at once (`--max-num-seqs`). |
| Oversold | More users than can be served on time. |
| FPM | Forward pass metrics: what an engine reports about each step. |

[Concepts](docs/how-it-works.md#concepts) has the rest.

## What is not done

- **Two cases have run on GPUs with this version's scheduler.** They are case A, also with a burst of `silver` users, and case B. All are on one model and one GPU type, with one seed and one run each: see [Live runs on GPUs](docs/how-it-works.md#live-runs-on-gpus). Each run met both goals over the hour. When the burst arrived, `gold` was below its goal for about five minutes. The runs used a development build with the same plugin code. Other results are from simulation or from other builds. See [Where the numbers come from](docs/how-it-works.md#where-the-numbers-come-from).
- **Nobody has built the vLLM image from this branch.** The manifests need it. See [Build the image](docs/deployment.md#build-the-image).
- **One frontend replica per model.** Seats and the line live in one process. A restart forgets them, and there is no standby.
- **In a rush of new users, some get their first seat late.** With a wait limit of a few minutes, the scheduler lets in more than it can seat in time. This is a known fault: see [A rush of new users](docs/how-it-works.md#a-rush-of-new-users).
- **When the top tier is near its limit, the tier below waits past its own.** In two simulated runs where `gold` nearly filled the pool, `silver` was seated later than 1.1 times its 180 s limit 450 and 338 times, and the longest wait was 905 s. The version before this one had 199 and 366 late seatings, so on one of the two seeds this got worse. Both tiers met their on-time goals. In the first 20 minutes, 123 and 149 new `gold` families got a 429 first. All of those were seated later. By the end of the two hours, 1 and 17 new `gold` families had no seat: all of them had first tried in the last minute. See [Known limits](docs/how-it-works.md#known-limits).
- **A burst in one tier can hurt the tier above for a few minutes.** Many new users with long prompts fill prefill before the scheduler can react.
- **Losing a worker misses the goals.** In earlier live tests the goals were missed after a decode worker was lost, and again after a prefill worker was lost.
- **The door has no order.** Families refused early are judged again on each retry, so someone who came later can get in first.
- **Best effort pays.** When a promised tier is oversold, best-effort work can get almost nothing. Best-effort families that are let in can then stand still for minutes: see [Known limits](docs/how-it-works.md#known-limits).
- **The defaults do not adapt.** They were measured on one model and one GPU type. Only the step times are fitted while it runs.
- **Some facts are typed by hand.** The scheduler cannot read the shared pool's size and speed, or the engine's long-prompt settings.
- **It does not add workers.** It shows when a promise cannot be kept, but nothing reads that signal yet.
- **Few simulated cells have run on this version.** [`expected.json`](simulation/expected.json) has 16 cells of the suites, on two seeds. The tables in [Compare schedulers](docs/compare-schedulers.md#cases-a-and-b) add a few more. The other cells have no published result for this version.

[`DESIGN.md`](../../lib/router/plugins/session-scheduler/DESIGN.md#10-known-limits) has the known limits in detail.

## Versions that go together

| Part | Use |
| --- | --- |
| Plugin, router and Python bindings | One commit of this repository. A plugin must be built against the Dynamo revision it runs in. |
| Workers | The same Dynamo build as the frontend. `DYN_FPM_REQUEST_DETAIL` came with this work, so older workers ignore it. |
| vLLM | The version pinned in [`pyproject.toml`](../../pyproject.toml). Per-request pass detail works with vLLM only. |
| AISimulate | One commit of [a fork of AISimulate](https://github.com/callanjfox/aisim), named in [`Cargo.toml`](../../Cargo.toml). The whole branch needs it, not only the simulation suites: Dynamo's offline replay does not compile with a published version. Cargo and pip fetch it from GitHub, and pip compiles it, so you need a Rust toolchain. |
| Load client | The `session-scheduler` branch of AIPerf, which sends the hints as headers. |
| Policy file | Written for this build. Unknown keys are refused, so an older file or an older build may fail to load. |
