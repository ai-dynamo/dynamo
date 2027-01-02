<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reproducing the saved benchmark

The saved results are 420 completed outcomes: 60 each for Dynamo-planner,
Dynamo-MPC, Dynamo-Agent, Dynamo-RL, Static, KEDA and Reactive, on the plan of the
`efficiency-plus3-20261106` campaign. Its common maximum is the original Static
GPU allocation plus three times the largest worker GPU cost. Starting fleets
remain original; active, starting and draining workers all consume that
maximum. The fixed Static fleet does not grow. The planner names are the
leaderboard's; the saved records keep the labels they ran with (`Dynamo`,
`cloudAI-MPC`, `KnowLine-31B`).

The outcomes come from four sets of runs, all with this benchmark code and on
one simulator release:

- **Dynamo-planner, KEDA, Reactive and Static:** replays of 2026-12-07 (UTC)
  ([next section](#what-the-saved-results-were-run-on)).
- **Dynamo-Agent:** runs of 2026-12-05 and 2026-12-06 (UTC)
  ([Dynamo-Agent's row](#dynamo-agents-row)).
- **Dynamo-MPC:** runs of 2026-12-10 (UTC), each trace with its own settings
  ([Dynamo-MPC's row](#dynamo-mpcs-row)).
- **Dynamo-RL:** runs of 2026-12-30 (UTC), all traces with its one policy
  ([Dynamo-RL's row](#dynamo-rls-row)).

## What the saved results were run on

All saved results were run on this tree, with the simulator release that
Dynamo pins, `0.15.0-dev.202611230000000114`.

The 240 results of Dynamo-planner, KEDA, Reactive and Static are replays of
2026-12-07 (UTC) on this tree, with Dynamo's own Planner and the simulator
release that Dynamo pins, `0.15.0-dev.202611230000000114`. Their records name
`ai-dynamo` and `ai-dynamo-runtime` `1.8.0` as the installed packages.
Dynamo-planner, KEDA and Reactive ran each case with its own settings
([Dynamo-planner's row](#dynamo-planners-row),
[the rows of KEDA, Reactive and Static](#the-rows-of-keda-reactive-and-static)).

Each of these 240 runs repeated an earlier run of the same job with the same
settings, and had exactly its goodput per GPU. A replay of a case on this
tree, with the committed per-case files, is therefore expected to repeat the
saved goodput per GPU ([Repeat the experiment](#repeat-the-experiment)).

The 180 results of Dynamo-MPC, Dynamo-Agent and Dynamo-RL are described under
[Dynamo-MPC's row](#dynamo-mpcs-row),
[Dynamo-Agent's row](#dynamo-agents-row) and
[Dynamo-RL's row](#dynamo-rls-row).

### Earlier results

Until these runs, the saved results came from the development branch of this
benchmark, before it followed Dynamo `main`:

- **Simulator.** AISimulate core `0.13.0-dev.202610240000000082`, with two
  additions that the branch carried in its tree at the time. One is the
  completed-request feedback in the replay telemetry, which the simulator has
  had itself since `0.15.0-dev.202611190000000110`. The other is a faster way
  to keep the scheduler's queue statistics; ten replays with and without it
  had the same telemetry.
- **Planner.** Dynamo's Planner of 2026-10-27 (`45e30e07a4`).
- **Tree.** Commit
  [`451acbce6d`](https://github.com/yimingzhang2026/dynamo/commit/451acbce6d45aa8877f80bea401bbb7e00ce822e)
  of that branch has both. Its planner also carries a port of the scaling
  logic of
  [ai-dynamo/dynamo#19700](https://github.com/ai-dynamo/dynamo/pull/19700),
  which was added after these results were run. The commits named on this
  page are commits of that branch; they are not part of Dynamo's history.

This tree has neither. The simulator release that Dynamo pins models the
engines differently, so a replay on this tree does not repeat a score saved on
that branch. With the same fixed fleet, Static's mean ITL on `A-HT-L04` is
148 ms on the pinned release and was 53 ms on the earlier build. The earlier
results reproduce from commit `451acbce6d`.

## Dynamo-planner's row

Dynamo-planner's 60 saved results were run with one planner configuration per
case. The configurations are in
[dynamo-planner-config.json](../configs/60traces/dynamo-planner-config.json).
The policy key `dynamo_planner_config` of
[comparison.yaml](../configs/60traces/comparison.yaml) names that file, and
preparation merges a case's mapping into `backend.planner_config` of its
Dynamo-planner job.

Each case's configuration was selected on that same case, by its goodput per
GPU on the simulator release that Dynamo pins. Dynamo-planner's ranks are
therefore in-sample. The [per-case
record](../leaderboards/60traces/per-case-planner-config/README.md) is the
record of these configurations and of the settings of KEDA and Reactive.

To run Dynamo-planner with the gym's defaults, remove the
`dynamo_planner_config` key from `comparison.yaml`, then prepare and run the
same 60 jobs.

## The rows of KEDA, Reactive and Static

KEDA's and Reactive's saved results, 60 each, were run with settings for each
case. The settings are in
[keda-config.json](../configs/60traces/keda-config.json) and
[reactive-config.json](../configs/60traces/reactive-config.json). The policy
keys `keda_config` and `reactive_config` of `comparison.yaml` name these
files, and preparation merges a case's mapping into
`backend.autoscalers[0].config` of its KEDA or Reactive job
([format and checks](comparison-60.md#keda-and-reactive-settings-for-each-case)).

Each case's settings were selected in the same way as Dynamo-planner's: on
that same case, by its goodput per GPU on the simulator release that Dynamo
pins. The ranks of KEDA and Reactive are therefore in-sample as well.

Static holds the original fleet and has no settings. Dynamo-MPC's settings
are selected per case as well ([Dynamo-MPC's row](#dynamo-mpcs-row)).
Dynamo-Agent runs one configuration on all 60 cases, and Dynamo-RL one learned
policy ([Dynamo-RL's row](#dynamo-rls-row)).

## Dynamo-MPC's row

Dynamo-MPC's 60 saved results were run on 2026-12-10 (UTC) with the
controller and the benchmark code of commit
[`df57166519`](https://github.com/yimingzhang2026/dynamo/commit/df57166519b146bc8050c10ad7d249f958320746)
and AISimulate `0.15.0.dev202611230000000114`. Each case ran with its entry of
[dynamo-mpc-config.json](../configs/60traces/dynamo-mpc-config.json);
[Dynamo-MPC's guide](mpc.md#per-trace-settings-for-the-60-traces) describes
how the entries were selected. They were selected on the case they are scored
on, so Dynamo-MPC's ranks are in-sample.

The native replay library of these runs was built from commit
[`c422030c66`](https://github.com/yimingzhang2026/dynamo/commit/c422030c6613aeb3f1bd6e27b096843149522af1),
before this tree merged Dynamo `main` on 2026-12-04. It carries the
simulator release of all 420 saved results. The trees of both commits pin
that release, so a setup from them replays on it.

The entries were selected on earlier revisions of the controller; these runs
replay every case with its entry on the controller of that commit. Each run
kept its telemetry; the results were exported with `export_completed.py` and
published with `publish_latest.py`, which replaced Dynamo-MPC's 60 records
and kept the others.

The policy key `dynamo_mpc_config` of `comparison.yaml` names the settings
file, and preparation merges a case's mapping into
`backend.autoscalers[0].config` of its Dynamo-MPC job
([format and checks](comparison-60.md#dynamo-mpc-settings-for-each-case)), so
a prepared Dynamo-MPC job repeats the saved run.

## Dynamo-Agent's row

Dynamo-Agent's 60 saved results were run on 2026-12-05 and 2026-12-06 (UTC) on
this tree, at commit
[`c422030c66`](https://github.com/yimingzhang2026/dynamo/commit/c422030c6613aeb3f1bd6e27b096843149522af1),
with AISimulate `0.15.0.dev202611230000000114` and the benchmark's unchanged
configuration of the agent. `scripts/run_campaign.py knowline` ran them on two
GPU nodes. The model made 332,418 decisions, with no decision error and no
action forced by the resource limits. Each run kept its telemetry; the results
were exported with `export_completed.py --knowline` and published with
`publish_latest.py`, which replaced Dynamo-Agent's 60 records and kept the
others.

Against Dynamo-Agent's [earlier results](#earlier-results), goodput per GPU
is 0.98 times as high in the geometric mean over the 60 cases: 0.99 on A-HT,
1.15 on A-LC, 0.81 on D-HT and 1.00 on D-LC.

## Dynamo-RL's row

Dynamo-RL's 60 saved results were run on 2026-12-30 (UTC) with the planner of
this tree, `adapters/rl.py` and its weights `adapters/rl_policy.npz`, on
AISimulate `0.15.0.dev202611230000000114`, the release of the other 360
results. The runs used the benchmark code and the native replay library of
[Dynamo-MPC's row](#dynamo-mpcs-row), with the planner added. Every case ran
the same weights and no settings. The policy was
[trained on replays of these 60 traces](rl.md#training), so Dynamo-RL's ranks
are in-sample.

Each run kept its telemetry; the results were exported with
`export_completed.py` and published with `publish_latest.py`, which added
Dynamo-RL's 60 records and kept the others.

## Rebuild and verify the current results

From `gyms/planner-gym`, with Python 3.12:

```bash
python leaderboards/60traces/build_leaderboards.py --check
```

This validates the committed compact evidence, rebuilds all six HTML pages and
the JSON/CSV analysis in a temporary directory, and compares every generated
byte to the saved files. It uses the saved generation timestamp for this
comparison. It needs no installed replay package, raw traces, GPU, model or
remote connection, and changes no saved files. Omit `--check` to regenerate
them with a new generation timestamp.

Python 3.11 can regenerate the report, but not reproduce it byte for byte: the
last digits of some means and GPU-hour totals differ from those of Python
3.12, so `--check` reports that the saved files differ.

The versioned `leaderboards/60traces/inputs/` holds scores, trace fingerprints,
request counts, configurations, engine settings, resident-GPU audit evidence
and diagnostics. Every topology includes all 30 shared cases. Exact rankings
are reproducible from these inputs independently of the ignored local transfer
bundles.

## Repeat the experiment

Use this tree with Dynamo's replay runtime, installed by
`scripts/setup_simulation_env.sh`: Dynamo's checked-in Cargo locks and
`rust-toolchain.toml` pin the native dependency graph, the simulator release
and the toolchain. The saved results were run on release
`0.15.0-dev.202611230000000114`, and Dynamo has since moved its pin to a later
one. To replay on the recorded release, set up from a commit that pins it:
the one named in [Dynamo-MPC's row](#dynamo-mpcs-row) carries this benchmark
code with that pin. The cases pin vLLM `0.24.0`. The simulator still ships
the performance data of this version but answers for it only on request, so the
campaign scripts set `AIC_ALLOW_UNLISTED_VERSIONS=1` for their replays; set it
yourself to run a case's config by hand. The model, controller parameters,
seeds, observation/decision intervals, SLOs and resource policy are defined in
the current configs and controller code. For Dynamo-planner, KEDA, Reactive,
Dynamo-MPC, Dynamo-RL and Static such a run on the recorded release is
expected to repeat the saved goodput per GPU. For Dynamo-Agent it is a new measurement,
as the last paragraphs of this page explain.

Follow [input preparation](../data/README.md) to reconstruct the 60 traces.
The content-addressed converters/scalers and `reproduction/cases.json` specify
their expected hashes, sizes and request counts; preparation verifies these
before use. The frozen scripts state their own input checks as assertions, so
the two preparation commands run them with assertions enabled even when
`PYTHONOPTIMIZE` is set, and accept an output only if its SHA-256 matches the
recipe. The source-version fields in these frozen recipes describe input
construction, not the runtime for this campaign. Raw inputs stay outside Git.

Follow [campaign execution](comparison-60.md) for CPU replay and the GPU
campaign, which ran on two nodes. Both use `scripts/run_campaign.py`; server replacement, memory
isolation and continuation are integrated into its scheduler. Completed cases
are preserved. KnowLine uses `PelaAI/KnowLine-31B-Gen1` revision
`8f052a8130e599b53e5324c34f0f5ff90696e1c6` and the documented serving stack.

The jobs of Dynamo-planner, KEDA, Reactive and Dynamo-MPC take their per-case
settings from the policy (`dynamo_planner_config`, `keda_config`,
`reactive_config`, `dynamo_mpc_config`).

To run only some planners, prepare the plan and launch it in two steps instead
of `run_campaign.py`, which does both. Install the replay runtime first, as
under [Run the benchmark](../README.md#run-the-benchmark).

```bash
python scripts/prepare_comparison.py --output runs/comparison
python scripts/run_comparison.py runs/comparison/plan.json \
  --rolling --execute --keep-going --planners planner keda reactive mpc static rl
```

`--planners` limits the launch to the named planners; the other jobs stay
pending. The example launches the 360 jobs of the six planners that need no
model server. `--resume-pending` is required on every launch after the first one of
a plan. The default policy also plans the Dynamo-Agent jobs (`knowline31b`),
which need the model server.

Rebuilding the saved leaderboard is exact. Fresh KnowLine inference is a new
measurement: the server runs at temperature 1, and GPU kernels and measured wall
latency can vary, so pinning the model and runtime does not promise identical
decisions or scores. A campaign of 2026-11-23, on the same cluster and the
earlier simulator build, did reproduce all 60 runs of the campaign before it
sample for sample over 332,445 decisions; only the measured wall latencies
differed. Saved decision prefixes make continuation
strict within a campaign; the compact leaderboard evidence does not contain
every model answer.

Local source/unit checks and exact report reconstruction do not substitute for
executing the Linux replay and GPU serving pipeline on a fresh environment.
