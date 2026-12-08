<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reproducing the saved benchmark

The saved results are 360 completed outcomes: 60 each for Dynamo-planner,
Dynamo-MPC, Dynamo-Agent, Static, KEDA and Reactive, on the plan of the
`efficiency-plus3-20261106` campaign. Its common maximum is the original Static
GPU allocation plus three times the largest worker GPU cost. Starting fleets
remain original; active, starting and draining workers all consume that
maximum. The fixed Static fleet does not grow. The planner names are the
leaderboard's; the saved records keep the labels they ran with (`Dynamo`,
`cloudAI-MPC`, `KnowLine-31B`).

The outcomes come from three sets of runs:

- **Dynamo-planner, Static, KEDA and Reactive:** runs on the development
  branch of this benchmark, on an earlier simulator build
  ([next section](#what-the-saved-results-were-run-on)).
- **Dynamo-Agent:** runs on this tree with the simulator release Dynamo pins
  ([Dynamo-Agent's row](#dynamo-agents-row)).
- **Dynamo-MPC:** runs on this tree with the same release, each trace with
  its own settings, saved as summary metrics
  ([Dynamo-MPC's row](#dynamo-mpcs-row)).

## What the saved results were run on

The saved results of Dynamo-planner, Static, KEDA and Reactive were run on the
development branch of this benchmark, before it followed Dynamo `main`:

- **Simulator.** AISimulate core `0.13.0-dev.202610240000000082`, with two
  additions that the branch carried in its tree at the time. One is the
  completed-request feedback in the replay telemetry, which the simulator has
  had itself since `0.15.0-dev.202611190000000110`. The other is a faster way
  to keep the scheduler's queue statistics; ten replays with and without it
  had the same telemetry.
- **Planner.** Dynamo's Planner of 2026-10-27 (`45e30e07a4`). For
  Dynamo-planner it carried a port of the scaling logic of
  [ai-dynamo/dynamo#19700](https://github.com/ai-dynamo/dynamo/pull/19700),
  described under [Dynamo-planner's row](#dynamo-planners-row).
- **Tree.** Commit
  [`451acbce6d`](https://github.com/yimingzhang2026/dynamo/commit/451acbce6d45aa8877f80bea401bbb7e00ce822e)
  of that branch has both. The commits named on this page are commits of that
  branch; they are not part of Dynamo's history.

This tree has neither. It uses Dynamo's own Planner and the simulator release
that Dynamo pins, `0.15.0-dev.202611230000000114`, on which the saved results
of Dynamo-MPC and Dynamo-Agent were run. That release models the engines
differently, so a replay on this tree does not repeat a score saved on the
earlier build.
On the four shortest traces (`A-HT-L04`, `A-LC-L04`, `D-HT-L04`, `D-LC-L04`),
the goodput per GPU of the five CPU planners on this tree is between 0.70 and
2.13 times the saved value; 12 of the 20 are within 5%. With the same fixed
fleet, Static's mean ITL on `A-HT-L04` is 148 ms on this tree and 53 ms in the
saved result.

A campaign on this tree is therefore a new measurement of all 360 runs, and
the saved results are to be replaced by one. Until then the results of these
four planners reproduce from commit `451acbce6d`. The rest of this section and
the next describe how they were made.

All 360 outcomes were replayed again on 2026-11-23 and 2026-11-24 with the
source of that branch at that time. The saved results of KEDA, Reactive and
Static are these replays. They were not replayed after the planner port
described under [Dynamo-planner's row](#dynamo-planners-row), apart from the
control of 23 runs named there. Dynamo-planner's results are later runs,
described in that section. Each replay kept its telemetry, which the report's
Traces tab reduces to curves; the raw telemetry stays outside Git. Traces,
case configurations and resource policy are those of the campaign;
Dynamo-planner's jobs add their `planner_config`. The native runtime build
behind the results of KEDA, Reactive and Static is the campaign's. The records
of Dynamo-planner's runs identify their build only by the package versions
given under [Dynamo-planner's row](#dynamo-planners-row); it was not compared
with the campaign's build.

The replays also show how closely the earlier saved results reproduce. A run's
telemetry fingerprint is the SHA-256 of all its samples. The lines of
Dynamo-planner, Dynamo-MPC and Dynamo-Agent are about their replays of those
two days, which the leaderboard no longer shows.

| Planner | Replays with the same telemetry | Change in goodput per GPU |
| --- | ---: | --- |
| Dynamo-MPC | 60 of 60 | none |
| KEDA | 60 of 60 | none |
| Reactive | 60 of 60 | none |
| Dynamo-Agent | 60 of 60 | none |
| Static | no earlier fingerprint | none: all 60 scores are equal |
| Dynamo-planner | 30 of 60 | the other 30: median 0.19%, at most 2.94% (`D-HT-L02`) |

Dynamo-planner's differences change the ranking on one trace (`A-HT-S04`:
Dynamo-planner and Static swap fifth and sixth place) and the winner on none.
The cause found is a random hash key, described under [Dynamo-planner's random
hash key](#dynamo-planners-random-hash-key).

## Dynamo-planner's row

Dynamo-planner's 60 saved results were run on 2026-12-01 and 2026-12-02 (UTC)
with the planner and replay sources that the branch had at commit `451acbce6d`
(`components/src/dynamo/planner` and `replay`), one planner configuration per
case and the fixed hash key of the [next
section](#dynamo-planners-random-hash-key) with `PLANNER_GYM_HASHMAP_SEED=0`.
The `seed` field of a saved record is the workload seed of its case, not this
key. The configurations are in
[dynamo-planner-config.json](../configs/60traces/dynamo-planner-config.json).
The policy key `dynamo_planner_config` of
[comparison.yaml](../configs/60traces/comparison.yaml) names that file, and
preparation merges a case's mapping into `backend.planner_config` of its
Dynamo-planner job.

The planner of that commit was a port. It carried the scaling logic of
[ai-dynamo/dynamo#19700](https://github.com/ai-dynamo/dynamo/pull/19700)
(pull request commit `f8f0caa331`) on the planner of commit
[`92d38b4ada`](https://github.com/yimingzhang2026/dynamo/commit/92d38b4adab248a8eb19a2c8bb4b5331d2b00fb3), which
is the planner of Dynamo main at `45e30e07a4` (2026-10-27). Main's planner had
changed since, so the port did not decide as main does in every case. One
example: main's GPU-ceiling clamp no longer grows the decode pool of a
disaggregated deployment (dynamo#13064); the port did not have that change.
The port also left out the parts of the pull request that replay does not use
or that the planner of `92d38b4ada` had no counterpart for: Global Planner
managed allocation, the retune guard and the field list of the live retune
sweep, and the feed of the request flow from Prometheus for a live deployment.
This tree has no port. It runs Dynamo's Planner as `main` has it, with the
pull request merged and the changes made to it afterwards.

Dynamo-planner's records name `ai-dynamo` and `ai-dynamo-runtime` `1.7.0` as the
installed packages. The saved records of KEDA, Reactive and Static name
`1.7.0.dev20261027`. One control compared the two versions. On 2026-12-01,
before the last changes of the port, 23 replays (KEDA, Reactive and
Dynamo-MPC, 7 each, and Static, 2) on 10 cases ran on a workstation whose
packages report `1.7.0`, with the sources of that branch at that time. All 23
had the same telemetry SHA-256 as the saved results. The control ran on
another machine than Dynamo-planner's 60 runs, and it did not replay
Dynamo-Agent.

Each case's configuration was selected on that same case: it is the best, by
goodput per GPU, of the shortlisted configurations that were run again on the
case (5 to 15 per case). Dynamo-planner's ranks are therefore in-sample.
Dynamo-MPC's settings are selected per case as well
([Dynamo-MPC's row](#dynamo-mpcs-row)); Dynamo-Agent, Static, KEDA and
Reactive run one configuration on all 60 cases. The [per-case
record](../leaderboards/60traces/per-case-planner-config/README.md) describes
the selection and its limits.

To repeat the 60 runs, check out commit `451acbce6d` and follow that commit's
copy of this page: it prepares the plan and launches the Dynamo-planner jobs
with the key. On this tree, `scripts/run_comparison.py` with `--planners
planner` runs the same 60 jobs with Dynamo's current Planner and simulator,
which is a new measurement. The saved runs
were prepared as four plans of 15 Dynamo-planner jobs each (`--selection`), one
per topology and regime, and launched with `run_comparison.py --rolling
--execute --keep-going` and the key. The results were exported with
`export_completed.py` and published with `publish_latest.py`, which replaces
Dynamo-planner's 60 records and keeps the other 300 ([report
details](../leaderboards/60traces/README.md)).

To run Dynamo-planner with the gym's defaults, remove the
`dynamo_planner_config` key from `comparison.yaml`, then prepare and run the
same 60 jobs. This is not expected to repeat the row the leaderboard had
before. That row is in commit `92d38b4ada`: mean rank 3.700 on aggregated and
3.017 on disaggregated serving. It was made without the fixed hash key, on the
planner of commit `92d38b4ada`, before the port. The port also changed what the
planner reads on the 30 HT cases: the KV capacity of one attention-DP rank (HT
engines have 8), where it was the whole worker's before. The gym's defaults
were not run with the port or on this tree.

## Dynamo-MPC's row

Dynamo-MPC's 60 saved results are summaries: for each case the nine scorecard
metrics of one run, the settings it ran with and the simulator version. The
runs were made on 2026-12-04 (UTC) on this tree, with the controller of commit
[`a723ed3db6`](https://github.com/yimingzhang2026/dynamo/commit/a723ed3db6f6003952f5a864241898d4fa0f3da5)
and AISimulate `0.15.0.dev202611230000000114`. Each case ran with its entry of
[dynamo-mpc-config.json](../configs/60traces/dynamo-mpc-config.json);
[Dynamo-MPC's guide](mpc.md#per-trace-settings-for-the-60-traces) describes
how the entries were selected. They were selected on the case they are scored
on, so Dynamo-MPC's ranks are in-sample.

The result files and the telemetry of these runs were not kept. The report
ranks the runs and shows their metrics. It has no time series, no P95 TTFT or
end-to-end latency and no audit of the GPUs in use for them, and their records
carry no fingerprint.
[Summary results](../leaderboards/60traces/README.md#summary-results) lists
what the report checks instead.

Campaign preparation does not read the settings file. To repeat a run, prepare
the case's Dynamo-MPC job with `scripts/prepare_comparison.py`, add the keys
of the case's entry to `config` of the `mpc` autoscaler in
`configs/<case>/mpc.yaml` of the output directory, and run that config. A
repeat that keeps its result file and telemetry can replace the summary:
export it with `export_completed.py` and publish it with `publish_latest.py`.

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

Against Dynamo-Agent's earlier results, which were run on the earlier
simulator build, goodput per GPU is 0.98 times as high in the geometric mean
over the 60 cases: 0.99 on A-HT, 1.15 on A-LC, 0.81 on D-HT and 1.00 on D-LC.

## Dynamo-planner's random hash key

This section is about the simulator of the saved runs. Dynamo-planner fits its
performance model during the replay. In that simulator the fit kept its
samples in a Rust `std::collections::HashMap` (`perfmodel/fpm/samples.rs`).
Rust gives the maps of each process a random key, so the order in which a map
is walked differed from one process to the next. When the sample store was
full, that order decided which of several equally full buckets lost a sample.
The fit, its latency estimates and the scaling decisions that depend on them
then differed between two replays of the same job.

The saved runs fixed that key with a small preloaded library,
`scripts/fixed_hashmap_seed.c` at commit `451acbce6d`, and
`PLANNER_GYM_HASHMAP_SEED=0`. The library answered Rust's one read of the key,
`getrandom(buf, 16, GRND_INSECURE)`, from the seed and passed every other
`getrandom` call to the kernel. With the same key, two replays of a
Dynamo-planner job had the same telemetry and the same scores. That commit's
copy of this page has the commands.

This tree needs no key and has no such library. The simulator release that
Dynamo pins keeps the samples in an ordered map (`BTreeMap`), so the order no
longer depends on the process. Sixteen Dynamo-planner jobs were replayed twice
each on this tree, twelve of them jobs whose replays had differed on the
earlier simulator, and every pair had the same telemetry.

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
and the toolchain. The cases pin vLLM `0.24.0`. That release still ships the
performance data of this version but answers for it only on request, so the
campaign scripts set `AIC_ALLOW_UNLISTED_VERSIONS=1` for their replays; set it
yourself to run a case's config by hand. The model, controller parameters,
seeds, observation/decision intervals, SLOs and resource policy are defined in
the current configs and controller code. Such a run is a new measurement, not
a repeat of the saved results
([above](#what-the-saved-results-were-run-on)).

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

Dynamo-planner's jobs take their per-case configuration from the policy
(`dynamo_planner_config`).

To run only some planners, prepare the plan and launch it in two steps instead
of `run_campaign.py`, which does both. Install the replay runtime first, as
under [Run the benchmark](../README.md#run-the-benchmark).

```bash
python scripts/prepare_comparison.py --output runs/comparison
python scripts/run_comparison.py runs/comparison/plan.json \
  --rolling --execute --keep-going --planners planner
```

`--planners` limits the launch to the named planners; the other jobs stay
pending. `--resume-pending` is required on every launch after the first one of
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
