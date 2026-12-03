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

All 360 outcomes were replayed again on 2026-11-23 and 2026-11-24 with the
source of this branch at that time. The saved results of Dynamo-MPC, KEDA,
Reactive, Static and Dynamo-Agent are these replays. They were not replayed
after the planner port described under [Dynamo-planner's
row](#dynamo-planners-row), apart from the control of 23 runs named there.
Dynamo-planner's results are later runs, described in that section. Each replay
kept its telemetry, which the report's Traces tab reduces to curves; the raw
telemetry stays outside Git. Traces, case configurations and resource policy
are those of the campaign; Dynamo-planner's jobs add their `planner_config`.
The native runtime build behind the results of the five other planners is the
campaign's. The records of Dynamo-planner's runs identify their build only by
the package versions given under [Dynamo-planner's row](#dynamo-planners-row);
it was not compared with the campaign's build. The Dynamo-MPC controller is the
one corrected on 2026-11-19 ([Dynamo-MPC](mpc.md)), whose 60 outcomes were
first replayed that day.

The replays also show how closely the earlier saved results reproduce. A run's
telemetry fingerprint is the SHA-256 of all its samples. Dynamo-planner's line
is about its replays of those two days, which the leaderboard no longer shows.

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
with the planner and replay sources of this branch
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

The planner of this branch is a port. It carries the scaling logic of
[ai-dynamo/dynamo#19700](https://github.com/ai-dynamo/dynamo/pull/19700)
(pull request commit `f8f0caa331`) on the planner of commit `92d38b4ada`, which
is the planner of Dynamo main at `45e30e07a4` (2026-10-27). Main's planner has
changed since, so the port does not decide as main does in every case. One
example: main's GPU-ceiling clamp no longer grows the decode pool of a
disaggregated deployment (dynamo#13064); the planner here does not have that
change. The port also leaves out the parts of the pull request that replay does
not use or that the planner of `92d38b4ada` has no counterpart for: Global
Planner managed allocation, the retune guard and the field list of the live
retune sweep, and the feed of the request flow from Prometheus for a live
deployment. Only replay reports a request flow here.

Dynamo-planner's records name `ai-dynamo` and `ai-dynamo-runtime` `1.7.0` as the
installed packages. The saved records of the other five planners name
`1.7.0.dev20261027`. One control compared the two versions. On 2026-12-01,
before the last changes of the port, 23 replays (KEDA, Reactive and
Dynamo-MPC, 7 each, and Static, 2) on 10 cases ran on a workstation whose
packages report `1.7.0`, with the sources of this branch at that time. All 23
had the same telemetry SHA-256 as the saved results. The control ran on
another machine than Dynamo-planner's 60 runs, and it did not replay
Dynamo-Agent.

Each case's configuration was selected on that same case: it is the best, by
goodput per GPU, of the shortlisted configurations that were run again on the
case (5 to 15 per case). Dynamo-planner's ranks are therefore in-sample. The
other five planners run one configuration on all 60 cases, and their saved
results did not change. The [per-case
record](../leaderboards/60traces/per-case-planner-config/README.md) describes
the selection and its limits.

To repeat the 60 runs, prepare the plan and launch the Dynamo-planner jobs with
the key: the first two commands of "To set the key for the Dynamo-planner jobs
only" in the [next section](#dynamo-planners-random-hash-key). The saved runs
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
planner of commit `92d38b4ada`, before the port. The port also changes what the
planner reads on the 30 HT cases: the KV capacity of one attention-DP rank (HT
engines have 8), where it was the whole worker's before. The gym's defaults
were not run on this branch.

## Dynamo-planner's random hash key

Dynamo-planner fits its performance model during the replay. The fit keeps
its samples in a Rust `std::collections::HashMap`
(`vendor/aisimulate-core/src/perfmodel/fpm/samples.rs`). Rust gives the maps
of each process a random key, so the order in which a map is walked differs
from one process to the next. When the sample store is full, that order
decides which of several equally full buckets loses a sample. The fit, its
latency estimates and the scaling decisions that depend on them then differ
between two replays of the same job.

[fixed_hashmap_seed.c](../scripts/fixed_hashmap_seed.c) is a small preloaded
library that fixes this key. Rust reads the key with one call,
`getrandom(buf, 16, GRND_INSECURE)`. The library answers that call from a seed
when `PLANNER_GYM_HASHMAP_SEED` is set, and passes every other `getrandom`
call to the kernel. Without the variable it changes nothing. Build it from
`gyms/planner-gym`:

```bash
mkdir -p runs
gcc -O2 -shared -fPIC -o runs/libfixed_hashmap_seed.so scripts/fixed_hashmap_seed.c
```

Set the library and the seed on the campaign command. Every job inherits the
variables of that command:

```bash
LD_PRELOAD="$PWD/runs/libfixed_hashmap_seed.so" PLANNER_GYM_HASHMAP_SEED=0 \
  python scripts/run_campaign.py cpu --workspace runs/benchmark
```

The value is the seed, a number; another number fixes another key. A value that
is not a number counts as 0; an empty value leaves the key random. Set both
variables again when you reinvoke the command to resume. The jobs of the other
four CPU planners get the key too. It does not change them: these planners do
not fit this model, and their replays repeat without the library (table above).

To set the key for the Dynamo-planner jobs only, prepare the plan and launch it
in two steps. `run_campaign.py` prepares and launches in one command, so use
the two scripts it calls. First prepare the plan; this runs nothing:

```bash
python scripts/prepare_comparison.py --output runs/comparison
```

These two scripts do not build or check the native runtime. Install it first,
as under [Run the benchmark](../README.md#run-the-benchmark).

Then launch the Dynamo-planner jobs with the key:

```bash
LD_PRELOAD="$PWD/runs/libfixed_hashmap_seed.so" PLANNER_GYM_HASHMAP_SEED=0 \
  python scripts/run_comparison.py runs/comparison/plan.json \
  --rolling --execute --keep-going --planners planner
```

`--planners planner` limits the launch to the Dynamo-planner jobs; the other
jobs stay pending. Then launch the other CPU jobs without the key:

```bash
python scripts/run_comparison.py runs/comparison/plan.json \
  --rolling --execute --keep-going --resume-pending \
  --planners mpc keda reactive static
```

`--resume-pending` is required on every launch after the first one of a plan.
The default policy also plans the Dynamo-Agent jobs (`knowline31b`), which
need the model server; the second command leaves them pending.

With the same key, two replays of a Dynamo-planner job have the same telemetry
and the same scores. Mean latencies in the simulator's report (TTFT, TPOT,
end-to-end) still differ in their last digits between runs; of the saved
metrics, `mean_ttft_ms` shows this. The simulator sums per-request values in
request-UUID order, and the UUIDs are random. A result does not record whether
the library was used.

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

Use the source in this branch, including `vendor/aisimulate-core` and its Python
binding patches. The branch is based on Dynamo
`45e30e07a4f4cef37ab7bfa739f7bee0c89b3057`; its checked-in Cargo locks and
`rust-toolchain.toml` pin the native dependency graph and toolchain. The native
runtime includes incremental queue statistics and completed-request feedback.
The launcher records source and binary hashes and rebuilds if either changes.
The model, controller parameters, seeds, observation/decision intervals, SLOs
and resource policy are defined in the current configs and controller code.

Follow [input preparation](../data/README.md) to reconstruct the 60 traces.
The content-addressed converters/scalers and `reproduction/cases.json` specify
their expected hashes, sizes and request counts; preparation verifies these
before use. The source-version fields in these frozen recipes describe input
construction, not the runtime for this campaign. Raw inputs stay outside Git.

Follow [campaign execution](comparison-60.md) for CPU replay and the two-node
GPU campaign. Both use `scripts/run_campaign.py`; server replacement, memory
isolation and continuation are integrated into its scheduler. Completed cases
are preserved. KnowLine uses `PelaAI/KnowLine-31B-Gen1` revision
`8f052a8130e599b53e5324c34f0f5ff90696e1c6` and the documented serving stack.

Dynamo-planner's jobs take their configuration from the policy. Launch them
with the fixed hash key (`PLANNER_GYM_HASHMAP_SEED=0`), as under
[Dynamo-planner's row](#dynamo-planners-row).

Rebuilding the saved leaderboard is exact. Fresh KnowLine inference is a new
measurement: the server runs at temperature 1, and GPU kernels and measured wall
latency can vary, so pinning the model and runtime does not promise identical
decisions or scores. The fresh campaign of 2026-11-23, on the same cluster, did
reproduce all 60 earlier runs sample for sample over 332,445 decisions; only
the measured wall latencies differed. Saved decision prefixes make continuation
strict within a campaign; the compact leaderboard evidence does not contain
every model answer.

Local source/unit checks and exact report reconstruction do not substitute for
executing the Linux replay and GPU serving pipeline on a fresh environment.
