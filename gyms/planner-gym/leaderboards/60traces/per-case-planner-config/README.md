<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Per-case planner configuration for Dynamo-planner

> [!NOTE]
> The planner port and the simulator that this record describes are those of
> commit `451acbce6d`; this tree runs Dynamo's own Planner and pinned simulator
> instead ([what the saved results were run
> on](../../../docs/reproducibility.md#what-the-saved-results-were-run-on)).
> The planners carry their leaderboard names. The runs and the two CSVs of
> commit `92d38b4ada` label them `Dynamo`, `cloudAI-MPC` and `Cognitive Agent`.

For each of the 60 leaderboard cases, this directory records the
`planner_config` overrides of the pick of the case: the best, by goodput per
GPU, of the 5 to 15 shortlisted configurations that were run again on that case.
It also records how that run ranks against the saved results of the other five
planners. The Dynamo-planner row of the [leaderboard](../README.md) is these picks, run
again at commit `451acbce6d` with that commit's planner port, simulator and
fixed hash key, from
[dynamo-planner-config.json](../../../configs/60traces/dynamo-planner-config.json)
([how](../../../docs/reproducibility.md#dynamo-planners-row)). In 60 of the 60 cases
that run had exactly the goodput per GPU recorded here. The match belongs to
that commit: a replay on this tree is a new measurement. The numbers below are
those of the runs that selected the picks.

| File | Contents |
| --- | --- |
| [per-case-planner-config.json](per-case-planner-config.json) | Provenance, the summary below, and one record per case: the exact overrides, the run's metrics and ranks, the untuned run and the Dynamo-planner row the leaderboard had before. The fields are listed under [JSON fields](#json-fields) |

Both files are written by one export script from the run results and from the
leaderboard's two run CSVs as they were at commit `92d38b4ada`, before
Dynamo-planner's row was replaced
(`git show 92d38b4ada:gyms/planner-gym/leaderboards/60traces/aggregated-runs.csv`,
and the same for `disaggregated-runs.csv`). The rows of Static, KEDA and
Reactive are the same in today's [aggregated-runs.csv](../aggregated-runs.csv)
and [disaggregated-runs.csv](../disaggregated-runs.csv). Those of Dynamo-MPC
and Dynamo-Agent have been replaced since by runs on this tree, so the ranks
of today's [standings](../../../README.md#current-standings) differ from the
ranks recorded here. The script and the run results are not part of this
branch. Generated on 2026-12-02 (UTC).

## Summary

Ranks follow [the ranking rules](../../../README.md#the-ranking-rules): within a
case the six planners are ranked by goodput per GPU, exact ties share the
average rank, and the mean is taken over the 30 cases of a topology. Each row
below takes Dynamo-planner's seat in turn; the other five planners keep their saved
results. "Cases at rank 1" counts untied first places. Every row except the
first is from seed-0 runs; the row the leaderboard had before was made without
the fixed hash key.

### Aggregated serving, 30 cases

| Dynamo-planner | Mean rank ↓ | HT | LC | Cases at rank 1 | Mean good rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| On the leaderboard before | 3.700 | 3.867 | 3.533 | 5 | 81.23% |
| Untuned, code of these runs | 3.800 | 4.067 | 3.533 | 5 | 77.45% |
| Best single configuration | 2.483 | 2.433 | 2.533 | 8 | 70.23% |
| Per-case configuration | 1.483 | 1.700 | 1.267 | 17 | 66.49% |

### Disaggregated serving, 30 cases

| Dynamo-planner | Mean rank ↓ | HT | LC | Cases at rank 1 | Mean good rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| On the leaderboard before | 3.017 | 3.167 | 2.867 | 5 | 62.33% |
| Untuned, code of these runs | 2.700 | 2.533 | 2.867 | 8 | 66.28% |
| Best single configuration | 2.100 | 2.467 | 1.733 | 11 | 72.53% |
| Per-case configuration | 1.367 | 1.600 | 1.133 | 19 | 77.86% |

- **On the leaderboard before** is the Dynamo-planner row of the two CSVs at commit
  `92d38b4ada`: one untuned configuration.
- **Untuned, code of these runs** sets no knob, on the planner code described
  below.
- **Best single configuration** is one configuration for all 30 cases of the
  topology, the better of two that were run on every case: aggregated
  `itl=expected sens=40 hold=0.5 spacing=1 ratio=0.7`, disaggregated
  `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=feedforward pred=constant int=15 util=0.85 eligible` †
  (short forms as in [The knobs](#the-knobs)).
- **Per-case configuration** uses the picks listed under
  [Per-case configuration](#per-case-configuration). It is the row the
  leaderboard shows now; its ranks are in-sample (see [Limits](#limits)).

**Seed 1.** Aggregated: 30 of the 30 picks have a seed-1 run. Their mean rank is
1.483 with seed 1 and 1.483 with seed 0; every rank is the same, and goodput per
GPU differs by at most 0.37%. Disaggregated: 30 of the 30 picks have a seed-1
run. Their mean rank is 1.367 with seed 1 and 1.367 with seed 0; every rank is
the same, and goodput per GPU differs by at most 1.35%. The seed-1 runs of 22 HT
picks were made on the final state of the overlay, their seed-0 runs on the
state before it.

## How the runs were made

- **Planner code.** The planner of commit `92d38b4ada` plus the decision logic
  of [ai-dynamo/dynamo#19700](https://github.com/ai-dynamo/dynamo/pull/19700),
  applied as a source overlay. The overlay followed the pull request up to
  commit `babe05e2be`. The pull request was merged on 2026-12-01 as
  `a720f81a0c`. It adds eight optional `PlannerConfig` fields, all off by
  default. In a tick-level comparison with the fields set and scripted
  perf-model answers, the overlay and the pull request's tree made the same
  decisions; with each tree's own AISimulate build they were not compared. This
  branch now holds a port: the planner logic of pull request commit `f8f0caa331`
  on the planner of commit `92d38b4ada`. The leaderboard's Dynamo-planner row was run on
  this branch's planner code, with the fixed hash key and seed 0.
- **What was changed.** Only `backend.planner_config` of a case configuration.
  The GPU ceiling, the starting fleet, the worker bounds, the objectives and
  `min_endpoint` are those of the case.
- **HT cases.** The HT engines have 8 attention-DP ranks. Their runs, the
  untuned one included, build the planner's perf model for 8 ranks
  (`ais_perf_model` with `attention_dp: 8` for each role). LC engines have one
  rank and use the gym's default perf model.
- **Seeds.** Dynamo-planner's replays differ from run to run; the
  [reproducibility](../../../docs/reproducibility.md) page reports the size and
  the cause: the iteration order of a Rust standard hash map in which the perf
  model keeps its regression samples; the map's random key differs from process
  to process. The runs here were made with a preloaded library that fixes the
  random key of the standard hash maps of the replay process, which made
  repeated runs identical on the cases where that was checked: seed 0 for the
  selection, seed 1 as a check. The library is
  `scripts/fixed_hashmap_seed.c` of this branch at commit `451acbce6d`.
  The other planners' results are the saved ones.
- **Selection.** Three exploration rounds with seed 0, on earlier states of the
  overlay, covered 326 distinct configurations (168 for aggregated, 158 for
  disaggregated serving); a case was run with between 17 and 157 of them, HT
  cases still with a perf model built for one rank. By the same score, goodput
  per GPU on that case, the best 3 (LC) or 6 (HT) configurations of each case
  were shortlisted. Added to them were the untuned planner and the candidates
  for the single configuration on LC cases, and a fixed set of 8 (aggregated) or
  9 (disaggregated) configurations, the untuned planner among them, on HT cases.
  The shortlist was run again with seed 0 on the states described next: 5 to 15
  configurations per case, and the one with the highest goodput per GPU is the
  pick. In 20 of the 60 cases, 2 to 8 configurations of the shortlist share that
  highest value exactly; the pick is then the first of them by run name. The
  configuration of 2 picks (D-HT-S06 and D-HT-S08) is not one of the three
  rounds; it comes from an earlier check run that was part of the same ranking.
- **Code state.** The overlay had three states during these runs. The 17 picks
  that set `load_agg_itl_estimate` ran on the final one. The 22 other HT picks
  ran on the state before it, and the 21 other LC picks on the state before
  that, which still had a planner-side correction for attention-DP ranks that
  the pull request no longer has. The seed-0 runs of these 43 picks were not
  repeated on the final state. In their place: between the last two states, 58
  of 58 whole-trace replays of a case with a configuration that does not set
  `load_agg_itl_estimate` gave byte-identical decision records (52 aggregated
  ones on 22 cases, 6 disaggregated ones on 3 cases), and 4 of these 43 picks
  are among those replays (A-HT-S01, A-LC-S08, A-LC-S09 and D-HT-S07). Between
  the first two states, a tick-level comparison with one attention-DP rank found
  no difference, and the 15,886 decision records of 8 LC cases were identical.

## Per-case configuration

Rank and ratio are those of seed 0. "× best rival" is the pick's goodput per GPU
divided by the best goodput per GPU of the five other planners on that case;
above 1 the pick leads, and 1.000 is an exact tie. "Best rival" names every
planner with that best value. "Tied configs" is the number of other
configurations of the case's shortlist with exactly the pick's goodput per GPU;
where it is not 0, the row shows the first of them by run name. The
configuration is a short form explained under [The knobs](#the-knobs), and
`defaults` means no override. Every HT row also sets the 8-rank perf model. The
JSON holds the exact overrides.

| Case | Rank | × best rival | Best rival | Scale events | Tied configs | Configuration |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| A-HT-L01 | 1 | 1.326 | Dynamo-Agent | 5,930 | 0 | `sens=50 hold=1` |
| A-HT-L02 | 3 | 0.816 | Reactive | 51 | 3 | `itl=expected sens=40` |
| A-HT-L03 | 1 | 1.017 | Static | 5 | 2 | `sens=50 hold=1` |
| A-HT-L04 | 1 | 1.015 | Static | 3 | 0 | `sens=100 cooldown=300` |
| A-HT-L05 | 1 | 1.027 | Dynamo-Agent | 126 | 0 | `itl=expected sens=80 cooldown=600` |
| A-HT-S01 | 2 | 0.921 | Dynamo-MPC | 2,073 | 0 | `defaults` |
| A-HT-S02 | 1 | 1.028 | Dynamo-Agent | 19 | 1 | `itl=expected sens=40 cooldown=120` |
| A-HT-S03 | 2 | 0.968 | Dynamo-Agent | 1 | 7 | `itl=expected sens=40 cooldown=120` |
| A-HT-S04 | 2 | 0.959 | Dynamo-MPC | 1,433 | 0 | `itl=expected sens=80 hold=1` |
| A-HT-S05 | 1 | 1.076 | Dynamo-Agent | 1 | 3 | `itl=expected sens=40 cooldown=120` |
| A-HT-S06 | 1.5 | 1.000 | Static | 0 | 3 | `itl=expected sens=20 cooldown=120` |
| A-HT-S07 | 1.5 | 1.000 | Static | 1 | 2 | `thr=only pred=constant int=60 util=2 eligible` |
| A-HT-S08 | 3 | 0.971 | Dynamo-MPC, Static | 8 | 0 | `itl=expected sens=80 hold=1` |
| A-HT-S09 | 1.5 | 1.000 | Static | 0 | 3 | `thr=only pred=constant int=60 util=0.7 eligible` |
| A-HT-S10 | 3 | 0.982 | Reactive | 1 | 1 | `thr=only pred=constant int=60 util=1.3` |
| A-LC-L01 | 1 | 1.015 | Dynamo-MPC | 6,316 | 2 | `sens=50 hold=1` |
| A-LC-L02 | 3 | 0.976 | Dynamo-MPC | 474 | 0 | `itl=expected sens=80 hold=0.5 spacing=1 ratio=0.7` |
| A-LC-L03 | 1 | 1.083 | Dynamo-MPC | 48 | 0 | `sens=100 cooldown=120` |
| A-LC-L04 | 1 | 1.001 | Static | 2 | 0 | `itl=expected sens=100 cooldown=600` |
| A-LC-L05 | 1 | 1.011 | Static | 133 | 0 | `itl=expected sens=100 cooldown=600` |
| A-LC-S01 | 1 | 1.064 | Dynamo-MPC | 1,026 | 0 | `itl=expected sens=80 hold=1` |
| A-LC-S02 | 1 | 1.002 | Dynamo-MPC | 111 | 0 | `itl=expected sens=80 hold=4` |
| A-LC-S03 | 1 | 1.004 | Dynamo-MPC | 72 | 0 | `itl=expected sens=80 hold=2` |
| A-LC-S04 | 2 | 0.967 | Dynamo-Agent | 11,413 | 0 | `sens=80 hold=1` |
| A-LC-S05 | 1 | 1.022 | Dynamo-MPC | 9 | 0 | `itl=expected sens=80 hold=1` |
| A-LC-S06 | 1 | 1.099 | Dynamo-MPC | 4 | 0 | `itl=expected sens=80 hold=1` |
| A-LC-S07 | 1 | 1.143 | Static | 15 | 1 | `itl=expected sens=80` |
| A-LC-S08 | 1.5 | 1.000 | Static | 0 | 2 | `thr=only pred=arima int=60 util=0.7` |
| A-LC-S09 | 1.5 | 1.000 | Static | 0 | 2 | `thr=only pred=constant int=60 util=0.7 eligible` |
| A-LC-S10 | 1 | 1.091 | Static | 5 | 0 | `thr=only pred=arima int=10 util=2` |
| D-HT-L01 | 2 | 0.985 | Dynamo-MPC | 2,793 | 0 | `thr=only pred=constant int=15 util=0.5 eligible` |
| D-HT-L02 | 2 | 0.993 | Dynamo-MPC | 1,941 | 0 | `thr=only pred=constant int=15 util=0.85 eligible` |
| D-HT-L03 | 1 | 1.117 | Static | 37 | 0 | `sens=50 hold=0.5 spacing=1 ratio=0.7` |
| D-HT-L04 | 1 | 1.064 | KEDA | 13 | 0 | `sens=100` |
| D-HT-L05 | 2 | 0.972 | Dynamo-MPC | 163 | 0 | `sens=100 hold=2` |
| D-HT-S01 | 2 | 0.999 | Dynamo-MPC | 602 | 0 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=floor pred=constant int=15 util=1 eligible` |
| D-HT-S02 | 2 | 0.984 | Dynamo-MPC | 338 | 0 | `thr=only pred=kalman int=15 util=0.8 eligible` |
| D-HT-S03 | 1 | 1.012 | Reactive | 376 | 0 | `thr=only pred=constant int=15 util=1.15 eligible` |
| D-HT-S04 | 1 | 1.004 | Dynamo-MPC | 2,003 | 0 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=floor pred=constant int=15 util=1 eligible` |
| D-HT-S05 | 2 | 0.987 | Dynamo-MPC | 42 | 0 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=floor pred=constant int=15 util=1.2 eligible` |
| D-HT-S06 | 2 | 0.985 | Static | 280 | 1 | `sens=100 hold=0.5` |
| D-HT-S07 | 1 | 1.072 | Reactive | 8 | 1 | `sens=100 hold=0.5 spacing=1 ratio=0.7` |
| D-HT-S08 | 2 | 0.968 | Static | 222 | 0 | `sens=100 hold=0.5` |
| D-HT-S09 | 1 | 1.014 | Static | 194 | 0 | `sens=100` |
| D-HT-S10 | 2 | 0.888 | Static | 2,950 | 0 | `sens=100` |
| D-LC-L01 | 1 | 1.155 | Dynamo-MPC | 3,507 | 0 | `thr=only pred=constant int=15 util=0.6 eligible` † |
| D-LC-L02 | 2 | 0.998 | Dynamo-MPC | 4,012 | 0 | `thr=only pred=constant int=15 util=0.75 eligible` † |
| D-LC-L03 | 1 | 1.104 | Dynamo-MPC | 112 | 0 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=floor pred=constant int=15 util=1.5 eligible` † |
| D-LC-L04 | 1 | 1.064 | Static | 13 | 0 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=feedforward pred=kalman int=15 util=0.7 eligible` † |
| D-LC-L05 | 1 | 1.004 | Dynamo-MPC | 409 | 0 | `sens=100 hold=2` |
| D-LC-S01 | 1 | 1.112 | Dynamo-MPC | 560 | 2 | `sens=80` |
| D-LC-S02 | 1 | 1.0001 | Dynamo-MPC | 52 | 0 | `thr=only pred=constant int=60 util=0.65 eligible` † |
| D-LC-S03 | 1 | 1.010 | Dynamo-MPC | 4,434 | 2 | `sens=100 hold=0.5 spacing=1 ratio=0.7` |
| D-LC-S04 | 2 | 0.975 | Dynamo-Agent | 2,394 | 0 | `sens=100 hold=2` |
| D-LC-S05 | 1 | 1.045 | Dynamo-Agent | 220 | 0 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=feedforward pred=kalman int=15 util=0.7 eligible` † |
| D-LC-S06 | 1 | 1.028 | KEDA, Reactive, Static | 138 | 0 | `sens=100 thr=feedforward pred=constant int=15 util=0.7 eligible` † |
| D-LC-S07 | 1 | 1.210 | KEDA, Reactive, Static | 18 | 1 | `sens=100 hold=1` |
| D-LC-S08 | 1 | 1.012 | Reactive | 174 | 2 | `sens=100` |
| D-LC-S09 | 1 | 1.007 | Dynamo-MPC, Static | 72 | 2 | `sens=100` |
| D-LC-S10 | 1 | 1.0004 | Static | 6 | 0 | `thr=only pred=constant int=60 util=2 eligible` † |

† The run's `planner_config` also holds `throughput_rank_aware_capacity: true`,
a field of an earlier state of the pull request that it no longer has (8 picks,
all LC, and the LC runs of the best single disaggregated configuration). With
one attention-DP rank it changed no decision in the comparisons made, and the
overlay now ignores the key. The JSON lists it under
`planner_config_keys_not_in_pr`.

## The knobs

Rows marked PR are fields of
[ai-dynamo/dynamo#19700](https://github.com/ai-dynamo/dynamo/pull/19700), whose
description and documentation say when to use each and what it costs; this
branch's planner has them through the port. The others existed in it before.

| Short form | `planner_config` key | Meaning |
| --- | --- | --- |
| `itl=expected` | `load_agg_itl_estimate` | PR. Aggregated ITL estimate that SLA load scaling compares with the objective. `worst_case` (default) is the duration of a forward pass that carries a typical prefill; `expected` estimates the mean inter-token latency from the share of recent passes that carried prefill; on average it is at or below that mean, and in the replays made for the pull request it was below the measured mean ITL in 16 of 16 runs (by 5% to 68%), so the planner scales up later and scales down sooner than with the default. |
| `cooldown=N` | `load_scale_cooldown_seconds` | PR. After a load-scaling change of a pool, further load-scaling changes of that pool (scale-ups included) are held for N seconds. Each pool of a disaggregated deployment has its own cooldown. 0 (default) disables. |
| `hold=k` | `load_scale_down_hold_share_ticks` | PR. A load-driven scale-down of a pool must be asked for on floor(k × G / g) consecutive load ticks, with G the GPUs of the ready fleet and g the GPUs of one replica of the pool. 0 (default) disables. |
| `spacing=f` | `load_scale_down_spacing_request_factor` | PR. Minimum time between two load-driven scale-downs of the same pool, as a multiple of the observed mean request duration (at most 600 s). 0 (default) disables. |
| `ratio=r` | `load_scale_down_min_completion_ratio` | PR. Load-driven scale-downs are held while, over the last traffic window, fewer requests completed than r times the requests that arrived. Unset (default) disables. |
| `util=u` | `throughput_target_utilization` | PR. Share of the per-worker capacity that throughput sizing plans for: replicas = ceil(demand / (u × capacity)). Below 1 leaves headroom, above 1 plans fewer replicas than the perf model asks for. Default 1.0, at most 2. |
| `eligible` | `throughput_require_eligible_capacity` | PR. `true`: a pool is not sized from a capacity estimate that misses the objectives; while it misses, the pool has no throughput lower bound. Default `false`. |
| `thr=floor`, `thr=feedforward` | `throughput_mode` | PR. How throughput scaling combines with load scaling when both are on. `floor` (default, shown as `thr=floor`): the replica count sized on a throughput tick is a lower bound for load scaling. `feedforward`: that count is applied only when load scaling scales a pool up or the demand has risen, and an idle deployment steps down to it. |
| `sens=N` | `load_scaling_down_sensitivity` | Existing field. How eagerly SLA load scaling removes replicas, 0 to 100 (100 removes most eagerly). The gym's default is 80. |
| `thr=only` | `enable_load_scaling` | Existing field, set to `false`: load scaling is off and throughput scaling alone sizes the fleet. The gym's default is `true`. |
| `thr=floor`, `thr=feedforward`, `thr=only` | `enable_throughput_scaling` | Existing field, set to `true` in every row with a `thr=` entry. The gym's default is `false` (load scaling only). |
| `pred=name` | `load_predictor` | Existing field. Predictor of the next interval's load that throughput scaling sizes for (`constant`, `arima` or `kalman` in the picks). |
| `int=N` | `throughput_adjustment_interval_seconds` | Existing field. Seconds between two throughput-scaling decisions. |
| not shown | `max_throughput_scaling_replicas` | Existing field. Largest replica-count change of a component from one throughput-scaling decision. 64 in every row with a `thr=` entry. |
| not shown | `ais_perf_model` | Existing field. Set in every HT row to build the planner's perf model for 8 attention-DP ranks; the JSON holds the mapping. Its form with `roles` is this branch's; the pull request's tree accepts it and marks it deprecated (read in the code, not run). |

## JSON fields

`provenance` names the sources. `summary` holds the numbers of
[Summary](#summary); a `single_configs` entry has the run label of the
configuration, the `planner_config` of its LC runs and, in `ht_runs_add` and
`ht_runs_omit`, the keys in which its HT runs differ. A topology's
`seed1.picks_with_seed1_run_by_planner_code` groups the picks that have a
seed-1 run by `planner_code`, the state their seed-0 run was made on, and not
by `planner_code_seed1`. `seed_check` and
`holdout_check` hold the numbers quoted under [Limits](#limits). Each record of
`cases` has these fields:

| Field | Meaning |
| --- | --- |
| `case_id`, `topology`, `regime` | The leaderboard case, `aggregated` or `disaggregated`, `HT` or `LC`. |
| `planner_config` | The overrides of the pick exactly as run, to be merged into `backend.planner_config` of the case. |
| `planner_config_keys_not_in_pr` | Keys of `planner_config` that the pull request does not define (†). |
| `run_label` | Name of the run in the experiment. It cannot be resolved from this branch. |
| `planner_code` | State of the overlay the seed-0 run was made on: `final`, `previous` (the one before) or `earlier` (the one before that); see Code state. |
| `goodput_per_gpu`, `good_rate`, `gpu_hours`, `scale_events` | Metrics of the seed-0 run. |
| `rank`, `ratio_to_best_rival` | Rank of that run in Dynamo-planner's seat, and its goodput per GPU divided by the best of the five other planners. |
| `best_rivals`, `best_rival_goodput_per_gpu` | Every other planner with the best goodput per GPU on the case, and that value. |
| `rank_seed1`, `goodput_per_gpu_seed1`, `planner_code_seed1` | The same configuration run with seed 1; `null` while that run does not exist. |
| `configurations_compared` | Number of configurations of the case's shortlist with a finished seed-0 run. |
| `same_score_configurations` | The other configurations of the shortlist with exactly the pick's goodput per GPU: run label, short form, scale events. |
| `untuned` | The run with no override on the planner code of these runs: goodput per GPU, good rate, rank in Dynamo-planner's seat. |
| `leaderboard_dynamo` | The Dynamo-planner row the leaderboard had for the case before (one untuned configuration), same three values. |

## Limits

- **The selection is in-sample.** A pick is the best of 5 to 15 runs on the case
  it is scored on, and those were shortlisted by the same score on the same case
  from the 17 to 157 configurations of the exploration, so the per-case ranks
  are optimistic. Of the 36 picks at rank 1, 8 lead the best rival by less than
  1%. A transfer check on 24 hold-out cases gave each hold-out case the
  configuration picked for its matching case. Per topology there are 12 of them:
  7 take another day of the same trace source, 1 another window of the same day
  and 4 the same short trace with a new seed and a rescaled request rate.

  | Hold-out, mean rank over 12 cases | Aggregated | Disaggregated |
  | --- | ---: | ---: |
  | Per-case configuration, transferred from the matching case | 1.667 | 1.542 |
  | One configuration per topology | 2.000 | 2.042 |
  | Untuned | 2.417 | 2.625 |

  These ranks are among five planners and do not compare with the tables above:
  the other four were run on the hold-out cases, and the Dynamo-Agent has no
  hold-out runs. The suite was not new: it had been scored three times before,
  on earlier versions of this logic; the per-case configurations were not tuned
  on it. The check predates the final code. It transferred the picks of that
  time: 12 of the 24 set the knobs of today's pick of the matching case (10 of
  12 LC, 2 of 12 HT; 10 are identical, the others differ in the perf model or in
  the removed key). Its single disaggregated configuration used `util=0.7`. Its
  HT cases used a perf model built for one rank; 5 of the 12 HT configurations
  and its single disaggregated configuration also set the planner-side rank
  factor that the pull request no longer has. The `itl=expected` estimate, set
  by its single aggregated configuration and by 7 of the 12 transferred
  aggregated ones, changed afterwards: between the last two states of the
  overlay, 34 of 98 replays with it made other decisions. The check was not
  repeated on the final code.
- **A per-case choice needs the trace to be known.** The step from the best
  single configuration to the per-case one (aggregated 2.483 to 1.483;
  disaggregated 2.100 to 1.367) is available only when the best configuration of
  a trace is known in advance.
- **Ties between configurations.** On 20 cases the configuration listed is one
  of 2 to 8 with exactly the same goodput per GPU (column "Tied configs"), so
  not every knob in such a row had an effect; the JSON names the others under
  `same_score_configurations`. On D-LC-S01 the untuned run is one of them: the
  listed `sens=80` sets the gym's default value.
- **Ties with Static.** 5 picks have exactly Static's goodput per GPU and share
  its rank (A-HT-S06, A-HT-S07, A-HT-S09, A-LC-S08 and A-LC-S09). 4 of them made
  no scale event (A-HT-S06, A-HT-S09, A-LC-S08 and A-LC-S09): the planner kept
  the starting fleet.
- **Target utilization above 1.** 7 picks set `util` above 1 and so plan fewer
  replicas than the perf model asks for; 3 of them are at the field's maximum of
  2 (A-HT-S07, A-LC-S10 and D-LC-S10). Fewer GPUs can raise the score while SLO
  success falls: on A-LC-S10 the pick's good rate is 37.1% against 84.2%
  untuned. Such values follow from this scoring rule and are not a recommended
  setting. Both counts depend on the tie-break: on A-HT-S07, A-HT-S09, A-HT-S10,
  A-LC-S08 and A-LC-S09 a tied configuration has another `util`, and with
  another choice among tied configurations 7 to 10 picks would be above 1 and 2
  to 6 at 2.
- **Goodput per GPU is not SLO success.** The picks are chosen for the
  leaderboard's score. Their mean good rate is 66.49% on aggregated serving
  (untuned on the same code: 77.45%; the leaderboard's row before: 81.23%) and
  77.86% on disaggregated serving (untuned on the same code: 66.28%; the
  leaderboard's row before: 62.33%). 34 of the 60 picks have a lower good rate
  than the untuned run on their case (24 of 30 aggregated, 10 of 30
  disaggregated), among them all 17 picks with `itl=expected` (mean good rate
  70.2% against 85.1% untuned).
- **No cold start.** Every case configuration sets `cold_start_delay_s: 0`. 14
  picks make more than 1,000 scale events (the most: A-LC-S04 with 11,413). The
  picks were not run with a start-up delay.
- **Replaying.** The planner has the eight fields, and a replay stops on a
  `planner_config` key that `PlannerConfig` does not define.
  [dynamo-planner-config.json](../../../configs/60traces/dynamo-planner-config.json)
  holds the picks without the removed key (†), and `scripts/prepare_comparison.py`
  merges a case's mapping into its Dynamo-planner job. The recorded numbers
  repeat only at commit `451acbce6d`, with its planner port, its simulator and
  the hash key fixed (seed 0); without the fixed key that commit's
  Dynamo-planner results vary from run to run. To repeat them, check out that
  commit and follow its copy of
  [reproducibility](../../../docs/reproducibility.md#dynamo-planners-row). On
  this tree the same 60 jobs run Dynamo's own Planner, which has the pull
  request merged, on the simulator release that Dynamo pins, and there is no
  key to fix: that is a new measurement, not a repeat of these numbers. The
  port sat on the planner of commit `92d38b4ada`, which is the planner of
  Dynamo main at `45e30e07a4` (2026-10-27); main's planner had changed since,
  so the port did not decide as main does in every case (example: main's
  GPU-ceiling clamp no longer grows the decode pool of a disaggregated
  deployment). When the picks were made, neither the pull request's own tree
  nor main had been run in the gym.
- **The untuned row is not the row the leaderboard had before.** With no knob
  set, the overlay decided as the planner of commit `92d38b4ada` in every
  comparison made; the planner source is the same at the commit of the runs and
  at that commit. On the 30 LC cases the two rows have the same goodput per GPU
  on 16 cases and differ by at most 0.90% (D-LC-L01) on the others, within the
  run-to-run differences that the reproducibility page reports for Dynamo-planner. On
  the 30 HT cases the untuned run builds the perf model for 8 ranks and
  registers the engine's KV capacity per rank, as the pull request does, while
  that row used the gym's default model: goodput per GPU differs by between
  -55.6% and +35.0%.
- **Two seeds only.** All 60 picks have a seed-1 run. Two seeds are two runs,
  not a distribution. Of all shortlist runs, picks or not, 175 have both seeds
  (145 on LC and 30 on HT cases). Between the two seeds their goodput per GPU is
  the same in 79, differs by more than 1% in 7 and by at most 6.3%
  (`sens=100 hold=0.5 spacing=1 ratio=0.7 thr=feedforward pred=constant int=15 util=0.85 eligible`
  on D-LC-L03), so a lead of under 1% may not hold with another seed. Repeating
  the selection with seed 1 among the shortlist runs that have one gives the
  pick again on 29 of 30 cases; another configuration is higher on A-LC-L01
  (`defaults`).
- **A removed key.** 8 LC picks and the LC runs of the best single disaggregated
  configuration were run with `throughput_rank_aware_capacity: true` (marked †
  above). Drop the key when applying them to the pull request's code.
