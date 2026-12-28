<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Per-case planner configuration for Dynamo-planner

For each of the 60 leaderboard cases, this directory records the
`planner_config` overrides that Dynamo-planner runs on that case, the metrics of
that run and how it ranks against the other five planners. The Dynamo-planner
row of the [leaderboard](../README.md) is these configurations, replayed from
[dynamo-planner-config.json](../../../configs/60traces/dynamo-planner-config.json)
on 2026-12-07 (UTC) on simulator `aisim 0.15.0.dev202611230000000114` (build 114
below), the release that Dynamo pins. The record also holds the per-case
settings of KEDA and Reactive
([keda-config.json](../../../configs/60traces/keda-config.json) and
[reactive-config.json](../../../configs/60traces/reactive-config.json)), which
are their leaderboard rows, beside the runs with their default settings.

Each configuration was selected on its own case by goodput per GPU, the score
that ranks it, so every rank of a per-case configuration below is in-sample (see
[Limits](#limits)). The selection made on the earlier simulator build is in this
file's git history.

| File | Contents |
| --- | --- |
| [per-case-planner-config.json](per-case-planner-config.json) | Provenance, the summary below, one record per case for Dynamo-planner (the exact overrides, the run's metrics and rank, the untuned run) and one per case for KEDA and for Reactive (the settings, the run's metrics and rank, the run with the default settings). The fields are listed under [JSON fields](#json-fields) |

Both files are written by one script from the three configuration files, the
leaderboard's run CSVs and saved results, and the results of the selection runs.
The script and the selection runs are not part of this branch.

## Summary

Ranks follow [the ranking rules](../../../README.md#the-ranking-rules) as the
[current standings](../../../README.md#current-standings) apply them: within a
case the six planners are ranked by goodput per GPU, exact ties share the
average rank, and the mean is taken over the 30 cases of a topology.
The scores of Dynamo-planner, KEDA, Reactive, Static and Dynamo-MPC are their
rows of [aggregated-runs.csv](../aggregated-runs.csv) and
[disaggregated-runs.csv](../disaggregated-runs.csv); Dynamo-MPC's are its
per-trace runs. Dynamo-Agent's score is that of its earlier results, which the
leaderboard has replaced since, so the ranks below differ from the current
standings (see [Limits](#limits)). Each row below takes its planner's seat in
turn; the other five planners keep these scores. "Cases at rank 1" counts
untied first places.

### Aggregated serving, 30 cases

| Dynamo-planner | Mean rank ↓ | HT | LC | Cases at rank 1 | Mean good rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untuned | 5.033 | 5.200 | 4.867 | 0 | 80.36% |
| Per-case configuration | 2.167 | 2.767 | 1.567 | 12 | 67.71% |

### Disaggregated serving, 30 cases

| Dynamo-planner | Mean rank ↓ | HT | LC | Cases at rank 1 | Mean good rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untuned | 4.450 | 4.833 | 4.067 | 4 | 54.26% |
| Per-case configuration | 1.667 | 2.067 | 1.267 | 19 | 75.46% |

- **Untuned** sets no `planner_config` key: the gym's defaults for
  Dynamo-planner, which are SLA load scaling alone with `sens=80` and `tick=5`
  (short forms as in [The knobs](#the-knobs)), and on HT cases no 8-rank perf
  model. One run per case on build 114.
- **Per-case configuration** uses the configurations listed under [Per-case
  configuration](#per-case-configuration). These are the runs of the
  leaderboard's Dynamo-planner row; the [current
  standings](../../../README.md#current-standings) rank the same runs against
  Dynamo-Agent's newer results (see [Limits](#limits)).

### KEDA and Reactive

The same rule for KEDA and for Reactive, with the adapter's default settings on
every case and with the per-case settings of the leaderboard. "Cases" is the
number of cases a row covers.

**Aggregated serving**

| Planner | Settings | Cases | Mean rank ↓ | HT | LC | Cases at rank 1 | Mean good rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KEDA | Default settings | 30 | 5.500 | 5.267 | 5.733 | 0 | 30.60% |
| KEDA | Per-case settings | 30 | 2.500 | 2.267 | 2.733 | 6 | 66.07% |
| Reactive | Default settings | 30 | 5.300 | 4.867 | 5.733 | 0 | 31.53% |
| Reactive | Per-case settings | 30 | 2.883 | 2.300 | 3.467 | 6 | 64.08% |

**Disaggregated serving**

| Planner | Settings | Cases | Mean rank ↓ | HT | LC | Cases at rank 1 | Mean good rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KEDA | Default settings † | 29 | 5.224 | 4.929 | 5.500 | 0 | 65.21% |
| KEDA | Per-case settings | 30 | 3.117 | 2.933 | 3.300 | 3 | 72.55% |
| Reactive | Default settings † | 29 | 4.862 | 4.429 | 5.267 | 0 | 62.87% |
| Reactive | Per-case settings | 30 | 2.850 | 2.833 | 2.867 | 0 | 72.58% |

† The default rows of disaggregated serving cover 29 cases: on D-HT-L01 neither
default run finished, so that case has no default result. Over the same 29 cases
the per-case settings have a mean rank of 3.086 (KEDA) and 2.845 (Reactive) and
a mean good rate of 72.90% and 73.67%.

On D-HT-L01, five KEDA / Reactive settings (both defaults and three tuned ones)
did not finish within their 7.7-15 h job limits; the two defaults were stopped
37-40 % of the way through the 24 h trace. These settings shrink the decode pool
to one worker and keep it there, so prefill-to-decode handoffs pile up on that
worker; simulator build 114 then re-scans that worker's waiting queue from the
head every time a handoff is activated (the dominant cost on this trace, about
two thirds of replay CPU where we profiled it) and also walks its
pending-handoff table on every decode pass, so replay time grows with the
backlog. Both scans are removed upstream by ai-dynamo/aisim#795 (#1130 extends
the queue fix to handoffs activated out of order), but no published simulator
build includes them yet. With the two changes backported to build 114, the two
default settings finish at 0.8 % (Reactive) and 1.6 % (KEDA) of Static's goodput
per GPU; those numbers come from a patched binary and are not leaderboard
entries.

## How the configurations were selected

- **What was changed.** For Dynamo-planner only `backend.planner_config` of the
  case's job, for KEDA and Reactive only the `config` of the autoscaler.
  `scripts/prepare_comparison.py` merges a case's mapping from the three files
  into its job.
- **HT cases.** The HT engines have 8 attention-DP ranks. Every Dynamo-planner
  configuration compared on an HT case builds the planner's perf model for 8
  ranks (`ais_perf_model` with `attention_dp: 8` for each role). LC engines have
  one rank, and the LC configurations do not set the key.
- **Configurations compared.** All on build 114, by goodput per GPU on the case
  itself. Dynamo-planner: 15 to 288 distinct configurations with a finished run
  per case, 11,283 in total; fewer than 60 only on A-HT-S04 (22), D-HT-L01 (15),
  D-HT-L02 (19) and D-HT-S04 (18). KEDA: 12 to 193 settings per case, 9,584 in
  total. Reactive: 11 to 151, 7,323 in total. The counts include the default
  settings where their run finished. The Dynamo-planner counts leave out the
  runs that were never candidates, among them repeat runs, the perturbation runs
  of the second check and 1,109 probe runs that tried further settings on 20
  cases.
- **Dynamo-planner.** The pick of a case is the configuration with the highest
  goodput per GPU on that case among the configurations that passed two checks.
  First, a second run of the same configuration had to give the same score (56
  of 60 picks; for the other 4, which the second check put in the place of a
  higher-scoring configuration, the run that was repeated is that of the
  higher-scoring configuration, and the pick's own score is repeated by its
  leaderboard run). Second, runs next to it had to support the score. For 42
  picks these are runs with another sample window of the perf model's regression
  fit: in them the pick has the best mean score of its case's shortlist, to
  within 0.5%. For 14 picks, which have fewer than two such runs with a changed
  replay, it is a configuration that differs in one key and reaches at least
  0.98 of the pick's score. For 10 of these 14, the runs of the same settings at
  two other `tick` values also had to reach 0.98 of the pick's score each. The 4
  picks without a scale event equal Static and needed no second check. On 49 of
  the 60 cases the pick has the highest goodput per GPU of all configurations
  compared on the case. On the other 11, 1 to 12 compared configurations scored
  higher, the highest of them by 0.09% to 31.9% (A-HT-L01). They were not
  selected: they failed the second check, or their lead, on the score and in the
  runs next to it, was not above the 0.5% that a replacement needed. The JSON
  has the count per case.
- **KEDA and Reactive.** The setting with the highest goodput per GPU on the
  case among the settings that finished on it. On 17 KEDA and 16 Reactive cases
  several settings share that value exactly, and one of them is recorded.
- **Leaderboard runs.** Each selected configuration, and Static, was run again
  for the leaderboard on 2026-12-07 (UTC). In 240 of the 240 runs (60 each of
  Dynamo-planner, KEDA, Reactive and Static) the goodput per GPU is exactly that
  of the selection run. The numbers below are those of the leaderboard runs.

## Per-case configuration

"× best rival" is the pick's goodput per GPU divided by the best goodput per GPU
of the five other planners on that case; above 1 the pick leads, and 1.000 is an
exact tie. "Best rival" names every planner with that best value. The
configuration is a short form explained under [The knobs](#the-knobs), and
`defaults` means no override. Every HT row also sets the 8-rank perf model. The
JSON holds the exact overrides.

| Case | Rank | × best rival | Best rival | Scale events | Configuration |
| --- | ---: | ---: | --- | ---: | --- |
| A-HT-L01 | 3 | 0.714 | Reactive | 5,759 | `sens=35` |
| A-HT-L02 | 4 | 0.952 | Reactive | 2,396 | `target=load hold=0 cooldown=0 kv_up=0.05 kv_down=0.025 tick=10` |
| A-HT-L03 | 2 | 0.969 | KEDA | 4 | `sens=50 cooldown=1800 tick=3` |
| A-HT-L04 | 3 | 0.988 | Reactive | 1 | `sens=50 cooldown=900 tick=20` |
| A-HT-L05 | 2 | 0.991 | KEDA | 48 | `itl=expected sens=100 cooldown=1800` |
| A-HT-S01 | 2 | 0.988 | Reactive | 2,769 | `target=load hold=0 cooldown=0 kv_up=0.1 kv_down=0.05 tick=3` |
| A-HT-S02 | 1 | 1.015 | Dynamo-Agent | 5 | `itl=expected sens=20 cooldown=3600 tick=2` |
| A-HT-S03 | 5 | 0.829 | KEDA | 0 | `itl=expected sens=20 cooldown=120` |
| A-HT-S04 | 4 | 0.934 | Dynamo-MPC | 563 | `itl=expected sens=60 hold=4` |
| A-HT-S05 | 3 | 0.969 | KEDA | 2 | `target=load hold=100 cooldown=600 kv_up=0.4 kv_down=0 tick=10` |
| A-HT-S06 | 1 | 1.007 | KEDA | 1 | `target=load hold=100 cooldown=600 kv_up=0.57 kv_down=0 tick=10` |
| A-HT-S07 | 1 | 1.051 | Reactive | 5 | `sens=100 cooldown=1800` |
| A-HT-S08 | 3.5 | 0.9999 | KEDA | 0 | `thr=only pred=constant int=60 util=0.7 eligible` |
| A-HT-S09 | 4 | 0.981 | Dynamo-Agent | 16 | `itl=expected sens=85` |
| A-HT-S10 | 3 | 0.995 | Reactive | 353 | `thr=only pred=constant int=5 util=2` |
| A-LC-L01 | 2 | 0.934 | Reactive | 10,749 | `sens=80 hold=0.5 spacing=1 ratio=0.7 tick=1` |
| A-LC-L02 | 1 | 1.010 | Dynamo-MPC | 724 | `thr=only pred=constant int=60 util=0.4` |
| A-LC-L03 | 1 | 1.043 | KEDA | 36 | `sens=90 cooldown=120 ratio=0.7` |
| A-LC-L04 | 1 | 1.011 | Reactive | 4 | `itl=expected sens=100 cooldown=300 tick=1` |
| A-LC-L05 | 2 | 0.999 | KEDA | 131 | `itl=expected sens=100 cooldown=600` |
| A-LC-S01 | 1 | 1.181 | KEDA | 4,630 | `target=load hold=0 cooldown=0 kv_up=0.05 kv_down=0.025 tick=3` |
| A-LC-S02 | 1 | 1.004 | KEDA | 41 | `thr=only pred=constant int=120 util=0.45` |
| A-LC-S03 | 1 | 1.020 | Dynamo-MPC | 96 | `itl=expected sens=80 hold=3 tick=2` |
| A-LC-S04 | 2 | 0.969 | Dynamo-Agent | 9,917 | `sens=100 hold=4` |
| A-LC-S05 | 1 | 1.032 | Dynamo-MPC | 17 | `itl=expected sens=90 hold=2` |
| A-LC-S06 | 1 | 1.033 | Dynamo-MPC | 1 | `itl=expected sens=20 cooldown=120` |
| A-LC-S07 | 1 | 1.118 | Dynamo-MPC, Static, KEDA, Reactive | 21 | `itl=expected sens=80` |
| A-LC-S08 | 3 | 1.000 | Dynamo-MPC, Static, KEDA, Reactive | 0 | `thr=only pred=arima int=60 util=0.7` |
| A-LC-S09 | 2.5 | 1.000 | Static, KEDA, Reactive | 0 | `thr=only pred=constant int=60 util=0.7 eligible` |
| A-LC-S10 | 3 | 0.997 | KEDA, Reactive | 15 | `target=load hold=0 cooldown=0 kv_up=12.8 kv_down=6.4 tick=10` |
| D-HT-L01 | 1 | 1.002 | Dynamo-MPC | 2,767 | `thr=only pred=constant int=15 util=0.5 eligible` |
| D-HT-L02 | 3 | 0.562 | Dynamo-Agent | 2,848 | `thr=only pred=constant int=15 util=0.7 eligible` |
| D-HT-L03 | 3 | 0.878 | Dynamo-Agent | 401 | `target=load hold=0 cooldown=0 kv_up=100 kv_down=0 queue_up=5000 queue_down=0 tick=10` |
| D-HT-L04 | 1 | 1.003 | Reactive | 34 | `thr=only pred=kalman int=15 util=0.8 eligible` |
| D-HT-L05 | 1 | 1.013 | Reactive | 81 | `sens=80 hold=2` |
| D-HT-S01 | 1 | 1.001 | Reactive | 1,474 | `target=load hold=0 cooldown=0 kv_up=100 kv_down=0 queue_up=10000 queue_down=0 tick=2` |
| D-HT-S02 | 3 | 0.818 | Dynamo-Agent | 878 | `sens=5 hold=0.5 spacing=1 ratio=0.7 tick=2 thr=floor pred=constant int=15 util=0.6 eligible` |
| D-HT-S03 | 2 | 0.835 | Dynamo-Agent | 57 | `thr=only pred=constant int=60 util=0.9 eligible` |
| D-HT-S04 | 1 | 1.014 | Dynamo-Agent | 2,058 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=floor pred=constant int=15 util=1 eligible` |
| D-HT-S05 | 4 | 0.633 | Dynamo-Agent | 34 | `thr=only pred=constant int=60 util=0.8 eligible` |
| D-HT-S06 | 4 | 0.756 | Dynamo-Agent | 2 | `target=load hold=100 cooldown=0 kv_up=100 kv_down=0 queue_up=20000 queue_down=0 tick=3` |
| D-HT-S07 | 1 | 1.041 | Reactive | 40 | `sens=100 hold=0.5 spacing=1 ratio=0.7 thr=feedforward pred=constant int=15 util=0.85 eligible` |
| D-HT-S08 | 2 | 0.995 | KEDA | 82 | `tick=3 thr=only pred=constant int=15 util=2 eligible` |
| D-HT-S09 | 1 | 1.033 | KEDA | 298 | `sens=80 hold=0.5 tick=1` |
| D-HT-S10 | 3 | 0.993 | KEDA | 12 | `target=load hold=0 cooldown=0 kv_up=100 kv_down=0 queue_up=1280000 queue_down=0 tick=10` |
| D-LC-L01 | 1 | 1.137 | Dynamo-MPC | 3,482 | `thr=only pred=constant int=15 util=0.55 eligible` |
| D-LC-L02 | 2 | 0.997 | Dynamo-MPC | 892 | `thr=only pred=constant int=60 util=0.75 eligible` |
| D-LC-L03 | 1 | 1.020 | KEDA | 43 | `tick=2 thr=only pred=constant int=120 util=0.7 eligible` |
| D-LC-L04 | 1 | 1.0002 | Reactive | 6 | `sens=90 hold=0.5 tick=3` |
| D-LC-L05 | 1 | 1.019 | Reactive | 615 | `sens=100 hold=2 tick=3` |
| D-LC-S01 | 1 | 1.051 | Reactive | 554 | `defaults` |
| D-LC-S02 | 1 | 1.001 | Dynamo-MPC | 178 | `thr=only pred=kalman int=15 util=0.65 eligible` |
| D-LC-S03 | 1 | 1.013 | Dynamo-MPC | 4,402 | `sens=100` |
| D-LC-S04 | 2 | 0.981 | Dynamo-Agent | 2,110 | `sens=100 hold=4` |
| D-LC-S05 | 1 | 1.028 | Reactive | 258 | `sens=100 hold=0.5 spacing=1 ratio=0.7 tick=3` |
| D-LC-S06 | 1 | 1.032 | Reactive | 176 | `sens=100 tick=2 thr=feedforward pred=constant int=15 util=0.7 eligible` |
| D-LC-S07 | 1 | 1.102 | Reactive | 20 | `sens=100 hold=1` |
| D-LC-S08 | 1 | 1.021 | Reactive | 356 | `sens=100 tick=2 thr=feedforward pred=constant int=15 util=0.85 eligible` |
| D-LC-S09 | 1 | 1.011 | Reactive | 146 | `sens=100 tick=2` |
| D-LC-S10 | 3 | 0.992 | KEDA | 4 | `tick=20 thr=only pred=constant int=60 util=2 eligible` |

## The knobs

Every key is a field of Dynamo's `PlannerConfig`
(`components/src/dynamo/planner/config/planner_config.py`), and the meanings
follow the documentation of the fields. "The gym's default" is the value the gym
sets when a mapping does not; "default" alone is the field's own.

| Short form | `planner_config` key | Meaning |
| --- | --- | --- |
| `target=load` | `optimization_target` | Scaling optimization target. The gym's default is `sla`: the planner uses the AISimulate performance model to target the TTFT and ITL objectives of the case. `load` uses user-defined thresholds on the prefill queue tokens and on the decode KV utilization, the next four keys. |
| `kv_up=x` | `decode_scale_up_kv_rate` | Decode KV utilization percentage, 0 to 100, that triggers scale-up when the target is `load`. |
| `kv_down=x` | `decode_scale_down_kv_rate` | Decode KV utilization percentage, 0 to 100, that allows scale-down when the target is `load`. |
| `queue_up=N` | `prefill_scale_up_queue_tokens` | Prefill queue token count that triggers scale-up when the target is `load`. |
| `queue_down=N` | `prefill_scale_down_queue_tokens` | Prefill queue token count that allows scale-down when the target is `load`. |
| `tick=N` | `load_adjustment_interval_seconds` | Seconds between two load-scaling decisions. The perf model is tuned from live observations at the same interval, also when throughput scaling alone is on. The gym's default is 5. |
| `itl=expected` | `load_agg_itl_estimate` | Aggregated ITL estimate that SLA load scaling compares with the objective. `worst_case` (default) is the duration of a forward pass that carries a typical prefill; `expected` estimates the mean inter-token latency from the share of recent passes that carried prefill, and on average it is at or below that mean. |
| `sens=N` | `load_scaling_down_sensitivity` | How eagerly SLA load scaling removes replicas, 0 to 100 (100 removes most eagerly). The gym's default is 80. |
| `hold=k` | `load_scale_down_hold_share_ticks` | A load-driven scale-down of a pool must be asked for on floor(k × G / g) consecutive load ticks, with G the GPUs of the ready fleet and g the GPUs of one replica of the pool. 0 (default) disables. |
| `cooldown=N` | `load_scale_cooldown_seconds` | After a load-scaling change of a pool, further load-scaling changes of that pool (scale-ups included) are held for N seconds. Each pool of a disaggregated deployment has its own cooldown. 0 (default) disables. |
| `spacing=f` | `load_scale_down_spacing_request_factor` | Minimum time between two load-driven scale-downs of the same pool, as a multiple of the observed mean request duration (at most 600 s). 0 (default) disables. |
| `ratio=r` | `load_scale_down_min_completion_ratio` | Load-driven scale-downs are held while, over the last traffic window, fewer requests completed than r times the requests that arrived. Unset (default) disables. |
| `thr=only` | `enable_load_scaling` | Set to `false`: load scaling is off and throughput scaling alone sizes the fleet. The gym's default is `true`. |
| `thr=floor`, `thr=feedforward`, `thr=only` | `enable_throughput_scaling` | Set to `true` in every row with a `thr=` entry. The gym's default is `false` (load scaling only). |
| `thr=floor`, `thr=feedforward` | `throughput_mode` | How throughput scaling acts next to load scaling when both are on. `floor` (default, shown as `thr=floor`): the replica count sized on a throughput tick is a lower bound for load scaling. `feedforward`: that count is applied only when load scaling scales a pool up or the demand has risen, and an idle deployment steps down to it. |
| `pred=name` | `load_predictor` | Predictor of the next interval's load that throughput scaling sizes for (`constant`, `arima` or `kalman` in the picks). |
| `int=N` | `throughput_adjustment_interval_seconds` | Seconds between two throughput-scaling decisions. |
| `util=u` | `throughput_target_utilization` | Share of the per-worker capacity that throughput sizing plans for: replicas = ceil(demand / (u × capacity)). Below 1 leaves headroom, above 1 plans fewer replicas than the perf model asks for. Default 1.0, at most 2. |
| `eligible` | `throughput_require_eligible_capacity` | `true`: a pool is not sized from a capacity estimate that misses the objectives; while it misses, the pool has no throughput lower bound. Default `false`. |
| not shown | `max_throughput_scaling_replicas` | Largest replica-count change of a component from one throughput-scaling decision. 64 in every row with a `thr=` entry. |
| not shown | `ais_perf_model` | Set in every HT row to build the planner's perf model for 8 attention-DP ranks; the JSON holds the mapping. It uses the form with `roles`, which `PlannerConfig` accepts and documents as deprecated. |

## KEDA and Reactive per case

The settings themselves are in the two configuration files and under
`autoscalers` in the JSON. "× default" is the goodput per GPU with the per-case
settings divided by that with the default settings on the same case; the rank is
that of the per-case settings.

| Case | KEDA rank | KEDA × default | KEDA scale events | Reactive rank | Reactive × default | Reactive scale events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A-HT-L01 | 2 | 2.818 | 2,001 | 1 | 1.718 | 18,213 |
| A-HT-L02 | 3 | 1.326 | 23 | 1 | 1.022 | 3,748 |
| A-HT-L03 | 1 | 5.341 | 13 | 3 | 1.131 | 3 |
| A-HT-L04 | 2 | 1.319 | 1 | 1 | 1.206 | 3 |
| A-HT-L05 | 1 | 3.533 | 3 | 4 | 1.225 | 112 |
| A-HT-S01 | 3 | 1.365 | 917 | 1 | 1.435 | 3,037 |
| A-HT-S02 | 3 | 1.052 | 12 | 4 | 1.059 | 45 |
| A-HT-S03 | 1 | 1.450 | 15 | 3 | 1.708 | 1 |
| A-HT-S04 | 5 | 1.082 | 178 | 3 | 1.009 | 12,277 |
| A-HT-S05 | 1 | 1.861 | 2 | 2 | 2.259 | 2 |
| A-HT-S06 | 2 | 4.067 | 1 | 3 | 6.416 | 1 |
| A-HT-S07 | 4 | 2.027 | 5 | 2 | 2.189 | 1 |
| A-HT-S08 | 1 | 1.186 | 2 | 3.5 | 1.215 | 0 |
| A-HT-S09 | 3 | 2.087 | 1 | 2 | 2.415 | 1 |
| A-HT-S10 | 2 | 1.002 | 1 | 1 | 1.004 | 69 |
| A-LC-L01 | 3 | 1.697 | 345 | 1 | 3.240 | 12,855 |
| A-LC-L02 | 4 | 1.127 | 33 | 3 | 1.001 | 4,238 |
| A-LC-L03 | 2 | 7.531 | 1 | 3 | 5.653 | 3 |
| A-LC-L04 | 3.5 | 1.115 | 0 | 2 | 1.041 | 6 |
| A-LC-L05 | 1 | 1.304 | 3 | 3.5 | 1.047 | 0 |
| A-LC-S01 | 2 | 2.052 | 1,066 | 5.5 | 1.470 | 0 |
| A-LC-S02 | 2 | 1.110 | 3 | 5 | 1.103 | 15,785 |
| A-LC-S03 | 3 | 4.474 | 6 | 5 | 4.649 | 1 |
| A-LC-S04 | 4 | 1.011 | 150 | 5 | 1.042 | 373 |
| A-LC-S05 | 3 | 5.214 | 2 | 4.5 | 5.199 | 0 |
| A-LC-S06 | 3 | 8.920 | 1 | 4 | 31.920 | 1 |
| A-LC-S07 | 3.5 | 1.947 | 0 | 3.5 | 2.108 | 0 |
| A-LC-S08 | 3 | 1.361 | 0 | 3 | 1.725 | 0 |
| A-LC-S09 | 2.5 | 1.295 | 0 | 2.5 | 2.058 | 0 |
| A-LC-S10 | 1.5 | 1.739 | 1 | 1.5 | 1.738 | 1 |
| D-HT-L01 | 4 | † | 958 | 3 | † | 7,577 |
| D-HT-L02 | 4 | 1.000 | 354 | 2 | 1.082 | 218 |
| D-HT-L03 | 4.5 | 42.476 | 0 | 2 | 43.534 | 687 |
| D-HT-L04 | 4 | 1.043 | 26 | 2 | 1.073 | 9 |
| D-HT-L05 | 3 | 1.035 | 153 | 2 | 1.191 | 3 |
| D-HT-S01 | 3 | 1.366 | 425 | 2 | 1.067 | 2,390 |
| D-HT-S02 | 2 | 1.165 | 40 | 4 | 1.030 | 3,772 |
| D-HT-S03 | 3 | 1.474 | 57 | 4 | 1.223 | 1 |
| D-HT-S04 | 5 | 1.151 | 529 | 3 | 1.035 | 5,316 |
| D-HT-S05 | 2 | 1.133 | 7 | 3 | 1.038 | 35 |
| D-HT-S06 | 2.5 | 1.134 | 1 | 5 | 1.223 | 3 |
| D-HT-S07 | 3 | 1.063 | 2 | 2 | 1.022 | 2 |
| D-HT-S08 | 1 | 1.369 | 10 | 3.5 | 1.288 | 0 |
| D-HT-S09 | 2 | 1.182 | 2 | 3 | 1.098 | 68 |
| D-HT-S10 | 1 | 1.470 | 120 | 2 | 1.415 | 28 |
| D-LC-L01 | 3 | 12.317 | 2,388 | 4 | 9.448 | 2,879 |
| D-LC-L02 | 5 | 2.998 | 264 | 4 | 2.230 | 13,254 |
| D-LC-L03 | 2 | 6.137 | 50 | 3 | 5.673 | 19 |
| D-LC-L04 | 3.5 | 2.168 | 0 | 2 | 5.203 | 3 |
| D-LC-L05 | 3 | 1.181 | 31 | 2 | 1.319 | 1,532 |
| D-LC-S01 | 4 | 1.158 | 399 | 2 | 1.238 | 596 |
| D-LC-S02 | 4 | 1.031 | 108 | 5 | 1.046 | 1 |
| D-LC-S03 | 3 | 1.056 | 8 | 5 | 1.031 | 1,629 |
| D-LC-S04 | 5 | 1.141 | 184 | 4 | 1.014 | 808 |
| D-LC-S05 | 3 | 1.048 | 1 | 2 | 1.057 | 1 |
| D-LC-S06 | 4 | 1.000 | 0 | 2 | 1.003 | 8 |
| D-LC-S07 | 3 | 1.047 | 4 | 2 | 1.099 | 6 |
| D-LC-S08 | 3 | 1.128 | 130 | 2 | 1.017 | 174 |
| D-LC-S09 | 3 | 1.021 | 16 | 2 | 1.005 | 24 |
| D-LC-S10 | 1 | 1.116 | 1,072 | 2 | 1.019 | 928 |

† No default result on this case; see the footnote under
[Summary](#keda-and-reactive).

## JSON fields

`provenance` names the sources, the ranking rule and the selection. `summary`
holds the two Dynamo-planner tables of [Summary](#summary). Each record of
`cases` has these fields:

| Field | Meaning |
| --- | --- |
| `case_id`, `topology`, `regime` | The leaderboard case, `aggregated` or `disaggregated`, `HT` or `LC`. |
| `planner_config` | The overrides of the case, equal to its mapping in [dynamo-planner-config.json](../../../configs/60traces/dynamo-planner-config.json); they are merged into `backend.planner_config` of the case. |
| `goodput_per_gpu`, `good_rate`, `gpu_hours`, `scale_events` | Metrics of the leaderboard run. |
| `rank`, `ratio_to_best_rival` | Rank of that run, and its goodput per GPU divided by the best of the five other planners. |
| `best_rivals`, `best_rival_goodput_per_gpu` | Every other planner with the best goodput per GPU on the case, and that value. |
| `configurations_compared` | Number of distinct candidate configurations with a finished run on the case, the pick included. |
| `configurations_with_higher_score`, `highest_compared_score_ratio` | How many of them have a higher goodput per GPU on the case than the pick, and the highest goodput per GPU among all of them divided by the pick's (1 where the pick is the highest). |
| `untuned` | The run with no override: goodput per GPU, good rate, and its rank in Dynamo-planner's seat. |

`autoscalers.keda` and `autoscalers.reactive` each hold `summary`, the rows of
[KEDA and Reactive](#keda-and-reactive) per topology
(`per_case_on_cases_with_default_result` is the per-case row over the cases of
the default row), and `cases` with these fields:

| Field | Meaning |
| --- | --- |
| `case_id` | The leaderboard case. |
| `settings` | The settings of the case, equal to its mapping in the planner's configuration file; an empty mapping is the adapter's defaults. |
| `goodput_per_gpu`, `good_rate`, `scale_events`, `rank` | Metrics and rank of the leaderboard run. |
| `settings_compared` | Number of distinct settings with a finished run on the case, the pick included. |
| `default` | The run with the default settings: goodput per GPU, good rate, and its rank in the planner's seat; all `null` where that run did not finish. |

## Limits

- **The selection is in-sample.** Every configuration was selected on the case
  it is scored on, by the score that ranks it, among 15 to 288 (Dynamo-planner),
  12 to 193 (KEDA) and 11 to 151 (Reactive) candidates, so the per-case ranks
  are optimistic. Of Dynamo-planner's 31 picks at rank 1, 8 lead the best rival
  by less than 1%. The record has no hold-out check, and a per-case
  configuration can be chosen only when the trace is known in advance.
- **One seed.** Every run of a case uses the seed of its case configuration; the
  record has no run with another seed. Repeated runs of one configuration gave
  the same score (240 of 240 leaderboard runs), so the record does not measure
  how a lead changes from run to run.
- **Dynamo-MPC and Dynamo-Agent were not run for this record.** The ranks take
  Dynamo-MPC's score from its [per-trace
  runs](../../../docs/mpc.md#per-trace-settings-for-the-60-traces), which are
  its leaderboard results, and Dynamo-Agent's from its earlier results: one
  configuration on all 60 traces, run on 2026-11-23 and 2026-11-24 (UTC) on
  simulator `aisimulate 0.13.0.dev202610240000000082`. The leaderboard now
  ranks Dynamo-Agent from its runs of 2026-12-05 and 2026-12-06 (UTC) on build
  114. Against those, the mean rank of Dynamo-planner is 2.133 (aggregated) and
  1.467 (disaggregated), of KEDA 2.467 and 2.983, and of Reactive 2.783 and
  2.583.
- **Configurations that never scale.** 4 Dynamo-planner picks make no scale
  event and have exactly Static's goodput per GPU (A-HT-S03, A-HT-S08, A-LC-S08
  and A-LC-S09): the planner kept the starting fleet. The same holds for 7 KEDA
  settings (A-LC-L04, A-LC-S07, A-LC-S08, A-LC-S09, D-HT-L03, D-LC-L04 and
  D-LC-S06) and 8 Reactive settings (A-HT-S08, A-LC-L05, A-LC-S01, A-LC-S05,
  A-LC-S07, A-LC-S08, A-LC-S09 and D-HT-S08).
- **Goodput per GPU is not SLO success.** The configurations are chosen for the
  leaderboard's score. Dynamo-planner's mean good rate is 67.71% on aggregated
  serving (untuned: 80.36%) and 75.46% on disaggregated serving (untuned:
  54.26%). 32 of the 60 picks have a lower good rate than the untuned run on
  their case (26 of 30 aggregated, 6 of 30 disaggregated).
- **Target utilization at the maximum.** 3 picks set `util=2`, the field's
  maximum (A-HT-S10, D-HT-S08 and D-LC-S10), and so plan fewer replicas than the
  perf model asks for. Such values follow from this scoring rule and are not a
  recommended setting.
- **No cold start.** Every case configuration sets `cold_start_delay_s: 0`. 13
  Dynamo-planner picks make more than 1,000 scale events (the most: A-LC-L01
  with 10,749). The configurations were not run with a start-up delay.
- **No default result on D-HT-L01.** The default settings of KEDA and Reactive
  did not finish on that case (footnote under [Summary](#keda-and-reactive)), so
  their per-case settings there have no default to compare with.
