<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Running all 60 traces

[comparison.yaml](../configs/60traces/comparison.yaml) is the common execution
policy. Dynamo-planner, Dynamo-MPC, Dynamo-Agent, Static, KEDA and Reactive each
cover all 60 cases.
Paid JEV is excluded.

## CPU replay

The default policy budgets 8 CPU cores and 512 GiB RAM. It reserves
64 GiB for the host and allows up to 8 single-core jobs. Numeric, Rayon and
Tokio thread pools are capped at one. Each job has a separate session, config,
request stream and result. Pass `--physical-cores` and `--memory-gib` to
`run_campaign.py cpu` when the plan is prepared for another host; edit the
policy to adjust concurrency and per-run cores.

Memory reservations use the saved reference peak: at least 8 GiB, otherwise
`ceil(2 * peak_RSS_GiB + 2)`. Jobs reserving 256 GiB or more run alone. These
estimates are checked against available RAM, less what the running replays
have reserved and do not occupy yet; the process-tree RSS guard fails a job
that exceeds its budget. The launcher also keeps to the CPU and memory limits
of its own cgroup and of the cgroups above it. A larger host does not change
trace contents.

```bash
python scripts/run_campaign.py cpu --workspace runs/benchmark
```

The entry point checks that Dynamo's replay runtime is installed, prepares the
300 CPU jobs, and runs the rolling queue. Free CPU slots are filled as jobs finish.
Reinvoking it resumes pending work and preserves completed results. A replay
that a stopped launcher left unfinished starts again from its first request.
Genuine failures stay explicit. A campaign lock prevents overlapping launchers.

Before a campaign, `python scripts/smoke_comparison.py --output runs/smoke
--execute` replays a short synthetic trace through every CPU planner on each
of the four layouts, which checks the installed runtime end to end.

The cases pin vLLM `0.24.0`. The simulator release that Dynamo pins still ships
that version's performance data, but answers for it only on request. The
campaign scripts set `AIC_ALLOW_UNLISTED_VERSIONS=1` for their replays; set it
yourself when you run a case's config with `run_match_config.py`.

### Dynamo-planner's planner_config for each case

The policy key `dynamo_planner_config` names a JSON file with Dynamo-planner's
`planner_config` for each case:
[dynamo-planner-config.json](../configs/60traces/dynamo-planner-config.json).
The name is a path relative to the policy file. It cannot be absolute, cannot
contain `..`, and a symbolic link in it cannot lead outside the policy's
directory. `run_campaign.py` copies the file into the workspace as
`dynamo-planner-config.json`, next to its copy of the policy. The workspace
copy is rewritten on each call until the plan exists; edit the original.

The excerpt below shows two of the 60 entries. Preparation rejects a file
that leaves a case of the catalog out, so edit the entries of the linked file.

```json
{
  "schema_version": 1,
  "cases": {
    "D-LC-S01": {},
    "D-LC-S03": {"load_scaling_down_sensitivity": 100}
  }
}
```

- `schema_version` is 1. `cases` maps a case id to a mapping of `PlannerConfig`
  fields. Other top-level keys, such as `description`, are not read.
- Preparation merges a case's mapping into `backend.planner_config` of its
  Dynamo-planner job. The jobs of the other planners do not change.
- `{}` keeps the gym's defaults for Dynamo-planner for that case. These are the
  values of `_sim_planner_config` in `src/autoscaling_arena/match_runner.py`,
  not the defaults of `PlannerConfig`.
- The file names every case of the catalog. A case id outside the catalog is
  rejected.
- Reserved keys are rejected. The resource policy sets `min_endpoint`;
  `prefill_min_endpoint` and `decode_min_endpoint` are reserved with it. The
  runner sets `report_interval_hours` and `live_dashboard_port`. The Match
  Config owns `mode`, `advisory`, `max_gpu_budget`, `min_gpu_budget`,
  `prefill_engine_num_gpu`, `decode_engine_num_gpu`, `report_output_dir` and
  `report_filename`. `ttft_ms` and `itl_ms` come from the case's SLO profile; a
  different value is rejected.

Preparation checks the file format, the case ids, the reserved keys and that
every number is finite. It checks all jobs before it writes a file, and an
error about the per-case file names that file. With `run_campaign.py`, errors
found after the copy (case ids, Match Config checks) name the workspace copy.
The job itself checks the rest when it starts: it fails on a key that is not a
field of the installed Dynamo's `PlannerConfig`, and on a value that
`PlannerConfig` rejects. Use field names; an alias such as `ttft` for `ttft_ms`
is not accepted.

Dynamo-planner's replays repeat on the simulator release that Dynamo pins. The
saved Dynamo-planner results were made with this file on that release
([Dynamo-planner's row](reproducibility.md#dynamo-planners-row)). Remove the key
to run Dynamo-planner with the gym's defaults in every case.

To do: optimize Dynamo-Agent per trace
([Current standings](../README.md#current-standings)).

### Dynamo-MPC settings for each case

The optional policy key `dynamo_mpc_config` names a JSON file with the same
format and the same path rules. A case's mapping holds settings of the `mpc`
adapter, for example `{"patience": 0.3}`. Preparation merges it into
`backend.autoscalers[0].config` of the case's Dynamo-MPC job, after the keys it
sets itself; `{}` keeps the adapter's defaults. The file names every case of
the catalog. `min_replicas`, `max_replicas`, `slo_ttft_ms`, `slo_itl_ms` and
`cold_start_s` are reserved: they come from the resource policy and the case.
The Match Config check rejects a key that the adapter does not have and a
value of the wrong type or outside its range; the error names the file and
the case. `run_campaign.py` copies the file into the workspace as
`dynamo-mpc-config.json`.

`comparison.yaml` sets the key:
[dynamo-mpc-config.json](../configs/60traces/dynamo-mpc-config.json)
([how the settings were selected](mpc.md#per-trace-settings-for-the-60-traces)).
The saved Dynamo-MPC results were run with these settings
([Dynamo-MPC's row](reproducibility.md#dynamo-mpcs-row)). Remove the key to run
Dynamo-MPC with the adapter defaults in every case.

### KEDA and Reactive settings for each case

The optional policy keys `keda_config` and `reactive_config` each name a JSON
file with the same format and the same path rules. A case's mapping holds
settings of that adapter, for example `{"queue_threshold": 2.5}` for KEDA or
`{"agg_queue_up": 8, "agg_queue_down": 2}` for Reactive. Preparation merges it
into `backend.autoscalers[0].config` of the case's KEDA or Reactive job, after
the pool bounds; `{}` keeps the adapter's defaults. The file names every case
of the catalog. `min_decode`, `max_decode`, `min_prefill` and `max_prefill`
are reserved: the resource policy sets them. The Match Config check rejects a
key that the adapter does not have, a key that the case's topology does not
use, and a value of the wrong type or outside its range; the error names the
file and the case. Reactive's `*_down <= *_up` rule is checked on the case's
settings together with the adapter defaults for the settings it leaves out, so
set both thresholds of a pair.

`run_campaign.py` copies the files into the workspace as `keda-config.json`
and `reactive-config.json`; errors found after the copy (case ids, Match
Config checks) name the workspace copy. A file that is already in the
workspace under the copy name of another key that the policy sets is rejected:
rename it.

`comparison.yaml` sets both keys:
[keda-config.json](../configs/60traces/keda-config.json) and
[reactive-config.json](../configs/60traces/reactive-config.json). The saved
KEDA and Reactive results were made with these files
([the rows of KEDA, Reactive and Static](reproducibility.md#the-rows-of-keda-reactive-and-static)).
Remove a key to run that planner with the adapter defaults in every case.

## KnowLine on a GPU cluster

The model is `PelaAI/KnowLine-31B-Gen1` at revision
`7d21f7832d0db289f533cd0c22b2cc604cd925d5`. The saved results ran at
`8f052a8130e599b53e5324c34f0f5ff90696e1c6`, which Hugging Face no longer serves:
the publisher squashed the repository's history and states that the weights are
unchanged. The pinned serving stack is
PyTorch `2.13.0+cu126`, Transformers `5.12.1`, and Accelerate `1.15.0`.
Use a separate serving environment so its GPU dependencies do not alter replay.

```bash
python3.12 -m venv runs/benchmark/knowline/serve-env
runs/benchmark/knowline/serve-env/bin/pip install torch==2.13.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
runs/benchmark/knowline/serve-env/bin/pip install transformers==5.12.1 accelerate==1.15.0 requests huggingface_hub
runs/benchmark/knowline/serve-env/bin/python scripts/download_knowline.py \
  runs/benchmark/knowline/models/KnowLine-31B-Gen1-7d21f78
```

The download writes `model-manifest.json` with the checksums of the server's
Python files and of `temperatures.json`. A lane starts the server only from a
snapshot that still matches them. A snapshot whose manifest does not list
`temperatures.json` was downloaded by an earlier version of the script; run
the download again to record it.

Use the same entry point on the GPU cluster:

```bash
python scripts/run_campaign.py knowline --workspace runs/benchmark \
  --account YOUR_ACCOUNT --partition YOUR_PARTITION
```

This prepares all 60 cases, divides them into two queues with four model/replay
lanes per node, and submits one array task per queue. The two largest traces go
to separate nodes. A submission receipt prevents duplicate submission. The
array's name is saved before the array is submitted, so a call that stopped
before it saved the receipt finds the array with `squeue` instead of submitting
a second one. Each node checks inside its allocation that the replay runtime is
installed, before any replay.

A worker queues its successor once its allocation has started. A task that
Slurm ends before that leaves its queue of cases without a job. Run the same
command again to restart it: a queue with unfinished cases and no pending or
running job gets a new worker for its next round, and every other queue is left
as it is.

By default each node needs 64 CPU cores, approximately 2 TiB RAM and eight
80 GiB GPUs, the nodes the saved results ran on. This schedules at most two
nodes (16 GPUs), with up to eight concurrent traces.
Each node owns a queue of cases. The longest cases are assigned first to
separate nodes, then remaining work is balanced between them. Free lanes claim
the next case from their node's queue while reusing the loaded model server.
Specify the account and partition using your cluster's `sbatch` options.
`PLANNER_TRACE_DIR` can override the expanded input directory.

Where the cluster's Slurm defines the resource type `gpu` (`GresTypes` of
`scontrol show config`), both the array and its successors also request the
node's GPUs with `sbatch --gres=gpu:<2 x lanes>`, so an exclusive node with
fewer GPUs is not chosen. `KNOWLINE_GPU_RESOURCE` names another resource, such
as `gpu:h100`, and an empty value requests none. The first call reads this
once and writes it into the campaign's plan. A cluster that defines no
such type gets no request, as in the saved campaign; its partition then has
to hold only nodes with the planned GPUs, because a node with fewer stops its
queue when the worker counts them. If `scontrol show config` cannot be read,
the call stops before it submits and asks for the variable. Each lane takes its two
GPUs from the devices Slurm lists in the allocation's `CUDA_VISIBLE_DEVICES`,
and counts from device 0 when Slurm lists none. The batch file sets
`--no-requeue`: a lost allocation is continued by its successor, not restarted
under the same job ID.

Four options of `run_campaign.py knowline` describe other nodes. The first call
writes them into the campaign's plan, and later calls must agree with it.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--nodes` | 2 | Nodes that run at once, one queue of cases each |
| `--lanes-per-node` | 4 | Model/replay lanes of a node. A lane serves the model on two GPUs, so a node needs twice as many GPUs, and at least two CPU cores per lane |
| `--node-cpus` | 64 | CPU cores requested per node (`sbatch --cpus-per-task`) |
| `--node-memory-gib` | 1900 | RAM requested per node (`sbatch --mem`) |

The replay memory guards follow the node. A replay may use up to 384 GiB, and a
memory-heavy case that runs alone up to 1400 GiB. A node that cannot hold these
gets lower guards: an eighth of its RAM, at most 200 GiB, stays free for the
host, the lanes share the rest equally, and a case that runs alone may use all
of it. A case that exceeds its guard while it runs alone fails explicitly.
Only the default node shape has been run.

Each node queue has one owner and disjoint CPU/GPU lanes. Four-hour
allocations reserve a 3h40m work window. A dependent successor continues
unfinished cases, up to 16 allocations per shard, and is cancelled when the
shard finishes. Saved decisions retain their original inference latency.
Continuation replays from the trace start and rejects any changed observation,
answer or action; replayed decisions do not count as new inference. A case
whose stopped attempt logged a decision that contradicts the saved ones fails,
and the rest of its queue continues. Two allocations without progress mark a
case as needing a longer allocation. Memory-limited cases continue alone with
the guard of a single case (1400 GiB on the default nodes), and stay alone in
every later round, also after a timeout or a wait for their trace. Other
failures stay explicit.

```bash
python scripts/run_campaign.py status --workspace runs/benchmark
python scripts/run_campaign.py collect --kind knowline --workspace runs/benchmark
```

The standard scheduler replaces failed model-server processes before continuing
saved decision prefixes. It also handles interrupted allocations and isolates
memory-heavy cases. Collection and publication use the same entry point; see
the [benchmark guide](../README.md).

## Benchmark constraints

The shared maximum GPU allowance is **the original Static allocation plus
3 × the largest per-worker GPU cost** in that case.
Static and every dynamic planner start at the original fleet. Static holds it
fixed. Small cases allow 36 or 40 simulated GPUs; large cases allow 104, 136 or
152. Minimums are one aggregate worker or one prefill plus one decode worker.
Per-pool maxima reserve the other pool's minimum, and both pools share the GPU
ceiling. There is no independent 16-worker cap. Aggregated and HT workers use
8 GPUs each; LC prefill uses 4 and LC decode uses 8. These costs are simulated.
Draining workers remain charged until their lifecycle ends. `hold_final` charges
the last fleet over any idle remainder of the offered window.

Rankings use goodput per average simulated GPU, with equal trace weight and
average ranks for exact ties. Physical decision-model GPU cost and call latency
are recorded separately from simulated serving scores.
