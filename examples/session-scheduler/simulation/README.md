<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Simulation suites

Two sets of simulated runs that show where the session scheduler keeps its promises and where it
does not. The same cells also run with Dynamo's other schedulers, to
[compare them](../docs/compare-schedulers.md). They need no GPU.

[Make the schedules](#make-the-schedules) before the first run. They are too large for the repository.
Some cells of the comprehensive suite wait for parts that do not exist yet: see
[What is missing](#what-is-missing). This branch builds with [a fork of AISimulate](https://github.com/callanjfox/aisim)
because no release has the closed-loop users client.

## Build

**Use a release build.** A debug build runs the simulator about 110 times slower.

Do steps 1 to 4 of [Building from source](../../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md)
first. They install the system packages, Rust, a Python 3.12 environment and maturin. The build stops with
`Unable to find libclang` if `libclang-dev` from step 1 is missing. Then, from the root of the repository:

```bash
(cd lib/bindings/python && maturin develop --uv --release --features ais-forward-pass)
uv pip install -e .
```

The `ais-forward-pass` feature gives the simulated engines their step times. The session scheduler is in
the default features. The suite needs no other.

As an example, on a shared machine with 64 CPUs a first build with 16 jobs and more features took about 10
minutes. Cell `b-s59` with `--hours 0.33` then took 1 minute 44 seconds and 3.2 GB of memory.

## Run

```bash
python3 run_suite.py --suite short --inputs ./inputs --out ./out --jobs 4
```

| Option | Meaning |
|---|---|
| `--suite` | `short`: 14 cells, one seed, for every change to the scheduler. `comprehensive`: 190 cells, for releases |
| `--inputs` | Folder with the input files |
| `--out` | Folder for the records, one subfolder per cell. A finished cell is not run again |
| `--jobs` | Cells to run at once |
| `--scheduler` | `m1`, the session scheduler, unless given. Or `policy-classes`, `thunderagent` or `duru` |
| `--cell` | Run this cell only |
| `--hours` | Simulate this long instead of the cell's own hours. `0.33` is a quick first look |
| `--have` | Your build has this part, though no public one does. The names are under `needs` in `suites.yaml` |
| `--dry-run` | Print the cells and what each one waits for, and run nothing. With `--inputs` it also checks the files |

The runner checks every input against `inputs.sha256` before the first cell, and stops if one is
missing or different. It runs the cells that can run and names the others.

Each cell writes:

| File | Contents |
|---|---|
| `policy.yaml` | The policy it used |
| `promises.yaml` | The tiers and targets of the cell. They are the same for every scheduler |
| `schedule/` | The users it ran, with the policy class each one sends |
| `requests.jsonl` | One record per turn |
| `refusals.jsonl` | Every offer, refusal and retry |
| `scheduler/` | Session scheduler only. Its logs: who got or lost a seat, and who was refused |
| `duru-calibration.json` | Duru only. The step times it was given |
| `report.json` | The rest of the replay's report. It is written last, so a cell that has one is finished |
| `run.log` | The cell's output |

If a cell stops before it is finished, the next try keeps the old logs as `scheduler.unfinished-<n>`.

## Score a cell

```bash
python3 ../scoring/score.py --policy out/b-s59/policy.yaml --requests out/b-s59/requests.jsonl \
  --refusals out/b-s59/refusals.jsonl --scheduler-logs out/b-s59/scheduler \
  --schedule out/b-s59/schedule/schedule.json --minutes 15-75 \
  --weights gold=2,silver=1,bronze=0.5 --out out/b-s59/score
```

The minutes differ between cells, and `expected.json` has them. [The scorer's guide](../scoring/README.md)
explains the report, and `experience.py`, which shows what each user got on any scheduler.

## What each set shows

| Case | Traffic |
|---|---|
| A | Gold and silver fit. Many bronze users fill the rest |
| B | More silver users than fit, so silver takes turns |
| C | Case A with a small KV pool |
| E, F | Gold alone does not fit |

| Question | Short | Comprehensive |
|---|---|---|
| Does it hold as load grows? | A, B, and B at 1.33x | B from 0.67x to 2x |
| Does it follow the wait limit? | B at 180 s and 600 s | Also 300 s, 120 s and longer turns |
| What if everybody comes at once? | B with all users arriving in 2 minutes, and in 10 | Also in 30 and 60 minutes |
| Do bursts hurt others? | Silver and gold, 30 minutes in | Also 120 minutes in, run for 3 hours |
| Does it cope with little KV? | C | C |
| Does it scale? | A with twice the workers and users | The same |
| Does it use looser targets? | B at 8 s and 40 ms | Also A, and B at 1.33x |
| What if clients leave, pause or give up? | Gold and silver that leave silently | Also one tier only, long stays, longer breaks, and refused users that stop retrying |
| What if gold does not fit? | - | E and F, with gold protected and taking turns, and gold close to its limit |
| What if the hints are wrong? | 50 % off | Also 20 % off, and none |
| What if the speed table is wrong? | - | 10 % and 20 %, both ways |
| What if a worker goes away? | - | One decode worker, one prefill worker, and all prefill workers |
| Does it hold over time? | - | 4 and 24 hours |

Two more scenarios have no tiers and no targets. They are close to what ThunderAgent and Duru are made
for, and the session scheduler is not expected to lead there:

| Scenario | Agents | Question |
|---|---|---|
| `more-agents-than-cache` | 96, with more KV between them than the GPUs hold | How much work gets done? |
| `small-and-large-agents` | 48, half with short runs and half with long ones | Are small agents slowed more than large ones? |

Each is a fixed list of agent runs, played until all are done, on one prefill and one decode worker with
a shared KV pool. One worker of each kind says nothing about routing. `make_agent_runs.py` chooses the
runs. Report these with `experience.py agents`, not with `score.py`.

Load is a multiple of case B's 1,200 users. Silver's wait limit is 180 s unless the cell says
otherwise.

`suites.yaml` has every cell with its users, wait limit, seeds, policy, client behavior and needs.
It also names the tests that are planned but not defined: other traffic, other models and a very
small KV pool.

In options, file names and tables, `m1` is the session scheduler. Its policies are this example's own
policy files with a few values replaced. The other schedulers have one file each, in `schedulers/`, and
some rows replace a value in it. [The comparison guide](../docs/compare-schedulers.md#the-schedulers)
lists every value that is not a default, who chose it and which rows use it. Do not tune them per cell.

## Inputs

| Input | What it is |
|---|---|
| `engine-profile.json` | Engine profile of the simulated deployment |
| `prefill-steps/fpm_forward_perf.parquet`, `decode-steps/fpm_forward_perf.parquet` | Measured step times of the workers |
| `speed-table.yaml` | The scheduler's own speed table |
| `schedules/<name>-s<seed>/` | When each user comes, what it sends and its hints |

The model (`DeepSeek-V4-Pro`), GPU (`b300_sxm`) and vLLM version (0.32.0) in `suites.yaml`, the engine
profile and the step tables are only labels. AISimulate needs them and accepts only versions it knows
for a GPU. The step times do not come from its data. They are our own measurements of
DeepSeek-V4.1-Flash on GB200 at tensor parallel 4, on a development build of vLLM 0.35.0
(`0.35.0rc1.dev328+geebc0751f` with two pull requests on top):

- Prefill: the median time of a step, fitted to 80 % of 670,506 steps of live runs and checked on the
  rest. A median leaves out stalls, so it reads faster than the live workers. The suite makes up for
  that: each prefill step takes 12 % longer (`prefill_time_factor`).
- Decode: the mean time of a step, fitted to live runs. Above 256 turns in one step the times are
  extrapolated.

All files but the schedules are in [`inputs/`](inputs), the folder to give to `--inputs`. You make the
schedules yourself. `inputs.sha256` has the checksums of all of them, and an input that is not listed
there does not exist yet.

### Make the schedules

They come from public traces of coding agents: the Hugging Face dataset
[semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126),
Apache 2.0. Get its `traces.jsonl` (1.8 GB) at the revision that the script expects, then make the
schedules of a suite:

```bash
mkdir -p traces
curl -fL -o traces/traces.jsonl https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl
python3 make_schedules.py --traces traces --inputs inputs --suite short
```

| Schedules | Disk | Time | Memory |
|---|---|---|---|
| Short suite, 11 schedules | 1.7 GB | 4 minutes | 3.6 GB |
| All 82 that have a checksum | 12 GB | About 15 minutes | 4 GB |

The script needs Python 3.11 and PyYAML. It stops if the traces are not the expected file, and compares
every schedule with `inputs.sha256`. It does not make a schedule again that is already there. To make
only some, name them instead of the suite, for example `b-1200-s59 a-1663-s59`.

It also makes seeds that have no checksum. The suite does not run those until you add one. For a
schedule that it cannot make, it says `no recipe`; [What is missing](#what-is-missing) lists them.

## How long it takes

Measured with five of these cells at once on a machine that ran other simulations too. The time of one
cell on its own was not measured.

| Cells | Minutes per cell |
|---|---|
| B, long stays, gold close to its limit | 8 to 9 |
| C | 10 |
| A | 13 to 14 |
| A with a silver burst | 14 |
| A with twice the workers | 65 to 74 (an earlier private build) |

The other cells are not timed yet. The 3, 4 and 24 hour ones take longer.

## Compare with the expected results

`expected.json` has the results of 16 cells with the session scheduler: eight rows of the suites with
seeds 53 and 59. It gives the build, the scored minutes and what each number means. The policies are
the ones that `run_suite.py` writes for these cells. The figures have the names that they have in the
`score.json` of [`score.py`](../scoring/README.md).

Score the cells you ran, and compare them:

```bash
python3 check_expected.py --out ./out                # every cell that is in the file
python3 check_expected.py --out ./out --cell b-s59   # one cell
```

It prints each figure as expected and as you got it, and marks those that differ. The exit code is 1 if
any figure differs. It asks for the same figures to 3 decimals, which the same build and inputs give.
After a change to the scheduler, read the differences with the list below. `--update` writes your figures
to the file.

A replay is repeatable: with the same build and inputs a cell gives the same turns and the same seats.
The two rows with clients that stop retrying (`gives-up*`) are not in the file, because no public build
can run them yet.

**Only 6 of the 14 cells of the short suite are in the file:** `a`, `b`, `b-wait600`, `burst-silver-30`, `c`
and `leaves`, all with seed 59. The other eight have no expected result to check against. Some figures of
`b-8s-40ms` and of the two agent cells are in [Compare schedulers](../docs/compare-schedulers.md#cases-a-and-b).
Run the eight on the commit before your change and on your own, and compare the two:

| Cells | What to check |
|---|---|
| `b-1600`, `burst-gold-30`, `rush-2`, `a-4p4d`, `b-8s-40ms`, `b-hints-off-by-50` | The same as below: goals, wait limit, output. Nobody should be refused after being served. We do not say that they meet the goals or the limit: `b-1600` and `rush-2` ask for more than fits. `rush-2` passes the wait limit by a lot: see below |
| `more-agents-than-cache`, `small-and-large-agents` | They have no tiers and no goals. Compare turns finished an hour, and the slowdown at p90, with `experience.py agents` |

**`rush-2-s59` passes the `silver` wait limit by a lot, and that is not a broken set-up.** 1,200 users come
in the first 2 minutes. We have not run it again since the change to how best-effort work starts. On the
version before that, the longest wait in line was 555 s, 3.09 times the limit of 180 s, and
1,330 `silver` seats were given later than 1.1 times the limit. Both goals were met. This is
[the known fault with a rush of new users](../docs/how-it-works.md#a-rush-of-new-users).

When you compare:

1. Check the goals first: gold at 0.90 or more and silver at 0.70 or more of the turns of users who
   have a seat.
2. Then the wait limit: the longest time in line as a multiple of the limit.
3. Then output. Compare the same seed and the same minutes.

Small differences are normal. The scheduler can give up a seat a few seconds earlier or later with the
order in which the router asks about sessions that wait. A replay always uses one order, but a change
to the code can pick another. In case A, seed 59, five orders gave on-time shares within 0.001 and
output within 0.2 %. A live router has a random order in each process, so two live runs of one build
can differ for this reason alone.

**Case B moves much more.** Changing `silver`'s wait limit by half a second or a second moved its on-time
share by up to 0.045. So do not judge a change on a single run: use several seeds, and small changes that
should not matter as a control. [The ranges](../docs/how-it-works.md#where-the-numbers-come-from) are in the
guide.

What the expected results show:

- **Both goals are met in all 16 cells,** and nobody was refused after being served. The goals are for users
  who have a seat. Counted from the first try, the shares are the same or up to 0.02 lower.
- **Case B pays for that by turning new silver users away.** It has more of them than fit. Read these
  figures beside the on-time shares:

  | New silver users, minutes 15 to 75 | `b-s53` | `b-s59` |
  |---|---|---|
  | Came | 749 | 720 |
  | Got a 429 before their first seat | 722 (96 %) | 700 (97 %) |
  | Never got a seat | 29 | 23 |
  | From the first try to a seat, median of those who got one | 512 s | 755 s |
  | The same, slowest tenth | Over 1,904 s | Over 2,909 s |

  The wait limit of 180 s starts when a user is accepted into the line, not at the first try. The offered
  share stays high (0.923 and 0.941) because a user who waits sends no other turns. Silver users owed another
  9,582 and 15,589 turns, beside the 65,849 and 71,367 that they sent.
- **The wait limit is missed in case B at 180 s.** The longest wait of a silver user was 1.2 to 1.6 times
  the limit in the six cells of that kind (`b`, `leaves` and `long-stay-1140`). At 600 s nobody was
  seated later than 1.1 times the limit.
- **One cell of case B got worse with the change to how best-effort work starts.** In `b-wait600-s59`,
  silver on time went from 0.942 to 0.904, and weighted output on time fell by 2.7 %. With seed 53 that output
  rose by 0.5 %. We cannot tell a real change from the spread between runs here.
- **In case C, silver is not seated late.** Its longest wait was 23 s and 12 s. Bronze pays for the smaller
  pool: 312 and 349 bronze users never got a seat, and 11 and 6 seats were given later than 1.1 times its
  limit of an hour.
- **With gold close to its limit, silver waits far too long:** up to 5.0 and 4.0 times the limit. Gold met
  its goal, but in the first 20 minutes 123 and 149 gold families got a 429 at their 180 s limit. All of
  those got a seat later. By the end, 1 and 17 new gold families had no seat: all of them had first tried
  in the last minute.

## What is missing

| Missing | Cells that wait for it |
|---|---|
| A public setting for clients that stop retrying | `gives-up*` |
| A public setting that takes a worker away and brings it back | `loses-*` |
| Schedules for cases E and F | `e-*`, `f-*` |
| Schedules for B at 1.5x and 2x | `b-1800`, `b-2400` |
| Schedules without hints | `*-no-hints` |
| Schedules of 4 and 24 hours | `*-4h`, `*-24h` |
| Speed tables that are 10 % and 20 % off | `speed-table-*` |
| Checksums for some seeds. `make_schedules.py` can make the schedules | `b-800` (61, 67), `*-hints-off-by-20` (61, 67), `*-hints-off-by-50` (53, 61, 67) |

The dry run prints this for each cell. When a setting or release lands, set it to `available: true`
in `suites.yaml`. When an input is made, add its checksum to `inputs.sha256`.

## Test the scripts

```bash
python3 -m unittest test_run_suite.py test_make_schedules.py test_check_expected.py
```
