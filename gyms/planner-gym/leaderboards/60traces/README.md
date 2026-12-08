<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# 60-trace results and analysis

**[The Planner Gym README explains every tab with figures](../../README.md#reading-each-tab)**
and shows the [current standings](../../README.md#current-standings). This page
covers what is behind the report: its inputs, validation and maintenance.

For the interactive report, open [index.html](index.html) from a local
checkout, or use GitHub's **Download raw file** button and open the saved file
in your browser. GitHub's repository file viewer displays HTML source rather
than running the report. The downloaded report works offline without a server.

Run `python build_leaderboards.py` to regenerate the six standalone pages:
`index.html`, `aggregated.html`, `disaggregated.html`, `latency.html`,
`datasets.html` and `traces.html`. They work offline. Every page is as wide as
its window.

`datasets.html` is written when `inputs/engines.json` and the arrival series
of the Traces tab are present. Without them the other pages are complete and
none links a Datasets tab. A build removes from its output a page it does not
write, such as `datasets.html` without those inputs, and `--check` fails while
one is there.

## Goodput per GPU against goodput

`index.html` has this chart for each topology over all its traces.
`aggregated.html` and `disaggregated.html` have it for the traces of the
regime view, or for one trace picked from them. It reads the saved results and
nothing else.

- **Horizontal axis:** `good_rate` × 100, the share of the trace's requests
  served within both objectives. That is the goodput in requests per second
  over the rate at which the trace's requests arrive.
- **Vertical axis:** `goodput_per_gpu` over the highest `goodput_per_gpu` among
  the planners that completed the trace, × 100. The best planner counts whether
  the legend shows or hides it.
- **Small dots:** one per planner and trace.
- **Large dots:** each planner's mean of both values over the traces shown.
  Only the traces that every planner completed are shown, as in the ranks. A
  trace on which no planner has a goodput per GPU above zero is left out, and
  the panel says how many traces it left out. Of two large dots closer than a
  dot, the one on top is drawn smaller, still well larger than a small dot,
  and the one below is enlarged where needed so that it shows around it.
- **One trace:** the large dots are the planners that completed it, with no
  means and no small dots. A regime view that has the picked trace keeps it;
  one that does not shows all of its own traces.
- **Pareto front:** a large dot is on the front when no other large dot shown
  is at least as good on both axes and better on one. The line starts at the
  vertical axis and steps down at each dot of the front to the level of the
  next, ending on the horizontal axis. A planner hidden in the legend is not
  part of the front.

A table gives the large dots in numbers and marks those on the front; for one
trace it adds goodput in req/s and goodput per GPU. On a topology tab it is
beside the chart from a window about 1,160 px wide; in a narrower window and on
the Overview it is below the chart. Pointing at a dot, or moving the keyboard
focus to a large one, shows its values; a click on a dot opens nothing. Where
small dots are close, the one whose center is nearest to the pointer answers.
Each large dot has a label beside it; a label more than 6 px from its dot, or
nearer to another large dot, is tied to its own by a line. The
chart is drawn at the width of its place on the page and again when that width
changes; a printed page gets it 660 px wide.

## Datasets tab

`datasets.html` shows what every planner is given: one panel per dataset and
one card per trace. A card has the trace's load over time, its target SLA, the
engine of each worker pool and the GPU limits. The trace ID links to the trace
in `traces.html`. No result of any planner is on this page.

The load is the arrival series of `inputs/arrivals.json`, the one the Traces
tab draws: requests per second in each time bucket. The mean rate is all
requests over the length of the trace. The peak rate is the highest full
bucket. The last bucket of a trace can be shorter than the others; it is drawn
and not counted, which matters for the four Mooncake Synthetic traces
(`*-L04`), whose last bucket is their highest. A length is given in two units
at most and rounded to the smaller one, so the three Qwen-Bailian datasets, a few seconds
short of two hours, show 2 h.

The guide at the top explains the trace IDs and the load chart and states the
GPU policy. A setting with one value on every trace and worker pool (today the
model, the router, the system, the backend, the engine arguments and the
runtime settings) is stated once in the guide; a card lists the others: GPUs
per worker, TP, Attention DP and MoE TP / EP.

The filters (topology, regime, and a search by trace ID or dataset) are kept
with the browser's history entry, so going back from a trace in `traces.html`
returns to the traces that were shown.

`inputs/engines.json` holds, per trace, the model, the router and the engine
of each worker pool, together with the Static fleet, its GPUs, the latency
objectives and the SHA-256 of the base config they were read from. It is
extracted from `../../configs/60traces/<trace>.yaml`, the Static base config
of the trace, and reads no trace or result. Reading the base configs needs
PyYAML; the build does not:

```bash
python extract_engines.py          # write inputs/engines.json
python extract_engines.py --check  # compare the saved file with the base configs
```

The build accepts the file only if its schema version is the builder's, it
covers the 60 traces exactly, and for every trace:

- the source is `configs/60traces/<trace>.yaml`, and its SHA-256 is that of
  the file wherever the base configs are checked out;
- topology and latency objectives are those of `catalog.json`;
- the worker pools, the Static fleet and its GPUs are those of
  `experiment-setup.json`, and TP × Attention DP of each engine is the GPUs
  per worker recorded there;
- model, router, engines, fleet and objectives equal the configuration that
  the saved Static replay of `static-latency.json` ran with.

`validation.json` records the number of traces bound this way and the
fingerprint of the file. Of the pages, only `datasets.html` embeds the engine
settings; `leaderboards.json` carries them under `engines`.

## Traces tab

`traces.html` shows one trace at a time: a leaderboard of the six planners on
that trace, ranked by goodput per GPU, with good rate, goodput, GPU hours,
average GPUs, mean/P95/P99 TTFT, mean ITL, P95 end-to-end latency, oscillations
and scale events; and the behavior of each planner over the time of the trace.
Its numbers are the saved results; its two series inputs never enter a score.

The charts share one time axis that can be zoomed and moved. Scroll over a
chart to zoom around the pointer. Drag to pick a period or, in "Drag to move"
or with Shift held, to move along the trace. The buttons and the arrow, `+`,
`-` and `0` keys do the same, and the strip above the charts shows the whole
trace with the period as a window that can be dragged or resized. Value axes fit
the period shown unless "Fit values to period" is cleared. A series has at most
600 points, one per time bucket (5 seconds to 20 minutes, by trace length), so
a zoom stops at four points and shows nothing shorter than a bucket.

`inputs/arrivals.json` holds the requests arriving per time bucket in each
benchmark trace, on the replay clock (replay starts at the first arrival). It is
checked against each trace's fingerprint and full request count. Rebuild it from
the expanded traces with:

```bash
python extract_timelines.py arrivals --traces ../../data/60traces/reproduction/generated
```

`inputs/timelines.json` holds, per run, the bucketed queue length, TTFT, ITL,
KV cache utilization, prefix cache reuse, ready workers and provisioned GPUs
from the telemetry that run saved. Prefix cache reuse is empty in every run
of the current results, so the page draws no chart of it. A run without an
entry has no curve: the page
names the planners it has no series for, and draws Static's fixed fleet as
constants. Dynamo-MPC's results are [summaries](#summary-results) and have no
series; their P95 TTFT and P95 end-to-end latency are empty in the table. A series is accepted only for the selected result: its source must
be the result file with the selected SHA-256, or the telemetry file with the
SHA-256 that result recorded, and its arrivals must add up to the trace's
requests. `publish_latest.py` drops the series of a result it replaces.
`build_leaderboards.py` does not: after a result is replaced in any other way,
it stops with `Timeline of <job> rejected` until
`python extract_timelines.py import <directory>` has run. That command merges
the reduced runs of a directory, which may be empty, and removes every series
whose result is no longer selected.

The series are reduced where the raw results are; no simulation is started:

```bash
python extract_timelines.py manifest --output timeline-manifest.json
# on the machine holding the raw results (Python 3.8+, standard library):
python3 extract_timelines.py reduce --manifest timeline-manifest.json \
    --search <campaign-directory> --output timelines
# back in this directory, with timelines/ copied over:
python extract_timelines.py import timelines
python build_leaderboards.py
```

`reduce` searches the given directories for `results.json`, `telemetry.jsonl`
and `session.tar.gz` files, matches them to selected results by content, and
writes `summary.json` listing the runs it found none for. `collect_timelines.sh
HOST REMOTE_PYTHON SEARCH_DIR...` runs these steps over SSH.

A trace has at most 600 points (150 s each for a 24-hour trace). Each point is
a mean over its time bucket: gauges are averaged over time, latency over the
requests that produced it.

## Inputs and validation

`inputs/results.json` contains one current record for each of 300 dynamic jobs:
a completed result, a pending one, or a [summary](#summary-results).
Unfinished replacements contain no previous result or score. `plan.json` defines
the expected case/controller pairs and the resource policy.
`publish_latest.py` does not rewrite it: its configuration hashes are not those
of the saved replays, and it has no planner configuration. A record's
`configuration` holds the hash of the configuration it ran with, and a
Dynamo-planner record holds its planner configuration in `runtime.planner_config` of its
result. A KEDA or Reactive record holds its settings in
`runtime.autoscaler_config` of its result.
The 60 Static records are in `static-latency.json`. During a rerun, unfinished
Static records remain pending without previous metrics. Every tab uses only
completed, validated runs for rankings, good rates and latency measurements.
Campaign preparation uses the current Static runtime and peak-memory measurements
in `static-latency.json` for execution resource estimates.
There are 360 main outcomes. Paid JEV is excluded.

The leaderboard names three entries after Dynamo. `PLANNERS` in
`build_leaderboards.py` holds the names and `PLANNER_NOTES` a footnote for each
and for KEDA and Reactive, which every page shows below its tables, with a mark
(†, ‡, §, ¶, ‖) by the planner's name:

| Leaderboard name | What it is | Planner key | Label in saved runs |
| --- | --- | --- | --- |
| Dynamo-planner † | The Planner built into Dynamo, with its load-based and throughput-based scaling policies; one planner configuration per trace, selected on that trace | `planner` | `Dynamo` |
| Dynamo-MPC ‡ | The Gym's model predictive controller ([details](../../docs/mpc.md)) | `mpc` | `cloudAI-MPC` |
| Dynamo-Agent § | The scaling agent in which the open KnowLine-31B decision model makes every scaling decision ([details](../../docs/dynamo-agent.md)) | `knowline31b` | `KnowLine-31B` |

Planner keys, saved run labels, result sources and identity checks keep the
names the runs were recorded with; for Dynamo-Agent these are the model's
(`knowline31b`, `KnowLine-31B`, `KnowLine`). Renaming an entry changes
`PLANNERS` only and leaves every saved result and score as it is.

The builder validates trace fingerprints, complete request counts, SLOs,
measurement windows, worker limits, normalization and KnowLine model identity.
It rejects duplicates, missing case/controller records, partial traces and stale
diagnoses. Pending records have no result metrics.
Fingerprints identify the original result files; the compact extracts omit
execution locations and retired attempts.

Results keep the resource policy recorded in their `inputs/plan.json`.
This comparison uses a maximum GPU budget of **the original Static allocation
plus 3 × the largest per-worker GPU cost**. The starting fleet is unchanged.
Default worker bounds reserve one worker per active pool and impose no additional count cap.
The plan records baseline GPUs and maximum GPUs separately.
Import rejects configured or executed budgets that differ from
this campaign policy. Import and publication both require a resident-GPU audit
of every result that has a result file; a [summary](#summary-results) has
none.
Active, starting and draining workers all consume that budget. Retired results
are removed; pending replacements do not enter scores or ranks.

Within each trace, higher goodput per average simulated GPU wins. Each topology
averages ranks over cases completed by every compared planner, weighting traces
equally. This covers 30 cases per topology when all runs finish. Exact ties
receive average ranks and fractional win credit.

Latency cells combine good rate, mean TTFT/SLO and mean ITL/SLO. Red means good
rate below 20% or either latency ratio at least 5. Otherwise yellow means good
rate at most 50% or either ratio above 1. Missing values never become zero: a
mean latency that a run did not report is no red signal, and the good rate and
the other mean decide whether the result is red and needs a diagnosis.
`experiment-setup.json` supplies verified worker and simulated GPU allocations.
`engines.json` supplies the engine settings of the
[Datasets tab](#datasets-tab).

`diagnostic-evidence.json` contains reduced queue/fleet histories where available.
`red-diagnoses.json` contains explanations tied to the current result hashes and
metrics. Explanations without a timeline are marked as inferences. To read the
evidence again from a campaign's results:

```bash
python extract_diagnostics.py --refresh --results-root ../../runs/benchmark/cpu
```

To analyze new results, import the completed campaign with `import_results.py`.
Refresh diagnostic evidence, review/update the explanations, then rebuild.
New result hashes invalidate stale explanations. The saved evidence already
contains everything needed to rebuild the current pages; large raw reports
are unnecessary for that operation.

`export_completed.py <campaign-directory> <export-directory>` reduces successful
CPU results; add `--knowline` for KnowLine campaigns. It audits the preserved CPU
session telemetry or verifies an existing archive receipt. It requires a resident-GPU
audit and preserves the full-trace metrics and hashes. A saved export is kept
only for the run that is on disk: a result that is newer than its export, or
differs from it in size, configuration or receipt, is exported again.

The saved results were published with `publish_latest.py`. The 240 results of
Dynamo-planner, KEDA, Reactive and Static are replays of 2026-12-07 (UTC);
those of Dynamo-planner, KEDA and Reactive are runs with settings per case
([Dynamo-planner's row](../../docs/reproducibility.md#dynamo-planners-row),
[the rows of KEDA, Reactive and Static](../../docs/reproducibility.md#the-rows-of-keda-reactive-and-static)).
`scripts/run_campaign.py publish --collection <exports>`
publishes a whole new campaign: it requires all 360 exports, replaces every
saved result, and like a build removes from its output the pages it does not
write. `inputs/` is self-contained for HTML regeneration.

`publish_latest.py <export-directory>` imports completed, GPU-audited results
incrementally and rebuilds the pages. A case/controller key has only its current
result. The publisher validates full request counts, trace hashes, SLOs, windows
and budget evidence. It refreshes analysis against the selected result hashes;
summary-only explanations are explicitly distinguished from timeline diagnoses.
The merge is made in a copy of `inputs/`. The live files are replaced only when
the report, the diagnoses and the trace view of that copy build, so a rejected
export leaves the previous snapshot as it was. Publishers of one inputs
directory on a machine take turns. A Dynamo-planner result is replaced only by
a run with the planner configuration that `configs/60traces/comparison.yaml`
names for its case; a run with other settings is a separate experiment and is
rejected.
To refresh queue and worker evidence on the machine holding the raw results, run
`extract_diagnostics.py --manifest <selected-results.json> --results-root <campaign> --output <diagnostics>`
(use `--knowline-campaign` for KnowLine). The manifest is a JSON file you write
for the results to analyze: `{"records": [...]}`, where each record has the
`job_id`, `case_id`, `planner`, `source_sha256` and `duration_s` of one result
and whatever else its explanation should keep, such as `metrics` and `sla`.
Extraction verifies the raw result hash and never reruns a simulation.
Pass the exported directory to `publish_latest.py --diagnostics <diagnostics>`;
only evidence matching the selected result can replace its explanation.

The current exporter and campaign scheduler call `scripts/audit_gpu_usage.py`.
It checks resident GPUs from native telemetry, including active, starting and
draining worker IDs, and publication requires its audit receipt.

## Summary results

A summary is a result saved as its metrics only, for a run whose result file
and telemetry were not kept. Dynamo-MPC's 60 results are summaries: its runs
with [per-trace settings](../../docs/mpc.md#per-trace-settings-for-the-60-traces)
on the simulator release Dynamo pins
([Dynamo-MPC's row](../../docs/reproducibility.md#dynamo-mpcs-row)).
`SUMMARY_PLANNERS` in `build_leaderboards.py` names the planners a summary is
accepted for; today that is Dynamo-MPC alone.

A summary record in `inputs/results.json` has `saved_status: "summary"`, no
fingerprint, and a `summary` with three keys:

- `metrics`: exactly the nine scorecard metrics, which are goodput per GPU,
  goodput, good rate, GPU hours, mean and P99 TTFT, mean ITL, oscillations and
  scale events;
- `settings`: the planner settings the run added to its job config;
- `simulator`: the simulator version of the run.

What the build checks for a summary, beside a result that has its file and
telemetry:

| Check or content | Result with file and telemetry | Summary |
| --- | --- | --- |
| Ranks, wins, good rate, GPU hours | Yes | Yes |
| Goodput agrees with the trace's full request count and window | Checked | Checked |
| Goodput per GPU agrees with goodput and GPU hours | Checked | Checked |
| Trace fingerprint, SLOs, measurement window and worker limits of the run | Checked | Not recorded |
| GPUs in use within the ceiling | Every moment, from telemetry | The mean fleet only |
| Time series on the Traces tab | Yes | None |
| P95 TTFT and P95 end-to-end latency | Yes | None |
| Explanation of a red result | From its queue and fleet history | From its metrics only |

Every page states this in Dynamo-MPC's footnote and in the methodology. The
run tables (`aggregated-runs.csv`, `disaggregated-runs.csv`) give `Summary` as
the source of such a row.

To publish a summary, write one JSON file per run and pass their directory to
`publish_latest.py`. A file has `job_id`, `plan_job` (the job's `id`,
`case_id`, `planner` and `trace_sha256`), `saved_status: "summary"`,
`source: "Summary"`, an empty `source_path`, `source_sha256: null`,
`source_bytes: 0` and the `summary`. A run exported with its result file and
telemetry replaces a summary the usual way.

## Tests and browser check

Run `python -m pytest -q test_leaderboards.py` for evidence and ranking checks,
`python -m pytest -q test_engines.py` for the engine settings and the pages
a build writes and removes, `python -m pytest -q test_publish_latest.py`
for publication, and `python -m pytest -q test_summary_results.py` for
summary results and the standings of the Planner Gym README.
`CHROME_ENDPOINT=http://127.0.0.1:9222 node check_browser.mjs` checks the six
tabs in Chrome and writes `browser-validation.json`. The receipt records the
SHA-256 of every page it checked. It is written only when all six pass and
none changed during the run, so a receipt whose digests differ from the pages
beside it belongs to an earlier build. A report with pending results is
checked against the traces and planners it holds. The check covers:

- every tab: the navigation, the planner notes, where the GPU allowance is
  stated, no sideways scroll at 360, 390 and 650 px, and content that fills a
  2,560 px window with its charts drawn again at that width;
- Aggregated and Disaggregated: the rank calculations, the filters and the
  dialogs;
- Overview, Aggregated and Disaggregated: the chart of goodput per GPU against
  goodput. The script works out the dots, the means, the front and the table
  again from the saved metrics and measures what is drawn against them: for
  each regime view, for each of the 30 traces of a topology at 390 and
  1,280 px, with planners hidden, and at 390, 1,024, 1,280 and 2,560 px, where
  it also checks whether the table is beside or below the chart. In each of
  these states every large dot has a white outline, a part that no other
  covers and at least 1.5 times the radius of a small dot; no label lies on a
  large dot or on another label or more than 100 px from its own dot; and no line from a
  label passes through another label. It also checks that the small dot
  nearest to the pointer answers, and that a planner level with another on
  one axis and behind it on the other is off the front;
- Latency & SLO: that both matrices are there with 360 cells in all, and
  that a Diagnose button opens its dialog;
- Datasets: every trace card against the report (load, targets, engines and
  GPUs), the filters, their return from the Traces tab, and that a setting or
  a latency target stays on one line from 320 px up;
- Traces: the per-trace tables and charts with their zoom and move controls
  (wheel, drag, touch, keys and buttons).

A run takes about 15 seconds. Both scripts hide the scrollbars through
DevTools, so the content is as wide as the window in any Chrome. Both need
Node 22 or newer, for its global `WebSocket`.

`CHROME_ENDPOINT=http://127.0.0.1:9222 node capture_figures.mjs` captures the
figures of the Planner Gym README from the saved pages, into
`../../docs/images/leaderboard/`. Each figure is a region of one page with
numbered marks that the README explains. The pages follow the window width,
so the script fixes it: 1,280 px, captured at twice that resolution. Run it
after publishing results.

On Linux, start the headless Chrome for `capture_figures.mjs` with software GL
(`--use-angle=swiftshader` and `--enable-unsafe-swiftshader`) and without
`--disable-gpu`. Otherwise the dialog backdrop of `diagnosis.png` is not
blurred. Run `check_browser.mjs` on a Chrome started without the software GL
flags: with them its per-trace chart check can exceed the 15 s limit of the
script.
