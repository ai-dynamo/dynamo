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
`datasets.html` and `traces.html`. They work offline. The content of a page is
a centered column, at most 1,240 px wide; a narrower window stacks what stands
side by side.

Every page opens with the header of the
[Dynamo Hub](https://ai-dynamo.org/#dashboards) and, under it, the link "All
dashboards" back to the hub's dashboards, wherever the page is served from.
The links to the hub are absolute addresses, as the hub copies the pages from
this directory. The button in the header switches between a light and a dark
theme; the browser keeps the choice under the hub's key, `hubTheme`. A printed
page is light and has no header, and its folded tables are open, except the
two wide tables of the Latency & SLO tab.

`datasets.html` is written when `inputs/engines.json` and the arrival series
of the Traces tab are present. Without them the other pages are complete and
none links a Datasets tab. A build removes from its output a page it does not
write, such as `datasets.html` without those inputs, and `--check` fails while
one is there.

## Goodput per GPU against good rate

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
- **Small dots:** one per planner and trace, on `aggregated.html` and
  `disaggregated.html`. `index.html` shows the large dots alone.
- **Large dots:** each planner's mean of both values over the traces shown.
  Only the traces that every planner completed are shown, as in the ranks. A
  trace on which no planner has a goodput per GPU above zero is left out, and
  the panel says how many traces it left out. Of two large dots closer than a
  dot, the one on top is drawn smaller, still well larger than a small dot,
  and the one below is enlarged where needed so that it shows around it.
- **One trace:** the large dots are the planners that completed it, with no
  means and no small dots. A regime view that has the picked trace keeps it;
  one that does not shows all of its own traces. A view with a single trace to
  plot is drawn this way too, with "All traces in view" selected: pending
  results can leave one trace that every planner completed.
- **Pareto front:** a large dot is on the front when no other large dot shown
  is at least as good on both axes and better on one. The dots of the front
  are ringed, and a line joins them, stepping down from each to the level of
  the next; a front of one dot has its ring and no line. A planner hidden in
  the legend is not part of the front.
- **Axes:** each ends at 100 and starts at a grid line under the lowest value
  shown; on `index.html`, under the lowest large dot.

A table gives the large dots in numbers and marks those on the front; for one
trace it adds goodput in req/s and goodput per GPU. On a topology tab it is
beside the chart from a window about 1,120 px wide; in a narrower window and on
the Overview it is below the chart. Pointing at a dot, or moving the keyboard
focus to a large one, shows its values; a click on a dot opens nothing. Where
small dots are close, the one whose center is nearest to the pointer answers.
Each large dot has a label beside it; a label more than 6 px from its dot, or
nearer to another large dot, is tied to its own by a line. In a window of
640 px or less a label stays in the chart only where it stands beside its own
dot, clear of every large dot and of the labels already kept; the buttons
above the chart and the table name every planner. The
chart is drawn at the width of its place on the page and again when that width
changes; a printed page gets it 660 px wide.

## Datasets tab

`datasets.html` shows what every planner is given: one panel per dataset and
one card per trace. A card has the trace's load over time and its SLO; the
engine of each worker pool and the GPU limits are folded under "Engine and
GPUs", and open on a printed page. The trace ID links to the trace in
`traces.html`. No result of any planner is on this page.

The load is the arrival series of `inputs/arrivals.json`, the one the Traces
tab draws: requests per second in each time bucket. The mean rate is all
requests over the length of the trace. The peak rate is the highest full
bucket. The last bucket of a trace can be shorter than the others; it is drawn
and not counted, which matters for the four Mooncake Synthetic traces
(`*-L04`), whose last bucket is their highest. A length is given in two units
at most and rounded to the smaller one, so the three Qwen-Bailian datasets, a few seconds
short of two hours, show 2 h.

A line under the title spells out a trace ID. The guide folded at the end of
the page explains the trace IDs and the load chart and states the
GPU policy. A setting with one value on every trace and worker pool (today the
model, the router, the system, the backend, the engine arguments and the
runtime settings) is stated once, in a panel after the datasets; a card lists
the others: GPUs per worker, TP, Attention DP and MoE TP / EP.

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

`traces.html` shows one trace at a time: a leaderboard of the seven planners on
that trace, ranked by goodput per GPU, and the behavior of each planner over
the time of the trace. The leaderboard is a row of bars per planner: goodput
per GPU, good rate, average GPUs, and mean TTFT and mean ITL against their
objectives. Its table, folded under "All numbers", adds goodput, GPU hours,
P95/P99 TTFT, P95 end-to-end latency, oscillations and scale events.
The tab's numbers are the saved results; its two series inputs never enter a
score.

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
constants. A series is accepted only for the selected result: its source must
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
writes `summary.json` listing the runs it found none for. It hashes the bytes
it reduces, so a file that is replaced while it is read is rejected. A reduced
run in the output directory is kept only if `import` would still take it.
Imports into one inputs directory take turns, and an import waits for a
publication into it. `collect_timelines.sh
HOST REMOTE_PYTHON SEARCH_DIR...` runs these steps over SSH; each collection
reduces into a remote directory of its own.

A trace has at most 600 points (150 s each for a 24-hour trace). Each point is
a mean over its time bucket: gauges are averaged over time, latency over the
requests that produced it.

## Inputs and validation

`inputs/results.json` contains one current record for each of 360 dynamic jobs.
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
There are 420 main outcomes. Paid JEV is excluded.

The leaderboard names four entries after Dynamo. `PLANNERS` in
`build_leaderboards.py` holds the names and `PLANNER_NOTES` a note for each
and for KEDA and Reactive, which every page with results shows in its
Planners block, with a mark (†, ‡, §, ¶, ‖, #) by the planner's name, and
repeats in the folded reading notes:

| Leaderboard name | What it is | Planner key | Label in saved runs |
| --- | --- | --- | --- |
| Dynamo-planner † | The Planner built into Dynamo, with its load-based and throughput-based scaling policies; one planner configuration per trace, selected on that trace | `planner` | `Dynamo` |
| Dynamo-MPC ‡ | The Gym's model predictive controller ([details](../../docs/mpc.md)) | `mpc` | `cloudAI-MPC` |
| Dynamo-Agent § | The scaling agent in which the open KnowLine-31B decision model makes every scaling decision ([details](../../docs/dynamo-agent.md)) | `knowline31b` | `KnowLine-31B` |
| Dynamo-RL # | The Gym's scaling policy learned offline by reinforcement learning; one set of weights for all traces ([details](../../docs/rl.md)) | `rl` | `Dynamo-RL` |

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
of every result.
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
CPU results; add `--knowline` for KnowLine campaigns. It requires a resident-GPU
audit of every result and preserves the full-trace metrics and hashes. The audit
is made from the telemetry of the run's session, or taken from a completion
receipt that names the result by its SHA-256 (`results_sha256`). A receipt that
names another result is rejected, and one that names none is not used. A saved
export is kept only for the run that is on disk: a result that is newer than its
export, or differs from it in size, content, configuration or receipt, is
exported again. The export of a job that is no longer completed, or whose new
export fails, is removed, so the directory holds results of the current
campaign only.

The saved results were published with `publish_latest.py`. The 240 results of
Dynamo-planner, KEDA, Reactive and Static are replays of 2026-12-07 (UTC);
those of Dynamo-planner, KEDA and Reactive are runs with settings per case
([Dynamo-planner's row](../../docs/reproducibility.md#dynamo-planners-row),
[the rows of KEDA, Reactive and Static](../../docs/reproducibility.md#the-rows-of-keda-reactive-and-static)).
Dynamo-RL's 60 results are replays of 2026-12-30 (UTC)
([Dynamo-RL's row](../../docs/reproducibility.md#dynamo-rls-row)).
`scripts/run_campaign.py publish --collection <exports>`
publishes a whole new campaign: it requires all 420 exports, replaces every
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

## Tests and browser check

Run `python -m pytest -q test_leaderboards.py` for evidence and ranking checks,
`python -m pytest -q test_engines.py` for the engine settings and the pages
a build writes and removes, `python -m pytest -q test_publish_latest.py`
for publication, and `python -m pytest -q test_readme_standings.py` for the
standings of the Planner Gym README.
`CHROME_ENDPOINT=http://127.0.0.1:9222 node check_browser.mjs` opens the six
pages in Chrome, checks them and writes `browser-validation.json`. The receipt
records the SHA-256 of every page it checked. It is written only when all six
pass and none changed during the run, so a receipt whose digests differ from
the pages beside it belongs to an earlier build. `test_leaderboards.py` fails
on such a receipt: run the browser check again after every build, and commit
the receipt with the pages. The Dynamo Hub copies the pages only when the
receipt matches them. A report with pending results is checked against the
traces and planners it holds. The check covers:

- every tab: the header of the Dynamo Hub, the way back to its dashboards and
  the six tabs, which fit a 360 px phone and are not printed; the title and
  the date of the build; that the page loads nothing from a file or from the
  network, opens with nothing unfolded and links only to its tabs and to
  downloads saved beside it; the "How to read" button and the skip link; the
  theme button, with the page and its charts drawn again in the other theme
  and the choice kept for the next visit; in both themes, no sideways scroll
  at 360, 390 and 650 px and a column of 1,240 px in the middle of a 2,560 px
  window; and no exception or console error;
- every tab with results: each planner note once outside the folded notes and
  again in them, its mark on every row of that planner in a chart or a table,
  and where the GPU allowance is stated;
- Overview: the tiles, and the rank chart of each topology with its table,
  against the report;
- Aggregated and Disaggregated: the rank chart and its table in each regime
  view, the heatmap cell by cell with its filter and search, and the dialogs
  a cell and a trace ID open;
- Overview, Aggregated and Disaggregated: the chart of goodput per GPU against
  good rate. The script works out the dots, the means, the front and the
  table again from the saved metrics and measures what is drawn against them:
  at 390, 1,024, 1,280 and 2,560 px, and on the two topology tabs for each
  regime view, for each of the 30 traces alone at 390 and 1,280 px and with
  planners hidden. On those two tabs it also checks that the dot nearest to
  the pointer answers, and that a planner level with another on one axis and
  behind it on the other is off the front;
- Latency & SLO: the results by flag as chart, table and count, the SLO
  limits, the two heatmaps and their tables cell by cell, and that the cell,
  the name under the chart and the table button of a red result open its
  saved diagnosis;
- Datasets: every trace card against the report (load, targets, engines and
  GPUs), the filters, their return from the Traces tab, and that a setting or
  a latency target stays on one line from 320 px up;
- Traces: for every trace the bars, the table and the charts against the
  report, the lines against the saved telemetry, and the zoom and move
  controls (wheel, drag, touch, keys and buttons).

A run takes about half a minute.

Both scripts of this directory that drive Chrome, `check_browser.mjs` and
`capture_figures.mjs`, need Node 22 or newer, for its global `WebSocket`.

`CHROME_ENDPOINT=http://127.0.0.1:9222 node capture_figures.mjs` captures the
figures of the Planner Gym README from the saved pages, into
`../../docs/images/leaderboard/`. Each figure is a region of one page with
numbered marks that the README explains. A page is laid out for the width of
its window and colored by its theme, so the script fixes both: a window of
1,280 px, captured at twice that resolution with the scrollbars hidden, and
the light theme. It writes the nine figures together or none, and prints the
red result that the two figures of the Latency & SLO tab show. Run it after
publishing results.

On Linux, start the headless Chrome for `capture_figures.mjs` with software GL
(`--use-angle=swiftshader` and `--enable-unsafe-swiftshader`) and without
`--disable-gpu`. Otherwise the dialog backdrop of `diagnosis.png` is not
blurred. Run `check_browser.mjs` on a Chrome started without the software GL
flags: with them a check of the per-trace charts can exceed the time limit of
the script.
