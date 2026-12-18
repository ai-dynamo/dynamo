# Global Priority Scheduling with Redis

## Watch the recorded demo

Download [the self-contained HTML file](recording/index.html) and open it in a browser. It works offline. Press **F** for full screen, **Space** to advance and **R** to restart. See the [presenter cues](recording/speaker-notes.md) and [benchmark report](recording/report.md).

The two-minute demo has four screens. Start on **Priority**, press Space for **Replay**, then **Results**, then **KV overbooking**. The replay starts automatically unless you use reduced motion. Its full wait charts are visible immediately. You can advance at any time. Save **Show pair**, **Fairness** and **Queue imbalance** for questions.

## Prototype

This hackathon prototype keeps the scheduling policy in the Rust frontend. Each frontend accepts a request, looks up worker cache overlap, and waits for a booking. The frontend that received the request sends it to the selected worker and owns its response stream.

The included benchmark compares two deployments. Each has four HTTP frontends and 16 aggregated CPU Mocker workers, with one rank per worker. Both run the built-in two-tier ranking logic with its default thresholds. Both use worker KV events. Each worker has 32,768 blocks of 64 tokens, or **2,097,152 KV tokens**. The router can book 90% of this capacity for active prompts. Rounding down gives **29,491 blocks** (1,887,424 tokens). The rest leaves room for output growth. Actual worker demand depends on the output lengths and cache state.

Mocker runs on CPU. AISimulate predicts step durations for Qwen3-30B-A3B-Thinking-2507 on GB300 TP2 with vLLM 0.32.0. Each run uses 5× speedup and the same scheduling configuration for both deployments. The estimator uses measurements of hardware operations and modeled costs. These are simulated clients and workers with real Dynamo routing. Do not extrapolate throughput to a GPU deployment.

## How the two deployments work

* **Replica sync** uses one priority queue per frontend and Dynamo's active-sequence event bus. The demo enables a local projected-capacity check with `DYN_DEMO_PROJECTED_BLOCKS`. Stock Dynamo's class threshold checks blocks already held and can let an incoming prompt exceed the limit. The extra check puts the same admission rule on both sides. A local view can still be stale.
* **Redis** has a shared priority queue. Each request ranks its eligible workers in Rust using worker cache overlap and the latest active counts returned by Redis. It calls a preloaded Lua script on a multiplexed connection. There is no read before the first booking attempt. Independent requests can have Redis calls in flight at the same time.
* The script checks queue order and the per-worker KV budget before it grants a lease. It uses cumulative prompt hashes, so a prefix shared on a worker counts once. It examines up to 16 queue entries per call. A standard request can use space that an earlier standard request cannot use. An unserved VIP at the front stops that search.
* A release can grant queued work directly. Redis sends the worker ID to the waiting frontend. A slow safety check recovers missed notifications. Each request has its own lease with an expiry and renewals. The frontend releases the lease on completion or cancellation.
* `DYN_DEMO_HOP_MS` delays the baseline's outgoing replica updates once. Redis requests and replies each pay one hop per operation. Worker, HTTP and telemetry traffic run locally without added delay. This models coordination delay only.

## Run a comparison

Run commands from the Dynamo worktree root. Use Linux, Rust, Python 3.12, uv, protoc, Redis 8.4 or newer, redis-cli, etcd and curl. The model directory needs the Qwen3-30B-A3B-Thinking-2507 tokenizer and config. No model weights or GPU are required.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install pip 'maturin[patchelf]'
(cd lib/bindings/python && maturin develop --release --uv --features redis-admission,ais-forward-pass)
uv pip install -e lib/gpu_memory_service -e .
uv venv --python 3.12 .hack/driver-venv
uv pip install --python .hack/driver-venv/bin/python aiperf==0.13.0 numpy aiohttp orjson uvloop
```

Set `MODEL` to the local tokenizer directory and `TRACE` to the raw [AgentX Weka 062126-256K JSONL](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740). The driver expects the original 393 top-level rows. The default trace path is .hack/traces.jsonl. Configure the AIS data cache for [ai-dynamo/aisim-data](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/c231f32bf3510fcd1addfe613d14619a79a4c24e) before starting. The launcher checks the model, dataset, supported capacity and operation sources, then saves the settings and probe evidence in hardware.json.

```bash
demo=benchmarks/router/redis_demo
runs=.hack/agentx-run
set -e
DEMO_PORT=20400 "$demo/pair.sh" "$runs" 10 --model-path "$MODEL" --trace "$TRACE" \
    --workers 16 --lead-in 60 --lead-in-rate 96 --duration 120 --rate 64 --shard-by-fe \
    --grace 265 --timing ais --speedup 5 --capacity 32768 --budget 0.9
python "$demo/redis_telemetry.py" "$runs/redis-10" > "$runs/redis.json"
python "$demo/window.py" "$runs/base-10" "$runs/redis-10" > "$runs/windows.csv"
python "$demo/replay.py" "$runs/base-10" "$runs/redis-10" -o "$runs/show"
```

The launcher starts Redis and etcd on loopback. Only discovery uses etcd. The two deployments use separate namespaces. The launcher checks peer visibility, runs one paired workload and shuts down its own processes. Use a new output directory per run. The command above uses ports 20400–20412.

Open the generated show/index.html offline. Advance with a click, Space or the right arrow. Use the left arrow to go back, R to restart and F for full screen. The replay loops at 4× speed. Press P to pause or resume, or move the slider to inspect a moment. Space always advances to the next screen. The replay uses every recorded queue entry, booking and release in the measured window, including work still in progress after warmup. Worker tiles show active bookings. The moving lines sample one booking per frontend per second.

The two charts use the same axes. Each gold line shows one measured VIP. The horizontal position gives its arrival time. The height gives the wait from frontend submission to a worker booking, including the first network hop to Redis. The charts and p95 values include the full wait for requests booked during drain. The moving marker shows the replay time.

Select **Show pair** to pause at the first moment when each deployment has booked one of the highlighted requests. The line on each panel shows which request went first. This control appears only if the same two requests changed order and the recordings share such a moment.

**Full replay** restarts playback. **Play** resumes from the current time. You can also drag the slider to leave the pair view.

## Frontend fairness

On **Results**, select **Fairness** to compare standard requests by frontend. Select **Queue imbalance** to freeze the counters immediately before FE 1 books its only request in the local run. FE 2 has 1,469 standard requests waiting. The arrow shows the next local booking. At the same elapsed time in the Redis run, the older FE 2 request had already finished. The wait labels give the full time from submission to booking for that request. The control appears only when the validator finds a qualifying example. Select **Summary** to return to the main comparison. Space advances directly to KV overbooking from any of these views.

We pinned each AgentX session tree to the same frontend in both deployments. A burst from a single session could therefore build up on one frontend. Workers remained free to serve any frontend. In the local scheduler, a longer queue has no priority over a shorter queue on another frontend. The shared queue orders requests across all four frontends. It does not allocate a fixed share to each frontend.

The bars use one scale for p95 time to first token across standard requests. The ratio divides the slowest frontend's p95 by the fastest. The overall p95 uses all standard requests pooled across frontends. In this recording, FE 2 and FE 4 improved while FE 1 and FE 3 slowed down. Redis also uses a 16-request lookahead for backfill, so the comparison cannot isolate the effect of shared order alone.

The **Queue imbalance** example is the first local booking from a queue of one standard request while another frontend had at least 1,000 standard requests waiting and no VIPs. Both the booked request and the older request at the head of the other queue must fit separately on the selected worker. We checked this against reconstructed active reservations. Each frontend could have seen a different state because of the replication delay.

## KV overbooking

The fourth screen uses the per-worker history from `validate.py --slots`. It counts unique active prompt blocks at each booking and release in the 120-second window, including reservations carried in from warmup. Each bar represents a worker's peak. A worker counts once if its reservations exceeded the 90% limit at any point. Peaks can occur at different times. The charts measure scheduler reservations. Actual Mocker memory use is separate.

The example uses the first consecutive pair of measured bookings on one worker from different frontends less than one replica hop apart. Each prompt must fit on its own, consume its full block count and exceed the budget together with the other prompt. The Redis panel shows where those same requests actually went. Worker numbers are local to each deployment. The example does not assume Redis tried the same worker or booked both requests at the same time. If no pair qualifies, the screen shows only the peak comparison.

## Workload and interpretation

The driver uses AIPerf 0.13's Weka loader and the AgentX 256K input. It samples one starting time per root tree from the middle half of recorded time with seed 42. It primes the previous prompt of each active stream with one output token and drains those requests. A 60-second lead-in at 96 requests per second builds a backlog before measurement. It uses the recorded output budgets. Measurement starts with work still in flight. The next 120 seconds contain 7,680 offers per deployment. The validator includes lead-in bookings in capacity checks and excludes their latencies from scoring.

The scheduler receives synthetic token IDs that preserve the trace's scoped block identities. The driver orders future turns by their time relative to each sampled start, then issues them at 64 requests per second during measurement. It retains the original response lengths, raising zero output budgets to one token. This open-loop adaptation allows turns to overlap. It does not implement the full official AgentX benchmark.

A root conversation and all its children share one frontend and priority. Select 39 VIP roots before timing, using only scheduled counts to balance VIP share across frontends and 10-second and 30-second intervals. Use identical cohorts and schedules on both deployments. Workers are free to change across turns.

In windows.csv, scheduled and vip count planned arrivals. The sent and sent_vip columns use actual submission times. The queue_mean column gives the time-weighted number of requests waiting. The queue_busy_pct column gives the percentage of the interval with at least one request waiting. Redis waiting starts when the shared queue can see the request. The submit columns include the first network hop.

The results screen shows p95 time to first text for VIP and standard requests, plus the VIP median. The report also includes p95 inter-token latency, using the average for each completed multi-token VIP request. Validate matching inputs, outcomes, cache hits, service to standard requests and queue pressure separately. The Redis server records the instant an admission becomes visible to other requests, which is later than submission at the frontend.

## Prototype limits

Use the experimental feature with aggregated, single-rank workers, a single policy class, two-tier defaults, KV events and full-block prompts. The cap covers active prompt blocks. Mocker also consumes space for generated tokens and can retain reusable blocks. The benchmark simulates hardware timings with 5× speedup and adds 10 ms per coordination hop. It does not measure physical GPU performance. The Redis deployment has a single primary and a run-specific namespace. Use a dedicated instance. The prototype does not handle arbitrary policy plugins or worker migration.
