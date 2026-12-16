# Selection Replay Benchmark

`selection_replay_bench` drives the KV router's selection core in-process with a
deployment-shaped workload. It is the benchmark for changes to `SelectionCore`,
the scheduler queue actor, and the default worker-selection policy.

It runs the real routing code under the state a large deployment produces:
thousands of requests in flight, long agentic prompts, KV events arriving while
requests are admitted, and prefill completions and releases on the engine's
timing. It starts no frontend, workers, or transport, so a run needs one machine
and a few minutes. It measures what the selection path costs; judge placement
quality (hit rates, TTFT) with an end-to-end run, because request timing here
does not react to where a request lands.

## What runs

The selection service is built as the frontend builds its embedded selection
(`lib/router/host/src/embedded.rs`): the worker-selection policy the router
config names (the builtin default unless it names another policy Dynamo ships),
host-managed request lifecycle, lazy replica registration, and the concurrent
indexer. Each
request follows the frontend's calls: `run_selection` with a `Lease` and the
prompt's token IDs, `commit`, the worker-origin and frontend prefill-complete
marks at its first output, and the acknowledged release at completion. KV events
reach the index through `Indexer::try_apply_event`, the frontend's ingestion call.
The bench binary allocates with jemalloc under the options the frontend builds
in; `_RJEM_MALLOC_CONF` overrides them.

Event-plane transport, HTTP, tokenization, response streaming, the Prometheus
load gauges, the lease manager, and peer frontends are not modeled, so the
router's runtime sees less interference than in a frontend.

## Workload

The corpus holds only request timing. A lane is one closed-loop slot, like one
unit of aiperf concurrency: it replays a play (conversation) of the trace one
request at a time, and starts another play when one ends. Every copy of a play
gets disjoint hash IDs, as aiperf's cache-bust prefixes do. A play's requests run
in the order they started, so a Weka play's subagents run in series with it. The
mocker simulates the lanes, pinned round-robin to engine ranks, for each request's
arrival, first output, and completion. Generation fails if a lane runs out of
plays inside the window, because the load would then fall below `--lanes`.

KV state comes from the replay's own placements. Engine issuer threads play the
workers: each worker has a cache of `--num-gpu-blocks` blocks that follows a vLLM
block pool, simplified. At a request's first output its booked worker pins the
cached prefix and stores the rest; one block per `block_size` output tokens is
stored during decode; at completion the blocks become evictable, tail first, and
a full cache evicts the least recently released. Each change reaches the index as
the matching `Stored` or `Removed` event, in order, so a session migrates exactly
when the router moves it. The cache tracks each run of a prompt's blocks inside
one trace block as one entry: hits stay exact, but eviction takes up to a trace
block's worth of blocks at once. It is one device tier; host (G2) or remote
(KVCR) tiers would be further caches.

### `agentx` workload (the defaults)

| Setting | Value |
|---|---|
| Trace | `semianalysisai/cc-traces-weka-with-subagents-060526`, Weka format |
| Lanes | 6144, the AgentX frontend benchmark's concurrency; trace delays ignored |
| Workers | 2048, one DP rank each, block size 16 |
| Engine | `max_num_seqs` 1024, `max_num_batched_tokens` 16384 (the DeepSeek-V4.1 vLLM agentic recipe); 65536 blocks (~1M tokens) per rank, so caches evict; speedup 10 |
| Router | `KvRouterConfig::default()` with replica sync on |
| Window | 30 s warmup, then 90 s measured, in trace time |

Every workload value is a flag (`--help`). With `--ignore-trace-delays false`, a
Weka turn waits the gap between its recorded start and the previous turn's.

`--router-config-json` sets `KvRouterConfig` fields over these defaults; for
example, a heavily queued router:
`--router-config-json '{"router_queue_threshold": 0.1}'`. The router config is
not part of the corpus, so one saved corpus serves every router config. A
`router_policy_config` file is applied as the frontend applies it, including the
worker-selection policy it names. The replay rejects the options it does not
model: `use_kv_events: false`, a single `router_event_threads`,
`router_track_output_blocks`, `router_predicted_ttl_secs`, and
`enable_session_prefix_index`.

```bash
mkdir -p traces/agentx && cd traces/agentx
curl -fLO https://huggingface.co/datasets/semianalysisai/cc-traces-weka-with-subagents-060526/resolve/8a5df339ba3c31a48dd79a2f5ceb81e08679266b/traces.jsonl
sha256sum traces.jsonl  # 954157040cbae47fef3bec70532bdb3406c75ed894e207e502461d70fa06639c
```

Mooncake JSONL traces also work (`--trace-format mooncake --trace-block-size N`).

## Modes

**Fixed** (`--mode fixed`): wall time is trace time divided by `--time-scale`, or
the scale that offers `--target-rate` window requests per second. Admission
latency runs from each request's deadline to its booking. The run keeps up when,
over the window, every request is booked or rejected, requests issue within 50 µs
and engine actions within 10 ms (p99), admission p99 stays within 20 ms, and the
last answer lands within 1.1x of the window.

**Saturation** (`--mode saturation`): trace time is the arrival of the next
request, and a request is issued once fewer than `--admission-window` admissions
are with the router: issued, not yet answered, and not in its queue. Trace
time therefore advances only as fast as the router takes requests in. A request
the router has parked waits on capacity, which only trace time frees, so it holds
no slot and the requests behind it keep arriving, as in fixed mode. The window
gates what the bench issues, not what the router has in hand: requests it takes
back out of its queue count again until answered, so the count can pass the
window while a burst of them is answered.

A request is also held while the index is more than 10,000 events behind, half
the limit below. A router that routes on a stale index picks workers that no
longer hold the prefix, so their caches churn, each KV event carries more
blocks, and the index falls further behind: a state no deployment runs in. The
booked rate is therefore the lower of two ceilings, the selection path's and
event application's, and `bottleneck` names the one that set it.
`index_wait_share` is the share of the window the request issuer waited for the
index with an admission slot free, and `admission_wait_share` the share it
waited for a slot. `bottleneck` reads:

- `bench` when the bench's own threads held requests for more than 5% of the
  window (`harness_wait_share`, below) and the index for less than twice as
  long. Neither ceiling was reached, and the run is invalid.
- `event_application` otherwise, when the index held requests for more than 5%
  of the window.
- `admission_slots` otherwise: the selection path's ceiling.

The wait for a slot does not decide it: each time the index lets requests
through again the window refills faster than the router empties it, so a run
the index paces still waits on slots for much of the window. That refill counts
as the bench's wait, and the index has work queued through it, which is why the
bench is named only when the index held for less than twice as long. In a run
the index paces, the booked rate reads a few percent under event application's
ceiling, because its threads idle briefly around each hold. To measure the
selection path alone, give the index more `router_event_threads`.

`admissions_queued` is the queue's depth as each window request was issued; in
saturation a busy router with nothing parked reads up to 1, the arrival whose
entry into the queue freed the slot.
Bookings in flight trail the trace's by the admissions not yet booked. Engine
actions may trail a request's arrival by up to 10 ms of trace time, as a real
router hears of them late. The result is booked requests per second,
from the first window request issued to the last one answered, booked or
rejected. `harness_wait_share` is the share of the window the bench's own
threads, not the router, held back: the request issuer's waits on prompt
preparation and engine actions, each weighted by the larger share of admission
slots free at its start or its end. Above 5% the run is invalid, unless the
index held requests for at least twice as long (`bottleneck`, above). The three
shares count waits from the first window request's issue.

In both modes, an index more than 20,000 events behind during the window means
the router routed on a stale index: the run reports `kept_up=false` ("the index
fell N events behind"), and `mean_cached_blocks_error` shows how far its
predictions drifted. In fixed mode that is a router that could not take the
offered rate. Saturation holds requests at half that backlog, so it gets there
only if the events already on their way carry it past the limit. So does a
replica channel so full that it drops workers' prefill-complete marks
(`dropped_worker_marks`), which the frontend's ingress drops and counts too.

## Running

Build without the default features, which turn on kv-router's `bench` feature and
change the code under test:

```bash
cargo bench -p dynamo-bench --no-default-features --features selection-replay \
  --bench selection_replay_bench -- \
  --trace traces/agentx/traces.jsonl --save-corpus agentx.corpus \
  --backend-cpus ROUTER_CPUS --issuer-cpus BENCH_CPUS --mode saturation
```

- Use an exclusive machine, with both CPU lists on one socket and
  `numactl --membind` to it. `--issuer-cpus` needs one CPU per bench thread: the
  request issuer, the sampler, `--engine-issuers`, and `--prep-threads`. If
  `harness_wait_share` flags a run, raise those counts.
- `--perf-ctl-fifo` and `--perf-ack-fifo` bracket the measured window for
  `perf record --control fifo:CTL,ACK`; divide by `admitted` for per-admission costs.
  For events or cache blocks per admission, divide the counters under `window`,
  which cover that same interval; its prompt hit rate is
  `window.cache.prompt_hits / prompt_blocks`. `cache`, `index_events_applied` and
  `prompt_hit_rate` cover the whole run, including the warmup that fills the caches.

## A/B protocol

Results depend on the machine, so compare arms on one machine; there are no
reference numbers.

1. Generate the corpus once with `--save-corpus` and replay it in both arms with
   `--load-corpus`. Equal `corpus_digest` values confirm the same workload.
2. Build base and branch with separate `CARGO_TARGET_DIR`s.
3. Alternate base and branch processes for at least three rounds on the same CPUs,
   and compare medians.
4. Report saturation booked requests per second with each arm's `bottleneck`,
   admission p50/p99 at a common fixed rate, and, for CPU changes, actor and
   caller cycles per admission from a window-bracketed profile. A selection
   change shows in saturation only while the bottleneck is `admission_slots`.
