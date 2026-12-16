# Backend Common (Rust)

Shared runtime glue for Rust backends. `Worker` (runtime lifecycle)
drives one of two engine traits, selected by request modality:

- `LLMEngine` — token pipeline. `generate` takes `PreprocessedRequest`
  (`token_ids` in) and yields `LLMEngineOutput` (`token_ids` out), the
  same types the rest of the Rust pipeline uses. Served through
  `EngineAdapter`. A reference implementation lives at
  `lib/backends/common/examples/mocker/`.
- `RawEngine` — raw media pipeline (image/video/audio generation).
  `generate` takes the forwarded request as `serde_json::Value` and
  yields response objects as `serde_json::Value` — no tokenizer,
  detokenizer, or KV cache. Served through `RawEngineAdapter`. The
  contract is modality-neutral: a new media modality is a new
  `RawEngine`, not a new framework path.

A third trait is experimental and has no compatibility guarantee:

- `ActionEngine` (`experimental::actions`) — robot action policies.
  `generate` takes one bidirectional stream of opaque `ActionFrame`s per
  client session and yields `ActionResponse`s; the engine owns the session
  protocol. Only the direct-mode host (`direct.rs`) serves it: it dispatches
  sessions in-process, with no adapter. The policy's card carries no routing
  of its own, so the frontend's router mode applies, and discovery rejects an
  action card under any mode except round-robin, random, and least-loaded: a
  frontend that hosts one must refuse the other modes at startup. `dynamo.frontend`
  does so by name, for `policy-scheduler` only; it does not check another engine
  plugin's action engine (step 2 of
  [`../plugins/AGENTS.md`](../plugins/AGENTS.md)). A `Worker` rejects one.

The connection interface of DEP ai-dynamo/dynamo#21063 is experimental too
(`experimental::connection`). It is the interface that is to replace the engine
traits: a plugin (`EnginePlugin`) has one entry point, `connect`, which returns
a connection (`EngineConnection`: `entries`, `lost`, `close`). The connection
lists entries (`Entry`): one model on one payload, with its `Description`,
its readiness and its optional parts as data, and one serving object
(`Serving<P>`, one method `call`: a head and a stream in, a head and a stream
out). Only the tokens payload is defined. No host serves it yet: an engine
crate implements the engine traits above as before.

`Worker` registration honours `WorkerConfig.model_input`: `LLMEngine`
requires `ModelInput::Tokens`; `RawEngine` requires `Text`/`Tensor`.
`endpoint_types` parses `images`/`videos`/`audios` (→ `ModelType`) for
the raw path alongside the LLM `chat`/`completions`/`embedding`/etc.

## Worker-Side Services

Besides the engine contract and `Worker`, this crate owns `admission_gate`, `first_token`, and `kv_publisher` (including `worker_query_endpoint`). Read [`src/kv_publisher/AGENTS.md`](src/kv_publisher/AGENTS.md) before changing `kv_publisher/`; cross-process wire formats, subjects, and metrics follow the [N-2 rules](../../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility).

## Engine Lifecycle

```text
construct -> start(worker_id) -> setup_metrics -> generate/abort -> is_quiescent -> cleanup
    |               |                  |                |             |         |
parse args,    start engine,    wire Prometheus    serve requests drain-poll  shutdown,
return engine  return metadata  (optional)         (concurrent)   predicate   release
```

The trait has twelve methods. The constructor is NOT on the trait — each
backend exposes its own inherent one that returns `(Self, WorkerConfig)`:
`connect(options)` from typed options in `dynamo-sglang`, `dynamo-vllm`, `dynamo-trtllm` and `dynamo-lpx`,
or a sync `from_args(argv)` as in the example.
This keeps the trait fully object-safe without a `where Self: Sized`
opt-out and lets `run.rs` stay non-generic.

- `start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError>` —
  interior mutability over `&self` so `Arc<dyn LLMEngine>` can drive
  the lifecycle. `worker_id` is an opaque runtime-allocated identifier;
  most engines ignore it. Backends needing a stable cluster-wide key
  (e.g. TRT-LLM's `disagg_machine_id` snowflake) derive from it.
- `setup_metrics(&self, ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError>` —
  optional, default returns empty `MetricsBindings`. Single hook for
  both foreign-registry expfmt bridging (side effect on `ctx.metrics`)
  AND the engine-side `dynamo_component_*` declaration: returns
  `dp_ranks` (which ranks the engine will publish snapshots for) plus
  an optional `on_publisher_ready` closure the framework invokes with
  the constructed `SnapshotPublisher`. See **KV-aware Routing &
  Component Metrics** below for the push contract.

  Framework-owned lifecycle gauges
  (`dynamo_component_{cleanup_time_seconds,drain_time_seconds,model_load_time_seconds}`)
  are emitted by `Worker` independent of this method. The Worker
  constructs `LifecycleGauges` after `engine.start()` succeeds, seeds
  `model_load_time` with the elapsed `start()` time, and observes
  cleanup/drain during shutdown.
- `generate(&self, request, ctx: GenerateContext) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError>`
  — streaming inference. `GenerateContext` derefs to
  `dyn AsyncEngineContext` (`ctx.stopped()`, `ctx.is_stopped()`,
  `ctx.id()` work transparently); it additionally exposes
  `notify_first_token()` for decode-mode requests. Author returns a
  plain stream; the framework wraps it in `Annotated` and plumbs
  cancellation.
- `abort(&self, ctx: Arc<dyn AsyncEngineContext>)` — optional, default
  no-op. Note the type asymmetry: `generate` takes `GenerateContext`,
  `abort` takes the unwrapped `Arc<dyn AsyncEngineContext>`. Called by
  the framework ONLY when `ctx.stopped()` or `ctx.killed()` fires
  during an active request — NOT on silent stream drops (TCP reset,
  consumer-side timeout, etc.). For per-request cleanup that must run
  on ANY drop path (releasing a scheduler slot, freeing an engine
  handle), put the release logic inside the `generate` stream body
  using RAII; use `abort` only for out-of-band notifications (e.g.
  telling a remote scheduler to cancel compute early).
- `is_quiescent(&self) -> Result<Option<bool>, DynamoError>` — optional,
  default `Ok(None)`. Whether in-flight KV transfers are done so GPU memory
  can be released. Polled **only on prefill workers**, every
  `DRAIN_POLL_INTERVAL_S` between the grace period and `cleanup`:
  `Ok(Some(true))` exits the loop; `Ok(Some(false))`/`Ok(None)`/`Err`
  keep polling until the budget expires. Budget = `DYN_PREFILL_DRAIN_TIMEOUT_S`
  (default 30s) capped at `graceful_shutdown_timeout - CLEANUP_RESERVE_S`.
  The default `Ok(None)` never frees KV early — vLLM and TRT-LLM keep it (no
  reliable idle signal); SGLang overrides it by counting in-flight prefill
  streams. The mode-gate, poll loop, and SIGTERM/SIGINT ownership live in the
  `Worker`.
- `engine_lost(&self) -> DynamoError` — optional, default never resolves.
  Resolves once the engine can no longer serve. The `Worker` then shuts down
  as on SIGTERM (withdraw, grace period, drain, `cleanup`) and returns this
  error, so the process exits and its supervisor restarts it. `RawEngine`
  has the same method, and the `Worker` watches it the same way.
- `readiness(&self) -> Option<watch::Receiver<bool>>` — optional, default
  `None`. For an engine that stays alive while it takes no new requests
  (paused, asleep); publish `false` whenever the engine cannot tell. The
  `Worker` keeps the receiver once its engine routes open and reads the
  latest value, under the lock that orders discovery changes, at every
  decision to register. Guarantee: apart from the registration at start, it
  starts registering only right after reading that the value is `true`, no
  pause or sleep control holds the endpoint out (only its resume or wake
  lifts that) and shutdown has not begun. Eventual, not at once: discovery
  follows the value one discovery call at a time, a call that fails or
  whose outcome is unknown is made again (at once after a control, every
  second while it fails), and a request can still reach a worker that has
  just turned `false`; the endpoint registered at start is withdrawn right
  after if the value is `false` then. A resume or wake first waits for the
  lock (held through any pause, sleep, resume or wake control's engine call
  and any discovery call in progress), then answers after its engine call
  and at most one discovery call. It registers the endpoint before
  answering only if the latest value is `true` by then; otherwise the
  endpoint returns when the value turns `true`. A resume or wake whose
  engine call fails, or leaves the engine asleep, keeps the hold: the
  endpoint stays out until a later resume or wake succeeds. The frontend sees a
  registration a moment later, so a 200 does not mean the worker is
  routable yet. A failed registration answers with an error and, while the
  `Worker` follows the value, is retried at once; a failed removal before a
  pause or sleep answers with an error, and the control does not run. On a
  file-based discovery store, after a failed registration, that retry can
  keep failing until the value turns `true` again or a resume or wake
  registers the endpoint. Dropping the sender keeps the last value in
  force; the `Worker` retries a failed call, then stops following. vLLM
  reports it when it serves the `readiness` gRPC health service (vLLM
  0.34.0 and later).
- `cleanup(&self) -> Result<(), DynamoError>` — called exactly once.
  Runs after `start()` returns Ok on shutdown (even if registration /
  serve fails), **and** after `start()` raises — so implementations
  must be null-safe against partial state (inner LLM, sockets,
  background tasks). Must also be idempotent: a second call after a
  successful first returns `Ok(())` without re-entering teardown. The
  conformance kit pins both — `CleanupWithoutStartFailed` and
  `SecondCleanupFailed`.
- `health_check_payload(&self) -> Result<Option<Value>, DynamoError>` —
  optional, default `Ok(None)`. Canary payload the runtime sends through
  `generate` to actively probe an idle endpoint; `None` disables active
  probing. Operator overrides (`DYN_HEALTH_CHECK_PAYLOAD` / `WorkerConfig`)
  take precedence.
- `supported_controls(&self) -> Result<Vec<String>, DynamoError>` —
  optional, default empty. Semantic engine-control keys this engine
  advertises (e.g. `start_profile`, `sleep`, `wake_up`). The Worker maps
  each onto a `/engine/control/{key}` route via `register_engine_controls`.
- `engine_control(&self, control: String, body: Value) -> Result<Value, DynamoError>` —
  optional, default returns a `status:"error"` body. Dispatches one
  advertised control. Returning a `status:"error"` body is HTTP 200 at the
  `/engine/*` layer (it 5xx's only when this *raises*).
- `supported_updates(&self) -> Result<Vec<String>, DynamoError>` —
  optional, default empty. A sibling surface to `supported_controls` for
  ops that mutate engine-managed assets rather than the serving lifecycle
  (e.g. vLLM dynamic LoRA `load_lora` / `unload_lora` / `list_loras`). Kept
  separate so LoRA doesn't inflate the control surface. The Worker maps
  each onto a `/engine/update/{key}` route via `register_engine_updates`
  (no quiesce/resume policy — updates never toggle discovery).
- `engine_update(&self, update: String, body: Value) -> Result<Value, DynamoError>` —
  optional, default returns a `status:"error"` body. Dispatches one
  advertised update; same HTTP-200-on-`status:"error"` semantics as
  `engine_control`.
- `on_endpoint_ready(&self, endpoint: Endpoint) -> Result<(), DynamoError>` —
  optional, default no-op. The Worker hands the engine its serving
  `Endpoint` exactly once, after it exists and **before**
  `register_engine_controls` / `register_engine_updates` (so `/engine/*`
  can't fire before the engine has the endpoint). A failure is **fatal to
  startup**. Engines that publish their own discovery records stash it
  (e.g. vLLM dynamic LoRA via `register_model` / `unregister_model`).
  Mirrors the `on_publisher_ready` handoff idiom.

## Contract for `generate`

The stream item type is `Result<LLMEngineOutput, DynamoError>`.

Exactly one **terminal item** must be the last item yielded. A terminal
item is either:

  * `Ok(chunk)` with `finish_reason = Some(...)`, or
  * `Err(dynamo_err)` carrying a typed mid-stream failure.

Non-terminal items are `Ok(chunk)` with `finish_reason` unset. Terminal
`Ok` chunks may carry tokens (the final tokens of the completion) or be
empty — the contract is that `finish_reason` (or an `Err`) marks the end.

`completion_usage` on a terminal `Ok` chunk is optional (but recommended —
the OpenAI frontend aggregates it when present).

In debug builds, the framework wraps the stream in a validator that
panics on violations — loud failures in dev and test, compiled out in
release.

Rule the validator enforces:

1. No item may be yielded after a terminal item (terminal `Ok` chunk or `Err`).

The validator does **not** enforce "stream must end with a terminal
chunk" — a stream may end early for legitimate reasons (adapter breaks
on cancellation before the engine's final yield). The conformance kit
catches the missing-terminal case with `ConformanceFailure::NoTerminalChunk`,
so run it against your engine to confirm end-of-stream correctness.

Engines **must** poll `ctx.is_stopped()` between yields and, on
cancellation, emit a terminal chunk whose `finish_reason` is
`FinishReason::Cancelled`. The conformance kit enforces this — any
other `finish_reason` after cancellation (`Length`, `Stop`, etc.) is
treated as the engine ignoring the cancel signal. The framework also
runs an out-of-band monitor that calls `engine.abort(ctx)` when either
`stopped()` or `killed()` fires — this is for releasing engine-side
resources (KV slots, scheduler entries) and runs concurrently with the
in-stream cancel check.

## Output construction

Non-terminal chunks use `chunk::token(id)`. Terminal chunks use the
upstream `LLMEngineOutput` constructors, optionally chained with the
`LLMEngineOutputExt` fluent setters:

```rust
use dynamo_backend_common::{chunk, LLMEngineOutput, LLMEngineOutputExt, usage};

// Non-terminal
yield Ok(chunk::token(id));

// Length-terminated with final token(s) and usage stats.
yield Ok(LLMEngineOutput::length()
    .with_tokens(vec![final_id])
    .with_usage(usage(prompt_len, n)));

// Cancellation with partial-usage stats.
yield Ok(LLMEngineOutput::cancelled()
    .with_usage(usage(prompt_len, generated)));

// Typed mid-stream error — preserves BackendError variant downstream.
yield Err(dynamo_backend_common::error::invalid_argument("bad request"));

// Also available upstream: LLMEngineOutput::stop(), LLMEngineOutput::error(msg).
```

`completion_usage` on the terminal chunk is optional — the frontend
aggregates it when present. `usage(prompt, completion)` computes
`total_tokens` for you (saturating on overflow).

## Design Constraints

- **ZERO duplication across engine implementations.** Before writing
  logic inside an `LLMEngine` impl, check whether the same logic already
  exists in another engine. If it does, extract into `Worker` or a
  shared utility.

- **One `Worker`, one engine trait per modality.** `Worker` owns
  runtime lifecycle. `LLMEngine` (token) and `RawEngine` (raw media)
  own inference; they share the same lifecycle methods and `Worker`
  drives both via the `EngineKind` forwarders. No intermediate traits
  or mixins between an engine trait and a concrete backend. A new media
  modality is a new `RawEngine`, not a new trait or a new `EngineKind`
  variant.

  `EngineKind` is public and `#[non_exhaustive]`: a `DirectEngineFactory`
  returns an `EngineBuild` carrying one, so it is how an engine of any kind
  reaches the direct-mode host. The two hosts share the enum and each serves a subset: `Worker`
  serves `Llm` and `Raw` (it is built with `new`, `new_raw` or `from_kind`,
  and `run` and `run_with_drt` reject a kind it does not serve), and the
  direct-mode host serves `Llm` and `Action`.
  A host rejects a kind it does not serve as a configuration error
  (`validate_model_input`, `validate_direct_engine`), and the forwarders
  carry an arm for every kind. That is deliberate: one enum is the one
  place a kind is added, and a host starts serving another kind without a
  second type.

  An experimental engine kind is the exception to "not a new trait or
  variant": its trait has its own file under `experimental/`, declared in
  `experimental.rs` and imported by name, with no compatibility guarantee,
  and it has its own `EngineKind` variant until it is ready to join
  `engine.rs`. This follows the router's
  `plugins::experimental` convention
  ([`lib/router/kv-router/AGENTS.md`](../../router/kv-router/AGENTS.md)).

  **Why the two traits repeat the lifecycle signatures (no shared
  `LifecycleEngine` supertrait):** Python expresses "shared lifecycle,
  divergent `generate`" via inheritance (`BaseEngine`); Rust uses two sibling
  traits + the `EngineKind` enum — idiomatic for a small variant set. A
  supertrait would dedupe the seven lifecycle signatures but split every engine
  `impl` (PyO3 bridge, mocker, conformance kit, test mocks) in two, and the
  lifecycle set is closed/stable so that edit cost is paid ~never. The
  asymmetry (Python inheritance ↔ Rust enum) is intentional. Mapping: Python
  `BaseEngine` ≡ the lifecycle methods both traits declare; `isinstance`
  routing ≡ the `EngineKind` match.

- **Object-safe trait.** `Arc<dyn LLMEngine>` must work. All methods
  take `&self`. Constructors are backend-specific, not on the trait.

- **Non-generic `Worker`, `EngineAdapter`, and `run()`.** All hold
  `Arc<dyn LLMEngine>`. This is load-bearing for the PyO3 path:
  `components/src/dynamo/common/backend/worker.py` is a thin shim
  over `dynamo._core.backend.Worker` (this crate), so Python engines
  plug in through the same `Arc<dyn LLMEngine>` slot via a
  `PyLLMEngine` adapter.

- **Reuse `DynamoError`.** Trait methods return `DynamoError`
  (`dynamo_runtime::error`), the workspace-wide standardized error.
  Engine-originated failures use `ErrorType::Backend(BackendError::X)`
  where `BackendError` is the runtime's nested category enum. No custom
  error types on a path that reaches a request. The error types this crate
  does define stay off that path:
  - The engine plugin API (`plugins.rs`) returns `EnginePluginRegistryError`
    and `EngineProviderError` when an engine type is registered or resolved
    at startup, as the router plugin registry does, so that a host can tell
    an unknown engine type from one that does not support it. Each host
    turns them into its own startup error. A plugin's factory and its
    engine return `DynamoError` like any other engine.
  - The conformance kit reports `testing::ConformanceFailure`.
  - Private enums classify a failure inside one module: `RecoveryError`
    in `kv_publisher/zmq_recovery.rs` and `ProbeError` in `direct.rs`.

## Disaggregated Serving

`DisaggregationMode` (`disagg.rs`) is metadata carried on `WorkerConfig`.
`Aggregated` is the default and keeps existing callers unchanged.
`CommonArgs` (`args.rs`) exposes the `--disaggregation-mode` flag (env
`DYN_DISAGGREGATION_MODE`) so engines that flatten `CommonArgs` get the
flag automatically.

What the **`Worker`** does with the mode at registration time:

- `Prefill` → register with `ModelType::Prefill` (legacy marker bit, no
  OpenAI surface — dual-emitted for cross-version compat) and
  `WorkerType::Prefill` regardless of `endpoint_types`, so the frontend's
  `PrefillRouter` targets it via `worker_type`.
- `Decode` → keep `endpoint_types` and honor `enable_local_indexer`
  for declared KV event sources, including their recovery endpoints.
- `Aggregated` → register with the parsed `endpoint_types`.

What an **`LLMEngine`** does with the mode (engine-side dispatch in
`generate`): see `examples/mocker` for a worked reference. The mocker
stamps a synthetic `disaggregated_params` payload on the prefill terminal
and rejects decode requests that arrive without `PrefillResult`. Real
engines run an analogous protocol with their own KV transfer transport.

`is_quiescent` is the prefill shutdown predicate: the `Worker` drains
**prefill workers by default** (waiting the full budget) and polls
`is_quiescent` only to exit early — return `Some(true)` once in-flight
NIXL/KV transfers are done, `Some(false)` while they're pulling. The
`Worker` owns the mode-gate, the poll loop, and the timeout. Engines that
can't introspect leave the default `Ok(None)` (wait the budget);
aggregated/decode engines are never polled (drain is prefill-only).

`PrefillResult` and `BootstrapInfo` are re-exported from
`dynamo-backend-common` so engines don't need a separate `dynamo-frontend-protocols`
dep just to read these fields off `PreprocessedRequest`.

## Adding a New Engine

1. Create the engine as a library crate depending on `dynamo-backend-common`, under `lib/backends/<backend>/`, beside `dynamo-sglang`, `dynamo-vllm`, `dynamo-trtllm` and `dynamo-lpx`. Do **not** place Rust crates under `components/src/dynamo/` — that tree is the Python package namespace.
2. In `src/engine.rs`: `struct YourEngine; impl LLMEngine for YourEngine`, plus an inherent constructor that takes typed options: `impl YourEngine { pub async fn connect(options: YourEngineOptions) -> Result<(Self, WorkerConfig), DynamoError> }`. The options carry the caller's base `WorkerConfig`, and `connect` fills in what the engine reports; `DisaggregationMode::registration_component()` gives the component the role registers under. The options type has `pub fn validate(&self) -> Result<(), DynamoError>`, which rejects settings the engine cannot serve (it calls `self.transport.validate()`), and `connect` calls it first. The crate does not parse a command line or use `clap` (see [`lib/backends/AGENTS.md`](../AGENTS.md)).
3. Implement `start`, `generate`, `cleanup` (required) and `abort` (optional).
4. Put the command line and `src/main.rs` in a separate binary crate: `lib/sidecar/<backend>/` for an engine that runs behind a sidecar. Its `Args` flatten `SidecarArgs`, and an `engine_options()` method maps them to the engine's options; `CommonArgs::worker_config()` gives the `WorkerConfig` that the common flags describe. `main` validates the options before the runtime starts, then hands the runtime settings and the `connect` future to the shared sidecar runner:
   ```rust
   fn main() -> anyhow::Result<()> {
       let options = <Args as clap::Parser>::parse().engine_options();
       options.validate()?;
       dynamo_sidecar_common::run((
           options.worker.runtime.clone(),
           YourEngine::connect(options),
       ))
   }
   ```
   The sidecars Dynamo ships do not call `connect` themselves: each builds through its engine plugin's factory and calls `dynamo_sidecar_common::run_engine(engine_bootstrap(factory, url, worker))`. To serve the engine from a `--direct` frontend, or to build its sidecar through the same factory, register it as an engine plugin: see [`../plugins/AGENTS.md`](../plugins/AGENTS.md).
5. Use `engine.rs` from `lib/backends/common/examples/mocker/` as a template for the `LLMEngine` implementation. That example is one self-contained binary, so it parses its own arguments in `from_args(argv)` and its `main.rs` calls `dynamo_backend_common::run(Arc::new(engine), config)`.
6. Run the conformance test kit (see Testing below) against your engine.

## Error Handling

Engines return `DynamoError` from `start`, `generate`, `cleanup`, and
their constructor. Build one with the constructors in `error.rs`
(`invalid_argument`, `engine_shutdown`, `cannot_connect`,
`connection_timeout`, `stream_incomplete`), or with `backend_error` for a
category that has none:

```rust
use dynamo_backend_common::BackendError;
use dynamo_backend_common::error::{backend_error, invalid_argument};

return Err(invalid_argument(format!("bad param: {reason}")));
return Err(backend_error(BackendError::Unknown, "engine returned no output"));
```

**Convention: all errors emitted from backend-common and from engine
implementations use `ErrorType::Backend(BackendError::X)`.** From the
frontend/router's perspective, everything bubbling up through the
backend layer has originated "from the backend" — the internal split
between Worker framework code and engine implementation code is not
visible (or relevant) outside the backend. Top-level `ErrorType::X`
variants are reserved for non-backend code paths (pipeline transport,
frontend parsing, router scheduling).

Two constructors in `transport/status.rs` are exceptions: `transport::cancelled()` builds `ErrorType::Cancelled`, and a gRPC `UNIMPLEMENTED` status maps to `ErrorType::NotImplemented`. A gRPC `CANCELLED` status still maps to `BackendError::Cancelled`.

Common nested categories: `BackendError::InvalidArgument` (engine or
setup rejected the input), `BackendError::CannotConnect` (can't reach
discovery / a dependency), `BackendError::EngineShutdown` (engine
failed to start / crashed), `BackendError::Unknown` (uncategorized),
`BackendError::StreamIncomplete` (stream ended before the engine
could finish), `BackendError::Cancelled`, `BackendError::ResponseTimeout`,
`BackendError::Disconnected`, `BackendError::ConnectionTimeout`.

Mid-stream errors have two equivalent terminal forms:

  * **Typed** (preferred): yield `Err(DynamoError)` from the stream.
    Forwarded as `Annotated::error` with the `ErrorType::Backend(...)`
    variant preserved end-to-end. Use this when the failure category
    matters to the caller (e.g. `BackendError::InvalidArgument` vs.
    `Disconnected`).
  * **String**: yield `Ok(LLMEngineOutput::error(msg))`. Convenient for
    pure message-level failures. Loses the typed `BackendError` variant.

## KV-aware Routing & Component Metrics

Two engine-declared surfaces; both are **push-driven** — engines call into
framework-owned publishers from their natural producer thread. No tokio
poll task, no snapshot-fn latency ceiling, no GIL on the framework side.

- `kv_event_sources() -> Vec<KvEventSource>` — KV cache event
  descriptors, one per data-parallel rank. Drives the router's prefix
  cache.
- `setup_metrics(ctx) -> MetricsBindings` — declares the engine's
  `dp_ranks` and (optionally) an `on_publisher_ready` closure that
  receives the constructed `SnapshotPublisher`.

`Worker` calls both once after `start()` succeeds, constructs the
publishers itself, and hands them back via the engine's `on_ready`
closures. Engines never instantiate publishers. On shutdown, `Worker`
drops the handles while NATS is still alive; engines stop their
producer threads in `cleanup()`.

### `KvEventSource` flavors

Pick based on how the engine's KV event API is shaped:

- `Zmq { endpoint, topic, dp_rank, image_token_id }` — engine already
  publishes to a ZMQ PUB socket. `Worker` subscribes directly. Set
  `image_token_id` to the model's image placeholder token to enable exact
  multimodal KV routing; `None` keeps text-prefix routing for images.
- `Push { on_ready, dp_rank }` — engine has a programmatic event
  surface. `Worker` constructs the publisher, then calls
  `on_ready(publisher)` once during setup. The engine stashes the
  publisher and drives `publish_stored` / `publish_removed` from its
  own thread. The engine **must** stop that thread in `cleanup()`.

### `SnapshotPublisher` (mirrors `KvEventSource::Push`)

`setup_metrics(ctx)` returns:

```rust
pub struct MetricsBindings {
    pub dp_ranks: Vec<u32>,
    pub on_publisher_ready: Option<OnSnapshotPublisherReady>,
}
```

When `dp_ranks` is non-empty, `Worker`:

1. Constructs `ComponentGauges::new(metrics, &dp_ranks)` — the
   constructor seeds each rank's child gauges at zero so empty
   `GaugeVec` families still render in `/metrics` (the prometheus
   text encoder skips families with no children).
2. Constructs one `WorkerMetricsPublisher` per rank (NATS endpoint
   for the router's `kv_used_blocks` load signal).
3. Wraps both in an `Arc<SnapshotPublisher>` and invokes
   `on_publisher_ready(publisher)`.

The engine stashes the `Arc<SnapshotPublisher>` and calls
`publisher.publish(dp_rank, ComponentSnapshot { … })` from its natural
producer thread (engine iteration callback, stat-logger, ZMQ recv,
etc.) on every tick. `publish` is the hot path: one atomic gauge
write per field plus one NATS publish. No allocation, no GIL.

```rust
impl SnapshotPublisher {
    pub fn publish(&self, dp_rank: u32, snap: ComponentSnapshot);
}
```

Single source of truth for both consumers — the `/metrics` scrape
(gauges) and the KV router (NATS `kv_used_blocks` signal) see the
same `ComponentSnapshot`.

`ComponentSnapshot.kv_cache_hit_rate` is tri-state: `None` means "no
data yet" or "no prefix cache" — the gauge child is not written, so
`/metrics` omits it. `0.0` is a legitimate zero-hit measurement and
DOES write.

### PyO3 bridge

`lib/bindings/python/rust/backend.rs` implements `setup_metrics` for
Python engines. It calls Python's `component_metrics_dp_ranks()` to
get the rank list, then — if non-empty — builds an
`on_publisher_ready` closure that calls Python's
`attach_snapshot_publisher(publisher)` under the GIL. Python engines
expose two methods, mirroring `KvEventSource::Push` shape:

- `component_metrics_dp_ranks() -> list[int]`
- `attach_snapshot_publisher(publisher: SnapshotPublisher) -> None`

Per-rank engine gauges always emit (seeded at construction) when
`dp_ranks` is non-empty — operators see baseline gauge lines even
before the first push.

### Conformance

The kit asserts `kv_event_sources()` and `component_metrics_dp_ranks()`
are idempotent across calls (rank sets stable for the engine's
lifetime) and that `on_publisher_ready` runs at most once per
`setup_metrics` invocation. See `lib/backends/common/src/testing.rs`.

## Logging

Keep logging standardized across all Rust engines. When adding or
changing a log message in one engine, check whether the same lifecycle
event is logged in the others and update them to match.

Level standards:
- `tracing::info!` for lifecycle milestones (engine started, serving
  begun, cleanup complete). `Worker` already emits "Serving {model} on
  …" and "Engine cleanup complete" — engine code adds its own only
  when those don't already cover the event.
- `tracing::debug!` for per-request events (request abort, cancellation).
- `tracing::warn!` for recoverable problems.
- `tracing::error!` only for unrecoverable failures.

## Tracing / OpenTelemetry

Rust engines use the `tracing` crate directly for static-name spans —
spans opened inside `generate()` nest under the framework's `handle_payload`
parent automatically (set up by the runtime at
`lib/runtime/src/pipeline/network/ingress/push_endpoint.rs`). When
trace export is on (`OTEL_TRACES_EXPORTER=otlp`, or `OTEL_EXPORT_ENABLED=1` when that
is unset; see `lib/runtime/src/logging.rs`), these spans export
as OTLP via the `tracing-opentelemetry` layer; otherwise they remain local.

For **dynamic** span names — names computed at runtime, which `tracing::info_span!`
can't handle — use `dynamo_backend_common::telemetry::start_span(name)`. It
goes through OTel directly while still inheriting the bridged parent context;
the returned `SpanGuard` closes on drop. Both paths land in the same trace
tree.

Two patterns worth knowing:

- Prefer `.instrument(span)` on futures / streams over
  `let _g = span.entered();`. The `Entered` guard pins the span to the
  current thread; holding it across an `.await` either fails to compile
  or — under `tokio`'s single-threaded scheduler — leaves the span entered
  on whatever task polls you next.
- `tokio::spawn(fut.in_current_span())` — bare `tokio::spawn` does NOT inherit
  the current span, so logs and events from the spawned task lose the
  trace_id.

For outbound calls that need to carry trace context (HTTP / TCP / custom
transports), use `dynamo_runtime::logging::inject_trace_headers_into_map(...)`
or `get_distributed_tracing_context()`. NATS egress is auto-injected by the
runtime; engines do nothing.

## Testing

Enable the `testing` cargo feature to pull in the conformance kit:

```toml
[dev-dependencies]
dynamo-backend-common = { workspace = true, features = ["testing"] }
```

```rust
use dynamo_backend_common::testing;

#[tokio::test]
async fn my_engine_satisfies_contract() {
    testing::run_conformance(MyEngine::new_for_test)
        .await
        .expect("conformance");
}
```

`run_conformance` takes a factory rather than a built engine — it
constructs one engine for the main lifecycle test and a second
pristine engine for the "cleanup before start" check.

Encode-role engines call `run_encode_conformance`. It sends a multimodal
request and checks the narrower handoff response contract: one terminal `Stop`
chunk, no generated tokens, and an object-shaped `encoder_result`. Terminal
usage remains optional; when provided, it must report zero completion tokens
consistently. Encode engines must also satisfy the common KV source, metrics,
concurrency, cancellation, and cleanup lifecycle guarantees.

The kit asserts:

- `start()` returns a non-empty `EngineConfig.model`.
- A single `generate()` yields a well-formed stream ending in a
  terminal chunk (`finish_reason` set; `completion_usage` is optional).
- 8 interleaved `generate()` calls all complete successfully
  (catches shared-state bugs under concurrent polling).
- After `stop_generating()` fires mid-stream, the stream terminates
  within a 2s deadline (else `CancellationNotObserved`). If the last
  chunk yielded is not a `FinishReason::Cancelled` terminal — any
  other terminal reason, or no terminal at all — the check raises
  `ConformanceFailure::CancellationIgnored`.
- `cleanup()` succeeds and is idempotent (two calls in a row both Ok).
- `cleanup()` is safe on a never-started engine — mirrors `Worker`'s
  post-start-failure path. Failures here surface as
  `CleanupWithoutStartFailed`.

For raw media engines, `testing::run_raw_conformance(factory)` is the
`RawEngine` analog. Raw responses are opaque JSON (no `finish_reason`,
no token bookkeeping, no `kv_event_sources`), so it pins the
modality-neutral contract only: `start()` returns a non-empty model and
leaves `EngineConfig.llm` `None`; `generate()` yields a non-empty all-`Ok`
stream; 8 interleaved calls complete; cancellation terminates the stream
within the deadline; and `cleanup()` is idempotent + safe before start.

Also available: `testing::mock_context()` and
`testing::cancelling_context(after)` for hand-written tests.

## Key Files

| File | What it does |
|------|-------------|
| `engine.rs` | `LLMEngine` trait, `EngineConfig`, `GenerateContext`, `MetricsBindings`, `OnSnapshotPublisherReady`, `ComponentSnapshot`, `chunk::token`, `LLMEngineOutputExt` setters, `usage()` helper. Re-exports `PreprocessedRequest` / `LLMEngineOutput` / `FinishReason` / `PrefillResult` / `BootstrapInfo` / etc. |
| `metrics.rs` | `EngineMetrics` (capability handle passed to `setup_metrics` — `add_expfmt_callback` for foreign registries + precomputed `auto_labels` for FFI). `LifecycleGauges` (framework-owned `cleanup_time` / `drain_time` / `model_load_time`). `ComponentGauges` (per-rank `total_blocks` / `gpu_cache_usage_percent` / `kv_cache_hit_rate`; seeded at construction). |
| `snapshot_publisher.rs` | `SnapshotPublisher` — single push surface. `publish(dp_rank, ComponentSnapshot)` fans out inline to `ComponentGauges` and per-rank `WorkerMetricsPublisher`. |
| `publisher.rs` | `setup_publishers` — constructs `KvEventPublisher`s + `SnapshotPublisher` from engine bindings; owned by `Worker` until shutdown. |
| `worker.rs` | `Worker` — runtime lifecycle: create `DistributedRuntime`, register model (with `disaggregation_mode` adjustments), serve endpoint, orchestrate drain + cleanup. `WorkerConfig` and the public `EngineKind` live here. |
| `direct.rs` | The direct-mode host, for a frontend that dials engines it does not run: `serve_direct_engines`, `DirectEngineFactory` (returns an `EngineBuild`), `DirectEngineSpec`, `DirectEngineOptions`, `DirectDispatch`. Probes each engine until it serves, registers it under its own instance id, dispatches its requests in-process, and withdraws it on `engine_lost`. The only host of `ActionEngine`. |
| `plugins.rs`, `plugins/host.rs` | The engine plugin API: `EnginePluginRegistry` and the provider, factory and target types a plugin registers; `plugins::host` resolves an engine type and adapts its factory to the direct host. Layout and rules: [`../plugins/AGENTS.md`](../plugins/AGENTS.md). |
| `experimental.rs`, `experimental/` | Experimental APIs with no compatibility guarantee. `experimental.rs` only declares the submodules, one file per API. `experimental/actions.rs` holds the `ActionEngine` trait and re-exports its frame types. `experimental/connection.rs` and `experimental/connection/` hold the connection interface (plugin, connection, entry, tokens payload, `Serving<P>`, `CallContext` with its abort slot) and, behind `testing`, a fake engine and plugin for host tests. |
| `adapter.rs` | `EngineAdapter` — bridges `LLMEngine` to `AsyncEngine` (token telemetry, disagg first-token, debug validator). `RawEngineAdapter` — bridges `RawEngine` to `AsyncEngine` (JSON passthrough, cancellation monitor; no token telemetry/disagg). `JsonProbeAdapter` — JSON health-check wrapper for the LLM path (the raw path is already JSON-shaped). |
| `run.rs` | `pub fn run(engine, config)` (LLM) and `pub fn run_raw(engine, config)` (raw media) — entry points used by per-backend `main.rs`. Non-generic. |
| `structural_tag.rs` | `StructuralTagFlag` (the `--dyn-structural-tag` value, which an engine plugin's parameters also deserialize by the flag's rules), its parser, and `resolve_structural_tag`. |
| `args.rs` | `CommonArgs`, the worker command-line flags a backend binary flattens; `dynamo-sidecar-common`'s `SidecarArgs` flattens it for gRPC sidecars. |
| `disagg.rs` | `DisaggregationMode` enum (`Aggregated` / `Prefill` / `Decode` / `Encode`) with `clap::ValueEnum` derive. `registration_component()` is the component a role registers under. |
| `error.rs` | Re-exports `DynamoError`, `ErrorType`, `BackendError` from `dynamo-runtime`, and the constructors `backend_error`, `invalid_argument`, `engine_shutdown`, `cannot_connect`, `connection_timeout`, `stream_incomplete`. No custom error types. |
| `transport.rs`, `transport/` | The connection to an engine's native server: `GrpcEndpoint`, `HttpEndpoint`, `GrpcTransportConfig` (an engine plugin's parameters deserialize it too, with durations in whole seconds), `GrpcChannelPool`, `lazy_channel`, `startup_deadline`, gRPC status mapping (`status_to_dynamo`, `stream_status_to_dynamo`, `protocol_error`) and `Struct` <-> JSON (`json_to_struct`, `struct_to_json`). The `tonic-v14` feature adds `transport::v14` and the `_v14` codecs for engines generated against prost 0.14. |
| `validate.rs` | Debug-build stream validator. Compiled out in release. |
| `testing.rs` | Conformance test kit. Gated behind the `testing` feature. |

## PyO3 binding

Shipped: `dynamo._core.backend.Worker` is a PyO3 binding that hands a
`PyLLMEngine` (Python-implemented) into the same `Arc<dyn LLMEngine>`
slot the Rust path uses. The Python-side
`dynamo.common.backend.Worker` (`components/src/dynamo/common/backend/worker.py`)
is a thin wrapper that drives this. The lifecycle state machine,
signal handling, and graceful-shutdown orchestrator live entirely in
this crate — Python adds no lifecycle logic.
