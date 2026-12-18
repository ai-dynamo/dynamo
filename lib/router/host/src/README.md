# Router Host Layer

This crate (`dynamo-router-host`) is the router's host layer. It embeds the selection core from `lib/router/kv-router`
(scoring, queues, load tracking) and adds what a running request needs around it: session
affinity, booking ownership, dispatch, cancellation, and the optional encode and prefill hops.
For which processes embed it and where their boundaries are, see
[`components/src/dynamo/router/AGENTS.md`](../../../../components/src/dynamo/router/AGENTS.md).
The module map and the rules for changing this code are in [`AGENTS.md`](AGENTS.md).

## Layer map

The frontend pipeline (`lib/frontend/discovery/src/pipeline.rs`, `PreprocessedRouting::build_pipeline`)
runs these stages in order:

```mermaid
flowchart LR
    pre[preprocessor] --> mig[migration] --> detok[detokenizer]
    detok --> enc["EncoderRouter<br/>(operator)"] --> pf["PrefillRouter<br/>(operator)"]
    pf --> host["RoutingHost<br/>decode or aggregated set"]
    enc -. encode hop .-> epush["round-robin PushRouter<br/>encode workers"]
    pf -. prefill hop .-> phost["RoutingHost<br/>prefill set"]
    pf -. conditional-disagg preview .-> host
```

`RoutingHost` is the pipeline's terminal engine. `EncoderRouter` and `PrefillRouter` are
operators in front of it, not `RoutingHost`s. `PrefillRouter` holds a separate `RoutingHost` for
the prefill worker set (built in `prefill_router/activation.rs`) and sends the prefill hop
through it. It also keeps a handle to the decode `RoutingHost`, which it uses only to preview
decode for conditional disaggregation. `EncoderRouter` sends the encode hop through its own
round-robin `PushRouter`. `prefill_router/conditional_bypass.rs` plans conditional admission;
`prefill_router/mod.rs` handles the Prefill hop and Decode continuation.

A `RoutingHost` serves one worker set. What it holds (composition, not call order):

```mermaid
flowchart TB
    host[RoutingHost] --> push["PushRouter<br/>discovery and transport"]
    host --> policy[RoutingPolicy]
    policy --> kv["KV: KvRouter<br/>selects and books; never dispatches"]
    policy --> builtin["Hosted picker or Direct"]
    kv --> index[Indexer]
    kv --> leases["RequestLeaseManager<br/>booking ownership and expiry"]
    kv --> core["EmbeddedSelection<br/>SelectionService / SelectionCore"]
    kv --> kvlora["Optional LoraKvPolicy"]
    host --> hostedlora["Optional LoraHostedPolicy<br/>round-robin or random only"]
    kvlora --> domain["LoraHost endpoint domain<br/>filter, controller, and shared demand"]
    hostedlora --> domain
    host --> affinity["Optional affinity and hosted occupancy"]
    host --> metrics[Request metrics]
```

The state a `RoutingHost` reads (the index, the slot-tracker replicas, worker load, KV event-source membership, per-worker runtime configs) is kept up to date by the crate `dynamo-state-sync` ([`lib/router/state-sync`](../../state-sync/AGENTS.md)), which is below this one and imports neither this crate nor `discovery`.

The optional concrete `LoraHostedPolicy` selects a worker before dispatch and returns a typed `LoraDemandLease` for registered adapters. It intersects eligible workers with free capacity, keeps the lease in the request guard, and bounds transport fallback to those candidates. Requests without a LoRA selection continue through the usual affinity and occupancy paths. The KV path instead holds a concrete `LoraKvPolicy` and supplies a request-scoped eligibility refresh alongside selection; the scheduler's global availability provider carries no adapter label. The refresh rechecks current registration and placement without widening the caller's allowed or live worker sets.

Normal `ModelManager` construction shares endpoint-scoped `LoraDemand` between the concrete policies and starts the LoRA-only peer feed independently of scheduler replica sync. The public `RoutingHostBuilder::lora((filter, estimator))` compatibility constructor provides local demand only and does not start a peer feed. Runtime-v2 adapters retain single-home routing and bypass the dynamic allocator and demand estimator; their resolver metadata lives in `RoutingHints.runtime_lora`, flattened to the unchanged worker-wire keys.

What a KV request does in `RoutingHost::generate` (call order):

```text
1. validate request-supplied worker pins against discovery
2. aggregated: start, or resume after migration, the classifier lifecycle (decode does so only
   when its own `KvRouter` has the classifier; in disaggregated serving `PrefillRouter` owns
   the lifecycle, see [Per-stage roles](#per-stage-roles))
3. affinity: acquire the session's slot (hard mode pins the worker; soft mode prefers it)
4. KvRouter → SelectionCore: select and book the worker (Lease admission)
5. track: RequestGuard takes ownership of the booking and records the routing decision
6. PushRouter: dispatch to the worker, stamped with `elapsed_since_arrival_ms` (time since the
   frontend received the request, plus the time a gateway in front of it reports in
   `x-dynamo-elapsed-since-arrival-ms`) so a backend can order admission by the original arrival
7. affinity: bind the session to the worker once the stream starts
   (if dispatch fails under hard affinity and the worker is gone, invalidate the binding)
```

On the KV plane, a query-only request (`query_instance_id`) skips step 2, only looks up the session's target in
step 3 without acquiring it, selects with `Query` admission in step 4 so nothing is booked, and
returns the selection instead of steps 5–7.

Selection and booking happen in `KvRouter`. The host owns dispatch and tracks the request until
its booking is released:

```mermaid
sequenceDiagram
    participant C as caller
    participant H as RoutingHost
    participant K as KvRouter / SelectionCore
    participant L as RequestLeaseManager (owned by KvRouter)
    participant D as LoRA demand (when applicable)
    participant G as RequestGuard
    participant W as PushRouter to worker
    H->>K: select and book (Lease admission)
    K->>D: begin demand for an accepted registered-adapter booking
    K-->>H: worker + booking + optional demand lease
    H->>L: KvRequestCleanup commits the booking and registers both leases
    H->>G: move the cleanup into the guard
    H->>W: dispatch
    W-->>H: response stream
    H-->>C: stream wrapped by the guard
    G->>K: first tokens mark prefill complete
    G->>L: output progress keeps the lease alive
    G->>L: stream end or error calls finish()
    L->>D: release the booking's demand lease
    L->>K: release the scheduler booking
    K-->>L: release result (logged if it fails)
```

Discovery builds the pipeline once per Decode or Aggregated worker set
(`lib/frontend/discovery/src/watcher.rs`). Only a Decode set gets a real `PrefillRouter`; every other set gets a
disabled one that always passes requests through. Prefill worker sets, and Encode worker sets
that serve no model type of their own, build no pipeline: they are reached only through these
hops.

Native Encode validates media against the configured E/P pairing. Failed Encode or
downstream attempts schedule bounded background disposal of unconsumed exports.
Successful consumption adds no cleanup wait.

## Per-stage roles

| Stage | Router | Selection | Books | Notes |
|---|---|---|---|---|
| Aggregated | `RoutingHost` of the aggregated set | KV or builtin | Yes (KV) | Owns the request's classifier lifecycle. |
| Decode | `RoutingHost` of the decode set | KV with the decode profile written by `PrefillRouter`; the queue is a pass-through | Yes (KV) | Selects, books and dispatches. `ModelWatcher` builds its `KvRouter` without the classifier, so it starts no classifier lifecycle: `PrefillRouter` drives `Responding` / `Completed` / `Aborted` from this stage's response stream. |
| Prefill | `PrefillRouter` → prefill `RoutingHost` | KV or builtin; a prefill card that declares `router_config` overrides the decode set's mode | Yes (KV) | A KV-routed binding owns `RequestClassifier` + `DispatchGate`, and `PrefillRouter` owns the request's `RequestLifecycle`; see [Classifier ownership](#classifier-ownership-in-disaggregated-serving). A binding without the classifier starts no lifecycle; `PrefillRouter` still resumes one that a classified attempt parked. |
| Encode | `EncoderRouter` | Round-robin `PushRouter`; no `KvRouter` | No | Optional consumers fall back inline; consumers declaring `requires_encoder_result` fail closed. |

### Classifier ownership in disaggregated serving

- `PrefillRouter` installs the classifier, when the frontend configures one, on each
  KV-routed prefill binding. The bindings of one `PrefillRouter` share one classifier runtime,
  so the classifier keeps its state when the prefill target is rebuilt. Its context reports
  the workers and the block size of the binding that activated last; a classifier reads
  `block_size()` where it uses it. The runtime is scoped to the router's cancellation token.
- `PrefillRouter` starts the lifecycle, or resumes the one a failed attempt parked in
  `migration_state`, before prefill selection. The prefill scheduler classifies, queues and
  gates the request. `PrefillRouter` then emits `Sent(prefill_worker)` and judges the decode
  response stream as decode's own monitor does: `Responding` on the first item, `Completed` at
  a clean end, and `Aborted` on a client stop, a failed terminal frame, or an error item. One
  difference: an error item does not report `Responding`, where decode's monitor reports it
  for any first item. An error that migration can retry parks the lifecycle instead. A
  prefill that finishes the whole request completes the lifecycle directly.
- No event names a decode worker. `Sent`, `Responding` and `Completed` name the prefill
  worker, also while a decode worker streams the response, and `Aborted` names it when one
  was selected. The classifier's worker view and its gate's targets are prefill workers.
- A retry is not classified again, and `PrefillRouter` resumes its parked lifecycle on
  whatever path the retry takes, so decode never resumes it. Only a binding with the
  classifier reports a worker. With no prefill target the retry passes through to decode. On
  a binding without the classifier it runs that binding's prefill hop, which is not
  KV-routed: every KV-routed binding of a router that parked a lifecycle has the classifier.
  Either retry reports no `Sent` or `Responding`, and its `Completed` or `Aborted` names the
  worker of the classified attempt. If that attempt failed before it selected a worker, there
  is no worker to name and a completed retry reports `Aborted` with no cause.
- Two states classify and queue nothing: no prefill target (the request passes through to
  decode), and a prefill target that is not KV-routed. A third state loses only the
  frontend's queue thresholds: a KV-routed prefill target whose card advertises a
  `router_config` that enables no queueing. An advertisement replaces the frontend's router
  settings. Only the policy file carries over, when the advertisement names none, and
  without its `router` section; so the file's policy classes still queue there, and a
  threshold set by a flag does not. The classifier is still installed there. `PrefillRouter`
  logs the first two when the frontend configures a request classifier or request queueing,
  and the third when it configures request queueing.
- `decode_busy_threshold_frac` is enforced by neither hop: the decode queue is a pass-through
  and the prefill router books no decode load. `ModelWatcher` warns when a policy sets it.

### Prefill hop

- Sends a copy of the request with `max_tokens = 1` under its own cancellation context, so
  prefill survives a client disconnect once decode depends on its KV.
- If the prefill worker publishes bootstrap information, prefill runs in the background and
  decode is routed immediately. Otherwise the hop waits for `disaggregated_params`.
- If background prefill fails while decode streams, the hop stops decode and waits up to 5 s
  for its stream to end before returning the failure, so decode's booking is released before
  Migration retries under the same request id. When Migration can retry the failure, the hop
  first marks the stop as one for a retry, and decode's routing host parks the classifier
  lifecycle for the retry to resume instead of aborting it, as after a migratable decode
  failure. If decode has not ended within 5 s, the hop logs a warning, drops decode's stream,
  and returns the failure anyway. The drop aborts a classifier lifecycle decode still holds but
  only queues its booking's release, so the retry may still fail on that booking.
- If background prefill fails while decode is still being dispatched, the hop returns the
  failure at once and drops decode's request, which aborts its classifier lifecycle with no
  cause; the retry starts a new one.
- The two cases above describe a classifier lifecycle that decode's routing host holds. A
  lifecycle that `PrefillRouter` owns sees a background prefill failure as a failed dispatch,
  or as a failed item of the response it observes: it is parked for a retry that migration can
  make, and aborted with the cause otherwise.
- A prefill that finishes the whole request (for example EOS on the one-token step) is returned
  directly; decode does not run.
- Its KV router tracks neither active nor output blocks, whatever the prefill card, the decode
  set or the policy file's `router` section configures: prefill load is prompt-side.
- `into_decode_request` writes the handoff into the decode request: `bootstrap_info` or
  `prefill_result`, `routing.prefill_worker_id`, `migration_link`, and `staged_kv_cleanup = true`.
- Merges the prefill worker's KV-transfer topology constraints into the decode request's
  `routing_constraints`.
- Rewrites the decode request's `router_config_override`. `assume_kv_reuse` and
  `track_prefill_tokens` set decode's load accounting. Decode's overlap credit is fixed when the
  selection policy is built, from the worker role and whether conditional disaggregation is
  enabled; the per-request override no longer reaches scoring.

### Conditional disaggregation

1. Strip any client-supplied bypass annotation: only the router may bypass remote prefill.
2. Preview decode with `RoutingHost::preview_kv_route`: advisory, no booking, no affinity binding.
3. The policy decides from prompt and cached tokens, plus the prefill pool's load when the
   policy needs it.
4. If a decode busy threshold is configured, a busy or unknown decode worker vetoes the bypass.
5. On bypass, `plan_kv_route_from_preview` admits the previewed worker (re-selected with
   admission and pinned to it), and `dispatch_kv_plan` sends the request with the bypass
   annotation. Otherwise the request takes the remote prefill path.

Conditional disaggregation cannot be combined with a `request_classifier`: startup config
validation rejects that pairing because a bypass would skip prefill-side classification and
gating.

A bypassed request is not queued. It skips the prefill hop, whose queue admits disaggregated
requests, and the decode set's queue is a pass-through; only the policy's decode busy
threshold (step 4) and the router-wide reject thresholds stand between it and a busy decode
worker. `PrefillRouter` warns once per activation when conditional disaggregation and request
queueing are both configured and the policy sets no decode busy threshold.

Encoder handoffs that require Prefill, or lack producer release support, cannot bypass
an active Prefill pool. Raw media stays on Prefill after an optional Encode failure or when
Prefill requires encoder output; ordinary P/D media bypass is unchanged. A changed binding
invalidates a conditional media plan: release its decode booking and return retryable
`WorkerUnavailable`. A late untargeted fallback restores the prior request phase.

A failed decision falls back to remote prefill, except for `Cancelled` and `InvalidArgument`
errors, which return to the client.

### Session order of speculative decoding

A decode set uses the session order when the card of its workers has, in `runtime_data`,
`disagg_spec_decode` with `"version": 1` and `"order": "session"`, and `draft_model` with the
name of a second model. The frontend then installs a `SessionOrder` on the `PrefillRouter` of
that set and gives the decode `KvRouter` the cache term. Other sets do not change.

The adapters are the decode workers of the draft model. One request to an adapter is one draft
session. The prefill workers of the draft model stand for the draft prefill servers.

The session order finds the worker sets of the draft model through `DraftModelProvider`, a
trait that the model manager implements. It gets the decode endpoint of the draft model and a
`DraftPrefillSelector`. The selector has one operation: the selection of step 3. The session
order thus cannot use the prefill router of the draft model for a different purpose.

1. Make `seed` and `max_tokens` explicit. The draft decoder and the target decoder must
   sample with the same values, thus the two get the values of this request. The draft
   decoder needs the two values in each session. The default of `max_tokens` comes from the
   context length of the target model, which only the frontend knows.
2. Wait for a free session of an adapter that has a paired target decoder. Each adapter has
   at most `sessions` open requests. This count can be ahead of the draft decoder, which
   releases a session some time after the stop of a request. The adapter has the exact
   count: the adapter request of step 4 waits in the adapter until the draft decoder has a
   free session, and the adapter tries the open step again when the draft decoder refuses a
   session. The session order thus sends the adapter request one time. A request with `nvext.cache_salt` uses only an adapter whose card block has
   `"cache_salt": true`: its draft side keeps the prefix caches of two salts apart. When no
   adapter has this key, the request fails with a client error.
3. Select a prefill worker of the draft model (`select_draft_prefill`, no request) and read
   `url` from the `disagg_spec_decode` block of its card: the base URL of its draft prefill
   server. The cache salt is the namespace of this selection and of its record in the
   predicted cache state, as on the standard prefill path. When the draft model has prefill
   workers and this step gives no URL, the request fails here, before a leg starts.
4. Run the stock prefill leg and the adapter request at the same time. The adapter request is
   the same request with
   `extra_args.disagg_spec_decode = {"version": 1, "draft_prefill_url": "<url>"}`.
   It goes directly to the selected adapter.
5. When the prefill result and the first frame of the adapter are there, send the decode
   request with `extra_args.disagg_spec_decode = {"version": 1, "descriptor": D}`.
   `routing.allowed_worker_ids` permits only the decoders whose `pairing` is that of the
   adapter. When the request has `allowed_worker_ids`, the result is the intersection of
   the two sets: step 2 uses only an adapter that has a permitted decoder in its pair, and
   the request fails when there is none. The first frame does not go to the client.
6. When the decode stream ends or the client drops it, stop the adapter request. The session
   count of step 2 is free when the stream of the adapter request ends.

The descriptor has `request_id`, the ID of the session on the draft decoder, and the two
addresses `prefilled_relay` and `draft_api`. The session order does not read it.

The first frame of the adapter has a time limit of 30 s. The limit includes the wait in the
adapter for a free session and each new try of the open step there. A failure of the adapter
request fails the client request. The session order reads the class of the failure, not its
text: the refusal of a full draft decoder stays a capacity error, thus the client gets the
overload status, and each other failure is `Unavailable`. Only KV routing applies `allowed_worker_ids`, thus
the session order needs the KV router mode. For a different router mode, the frontend refuses
the model when it configures the worker set.

The adapter request can fail while the prefill leg is in progress, or after the prefill leg
completed its transfer. Only a decoder releases the blocks of a completed transfer: it
receives them. The session order thus waits for the end of the prefill leg before it fails
the client request. It stops the prefill leg only where the stock path does that for a client
that stops: the prefill worker has the capability `disagg_prefill_cancel_anytime_v1`, the
decode side supports that capability, and the handoff is not one that the decoder must
consume. A prefill leg that stops without this capability can leave the blocks of a transfer
that completed at the same time.

The decode request of the client must not start, because it has no draft session. For a
completed transfer, a release request goes out in its place: a decode request with
`max_tokens` 1, a stopped context and
`extra_args.disagg_spec_decode = {"version": 1, "release_only": true}`. It goes to a target
decoder whose card has `"release_only": true` in its `disagg_spec_decode` block. The pairing
does not apply to it, because a release needs no draft session. When the request has
`allowed_worker_ids`, only a decoder of that set gets the release request. Such a decoder
receives the blocks and starts no draft session for the request. When no permitted decoder
has this key, no request goes out and the blocks stay until the time limit of the prefill
worker.

The same release request goes out when the transfer is complete and the decode request of
step 5 cannot start: no permitted decoder has the pairing of the adapter at that time.

## What selection reads from a request

| Input | Source |
|---|---|
| Request id, cancellation | the `Context` around the request |
| Policy class | context metadata key `policy-class` (header `x-dynamo-meta-policy-class`) |
| Session-affinity id | the `Context`, set by the HTTP layer |
| Agent session context | `PreprocessedRequest::agent_context` |
| Tokens, multimodal block info | `PreprocessedRequest::block_mm_routing_info` |
| Pins, DP ranks, priority, LoRA, cache namespace, constraints, allowed workers | `PreprocessedRequest::routing` (`RoutingHints`), from `nvext` and `x-dynamo-*` headers |
| Scoring and accounting overrides | `PreprocessedRequest::router_config_override` |
| Aggregated prompt-logprob cache credit | `output_options.prompt_logprobs`: when present, including zero, selection conservatively counts the full prompt without cache credit |
| Excluded workers, parked classifier lifecycle, a decode stop marked for retry | `PreprocessedRequest::migration_state` |
| Staged KV that only this decode can release | `PreprocessedRequest::staged_kv_cleanup` |
| Encoder handoff / mandatory prefill | `PreprocessedRequest::encoder_result` and `requires_encoder_result` from the admitted prefill card |
| Query-only selection (KV plane) | annotation `query_instance_id` in `PreprocessedRequest::annotations` |
| Decode progress (experimental picker input) | Original streamed-output observations in this frontend's native bookings; enabled by the policy's `DECODE_PROGRESS` declaration, independent of output-block accounting. The standalone EPP has no producer and supplies none. |

The frontend's prefill operator owns the handoff bypass decision. Runtime EPP query and
reservation inputs are unchanged.

The token-only Runtime EPP selection API has no output options and retains its existing cache
behavior. Worker sampling options are unaffected by this conservative accounting rule.

## Admission modes

`SelectionCore` has four `SelectionAdmission` modes; `KvRouter` uses the first three:

- **Advisory**: no queue and no booking. Used by previews and load probes.
- **Query**: queued and admitted, but books nothing.
- **Lease**: queued, admitted, and booked; the caller owns the booking handle. Every dispatched
  KV route uses it.
- **Book**: queued, admitted, and booked as a reservation the core holds under a selection id.
  Used by `SelectionCore::select_and_reserve_with_policy_class` (the standalone selection
  service), not by this crate.

On the KV plane, a request annotated `query_instance_id` returns its selection without
dispatching or updating router state. Builtin modes have no query path: they still select a
worker and dispatch the request.

## Booking lifecycle (KV)

A booking belongs to the selection core's scheduler. A `Lease` admission returns it in a
`BookingHandle`, which still releases it if dropped. `KvRequestCleanup` commits the handle and
registers the booking with `RequestLeaseManager`; from then on this crate is responsible for
releasing it.

1. **Admit.** A `Lease` admission returns a `BookingHandle` for one scheduler attempt.
2. **Own.** `KvRequestCleanup` commits the handle and registers a local `RequestAttemptLease`
   with the `RequestLeaseManager`, plus an approximate-LRU lease when the approximate indexer is
   on. A `RoutePlan` (preview or plan path) holds this cleanup until dispatch.
3. **Track.** At dispatch, `RequestGuard` takes ownership. The first output tokens mark prefill
   complete on the booking, and output progress keeps the lease alive.
4. **Release.** Stream end, error, or drop releases the lease, which frees the scheduler
   booking on the releasing task before it returns (logging if it fails). `finish()` also
   waits for the approximate-LRU lease release when the approximate indexer is on.
5. **Expire.** The reaper scans once per active-request expiry interval with a second-chance
   clock: one scan marks an idle lease quiet and the next reclaims it. A lease is reclaimed one
   to two intervals after its last progress. With replica sync on, a second timer runs every
   half interval and re-sends the prefill-complete event for each booking this router made
   that is past prefill. Peer routers count that event as progress on their mirrored lease, so
   a long stream is not reclaimed there. A booking still in prefill gets no keepalive.

`register_detached` is the other registration: the booking is tracked by request id and
released by `KvRouter::free`, not by a handle. `KvRouter::add_request` uses it.

For a registered adapter, each accepted decode or aggregated booking owns one `LoraDemandLease`, transferred with the booking into its request-lease record. Free, cancellation, expiry, and retry cleanup release that attempt's demand even if another handle still references the record. Retry or migration re-bookings count new arrivals: these are accepted bookings, not unique client requests. Queries, rejected or abandoned selections before booking, prefill bookings, base-model requests, and runtime-v2 adapters do not contribute demand.

Booking descriptors carry the attempt id, so late cleanup from an old attempt cannot release a
newer booking that reused the same request id and worker.

## Cancellation

- By default a client disconnect cancels selection and dispatch at once.
- A decode request with `staged_kv_cleanup` set is the exception: it still reaches its worker,
  because only that decode worker's KV-transfer-complete path frees the blocks remote prefill
  staged for it. The stages it still runs share one `CleanupBudget`, which starts the first
  time a stage sees the stopped context. When the budget runs out, the stage gives up and logs
  that the staged blocks will sit until they expire.
- A request that took the conditional bypass reached decode without staged KV, so it cancels
  normally.
- Encoder handoffs retain the caller's context. For producers advertising
  `encoder_result_release`, failures or abandonment schedule bounded background release
  of the unchanged opaque result to the original producer, even after discovery removal.
  Tokens or successful completion disarm release. Cleanup retries one transient failure
  within two seconds; it does not delay errors, fallback, or migration retries.
- Producer release is idempotent and atomic against consumption: it revokes an unclaimed
  output but retains buffers used by a claimed transfer until settlement. Acknowledgement
  does not prove immediate reclamation. Failed cleanup logs the producer ID; native expiry
  or shutdown must reclaim an unused output. Producers without this contract do not
  advertise release support.

## Prefill activation

`PrefillRouter` resolves its state from one snapshot:

- **Active**: run the prefill hop.
- **Pending**: a target is set but its binding is still being built. Fail closed with a
  retryable error; a decode-only worker cannot run the request without the hop.
- **Untargeted**: no prefill target. Pass through unless an encoder handoff still
  requires the retired prefill stage; reject that request with a retryable error.

While it builds the binding, and for each prefill dispatch, the hop asks its
`PrefillEndpointProvider` (the model manager) for the endpoint's runtime-config watch, for the
selected worker's bootstrap endpoint, data-parallel size, cancellation capability and KV-transfer
constraints, and for the `KvRouter` of the prefill worker set. It holds no `ModelManager`.

`ModelManager::reconcile_discovery_topology` sets the target only when the namespace has
exactly one prefill worker set and one decode worker set. The encoder target follows the
`encoder_result_handoff` rules there. In Direct mode the prefill hop requires
`routing.prefill_worker_id`. See
[`lib/frontend/discovery/src/AGENTS.md`](../../../frontend/discovery/src/AGENTS.md) for worker-set admission
and succession.

Encoder routing policy also comes from the committed consumer card. A consumer declaring
`requires_encoder_result` cannot encode inline: media requests fail when the encoder is absent,
activating, or returns an error. The encoder worker validates its supported modalities before
allocation. Text requests bypass the encoder. Decode pipelines inherit this requirement from
committed Prefill groups even when no unique target is available. Consumers without the declaration retain
optional inline fallback, rechecking the current requirement after Encode failure. The strictest
requirement in the selected checksum cohort defines each serving generation, including member
updates and removals. A stricter member cannot remain admitted to a retained permissive pipeline;
canonical MDC checksums and metadata cache identities are unchanged.
