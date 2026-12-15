# DRAM Guard router PoC: what is missing

Proof of concept. It wires the router to a GPU-less KVCR Guard with the least code. These
pieces are known to be missing or crude.

## What the PoC does

- The `dram_guard` hint policy (`lib/router/kv-router/src/plugins/hint_policy/dram_guard.rs`)
  replaces `kv_fetch` in a role's `hints`. On each booking on a `router_hint` worker it:
  - sends `kv_fetch`'s fetch, or a `kv.fetch` from the Guard when the Guard's run past the
    booked worker's prefix is longer than any worker source's;
  - adds a `kv.prefetch` (copy) to the Guard for up to `max_blocks` of the booked worker's
    blocks that the Guard is not known to hold.
- `HintContext::request_chain()` (scheduler) shows two chains. The first is the router's
  sequence hashes for the whole prompt. The second is the engine hashes of the retained
  prefix, with the booked worker's prefix.
- The registrar (`components/src/dynamo/dram_guard/registrar.py`) tails the Guard's
  inventory JSONL. It publishes hash deltas and the Guard's endpoint.
- `dynamo-router-host` subscribes when a role lists `dram_guard` and feeds the `GuardInventory`
  of the router's routing partition (model name + routing group).

Config:

```yaml
worker_selection:
  aggregated:
    type: kvcr            # or any policy
    hints:
      - type: dram_guard
        parameters:
          guard_endpoint: tcp://<guard>:<port>   # fallback until the registrar announces
          max_blocks: 64                         # per-booking kv.prefetch cap
          min_additional_blocks: 1               # as kv_fetch
          max_tracked_blocks: 1048576            # learned hash map bound (cleared when full)
          prefetch: true                         # this role's booked workers copy to the Guard
          fetch: true                            # best-effort kv.fetch (Guard or worker); alias guard_fetch
          prefetch_only: false                   # only kv.prefetch, no committed copies (P/D decode)
```

The policy is role-agnostic: it acts on the booked worker of whichever role lists it. In a
P/D graph, list it on `prefill` (copy and fetch) and on `decode` with `prefetch_only: true`
(copy only; see Missing, P/D).

Registrar: `python -m dynamo.dram_guard --guard-endpoint tcp://<guard>:<port>
--inventory-jsonl <path> [--namespace <ns>] [--announce-seconds 10]`.

## Missing

- **P/D**: list `dram_guard` on `worker_selection.prefill.hints`, and on
  `worker_selection.decode.hints` with `prefetch_only: true`. A decode booking then copies the
  blocks its worker holds, earlier turns' generated blocks among them, to the Guard. The vLLM
  decode leg (`_generate_token_mode`, `kv_params` set) applies only `kv.prefetch` actions and
  drops any `kv.fetch` (from `dram_guard` or the default `kv_fetch`), so it never competes with
  the NIXL load from prefill. A copy-committing decode selection is rejected at config
  resolution only when `dram_guard` is the sole consumer.
  **Open defect:** with `[kv_fetch, dram_guard{prefetch_only}]`, `kv_fetch` consumes the
  commitment (`resolve_role`) and the decode leg drops the committed fetch, with one warning in
  the worker log. A vLLM P/D decode role must not use a copy-committing selection with
  `kv_fetch`. The smallest real fix, for a follow-up change, is for `resolve_role`
  (`lib/router/scheduler/src/resolve.rs`) to reject `commit_kv_copy` for the decode role
  whatever the consumer. Preconditions: prefill on the KV
  plane, the prefill and decode indexes retain chains (`resolve_role`), prefill and decode workers on
  `MultiConnector[Nixl, Offloading(kvcr)]` with a `router_hint` tier (`control_ports`), and
  decode workers publishing KV events. Unverified until an end-to-end run: that KVCR applies a
  `kv.prefetch` on a request that also loads its KV over NIXL, and that a decode booking's
  chain is non-empty (read from code only).
- **Hybrid models**: the Guard run is not capped at a worker's recurrent-state checkpoint
  (`hybrid_prefix.rs`, `trim_candidates`). For a hybrid worker with no checkpoint on the prefix
  the candidates are dropped, nothing is prefetched or learned, and the only signal is
  `kv_blocks=0` in the `dram_guard booking` log (the policy logs a rate-limited info line). Where a checkpoint does
  exist, the Guard run is uncapped and tilts the fetch choice toward the Guard. Whether a hybrid
  vLLM can resume from Guard attention blocks without recurrent state is unverified. Test on a
  dense model, or check `kv_blocks>0` on its bookings first.
- **Routing IDs**: with multimodal request-cache scope or native-ID translation
  (`uses_routing_block_ids`), `kv_fetch` sends native IDs but the Guard's prefetch and fetch
  send the router's chain hashes, which KVCR does not find. Text-only vLLM is unaffected.
- **No eviction policy on the Guard**: the router never asks the Guard to drop anything.
  The Guard's own eviction shows up only as `removed` lines. A `removed` line without
  `block_hashes` (a capacity-only Guard) is resolved through the line's `keys`, which the
  registrar remembers from stored lines (bounded, per registrar process). A removal whose keys
  were not seen (an inventory the registrar did not read from the start) cannot be resolved; the
  router then keeps holding the block until the Guard instance changes.
- **Guard restart**: the registrar announces an `instance=<id>` key beside the endpoint. A new
  id (registrar restart, or the inventory file replaced or truncated) makes routers drop the
  Guard's holdings, also when the replacement keeps the same address. This needs the inventory
  file to be fresh for each Guard lifetime (a per-pod emptyDir, with the Guard and registrar
  restarting together); a Guard-only restart that appends to the same file is not detected.
  A truncate followed by a regrow past the last read offset within one poll interval is not
  detected either, which is one more reason the file must be fresh for each Guard lifetime.
  A subscriber that connects late can also restore an old Guard's holdings after a restart
  (router host subscriber, `lib/router/host/src/lib.rs`). Once the registrar's key-to-hash map
  reaches its cap (2^20), a hashless removal of an evicted mapping is lost and leaves a stale
  holding.
- **No snapshot**: a router that subscribes late misses earlier stored hashes. Events lost
  while it reconnects are also lost. The endpoint is re-announced, the hashes are not.
- **Transport reuse**: the registrar reuses the multimodal embedding cache delta event
  (`MULTIMODAL_EMBEDDING_CACHE_SUBJECT`) with string keys. A dedicated event type and pyclass
  would be cleaner.
- **No discovery registration**: the Guard is not a cache owner (no R2). The indexer and
  selection give no credit for Guard-held blocks, so worker choice ignores the Guard.
- **Namespace scoping**: the inventory (endpoint, holdings, learned hashes) is keyed by
  routing partition (model name + routing group), not namespace; a hint-policy constructor
  receives no namespace. A frontend that routes one model name in two Dynamo namespaces (a
  worker rollout, or a global or prefix frontend) feeds both registrars into one inventory, so
  one namespace's workers can be told to copy to or fetch from the other's Guard. The router
  host logs one error. Supported: one worker generation per model per frontend; do not roll
  workers while it runs.
- **Registrar namespace**: the router host subscribes in the workers' namespace, which carries
  `DYN_NAMESPACE_WORKER_SUFFIX` on an operator DGD. The registrar applies the same suffix
  (`get_worker_namespace`); the Guard component must run with the same suffix (as a worker
  component type) and this is unverified until the server dry run.
- **Chain-only policies**: a role gets the request chain only when it also retains KV transfer
  chains: one of its policies reads `WorkerInputs::KV_COPY` or the role commits copies, a
  worker advertises `router_hint`, and the index retains chains. A chain-only policy gets an
  empty chain.
- **Guard identity**: the policy assumes one Guard per namespace. Its endpoint is static
  config, or the registrar's last announcement.
- **Hash mapping**: the router can name a Guard block that no worker still holds only through
  a router-hash to engine-hash map. That map is learned from earlier bookings' retained
  chains. It is cleared, not LRU-evicted, at `max_tracked_blocks`. It is per routing partition,
  under one `RwLock` that is written on every booking.
- **Replayed reservations** (`reservations.rs`) carry no sequence hashes. Their chain is the
  committed copy's only.
- **Late prefetch**: blocks reach the Guard only after a later booking on the worker that
  holds them. A turn's generated blocks are copied at that decode worker's next booking of the
  session; with more than one decode worker, rebooking on the same worker is chance, not
  certain. A session's last turn is copied on its next visit or never. The worker's KVCR
  copies only what is in its DRAM when the hint arrives and fails the rest.
- **Cap spent root-first**: the `max_blocks` cap (64) is spent root-first (`plan` in `dram_guard.rs`), so a decode booking spends it on prompt blocks before the generated tail.
- **Repeated prefetch**: there is no "sent" set. Until the Guard reports a block, every
  booking re-sends it, up to the cap.
- **Two fetch sources**: never sent. The Guard wins only when it alone extends past every
  worker source, so blocks a worker holds and the Guard lacks are not fetched in that request.
- **Policy name**: the router host starts the subscriber only when the hint entry is named
  `dram_guard` (the default name).
- **Multiple routers**: each `KvRouter` with the policy starts its own subscriber into its
  partition's inventory. Within one namespace the updates are idempotent, so that is redundant. Subscribers in
  different namespaces can announce different Guard endpoints into one partition (the
  accepted PoC limit; see Namespace scoping).
- **No metrics**, and no end-to-end test. Unit tests cover the plan, the wire shape and the
  registrar parsing only.

## Preconditions (P/D)

- **Identical layout and hash settings**: prefill and decode routers share one `GuardInventory`
  (the policy ignores the role). Prefill and decode workers
  must have an identical KV layout (TP, block size, dtype) and identical vLLM block-hash
  settings (algorithm, seed). Otherwise KVCR's Guard takes its layout from the first writer
  and refuses the mismatched peer, so nothing reaches the Guard.
- **Verbatim re-tokenization**: the decode copy of generated blocks helps only if the next
  prompt re-tokenizes them verbatim. A chat template that strips reasoning from earlier turns
  breaks the prefix; check this for the model in use.

## Unverified and known gaps

- **Duplicate prefetch across roles**: each turn N+1, the prefill and decode bookings may both
  `kv.prefetch` the same unheld turn-N blocks (no "sent" set; `held` is shared). How the
  Guard handles one hash arriving from two sources at once is unverified. A test should
  check that the Guard inventory has no duplicate or failed keys.
- **Hint-chain test gap**: the selection-core tests pin only the sequence half of the hint chain. No
  test drives `dram_guard` `learn()` through `SelectionCore` with tracking off and asserts
  that both `chain.sequence_hashes()` and `chain.kv_block_hashes()` are non-empty on a
  prefill booking. An end-to-end test should log or assert this.
