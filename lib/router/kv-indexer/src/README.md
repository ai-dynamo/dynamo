# ⚡ FlashIndexer — KV Router Index Data Structures

This document explains the KV cache index implementations: `RadixTree` (and its concurrent compressed variant `ConcurrentRadixTreeCompressed`) and `PositionalIndexer` (NestedMap).

The concurrent indexers achieve a combined throughput of over **10 million events + requests per second** with **p99 latency under 10 microseconds**.

## Module Map

| File | What it does |
|------|-------------|
| `mod.rs` | Module declarations and re-exports |
| `traits.rs` | `KvIndexerInterface` (async trait) and `SyncIndexer` (sync trait for thread-pool backends) |
| `types.rs` | `KvRouterError`, `MatchRequest`, `WorkerTask`, channel message types |
| `metrics.rs` | `KvIndexerMetrics` — Prometheus counters and histograms |
| `kv_indexer.rs` | `KvIndexer` — single-threaded async wrapper around `RadixTree` with tokio mpsc channels |
| `compressed_radix.rs` | Shared immutable compressed-edge and worker-coverage state |
| `radix_tree.rs` | `RadixTree` — single-threaded compressed tree with `Rc<RefCell<RadixBlock>>` nodes |
| `concurrent_radix_tree_compressed/` | `ConcurrentRadixTreeCompressed` — thread-safe compressed trie; see its `README.md` |
| `positional.rs` | `PositionalIndexer` — flat `DashMap<(pos, hash), SeqEntry>` with jump optimization |
| `thread_pool.rs` | `ThreadPoolIndexer<T: SyncIndexer>` — N OS threads for sticky-routed writes, inline reads; wraps `ConcurrentRadixTreeCompressed` or `PositionalIndexer` |
| `local.rs` | `LocalKvIndexer` — thin wrapper around `KvIndexer` with a circular event buffer for worker-side decentralized routing, and the worker's table of session-affinity bindings stamped on its requests, for router recovery |
| `pruning.rs` | `PruneManager` — TTL-based approximate expiration via 100ms buckets and per-worker pruning queues |
| `kv_cache_groups.rs` | `KvCacheGroupResidency` — which worker holds which recurrent-state checkpoint, per storage tier; see [Hybrid workers](#hybrid-workers-recurrent-checkpoints) |
| `match_observer.rs` | `MatchObserver` — query-local callbacks a tree runs during a match walk |
| `forward_prefix.rs`, `hybrid_prefix.rs` | The two evaluators that cut a hybrid worker's match at a checkpoint |
| `naive.rs` | Brute-force baseline indexers (bench-only, behind `bench` feature flag) |
| `tests.rs` | Integration tests for all indexer variants |

## Motivation: The Four Block Identifiers

Every cached KV block in a distributed LLM system needs four pieces of information:

### 1. Local Block Hash (`LocalBlockHash`, u64)

**What**: Hash of the tokens *within* a single block (e.g., 64 tokens), optionally including LoRA adapter name and multimodal metadata.

**Why**: Identifies the content of this specific block, independent of context. Two blocks with the same tokens (and same LoRA adapter) have the same local hash. When a LoRA adapter name is provided, it is length-prefixed and appended to the byte buffer before hashing, ensuring that blocks under different adapters (or the base model) always produce distinct hashes.

```text
Block at position 5: tokens [101, 102, 103, ...]
LocalBlockHash = hash(tokens)                          = 0xABCD1234  (base model)
LocalBlockHash = hash(tokens || len("my-lora") || "my-lora") = 0xDEAD5678  (LoRA adapter)
```

### 2. External Sequence Block Hash (`ExternalSequenceBlockHash`, u64)

**What**: Cumulative hash of the entire sequence up to and including this block.

**Why**: Uniquely identifies a block's position in a *specific* sequence history. Two blocks with the same local content but different prefixes have different sequence hashes.

```
Sequence A: [block0, block1, block2]
Sequence B: [block0', block1', block2]  // block2 has same content but different prefix

block2 in A: seq_hash = hash(hash(hash(block0) || block1) || block2) = 0x1111
block2 in B: seq_hash = hash(hash(hash(block0') || block1') || block2) = 0x2222
```

**Computation**: `seq_hash[i] = hash(seq_hash[i-1] || local_hash[i])` where `seq_hash[0] = local_hash[0]`

> **Important: Engine-Provided Hashes**
>
> In practice, the `ExternalSequenceBlockHash` may come directly from the inference engine (e.g., TensorRT-LLM, vLLM) using a rolling hash algorithm that we don't know or control. The engine computes these hashes internally and reports them via KV cache events.
>
> **LoRA identity**: The engine is responsible for incorporating the LoRA adapter identity into the `ExternalSequenceBlockHash` before emitting KV events. Dynamo does not add LoRA information at the router layer. For example, vLLM does this via `_gen_lora_extra_hash_keys`, which appends the LoRA ID as extra keys when calling `hash_block_tokens(..., extra_keys)`. Any engine integrating with the KV router must follow the same convention to ensure correct cache isolation between LoRA adapters.
>
> **Implications for index implementations:**
>
> - **RadixTree**: Can handle engine-provided hashes because it traverses the tree structure using `LocalBlockHash` for navigation and only uses `ExternalSequenceBlockHash` as an opaque identifier for lookups. It doesn't need to recompute hashes.
>
> - **NestedMap**: Requires the ability to compute `ExternalSequenceBlockHash` incrementally for its lazy hash optimization in `find_matches`. To use NestedMap, one of the following is required:
>   1. **Force a known hasher**: Configure the engine to use a specific hashing algorithm that the router can replicate, OR
>   2. **Recompute on the relay**: Have the publisher/relay layer recompute the rolling hash using a known algorithm before forwarding events to the router.
>
> Without this, NestedMap's `find_matches` will fail when encountering `SeqEntry::Multi` cases (multiple seq_hashes at the same position+local_hash) because it cannot disambiguate which entry to use.

### 3. Worker ID (`WorkerWithDpRank`)

**What**: Identifies which worker (inference server) has this block cached.

**Why**: The router needs to know which workers can serve a request based on their cached blocks.

### 4. Position (`usize`)

**What**: The block's index in the sequence (0, 1, 2, ...).

**Why**: Enables efficient prefix matching. Position 0 is the first block, position N-1 is the last.

---

## The Core Operations

Both data structures support three operations:

| Operation | Description |
|-----------|-------------|
| `store_blocks` | Add blocks for a worker (background) |
| `remove_blocks` | Remove blocks for a worker (background) |
| `find_matches` | Find workers with matching prefix (per-request) |

**Read vs write cost and frequency**: When the radix tree has little or no shared prefix for a request, `find_matches` can exit after a single root-level lookup (first block miss)—reads then do less work than writes (which traverse and update multiple nodes). Vice versa, with large prefix overlap, reads traverse deeper and can be invoked more often than writes. We consider both extremes; the proposed data structures are designed to handle them.

---

## RadixTree: Tree-Based Index

### Structure

```
RadixTree
├── root: SharedRadixBlock (Rc<RefCell<RadixBlock>>)
└── lookup: HashMap<Worker, HashMap<SeqHash, SharedRadixBlock>>

RadixBlock
├── state.edge: Vec<(LocalBlockHash, SeqHash)>
├── state.edge_index: EdgeIndex (u32 positions; edges of 16 blocks or fewer are scanned)
├── state.worker_cutoffs: HashMap<Worker, Position>
├── state.full_edge_workers: HashSet<Worker>
├── children: HashMap<LocalBlockHash, SharedRadixBlock>
├── parent: Weak<RefCell<RadixBlock>>
└── internal: bool
```

Children and worker lookups hold strong references; parent links are weak to avoid
reference cycles. A child is keyed by its first local block hash. Splits preserve
that key for the prefix and update the parent links of children moved to the suffix.
A split moves only the worker lookup entries that still name the split node: a
detached node can keep stale coverage for a worker whose lookup has since moved to
a live node or been cleared.
Cleanup detaches an unowned node only if the parent's slot still points to it, so
an old detached node cannot remove a replacement.

This single-threaded tree cleans up eagerly during mutations. The shared helper in
[`cleanup.rs`](../cleanup.rs) uses `Arc<RwLock<_>>` and periodic concurrent sweeps;
it does not support this tree's `Rc<RefCell<_>>` handles.

The existing mid-chain removal gap can leave descendant lookup entries alive; see
the `TODO(CORRECTNESS)` in `apply_removed`. Such detached nodes can also retain weak
parent links. A weak link retains the parent's allocation after its value is
dropped. Complete descendant and back-link cleanup remains separate follow-up work.

### Visual Representation

```
                    [root]
                   /      \
            local=0xA    local=0xB
               ↓            ↓
           [block0]     [block0']
           workers:     workers:
           {W0,W1}      {W2}
              |
         local=0xC
              ↓
          [block1]
          workers:
          {W0,W1}
              |
         local=0xD
              ↓
          [block2]
          workers:
          {W0}         ← W1 diverged here
```

### How Operations Work

**store_blocks(worker, parent_hash, blocks)**:
1. Find parent via `lookup[worker][parent_hash]`
2. For each block, traverse/create child nodes using `local_hash`
3. Add worker to each node's `workers` set
4. Update `lookup[worker][seq_hash] = node`

**remove_blocks(worker, block_hashes)**:
1. For each hash, find node via `lookup[worker][hash]`
2. Truncate the worker's coverage at the removed block
3. Clear child edges if no worker covers the full node; detach the node if it has no owners
4. Remove newly uncovered hashes from `lookup[worker]`

**find_matches(local_hashes, early_exit)**:
1. Start at root with all workers as candidates
2. For each position, traverse to child matching `local_hash`
3. Intersect candidates with node's `workers`
4. Track depth where each worker drops out
5. Return `{worker -> depth}` scores

### Complexity

| Operation | Time | Space |
|-----------|------|-------|
| store_blocks (N blocks) | O(N) | O(N) nodes |
| remove_blocks (N blocks) | O(N) | - |
| find_matches (depth D) | O(D × W) | O(W) |

Where W = number of workers.

---

## ConcurrentRadixTreeCompressed: Thread-Safe Variant

`ConcurrentRadixTreeCompressed` is the concurrent tree used on the router side. Each non-root node is a shared `Arc` node whose compressed edge holds a run of `(LocalBlockHash, ExternalSequenceBlockHash)` pairs, and `find_matches` reads the tree concurrently with writes. Its locking, versioning, split, and lookup-repair rules are documented in [`concurrent_radix_tree_compressed/README.md`](concurrent_radix_tree_compressed/README.md).

To avoid write–write contention, `ConcurrentRadixTreeCompressed` is designed to be wrapped in a `ThreadPoolIndexer`, which uses per-worker sticky routing: each `WorkerId` is assigned to a dedicated OS thread via a `DashMap<WorkerId, usize>` mapping, and events are dispatched through per-thread `flume` channels. Since KV events for a given worker always land on the same thread, writes to that worker's coverage are serialized without cross-thread coordination.

```
                   ┌──────────────────────────────────┐
find_matches() ──→ │ Arc<ConcurrentRadixTreeCompressed> │ ← reads go inline
                   │                                  │
 KV events ──→ flume[0] ──→ thread 0 (W0, W3) ──→     │
           ──→ flume[1] ──→ thread 1 (W1, W4) ──→     │ ← writes via sticky
           ──→ flume[2] ──→ thread 2 (W2, W5) ──→     │   worker assignment
                   └──────────────────────────────────┘
```

This same pattern — inline reads on the caller thread, sticky-routed writes through a thread pool — is shared with `PositionalIndexer` (see below). Both implement the `SyncIndexer` trait and are wrapped in `ThreadPoolIndexer`.

All indexers keep `find_matches` read-only. The legacy `OverlapScores.frequencies`
wire field remains present for compatibility and is returned empty.

---

## PositionalIndexer (NestedMap): Position-First HashMap Index

### Structure

```
PositionalIndexer
├── index: DashMap<(Position, LocalHash), SeqEntry>
├── worker_blocks: DashMap<Worker, RwLock<HashMap<SeqHash, (Position, LocalHash)>>>
└── jump_size: usize

SeqEntry (enum for memory optimization)
├── Single(SeqHash, HashSet<Worker>)  // Common case: one seq_hash
└── Multi(HashMap<SeqHash, HashSet<Worker>>)  // Rare: multiple prefixes
```

`PositionalIndexer` implements `SyncIndexer` and is thread-safe via `DashMap` (sharded
concurrent map) and `RwLock`. It is designed to be wrapped in a `ThreadPoolIndexer` which
routes write events to dedicated OS threads and executes reads inline.

The `index` uses a flat compound key `(position, local_hash)` in a `DashMap`, which
distributes lock contention across shards while enabling O(1) random-position access for
the jump optimization. The `worker_blocks` reverse lookup uses `DashMap` for the outer
per-worker map and `RwLock<HashMap>` for each worker's block set, since writes to a
given worker are serialized by sticky routing in `ThreadPoolIndexer`.

### Visual Representation

```
index (DashMap with compound keys):
┌──────────────────────┬──────────────────────────────────────┐
│ (pos=0, local=0xA)   │ Single(seq=0x1111, {W0,W1})          │
│ (pos=0, local=0xB)   │ Single(seq=0x2222, {W2})             │
│ (pos=1, local=0xC)   │ Single(seq=0x3333, {W0,W1})          │
│ (pos=2, local=0xD)   │ Multi{                               │
│                      │    seq=0x4444 → {W0},                │
│                      │    seq=0x5555 → {W1}   ← diverged    │
│                      │  }                                   │
└──────────────────────┴──────────────────────────────────────┘

worker_blocks (DashMap<Worker, RwLock<HashMap>>):
┌─────────┬─────────────────────────────────────────────────┐
│ W0      │ seq=0x1111 → (pos=0, local=0xA)                 │
│         │ seq=0x3333 → (pos=1, local=0xC)                 │
│         │ seq=0x4444 → (pos=2, local=0xD)                 │
├─────────┼─────────────────────────────────────────────────┤
│ W1      │ seq=0x1111 → (pos=0, local=0xA)                 │
│         │ seq=0x3333 → (pos=1, local=0xC)                 │
│         │ seq=0x5555 → (pos=2, local=0xD)                 │
└─────────┴─────────────────────────────────────────────────┘
```

### How Operations Work

**store_blocks(worker, parent_hash, blocks)**:
1. Find starting position:
   - `start_position` if the batch provides one
   - otherwise `worker_blocks[worker][parent_hash].position + 1`
   - otherwise `0`
2. For each block at position `i`:
   - Insert into `index[(pos+i, local_hash)]` → add worker to SeqEntry
   - Insert into `worker_blocks[worker][seq_hash] = (pos+i, local_hash)`

**remove_blocks(worker, block_hashes)**:
1. For each hash, lookup `(pos, local_hash) = worker_blocks[worker][hash]`
2. Remove worker from `index[(pos, local_hash)]`
3. Remove from `worker_blocks[worker]`
4. Cleanup empty SeqEntry entries from the DashMap

**find_matches(local_hashes, early_exit)** with Jump Optimization:
1. Start at position 0, initialize candidates from first block
2. **Jump**: Skip ahead by `jump_size` positions (e.g., 32)
3. At each jump point, check if candidates still match (count-only, no clone)
4. If workers dropped, **scan back** to find exact drain points
5. Continue until sequence exhausted or one worker remains

```
Query: [b0, b1, b2, ..., b63, b64, ..., b127, ...]
        ↑                   ↑                  ↑
       pos=0              pos=64             pos=128
        │                   │                  │
        └── jump ──────────→└── jump ─────────→│
                           all match?         some dropped?
                              ↓                   ↓
                           continue          scan [64,128]
```

**Lazy Hash Optimization**:
- Most (position, local_hash) pairs have only ONE seq_hash (SeqEntry::Single)
- Skip seq_hash computation entirely in this case
- Only compute when disambiguation needed (SeqEntry::Multi)

**dump_events()**:
1. Iterate `worker_blocks`, collecting all blocks per worker
2. Sort each worker's blocks by position
3. Emit one single-block `RouterEvent::Stored` per block with
   `start_position = Some(position)` and `parent_hash = None`
4. Events can be replayed into a fresh `PositionalIndexer` to reconstruct
   the same index state

### Complexity

| Operation | Time | Space |
|-----------|------|-------|
| store_blocks (N blocks) | O(N) | O(N) entries |
| remove_blocks (N blocks) | O(N) | - |
| find_matches (depth D) | O(D/J) | O(W) |

Where J = jump_size, W = number of workers. The jump optimization reduces D sequential lookups to D/J jumps, with occasional linear scans over skipped positions when workers drop out at a jump point.

---

## Comparison

| Aspect | RadixTree | PositionalIndexer |
|--------|-----------|-------------------|
| **Structure** | Tree with Rc<RefCell<>> nodes | DashMap with compound keys |
| **Concurrent variant** | ConcurrentRadixTreeCompressed (shared compressed-edge nodes) | Thread-safe by default (DashMap + RwLock) |
| **find_matches** | O(D×W) tree traversal | O(D/J) with jump optimization |
| **store_blocks** | O(N) node creation | O(N) DashMap inserts |
| **remove_blocks** | O(N) with cascading cleanup | O(N) with entry cleanup |
| **dump_events** | BFS traversal of tree | Sort by position per worker |
| **Memory** | Higher (Rc/Arc overhead per node) | Lower (flat entries) |
| **Cache locality** | Poor (pointer chasing) | Better (position-first) |

---

## Why Position Matters for PositionalIndexer

The compound key `(position, local_hash)` in the DashMap enables the jump optimization:

```rust
// Without position-first: must traverse entire tree
for pos in 0..depth {
    node = node.children[local_hashes[pos]];  // O(depth) traversals
}

// With position-first: can jump directly to any position
let workers_at_64 = index.get(&(64, local_hashes[64]));  // O(1) lookup
let workers_at_128 = index.get(&(128, local_hashes[128]));  // O(1) lookup
// Skip positions 1-63, 65-127 entirely!
```

---

## Indexer Selection Guide

There are three main production indexer shapes. This section maps deployment scenarios to the right choice. CRTC abbreviates `ConcurrentRadixTreeCompressed`.

### Variant Summary

| Variant | Struct | Concurrency | Routing | When to use |
|---------|--------|-------------|---------|-------------|
| `RadixTree` | `RadixTree` | Single-threaded | N/A (local) | Worker-side `LocalKvIndexer`, unit tests |
| `ThreadPoolIndexer<CRTC>` | `ThreadPoolIndexer<ConcurrentRadixTreeCompressed>` | N write threads + inline reads | Full-mesh, all workers | Default for most deployments |
| `BranchShardedIndexer<CRTC>` (BSI) | `BranchShardedIndexer<ThreadPoolIndexer<CRTC>>` | Sharded write pools | Prefix TRIE + anchors | High worker counts, correctness-first sharding |

### When to use each

**`RadixTree` (non-concurrent)**
- Never use on the router/scheduler side.
- Correct choice inside `LocalKvIndexer` — worker-side, single-tokio-task access, no lock needed.
- Also useful in unit tests where you want a simple, deterministic index.

**`ThreadPoolIndexer<ConcurrentRadixTreeCompressed>`**
- The default. Start here.
- One global index, all workers. Read path (`find_matches`) is always O(depth × workers).
- Works well up to ~1 000 workers. Above that, `find_matches` p99 climbs because every query scans all workers.
- Does not shard; a single hot branch can become a write bottleneck at extreme scale.

**`BranchShardedIndexer<CRTC>` (BSI)**
- Uses a bounded routing TRIE. Router-owned nodes track live workers for shallow reads, and deeper suffixes are dispatched to one shard through explicit backend anchors.
- Before dispatching a continuation across the routing-depth boundary, BSI pre-installs the parent anchor on the target shard so the CRTC already has the parent chain at lookup time.
- This prevents the stale shallow-prefix failure mode where a continuation is written to one shard while lookups for the finalized prefix route to another.
- Trade-off: BSI does **not** support approximate pruning. Router anchors and shard state must stay consistent, so a shard cannot independently prune its anchored subtree without coordinating with the routing TRIE.
- Known issue: static divergent-child assignment can still collapse a dominant hot branch onto one shard. Adaptive hot-branch splitting/rebalancing is future work.
- Use when: worker count is high enough that one global CRTC scan is too expensive, and routing correctness is more important than approximate pruning.

### Quick decision tree

```text
Start
  │
  ├─ Single worker or worker-side local index?
  │      └─ RadixTree
  │
  ├─ < ~1 000 workers, no sharding needed?
  │      └─ ThreadPoolIndexer<ConcurrentRadixTreeCompressed>
  │
  └─ ≥ ~1 000 workers or need one-shard lookups?
         │
         ├─ Need approximate pruning?
         │      └─ ThreadPoolIndexer<CRTC> or a future coordinated-pruning design
         │
         └─ Need routing-correct sharding without approximate pruning?
                └─ BranchShardedIndexer<CRTC>
```

## Hybrid Workers: Recurrent Checkpoints

A hybrid model (attention plus recurrent state) can resume a prefix only where
the worker still holds a recurrent-state checkpoint. An attention match that
ends between two checkpoints is worth only the blocks up to the earlier one.

**Checkpoint table.** A hybrid worker publishes one tagged event per complete
checkpoint: a store when its state arrives in a storage tier, a removal when it
leaves. `KvCacheGroupResidency` keeps one record per checkpoint hash: the
workers that hold it on Device, and, only while there are any, the owners that
hold it on each lower tier. Tagged events never enter the attention indexes. A
worker is hybrid from its first tagged event or from the layout its runtime
configuration declares, and stays hybrid when it holds no checkpoint.

**Device filter.** A table of 16-byte slots in front of the records tells a
lookup, from one slot, whether any worker it still has to settle can hold a
checkpoint at a hash; only a "maybe" reads the record. The table is allocated
at the first Device checkpoint with 2^18 slots (4 MiB). When more than an
eighth of its slots hold two or more checkpoints, it is rebuilt at twice the
live Device checkpoints: at least double, at most 2^26 slots (1 GiB). The
rebuild walks every record on a thread named `kv-ckpt-filter`. Lookups keep
reading the old table meanwhile. A worker's Device checkpoint events keep
updating it, and update the new table too once that table counts the
checkpoint they change. Such an event waits for the rebuild while it hands its
table to the events, while it swaps the tables, and while it reads the
directory shard the event writes. A cache owner's event and a worker's
lower-tier event wait only for that shard read. Until the
swap, the rebuild keeps the hashes its table counts, about sixteen bytes a
Device checkpoint. If checkpoints that arrived during the walk crowd the new
table, the rebuild runs again.

**Evaluators.** A lookup first walks the attention tree as for a dense worker,
then cuts each hybrid worker's match at its deepest checkpoint on the matched
path. Dense workers keep their attention match.

| Evaluator | Used when | How it reads checkpoints |
|-----------|-----------|--------------------------|
| `ForwardDeviceEvaluator` | Device-only lookup on the concurrent tree: no lower-tier content and no predict-on-route overlay | Notes the matched blocks during the walk. Afterwards reads the Device records from each worker's deepest matched block downward and stops at the first that holds the worker. |
| `HybridPrefixEvaluator` | Every other lookup: lower tiers, the overlay, or the single-thread tree | Settles Device the same way, then cuts lower-tier hits, predicted credit and transfer hints at a checkpoint of the tier that restores them. |

**Callbacks under the node read guard.** The concurrent tree calls
`MatchObserver::observe_edge` once per matched edge, with the edge's coverage
and its matched blocks, while it holds the read guard of that node. A callback
may only touch state that belongs to the query: no indexer call, no lock that
an event thread takes. Only the concurrent tree calls `observe_edge` and
`emit_match_details`; the single-thread `RadixTree` and the lower-tier walks
use the per-worker and per-block callbacks, and that tree emits the credit
itself.

**Limit.** An engine's prefix lookup excludes the final prompt token, so a
caller that knows the prompt length passes `max_reusable_blocks` through the
`_with_limit` lookups, and no hybrid worker is credited past it. A dense
worker keeps its attention match.

**Predicted checkpoints.** With a predict-on-route side indexer, a routing
decision predicts that the chosen hybrid worker keeps a checkpoint at the last
full block of the routed prompt. The prediction lives as long as the side
indexer keeps the decision, and a worker holds at most 64 of them. A
continuation of that prompt is credited up to the predicted block. So is a
repeat of it, unless the prompt ends exactly at a block boundary: the limit
above then stops the repeat one block short of the prediction. A request that
shares only a shorter prefix is not credited.
