# ZMQ KV Event Wire Parsing

This module decodes msgpack KV events emitted by engine-side ZMQ publishers.
It supports both tagged map/object events and Python `msgspec` tagged
`array_like=True` events.

## Map Events

Map/object events are parsed by field name. Field order does not matter, and
optional fields may be omitted independently.

Rust test fixtures must use `rmp_serde::to_vec_named` or
`Serializer::with_struct_map()` to produce this shape. Plain
`rmp_serde::to_vec` encodes structs positionally.

## Positional Events

Array-like events are positional tuples. The parser treats each event as a
fixed positional prefix followed by an optional metadata tail.

`BlockStored` fixed prefix:

```text
0 tag
1 block_hashes
2 parent_block_hash
3 token_ids
4 block_size
5 old lora_id slot
6 medium
7 lora_name
8 extra_keys
```

`BlockStored` optional tail:

```text
group_idx                     u32
kv_cache_spec_kind            string
kv_cache_spec_sliding_window  u32
locality                      string
ownership                     string
```

`BlockRemoved` fixed prefix:

```text
0 tag
1 block_hashes
2 medium
```

`BlockRemoved` optional tail:

```text
group_idx                     u32
kv_cache_spec_kind            string
kv_cache_spec_sliding_window  u32
locality                      string
ownership                     string
```

For positional events, later fields require placeholders for all earlier
positional slots. For example, a `BlockStored` event that wants to carry
`group_idx` must also include positions 5 through 8, even if they are `None`.
The event may terminate early only when no later fields are present.

Both event types use the same five tail slots, in this order. Each slot is
`None` or the type listed. A tail may stop after any slot, and elements after
the fifth slot are ignored. A tail that does not match this layout fails to
decode, and so does the batch that carries it. That includes `block_mm_infos`
sent as a tail slot and the v1.2 forms that omitted unused slots; send
`block_mm_infos` as a named map key, or as multimodal hashes in `extra_keys`.

## Extra Keys

vLLM's `extra_keys` lists, per block, what it hashed into the block besides
the tokens. The router maps what a request can reproduce: the event's LoRA name,
the cache namespace as a `dynamo-cache-salt:` tag in the first block, and marked
multimodal hashes. Multimodal `(identifier, offset)` pairs and raw `bin` keys
keep their own handling: native identifiers hash as their placeholder tokens,
and a raw key excludes its block and the blocks after it. A list of integers
from 0 to 255, or an empty list, decodes as a raw key.

Any other key folds its block: the block's local hash is mixed with its engine
hash, so no request reaches it or the blocks after it, and blocks that differ
only in such a key stay apart in the index. That covers an untagged salt, an
unmatched string such as a bare multimodal identifier without Dynamo's marker, a
number or boolean, and a key of any other shape, which decodes instead of
failing the batch. A list whose length differs from the block count folds every
block.

The fold sees only an event's own `extra_keys`: vLLM's OffloadingConnector
republishes CPU copies of device blocks without them, so those copies keep plain
hashes.

Folded hashes exist only on the event side and are not part of the request
hashing contract.

## Producer Notes

vLLM's `BlockStored` tuple includes the vLLM-compatible fixed prefix before
the metadata tail, so `group_idx` and cache metadata are parsed from tail
positions.

With EAGLE or MTP, vLLM's `BlockStored` map carries `lookahead_token_ids`. For
each block, it lists the tokens after the block that the block's hash also
covers. The parser appends the last block's list to `token_ids` and hashes
windows of `block_size` plus that width. If the lists differ in width, or do
not match the tokens that follow each block, the parser hashes the blocks
without lookahead. The parser reads this field only from map events.

SGLang workers should always publish with `"format": "dynamo"` in
`--kv-events-config`, with or without LoRA. `dynamo.sglang` adds it when no
format is set and the installed SGLang supports it; an SGLang server started
another way must set it. That format follows this wire format: map events
parsed by name, with `lora_name` on `BlockStored`. Other SGLang shapes are
legacy and parsed only for compatibility: the default format, and the
positional `BlockStored` of releases before 0.5.20, which ends at `lora_id` and
parses because the tuple terminates early.

SGLang builds with routing-label support add the optional named field
`mm_routing_spans` to `BlockStored` in the `dynamo` format. It is a list aligned
with `block_hashes`; each block contains `[start, length, label]` spans with
block-relative token offsets and lengths. The label echoes Dynamo's hexadecimal
`u64` media hash. For example, `[[], [[0, 4, "0123456789abcdef"]]]` labels the
first four tokens of the second block. The field adds no positional slot.
The `engine_owned_mm_identity` flag enables conservative wide-pad exclusion.
The independent, default-false `mm_request_cache_scope` flag enables span
translation and canonical block IDs for sources that echo routing labels and
`request_cache_salt`.
Engine-owned sources ignore routing spans while `mm_request_cache_scope` is
disabled. Those spans do not affect the hashes of retained text blocks.

SGLang's `dynamo` format can also report `request_cache_salt`, the request
namespace supplied to the engine, including one set by a proxy. Selection is by field
presence: a string selects that namespace, explicit `null` selects unsalted
routing, and only an omitted field falls back to `cache_salt` and the legacy
namespace rules. Empty strings are unsalted. LoRA identity remains independent.
This adds no positional slot. SGLang omits the field when it equals
`cache_salt`.

## Multimodal Span Translation

SGLang caches a multimodal request under the caller's `cache_salt` and shares
prefixes across media sets: text before the first item, and earlier items
followed by different later ones. For `mm_request_cache_scope` sources, the
normalizer rewrites each labeled span to Dynamo's routing pad for its label,
hashes the block under the namespace selected above, and gives every indexed
block, text-only requests included, a canonical ID chained from its parent's.
A request hashed with the same caller namespace, LoRA, and routing pads at its
media positions produces the same block hashes, so `[T][A]` and `[T][B]` share
the `T` blocks and `[T][A][D]` extends `[T][A]`. A continuation whose parent
mapping is unknown is excluded until its chain can be reconstructed.

SGLang still uses an internal `sglang-mm-v1:<digest>` cache salt for special
cases, such as sessions, input embeddings, non-causal positions, or
`SGLANG_FORCE_MM_KV_NAMESPACE`. A request reproduces that namespace only when
the caller's salt is that string. For engine-owned sources, a store whose
`cache_salt` starts with `sglang-mm-v1:` and differs from its explicit
`request_cache_salt` is filtered as
`unscoped_multimodal_request`, including explicit `null`.
This check also applies to framework disk and external stores before their
preprocessing bypass, including text-only leading blocks in media requests.
An omitted `request_cache_salt` retains legacy decoding behavior for hash-only
stores as well as token-bearing stores.

## Normalized Native-ID Metadata

Normalized `PlacementEvent` and `RouterEvent` envelopes optionally carry
`block_id_mapping`: `stored` contains `{native, routing}` pairs and `removed`
contains native IDs. The event's owner and tier scope each update. Presence,
including empty lists, identifies a translated source. Alias-only updates must
survive batching and deduplication even when the routing mutation is an empty
removal. Clear events retire aliases with the same owner/domain semantics as
the index reset. Legacy envelopes omit this field.

Indexes preserve native aliases separately from their canonical tree IDs and
include them in normalized recovery dumps. Fetch hints resolve the selected
source's live aliases; an incomplete translated chain produces no hint.
Raw-ZMQ peer dumps also carry listener normalization state and cursor so that
native removals and continuation parents remain interpretable after recovery.

A native worker joining an existing canonical-ID partition learns its own
native IDs from fresh stores. Its media filtering still follows its advertised
capabilities. Its listener checkpoint uses version 3 so a reader can restore
this translation after another restart. Standard native and scoped listeners
continue writing version 2. A consumer omits a transfer hint when it cannot
resolve the selected source's native chain in an index that has used routing IDs.

## Recovery Snapshot Wire Encoding

Peer recovery dumps (`GET /dump`) attach per-listener `normalization_state`
entries carrying two opaque named-MessagePack buffers:

- `ZmqNormalizerSnapshot.state` (`version: 2 | 3`, serialized `ZmqEventNormalizer`)
- `ListenerSnapshot.dedup` (serialized `EventDedupFilter`)

Both buffers share `dynamo_kv_events::zmq_wire::compact_bytes` without changing
the decoded normalizer/dedup state or the snapshot consistency barrier:

- **Human-readable formats (JSON `/dump`)**:
  - **Default (`GET /dump` or `GET /dump?snapshot_encoding=bytes`)**: Writes
    legacy JSON integer arrays (`[u8]`) so pre-compact peers recover stored KV
    events and listener normalization/dedup state cleanly during rolling
    upgrades.
  - **Opt-in compact (`GET /dump?snapshot_encoding=base64`)**: Emits a single
    standard RFC 4648 base64 string (`+`, `/`, canonical `=` padding, no
    whitespace; never dual-serialized). Direct streaming serializers (such as
    `serde_json::to_vec`) format through `Base64Display` without an intermediate
    `String`; HTTP `/dump` materializes `serde_json::Value::String` per buffer
    before Axum serializes the response.
  - **Invalid values**: Any other `snapshot_encoding` value returns
    `400 Bad Request`.
  - **Readers**: Accept both standard base64 strings and JSON integer-array
    encoding (`[u8]`).
- **Binary formats (`rmp_serde`)**: Always emit compact MessagePack `bin`
  bytes (`serialize_bytes`) with no base64 expansion regardless of
  `SnapshotByteEncoding`. For `ListenerSnapshot.dedup`, this replaces the prior
  MessagePack integer array with `bin`. Readers decode via `deserialize_byte_buf`
  (accepting raw `bin` bytes and integer sequences while rejecting UTF-8
  strings).

### Mixed-Version Rolling Upgrades

Opt-in negotiation makes rolling upgrades bidirectional with zero cold-start
regression in either direction:

1. **Upgraded peer ← upgraded peer**: Recovery clients request
   `GET /dump?snapshot_encoding=base64` and receive compact base64 JSON end to
   end.
2. **Upgraded peer ← integer-array peer**: Recovery clients request
   `GET /dump?snapshot_encoding=base64`; older peers without a `Query`
   extractor ignore the query parameter and serve `[u8]` integer arrays, which
   the upgraded reader decodes identically.
3. **Integer-array peer ← upgraded peer**: Older peers issue plain `GET /dump`
   (no query parameter); upgraded servers default to `[u8]` integer arrays, so
   older peers recover both stored KV events and listener normalization/dedup
   state without failing or starting empty.
4. **Index-only peer without `normalization_state` support ← upgraded peer**:
   Plain `GET /dump` keeps `block_size` and `events` unchanged; older index-only
   readers ignore `normalization_state` and replay `events` normally.

### Validation & Failure Atomicity Scope

- **All recovery paths (`recover_from_peers` and `recover_raw_from_peers`)**:
  Outer JSON parsing (`compact_bytes`) and partition-key validation
  (`model_name:routing_group`) execute before `apply_dump` acquires the
  lifecycle lock, and all partition block sizes are checked atomically under
  the lifecycle lock via `IndexRegistry::claim_all` before importing peer state.
- **Raw-listener recovery path (`recover_raw_from_peers` / `Some(listeners)`)**:
  Inner `ListenerSnapshot` validation (version check, normalizer and dedup
  MessagePack decoding, derived invariant validation, partition `block_size`
  match, and duplicate `(worker_id, dp_rank)` detection) also executes before
  acquiring the lifecycle lock or mutating any indexer, staged recovery map,
  listener ingest state, or watermark.
- **Index-only recovery path (`recover_from_peers` / `None`)**: Outer JSON and
  base64 decoding plus partition-key and block-size validation still run, while
  inner `ListenerSnapshot` validation is skipped because no `WorkerRegistry`
  listeners are restored.
- **Staged listener restore**: `restore_listener` keeps staged recovery
  snapshots in `Arc<ListenerSnapshot>` and removes staged entries only after
  `snapshot.decode()?` and live ingest/watermark updates succeed.
- **Changed-source discard (distinct from malformed snapshots)**: When a valid
  recovered snapshot's source configuration (`endpoint`, `block_size`,
  `engine_owned_mm_identity`, `mm_request_cache_scope`, or `idempotent_stores`)
  differs from the registered listener, `restore_listener` intentionally purges
  that rank's recovered peer entries rather than treating it as a malformed
  snapshot.
- **MessagePack trailing bytes**: `rmp_serde::from_slice` decodes one complete
  MessagePack value; truncated or corrupt payloads fail closed, while trailing
  bytes after a complete value are not inspected.
