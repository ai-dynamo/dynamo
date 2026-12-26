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
hashes. A tokenless CPU copy that the normalizer fills (see
[Tokenless Host-Tier Stores](#tokenless-host-tier-stores)) takes the device
block's local hash, fold included.

Folded hashes exist only on the event side and are not part of the request
hashing contract.

## Tokenless Host-Tier Stores

vLLM's `SimpleCPUOffloadConnector` with `"lazy_offload": true` copies a GPU block
to CPU just before the GPU evicts it, and publishes that CPU `BlockStored` with
the block hash only: empty `token_ids`, no `parent_block_hash`, no `extra_keys`.
Conversion cannot hash such a store. The CPU copy keeps the GPU block's hash, so
the normalizer converts it from what conversion gave the GPU block's store: the
local hash (tokens and lookahead, LoRA name, the effective cache namespace, and
any fold) and the parent hash. It keeps those per worker rank and block hash
from the device store until the device's last copy of the block is removed.

- Only `HostPinned` stores with no tokens, no multimodal data, and the routed
  block size are filled. A store of several hashes is filled up to the first
  hash that is not recorded or does not continue the chain; it then names its
  first block's recorded parent. Stores with tokens are hashed from them.
- An enabled normalizer records each device store from the first event: vLLM
  publishes the first tokenless store only once the GPU cache has filled, and
  then copies blocks stored long before. Sources that never publish one pay for
  the recording too: a table probe per device block stored or removed, and an
  entry per GPU-resident block. CPU copies of multimodal blocks stay unindexed.
- A false `DYN_KV_EVENTS_FILL_TOKENLESS_OFFLOAD_STORES` (default on) turns the
  fill off. `DYN_KV_EVENTS_TOKENLESS_FILL_CAPACITY` (default 4,194,304) bounds
  the device blocks tracked per worker rank, at about 38 to 75 bytes each; past
  it, a device block is not tracked and a warning is logged once.
- The table is not part of a normalizer snapshot or clone: a restored normalizer
  starts the fill empty, as a new one does, and its caller applies the
  configuration again; a clone keeps the configuration. CPU copies of blocks
  stored on GPU before a restore stay unindexed.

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
