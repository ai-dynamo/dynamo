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
block_mm_infos
group_idx
kv_cache_spec_kind
kv_cache_spec_sliding_window
```

`BlockRemoved` fixed prefix:

```text
0 tag
1 block_hashes
2 medium
```

`BlockRemoved` optional tail:

```text
group_idx
kv_cache_spec_kind
kv_cache_spec_sliding_window
```

For positional events, later fields require placeholders for all earlier
positional slots. For example, a `BlockStored` event that wants to carry
`group_idx` must also include positions 5 through 8, even if they are `None`.
The event may terminate early only when no later fields are present.

The tail is parsed by type where possible. Because `group_idx` and
`kv_cache_spec_sliding_window` are both `u32`, numeric tail fields are
order-sensitive: the first numeric tail value is `group_idx`, and the second is
`kv_cache_spec_sliding_window`.

## Producer Notes

vLLM's `BlockStored` tuple includes the vLLM-compatible fixed prefix before
the metadata tail, so `group_idx` and cache metadata are parsed from tail
positions.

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
translation only for sources satisfying the complete request-scope contract.

SGLang's `dynamo` format can also report `request_cache_salt`, the request
namespace supplied to the engine, including one set by a proxy. Selection is by field
presence: a string selects that namespace, explicit `null` selects unsalted
routing, and only an omitted field falls back to `cache_salt` and the legacy
namespace rules. Empty strings are unsalted. LoRA identity remains independent.
For example, `{"cache_salt": "sglang-mm-v1:...", "request_cache_salt": null}`
selects the unsalted namespace during decoding. An engine-owned media source
without a compatible whole-request scope is then filtered as described below. This adds no
positional slot. SGLang omits the field when it equals `cache_salt`.

For `mm_request_cache_scope` sources, all indexed blocks receive canonical
routing IDs, including text-only requests and text before media. The internal
media salt gives identical text prefixes different engine IDs; translating only
media blocks would leave those prefixes aliased during eviction. A continuation
whose parent mapping is unknown is excluded until its chain can be reconstructed.

## Whole-Request Media Scope

A worker advertising `indexer_identity.semantics.kv_event_request_scope` as
`sglang-routing-labels-v1` uses one routing namespace for the whole request.
For requests with a complete media layout, compute BLAKE3 over this byte frame:

1. The UTF-8 bytes `dynamo-sglang-mm-v1:`.
2. The original caller namespace's byte length as little-endian `u64`, then its
   UTF-8 bytes. Absent and empty namespaces both encode length zero.
3. The number of media entries as little-endian `u64`.
4. Each entry in prompt order: one modality byte (`0` for image, `1` for video),
   then its full routing-label hash as little-endian `u64`.

The effective namespace is `dynamo-sglang-mm-v1:` followed by the digest's 64
lowercase hexadecimal characters. Use it for request hashing and forward it as
SGLang's `cache_salt`. SGLang reports it as `request_cache_salt`, including on
leading text-only pages. LoRA remains an independent hash input. Requests with
no media keep their original namespace.

For engine-owned sources, an event whose `cache_salt` starts with
`sglang-mm-v1:` and differs from its explicit `request_cache_salt` is accepted
only when `mm_request_cache_scope` is enabled and the request namespace has
this prefix and a 64-digit hexadecimal digest. Otherwise the entire store is filtered as `unscoped_multimodal_request`.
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
