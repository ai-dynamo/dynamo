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

## Extra Keys

vLLM's `extra_keys` lists, per block, what it hashed into the block besides
the tokens. The router maps what a request can reproduce: the event's LoRA name,
the cache namespace as a `dynamo-cache-salt:` tag in the first block, and marked
multimodal hashes. Multimodal `(identifier, offset)` pairs and raw `bin` keys
keep their own handling: native identifiers hash as their placeholder tokens,
and a raw key excludes its block and the blocks after it. A list of integers
from 0 to 255, or an empty list, decodes as a raw key.

Any other key folds into its block's hash seed, so no request reproduces that
block's local hash: an untagged salt, an unmatched string, a number or boolean,
or a key of any other shape, which no longer fails the batch. A list whose
length differs from the block count folds every block. vLLM's tagged keys
(`("cache_salt", salt)`, `("mm", identifier, offset)`, `("lora", name, path)`,
`("prompt_embeds", digest)`) map like their untagged forms. A tagged LoRA key
maps by its name: requests do not carry the path, and untagged events drop it.

The fold sees only an event's own `extra_keys`: vLLM's OffloadingConnector
republishes CPU copies of device blocks without them, so those copies keep plain
hashes. `lookahead_token_ids`, which EAGLE and MTP workers hash, are still
ignored.

Folded hashes exist only on the event side and are not part of the request
hashing contract.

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
