<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-kv-hashing

`dynamo-kv-hashing` defines the block hashes engines and the router compare. It does no I/O. The router hashes a request and looks for matching blocks in the worker's KV events. If the two sides encode an image differently, the router misses the cached prefix without reporting an error.

## Block and sequence hashes

The [test vectors](tests/media_block_hashes.json) use complete blocks with no lookahead. Each entry in `universal` and `padded` is a pair `[block_hash, sequence_hash]` in prompt order. Read both values and `seed` as unsigned 64-bit integers. Ignore a trailing partial block.

1. [Derive the block seed](src/salt.rs) from 1337. Add XXH3-64 of the LoRA name with seed 0 and of the cache salt with seed 1. Use UTF-8 bytes, skip absent or empty strings and wrap the sum modulo 2⁶⁴. The vectors have no LoRA.
2. Hash each block's bytes with XXH3-64 and that seed. The first sequence hash equals the first block hash.
3. For each later block, hash the previous sequence hash followed by the current block hash, two little-endian `u64` values, with XXH3-64 and the fixed seed 1337.

`Request::into_blocks` returns both hashes. In the [router](src/routing.rs), `compute_block_hash_for_seq` returns each `LocalBlockHash` and `compute_seq_hash_for_block` chains them. An engine's `ExternalSequenceBlockHash` can follow a different rule. How many bits of the parent a packed lineage hash retains is a separate question.

## Three encodings

Each image in `media` has a zero-based `offset` in the expanded prompt and a `length` in slots. For a 32-byte identity written as 64 hex digits, [`hash_mm_identifier`](src/multimodal/pad.rs) reads the first eight bytes as a **big-endian** `u64`. For example, `0123456789abcdef…` gives `0x0123456789abcdef`. The universal frame writes that number **little-endian**.

All three forms hash text-only blocks as consecutive `u32` token IDs. The vectors use little-endian hosts. The router writes token IDs little-endian. The token library reads text-only blocks and sequence pairs in native byte order.

### Universal

If any slot belongs to an image, [`Request::into_blocks`](src/compute.rs) uses a [13-byte frame](../../tokens/src/lib.rs) for **every** slot in that block. The tag is one byte. The remaining fields are little-endian.

| Slot | Tag | Next 4 bytes | Last 8 bytes |
| --- | --- | --- | --- |
| Text | `00` | Token ID | Zero |
| Image | `01` | Row within this image | Media hash |

The row is the slot's prompt position minus the image's offset. It continues across blocks and restarts at zero for each occurrence, even for adjacent copies of one image. The placeholder ID contributes no bytes. The router does not currently use these frames for images.

### Padded tokens

The frontend normally replaces each placeholder in `routing_token_ids` with [`1_000_000 + (media_hash & 0x3fff_ffff)`](src/multimodal/pad.rs). The router hashes the resulting `u32` IDs with no extra metadata. This lets it match events that carry only pads. It loses the row and all but 30 bits of the media hash. In the vectors, `inside` and `same-pad` have equal padded hashes and distinct universal hashes.

### Tokens with sorted media hashes

When the router has media metadata but cannot assign pads reliably, it can pass `block_mm_infos` to `routing::compute_block_hash_for_seq`. This hashes the original `u32` token IDs followed by the block's `u64` media hashes in ascending numeric order, all little-endian. It includes one hash per supplied object, with no count, offsets or row numbers. Swapping two images can leave these bytes unchanged.

## What can a reader recover from a KV event?

The table assumes the reader knows the request seed and how the sender maps identifiers to media hashes. For runs of model placeholders, the reader also needs the placeholder ID. The [event decoder](../kv-events/src/zmq_wire/README.md) may use less information than the wire supplies.

| Source | What the event carries | What a reader can compute |
| --- | --- | --- |
| vLLM, placeholders only (for example, Qwen2.5-VL) | Token IDs and an `(identifier, offset)` pair per image in the block | All three forms. The offset gives the row even when the event starts mid-image. |
| vLLM, range includes words (for example, Kimi K3) | The same pair, but the offset points to the start of the whole range | Sorted hashes, or pads when the runs can be matched. A later block cannot reveal how many words preceded the rows. |
| SGLang with Dynamo pads | Padded token IDs | Padded only. The full media hash and row are absent. |
| SGLang with engine-owned wide pads | Optional `mm_routing_spans` give a start, length and label within each block | With `mm_request_cache_scope`, the router translates labeled spans to pads. Otherwise it excludes blocks with wide pads. Spans give no starting row. |
| TensorRT-LLM, Python polling | The [worker](../../../components/src/dynamo/trtllm/workers/llm_worker.py) requires cache manager v1 for multimodal polling. The [publisher](../../../components/src/dynamo/trtllm/publisher.py) sends integer token IDs and hashes with empty `offsets`, dropping `start_offset`. | Sorted hashes, or pads for matching runs. No starting row. As a safeguard the publisher suppresses a v2 digest block and its descendants. |
| TensorRT-LLM, native v2 ZMQ streaming with image routing | A digest at item position zero, then `token_id_offset + position`. Each block's `mm_keys` carry `hash`, `start_offset` and an optional `uuid` per segment. | All three forms require a Dynamo UUID label and no replaced framing tokens. Only sorted hashes also require the placeholder ID. |
| KVBM consolidator, removed in [`7bcffacf95`](https://github.com/ai-dynamo/dynamo/commit/7bcffacf956d3d22396f47706222fa4218c3727c) | It skipped worker stores with image metadata and used `Request::into_blocks` for text. | It emitted no image block from those stores. |
| An engine that publishes finished block hashes | Hashes without token IDs or image IDs | Compare only. The engine must produce the agreed form itself. |

### Reading vLLM offsets

The offset is relative to the block start and can be negative. For a placeholder-only range, start at slot `max(0, offset)`. Each slot `i` in the run holds row `i - offset`. The pair gives no length. Stop at the first non-placeholder, the next image's start or the end of the block, whichever comes first. In `three-blocks`, the offset in the middle image block is −9, so its first slot holds row 9.

Today the [marker parser](src/multimodal/extra_key.rs) accepts 16 hex digits followed by 48 zeros, optionally prefixed with `uuid:`. The [event decoder](../kv-events/src/zmq_wire/extra_keys.rs) discards offsets. It ignores an unmarked image ID paired with an offset, so equal-size images can hash alike through their placeholders. An unrecognized bare ID prevents a match at that block and beyond.

### Reading TensorRT-LLM v2 streams

IDs above `trtllm_image_routing.token_id_offset` continue the item. Subtract that offset to get the item position. With an offset of 1000, IDs `[1003, 1004]` give positions 3 and 4, even if the block starts mid-image.

Item positions count framing tokens such as Mistral's `image_break`. Suppose the placeholder is 10 and the break is 12. The engine replaces `[10, 10, 12, 10]` with `[digest, 1001, 1002, 1003]`. The event loses the break's ID and position, so a reader cannot tell that position 3 holds embedding row 2. Markers outside the engine's `get_mm_token_ids` set stay literal on both sides.

The [adapter](../../backends/trtllm/src/convert.rs) writes a UUID label of `dynamo-image-v1:` followed by 16 hex digits only in aggregated mode on an engine that advertises image routing. The request must supply routing tokens and hashes, with no encoder result or caller-supplied image UUIDs. The [decoder](../kv-events/src/zmq_wire/trtllm.rs) skips the image event if a label is missing.

Today the decoder uses the label to pad every item slot. In the example it produces `[pad, pad, pad, pad]`. The [frontend](../../frontend/preprocessor/src/lib.rs) keeps the break ID and produces `[pad, pad, 12, pad]`. The router sees no prefix overlap from the block with the replaced break onward.

## Proposed rule

Use the universal form for an engine's own KV blocks. Use it on both sides of routing only when the deployment explicitly identifies a source whose events preserve the image identity and row for every slot. An ID with 64 hex digits alone cannot establish that contract. Keep the existing forms for other sources.

Run `cargo test -p dynamo-kv-hashing --test request_hashing media_block_hash_vectors` to check the universal and padded forms against the shared vectors.
