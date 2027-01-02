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

The row is the slot's prompt position minus the image's offset. It continues across blocks and restarts at zero for each occurrence, even for adjacent copies of one image. The placeholder ID contributes no bytes. The standalone indexer uses these frames for [opted-in sources](../kv-events/src/zmq_wire/README.md#universal-image-hashes).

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
| TensorRT-LLM, Python polling | The [worker](../../../components/src/dynamo/trtllm/workers/llm_worker.py) requires cache manager v1 for multimodal polling. The [publisher](../../../components/src/dynamo/trtllm/publisher.py) sends integer token IDs and hashes with empty `offsets`, dropping `start_offset`. | Not specified here. The event has no starting row. The publisher suppresses a block with a digest, and its descendants. |
| TensorRT-LLM, native v2 ZMQ streaming with image routing | A digest string, then integers above `token_id_offset`, and `mm_keys` for each block. | Not specified here. See what the decoder does below. |
| KVBM consolidator, removed in [`7bcffacf95`](https://github.com/ai-dynamo/dynamo/commit/7bcffacf956d3d22396f47706222fa4218c3727c) | It skipped worker stores with image metadata and used `Request::into_blocks` for text. | It emitted no image block from those stores. |
| An engine that publishes finished block hashes | Hashes without token IDs or image IDs | Compare only. The engine must produce the agreed form itself. |

### Reading vLLM offsets

The offset is relative to the block start and can be negative. For a placeholder-only range, start at slot `max(0, offset)`. Each slot `i` in the run holds row `i - offset`. The pair gives no length. Stop at the first non-placeholder, the next image's start or the end of the block, whichever comes first. In `three-blocks`, the offset in the middle image block is −9, so its first slot holds row 9.

The [marker parser](src/multimodal/extra_key.rs) accepts 16 hex digits followed by 48 zeros, optionally prefixed with `uuid:`. By default, the [event decoder](../kv-events/src/zmq_wire/extra_keys.rs) ignores an unmarked image ID paired with an offset, so equal-size images can hash alike through their placeholders. With `universal_image_token_id`, it uses the offsets of bare lowercase 64-digit hex IDs for placeholder-only ranges. Markers keep their existing meaning. An unrecognized bare ID prevents a match at that block and beyond.

### TensorRT-LLM v2 streams

This section describes Dynamo's decoder. It does not say for which models an event is enough to compute any of the three forms. The tokens that the engine replaces differ by model.

The [decoder](../kv-events/src/zmq_wire/trtllm.rs) replaces each digest, and each integer above `trtllm_image_routing.token_id_offset`, with the pad of the item's label. It keeps every other ID and does not read `start_offset`. Its [tests](../kv-events/src/zmq_wire/tests.rs) cover these cases with an offset of 1000. `A` and `B` are digests, `a` and `b` the pads of their labels.

| Test | Event tokens | Decoded tokens |
| --- | --- | --- |
| `trtllm_digest_first_images_match_frontend_hashes_across_blocks` | `[1, A, 1001, 1002]`, `[1003, 9, B, 1001]` | `[1, a, a, a]`, `[a, 9, b, b]` |
| `trtllm_mapped_integer_continuation_uses_sibling_keys` | `[1003, 1004]` | `[a, a]` |

The [adapter](../../backends/trtllm/src/convert.rs) writes a UUID label of `dynamo-image-v1:` followed by 16 hex digits only in aggregated mode on an engine that advertises image routing. The request must supply routing tokens and hashes, with no encoder result or caller-supplied image UUIDs. The [decoder](../kv-events/src/zmq_wire/trtllm.rs) skips the image event if a label is missing.

An image block matches only if the decoded tokens equal the request's routing tokens. They differ, for example, when the engine replaces a framing token that the request keeps. The router then finds no overlap from that block onward. Check this for each model before relying on it.

## Choosing a form

Use the universal form for an engine's own KV blocks. Use it on both sides of routing only when the deployment explicitly identifies a source whose events preserve the image identity and row for every slot. An ID with 64 hex digits alone cannot establish that contract. Keep the existing forms for other sources.

Run `cargo test -p dynamo-kv-hashing --test request_hashing media_block_hash_vectors` to check the universal and padded forms against the shared vectors.
