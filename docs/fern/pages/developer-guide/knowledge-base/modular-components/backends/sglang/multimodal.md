---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: SGLang Multimodal
---

This document provides a comprehensive guide for multimodal inference using SGLang backend in Dynamo. SGLang multimodal supports native **EPD** and **EP/D** flows where the SGLang engine performs media encoding, plus explicit encode-worker **E/PD** and **E/P/D** flows with NIXL (RDMA) for zero-copy tensor transfer.

## Support Matrix

| Modality | Input Format | Aggregated | Disaggregated | Notes |
|----------|--------------|------------|---------------|-------|
| **Image** | HTTP/HTTPS URL | Yes | Yes | Vision encoder generates embeddings |
| **Image** | Data URL (Base64) | No | No |  |
| **Video** | HTTP/HTTPS, `file://`, `data:` | Yes, VP8/VP9 on CUDA for Qwen3-VL and Qwen3.5 | Yes, H.264/H.265 for Qwen2-family only | Aggregated video requires `--frontend-decoding`; disaggregated video requires the encode worker |
| **Audio** | HTTP/HTTPS URL | No | No | Not supported in SGLang backend |

> [!IMPORTANT]
> SGLang has two video-input paths with different codec and model support.
>
> - Aggregated Qwen3-VL and Qwen3.5 workers on CUDA support VP8 and VP9 with
>   `--frontend-decoding`. Dynamo's Rust frontend decodes and transfers the
>   sampled frames; SGLang still runs model-specific preprocessing and vision
>   encoding. The multimodal router launcher uses this path for video-aware KV
>   routing on [compatible SGLang builds](#wide-token-sglang-builds).
> - Disaggregated Qwen2-family deployments support H.264 and H.265 through the
>   frontend-facing `--disaggregation-mode encode` worker. NVDEC performs the
>   decode before the vision encoder produces embeddings.
>
> The shipped SGLang image does not provide an AV1 input decoder. SGLang XPU
> images also omit the frontend FFmpeg decoder, so the aggregated VP8/VP9 path
> is CUDA-only.
>
> NVDEC requires a GPU with a video decode engine and a container granted the
> `video` driver capability — see
> [Video Decode GPU Requirements](../../../../../use-cases/video-understanding/video-decoding.md).
> `file://` sources additionally require `DYN_MM_LOCAL_PATH` to permit local reads.

### Supported URL Formats

| Format | Example | Description |
|--------|---------|-------------|
| **HTTP/HTTPS** | `https://example.com/image.jpg` | Remote media files |
| **file://** | `file:///tmp/test.mp4` | Local files accessible to the backend |

> [!NOTE]
> Which media URLs are accepted depends on the component that loads the media:
>
> - With `--frontend-decoding`, the Dynamo frontend fetches the media. `https://`,
>   `http://`, and `data:` URLs to public hostnames pass. IP-address hosts, explicit
>   ports, and hostnames that are blocked or resolve to private or loopback addresses
>   are refused. `DYN_MM_ALLOW_INTERNAL=1`, set on the worker, allows them.
> - The encode worker (`--disaggregation-mode encode`) validates video URLs itself.
>   `https://` and `data:` sources pass. Plain `http://` and hostnames that resolve to
>   private or loopback addresses need `DYN_MM_ALLOW_INTERNAL=1` on that worker.
> - Otherwise, including image URLs on the encode worker, the worker passes the URL to
>   SGLang, which downloads it. Dynamo checks only `DYN_MM_ALLOW_REMOTE_URLS` on this
>   path.
> - `DYN_MM_ALLOW_REMOTE_URLS=0`, on the frontend and the workers, refuses every remote
>   media URL and takes precedence over `DYN_MM_ALLOW_INTERNAL`. See
>   [Runtime Configuration](../../../../../reference/components/runtime-configuration.mdx#multimodal-and-media-output).

## Deployment Patterns

SGLang supports EPD, EP/D, E/PD, and E/P/D patterns. See [Multimodal Model Serving](../../../../../use-cases/image-understanding/vlm-performance-optimization.md) for detailed explanations.

| Pattern | Supported | Launch Script | Notes |
|---------|-----------|---------------|-------|
| EPD (Simple Aggregated) | ✅ | `agg_vision.sh` | Internal encoding |
| EP/D or P/D (No Separate Encode Worker) | ✅ | `disagg.sh`, `disagg_same_gpu.sh` | Native SGLang P/D launchers; prefill performs encode + prefill, decode reprocesses raw media metadata for token layout |
| E/PD (Encode Separate) | ✅ | `multimodal_epd.sh` | Vision encoder separate |
| E/P/D (Full Disaggregation) | ✅ | `multimodal_disagg.sh` | KV cache via bootstrap |

### Component Flags

| Component | Flag | Purpose |
|-----------|------|---------|
| Native multimodal worker | `--enable-multimodal` | Allow raw multimodal inputs. In EP/D or P/D this keeps the normal prefill/decode workers; both receive raw media metadata. |
| Encode Worker | `--enable-multimodal --disaggregation-mode encode` | Frontend-facing, vision encoding, embeddings generation (Rust frontend tokenizes) |
| Internal PD Worker | `--enable-multimodal --dedicated-mm-encoder --disaggregation-mode pd` | Prefill + decode worker that consumes embeddings from the encode worker |
| Internal Decode Worker | `--enable-multimodal --dedicated-mm-encoder --disaggregation-mode decode` | Entry point for E/P/D after the encode worker has produced embeddings |
| Internal Prefill Worker | `--enable-multimodal --dedicated-mm-encoder --disaggregation-mode prefill` | Called by internal decode, bootstrap coordination with precomputed embeddings |

> [!WARNING]
> `--dedicated-mm-encoder` is intentionally explicit. Do not infer the internal E/PD or E/P/D worker path from `--enable-multimodal --disaggregation-mode prefill/decode`. Native EP/D or P/D uses those same two disaggregation modes, but it stays on the normal SGLang handlers: prefill processes raw image/video inputs to build vision context, while decode reprocesses the same raw media metadata so token layout matches the transferred KV cache. If the dedicated encoder flag is removed or made implicit, native disaggregated deployments can register only internal topology workers and lose the public OpenAI chat/completions surface.
>
> In SGLang E/P/D, keep this flag on both the decode and prefill workers. This differs from vLLM: SGLang's encode worker delegates generation to `backend.generate`, which is the decode worker, and that decode worker forwards the precomputed multimodal payload to prefill. With this flag, the internal workers consume transferred embeddings instead of raw image/video URLs, avoiding the duplicate raw-media preprocessing used by native EP/D or P/D.

### SGLang-Specific Characteristics

- **Vision Encoder in Python**: SGLang runs model-specific vision encoding after the frontend or worker decodes the media
- **Token Expansion**: Single `<|image_pad|>` token replaced with N tokens based on embedding shape
- **NIXL Transfer**: Embeddings transferred from Encoder → PD Worker using NIXL
- **Optional Rust Frontend Decode**: `--frontend-decoding` moves media fetch and decode to the Rust frontend while retaining SGLang preprocessing and vision encoding

## Multimodal KV Routing

Multimodal KV routing works with SGLang's aggregated worker topology. It is independent of the E/PD and E/P/D encoder-disaggregation patterns described later in this guide.

SGLang builds before [sgl-project/sglang#43043](https://github.com/sgl-project/sglang/pull/43043) include a per-media `pad_value` token in the RadixAttention prefix-cache key. Dynamo uses the same token in the routing view:

1. The Rust frontend hashes each image or sampled video and calculates its expanded token count.
2. It derives `pad_value = MM_PAD_SHIFT_VALUE + (mm_hash % 2^30)`.
3. It substitutes that value for the media placeholder in the routing-only token view.
4. It forwards the original hash list through `GenerateReqInput.mm_hashes`.
5. SGLang builds before that change derive their own `pad_value` from the
   supplied hash, so the router and RadixAttention cache keys match. Later
   builds use wide pads and require
   [routing labels](#routing-labels) to include media blocks in routing overlap.

The frontend selects this routing token view automatically when the worker's `ModelDeploymentCard` reports `backend_framework="sglang"`.

For Qwen3-VL and Qwen3.5 video, `--frontend-decoding` also makes an aggregated
worker publish its effective frame-sampling, resize, timestamp, and placeholder
contract. The frontend enables exact video routing only when every worker in the
discovery cohort publishes the same compatible contract. Unsupported models,
legacy workers, mixed contracts, or a processor override fall back to
text-prefix routing without failing the request.

Step 4 needs an SGLang build that accepts `mm_hashes` (0.5.13 or later). A build
with neither caller-hash support nor the routing-label interface still serves
requests, but media identity does not contribute to predicted cache overlap.
Wide-token builds require usable routing labels even when they accept `mm_hashes`.

### Wide-Token SGLang Builds

SGLang builds containing [sgl-project/sglang#43043](https://github.com/sgl-project/sglang/pull/43043) use four wide placeholder values per media item. These no longer match Dynamo's routing tokens, including for processors such as Qwen-VL that still accept `mm_hashes`. Kimi K2.5 and K3 processors also reject caller-supplied image hashes. Dynamo detects that processor capability and omits those overrides for these models.

The fallback below requires Dynamo support for wide KV event tokens and the `engine_owned_mm_identity` source setting.

On these builds, Dynamo accepts wide values in KV events. When an event lacks usable routing labels, Dynamo indexes only complete text blocks before the first block whose hash includes image or video tokens. A store that SGLang caches under its internal `sglang-mm-v1:` namespace contributes no predicted overlap, including its text. That block and all blocks chained after it are excluded from predicted cache hits, including in subsequent events. Other text stores, evictions, and cache clears continue to update the index. Requests still run, and SGLang continues to manage its own prefix cache. This fallback applies both to URL passthrough and to `--frontend-decoding`.

Python SGLang workers detect the wide format automatically. A standalone indexer or selection service receiving engine events directly must set `engine_owned_mm_identity: true` in the [indexer source registration](../../router/standalone-indexer.md#multimodal-event-sources) or [selector worker record](../../router/standalone-selection.md#worker-registration). This boolean defaults to `false` for legacy sources. It enables exclusion of wide-format media tokens; routing-label translation additionally requires `mm_request_cache_scope`, described below. Without it, values that do not fit in 32 bits are still excluded, but smaller values in SGLang's new multimodal range cannot be distinguished from legacy routing tokens.

To check a build before registering a direct source, run this in the SGLang engine's Python environment:

```bash
python3 - <<'PY'
try:
    from sglang.srt.managers.req_types import MultimodalDataItem
except ImportError:
    from sglang.srt.managers.schedule_batch import MultimodalDataItem
print("pad_values" in MultimodalDataItem.__struct_fields__)
PY
```

`True` identifies a wide-token build and requires the flag above. `False` identifies a legacy build. The result depends on the SGLang build, not the selected model.

The [SGLang sidecar](sidecar.md) cannot inspect the engine build and leaves the flag disabled. It excludes values that do not fit in 32 bits, but does not provide the full multimodal exclusion behavior above or routing-label translation. Media-aware routing on wide-token builds is not supported through the sidecar.

### Routing Labels

**Experimental.** Media-aware routing with wide placeholders requires a Dynamo build that forwards `mm_routing_labels` and normalizes `mm_routing_spans`, plus a SGLang build containing [routing-label support](https://github.com/sgl-project/sglang/commit/3ff87c57f5bc3ef79f980dd6aa6414bc71bed60d). Support for `mm_hashes` alone is insufficient. Label support does not establish GPU qualification for a model or serving topology.

SGLang builds containing [media-scoped cache namespaces](https://github.com/sgl-project/sglang/pull/47120) also need [request-namespace metadata](https://github.com/sgl-project/sglang/pull/52712) in their `dynamo` events, and a Dynamo consumer of that metadata. The pinned CUDA image uses SGLang 1.0.0, which supplies routing labels but lacks this metadata; the XPU 0.5.23 image lacks routing labels. Neither image meets the complete interface requirements. Routing labels also require [sgl-project/sglang#52703](https://github.com/sgl-project/sglang/pull/52703) and [#54426](https://github.com/sgl-project/sglang/pull/54426), which cache multimodal requests under the caller's salt and share prefixes across media sets. A build without them still caches media requests under its internal salt, so Dynamo predicts no overlap for them, not even for the text before an image.

The Dynamo worker forwards the frontend's ordered media hashes through `Engine.async_generate`'s `mm_routing_labels` only when request-scope translation is enabled. This requires enabled KV events in the `dynamo` format, routing-label and request-namespace support, an active multimodal processor, and media hashing. Forwarding applies to aggregated, disaggregated prefill, and disaggregated decode requests. These labels do not override engine identity through `mm_hashes`. Labels are sent only when the frontend can reconstruct the complete media token layout. Processor overrides, caller-provided UUIDs, or an unresolved layout can leave the request on text-prefix routing on older engines, or without predicted overlap on engines that cache media requests under an internal salt. Labels describe Dynamo's routing view; SGLang retains its own cache identity.

SGLang's `dynamo` event format reports labels in `mm_routing_spans`: a list of spans per block, aligned with `block_hashes`, with each span represented as `[start, length, label]`. Offsets and lengths count tokens within that block. Dynamo's frontend emits each already-computed 64-bit media hash as 16 hexadecimal digits; an event producer must echo that hash. Dynamo accepts labels that parse as hexadecimal `u64` values, rather than arbitrary opaque strings. Non-hexadecimal or overflowing labels leave their spans unmapped. For example, `"mm_routing_spans": [[], [[0, 16, "00000000000000ab"]]]` labels the first 16 tokens of the second block; the first block has no labeled spans.

The optional `request_cache_salt` field carries the namespace supplied to SGLang, which may come from a client or a proxy, separately from the engine's internal `cache_salt`. Dynamo selects it by field presence: a string selects the supplied request namespace, explicit `null` means unsalted routing, and an omitted field retains the legacy `cache_salt` fallback. SGLang omits the field when the request and engine salts are equal. LoRA identity still contributes independently. See the [KV event wire contract](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/kv-events/src/zmq_wire/README.md) for the schema.

When KV event publishing is enabled and the installed SGLang exposes a format option, Dynamo's compatibility helper selects `"format": "dynamo"` in the worker's `--kv-events-config` if no format was specified. An explicit format is preserved. Selecting `"format": "default"` omits the routing spans and request-namespace metadata, so media blocks cannot match; on media-scoped builds, their text prefixes cannot match either. The format option by itself does not supply missing engine interfaces.

For a manual worker launch, pass the following JSON to `--kv-events-config`, choosing an available publisher port:

```json
{"publisher": "zmq", "topic": "kv-events", "endpoint": "tcp://*:29090", "format": "dynamo"}
```

For each valid span, Dynamo substitutes its existing routing pad before hashing the block. The normalizer assigns routing IDs derived from Dynamo's block chain and translates engine parent links and removals to those IDs. This keeps request and event routing keys aligned while SGLang retains ownership of its cache keys and KV tensors. Missing spans, or spans that overlap, extend outside their block, or cover text tokens, retain the conservative fallback above. Eagle/NextN bigram events do not support label translation and use the same conservative fallback. Label forwarding on the aggregated and prefill/decode paths does not establish support for the separate encode-worker E/PD or E/P/D handoff.

The index retains native engine IDs separately from routing IDs. After choosing a transfer source, the router resolves the missing suffix to that source's native IDs, including for text-only requests. Hints remain aligned to the request root; earlier positions can use live native IDs from the source or the target's local cache. Evicting one native alias preserves other live aliases. The source need not retain the prefix already held by the target. If a required suffix alias or a preceding native ID cannot be resolved, the router omits the hint and lets the engine recompute; it never substitutes routing IDs. This ID handling has CPU regression coverage; it does not establish end-to-end GPU transfer qualification.

Workers serving a model with an active multimodal processor, labels, request-namespace metadata, the `dynamo` event format, and media hashing enabled automatically set `mm_request_cache_scope: true` on their event normalizer and advertise `kv_event_block_id_scheme: dynamo-canonical-v1` in their model-card identity. Leave `SGLANG_MM_SKIP_COMPUTE_HASH` unset (the default is `false`) or set it to `0` on every SGLang worker. Setting it to `1` gives media an uncached identity; Dynamo then leaves span translation disabled.

Direct indexer and selector consumers must also set `mm_request_cache_scope: true` after verifying those prerequisites. The setting defaults to `false`, independently of wide-pad exclusion. With builds that lack the complete interface, Python workers leave it disabled: text blocks retain native IDs, the mapping limit does not apply, and the model-card identity remains unchanged.

Requests keep the caller's namespace, which Dynamo forwards as SGLang's `cache_salt`, so routing follows SGLang's prefix sharing: requests with different media share the text before the first item, and a request that adds media after an earlier item shares that item's blocks too. SGLang still caches some requests, such as sessions, input embeddings, and non-causal positions, under an internal `sglang-mm-v1:` namespace that no request reproduces. Dynamo excludes such a store when its `request_cache_salt` differs, so those requests add no predicted overlap. See the [wire contract](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/kv-events/src/zmq_wire/README.md#multimodal-span-translation).

Both image URL passthrough and `--frontend-decoding` can supply routing labels. With passthrough, the label hashes the complete URL, including query parameters, so different URLs for identical content do not match each other's media blocks. Changed content at the same URL can still produce a false routing prediction; SGLang independently validates the content identity. Frontend decoding hashes the decoded image content instead. Routing pads retain Dynamo's existing 30-bit collision limitation.

### Mapping Lifetime and Capacity

The event normalizer tracks one engine-to-routing block mapping per worker, DP rank, and engine block ID, recording which cache tiers hold it. For sources with `mm_request_cache_scope: true`, mappings cover every indexed block, including text before media and text-only requests, so text and media blocks form one canonical chain. Mappings survive request completion and remain until the engine block is removed from every recorded tier. Several engine blocks can share a routing ID; reference counts track their ownership separately for each worker/rank/tier. The routing ID is removed from that tier's index only when its last engine block there is removed.

Repeated stores attributed to a session retain the complete validated prefix for session tracking without adding another cache ownership count. A repeated store that would relabel an existing engine block preserves the first mapping and is skipped from the conflicting block onward. A continuation whose parent mapping is unknown is excluded until its chain can be reconstructed. `AllBlocksCleared` removes that worker rank's mappings and exclusion state across tiers. Standalone peer recovery snapshots include normalization state and the raw-event cursor together with the routing index. Restored listeners can process native evictions and continuation stores immediately, and pause/resume retains that state. Without a compatible peer snapshot or raw replay, a fresh listener must rebuild its mappings from engine events.

The mapping table tracks at most 4,194,304 engine block residencies per event normalizer, including all indexed text blocks from sources with `mm_request_cache_scope: true`. Each worker/rank/tier copy counts toward this limit, even though copies share one routing identity. At capacity, existing mappings remain valid and new residencies fall back to exclusion, including new text-only blocks. Removing a recorded tier copy frees capacity for later stores. Dynamo does not evict live mappings to admit a new block.

Exclusion tracking is separately bounded to 1,048,576 block IDs per event normalizer across cache tiers. If it fills up, Dynamo logs `Multimodal exclusion state is full` and accepts only stores with no parent for the affected worker rank until an `AllBlocksCleared` event. Removals still retire indexed ownership. This fallback can miss additional text-prefix hits, but prevents an unknown-parent store from invalidating the relay's worker state. Neither capacity fallback clears SGLang's actual cache.

### Upgrading Event Publishers

Text-only deployments, including multimodal models launched with `--language-model-only`, retain native block IDs and the existing KV transfer capability when transfer is configured. On a multimodal deployment, every attention-DP rank uses the same scheme, including for text-only requests.

Python SGLang workers with the complete request-scope capability and KV events enabled advertise their canonical block-ID scheme in the model card's `indexer_identity`, together with the model source. Older publishers use native IDs for text blocks; mixing the two schemes in one index can break eviction. The existing worker-group compatibility check rejects that mixture while preserving the active group. Drain the existing group before replacing it, or run the new publishers on a separate serving endpoint with its own KV event stream. Broker ingestion subscribes to all publishers on an endpoint. A model-card worker group alone does not isolate their events.

Canonical-ID workers configured for KV transfer advertise the model-card capability `"router_hint": "native_block_ids_v1"`. Upgraded routers resolve the engine's native block IDs before sending a transfer hint. Older routers still select workers from cache overlap. They skip transfers to and from workers advertising the versioned capability. A state-agent host from an older release omits the canonical-ID cache owner's transfer endpoint. Upgrade the host and routers to enable those transfers.

Upgrade raw engine-event listeners that exchange peer snapshots together. An older listener can read a newer canonical snapshot, lose the native-ID mappings, and continue reporting hits after the engine evicts those blocks. An upgraded listener restores a compatible checkpoint or rebuilds the affected rank from fresh events. Native-only partitions can still recover native-ID snapshots directly.

### Launch an Aggregated Deployment

Launch an aggregated deployment with multimodal KV routing:

```bash
cd $DYNAMO_HOME
bash examples/backends/sglang/launch/agg_multimodal_router.sh
```

The launcher enables `--frontend-decoding`, configures KV events on each worker,
and sets `--router-mode kv` with a matching frontend and worker block size.

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | Model to serve |
| `NUM_WORKERS` | `2` | Number of SGLang workers |
| `BLOCK_SIZE` | `16` | Worker page size and frontend KV block size |
| `KV_EVENTS_PORT_BASE` | `29090` | Starting port for per-worker KV event publishers |
| `DYN_MM_VIDEO_NUM_FRAMES` | `32` | Maximum sampled video frames; keep this value consistent across the frontend and workers |
| `SGLANG_EXTRA_ARGS` | unset | Additional arguments for `python -m dynamo.sglang` |

### Version Requirements

- Build Dynamo with the `mm-routing` Rust feature, which is enabled in the published SGLang images.
- For media-aware routing on wide-token builds, satisfy the [Routing Labels](#routing-labels) prerequisites above.
- For exact video routing, use the CUDA image's codec-limited VP8/VP9 frontend decoder and the supported models described above.

Legacy hash forwarding requires `GenerateReqInput.mm_hashes` (SGLang 0.5.13 or
later). Custom installations on 0.5.12 or earlier need the change from
[sgl-project/sglang#25300](https://github.com/sgl-project/sglang/pull/25300).
Without the required interfaces, requests still complete using the conservative
fallback described under [Routing Labels](#routing-labels). Hash forwarding alone
does not enable media-aware routing on wide-token builds.

Enable `DYN_LOG=info,mm_routing=debug` to inspect media-token counts, multimodal hashes, the video processor contract, and the selected worker's overlap. With compatible legacy pads or the complete routing-label interface, a repeated request can report overlap through its media blocks. Wide-placeholder events without the required metadata exclude media overlap; media-scoped engines also lose leading-text overlap. Worker selection also depends on the router's load policy.

For the user-facing workflow, see [Multimodal KV Routing](../../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md).

## Use the Latest Release

We recommend using the latest stable release of dynamo to avoid breaking changes:

[![GitHub Release](https://img.shields.io/github/v/release/ai-dynamo/dynamo)](https://github.com/ai-dynamo/dynamo/releases/latest)

You can find the [latest release](https://github.com/ai-dynamo/dynamo/releases/latest) and check out the corresponding branch with:

```bash
git checkout $(git describe --tags $(git rev-list --tags --max-count=1))
```

## EPD Serving (Simple Aggregated)

### Components

- worker: [DecodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py) handles encoding, prefilling, and decoding in a single process.

### Workflow

The `DecodeWorkerHandler` receives multimodal requests with image/video URLs and passes them directly to SGLang's engine. SGLang's internal `mm_data_processor` handles image/video fetching, loading, encoding, and token expansion.

```mermaid
flowchart LR
  HTTP --> worker
  worker --tokenized text + image/video URLs--> SGLang[SGLang Engine]
```

### Launch

```bash
cd $DYNAMO_HOME/examples/backends/sglang
./launch/agg_vision.sh --model-path Qwen/Qwen2-VL-7B-Instruct
```

**Client:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Explain why Roger Federer is considered one of the greatest tennis players of all time"
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
            }
          }
        ]
      }
    ],
    "max_tokens": 50,
    "stream": false
  }' | jq
```

Video requests use the same aggregated path:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2-VL-7B-Instruct",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Describe the video in detail"
          },
          {
            "type": "video_url",
            "video_url": {
              "url": "https://samplelib.com/mp4/sample-5s.mp4"
            }
          }
        ]
      }
    ],
    "max_tokens": 50,
    "stream": false
  }' | jq
```

## EP/D or P/D Serving (No Separate Encode Worker)

### Components

- workers:
  - [PrefillWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/llm/prefill_handler.py) receives raw multimodal metadata and lets SGLang perform media loading, encoding, token expansion, and KV production during prefill.
  - [DecodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py) receives matching multimodal metadata so token layout stays aligned with the transferred KV cache.

### Workflow

The Rust frontend tokenizes the request and forwards image/video URLs as `multi_modal_data`. There is no encode worker. The prefill worker passes those URLs to SGLang's normal multimodal engine path, so the vision context is produced inside the prefill worker. The decode worker also passes the same URLs to SGLang so the tokenizer manager can reproduce the multimodal token layout while consuming KV cache from prefill.

This native EP/D or P/D path intentionally trades simplicity for duplicated raw-media preprocessing: both prefill and decode call SGLang with `image_data`/`video_data`, so SGLang's multimodal processor may fetch/load/preprocess the same media twice. Use the E/PD or E/P/D encode-worker topology when the deployment must preprocess media once and forward precomputed embeddings.

```mermaid
flowchart LR
  HTTP --> decode_worker
  decode_worker --request + raw media metadata--> prefill_worker
  prefill_worker --SGLang media encode + KV Cache--> decode_worker
  decode_worker -.-> HTTP
```

### Launch

Native P/D and EP/D use the same launchers. The topology is selected by the
model: text-only models run P/D, while VLMs run native EP/D where the prefill
worker performs the media encode step. Neither path has a separate encode
worker.

```bash
cd $DYNAMO_HOME/examples/backends/sglang

# P/D: text-only model, prefill on GPU 0 and decode on GPU 1.
./launch/disagg.sh --model Qwen/Qwen3-0.6B

# EP/D: VLM, same launcher; prefill performs media encoding and decode runs separately.
./launch/disagg.sh --model Qwen/Qwen3-VL-4B-Instruct

# Single-GPU smoke test: same EP/D behavior with prefill and decode packed together.
./launch/disagg_same_gpu.sh --model Qwen/Qwen3-VL-4B-Instruct
```

These launchers pass `--enable-multimodal` to the prefill and decode workers but deliberately do not pass `--dedicated-mm-encoder`.

## E/PD Serving (Encode Separate)

### Components

- workers:
  - [MultimodalEncodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py) for image encoding and embeddings generation
  - [MultimodalWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py) for prefilling and decoding.

### Workflow

The Rust frontend tokenizes the request and extracts image URLs into `multi_modal_data`. The `MultimodalEncodeWorker` receives the pre-tokenized request, downloads and encodes the image, and passes the embeddings to the MultimodalWorker. The work complete event is sent via NATS, while the embeddings tensor is transferred via RDMA through the NIXL interface. The `MultimodalWorker` then prefills and decodes the prompt in the same engine, as in the [LLM aggregated serving](overview.md) example. Only the encode worker is registered to the Dynamo frontend as an available endpoint. The PD worker does NOT register - it is an internal component and communicates via NATS.

```mermaid
flowchart LR
  HTTP --> encode_worker
  encode_worker --request + embeddings--> worker

  worker -.-> encode_worker
  encode_worker -.-> HTTP
```


### Launch

```bash
cd $DYNAMO_HOME/examples/backends/sglang
./launch/multimodal_epd.sh
```

**Client:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Explain why Roger Federer is considered one of the greatest tennis players of all time"
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
            }
          }
        ]
      }
    ],
    "max_tokens": 50,
    "stream": false
  }' | jq
```

## E/P/D Serving (Full Disaggregation)

### Components

- workers:
  - [MultimodalEncodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py) for image encoding and embeddings generation
  - [MultimodalWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py) for decoding
  - [MultimodalPrefillWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py) for prefilling

### Workflow

In models like Qwen2.5-VL, embeddings are only required during the prefill stage. The Rust frontend tokenizes and extracts image URLs. The `MultimodalEncodeWorker` receives the pre-tokenized request, encodes images, and transfers embeddings via NIXL to the Decode Worker (the entry point for disaggregation), which then coordinates with the Prefill Worker. The Prefill Worker processes the embeddings and forwards the KV cache back to the Decode Worker for token generation.

```mermaid
flowchart LR
  HTTP --> encode_worker
  encode_worker --request + embeddings--> worker
  worker --request + embeddings--> prefill_worker

  prefill_worker --KV Cache--> worker
  worker -.-> encode_worker
  encode_worker -.-> HTTP
```

### Launch

```bash
cd $DYNAMO_HOME/examples/backends/sglang
./launch/multimodal_disagg.sh
```

**Client:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "Explain why Roger Federer is considered one of the greatest tennis players of all time"
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
            }
          }
        ]
      }
    ],
    "max_tokens": 50,
    "stream": false
  }' | jq
```

## Bootstrap Coordination

SGLang disaggregation uses a bootstrap mechanism for P->D coordination:

### Request Flow (Important)

```text
Client → Frontend → Processor → Encode → DECODE Worker → Prefill Worker
                                               ↑
                                    Entry point for disaggregation!
```

### Bootstrap Process

1. **Decode Worker** receives request from Encode Worker
2. **Decode Worker** calls Prefill Worker via NATS to request bootstrap info
3. **Prefill Worker** generates `{host, port, room}` and returns immediately
4. **Both workers** connect to same "room" using bootstrap coordinates
5. **SGLang internally** transfers KV cache state via bootstrap connection (not NIXL)

### Key Difference from vLLM

- vLLM: Frontend → Prefill → Decode (Prefill is entry point)
- SGLang: Frontend → Processor → Encode → **Decode → Prefill** (Decode is entry point)

## Inter-Component Communication

### Control Flow (NATS)

All component-to-component communication happens via NATS:

#### E/PD Mode (Encode Separate)

```text
Processor → Encode Worker → PD Worker
  (NATS)        (NATS + NIXL embeddings)
```

#### E/P/D Mode (Full Disaggregation)

```text
Processor → Encode Worker → DECODE Worker → Prefill Worker
  (NATS)        (NATS)            (NATS)
                             ↓
                    Decode requests bootstrap
                             ↓
                    Prefill returns {host, port, room}
                             ↓
                    Both connect via bootstrap
                             ↓
                    SGLang internal KV cache transfer
```

### Detailed Message Flow

```text
Processor → Encode Worker:
  - NATS round_robin with SglangMultimodalRequest
  - Contains: tokenized input_ids, image URL, sampling params

Encode Worker → Decode/PD Worker:
  - NATS round_robin to "backend" component
  - Contains: expanded token_ids, NIXL metadata, embeddings shape
  - NIXL transfer: embeddings tensor

Decode Worker → Prefill Worker (disagg only):
  - NATS call to "prefill" component
  - Decode requests bootstrap coordinates
  - Prefill returns: {bootstrap_host, bootstrap_port, bootstrap_room}

Prefill ↔ Decode (via bootstrap):
  - SGLang internal connection (not NATS)
  - KV cache state shared via bootstrap mechanism
```

### Data Transfer (NIXL)

NIXL is used only for embedding transfer:

```python
# Encode Worker
descriptor = connect.Descriptor(precomputed_embeddings)
with connector.create_readable(descriptor) as readable:
    request.serialized_request = readable.metadata()
    await pd_worker_client.round_robin(request)
    await readable.wait_for_completion()

# PD Worker
embeddings = torch.empty(request.embeddings_shape, dtype=torch.float16)
descriptor = connect.Descriptor(embeddings)
read_op = await connector.begin_read(request.serialized_request, descriptor)
await read_op.wait_for_completion()
```

## Vision Encoding Details

### Encode Worker Components

The encode worker uses SGLang's `MMEncoder` for model-agnostic vision encoding. `MMEncoder` handles vision model loading, image preprocessing, and feature extraction internally:

```python
from sglang.srt.disaggregation.encode_server import MMEncoder

self.encoder = MMEncoder(
    server_args=config.server_args,
    dist_init_method="tcp://127.0.0.1:0",
    rank=0,
)

# At request time:
image_grid_dim, mm_embedding = await self.encoder._encode([image_url])
```

### Token Expansion Process

1. Processor inserts single image token (e.g., `<|image_pad|>`)
2. Encode worker generates embeddings: `shape = (batch, num_patches, hidden_dim)`
3. Encode worker replaces single token with `num_patches` tokens
4. Downstream worker receives expanded token sequence

Example:

```python
# Before: ["Hello", "<|image_pad|>", "world"]
# After:  ["Hello", "<|image_pad|>", "<|image_pad|>", ...(576 tokens), "world"]
```

## Chat Template Processing

SGLang uses its own chat template system:

```python
from sglang.srt.parser.conversation import chat_templates

conv = chat_templates["qwen2-vl"].copy()
conv.append_message(conv.roles[0], f"{conv.image_token} Describe this image")
processed = tokenizer(text=conv.get_prompt(), return_tensors="pt")
```

Supported templates: `qwen2-vl`, `llama-3`, `vicuna`, etc.

## NIXL Usage

| Use Case | NIXL Used? | Data Transfer | Notes |
|----------|------------|---------------|-------|
| EPD (Simple Aggregated) | No | N/A | All processing internal to SGLang |
| EP/D or P/D (No Separate Encode Worker) | No | Prefill → Decode (KV cache via bootstrap) | Prefill performs SGLang media encoding inline |
| E/PD (Encode Separate) | Yes | Encoder → PD (embeddings) | Vision encoder separate |
| E/P/D (Full Disaggregation) | Yes | Encoder → Prefill (embeddings) | KV cache via SGLang bootstrap |

**Key Difference:** SGLang native EP/D or P/D uses bootstrap mechanism, not NIXL for KV cache like vLLM.

## Environment Variables

### `SGLANG_ENCODER_MM_LOAD_WORKERS`

Controls how many threads the encoder uses to fetch and load images concurrently. When a request contains multiple images (URLs, file paths, or base64 data), each image is loaded in a separate thread. Default is 4. Increase if image loading (network fetch or disk I/O) is the bottleneck rather than GPU compute. Has no effect if the vision encoder itself is the bottleneck, since encoding is sequential on GPU after all images are loaded.

```bash
# Example: allow up to 16 concurrent image loads per encoder
export SGLANG_ENCODER_MM_LOAD_WORKERS=16
```

Only applies to the EPD encode worker (which uses [SGLang's MMEncoder](https://github.com/sgl-project/sglang/blob/release/v0.5.23/python/sglang/srt/disaggregation/encoder/server.py) internally).

## Profiling

Dynamo's SGLang multimodal workers include NVTX markers for `nsys` profiling. They are disabled by default (zero overhead) and enabled by setting `DYN_NVTX=1`.

```bash
cd $DYNAMO_HOME/examples/backends/sglang
DYN_NVTX=1 nsys profile --trace=cuda,nvtx -o profile.nsys-rep \
  bash launch/multimodal_epd.sh ...
```

| ENV Variable | Default | Description |
|---|---|---|
| `DYN_NVTX` | unset (off) | Set to `1`, `true`, `on`, or `yes` to enable NVTX range/mark annotations in multimodal encode/prefill/decode worker paths for `nsys` profiling. Before v1.7.0, only `0` and `1` are accepted, and any other value raises an error at import, so the worker does not start |

The markers need the `nvtx` package, which ships in the container images and is otherwise installed with `pip install "ai-dynamo[profiling]"`. Without it, the worker logs a warning and starts without the markers. The same switch also enables the Rust runtime's ranges on the frontend and worker paths; see [NVTX Profiling](../../../../../reference/observability/nvtx-profiling.md).

Key NVTX ranges emitted:

| Range | Worker | Description |
|-------|--------|-------------|
| `mm:enc:generate` | Encode | Full encode request lifetime |
| `mm:enc:vision_encode` | Encode | Vision encode call (`MMEncoder._encode`) |
| `mm:enc:embedding_transfer` | Encode | Embedding handoff to downstream worker |
| `mm:nixl:begin_read` | PD (agg) / Prefill | Begin NIXL read operation for embeddings |
| `mm:nixl:wait_completion` | PD (agg) / Prefill | Wait for NIXL embedding transfer completion |
| `mm:pd:generate` | Aggregated worker / Decode worker (`MultimodalWorkerHandler`) | Full worker-side request lifetime |
| `mm:pd:generate_agg` | PD (agg) | Aggregated generation path |
| `mm:pd:load_multimodal` | PD (agg) | Build multimodal items from transferred embeddings |
| `mm:pd:generate_disagg` | Decode worker (disagg entrypoint) | Disaggregated generation path |
| `mm:prefill:bootstrap` | Prefill (disagg) | Bootstrap coordination path before returning `{bootstrap_host, bootstrap_port, bootstrap_room}` |
| `mm:prefill:load_multimodal` | Prefill (disagg) | Build multimodal items from transferred embeddings in the prefill worker |
| `mm:prefill:engine_async_generate` | Prefill (disagg) | SGLang prefill engine invocation (`engine.async_generate`) |
| `mm:pd:ttft` | Aggregated worker / Decode worker (`MultimodalWorkerHandler`) | Worker-entry TTFT: from request arrival at this worker to first output token (excludes client->frontend->worker network transit) |
| `mm:dec:first_token` | Aggregated worker / Decode worker (`MultimodalWorkerHandler`) | Decode-stage first-token range (starts when decode stream is launched; not worker-entry TTFT) |

## Known Limitations

- **No Data URL support** - Only HTTP/HTTPS URLs supported; `data:image/...` base64 URLs not supported
- **No pre-computed embeddings** - Cannot use `.pt`, `.pth`, `.bin` embedding files; vision encoder runs for every request
- **No audio support** - No audio encoder implementation
- **Only Processor registers with Dynamo** - Workers are internal components, frontend routes to Processor only
- **Disaggregated routing** - Decode Worker is the entry point (calls Prefill), cannot route directly to Prefill workers
- **Limited model generalization** - Token expansion logic is model-specific; adding new models may require implementation updates

## Supported Models

SGLang multimodal **only supports image-based vision-language models**:

- **Qwen2-VL** / **Qwen2.5-VL** - `Qwen/Qwen2.5-VL-7B-Instruct`
- **Qwen3-VL** - `Qwen/Qwen3-VL-30B-A3B-Instruct`
- Models supported by SGLang's MMEncoder

## Key Files

| File | Description |
|------|-------------|
| `components/src/dynamo/sglang/main.py` | Component initialization, Encode Worker registers |
| `components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py` | Frontend-facing: vision encoding, embeddings generation (receives pre-tokenized input) |
| `components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py` | PD/Prefill/Decode workers, NIXL read |
| `components/src/dynamo/sglang/protocol.py` | Request/response data structures |
| `components/src/dynamo/sglang/register.py` | Registration logic (called for Encode Worker) |
