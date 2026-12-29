---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Multimodal
subtitle: Serve image, video, and audio inputs with any engine; Dynamo adds media decoding, encoder workers, and multimodal KV routing around it
---

Multimodal inputs follow the same path as text through Dynamo: the frontend accepts them in the OpenAI-compatible API, the router places the request, and the engine runs the model. Dynamo adds the parts around the engine: decoding media in the frontend, running the vision encoder as its own worker so it scales apart from the language model, and routing on image and video content so repeated media hits a warm KV cache.

Each section below has a tab per engine; pick yours. vLLM-Omni pipelines, which split a model's stages across workers, are in [vLLM-Omni Disaggregated Serving](vllm/vllm-omni-disaggregated-serving.md). Feature combinations per engine are in [Feature Support](../../../../reference/general/compatibility.mdx#feature-support).

## Support Matrix

<Tabs>
<Tab title="vLLM">

This page describes multimodal inference with the Dynamo vLLM backend.

<Warning>
**Security Requirement**: All multimodal workers require the
`--enable-multimodal` flag to be explicitly set at startup. This prevents
unintended processing of multimodal data from untrusted sources. Media requests
are rejected when the flag is absent, and workers configured with a multimodal
role fail at startup. This flag is analogous to `--enable-mm-embeds` in vLLM
serve but also extends it to all multimodal content (URL, embeddings, and
base64 data).
</Warning>

<Note>
Embedding workers are the exception. A vLLM `--embedding-worker` accepts
image, video, and audio in chat-style `messages` without
`--enable-multimodal`, and cannot be combined with it. See
[Embedding](../../../../reference/backends/vllm-configuration.mdx#embedding).
</Note>

| Modality | Aggregated | P/D | Separate encode worker |
| --- | --- | --- | --- |
| **Image** | Yes | Yes | Yes |
| **Video** | Yes; codec support depends on the decode path below | Yes, with backend decoding | Processed by the language-model worker |
| **Audio** | Yes | Yes, with decode reload | Not routed to the separate encoder |

<Info>
Video codec support depends on where decoding runs:

- **Backend decoding:** shipped CUDA images use NVDEC for H.264 and H.265.
  This requires a GPU with a video decode engine and the container's `video`
  driver capability. See [Video Decode GPU Requirements](../../../../use-cases/video-understanding/video-decoding.md).
- **Rust frontend decoding:** aggregated workers with `--frontend-decoding`
  can receive VP8/VP9 frames decoded on the CPU by the in-tree FFmpeg.
  The shipped FFmpeg build does not decode H.264, H.265, or AV1. Installing
  Python decoder packages does not extend this path; additional codecs require
  a different FFmpeg build.

**Backend software decoding** can support additional codecs without rebuilding
Dynamo. Explicitly install the backend's Python decoder packages using
[Additional Media Decoders](../../../../use-cases/image-understanding/additional-media-decoders.md).
The installer extends backend decoding only, not Rust frontend decoding.
These paths depend on the deployed image and configuration; an older pinned
image may not provide the frontend decoder. Local `file://` reads additionally
require `DYN_MM_LOCAL_PATH`.
</Info>

### Supported URL Formats

| Format         | Example                              | Description                |
| -------------- | ------------------------------------ | -------------------------- |
| **HTTP/HTTPS** | `https://example.com/image.jpg`      | Remote media files         |
| **Data URL**   | `data:image/jpeg;base64,/9j/4AAQ...` | Base64-encoded inline data |

<Note>
Inline `data:` media is forwarded once on the request plane in `multi_modal_data`.
The frontend strips the inline payload from `extra_args.messages` so the worker
frame is not doubled. A serialized frame that still exceeds
`DYN_TCP_MAX_MESSAGE_SIZE` (32 MiB by default) returns HTTP 400. See
[Frontend Configuration](../../../../reference/components/frontend-configuration.mdx).
</Note>

<Note>
Media URLs are validated against a default-deny policy. `https://` and `data:` sources
pass; plain `http://` and hostnames that resolve to private or loopback addresses are
refused. Two settings change this:

- `DYN_MM_ALLOW_INTERNAL=1`, on the worker that loads the media, allows `http://` and
  internal hosts.
- `DYN_MM_ALLOW_REMOTE_URLS=0`, on the frontend and the workers, refuses every remote
  media URL and takes precedence over `DYN_MM_ALLOW_INTERNAL`. See
  [Runtime Configuration](../../../../reference/components/runtime-configuration.mdx#multimodal-and-media-output).
</Note>

</Tab>
<Tab title="SGLang">

This document provides a comprehensive guide for multimodal inference using SGLang backend in Dynamo. SGLang multimodal supports native **EPD** and **EP/D** flows where the SGLang engine performs media encoding, plus explicit encode-worker **E/PD** and **E/P/D** flows with NIXL (RDMA) for zero-copy tensor transfer.

| Modality | Input Format | Aggregated | Disaggregated | Notes |
|----------|--------------|------------|---------------|-------|
| **Image** | HTTP/HTTPS URL | Yes | Yes | Vision encoder generates embeddings |
| **Image** | Data URL (Base64) | No | No |  |
| **Video** | HTTP/HTTPS, `file://`, `data:` | Yes, VP8/VP9 on CUDA for Qwen3-VL and Qwen3.5 | Yes, H.264/H.265 for Qwen2-family only | Aggregated video requires `--frontend-decoding`; disaggregated video requires the encode worker |
| **Audio** | HTTP/HTTPS URL | No | No | Not supported in SGLang backend |

<Info>
SGLang has two video-input paths with different codec and model support.

- Aggregated Qwen3-VL and Qwen3.5 workers on CUDA support VP8 and VP9 with
  `--frontend-decoding`. Dynamo's Rust frontend decodes and transfers the
  sampled frames; SGLang still runs model-specific preprocessing and vision
  encoding. The multimodal router launcher uses this path for video-aware KV
  routing on [compatible SGLang builds](#wide-token-sglang-builds).
- Disaggregated Qwen2-family deployments support H.264 and H.265 through the
  frontend-facing `--disaggregation-mode encode` worker. NVDEC performs the
  decode before the vision encoder produces embeddings.

The shipped SGLang image does not provide an AV1 input decoder. SGLang XPU
images also omit the frontend FFmpeg decoder, so the aggregated VP8/VP9 path
is CUDA-only.

NVDEC requires a GPU with a video decode engine and a container granted the
`video` driver capability - see
[Video Decode GPU Requirements](../../../../use-cases/video-understanding/video-decoding.md).
`file://` sources additionally require `DYN_MM_LOCAL_PATH` to permit local reads.
</Info>

### Supported URL Formats

| Format | Example | Description |
|--------|---------|-------------|
| **HTTP/HTTPS** | `https://example.com/image.jpg` | Remote media files |
| **file://** | `file:///tmp/test.mp4` | Local files accessible to the backend |

<Note>
Media URLs are validated against a default-deny policy. `https://` and `data:` sources
pass; plain `http://` and hostnames that resolve to private or loopback addresses are
refused. Two settings change this:

- `DYN_MM_ALLOW_INTERNAL=1`, on the worker that loads the media, allows `http://` and
  internal hosts.
- `DYN_MM_ALLOW_REMOTE_URLS=0`, on the frontend and the workers, refuses every remote
  media URL and takes precedence over `DYN_MM_ALLOW_INTERNAL`. See
  [Runtime Configuration](../../../../reference/components/runtime-configuration.mdx#multimodal-and-media-output).
</Note>

</Tab>
<Tab title="TensorRT-LLM">

This document provides a comprehensive guide for multimodal inference using TensorRT-LLM backend in Dynamo.

You can provide multimodal inputs in the following ways:

- By sending image URLs
- By sending audio URLs
- By sending base64-encoded audio with `input_audio`
- By providing paths to pre-computed embedding files

> **Note:** You should provide **either image URLs or embedding file paths** in a single request.

| Modality | Input Format | Aggregated | Disaggregated | Notes |
|----------|--------------|------------|---------------|-------|
| **Image** | HTTP/HTTPS URL | Yes | Yes | Full support for all image models |
| **Image** | Pre-computed Embeddings (.safetensors) | Yes | Yes | Direct embedding files |
| **Video** | HTTP/HTTPS URL | Yes | Yes | Decoded per request; H.264/H.265 on NVDEC, other codecs via the TensorRT-LLM loader |
| **Audio** | `audio_url` (HTTPS or base64 data URL), `input_audio` (base64 WAV/MP3) | Yes | Not validated | Requires a model with audio support in TensorRT-LLM. separate encoder workers are not supported |

### Supported URL Formats

| Format | Example | Description |
|--------|---------|-------------|
| **HTTP/HTTPS** | `https://example.com/image.jpg` | Remote media files |
| **Pre-computed Embeddings** | `/path/to/embedding.safetensors` | Local embedding files (.safetensors only) |

<Note>
Media URLs are validated against a default-deny policy. `https://` and `data:` sources
pass; plain `http://` and hostnames that resolve to private or loopback addresses are
refused. Two settings change this:

- `DYN_MM_ALLOW_INTERNAL=1`, on the worker that loads the media, allows `http://` and
  internal hosts.
- `DYN_MM_ALLOW_REMOTE_URLS=0`, on the frontend and the workers, refuses every remote
  media URL and takes precedence over `DYN_MM_ALLOW_INTERNAL`. See
  [Runtime Configuration](../../../../reference/components/runtime-configuration.mdx#multimodal-and-media-output).
</Note>

</Tab>
</Tabs>

## Deployment Patterns

<Tabs>
<Tab title="vLLM">

The main multimodal vLLM launchers in this repo are:

| Pattern | Device | Launch script | Best for |
| --- | --- | --- | --- |
| Aggregated | CUDA | `agg_multimodal.sh` | Simplest image/video serving from one worker |
| Aggregated | XPU | `xpu/agg_multimodal_xpu.sh` | Image/video serving on XPU devices |
| P/D | CUDA | `disagg_multimodal_p_d.sh` | Prefill/decode separation without a dedicated encoder |
| E/PD (Encode + PD) | CUDA | `disagg_multimodal_e_pd.sh` | Separate encoder and embedding-cache workflows |
| E/P/D (Full Disaggregation) | CUDA | `disagg_multimodal_epd.sh` | Separate encode, prefill, and decode workers |
| Aggregated ASR | CUDA | `agg_asr.sh` | Speech recognition with Qwen3-ASR; see [Speech Recognition (ASR)](#speech-recognition-asr) |
| Aggregated streaming ASR | CUDA | `agg_asr_realtime.sh` | Streaming transcription with Qwen3-ASR over `/v1/realtime`; see [Streaming Transcription](#streaming-transcription) |

### Custom Vision Encoders

The aggregated vLLM worker can load an author-provided vision tower in process, batch images across concurrent requests, and adapt the ordered results into decoder-compatible prompt input. See [Custom Vision Encoders](../../../../use-cases/image-understanding/custom-vision-encoders.md) for the backend contract, launch instructions, batch sizing guidance, and current limitations.

</Tab>
<Tab title="SGLang">

SGLang supports EPD, EP/D, E/PD, and E/P/D patterns. See [Multimodal Model Serving](../../../../use-cases/image-understanding/vlm-performance-optimization.md) for detailed explanations.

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

<Warning>
`--dedicated-mm-encoder` is intentionally explicit. Do not infer the internal E/PD or E/P/D worker path from `--enable-multimodal --disaggregation-mode prefill/decode`. Native EP/D or P/D uses those same two disaggregation modes, but it stays on the normal SGLang handlers: prefill processes raw image/video inputs to build vision context, while decode reprocesses the same raw media metadata so token layout matches the transferred KV cache. If the dedicated encoder flag is removed or made implicit, native disaggregated deployments can register only internal topology workers and lose the public OpenAI chat/completions surface.

In SGLang E/P/D, keep this flag on both the decode and prefill workers. This differs from vLLM: SGLang's encode worker delegates generation to `backend.generate`, which is the decode worker, and that decode worker forwards the precomputed multimodal payload to prefill. With this flag, the internal workers consume transferred embeddings instead of raw image/video URLs, avoiding the duplicate raw-media preprocessing used by native EP/D or P/D.
</Warning>

### SGLang-Specific Characteristics

- **Vision Encoder in Python**: SGLang runs model-specific vision encoding after the frontend or worker decodes the media
- **Token Expansion**: Single `<|image_pad|>` token replaced with N tokens based on embedding shape
- **NIXL Transfer**: Embeddings transferred from Encoder → PD Worker using NIXL
- **Optional Rust Frontend Decode**: `--frontend-decoding` moves media fetch and decode to the Rust frontend while retaining SGLang preprocessing and vision encoding

</Tab>
<Tab title="TensorRT-LLM">

TRT-LLM supports aggregated and traditional disaggregated patterns. See [Multimodal Model Serving](../../../../use-cases/image-understanding/vlm-performance-optimization.md) for detailed explanations.

| Pattern | Supported | Launch Script | Notes |
|---------|-----------|---------------|-------|
| Aggregated | ✅ | `agg.sh` | Easiest setup, single worker |
| EP/D (Traditional Disaggregated) | ✅ | `disagg_multimodal.sh` | Prefill handles encoding, 2 workers |
| E/P/D (Full - Image URLs) | ✅ | `epd_multimodal_image_and_embeddings.sh` | Standalone encoder with `MultimodalEncoder`, 3 workers |
| E/P/D (Full - Pre-computed Embeddings) | ✅ | `epd_multimodal_image_and_embeddings.sh` | Standalone encoder with NIXL transfer, 3 workers |
| E/P/D (Large Models) | ✅ | `epd_disagg.sh` | For Llama-4 Scout/Maverick, multi-node |

### Component Flags

| Component | Flag | Purpose |
|-----------|------|---------|
| Worker | `--modality multimodal` | Complete pipeline (aggregated) |
| Prefill Worker | `--disaggregation-mode prefill` | Image processing + Prefill (multimodal tokenization happens here) |
| Decode Worker | `--disaggregation-mode decode` | Decode only |
| Encode Worker | `--disaggregation-mode encode` | Image encoding (E/P/D flow) |

</Tab>
</Tabs>

## Multimodal KV Routing

<Tabs>
<Tab title="vLLM">

vLLM supports two multimodal KV-routing paths. Both give the router and vLLM the same media identity so requests can be placed on workers that already cache the image or video's KV blocks.

Video inference, backend prefix-cache reuse, and media-aware worker selection are
separate capabilities. A successful video response or a backend cache hit does not
prove that video identity influenced routing. Exact video affinity also requires
KV-aware routing, matching worker KV events, and an eligible request on one of
the paths below.

### Choose a Routing Path

| Consideration | Default Rust Frontend | Python Chat Processor |
|---------------|-----------------------|-----------------------|
| Frontend work | Hashes media and calculates the routing token layout; exact video routing also samples and decodes the video | Runs vLLM's full Hugging Face multimodal processor |
| Worker work | Processes the original multimodal input | Consumes processed `mm_kwargs` when transfer succeeds |
| Model coverage | The model families listed in [Multimodal KV Routing](../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md#support-matrix) | Models supported by vLLM's multimodal processor |
| Data sent to worker | Original image reference or frontend-decoded media, plus modality-grouped hashes | Processed inputs over shared memory or NIXL, with media fallback when available |
| Best fit | Lowest frontend overhead for a supported model | Broader model coverage or centralized preprocessing |

Start with the default path when the Rust frontend supports the model. It avoids running the full Hugging Face processor in the frontend and does not require a processed-input transfer channel.

Use the Python chat processor when the Rust frontend does not support the model, when processor behavior must exactly match vLLM, or when moving preprocessing off workers is worth the added frontend CPU, memory, and transfer cost. Use shared memory for same-node deployments and NIXL for cross-node deployments.

### Default Rust Frontend

The default path keeps multimodal processing on the worker:

1. The frontend computes an `mm_hash` for each supported media object.
2. A model-specific processor specification resolves the media placeholder and calculates its expanded token layout.
3. The frontend expands the placeholder in a routing-only token view and builds per-block multimodal metadata.
4. The KV router credits that overlap in its combined prefill-and-decode cost and selects the lowest-cost eligible worker.
5. The frontend forwards image hashes through `mm_hashes` and grouped image/video hashes through `mm_hashes_by_modality`. The worker passes them to vLLM as `multi_modal_uuids`.

By default, the frontend hashes the exact full URI: the complete `data:` URI string or the HTTP URL including its query string. Set `--frontend-decoding` on the worker to register frontend media decoding and use decoded image content as the hash input. Content-addressed hashing lets different URLs for identical image bytes share a routing key.

Exact video routing on this path requires `--frontend-decoding`. The frontend hashes sampled RGB frames and their model-visible metadata, then uses a model adapter to reproduce the worker's prompt expansion. Supported adapters cover Qwen3-VL, Qwen3.5, and Nemotron 3 Nano Omni. See [Multimodal KV Routing](../../../../use-cases/video-understanding/exact-video-kv-routing.md#video-identity-and-token-layout) for setup, verification, and fallback behavior.

Launch the default path:

```bash
cd $DYNAMO_HOME
bash examples/backends/vllm/launch/agg_multimodal_router.sh
```

Key settings:

| Variable | Default | Purpose |
|----------|---------|---------|
| `MODEL` | `Qwen/Qwen3-VL-2B-Instruct` | Model to serve |
| `NUM_WORKERS` | `2` | Number of backend workers |
| `BLOCK_SIZE` | `16` | Shared frontend and worker KV block size |
| `GPU_MEMORY_UTILIZATION` | `0.20` | Per-worker GPU memory fraction |
| `VLLM_EXTRA_ARGS` | unset | Additional worker flags; set `--frontend-decoding` for content-addressed image hashes and exact video routing |

### Python Chat Processor

Use the Python path when the model is supported by vLLM but not by the Rust frontend, or when the frontend should preprocess media:

```bash
cd $DYNAMO_HOME
bash examples/backends/vllm/launch/agg_multimodal_router_chat_processor.sh
```

This launcher sets `--dyn-chat-processor vllm`. The frontend runs vLLM's Hugging Face processor, extracts hashes and expanded multimodal inputs for images and videos, builds routing metadata, and transfers processed `mm_kwargs` to the selected worker. This path supports models handled by vLLM's multimodal processor.

`DYNAMO_MM_TRANSFER` selects the transfer mechanism:

- `shm` (default) uses shared memory for same-node frontend and worker deployments. The frontend and worker must share `/dev/shm`, as processes on one host do. Separate Kubernetes pods do not share it even on the same node; when the worker cannot read the segment, it serves the request without its media.
- `nixl` uses NIXL for cross-node transfer.
- `DYNAMO_DISABLE_NIXL_MM=1` disables processed-input transfer and makes the worker process the original media.

If a client supplies opaque multimodal UUIDs, Dynamo cannot derive a matching content hash. Those requests use text-prefix routing.

For the user-facing workflow, see [Multimodal KV Routing](../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md).

</Tab>
<Tab title="SGLang">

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

Python SGLang workers detect the wide format automatically. A standalone indexer or selection service receiving engine events directly must set `engine_owned_mm_identity: true` in the [indexer source registration](../router/standalone-indexer.md#multimodal-event-sources) or [selector worker record](../router/standalone-selection.md#worker-registration). This boolean defaults to `false` for legacy sources. It enables exclusion of wide-format media tokens; routing-label translation additionally requires `mm_request_cache_scope`, described below. Without it, values that do not fit in 32 bits are still excluded, but smaller values in SGLang's new multimodal range cannot be distinguished from legacy routing tokens.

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

The [SGLang sidecar](../../concepts/system-architecture/sidecar-backends.mdx) cannot inspect the engine build and leaves the flag disabled. It excludes values that do not fit in 32 bits, but does not provide the full multimodal exclusion behavior above or routing-label translation. Media-aware routing on wide-token builds is not supported through the sidecar.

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

For the user-facing workflow, see [Multimodal KV Routing](../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md).

</Tab>
<Tab title="TensorRT-LLM">

TensorRT-LLM multimodal KV routing uses the Rust frontend to give the router and worker the same image identity:

1. The frontend computes an `mm_hash` for each image.
2. It represents the image identity as hash-derived pad-value tokens in the routing view.
3. The KV router credits that overlap in its combined prefill-and-decode cost and selects the lowest-cost eligible worker.
4. The frontend forwards each hash as `multi_modal_uuids`.
5. The worker associates the UUID with the matching image-token run in its KV events.

For HTTP inputs, routing identity is based on the exact full image URL, including the query string, by default. Set `--frontend-decoding` to hash decoded image content when different URLs can refer to identical images.

Workers must enable KV event publishing and block reuse. The provided launcher configures `--publish-kv-events`, `enable_block_reuse: true`, and a KV-routing frontend:

```bash
cd $DYNAMO_HOME
bash examples/backends/trtllm/launch/agg_multimodal_router.sh
```

Key settings include:

| Variable | Purpose |
|----------|---------|
| `MODEL_PATH` | Model checkpoint to serve |
| `SERVED_MODEL_NAME` | Model name exposed by the endpoint |
| `AGG_ENGINE_ARGS` | TensorRT-LLM engine configuration, including block reuse |
| `BLOCK_SIZE` | Shared worker and frontend KV block size |
| `DYN_HTTP_PORT` | Frontend HTTP port |
| `DYN_SYSTEM_PORT` | Dynamo runtime port |

The routing path supports Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Kimi K2.5, and Kimi K2.6 model families. Other models fall back to text-prefix routing.

Current limitations:

- Use direct KV event publishing; consolidated multimodal KV events are not supported.
- Requests that mix image URLs and precomputed `.safetensors` embeddings skip multimodal-aware routing.
- The worker and frontend must use matching block sizes.

For the user-facing workflow, see [Multimodal KV Routing](../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md).

</Tab>
</Tabs>

## Launch

<Tabs>
<Tab title="vLLM">

### Image/Video Serving

Dynamo supports multimodal image and video requests for Vision Language Models (VLMs). `Qwen/Qwen3-VL-2B-Instruct` is a good example because the same model can handle both `image_url` and `video_url` requests through the standard OpenAI chat endpoint.

The vLLM worker pastes a transparent image on a white background, as vLLM does. A separate encode worker and the Python chat processor do the same. A request can choose another colour, as in vLLM, with `"media_io_kwargs": {"image": {"rgba_background_color": [255, 0, 0]}}`. With a separate encode worker, the vLLM worker then loads that image itself. With `--frontend-decoding`, the frontend rejects the option with a 400 when the request has a media URL, including a `data:` URL, and ignores it when the request's only media are UUID-only images. vLLM then uses the cached image.

#### Aggregated Serving

Use the single-worker aggregated launcher for the simplest image/video setup:

```bash
cd $DYNAMO_HOME/examples/backends/vllm

# GPU deployment
bash launch/agg_multimodal.sh --model Qwen/Qwen3-VL-2B-Instruct

# XPU deployment
bash launch/xpu/agg_multimodal_xpu.sh --model Qwen/Qwen3-VL-2B-Instruct
```

**Image request:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
      "model": "Qwen/Qwen3-VL-2B-Instruct",
      "messages": [
        {
          "role": "user",
          "content": [
            {
              "type": "text",
              "text": "What is in this image?"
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
      "max_tokens": 64,
      "temperature": 0.0,
      "stream": false
    }'
```

**Video request:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
      "model": "Qwen/Qwen3-VL-2B-Instruct",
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
                "url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/draw.mp4"
              }
            }
          ]
        }
      ],
      "max_tokens": 64,
      "stream": false
    }' | jq
```

#### Reuse vLLM multimodal processor cache entries

vLLM can cache processed multimodal inputs under a client-provided opaque UUID.
Dynamo forwards UUIDs with URL-backed image, video, and audio inputs.
The extension is specific to vLLM; it is not part of the OpenAI Chat Completions
API and is not supported by Dynamo's other backends. Dynamo's SGLang and
TensorRT-LLM backends reject cache UUIDs rather than silently ignoring them.

To enable the cache, pass a nonzero `--mm-processor-cache-gb` value to the vLLM
worker.

For an aggregated worker, enable Dynamo's CPU embedding cache alongside the
vLLM processor cache:

```bash
bash launch/agg_multimodal.sh --model Qwen/Qwen3-VL-2B-Instruct \
  --mm-processor-cache-gb 4 \
  --multimodal-embedding-cache-capacity-gb 1
```

The caches store different data. The vLLM processor cache retains the processed
media metadata required to resolve a UUID-only request. Dynamo's embedding cache
retains encoder output and can restore it after eviction from vLLM's GPU encoder
cache. Keep both caches enabled; the embedding cache alone cannot reconstruct a
UUID-only input. Both caches are local to one vLLM engine, so the fill and reuse
requests must reach the same aggregated worker.

With the Python vLLM chat processor, requests that include client UUIDs defer
multimodal processing to the worker so the same local vLLM cache handles both
population and reuse. With the default Rust frontend, URL-backed media can still
be decoded by the frontend when frontend decoding is enabled; Dynamo forwards
the aligned UUIDs with the decoded media. UUID-only image slots reach the vLLM
worker for cache resolution.

Populate an entry by adding `uuid` beside the media field:

```json
{
  "type": "image_url",
  "image_url": {
    "url": "https://example.com/image.png"
  },
  "uuid": "catalog-image-42"
}
```

The same shape works for video and audio. For example, a video URL with a UUID
provides a stable identity for the corresponding vLLM cache entry:

```json
{
  "type": "video_url",
  "video_url": {
    "url": "https://example.com/video.mp4"
  },
  "uuid": "catalog-video-42"
}
```

Reuse that entry in a later request by setting the media field to `null` and
sending the same top-level UUID:

```json
{
  "type": "image_url",
  "image_url": null,
  "uuid": "catalog-image-42"
}
```

UUID-only cache reuse is currently limited to images in Dynamo. Audio and video
parts must include a URL even when they also provide a UUID.

UUIDs are opaque nonempty strings and must use the top-level field shown above.
A UUID-only request fails on a cache miss because it has no image to process.
The error asks the client to resend the request with the image URL or inline
image data and the same UUID.

Cache entries are local to each worker:

- Every worker that processes the image needs its own entry. In disaggregated
  serving, both prefill and decode look up the image. Qwen-VL models using
  Dynamo's embedding handoff are the exception: only prefill looks up the image,
  and decode reuses prefill's image embeddings.
- Resending the image can populate the workers that handle that request, not
  other replicas.
- Eviction, a worker restart, or routing to different workers can require
  another resend.

A cache miss on a request that includes the URL is handled automatically: the
worker fetches the image if needed, without a client resend.

Dynamo also rejects a media content part that has neither a URL nor a UUID.

When KV-aware routing is enabled, requests with client UUIDs use text-prefix
routing. Dynamo cannot convert an opaque client key into its content-derived
multimodal routing hash without risking different cache identities at the
router and worker.

#### P/D Serving

Use the P/D launcher to separate prefill and decode without deploying a
dedicated multimodal encoder.

In `--single-gpu` mode, each worker defaults to the first entry of `CUDA_VISIBLE_DEVICES`. Set it to the assigned GPU, for example `CUDA_VISIBLE_DEVICES=1`. Explicit `DYN_PREFILL_WORKER_GPU` and `DYN_DECODE_WORKER_GPU` values take precedence for their respective workers. If any worker needs the inherited default, an unset or empty first entry is an error.

```bash
cd $DYNAMO_HOME/examples/backends/vllm

# Multi-GPU deployment
bash launch/disagg_multimodal_p_d.sh --model Qwen/Qwen3-VL-2B-Instruct

# Single-GPU (functional testing with small models; select GPU 0 explicitly)
CUDA_VISIBLE_DEVICES=0 bash launch/disagg_multimodal_p_d.sh --model Qwen/Qwen3-VL-2B-Instruct --single-gpu
```

For Qwen-VL images, prefill sends grid and embedding-shape metadata so decode
can construct schema-valid placeholder embeddings and initialize mRoPE. Other
model families use the expanded prompt token IDs produced during prefill.

<Warning>
The P/D handoff does not carry video embeddings. Video and audio inputs are
loaded again on the decode worker. This preserves current behavior but adds
media download and processing work. Mixed image-and-video P/D requests retain
the same model-specific limitations as the aggregated vLLM path.
</Warning>

#### E/PD Serving (Encode + PD)

Use `disagg_multimodal_e_pd.sh` when you want a separate encode worker and a combined prefill/decode worker. This path is primarily useful for image-centric workloads and embedding-cache experiments.

In `--single-gpu` mode, each worker defaults to the first entry of `CUDA_VISIBLE_DEVICES`. Set it to the assigned GPU, for example `CUDA_VISIBLE_DEVICES=1`. Explicit `DYN_ENCODE_WORKER_GPU` and `DYN_PD_WORKER_GPU` values take precedence for their respective workers. If any worker needs the inherited default, an unset or empty first entry is an error.

<Warning>
When a separate encode worker is deployed with the current vLLM path, only `image_url` inputs are routed to it. `video_url` inputs are still processed on the combined PD worker.
</Warning>

```bash
cd $DYNAMO_HOME/examples/backends/vllm

# Multi-GPU deployment
bash launch/disagg_multimodal_e_pd.sh --model Qwen/Qwen3-VL-2B-Instruct

# Single-GPU (functional testing with small models; select GPU 0 explicitly)
CUDA_VISIBLE_DEVICES=0 bash launch/disagg_multimodal_e_pd.sh --model Qwen/Qwen3-VL-2B-Instruct --single-gpu

```

#### E/P/D Serving (Full Disaggregation)

Use `disagg_multimodal_epd.sh` when you want separate encode, prefill, and decode workers for multimodal workloads.

In `--single-gpu` mode, each worker defaults to the first entry of `CUDA_VISIBLE_DEVICES`. Set it to the assigned GPU, for example `CUDA_VISIBLE_DEVICES=1`. Explicit `DYN_ENCODE_WORKER_GPU`, `DYN_PREFILL_WORKER_GPU`, and `DYN_DECODE_WORKER_GPU` values take precedence for their respective workers. If any worker needs the inherited default, an unset or empty first entry is an error.

<Warning>
In the current vLLM implementation, the separate encode worker is only used for `image_url` inputs. `video_url` inputs are still processed on the prefill worker, not on the encode worker.
</Warning>

```bash
cd $DYNAMO_HOME/examples/backends/vllm

# Multi-GPU deployment
bash launch/disagg_multimodal_epd.sh --model Qwen/Qwen3-VL-2B-Instruct

# Single-GPU (functional testing with small models; select GPU 0 explicitly)
CUDA_VISIBLE_DEVICES=0 bash launch/disagg_multimodal_epd.sh --model Qwen/Qwen3-VL-2B-Instruct --single-gpu
```

### Audio Serving

Dynamo supports `audio_url` requests for audio-capable models. Audio is loaded via vLLM's `AudioMediaIO` at native sample rate, and vLLM resamples it to the rate the model's feature extractor expects before extracting features. Omni models can handle `image_url`, `video_url`, and `audio_url` in the same request.

<Tip>
Resampling needs PyAV, which the Dynamo runtime images do not ship. To accept audio at a rate other than the model's, see [Audio Sample Rates](#audio-sample-rates).
</Tip>

#### Aggregated Serving

Use the same aggregated multimodal launcher with an audio-capable model:

```bash
pip install 'vllm[audio]'  # installs librosa and other audio dependencies
cd $DYNAMO_HOME/examples/backends/vllm

# GPU deployment
bash launch/agg_multimodal.sh --model Qwen/Qwen3-Omni-30B-A3B-Instruct

# XPU deployment
DYN_CHAT_PROCESSOR=vllm \
  bash launch/xpu/agg_multimodal_xpu.sh --model Qwen/Qwen3-Omni-30B-A3B-Instruct
```

![A client sends a chat request with an audio_url content part to the frontend. The frontend tokenizes the text and forwards the request with the audio_url to the vLLM backend worker. The worker loads the audio with vLLM's AudioMediaIO, resamples it to the model's rate, extracts features and generates. The token stream returns through the frontend to the client.](../../../../../assets/img/vllm-audio.svg)

**Audio request:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
      "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
      "messages": [
        {
          "role": "user",
          "content": [
            {
              "type": "text",
              "text": "What sound is this?"
            },
            {
              "type": "audio_url",
              "audio_url": {
                "url": "https://raw.githubusercontent.com/yuekaizhang/Triton-ASR-Client/main/datasets/mini_en/wav/1221-135766-0002.wav"
              }
            }
          ]
        }
      ],
      "max_tokens": 100,
      "stream": false
    }' | jq
```

#### Speech Recognition (ASR)

Qwen3-ASR checkpoints such as `Qwen/Qwen3-ASR-1.7B` and `Qwen/Qwen3-ASR-0.6B` transcribe speech sent as an `audio_url` content part to `/v1/chat/completions`. These checkpoints ship `vocab.json` and `merges.txt` but no `tokenizer.json`, which the default Rust frontend needs, so run the frontend with the [Python chat processor](#python-chat-processor) (`--dyn-chat-processor vllm`). The `agg_asr.sh` launcher does this and serves `Qwen/Qwen3-ASR-1.7B` by default:

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/agg_asr.sh
```

Pass `--model Qwen/Qwen3-ASR-0.6B` to serve the smaller checkpoint. The launcher passes any other arguments to the worker.

`Qwen/Qwen3-ASR-1.7B-hf`, the Hugging Face Transformers-format checkpoint, ships a `tokenizer.json` and also runs behind the default Rust frontend, which forwards the audio to the worker:

```bash
DYN_CHAT_PROCESSOR=dynamo bash launch/agg_asr.sh --model Qwen/Qwen3-ASR-1.7B-hf
```

**Transcription request:**

The request names the default checkpoint. If you serve another checkpoint, such as `Qwen/Qwen3-ASR-0.6B` or `Qwen/Qwen3-ASR-1.7B-hf`, set `model` to that checkpoint's name.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
      "model": "Qwen/Qwen3-ASR-1.7B",
      "messages": [
        {
          "role": "user",
          "content": [
            {
              "type": "audio_url",
              "audio_url": {
                "url": "https://raw.githubusercontent.com/yuekaizhang/Triton-ASR-Client/main/datasets/mini_en/wav/1221-135766-0002.wav"
              }
            }
          ]
        }
      ],
      "max_tokens": 256
    }' | jq -r '.choices[0].message.content'
```

The response names the detected language before an `<asr_text>` tag, followed by the transcript:

```text
language English<asr_text>Yet these thoughts affected Hester Prynne less with hope than apprehension.
```

Strip the text up to and including `<asr_text>` to keep only the transcript. With `"stream": true`, the prefix arrives in the first chunks.

Dynamo serves `POST /v1/audio/transcriptions` through a dedicated vLLM worker started with `--transcription-worker` (see `launch/agg_transcription.sh`), which cannot be combined with `--enable-multimodal`. With the `--enable-multimodal` setup above, send audio through `/v1/chat/completions`. To stream audio through `/v1/realtime`, run a separate realtime worker as described in [Streaming Transcription](#streaming-transcription).

##### Audio Sample Rates

The Dynamo runtime images accept audio at the model's 16 kHz rate. Audio at any other rate fails with HTTP 500, and the frontend or worker log shows `ImportError: Please install vllm[audio] for audio support`, because vLLM resamples through PyAV, which the images do not ship. To accept other rates, run the bundled installer where the worker runs. With the Python chat processor, the frontend also resamples audio, so run it where the frontend runs too:

```bash
python -m dynamo.common.utils.install_media_decoders vllm
```

Alternatively, convert audio to 16 kHz before you send it. See [Additional Media Decoders](../../../../use-cases/image-understanding/additional-media-decoders.md) for what the installer changes.

##### Streaming Transcription

vLLM serves streaming transcription for Qwen3-ASR through its `Qwen3ASRRealtimeGeneration` architecture on `/v1/realtime`. The launcher does not pick an architecture from the model name, so select it with `--hf-overrides`. The realtime path does not tokenize in the frontend, so it runs with the default Rust frontend:

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/agg_asr_realtime.sh --model Qwen/Qwen3-ASR-1.7B \
  --hf-overrides '{"architectures":["Qwen3ASRRealtimeGeneration"]}'
```

Stream a sample clip from a second terminal:

```bash
cd $DYNAMO_HOME/examples/backends/vllm
python launch/realtime_audio_client.py --session-type transcription \
  --url ws://localhost:8000/v1/realtime --model Qwen/Qwen3-ASR-1.7B
```

The session accepts 24 kHz PCM16 input, which the worker resamples to 16 kHz with `scipy` (already included in the Dynamo vLLM runtime images).

Each time another 5 seconds of audio arrives, and once more after the commit, the worker transcribes all of the turn's audio so far. Each delta extends the transcript, so a clip shorter than 5 seconds gets its first delta only after the commit. The transcript starts with one `language <Language><asr_text>` prefix.

##### Kubernetes Deployment

To deploy transcription or streaming transcription as a DynamoGraphDeployment, see [Speech Recognition on Kubernetes](../../../../use-cases/speech/voice-pipelines.md#speech-recognition-on-kubernetes).

### LoRA Adapters on Multimodal Workers

Multimodal workers support dynamic loading and unloading of LoRA adapters at runtime via the management API. This enables serving fine-tuned multimodal models alongside the base model.

#### Loading a LoRA Adapter

Load an adapter on a running multimodal worker via the `load_lora` endpoint:

```bash
# For components workers (URI-based, requires DYN_LORA_ENABLED=true)
curl -X POST http://<worker-host>:<port>/load_lora \
  -H "Content-Type: application/json" \
  -d '{
    "lora_name": "my-vlm-adapter",
    "source": {"uri": "s3://my-bucket/adapters/my-vlm-adapter"}
  }'

# For example workers (path-based)
curl -X POST http://<worker-host>:<port>/load_lora \
  -H "Content-Type: application/json" \
  -d '{
    "lora_name": "my-vlm-adapter",
    "lora_path": "/path/to/adapter"
  }'
```

#### Sending Requests with a LoRA

Set the `model` field in the request to the LoRA adapter name:

```bash
curl -X POST http://<frontend-host>:<port>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-vlm-adapter",
    "messages": [
      {"role": "user", "content": [
        {"type": "text", "text": "Describe this image"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
      ]}
    ]
  }'
```

Requests without a LoRA name (or with the base model name) will use the base model.

#### Unloading a LoRA Adapter

```bash
curl -X POST http://<worker-host>:<port>/unload_lora \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "my-vlm-adapter"}'
```

#### Listing Loaded Adapters

```bash
curl -X POST http://<worker-host>:<port>/list_loras
```

#### Disaggregated Mode

In disaggregated (prefill/decode) deployments, the **same LoRA adapter must be loaded on both the prefill and decode workers**. The LoRA identity (`model` field) is automatically propagated from the prefill worker to the decode worker in the forwarded request.

```bash
# Load on prefill worker
curl -X POST http://<prefill-worker>/load_lora \
  -d '{"lora_name": "my-adapter", "source": {"uri": "s3://bucket/adapter"}}'

# Load on decode worker (same adapter)
curl -X POST http://<decode-worker>/load_lora \
  -d '{"lora_name": "my-adapter", "source": {"uri": "s3://bucket/adapter"}}'
```

If a LoRA is loaded on the prefill worker but not on the decode worker, the decode worker will fall back to the base model for that request.

</Tab>
<Tab title="SGLang">

### Use the Latest Release

We recommend using the latest stable release of dynamo to avoid breaking changes:

[![GitHub Release](https://img.shields.io/github/v/release/ai-dynamo/dynamo)](https://github.com/ai-dynamo/dynamo/releases/latest)

You can find the [latest release](https://github.com/ai-dynamo/dynamo/releases/latest) and check out the corresponding branch with:

```bash
git checkout $(git describe --tags $(git rev-list --tags --max-count=1))
```

### EPD Serving (Simple Aggregated)

#### Components

- worker: [DecodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py) handles encoding, prefilling, and decoding in a single process.

#### Workflow

The `DecodeWorkerHandler` receives multimodal requests with image/video URLs and passes them directly to SGLang's engine. SGLang's internal `mm_data_processor` handles image/video fetching, loading, encoding, and token expansion.

![The client sends an HTTP request to the frontend, which tokenizes it and passes the token IDs and media items to the SGLang worker. The SGLang engine inside the worker fetches and encodes the media, prefills and decodes, and the worker streams tokens back through the frontend to the client.](../../../../../assets/img/sglang-mm-agg.svg)

#### Launch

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

### EP/D or P/D Serving (No Separate Encode Worker)

#### Components

- workers:
  - [PrefillWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/llm/prefill_handler.py) receives raw multimodal metadata and lets SGLang perform media loading, encoding, token expansion, and KV production during prefill.
  - [DecodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py) receives matching multimodal metadata so token layout stays aligned with the transferred KV cache.

#### Workflow

The Rust frontend tokenizes the request and forwards image/video URLs as `multi_modal_data`. There is no encode worker. The prefill worker passes those URLs to SGLang's normal multimodal engine path, so the vision context is produced inside the prefill worker. The decode worker also passes the same URLs to SGLang so the tokenizer manager can reproduce the multimodal token layout while consuming KV cache from prefill.

This native EP/D or P/D path intentionally trades simplicity for duplicated raw-media preprocessing: both prefill and decode call SGLang with `image_data`/`video_data`, so SGLang's multimodal processor may fetch/load/preprocess the same media twice. Use the E/PD or E/P/D encode-worker topology when the deployment must preprocess media once and forward precomputed embeddings.

![The client sends an HTTP request to the frontend. The frontend's prefill router sends the token IDs, the media items, and bootstrap info to a prefill worker, where SGLang encodes the media and computes the KV cache. It sends the same token IDs, media items and bootstrap info to a decode worker, where SGLang processes the media again to match the token layout. The prefill worker writes the KV cache to the decode worker over NIXL, and the decode worker streams tokens back through the frontend.](../../../../../assets/img/sglang-mm-epd-native.svg)

#### Launch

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

### E/PD Serving (Encode Separate)

#### Components

- workers:
  - [MultimodalEncodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py) for image encoding and embeddings generation
  - [MultimodalWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py) for prefilling and decoding.

#### Workflow

The Rust frontend tokenizes the request and extracts image URLs into `multi_modal_data`. The `MultimodalEncodeWorker` receives the pre-tokenized request, downloads and encodes the image, and passes the embeddings to the MultimodalWorker. The request and its embedding metadata go to the worker over the Dynamo request plane, while the embeddings tensor is transferred via RDMA through the NIXL interface. The `MultimodalWorker` then prefills and decodes the prompt in the same engine, as in the [LLM aggregated serving](sglang/overview.md) example. Only the encode worker is registered to the Dynamo frontend as an available endpoint. The PD worker does NOT register - it is an internal component reached over the request plane.

![The client sends an HTTP request to the frontend, which sends it to the encode worker, the only worker registered with the frontend. The encode worker downloads and encodes the media, writes the embeddings to the PD worker over NIXL, and sends the request to the PD worker. The PD worker, which is not registered with the frontend, prefills and decodes in one engine and streams tokens back through the encode worker and the frontend.](../../../../../assets/img/sglang-mm-e-pd.svg)


#### Launch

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

### E/P/D Serving (Full Disaggregation)

#### Components

- workers:
  - [MultimodalEncodeWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py) for image encoding and embeddings generation
  - [MultimodalWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py) for decoding
  - [MultimodalPrefillWorkerHandler](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py) for prefilling

#### Workflow

In models like Qwen2.5-VL, embeddings are only required during the prefill stage. The Rust frontend tokenizes and extracts image URLs. The `MultimodalEncodeWorker` receives the pre-tokenized request, encodes images, and sends the request with the embeddings' NIXL metadata to the Decode Worker (the entry point for disaggregation). The Decode Worker gets bootstrap info from the Prefill Worker and forwards the request to it. Only the Prefill Worker reads the embeddings over NIXL; it processes them and forwards the KV cache back to the Decode Worker for token generation.

![The client sends an HTTP request to the frontend, which sends it to the encode worker. The encode worker encodes the media and sends the request to the decode worker. The decode worker sends the request to the prefill worker, which reads the embeddings from the encode worker over NIXL, prefills, and returns bootstrap info. The prefill worker writes the KV cache to the decode worker over NIXL. The decode worker streams tokens back through the encode worker and the frontend.](../../../../../assets/img/sglang-mm-e-p-d.svg)

#### Launch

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

</Tab>
<Tab title="TensorRT-LLM">

### Aggregated Serving

Quick steps to launch Llama-4 Maverick BF16 in aggregated mode:

```bash
cd $DYNAMO_HOME

export AGG_ENGINE_ARGS=./examples/backends/trtllm/engine_configs/llama4/multimodal/agg.yaml
export SERVED_MODEL_NAME="meta-llama/Llama-4-Maverick-17B-128E-Instruct"
export MODEL_PATH="meta-llama/Llama-4-Maverick-17B-128E-Instruct"
./examples/backends/trtllm/launch/agg.sh
```

**Client:**
```bash
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Describe the image"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint.png"
                    }
                }
            ]
        }
    ],
    "stream": false,
    "max_tokens": 160
}'
```

### Audio Input

For aggregated serving, use a model with audio support in TensorRT-LLM and enable
`--modality multimodal` or `--enable-multimodal`.

Each clip is limited to 256 MiB of decoded audio across all channels.
This limit is fixed and separate from the encoded-file limit controlled by
`--max-file-size-mb`.

#### Example Request

With `google/gemma-4-E2B-it` running, send an audio URL:

```bash
curl -sS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "google/gemma-4-E2B-it",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "Transcribe the attached speech exactly."},
        {"type": "audio_url", "audio_url": {
          "url": "https://raw.githubusercontent.com/yuekaizhang/Triton-ASR-Client/main/datasets/mini_en/wav/1221-135766-0002.wav"
        }}
      ]
    }],
    "temperature": 0,
    "max_tokens": 100
  }'
```

The `audio_url.url` field also accepts a base64 data URL, such as
`data:audio/wav;base64,...`.

For base64-encoded audio, replace the `audio_url` content part with `input_audio`.
Set `data` to the encoded file contents and `format` to `wav` or `mp3`:

```json
{
  "type": "input_audio",
  "input_audio": {"data": "<base64-encoded audio>", "format": "wav"}
}
```

Non-streaming requests with unsupported models, invalid audio, or clips exceeding
the decoded-audio limit return HTTP 400.
If a streaming response has already started, errors are reported in the stream
and the HTTP status remains 200.

### Disaggregated Serving

Example using `Qwen/Qwen2-VL-7B-Instruct`:

```bash
cd $DYNAMO_HOME

export MODEL_PATH="Qwen/Qwen2-VL-7B-Instruct"
export SERVED_MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
export PREFILL_ENGINE_ARGS="examples/backends/trtllm/engine_configs/qwen2-vl-7b-instruct/prefill.yaml"
export DECODE_ENGINE_ARGS="examples/backends/trtllm/engine_configs/qwen2-vl-7b-instruct/decode.yaml"
export MODALITY="multimodal"

./examples/backends/trtllm/launch/disagg.sh
```

```bash
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "Qwen/Qwen2-VL-7B-Instruct",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Describe the image"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint.png"
                    }
                }
            ]
        }
    ],
    "stream": false,
    "max_tokens": 160
}'
```

For a large model like `meta-llama/Llama-4-Maverick-17B-128E-Instruct`, a multi-node setup is required for disaggregated serving (see [Disaggregated Serving](#disaggregated-serving)), while aggregated serving can run on a single node. This is because the model with a disaggregated configuration is too large to fit on a single node's GPUs. For instance, running this model in disaggregated mode requires 2 nodes with 8xH200 GPUs or 4 nodes with 4xGB200 GPUs.

### Full E/P/D Flow (Image URLs)

For high-performance multimodal inference, Dynamo supports a standalone encoder with an **Encode-Prefill-Decode (E/P/D)** flow using TRT-LLM's `MultimodalEncoder`. This separates the vision encoding stage from prefill and decode, enabling better GPU utilization and scalability.

#### Supported Input Formats

| Format | Example | Description |
|--------|---------|-------------|
| **HTTP/HTTPS URL** | `https://example.com/image.jpg` | Remote image files |
| **Base64 Data URL** | `data:image/jpeg;base64,...` | Inline base64-encoded images |

#### How It Works

In the full E/P/D flow:

1. **Encode Worker**: Runs TRT-LLM's `MultimodalEncoder.generate()` to process image URLs through the vision encoder and projector
2. **Prefill Worker**: Receives `disaggregated_params` containing multimodal embedding handles, processes context and generates KV cache
3. **Decode Worker**: Performs streaming token generation using the KV cache

The encode worker uses TRT-LLM's `MultimodalEncoder` class (which inherits from `BaseLLM`) and only requires the model path and batch size - no KV cache configuration is needed since it only runs the vision encoder + projector.

#### How to Launch

```bash
cd $DYNAMO_HOME

# Launch 3-worker E/P/D flow with image URL support
./examples/backends/trtllm/launch/epd_multimodal_image_and_embeddings.sh
```

#### Example Request

```bash
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "llava-v1.6-mistral-7b-hf",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint.png"
                    }
                }
            ]
        }
    ],
    "max_tokens": 160
}'
```

#### E/P/D Architecture (Image URLs)

![The client posts a chat request with an image URL to the frontend (step 1), which routes it to a prefill worker (step 2). The prefill worker sends the image URL to the encode worker (step 3), which runs TensorRT-LLM's MultimodalEncoder: vision encoder and projector (step 4). The encode worker returns disaggregated params with multimodal embedding handles (step 5). The prefill worker runs prefill with the embeddings and builds the KV cache (step 6), then returns its prefill response to the frontend (step 7). The frontend routes the request to a decode worker (step 8), which receives the KV cache from the prefill worker (step 9) and streams tokens to the frontend (step 10), which streams them to the client (step 11).](../../../../../assets/img/trtllm-epd-image-url.svg)

#### Key Differences from EP/D (Traditional Disaggregated)

| Aspect | EP/D (Traditional) | E/P/D (Full) |
|--------|-------------------|--------------|
| **Encoding** | Prefill worker handles image encoding | Dedicated encode worker |
| **Prefill Load** | Higher (encoding + prefill) | Lower (prefill only) |
| **Use Case** | Simpler setup | Better scalability for vision-heavy workloads |
| **Launch Script** | `disagg_multimodal.sh` | `epd_multimodal_image_and_embeddings.sh` |

### Pre-computed Embeddings with E/P/D Flow

For high-performance multimodal inference, Dynamo supports pre-computed embeddings with an **Encode-Prefill-Decode (E/P/D)** flow using **NIXL (RDMA)** for zero-copy tensor transfer.

#### Supported File Types

- `.safetensors` - Safe tensor files ([safetensors format](https://huggingface.co/docs/safetensors))

> **Security Note:** `.pt`, `.pth`, and `.bin` files are **rejected** because they use Python pickle deserialization, which can execute arbitrary code. Only `.safetensors` format is accepted.

#### Embedding File Formats

Embedding files must use the `.safetensors` format. The first tensor key in the file is used as the embedding tensor.

**Saving embeddings:**

```python
from safetensors.torch import save_file
import torch

embedding_tensor = torch.rand(1, 576, 4096)  # [batch, seq_len, hidden_dim]
save_file({"embedding": embedding_tensor}, "embedding.safetensors")
```

#### How to Launch

```bash
cd $DYNAMO_HOME/examples/backends/trtllm

# Launch 3-worker E/P/D flow with NIXL
./launch/epd_disagg.sh
```

> **Note:** This script is designed for 8-node H200 with `Llama-4-Scout-17B-16E-Instruct` model and assumes you have a model-specific `.safetensors` embedding file ready.

#### Configuration

```bash
# Encode endpoint for Prefill → Encode communication
export ENCODE_ENDPOINT="dyn://dynamo.encode.generate"

# Security: Allowed directory for embedding files (default: /tmp)
export ALLOWED_LOCAL_MEDIA_PATH="/tmp"

# Security: Max file size to prevent DoS attacks (default: 50MB)
export MAX_FILE_SIZE_MB=50
```

#### Example Request with Pre-computed Embeddings

```bash
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image"},
                {"type": "image_url", "image_url": {"url": "/path/to/embedding.safetensors"}}
            ]
        }
    ],
    "max_tokens": 160
}'
```

#### E/P/D Architecture

The E/P/D flow implements a **3-worker architecture**:

- **Encode Worker**: Loads pre-computed embeddings, transfers via NIXL
- **Prefill Worker**: Receives embeddings, handles context processing and KV-cache generation
- **Decode Worker**: Performs streaming token generation

![The client posts a chat request that names a .safetensors embedding file (step 1). The frontend routes it to a prefill worker (step 2), which sends the file path to the encode worker (step 3). The encode worker loads the file and registers the tensor as a NIXL readable operation (step 4), then returns the NIXL metadata with the tensor's shape and dtype (step 5). The prefill worker reads the embeddings over NIXL RDMA (step 6), runs prefill (step 7) and returns its response to the frontend (step 8). The frontend routes the request to a decode worker (step 9), which receives the KV cache from the prefill worker (step 10) and streams tokens back through the frontend to the client (steps 11 and 12).](../../../../../assets/img/trtllm-epd-embeddings.svg)

</Tab>
</Tabs>

## Embedding Cache

<Tabs>
<Tab title="vLLM">

Dynamo supports embedding cache in both aggregated and disaggregated settings:

| Setting                   | Implementation                                                 | Launch Script               |
| ------------------------- | -------------------------------------------------------------- | --------------------------- |
| **Aggregated**            | Supported via vLLM ECConnector in vLLM 0.17+                   | `agg_multimodal.sh` (or with `vllm serve` directly) |
| **Disaggregated encoder** | Dynamo-managed cache in the worker layer on top of vLLM engine | `disagg_multimodal_e_pd.sh` |

### Aggregated Worker

A single vLLM instance caches encoded embeddings on CPU so repeated images skip encoding entirely. Supported natively with vLLM 0.17+.

![A multimodal request reaches the vLLM worker. If vLLM's GPU encoder cache holds the item's embedding, the worker uses it with no encoder run and no connector. Otherwise the worker asks the CPU embedding cache. On a hit, the embedding loads from CPU to GPU and the encoder is skipped. On a miss, the encoder runs and the new embedding is saved from GPU to the CPU embedding cache, an LRU cache that Dynamo's DynamoMultimodalEmbeddingCacheConnector manages.](../../../../../assets/img/vllm-embedding-cache-agg.svg)

**Launch with Dynamo:**

```bash
bash examples/backends/vllm/launch/agg_multimodal.sh \
    --model Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
    --multimodal-embedding-cache-capacity-gb 10
```

`dynamo.vllm` automatically configures
`ec_both` mode with `DynamoMultimodalEmbeddingCacheConnector` when capacity is
greater than zero. A capacity of zero disables the CPU cache. Frontend-provided
multimodal hashes are reused as cache identities so routing and embedding-cache
lookups agree.

**Launch with `vllm serve` (standalone, no Dynamo):**

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 \
    --ec-transfer-config "{
        \"ec_role\": \"ec_both\",
        \"ec_connector\": \"DynamoMultimodalEmbeddingCacheConnector\",
        \"ec_connector_module_path\": \"dynamo.vllm.multimodal_utils.multimodal_embedding_cache_connector\",
        \"ec_connector_extra_config\": {\"multimodal_embedding_cache_capacity_gb\": 10}
    }"
```

The `multimodal_embedding_cache_capacity_gb` parameter controls the CPU-side LRU cache size in GB (0 = disabled). Requires vLLM 0.17+.

### Disaggregated Encoder (Embedding Cache in Prefill Worker)

In the disaggregated encoder setting (E/PD), the PD worker, which runs both prefill and decode (`--disaggregation-mode pd`), owns a CPU-side LRU embedding cache (`MultimodalEmbeddingCacheManager`). On each request the PD worker checks the cache first. On a hit, the encode worker is skipped. On a miss, the PD worker routes to the encode worker, receives the embeddings over NIXL, saves them to the cache, and passes them with the request to the vLLM engine.

![The frontend sends a multimodal request to the PD worker, which runs prefill and decode. The PD worker looks up each image in its CPU embedding cache (MultimodalEmbeddingCacheManager, an LRU cache). On a hit it passes the cached embedding to the vLLM engine and skips the encode worker. On a miss it sends the image URL to the encode worker, receives the embedding over NIXL, saves it in the cache and passes it to the engine.](../../../../../assets/img/vllm-embedding-cache-encoder.svg)

**Launch:**

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/disagg_multimodal_e_pd.sh --multimodal-embedding-cache-capacity-gb 10
```

**Client:** Use the same `image_url` request format shown in [Aggregated Serving](#aggregated-serving).

</Tab>
<Tab title="TensorRT-LLM">

Dynamo supports embedding cache in both aggregated and disaggregated settings for TRT-LLM:

| Setting | Implementation | Launch Script | Status |
|---------|---------------|---------------|--------|
| **Disaggregated Encoder** | Dynamo-managed cache in the PD worker layer on top of TRT-LLM engine | `disagg_e_pd.sh` + `--multimodal-embedding-cache-capacity-gb` | Supported |
| **Aggregated** | N/A | N/A | Not yet supported |

The cache uses `MultimodalEmbeddingCacheManager` to maintain an LRU cache of encoder embeddings on CPU. When the same image is seen again, the cached embedding is reused instead of re-encoding.

### Disaggregated Encoder (Embedding Cache in Prefill Worker)

In the disaggregated encoder setting (E/PD), the PD worker, which runs both prefill and decode (`--disaggregation-mode pd`), owns a CPU-side LRU embedding cache (`MultimodalEmbeddingCacheManager`). On each request the PD worker checks the cache for every image. Images that hit are taken from the cache; only the missed images are sent to the encode worker. The encode worker returns the new embeddings as CUDA IPC handles, and the PD worker saves them to the cache and passes all embeddings with the request to the TensorRT-LLM engine.

![The frontend sends a multimodal request to the PD worker, which runs prefill and decode. The PD worker looks up each image in its CPU embedding cache (MultimodalEmbeddingCacheManager, an LRU cache). On a hit it passes the cached embedding to the TensorRT-LLM engine and skips the encode worker. On a miss it sends the image URL to the encode worker, receives the embedding via CUDA IPC handles, saves it in the cache and passes it to the engine. Images already in the cache are not sent to the encode worker; one request carries only the missed images.](../../../../../assets/img/trtllm-embedding-cache-encoder.svg)

The `disagg_e_pd.sh` script launches a separate encode worker and a PD worker. Extra arguments are forwarded to the PD worker. Enable embedding cache by passing `--multimodal-embedding-cache-capacity-gb`:

```bash
cd $DYNAMO_HOME/examples/backends/trtllm
./launch/disagg_e_pd.sh --multimodal-embedding-cache-capacity-gb 10
```

</Tab>
</Tabs>

## How It Works

<Tabs>
<Tab title="SGLang">

### Bootstrap Coordination

SGLang disaggregation uses a bootstrap mechanism for P->D coordination:

#### Request Flow (Important)

```text
Client → Frontend → Processor → Encode → DECODE Worker → Prefill Worker
                                               ↑
                                    Entry point for disaggregation!
```

#### Bootstrap Process

1. **Decode Worker** receives request from Encode Worker
2. **Decode Worker** calls Prefill Worker over the request plane to request bootstrap info
3. **Prefill Worker** generates `{host, port, room}` and returns immediately
4. **Both workers** connect to same "room" using bootstrap coordinates
5. **SGLang internally** transfers KV cache state via bootstrap connection (not NIXL)

#### Key Difference from vLLM

- vLLM: Frontend → Prefill → Decode (Prefill is entry point)
- SGLang: Frontend → Processor → Encode → **Decode → Prefill** (Decode is entry point)

### Inter-Component Communication

#### Control Flow (Request Plane)

Components call each other over the Dynamo request plane (TCP by default, NATS when `DYN_REQUEST_PLANE=nats`):

##### E/PD Mode (Encode Separate)

```text
Processor → Encode Worker → PD Worker
  (req plane)   (req plane + NIXL embeddings)
```

##### E/P/D Mode (Full Disaggregation)

```text
Processor → Encode Worker → DECODE Worker → Prefill Worker
  (req plane)   (req plane)       (req plane)
                             ↓
                    Decode requests bootstrap
                             ↓
                    Prefill returns {host, port, room}
                             ↓
                    Both connect via bootstrap
                             ↓
                    SGLang internal KV cache transfer
```

#### Detailed Message Flow

```text
Processor → Encode Worker:
  - Request plane round_robin with SglangMultimodalRequest
  - Contains: tokenized input_ids, image URL, sampling params

Encode Worker → Decode/PD Worker:
  - Request plane round_robin to "backend" component
  - Contains: expanded token_ids, NIXL metadata, embeddings shape
  - NIXL transfer: embeddings tensor

Decode Worker → Prefill Worker (disagg only):
  - Request plane call to "prefill" component
  - Decode requests bootstrap coordinates
  - Prefill returns: {bootstrap_host, bootstrap_port, bootstrap_room}

Prefill ↔ Decode (via bootstrap):
  - SGLang internal connection (not the request plane)
  - KV cache state shared via bootstrap mechanism
```

#### Data Transfer (NIXL)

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

### Vision Encoding Details

#### Encode Worker Components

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

#### Token Expansion Process

1. Processor inserts single image token (e.g., `<|image_pad|>`)
2. Encode worker generates embeddings: `shape = (batch, num_patches, hidden_dim)`
3. Encode worker replaces single token with `num_patches` tokens
4. Downstream worker receives expanded token sequence

Example:

```python
# Before: ["Hello", "<|image_pad|>", "world"]
# After:  ["Hello", "<|image_pad|>", "<|image_pad|>", ...(576 tokens), "world"]
```

### Chat Template Processing

SGLang uses its own chat template system:

```python
from sglang.srt.parser.conversation import chat_templates

conv = chat_templates["qwen2-vl"].copy()
conv.append_message(conv.roles[0], f"{conv.image_token} Describe this image")
processed = tokenizer(text=conv.get_prompt(), return_tensors="pt")
```

Supported templates: `qwen2-vl`, `llama-3`, `vicuna`, etc.

### NIXL Usage

| Use Case | NIXL Used? | Data Transfer | Notes |
|----------|------------|---------------|-------|
| EPD (Simple Aggregated) | No | N/A | All processing internal to SGLang |
| EP/D or P/D (No Separate Encode Worker) | No | Prefill → Decode (KV cache via bootstrap) | Prefill performs SGLang media encoding inline |
| E/PD (Encode Separate) | Yes | Encoder → PD (embeddings) | Vision encoder separate |
| E/P/D (Full Disaggregation) | Yes | Encoder → Prefill (embeddings) | KV cache via SGLang bootstrap |

**Key Difference:** SGLang native EP/D or P/D uses bootstrap mechanism, not NIXL for KV cache like vLLM.

</Tab>
<Tab title="TensorRT-LLM">

### NIXL Usage

| Use Case | Script | NIXL Used? | Data Transfer |
|----------|--------|------------|---------------|
| Aggregated | `agg.sh` | No | All in one worker |
| EP/D (Traditional Disaggregated) | `disagg_multimodal.sh` | Optional | Prefill → Decode (KV cache via UCX or NIXL) |
| E/P/D (Image URLs) | `epd_multimodal_image_and_embeddings.sh` | No | Encoder → Prefill (handles via params), Prefill → Decode (KV cache) |
| E/P/D (Pre-computed Embeddings) | `epd_multimodal_image_and_embeddings.sh` | Yes | Encoder → Prefill (embeddings via NIXL RDMA) |
| E/P/D (Large Models) | `epd_disagg.sh` | Yes | Encoder → Prefill (embeddings via NIXL), Prefill → Decode (KV cache) |

> **Note:** NIXL for KV cache transfer is currently beta and only supported on AMD64 (x86_64) architecture.

### ModelInput Types and Registration

TRT-LLM workers register with Dynamo using:

| ModelInput Type | Preprocessing | Use Case |
|-----------------|---------------|----------|
| `ModelInput.Tokens` | Rust frontend may tokenize, but multimodal flows re-tokenize and build inputs in the Python worker; Rust token_ids are ignored | All TRT-LLM workers |

```python
# TRT-LLM Worker - Register with Tokens
await register_model(
    ModelInput.Tokens,      # Rust does minimal preprocessing
    model_type,             # ModelType.Chat or ModelType.Empty
    generate_endpoint,
    model_name,
    ...
)
```

### Inter-Component Communication

| Transfer Stage | Message | NIXL Transfer |
|----------------|---------|---------------|
| **Frontend → Prefill** | Request with image URL or .safetensors embedding path | No |
| **Prefill → Encode (Image URL)** | Request with image URL | No |
| **Encode → Prefill (Image URL)** | `ep_disaggregated_params` with `multimodal_embedding_handles`, processed prompt, and token IDs | No |
| **Prefill → Encode (Embedding Path)** | Request with .safetensors embedding file path | No |
| **Encode → Prefill (Embedding Path)** | NIXL readable metadata + shape/dtype + auxiliary data | Yes (Embeddings tensor via RDMA) |
| **Prefill → Decode** | `disaggregated_params` with `_epd_metadata` (prompt, token IDs) | Configurable (KV cache: NIXL default, UCX optional) |

</Tab>
</Tabs>

## Configuration and Limitations

<Tabs>
<Tab title="SGLang">

### Environment Variables

#### `SGLANG_ENCODER_MM_LOAD_WORKERS`

Controls how many threads the encoder uses to fetch and load images concurrently. When a request contains multiple images (URLs, file paths, or base64 data), each image is loaded in a separate thread. Default is 4. Increase if image loading (network fetch or disk I/O) is the bottleneck rather than GPU compute. Has no effect if the vision encoder itself is the bottleneck, since encoding is sequential on GPU after all images are loaded.

```bash
# Example: allow up to 16 concurrent image loads per encoder
export SGLANG_ENCODER_MM_LOAD_WORKERS=16
```

Only applies to the EPD encode worker (which uses [SGLang's MMEncoder](https://github.com/sgl-project/sglang/blob/release/v0.5.23/python/sglang/srt/disaggregation/encoder/server.py) internally).

### Profiling

Dynamo's SGLang multimodal workers include NVTX markers for `nsys` profiling. They are disabled by default (zero overhead) and enabled by setting `DYN_NVTX=1`.

```bash
cd $DYNAMO_HOME/examples/backends/sglang
DYN_NVTX=1 nsys profile --trace=cuda,nvtx -o profile.nsys-rep \
  bash launch/multimodal_epd.sh ...
```

| ENV Variable | Default | Description |
|---|---|---|
| `DYN_NVTX` | unset (off) | Set to `1`, `true`, `on`, or `yes` to enable NVTX range/mark annotations in multimodal encode/prefill/decode worker paths for `nsys` profiling. Before v1.7.0, only `0` and `1` are accepted, and any other value raises an error at import, so the worker does not start |

The markers need the `nvtx` package, which ships in the container images and is otherwise installed with `pip install "ai-dynamo[profiling]"`. Without it, the worker logs a warning and starts without the markers. The same switch also enables the Rust runtime's ranges on the frontend and worker paths; see [NVTX Profiling](../../../../reference/observability/nvtx-profiling.md).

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

### Known Limitations

- **No Data URL support** - Only HTTP/HTTPS URLs supported; `data:image/...` base64 URLs not supported
- **No pre-computed embeddings** - Cannot use `.pt`, `.pth`, `.bin` embedding files; vision encoder runs for every request
- **No audio support** - No audio encoder implementation
- **Only Processor registers with Dynamo** - Workers are internal components, frontend routes to Processor only
- **Disaggregated routing** - Decode Worker is the entry point (calls Prefill), cannot route directly to Prefill workers
- **Limited model generalization** - Token expansion logic is model-specific; adding new models may require implementation updates

### Key Files

| File | Description |
|------|-------------|
| `components/src/dynamo/sglang/main.py` | Component initialization, Encode Worker registers |
| `components/src/dynamo/sglang/request_handlers/multimodal/encode_worker_handler.py` | Frontend-facing: vision encoding, embeddings generation (receives pre-tokenized input) |
| `components/src/dynamo/sglang/request_handlers/multimodal/worker_handler.py` | PD/Prefill/Decode workers, NIXL read |
| `components/src/dynamo/sglang/protocol.py` | Request/response data structures |
| `components/src/dynamo/sglang/register.py` | Registration logic (called for Encode Worker) |

</Tab>
<Tab title="TensorRT-LLM">

### Known Limitations

- **Audio input** - Dynamo's TensorRT-LLM adapter rejects audio requests combined with separate encoder outputs or pre-computed image embeddings.
- **Video decode requires NVDEC** - H.264/H.265 video is decoded on the GPU; the
  runtime image ships no software video decoder. This needs a GPU with a video
  decode engine and a container granted the `video` driver capability - see
  [Video Decode GPU Requirements](../../../../use-cases/video-understanding/video-decoding.md).
- **Multimodal preprocessing/tokenization happens in Python** - Rust may forward token_ids, but multimodal requests are parsed and re-tokenized in the Python worker
- **Multi-node H100 limitation** - Loading `meta-llama/Llama-4-Maverick-17B-128E-Instruct` with 8 nodes of H100 with TP=16 is not possible due to head count divisibility (`num_attention_heads: 40` not divisible by `tp_size: 16`)
- **llava-v1.6-mistral-7b-hf model crash** - Known issue with TRTLLM backend compatibility with `TensorRT LLM version: 1.2.0rc6.post1`. To use Llava model download revision `revision='52320fb52229` locally using HF.
- **Embeddings file crash** - Known issue with TRTLLM backend compatibility with `TensorRT LLM version: 1.2.0rc6.post1`. Embedding file parsing crashes in `attach_multimodal_embeddings(`. To be fixed in next TRTLLM upgrade.

### Key Files

| File | Description |
|------|-------------|
| `components/src/dynamo/trtllm/main.py` | Worker initialization and setup |
| `components/src/dynamo/trtllm/engine.py` | TensorRTLLMEngine wrapper (LLM and MultimodalEncoder) |
| `components/src/dynamo/trtllm/constants.py` | DisaggregationMode enum (AGGREGATED, PREFILL, DECODE, ENCODE) |
| `components/src/dynamo/trtllm/encode_helper.py` | Encode worker request processing (embedding-path and full EPD flows) |
| `components/src/dynamo/trtllm/multimodal_processor.py` | Multimodal request processing |
| `components/src/dynamo/trtllm/request_handlers/handlers.py` | Request handlers (EncodeHandler, PrefillHandler, DecodeHandler) |
| `components/src/dynamo/trtllm/request_handlers/handler_base.py` | Base handler with disaggregated params encoding/decoding |
| `components/src/dynamo/trtllm/utils/disagg_utils.py` | DisaggregatedParamsCodec for network transfer |
| `components/src/dynamo/trtllm/utils/trtllm_utils.py` | Command-line argument parsing |

</Tab>
</Tabs>

## Supported Models

<Tabs>
<Tab title="vLLM">

For a list of multimodal models supported by vLLM, see [vLLM Supported Multimodal Models](https://docs.vllm.ai/en/latest/models/supported_models/#list-of-multimodal-language-models). Models listed there should generally work with aggregated serving, though they may not all be explicitly tested in this repo.

</Tab>
<Tab title="SGLang">

SGLang multimodal **only supports image-based vision-language models**:

- **Qwen2-VL** / **Qwen2.5-VL** - `Qwen/Qwen2.5-VL-7B-Instruct`
- **Qwen3-VL** - `Qwen/Qwen3-VL-30B-A3B-Instruct`
- Models supported by SGLang's MMEncoder

</Tab>
<Tab title="TensorRT-LLM">

Multimodal models listed in [TensorRT-LLM supported models](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md) are supported by Dynamo.

Common examples:
- **Llama 4 Vision models** (Maverick, Scout) - Recommended for large-scale deployments
- **LLaVA models** (e.g., `llava-hf/llava-v1.6-mistral-7b-hf`) - Default model for E/P/D examples
- **Qwen2-VL models** - Supported in traditional disaggregated mode
- Other vision-language models with TRT-LLM support

</Tab>
</Tabs>

## By Workload

The Use Cases tab starts from the workload instead of the engine:

- [Image Understanding](../../../../use-cases/image-understanding/overview.md), including [Multimodal KV Routing](../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md) and [Custom Vision Encoders](../../../../use-cases/image-understanding/custom-vision-encoders.md).
- [Video Understanding](../../../../use-cases/video-understanding/overview.md).
- Speech: [Speech-to-Text](../../../../use-cases/speech/speech-to-text.md), [Text-to-Speech](../../../../use-cases/speech/text-to-speech.md), [Voice Pipelines](../../../../use-cases/speech/voice-pipelines.md).
