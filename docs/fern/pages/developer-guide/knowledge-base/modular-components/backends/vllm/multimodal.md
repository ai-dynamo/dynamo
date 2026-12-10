---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: vLLM Multimodal
---

This page describes multimodal inference with the Dynamo vLLM backend.

> [!WARNING]
> **Security Requirement**: All multimodal workers require the
> `--enable-multimodal` flag to be explicitly set at startup. This prevents
> unintended processing of multimodal data from untrusted sources. Media requests
> are rejected when the flag is absent, and workers configured with a multimodal
> role fail at startup. This flag is analogous to `--enable-mm-embeds` in vLLM
> serve but also extends it to all multimodal content (URL, embeddings, and
> base64 data).

> [!NOTE]
> Embedding workers are the exception. A vLLM `--embedding-worker` accepts
> image, video, and audio in chat-style `messages` without
> `--enable-multimodal`, and cannot be combined with it. See
> [Embedding](../../../../../reference/backends/vllm-configuration.mdx#embedding).

## Support Matrix

| Modality | Aggregated | P/D | Separate encode worker |
| --- | --- | --- | --- |
| **Image** | Yes | Yes | Yes |
| **Video** | Yes; codec support depends on the decode path below | Yes, with backend decoding | Processed by the language-model worker |
| **Audio** | Yes | Yes, with decode reload | Not routed to the separate encoder |

> [!IMPORTANT]
> Video codec support depends on where decoding runs:
>
> - **Backend decoding:** shipped CUDA images use NVDEC for H.264 and H.265.
>   This requires a GPU with a video decode engine and the container's `video`
>   driver capability. See [Video Decode GPU Requirements](../../../../../use-cases/video-understanding/video-decoding.md).
> - **Rust frontend decoding:** aggregated workers with `--frontend-decoding`
>   can receive VP8/VP9 frames decoded on the CPU by the in-tree FFmpeg.
>   The shipped FFmpeg build does not decode H.264, H.265, or AV1. Installing
>   Python decoder packages does not extend this path; additional codecs require
>   a different FFmpeg build.
>
> **Backend software decoding** can support additional codecs without rebuilding
> Dynamo. Explicitly install the backend's Python decoder packages using
> [Additional Media Decoders](../../../../../use-cases/image-understanding/additional-media-decoders.md).
> The installer extends backend decoding only, not Rust frontend decoding.
> These paths depend on the deployed image and configuration; an older pinned
> image may not provide the frontend decoder. Local `file://` reads additionally
> require `DYN_MM_LOCAL_PATH`.

### Supported URL Formats

| Format         | Example                              | Description                |
| -------------- | ------------------------------------ | -------------------------- |
| **HTTP/HTTPS** | `https://example.com/image.jpg`      | Remote media files         |
| **Data URL**   | `data:image/jpeg;base64,/9j/4AAQ...` | Base64-encoded inline data |

> [!NOTE]
> Inline `data:` media is forwarded once on the request plane in `multi_modal_data`.
> The frontend strips the inline payload from `extra_args.messages` so the worker
> frame is not doubled. A serialized frame that still exceeds
> `DYN_TCP_MAX_MESSAGE_SIZE` (32 MiB by default) returns HTTP 400. See
> [Frontend Configuration](../../../../../reference/components/frontend-configuration.mdx).

> [!NOTE]
> Media URLs are validated against a default-deny policy. `https://` and `data:` sources
> pass; plain `http://` and hostnames that resolve to private or loopback addresses are
> refused. Two settings change this:
>
> - `DYN_MM_ALLOW_INTERNAL=1`, on the worker that loads the media, allows `http://` and
>   internal hosts.
> - `DYN_MM_ALLOW_REMOTE_URLS=0`, on the frontend and the workers, refuses every remote
>   media URL and takes precedence over `DYN_MM_ALLOW_INTERNAL`. See
>   [Runtime Configuration](../../../../../reference/components/runtime-configuration.mdx#multimodal-and-media-output).

> [!NOTE]
> With `--dyn-chat-processor dynamo`, the frontend by default encodes a control token spelled in
> request text (for example `<|im_end|>` in a user message) as ordinary text; see
> `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT` under
> [Frontend feature switches](../../../../../reference/components/frontend-configuration.mdx#frontend-feature-switches).
> vLLM expands media placeholders in the frontend's token IDs. For a model whose placeholder
> does not match as tokens, it decodes the prompt and tokenizes it again. When that turns such
> text into one of the model's control tokens, the worker answers the request with HTTP 400.
> A streaming request gets HTTP 200 followed by an error event, unless the frontend's pre-commit
> wait is enabled and the worker answers within it; see
> [Streaming errors](../../../../../reference/components/frontend-configuration.mdx#streaming-errors).
> When vLLM kept the token IDs but the model's processor added ordinary text around the media,
> text that spells the model's media placeholder, or another token the processor adds around
> media, still gets this answer.
> The comparison is on by default. The worker reads `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT` from its
> own environment, by the same rule as the frontend: set it to `0`, `false`, `off`, or `no` on the
> worker to skip the comparison. If you set it to `0` only on the frontend, the frontend stops
> encoding control-token spellings as text, so the worker still runs the comparison but never
> answers 400. Harmony templates are the exception: the frontend always encodes their
> control-token spellings as text. To avoid the error, send the request without media or remove
> the control-token text.

## Deployment Patterns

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

The aggregated vLLM worker can load an author-provided vision tower in process, batch images across concurrent requests, and adapt the ordered results into decoder-compatible prompt input. See [Custom Vision Encoders](../../../../../use-cases/image-understanding/custom-vision-encoders.md) for the backend contract, launch instructions, batch sizing guidance, and current limitations.

## Multimodal KV Routing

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
| Model coverage | The model families listed in [Multimodal KV Routing](../../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md#support-matrix) | Models supported by vLLM's multimodal processor |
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

Exact video routing on this path requires `--frontend-decoding`. The frontend hashes sampled RGB frames and their model-visible metadata, then uses a model adapter to reproduce the worker's prompt expansion. Supported adapters cover Qwen3-VL, Qwen3.5, and Nemotron 3 Nano Omni. See [Multimodal KV Routing](../../../../../use-cases/video-understanding/exact-video-kv-routing.md#video-identity-and-token-layout) for setup, verification, and fallback behavior.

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

For the user-facing workflow, see [Multimodal KV Routing](../../../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md).

## Image/Video Serving

Dynamo supports multimodal image and video requests for Vision Language Models (VLMs). `Qwen/Qwen3-VL-2B-Instruct` is a good example because the same model can handle both `image_url` and `video_url` requests through the standard OpenAI chat endpoint.

The vLLM worker pastes a transparent image on a white background, as vLLM does. A separate encode worker and the Python chat processor do the same. A request can choose another colour, as in vLLM, with `"media_io_kwargs": {"image": {"rgba_background_color": [255, 0, 0]}}`. With a separate encode worker, the vLLM worker then loads that image itself. With `--frontend-decoding`, the frontend rejects the option with a 400 when the request has a media URL, including a `data:` URL, and ignores it when the request's only media are UUID-only images. vLLM then uses the cached image.

### Aggregated Serving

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

### Reuse vLLM multimodal processor cache entries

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

### P/D Serving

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

> [!WARNING]
> The P/D handoff does not carry video embeddings. Video and audio inputs are
> loaded again on the decode worker. This preserves current behavior but adds
> media download and processing work. Mixed image-and-video P/D requests retain
> the same model-specific limitations as the aggregated vLLM path.

### E/PD Serving (Encode + PD)

Use `disagg_multimodal_e_pd.sh` when you want a separate encode worker and a combined prefill/decode worker. This path is primarily useful for image-centric workloads and embedding-cache experiments.

In `--single-gpu` mode, each worker defaults to the first entry of `CUDA_VISIBLE_DEVICES`. Set it to the assigned GPU, for example `CUDA_VISIBLE_DEVICES=1`. Explicit `DYN_ENCODE_WORKER_GPU` and `DYN_PD_WORKER_GPU` values take precedence for their respective workers. If any worker needs the inherited default, an unset or empty first entry is an error.

> [!WARNING]
> When a separate encode worker is deployed with the current vLLM path, only `image_url` inputs are routed to it. `video_url` inputs are still processed on the combined PD worker.

```bash
cd $DYNAMO_HOME/examples/backends/vllm

# Multi-GPU deployment
bash launch/disagg_multimodal_e_pd.sh --model Qwen/Qwen3-VL-2B-Instruct

# Single-GPU (functional testing with small models; select GPU 0 explicitly)
CUDA_VISIBLE_DEVICES=0 bash launch/disagg_multimodal_e_pd.sh --model Qwen/Qwen3-VL-2B-Instruct --single-gpu

```

### E/P/D Serving (Full Disaggregation)

Use `disagg_multimodal_epd.sh` when you want separate encode, prefill, and decode workers for multimodal workloads.

In `--single-gpu` mode, each worker defaults to the first entry of `CUDA_VISIBLE_DEVICES`. Set it to the assigned GPU, for example `CUDA_VISIBLE_DEVICES=1`. Explicit `DYN_ENCODE_WORKER_GPU`, `DYN_PREFILL_WORKER_GPU`, and `DYN_DECODE_WORKER_GPU` values take precedence for their respective workers. If any worker needs the inherited default, an unset or empty first entry is an error.

> [!WARNING]
> In the current vLLM implementation, the separate encode worker is only used for `image_url` inputs. `video_url` inputs are still processed on the prefill worker, not on the encode worker.

```bash
cd $DYNAMO_HOME/examples/backends/vllm

# Multi-GPU deployment
bash launch/disagg_multimodal_epd.sh --model Qwen/Qwen3-VL-2B-Instruct

# Single-GPU (functional testing with small models; select GPU 0 explicitly)
CUDA_VISIBLE_DEVICES=0 bash launch/disagg_multimodal_epd.sh --model Qwen/Qwen3-VL-2B-Instruct --single-gpu
```

## Audio Serving

Dynamo supports `audio_url` requests for audio-capable models. Audio is loaded via vLLM's `AudioMediaIO` at native sample rate, and vLLM resamples it to the rate the model's feature extractor expects before extracting features. Omni models can handle `image_url`, `video_url`, and `audio_url` in the same request.

> [!TIP]
> Resampling needs PyAV, which the Dynamo runtime images do not ship. To accept audio at a rate other than the model's, see [Audio Sample Rates](#audio-sample-rates).

### Aggregated Serving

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

```mermaid
flowchart LR
  HTTP --> frontend
  frontend --> HTTP
  frontend --audio_url--> vllm_worker
  vllm_worker --> frontend
```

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

### Speech Recognition (ASR)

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

Dynamo does not serve `/v1/audio/transcriptions`. Send audio through `/v1/chat/completions` or stream it through `/v1/realtime`.

#### Audio Sample Rates

The Dynamo runtime images accept audio at the model's 16 kHz rate. Audio at any other rate fails with HTTP 500, and the frontend or worker log shows `ImportError: Please install vllm[audio] for audio support`, because vLLM resamples through PyAV, which the images do not ship. To accept other rates, run the bundled installer where the worker runs. With the Python chat processor, the frontend also resamples audio, so run it where the frontend runs too:

```bash
python -m dynamo.common.utils.install_media_decoders vllm
```

Alternatively, convert audio to 16 kHz before you send it. See [Additional Media Decoders](../../../../../use-cases/image-understanding/additional-media-decoders.md) for what the installer changes.

#### Streaming Transcription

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

The session accepts 24 kHz PCM16 input, which the worker resamples to 16 kHz with `scipy`. The Dynamo vLLM runtime images do not include `scipy`, and without it the session returns an empty transcript while the worker log shows `ModuleNotFoundError: No module named 'scipy'`. For a local run, install it in the worker's environment:

```bash
pip install 'scipy>=1.14,<2'
```

Each time another 5 seconds of audio arrives, and once more after the commit, the worker transcribes all of the turn's audio so far. Each delta extends the transcript, so a clip shorter than 5 seconds gets its first delta only after the commit. The transcript starts with one `language <Language><asr_text>` prefix.

#### Kubernetes Deployment

To deploy transcription or streaming transcription as a DynamoGraphDeployment, see [Speech Recognition on Kubernetes](../../../../../use-cases/speech/voice-pipelines.md#speech-recognition-on-kubernetes).

## Embedding Cache

Dynamo supports embedding cache in both aggregated and disaggregated settings:

| Setting                   | Implementation                                                 | Launch Script               |
| ------------------------- | -------------------------------------------------------------- | --------------------------- |
| **Aggregated**            | Supported via vLLM ECConnector in vLLM 0.17+                   | `agg_multimodal.sh` (or with `vllm serve` directly) |
| **Disaggregated encoder** | Dynamo-managed cache in the worker layer on top of vLLM engine | `disagg_multimodal_e_pd.sh` |

### Aggregated Worker

A single vLLM instance caches encoded embeddings on CPU so repeated images skip encoding entirely. Supported natively with vLLM 0.17+.

```mermaid
---
title: Embedding Cache — Aggregated Encoder (e.g. aggregated EP or EPD node)
---
flowchart LR
  req[Multimodal Request] --> gpu{GPU Encoder Cache<br/>hit?}
  gpu -- yes --> skip[Use cached GPU embedding<br/>no encoder, no connector]
  gpu -- no --> cpu{CPU Embedding Cache<br/>hit?}
  cpu -- yes --> load[Load: CPU → GPU<br/>skip encoder]
  cpu -- no --> encode[Run Encoder]
  encode -- save: GPU → CPU --> store[(CPU Embedding Cache<br/>LRU)]
```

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

In the disaggregated setting, the Prefill Worker (P) owns a CPU-side LRU embedding cache (`EmbeddingCacheManager`). On each request P checks the cache first — on a hit, the Encode Worker is skipped entirely. On a miss, P routes to the Encode Worker (E), receives embeddings via NIXL, saves them to the cache, and then feeds the embeddings along with the request into the vLLM Instance for prefill.

```mermaid
---
title: Embedding Cache — Disaggregated Encoder
---
flowchart LR
    req[Request] --> cpu_check{"CPU cache hit?<br/>(EmbeddingCacheManager)"}

    subgraph P ["Prefill Worker (P)"]
        cpu_check -. hit .-> use[Use cached embedding]
        use --> vllm[vLLM Instance]
    end

    cpu_check -- miss --> E["Encode Worker (E)"]
    E -- "embeddings via NIXL" --> save["Save to cache"]
    save --> vllm
```

**Launch:**

```bash
cd $DYNAMO_HOME/examples/backends/vllm
bash launch/disagg_multimodal_e_pd.sh --multimodal-embedding-cache-capacity-gb 10
```

**Client:** Use the same `image_url` request format shown in [Aggregated Serving](#aggregated-serving).

## LoRA Adapters on Multimodal Workers

Multimodal workers support dynamic loading and unloading of LoRA adapters at runtime via the management API. This enables serving fine-tuned multimodal models alongside the base model.

### Loading a LoRA Adapter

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

### Sending Requests with a LoRA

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

### Unloading a LoRA Adapter

```bash
curl -X POST http://<worker-host>:<port>/unload_lora \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "my-vlm-adapter"}'
```

### Listing Loaded Adapters

```bash
curl -X POST http://<worker-host>:<port>/list_loras
```

### Disaggregated Mode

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

## Supported Models

For a list of multimodal models supported by vLLM, see [vLLM Supported Multimodal Models](https://docs.vllm.ai/en/latest/models/supported_models/#list-of-multimodal-language-models). Models listed there should generally work with aggregated serving, though they may not all be explicitly tested in this repo.
