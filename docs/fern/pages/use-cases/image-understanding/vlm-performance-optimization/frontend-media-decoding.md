---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Frontend Media Decoding
subtitle: Decode images and video in the Rust frontend instead of the backend worker
---

Frontend media decoding moves media fetching and decoding from the inference
backend to the NVIDIA Dynamo Rust frontend. The frontend decodes supported
images and videos on a CPU worker pool and transfers the decoded pixel buffers
to the backend through NIXL.

The backend still runs its model-specific multimodal processor and vision
encoder. This feature changes where media input is decoded; it does not skip
vision encoding.

![Timeline comparing sequential and parallel image decoding for a request with five images at about 50 ms each. Sequential decoding on the worker takes about 250 ms. Parallel decoding in the Rust frontend takes about 60 ms, saving about 200 ms.](../../../../assets/img/frontend-media-decoding.svg)

## Support Matrix

| Input modality | vLLM | SGLang | TensorRT-LLM |
| --- | --- | --- | --- |
| Image | Agg | Agg | Agg |
| Video | Agg (VP8/VP9) | Agg (VP8/VP9) | Not supported |
| Audio | Not supported | Not supported | Not supported |

`Agg` refers to an aggregated worker. The entries in this matrix represent the
supported topologies for frontend decoding.

SGLang frontend video decoding is available only on CUDA. SGLang XPU images do
not include the in-tree FFmpeg decoder. Image frontend decoding is not subject
to that codec restriction.

This matrix describes frontend media decoding, not the overall multimodal
support of each backend. A backend can support video or audio by decoding it on
the worker even when the frontend decoding path does not support that modality.

## When to Use

Use frontend media decoding when media preprocessing consumes a significant
part of request latency or backend CPU time. It is most useful for workloads
with:

- Concurrent requests containing HTTP, HTTPS, or base64-encoded media
- Multiple images or supported videos in one request
- Backend workers whose request path is constrained by media fetching or
  decompression

On uncached requests, the media work that runs before the vision encoder grows with media size. For a 480p image, fetch, decode, and preprocessing take 30 ms of a 385.7 ms time to first token (TTFT). For a 10-second 720p video, they take 713.9 ms of 1,670.5 ms (43%):

![Stacked bars of where time to first token goes on an uncached single-image request and a video request. Media fetch, decode, and preprocessing are 30 ms of 385.7 ms for the image and 713.9 ms of 1,670.5 ms for the video.](../../../../assets/img/mm-ttft-breakdown.svg)

Frontend media decoding can also be combined with the [embedding
cache](./embedding-cache.md). Frontend decoding reduces media input processing
work, while the embedding cache can skip vision encoding for repeated images.

## How It Works

For each request, the frontend:

1. Fetches the media URL or decodes the base64 data URL.
2. Decodes supported images or VP8/VP9 videos on a CPU worker pool.
3. Registers the decoded pixel buffer with NIXL.
4. Sends the buffer descriptor to the selected backend worker.

The backend reads the decoded pixels through NIXL, then continues with its
normal multimodal processor and vision encoder.

For VP8 and VP9 video, SGLang applies the stream’s quarter-turn display
rotation to sampled RGB frames before transfer. A 90° or 270° turn swaps
their width and height. vLLM applies rotation when both the video loader
and its codec backend are `opencv`. The video’s `video_backend` option in
`--media-io-kwargs` selects the loader, falling back to
`VLLM_VIDEO_LOADER_BACKEND`. The video’s `backend` option selects the
codec and defaults to `opencv`.

When constructing a `MediaDecoder` for a custom worker, set
`apply_video_rotation` to `True` if the worker’s loader returns
display-rotated frames. The field defaults to `False` and controls the
rotation component of the stream display matrix.

## Enable Frontend Media Decoding

Add `--frontend-decoding` to the backend worker command. Do not add the flag to
`dynamo.frontend`; the backend advertises the decoder configuration when it
registers the model.

| Backend | Worker flags |
| --- | --- |
| [vLLM](../../../developer-guide/knowledge-base/modular-components/backends/vllm/reference-guide.md) | `--enable-multimodal --frontend-decoding` |
| [SGLang](../../../developer-guide/knowledge-base/modular-components/backends/sglang/reference-guide.md) | `--frontend-decoding` |
| [TensorRT-LLM](../../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/reference-guide.md) | `--enable-multimodal --frontend-decoding` |

## JPEG Decoder

The Rust frontend uses libjpeg-turbo for JPEG inputs by default. To use
`image::ImageReader` instead, set `DYN_MM_ENABLE_LIBJPEG=0` on the frontend
process. Dynamo backend runtime images include `libturbojpeg`; custom images
must provide `libturbojpeg.so.0`. If the library is unavailable, Dynamo logs a
one-time warning and falls back to `image::ImageReader`.

## NIXL Progress Thread

For each worker set with frontend decoding, the frontend creates up to two NIXL
agents: one for chat requests and one for completions requests. The progress
thread of each agent sleeps for at most `DYN_MM_NIXL_PROGRESS_DELAY_US`
microseconds (default `1000`, range `0` to `1000000`), rounded up to whole
milliseconds, and wakes early on UCX events.

When the frontend and the backend worker cannot share memory or use RDMA (for
example, the frontend runs in its own pod with no RDMA device), UCX falls back
to TCP. Over TCP, some UCX events do not wake the thread, so a read can wait up
to the full delay. In a same-host TCP test with UCX 1.22, the default delay
added about 0.7 ms to each 3 MiB read and 3 ms to each 12 MiB read. Larger
values make each wait longer. Set `DYN_MM_NIXL_PROGRESS_DELAY_US=0` on the
frontend process to trade one CPU core for each NIXL agent for that latency.

## Requirements and Limitations

- The published `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.4.0` image installs
  NIXL wheels but does not expose the native NIXL and UCX libraries and plugins
  required by the Rust frontend. It cannot run frontend media decoding as
  shipped. Run the frontend in a backend runtime image or environment where
  NIXL and UCX are configured and available.
