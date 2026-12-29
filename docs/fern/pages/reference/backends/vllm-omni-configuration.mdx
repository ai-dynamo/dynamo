---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: vLLM-Omni Configuration
subtitle: CLI flag reference for the vLLM-Omni multimodal backend (python -m dynamo.vllm.omni).
---

The vLLM-Omni backend uses a dedicated entrypoint: `python -m dynamo.vllm.omni`. This page documents its CLI flags. For setup, see [Diffusion › Install the Backend](../../use-cases/diffusion/overview.md#install-the-backend). For per-modality examples, see [Text to Image](../../use-cases/diffusion/workflows/text-to-image.md), [Text to Video (T2V)](../../use-cases/diffusion/workflows/text-to-video.md), and [Text-to-Speech](../../use-cases/speech/text-to-speech.md).

<Note>
These are the vLLM-Omni orchestration flags. The omni worker also accepts the same underlying vLLM engine arguments and the cross-cutting [Dynamo Runtime](../components/runtime-configuration.mdx) flags (`--namespace`, `--endpoint`, and others).
</Note>

## General Flags

<ParamField path="--omni" type="flag">
  Enable the vLLM-Omni orchestrator (required for all omni workloads).
</ParamField>
<ParamField path="--output-modalities" type="text | image | video | audio">
  Output modality the worker registers endpoints for.
</ParamField>
<ParamField path="--endpoint-types" type="string">
  Set `--endpoint-types realtime` to serve `/v1/realtime` through vLLM-Omni
  duplex sessions. The environment equivalent is `DYN_ENDPOINT_TYPES=realtime`.
  A realtime worker cannot also serve chat; `--endpoint-types chat,realtime`
  fails at startup.
</ParamField>
<ParamField path="--realtime" type="flag">
  <Warning>
    **Deprecated.** This flag and `DYN_OMNI_REALTIME=true` remain aliases for
    `--endpoint-types realtime`. Use `--endpoint-types realtime` or
    `DYN_ENDPOINT_TYPES=realtime` for new deployments.
  </Warning>
</ParamField>
<ParamField path="--stage-configs-path" type="path">
  Path to stage config YAML (optional; vLLM-Omni uses model defaults if omitted).
  With `--endpoint-types realtime`, the selected profile must set `session_mode: duplex`.
  If this path is omitted, Dynamo selects `qwen3_omni_duplex_mrv2.yaml` for Qwen3-Omni.
  Other models use their upstream default profile. Models whose default profile is already
  duplex do not need this path; set it when a duplex-capable model's default uses turn mode.
  vLLM-Omni validates the selected profile at startup.
  Models without vLLM-Omni duplex support can't serve realtime requests.
</ParamField>
<ParamField path="--boundary-ratio" type="float">
  MoE expert switching boundary. If omitted, the vLLM-Omni model pipeline selects its default.
</ParamField>
<ParamField path="--flow-shift" type="float">
  Scheduler flow_shift (5.0 for 720p, 12.0 for 480p).
</ParamField>
<ParamField path="--default-video-fps" type="int" default="16">
  Default frames per second for generated videos.
</ParamField>
<ParamField path="--task-type" type="string">
  Model-defined startup task or checkpoint partition.
</ParamField>
<ParamField path="--no-guardrails" type="flag" default="false">
  Disable native model guardrails, such as Cosmos3 guardrails, for an aggregated
  Omni worker. The environment equivalent is `DYN_OMNI_NO_GUARDRAILS=true`.
  Omitting the option preserves the model's guardrail configuration and its
  dependency requirements. Standalone stages, the stage router, and realtime
  workers reject this option.
</ParamField>
<ParamField path="--lora-path" type="path ...">
  Diffusion checkpoint adapter path(s) fused into the model at startup. This is
  separate from request-time LoRA loading.
</ParamField>
<ParamField path="--diffusion-attention-backend" type="string">
  Default diffusion attention backend, such as `TRTLLM_ATTN`, `FLASH_ATTN`, or
  `FASTVIDEO_VSA`.
</ParamField>
<ParamField path="--fastvideo-vsa-topk" type="int">
  Key/value blocks retained per query block by `FASTVIDEO_VSA`. The value must
  be positive; FastH3 VSA starts with 64.
</ParamField>

## Image Edit Capabilities

**Experimental.** The maximum number of input images depends on the loaded
model, not the model name clients send. Models with unknown metadata accept at
most one reference; the model must still support image conditioning.

Use an aggregated Omni worker for image edits. Stage-router deployments reject
edit references and continue to support text-to-image generation.

These limits come from vLLM-Omni 0.31.0rc1 registry metadata and may change with
the installed version:

| Model pipeline | Maximum input images |
|---|---:|
| `Flux2KleinPipeline` | 4 |
| `QwenImageEditPlusPipeline` | 4 |
| `HunyuanImage3Pipeline` | 3 |
| `BooguImagePipeline` | 1 |

Only FLUX.2 Klein 4B has been GPU-qualified for this integration; the other
limits come from registry metadata, not GPU testing.

See the [Image Edits API](../api/image-edits.mdx) for request formats, input
budgets, configuration placement, errors, and rolling upgrades.

## Structured Output

Omni chat requests support `response_format.type=json_schema` when exactly one
stage produces the final text output (`final_output: true`,
`final_output_type: text`) and that stage is an LLM comprehension stage
(`stage_type: llm`, `is_comprehension: true`). These fields come from the stage
config in `--stage-configs-path`, or from the model's default stage config. The
worker's `--output-modalities` must include `text`, and the request's
`modalities`, if set, must be `["text"]`. Schema requests return text only,
even if the pipeline can also produce audio or images.

With `--omni-router` or `--stage-id`, the stage config must contain exactly one
stage (stage 0).

Otherwise, Dynamo rejects the request before generation with the following
error. Non-streaming requests return HTTP 400; streaming requests may return
HTTP 200 followed by an SSE error carrying code 400.

```text
response_format.type=json_schema is not supported by this Dynamo vLLM-Omni configuration
```

Only `json_schema` is enforced. Other `response_format` types, including
`json_object`, are not applied to Omni chat output.

## Memory & Performance

<ParamField path="--image-png-compression-level" type="int" default="6">
  Lossless PNG compression level for generated images, from `0` to `9`.
  `0` disables compression for faster CPU encoding and larger responses;
  `1` uses fast compression, and `9` uses the strongest compression. The default
  `6` preserves Pillow's existing encoding behavior. All levels preserve pixels.

  Set `DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL` as an environment alternative;
  an explicit CLI value takes precedence. Invalid values fail startup.
  Set this on the aggregated worker, or on the `--omni-router` process in
  disaggregated mode. It applies to PNG images returned as base64, stored for
  URL responses, or embedded in chat responses. It does not change model
  inference or video encoding.

  Measure both encoding time and end-to-end latency when tuning this setting:
  larger payloads can offset CPU savings on slower networks. Compare backends
  at matched PNG compression levels, and report first-request and warm latency
  separately from model-loading time.
</ParamField>
<ParamField path="--vae-use-slicing" type="flag">
  Enable VAE slicing for memory optimization.
</ParamField>
<ParamField path="--vae-use-tiling" type="flag">
  Enable VAE tiling for memory optimization.
</ParamField>
<ParamField path="--enable-layerwise-offload" type="flag">
  Enable layerwise offloading on DiT modules to reduce GPU memory.
</ParamField>
<ParamField path="--layerwise-num-gpu-layers" type="int">
  <Warning>
    This legacy option is no longer supported and causes a configuration error
    when set. Remove the flag or unset `DYN_OMNI_LAYERWISE_NUM_GPU_LAYERS`.
    Use `--enable-layerwise-offload` without a layer-count override to let
    vLLM-Omni manage layerwise offloading.
  </Warning>
</ParamField>
<ParamField path="--enforce-eager" type="flag">
  Disable torch.compile for diffusion models.
</ParamField>
<ParamField path="--enable-cpu-offload" type="flag">
  Enable CPU offloading for diffusion models.
</ParamField>

## Diffusion Cache

<ParamField path="--cache-backend" type="cache_dit | tea_cache">
  Diffusion cache backend.
</ParamField>
<ParamField path="--cache-config" type="json">
  Cache configuration as a JSON string (overrides defaults).
</ParamField>
<ParamField path="--enable-cache-dit-summary" type="flag">
  Enable cache-dit summary logging after diffusion forward passes.
</ParamField>

## Parallelism

<ParamField path="--ulysses-degree" type="int" default="1">
  GPUs for Ulysses sequence parallelism in diffusion.
</ParamField>
<ParamField path="--ring-degree" type="int" default="1">
  GPUs for ring sequence parallelism in diffusion.
</ParamField>
<ParamField path="--cfg-parallel-size" type="int" default="1">
  GPUs for classifier-free guidance parallelism (1 or 2).
</ParamField>
<ParamField path="--vae-patch-parallel-size" type="int" default="1">
  Ranks used for VAE patch or tile parallelism.
</ParamField>
<ParamField path="--text-encoder-tp-size" type="int" default="1">
  Tensor-parallel ranks used by the diffusion text encoder.
</ParamField>

## Disaggregated Mode

See [vLLM-Omni Disaggregated Serving](../../developer-guide/knowledge-base/modular-components/backends/vllm/vllm-omni-disaggregated-serving.md) for usage.

<ParamField path="--stage-id" type="int">
  Run as a single-stage worker for the given stage ID. Requires `--stage-configs-path`.
</ParamField>
<ParamField path="--omni-router" type="flag">
  Run as the stage router. Requires `--stage-configs-path`. Mutually exclusive with `--stage-id`.
</ParamField>

## Media Storage

<ParamField path="--media-output-fs-url" type="url" default="file:///tmp/dynamo_media">
  Filesystem URL for storing generated media.
</ParamField>
<ParamField path="--media-output-http-url" type="url">
  Base URL for rewriting media paths in responses (optional).
</ParamField>
