---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: TensorRT-LLM Configuration (DynamoTrtllmConfig)
subtitle: Field reference for the Dynamo-specific CLI flags and environment variables of the TensorRT-LLM backend wrapper.
---

`DynamoTrtllmConfig` holds the Dynamo-specific configuration for the TensorRT-LLM backend (`python -m dynamo.trtllm`). Every field, type, default, and choice on this page comes from the [`DynamoTrtllmArgGroup` and `DynamoTrtllmConfig`](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/trtllm/backend_args.py) definitions. For features and operational details, see the [TensorRT-LLM Reference Guide](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/reference-guide.md).

These flags configure the in-process worker. A sidecar worker runs a stock TensorRT-LLM server and takes its own flags; see [Launch Locally](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx#launch-locally) in Sidecar Engines.

<Note>
  Unlike the vLLM and SGLang backends, TensorRT-LLM's parallelism, batch limits, and KV cache sizing have first-class Dynamo flags on this page. A YAML file passed with `--extra-engine-args`, or `--override-engine-args` (an inline JSON object string), can set the same engine arguments, along with low-level engine settings that have no flag. [Engine argument precedence](#engine-argument-precedence) lists which value the engine uses when more than one source sets an argument. The flags on this page plus the cross-cutting [Dynamo Runtime](../components/runtime-configuration.mdx) flags (`--namespace`, `--endpoint`, tool/reasoning parsers) form the complete Dynamo configuration surface for this backend.
</Note>

## How the config is loaded

Each field is both a CLI flag and an environment variable. The CLI flag takes precedence; the environment variable is the fallback. Boolean fields are negatable — `--enable-attention-dp` sets it on, `--no-enable-attention-dp` sets it off.

<Card>
<Tabs>
  <Tab title="Kubernetes">
    Set flags in the worker container's `args` and environment variables in its `env`, under the TRT-LLM worker service of a [DynamoGraphDeployment](../kubernetes-api/dynamo-graph-deployment.mdx) (DGD). The operator passes both through to the process without validation.

    ```yaml
    spec:
      services:
        TrtllmDecodeWorker:
          extraPodSpec:
            mainContainer:
              command:
                - python3
                - -m
                - dynamo.trtllm
              args:
                - --model
                - meta-llama/Llama-3.1-8B-Instruct
                - --tensor-parallel-size
                - "4"
                - --disaggregation-mode
                - decode
              env:
                - name: DYN_TRTLLM_FREE_GPU_MEMORY_FRACTION
                  value: "0.85"
    ```
  </Tab>
  <Tab title="Local">
    Pass the flags directly on the command line:

    ```bash
    python -m dynamo.trtllm \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --tensor-parallel-size 4 \
        --disaggregation-mode decode \
        --free-gpu-memory-fraction 0.85
    ```
  </Tab>
</Tabs>
</Card>

### Engine argument precedence

The worker builds these TensorRT-LLM engine arguments from flags on this page:

| Flag | Engine argument |
|---|---|
| `--tensor-parallel-size` | `tensor_parallel_size` |
| `--pipeline-parallel-size` | `pipeline_parallel_size` |
| `--expert-parallel-size` | `moe_expert_parallel_size` |
| `--enable-attention-dp` | `enable_attention_dp` |
| `--gpus-per-node` | `gpus_per_node` |
| `--max-batch-size` | `max_batch_size` |
| `--max-num-tokens` | `max_num_tokens` |
| `--max-seq-len` | `max_seq_len` |
| `--max-beam-width` | `max_beam_width` |
| `--free-gpu-memory-fraction` | `kv_cache_config.free_gpu_memory_fraction` |
| `--model` | `model` |
| `--load-format` | `load_format` |
| `--publish-metrics`, or the forward-pass metrics opt-in | `enable_iter_perf_stats` |
| `--guided-decoding-backend` | `guided_decoding_backend` |

`--override-engine-args`, dotted `--trtllm.<key>` flags, and the YAML file passed with `--extra-engine-args` can set the same engine arguments. The worker applies the sources in this order, and a later source replaces an earlier one:

1. Flag default
2. Environment variable
3. CLI flag
4. YAML file from `--extra-engine-args`
5. `--override-engine-args` or `--trtllm.<key>` flags, which are mutually exclusive

The YAML file and the overrides use the engine argument name, which can differ from the flag name. A key in the YAML file therefore replaces the value from the flag that sets the same engine argument. With `--free-gpu-memory-fraction 0.9` on the command line and this YAML file, the engine uses `0.7`:

```yaml
kv_cache_config:
  free_gpu_memory_fraction: 0.7
```

Inside `kv_cache_config`, the merge is per field: a YAML file that sets other fields and omits `free_gpu_memory_fraction` keeps the flag value.

After the merge, the worker still adjusts a few engine arguments that it manages itself. It removes `num_postprocess_workers`, and with `--publish-kv-events` it can set `kv_cache_config.event_buffer_max_size` when that field is unset or `0`.

The worker logs a warning that contains `override_engine_args will replace` when `--override-engine-args` or a `--trtllm.*` flag replaces a value. The YAML file replaces flag values without a warning. To check the values that the worker passes to TensorRT-LLM, look for the INFO line that contains `TensorRT-LLM engine args:` in the worker startup log.

## Model loading

<ParamField path="--model" type="string" default="TinyLlama/TinyLlama-1.1B-Chat-v1.0">
  Path to a disk model or HuggingFace model identifier to load. Accepts a local filesystem path or any model name resolvable by the HuggingFace Hub.

  Environment variable: `DYN_TRTLLM_MODEL`
</ParamField>

<ParamField path="--served-model-name" type="string" default="null">
  Name to serve the model under in the API. When unset, the served name is derived automatically from the model path.

  Environment variable: `DYN_TRTLLM_SERVED_MODEL_NAME`
</ParamField>

<ParamField path="--load-format" type="string" default="auto">
  Model weight loading format passed to TensorRT-LLM. Use `auto` to let TRT-LLM detect the format, or specify a format such as `gms` for GMS read-only checkpoints.

  Environment variable: `DYN_TRTLLM_LOAD_FORMAT`
</ParamField>

<ParamField path="--model-loader-extra-config" type="string" default='""'>
  JSON object passed as extra configuration to the model loader. For example, `'{"gms_read_only": true}'` enables read-only GMS loading.

  Environment variable: `DYN_TRTLLM_MODEL_LOADER_EXTRA_CONFIG`
</ParamField>

## Parallelism

<ParamField path="--tensor-parallel-size" type="integer" default="1">
  Tensor parallelism degree — the number of GPUs across which each layer's weight tensors are split. Must divide evenly into the total GPU count.

  Environment variable: `DYN_TRTLLM_TENSOR_PARALLEL_SIZE`
</ParamField>

<ParamField path="--pipeline-parallel-size" type="integer" default="1">
  Pipeline parallelism degree — the number of pipeline stages across which the model layers are distributed. Set to 1 for no pipeline parallelism.

  Environment variable: `DYN_TRTLLM_PIPELINE_PARALLEL_SIZE`
</ParamField>

<ParamField path="--expert-parallel-size" type="integer" default="null">
  Expert parallelism degree for mixture-of-experts models. When unset, expert parallelism is not applied.

  Environment variable: `DYN_TRTLLM_EXPERT_PARALLEL_SIZE`
</ParamField>

<ParamField path="--enable-attention-dp" type="boolean" default="false">
  Enable attention data parallelism. When enabled, `attention_dp_size` is set equal to `tensor_parallel_size`, distributing attention heads across data-parallel ranks.

  Environment variable: `DYN_TRTLLM_ENABLE_ATTENTION_DP`
</ParamField>

<ParamField path="--gpus-per-node" type="integer" default="null">
  Number of GPUs per node. When unset, Dynamo infers the value from the environment (for example, from `CUDA_VISIBLE_DEVICES` or the system topology).

  Environment variable: `DYN_TRTLLM_GPUS_PER_NODE`
</ParamField>

## Batch and sequence limits

<ParamField path="--max-batch-size" type="integer" default="TRT-LLM BuildConfig default">
  Maximum number of requests that the TRT-LLM engine can schedule in a single forward pass. This value is baked into the compiled engine. When unset, it inherits the default from TensorRT-LLM's `BuildConfig` (`2048` at the time of writing; the authoritative value is whatever the pinned TRT-LLM version ships).

  Environment variable: `DYN_TRTLLM_MAX_BATCH_SIZE`
</ParamField>

<ParamField path="--max-num-tokens" type="integer" default="TRT-LLM BuildConfig default">
  Maximum number of batched input tokens after padding is removed in each batch. Increasing this allows larger effective batch throughput at the cost of more memory. When unset, it inherits the default from TensorRT-LLM's `BuildConfig` (`8192` at the time of writing; the authoritative value is whatever the pinned TRT-LLM version ships).

  Environment variable: `DYN_TRTLLM_MAX_NUM_TOKENS`
</ParamField>

<ParamField path="--max-seq-len" type="integer" default="TRT-LLM BuildConfig default">
  Maximum total length of a single request in tokens, including both prompt and output tokens. When unset, the value is deduced from the model configuration by TensorRT-LLM's `BuildConfig`.

  Environment variable: `DYN_TRTLLM_MAX_SEQ_LEN`
</ParamField>

<ParamField path="--max-beam-width" type="integer" default="TRT-LLM BuildConfig default">
  Maximum number of beams for beam search decoding. Set to `1` for greedy or sampling decoding (no beam search). When unset, it inherits the default from TensorRT-LLM's `BuildConfig` (`1` at the time of writing).

  Environment variable: `DYN_TRTLLM_MAX_BEAM_WIDTH`
</ParamField>

## KV cache and events

<ParamField path="--kv-block-size" type="integer" default="32">
  Size of a single KV cache block in tokens. Larger blocks improve memory-copy efficiency but reduce cache granularity and reuse flexibility.

  Environment variable: `DYN_TRTLLM_KV_BLOCK_SIZE`
</ParamField>

<ParamField path="--free-gpu-memory-fraction" type="number" default="0.9">
  Fraction of free GPU memory (after model weights and buffers are allocated) to reserve for the KV cache pool. Valid range is `(0.0, 1.0]`. `kv_cache_config.free_gpu_memory_fraction` in the `--extra-engine-args` YAML file replaces this value. See [Engine argument precedence](#engine-argument-precedence).

  Environment variable: `DYN_TRTLLM_FREE_GPU_MEMORY_FRACTION`
</ParamField>

<ParamField path="--publish-kv-events" type="boolean" default="false">
  Publish KV cache events to the Dynamo KV router, enabling KV-aware routing and disaggregated KV transfer. This flag does not enable TensorRT-LLM iteration statistics: use `--publish-metrics` for Prometheus metrics, and `--fpm-trace` or `DYN_FORWARDPASS_METRIC_PORT` for the Planner's forward-pass metrics. The deprecated `--publish-events-and-metrics` flag enables both this flag and `--publish-metrics`.

  Environment variable: `DYN_TRTLLM_PUBLISH_KV_EVENTS`
</ParamField>

<ParamField path="--publish-metrics" type="boolean" default="false">
  Expose TensorRT-LLM iteration metrics on this worker's Prometheus endpoint, and publish the Planner's forward-pass metrics, which read the same iteration statistics. This flag does not publish KV cache events, and it does not collect per-request metrics: add `--publish-per-request-metrics` for those. It enables `enable_iter_perf_stats` but keeps the engine's `return_perf_metrics` disabled. The same iteration statistics carry the per-rank used-block count read by the frontend's optional `--active-decode-blocks-threshold`. The KV router's per-worker scoring never reads that sample, so this flag does not change KV-aware ranking; with that threshold set, the count is OR-ed with the router's own decode-block estimate and can mark a worker overloaded, which removes it from the candidate set until it recovers.

  Environment variable: `DYN_TRTLLM_PUBLISH_METRICS`
</ParamField>

<ParamField path="--publish-per-request-metrics" type="boolean" default="false">
  With `--publish-metrics`, also collect TensorRT-LLM per-request performance metrics by enabling `SamplingParams.return_perf_metrics`. They feed TensorRT-LLM's per-request series, such as `trtllm_e2e_request_latency_seconds` and `trtllm_time_to_first_token_seconds`, and Dynamo's `trtllm_kv_transfer_*` metrics. The worker processes them for every finished request, which costs serving throughput, most with long prompts. Setting this flag without `--publish-metrics` is an error. The frontend's own request latency metrics do not need it.

  Environment variable: `DYN_TRTLLM_PUBLISH_PER_REQUEST_METRICS`
</ParamField>

## Engine args passthrough

<ParamField path="--extra-engine-args" type="string" default='""'>
  Path to a YAML file containing additional keyword arguments to pass through to the TRT-LLM engine at build/load time. Use this for low-level engine settings not exposed as first-class flags. A key in this file replaces the engine argument that a flag on this page sets. The key is the TensorRT-LLM argument name, which can differ from the flag name (for example, `moe_expert_parallel_size` for `--expert-parallel-size`). See [Engine argument precedence](#engine-argument-precedence).

  Environment variable: `DYN_TRTLLM_EXTRA_ENGINE_ARGS`
</ParamField>

<ParamField path="--override-engine-args" type="string" default='""'>
  JSON object string that overrides specific engine arguments. The worker applies it after the flags and the `--extra-engine-args` YAML file, so it replaces values from both. It cannot be combined with `--trtllm.<key>` flags. See [Engine argument precedence](#engine-argument-precedence). Example: `'{"tensor_parallel_size": 2, "kv_cache_config": {"enable_block_reuse": false}}'`.

  Environment variable: `DYN_TRTLLM_OVERRIDE_ENGINE_ARGS`
</ParamField>

<ParamField path="--trtllm.<key>" type="any">
  Sets one engine argument from the command line. The dotted path after `--trtllm.` names the argument, and each further segment names a nested field: `--trtllm.max_batch_size 64` sets a top-level argument, and `--trtllm.kv_cache_config.free_gpu_memory_fraction 0.7` sets a nested one. Pass the value as a separate argument. The worker reads `none` or `null` as null, a number as an integer or a float, `true` or `false` as a boolean, and any other value as a string. The worker collects these flags into one override and applies it in the same way as `--override-engine-args`, so the two cannot be combined. See [Engine argument precedence](#engine-argument-precedence).

  This flag has no environment variable.
</ParamField>

## Disaggregation and multimodal

<ParamField path="--disaggregation-mode" type="string" default="agg">
  Worker disaggregation role. Use `agg` for a standard aggregated (prefill + decode) serving worker, `pd` for a combined prefill+decode disaggregated worker, or `prefill`, `decode`, or `encode` for individual disaggregated worker roles. The removed `prefill_and_decode` value is rejected; use `agg` or `pd`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>agg</Badge> <Badge intent="note" minimal>pd</Badge> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge> <Badge intent="note" minimal>encode</Badge></span>

  Environment variable: `DYN_TRTLLM_DISAGGREGATION_MODE`
</ParamField>

<ParamField path="--enable-multimodal" type="boolean" default="false">
  Enable multimodal LLM request processing (vision-language models and models with audio support). For diffusion modalities (video/image generation), use `--modality` instead; `--enable-multimodal` cannot be combined with diffusion modalities.

  Environment variable: `DYN_TRTLLM_ENABLE_MULTIMODAL`
</ParamField>

<ParamField path="--modality" type="string" default="text">
  Modality of the served model. For multimodal LLM serving (vision-language or audio input), prefer `--enable-multimodal`; use `--modality` to select diffusion model types.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>text</Badge> <Badge intent="note" minimal>multimodal</Badge> <Badge intent="note" minimal>video_diffusion</Badge> <Badge intent="note" minimal>image_diffusion</Badge></span>

  Environment variable: `DYN_TRTLLM_MODALITY`
</ParamField>

<ParamField path="--encode-endpoint" type="string" default='""'>
  Dynamo endpoint address (in `dyn://namespace.component.endpoint` format) for the encode worker in a multimodal EPD topology. Required when running a decode-only worker that delegates encoding to a remote encode worker.

  Environment variable: `DYN_TRTLLM_ENCODE_ENDPOINT`
</ParamField>

<ParamField path="--allowed-local-media-path" type="string" default='""'>
  Path to a local directory that the model is permitted to access for reading media files (images, video). Requests referencing files outside this path will be rejected.

  Environment variable: `DYN_TRTLLM_ALLOWED_LOCAL_MEDIA_PATH`
</ParamField>

<ParamField path="--max-file-size-mb" type="integer" default="50">
  Maximum size in megabytes of downloadable embedding files or image URLs. Requests referencing files larger than this limit will be rejected.

  Environment variable: `DYN_TRTLLM_MAX_FILE_SIZE_MB`
</ParamField>

<ParamField path="--frontend-decoding" type="boolean" default="false">
  Enable frontend decoding of multimodal images. Images are decoded in the Rust frontend and transferred to the backend via NIXL RDMA, bypassing in-engine HTTP fetch and decode. Engine-specific topology constraints may apply.

  Environment variable: `DYN_TRTLLM_FRONTEND_DECODING`
</ParamField>

## Guided decoding

<ParamField path="--guided-decoding-backend" type="string" default="null">
  Backend to use for guided decoding (structured output generation). When unset, guided decoding is disabled. Both `xgrammar` and `llguidance` provide grammar-constrained generation for JSON schema, regex, and similar output formats.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>xgrammar</Badge> <Badge intent="note" minimal>llguidance</Badge></span>

  Environment variable: `DYN_TRTLLM_GUIDED_DECODING_BACKEND`
</ParamField>

## Diffusion (experimental)

_These flags configure the experimental diffusion pipeline (video and image generation). They are only relevant when `--modality` is set to `video_diffusion` or `image_diffusion`. See [TensorRT-LLM visual generation setup](../../use-cases/diffusion/overview.md#install-the-backend) for usage details._

<ParamField path="--quant-algo" type="string" default="null">
  Quantization algorithm for diffusion models. BF16 weights are quantized on-the-fly during loading. When unset, no quantization is applied.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>FP8</Badge> <Badge intent="note" minimal>FP8_BLOCK_SCALES</Badge> <Badge intent="note" minimal>NVFP4</Badge> <Badge intent="note" minimal>W4A16_AWQ</Badge> <Badge intent="note" minimal>W4A8_AWQ</Badge> <Badge intent="note" minimal>W8A8_SQ_PER_CHANNEL</Badge></span>

  Environment variable: `DYN_TRTLLM_QUANT_ALGO`
</ParamField>

<ParamField path="--quant-dynamic" type="boolean" default="true">
  Enable dynamic weight quantization — BF16 weights are quantized on-the-fly during model loading. Disable (`--no-quant-dynamic`) to use static pre-quantized weights.

  Environment variable: `DYN_TRTLLM_QUANT_DYNAMIC`
</ParamField>

<ParamField path="--enable-teacache" type="boolean" default="false">
  Enable TeaCache optimization for faster diffusion generation by caching and reusing transformer hidden states across timesteps.

  Environment variable: `DYN_TRTLLM_ENABLE_TEACACHE`
</ParamField>

<ParamField path="--teacache-use-ret-steps" type="boolean" default="true">
  Use retention steps for TeaCache. When enabled, TeaCache selects which timesteps to cache based on a retention-step schedule.

  Environment variable: `DYN_TRTLLM_TEACACHE_USE_RET_STEPS`
</ParamField>

<ParamField path="--teacache-thresh" type="number" default="0.2">
  TeaCache similarity threshold. Hidden states whose cosine distance to the cached state falls below this threshold are reused rather than recomputed.

  Environment variable: `DYN_TRTLLM_TEACACHE_THRESH`
</ParamField>

<ParamField path="--torch-dtype" type="string" default="bfloat16">
  Torch data type for diffusion model loading. `bfloat16` is recommended for Ampere and later GPUs.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>bfloat16</Badge> <Badge intent="note" minimal>float16</Badge> <Badge intent="note" minimal>float32</Badge></span>

  Environment variable: `DYN_TRTLLM_TORCH_DTYPE`
</ParamField>

<ParamField path="--revision" type="string" default="null">
  HuggingFace Hub revision (branch name, tag, or full commit SHA) used when downloading the diffusion model. When unset, the default branch is used.

  Environment variable: `DYN_TRTLLM_REVISION`
</ParamField>

<ParamField path="--disable-torch-compile" type="boolean" default="false">
  Disable `torch.compile` optimization for the diffusion transformer. By default, `torch.compile` is applied; set this flag to fall back to eager mode.

  Environment variable: `DYN_TRTLLM_DISABLE_TORCH_COMPILE`
</ParamField>

<ParamField path="--enable-fullgraph" type="boolean" default="false">
  Enable `torch.compile` fullgraph mode, which enforces that the entire model graph is compiled without graph breaks. Stricter than the default partial-graph mode, but can yield better performance when the model is fully compatible.

  Environment variable: `DYN_TRTLLM_ENABLE_FULLGRAPH`
</ParamField>

<ParamField path="--enable-cuda-graph" type="boolean" default="false">
  Enable CUDA graph capture for diffusion transformer forward passes. Can reduce kernel-launch overhead significantly for fixed-shape workloads. Mutually exclusive with `torch.compile`.

  Environment variable: `DYN_TRTLLM_ENABLE_CUDA_GRAPH`
</ParamField>

<ParamField path="--attn-backend" type="string" default="VANILLA">
  Attention backend for diffusion transformer layers. `VANILLA` uses PyTorch's scaled dot-product attention (SDPA); `TRTLLM` uses TensorRT-LLM optimized attention kernels.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>VANILLA</Badge> <Badge intent="note" minimal>TRTLLM</Badge></span>

  Environment variable: `DYN_TRTLLM_ATTN_BACKEND`
</ParamField>

<ParamField path="--dit-ulysses-size" type="integer" default="1">
  Ulysses sequence-parallel degree for the Diffusion Transformer (DiT). Set to values greater than 1 to distribute sequence-dimension attention across multiple ranks.

  Environment variable: `DYN_TRTLLM_DIT_ULYSSES_SIZE`
</ParamField>

<ParamField path="--dit-ring-size" type="integer" default="1">
  Ring attention parallel degree for the DiT. Set to values greater than 1 to use ring-style attention parallelism across multiple ranks.

  Environment variable: `DYN_TRTLLM_DIT_RING_SIZE`
</ParamField>

<ParamField path="--dit-cfg-size" type="integer" default="1">
  Classifier-Free Guidance (CFG) parallel degree for the DiT. Set to values greater than 1 to distribute conditional and unconditional forward passes across ranks.

  Environment variable: `DYN_TRTLLM_DIT_CFG_SIZE`
</ParamField>

<ParamField path="--enable-layerwise-nvtx-marker" type="boolean" default="false">
  Enable per-layer NVTX range markers in the diffusion forward pass. Use with NVIDIA Nsight Systems to attribute GPU time to individual transformer layers.

  Environment variable: `DYN_TRTLLM_ENABLE_LAYERWISE_NVTX_MARKER`
</ParamField>

<ParamField path="--skip-warmup" type="boolean" default="false">
  Skip the warmup inference pass during initialization. Useful for faster startup in development or testing; not recommended for production as it defers first-request latency.

  Environment variable: `DYN_TRTLLM_SKIP_WARMUP`
</ParamField>

## Diffusion request defaults (experimental)

_These flags set the default values applied to video and image generation requests that do not specify the corresponding parameter. They are only relevant when `--modality` is `video_diffusion` or `image_diffusion`. See [TensorRT-LLM visual generation setup](../../use-cases/diffusion/overview.md#install-the-backend) for usage details._

<ParamField path="--default-height" type="integer" default="480">
  Default output height in pixels for video or image generation requests that do not specify a height.

  Environment variable: `DYN_TRTLLM_DEFAULT_HEIGHT`
</ParamField>

<ParamField path="--default-width" type="integer" default="832">
  Default output width in pixels for video or image generation requests that do not specify a width.

  Environment variable: `DYN_TRTLLM_DEFAULT_WIDTH`
</ParamField>

<ParamField path="--default-num-inference-steps" type="integer" default="50">
  Default number of diffusion denoising steps for requests that do not specify a step count. More steps generally improve quality but increase latency.

  Environment variable: `DYN_TRTLLM_DEFAULT_NUM_INFERENCE_STEPS`
</ParamField>

<ParamField path="--default-guidance-scale" type="number" default="5.0">
  Default Classifier-Free Guidance (CFG) scale applied to generation requests that do not specify a guidance scale. Higher values increase adherence to the text prompt at the cost of diversity.

  Environment variable: `DYN_TRTLLM_DEFAULT_GUIDANCE_SCALE`
</ParamField>

<ParamField path="--default-num-frames" type="integer" default="81">
  Default number of frames for video generation requests that do not specify a frame count.

  Environment variable: `DYN_TRTLLM_DEFAULT_NUM_FRAMES`
</ParamField>

<ParamField path="--default-num-images-per-prompt" type="integer" default="1">
  Default number of images to generate per prompt for image generation requests that do not specify a count.

  Environment variable: `DYN_TRTLLM_DEFAULT_NUM_IMAGES_PER_PROMPT`
</ParamField>

## Related pages

<CardGroup cols={2}>
  <Card title="TensorRT-LLM Reference Guide" href="../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/reference-guide.md" icon="book">
    Features, worker roles, and operational details for the TensorRT-LLM backend.
  </Card>
  <Card title="Runtime Configuration" href="../components/runtime-configuration.mdx" icon="gear">
    Cross-cutting `DYN_*` flags shared by every backend and the frontend.
  </Card>
  <Card title="vLLM Configuration" href="vllm-configuration.mdx" icon="book">
    The equivalent Dynamo flag reference for the vLLM backend.
  </Card>
  <Card title="SGLang Configuration" href="sglang-configuration.mdx" icon="book">
    The equivalent Dynamo flag reference for the SGLang backend.
  </Card>
</CardGroup>
