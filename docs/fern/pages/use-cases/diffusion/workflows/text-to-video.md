---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Text-to-Video
subtitle: Generate videos from text prompts with FastVideo, vLLM-Omni, SGLang, or TensorRT-LLM
---

Choose a backend for text-to-video generation. See the [Diffusion Overview](../overview.md) for installation and shared configuration.

`/v1/videos/sync` is available as of Dynamo v1.9.0. For earlier versions, replace
`/v1/videos/sync` with `/v1/videos` in the examples below.

The FastVideo examples use `POST /v1/videos` with the frontend bundled in the FastVideo image. See
[Frontend HTTP endpoints](../../../reference/components/frontend-configuration.mdx#http-endpoints) for response formats.

<Tabs>
<Tab title="FastVideo">

<Anchor id="fastvideo" />

This guide covers deploying [FastVideo](https://github.com/hao-ai-lab/FastVideo) text-to-video generation on Dynamo using a custom worker (`worker.py`) exposed through the `/v1/videos` endpoint.

<Note>
Dynamo also supports text-to-video through built-in backends: [vLLM-Omni](text-to-video.md#vllm-omni), [SGLang](text-to-video.md#sglang), and [TensorRT-LLM](text-to-video.md#tensorrt-llm). See the [Diffusion Overview](../overview.md) for the full support matrix across all modalities.
</Note>

## Overview

- **Default model:** `FastVideo/FastWan2.1-T2V-1.3B-Diffusers`.
- **Typed API:** The worker builds `GeneratorConfig` once at startup and creates a `GenerationRequest` for each `/v1/videos` request.
- **Optimized inference:** `torch.compile` and NVFP4 transformer quantization are available through `--torch-compile` and `--fp4-quantization`; the legacy `--enable-optimizations` flag remains as a shortcut for both.
- **Response format:** Returns one complete MP4 payload per request as `data[0].b64_json` (non-streaming).
- **Concurrency:** One request at a time per worker (VideoGenerator is not re-entrant). Scale throughput by running multiple workers.

<Info>
`worker.py` defaults to `--attention-backend VIDEO_SPARSE_ATTN` and routes `VSA_sparsity=0.8` through FastVideo's typed `PipelineSelection.experimental` config. Keep this backend for FastWan 2.1 models; forcing `TORCH_SDPA` can instantiate a non-VSA Wan block and fail checkpoint loading. Use `--attention-backend TORCH_SDPA` for the LTX-2 compatibility path validated by the B300 smoke test.
</Info>

## Kubernetes Deployment

Kubernetes is the recommended path for running FastVideo on Dynamo. The steps below build and push the runtime image, deploy the aggregated worker, and send a first request. For a single-node development workflow, see [Local Deployment](#local-deployment) at the bottom of this page.

### Deployment Files

| File | Description |
|---|---|
| `agg.yaml` | Base aggregated deployment (Frontend + `FastVideoWorker`) |
| `agg_user_workload.yaml` | Same deployment with `user-workload` tolerations and `imagePullSecrets` |
| `huggingface-cache-pvc.yaml` | Shared HF cache PVC for model weights |
| `dynamo-platform-values-user-workload.yaml` | Optional Helm values for clusters with tainted `user-workload` nodes |

### Prerequisites

- Dynamo Kubernetes Platform installed
- GPU-enabled Kubernetes cluster
- A container registry you can push the FastVideo runtime image to
- Optional HF token secret (for gated models)

<Steps>

<Step title="Build and push the FastVideo runtime image">

The runtime image is built from the [`Dockerfile`](https://github.com/ai-dynamo/dynamo/blob/main/examples/diffusers/Dockerfile):

- Base image: `nvidia/cuda:13.1.1-devel-ubuntu24.04`
- Installs [FastVideo](https://github.com/hao-ai-lab/FastVideo) `0.2.0` from PyPI, which provides the `fastvideo.api` typed surface and NVFP4 transformer quantization support
- Installs `ai-dynamo==1.3.0.post1` with `/v1/videos` support

Build and push the image:

```bash
docker build examples/diffusers/ -t <my-registry/fastvideo-runtime:my-tag>
docker push <my-registry/fastvideo-runtime:my-tag>
```

<Note>
A from-source [flash-attention](https://github.com/RandNMR73/flash-attention) (FA4) build is deferred. The worker runs on FastVideo's default attention backends without it.
</Note>

</Step>

<Step title="Create the Hugging Face token secret (optional)">

Only required for gated models:

```bash
export NAMESPACE=<your-namespace>
export HF_TOKEN=<your-hf-token>
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN=${HF_TOKEN} \
  -n ${NAMESPACE}
```

</Step>

<Step title="Apply the cache PVC and deployment">

Mounting a shared Hugging Face cache PVC means model weights are downloaded once and reused across pod restarts.

```bash
cd <dynamo-root>/examples/diffusers/deploy
export NAMESPACE=<your-namespace>

kubectl apply -f huggingface-cache-pvc.yaml -n ${NAMESPACE}
kubectl apply -f agg.yaml -n ${NAMESPACE}
```

For clusters with tainted `user-workload` nodes and private registry pulls, set your pull secret name and image in `agg_user_workload.yaml`, then apply that variant instead:

```bash
kubectl apply -f huggingface-cache-pvc.yaml -n ${NAMESPACE}
kubectl apply -f agg_user_workload.yaml -n ${NAMESPACE}
```

To swap the image on an existing deployment quickly:

```bash
export DEPLOYMENT_FILE=agg.yaml
export FASTVIDEO_IMAGE=<my-registry/fastvideo-runtime:my-tag>

yq '(.spec.components[].podTemplate.spec.containers[] | select(.name == "main") | .image) = env(FASTVIDEO_IMAGE)' \
  ${DEPLOYMENT_FILE} > ${DEPLOYMENT_FILE}.generated

kubectl apply -f ${DEPLOYMENT_FILE}.generated -n ${NAMESPACE}
```

</Step>

<Step title="Verify and access the deployment">

```bash
kubectl get dgd -n ${NAMESPACE}
kubectl get pods -n ${NAMESPACE}
kubectl logs -n ${NAMESPACE} -l nvidia.com/dynamo-component=FastVideoWorker
```

Port-forward the Frontend Service:

```bash
kubectl port-forward -n ${NAMESPACE} svc/fastvideo-agg-frontend 8000:8000
```

</Step>

<Step title="Send a test request">

<Note>
If this is the first request after startup, expect it to take longer while warmup completes. See [Warmup Time](#warmup-time) for details.
</Note>

```bash
curl -s -X POST http://localhost:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
    "prompt": "A cinematic drone shot over a snowy mountain range at sunrise",
    "size": "256x256",
    "response_format": "b64_json",
    "nvext": {
      "fps": 8,
      "num_frames": 8,
      "num_inference_steps": 1,
      "guidance_scale": 1.0,
      "seed": 10
    }
  }' > response.json

# Linux
jq -r '.data[0].b64_json' response.json | base64 --decode > output.mp4

# macOS
jq -r '.data[0].b64_json' response.json | base64 -D > output.mp4
```

### FullHD Video with Audio (LTX-2)

LTX-2 models support native audio generation alongside video. LTX-2 requires width and height divisible by 32, so FullHD requests use `1920x1088` rather than `1920x1080`.

Start the local example with an LTX-2 model:

```bash
cd <dynamo-root>/examples/diffusers/local

MODEL=FastVideo/LTX2-Distilled-Diffusers \
WORKER_EXTRA_ARGS="--attention-backend TORCH_SDPA --fp4-quantization" \
./run_local.sh
```

Send the request from another terminal:

```bash
curl -s -X POST http://localhost:8000/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "FastVideo/LTX2-Distilled-Diffusers",
    "prompt": "A waterfall cascading into a forest pool, birds singing",
    "size": "1920x1088",
    "response_format": "b64_json",
    "nvext": {
      "fps": 24,
      "num_frames": 121,
      "num_inference_steps": 5,
      "guidance_scale": 1.0,
      "seed": 42
    }
  }'
```

FastVideo exposes generated audio and `audio_sample_rate` on its Python result object. This Dynamo worker returns the saved MP4 in `data[0].b64_json`, with FastVideo muxing the generated 24 kHz audio into the MP4 output.

<Note>
LTX-2 refine pipeline flags such as `ltx2_refine_enabled`, `ltx2_refine_upsampler_path`, and per-component compile settings are not yet exposed through FastVideo's typed API config.
</Note>

</Step>

</Steps>

## Warmup Time

On first start, workers download model weights. When `--torch-compile` is enabled, compile/warmup steps can push the first ready time to roughly **10–20 minutes** (hardware-dependent). After the first successful compiled response, the second request can still take around **35 seconds** while runtime caches finish warming up; steady-state performance is typically reached from the third request onward.

<Tip>
The shared Hugging Face cache PVC applied in the [Kubernetes Deployment](#kubernetes-deployment) steps means weights are downloaded once and reused across pod restarts, so warmup is only paid in full on the very first start.
</Tip>

## Worker Configuration Reference

<Tabs>
<Tab title="CLI Flags">

Flags passed to `worker.py`:

<ParamField path="--model, --model-path" type="string" default="FastVideo/FastWan2.1-T2V-1.3B-Diffusers">
  HuggingFace model path.
</ParamField>
<ParamField path="--num-gpus" type="int" default="1">
  Number of GPUs for distributed inference.
</ParamField>
<ParamField path="--discovery-backend" type="string">
  Dynamo discovery backend. Choices: `etcd`, `file`, `mem`, and `kubernetes`. Defaults to the environment, then Kubernetes or file discovery.
</ParamField>
<ParamField path="--attention-backend" type="string" default="VIDEO_SPARSE_ATTN">
  Sets `FASTVIDEO_ATTENTION_BACKEND`. Choices: `FLASH_ATTN`, `TORCH_SDPA`, `SAGE_ATTN`, `SAGE_ATTN_THREE`, `VIDEO_SPARSE_ATTN`, `VMOBA_ATTN`, `SLA_ATTN`, `SAGE_SLA_ATTN`.
</ParamField>
<ParamField path="--vsa-sparsity" type="float" default="0.8 for VIDEO_SPARSE_ATTN">
  Sets `PipelineSelection.experimental["VSA_sparsity"]`. The worker omits this value for other attention backends unless explicitly set.
</ParamField>
<ParamField path="--torch-compile" type="flag" default="off">
  Enables FastVideo `CompileConfig`.
</ParamField>
<ParamField path="--torch-compile-backend" type="string" default="inductor">
  Sets the `torch.compile` backend.
</ParamField>
<ParamField path="--torch-compile-mode" type="string" default="max-autotune-no-cudagraphs">
  Sets the `torch.compile` mode. Choices: `default`, `reduce-overhead`, `max-autotune`, and `max-autotune-no-cudagraphs`.
</ParamField>
<ParamField path="--torch-compile-fullgraph, --no-torch-compile-fullgraph" type="flag" default="on">
  Controls fullgraph mode.
</ParamField>
<ParamField path="--torch-compile-dynamic, --no-torch-compile-dynamic" type="flag" default="off">
  Controls dynamic shapes.
</ParamField>
<ParamField path="--fp4-quantization" type="flag" default="off">
  Requests NVFP4 transformer quantization through `QuantizationConfig(transformer_quant="NVFP4")`. Confirm activation in worker logs before reporting FP4 results.
</ParamField>
<ParamField path="--enable-optimizations" type="flag" default="off">
  Backward-compatible shortcut for `--torch-compile --fp4-quantization`.
</ParamField>
<ParamField path="--use-fsdp-inference, --no-use-fsdp-inference" type="flag" default="off">
  Controls FastVideo Fully Sharded Data Parallel (FSDP) inference.
</ParamField>
<ParamField path="--dit-cpu-offload, --no-dit-cpu-offload" type="flag" default="on">
  Controls Diffusion Transformer (DiT) CPU offload.
</ParamField>
<ParamField path="--dit-layerwise-offload, --no-dit-layerwise-offload" type="flag" default="on">
  Controls layerwise DiT CPU offload.
</ParamField>
<ParamField path="--vae-cpu-offload, --no-vae-cpu-offload" type="flag" default="on">
  Controls variational autoencoder (VAE) CPU offload.
</ParamField>
<ParamField path="--image-encoder-cpu-offload, --no-image-encoder-cpu-offload" type="flag" default="on">
  Controls image encoder CPU offload.
</ParamField>
<ParamField path="--text-encoder-cpu-offload, --no-text-encoder-cpu-offload" type="flag" default="on">
  Controls text encoder CPU offload.
</ParamField>
<ParamField path="--pin-cpu-memory, --no-pin-cpu-memory" type="flag" default="on">
  Controls pinned host memory for CPU offload transfers.
</ParamField>
<ParamField path="--disable-autocast, --no-disable-autocast" type="flag" default="off">
  Controls autocast in FastVideo denoising and decoding paths.
</ParamField>
<ParamField path="--default-size" type="string" default="1280x720">
  Default request dimensions.
</ParamField>
<ParamField path="--default-seconds" type="int" default="5">
  Default request duration in seconds.
</ParamField>
<ParamField path="--default-fps" type="int" default="24">
  Default request frame rate.
</ParamField>
<ParamField path="--default-num-frames" type="int" default="125">
  Default frame count.
</ParamField>
<ParamField path="--default-num-inference-steps" type="int" default="50">
  Default diffusion inference steps.
</ParamField>
<ParamField path="--default-guidance-scale" type="float" default="1.0">
  Default classifier-free guidance scale.
</ParamField>
<ParamField path="--default-seed" type="int">
  Default random-number-generator seed. When unset, FastVideo uses its preset.
</ParamField>
<ParamField path="--max-video-width" type="int" default="4096">
  Rejects wider requests before calling FastVideo.
</ParamField>
<ParamField path="--max-video-height" type="int" default="4096">
  Rejects taller requests before calling FastVideo.
</ParamField>
<ParamField path="--max-num-frames" type="int" default="1024">
  Rejects requests whose resolved frame count exceeds this cap.
</ParamField>
<ParamField path="--max-num-inference-steps" type="int" default="200">
  Rejects requests whose inference-step count exceeds this cap.
</ParamField>
<ParamField path="--output-dir" type="string" default="$XDG_RUNTIME_DIR/dynamo-fastvideo/outputs or ~/.cache/dynamo/fastvideo/outputs">
  Directory for generated MP4 staging files.
</ParamField>

</Tab>
<Tab title="Request Parameters (nvext)">

Fields nested under `nvext` in the `/v1/videos` request body:

<ParamField path="fps" type="int" default="24">
  Frames per second.
</ParamField>
<ParamField path="num_frames" type="int" default="125">
  Total frames; overrides `fps * seconds` when set.
</ParamField>
<ParamField path="num_inference_steps" type="int" default="50">
  Diffusion inference steps.
</ParamField>
<ParamField path="guidance_scale" type="float" default="1.0">
  Classifier-free guidance scale.
</ParamField>
<ParamField path="seed" type="int">
  Random-number-generator seed override for reproducibility. When unset, FastVideo uses its preset.
</ParamField>
<ParamField path="negative_prompt" type="string">
  Text to avoid in generation.
</ParamField>

</Tab>
<Tab title="Environment Variables">

<ParamField path="FASTVIDEO_VIDEO_CODEC" type="string" default="libx264">
  Video codec for MP4 encoding.
</ParamField>
<ParamField path="FASTVIDEO_X264_PRESET" type="string" default="ultrafast">
  x264 encoding speed preset.
</ParamField>
<ParamField path="FASTVIDEO_ATTENTION_BACKEND" type="string" default="VIDEO_SPARSE_ATTN">
  Attention backend; `worker.py` sets this from `--attention-backend` and validates `FLASH_ATTN`, `TORCH_SDPA`, `SAGE_ATTN`, `SAGE_ATTN_THREE`, `VIDEO_SPARSE_ATTN`, `VMOBA_ATTN`, `SLA_ATTN`, and `SAGE_SLA_ATTN`.
</ParamField>
<ParamField path="FASTVIDEO_STAGE_LOGGING" type="string" default="1">
  Enable per-stage timing logs.
</ParamField>
<ParamField path="FASTVIDEO_LOG_LEVEL" type="string">
  Set to `DEBUG` for verbose logging.
</ParamField>

</Tab>
</Tabs>

## Troubleshooting

### Hardware Support

The worker checks the GPU compute capability at startup and fails fast when the selected attention backend cannot run on the detected hardware:

| Configuration | Minimum compute capability | Notes |
|---|---|---|
| FastWan 2.1 + `VIDEO_SPARSE_ATTN` (default) | 9.0 | `fastvideo-kernel` compiles its Video Sparse Attention (VSA) kernels for sm90a and falls back to a Triton implementation on other architectures. Pre-Hopper GPUs, such as sm86, fail at runtime. FastWan 2.1 checkpoints contain VSA-specific layers, so `TORCH_SDPA` is not a fallback for this model. Validated on B300 (sm103) and RTX 5090 (sm120) |
| LTX-2 + `TORCH_SDPA` | None specific | Compatibility path for GPUs below compute capability 9.0 |
| `--fp4-quantization` (NVFP4) | 10.0 | On older GPUs, the worker logs a warning and continues without NVFP4 quantization |

| Symptom | Cause | Fix |
|---|---|---|
| 10–20 min wait on first start with `--torch-compile` enabled | Model download + `torch.compile` warmup | Expected behavior; subsequent starts are faster if weights are cached |
| ~35 s second request | Runtime caches still warming | Steady-state performance from third request onward |
| Lower throughput than expected on Blackwell GPUs | NVFP4 and compile are opt-in | Pass `--fp4-quantization` and, if needed, `--torch-compile`; confirm NVFP4 activation in worker logs |
| FastWan startup fails with a missing `to_gate_compress` checkpoint parameter | FastWan 2.1 checkpoints expect the VSA Wan block | Use `--attention-backend VIDEO_SPARSE_ATTN --vsa-sparsity 0.8`; do not force `TORCH_SDPA` for FastWan 2.1 |
| Startup or import failure after enabling FP4, compile, or another attention backend | NVFP4 and some attention backends depend on specific hardware and software support | Re-run `worker.py` without `--torch-compile --fp4-quantization`; for LTX-2, use `--attention-backend TORCH_SDPA` |

## Local Deployment

For single-node development you can run FastVideo directly with Docker Compose or a host-local script instead of Kubernetes.

### Prerequisites

**For Docker Compose:**

- Docker Engine 26.0+
- Docker Compose v2
- NVIDIA Container Toolkit

**For host-local script:**

- Python environment with Dynamo + FastVideo dependencies installed
- CUDA-compatible GPU runtime available on host

### Option 1: Docker Compose

The Compose file builds from the same [`Dockerfile`](https://github.com/ai-dynamo/dynamo/blob/main/examples/diffusers/Dockerfile) used for the Kubernetes runtime image and exposes the API on `http://localhost:8000`.

```bash
cd <dynamo-root>/examples/diffusers/local

# Start 4 workers on GPUs 0..3
COMPOSE_PROFILES=4 docker compose up --build
```

### Option 2: Host-Local Script

```bash
cd <dynamo-root>/examples/diffusers/local
./run_local.sh
```

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `PYTHON_BIN` | `python3` | Python interpreter |
| `MODEL` | `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` | HuggingFace model path |
| `NUM_GPUS` | `1` | Number of GPUs |
| `DYN_HTTP_PORT` | `8000` | Frontend HTTP port |
| `WORKER_EXTRA_ARGS` | — | Extra flags for `worker.py` (for example, `--attention-backend VIDEO_SPARSE_ATTN --vsa-sparsity 0.8`) |
| `FRONTEND_EXTRA_ARGS` | — | Extra flags for `dynamo.frontend` |

Example:

```bash
MODEL=FastVideo/FastWan2.1-T2V-1.3B-Diffusers \
NUM_GPUS=1 \
DYN_HTTP_PORT=8000 \
WORKER_EXTRA_ARGS="--attention-backend VIDEO_SPARSE_ATTN --vsa-sparsity 0.8" \
./run_local.sh
```

<Note>
FastVideo worker flags are not `dynamo.frontend` flags, so pass non-default worker configuration through `WORKER_EXTRA_ARGS`.
</Note>

Validated B300 smoke-test worker configurations:

| Model | Base worker flags | FP4 worker flags |
|---|---|---|
| `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` | `--attention-backend VIDEO_SPARSE_ATTN --vsa-sparsity 0.8` | `--attention-backend VIDEO_SPARSE_ATTN --vsa-sparsity 0.8 --fp4-quantization` |
| `FastVideo/LTX2-Distilled-Diffusers` | `--attention-backend TORCH_SDPA` | `--attention-backend TORCH_SDPA --fp4-quantization` |

<Note>
The FastWan FP4 configuration completed the smoke request, but the worker log did not show the NVFP4 weight-conversion marker. Treat `--fp4-quantization` as requested, not independently confirmed, for FastWan until the FastVideo logs expose that confirmation.
</Note>

The script writes logs to:

- `.runtime/logs/worker.log`
- `.runtime/logs/frontend.log`

## Source Code

The example source lives at [`examples/diffusers/`](https://github.com/ai-dynamo/dynamo/tree/main/examples/diffusers) in the Dynamo repository.

## See Also

- [Text-to-Video with vLLM-Omni](text-to-video.md#vllm-omni) — vLLM-Omni video generation
- [Text-to-Video with SGLang](text-to-video.md#sglang) — SGLang video generation worker
- [Text-to-Video with TensorRT-LLM](text-to-video.md#tensorrt-llm) — TensorRT-LLM diffusion quick start
- [Diffusion Overview](../overview.md) — Full backend support matrix

</Tab>

<Tab title="vLLM-Omni">

<Anchor id="vllm-omni" />

Text-to-video generation runs a vLLM-Omni worker with `--output-modalities video`.

## Tested Models

| Model | Notes |
|---|---|
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Default model (1 GPU) |
| `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | |
| `MiniMaxAI/MiniMax-H3` | Joint 24-FPS video and 32-kHz stereo audio; requires the dedicated [MiniMax-H3 workflow](#minimax-h3) and 4 B200 GPUs |

To run a non-default model, pass `--model` to the launch script:

```bash
bash examples/backends/vllm/launch/agg_omni_video.sh --model Wan-AI/Wan2.2-T2V-A14B-Diffusers
```

## Launch

Launch using the provided script with `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`:

```bash
bash examples/backends/vllm/launch/agg_omni_video.sh
```

## Generate a Video

Generate a video via `/v1/videos/sync`:

```bash
curl -s http://localhost:8000/v1/videos/sync \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "prompt": "A drone flyover of a mountain landscape",
    "seconds": 2,
    "size": "832x480",
    "response_format": "url"
  }'
```

The response returns a video URL or base64 data depending on `response_format` (e.g. `{"object": "video", "status": "completed", "data": [{"url": "file:///tmp/dynamo_media/videos/req-abc123.mp4"}]}`).

## MiniMax-H3

The initial MiniMax-H3 qualification serves text-to-video-and-audio (T2VA) with
one aggregated diffusion worker. The launcher passes `--task-type fl2va`, which
loads only H3's FL2VA checkpoint partition. Dynamo's standard image stays on
its VP9-only media stack, so build the opt-in video-audio overlay to mux H.264
video and AAC audio:

```bash
export DYN_H3_DYNAMO_REVISION="$(git rev-parse HEAD)"
export DYN_H3_BASE_IMAGE="dynamo:${DYN_H3_DYNAMO_REVISION}-vllm-runtime"
export DYN_H3_IMAGE="dynamo:minimax-h3-${DYN_H3_DYNAMO_REVISION}"

python container/render.py --framework vllm --target runtime --output-short-filename
docker build -t "$DYN_H3_BASE_IMAGE" -f container/rendered.Dockerfile .
docker build \
  --build-arg BASE_IMAGE="$DYN_H3_BASE_IMAGE" \
  -f examples/backends/vllm/omni/video_audio.Dockerfile \
  -t "$DYN_H3_IMAGE" .
export DYN_H3_IMAGE_REF="$(docker image inspect --format '{{.Id}}' "$DYN_H3_IMAGE")"
```

Start a shell with exactly four B200 GPUs visible. The commands pass the tested
source revision and image ID into the qualification record:

```bash
container/run.sh \
  --image "$DYN_H3_IMAGE" \
  --gpus device=0,1,2,3 \
  --mount-workspace \
  -e DYN_H3_DYNAMO_REVISION \
  -e DYN_H3_IMAGE_REF \
  -e DYN_H3_MODEL \
  -e DYN_H3_MODEL_PATH \
  -e DYN_H3_MODEL_REVISION \
  -e DYN_H3_FASTH3_LORA_PATH \
  -e DYN_H3_FASTH3_VARIANT \
  -e DYN_H3_FASTVIDEO_VSA_TOPK \
  -e HF_TOKEN \
  -it
```

Launch the profile inside the container. It uses four-way Ulysses and text-encoder tensor
parallelism while keeping VAE patch parallelism at one, so small supported
resolutions such as 448x256 still have at least one tile per participating
rank. Larger resolutions can opt into four-way VAE patch parallelism with
`DYN_H3_VAE_PATCH_PARALLEL_SIZE=4`:

```bash
bash examples/backends/vllm/launch/agg_omni_minimax_h3.sh \
  > /tmp/dynamo-minimax-h3.log 2>&1 &
```

When an offline cache contains only H3's `FL2VA/` partition, set
`DYN_H3_MODEL_PATH` to that partition directory. The launcher keeps
`DYN_H3_MODEL` as the public API model name and passes the local partition as
the engine path.

To use the four-step Dense FastH3 adapter, download and pin the startup adapter:

```bash
export DYN_H3_FASTH3_LORA_PATH="$(hf download \
  FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA \
  dense-datafree/adapter_model.safetensors \
  --revision bcf40ca6f457ed66f8badf13514943e390205fca)"
```

The launcher fuses this adapter into the checkpoint at load time. It is not a
request-time LoRA and cannot be combined with another request-time adapter.
The qualification script verifies the adapter SHA-256, requests four inference
steps, omits request scheduler-shift overrides, and records request duration and
adapter provenance. FastH3 v1 is T2VA-only and does not support CPU or layerwise
offload.

To use FastH3 with Variable Sparse Attention (VSA), download a VSA adapter and
identify the variant to the launcher and qualification script:

```bash
export DYN_H3_FASTH3_VARIANT=vsa-datafree
export DYN_H3_FASTH3_LORA_PATH="$(hf download \
  FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA \
  vsa-datafree/adapter_model.safetensors \
  --revision bcf40ca6f457ed66f8badf13514943e390205fca)"
```

This path requires vLLM-Omni `v0.29.0rc1` or later. The video-audio overlay
pins `fastvideo-kernel==0.3.5`. For a `vsa-*` adapter, the launcher selects
`FASTVIDEO_VSA` and uses the portable Triton route, retaining 64 key/value
blocks per query block. Override the top-k value with
`DYN_H3_FASTVIDEO_VSA_TOPK`. FastH3 VSA supports pure Ulysses sequence
parallelism; ring and all-gather degrees must remain 1. Check the first-forward
worker logs for `FASTVIDEO_VSA H3 routing` and verify that it does not fall back
to dense SDPA.

Run the supplied end-to-end qualification against the same worker. It requests
a 10-second clip, then verifies a non-empty H.264 stream at 24 FPS and a
non-silent 32-kHz stereo AAC stream:

```bash
export DYN_H3_QUAL_DIR=/tmp/dynamo_minimax_h3_qualification
bash examples/backends/vllm/launch/validate_omni_minimax_h3.sh
```

```json
{
  "model": "MiniMaxAI/MiniMax-H3",
  "prompt": "A cat playing Canon in D on a grand piano.",
  "size": "448x256",
  "response_format": "url",
  "output_format": "mp4",
  "nvext": {
    "fps": 24,
    "num_inference_steps": 50,
    "seed": 42
  },
  "task": "t2va",
  "duration": 10.0,
  "flow_shift": 12.0,
  "audio_flow_shift": 3.0,
  "aspect_ratio": "16:9"
}
```

The launcher pins model revision `42ed227ee7df40d41602854ae760620d6eb651fe`.
Set `DYN_H3_MODEL_REVISION` to test another revision. Dynamo preserves
unrecognized top-level video fields and the vLLM-Omni adapter merges them into
the pipeline's `extra_args`, where the upstream model validates them. Client
libraries that expose an `extra_body` option can use it to add these top-level
fields; do not send a literal nested `extra_body` object. Generated responses
report `fps` and `audio_sample_rate` for each MP4. The qualification output
records the exact Dynamo revision, container image ID, model revision, package
versions, visible GPU models, request, media checksum, and stream probe data.

First/last-frame FL2VA and reference-driven Ref2VA are not part of this initial
qualification. They additionally require typed image, video, and audio input
references.

## Request Parameters (`nvext`)

The `/v1/videos/sync` endpoint also accepts NVIDIA extensions via the `nvext` field for fine-grained control:

<ParamField path="nvext.fps" type="int" default="24">
  Frames per second.
</ParamField>
<ParamField path="nvext.num_frames" type="int">
  Number of frames (overrides `fps * seconds`).
</ParamField>
<ParamField path="nvext.negative_prompt" type="string">
  Negative prompt for guidance.
</ParamField>
<ParamField path="nvext.num_inference_steps" type="int" default="50">
  Number of denoising steps.
</ParamField>
<ParamField path="nvext.guidance_scale" type="float" default="5.0">
  CFG guidance scale.
</ParamField>
<ParamField path="nvext.seed" type="int">
  Random seed for reproducibility.
</ParamField>

<Note>
The `nvext.boundary_ratio` and `nvext.guidance_scale_2` fields apply to the dual-expert MoE schedule used in image-to-video. See [Image-to-Video with vLLM-Omni](image-to-video.md#vllm-omni).
</Note>

## See Also

- [Cosmos3 Nano example](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/omni/cosmos3/README.md) — experimental short-clip generation and reference conditioning
- [Image-to-Video with vLLM-Omni](image-to-video.md#vllm-omni) — animate a source image with the video generation API
- [Text-to-Video with SGLang](text-to-video.md#sglang)
- [Text-to-Video with TensorRT-LLM](text-to-video.md#tensorrt-llm)
- [Text-to-Video with FastVideo](text-to-video.md#fastvideo)
- [vLLM-Omni Configuration reference](../../../reference/backends/vllm-omni-configuration.mdx)

</Tab>
<Tab title="SGLang">

<Anchor id="sglang" />

Video generation workers produce videos from text prompts using SGLang's `DiffGenerator` with frame-to-video encoding, via the `--video-generation-worker` flag. The same worker also supports [image-to-video](image-to-video.md#sglang).

## Launch

```bash
cd $DYNAMO_HOME/examples/backends/sglang
./launch/text-to-video-diffusion.sh
```

Use `--wan-size 1b` (default, 1 GPU) or `--wan-size 14b` (2 GPUs). See the launch script for all configuration options.

## Generate a Video

```bash
curl http://localhost:8000/v1/videos/sync \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Roger Federer winning his 19th grand slam",
    "model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "seconds": 2,
    "size": "832x480",
    "response_format": "url",
    "nvext": {
      "fps": 8,
      "num_frames": 17,
      "num_inference_steps": 50
    }
  }'
```

## Serve with `sglang serve`'s settings

The video generation worker builds its `DiffGenerator` from a few LLM-style flags, so it cannot run a diffusion recipe's parallel layout (Ulysses, CFG parallel), warmup, or output settings. `dynamo.sglang.video_inproc` takes the `sglang serve` command line after `--` and runs SGLang's diffusion runtime inside the Dynamo worker the way `sglang serve` runs it, without SGLang's HTTP server:

```bash
python -m dynamo.sglang.video_inproc -- serve --model-type diffusion <sglang serve flags>
```

With the frontend's [video jobs](../../../reference/components/frontend-configuration.mdx#video-jobs) on, the worker names each job with SGLang's job id and reports its progress. Set `DYN_VIDEO_JOBS_FILE_ROOT` to a directory that holds SGLang's output directory, on the same host, to hand each video to the frontend as a file instead of base64. The worker sends SGLang the request's OpenAI fields and its other top-level fields as they are. It does not map the `nvext` generation settings, so send SGLang's own field names, such as `num_frames` or `num_inference_steps`, at the top level.

## See Also

- [Image-to-Video with SGLang](image-to-video.md#sglang)
- [Text-to-Video with vLLM-Omni](text-to-video.md#vllm-omni)
- [Text-to-Video with TensorRT-LLM](text-to-video.md#tensorrt-llm)
- [SGLang Examples](../../../recipes/cli-templates/sglang.mdx)

</Tab>
<Tab title="TensorRT-LLM">

<Anchor id="tensorrt-llm" />

TensorRT-LLM supports **experimental** text-to-video generation through the `--modality video_diffusion` flag. See the [Diffusion Overview](../overview.md) for requirements and installation (including the ffmpeg/imageio setup needed for MP4 encoding).

## Supported Models

| Diffusers Pipeline | Description | Example Model |
|--------------------|-------------|---------------|
| `WanPipeline` | Wan 2.1/2.2 Text-to-Video | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` |

The pipeline type is **auto-detected** from the model's `model_index.json` — no `--model-type` flag is needed.

## Launch

```bash
python -m dynamo.trtllm \
  --modality video_diffusion \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --media-output-fs-url file:///tmp/dynamo_media
```

## Generate a Video

Video generation uses the `/v1/videos/sync` endpoint:

```bash
curl -X POST http://localhost:8000/v1/videos/sync \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cat playing piano",
    "model": "wan_t2v",
    "seconds": 4,
    "size": "832x480",
    "nvext": {
      "fps": 24
    }
  }'
```

## Configuration

For the full flag surface (quantization, TeaCache, torch.compile, attention backend, and request defaults), see the [TensorRT-LLM Configuration reference](../../../reference/backends/tensorrt-llm-configuration.mdx#diffusion-experimental).

## Serve with `trtllm-serve`'s settings

The worker builds VisualGen from its own diffusion flags and fills in requests with its own defaults, so it cannot run a `trtllm-serve` recipe as `trtllm-serve` runs it. Start the worker with `--visual-gen-args` and the recipe's `--visual_gen_args` YAML file. VisualGen is then configured from that file, and the worker handles each request with TensorRT-LLM's own code for `POST /v1/videos`, from the request fields, defaults, and checks to the encoder settings:

```bash
python -m dynamo.trtllm \
  --modality video_diffusion \
  --model <model path> \
  --visual-gen-args <visual_gen_args YAML file> \
  --media-output-fs-url file:///dev/shm/dynamo-media
```

The worker sends TensorRT-LLM the request's OpenAI fields and its other top-level fields as they are, with `output_format` as trtllm-serve's `format`. It does not map the `nvext` generation settings, so send trtllm-serve's own field names, such as `num_frames` or `seed`, at the top level. A field that trtllm-serve does not know fails the request.

With the frontend's [video jobs](../../../reference/components/frontend-configuration.mdx#video-jobs) on, the worker names each job with an id of trtllm-serve's form (`video_<hex>`) and reports the job as `queued` when the engine accepts it. Set `DYN_VIDEO_JOBS_FILE_ROOT` to a directory that holds the worker's media store (`--media-output-fs-url`), on the same host, to hand each video to the frontend as a file instead of base64: the worker writes the video into the store, and the frontend takes the file over without a copy. TensorRT-LLM cannot stop a request that its engine has accepted. A cancelled job ends at once, and the engine finishes the video, which the worker drops.

## Serve beside an unmodified `trtllm-serve`

Dynamo can also serve video from `trtllm-serve` itself, started with its usual command. TensorRT-LLM's sidecar uses OpenEngine gRPC, which has no video generation call, so the video sidecar uses `trtllm-serve`'s video API instead. The sidecar loads no model and needs no GPU. It registers the model once `trtllm-serve` answers `/health`, sends each request to `POST /v1/videos`, follows the job with `GET /v1/videos/{id}`, and deletes `trtllm-serve`'s job once it has the video:

```bash
TRTLLM_MEDIA_STORAGE_PATH=/dev/shm/trtllm-media \
  trtllm-serve <model path> --visual_gen_args <visual_gen_args YAML file> \
  --host 127.0.0.1 --port 8001 &

python -m dynamo.trtllm.sidecar --video \
  --model <model path> \
  --trtllm-url http://127.0.0.1:8001 \
  --trtllm-media-dir /dev/shm/trtllm-media
```

`python -m dynamo.trtllm --modality video_diffusion --trtllm-url <url>` starts the same worker. It needs an image with TensorRT-LLM installed, but not the model's weights.

Request fields and video jobs work as for the worker started with `--visual-gen-args`, and each job keeps `trtllm-serve`'s job id. With `--trtllm-media-dir`, run the sidecar on `trtllm-serve`'s host: it reads each video from the media store instead of over HTTP, and for `response_format: url` it hands the video over by path, under a name of its own in `<media dir>/dynamo`. Set `DYN_VIDEO_JOBS_FILE_ROOT` to a directory that holds the media store to have the frontend take each video over as a file. Without `--trtllm-media-dir`, the sidecar downloads each video from `trtllm-serve` and returns it as base64.

The sidecar reads a job's status every `--sidecar-slow-poll-ms` (50 ms) until `trtllm-serve` starts encoding the video, then every `--sidecar-poll-ms` (5 ms). Two options end the wait sooner:

- `--sidecar-status-wait-ms N` asks `trtllm-serve` to hold each status read until the job ends, for up to N milliseconds. A `trtllm-serve` that does not hold status reads answers at once, and the sidecar polls.
- `--sidecar-watch` (Linux) watches the media store and ends the wait as soon as the video gets its final name. It needs a `trtllm-serve` that writes each video elsewhere and gives it its final name only once it is complete (TensorRT-LLM 1.4.0rc8 and later). An older one writes the video in place, where the sidecar could read it unfinished.

A cancelled request ends at once: the sidecar deletes `trtllm-serve`'s job, which removes its record and its files. As with the in-process worker, the engine finishes the video.

## Limitations

- Diffusion is experimental and not recommended for production use.
- Only text-to-video and text-to-image are supported in this release (image-to-video planned).
- Requires a GPU with sufficient VRAM for the diffusion model.

## See Also

- [Text-to-Video with vLLM-Omni](text-to-video.md#vllm-omni)
- [Text-to-Video with SGLang](text-to-video.md#sglang)
- [Text-to-Video with FastVideo](text-to-video.md#fastvideo)
- [Text-to-Image with TensorRT-LLM](text-to-image.md#tensorrt-llm)

</Tab>
</Tabs>
