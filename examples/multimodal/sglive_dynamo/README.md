<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Route SGLive model calls through NVIDIA Dynamo

**Experimental.** The [SGLive gateway](https://github.com/sgl-project/sglang-omni/tree/b6180c435fa44583813609f1d7b659f269342156/examples/sglive)
owns the browser WebSocket, voice activity detection, intent decisions and browser actions.
Give each model stage its own Dynamo frontend to route requests across that stage's replicas.

| Stage | Gateway request | Dynamo frontend | Engine |
|---|---|---|---|
| Automatic speech recognition (ASR) | WAV upload to `/v1/audio/transcriptions` | 8102, `openai` | SGLang-Omni HTTP |
| Intent | Text and tools to `/v1/chat/completions` | 8103, `sglang` | SGLang gRPC |
| Screen | Inline screenshot to `/v1/chat/completions`, streamed reply | 8104, `sglang` | SGLang gRPC |

## Start the engines

Use a Dynamo build with the direct OpenAI plugin, SGLang v0.5.23 or later with its Rust server,
and SGLang-Omni from the linked revision. The commands assume three GPUs and use smaller
chat models than the [upstream launcher](https://github.com/sgl-project/sglang-omni/blob/b6180c435fa44583813609f1d7b659f269342156/examples/sglive/scripts/serve_models.sh).
Run each command in its own terminal on the same host. Set the ASR model name explicitly
because Dynamo discovers the ID returned by `/v1/models`.

```bash
CUDA_VISIBLE_DEVICES=0 sgl-omni serve --host 127.0.0.1 --port 28902 \
  --model-path Qwen/Qwen3-ASR-1.7B --model-name Qwen/Qwen3-ASR-1.7B

CUDA_VISIBLE_DEVICES=1 SGLANG_RUST_SERVER=1 python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B --host 127.0.0.1 --port 28903 \
  --grpc-port 30003 --incremental-streaming-output

CUDA_VISIBLE_DEVICES=2 SGLANG_RUST_SERVER=1 python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-VL-2B-Instruct --host 127.0.0.1 --port 28904 \
  --grpc-port 30004 --incremental-streaming-output
```

## Start the frontends

Run each command in a separate Dynamo terminal. To add replicas, repeat `--engine-url`
on the corresponding frontend with another server hosting the same model.

```bash
python3 -m dynamo.frontend --direct --direct-backend openai \
  --engine-url http://127.0.0.1:28902 --http-host 127.0.0.1 --http-port 8102

python3 -m dynamo.frontend --direct --direct-backend sglang \
  --engine-url grpc://127.0.0.1:30003 --http-host 127.0.0.1 --http-port 8103

python3 -m dynamo.frontend --direct --direct-backend sglang \
  --engine-url grpc://127.0.0.1:30004 --http-host 127.0.0.1 --http-port 8104
```

## Check all three stages

Use Python with `httpx` and `Pillow>=10.1`. From the Dynamo repository root, pass a short
speech recording in WAV format. For example, record “Open settings” as `utterance.wav`.

```bash
python3 examples/multimodal/sglive_dynamo/smoke.py utterance.wav
```

Expect a transcript, an intent tool name or text, and a streamed description of a blue
Settings button. The script always sends the generated screenshot, regardless of the
intent. It checks response structure and stream completion and never executes actions.
You can override the six URL and model settings below for other deployments.

The smoke test ran with vLLM serving Qwen3-ASR-0.6B and two native SGLang gRPC mock
servers. The [SGLang adapter](https://github.com/ai-dynamo/dynamo/blob/main/lib/backends/sglang/src/protocol.rs)
accepts inline images. Real SGLang vision inference, SGLang-Omni ASR and browser
control with the models above remain unverified.

## Connect the SGLive gateway

Follow the upstream gateway dependency instructions and work in its `examples/sglive`
directory. The gateway uses `EXECUTOR_BASE_URL` for both chat stages. To give the
screenshot executor a separate URL, change one argument in
[`gateway/server.py`](https://github.com/sgl-project/sglang-omni/blob/b6180c435fa44583813609f1d7b659f269342156/examples/sglive/gateway/server.py).

```diff
         self.executor = Executor(
-            EXECUTOR_URL,
+            os.environ["VISION_BASE_URL"] if vision else EXECUTOR_URL,
             VISION_MODEL if vision else EXECUTOR_MODEL,
```

Run the gateway in browser mode. Keep the optional full-duplex audio service disabled.

```bash
export ASR_BASE_URL=http://127.0.0.1:8102/v1 ASR_MODEL=Qwen/Qwen3-ASR-1.7B
export EXECUTOR_BASE_URL=http://127.0.0.1:8103/v1 EXECUTOR_MODEL=Qwen/Qwen3-0.6B
export VISION_BASE_URL=http://127.0.0.1:8104/v1 VISION_MODEL=Qwen/Qwen3-VL-2B-Instruct
FRONT_WS=off DESKTOP=0 python3 -m uvicorn gateway.server:app --host 127.0.0.1 --port 8900
```

Open `http://127.0.0.1:8900` and ask the gateway to describe the bundled test page.
To use the unmodified gateway, point both chat stages at the vision frontend by setting
`EXECUTOR_BASE_URL=$VISION_BASE_URL` and `EXECUTOR_MODEL=$VISION_MODEL` before launch.
