<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Serve Laya with Dynamo

Run the pinned [Laya decision model](https://huggingface.co/convaiinnovations/laya/tree/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5) behind Dynamo's OpenAI `POST /v1/decisions` and Jev `POST /v1/systemone` APIs. The worker scores candidates with Laya's encoder and decision head. It does not expose a model-specific HTTP endpoint or require SGLang or vLLM.

## Prerequisites

Use Linux x86-64, Bash, Python 3.12, `uv`, `curl`, and one NVIDIA GPU with a driver compatible with CUDA 13.0. Follow [Building from Source](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md) to install Dynamo and its Python bindings from this checkout in a dedicated virtual environment. Start from the repository root with that environment active.

Install the PyTorch CUDA wheel before the other runtime packages:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130'
uv pip install -r examples/decision-model/laya/requirements.txt
```

If you have a shared Hugging Face cache, set `HF_HOME` before downloading. Fetch only the files used by the pinned root checkpoint:

```bash
laya_snapshot="$(python - <<'PY'
from pathlib import Path

from huggingface_hub import hf_hub_download

files = (
    "model.safetensors",
    "rl_agent_config.json",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)
paths = [
    hf_hub_download(
        "convaiinnovations/laya", name, revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
    )
    for name in files
]
print(Path(paths[0]).parent)
PY
)"
test -d "$laya_snapshot"
```

The worker verifies the checkpoint files before serving and loads them offline.

## Start the Frontend and Worker

In the same terminal where you set `laya_snapshot` (the launch terminal), run the following command block. Both processes share a fresh local discovery directory and use loopback addresses. The frontend enables both public routes on port 8000.

```bash
(
  set -eu
  DYN_FILE_KV="$(mktemp -d)"
  export DYN_FILE_KV
  export DYN_TCP_RPC_HOST=127.0.0.1 DYN_TCP_RESPONSE_STREAM_HOST=127.0.0.1
  export DYN_SYSTEM_HOST=127.0.0.1 DYN_SYSTEM_PORT=0

  python -m dynamo.frontend \
    --http-host 127.0.0.1 --http-port 8000 \
    --discovery-backend file --request-plane tcp --response-plane tcp --event-plane zmq \
    --namespace laya --router-mode round-robin --enable-systemone-api &
  laya_frontend_pid=$!
  trap 'kill -TERM "$laya_frontend_pid" 2>/dev/null || true; wait "$laya_frontend_pid" 2>/dev/null || true' EXIT

  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python examples/decision-model/laya/worker.py --model-path "$laya_snapshot"
)
```

Wait until `GET /v1/models` includes the exact model alias `convaiinnovations/laya`.

## Verify Both APIs

In a second terminal at the repository root, run:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/models

uv venv --python 3.12 .venv-laya-client
uv pip install --python .venv-laya-client/bin/python 'openai==3.26.0' 'typesafe-sdk==0.7.2'
.venv-laya-client/bin/python examples/decision-model/laya/smoke.py --origin http://127.0.0.1:8000
```

The smoke script uses the official OpenAI and Jev/TypeSafe SDKs. The OpenAI SDK takes the API root with `/v1`; the Jev/TypeSafe SDK takes the server origin without it.

## Profile Limits

- The worker accepts up to eight questions per request and two to eight candidates per question. It supports choice, predicate (Jev `noul`), and ordered score questions.
- Laya's rendered sequence limit is 512 tokens per question, with at most 192 tokens for the instructions and options. If packing would truncate evidence, instructions, or candidate text, Dynamo rejects the request before inference: HTTP 400 for OpenAI and HTTP 422 for Jev.
- The worker runs one evaluation at a time and does not generate tokens. The recipe does not cover multimodal input, batching across requests, or multi-GPU serving.

## Stop the Example

Press Ctrl-C in the launch terminal. The command block stops its frontend when it exits. Keep the downloaded checkpoint for subsequent runs.
