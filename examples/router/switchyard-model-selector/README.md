<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedded Switchyard model selection

Run the example binary from the Dynamo repository root. Its `main.rs` registers
the embedded Switchyard selector and starts the Global Frontend. The
selector loads its runner configuration once at startup. Relative route paths
resolve from the process working directory.

```sh
cargo run --locked -p dynamo-model-selector-switchyard --bin switchyard-global-frontend -- \
  --model-selector-config examples/router/switchyard-model-selector/selector.yaml \
  --pool local/dynamo/small=Qwen/Qwen3-0.6B@http://127.0.0.1:8001 \
  --pool local/dynamo/large=Qwen/Qwen3-1.7B@http://127.0.0.1:8002
```

Send an OpenAI Chat Completions request with model `auto`. Switchyard's
StageRouter inspects the chat history in process. Dynamo rewrites the model and
routes to a configured pool serving the selected target. Concrete model names
outside the Switchyard route list use the normal pool router directly.

Configure policies whose decision selects a single model and preserves the
request. The included StageRouter configuration makes its decision locally.

With both pools running, send a request to the frontend:

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

The example policy selects `Qwen/Qwen3-0.6B` for this request. A chat history
containing a critical tool error can select `Qwen/Qwen3-1.7B`.
