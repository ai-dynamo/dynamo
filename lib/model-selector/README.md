<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# `dynamo-model-selector`

Pluggable pre-routing model selection interface and adapters shared by Dynamo
frontends (`dynamo-global-frontend`, and extensible to `dynamo-llm`).

## Unified Interface

Frontends depend only on `ModelSelector` and provide a read-only
`ModelCatalogView` of their currently available concrete models. Three
deployment modes plug in behind the same trait:

1. **In-process / embedded** — Register custom Rust selectors (or an embedded
   Switchyard engine) in `ModelSelectorRegistry`, or use the built-in `static`
   route/header mapper.
2. **External HTTP/JSON webhook (`http`)** — Calls `POST <url>` with a
   sanitized JSON envelope (`requested_model`, `endpoint`, `headers`,
   `session`, `candidates`, optional raw `body`) and parses
   `{ "model": "...", "response_headers": {...}, "decision_id": "...", "metadata": ... }`.
3. **Envoy integration (`ext-proc` and `header`)**:
   - `ext-proc`: Tonic gRPC client speaking `envoy.service.ext_proc.v3.ExternalProcessor`
     directly to an unmodified `switchyard-preproc` (request-phase only, so
     streaming LLM responses do not hold `ext_proc` streams open).
   - `header`: Reads a trusted model header (default `X-Gateway-Model-Name`)
     stamped by an upstream Envoy or agentgateway `PreRouting` policy.

Every selector built through `ModelSelectorRegistry` is automatically wrapped
with `ResilientModelSelector` (deadline, circuit breaker, body-size guard,
`fail-closed` vs. `fallback` policy, and atomic counters).

## Tests

```bash
cargo test -p dynamo-model-selector
```
