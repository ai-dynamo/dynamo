<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sidecars: Agent Guide

A sidecar is a Rust process that runs next to an inference engine (vLLM,
SGLang, TensorRT-LLM or LPX) and translates between Dynamo and the engine's
native API. Anything that must be specialized to an engine belongs in its
sidecar, so the frontend and router can stay engine-agnostic.

For SGLang, vLLM, TensorRT-LLM, LPX and Triton, the code that translates is the engine in `lib/backends/<engine>` (`dynamo-sglang`, `dynamo-vllm`, `dynamo-trtllm`, `dynamo-lpx`, `dynamo-triton`). Their sidecar crates here hold the command line and the launcher, and host that engine in a Dynamo worker. This guide applies to those backend crates too; see [`lib/backends/AGENTS.md`](../backends/AGENTS.md).

## Layout

| Path | Contents |
|------|----------|
| `common/` | Code shared by all sidecar binaries: the command line, the runner and jemalloc. The engine connection is `dynamo_backend_common::transport` |
| `vllm/`, `sglang/`, `trtllm/`, `lpx/`, `triton/` | One crate per engine |
| `../backends/vllm/`, `../backends/sglang/`, `../backends/trtllm/`, `../backends/lpx/`, `../backends/triton/` | The vLLM, SGLang, TensorRT-LLM, LPX and Triton engines that their sidecar crates host |
| `testkit/` | Shared CPU integration tests: real sidecars against fake engines |
| `SUPPORT_NOTES.md` | User-visible limits; update it when you add or remove one |

Each engine crate uses the same folders: `src/` for code, `deploy/` for
Kubernetes manifests, and `launch/` for launch scripts. Do not add new folders.
Prefer a published contract crate (`vllm-proto`, `sglang-api-types`,
`openengine`) to vendoring. Vendored protobuf files go in the backend crate's
`proto/` folder, as in `lib/backends/triton/proto/`.

## Writing sidecar code

- **Let the engine own engine values.** Prefer values the engine reports, such
  as block size, context limit, parsers and model aliases. Do not add new
  calculations in the sidecar, where the copy goes stale when the engine
  changes. If the engine does not expose a value, add it to the engine's API.
- **Shared sidecar behavior goes in `common/`; engine behavior stays in its crate.**
  For SGLang, vLLM, TensorRT-LLM, LPX and Triton that crate is `lib/backends/<engine>`, not the sidecar crate. Code that several engines share goes in `dynamo-backend-common` (the engine connection is `dynamo_backend_common::transport`), not in `common/`: a backend crate cannot depend on `dynamo-sidecar-common`.

## Testing

- **Test production code.** Integration tests fake only the engine.
  Production crates never depend on testkit.
- **Keep the backends at parity.** Every backend should support the same
  features and pass the same tests. That is why integration tests are shared:
  one scenario checks the same behavior on every backend enrolled in it.

| Test | What it is | Use it when | Where it lives |
|------|------------|-------------|----------------|
| Unit | Calls a real function directly, without an engine or sockets | The behavior needs no I/O: parsing, conversion, state changes | Beside the production code |
| Integration | Runs real sidecar code over real sockets against a **Mocker**, a CPU fake engine. No GPU or model | The behavior is between the sidecar and its engine, or about the sidecar process (startup, discovery, shutdown) | `testkit/tests/` |
| End-to-end | Runs the real frontend, sidecar and engine on a GPU | Only a real engine can prove it, such as KV transfer | `tests/serve/test_sidecar.py`, outside `lib/sidecar` |

### Unit tests

Add the test to the module's `#[cfg(test)] mod tests` or its existing
`*_tests.rs` child module. Reach private functions through `use super::*`; do
not make code public to test it.

### Integration tests

1. Pick the smallest fixture trait in `testkit/tests/support/mod.rs`:
   `SidecarFixture` for the engine lifecycle, `WireFixture` to observe
   scheduler work, `ProcessFixture` to launch a sidecar process.
2. Write the scenario once, as an async function generic over that trait, such
   as `async fn streaming<F: SidecarFixture>()`.
3. Enroll it for each backend: in `enroll_baseline!`
   (`sidecar_mocker_integration.rs`), or with a per-backend `#[tokio::test]`
   wrapper (`router_sidecar_mocker_integration.rs`).
4. Keep native protocol details in `tests/support/<backend>.rs`. Put a real
   backend difference in a named fixture value, not an `if backend` branch. A
   check that applies to one backend only is an explicit test for it.

To add a backend, implement its `Protocol` adapter and fixture in
`tests/support/<backend>.rs`, then enroll it.

### End-to-end tests

End-to-end tests live outside `lib/sidecar`, in `tests/serve/test_sidecar.py`.
They use the same config-and-payload format as the other serve tests:

- **Config.** Each `sidecar_configs` entry is a `SidecarConfig` (an
  `EngineConfig`) that names a `launch/*.sh` script, the model, the
  environment and the pytest marks.
- **Payloads.** Each config's `request_payloads` are `BasePayload` objects: an
  HTTP request to the frontend and its expected result. Build them with the
  helpers in `tests/utils/payload_builder.py`.

`run_serve_deployment` starts the script once, then sends and validates each
payload in order. Prefer adding a payload to an existing config: each new
config costs minutes of engine startup. Add a config only for a new launch
script or topology. Check engine side effects with the metrics checkers
(`VllmMetricsChecker`, `SGLangMetricsChecker`); direct native-RPC clients
belong in integration tests.
