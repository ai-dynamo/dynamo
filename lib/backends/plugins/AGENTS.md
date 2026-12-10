<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Engine plugins: Agent Guide

An engine plugin connects Dynamo to an inference engine that runs in its own process. It follows the router plugin layout (`lib/router/plugins/`): one API module, a crate of shipped plugins, and an empty catalog slot that a custom image replaces.

| Path | Crate | Contents |
|------|-------|----------|
| `../common/src/plugins.rs` | `dynamo-backend-common` | The plugin API: `EnginePluginRegistry`, `EngineProvider`, `EngineFactory`, `EngineTarget`, `EngineHost`, `EngineParameters`. `plugins::host` holds what only a host names. |
| `builtin/` | `dynamo-engine-plugins` | `register` and `default_registry`: lists the engine types Dynamo ships for a host that resolves them by name: `sglang` and `tokenspeed`. Also holds the process-wide registry: `install_engine_plugin_registry`, and `engine_plugin_registry`, which falls back to `default_registry`, as `dynamo-router-host` does for router plugins. Each engine owns its `register` in its own crate (`dynamo_sglang::plugin`, `dynamo_vllm::plugin`, `dynamo_lpx::plugin`, `dynamo_trtllm::plugin`, `dynamo_triton::plugin`). |
| `catalog/` | `dynamo-engine-catalog` | The catalog slot. Its `register` is empty; a custom image replaces this crate to add engine types. |

One crate per engine, with an optional sidecar binary per engine:

```text
lib/backends/<engine>   engine crate: the engine, and plugin::register
        |                                   |
        | listed in builtin/ (or a catalog) | its sidecar calls its factory directly (optional)
        v                                   v
frontend --direct --direct-backend <name>   lib/sidecar/<engine>: dynamo-<engine>-sidecar
serve_direct_engines (the default)          Worker: event-plane KV events and metrics,
                                            discovery, admission gate, drain, /engine/* routes
```

## Writing an engine plugin

1. Create a library crate that depends on `dynamo-backend-common` only. `dynamo_backend_common::plugins::*` is the import for its registration and factory code (`plugin.rs`). The engine implementation imports what its trait names (`EngineConfig`, `PreprocessedRequest`, `GenerateContext`, `LLMEngineOutput`) from `dynamo_backend_common`, and the error constructors from `dynamo_backend_common::error`: `plugins::*` re-exports neither. Do not import `plugins::host`.
2. Implement one engine trait: `LLMEngine` (token in, token out), `RawEngine` (JSON in, JSON out, sidecar only), or the experimental `ActionEngine` (bidirectional frames, direct mode only). A host rejects the kind it does not serve, so list only the hosts that serve the engine's kind. An action engine is served only under `--router-mode round-robin` or `random`. The frontend refuses another mode at startup for `policy-scheduler` only: an engine type does not declare its kind, so for a plugin's action engine the frontend starts, discovery refuses the policy's card, and the policy is not served. The trait contracts are in [`../common/AGENTS.md`](../common/AGENTS.md); run the conformance kit (`testing` feature) against an `LLMEngine`.
3. Add `pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError>`, which calls `registry.register(name, hosts, provider)`. `hosts` lists the hosts the engine supports (`EngineHost::Direct`, `EngineHost::Sidecar`): the direct host refuses an engine type that does not list `EngineHost::Direct`, and `EngineHost::Sidecar` records that the engine's sidecar builds through this factory. The provider parses `EngineParameters` (`expect_none()`, or `deserialize` into a struct with `#[serde(deny_unknown_fields)]`) and returns an `EngineFactory`. It also refuses what serde cannot: it builds the engine's options from the parameters, with `UNRESOLVED_ENGINE_URL` for the address, and calls their `validate()`. The direct host retries a factory's error on every probe, so only an error from the provider fails startup.
4. The factory builds what one `EngineTarget` serves: parse `target.url`, connect, and return `EngineBuild::one(kind, worker)`, with `target.worker` updated from what the engine reports. An engine that serves several models behind one address returns `EngineBuild::Engines`, one engine per model, and a target that serves nothing itself, such as a follower node of a multi-node engine, returns `EngineBuild::Node` with the task it runs. The direct host serves exactly one engine per `--engine-url`; it treats the other two as a configuration error, logs it, and stops probing that URL. `dynamo_sidecar_common::run_engine` hosts all three: one `Worker` per engine, the first to stop ending the rest, or the node's task. Branch on `target.host` only for what depends on the process the engine is hosted in, such as an address a peer dials. In direct mode `target.url` is the normal form of a plaintext gRPC endpoint (`http://HOST:PORT`, or `unix:///PATH`): the frontend parses every `--engine-url` as one before the plugin sees it (`direct_engine_specs` in `lib/bindings/python/rust/llm/entrypoint.rs`), so an engine with any other address, such as TLS or WebSockets, needs a frontend change first. The one exception is a `tcp://` address, which the frontend passes to the plugin as written: it is an address the frontend binds and the engine dials, as TokenSpeed's ZMQ wire needs, and the plugin's factory parses it (`dynamo_tokenspeed::plugin::EngineUrl`).
5. Link it for direct mode: add its `register` to `builtin/src/lib.rs` for an engine Dynamo ships, or to a replacement catalog crate for a private image. The frontend then serves `--direct --direct-backend <name> --engine-url <url>`.
6. Optionally, build its sidecar through the plugin, so that both hosts share one factory. The plugin exposes its typed factory (`pub fn engine_factory(parameters: <Engine>Parameters) -> EngineFactory`), which `register` wraps for the registry. The sidecar crate under `lib/sidecar/<engine>` keeps its command line, maps its flags to those parameters, and hosts the factory's build with `dynamo_sidecar_common::run_engine(engine_bootstrap(factory, url, worker))`. `engine_bootstrap` builds the `EngineHost::Sidecar` target and calls the factory inside the future, so it runs on the sidecar's runtime, not before it starts. It needs no registry: the binary links one engine. List `EngineHost::Sidecar` once the sidecar does this. The factory runs after the runtime has connected, so a sidecar that must refuse a setting first calls its `options.validate()` before `engine_bootstrap`, as every shipped sidecar does. Every Rust sidecar builds through its plugin: SGLang, vLLM, LPX, TensorRT-LLM and Triton. All but SGLang list `Sidecar` only, since their direct mode is not built, and are not in `builtin/src/lib.rs`: no host resolves a sidecar's engine type by name, and listing them would link their engine crates into the frontend. Add an engine there when it lists `Direct` (step 5). Until then nothing but its own test calls its `register`, and its doc comment says so. TensorRT-LLM's factory returns `EngineBuild::Node` for a follower node, which relays its node-local telemetry, and Triton's returns `EngineBuild::Engines` with one raw engine per model.

`lib/backends/sglang/src/plugin.rs` is the reference, for both hosts: `SglangParameters` carries the sidecar's settings, and `lib/sidecar/sglang/src/lib.rs` maps its command line to them with `SglangParameters::from_options` and hosts what `plugin::engine_factory` builds for an `EngineHost::Sidecar` target. The factory picks the bootstrap-host fallback from the target's host.

The frontend installs the shipped engine types and the image's catalog when the Python extension is imported (`dynamo_engine_plugins::install_engine_plugin_registry`), beside its router plugins, and resolves `--direct-backend` from that registry. One value is not an engine type: `policy-scheduler` pools every `--engine-url` into one policy (`dynamo_robot_policy::direct_pool`), which a factory called once per URL cannot build, so the frontend builds it itself. That name is reserved: a build whose plugins register it fails when the Python extension is imported. Hosts pass no engine parameters from the command line yet: `EngineParameters` is in the provider signature so a host can add them without breaking plugins.

## Rules

- **List `EngineHost::Direct` only once direct mode is built and tested for the engine.** Registering an engine type for a host is the claim that it works there: `--direct-backend` serves every engine type that lists `Direct`.
- **Names are unique.** A name that is already registered fails (`Duplicate`). The shipped engines register before the catalog, so a catalog cannot replace one.
- **The factory bounds its own startup and is cancel-safe.** The direct host calls it on every probe, never cancels it, and retries every error with backoff. The sidecar host calls it once: an error ends the process, and a shutdown signal during startup drops its future. Return a typed `DynamoError`, built with `dynamo_backend_common::error::{cannot_connect, invalid_argument}`.
- **No `clap` in a plugin crate.** Settings come through `EngineParameters`; an engine's dedicated sidecar crate under `lib/sidecar/<engine>` keeps its own command line.

## Test

```bash
cargo test -p dynamo-engine-plugins --lib --test install   # the shipped list, and installing the registry
cargo test -p dynamo-backend-common --lib plugins
cargo test -p dynamo-llm --test direct_engines    # the direct host, built through the registry
cargo test -p dynamo-sidecar-testkit --test direct_sglang_mocker_integration   # the sglang plugin, resolved from the registry
cargo test -p dynamo-sglang -p dynamo-vllm -p dynamo-lpx -p dynamo-trtllm -p dynamo-triton --lib plugin::   # each plugin: its parameters carry every sidecar setting, and its hosts
cargo test -p dynamo-backend-common --lib -- transport::tests::as_parameters structural_tag   # the parameter types the plugins share
cargo test -p dynamo-sidecar-common --lib   # run_engine and engine_bootstrap, the sidecar host
```
