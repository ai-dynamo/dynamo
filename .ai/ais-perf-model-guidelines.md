<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISimulate performance-model integration

All new performance-model features must enter through AISimulate's canonical
`ForwardPassPerfModelConfig` and `ForwardPassPerfModel::best_available(config)`.
Python uses `aisim_core.sdk.RustForwardPassPerfModel.best_available(config)`.
Do not add parallel constructors, revive removed `from_native` / `from_regression`
APIs, or construct a private native engine to bypass this interface.

- Use `ais` / `AIS` for Dynamo integration names. Accept old `--aic-*` spellings
  only in CLI parsers and immediately lower them to the canonical configuration.
  Do not restore retired SDK aliases, modules, environment variables or config
  formats. Actual AIConfigurator task-v2/interpolation APIs and upstream-owned
  wire protocols retain their upstream names at their boundaries.
- Each component takes one AIS perf model input: `--ais-perf-model` /
  `DYN_AIS_PERF_MODEL` on a command line, an `ais_perf_model` key in a
  configuration or an API. Do not add a second input for the same data.
- Call AISimulate directly; do not wrap a call to its loader
  (`aisim_core.ais_perf_model`) or SDK in a helper that adds nothing.
- `dynamo.common`, `dynamo.mocker`, `dynamo.squeeze_evolve` and
  `dynamo.replay.api` must import without AISimulate, so they import it on first
  use. The Planner core, the profiler and the simulation adapters need it and
  import it at module level.
- `dynamo.common.ais_perf_model` holds what belongs to Dynamo: the router's
  choice of a worker type, the folder a dataset is unpacked in, and writing the
  timing model into engine args. Resolve an entry with its `resolve_entry`, or
  a value with `from: {dataset: ...}` has no folder. The Planner core does not
  use this module: it must not depend on the rest of Dynamo.
- What AISimulate lacks goes into AISimulate, not into a Dynamo helper.
- The loader's error texts belong to AISimulate. Tests check the exception
  type and the prefix Dynamo adds, not the text.
- Old inputs keep working, with one deprecation warning, until the release
  that removes them. Emit the warning last in the check that finds the old
  inputs, so that no error follows it. An old input together with the new one
  is an error.
- AISimulate owns schema, defaults, validation, selection, tuning and prediction.
  Pass complete configurations, including ordered roots and nested estimator
  controls. Reject unknown fields.
- New configs default to `estimation_mode: auto`, `fallback_policy: deny`.
  Auto still searches `op_level`, `fpm_interpolation`, then `fpm_regression`.
  Explicit selections obey their fallback policy; do not silently relax it.
- Bind `worker_type` to the deployed worker role, not the current query phase.
  Preserve model, backend/version, parallelism, quantization and speculation
  identity across CLI, SDK, Rust, replay, diagnostics, and saved configuration.
- Planner takes `ais_perf_model` as one full configuration, or a list with
  one per worker type (`prefill`, `decode`, `aggregated`). Omitted
  configuration explicitly creates cold regression with traceable model
  identity. Consumers without a training source must reject an unready
  regression model.
- Use upstream migration helpers for legacy controls: 16 total buckets means a
  `[4, 4]` grid, not `[16, 16]`. Preserve independent regression/correction controls.
- Include complete configuration and limits in model reuse decisions. Keep
  online training state local to the worker group/consumer. Rebuild and replay
  retained observations when identity or limits change.
- Upgrade Python wheel and Rust crate together from the same released source and
  rebuild Dynamo bindings. Validate the installed wheel and actual Rust callback;
  permissive test fakes cannot detect removed APIs or EngineSpec schema mismatches.
