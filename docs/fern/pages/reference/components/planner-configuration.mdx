---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner Configuration (PlannerConfig)
subtitle: Field reference for the PlannerConfig JSON/YAML object consumed by the Planner service.
---

import { TableCodeStyles } from "@/components/TableCodeStyles";

<TableCodeStyles />

`PlannerConfig` is the configuration object for the Planner. The Planner service parses it with [Pydantic](https://docs.pydantic.dev/), so every field, type, default, and constraint on this page comes from the [`PlannerConfig` model](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/planner/config/planner_config.py). For where each setting fits in the deployment workflow, see [Configure Planner](../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md); for the autoscaler overview, see the [Planner overview](../../developer-guide/knowledge-base/modular-components/planner/overview.md).

## How the config is loaded

The Planner service loads `PlannerConfig` from a single required `--config` argument — a path to a `.json`, `.yaml`, or `.yml` file, or an inline JSON string. The service auto-detects which, loads it, and validates it against the `PlannerConfig` model. A value that is neither a readable file nor valid JSON fails at startup. How you supply it depends on where you run the Planner.

<Card>
<Tabs>
  <Tab title="Kubernetes">
    Set the object under `spec.features.planner` in a [DynamoGraphDeploymentRequest](../kubernetes-api/dynamo-graph-deployment-request.mdx) (DGDR). DGDR passes it through without field-level validation, mounts it as a `planner-config-*` ConfigMap, and launches the Planner with `--config` pointing at the mounted file. The Planner validates it at startup. Every field below can be set here.

    ```yaml
    spec:
      features:
        planner:
          mode: disagg
          backend: vllm
          # optimization_target defaults to "throughput" — works with no further config
    ```
  </Tab>
  <Tab title="Local">
    Run the Planner module directly and pass `--config` yourself, as either a file path or an inline JSON string:

    ```bash
    # From a YAML or JSON file
    python -m dynamo.planner --config planner_config.yaml

    # Or inline JSON
    python -m dynamo.planner --config '{"mode": "disagg", "backend": "vllm"}'
    ```
  </Tab>
</Tabs>
</Card>

<Note>
  Several Prometheus fields default from environment variables and are excluded when the config is serialized back out. Set them either in the config object or through the environment variable noted on each field. See [Environment variables](#environment-variables).
</Note>

## Core settings

<ParamField path="mode" type="string" default="disagg">
  Planner operating mode, matching the deployment topology.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>disagg</Badge> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge> <Badge intent="note" minimal>agg</Badge></span>
</ParamField>

<ParamField path="backend" type="string" default="vllm">
  Inference backend the Planner scales.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>sglang</Badge> <Badge intent="note" minimal>trtllm</Badge> <Badge intent="note" minimal>mocker</Badge></span>
</ParamField>

<ParamField path="environment" type="string" default="kubernetes">
  Runtime environment that determines how the Planner applies scaling actions.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>kubernetes</Badge> <Badge intent="note" minimal>virtual</Badge> <Badge intent="note" minimal>global-planner</Badge></span>
</ParamField>

<ParamField path="namespace" type="string" default="env DYN_NAMESPACE, else dynamo">
  Dynamo namespace of the deployment the Planner manages. Defaults from `DYN_NAMESPACE`, which the operator injects as `{k8s_namespace}-{dgd_name}`. Excluded from serialized output.
</ParamField>

<ParamField path="model_name" type="string" default="null">
  Optional model name override. Auto-detected from the deployment when unset.
</ParamField>

<ParamField path="global_planner_namespace" type="string" default="null">
  Namespace where the GlobalPlanner runs. **Required** when `environment` is `global-planner`. See the [Global Planner Guide](../../developer-guide/knowledge-base/modular-components/planner/global-planner-guide.md).
</ParamField>

<ParamField path="log_dir" type="string" default="null">
  Optional directory for Planner log output.
</ParamField>

## Optimization target

<ParamField path="optimization_target" type="string" default="throughput">
  Scaling strategy. `throughput` and `latency` use static thresholds on queue depth and KV cache utilization — no SLA targets or profiling required. `load` uses user-defined prefill queue-token and decode KV-utilization thresholds. `sla` uses the Planner engine-query layer and AIC core performance model to target specific `ttft_ms` / `itl_ms` values.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>throughput</Badge> <Badge intent="note" minimal>latency</Badge> <Badge intent="note" minimal>load</Badge> <Badge intent="note" minimal>sla</Badge></span>
</ParamField>

When `optimization_target` is `throughput`, `latency`, or `load`, the Planner forces load-based scaling on and throughput-based scaling off, and it ignores `ttft_ms` / `itl_ms`. The two scaling-mode flags below apply only when `optimization_target` is `sla`.

<ParamField path="enable_throughput_scaling" type="boolean" default="true">
  Enable predictive, traffic-based scaling. Only honored when `optimization_target` is `sla`.
</ParamField>

<ParamField path="enable_load_scaling" type="boolean" default="false">
  Enable reactive, load-based scaling. Only honored when `optimization_target` is `sla`. At least one scaling mode must be enabled.
</ParamField>

<ParamField path="ttft_ms" type="number" default="500.0">
  Time To First Token SLA target, in milliseconds. Also accepts the alias `ttft`. Must be greater than 0. Used only under `optimization_target: sla`.
</ParamField>

<ParamField path="itl_ms" type="number" default="50.0">
  Inter-Token Latency SLA target, in milliseconds. Also accepts the alias `itl`. Used only under `optimization_target: sla`.
</ParamField>

## Performance model and pre-deployment sweeping

<ParamField path="pre_deployment_sweeping_mode" type="string" default="rapid">
  How to generate optional bootstrap performance data. `none` skips bootstrap data; `rapid` uses AIConfigurator to simulate engine performance (~30s); `thorough` measures on real GPUs (several hours).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>none</Badge> <Badge intent="note" minimal>rapid</Badge> <Badge intent="note" minimal>thorough</Badge></span>
</ParamField>

<ParamField path="profile_results_dir" type="string" default="profiling_results">
  Directory holding profiler-generated performance data (npz or JSON), used to bootstrap or tune the performance model when the `get_perf_metrics` endpoint is unavailable.
</ParamField>

<ParamField path="ais_perf_model" type="object or list of objects" default="null">
  AISimulate perf model of the workers the Planner scales. The value is one perf model
  config, or a list of configs with one `worker_type` each (`prefill`, `decode`, or
  `aggregated`). Available since v1.8.

  For offline deployments with a Hugging Face model ID, [prepare the AISim model cache](mocker-cli-reference.mdx#offline-model-preparation)
  before starting the SLA Planner. Without the model configuration, the Planner
  cannot initialize the performance model in `op_level` mode with
  `fallback_policy: deny`. In `auto` mode, the Planner can fall back to regression
  and may need varied traffic before it can estimate latency and capacity.

  ```yaml
  ais_perf_model:
    - worker_type: prefill
      model: Qwen/Qwen3-32B
      system: h200_sxm
      backend: vllm
    - worker_type: decode
      model: Qwen/Qwen3-32B
      system: h200_sxm
      backend: vllm
  ```

  One config without `worker_type` covers every worker type:

  ```yaml
  ais_perf_model:
    model: Qwen/Qwen3-32B
    system: h200_sxm
    backend: vllm
  ```

  A config holds AISimulate `ForwardPassPerfModelConfig` keys, or `from` to take them
  from a template file, a dataset, or a state snapshot. See
  [Unified perf-model input](https://github.com/ai-dynamo/aisimulate/blob/main/docs/perf-model/configuration.md#unified-perf-model-input)
  in the AISimulate documentation.

  Write the value in the Planner config. The Planner has no command-line flag and no
  environment variable for it, and a string is an error:
  `ais_perf_model must be a perf model config (a mapping) or a list of configs, not a string; a file path is not read here`.

  The Planner keeps the value as written. When the Planner config is loaded, the names
  of the keys of every config are checked, and an unknown key is an error, for example
  `ais_perf_model: unknown keys: tp_size`. A config without `from` that the mode uses is
  checked in full at the same time: a wrong value, an unknown key inside
  `estimator_config`, or a `systems_paths` directory or state snapshot that does not
  exist is an error, for example
  `ais_perf_model entry for prefill: invalid engine config: invalid forward pass perf model config: tp, pp, and attention_dp must be positive`.
  A directory in `systems_paths` and a state snapshot under `estimator_config` must
  therefore exist where the config is loaded. A config with `from` is read and checked
  when the Planner first needs the model; the keys inside the file that `from` names are
  checked then too. When a path exists only in the Planner pod, write those keys in a
  template file and name it with `from`. Relative paths written in the Planner config,
  the path that `from` names among them, start at the working directory of the process
  that loads or reads the config. Relative paths inside a template file start at the
  folder of that file. Each model is constructed through
  `aisim_core.sdk.RustForwardPassPerfModel.best_available(config)` without an
  interpolation sweep. The retired `aic_perf_model` and `hf_id` / pick shape
  are rejected.

  The `roles` and `dataset_profiles` keys are the deprecated form of the value. They
  still work, and the Planner prints one warning that names the keys in use, for example
  `ais_perf_model.roles is deprecated and will be removed in v1.9; use ais_perf_model with one perf model config or a list of configs (one per worker_type).`
  `roles` and `dataset_profiles` can be written together when they name different worker
  types. Either of them next to any other key is an error, for example
  `ais_perf_model mixes the old form (roles, dataset_profiles) with other keys (model); write one form`.
</ParamField>

<Indent>
  <ParamField path="model / system / backend" type="string">
    Keys of a config. Model identifier, AISimulate system identifier, and inference backend
    (`vllm`, `sglang`, or `trtllm`). A config without `from` must write all three.
    Optional `backend_version`, `tp`, `pp`,
    `attention_dp`, MoE axes, quantization, KV block size, and speculation fields
    use the upstream schema. Published worker capabilities must agree with the
    configured identity.
    Set `attention_dp` to the number of attention-DP ranks in one worker. The
    Planner does not read the rank count from the worker: with the default of
    `1`, a capacity answer is the capacity of a single rank.
    The pinned AISimulate release answers queries only for some backend versions on
    each system. Any other `backend_version` fails with `UnlistedQueryVersionError`,
    and the error lists the accepted versions. To use the version that the release
    marks as current, omit `backend_version` or set it to `current`.
  </ParamField>
  <ParamField path="estimation_mode" type="string" default="auto">
    Key of a config. `auto` searches `op_level`, `fpm_interpolation`, then `fpm_regression`.
    Explicit modes select the named estimator.
  </ParamField>
  <ParamField path="fallback_policy" type="string" default="deny">
    Key of a config. `deny` rejects failure of an explicitly selected mode. `allow` tries the other modes in
    `op_level`, `fpm_interpolation`, `fpm_regression` priority order; `regression` permits a regression fallback.
    Auto selection searches the full priority order even with `deny`.
    The Planner downloads the pinned AISimulate op-latency data only when it builds the estimator for
    `optimization_target: sla`; the threshold targets never read it. If the data cannot be loaded and either
    `estimation_mode` is `auto` or `fallback_policy` is `allow` or `regression`, the Planner falls back to
    `fpm_regression`. With an explicit mode and `fallback_policy: deny`, or when `fpm_regression` cannot serve the
    config, the perf model stays unavailable. To provide the data, pre-seed `AISIM_DATA_CACHE`, set
    `AISIM_OP_LATENCY_LOCAL` to a local copy of the dataset, or set `systems_paths` to existing directories.
    `AISIM_DATASET` and `AISIM_DATA_LOCAL` select a dataset before the estimator resolves `"default"`.
    If the dataset supplies the operation tables, the built-in cache can be empty. If the dataset is
    unavailable, even `fpm_regression` cannot bypass the pin. Populate `AISIM_DATA_CACHE` or set
    `AISIM_DATA_LOCAL` to a local copy. A restored snapshot uses its own inputs.
    `AISIM_OP_LATENCY_DATASET` and `AISIM_OP_LATENCY_LOCAL` pin the default op-latency root. When
    `"default"` cannot load that data, the estimator cannot silently switch to another directory.
    Fix or unset the pin, or omit `"default"` from `systems_paths` and specify a local directory.
    The Planner can still fall back to `fpm_regression` when `estimation_mode` is `auto` or
    `fallback_policy` is `allow` or `regression`.
  </ParamField>
  <ParamField path="systems_paths" type="list[string]" default="[]">
    Key of a config. Ordered performance-data roots. The SDK resolves its default root when unset.
    `database_mode` and `transfer_policy` are also passed through unchanged.
  </ParamField>
  <ParamField path="estimator_config" type="object" default="{}">
    Key of a config. Complete upstream estimator controls, including independent regression and
    correction sampling, fit settings, feature weights, and correction bounds.
    Explicit settings override Planner sampling defaults. A legacy total bucket
    count of 16 maps to `bins_per_axis: [4, 4]`. Unknown fields are rejected by
    AISimulate. See the [AISimulate core API](https://github.com/ai-dynamo/aisimulate/blob/main/docs/core-api.md).
  </ParamField>
  <ParamField path="roles" type="object" default="{}" deprecated={true}>
    **Deprecated.** Use a list of configs. Removed in v1.9.

    Maps deployment roles to complete upstream `ForwardPassPerfModelConfig` objects.
    Supply `prefill` and `decode` for `disagg`, the matching single role for `prefill`
    or `decode`, and `aggregated` for `agg`. Each key must match `worker_type`.
    Each required role must appear in exactly one of `roles` and `dataset_profiles`.
    A role takes the config keys above.
  </ParamField>
  <ParamField path="dataset_profiles" type="object" default="{}" deprecated={true}>
    **Deprecated.** Use `from: {dataset: {root, manifest}}` in a config. Removed in v1.9.

    Maps `prefill`, `decode`, or `aggregated` to an execution-profile manifest in a
    local AISimulate dataset. The manifest supplies the complete
    canonical configuration; Planner does not override its model, runtime, or pin.
  </ParamField>
  <ParamField path="dataset_profiles.&lt;role&gt;.root" type="string" deprecated={true}>
    **Deprecated.** Use `from.dataset.root` in a config. Removed in v1.9.

    Required absolute path to the dataset snapshot already installed in the container.
    Planner performs no downloads and needs no Hugging Face credentials.
  </ParamField>
  <ParamField path="dataset_profiles.&lt;role&gt;.manifest" type="string" deprecated={true}>
    **Deprecated.** Use `from.dataset.manifest` in a config. Removed in v1.9.

    Required path relative to `root`, selecting an execution-profile manifest for that
    role. AISimulate validates artifact hashes, the compiled graph, and retained inputs.
    Planner prepares a private temporary directory once per role/source and retains it
    across worker-limit changes. Provide writable temporary storage and bundled or
    existing local model metadata. Restart Planner to adopt changed dataset contents.
  </ParamField>
</Indent>

### Local execution-profile datasets

Download the AISimulate dataset snapshot into the container image during the image
build, or mount a local copy before starting Planner. Use the
generic AISimulate wheel; measurements do not belong inside the wheel. Use the
AISimulate Python and Rust releases that Dynamo pins (`aisim` in `pyproject.toml`
and `aisim-core` in `Cargo.toml`), which support execution profiles through the
common forward-pass query API. Use version-2 execution profiles; version 1 keeps
its legacy direct-phase queries and must be migrated and repinned explicitly.
An execution profile is accepted only when the pinned AISimulate release compiles the
same engine as the one recorded in the profile. A new pin can change the compiled
engine even when the engine spec schema version stays the same. The profile then
fails with `compiled baseline differs from the profile basis`. When the AISimulate
pin changes, download or generate the dataset again.

The following configuration illustrates the paths to supply for a prefill role:

```yaml
mode: prefill
pre_deployment_sweeping_mode: none
ais_perf_model:
  - worker_type: prefill
    from:
      dataset:
        root: /opt/aisim-data
        manifest: metadata/prefill-manifest.json
```

Set the paths to the installed snapshot and its selected manifest; `manifest` is relative
to `root`. For disaggregated serving, supply separate `prefill` and `decode` entries. For
`mode: agg`, use an `aggregated` entry whose profile contains both phase graphs. Restart
Planner to adopt changed dataset contents. Canonical prepared configs
containing `estimator_config.op_level.execution_profile` also work as a config without `from`.

Planner applies its existing workload estimates, including queue scaling,
prefix-cache discounts, and next-request estimates, before calling AISimulate's
common forward-pass query API. The prediction path is the same for built-in and
external inputs, including mixed steps. If it cannot estimate the resulting shape, Planner skips scaling decisions that
depend on that estimate.

<ParamField path="aic_interpolation" type="AICInterpolationSpec" default="null">
  AIConfigurator interpolation spec. Populated by the profiler in rapid mode and written onto the Planner ConfigMap; you do not normally set this by hand. When present, the Planner runs the AIC sweep in-process at bootstrap to seed the performance model. See [AICInterpolationSpec](#aicinterpolationspec).
</ParamField>

## GPU budget

<ParamField path="max_gpu_budget" type="integer" default="8">
  Maximum total GPUs the Planner may allocate across worker types.
</ParamField>

<ParamField path="min_gpu_budget" type="integer" default="-1">
  Per-DGD GPU floor enforced by the local Planner. `-1` disables it. When set with `max_gpu_budget` such that `min == max`, the Planner pins the per-DGD total and only redistributes replicas between prefill and decode.
</ParamField>

<ParamField path="min_endpoint" type="integer" default="1">
  Minimum engine endpoints (replicas) for aggregated deployments. In disaggregated deployments, this value applies to both prefill and decode unless a role-specific value is set. In prefill-only or decode-only deployments, it supplies the active role when the corresponding role-specific value is unset. Must be nonnegative; use `0` for scale-to-zero compatibility.
</ParamField>

<ParamField path="prefill_min_endpoint" type="integer" default="null">
  Minimum prefill endpoints in `disagg` and `prefill` modes. When set, replaces the prefill value supplied by `min_endpoint`. Must be at least `1`.
</ParamField>

<ParamField path="decode_min_endpoint" type="integer" default="null">
  Minimum decode endpoints in `disagg` and `decode` modes. When set, replaces the decode value supplied by `min_endpoint`. Must be at least `1`.
</ParamField>

The Planner does not have per-component maximum endpoint fields. `max_gpu_budget`, the power budget when enabled, Global Planner allocation, and cluster capacity continue to bound scale-up. At startup and for runtime updates, the Planner rejects minimum endpoint combinations that cannot fit the configured GPU or power budget. Send `min_gpu_budget` and `max_gpu_budget` with the endpoint fields to `PATCH /v1/min-endpoints` to update them atomically at runtime. Set either budget to `-1` to disable that bound. When both budgets are enabled, `min_gpu_budget` must not exceed `max_gpu_budget`. The response from `GET` or `PATCH` includes both budgets.

<ParamField path="decode_engine_num_gpu" type="integer" default="null">
  GPUs per decode engine replica. Auto-detected from the deployment when unset.
</ParamField>

<ParamField path="prefill_engine_num_gpu" type="integer" default="null">
  GPUs per prefill engine replica. Auto-detected from the deployment when unset.
</ParamField>

## Throughput-based scaling

<ParamField path="throughput_adjustment_interval_seconds" type="integer" default="180">
  Seconds between throughput-based scaling decisions. Also accepts the alias `throughput_adjustment_interval`.
</ParamField>

<ParamField path="max_throughput_scaling_replicas" type="integer" default="8">
  Maximum replica-count change per component from one throughput observation. The Planner caps and stores the throughput lower bound, so load-scaling ticks cannot repeatedly apply the same uncapped prediction. GPU and power budgets can reduce the change further. At the nominal minimum GPU budget, scale-down-only requests hold. At a full GPU budget, two scale-up requests hold; an opposing prefill/decode proposal applies only the largest atomic pair that fits the budget. Endpoint and out-of-band budget recovery take precedence over this limit. Must be greater than `0`.
</ParamField>

<ParamField path="throughput_metrics_source" type="string" default="frontend">
  Prometheus traffic source. `frontend` reads `dynamo_frontend_*` metrics from the public Frontend; `router` reads `dynamo_component_router_*` from a LocalRouter (use for a pool-local Planner in GlobalPlanner deployments).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>frontend</Badge> <Badge intent="note" minimal>router</Badge></span>
</ParamField>

The next three fields change how the throughput loop sizes a pool and how its result combines with load-based scaling. Each default is the off setting: a config that sets none of them scales exactly as a Planner without these fields. The Planner reads them at startup: the runtime configuration API rejects them and retune does not search them. For the symptom each one addresses, see [When to tune the scaling knobs](../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs). For the rules, see [Throughput-Based Scaling](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#throughput-based-scaling) in the Planner design.

<ParamField path="throughput_target_utilization" type="number" default="1.0">
  Share of the modeled per-replica capacity that throughput sizing plans to use: replicas = `ceil(demand / (throughput_target_utilization × per-replica capacity))`, at least the endpoint floor. The capacity is the request rate that the performance model estimates one replica sustains under the SLA targets. `1.0` sizes at that rate. A value below `1.0` adds headroom. A value above `1.0` plans fewer replicas than the model asks for, for a model that underestimates the capacity. Must be greater than `0` and at most `2`.
</ParamField>

<ParamField path="throughput_require_eligible_capacity" type="boolean" default="false">
  What throughput sizing does with a capacity estimate that misses the SLA (no eligible operating point, or a modeled TTFT or ITL above the target). With `false`, the Planner logs a warning and sizes the pool from the estimate. With `true`, the Planner does not size the pool on that throughput tick, and the decision reason is `capacity_misses_sla`.

  While the estimate misses the SLA, the pool has no throughput lower bound. With load-based scaling enabled, the bound is the endpoint floor (at least `1`), so load-based scaling may scale the pool down. With throughput scaling alone, the pool keeps its current replica count. The other pool of a disaggregated deployment is still sized. An estimate at the SLA boundary can flip between throughput ticks.
</ParamField>

<ParamField path="throughput_mode" type="string" default="floor">
  How the throughput loop acts next to load-based scaling when both are enabled.

  - `floor`: the replica count sized at a throughput tick is a lower bound that load-based scaling never goes below.
  - `feedforward`: load-based scaling keeps the replica level, and the sized count only sizes changes. It raises a pool on a load tick where the latency check scales that pool up, or after a throughput tick whose demand rose by at least one replica's share over the mean of the earlier ticks in the last 300 seconds or five throughput intervals, whichever is longer. It is also a scale-down target: on a load tick where every engine of the deployment reports idle, a pool above the target steps down to it, by at most `max_throughput_scaling_replicas`. A sizing is used for at most two throughput intervals. In `disagg` mode the decode pool takes part only while the mean output length times `itl_ms` fits in one throughput interval.

  `feedforward` requires `optimization_target: sla`, `mode` `disagg` or `agg`, `enable_throughput_scaling: true`, and `enable_load_scaling: true`. For the full rules, see [Feedforward Mode](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#feedforward-mode).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>floor</Badge> <Badge intent="note" minimal>feedforward</Badge></span>
</ParamField>

## Load-based scaling

<ParamField path="load_adjustment_interval_seconds" type="integer" default="5">
  Seconds between FPM tuning updates and load-based scaling decisions. Even when only throughput scaling is enabled, live FPM observations feed the performance model at this interval. Also accepts the alias `load_adjustment_interval`. Must be greater than 0 and, when both scaling modes are on, shorter than `throughput_adjustment_interval_seconds`.
</ParamField>

<ParamField path="max_num_fpm_samples" type="integer" default="64">
  Maximum retained ForwardPassMetrics observations for online tuning and regression fallback.
</ParamField>

<ParamField path="fpm_sample_bucket_size" type="integer" default="16">
  Number of buckets for observation retirement. Must be a perfect square.
</ParamField>

<ParamField path="load_scaling_down_sensitivity" type="integer" default="80">
  Scale-down sensitivity from 0 to 100 for SLA-mode load scaling (100 = most aggressive). It sets how much
  latency headroom the performance model must predict before load-based scaling removes a replica; 0 blocks
  these model-based scale-downs. It does not apply when every fresh FPM observation for a pool is idle: the
  Planner then removes one replica per decision, down to the larger of 1 and the endpoint floor. Set
  `min_endpoint` (or the per-component floors) to keep idle capacity. Ignored unless `optimization_target`
  is `sla`.
</ParamField>

<ParamField path="load_min_observations" type="integer" default="5">
  Minimum observations before load-based scaling decisions begin (cold-start threshold).
</ParamField>

The next four fields gate the decisions of load-based scaling, and the fifth selects the aggregated ITL estimate. Each default is the off setting: a config that sets none of them scales exactly as a Planner without these fields. Each gate works on its own, with no enabling switch. A scale-down request passes the in-flight veto, the spacing, and the hold, in that order; the pool's cooldown then applies to any change that is left. A request that gives up replicas that are still starting meets the gates like a scale-down. A held tick reports the gate's decision reason; with `global_planner_managed_allocation`, the Planner publishes it as a hold at the current replica count unless a replica of the deployment is still starting. The Planner reads the five fields at startup: the runtime configuration API rejects them and retune does not search them. For the symptom each field addresses, see [When to tune the scaling knobs](../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs). For the rules, see [Scale-Down Gates and Cooldown](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#scale-down-gates-and-cooldown) in the Planner design.

<ParamField path="load_scale_down_min_completion_ratio" type="number" default="null">
  In-flight veto. Blocks load-based scale-downs while in-flight work is growing: over the request-flow window, at least 20 requests arrived and the completed requests are fewer than this fraction of the arrivals. The window is the last 60 seconds, or one reporting interval of the request flow when that is longer. Blocked ticks report the decision reason `scale_down_refused_inflight_growing`. Under `optimization_target: sla`, a pool whose engines are all idle is exempt.

  A live Planner receives the request flow (arrivals, completions, and mean request duration) with the Prometheus traffic pull of throughput ticks only; that pull issues one more query, for the completed requests, when this field or `load_scale_down_spacing_request_factor` is set. When `enable_throughput_scaling` is `false`, this field and `load_scale_down_spacing_request_factor` have no effect, and the Planner logs one warning once it has run without a flow for 300 seconds or two throughput intervals, whichever is longer. With `throughput_metrics_source: router`, the request duration is the mean of `dynamo_component_request_duration_seconds` in the Planner's namespace; while that series has no data, the spacing does not apply. `null` disables the veto. Must be greater than `0` and at most `1`.
</ParamField>

<ParamField path="load_scale_down_spacing_request_factor" type="number" default="0.0">
  Minimum time between two load-based scale-downs of the same pool, as a multiple of the observed mean request duration, capped at 600 seconds. Blocked ticks report `scale_down_spacing`. Under `optimization_target: sla`, a pool whose engines are all idle is exempt. The field needs the request flow described under `load_scale_down_min_completion_ratio`; no spacing applies until a request duration is known. `0` disables the spacing. Must be finite and `0` or greater.
</ParamField>

<ParamField path="load_scale_down_hold_share_ticks" type="number" default="0.0">
  Number of consecutive load ticks that must request a scale-down of a pool before it is applied, scaled by fleet size: `floor(load_scale_down_hold_share_ticks × G / g)`, where `G` is the GPU count of the ready fleet and `g` the GPU count of one replica of the pool. A result of `0` or `1` adds no delay, so a small fleet is not held. Waiting ticks report `scale_down_pending_consecutive`. Under `optimization_target: sla`, a pool whose engines are all idle is exempt. `0` disables the hold. Must be `0` or greater and at most `100`.
</ParamField>

<ParamField path="load_scale_cooldown_seconds" type="number" default="0.0">
  Seconds after a load-based scaling change of a pool during which load-based scaling makes no further change to that pool, scale-ups and idle scale-downs included. Each pool of a disaggregated deployment has its own cooldown: a change of one pool does not hold the other. Held ticks report `scale_cooldown`. A raise to an endpoint floor or to the throughput lower bound is not held, and restarts the cooldown; an aggregated deployment under an `optimization_target` other than `sla` applies its endpoint floor only together with a load decision, so there a held tick delays the raise. When the environment applies none of a change, the cooldown that the change started is cancelled. `0` disables the cooldown. Must be finite and `0` or greater.
</ParamField>

<ParamField path="load_agg_itl_estimate" type="string" default="worst_case">
  Aggregated ITL estimate that SLA-mode load scaling compares with `itl_ms`. `worst_case` is the duration of a forward pass that carries a typical prefill. `expected` estimates the mean inter-token latency of a request as `1 / ((1 - s) / T_decode_only + s / T_mixed)`. `T_decode_only` and `T_mixed` are the estimated durations of a decode pass without and with prefill work, and `s` is the share of the decode passes sampled on recent load ticks, one last completed pass per engine and tick, that carried prefill. On average the estimate is at or below the mean inter-token latency. It gets closer as runs of passes with prefill get longer, for example when prompts are prefilled over several passes. When each pass with prefill is followed by a pass without, it is lower, so the Planner scales down sooner than the measured ITL justifies. It falls back to `worst_case` until a decode pass is sampled. Ignored unless `mode` is `agg` and `optimization_target` is `sla`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>worst_case</Badge> <Badge intent="note" minimal>expected</Badge></span>
</ParamField>

<ParamField path="prefill_scale_up_queue_tokens" type="integer" default="null">
  Prefill queue-token count that triggers scale-up. Required (with the scale-down field) when `optimization_target` is `load` and `mode` includes prefill. Must be greater than 0 and greater than `prefill_scale_down_queue_tokens`.
</ParamField>

<ParamField path="prefill_scale_down_queue_tokens" type="integer" default="null">
  Prefill queue-token count that allows scale-down. Required alongside `prefill_scale_up_queue_tokens`.
</ParamField>

<ParamField path="decode_scale_up_kv_rate" type="number" default="null">
  Decode KV-utilization percentage (0–100) that triggers scale-up. Required (with the scale-down field) when `optimization_target` is `load` and `mode` includes decode. Must be greater than `decode_scale_down_kv_rate`.
</ParamField>

<ParamField path="decode_scale_down_kv_rate" type="number" default="null">
  Decode KV-utilization percentage (0–100) that allows scale-down. Required alongside `decode_scale_up_kv_rate`.
</ParamField>

<ParamField path="speculative_nextn" type="integer" default="0">
  Manual fallback speculative-decoding depth. A worker's published `runtime_config.runtime_data.spec_decode.nextn` takes precedence when present. Must be 0 or greater.
</ParamField>

## Burst scaling (Experimental)

`burst_scaling` holds opt-in scaling options for arrivals that are not uniform: bursts shorter than a scaling interval, steps in the request rate, and mixed prompt lengths. Every option is off by default, and a config that sets none of them scales exactly as a Planner without this section. This section is the field contract. For the concept and the options to start with, see [Burst Scaling](../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md#burst-scaling-experimental); for the rules, see [Burst Scaling](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#burst-scaling-experimental) in the Planner design.

<Warning>
**Experimental.** The options were developed and compared in planner-in-the-loop replay. On a live Planner the Prometheus reader is covered by unit tests only; run with [`advisory: true`](#advisory-mode) first.
</Warning>

All options read the frontend's request counters and latency histograms from Prometheus, once per scrape. They require `optimization_target: sla` to have any effect, `throughput_metrics_source: frontend`, and a config without `retune`. The Planner reads the section at startup: the runtime configuration API rejects it and retune does not search it. Each sub-section rejects unknown fields.

<ParamField path="burst_scaling.signals" type="BurstSignalsConfig">
  How the options read the frontend series.
</ParamField>

<Indent>
  <ParamField path="scrape_interval_seconds" type="number" default="5.0">
    Scrape interval of the frontend metrics in Prometheus. Every window of an enabled option must be a whole multiple of it: at least two scrapes for a request rate, at least three for a latency or length histogram.
  </ParamField>
  <ParamField path="lag_scrapes" type="integer" default="1">
    The newest sample used is this many scrape intervals old, so that a sample is read only after Prometheus has ingested it. Replay delays the emulated series by the same amount. Must be `1` or greater.
  </ParamField>
  <ParamField path="max_staleness_seconds" type="number" default="30.0">
    Live only. When Prometheus has returned no sample of the model newer than this, every option that reads the series stands down, and the Planner decides as it does without them, until samples arrive again. A utilization that `throughput.sla_feedback` calibrated before stays in force and is not updated.
  </ParamField>
  <ParamField path="backfill_seconds" type="number" default="600.0">
    Live only. History read from Prometheus when the Planner starts, so that the rolling windows are filled on the first tick.
  </ParamField>
  <ParamField path="replay_telemetry_interval_ms" type="number" default="100.0">
    Replay only. Sampling interval of the replay telemetry that emulates the frontend histograms. Requests that complete in one interval enter the input-length histogram at their mean length, so use a smaller value, such as `10`, for traces with mixed prompt lengths.
  </ParamField>
</Indent>

<ParamField path="burst_scaling.throughput" type="BurstThroughputConfig">
  Options of the throughput loop. They act only with `enable_throughput_scaling: true`.
</ParamField>

<Indent>
  <ParamField path="peak_demand" type="boolean" default="false">
    Size for the peak of the recent request rate instead of the predicted mean alone: demand = max(predicted demand, the `peak_demand_quantile` of the request rate over rolling windows of `peak_demand_window_seconds` within the last `peak_demand_history_seconds`). The predicted demand is unchanged, so the option only ever adds replicas.
  </ParamField>
  <ParamField path="peak_demand_window_seconds" type="number" default="10.0">
    Window of the rolling request rate. A shorter window follows bursts more closely and provisions more.
  </ParamField>
  <ParamField path="peak_demand_history_seconds" type="number" default="180.0">
    How far back `peak_demand` looks for the peak.
  </ParamField>
  <ParamField path="peak_demand_quantile" type="number" default="1.0">
    Quantile of the rolling rates that is used as the peak. `1.0` is the maximum.
  </ParamField>
  <ParamField path="sla_feedback" type="boolean" default="false">
    Calibrate the utilization that throughput sizing plans for from the SLA misses the frontend observed. The utilization starts at `throughput_target_utilization`. At each throughput tick, over the window `sla_feedback_window_seconds`:

    - It is multiplied by `1 - sla_feedback_decrease` when the share of requests with a TTFT above `ttft_ms` exceeds `sla_feedback_miss_high`, or, with `sla_feedback_itl`, when the mean ITL exceeds `sla_feedback_itl_threshold × itl_ms`. It never goes below `sla_feedback_min_utilization`.
    - It is raised by `sla_feedback_increase` after `sla_feedback_good_intervals` ticks in a row with a miss share below `sla_feedback_miss_low` and a mean ITL below `sla_feedback_itl_margin` of the ITL threshold, but not within `sla_feedback_hold_seconds` of a decrease. It never goes above `sla_feedback_max_utilization`.

    The window is rounded up to whole scrapes. With fewer than `sla_feedback_min_requests` requests in it, the TTFT miss share is not used.
  </ParamField>
  <ParamField path="sla_feedback_min_utilization" type="number" default="0.5">
    Lower bound of the calibrated utilization. Greater than `0`, at most `1`, and not above the upper bound: `sla_feedback_max_utilization`, or `throughput_target_utilization` when that is `null`.
  </ParamField>
  <ParamField path="sla_feedback_max_utilization" type="number" default="null">
    Upper bound of the calibrated utilization. `null` uses `throughput_target_utilization`, so the feedback only ever adds capacity to the configured sizing. At most `1.5`, and not below `sla_feedback_min_utilization`.
  </ParamField>
  <ParamField path="sla_feedback_miss_high" type="number" default="0.05">
    TTFT miss share above which the utilization is lowered.
  </ParamField>
  <ParamField path="sla_feedback_miss_low" type="number" default="0.01">
    TTFT miss share below which a tick counts as good. At most `sla_feedback_miss_high`.
  </ParamField>
  <ParamField path="sla_feedback_decrease" type="number" default="0.07">
    Relative decrease of the utilization on a miss.
  </ParamField>
  <ParamField path="sla_feedback_increase" type="number" default="0.02">
    Absolute increase of the utilization once the SLA holds.
  </ParamField>
  <ParamField path="sla_feedback_good_intervals" type="integer" default="2">
    Good ticks in a row before the utilization is raised.
  </ParamField>
  <ParamField path="sla_feedback_min_requests" type="integer" default="50">
    Requests the window must hold for its miss share to count.
  </ParamField>
  <ParamField path="sla_feedback_itl" type="boolean" default="true">
    Also treat a mean ITL above `sla_feedback_itl_threshold × itl_ms` as a miss.
  </ParamField>
  <ParamField path="sla_feedback_itl_threshold" type="number" default="1.0">
    Mean ITL, as a multiple of `itl_ms`, above which the window counts as a miss.
  </ParamField>
  <ParamField path="sla_feedback_itl_margin" type="number" default="0.9">
    The utilization is raised only while the mean ITL is below this fraction of the ITL threshold.
  </ParamField>
  <ParamField path="sla_feedback_guard_scale_up" type="boolean" default="true">
    Do not lower the utilization for the misses of an interval in which replicas were still starting.
  </ParamField>
  <ParamField path="sla_feedback_window_seconds" type="number" default="null">
    Window of the miss share and the mean ITL. `null` uses the throughput interval.
  </ParamField>
  <ParamField path="sla_feedback_hold_seconds" type="number" default="1800.0">
    After a decrease, the utilization is not raised for this long.
  </ParamField>
  <ParamField path="sla_feedback_feasibility" type="boolean" default="true">
    Do not count TTFT misses that no fleet size can fix. The rule is the one of `load.observed_latency_feasibility`, with `sla_feedback_feasibility_threshold` as its threshold.
  </ParamField>
  <ParamField path="sla_feedback_feasibility_threshold" type="number" default="1.0">
    Idle prefill time, as a multiple of `ttft_ms`, from which a request counts as one that no fleet size can serve within the TTFT target.
  </ParamField>
</Indent>

<ParamField path="burst_scaling.load" type="BurstLoadConfig">
  Options of the load loop. They act only with `enable_load_scaling: true`.
</ParamField>

<Indent>
  <ParamField path="scale_down_floor" type="boolean" default="false">
    Refuse a load-based scale-down from `n` to `n - 1` replicas unless `n - 1` replicas still serve the peak of the recent request rate: the `scale_down_floor_quantile` of the rate over rolling windows of `scale_down_floor_window_seconds` within the last `scale_down_floor_history_seconds`. The per-replica capacity is the modeled capacity times `sizing_utilization`. The modeled capacity is the request rate the last throughput tick sized the pool with or, when the throughput loop has not sized the pool, the performance model's rate for the mean request shape of the last `request_shape_window_seconds`. Without a modeled capacity the scale-down is allowed. With `throughput_mode: feedforward`, the feedforward step-down stops at the smallest pool this check allows.
  </ParamField>
  <ParamField path="scale_down_floor_window_seconds" type="number" default="10.0">
    Window of the rolling request rate.
  </ParamField>
  <ParamField path="scale_down_floor_history_seconds" type="number" default="300.0">
    How far back `scale_down_floor` looks for the peak.
  </ParamField>
  <ParamField path="scale_down_floor_quantile" type="number" default="1.0">
    Quantile of the rolling rates that is used as the peak. `1.0` is the maximum.
  </ParamField>
  <ParamField path="sizing_utilization" type="number" default="null">
    Share of the modeled per-replica capacity that `scale_down_floor` counts on. `null` uses `throughput_target_utilization`, or the value `throughput.sla_feedback` calibrated. Greater than `0`, at most `1.5`.
  </ParamField>
  <ParamField path="request_shape_window_seconds" type="number" default="60.0">
    Window of the mean input and output length that the load-loop options pass to the performance model for a per-replica capacity.
  </ParamField>
  <ParamField path="observed_latency" type="boolean" default="false">
    Also scale a pool up when the latency the frontend observed misses the target, whatever the engines estimate. Over `observed_latency_window_seconds`, the trigger fires for the pool that serves TTFT when the share of requests with a TTFT above `ttft_ms` exceeds `observed_latency_ttft_miss_share`, and for the pool that serves ITL when the mean ITL exceeds `observed_latency_itl_threshold × itl_ms`. The TTFT trigger does not fire on a window with fewer than `observed_latency_min_requests` requests. The ITL trigger has no request minimum: it reads the mean over the token gaps in the window, which a single long response can set.

    The TTFT share is read from the buckets of the frontend histogram: a request counts as a miss when its TTFT is above the largest bucket edge that is not above `ttft_ms`.
  </ParamField>
  <ParamField path="observed_latency_window_seconds" type="number" default="20.0">
    Window of the observed TTFT miss share and mean ITL.
  </ParamField>
  <ParamField path="observed_latency_min_requests" type="integer" default="20">
    Requests the window must hold for the TTFT trigger to fire. The ITL trigger is not subject to it.
  </ParamField>
  <ParamField path="observed_latency_ttft_miss_share" type="number" default="0.10">
    TTFT miss share above which the trigger fires.
  </ParamField>
  <ParamField path="observed_latency_itl_threshold" type="number" default="1.1">
    Mean ITL, as a multiple of `itl_ms`, above which the trigger fires.
  </ParamField>
  <ParamField path="observed_latency_settle" type="boolean" default="true">
    Ignore the observed latency until the window it reads starts after the pool's ready replica count last changed, so that one episode is not answered twice. That is one window plus the scrape lag, and longer while the Prometheus reader is behind.
  </ParamField>
  <ParamField path="observed_latency_feasibility" type="boolean" default="true">
    Do not scale for TTFT misses that no fleet size can fix. The performance model gives the prefill time of one request on an idle engine, the lowest TTFT that request can get. The Planner evaluates it at the bucket edges of the input-length histogram over the same window, and subtracts from the miss share the share of requests above the first edge at which that time reaches `observed_latency_feasibility_threshold × ttft_ms`. When the mean input length is already that long, misses are counted above the first TTFT bucket edge at or above idle prefill time + `ttft_ms` instead, so a growing queue still scales the pool. Without a performance-model answer the observed share is used as it is.
  </ParamField>
  <ParamField path="observed_latency_feasibility_threshold" type="number" default="1.0">
    Idle prefill time, as a multiple of `ttft_ms`, from which a request counts as one that no fleet size can serve within the TTFT target.
  </ParamField>
  <ParamField path="observed_latency_min_utilization" type="number" default="0.5">
    Upper bound of an observed-latency scale-up: the trigger does not take a pool above `ceil(peak request rate / (modeled per-replica capacity × this value))`, with the peak that `scale_down_floor` uses. `null` removes the bound.
  </ParamField>
  <ParamField path="learned_capacity" type="boolean" default="true">
    Acts with `observed_latency`. When the trigger fires at `n` ready replicas, the Planner remembers `learned_capacity_margin × (peak request rate of the last learned_capacity_window_seconds) / n` as a per-replica rate the pool did not serve within the targets. For `learned_capacity_hold_seconds`, `scale_down_floor` counts on no more than that rate per replica, so the pool is not shrunk back to the size that missed the target. A lower rate learned earlier stays in force until its own hold ends.
  </ParamField>
  <ParamField path="learned_capacity_margin" type="number" default="0.95">
    Share of the failed per-replica rate that is kept as the learned capacity.
  </ParamField>
  <ParamField path="learned_capacity_window_seconds" type="number" default="60.0">
    Window of the peak request rate behind the learned capacity.
  </ParamField>
  <ParamField path="learned_capacity_hold_seconds" type="number" default="1800.0">
    How long a learned capacity is used.
  </ParamField>
  <ParamField path="effect_check" type="boolean" default="true">
    Acts with `observed_latency`. Once the replicas of an observed-latency scale-up that the Planner emitted serve, the excess over the trigger threshold must have dropped by the share `effect_check_gain`, unless the request rate rose by more than `effect_check_rate_tolerance`. A quiet window after the scale-up, with too few requests to judge, ends the episode and resets the count. After `effect_check_strikes` scale-ups in a row without that effect, the trigger is disabled for that pool and latency for `effect_check_hold_seconds`, and the Planner logs a warning: more replicas do not fix this latency.
  </ParamField>
  <ParamField path="effect_check_gain" type="number" default="0.25">
    Relative drop of the excess that counts as an effect.
  </ParamField>
  <ParamField path="effect_check_rate_tolerance" type="number" default="0.10">
    Relative rise of the request rate that excuses a missing effect.
  </ParamField>
  <ParamField path="effect_check_strikes" type="integer" default="2">
    Scale-ups in a row without effect before the trigger is disabled.
  </ParamField>
  <ParamField path="effect_check_hold_seconds" type="number" default="1800.0">
    How long the trigger stays disabled.
  </ParamField>
</Indent>

## Load prediction

<ParamField path="load_predictor" type="string" default="arima">
  Prediction method for request count, ISL, and OSL.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>constant</Badge> <Badge intent="note" minimal>arima</Badge> <Badge intent="note" minimal>kalman</Badge> <Badge intent="note" minimal>prophet</Badge></span>
</ParamField>

<ParamField path="load_predictor_log1p" type="boolean" default="false">
  Apply a log1p transform to predicted request count, ISL, and OSL.
</ParamField>

<ParamField path="prophet_window_size" type="integer" default="50">
  Window size (seconds) for the Prophet predictor.
</ParamField>

<ParamField path="load_predictor_warmup_trace" type="string" default="null">
  Path to a warmup trace file for bootstrapping predictions.
</ParamField>

<ParamField path="kalman_q_level" type="number" default="1.0">
  Kalman process noise for the level component.
</ParamField>

<ParamField path="kalman_q_trend" type="number" default="0.1">
  Kalman process noise for the trend component.
</ParamField>

<ParamField path="kalman_r" type="number" default="10.0">
  Kalman measurement noise.
</ParamField>

<ParamField path="kalman_min_points" type="integer" default="5">
  Minimum data points before Kalman predictions activate.
</ParamField>

## Prometheus metrics

These fields default from environment variables and are excluded from serialized output. Set them in the config object or through the noted environment variable.

<ParamField path="metric_pulling_prometheus_endpoint" type="string" default="env PROMETHEUS_ENDPOINT">
  Prometheus endpoint the Planner queries for traffic metrics. Defaults to `PROMETHEUS_ENDPOINT`, else `http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090`.
</ParamField>

<ParamField path="metric_pulling_prometheus_token" type="string" default="env PROMETHEUS_TOKEN">
  Optional bearer token sent as `Authorization: Bearer <token>` on every PromQL request. Read once at startup.
</ParamField>

<ParamField path="metric_pulling_prometheus_token_file" type="string" default="env PROMETHEUS_TOKEN_FILE">
  Path to a file containing a bearer token, re-read before every request so rotated tokens are picked up without a restart.
</ParamField>

<ParamField path="metric_pulling_prometheus_ssl_verify" type="boolean" default="false">
  Verify the upstream Prometheus TLS certificate. Defaults from `PROMETHEUS_SSL_VERIFY` (`1`/`true`/`yes` enable it). Pair with a CA bundle for a private CA.
</ParamField>

<ParamField path="metric_pulling_prometheus_extra_query_params" type="object" default="env PROMETHEUS_EXTRA_QUERY_PARAMS">
  Fixed key/value pairs appended as URL query parameters on every PromQL request. Set `PROMETHEUS_EXTRA_QUERY_PARAMS` as a URL query string, for example `namespace=my-ns&tenant=foo`.
</ParamField>

<ParamField path="metric_pulling_prometheus_ca_bundle" type="string" default="env PROMETHEUS_CA_BUNDLE">
  Path to a CA bundle for verifying the upstream Prometheus TLS certificate. When set, the bundle is used for verification regardless of `metric_pulling_prometheus_ssl_verify`. Must point to an existing file.
</ParamField>

<ParamField path="metric_pulling_prometheus_request_timeout_seconds" type="number" default="10.0">
  Connection and read inactivity timeout in seconds for each Prometheus API request. Defaults from `DYN_PLANNER_PROMETHEUS_REQUEST_TIMEOUT_SECONDS` and must be greater than `0`. This is not a total wall-clock deadline: a response that continues delivering data can run longer. The Planner does not retry failed requests within the same collection cycle.
</ParamField>

<ParamField path="metric_reporting_prometheus_port" type="integer" default="0">
  Port on which the Planner exposes its own `dynamo_planner_*` metrics. Defaults from `PLANNER_PROMETHEUS_PORT`. `0` disables.
</ParamField>

## Advisory mode

<ParamField path="advisory" type="boolean" default="false">
  Suggestion-only mode. The Planner computes, logs, exports, and reports recommended replica counts and [retune](#retune-experimental) decisions without executing any of them or changing the deployment. Use it to evaluate a new configuration or validate SLA targets against production traffic. The runtime configuration APIs, such as `PATCH /v1/min-endpoints`, still change the Planner's own settings.

  Planner-in-the-loop replay honors it too: an advisory replay keeps the simulated deployment at its starting replicas and router parameters, reports the recommendations in `planner.recommended_scaling_events`, and records a retune decision that would apply with outcome `advisory`. See [Replay in Advisory Mode](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#replay-in-advisory-mode).
</ParamField>

## Diagnostics and reporting

<ParamField path="report_interval_hours" type="number" default="24.0">
  Generate an HTML diagnostics report every N hours (simulated time). Set to `null` to disable. Must be a positive finite number or `null`.
</ParamField>

<ParamField path="report_output_dir" type="string" default="./planner_reports">
  Directory for HTML diagnostics reports.
</ParamField>

<ParamField path="report_filename" type="string" default="null">
  Fixed report filename written under `report_output_dir`. When unset, a timestamped name is used.
</ParamField>

<ParamField path="report_write_gzip_log" type="boolean" default="true">
  Write a compressed JSONL diagnostics log (`.log.jsonl.gz`) next to each HTML report.
</ParamField>

<ParamField path="live_dashboard_port" type="integer" default="8080">
  Port for the live diagnostics dashboard HTTP server. `0` disables. When enabled, visit `http://host:port/` for a real-time Plotly report.
</ParamField>

## Runtime configuration

<ParamField path="control_api_port" type="integer" default="9086">
  Port for the runtime minimum-endpoint API. The server listens only on `127.0.0.1`; `0` disables it. Updates are process-local, are not persisted to the Planner ConfigMap, and take effect on the next planner tick.
</ParamField>

### Runtime minimum endpoint API

The Planner exposes `GET /v1/min-endpoints` and partial `PATCH /v1/min-endpoints`. The request and response fields depend on the active mode:

| Mode | Runtime fields |
| --- | --- |
| `disagg` | `prefill_min_endpoint`, `decode_min_endpoint` |
| `prefill` | `prefill_min_endpoint` |
| `decode` | `decode_min_endpoint` |
| `agg` | `min_endpoint` |

The API has no authentication and is not exposed by a Kubernetes Service. For Kubernetes deployments, port-forward directly to the Planner pod:

```bash
kubectl port-forward pod/<planner-pod> 9086:9086
curl http://127.0.0.1:9086/v1/min-endpoints
curl --request PATCH http://127.0.0.1:9086/v1/min-endpoints \
  --header 'Content-Type: application/json' \
  --data '{"prefill_min_endpoint": 2}'
```

PATCH is atomic. Malformed JSON, unknown fields, and empty patches return HTTP `400`. `null`, a negative `min_endpoint`, component-specific minimums below `1`, fields that are inactive for the current mode, and minimums that exceed the configured GPU or power budget return HTTP `422` without changing the active configuration.

### System-port reconfiguration API

<ParamField path="enable_runtime_reconfiguration" type="boolean" default="false">
  Enable the Planner control API on the existing `DYN_SYSTEM_PORT` listener.
  The runtime must have a system listener enabled. Kubernetes Planner deployments
  configure this port as `9090`.
</ParamField>

<ParamField path="runtime_warmup_trace_dir" type="string" default="null">
  Directory containing permitted runtime warmup traces. Required when submitting
  `warmup_trace`; paths must remain inside this directory, and symlinks are rejected.
  This setting cannot be changed through the runtime API.
</ParamField>

<Warning>
  This API changes scaling behavior and has no application authentication. Restrict
  access to the system listener to trusted controllers and operators before enabling it.
  The existing localhost `9086` API remains available with its original configuration.
</Warning>

| Method and path | Response |
| --- | --- |
| `GET /engine/planner/config` | Applied settings, `instance_id`, `revision`, and `supported_fields`. |
| `PATCH /engine/planner/config` | `202` with an operation ID after validation and admission. |
| `GET /engine/planner/operations/{request_id}` | Operation state: `preparing`, `warming`, `applied`, or `failed`. |

The supported configuration groups are:

| Group | Fields |
| --- | --- |
| Endpoint floors and GPU budgets | Mode-specific minimum endpoint fields from the table above, `min_gpu_budget`, `max_gpu_budget`. |
| SLA targets | `ttft_ms`, `itl_ms`. |
| Scaling modes and intervals | `enable_throughput_scaling`, `enable_load_scaling`, `throughput_adjustment_interval_seconds`, `load_adjustment_interval_seconds`. |
| Scaling policy | `max_throughput_scaling_replicas`, `load_scaling_down_sensitivity`, `prefill_scale_up_queue_tokens`, `prefill_scale_down_queue_tokens`, `decode_scale_up_kv_rate`, `decode_scale_down_kv_rate`. |
| Load prediction | `load_predictor`, `load_predictor_log1p`, `prophet_window_size`, `kalman_q_level`, `kalman_q_trend`, `kalman_r`, `kalman_min_points`. |

Fields retain their normal mode-specific meaning. For example, the explicit queue/KV
thresholds are used by `optimization_target: load`, and under any other target than `sla`
the Planner keeps scaling on load only, whatever the flags say. An update is validated as a
whole configuration, so it cannot turn both scaling modes off, and with both on the load
interval must stay shorter than the throughput interval. Both intervals must remain
multiples of `scheduling.scale_interval_seconds`, which is fixed at startup.

A new load predictor needs `optimization_target: sla` with throughput scaling enabled,
and `warmup_trace` or `cold_start: true`. An update needs one when it changes a predictor
field, changes `throughput_adjustment_interval_seconds` (the predictor's step and the
bucket length of its history), or turns throughput scaling on. Other scaling-mode changes
keep the running predictor and the live FPM samples:

- Turning a mode on registers its builtin plugins as at startup, so they first run one
  interval later; turning it off unregisters them. Turning throughput scaling off, or
  load scaling on, also drops the last throughput targets, which would otherwise floor
  load scaling at a stale target.
- A mode that stays on keeps its builtin plugins and their state. After an interval
  change, it next runs one new interval after its last run.
- A new load interval also sets the FPM freshness window to three load intervals.
- A throughput-only SLA Planner keeps pulling FPM samples at the load interval to refit its
  performance model, so turning load scaling on later does not start that model cold.

`scheduling.scale_interval_seconds`, AIS performance models, deployment topology, and
other fields are rejected by this API. The rejected fields include the load-scaling gates
(`load_scale_cooldown_seconds`, `load_scale_down_min_completion_ratio`,
`load_scale_down_spacing_request_factor`, `load_scale_down_hold_share_ticks`),
`load_agg_itl_estimate`, `throughput_target_utilization`,
`throughput_require_eligible_capacity`, and `throughput_mode`. With `throughput_mode: feedforward`,
an update that turns a scaling mode off is rejected. An update that turns load scaling on
starts the load-scaling gates over: the cooldown, the hold counts, the spacing, and the
request flow.
With [live retune](../../kubernetes/auto-deployment/planner-live-retune.md) (`retune.executor: dgdr`),
an update of `ttft_ms` or `itl_ms` that changes the retune scoring SLA, because `retune.sla_ttft_ms`
or `retune.sla_itl_ms` is unset, is rejected with HTTP `422`. To change the SLA, restart the
Planner with the new values; to keep `ttft_ms` and `itl_ms` changeable at runtime, start it with
both `retune` SLA fields set.

Use the instance ID and revision returned by GET when submitting an update:

```json
{
  "instance_id": "<instance_id from GET>",
  "expected_revision": 0,
  "request_id": "sweep-42",
  "config": {
    "ttft_ms": 800,
    "load_predictor": "kalman",
    "kalman_min_points": 5
  },
  "warmup_trace": "recent-traffic.jsonl"
}
```

`config` is a nonempty partial update. A predictor change requires either `warmup_trace`
or explicit `cold_start: true`. The trace must be a single regular Dynamo/Mooncake JSONL
or JSONL.GZ file inside `runtime_warmup_trace_dir`. Relative paths are resolved from
that directory; absolute paths must also be inside it. Runtime warmup accepts at most
16 MiB of stored data and 16 MiB after decompression, and at most 4,096 aggregation
intervals (including idle gaps). Directories and globs remain supported by the startup
`load_predictor_warmup_trace` option but are rejected by runtime reconfiguration.
Observations are bucketed at the candidate's `throughput_adjustment_interval_seconds`. Warmup must provide enough
effective samples for request count, ISL, and OSL and complete a successful forecast.
SLA/budget-only updates do not require warmup. Supplying a trace explicitly also allows rewarming an unchanged predictor.

The active configuration continues serving while a candidate is prepared. Preparation
has a 120-second deadline and only one preparation can run at a time. If a background
fit outlives its deadline, its result cannot activate and further preparations are
rejected until that work exits; updates that do not replace the predictor remain available.
Invalid data, failed fitting, or a changed revision leave the active settings unchanged.
Successful activation occurs between decisions and increments the revision. An update that
leaves the scaling modes and intervals unchanged preserves the existing prediction and scaling
cadence, including changes to SLA targets, `max_throughput_scaling_replicas`, and predictor
settings. A scaling-mode or interval change sets the new cadence as described above. The next scheduled throughput
decision uses the active settings and the full trailing traffic window; predictor replacement
does not delay that decision. Performance models, worker state, and already-admitted
scaling operations are retained. `applied` means the
configuration is active; it does not mean the deployment has finished scaling.

A successful write through the legacy minimum-endpoint API also changes the revision
reported here. If it happens during preparation, the pending update fails with
`error_type: conflict`.
Updates are process-local and are not written to the Planner ConfigMap. A restart creates
a new `instance_id` and restores startup settings. Address the intended Planner instance
directly rather than distributing a conditional write across replicas.

Retry the identical request with the same `request_id` to retrieve its retained operation
without applying it twice. The last 32 operations are retained in memory. Reusing an ID
for different content returns `409`; an evicted operation returns `404`, so inspect the applied revision before submitting another update.

Malformed JSON returns `400`; invalid or unsupported updates return `422`; instance,
revision, idempotency, and concurrent-update conflicts return `409`; unavailable control
returns `503`. Requests exceeding 64 KiB return `413`. Preparation failures after `202`
are reported by the operation's `state`, `error`, and `error_type` fields.

## Scheduling and plugin pipeline

The Planner runs the builtin plugin pipeline by default. `scheduling` controls pipeline cadence; `plugin_registration` controls how plugins register, authenticate, and communicate. For the pipeline model, see [Runtime Pipeline](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#runtime-pipeline).

<ParamField path="scheduling" type="SchedulingConfig">
  Plugin-pipeline scheduling. Rejects unknown fields.
</ParamField>

<Indent>
  <ParamField path="scale_interval_seconds" type="number" default="gcd of enabled builtin intervals">
    Base pipeline cadence. The pipeline wakes once per interval; each plugin's `execution_interval_seconds` decides whether it fires. When unset, computed as the gcd of `load_adjustment_interval_seconds` and, when throughput scaling is enabled, `throughput_adjustment_interval_seconds`. Must be greater than 0 and evenly divide both adjustment intervals.
  </ParamField>
  <ParamField path="tick_max_duration_seconds" type="number" default="30.0">
    Outer wall-clock deadline wrapping the full 4-stage pipeline. Exceeding it aborts the tick; the next tick runs from a clean state. Replay does not apply it: a replayed tick runs to completion, however long it takes on the host. Must be greater than 0.
  </ParamField>
  <ParamField path="external_plugins" type="[]ExternalPluginEntry" default="[]">
    Static external-plugin registrations applied at startup. Per-entry failures are logged but do not crash the Planner. See [ExternalPluginEntry](#externalpluginentry).
  </ParamField>
  <ParamField path="gateway" type="GatewayConfig">
    gRPC registration gateway for self-registering plugins. Disabled by default.
  </ParamField>
  <Indent>
    <ParamField path="enabled" type="boolean" default="false">
      Open the gRPC gateway at `listen`. Not needed for static `external_plugins`.
    </ParamField>
    <ParamField path="listen" type="string" default="unix:///var/run/dynamo/planner/registry.sock">
      Bind address. A `unix:` socket path for in-Pod registration, or `host:port` for TCP.
    </ParamField>
    <ParamField path="allow_insecure" type="boolean" default="false">
      Permit binding a plaintext (no-TLS) gateway on a TCP listen. Fails closed by default because the gateway receives plugins' shared-secret tokens. `unix:` listens are always allowed.
    </ParamField>
  </Indent>
</Indent>

<ParamField path="plugin_registration" type="PluginRegistrationConfig">
  Plugin registry configuration — auth, transport, heartbeat, and in-process plugins. Rejects unknown fields.
</ParamField>

<Indent>
  <ParamField path="auth" type="AuthConfig">
    Registry authentication. In the Planner process, an empty `trusted_sources` activates a legacy compatibility fallback to unauthenticated access and logs a warning. This fallback is **DEV ONLY**; do not rely on it as an intentional configuration. Select `allow_unauthenticated` explicitly for development. Production deployments must configure `static_secret`.
  </ParamField>
  <Indent>
    <ParamField path="trusted_sources" type="[]string" default="[]">
      Accepted auth sources. Use `['allow_unauthenticated']` for development, or `['static_secret']` with `static_secrets` for production.

      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>static_secret</Badge> <Badge intent="note" minimal>allow_unauthenticated</Badge></span>
    </ParamField>
    <ParamField path="static_secrets" type="object" default="{}">
      Map of `secret_value` to `subject_label`. Populate from a mounted Kubernetes Secret rather than hard-coding in the ConfigMap.
    </ParamField>
  </Indent>
  <ParamField path="transport" type="TransportConfig">
    Outbound gRPC transport settings for calling plugins.
  </ParamField>
  <Indent>
    <ParamField path="allow_insecure_grpc" type="boolean" default="false">
      Allow plaintext `grpc://` plugin endpoints. Required to use any `grpc://` endpoint; mTLS support is not yet shipped.
    </ParamField>
    <ParamField path="request_timeout_seconds" type="number" default="5.0">
      Per-RPC timeout applied to every plugin call. A plugin that exceeds it raises `PluginTimeoutError`; the stage continues with the remaining plugins. Replay does not apply it to in-process plugins: a replayed tick runs to completion, however long it takes on the host. Must be greater than 0.
    </ParamField>
    <ParamField path="keepalive_time_ms" type="integer" default="30000">
      gRPC keepalive time, in milliseconds.
    </ParamField>
    <ParamField path="max_message_size_bytes" type="integer" default="10485760">
      Maximum gRPC message size (10 MB).
    </ParamField>
  </Indent>
  <ParamField path="protocol_version_min" type="string" default="1.0">
    Minimum accepted plugin protocol version.
  </ParamField>
  <ParamField path="protocol_version_max" type="string" default="1.0">
    Maximum accepted plugin protocol version.
  </ParamField>
  <ParamField path="heartbeat_timeout_seconds" type="number" default="15.0">
    Reserved liveness setting. Heartbeats update registry timestamps, but no monitor currently applies this timeout or evicts plugins automatically.
  </ParamField>
  <ParamField path="heartbeat_missed_threshold" type="integer" default="2">
    Reserved liveness setting. Automatic missed-heartbeat eviction is not currently wired.
  </ParamField>
  <ParamField path="in_process_plugins" type="[]InProcessPluginSpec" default="[]">
    In-process plugins loaded from Python modules at startup. See [InProcessPluginSpec](#inprocesspluginspec).
  </ParamField>
  <ParamField path="admin" type="AdminAuthConfig">
    Admin (ListPlugins) RBAC config. Parsed but currently inert — the gateway default-denies `ListPlugins` regardless of `mode`.
  </ParamField>
  <Indent>
    <ParamField path="mode" type="string" default="allow_all">
      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>allow_all</Badge> <Badge intent="note" minimal>k8s_rbac</Badge></span>
    </ParamField>
  </Indent>
</Indent>

<a id="retune-experimental-simulation-only"></a>

## Retune (Experimental)

`retune` makes the Planner periodically replay the last window of recorded traffic against a grid of router and Planner parameters and apply the best point by `objective`, SLA goodput per GPU by default. This section is the field contract. For the concept, see [Periodic Retune](../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md#periodic-retune-experimental); for windows, scoring, and decision timing, see [Planner Design](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#retune-experimental); to run it in replay, see [Simulate Retune](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#simulate-retune-experimental); to run it on a live deployment, see [Planner Live Retune](../../kubernetes/auto-deployment/planner-live-retune.md).

<Warning>
**Experimental.** Where retune runs depends on `executor`:

- `local`, the default, runs only inside planner-in-the-loop offline replay: `dynamo.replay.run_trace_replay` with `trace_format="dynamo"`, or `aisimulate predict --stack dynamo` on a Dynamo request trace. A live Planner rejects it at startup.
- `dgdr` runs on a live Planner on Kubernetes, through DGDR v1beta2 Requests. It retunes three KV router knobs, with fixed replicas or with scaling, and with scaling the Planner fields of `retune.planner` too. It is meant for development clusters only; see [Planner Live Retune](../../kubernetes/auto-deployment/planner-live-retune.md).
</Warning>

<ParamField path="retune" type="RetuneConfig" default="null">
  Periodic replay-based retune. Rejects unknown fields. Requires `mode` `agg` or `disagg`, and a non-empty `router` or `planner` search domain.

  To retune with fixed replicas (retune-only mode), set **both** `enable_load_scaling: false` and `enable_throughput_scaling: false` explicitly. Only that combination skips the easy-mode forcing and the "at least one scaling mode" rule; every other combination keeps them. A retune-only Planner never scales, not even to fit `min_gpu_budget`/`max_gpu_budget` or a minimum endpoint count, runs no load loop, and pulls no forward-pass metrics. It still ticks every `scheduling.scale_interval_seconds` (by default the 5-second load interval); to tick less often, set `scheduling.scale_interval_seconds` and `load_adjustment_interval_seconds` together.

  With load or throughput scaling enabled, `scheduling.external_plugins` must be empty and `scheduling.gateway.enabled` must be `false`, because every candidate replay runs an inner Planner. That inner Planner always scales and never runs batch scheduling, even when the Planner is advisory.

  With [`advisory: true`](#advisory-mode), retune keeps sweeping and scoring, but a decision that would apply is recorded with outcome `advisory` and the point it recommends, and nothing changes.
</ParamField>

<Indent>
  <ParamField path="interval_seconds" type="number" required={true}>
    Window length and decision cadence `T`. Must be greater than 0 and a multiple of `scheduling.scale_interval_seconds`.
  </ParamField>
  <ParamField path="grace_seconds" type="number" default="60.0">
    Delay after a window ends before its sweep launches. Requests that complete after the launch time are excluded from the window. Must be 0 or greater.
  </ParamField>
  <ParamField path="history_seconds" type="number" default="null">
    Trace history before each window that warms the load predictors of candidate planners and of a newly selected predictor. With throughput scaling, replay reads this history from the replayed trace and, before its first request, from `load_predictor_warmup_trace`, which must then be a Dynamo request trace that ends at or before the first replayed request; without throughput scaling no history is read. `null` resolves to the minimum the predictors need: `throughput_adjustment_interval_seconds` × max(`prophet_window_size`, `kalman_min_points`) over the current predictor and the load-predictor candidates, or 0 without throughput scaling. An explicit value must be 0 or greater, and a value smaller than that minimum is rejected.
  </ParamField>
  <ParamField path="decision_latency_seconds" type="number | measured" default="0.0">
    Delay from sweep launch to decision. A number is a fixed delay, 0 or greater. `measured` uses the sweep's own wall-clock time, capped at `timeout_seconds`, times `decision_latency_scale`; it depends on the replay host, so it is not reproducible across hosts or runs. The decision lands no earlier than one Planner tick after launch. See [Decision Timing](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#decision-timing) for the mechanics and [Decision Latency](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#decision-latency) for choosing a value. With executor `dgdr`, the decision lands when the sweep returns, so this must be 0, or `measured` with `decision_latency_scale: 1`.
  </ParamField>
  <ParamField path="decision_latency_scale" type="number" default="1.0">
    Multiplier on the measured sweep time, for example to model a production sweep host that is slower or faster than the replay host. Must be greater than 0. A value other than 1 requires `decision_latency_seconds: measured`. Above 1, set `timeout_seconds` ≤ `interval_seconds` / scale (the default, `interval_seconds`, is rejected); the modeled deadline is then scale × `timeout_seconds`.
  </ParamField>
  <ParamField path="timeout_seconds" type="number" default="null">
    Wall-clock deadline for one sweep; its workers are killed after it and the decision is `timeout`. `null` means `interval_seconds`. Must be greater than 0. Requires `timeout_seconds` ≤ `interval_seconds`. A numeric `decision_latency_seconds` must also be ≤ `timeout_seconds`; with `measured`, `decision_latency_scale` × `timeout_seconds` must also be ≤ `interval_seconds`. This keeps at most one sweep in flight. With executor `dgdr`, it is required, must be ≤ `interval_seconds` − 600, and includes the window cut.
  </ParamField>
  <ParamField path="objective" type="string" default="GoodputPerGPU">
    Metric each candidate replay is scored on, written as the DGDR v1beta2 `spec.objective.metric` value. `TTFT` and `E2ELatency` are minimized; the others are maximized. See [Objectives](#objectives) for what each one scores. With load or throughput scaling enabled, only `GoodputPerGPU` and `ThroughputPerGPU` are accepted; retune-only mode accepts every value.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Throughput</Badge> <Badge intent="note" minimal>ThroughputPerGPU</Badge> <Badge intent="note" minimal>ThroughputPerUser</Badge> <Badge intent="note" minimal>TTFT</Badge> <Badge intent="note" minimal>E2ELatency</Badge> <Badge intent="note" minimal>Goodput</Badge> <Badge intent="note" minimal>GoodputPerGPU</Badge></span>
  </ParamField>
  <ParamField path="sla_ttft_ms" type="number" default="null">
    TTFT SLA of the `Goodput` and `GoodputPerGPU` objectives; other objectives ignore it. Must be greater than 0. `null` uses the Planner's `ttft_ms`; in `aisimulate predict`, `null` takes `evaluation.sla.ttft_ms` when it is set (see [Requirements](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#requirements)).
  </ParamField>
  <ParamField path="sla_itl_ms" type="number" default="null">
    ITL SLA of the `Goodput` and `GoodputPerGPU` objectives; other objectives ignore it. Must be greater than 0. `null` uses the Planner's `itl_ms`; in `aisimulate predict`, `null` takes `evaluation.sla.itl_ms` when it is set (see [Requirements](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#requirements)).
  </ParamField>
  <ParamField path="min_improvement_percentage" type="number" default="3.0">
    Apply the best candidate only if it beats the current point's score on the same window by more than this percentage of that score: a higher score for a maximized `objective`, a lower one for `TTFT` and `E2ELatency`. Must be in [0, 100). Candidate replays share one random seed, so a candidate that changes no routing or scaling decision scores exactly the current point and is kept; see [Candidates and the Sweep](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#candidates-and-the-sweep). To choose a value, see [Measure the Gain](../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx#measure-the-gain).
  </ParamField>
  <ParamField path="max_candidates" type="integer" default="512">
    Upper bound on the expanded grid size (the product of all domain sizes), on the values of each knob, and separately on the number of load-predictor candidates. Must be at least 1. A grid that exceeds it is rejected with the size of each dimension. For the candidate set a sweep replays, see [Candidates and the Sweep](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#candidates-and-the-sweep).
  </ParamField>
  <ParamField path="max_parallel" type="integer" default="2">
    Number of sweep worker processes of executor `local`. Must be at least 1. Each worker replays one candidate at a time, so memory grows with this value and the window size. Executor `dgdr` ignores it and uses `dgdr.run.parallelism`.
  </ParamField>
  <ParamField path="router" type="object | string" default="null">
    Router search domain, written like the `router` section of `aisimulate recommend --stack dynamo` (see [Search domains](#search-domains)). A knob omitted from the map searches its AISimulate default domain; write a scalar to pin it. `default` searches the whole AISimulate default domain. `null` (or no `router` field) keeps every router parameter at its startup value; an empty map `{}` is rejected. A searched router requires `router_mode="kv_router"` (`router.policy: kv_router` in `aisimulate predict`) with the default worker-selection policy, no `overlap_score_weight`, and conditional disaggregation disabled.
  </ParamField>
  <ParamField path="planner" type="object | string" default="null">
    Planner search domain, written like the `planner` section of `aisimulate recommend --stack dynamo` and limited to what a running Planner can change (see [Search domains](#search-domains)). `default` searches the parts of the AISimulate default domain that apply to this Planner. `null` (or no `planner` field) keeps every Planner field unchanged; an empty map `{}` is rejected. A written knob or group requires load or throughput scaling, and the scaling mode that uses it: for example, `load_sensitivity` needs load scaling, and `load_predictor` needs `optimization_target: sla` with throughput scaling. A searched field must have a value in the Planner config. `ttft_ms` and `itl_ms` are never searched.
  </ParamField>
  <ParamField path="executor" type="string" default="local">
    Where sweeps run. `local` replays the candidates in worker processes of the Planner and runs only inside planner-in-the-loop replay; a live Planner rejects it at startup with `planner.retune is replay-only with executor 'local'; use executor: dgdr`. `dgdr` runs each sweep as DGDR v1beta2 Requests from a live Planner on Kubernetes and requires the `dgdr` section below. **Experimental**, development clusters only: see [Planner Live Retune](../../kubernetes/auto-deployment/planner-live-retune.md).

    With `dgdr`, the Planner also rejects at startup a config that breaks a [configuration rule](../../kubernetes/auto-deployment/planner-live-retune.md#deployment-rules) of live retune: it requires `environment: kubernetes`, a `router` domain (pin its knobs with scalars to retune only the Planner) that writes only `overlap_score_credit`, `prefill_load_scale`, `temperature`, `policy: kv_router` and `prefill_load_model: {type: none}`, the `timeout_seconds` and `decision_latency_seconds` limits above, a `dgdr.engine` that follows the rules below, and a largest grid shard of at most 100 points that fits the [time budget](../../kubernetes/auto-deployment/planner-live-retune.md#time-budget). With scaling, the Planner points are one more shard dimension, the history read takes another `cut_budget_seconds`, and the history before a window may hold at most 1024 buckets of the shortest throughput interval.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>local</Badge> <Badge intent="note" minimal>dgdr</Badge></span>
  </ParamField>
  <ParamField path="dgdr" type="DgdrExecutorConfig" default="null">
    Settings of executor `dgdr`. Required when `executor` is `dgdr`, and rejected otherwise. Rejects unknown fields. Enable operator-owned wiring with `spec.components[*].retune` on the DGD's Planner component. The Planner consumes an immutable versioned launch contract for storage, admin access, and router startup values, gated by current target publication. Other router settings use existing SDK defaults. Remaining checks reject directly specified unsupported launch flags, but do not evaluate environment lists, variable references, shell scripts, or policy-file contents. They do not establish the complete effective frontend configuration. [Planner Live Retune](../../kubernetes/auto-deployment/planner-live-retune.md) shows a complete example.
  </ParamField>
  <Indent>
    <ParamField path="claim_name" type="string" deprecated={true}>
      Optional compatibility setting. Trace storage comes from the operator-injected launch contract. An explicitly supplied claim must match that binding; omission does not infer a claim from authored Pod templates.
    </ParamField>
    <ParamField path="mount_path" type="string" default="/trace" deprecated={true}>
      Optional compatibility setting for the absolute trace mount. The launch contract supplies the actual path. An explicitly supplied value must match it.
    </ParamField>
    <ParamField path="segments_dir" type="string" default="segments" deprecated={true}>
      Optional compatibility setting for the claim-relative frontend trace directory. The launch contract supplies the actual directory; an explicitly supplied value must match it. The layout is `<segments_dir>/<dgd>/<pod>/`.
    </ParamField>
    <ParamField path="windows_dir" type="string" default="windows" deprecated={true}>
      Optional compatibility setting for the claim-relative replay-window directory. The launch contract supplies the actual directory; an explicitly supplied value must match it. Window files use `<windows_dir>/<dgd>/<window_end_ms>-<selection>.jsonl.gz`, where `<selection>` is a digest of the window's start, end, and cutoff.
    </ParamField>
    <ParamField path="phase_seconds" type="number" default="0.0">
      Window phase. Window `k` is `[phase_seconds + k × interval_seconds, phase_seconds + (k+1) × interval_seconds)` in epoch seconds, so a restarted Planner continues the same windows. Must be 0 or greater.
    </ParamField>
    <ParamField path="model" type="string" required={true}>
      Hugging Face repository ID the workers serve, written as each Request's `spec.model.name`. AISimulate must be able to resolve the repository. For gated repositories, set up the [Hugging Face Secret](../../kubernetes/auto-deployment/dgdr-v1beta2.md#authenticate-to-hugging-face) in the DGD namespace. The Run Job has no model mount.
    </ParamField>
    <ParamField path="sku" type="string" required={true}>
      GPU SKU, written as each Request's `spec.hardware.gpu.sku`.
    </ParamField>
    <ParamField path="engine" type="object" required={true}>
      The pinned AISimulate `engine` section, written as each Request's `spec.aisim.inputOverrides.engine`. Every value must be a scalar, each worker role of `mode` sets one `parallelism.preset` entry and both scheduler knobs, and `replicas` must not be set: the Planner fills them in from the DGD spec at each launch. See [Engine section](../../kubernetes/auto-deployment/planner-live-retune.md#engine-section).
    </ParamField>
    <ParamField path="cut_budget_seconds" type="number" default="900.0">
      Deadline of the subprocess that cuts a window file from the segments. Must be greater than 0.
    </ParamField>
    <ParamField path="job_startup_seconds" type="number" default="300.0">
      Run Job start-up time reserved when deciding whether a shard can still finish before the window's deadline. Must be 0 or greater.
    </ParamField>
    <ParamField path="run" type="DgdrRunConfig">
      How each DGDR Run evaluates its points. Rejects unknown fields.
    </ParamField>
    <Indent>
      <ParamField path="parallelism" type="integer" default="8">
        AISimulate `optimizer.parallelism` of each Run. Must be at least 1. The Run Job's CPU and memory may lower the effective value.
      </ParamField>
      <ParamField path="candidate_timeout_seconds" type="number" default="1800.0">
        AISimulate `optimizer.candidate_timeout_seconds` of each Run. Must be greater than 0.
      </ParamField>
      <ParamField path="max_shards" type="integer" default="3">
        Most grid shards, one Request each, per window. A shard is a Cartesian sub-grid of at most 100 points. The common-random-numbers probe and off-grid points are extra single-point Requests and do not count. Must be in [1, 16].
      </ParamField>
    </Indent>
    <ParamField path="keep_requests" type="integer" default="5">
      Windows whose finished Requests are kept for audit; older ones are deleted. Must be 0 or greater.
    </ParamField>
    <ParamField path="max_window_rows" type="integer" default="5000000">
      A window with more requests fails with `window_too_large`. Must be at least 1.
    </ParamField>
    <ParamField path="promote_last_advisory" type="boolean" default="false">
      On switching from `advisory: true` to `false`, apply the last advisory recommendation if it is at most one interval old and the configuration is unchanged.
    </ParamField>
    <ParamField path="lease_duration_seconds" type="number" default="60.0">
      Duration of the leadership Lease, renewed every third of it or sooner. Must be at least 37: the Planner stops acting as leader 15 seconds (three 5-second Kubernetes request timeouts) before the Lease expires, and two renewals of up to 11 seconds each must fit before then.
    </ParamField>
    <ParamField path="actuator_interval_seconds" type="number" default="15.0">
      Period of the router and clean-up rounds. Must be greater than 0.
    </ParamField>
  </Indent>
</Indent>

### Objectives

`retune.objective` takes the values of the DGDR v1beta2 `spec.objective.metric` enum, spelled the same, and scores each as the AISimulate optimization target the Dynamo operator maps it to. Scores are in the metric's units, and decisions record them as `baseline_score` and `best_score`.

| Value | AISimulate target | Score | Better |
|---|---|---|---|
| `Throughput` | `throughput` | Output tokens per second of the replay | Higher |
| `ThroughputPerGPU` | `throughput_per_gpu` | `Throughput` divided by the average provisioned GPUs | Higher |
| `ThroughputPerUser` | `throughput_per_user` | Mean output tokens per second per user, over token gaps | Higher |
| `TTFT` | `ttft` | Mean time to first token, in milliseconds | Lower |
| `E2ELatency` | `e2e_latency` | Mean end-to-end latency, in milliseconds | Lower |
| `Goodput` | `goodput` | SLA-good output tokens per second of the window | Higher |
| `GoodputPerGPU` (default) | `goodput_per_gpu` | `Goodput` divided by the average provisioned GPUs | Higher |

- **SLA.** Only `Goodput` and `GoodputPerGPU` count SLA-good tokens, against `sla_ttft_ms` and `sla_itl_ms`. The other objectives ignore both fields.
- **Time base.** A candidate replay runs until every request of the window completes, so its duration is the window plus a drain that differs by candidate. `Goodput` and `GoodputPerGPU` are rescaled to the window length; the throughput objectives are not, so they rank the candidate that finishes the window's tokens sooner. [Scoring and Outcomes](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#scoring-and-outcomes) gives the formulas and the reasons.
- **Missing inputs.** A replay that lacks an input of the objective fails that candidate instead of scoring it, for example `TTFT` with no first-token samples, or a per-GPU objective without GPU-hours.
- **Scaling.** With load or throughput scaling enabled, each candidate replay runs a Planner that sizes its own replicas, and `retune.planner` can search the scaling policy. A metric that is not divided by GPUs improves with more GPUs and would apply the candidate that provisions the most, so only `GoodputPerGPU` and `ThroughputPerGPU` are accepted. `ThroughputPerGPU` ignores the SLA, so with scaling it favors the candidate that serves the window on the fewest GPUs, whatever its latency. `GoodputPerGPU` counts only SLA-good tokens, but a candidate that provisions fewer GPUs can still score higher while it meets the SLA for fewer requests; retune has no SLA-attainment floor, so check `completed_requests` and `goodput_completed_requests` in the decision metrics when the scaling policy is searched.

### Search domains

`retune.router` and `retune.planner` use the knob names, value syntax, and default domains of the Dynamo router and Planner adapters of `aisimulate recommend --stack dynamo`:

- **Values.** A knob takes the [domain syntax](dynosim-sweep-reference.mdx#domain-syntax) of `aisimulate recommend`: a scalar, `{choices: [...]}`, `{range: {min, max, step}}`, or, for the `scaling_policy`, `load_sensitivity` and `load_predictor` groups, `{preset: ...}`. Retune adds these rules:
  - A range must be enumerable: a range without `step` and a `scale: log` range are rejected. A range with `min` equal to `max` is one value. Stepped ranges are computed in decimal, so `{min: 0.0, max: 0.3, step: 0.1}` ends at 0.3.
  - Each knob may expand to at most `max_candidates` values.
  - A bare list (`[0.5, 1.0]`) is rejected; write `{choices: [0.5, 1.0]}`.
  - In YAML, write floats with a decimal point and a signed exponent (`1.0e-3`): YAML 1.1 reads `1e-3` as a string, which the schema rejects.
- **Infeasible points.** When the Planner starts, a Planner grid point that fails `PlannerConfig` validation or does not fit the deployment, such as a `decode_scale_up_kv_rate` not above the `decode_scale_down_kv_rate` it is combined with, or a throughput-scaling policy the configuration cannot run, is dropped, and one warning reports how many points were dropped. Startup fails only when some value of a searched Planner knob other than a scaling-policy field fits in no grid point, or when a load-predictor candidate is invalid. A decision that would apply Planner fields that no longer validate or fit, for example after a runtime threshold change, is `failed`.
- **Omitted knobs.** A knob that has an AISimulate default domain searches it when omitted, as in `aisimulate recommend`. The retune-only knobs in the tables below and the `scaling_policy` group keep their current value unless written. Knobs fixed at startup always keep their running value.
- **User constraints.** Worker minimums and GPU budgets (`min_workers`, `prefill_min_workers`, `decode_min_workers`, `max_num_gpus`, `min_num_gpus`, and their live names) are never searched: they bound what the Planner may provision, and every candidate replays within them. Change them through the Planner config or the [runtime configuration API](#system-port-reconfiguration-api).
- **Names.** Write the public names below. A live name, such as `router_temperature`, is rejected with the public name to use. Decisions and `report.planner.retune_events` record the live names: the PATCH `/router_policy` parameter names and the `PlannerConfig` field names.

Router knobs:

| Knob | Live name | Omitted | Written |
|---|---|---|---|
| `policy` | `router_mode` (startup) | `kv_router` | Must be `kv_router` |
| `prefill_load_model.type` | `router_prefill_load_model` (startup) | Startup value | Must equal the startup value (`none` or `ais`) |
| `overlap_score_credit` | `overlap_score_credit` | `{0, 0.5, 1}`; `{0}` when the startup credit is 0 | Domain; a positive value is rejected when the startup credit is 0 |
| `prefill_load_scale` | `prefill_load_scale` | `{0, 0.25, 0.5, 1, 2, 4, 8, 16, 32}` | Domain |
| `temperature` | `router_temperature` | `{0, 0.2, 0.5, 1}` | Domain |
| `overlap_score_credit_decay`, `decode_active_request_weight` (retune only) | Same | Startup value | Domain, non-negative |

`router: default` is 3 × 9 × 4 = 108 points.

The other router policy parameters are not retunable and are rejected:

- `host_cache_hit_weight` and `disk_cache_hit_weight`: the startup router configuration also uses them to count a request's cached tokens, which a runtime update does not change. A candidate replay would start its router with the candidate's weights and score a router that no applied update can produce.
- `shared_cache_multiplier`: a router started with it at 0 builds no KV fetch inputs, and a [runtime update](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#runtime-policy-updates) cannot add inputs, so a candidate that raises it could not be applied. Retune keeps its startup value.

Planner knobs:

| Knob | Live name | Omitted | Written |
|---|---|---|---|
| `scaling_policy` group | `enable_throughput_scaling`, `enable_load_scaling`, `throughput_adjustment_interval_seconds`, `load_adjustment_interval_seconds` | Running value | `{preset: [...]}` with preset names or complete mappings, `{preset: default}` for the six presets that scale, or `{preset: false}` with the four knobs as domains. See [Scaling policy](#scaling-policy) |
| `load_sensitivity` group | `load_scaling_down_sensitivity` | With load scaling in some point: `{70, 80, 90}`, from the `aggressive`, `default`, and `conservative` presets | `{preset: [...]}` with preset names or mappings, or `{preset: false}` with `load_scaling_down_sensitivity` as a domain |
| `load_predictor` group | Predictor fields | With `optimization_target: sla` and throughput scaling in some point: the 11 simulation predictor presets | `{preset: [...]}` with preset names or complete mappings, or `{preset: false}` with `type` and the predictor knobs as domains |
| `max_throughput_scaling_replicas` | Same | Current value | Domain; requires throughput scaling in some point |
| `prefill_scale_up_queue_tokens`, `prefill_scale_down_queue_tokens` (retune only) | Same | Current value | Domain; requires `optimization_target: load` and `mode: disagg` |
| `decode_scale_up_kv_rate`, `decode_scale_down_kv_rate` (retune only) | Same | Current value | Domain; requires `optimization_target: load` |
| `min_workers`, `prefill_min_workers`, `decode_min_workers`, `max_num_gpus`, `min_num_gpus` | — | Running value | Rejected: user constraints, changed through the Planner config or the runtime configuration API |
| `policy`, `fpm_sampling` and its knobs, `load_min_observations` | — | Running value | Rejected: fixed when the Planner starts |
| `ttft_ms`, `itl_ms` | — | Fixed | Rejected: set `sla_ttft_ms` and `sla_itl_ms` to change the scoring SLA |

The group rules are those of `aisimulate recommend`: to write a knob of a group, set the group to `{preset: false}`; a group that is omitted or `{preset: default}` cannot be combined with its knobs. Within these groups:

- <a id="scaling-policy"></a>**Scaling policy.** Each policy is one correlated choice of its four fields, so the Planner grid is a list of points rather than a full product. Retune turns a mode on or off and moves its interval at runtime ([runtime configuration](#system-port-reconfiguration-api)), with these rules:
  - Retune never turns scaling off: a point with both modes off is dropped, and a written `disabled` preset is rejected. A retune-only Planner (both flags `false`) rejects `retune.planner` altogether.
  - With both modes on, the load interval must be shorter than the throughput interval, and both intervals must be multiples of `scheduling.scale_interval_seconds`, which is fixed at startup. A written preset entry that breaks either rule is rejected; a point of `{preset: default}` or `{preset: false}` that breaks one is dropped. A null interval in a preset is the running value, except for an enabled mode.
  - Under any `optimization_target` other than `sla`, the Planner always scales on load only: `{preset: default}` keeps the two `load_*` presets, and a written entry or knob that enables throughput scaling is rejected.
  - With `throughput_mode: feedforward`, which is fixed at startup, both modes must stay on: a written entry that turns one off is rejected, and such a point of `{preset: default}` or `{preset: false}` is dropped.
  - Fields that a point's own modes make inactive take the running value, so equivalent points are replayed once: `load_scaling_down_sensitivity` without load scaling, and the throughput interval, `max_throughput_scaling_replicas` and the predictor without throughput scaling. The load interval stays active either way: it is also the cadence at which live FPM samples refit the performance model.
  - The predictor pre-sweep runs per throughput interval, and a point carries the winner of its own interval, or the running predictor where the pre-sweep picks none. `history_seconds` must cover the largest throughput interval of any point.
  - Applying a point that changes the throughput interval or turns throughput scaling on swaps in a new predictor, warmed on the sweep's history bucketed at the new interval. Other scaling-policy changes keep the running predictor.
- **Load sensitivity.** Retune searches only `load_scaling_down_sensitivity`; `load_min_observations` keeps its running value. A preset name contributes its sensitivity alone, so with a running `load_min_observations` other than 5 the `default` preset is applied only in part. A preset mapping must set `load_min_observations` to the running value.
- **Load predictor.** The predictor is never a grid dimension: a [pre-sweep](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#load-predictor-pre-sweep) picks one candidate per sweep. Candidates that give the same predictor are evaluated once (`{preset: false}` with the default knob domains is 256 combinations and 40 predictors). Records label a candidate with its preset name, or `custom_<i>` for the `i`-th entry. The number of candidates must not exceed `max_candidates`.
- **Planner defaults.** `planner: default` searches `load_scaling_down_sensitivity` ∈ `{70, 80, 90}` with load scaling and the 11 predictor presets with `optimization_target: sla` and throughput scaling. It never searches the scaling policy. Without scaling it expands to nothing.

An explicit domain for a disaggregated SLA Planner with load and throughput scaling. The router grid is 3 × 1 × 3 × 2 = 18 points and the Planner grid 2 scaling policies × 3 sensitivities = 6 points, so the sweep replays 108 grid points, after a pre-sweep over three predictors at each of the two throughput intervals:

```yaml
retune:
  interval_seconds: 21600
  router:
    overlap_score_credit: {choices: [0.5, 1.0, 2.0]}
    prefill_load_scale: 1.0                               # pinned
    temperature: {range: {min: 0.0, max: 0.2, step: 0.1}} # 0, 0.1, 0.2
    decode_active_request_weight: {choices: [0.5, 1.0]}   # retune-only knob
  planner:
    scaling_policy: {preset: [hybrid_180_5, hybrid_600_5]}
    load_sensitivity: {preset: false}
    load_scaling_down_sensitivity: {choices: [70, 80, 90]}
    load_predictor: {preset: [arima_log1p, kalman_default_raw, kalman_reactive_log1p]}
```

## Additional types

Nested object types referenced above, broken out to keep the field lists shallow.

### PickedParallelConfig

A parallelism pick emitted by AIConfigurator. Referenced by `AICInterpolationSpec`.

<ParamField path="tp" type="integer" default="1">
  Tensor-parallel size.
</ParamField>
<ParamField path="pp" type="integer" default="1">
  Pipeline-parallel size.
</ParamField>
<ParamField path="dp" type="integer" default="1">
  Data-parallel (attention-DP) size.
</ParamField>
<ParamField path="moe_tp" type="integer" default="1">
  Mixture-of-Experts tensor-parallel size.
</ParamField>
<ParamField path="moe_ep" type="integer" default="1">
  Mixture-of-Experts expert-parallel size.
</ParamField>

### AICInterpolationSpec

Everything the Planner needs to reproduce a rapid-mode AIC sweep. Written by the profiler onto the Planner ConfigMap; not normally hand-authored.

<ParamField path="hf_id" type="string" required={true}>
  HuggingFace model id.
</ParamField>
<ParamField path="system" type="string" required={true}>
  AIC system identifier.
</ParamField>
<ParamField path="backend" type="string" required={true}>
  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>trtllm</Badge> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>sglang</Badge></span>
</ParamField>
<ParamField path="isl" type="integer" required={true}>
  Input sequence length for the sweep. Must be greater than 0.
</ParamField>
<ParamField path="osl" type="integer" required={true}>
  Output sequence length for the sweep. Must be greater than 0.
</ParamField>
<ParamField path="sweep_max_context_length" type="integer" required={true}>
  Maximum context length swept. Must be greater than 0.
</ParamField>
<ParamField path="prefill_interpolation_granularity" type="integer" required={true}>
  Number of prefill interpolation points. Must be greater than 0.
</ParamField>
<ParamField path="decode_interpolation_granularity" type="integer" required={true}>
  Number of decode interpolation points. Must be greater than 0.
</ParamField>
<ParamField path="prefill_pick" type="PickedParallelConfig" required={true}>
  Prefill parallelism pick. See [PickedParallelConfig](#pickedparallelconfig).
</ParamField>
<ParamField path="decode_pick" type="PickedParallelConfig" required={true}>
  Decode parallelism pick. See [PickedParallelConfig](#pickedparallelconfig).
</ParamField>

### ExternalPluginEntry

One static external-plugin registration under `scheduling.external_plugins`. Rejects unknown fields.

<ParamField path="plugin_id" type="string" required={true}>
  Unique identifier. Must not collide with a builtin plugin id.
</ParamField>
<ParamField path="plugin_type" type="string" required={true}>
  Pipeline stage the plugin participates in.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>predict</Badge> <Badge intent="note" minimal>propose</Badge> <Badge intent="note" minimal>reconcile</Badge> <Badge intent="note" minimal>constrain</Badge></span>
</ParamField>
<ParamField path="priority" type="integer" required={true}>
  Stage priority. Smaller number is more authoritative.
</ParamField>
<ParamField path="endpoint" type="string" required={true}>
  Wire endpoint. Must start with `grpc://host:port`; `inproc://` is rejected here.
</ParamField>
<ParamField path="auth_token" type="string" default="">
  Bearer token validated by the registry. Populate from a mounted Secret.
</ParamField>
<ParamField path="protocol_version" type="string" default="1.0">
  Plugin protocol version. Must fall within the registry's supported range.
</ParamField>
<ParamField path="version" type="string" default="v1">
  Plugin's own version string, surfaced in ListPlugins.
</ParamField>
<ParamField path="execution_interval_seconds" type="number" default="0.0">
  `0.0` runs every tick; a positive value throttles to every N seconds. Must be 0 or greater.
</ParamField>
<ParamField path="hold_policy" type="string" default="HOLD_LAST">
  Behavior when throttled. `HOLD_LAST` reuses the cached result; `ACCEPT_WHEN_IDLE` treats the plugin as no-opinion when not due. Accepts the name (case-insensitive) or its integer value.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>HOLD_LAST</Badge> <Badge intent="note" minimal>ACCEPT_WHEN_IDLE</Badge></span>
</ParamField>
<ParamField path="needs" type="[]string" default="[]">
  Capability list consumed by the type-aware merge.
</ParamField>
<ParamField path="requires_produced_fields" type="[]string" default="[]">
  Dot-paths into the pipeline context (for example `predictions`, `observations.traffic`) that must be set for the plugin to fire on a tick. Empty means no gating.
</ParamField>
<ParamField path="observation_window_seconds" type="number" default="0.0">
  Aggregation window for windowed observation types in `needs`. `0.0` uses `scale_interval` freshness; a positive value aggregates over the last N seconds and must be an integer multiple of `scale_interval_seconds`.
</ParamField>

### InProcessPluginSpec

One in-process plugin under `plugin_registration.in_process_plugins`. Rejects unknown fields.

<ParamField path="module" type="string" required={true}>
  Python module path containing the plugin class.
</ParamField>
<ParamField path="class" type="string" required={true}>
  Plugin class name within `module`.
</ParamField>
<ParamField path="plugin_id" type="string" required={true}>
  Unique plugin identifier.
</ParamField>
<ParamField path="plugin_type" type="string" required={true}>
  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>predict</Badge> <Badge intent="note" minimal>propose</Badge> <Badge intent="note" minimal>reconcile</Badge> <Badge intent="note" minimal>constrain</Badge></span>
</ParamField>
<ParamField path="priority" type="integer" required={true}>
  Stage priority. Smaller number is more authoritative.
</ParamField>
<ParamField path="execution_interval_seconds" type="number" default="0.0">
  `0.0` runs every tick; a positive value throttles to every N seconds.
</ParamField>
<ParamField path="hold_policy" type="string" default="ACCEPT_WHEN_IDLE">
  Behavior when throttled.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>ACCEPT_WHEN_IDLE</Badge> <Badge intent="note" minimal>HOLD_LAST</Badge></span>
</ParamField>
<ParamField path="needs" type="[]string" default="[]">
  Capability list consumed by the type-aware merge.
</ParamField>
<ParamField path="requires_produced_fields" type="[]string" default="[]">
  Dot-paths into the pipeline context that must be set for the plugin to fire on a tick.
</ParamField>
<ParamField path="observation_window_seconds" type="number" default="0.0">
  Aggregation window for windowed observation types in `needs`. Must be `0.0` or a positive integer multiple of `scale_interval_seconds`.
</ParamField>
<ParamField path="kwargs" type="object" default="{}">
  Keyword arguments passed to the plugin class constructor.
</ParamField>

## Environment variables

The Planner reads these environment variables. The Prometheus and namespace variables set the defaults for the config fields noted above; the rest control runtime behavior for specific environments.

| Variable | Effect | Default |
|---|---|---|
| `DYN_NAMESPACE` | Default for `namespace`. Operator injects `{k8s_namespace}-{dgd_name}`. | `dynamo` |
| `PROMETHEUS_ENDPOINT` | Default for `metric_pulling_prometheus_endpoint`. | in-cluster URL |
| `PROMETHEUS_TOKEN` | Default for `metric_pulling_prometheus_token`. | unset |
| `PROMETHEUS_TOKEN_FILE` | Default for `metric_pulling_prometheus_token_file`. | unset |
| `PROMETHEUS_SSL_VERIFY` | Default for `metric_pulling_prometheus_ssl_verify` (`1`/`true`/`yes`). | `false` |
| `PROMETHEUS_EXTRA_QUERY_PARAMS` | Default for `metric_pulling_prometheus_extra_query_params` (URL query string). | unset |
| `PROMETHEUS_CA_BUNDLE` | Default for `metric_pulling_prometheus_ca_bundle`. | unset |
| `DYN_PLANNER_PROMETHEUS_REQUEST_TIMEOUT_SECONDS` | Default for `metric_pulling_prometheus_request_timeout_seconds`. | `10.0` |
| `PLANNER_PROMETHEUS_PORT` | Default for `metric_reporting_prometheus_port`. | `0` |
| `DYN_PARENT_DGD_K8S_NAME` | Parent DGD name for the GlobalPlanner connector (`environment: global-planner`). | required |
| `POD_NAMESPACE` | Kubernetes namespace for the GlobalPlanner connector. | required |
| `SCALING_CHECK_INTERVAL` | Poll interval (seconds) for the virtual environment connector (`environment: virtual`). | `10` |
| `SCALING_MAX_WAIT_TIME` | Maximum wait (seconds) for a scaling action in the virtual environment. | `1800` |
| `DYNAMO_PLANNER_TEST` | Test-only. Must be `1` to allow the virtual clock. Not for production. | unset |

## Validation rules

The Planner enforces these cross-field rules at startup and rejects a config that violates any of them:

- `ttft_ms` must be greater than 0.
- `report_interval_hours` must be a positive finite number or `null`.
- `fpm_sample_bucket_size` must be a perfect square.
- `global_planner_namespace` is required when `environment` is `global-planner`.
- Under `optimization_target: load`, prefill modes require `prefill_scale_up_queue_tokens` > `prefill_scale_down_queue_tokens`, and decode modes require `decode_scale_up_kv_rate` > `decode_scale_down_kv_rate`.
- At least one scaling mode must be enabled. Under any `optimization_target` other than `sla`, the Planner forces load scaling on and throughput scaling off and ignores `ttft_ms` / `itl_ms`. The only exception is retune-only mode: `retune` set with both `enable_load_scaling` and `enable_throughput_scaling` explicitly `false` (see [Retune](#retune-experimental)).
- When `ais_perf_model` is set, it must have an entry for every worker type of the mode: `prefill` and `decode` for `disagg`, the matching worker type for `prefill`/`decode`, or `aggregated` for `agg`. One config without `worker_type` covers every worker type. The retired `aic_perf_model` input is rejected. Unknown keys written in the config are rejected when the config is loaded. For a config without `from` that the mode uses, wrong values and a missing `systems_paths` directory or state snapshot are rejected then too, as for the deprecated `roles` form. For a config with `from`, the file it names is read, and its values and keys are checked, when the Planner first uses the config.
- `scheduling.scale_interval_seconds` must evenly divide `load_adjustment_interval_seconds` and, when throughput scaling is enabled, `throughput_adjustment_interval_seconds`.
- When both scaling modes are enabled, `load_adjustment_interval_seconds` must be shorter than `throughput_adjustment_interval_seconds`.
- `load_scale_cooldown_seconds` and `load_scale_down_spacing_request_factor` must be finite and `0` or greater. `load_scale_down_hold_share_ticks` must be `0` or greater and at most `100`. `load_scale_down_min_completion_ratio` must be greater than `0` and at most `1`. `throughput_target_utilization` must be greater than `0` and at most `2`. None of these fields accepts `inf` or `nan`.
- The four load-scaling gates (`load_scale_cooldown_seconds`, `load_scale_down_min_completion_ratio`, `load_scale_down_spacing_request_factor`, `load_scale_down_hold_share_ticks`) have no enabling switch: each one is accepted on its own. A gate acts only while load-based scaling runs. `load_scale_cooldown_seconds` and `load_scale_down_hold_share_ticks` need nothing else. `load_scale_down_min_completion_ratio` and `load_scale_down_spacing_request_factor` also need the request flow, which a live Planner receives only with `enable_throughput_scaling: true`.
- `throughput_mode: feedforward` requires `optimization_target: sla`, `enable_throughput_scaling` and `enable_load_scaling` both `true`, and `mode` `disagg` or `agg`.
- The four load-scaling gates, `load_agg_itl_estimate`, `throughput_target_utilization`, `throughput_require_eligible_capacity`, and `throughput_mode` are fixed at startup: the [system-port reconfiguration API](#system-port-reconfiguration-api) rejects them, and retune does not search them. A retune sweep scores its candidates on a planner that runs with the configured values of these fields. A live retune sweep sends a field to its Runs only when the field is set to a non-default value, and a Run whose Planner image does not know the field rejects that sweep.
- `burst_scaling` is fixed at startup, as the fields above are. An enabled option requires `optimization_target: sla` and `throughput_metrics_source: frontend`, and is rejected together with `retune`. With `throughput.sla_feedback`, `sla_feedback_min_utilization` must not be above `throughput_target_utilization` unless `sla_feedback_max_utilization` is set. Each window of an enabled option must be a whole multiple of `burst_scaling.signals.scrape_interval_seconds`: at least two scrapes for a request-rate window, at least three for a latency or length window. See [Burst scaling](#burst-scaling-experimental).
- `retune` has its own cross-field rules, listed with its fields in [Retune](#retune-experimental). A live Planner rejects a `retune` with executor `local`; executor `dgdr` adds the [configuration rules](../../kubernetes/auto-deployment/planner-live-retune.md#deployment-rules) of live retune.

## Related pages

<CardGroup cols={2}>
  <Card title="Configure Planner" icon="book" href="../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md">
    Scaling settings, performance models, and periodic retune.
  </Card>
  <Card title="Planner Overview" icon="circle-info" href="../../developer-guide/knowledge-base/modular-components/planner/overview.md">
    What Planner changes, its capabilities, and current limitations.
  </Card>
  <Card title="Simulate Planner Decisions with AISimulate" icon="flask" href="../../developer-guide/knowledge-base/modular-components/planner/aisimulate-planner-replay.mdx">
    Replay a trace through the Planner offline, including retune.
  </Card>
  <Card title="DGDR Reference" icon="diagram-project" href="../kubernetes-api/dynamo-graph-deployment-request.mdx">
    The custom resource whose `spec.features.planner` carries this config.
  </Card>
  <Card title="Environment Variables" icon="terminal" href="../observability/environment-variables.mdx">
    Observability environment variables shared across Dynamo processes.
  </Card>
</CardGroup>
