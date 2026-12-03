---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner 指南
---

Dynamo Planner 是一个自动扩缩容控制器，会在运行时调整 prefill 和 decode 引擎的副本数，以满足延迟 SLA。它读取流量信号（Prometheus 指标或负载预测器输出）和引擎性能模型，用于决定何时扩容或缩容。

如需快速概览，请参阅 [Planner overview](../../../../../../../pages/developer-guide/knowledge-base/modular-components/planner/overview.md)。如需了解架构内部机制，请参阅 [Planner 设计](planner-design.md)。

## 扩缩容模式

planner 支持四个优化目标，这些目标决定扩缩容决策的方式：

- **`throughput`**（默认）：基于队列深度和 KV cache 利用率使用静态阈值。不需要 SLA 目标或 profiling。开箱即用。
- **`latency`**：与 `throughput` 采用相同方法，但使用更激进的阈值，即更早扩容并容忍更少排队。适合对延迟敏感的工作负载。
- **`load`**：使用用户定义的 prefill 队列 token 阈值和 decode KV 利用率阈值，进行反应式的基于负载扩缩容。
- **`sla`**：通过 `aisim_core.sdk.RustForwardPassPerfModel.best_available(config)` 获取前向计算估算；同时支持在线 FPM 调优和 FPM 回归回退。支持基于吞吐量（预测式）和基于负载（反应式）的扩缩容模式。适合需要精确 SLA 控制的高级用户。

**何时使用哪种模式：**

- 从 **`throughput`**（默认）开始，它无需配置即可立即工作。
- 如果工作负载有严格的延迟要求，并且你更倾向于过度预配置而不是排队，请切换到 **`latency`**。
- 当你希望通过 prefill 队列和 decode KV 利用率阈值直接控制扩缩容时，请使用 **`load`**。
- 当你希望使用原生 AISimulate 估算、可选的部署前 profiling 数据或在线 FPM warmup，以特定 TTFT/ITL 值为目标时，请使用 **`sla`**。

## PlannerConfig 参考

planner 通过 `PlannerConfig` JSON/YAML 对象进行配置。使用 profiler 时，该对象位于 DGDR 规范的 `spec.features.planner` 部分下：

```yaml
spec:
  features:
    planner:
      mode: disagg
      backend: vllm
      # optimization_target defaults to "throughput" — works out of the box
```

对于基于 SLA 的扩缩容：

```yaml
spec:
  features:
    planner:
      optimization_target: sla
      enable_throughput_scaling: true
      enable_load_scaling: false
      pre_deployment_sweeping_mode: rapid
      mode: disagg
      backend: vllm
```

若要在不改变副本数的情况下评估 Planner 行为，请启用 advisory 模式：

```yaml
spec:
  features:
    planner:
      advisory: true
```

advisory 模式仅提供建议。Planner 会计算建议副本数、记录日志、将其导出为诊断信息，并显示在 HTML 报告中。这些建议不会作为扩缩容决策应用：Planner 不会执行扩缩容操作，也不会更改部署。planner-in-the-loop replay 也遵循此设置：模拟部署保持不变，只报告建议，retune 决策（`executor: local` 的 retune 仅在离线仿真中运行；线上部署使用 `executor: dgdr`，目前为实验功能）也只记录、不应用。

### 优化目标

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `optimization_target` | string | `throughput` | `throughput`：基于队列/利用率阈值扩缩容。`latency`：激进的低延迟阈值。`load`：用户定义的 prefill 队列和 decode KV 利用率阈值。`sla`：通过 AISimulate `best_available(config)` 性能模型，以 ttft_ms/itl_ms 为目标扩缩容。 |

当 `optimization_target` 为 `throughput`、`latency` 或 `load` 时，会自动启用基于负载的扩缩容，并禁用基于吞吐量的扩缩容。`ttft_ms`/`itl_ms` 字段会被忽略。

### 扩缩容模式字段（SLA 模式）

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `enable_throughput_scaling` | bool | `true` | 启用基于吞吐量的扩缩容。仅在 `optimization_target: sla` 时使用。 |
| `enable_load_scaling` | bool | `false` | 启用基于负载的扩缩容。仅在 `optimization_target: sla` 时使用。 |

使用 `optimization_target: sla` 时，必须至少启用一种扩缩容模式。

### 部署前扫描

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `pre_deployment_sweeping_mode` | string | `rapid` | 如何生成可选的性能模型启动数据：`rapid`（AIC 仿真，约 30 秒）、`thorough`（真实 GPU，2-4 小时）或 `none`（跳过）。 |

SLA 模式通过唯一构造接口 `aisim_core.sdk.RustForwardPassPerfModel.best_available(config)` 为每个 worker 角色创建模型。在 `ais_perf_model` 中为每种已部署的 worker 类型写一份配置：分离式部署写一个包含 `prefill` 和 `decode` 配置的列表，聚合式部署写一份 `aggregated` 配置。列表中的每份配置都要写明 `worker_type`。一份不带 `worker_type` 的配置适用于所有 worker 类型。配置的各个键见 AISimulate 文档中的 [Unified perf-model input](https://github.com/ai-dynamo/aisimulate/blob/main/docs/perf-model/configuration.md#unified-perf-model-input)。

新配置默认使用 `estimation_mode: auto` 和 `fallback_policy: deny`。Auto 依次查找 `op_level`、`fpm_interpolation`、`fpm_regression`；`deny` 只禁止显式指定模式后的回退。没有配置 `ais_perf_model` 时，Planner 创建未训练的 `fpm_regression` 模型，并用自基准测试或在线 FPM 训练。该模型的身份记录 worker 上报的信息：模型、后端、KV block 大小和 MTP 深度，以及作为 `deployment_limits` 记录的每个 worker 的 GPU 数、调度上限、KV 容量和上下文长度。Planner 无法观测的信息记为 `"unknown"`：硬件、后端版本、量化、attention backend，以及多 GPU worker 的并行拆分方式。由此保存的 state snapshot 可以为 AISimulate 推荐中的一个角色计时；已知信息被固定，其余取自推荐配置中的 engine。

每份配置可传入完整上游配置，包括有序 `systems_paths`、`database_mode`、`transfer_policy`、量化和推测解码参数，以及嵌套 `estimator_config`。显式 estimator 设置覆盖 Planner 的采样默认值；`fpm_sample_bucket_size: 16` 对应 `[4, 4]`，regression 和 correction 可以分别配置网格。未知字段会报错，同一 worker 类型出现两次也会报错。

通过 `ais_perf_model` 配置模型身份和 estimator 参数。旧 `aic_perf_model` 字段及 `hf_id` / parallel-pick 格式不再支持，使用时会报错。

> [!WARNING]
> **已弃用。** 请改用配置列表。将在 v1.9 中移除。`ais_perf_model` 的 `roles` 和 `dataset_profiles` 键仍然可用，并会打印一条警告。`dynamo.replay.run_trace_replay` 和 `run_synthetic_trace_replay` 在 `planner_config` 使用这种写法时也会打印这条警告。`roles` 和 `dataset_profiles` 可以同时使用，只要各自对应不同的 worker 类型；二者之一与 `ais_perf_model` 的任何其他键同时出现会报错。

启动时，planner 总会先尝试从 `get_perf_metrics` Dynamo 端点获取自基准测试结果。如果不可用，则在配置存在时回退到 rapid 模式 AIC interpolation 数据或 `profile_results_dir` 中 profiler 生成的数据（npz 或 JSON）。这些数据都会转换为 ForwardPassMetrics，并用于调优或启动性能模型。当 `pre_deployment_sweeping_mode: none` 时，planner 仍然可以启动；吞吐量决策会在原生 AISimulate 可用或在线 FPM 足够之前报告 `model_not_ready`。

在 DynamoGraphDeploymentRequest 中配置各角色模型：

```yaml
spec:
  features:
    planner:
      optimization_target: sla
      mode: disagg
      ais_perf_model:
        - worker_type: prefill
          model: Qwen/Qwen3-32B
          system: h200_sxm
          backend: vllm
          estimation_mode: auto
          fallback_policy: deny
          tp: 1
        - worker_type: decode
          model: Qwen/Qwen3-32B
          system: h200_sxm
          backend: vllm
          estimation_mode: auto
          fallback_policy: deny
          tp: 1
          estimator_config:
            fpm_regression:
              sampling:
                bins_per_axis: [4, 4]
                max_observations: 64
              min_observations: 5
```

> [!NOTE]
> 当 `optimization_target: sla` 时，profiler 会把每份配置的 `model`、`system`、`backend`、`tp` 以及其他并行度相关的键与它选定的部署进行比较。没有写出的键按默认值参与比较，因此不写 `tp` 等同于 `tp: 1`。只要有差异，请求就会失败，例如 `ais_perf_model entry for prefill: tp=1 conflicts with selected deployment tp=2`。不设置 `ais_perf_model` 时，由 profiler 写入该字段。完整规则见 [DynamoGraphDeploymentRequest 参考中的 ais_perf_model 字段](../../../../../../../pages/reference/kubernetes-api/dynamo-graph-deployment-request.mdx#performance-model-and-pre-deployment-sweeping)。

### 基于吞吐量的扩缩容设置

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `throughput_adjustment_interval_seconds` | int | `180` | 基于吞吐量的扩缩容决策之间的秒数。 |
| `max_throughput_scaling_replicas` | int | `8` | 单次吞吐量观测对每个组件产生的最大副本数变化。限幅后的目标会保留到下一次吞吐量观测。GPU 和 power budget 可以进一步缩小变化；端点下限和超出 budget band 后的恢复优先于该限制。 |
| `throughput_metrics_source` | string | `frontend` | 用于吞吐量扩缩容的 Prometheus 流量来源：`frontend` 从公共 Frontend 读取 `dynamo_frontend_*` 指标；`router` 从 LocalRouter 读取 `dynamo_component_router_*` 指标。在 GlobalPlanner 部署中，为池本地 Planner 使用 `router`。 |
| `throughput_target_utilization` | float | `1.0` | 吞吐量扩缩容计划使用的单副本建模容量比例：副本数 = `ceil(demand / (utilization × capacity))`。`1.0` 按该容量计算；更小的值会留出余量。取值范围 `(0, 2]`。 |
| `throughput_require_eligible_capacity` | bool | `false` | 容量估算达不到 SLA 时不用它计算该池的副本数，decision reason 为 `capacity_misses_sla`。在估算达不到 SLA 期间，该池没有 throughput lower bound，disaggregated 部署的另一个池照常计算。 |
| `throughput_mode` | string | `floor` | `floor`：计算出的副本数是基于负载的扩缩容的 lower bound。`feedforward`：副本水平由基于负载的扩缩容维持，计算出的副本数只在以下情况生效：基于负载的扩缩容正在扩容、需求上升了至少一个副本的份额，或所有 engine 都空闲时作为缩容目标。`feedforward` 要求 `optimization_target: sla`、同时启用两种扩缩容模式，且 `mode` 为 `disagg` 或 `agg`。见 [Feedforward Mode](planner-design.md#feedforward-mode)。 |
| `min_endpoint` | int | `1` | `agg` 模式的最小端点数；在 `disagg` 模式中，将同一最小值同时应用于 prefill 和 decode；在 `prefill` 或 `decode` 单组件模式中，当对应角色专用字段为 `null` 时应用于当前角色。为兼容 scale-to-zero，可设置为 `0`。 |
| `prefill_min_endpoint` | int 或 `null` | `null` | `disagg` 和 `prefill` 模式的最小 prefill 端点数。设置后会替换 `min_endpoint` 提供的 prefill 值。必须至少为 `1`。 |
| `decode_min_endpoint` | int 或 `null` | `null` | `disagg` 和 `decode` 模式的最小 decode 端点数。设置后会替换 `min_endpoint` 提供的 decode 值。必须至少为 `1`。 |
| `max_gpu_budget` | int | `8` | planner 可以分配的 GPU 总数上限。 |
| `ttft_ms` | float | `500.0` | 用于扩缩容决策的 TTFT SLA 目标（毫秒）。 |
| `itl_ms` | float | `50.0` | 用于扩缩容决策的 ITL SLA 目标（毫秒）。 |

### 基于负载的扩缩容设置

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `load_adjustment_interval_seconds` | int | `5` | FPM 调优更新和基于负载的扩缩容决策之间的秒数。即使只启用了吞吐量扩缩容，实时 FPM 观测也会按此间隔输入到性能模型中。必须短于 `throughput_adjustment_interval_seconds`。 |
| `max_num_fpm_samples` | int | `64` | 为在线调优或回归保留的 FPM 观测最大数量。 |
| `fpm_sample_bucket_size` | int | `16` | 用于观测淘汰的 bucket 数量（必须是完全平方数）。 |
| `load_scaling_down_sensitivity` | int | `80` | SLA 模式下的缩容敏感度 0-100（100=激进）。0 会阻止基于性能模型的缩容，但完全空闲的池仍会每次减少一个副本，直到端点下限（至少 1）。仅在 `optimization_target` 为 `sla` 时生效。 |
| `load_min_observations` | int | `5` | 做出扩缩容决策前所需的最少观测数。 |
| `load_scale_down_min_completion_ratio` | float 或 `null` | `null` | In-flight veto：在 request-flow 窗口内，如果完成的请求数低于到达请求数的这一比例（到达数至少为 20），则不做基于负载的缩容。需要 request flow，线上 Planner 只在 throughput tick 上收到它。取值范围 `(0, 1]`；`null` 表示关闭。 |
| `load_scale_down_spacing_request_factor` | float | `0.0` | 同一个池两次基于负载的缩容之间的最小间隔，以平均请求时长的倍数表示（最多 600 秒）。需要 request flow 及其平均请求时长。`0` 表示关闭。 |
| `load_scale_down_hold_share_ticks` | float | `0.0` | 一个池的缩容需要连续 `floor(value × G / g)` 个 load tick 都提出缩容，其中 `G` 是就绪 fleet 的 GPU 数，`g` 是该池一个副本的 GPU 数。取值范围 `[0, 100]`；`0` 表示关闭。 |
| `load_scale_cooldown_seconds` | float | `0.0` | 一个池发生一次基于负载的扩缩容变更之后，在这么多秒内不再对该池做基于负载的变更（包括扩容）。每个池有自己的 cooldown。`0` 表示关闭。 |
| `load_agg_itl_estimate` | string | `worst_case` | SLA 模式下 aggregated 的 ITL 估算：`worst_case`（带有典型 prefill 工作量的 forward pass）或 `expected`（对含 prefill 与不含 prefill 的 decode pass 平均值的估算）。仅在 `mode` 为 `agg` 时生效。 |

其中八个字段默认关闭，不设置它们时，扩缩容行为与没有这些字段的 Planner 完全相同：从 `throughput_target_utilization` 到 `throughput_mode` 的三行，以及从 `load_scale_down_min_completion_ratio` 到 `load_agg_itl_estimate` 的五行。Planner 在启动时读取它们；runtime configuration API 会拒绝这些字段，retune 也不搜索它们。每个字段针对的现象和起始值见 [When to tune the scaling knobs](../../../../../../../pages/kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs)。具体规则见 [Scale-Down Gates and Cooldown](planner-design.md#scale-down-gates-and-cooldown) 和 [Feedforward Mode](planner-design.md#feedforward-mode)。

### 通用设置

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `mode` | string | `disagg` | Planner 模式：`disagg`、`prefill`、`decode` 或 `agg`。 |
| `backend` | string | `vllm` | Backend：`vllm`、`sglang`、`trtllm` 或 `mocker`。 |
| `environment` | string | `kubernetes` | 运行时环境：`kubernetes`、`virtual` 或 `global-planner`。 |
| `namespace` | string | env `DYN_NAMESPACE` | 部署使用的 Dynamo 逻辑/运行时 namespace。 |
| `advisory` | bool | `false` | 仅建议模式。计算、记录、导出并报告建议副本数，但不执行扩缩容操作，也不更改部署。planner-in-the-loop replay 同样遵循此设置，retune 决策只记录、不应用。 |

### 流量预测设置

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `load_predictor` | string | `arima` | 用于 request count、ISL 和 OSL 的预测方法：`constant`、`arima`、`kalman` 或 `prophet`。KV hit rate 和 speculative decode accept length 等运行时元数据会使用最新的有效观测值。 |
| `load_predictor_log1p` | bool | `false` | 对被预测的 request count、ISL 和 OSL 数据应用 log1p 变换。 |
| `prophet_window_size` | int | `50` | Prophet predictor 的窗口大小（秒）。 |
| `load_predictor_warmup_trace` | string | `null` | 用于引导预测的 warmup trace 文件路径。 |

KV hit rate 和 speculative decode accept length 是引擎/Router 运行时信号，不是流量形状。Planner 会保存每个信号最新的有效观测值，并在新的有效值到达前复用它。冷启动时，缺失的 KV hit rate 表示不做 prefix-cache discount，缺失的 accept length 表示 `1.0`。

### Kalman Filter 设置

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `kalman_q_level` | float | `1.0` | level 组件的 process noise。 |
| `kalman_q_trend` | float | `0.1` | trend 组件的 process noise。 |
| `kalman_r` | float | `10.0` | measurement noise。 |
| `kalman_min_points` | int | `5` | Kalman 预测激活前所需的最少数据点数。 |

### 诊断报告

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `report_interval_hours` | float or `null` | `24.0` | 每 N 小时（模拟时间）生成一份 HTML 诊断报告。设置为 `null` 可禁用周期性报告生成。 |
| `report_output_dir` | string | `./planner_reports` | HTML 诊断报告的目录。 |
| `live_dashboard_port` | int | `8080` | 实时诊断 dashboard HTTP 服务器的端口。设置为 `0` 可禁用。启用后，访问 `http://host:port/` 查看累积快照的实时 Plotly 报告。 |
| `control_api_port` | int | `9086` | 仅监听 loopback 的运行时端点和 GPU budget API 端口。设置为 `0` 可禁用。 |

### 运行时最小端点 API

Planner 监听 `127.0.0.1:<control_api_port>`，并在 `/v1/min-endpoints` 支持 `GET` 和部分 `PATCH`。该 API 不提供认证，也不会通过 Kubernetes Service 暴露。分离模式使用 `prefill_min_endpoint` 和 `decode_min_endpoint`；单组件模式只使用当前组件对应的字段；聚合模式使用 `min_endpoint`。所有模式也都接受 `min_gpu_budget` 和 `max_gpu_budget`。响应包含当前模式的端点字段和两个 GPU budget。更新仅作用于当前进程，不会写回 Planner ConfigMap，并会在下一个 planner tick 生效。

在 Kubernetes 中，先 port-forward 到 Planner pod，再修改当前模式对应的字段。以下示例更新 `disagg` 模式的 Planner：

```bash
kubectl port-forward pod/<planner-pod> 9086:9086
curl http://127.0.0.1:9086/v1/min-endpoints
curl --request PATCH http://127.0.0.1:9086/v1/min-endpoints \
  --header 'Content-Type: application/json' \
  --data '{"prefill_min_endpoint": 8, "decode_min_endpoint": 8, "min_gpu_budget": 16, "max_gpu_budget": 64}'
```

更新是原子的。将任一 GPU budget 设为 `-1` 可禁用该限制。Planner 会拒绝格式错误的值、当前模式未启用的字段、两个 budget 都启用时大于 `max_gpu_budget` 的 `min_gpu_budget`，以及超过 `max_gpu_budget` 或已配置 power budget 的最小资源组合。相同的检查也会在启动时运行，因此不可行的最小配置会在 Planner 进入 tick loop 之前失败。扩容没有组件级最大端点配置；现有的 GPU、power、Global Planner 和集群容量限制继续作为上限。

> [!WARNING]
> 如果 Planner 停止等待扩缩容提交后仍未收到确认，而该提交随后返回错误，Planner 将无法确定远端是否已执行操作。为避免重复执行远端可能已经应用的操作，Planner 会停止自动提交 effect。运行时 `GET` 和 `PATCH` 仍然可用。请先确认 deployment 的 desired 和 Ready 副本数，再重启 Planner 以恢复自动提交。

这些报告中展示的同一组诊断信号也会以 `dynamo_planner_*` 前缀导出为 Prometheus 指标，例如估算的 TTFT/ITL（`dynamo_planner_estimated_ttft_ms`、`dynamo_planner_estimated_itl_ms`）、建议副本数（`dynamo_planner_predicted_num_prefill_replicas`、`dynamo_planner_predicted_num_decode_replicas`）、每个引擎的容量和 FPM 队列深度，以及负载/吞吐量扩缩容决策枚举。

Replica Counts 图会将实际 prefill/decode 副本与 Planner 建议的 prefill/decode 副本的离散建议标记叠加显示。当 `advisory: true` 时，这些建议数量仅作为建议；Planner 会记录它本会执行的操作，但不会应用该变更。

### 调度 / plugin pipeline

Planner 默认通过内置 plugin pipeline 运行。基础 pipeline cadence 位于 `PlannerConfig` 的 `scheduling` 子树；plugin 注册、transport 和认证设置位于 `plugin_registration`。

| 字段 | 类型 | 默认值 | 说明 |
|-------|------|---------|-------------|
| `scheduling.scale_interval_seconds` | float | 已启用 builtin interval 的最大公约数 | 基础 pipeline cadence。Pipeline 每个 interval 唤醒一次；每个 plugin 的 `execution_interval_seconds` 决定该 plugin 是否在当前 tick 执行。默认值是 `load_adjustment_interval_seconds` 和启用 throughput scaling 时 `throughput_adjustment_interval_seconds` 的最大公约数，以保留现有配置的 fire time。 |
| `scheduling.tick_max_duration_seconds` | float | `30.0` | 包住完整 plugin pipeline 的外层 wall-clock deadline。超时会中止当前 tick；下一次 tick 从干净状态继续。replay 不应用此 deadline。 |
| `plugin_registration.transport.request_timeout_seconds` | float | `5.0` | 单个 plugin RPC timeout。Plugin 超时会触发 `PluginTimeoutError`；该 stage 会继续处理剩余 plugin。replay 不对 in-process plugin 应用此 timeout。 |

现有 planner 字段仍然驱动内置 plugin：

- `load_adjustment_interval_seconds` 调度 `builtin_load_propose`。它读取 FPM 和 worker count 观测，并执行当前 load-based 算法。
- `throughput_adjustment_interval_seconds` 调度 `builtin_load_predict` 和 `builtin_throughput_propose`。Throughput propose 依赖同一个 tick 里的 prediction，因此只会在 predict plugin 触发的 tick 中执行。
- 当两个 proposer 在同一个 tick 都产生目标时，load-based scaling 在 throughput-based scaling 之后运行，保留现有行为：throughput 先更新副本数下限，load-based scaling 再在该 floor 之上调整并应用全局 GPU budget clamp。
- Plugin pipeline 结束后，planner 会对 builtin 和外部 plugin 的目标统一应用最终的组件有效下限和 GPU-budget safety check，然后才执行扩缩容。

#### DGDR 示例

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: my-deployment
spec:
  model: Qwen/Qwen3-0.6B
  features:
    planner:
      optimization_target: sla
      enable_load_scaling: true
      ttft: 200.0
      itl: 10.0
      pre_deployment_sweeping_mode: rapid
      scheduling:
        tick_max_duration_seconds: 30.0
      plugin_registration:
        transport:
          request_timeout_seconds: 5.0
```

## 与 Profiler 集成

当 profiler 在启用 planner 的情况下运行时，它会：

1. 选择最佳 prefill 和 decode 引擎配置
2. 生成可选的引擎性能启动数据（prefill TTFT vs ISL、decode ITL vs KV-cache 利用率）
3. 将 `PlannerConfig` 和可选性能数据保存到独立的 Kubernetes ConfigMaps 中
4. 将 planner 服务添加到生成的 DGD，并配置为从这些 ConfigMaps 读取

planner 通过 `--config /path/to/planner_config.json` 接收其配置，该文件从 `planner-config-XXXX` ConfigMap 挂载。当生成 thorough 启动数据时，profiling 数据会从 `planner-profile-data-XXXX` ConfigMap 挂载。

请参阅 [Profiler Guide](../../../../../../../pages/developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md)，了解完整 profiling 工作流以及如何配置部署前扫描。

## 分层部署

如果你希望一个模型拥有一个公共端点，但同时有多个针对不同请求类别优化的私有 DGD，请使用分层部署：

- 一个包含 `Frontend`、`GlobalRouter` 和 `GlobalPlanner` 的 control DGD
- 一个或多个 prefill pool DGD
- 一个或多个 decode pool DGD

在当前工作流中，请为每个目标 pool 独立运行 profiling，然后手动组合最终的 control DGD 和 pool DGD。请参阅 [Global Planner Guide](../../../../../../../pages/developer-guide/knowledge-base/modular-components/planner/global-planner-guide.md)。

## 另请参阅

- [Planner overview](../../../../../../../pages/developer-guide/knowledge-base/modular-components/planner/overview.md) — 为什么 LLM 推理需要不同的 autoscaler
- [Planner 设计](planner-design.md) — 架构和算法内部机制
- [DGDR Templates](../../../../../../../pages/recipes/kubernetes-templates/dgdr.mdx) — DGDR YAML 示例、样例配置、高级模式
- [Global Planner Guide](../../../../../../../pages/developer-guide/knowledge-base/modular-components/planner/global-planner-guide.md) — 多 DGD 协调、共享 GPU 预算、单端点多 pool 部署
- [Profiler Guide](../../../../../../../pages/developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md) — profiling 数据的生成方式
