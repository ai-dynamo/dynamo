---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Planner 设计
---

> 面向贡献者和架构设计者的 **Tier 3 设计文档**。面向用户的文档请参阅 [Planner 指南](planner-guide.md)。

## 概览

Planner 是 Dynamo 的自动扩缩容控制器。它支持两种扩缩容模式：**基于吞吐量** 的模式使用 profiling 数据和流量预测，**基于负载** 的模式使用实时引擎指标和在线回归。本文介绍这两种模式的内部架构、算法和设计取舍。

## 运行时 Pipeline

运行时 planner 由 `OrchestratorEngineAdapter` 驱动。它把本地扩缩容算法包装成 builtin plugins，并运行与外部 gRPC plugins 相同的 plugin pipeline。

1. **OBSERVE**：`NativePlannerBase` 和 engine adapter 收集 worker 数量、流量指标和 forward-pass metrics。观测数据通过 `PipelineContext.observations` 暴露。
2. **PREDICT**：`builtin_load_predict` 按 throughput interval 运行。它消费流量观测，并为当前 tick 输出预测的请求数、ISL、OSL、KV hit rate 和 speculative accept length。
3. **PROPOSE**：`builtin_throughput_propose` 消费同一个 tick 的预测结果，并更新 throughput lower bound。`builtin_load_propose` 消费 FPM 和 worker 观测，并执行基于负载的 +/-1 扩缩容算法。
4. **RECONCILE / CONSTRAIN**：通用 pipeline 合并 builtin 和外部 plugins 的 proposal。CONSTRAIN 之后，engine adapter 会在返回 scaling effect 前应用本地 planner 的最终组件有效下限和 GPU budget 不变量。
5. **EXECUTE**：adapter 返回 `PlannerEffects.scale_to`；`NativePlannerBase` 通过配置的 connector 应用这些目标。

为了兼容现有配置和 DGDR 生成的 planner payload，`load_adjustment_interval_seconds` 和 `throughput_adjustment_interval_seconds` 仍然定义 builtin plugin 的 fire interval。基础 `scheduling.scale_interval_seconds` 默认是已启用 interval 的最大公约数，因此现有 load 和 throughput 的 fire time 会保持不变。

![Planner plugin pipeline showing shared builtin state and OBSERVE, PREDICT, PROPOSE, RECONCILE, CONSTRAIN, and EXEC stages](../../../../../assets/img/planner-plugin-pipeline.png)

### 为什么需要两个 Scaling Loop

两个 builtin scaling loop 对应不同的控制周期。基于吞吐量的扩缩容是较慢的预测式 capacity loop：它使用更长的流量窗口、负载预测，以及 profiling 或 perf-model 的容量估算，为持续需求提前准备容量。这样可以避免对短期指标噪声做反应，也给 scale-out 留出足够时间，让容量在预测负载到来前完成就绪。

基于负载的扩缩容是更快的反应式 SLA-correction loop。它使用当前 FPM、queue、worker count 和在线 perf-model 观测，处理短期 overload、预测或 profiling 误差、KV hit rate 或 speculative accept length 等 runtime metadata 变化，以及前一次扩缩容之后实际观察到的状态。

当两个 loop 同时启用时，基于吞吐量的扩缩容设置 replica lower bound，基于负载的扩缩容在这个 floor 之上以更高频率调整。这样既不会因为短暂 idle period 移除为近未来需求预测出的容量，也能在实时 SLA 压力出现时，比 throughput interval 更快响应。

以上是默认的 `throughput_mode: floor`。设置 `throughput_mode: feedforward` 后，副本水平由基于负载的扩缩容维持，吞吐量计算出的副本数只作用于变更，见 [Feedforward Mode](#feedforward-mode)。

### Builtin 共享状态

Pipeline context 是每个 tick 的数据平面：observations、predictions 和 proposals 都是为当前 tick 产生，并通过 public plugin API 在 stage 之间传递。Builtin local planner 还需要跨 tick 状态来保持现有 planner 行为。这些状态保存在 `PlannerScalingState` 中；它是 builtin plugins 和 engine adapter 的私有状态，不是 public gRPC plugin contract。

`PlannerScalingState` 保存：

- **Worker inventory**：当前 ready 的 prefill/decode 数量、expected 数量，以及 prefill 或 decode 扩缩容操作是否仍在进行中。
- **Perf models**：prefill、decode 或 aggregated `PlannerEnginePerfModel` 实例，包括部署前 benchmark FPM 和在线 FPM 更新。
- **Throughput lower bounds**：由基于吞吐量的扩缩容产生的当前 prefill/decode floor。基于负载的扩缩容可以扩到这个 floor 之上，但不能缩到这个 floor 之下。
- **Load gate 和 feedforward 状态**：[load gates](#scale-down-gates-and-cooldown) 的 request-flow 窗口，以及每个池的 cooldown 结束时间、hold 计数和 spacing 计时；还有 [feedforward 模式](#feedforward-mode)下每个池的缩容目标和整个部署的需求历史。
- **Runtime metadata**：最近观测到的 KV hit rate 和 speculative accept length。这些值使用 last-value 语义，并作为 capacity estimation 的输入特征。
- **每个 tick 的 diagnostics scratch**：估算的 TTFT/ITL、预测的流量形状、engine RPS、decision reasons、lower bounds，以及 metrics 和 HTML reports 使用的 execution/audit metadata。
- **Worker capabilities 和 budget 输入**：组件 GPU 数量和运行时能力，用于把最终目标 clamp 到组件有效下限和 GPU budgets。

Predictor history 不保存在 `PlannerScalingState` 中。`builtin_load_predict` 自己维护 request count、ISL 和 OSL predictor state，并通过 `PredictionData` 把同一个 tick 的输出显式传给后续 stage。这样 PREDICT -> PROPOSE 的依赖是显式的，同时 builtin proposer plugins 仍然可以共享天然跨 tick 的状态，例如 perf-model fitting 和 throughput floors。

## 基于吞吐量的扩缩容

基于吞吐量的扩缩容由两个 builtin plugins 实现：`builtin_load_predict` 和 `builtin_throughput_propose`。

### Step 1: 流量观测

在 throughput cadence 的 tick 上，engine adapter 会根据 `throughput_metrics_source` 从 frontend 或 router 查询 Prometheus 流量指标：

- request count
- average input sequence length (ISL)
- average output sequence length (OSL)
- KV hit rate
- speculative decode accept length
- 已完成的请求数：它与 request count 和平均请求时长一起构成 [load gates](#scale-down-gates-and-cooldown) 使用的 request flow

观测窗口是 `throughput_adjustment_interval_seconds`，而外层 pipeline cadence 仍然是 `scheduling.scale_interval_seconds`。

### Step 2: 负载预测

Planner 会预测下一个 interval 的三个流量形状值：

- `next_num_req`：请求数量
- `next_isl`：平均 input sequence length
- `next_osl`：平均 output sequence length

可用的 predictor 实现有四种：

| Predictor    | Algorithm                                | Best For                         |
| ------------ | ---------------------------------------- | -------------------------------- |
| **Constant** | `next = current`                         | 稳定工作负载、长 interval |
| **ARIMA**    | Auto-ARIMA with optional log1p transform | 趋势/季节性模式 |
| **Kalman**   | Local linear trend Kalman filter         | 突发流量 |
| **Prophet**  | Facebook Prophet time-series model       | 复杂季节性 |

所有 predictors 都支持通过 `load_predictor_warmup_trace` 从 trace 文件 warm-starting。

描述 engine/router 行为的 runtime metadata 不通过这些 predictors 预测。KV hit rate 和 speculative decode accept length 使用 last-value 语义：planner 保存最新的有效 Prometheus 观测，并在新的有效值到来前复用它。冷启动时，KV hit rate 缺失表示不做 discount，accept length 缺失表示 `1.0`。

### Step 3: 容量估算

`builtin_throughput_propose` 消费同一个 tick 的预测结果，并根据配置的 SLA 目标查询 planner perf model 的 prefill/decode capacity。Perf model 会从第一个可用来源启动：

1. worker `get_perf_metrics` self-benchmark data
2. 配置了 `aic_interpolation` 时的 AI Configurator interpolation
3. `profile_results_dir` 中的 NPZ/JSON fallback data
4. 没有 pre-deployment data 时的 live FPM regression warmup

Planner 通过唯一构造接口 `aisim_core.sdk.RustForwardPassPerfModel.best_available(config)` 根据 `ais_perf_model` 中的配置（每种 worker 类型一份配置）创建模型。AISimulate 负责完整 schema、选择、调优和预测，Dynamo 绑定 worker 身份与运行时上限。新配置默认 `auto + deny`；auto 仍依次查找 op-level、FPM interpolation 和 regression。未提供配置时显式创建对应角色的冷启动 regression 模型。Planner 自有的引擎查询层据此前向计算抽象推导 queue drain、TTFT、ITL 和 capacity。KV hit rate 和 speculative accept length 等 runtime metadata 会作为输入特征使用，而不是作为持久 correction-factor flags。

Worker 发布的运行时上限（`max_num_batched_tokens`、`max_num_seqs` 和 KV cache 大小）是一个 attention-DP rank 的上限。对于按 `attention_dp: N` 构建的 perf model，capacity search 在这些上限内确定一个 rank 的 batch，按全部 `N` 个 rank 都承载该 batch 来估算 forward pass，并把一个 rank 的请求速率的 `N` 倍作为一个 worker 的 capacity 上报。

可选字段 `throughput_require_eligible_capacity` 决定达不到 SLA 的 capacity 结果是否用于计算副本数。它默认关闭，此时计算方式不变。Capacity 结果可能达不到 SLA，原因是模型找不到 eligible 的工作点，或者模型给出的 TTFT 或 ITL 高于目标。默认情况下 Planner 记录一条 warning 并仍按该结果计算副本数。开启后，这个池在该 throughput tick 上不做处理：不计算它的副本数，它的 decision reason 是 `capacity_misses_sla`，disaggregated 部署的另一个池照常计算。启用 load scaling 时，不做处理的池的 lower bound 是中性值 `max(1, min_endpoint)`，所以在结果达不到 SLA 期间，基于负载的扩缩容可以把这个池缩小。只启用 throughput scaling 时，这个池保持当前副本数。这里没有 hysteresis：结果恰好在 SLA 边界上时，可能在一个 throughput tick 上达标，在下一个 tick 上不达标。

Perf model 完全给不出 capacity 结果的池上报 `model_not_ready`。在 floor 模式下，这会让 disaggregated 部署的两个池都保持当前副本数，另一个池上报 `partner_not_ready`。在 [feedforward 模式](#feedforward-mode)下，这样的池与结果达不到 SLA 的池一样不做处理。

### Step 4: Proposal 和 Lower Bound

Throughput proposer 会把预测负载和每个 engine 的 capacity 转换成 replica targets：

```text
replicas = max(ceil(demand_rps / (throughput_target_utilization × per-worker capacity)), endpoint floor)
```

`demand_rps` 是预测的请求数除以观测窗口长度。Capacity 是 perf model 估算的单个 worker 在 SLA 目标下能够承受的请求速率。`throughput_target_utilization` 的默认值 `1.0` 按这个速率计算；小于 `1.0` 的值会留出余量，大于 `1.0` 的值（最大 `2.0`）计算出的副本数比模型要求的少。预测需求为零时，结果是 `max(1, min_endpoint)`。

当同时启用 throughput 和 load scaling 时，基于吞吐量的扩缩容把结果写成 lower bound。默认的 `throughput_mode: floor` 下，更快的 load-based proposer 可以扩到这个 bound 之上，但不能缩到这个 bound 之下。`throughput_mode: feedforward` 下，这个 bound 只在 [Feedforward Mode](#feedforward-mode) 描述的 load tick 上生效。

### Step 5: 执行扩缩容

合并后的 pipeline result 会变成 `PlannerEffects.scale_to`。运行时 base 随后调用配置的 connector 来应用组件 replica targets。

## Connector 设计

### Interface

```python
class PlannerConnector(WorkerInfoProvider, Protocol):
    async def async_init(self)
    async def validate_deployment(self, ...)
    async def wait_for_deployment_ready(self)
    def get_model_name(self, ...)
    def get_gpu_counts(self, ...)
    def get_worker_info(self, ...)
    async def get_actual_worker_counts(self, ...)
    async def set_component_replicas(self, targets, blocking=True)
```

### KubernetesConnector

直接 PATCH DGD resource 来更新 replica counts。operator 会监听 DGD 变更，并 reconcile component deployments。

**设计决策：**

- 使用 `DYN_PARENT_DGD_K8S_NAME` 找到父 DGD（由 operator 注入）
- 通过 `subComponentType` 字段解析 service（prefill/decode），并 fallback 到 legacy component names
- 启动时验证 deployment 结构：检查 prefill 和 decode services 是否存在，以及 model names 是否匹配

### VirtualConnector

用于非原生环境（例如自定义 orchestrators）。它通过 `VirtualConnectorCoordinator`（Rust binding）把扩缩容决策写入 distributed runtime。外部系统使用 `VirtualConnectorClient` poll 决策并上报完成。

**扩缩容决策流程：**

1. Planner 向 runtime 写入 `(num_prefill, num_decode, decision_id)`
2. 外部系统通过 `client.wait()` 读取决策
3. 外部系统执行扩缩容
4. 外部系统通过 `client.complete(decision)` 上报完成
5. Planner 看到 `scaled_decision_id >= decision_id` 后继续

**Timeout**：如果扩缩容在 1800s 内没有 ack（可配置），planner 仍会继续处理新的决策。

## Performance Interpolation

Planner 使用部署前 profiling 数据（NPZ 文件）把 `(throughput, ISL/OSL, context_length)` 映射到 `(TTFT, ITL)`。这些数据来自 SLA-driven profiling 流程，可以是真实 GPU profiling，也可以是 AI Configurator 估算。

维护了两个 interpolators：

- **Prefill interpolator**：映射 `(throughput_per_gpu, ISL) -> TTFT`
- **Decode interpolator**：映射 `(throughput_per_gpu, context_length) -> ITL`

Interpolators 使用 profiling sweep granularity 来决定精度。granularity 越细，profiling samples 越多，interpolation 也越准确。

## 初始化

`python -m dynamo.planner` entrypoint 加载 `PlannerConfig`，构造 mode-specific planner wrapper，然后初始化所选 connector。运行时 base 会验证 worker topology、发现 worker capabilities、把可用的 pre-deployment FPM 安装到 perf model、启动 builtin 和已配置 plugins，并进入 tick loop。

## Performance Considerations

- **Adjustment interval sizing**：plugin execution interval 必须足够长，让扩缩容操作完成。如果 `load_adjustment_interval_seconds` 或 `throughput_adjustment_interval_seconds` 短于添加/移除 worker 的时间（包括 pod scheduling、model loading 和 registration），后续扩缩容决策可能观察到一个仍在进行中的 replica transition，并 hold 到它完成。
- **Perf-model bootstrap quality**：基于吞吐量的扩缩容可以从 worker self-benchmark data、AI Configurator interpolation、`profile_results_dir` 文件或 live FPM regression 启动。缺少 bootstrap data 是允许的，但早期决策可能会 hold，直到足够的 live FPM observations 到达。
- **Interpolation accuracy vs profiling cost**：profiler sweep 中更高的 `prefillInterpolationGranularity` 和 `decodeInterpolationGranularity` 会产生更准确的 bootstrap data，但 profiling 时间也会线性增加。默认 granularity（16 prefill，6 decode）在准确性和 profiling duration 之间做平衡。
- **Predictor warm-up period**：所有 predictors 都需要 observation history 才能产生可靠预测。ARIMA 和 Prophet 需要多个 adjustment intervals 的数据。Kalman 在 `kalman_min_points` 个观测之后开始预测。Warm-up 期间，planner 使用 constant predictor 作为 fallback。

## 基于负载的扩缩容

基于负载的模式使用 Dynamo event plane 中的 ForwardPassMetrics (FPM)，在不需要 profiling data 或 KV Router 的情况下做 SLA-aware 扩缩容决策。

### Metrics

每个 engine 会通过 ZMQ -> FpmEventRelay -> event plane 发出每次 iteration 的 `ForwardPassMetrics`。Planner 通过 `FpmEventSubscriber` 订阅，并支持自动 engine discovery 和基于 MDC 的 lifecycle tracking。关键字段包括：

- **wall_time**：每次 iteration 的执行时间（regression target）
- **scheduled_requests.sum_prefill_tokens**：prefill regression input
- **scheduled_requests.sum_decode_kv_tokens**：decode regression input
- **queued_requests**：用于 TTFT/ITL simulation 的 queued prefill/decode load
- Idle heartbeats（wall_time=0）会被跳过

带多个 data-parallel rank 的 worker 每个 rank 发一帧，同一次 engine iteration 的各帧到达 Planner 的时间略有先后。每个 load tick，Planner 对每个 rank 读一帧。当一个 worker 各 rank 的最新帧带有不同的 `iteration_id` 时，subscriber 为每个 rank 返回所有 rank 都已上报的最新 iteration 的那一帧，这样 Planner 不会把两次 iteration 拼在一起。为此它为每个 rank 保留最近 16 帧，所以它为某个 rank 返回的帧最多比该 rank 的最新帧旧 15 帧，队列数字也是那次 iteration 的。当某个 rank 的最新帧没有 `iteration_id`（heartbeat、其他 backend 或旧版本 worker），或者保留的帧里没有所有 rank 共有的 iteration 时，它返回每个 rank 的最新帧，与没有 `iteration_id` 的 worker 相同。没有 `iteration_id` 的帧还会清空它所在 rank 保留的帧；`iteration_id` 没有上升的帧也一样，它表示 engine 的计数器重新开始了。因此 heartbeat 之后的第一次 iteration 仍可能在一个 rank 领先于另一个 rank 时被读到。

### Diagnostics

每个 tick 中，scaling state machine 会通过内部 `_diag_*` 字段填充 `TickDiagnostics`，包含中间决策数据，例如 estimated latencies、predicted load、per-engine RPS 和 decision reasons。Adapter layer 读取 `PlannerEffects.diagnostics` 并：

- 设置 Prometheus gauges，例如 `dynamo_planner_estimated_ttft_ms` 和相关估算指标
- 记录 load-scaling decision reasons 的 enum metrics（`dynamo_planner_load_scaling_decision`）
- 送入 `DiagnosticsRecorder`，它会累计 per-tick snapshots，并按计划输出基于 Plotly 的 HTML reports

来自 `_collect_fpm()` 的 per-engine FPM queue depths 会以带 label 的 Prometheus gauges 导出。

### Regression Models

从 FPM observations 到 forward-pass 时间的 regression 由 AISimulate 的 `fpm_regression` estimator 完成。`components/src/dynamo/planner/core/perf_model/` 中的 `PlannerEnginePerfModel` 为每种 worker type 构建一个 estimator，并用观测到的 FPMs 对它进行 tune。Planner 根据它的 forward-pass 估算推导 TTFT（模拟 chunked prefill scheduling，chunk 大小为 `max_num_batched_tokens`）、total decode load 的 ITL，以及单个 engine 的 capacity。

### Scaling Decisions

- **Prefill/Decode**：如果所有 engines 的 estimated TTFT/ITL 都大于 SLA，则 scale up；如果所有都小于 `SLA * sensitivity`，则 scale down。
- **Agg**：如果所有 TTFT 大于 SLA 或所有 ITL 大于 SLA，则 scale up；只有当所有 TTFT 都小于 `SLA * sensitivity` 且所有 ITL 都小于 `SLA * sensitivity` 时才 scale down。
- 每个 interval 只调整 +/-1（non-blocking，并带 pending-desired guard：扩缩容进行中仍会持续观测 metrics，但不会在前一个操作完成前发出新的 scaling action）。

### Scale-Down Gates and Cooldown

有四个可选字段对上面的决策做 gate。每个字段默认关闭，可以单独使用，不需要额外的开关；四个都保持默认值时，load loop 的决策与 [Scaling Decisions](#scaling-decisions) 的描述完全一致。只要设置了其中任意一个，这些 gate 就会在每个 load tick 上运行，对任何 `optimization_target` 都生效，位置在每个池的原始决策之后，endpoint floor、throughput lower bound 和 GPU budget 之前。

本节中，`G` 是该模式下所有池的就绪 fleet 的 GPU 数，`g` 是当前池一个副本的 GPU 数。一个池的所有最新 FPM 观测都为 idle 时，这个池是 idle 的，这也是 SLA 模式下 idle 缩容的条件；在其他 `optimization_target` 下，gate 不会把任何池视为 idle。

Gate 判断的是一个池将要得到的目标值。以下两种请求都算作缩减：移除就绪副本的请求；以及该池还有副本正在启动时，不高于就绪副本数的请求，因为这个目标值会放弃正在启动的副本。两种请求都要经过 gate。

一个池的缩减请求按以下顺序检查。第一个适用的 gate 会让这个池 hold，并给出 decision reason：

1. **In-flight veto**（`load_scale_down_min_completion_ratio`）。在 request-flow 窗口内至少有 20 个请求到达，且完成数小于 `ratio × arrivals` 时 hold：in-flight 的工作还在增长，fleet 尚未看到稳态负载。Reason：`scale_down_refused_inflight_growing`。Idle 的池不受限制；其他池的缩减都会被 hold。
2. **Spacing**（`load_scale_down_spacing_request_factor`）。该池上一次基于负载的缩容距今不足 `min(factor × mean request duration, 600 s)` 时 hold。Reason：`scale_down_spacing`。Idle 的池不受限制。
3. **Hold**（`load_scale_down_hold_share_ticks`）。该池必须连续 `floor(k × G / g)` 个 load tick 都提出缩减才会放行，`k` 是字段的值。Reason：`scale_down_pending_consecutive`。Idle 的池不受限制。以下情况会让计数重新开始：veto 或 spacing 让该池 hold、某个 tick 没有缩减请求、任意一个池发生了变更、该池在某个 tick 上没有被评估（例如没有 FPM 数据，或扩缩容正在进行）。Hold 随 fleet 规模增大，因为 fleet 越大，一个副本占的份额越小：多保留几个 tick 的成本很低，而因为一次有噪声的延迟估算就移除它，可能让很多请求违反 SLA。结果为 0 或 1 时没有延迟。

之后，**cooldown**（`load_scale_cooldown_seconds`）作用于剩下的任何变更，包括扩容和 idle 缩容：距离基于负载的扩缩容上一次对该池发出的变更不足配置的时间时 hold。Reason：`scale_cooldown`。每个池有自己的 cooldown，所以在 disaggregated 部署中，一个池的变更不会让另一个池 hold。之前的变更仍在执行的过程中，无论是否设置 cooldown，基于负载的扩缩容都不会为任何一个池发出扩容决策，也不会把池抬高到 endpoint floor 或 throughput lower bound。如果环境上报了仍在启动的副本，它仍然可以缩容或放弃这些副本；否则它不做任何决策（`scaling_in_progress`）。

被 hold 的池在这个 tick 上没有决策：副本数不变，正在启动的副本继续启动。Endpoint floor 和 throughput lower bound 对被 hold 的池仍然生效，所以抬高到这两个值的变更不会被 hold；它是一次变更，会重新启动该池的 cooldown。有一条路径例外：aggregated 部署在 `optimization_target` 不是 `sla` 时，只有在产生 load 决策的 tick 上才应用 endpoint floor 和 GPU budget，所以被 hold 的 tick 也会推迟它们，除非 managed allocation 把这次 hold 发布出去。

Gate 的 reason 就是这个 tick 的 load decision reason。在 disaggregated 部署中，每个池还有自己的 reason：另一个池发生变更的 tick 上，被 hold 的池仍然上报它的 gate，而汇总的 reason 上报的是那次变更。两个池被不同的 gate hold 时，汇总的 reason 取 prefill 池的。启用 Global Planner managed allocation（`global_planner_managed_allocation`）时，被 hold 的 tick 与 Planner 的其他 hold 一样发布，即按当前副本数发出一个决策；只要部署中还有副本正在启动，就不发布任何内容。

一次发出的变更会重置 hold 计数，为每个被缩小的池启动 spacing 计时，并为基于负载的扩缩容变更的每个池启动 cooldown（feedforward 的 step-down 不启动 cooldown）。变更是相对于就绪副本数加上正在启动的副本数来衡量的。如果环境完全没有执行某次变更，这次变更启动的 cooldown 会被取消；spacing 计时和 hold 计数不会退回。Managed allocation 是例外，因为被 hold 的 tick 在那里会作为当前副本数的 hold 发布，从而取代缩容需求。如果到下一个 load tick 时 Global Planner 完全没有批准某次缩容，并且没有副本正在启动或退出，hold 计数和 spacing 计时会回到这次缩容之前的值，于是只要 tick 仍然要求缩容，Planner 就会在每个 tick 上再次发布这次缩容。不再要求缩容的 tick 发布 hold，并重置 hold 计数。无法评估该池的 load tick（例如缺少它的 ForwardPassMetrics）同样重置 hold 计数，之后的 tick 会把这次缩容再 hold 一个 hold 周期。只有一个池获得批准的缩容不会退回。

In-flight veto 和 spacing 读取 request flow：一个时间段内到达和完成的请求数，以及已完成请求的平均时长（大约最近 200 个完成请求的滑动平均）。Request flow 由宿主随 tick 提供：

- 离线 replay 在每个 tick 上提供，数据来自该 tick 的流量统计。请求时长取平均 TTFT 加上平均输出长度乘以平均 ITL。
- 线上 Planner 在 throughput tick 上提供，数据来自为基于吞吐量的扩缩容拉取 Prometheus 流量指标的同一次拉取。设置了 veto 或 spacing 时，这次拉取会多一条查询已完成请求数的查询。使用 `frontend` 指标源时，到达数是 `dynamo_frontend_requests_started_total` 的增量，完成数是 `dynamo_frontend_requests_total`（所有状态）的增量，请求时长是 `dynamo_frontend_request_duration_seconds` 的平均值，三者都按 throughput interval 计算。使用 `router` 指标源时，两个计数来自 `dynamo_component_router_requests_started_total` 和 `dynamo_component_router_requests_total`，请求时长来自 Planner 所在 namespace 的 `dynamo_component_request_duration_seconds`。完成数查询失败或没有返回结果时，这个 tick 没有 flow，流量拉取本身不会失败。Flow 只需要这两个计数：某个 interval 内有请求到达而没有请求完成时仍然有 flow，尽管这时延迟平均值未定义、这次拉取不产生 traffic observation。`enable_throughput_scaling: false` 的线上 Planner 没有 request flow。

Flow 窗口是最近 60 秒；如果宿主上报的间隔更长，则为一个上报间隔。结束时间落在窗口内的上报会被累加。因此当 throughput interval 不短于 60 秒时，线上的 veto 比较的是上一个 throughput interval 内的到达数和完成数，并把结果保持到下一个 throughput tick。Interval 更短时，窗口内有多次上报（20 秒时为三次），veto 比较的是这些上报的合计。如果窗口内没有任何上报，只要最近一次上报的年龄小于它自身间隔的两倍，就单独用它作为 flow，所以一次迟到的上报不会让 veto 失效。超过这个时间后 flow 为未知。

两个 gate 在缺少数据时都不生效：flow 未知，或到达数少于 20 时，veto 不生效；不知道请求时长时，spacing 不生效。如果设置了其中任一字段，而 Planner 运行了 `max(300 s, 2 × throughput_adjustment_interval_seconds)` 之后仍没有收到任何 flow，Planner 会记录一条 warning。不带请求时长的 flow 也算作 flow：此时 spacing 不生效，也不会有 warning。这条 warning 只针对从未收到 flow 的情况；如果上报在之后中断，veto 会在没有 warning 的情况下失效，最近一次已知的请求时长则继续使用。

这四个字段在启动时读取。Runtime 更新打开 load scaling 时，gate 的状态（cooldown、hold 计数、spacing 计时、request flow）会重新开始。

### 与基于吞吐量的扩缩容共存

当两种模式都启用时，`throughput_mode` 决定基于吞吐量的扩缩容计算出的副本数如何作用于 load tick。

默认的 `floor` 下，基于吞吐量的扩缩容（更长 interval）会设置 replicas 的 lower bound，而基于负载的扩缩容（更短 interval）负责在这个 floor 之上的实时调整。`feedforward` 下，这个 bound 只在部分 load tick 上生效，同一个计算结果还会作为缩容目标，见 [Feedforward Mode](#feedforward-mode)。

一个 load tick 按以下顺序执行：每个池的原始延迟决策、[gates](#scale-down-gates-and-cooldown)、feedforward 的 step-down、副本仍在启动时丢弃扩容、throughput lower bound、endpoint floor、GPU budget。

### Feedforward Mode

`throughput_mode: feedforward` 下，副本水平由基于负载的扩缩容维持，基于吞吐量的扩缩容计算出的副本数只作用于变更。该模式要求 `optimization_target: sla`、同时启用两个 scaling loop，且 `mode` 为 `disagg` 或 `agg`。它作用的池是 disaggregated 部署的 prefill 池和 decode 池，或 aggregated 部署的单个池。

在每个 throughput tick 上，Planner 为每个计算出副本数的池保存两个值：与 floor 模式相同的 lower bound，以及缩容目标 `max(ceil(demand_rps / (throughput_target_utilization × per-worker capacity)), 1, min_endpoint)`。两者来自同一次计算；lower bound 还会在 throughput tick 上受到 `max_throughput_scaling_replicas` 和 GPU budget 的限制。需求为零时，目标是 `max(1, min_endpoint)`。

没有近期计算结果的池处于中性状态：lower bound 为 `max(1, min_endpoint)`，没有缩容目标。这发生在三种情况下：

- Throughput tick 没有计算这个池，原因是 perf model 给不出它的 capacity 结果（`model_not_ready`），或者结果达不到 SLA 且设置了 `throughput_require_eligible_capacity`（`capacity_misses_sla`）。Disaggregated 部署的另一个池照常计算。
- Throughput tick 运行了，但什么都没有计算，原因是没有预测值，或流量窗口长度为零。所有池立即变为中性，并且任何池都不算需求上升。
- 最近一次完成计算的 throughput tick 已经超过两个 throughput interval。所有池以同样的方式变为中性。

中性的池只由基于负载的扩缩容控制，直到下一个 throughput tick 计算它为止。在第一个 throughput tick 之前同样没有 bound，所以抬高只会到达最近两个 interval 内某个 throughput tick 计算出的 bound。Floor 模式在后两种情况下保留已保存的 bound。

两条规则决定何时使用保存的值：

1. **Lift。** Lower bound 只在满足以下条件之一的 load tick 上抬高一个池：
   - 该池经过上述 gates 之后的 load 决策是扩容，并且高于它的就绪副本数和 endpoint floor。延迟检查触发变更，模型决定变更的大小。抬高到 `min_endpoint` 不算这样的扩容：低于 endpoint floor 的池在这个 tick 上只升到 floor，即使延迟检查也要求更多副本；下一次扩容才会被抬高到 bound。
   - 上一个 throughput tick 的需求至少上升了一个副本的份额：`demand × n >= mean × (n + 1)`，其中 `n` 是该 tick 上这个池的就绪副本数，`mean` 是参考窗口 `max(300 s, 5 × throughput_adjustment_interval_seconds)` 内此前各 throughput tick 的平均需求。这个检查需要窗口内至少有四个此前的 tick 和非零的需求，结果保持到下一个 throughput tick。系数 `(n + 1) / n` 是这个池的整数粒度：只有一个副本的池需要需求翻倍，十个副本的池需要上升 10%。池很大时这个份额很小，需求的正常波动也可能通过检查。没有运行或什么都没有计算的 throughput tick 不会在窗口中留下记录：在默认 interval 下，此后四个 throughput tick 的检查结果都是 false。
2. **Decode residence**，针对 disaggregated 部署的 decode 池。只有当 `mean output length × itl_ms / 1000`（请求按 ITL 目标在这个池中停留的秒数）不超过 `throughput_adjustment_interval_seconds` 时，这个池才会被抬高或 step-down。输出长度取最近一个有输出的 throughput tick 的预测 OSL；在第一个这样的 tick 之前，这个池不参与该模式。如果请求在 decode 池中停留的时间比测量到达速率的窗口还长，这个速率就不能很好地反映 decode 负载。

Prefill 池和 aggregated 池只有 lift 规则。

**Idle-only step-down。** 在一个 load tick 上，如果一个池的就绪副本数 `n` 高于 `max(target, lower bound, n - max_throughput_scaling_replicas)`，并且以下条件全部成立，这个池会在一次决策中降到该值：

- 部署中每个池的每个 engine 在这个 tick 上都上报了 idle 的 FPM。没有最新 FPM 的池视为 busy。
- 这个池没有 pending、正在启动或正在 drain 的副本。
- 自目标计算出来之后，基于负载的扩缩容没有要求为这个池增加副本。
- 这个池在该 tick 上经过 gates 之后的 load 决策不是扩容。
- 对于 disaggregated 部署的 decode 池，residence 规则通过。

目标背后的到达速率不包含仍在处理中的请求的信息，所以 step-down 只在整个部署 idle 时执行。它跳过 cooldown、hold 和 spacing，这三者防范的是单次有噪声的延迟估算，而目标来自按需求计算的结果。Step-down 对被它缩小的池报告 reason `throughput_scale_down`，不启动该池的 cooldown，但会启动该池的 spacing 计时。Lift 是基于负载的扩缩容的普通变更：reason 为 `scale_up`，并启动该池的 cooldown。

Step-down 与 SLA 模式的 idle 缩容有两点不同：它要求整个部署 idle，而不是单个池 idle；它一次决策最多可以移除 `max_throughput_scaling_replicas` 个副本，而不是一个。Idle 状态从 FPM heartbeat 读取：vLLM 在 scheduler 仍有工作时会抑制空 heartbeat，但其他 backend 的 publisher 可能在 engine 工作时发出空 heartbeat，使 busy 的 engine 被读成 idle。

`throughput_mode` 在启动时固定。在 `feedforward` 下，runtime configuration API 会拒绝关闭任一 scaling loop 的更新，retune 会拒绝或丢弃这样的 scaling policy。

### Aggregated Mode

在 aggregated mode（`mode: agg`）下，engines 同时处理 prefill 和 decode，并使用 chunked prefill。Planner 为 `aggregated` worker type 构建一个 perf model，用观测到的 FPMs 对它进行 tune，并根据它的 forward-pass 估算同时推导 TTFT 和 ITL。如果 prefill 或 decode 任一信号 overload，则 scale up；只有两者都 underload 时才 scale down。

`load_agg_itl_estimate` 选择 decode 检查中与 ITL 目标比较的 ITL 估算：

- `worst_case`（默认）：同时带有 prefill 工作的 decode pass 的时长。不含 prefill 工作的 decode pass 会按近期 passes 的平均 prefill 工作量来估算，因此每个 pass 都按 mixed pass 计算。
- `expected`：对含 prefill 工作与不含 prefill 工作的 decode pass 平均时长的估算，这个平均时长就是一个请求的平均 inter-token latency：

  ```text
  expected ITL = 1 / ((1 - s) / T_decode_only + s / T_mixed)
  ```

  `T_decode_only` 和 `T_mixed` 是不含和含有 prefill 工作的 pass 的估算时长。`s` 是最近 24 个 load tick 采样到的 decode pass 中同时带有 prefill 的比例。每个 load tick 采样每个 engine 最近完成的一个 pass。当 `s` 是 engine 在带有 prefill 的 pass 上花费的时间占比时，上面的公式给出按 decode pass 计的平均值。采样得到的 `s` 是 pass 数量上的占比，只有同一类 pass 连续出现时才等于这个时间占比。因此平均而言，估算不高于平均 inter-token latency。带有 prefill 的 pass 连续出现的段越长（例如 prompt 分多个 pass 完成 prefill），估算越接近平均值。如果每个带有 prefill 的 pass 之后都是不含 prefill 的 pass，估算会偏低，Planner 缩容会早于实测 ITL 所能支持的时机。只有 load tick 会被采样：performance model 被重建时（例如某个 engine limit 发生变化之后），窗口从空开始。缩容检查会用 consolidation factor 放大 `s`，因为剩下的每个副本要承担更多 prefill 工作。`worst_case` 估算不会放大它的 prefill 工作量，所以在副本数很少的池中，这项检查里 `expected` 的估算可能是两者中较高的一个。当窗口内没有采样到 decode pass，或 performance model 对公式需要的某个时长没有正的估算时，估算回退到 `worst_case`。

## Known Limitations

1. **Adjustment interval vs scaling latency**：如果 plugin interval 短于扩缩容耗时，后续 tick 可能观察到正在进行中的 transition，并 hold，而不是叠加新的 replica change。
2. **Average-based prediction**：基于吞吐量的扩缩容使用平均 ISL/OSL，这可能无法很好表示 bimodal 或 heavy-tailed distributions。
3. **Local Planner scope**：每个本地 Planner instance 直接管理一个 DGD。跨多个 DGD 的共享 GPU 预算和协调请使用 GlobalPlanner。

## Future Work

- Distribution-aware interpolation（超越 mean ISL/OSL）
- 基于 observed scaling latency 的 adaptive adjustment interval

## File Map

| File / package | Purpose |
| --------------- | ------- |
| `components/src/dynamo/planner/core/base.py` | Runtime I/O loop：收集 observations 并应用 scaling effects。 |
| `components/src/dynamo/planner/core/state_machine.py` | 本地 planner plugins 使用的 shared builtin scaling state。 |
| `components/src/dynamo/planner/core/load_scaling.py` | FPM-driven load scaling algorithm。 |
| `components/src/dynamo/planner/core/throughput_scaling.py` | Prediction-driven throughput scaling algorithm。 |
| `components/src/dynamo/planner/plugins/builtins/` | 把 local planner algorithms 暴露给 pipeline 的 builtin plugins。 |
| `components/src/dynamo/planner/plugins/orchestrator/` | PREDICT -> PROPOSE -> RECONCILE -> CONSTRAIN pipeline driver 和 engine adapter。 |
| `components/src/dynamo/planner/plugins/proto/v1/` | Public gRPC/proto plugin API。 |
| `components/src/dynamo/planner/monitoring/` | Prometheus、diagnostics reports、live dashboard 和 worker metadata。 |
| `components/src/dynamo/planner/connectors/` | K8s、virtual、global-planner 和 remote connector implementations。 |
| `components/src/dynamo/planner/config/` | PlannerConfig schema、defaults、backend component names 和 profiling bootstrap specs。 |
