---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Dynamo 的工作原理
subtitle: 在帕累托前沿上大规模提供推理服务。运行整个系统，或只使用你需要的部分。
sidebar-title: 概览
layout: overview
---

import { DynamoOverview } from "@/components/DynamoOverview";

Dynamo 是一个开源项目，用于在帕累托前沿上大规模提供推理服务：在给定延迟目标下获得最高吞吐量。它覆盖从加速器到用户之间的每一层。

你可以通过两种方式使用 Dynamo：

- **运行整个系统。** 各部分协同工作，可以运行在一台机器上，也可以运行在 Kubernetes 集群上。我们推荐这种方式。
- **只使用你需要的部分。** 有些部分（例如路由器、NIXL、Model Express 和模拟器）也可以脱离 Dynamo 的其他部分单独使用。每个章节的概览会说明能否单独使用以及如何使用。

| | 运行整个系统 | 只使用一个部分 |
| --- | --- | --- |
| 你得到什么 | 协同工作的路由、KV cache 复用、分离式服务、自动扩缩容和故障处理 | 在你现有服务前面或旁边增加一项能力 |
| 你需要采用什么 | Dynamo worker、frontend 和服务发现；在 Kubernetes 上还需要 Dynamo Operator | 只需要该部分及其概览中列出的依赖 |
| 何时选择 | 你要部署一个模型并大规模提供服务 | 你已经在运行推理服务器，只需要某一项特定能力 |

## 系统

<DynamoOverview />

点击图中的方框可以打开对应部分的章节。

请求通过 **Frontend** 进入。**Router** 把请求发送给负载较低且可复用 KV cache 最多的 worker。**推理引擎**（vLLM、SGLang、TensorRT-LLM 或你自己的引擎）运行模型，可以在进程内运行，也可以作为 sidecar 运行。**KV Cache Management** 在加速器显存、主机内存和存储之间复用 KV cache，**NIXL** 在加速器和节点之间传输 KV cache，**Model Loading and Fast Startup** 让新的 worker 快速开始提供服务。**Planner** 增加或减少 worker，以满足 Time To First Token (TTFT) 和 Inter-Token Latency (ITL) 目标，**Orchestration** 借助 Dynamo Operator 和 Grove（把多 pod 部署作为一个整体调度的调度器）在 Kubernetes 上运行这些 worker。部署之前，**Simulation** 会为你的工作负载和硬件找到合适的配置。

你不必自己做出每一个选择：在 Kubernetes 上，[DynamoGraphDeploymentRequest (DGDR)](../../../../../pages/kubernetes/auto-deployment/auto-deploy-with-dgdr.md) 会根据你的模型、工作负载和延迟目标生成部署，包括选择引擎。

## 各个部分

每张卡片打开本标签页中的一个章节，顺序与侧边栏一致。

<CardGroup cols={2}>
  <Card title="Concepts" icon="lightbulb" href="../../../../../pages/developer-guide/knowledge-base/concepts/overview.md">
    各部分共享的概念：请求的生命周期、控制循环和运行时平面。
  </Card>
  <Card title="Frontend" icon="door-open" href="../../../../../pages/developer-guide/knowledge-base/modular-components/frontend/overview.md">
    兼容 OpenAI 的 HTTP 入口：预处理、分词，以及工具调用和推理内容解析。
  </Card>
  <Card title="Router" icon="route" href="modular-components/router/overview.md">
    如何为每个请求选择 worker，以及如何配置、扩展和运行路由器。
  </Card>
  <Card title="Engines" icon="server" href="../../../../../pages/developer-guide/knowledge-base/modular-components/backends/overview.md">
    在进程内或作为 sidecar 运行 vLLM、SGLang、TensorRT-LLM 或你自己的引擎，并支持分离式服务、多模态和投机解码。
  </Card>
  <Card title="KV Cache Management" icon="memory" href="../../../../../pages/developer-guide/knowledge-base/kv-offload/overview.md">
    在加速器显存、主机内存和存储之间复用 KV cache，并从其他 worker 获取 KV cache。
  </Card>
  <Card title="NIXL" icon="right-left" href="../../../../../pages/developer-guide/knowledge-base/modular-components/nixl/overview.mdx">
    在 worker 之间传输 KV 块和其他数据的传输库。
  </Card>
  <Card title="Model Loading and Fast Startup" icon="download" href="../../../../../pages/developer-guide/knowledge-base/modular-components/model-express/fast-startup-overview.mdx">
    使用 Model Express、GPU Memory Service 和 Dynamo Snapshot，只下载一次模型、更快加载权重，并恢复已初始化的 worker。
  </Card>
  <Card title="Planner and Profiler" icon="chart-line" href="../../../../../pages/developer-guide/knowledge-base/modular-components/planner-and-profiler.md">
    分析引擎性能，然后扩缩 prefill 和 decode worker 以满足 TTFT 和 ITL 目标。
  </Card>
  <Card title="Orchestration" icon="sitemap" href="../../../../../pages/developer-guide/knowledge-base/modular-components/orchestration/overview.mdx">
    Dynamo Operator 和 Grove 如何在 Kubernetes 上放置和扩缩 worker。
  </Card>
  <Card title="Simulation" icon="flask" href="../../../../../pages/developer-guide/knowledge-base/concepts/simulation/overview.md">
    无需 GPU 即可模拟部署并扫描配置。
  </Card>
  <Card title="Fault Tolerance" icon="shield-halved" href="../../../../../pages/developer-guide/knowledge-base/concepts/fault-tolerance/overview.md">
    Dynamo 如何在 worker 故障、关闭、断连和过载时继续提供服务。
  </Card>
  <Card title="Observability" icon="chart-line" href="../../../../../pages/developer-guide/knowledge-base/concepts/observability/overview.mdx">
    每个进程报告什么，以及如何使用指标、日志和追踪。
  </Card>
  <Card title="Advanced" icon="code" href="../../../../../pages/developer-guide/knowledge-base/concepts/system-architecture/advanced-overview.md">
    各组件如何连接，以及在哪里扩展每个部分，包括接入你自己的引擎。
  </Card>
</CardGroup>

要在部署上运行可观测性和故障处理，请参阅 Operations 中的 [Observability](../../../../../pages/kubernetes/operations/observability.mdx) 和 [Fault Tolerance](../../../../../pages/kubernetes/fault-tolerance/introduction.md)。要直接使用 DynoSim 进行模拟，请参阅 [DynoSim](../../../../../pages/cli/operations/simulation-with-dynosim/overview.md)。

## 部署

要运行整个系统，请从 Deployment 标签页开始。它会带你从一个空集群或一台机器开始，运行起一个模型，然后逐个添加 KV 感知路由、分离式服务和 KV cache offloading 等功能。

<CardGroup cols={2}>
  <Card title="在 Kubernetes 上部署" icon="rocket" href="../../../../../pages/kubernetes/getting-started/quickstart.mdx">
    安装平台并在 Kubernetes 集群上运行模型服务。
  </Card>
  <Card title="本地运行" icon="laptop" href="../../cli/getting-started/quickstart.mdx">
    在一台机器上运行 Dynamo，可以使用容器，也可以不使用容器。
  </Card>
</CardGroup>
