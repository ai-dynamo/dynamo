# Edge-DROID concurrency on two RTX A6000s

One RTX A6000 ran native Cosmos Edge-DROID and one rendered all MuJoCo environments. One nightly frontend handled every WebSocket. Each environment warmed up with one unmeasured policy call, then ran 320 steps at a nominal 15 Hz. Seeds were 0 through N−1 at each level. [Run configuration and measured percentiles](https://github.com/ptarasiewiczNV/dynamo/blob/197b8c2907cf4a594da458e1dde97f5650f2df4a/benchmarks/robotics/results/edge-droid-a6000/summary.json)

| Concurrent envs | Measured chunks | Chunks/s | p50 | p95 | Within 2.13 s | Lifts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 1.05 | 0.716 s | 0.718 s | 10/10 | 0/1 |
| 2 | 20 | 1.37 | 1.158 s | 1.275 s | 20/20 | 0/2 |
| 4 | 40 | 1.36 | 2.638 s | 3.423 s | 9/40 | 0/4 |

All seven episodes completed. Four client inference calls overlapped at the busiest point. Increasing concurrency from two to four kept throughput near 1.37 chunks/s while the fraction within the nominal control window fell from 100% to 22.5%. These are synchronous, unpaced simulator measurements. [Four-environment traces](https://github.com/ptarasiewiczNV/dynamo/tree/197b8c2907cf4a594da458e1dde97f5650f2df4a/benchmarks/robotics/results/edge-droid-a6000/envs-4)

The published nightly digest was `sha256:aff1501485be046a574b4119a68049bb1622ec613b3560a6be40f0f94f1c52f1`. Its stock CLI rejected direct OpenPI, so the run used PR #19998's frontend and a dev-build runtime wheel inside that image. Native Cosmos Framework `ef8a399c` served checkpoint `a74e848c` with its locked Python environment in a cached CUDA container (`vllm/vllm-omni:v0.34.0` base). The model server was `cosmos_framework.scripts.action_policy_server_robolab`. The client used the launcher's existing-endpoint mode with those containers. [Launcher](../../README.md)
