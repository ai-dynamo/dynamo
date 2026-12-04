# Benchmark Cosmos3 Edge-DROID through Dynamo

Measure how many simulated Panda robots one Dynamo frontend and one Cosmos3 Edge-DROID policy server can serve within a control deadline. The benchmark reports action-chunk latency, throughput, deadline hits, and successful cube lifts at each concurrency level. [Measured A6000 results](results/edge-droid-a6000/README.md)

## Architecture and request flow

Docker Compose starts two containers. The benchmark clients run on the Linux host. Increasing `--envs` adds client processes that share the same two containers.

| Runs where | Component | Role |
|---|---|---|
| Linux host | One RoboLab `Cosmos3Client` and one MuJoCo Panda Lift environment per process | Renders the cameras, sends observations over a persistent WebSocket, and applies the returned actions in its own simulation. |
| `frontend` container | Dynamo nightly with the direct OpenPI backend | Accepts each client's WebSocket on `127.0.0.1:8000/v1/realtime/robot/openpi` by default and relays its messages to the policy server. |
| `cosmos` container | Native Cosmos Framework serving `nvidia/Cosmos3-Edge-Policy-DROID` on the policy GPU | Listens at `ws://cosmos:8091/` on the Compose network and predicts a chunk of actions for each observation. |

```mermaid
sequenceDiagram
    participant M as MuJoCo Panda
    participant R as RoboLab client
    participant D as Dynamo frontend
    participant C as Cosmos policy
    Note over M,R: One pair per host process
    Note over D,C: Shared by all environments
    loop Until the cube is lifted or the step limit is reached
        M->>R: Wrist view, two exterior views, joint and gripper state
        R->>D: Observation and task prompt over OpenPI WebSocket
        D->>C: Forward observation and prompt
        C-->>D: 32 actions, each with 7 joint targets and 1 gripper command
        D-->>R: Return chunk on the same client session
        loop One simulated control step per cached action
            R->>M: Apply joint targets and gripper command
        end
    end
```

Independent client processes let inference calls overlap. RoboLab's default multi-environment client issues them serially within one process. For policy quality on DROID scenes, the RoboLab Isaac runner supports tasks such as `BananaInBowlTask`. [RoboLab client implementation](https://github.com/NVlabs/RoboLab/blob/dc3383888b7279b4256312268a35a5f9046c44d3/robolab/eval/base_client.py) · [RoboLab Cosmos3 task examples](https://github.com/NVlabs/RoboLab/tree/dc3383888b7279b4256312268a35a5f9046c44d3/policies/cosmos3)

## Run the RoboLab client on MuJoCo

Run from this branch on a Linux host with Docker Compose v2+, NVIDIA Container Toolkit, Git, `uv`, and an EGL-capable GPU. This example serves the model on GPU 0 and renders on GPU 1. On a single-GPU host, set both to `0`.

```bash
POLICY_GPU=0 RENDER_GPU=1 benchmarks/robotics/bench.sh \
  --envs 1 2 4 --steps 320 --seed 0 --output runs/edge-lift
```

The launcher sets up the client environment, starts the containers, and waits for Cosmos to pass its health check and Dynamo to list the model. It runs one environment, then two together, then four together. At each level, clients synchronize before their first measured request. The launcher stops the containers when the sweep ends. [Compose configuration](compose.yaml) · [Native Cosmos server](https://github.com/NVIDIA/cosmos-framework/blob/ef8a399c48c2e04d070e23d62c1287bfaa4b677b/docs/action_policy_droid_server.md) · [Edge-DROID checkpoint](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID/tree/a74e848cdfd222ec1ff80bd82d4b07eeb3c78d14)

The launcher checks the nightly image for direct OpenPI support. If the image lacks it, the launcher uses this checkout's frontend code and Rust binding inside the nightly container. For that path, install Dynamo's Rust build prerequisites or supply a matching wheel. [Source build instructions](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md) · [Dynamo PR #19998](https://github.com/ai-dynamo/dynamo/pull/19998)

## `bench.sh` arguments

| Argument | Default | What it controls |
|---|---|---|
| `--envs N [N ...]` | `1 2 4` | Runs the listed concurrency levels in order. Each value is the number of simultaneous environments. Use distinct positive integers. |
| `--steps N` | `96` | Maximum control steps per environment. An episode ends early if the robot lifts the cube. |
| `--seed N` | `0` | First simulator seed at each level. Environment `i` uses `N + i`, starting at `i = 0`. |
| `--control-hz HZ` | `15` | Sets the simulated control rate and the chunk deadline. At 15 Hz a 32-action chunk covers 2.13 seconds. |
| `--warmup` / `--no-warmup` | `--warmup` | By default each client makes one unmeasured policy call and resets before measurement. Disable warmup to include the first call. |
| `--timeout SECONDS` | `600` | Wall-clock limit for one concurrency level, including client startup and warmup. The launcher waits for container readiness separately. |
| `--output DIR` | `edge-bench-YYYYMMDD-HHMMSS` | Creates a new directory for the summary and per-environment traces. Relative paths start at the repository root. |
| `-h` / `--help` | | Prints usage when passed as the first argument. |

### Environment variables

| Variable | Default | What it controls |
|---|---|---|
| `POLICY_GPU` | `0` | NVIDIA device assigned to the Cosmos container. |
| `RENDER_GPU` | `0` | EGL device used by all host simulations. |
| `FRONTEND_PORT` | `8000` | Host loopback port for the Dynamo frontend. |
| `FRONTEND_IMAGE` | `nvcr.io/nvidia/ai-dynamo/dynamo-frontend-nightly:latest` | Frontend container image. Pin a tag or digest for repeatable comparisons. |
| `DYNAMO_RUNTIME_WHEEL` | Automatic | Supplies a matching local runtime wheel and selects this checkout's frontend code inside the nightly image. |
| `BENCH_ENDPOINT` | Launcher-managed frontend | Set a full OpenPI WebSocket URL to run the clients against an existing stack and skip container setup. |

## Read the report

| Metric in `summary.json` | What it measures |
|---|---|
| Chunk latency p50, p95, p99 | Client time for a fresh plan, including preprocessing, transport and inference. Cached actions and warmup are excluded. |
| Chunks within deadline | Fraction of fresh plans returned within the control time covered by a chunk. At 15 Hz, 32 actions cover 2.13 s. Simulation pauses for inference. |
| Chunks/s and control steps/s | Completed plans and executed controls divided by elapsed wall time across the whole level, including rendering and physics. |
| Peak overlapping inference calls | Highest observed number of clients waiting for a fresh plan at the same time. |
| Completed, errors, lifts | Completed episodes, failed environments and successful cube lifts. A failed level exits nonzero and omits performance metrics. |

`envs-N/env-I.json` records each seed, action hash, replan time, cube rise and joint displacement. Inspect the chunk counts alongside tail percentiles.
