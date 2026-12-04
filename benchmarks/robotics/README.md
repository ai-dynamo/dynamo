# Benchmark Cosmos3 Edge-DROID through Dynamo

Measure how many simulated Panda robots one Dynamo frontend and one Cosmos3 Edge-DROID policy server can serve within a control deadline. The benchmark reports action-chunk latency, throughput, deadline hits, and successful cube lifts at each concurrency level. [Measured A6000 results](results/edge-droid-a6000/README.md)

For the architectural implications of these measurements, see [Robotics and physical AI serving in Dynamo](#robotics-and-physical-ai-serving-in-dynamo).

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

## Robotics and physical AI serving in Dynamo

*Architecture research, December 4, 2026.*

The strongest use case for a Dynamo robotics scheduler is a fleet sharing an edge GPU or a nearby pool of replicas. A robot can continue executing its current plan while another robot uses the GPU. The scheduling decision is how long each fresh observation can wait, which observations can run together, and which replica can return a usable plan on time. For a single robot with a dedicated GPU, optimizing the engine and overlapping inference with motion are better starting points.

The proposed design has three parts: a robot executor that reports its remaining usable actions, Dynamo admission and replica selection that understand deadlines, and a policy worker that can execute real tensor batches. Armory found simple scheduling competitive on homogeneous fleets. In one heterogeneous real-robot workload, looking ahead across batches improved physical task throughput by up to 18%, measured in bricks handled per minute. [Armory experiments](https://arxiv.org/html/2608.00337v1)

### What the current WebSocket path measures

The Dynamo frontend selects an action engine per client connection. The direct engine opens an upstream WebSocket and relays policy metadata, observations, and actions. Stock OpenPI calls the policy synchronously in its WebSocket handler, and its policy wrapper inserts a singleton batch dimension. The Cosmos RoboLab reference server constructs a one-item input and serializes inference with a lock. Four sockets can therefore have four clients waiting while the model still runs at batch size one. [Dynamo frontend](../../lib/frontend/llm/src/http/service/robot_openpi.rs) · [Direct engine](../../lib/backends/openpi/src/engine.rs) · [OpenPI server](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/serving/websocket_policy_server.py) · [OpenPI policy wrapper](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy.py) · [Cosmos RoboLab server](https://github.com/NVIDIA/cosmos-framework/blob/main/cosmos_framework/scripts/action_policy_server_robolab.py)

One RTX A6000 served Edge-DROID and a second GPU rendered the simulations. Each response held 32 actions, covering 2.13 seconds at the nominal 15 Hz. [Run configuration and traces](results/edge-droid-a6000/README.md)

| Concurrent environments | Measured chunks | Chunks/s | Client latency p50 | Client latency p95 | Within 2.13 s |
|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 1.05 | 716 ms | 718 ms | 10/10 |
| 2 | 20 | 1.37 | 1,158 ms | 1,275 ms | 20/20 |
| 4 | 40 | 1.36 | 2,638 ms | 3,423 ms | 9/40 |

Four robots consuming every predicted action continuously would need at least `4 × 15 / 32 = 1.875` chunks/s. Replanning every 16 actions would raise demand to 3.75 chunks/s. Throughput plateaued at about 1.36 chunks/s across the four-client workload. Reordering work can protect an urgent robot. Serving all four at the target cadence requires more effective capacity from batching, a faster engine, or more replicas.

Simulation pauses during inference. Comparing response latency with 2.13 seconds measures contention against a nominal full-chunk window. Measuring actual starvation requires a clock that continues consuming actions while inference is in flight. All seven episodes completed with zero lifts, so these runs also lack a successful manipulation baseline for comparing policies or scheduling changes. [Benchmark metric definitions](#read-the-report) · [Recorded outcomes](results/edge-droid-a6000/README.md)

### Which physical AI workload is being served?

| Workload | What the model computes | Consequence for serving |
|---|---|---|
| Embodied reasoning and task planning | A multimodal model interprets the scene, selects a skill or subgoal, or checks progress. Gemini Robotics ER 2 delegates motor execution to a lower-level policy. | Existing VLM preprocessing, conversation state, and prefix routing fit much of this workload. The planner can often run while the current skill executes. [Gemini Robotics ER 2](https://deepmind.google/models/gemini-robotics/embodied-reasoning/) |
| Autoregressive action generation | OpenVLA-style models and π₀-FAST generate discrete tokens that an action tokenizer converts to controls or a trajectory. | Prefill, token decoding, and within-generation KV are familiar. Measure time to the first *decodable action or chunk*. [OpenVLA](https://github.com/openvla/openvla) · [FAST](https://www.pi.website/research/fast) |
| Parallel action regression | OpenVLA-OFT can predict continuous actions across a chunk using parallel decoding. | A short forward pass and request batching can cover most engine scheduling needs. [OpenVLA-OFT](https://openvla-oft.github.io/) |
| Flow or diffusion action policies | π₀/π₀.₅ and GR00T N1.7 encode an observation and instruction, then refine a continuous trajectory over several steps. | The worker can reuse conditioning and batch independent robots. The robot needs the finished trajectory. [OpenPI model](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) · [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) |
| World-action models | Cosmos3 Edge-DROID uses video-generation machinery for action prediction. GR00T 2 jointly denoises future video and actions. DreamZero retains causal state across observed blocks. | Camera count, resolution, history, video latents, step budget, and state residency can dominate cost even when the response is a small action array. [Cosmos3 Edge-DROID](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID) · [GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/) · [DreamZero](https://github.com/dreamzero0/dreamzero/blob/main/docs/WAN22_BACKBONE.md) |
| World simulation and candidate planning | A model can predict and score several possible futures from one scene. Simulation also generates offline training and evaluation data. | Multiple samples from one observation create an internal batch. Online planning has a decision deadline. Offline generation can favor throughput and use a separate admission budget. [Cosmos Policy](https://research.nvidia.com/labs/dir/cosmos-policy/) · [vLLM-Omni multi-sample policy interface](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/openpi_api/) |

One deployment illustrates three distinct clocks. On the Unitree G1, GR00T 2 Turbo predicts 1.6 seconds of motion about once a second, taking a median of 124 ms on its onboard Jetson Thor. The SONIC whole-body controller executes at 50 Hz. A higher-level reasoner chooses the task. Dynamo can serve the planner and policy locally or remotely. The robot-side controller owns timed execution, limits, and what happens when an update misses its deadline. [GR00T 2 deployment and timings](https://research.nvidia.com/labs/gear/gr00t-2/)

### Action chunks, asynchronous execution, RTC, and fleet batching

A policy output can have shape `[B, H, D]`. Here `B` counts independent observations, `H` counts future action steps per observation, and `D` counts values per action. A separate parameter `K` counts flow or diffusion iterations. The benchmark's `[32, 8]` response represents one robot, 32 future steps, and eight values per step. [Cosmos3 Edge-DROID specifications](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID)

**Action chunking** amortizes the observation encoding across future controls. The prediction horizon is how far ahead the model predicts. The execution horizon is how much of that plan the robot uses before replanning. Using more actions reduces demand for inference while increasing the age of the observation that drives motion. Moving a stationary object into a bin and intercepting a moving object can require different execution horizons at the same control frequency. [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/diffusion_policy_2023.pdf) · [Armory](https://arxiv.org/html/2608.00337v1) · [VLALagBench](https://arxiv.org/abs/2611.03103)

**Asynchronous execution** starts the next inference while the robot follows its previous plan. Once the result arrives, starting at action zero can replay motion. Blindly skipping elapsed rows can splice incompatible trajectories, especially with relative commands or a change of approach. Handoff requires the action convention, time alignment, and actual execution cursor. [LeRobot remote execution](https://huggingface.co/docs/lerobot/v0.7.0/en/remote_inference)

**Real-time chunking (RTC)** conditions a compatible policy on the part of the old plan that the robot will execute during inference. The policy produces a continuation consistent with those committed actions. In Physical Intelligence's guided implementation, π₀.₅ took 97 ms with RTC and 76 ms without it on an RTX 4090, yet continuity improved under delay. π₀.₇ instead trained with simulated delays of up to 12 control steps. The engine should advertise its supported RTC mode and delay range. This requires cooperation from the executor and the model. [RTC method and measurements](https://www.pi.website/download/real_time_chunking.pdf) · [π₀.₇ paper](https://www.pi.website/download/pi07.pdf)

**Fleet batching** uses idle time and headroom across robots. While one robot executes its plan, two others may have compatible observations ready to run together. Their remaining buffers determine how long they can wait. A fixed batching window only describes how long the server is willing to wait.

### Measured inference batch sizes

Public single-robot examples often use B=1. The reference OpenPI wrapper makes a singleton batch. NVIDIA's GR00T N1.7 deployment benchmark uses B=1, two 256×256 cameras, a 40-action horizon, and four denoising steps. Median complete-policy latency on H100 was 101.5 ms eager, 53.4 ms compiled, and 22.9 ms with the full TensorRT pipeline, excluding RPC. Backend choice alone changed the available scheduling budget by nearly 79 ms. [OpenPI policy wrapper](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy.py) · [GR00T deployment benchmark](https://github.com/NVIDIA/Isaac-GR00T/blob/main/scripts/deployment/README.md)

Armory measured the following **milliseconds per whole batch** in its own runtime. The public measurements establish useful small-batch operating points. They do not establish an industry-wide production batch-size distribution. [Armory, Appendix A.2–A.3](https://arxiv.org/html/2608.00337v1)

| Policy and GPU | B=1 | B=2 | B=3 | B=4 | B=5 |
|---|---:|---:|---:|---:|---:|
| π₀.₅ on L40S | 73.0 | 109.8 | 142.4 | 177.5 | 211.1 |
| π₀.₅ on H100 | 42.3 | 56.0 | 66.1 | 79.3 | 87.2 |
| GR00T N1.7 on L40S | 71.8 | 76.5 | 83.5 | 91.8 | 100.9 |

On L40S the two models have nearly identical singleton latency. Serving four robots together adds 20 ms for GR00T and 105 ms for π₀.₅. With 120 ms of GPU budget left, GR00T B=4 fits the measured times. For π₀.₅, even B=3 exceeds that budget. A scheduler needs a service-time curve indexed by model, execution settings, hardware, and batch size.

SGLang's native π₀.₅ integration already provides dynamic batching, CUDA graph execution, an exact-prefix cache, and an OpenPI-compatible endpoint. Its integration report measured a one-GPU B=4 batch at about 130 ms with graphs enabled. Dividing by four gives 32.55 ms of amortized service cost. Each robot still waits for the batch to finish, plus queue and transport time. [SGLang implementation and measurements](https://github.com/sgl-project/sglang/pull/30633)

### Compute, memory, and transport bottlenecks

In one RTX 4090 π₀.₅ trace, image encoding took 18 ms, VLM prefill 44 ms, and five vanilla denoising steps 14 ms in total. Guided RTC increased those same five steps to 35 ms. The full mobile-robot path averaged 139 ms, including about 21 ms of network time and 11 ms of robot-side image resize. Those two costs alone exceed one 50 Hz control tick. [PI breakdown, Appendix A.3](https://www.pi.website/download/real_time_chunking.pdf)

| Stage | What can limit it | What to measure or optimize |
|---|---|---|
| Camera capture, resize, encode, upload | CPU, copies, network bandwidth, jitter | Timestamp at capture and record payload size, preprocessing, upload, and decode. Compare local and remote execution at the tail. |
| Vision encoder and VLM prefix | Hundreds of image/text tokens create relatively large GEMMs. Some backbone kernels already use compute efficiently at B=1. | Measure the effect of resolution, number of views, and whole-model batching on individual latency. |
| Flow action expert | Short sequences create small kernels. Repeated weight reads, memory bandwidth, and launch overhead can dominate at B=1. | Try small batches and graph capture. One H100 study measured only 1.15–1.33× action-expert latency going from B=1 to B=4. |
| Joint video/action generation | Latent size, history, guidance, and denoising steps can change the work substantially. | Profile the actual checkpoint, input processing, and sampler. Eight output values per action reveal little about internal work. |

The stage observations come from profiling π₀.₅, GR00T N1.7, and VLA-Adapter on H100 and RTX 4090. Memory *capacity* also matters independently of bandwidth. Weights, episode state, request-local KV, denoising workspaces, compiled graphs, and activations compete for device memory. Advertise both available execution capacity and room for resident state. Cosmos3 Edge-DROID publishes separate workloads for 16- and 32-action chunks with different processing buckets and denoising schedules. [Multi-client VLA profiling study](https://arxiv.org/html/2611.26944v1) · [Cosmos3 performance configurations](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID)

### State and KV-cache ownership

| Lifetime | Example | Serving implication |
|---|---|---|
| One inference | OpenPI computes image/language prefix KV once and reuses it at each denoising step. The noisy trajectory and integration timestep also persist between steps. | Keep these tensors on the worker until completion. Other robots generally cannot use them. [OpenPI sampling code](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) |
| Repeated identical input | Candidate search from one scene or repeated questions about one immutable video. | Cache exact valid representations. Route for locality when saved work outweighs the queue or transfer cost. [SGLang prefix cache](https://github.com/sgl-project/sglang/pull/30633) |
| History carried by each request | The observation includes recent frames, proprioception, prior actions, or a semantic summary. PI's MEM combines short video history with longer language memory. | A task can require memory while each worker call remains independent. A compatible replica can serve a complete request. [Embodied memory paper](https://www.pi.website/download/Mem.pdf) |
| Model state across ticks | DreamZero retains causal video KV over previous blocks and a position cursor, `current_start_frame`. | Order requests by episode and route to the state owner. Failover requires reset, replay, or explicit restoration. [DreamZero cache and cursor](https://github.com/dreamzero0/dreamzero/blob/main/docs/WAN22_BACKBONE.md) |
| Committed and executed motion | The accepted chunk, which controls actually ran, and which controls will run before the next plan arrives. | The robot executor owns this record. Return the cursor, usable buffer, and RTC prefix when requesting a new plan. [LeRobot remote execution](https://huggingface.co/docs/lerobot/v0.7.0/en/remote_inference) |

In the reference π₀ implementation, images and language attend to one another in the prefix. A new camera frame can change the contextualized language KV even when the instruction string is identical. Tokenized instructions and independently computed embeddings of identical inputs may still be reusable. Reusing tokens from visually *similar* frames introduces an approximation that needs task-quality validation. [OpenPI prefix attention](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) · [VLA-Cache](https://arxiv.org/abs/2502.02175)

Dynamo's Cosmos3 Nano Reasoner recipe illustrates the opposite case. It asks repeated questions about immutable videos. At concurrency 16, session affinity delivered 82% more requests/s than round robin in that benchmark by retaining useful video processing and prefix locality. An Edge-DROID worker receives fresh wrist-camera observations. Measure exact cross-tick hits and saved milliseconds before investing in distributed KV for that path. [Cosmos3 Reasoner routing results](../../recipes/cosmos3-nano-reasoner/perf/README.md)

### Proposed Dynamo architecture

```mermaid
flowchart LR
    C["Cameras and robot state"] --> E["Robot executor<br/>capture time, buffer, execution cursor"]
    E -->|"Observation, episode, remaining budget"| F["Dynamo frontend<br/>OpenPI session"]
    F --> R["Admission and replica selection<br/>deadline, locality, predicted finish"]
    R --> W["Policy worker<br/>compatible batches, inference, local state"]
    W -->|"Chunk, observation ID, action timebase"| E
    E --> L["Local controller<br/>timed execution and fallback"]
    W -. "Queue time, batch cost, state residency" .-> R
```

Start with a logical scheduling layer. With one GPU, the deadline-aware queue belongs beside the model, where it can dispatch a batch immediately. With multiple workers or frontends, Dynamo can coordinate placement using worker feedback. When SGLang or vLLM-Omni already owns batch formation, pass it the available budget and assign intentional batching delay to one component. [SGLang action serving](https://github.com/sgl-project/sglang/pull/30633) · [vLLM-Omni policy contract](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/openpi_api/)

1. **Negotiate policy capabilities and timing.** At setup, advertise checkpoint and action-schema versions, control rate, horizon, supported batch shapes, RTC mode, and whether episode state travels in each request, can be rebuilt, or lives on one worker. Include episode epoch, sequence number, capture time, remaining usable actions, and response budget with each observation. Identify the observation and covered action indices in each response. Across clock domains, use synchronized timestamps with known uncertainty or explicit relative budgets with transport allowance. Legacy clients can use the existing opaque relay.
2. **Select the replica by predicted finish time.** Round robin is a baseline for equivalent stateless replicas. For least-loaded routing, estimate queued GPU milliseconds and current non-preemptible work. Ten connected robots executing chunks may create less demand than one robot replanning rapidly. Use hard affinity for required worker-resident state and soft affinity for rebuildable context when the saved time exceeds the queue penalty. Account for network latency as well as worker time.
3. **Dispatch deadline-feasible batches.** Prioritize requests with the least remaining slack. Grow a batch while the predicted finish time meets its members' deadlines. Check model and adapter compatibility, camera and history shapes, sampler and step budget, and RTC mode. Dispatch a singleton when waiting offers no benefit. Bound outstanding work per robot. Supersede an old observation only when the policy's history contract permits it. Report infeasible requests promptly so the executor can apply its configured local behavior.

For example, eight usable actions at 50 Hz give a robot 160 ms at capture. If upload and preprocessing take 25 ms and return, application, and jitter allowance consume another 25 ms, queueing plus inference have 110 ms. Using the L40S measurements above, GR00T B=4 leaves about 18 ms for queueing. π₀.₅ B=2 leaves virtually none. Use calibrated tail estimates in deployment, and apply an earlier deadline if the task requires a fresher observation before the buffer empties. [Armory latency measurements](https://arxiv.org/html/2608.00337v1)

Two engine extensions are worth testing when profiles justify them:

- **Stage-specific batching.** Encode observations and batch action heads separately when the stages have different scaling curves. Measure the interface bytes first. π₀.₅ passes full prefix KV while other models expose more compact conditioning. A logical stage boundary on one GPU can be useful. Cross-GPU execution adds transfer costs. Robion studies stage scheduling directly, and separate profiling found modest gains from straightforward stage co-execution on some model/GPU pairs. [Robion](https://arxiv.org/abs/2609.12075) · [Stage profiling](https://arxiv.org/html/2611.26944v1)
- **Continuous batching across denoising steps.** Heterogeneous remaining work can cause head-of-line blocking if every batch runs to completion. A resumable backend can regroup requests at completion boundaries while retaining each request's conditioning, latent, and integration position on device. RONDO tested this with π₀.₅ on eight Ascend 910C NPUs in closed-loop simulation. A homogeneous four-step Cosmos workload on one NVIDIA GPU needs its own evaluation. [RONDO](https://arxiv.org/html/2612.00673v1)

### Experiments that decide what to build

Start with π₀.₅ on a batch-capable engine to test whether robot-aware scheduling adds value beyond existing batching. Repeat with Cosmos3 Edge-DROID to expose model-specific bottlenecks in the path this benchmark already exercises.

| Experiment | Comparison | Decision |
|---|---|---|
| Engine in isolation | Fix checkpoint, GPU, precision, views, resolution, horizon, step count, and seeds. Sweep actual tensor B=1, 2, 3, 4, 8 where supported. Record warm p50/p95/p99, peak memory, and stage times. Compare direct engine and Dynamo relay. | How much batch headroom exists? How much does model execution, preprocessing, transport, or serialization cost? |
| Wall-clock-paced robot | Let physics and action consumption continue during inference. Compare synchronous execution, asynchronous execution, and supported RTC on a task with repeatable singleton success. | How much delay and observation staleness can the task tolerate? |
| Scheduling on identical engines | Compare singleton FIFO, ordinary dynamic batching, routing by predicted remaining work, and buffer/deadline-aware admission and batching. Run homogeneous and mixed replan cadences with both staggered and synchronized clients. | Does robot feedback improve fleet outcomes beyond a good batcher and load balancer? |
| Episode and worker failures | Reset mid-inference, delay a response past the next observation, disconnect, and lose a replica. Exercise both request-carried and worker-resident state. | Can the executor reject an old plan? Can Dynamo reconstruct or explicitly restart an episode with correct state? |

Use **successful tasks per GPU-hour at an agreed per-robot freshness and starvation target** as the headline metric. Record capture-to-first-applied-action latency, age of later actions, total buffer-empty time, longest underrun, per-robot deadline misses, actual batch sizes, stale results discarded, and per-stage timings. Chunks/s explains capacity. The execution metrics explain whether that capacity produced useful motion. [VLALagBench](https://arxiv.org/abs/2611.03103) · [Armory](https://arxiv.org/html/2608.00337v1)

The proposed build order is a paced executor and benchmark, a batch-capable worker, and deadline-aware scheduling across robots. Evaluate distributed KV when measurable cross-call reuse appears, stage disaggregation when a stage imbalance justifies transfer, and denoising-step scheduling when heterogeneous work causes head-of-line blocking.
