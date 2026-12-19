---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Size Model's Share of a GPU
subtitle: Measure the compute and memory each model needs on one GPU with MPS, then pack the models onto GPUs
---

Under GPU fractions, each model asks for two things: a share of the GPU's compute, the streaming multiprocessors (SMs), and an amount of memory. This page sizes both on a single machine, before you set up a cluster. You run each model under CUDA Multi-Process Service (MPS) v3 by hand, with the same kind of limits the GPU fractioning agents set on Kubernetes, measure how fast it runs at each share while a neighbor keeps the rest of the GPU busy, and pick the smallest share that meets the model's latency targets. Then you check that the shares pack onto your GPUs.

It assumes you have already checked [when to share a GPU](when-to-share-a-gpu.mdx).

## Prerequisites

| Requirement | Check |
|---|---|
| A Linux machine with one NVIDIA GPU, Ampere or newer, with no other workloads on it | `nvidia-smi` |
| NVIDIA driver r615 or newer (CUDA 13.4), for MPS v3 servers and namespaces | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` prints `615.x` or newer |
| MIG disabled | `nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader` prints `Disabled` or `[N/A]` |
| Docker with the NVIDIA Container Toolkit, to run vLLM | `docker run --rm --gpus all ubuntu nvidia-smi -L` |
| Python with PyTorch, for the limit check in step 2 | `python3 -c "import torch; print(torch.cuda.is_available())"` |

<Note>
MPS comes with the NVIDIA driver, so there is nothing else to install. If driver r615 or newer is installed, MPS is installed too: the driver includes the `nvidia-cuda-mps-control` daemon and the `nvidia-cuda-mps-server` it starts.
</Note>

You don't need root. A single-user MPS daemon, its servers, its namespaces, and its clients all run as your own user.

Run every step in one shell and from one directory. Later steps reuse the `CUDA_MPS_PIPE_DIRECTORY` setting from step 1 and the `serve` function from step 3, and step 5 writes its files to the current directory.

<Steps toc={true}>
<Step title="Start MPS on one GPU" id="start-mps-on-one-gpu">

Check that the driver has the [MPS v3 interface](https://docs.nvidia.com/deploy/mps/latest/mpsv3-interface.html). The help lists the `server` and `namespace` commands; if it doesn't, the driver is older than r615:

```bash
nvidia-cuda-mps-control -p 3 -h
```

MPS v3 names GPUs by UUID. Ordinals change meaning when `CUDA_VISIBLE_DEVICES` is set, so use the UUID everywhere:

```bash
nvidia-smi --query-gpu=index,uuid,memory.total --format=csv,noheader
```

```text
0, GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d, 97887 MiB
```

Create `mps.toml` with one server for the GPU and two namespaces: `model_a` for the model you are sizing, at the share you want to measure, and `neighbor` for an engine that keeps the rest of the GPU busy. Replace the UUID with yours:

```toml
schema_version = "1.0"

[servers.gpu0]
allowed_devices          = "GPU-cc97390c-c189-71f5-1bb7-5b0af481fa0d"
pinned_memory_limit      = "8G"
active_thread_percentage = "10"

[servers.gpu0.namespaces.model_a]
pinned_memory_limit      = "24G"
active_thread_percentage = "25"

[servers.gpu0.namespaces.neighbor]
pinned_memory_limit      = "40G"
active_thread_percentage = "75"
```

- `active_thread_percentage` caps the share of the SMs a namespace's clients can use. It is a ceiling, not a reservation: two namespaces whose percentages add up to more than 100 compete for the same SMs.
- `pinned_memory_limit` caps the GPU memory a client can allocate. Sizes use binary units, so `24G` is 24 GiB.
- The `[servers.gpu0]` limits apply **only** to the server's `default` namespace, which a client gets when it connects to the server instead of a namespace. A named namespace doesn't inherit them. Set both limits on every namespace you create. GPU fractions uses the same pattern, with a low default as a safety net.

Start the control daemon with a node-local pipe directory, such as one on the `/dev/shm` tmpfs, then confirm the server and its namespaces:

```bash
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps/pipe CUDA_MPS_LOG_DIRECTORY=/dev/shm/mps/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d -p 3 -a mps.toml

nvidia-cuda-mps-control -p 3 server list
nvidia-cuda-mps-control -p 3 namespace list --server=gpu0
```

`-d` starts the daemon in the background, `-p 3` selects the v3 interface, and `-a` applies the configuration file, which is read once at startup.

```text
NAME             SERVER        SERVER STATUS  PINNED MEMORY LIMIT   ACTIVE THREAD PERCENTAGE   CLIENT PRIORITY  PIPE DIRECTORY
neighbor         gpu0          Ready          40G                   75.00                      0                /dev/shm/mps/pipe/gpu0/neighbor
model_a          gpu0          Ready          24G                   25.00                      0                /dev/shm/mps/pipe/gpu0/model_a
default          gpu0          Ready          8G                    10.00                      0                /dev/shm/mps/pipe/gpu0/default
```

Each namespace has its own pipe directory, and a client picks its namespace by connecting to that directory.

<Warning>
Check both lists after every start. Two configuration mistakes leave no MPS running, while the start command still succeeds:

- **An invalid namespace name.** Use letters, digits, and underscores. A name with a hyphen, such as `model-a`, fails to parse, and the daemon logs `Invalid namespace parameters` to `$CUDA_MPS_LOG_DIRECTORY/control.log` and exits.
- **A GPU that isn't on the machine.** A server whose `allowed_devices` names a missing GPU starts, then exits and disappears from `server list`.

A client pointed at a daemon or server that isn't running runs without MPS and without limits, and nothing reports an error.
</Warning>

</Step>
<Step title="Check the limits" id="check-the-limits">

Save this script as `check_limits.py`. It reports the SMs the process can use, and allocates memory until the cap stops it:

```python
import torch

p = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info(0)
held = []
try:
    while True:
        held.append(torch.empty(256 << 20, dtype=torch.uint8, device=0))
except torch.OutOfMemoryError:
    pass
print(f"SMs={p.multi_processor_count} reported total={total >> 20} MiB "
      f"allocatable={256 * len(held)} MiB")
```

Run it in each namespace by pointing `CUDA_MPS_PIPE_DIRECTORY` at the namespace's directory:

```bash
CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps/pipe/gpu0/model_a python3 check_limits.py
CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps/pipe/gpu0/neighbor python3 check_limits.py
```

Expect each client's SM count to be its namespace's percentage of the GPU's SMs, rounded down to a supported count: on a 188-SM GPU, 25% gives 46 and 75% gives 140. A client pointed at the server's own directory, `/dev/shm/mps/pipe/gpu0`, lands in the `default` namespace and gets 10%. Expect the allocatable memory to stop within a few hundred MiB of the namespace's limit, which is the client's own context.

The reported total is the whole GPU, not the cap. That is why an engine that sizes its memory as a fraction of the total, such as vLLM with `--gpu-memory-utilization`, needs a fraction worked out from the cap.

</Step>
<Step title="Run the model at its share, next to a busy neighbor" id="run-the-model-at-its-share">

Start the model you are sizing in `model_a`, and a second engine in `neighbor`. Each container gets the MPS directory and its namespace's pipe directory:

```bash
serve() {  # name, namespace, port, memory fraction
  docker run -d --name "$1" --gpus all --ipc=host --network=host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v /dev/shm/mps:/dev/shm/mps \
    -e CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps/pipe/gpu0/$2 \
    -v ~/.cache/huggingface:/hf -e HF_HOME=/hf \
    vllm/vllm-openai:v0.34.0 Qwen/Qwen3-4B --port "$3" \
    --max-model-len 4096 --no-enable-prefix-caching \
    --gpu-memory-utilization "$4"
}
serve model-a  model_a  8001 0.22
serve neighbor neighbor 8002 0.38
```

- **`--user`** runs vLLM as you, the user that started the MPS daemon, so the engine connects as a client of your daemon.
- **`--gpu-memory-utilization`** is a fraction of the whole GPU, so set it below the namespace's cap divided by the GPU's memory: 24 GiB ÷ 95.6 GiB is 0.25, and `0.22` leaves room for the CUDA context. The neighbor's 40 GiB cap gives 0.42, and `0.38` leaves the same room.
- **`--no-enable-prefix-caching`** makes every request compute its full input, so the measurements don't depend on what the cache happens to hold.

Each engine takes two to three minutes to start. Wait until both answer on `/v1/models`:

```bash
for port in 8001 8002; do
  until curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; do sleep 5; done
done
```

Then check that each engine runs at its namespace's share. `docker exec` inherits the container's pipe directory, so the check runs in the same namespace:

```bash
docker exec model-a  python3 -c "import torch; print(torch.cuda.get_device_properties(0).multi_processor_count)"
docker exec neighbor python3 -c "import torch; print(torch.cuda.get_device_properties(0).multi_processor_count)"
```

Expect `46` and `140` on a 188-SM GPU.

Then keep the neighbor busy for as long as you measure, so `model_a` competes for memory bandwidth, the L2 cache, and power as it will on a shared GPU:

```bash
docker run -d --name neighbor-load --network=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v ~/.cache/huggingface:/hf -e HF_HOME=/hf \
  --entrypoint vllm vllm/vllm-openai:v0.34.0 bench serve \
  --base-url http://127.0.0.1:8002 --model Qwen/Qwen3-4B \
  --dataset-name random --random-input-len 2048 --random-output-len 256 \
  --ignore-eos --max-concurrency 16 --num-prompts 100000
```

<Note>
A share measured on an idle GPU is optimistic. When several models on a GPU are busy, the GPU is more likely to reach its power limit and lower its clocks, so measure every share with the neighbor loaded.
</Note>

</Step>
<Step title="Measure each model's memory" id="measure-each-models-memory">

A model needs enough memory for three things:

- **Weights:** Qwen3-4B's weights take 8 GB in BF16.
- **Engine overhead:** the CUDA context, activations, and CUDA graphs. vLLM logs the memory it uses for each when it starts, so read them from `docker logs model-a`.
- **KV cache:** enough for the concurrency and context length the model must serve. Size it from the model's KV bytes per token, multiplied by the tokens in flight at peak. A Qwen3-4B token takes 144 KiB: 36 layers × 8 KV heads × 128 dimensions × 2, for the key and the value, × 2 bytes.

Round the total up, and record it as the model's memory request.

The rest of this page packs three distinct models onto one RTX PRO 6000: `chat-4b`, `code-4b`, and `guard-4b`. Each is a full fine-tune of Qwen3-4B with its own weights, so all three run at the speeds you measure for `model_a`, and use the same memory beyond their KV cache: 8.2 to 8.5 GiB at every share, weights included, in the [measured curves](benchmark-gpu-fractions.mdx#measured-curves). Only their KV cache differs, with the requests each serves at once:

| Model | Peak tokens in flight | Weights and overhead | KV cache | Memory request |
|---|---:|---:|---:|---:|
| `chat-4b` | 32,768 | 9.1 GB | 4.8 GB | 16 GB |
| `code-4b` | 16,384 | 9.1 GB | 2.4 GB | 12 GB |
| `guard-4b` | 4,096 | 9.1 GB | 0.6 GB | 10 GB |

</Step>
<Step title="Find each model's compute share" id="find-each-models-compute-share">

The compute share is the smallest share of the SMs at which the model still meets its latency targets at its expected traffic. Instead of load-testing one share at a time, measure how the engine's speed changes with its share once, then work out which shares meet the targets.

This method is for models with low request rates, where a request usually finishes before the next one arrives. The load check below rejects any share at which a model's requests overlap. For a model with more traffic than that, load-test candidate shares instead, as [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx) does.

1. **Measure the forward-pass curves.** For each share on a grid, such as 0.10 to 0.75 of the GPU, measure with one request in flight:
   - the time to first token (TTFT), which is close to the time of one prefill pass at your input length;
   - the inter-token latency (ITL), which is close to the time of one decode step.

   Measure `model_a` with `vllm bench serve` at your input and output lengths. Each run adds a row to `curves.csv` with the share, the median TTFT, and the median ITL:

   ```bash
   echo share,prefill_ms,itl_ms > curves.csv
   SHARE=0.25  # model_a's active thread percentage, as a fraction
   bench() {
     docker run --rm --network=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
       -v ~/.cache/huggingface:/hf -e HF_HOME=/hf -v "$PWD":/out \
       --entrypoint vllm vllm/vllm-openai:v0.34.0 bench serve \
       --base-url http://127.0.0.1:8001 --model Qwen/Qwen3-4B \
       --dataset-name random --random-input-len 2048 --random-output-len 256 \
       --ignore-eos --max-concurrency 1 --num-prompts 16 \
       --percentile-metrics ttft,itl --metric-percentiles 50 \
       --save-result --result-filename /out/bench.json
     python3 -c 'import json, sys; r = json.load(open("bench.json")); print(sys.argv[1], round(r["median_ttft_ms"], 1), round(r["median_itl_ms"], 1), sep=",")' \
       "$SHARE" >> curves.csv
   }
   bench
   ```

   To move to the next share, stop `model_a`, change its namespace, start it again, and set `SHARE` to match. The neighbor keeps running:

   ```bash
   docker rm -f model-a
   nvidia-cuda-mps-control -p 3 namespace set model_a --server=gpu0 --active-thread-percentage=20
   serve model-a model_a 8001 0.22
   SHARE=0.20
   until curl -sf http://127.0.0.1:8001/v1/models > /dev/null; do sleep 5; done
   ```

   Check the new share with `docker exec` as before: at 20%, `model_a` gets 36 SMs on a 188-SM GPU. Then run `bench` again to add the new share's row to `curves.csv`. Measure once per model and GPU type, and reuse the curves for every packing decision.
2. **Set the targets.** For each model, write down its expected request rate `rps`, in requests per second (from your historical traffic), its TTFT ceiling `TTFT_max` (your latency tolerance), and its ITL ceiling `ITL_max` (your interactivity tolerance).
3. **Admit the shares that pass three checks.** A share is admitted only when it passes all three:

   | Check | Passes when |
   |---|---|
   | ITL | The ITL with one request in flight is at most `ITL_max`. |
   | Load | The engine's load `engine_load`, the fraction of time it is busy serving `rps`, is below 1. |
   | Violation | The average time until the first request misses `TTFT_max`, `avg_first_sla_violation`, is at least one hour or your own setting. |

   The checks assume that requests arrive at random and independently, as a Poisson process with an average rate of `rps`. Run them on every share in `curves.csv` with [`size_share.py`](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/common/size_share.py), a single Python file with no dependencies. Pass `TTFT_max` in seconds and `ITL_max` in milliseconds:

   ```bash
   curl -fsSLO https://raw.githubusercontent.com/ai-dynamo/dynamo/main/examples/gpu-sharing/common/size_share.py
   python3 size_share.py --rps 0.1 --osl 256 --ttft-max 20 --itl-max 100 --curves curves.csv
   ```

   For each share, it prints the ITL, `engine_load`, `avg_first_sla_violation`, and which checks fail, then the smallest admitted share. `--avg-first-sla-violation-min` changes the one-hour requirement, in seconds.

   <details>
   <summary>How the tool computes the checks</summary>

   Where `OSL` is the output length:

   | Value | Definition |
   |---|---|
   | $$T_p$$ | The time to prefill one request: the share's `prefill_ms`. |
   | $$F_d$$ | The time of one decode step: the share's `itl_ms`. |
   | $$T_{\text{eff}}$$ | The engine time each request takes, its prefill plus its decode steps: $$T_{\text{eff}} = T_p + \text{OSL} \cdot F_d$$. Each request queued ahead of a new one delays it by $$T_{\text{eff}}$$. |
   | `engine_load` | The load: $$\texttt{engine\_load} = \texttt{rps} \cdot T_{\text{eff}}$$. Below 1, a request finishes, on average, before the next one arrives. |
   | $$l_{\max}$$ | The longest queue a new request can wait behind and still meet `TTFT_max`: $$l_{\max} = \lfloor (\text{TTFT}_{\max} - T_p) / T_{\text{eff}} \rfloor$$. If it is negative, the share fails. |
   | $$p(k)$$ | The probability that $$k$$ requests arrive during one $$T_{\text{eff}}$$: $$p(k) = \texttt{engine\_load}^k e^{-\texttt{engine\_load}} / k!$$, and $$p(k) = 0$$ for $$k < 0$$. |
   | $$Q$$ | The $$(l_{\max}+1) \times (l_{\max}+1)$$ matrix of how the queue length changes from $$j$$ to $$l$$ during one $$T_{\text{eff}}$$, in which the engine finishes one request: $$Q_{j,l} = p(l - j + 1)$$ for $$l \geq 1$$; $$Q_{0,0} = p(0) + p(1)$$, $$Q_{1,0} = p(0)$$, and $$Q_{j,0} = 0$$ for $$j \geq 2$$. A queue that grows past $$l_{\max}$$ has no column, so the rows sum to less than 1. |
   | $$\theta_1$$ | The eigenvalue of $$Q$$ with the largest absolute value. |
   | `avg_first_sla_violation` | The average time to the first TTFT violation: $$\texttt{avg\_first\_sla\_violation} = T_{\text{eff}} / (1 - \theta_1)$$. |

   The ITL a client sees includes the time to stream each token, so it is longer than the engine's own decode step. Using it makes $$T_{\text{eff}}$$ longer and the checks stricter.

   </details>

   The violation check is the one that usually decides. Every request queued ahead of a new one adds a full prefill to its TTFT, so a slower prefill both raises the load and lowers how many queued requests still fit within `TTFT_max`.
4. **Take the smallest admitted share.** The tool checks only the shares you measured, so measure every share you might assign. Look for plateaus, where a larger share is no faster.

The targets decide how many models fit. For Qwen3-4B on one RTX PRO 6000 with 2048-token inputs and 256-token outputs, at `ITL_max` = 100 ms, the procedure packs this many models per GPU:

| `rps` per model | `TTFT_max` 10 s | `TTFT_max` 20 s | `TTFT_max` 30 s |
|---:|---:|---:|---:|
| 0.02 | 10 | 10 | 10 |
| 0.05 | 5 | 10 | 10 |
| 0.10 | 2 | **5** | 10 |
| 0.20 | 1 | 2 | 4 |

At 0.1 req/s and a 20-second ceiling, it admits a share of 0.20 and rejects 0.15, so five models fit where an even split fits two. The **Sized shares** tab of [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx) measures that packing under load.

The three example models get different traffic, so their shares differ. With the [measured curves](benchmark-gpu-fractions.mdx#measured-curves) and `ITL_max` = 100 ms, the tool admits these shares:

| Model | `rps` | `TTFT_max` | Compute share | Memory request |
|---|---:|---:|---:|---:|
| `chat-4b` | 0.2 | 10 s | 0.60 | 16 GB |
| `code-4b` | 0.1 | 20 s | 0.20 | 12 GB |
| `guard-4b` | 0.05 | 10 s | 0.20 | 10 GB |

</Step>
<Step title="Pack models while both budgets hold" id="pack-models-while-both-budgets-hold">

Think of each GPU as two budgets, and pack models into it:

- **Compute:** the shares on a GPU add up to at most 1.
- **Memory:** the memory requests fit in the GPU's memory.

A model fits on a GPU only when both budgets have room. The three example models use 0.60 + 0.20 + 0.20 = 1.0 of the compute and 16 + 12 + 10 = 38 GB of the 96 GB, so they fill one GPU's compute with 58 GB of memory to spare. A fourth model needs another GPU, however small it is. Small models like these run out of compute first; larger models fill the memory budget sooner.

</Step>
<Step title="Compare with MIG profiles" id="compare-with-mig-profiles">

MIG can also put several models on one GPU, but each model gets a fixed instance, rounded up to the next profile. Compare the GPU count both ways before you commit. The [MIG user guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html) lists three instance sizes for the RTX PRO 6000 Blackwell: `1g.24gb`, `2g.48gb`, and `4g.96gb`, with a quarter, a half, and all of the GPU's SMs and memory. This comparison applies those profiles to the example models; it was not measured:

![chat-4b needs 60% of the SMs and 16 GB, code-4b 20% and 12 GB, guard-4b 20% and 10 GB. With MPS, all three fit on one GPU. With MIG, chat-4b needs more than half the SMs, so it gets the whole-GPU 4g.96gb instance, and code-4b and guard-4b need another GPU.](../../../assets/img/gpu-sharing-mig-vs-mps.svg)

| Model | Needs | GPU fractions share | Smallest MIG instance that fits |
|---|---|---|---|
| `chat-4b` | 60% of the SMs, 16 GB | 0.60, 16 GB | `4g.96gb`: the whole GPU. A `2g.48gb` has only half the SMs |
| `code-4b` | 20% of the SMs, 12 GB | 0.20, 12 GB | `1g.24gb`: 25% of the SMs, 24 GB, on a second GPU |
| `guard-4b` | 20% of the SMs, 10 GB | 0.20, 10 GB | `1g.24gb`, on the same second GPU |

With MIG, `chat-4b` takes the whole GPU, and the other two need a second GPU, which they fill only halfway. Across a cluster, rounding every model up to a profile strands capacity on every GPU.

</Step>
<Step title="Stop MPS" id="stop-mps">

```bash
docker rm -f neighbor-load model-a neighbor
nvidia-cuda-mps-control -p 3 --quit
rm -rf /dev/shm/mps
```

`--quit` stops the servers and the control daemon. Run it with the same `CUDA_MPS_PIPE_DIRECTORY` you started the daemon with.

</Step>
</Steps>

## Next Steps

- [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx): request these shares for each Dynamo worker.
- [Benchmark GPU Fractions](benchmark-gpu-fractions.mdx): measure the packed models under load, and see shares sized this way compared with an even split.
- [Fault Isolation](fault-isolation.mdx): pin each model to its own SMs with static SM partitions, so a memory fault in one model doesn't stop the others.
- [Per-GPU Compute and Memory Limits with MPS](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/mps-per-gpu-limits.md): servers that span several GPUs, and a different memory limit on each GPU with cgroups.
