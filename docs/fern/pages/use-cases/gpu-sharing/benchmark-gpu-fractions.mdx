---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Benchmark GPU Fractions
subtitle: Measure what sharing a GPU costs in throughput and latency, for an even split and for shares sized from latency targets
---

Sharing a GPU always costs something: each model runs on part of the GPU, and the models compete for memory bandwidth. Measure that cost with every model loaded at the same time, so each model runs next to busy neighbors, and compare the result with a dedicated-GPU baseline under the same load.

This page has two worked examples that use the same method:

- **Even split, 8× A100.** Sixteen models on eight GPUs, two per GPU, each capped at half of its GPU. This tab also shows how to run the sweep on your own cluster.
- **Sized shares, RTX PRO 6000.** Each model's share is sized from its latency targets with the procedure in [Size Model's Share of a GPU](size-model-share.mdx), and the packed GPU is compared with an even split.

Both serve `Qwen/Qwen3-4B` with a fixed input length of 2048 tokens and a fixed output length of 256 tokens. The results are pessimistic: prefix caching is off, so every request computes its full 2048-token input. Each benchmark reports:

| Metric | What it measures |
|---|---|
| tok/s per GPU | Output tokens per second, summed across every model on the GPU |
| TTFT p50 | Median time to first token, per request |
| ITL p50 | Median inter-token latency, per request |
| % of Baseline | A shared configuration's value as a percentage of the dedicated-GPU baseline in the same row |
| $/1M | Cost per one million output tokens, at a normalized price per node-hour or GPU-hour |

<Note>
These results are experimental and purely illustrative. They are not indicative of optimal performance, and your deployment or configuration may vary.
</Note>

<Tabs>
<Tab title="Even split, 8× A100">

The published run served Qwen3-4B on one 8× A100 40GB node.

| Configuration | Models | Placement | Isolation |
|---|---|---|---|
| Baseline | 8 | One model per GPU | Dedicated GPU |
| HAMi (with KAI-Scheduler) | 16 | Two models per GPU | Memory limits only; the CUDA driver time-slices the two models |
| GPU fractions | 16 | Two models per GPU | Memory limit and an MPS compute cap of half the SMs; the two models run at the same time |

In both shared configurations, each model gets half of the GPU's memory. In this run, HAMi capped memory only: both models shared all of the GPU's SMs, and the driver switched between them, so one model's work waited while the other's ran. Under GPU fractions, each model is capped at half the SMs, and both run at once. The cap limits a model's share; it does not reserve specific SMs.

### Run the Sweep

These steps reproduce the GPU fractions row. The baseline and HAMi rows have their own guides: [Deploy the Baseline Experiment](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/deploy-baseline.md) and [Deploy the KAI + HAMi Experiment](https://github.com/ai-dynamo/dynamo/blob/main/examples/gpu-sharing/docs/deploy-kai-hami.md).

You need the GPU fractions cluster from [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx), with one node of eight A100 40GB GPUs and no other GPU work on it, and a second node with 16 free CPUs and 32 GiB of memory for the load generator. Run the commands from `examples/gpu-sharing`, with `GPU_NODE` and `NAMESPACE` set as in Set Up GPU Sharing on Kubernetes.

<Steps>
<Step title="Deploy all sixteen models" id="deploy-all-sixteen-models">

```bash
NODE_NAME="$GPU_NODE" kai-gpu-fractions/gen-dgds.sh | kubectl apply -f -
kubectl get dgd -n "$NAMESPACE"   # wait until all 16 DGDs are Ready
```

Confirm that each GPU hosts exactly two workers:

```bash
for p in $(kubectl get pods -n "$NAMESPACE" -l experiment.nvidia.com/role=worker -o name); do
  kubectl exec -n "$NAMESPACE" "${p#pod/}" -- env | grep NVIDIA_VISIBLE
done | sort | uniq -c
```

Expect eight lines, each with a count of `2`.

</Step>
<Step title="Start the load generator" id="start-the-load-generator">

The frontends are reachable only from inside the cluster, so the sweep runs in a pod. Its node affinity keeps it off `$GPU_NODE`, so load generation doesn't compete with the workers for CPU:

```bash
sed "s/<gpu-node>/$GPU_NODE/" common/aiperf-client-pod.yaml | kubectl apply -f -
kubectl wait --for=condition=Ready pod/aiperf-client --timeout=300s
kubectl cp common aiperf-client:/work/common
kubectl exec aiperf-client -- bash /work/common/setup-aiperf.sh
```

</Step>
<Step title="Start the sweep" id="start-the-sweep">

Start the sweep as a detached process, so it keeps running if your `kubectl exec` session drops, then follow its log. The command first removes the completion marker from any earlier run:

```bash
kubectl exec aiperf-client -- env NAMESPACE="$NAMESPACE" bash -c \
  'cd /work && rm -f sweep.exit && setsid bash -c "ENDPOINT_MODE=dns NUM_MODELS=16 RESULTS_DIR=/work/results \
     bash common/run-sweep.sh kai-fractions-16x-sweep > sweep.log 2>&1; echo \$? > sweep.exit" \
   < /dev/null > /dev/null 2>&1 &'
kubectl exec aiperf-client -- tail -f /work/sweep.log
```

For each concurrency in `1 2 4 8 16 32`, the sweep drives all 16 models at once with AIPerf, using streaming chat requests. The sweep takes several hours.

</Step>
<Step title="Collect the results" id="collect-the-results">

The sweep is done when `/work/sweep.exit` exists, and `0` means every run succeeded:

```bash
kubectl exec aiperf-client -- cat /work/sweep.exit
kubectl cp aiperf-client:/work/results ./results
```

Results land in `results/kai-fractions-16x-sweep/c<N>/worker-NN/`, one directory per model and concurrency.

</Step>
</Steps>

To benchmark your own models, deploy them with their own shares and run the same sweep with `NUM_MODELS` and `NAME_PREFIX` set to match your DGDs, `SERVED_MODEL` set to the model name the frontends serve, and `TOKENIZER` set to its Hugging Face tokenizer, with `TOKENIZER_REVISION` to pin a revision. All five default to the Qwen3-4B setup above. The sweep loads every model at once, which is how each model's share should be measured.

### Throughput

Concurrency, `c`, is the number of requests each model has in flight. A shared GPU hosts two models, so HAMi and GPU fractions at `c=1` place the same two requests on each GPU as the baseline at `c=2`. The first column, **Requests resident/GPU**, is that shared quantity, so each row compares the three configurations under the same load on the hardware.

| Requests resident/GPU | Baseline concurrency | HAMi and Fractions concurrency | tok/s per GPU Baseline | tok/s per GPU HAMi | tok/s per GPU Fractions | HAMi % of Baseline | Fractions % of Baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1 | 227.5 | 101.1 | 144.4 | 44.5% | 63.5% |
| 4 | 4 | 2 | 429.1 | 193.0 | 259.2 | 45.0% | 60.4% |
| 8 | 8 | 4 | 671.2 | 343.9 | 456.1 | 51.2% | 68.0% |
| 16 | 16 | 8 | 929.2 | 572.0 | 722.8 | 61.6% | 77.8% |
| 32 | 32 | 16 | 1,141.8 | 831.4 | 1,003.4 | 72.8% | 87.9% |

Sharing a GPU between two distinct models always costs throughput. GPU fractions kept 60.4% to 87.9% of the baseline's throughput per GPU, and HAMi kept 44.5% to 72.8%. Capping each model's share of the SMs and memory with GPU fractions cost less than capping only memory and time-slicing the compute, as HAMi did in this run.

<details>
<summary>TTFT p50 (ms)</summary>

| Requests resident/GPU | Baseline concurrency | HAMi and Fractions concurrency | TTFT p50 Baseline (ms) | TTFT p50 HAMi (ms) | TTFT p50 Fractions (ms) | HAMi % of Baseline | Fractions % of Baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1 | 48.6 | 216 | 185 | 444.4% | 380.7% |
| 4 | 4 | 2 | 49.0 | 374 | 347 | 763.3% | 708.2% |
| 8 | 8 | 4 | 331.5 | 571 | 549 | 172.2% | 165.6% |
| 16 | 16 | 8 | 431.0 | 731 | 739 | 169.6% | 171.5% |
| 32 | 32 | 16 | 481.8 | 777 | 786 | 161.3% | 163.1% |

</details>

<details>
<summary>ITL p50 (ms)</summary>

| Requests resident/GPU | Baseline concurrency | HAMi and Fractions concurrency | ITL p50 Baseline (ms) | ITL p50 HAMi (ms) | ITL p50 Fractions (ms) | HAMi % of Baseline | Fractions % of Baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 1 | 8.61 | 19.0 | 13.2 | 220.7% | 153.3% |
| 4 | 4 | 2 | 9.13 | 19.3 | 14.1 | 211.4% | 154.4% |
| 8 | 8 | 4 | 11.00 | 21.1 | 15.4 | 191.8% | 140.0% |
| 16 | 16 | 8 | 15.56 | 25.2 | 19.3 | 162.0% | 124.0% |
| 32 | 32 | 16 | 26.20 | 35.6 | 28.9 | 135.9% | 110.3% |

</details>

### Cost per 1M Output Tokens

This table compares the cost of serving 16 models when each model receives the same traffic. Serving 16 models with one model per GPU requires leasing two 8× A100 nodes, while GPU fractions serves all 16 on one node. The baseline is extrapolated from the 8-model run by doubling its throughput. Both configurations are priced at a normalized \$1.00 per node-hour; multiply the \$/1M columns by your node-hour price to get your cost. The percentage column does not depend on the price.

Unlike the tables above, rows here are matched on concurrency per model, not requests per GPU.

| Concurrency per model | Baseline tok/s (2 nodes) | Baseline $/1M | Fractions tok/s (1 node) | Fractions $/1M | Fractions cost vs Baseline |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,782 | $0.3118 | 1,155 | $0.2405 | -22.9% |
| 2 | 3,640 | $0.1526 | 2,074 | $0.1339 | -12.2% |
| 4 | 6,866 | $0.0809 | 3,649 | $0.0761 | -5.9% |
| 8 | 10,740 | $0.0517 | 5,782 | $0.0480 | -7.1% |
| 16 | 14,868 | $0.0374 | 8,027 | $0.0346 | -7.4% |
| 32 | 18,268 | $0.0304 | 9,059 | $0.0307 | +0.8% |

$/1M is the hourly node cost divided by output tokens per hour, scaled to one million tokens. Only output tokens are counted. At light per-model load, a dedicated GPU sits mostly idle, and packing two models onto it recovers that idle capacity. At 32 concurrent requests per model, the dedicated GPUs are busy enough that the cost advantage disappears.

<details>
<summary>Node throughput at equal per-model concurrency</summary>

This table compares total node output throughput (tok/s) with every configuration at the same per-model concurrency. The shared configurations run 16 models on 8 GPUs, so each GPU carries twice as many in-flight requests as the baseline at the same `c/model`.

| c/model | Baseline (8 models) | HAMi (16 models) | HAMi % of baseline | Fractions (16 models) | Fractions % of baseline |
|---:|---:|---:|---:|---:|---:|
| 1 | 891 | 809 | 90.8% | 1,155 | 129.6% |
| 2 | 1,820 | 1,544 | 84.8% | 2,074 | 114.0% |
| 4 | 3,433 | 2,751 | 80.1% | 3,649 | 106.3% |
| 8 | 5,370 | 4,576 | 85.2% | 5,782 | 107.7% |
| 16 | 7,434 | 6,651 | 89.5% | 8,027 | 108.0% |
| 32 | 9,134 | 7,544 | 82.6% | 9,059 | 99.2% |

</details>

</Tab>
<Tab title="Sized shares, RTX PRO 6000">

The even split gives each model half of a GPU. This tab repeats the experiment on one GPU, but sizes each model's share from its latency targets with the procedure in [Size Model's Share of a GPU](size-model-share.mdx). With the same model and prompt shape, the sized packing fits five models on the GPU where the even split fits two, every model still meets its targets, and serving each model's traffic costs 60% less.

### Setup

All runs use one NVIDIA RTX PRO 6000 Blackwell Workstation Edition (188 SMs, 96 GiB) under KAI-Scheduler with GPU fractions in `sm-sharing` mode, the stack from [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx). Each model is served by one Dynamo frontend and one aggregated vLLM worker.

| Configuration | Models on the GPU | SM share per model | How the share was chosen |
|---|---:|---:|---|
| Baseline | 1 | Whole GPU | Dedicated GPU, no MPS (`nvidia.com/gpu: 1`) |
| Naive | 2 | 0.50 | Even split, as in the A100 benchmark |
| Optimal | 5 | 0.20 | Smallest share that meets the targets, from measured curves |
| Overpack | 6 | 0.15 | One model more than the optimal packing; the sizing procedure rejects this share |

Each model's memory request is its measured runtime overhead plus the KV cache its traffic needs, so memory is not the limit in any packed configuration.

### How the Shares Were Chosen

The shares come from the procedure in [Size Model's Share of a GPU](size-model-share.mdx): measure the forward-pass curves once, admit each share that passes the ITL, load, and violation checks, and take the smallest admitted share. The targets are `rps` (requests per second) = 0.1 per model, `TTFT_max` = 20 s, and `ITL_max` = 100 ms. At these targets the procedure admits share 0.20 and rejects 0.15, so it packs five models, and a sixth does not fit.

### Measured Curves

![Three line charts against SM share. Prefill pass time stays near 415 ms from share 0.10 to 0.15, drops to 269 ms at 0.20, and falls to 92 ms at 0.75. Decode step time at batch 1 and batch 8 falls from about 19 and 27 ms at 0.10 to about 8 and 13 ms at 0.75. Memory beyond the KV cache stays between 8.2 and 8.5 GiB at every share.](../../../assets/img/optimal-packing-curves.svg)

<details>
<summary>Measured curves table</summary>

| SM share | Prefill pass (ms) | Decode step, batch 1 (ms) | Decode step, batch 8 (ms) | Memory beyond KV cache (GiB) |
|---:|---:|---:|---:|---:|
| 0.10 | 416.9 | 19.4 | 26.5 | 8.16 |
| 0.12 | 417.0 | 19.6 | 26.6 | 8.16 |
| 0.15 | 414.5 | 19.2 | 28.2 | 8.16 |
| 0.20 | 268.6 | 14.6 | 21.4 | 8.21 |
| 0.25 | 203.1 | 12.6 | 16.8 | 8.26 |
| 0.30 | 202.3 | 12.6 | 18.3 | 8.26 |
| 0.35 | 162.6 | 9.3 | 15.1 | 8.32 |
| 0.40 | 144.2 | 11.3 | 16.9 | 8.32 |
| 0.50 | 126.5 | 10.1 | 14.4 | 8.43 |
| 0.60 | 107.9 | 7.5 | 13.7 | 8.48 |
| 0.75 | 91.7 | 7.7 | 12.9 | 8.54 |

</details>

Prefill time does not fall between shares 0.10 and 0.15, then drops by a third at 0.20. A share inside such a plateau buys no speed, which is why the optimal share lands on 0.20 rather than anywhere between 0.15 and 0.20.

### Why the Sixth Model Does Not Fit

Overpack's predicted worst-model TTFT p99 is 16.4 s, under the 20-second target, and its decode steps are far below 100 ms, so it can look as if it should have been admitted. It is rejected because a share must pass three checks, and share 0.15 fails one of them. A sixth model needs a share of at most 1/6, and the largest measured share that fits is 0.15.

![Three charts of the admission checks against SM share, at 0.1 req/s per model. ITL check: the predicted decode step is about 20 ms at shares 0.10 to 0.15 and 15 ms at 0.20, and the worst measured request's mean ITL is at most 31 ms, all far below the 100 ms limit. Load check: engine_load is about 0.53 at shares 0.10 to 0.15 and 0.40 at 0.20, below the limit of 1. Violation check, on a log scale: avg_first_sla_violation, the average time to the first TTFT violation, is about 39 minutes at share 0.15, below the one-hour limit, and about 13 hours at share 0.20. Shares 0.10, 0.12, and 0.15 are marked rejected; shares 0.20 and above are admitted.](../../../assets/img/optimal-packing-admission.svg)

| Check | Limit | Share 0.20 (optimal) | Share 0.15 (overpack) |
|---|---|---:|---:|
| ITL: predicted decode step | at most 100 ms | 15.0 ms, passes | 19.8 ms, passes |
| Load: `engine_load` | below 1 | 0.40, passes | 0.53, passes |
| Average time to first TTFT violation: `avg_first_sla_violation` | at least 1 hour | 13 hours, passes | 39 minutes, **fails** |

ITL and load are not what limit the packing. Every share from 0.10 up passes both. The limit is the violation check, and it is set by prefill. At share 0.15 a 2048-token prefill takes 415 ms, half again as long as the 269 ms it takes at 0.20, because prefill time does not fall between shares 0.10 and 0.15 (see [Measured Curves](#measured-curves)). Each request queued ahead adds a full prefill to a new request's TTFT, so the longer prefill both raises the load and lowers the number of queued requests that still fit within 20 seconds. Together, those cut the average time to the first TTFT violation from 13 hours to 39 minutes, below the one-hour requirement.

### Targets Under Poisson Load

Each model receives its own Poisson stream at 0.1 req/s, all models at once, for 30 minutes (60 minutes for overpack) after a 5-minute lead-in. TTFT met is the fraction of requests with TTFT at or under 20 s. Predicted values come from the same procedure that chose the shares.

![Two bar charts comparing measured and predicted TTFT for each configuration. Median-model TTFT p50: baseline 68 ms measured; naive 127 ms predicted, 94 ms measured; optimal 270 ms predicted, 254 ms measured; overpack 417 ms predicted, 371 ms measured. Worst-model TTFT p99, against a 20-second target line: baseline 0.14 s measured; naive 2.84 s predicted, 1.22 s measured; optimal 8.26 s predicted, 6.06 s measured; overpack 16.41 s predicted, 7.94 s measured.](../../../assets/img/optimal-packing-poisson-ttft.svg)

<details>
<summary>Targets under Poisson load table</summary>

| Configuration | Models | Requests | TTFT p50 | Predicted TTFT p50 | Worst model's TTFT p99 | Predicted TTFT p99 | ITL p50 | TTFT met |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1 | 180 | 68 ms | — | 138 ms | — | 7.0 ms | 100% |
| Naive | 2 | 339 | 94 ms | 127 ms | 1.22 s | 2.84 s | 7.2 ms | 100% |
| Optimal | 5 | 878 | 254 ms | 270 ms | 6.06 s | 8.26 s | 11.7 ms | 100% |
| Overpack | 6 | 2,148 | 371 ms | 417 ms | 7.94 s | 16.41 s | 15.8 ms | 100% |

</details>

The optimal packing serves 2.5 times as many models as the naive packing on the same GPU, and every request on every model met its TTFT target. For the optimal packing, the predicted TTFT median is within 6% of the measured median. In every packed configuration, the predicted p99 is above every model's measured p99.

<Note>
The packing procedure is deliberately pessimistic, and the measurements agree. In every packed configuration, each measured TTFT bar sits below the predicted bar to its left: the measured p50 is 6% to 26% under the prediction, and the worst model's measured p99 is 27% to 57% under it. No model in these runs did worse than its prediction, so a share the procedure admits can be expected to meet its targets, and the optimal packing's five models clear the 20-second target with room to spare.
</Note>

Overpack still met its TTFT target on every request, which a single run can show even for a rejected share. As described in [Why the Sixth Model Does Not Fit](#why-the-sixth-model-does-not-fit), a violation is expected about once every 39 minutes on average, but the timing is random, and the 60-minute overpack run happened to have none: no request exceeded 9 s, and the measured tail is about half the predicted tail. The procedure is conservative, so some capacity goes unused at these targets. Even so, the requirement is `avg_first_sla_violation`, the average time to a violation, not one clean run, and share 0.15 does not meet it.

### Cost per 1M Output Tokens at Fixed Traffic per Model

When each model's traffic is set by its users, not by how fast the GPU can serve it, every configuration produces the same output tokens per model. Cost then depends only on how many models share each GPU. This table prices one model's traffic at 0.1 req/s with 256 output tokens per request, or 92,160 output tokens per hour, at a normalized \$1.00 per GPU-hour. Multiply the \$/1M column by your GPU-hour price to get your cost; the percentage columns do not depend on the price.

| Configuration | Models per GPU | GPUs for 30 models | $/1M output tokens | vs Baseline | vs Naive | Meets requirements |
|---|---:|---:|---:|---:|---:|---|
| Baseline | 1 | 30 | $10.85 | — | +100% | Yes |
| Naive | 2 | 15 | $5.43 | −50% | — | Yes |
| Optimal | 5 | 6 | $2.17 | −80% | −60% | Yes |
| Overpack | 6 | 5 | $1.81 | −83% | −67% | No |

Thirty models is the smallest fleet that every configuration packs into whole GPUs. At these targets the optimal packing serves the same traffic as the naive packing on 40% of the GPUs. Overpack is cheaper still, but it does not meet the requirements, so the optimal packing is the cheapest configuration that does.

### Throughput Across Concurrency

This part repeats the A100 benchmark's closed-loop measurement on each configuration: every model holds `c` requests in flight, for `c` from 1 to 32. Each point has 90 seconds of unmeasured load (240 seconds for the first point of a configuration), then a 120-second measured window with every model loaded throughout. Throughput counts each output token that arrived inside the window.

The packed configurations keep their SM shares from the setup table, but their KV caches are enlarged to hold 32 full sequences per model, so concurrency, not KV capacity, sets the load. Overpack cannot fit that in memory and holds at most 22 sequences per model, so at `c` = 32 part of each model's requests queue in the engine.

Rows are matched on concurrency per model, as in the A100 benchmark's cost table. A packed GPU therefore carries several times the in-flight requests of the baseline GPU in the same row: at `c` = 4, the baseline GPU holds 4 requests and the optimal GPU holds 20.

![Line chart of output tokens per second per GPU as a percentage of the baseline, against concurrency per model from 1 to 32 on a log scale, with a dashed line at 100%; the region above the line is tinted green and the region below it red. Optimal and overpack start near 136% at concurrency 1 and fall below 100% at 32, to 91% and 81%. Naive starts at 128% and stays above 100%, ending at 106%.](../../../assets/img/optimal-packing-sweep-throughput.svg)

In the green region above the dashed line, a packed GPU produces more output tokens than a dedicated GPU at the same concurrency per model; in the red region below it, it produces fewer. The packed configurations lead by the widest margin at low concurrency, where a dedicated GPU is mostly idle, and the lead shrinks as concurrency rises. At 32 requests per model, the optimal and overpack packings fall below the line: once each model has enough load to keep a GPU busy on its own, splitting the GPU into smaller shares costs throughput, and packing no longer makes sense.

<details>
<summary>Throughput table</summary>

| Concurrency per model | Baseline tok/s per GPU | Naive tok/s per GPU | Optimal tok/s per GPU | Overpack tok/s per GPU | Naive % of Baseline | Optimal % of Baseline | Overpack % of Baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 138.3 | 177.7 | 188.3 | 187.8 | 128.5% | 136.1% | 135.8% |
| 2 | 256.9 | 304.7 | 346.2 | 351.7 | 118.6% | 134.7% | 136.9% |
| 4 | 466.0 | 564.4 | 586.4 | 597.7 | 121.1% | 125.8% | 128.3% |
| 8 | 781.8 | 936.7 | 905.3 | 933.4 | 119.8% | 115.8% | 119.4% |
| 16 | 1,155.4 | 1,338.8 | 1,222.7 | 1,264.5 | 115.9% | 105.8% | 109.4% |
| 32 | 1,504.7 | 1,587.3 | 1,371.1 | 1,214.0 | 105.5% | 91.1% | 80.7% |

</details>

<details>
<summary>TTFT p50 (ms)</summary>

| Concurrency per model | Baseline | Naive | Optimal | Overpack |
|---:|---:|---:|---:|---:|
| 1 | 62 | 107 | 418 | 582 |
| 2 | 104 | 125 | 464 | 670 |
| 4 | 209 | 272 | 701 | 1,007 |
| 8 | 278 | 367 | 754 | 1,076 |
| 16 | 247 | 300 | 944 | 1,160 |
| 32 | 254 | 489 | 1,888 | 7,867 |

</details>

<details>
<summary>ITL p50 (ms)</summary>

| Concurrency per model | Baseline | Naive | Optimal | Overpack |
|---:|---:|---:|---:|---:|
| 1 | 7.0 | 10.9 | 25.1 | 29.9 |
| 2 | 7.4 | 12.6 | 27.2 | 31.5 |
| 4 | 7.8 | 13.2 | 31.2 | 37.3 |
| 8 | 9.2 | 15.7 | 40.3 | 48.9 |
| 16 | 12.8 | 22.5 | 60.4 | 71.1 |
| 32 | 20.0 | 37.2 | 102.5 | 101.1 |

</details>

### Cost per 1M Output Tokens Across Concurrency

This table prices the closed-loop runs for a fleet of 30 models, each holding the same concurrency: 30 GPUs for the baseline, 15 for naive, 6 for optimal, and 5 for overpack. As above, GPUs are priced at a normalized \$1.00 per GPU-hour. Every GPU in a configuration carries the same packing, so \$/1M is the GPU-hour price divided by one GPU's output tokens per hour, scaled to one million tokens. Only output tokens are counted.

![Line chart of cost per 1M output tokens as a percentage of the baseline, against concurrency per model from 1 to 32 on a log scale, with a dashed line at 100%; the region below the line is tinted green and the region above it red. Optimal and overpack start near 74% at concurrency 1 and rise above 100% at 32, to 110% and 124%. Naive starts at 78% and stays below 100%, ending at 95%.](../../../assets/img/optimal-packing-sweep-cost.svg)

In the green region below the dashed line, a packed GPU serves each token for less than a dedicated GPU. In the red region above it, packing costs more than giving each model its own GPU.

<details>
<summary>Cost per 1M output tokens table</summary>

| Concurrency per model | Baseline $/1M | Naive $/1M | Optimal $/1M | Overpack $/1M | Naive vs Baseline | Optimal vs Baseline | Overpack vs Baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | $2.0079 | $1.5628 | $1.4749 | $1.4791 | −22.2% | −26.5% | −26.3% |
| 2 | $1.0811 | $0.9115 | $0.8025 | $0.7898 | −15.7% | −25.8% | −26.9% |
| 4 | $0.5961 | $0.4922 | $0.4737 | $0.4647 | −17.4% | −20.5% | −22.0% |
| 8 | $0.3553 | $0.2966 | $0.3068 | $0.2976 | −16.5% | −13.6% | −16.2% |
| 16 | $0.2404 | $0.2075 | $0.2272 | $0.2197 | −13.7% | −5.5% | −8.6% |
| 32 | $0.1846 | $0.1750 | $0.2026 | $0.2288 | −5.2% | +9.7% | +23.9% |

</details>

At one to four requests per model, a dedicated GPU sits mostly idle, and every packing recovers that idle capacity. The optimal and overpack packings are the cheapest there, at 20% to 27% below the baseline and within 1.4 points of each other.

<Warning>
Overpack's lower $/1M in some rows is not a saving you can take. Overpack does not meet the service requirements, and the optimal packing does. The requirements are a 20-second TTFT ceiling and a 100 ms ITL ceiling at 0.1 req/s per model, with an `avg_first_sla_violation`, the average time to the first TTFT violation, of at least one hour. At share 0.15, `avg_first_sla_violation` is about 39 minutes, so the packing procedure rejects overpack. At share 0.20 it is about 13 hours, so the procedure admits the optimal packing. Overpack appears here as the control that shows what one more model per GPU would cost, not as a packing to deploy.
</Warning>

As concurrency rises, each packed GPU fills up, and splitting it into smaller shares stops paying. At 32 requests per model the optimal packing costs 9.7% more per token than the baseline, and overpack, which is also short of KV cache, costs 23.9% more.

</Tab>
</Tabs>

## How to Read the Benchmark

Read across a row to confirm that latency meets your requirements, then use the **% of Baseline** columns to decide whether giving up that share of throughput is worth the GPUs you save.

### Latency Tradeoffs

**TTFT p50** and **ITL p50** are per-request medians. Sharing always costs latency, because each model runs on only part of the GPU. Treat these columns as a check that latency is still acceptable for your service. In the A100 benchmark, GPU fractions matches or beats HAMi on ITL in every row, and its ITL stays under 30 ms throughout.

A smaller share decodes more slowly. In the sized-shares benchmark, a model on 0.20 of the GPU had a median ITL of 25.1 ms at one request per model, compared with 7.0 ms on a whole GPU. This is by design: the sizing procedure picks the smallest share that still meets each model's latency targets, so each model is only as slow as its targets allow. In the closed-loop sweep, the optimal packing stayed under the 100 ms ITL target up to 16 requests per model, and reached it only at 32, far above the 0.1 req/s the targets were set for.

### Throughput Tradeoffs

**tok/s per GPU** is output tokens per second per GPU, summed across all models on that GPU. The absolute values depend on the model, GPU, and prompt shape, so they do not carry over to your workload.

The tables hold load equal in three ways, and each answers a different question:

- **Equal load per GPU.** The A100 throughput and latency tables compare the configurations at the same number of requests resident on each GPU. A shared GPU hosts two models, so HAMi and GPU fractions at concurrency `c` match the baseline at `2c`. Comparing rows at equal `c` instead would give the shared configurations twice the load of the baseline and make them look better than they are.
- **Equal concurrency per model.** The A100 cost table, the A100 node-throughput table, and the sized-shares closed-loop tables hold each model's in-flight requests constant, so a packed GPU carries several times the load of a dedicated one, and a model on a larger share serves more traffic. Here the configurations converge in cost as concurrency rises, because every GPU is doing as much work as it can and the packing only decides how that work is divided.
- **Equal traffic per model.** The sized-shares Poisson run and its cost table hold each model's request rate constant. This is the case the packing procedure is built for: models whose traffic is set by their users, and latency targets each model must meet. The cost advantage of a tighter packing grows with the number of models per GPU, as long as each model still meets its targets.

Choose the table that matches how your traffic arrives.

Each decode step reads the model's full weights from GPU memory, and at low load that read dominates the step time. One model serving two requests reads its weights once per step for both. Two models serving one request each read two sets of weights, which roughly doubles the memory traffic for the same output. At low load this duplication dominates, and in the A100 benchmark GPU fractions keeps about 63% of dedicated throughput.

As load rises, each step does more compute per weight read, so the duplicated reads matter less. GPU fractions climbs to about 88% of dedicated throughput at 32 requests per GPU.

### Make a Decision

Make a decision based on the **% of Baseline** columns, which answer: when you put several models on one GPU instead of giving each its own, how much of that GPU's throughput do you keep? They are the right basis for three reasons:

1. **They cancel out the setup.** Model size, GPU type, and sequence lengths shift every configuration together. A ratio against a dedicated baseline at the same load isolates the cost of sharing, which makes it the number most likely to transfer to your workload.
2. **They feed a GPU-count decision, once you hold each model's load fixed.** The percentage columns compare one GPU with one GPU at the same requests per GPU. To decide whether to pack two models onto one GPU, compare at the same requests per model instead: the shared GPU against the two dedicated GPUs the models would otherwise use. In the A100 benchmark, one shared GPU delivered 64.8% of what two dedicated GPUs delivered at one request per model, and 54.0% at 16 requests per model. In exchange, every pair of models frees a GPU, and the cost table shows when that trade pays: 22.9% cheaper per output token at one request per model, and no cheaper at 32. In that benchmark, 16 models run on 8 GPUs instead of 16.
3. **They separate how the GPU is shared from the fact that it is shared.** HAMi and GPU fractions both pay the cost of splitting a GPU. The 15 to 19 point gap between them in the A100 benchmark is the gain from limiting each model's share of compute with MPS instead of time-slicing it. Under time-slicing, one model's kernels wait behind the other's. With MPS limits, both models' kernels can run at the same time. The limit caps a model's share of SMs but does not guarantee that its kernels start immediately when its neighbor is busy.

## Next Steps

- [Size Model's Share of a GPU](size-model-share.mdx): size your own models' shares with the same procedure, and adjust them from what the sweep shows.
- [Set Up GPU Sharing on Kubernetes](set-up-gpu-sharing.mdx): deploy, resize, and troubleshoot models on GPU fractions.
- [Fault Isolation](fault-isolation.mdx): plan for faults before you run shared GPUs in production.
