---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Nemotron 3.5 Decision 8B"
subtitle: "Serve decision requests with vLLM: NVFP4 on GB300 or RTX PRO 6000, and BF16 on H100."
---

import { RecipeStyles } from "@/components/RecipeStyles";

<RecipeStyles />

Serve Nemotron 3.5 Decision 8B through NVIDIA Dynamo's `/v1/decisions` and
`/v1/systemone` [decision APIs](../../reference/api/decision-apis.md).
One single-GPU vLLM worker prepares model inputs and scores decisions.

<div className="dynamo-target-picker">
<p className="dynamo-target-picker-title">Choose your deployment target</p>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">GPU</span>
<input type="radio" id="recipe-sku-gb300" name="recipe-sku" value="gb300" defaultChecked />
<label htmlFor="recipe-sku-gb300">GB300 · NVFP4</label>
<input type="radio" id="recipe-sku-rtx6000-pro" name="recipe-sku" value="rtx6000-pro" />
<label htmlFor="recipe-sku-rtx6000-pro">RTX PRO 6000 · NVFP4</label>
<input type="radio" id="recipe-sku-h100" name="recipe-sku" value="h100" />
<label htmlFor="recipe-sku-h100">H100 · BF16</label>
</div>
<div className="dynamo-target-picker-summary" data-sku="gb300">
<span><b>GPU</b> 1x GB300</span>
<span><b>Checkpoint</b> NVIDIA-Nemotron-3.5-Decision-8B-NVFP4</span>
<span><b>Host architecture</b> arm64</span>
<span><b>Execution</b> Aggregated vLLM, packed questions, TP1</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="rtx6000-pro">
<span><b>GPU</b> 1x RTX PRO 6000 Blackwell Server Edition</span>
<span><b>Checkpoint</b> NVIDIA-Nemotron-3.5-Decision-8B-NVFP4</span>
<span><b>Host architecture</b> amd64</span>
<span><b>Execution</b> Aggregated vLLM, packed questions, TP1</span>
</div>
<div className="dynamo-target-picker-summary" data-sku="h100">
<span><b>GPU</b> 1x H100</span>
<span><b>Checkpoint</b> NVIDIA-Nemotron-3.5-Decision-8B-BF16</span>
<span><b>Host architecture</b> amd64</span>
<span><b>Execution</b> Aggregated vLLM, packed questions, TP1</span>
</div>
</div>

## Prerequisites

<div data-sku="gb300">

- One GB300 GPU.

</div>

<div data-sku="rtx6000-pro">

- One RTX PRO 6000 Blackwell Server Edition GPU.

</div>

<div data-sku="h100">

- One H100 GPU.

</div>

- A [Dynamo Kubernetes installation](../../kubernetes/getting-started/quickstart.mdx)
  supporting `nvidia.com/v1beta1` and the selected runtime version.
- Capacity for 4 CPU cores and 8Gi of memory for the frontend, and 8 CPU cores
  and 32Gi of memory for the worker. Each worker uses an 8Gi shared-memory volume
  and requests 16Gi of ephemeral storage.
- A namespace-local `shared-model-cache` PersistentVolumeClaim (PVC), accessible
  to the download Job and worker. The frontend retrieves metadata from the
  worker and does not mount the cache.
- Access to the pinned Hugging Face checkpoints. The download Job expects an
  existing `hf-token-secret` Secret containing `HF_TOKEN`. Serving components
  run offline.

## Deploy

Run commands from a checkout of the Dynamo repository. Set the target namespace:

```bash
export NAMESPACE=your-namespace
```

Reuse an existing shared cache. To provision a new cache, first set the storage
class in [model-cache.yaml](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-decision/model-cache/model-cache.yaml)
and apply it in your namespace. The 32Gi cache accommodates both pinned
checkpoints and benchmark artifacts. Skip this step if the PVC already exists.

```bash
kubectl apply -n "$NAMESPACE" \
  -f recipes/nemotron-3.5-decision/model-cache/model-cache.yaml
```

The [download Job](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-decision/model-cache/model-download.yaml)
populates both pinned checkpoint revisions:

| Precision | Hugging Face Repository | Revision |
| --- | --- | --- |
| NVFP4 | `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | `ef1a265d1bb1cf78685ef48cf249a9e3e0b28535` |
| BF16 | `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` | `23d5cfcfa6df559b92b1d4be81c7d980055f829e` |

```bash
kubectl apply -n "$NAMESPACE" \
  -f recipes/nemotron-3.5-decision/model-cache/model-download.yaml
kubectl wait -n "$NAMESPACE" --for=condition=complete \
  job/model-download --timeout=3600s
```

Select the recipe and service name for your target:

<div data-sku="gb300">

```bash
export RECIPE=recipes/nemotron-3.5-decision/vllm/agg-gb300-nvfp4/deploy.yaml
export DGD=nemotron-decision-vllm-gb300-agg
```

</div>

<div data-sku="rtx6000-pro">

```bash
export RECIPE=recipes/nemotron-3.5-decision/vllm/agg-rtx6000-pro-nvfp4/deploy.yaml
export DGD=nemotron-decision-vllm-rtx6k-agg
```

</div>

<div data-sku="h100">

```bash
export RECIPE=recipes/nemotron-3.5-decision/vllm/agg-h100-bf16/deploy.yaml
export DGD=nemotron-decision-vllm-h100-agg
```

</div>

Deploy the selected recipe:

```bash
kubectl apply -n "$NAMESPACE" -f "$RECIPE"
kubectl wait -n "$NAMESPACE" --for=condition=Ready \
  "dynamographdeployment/$DGD" --timeout=1800s
```

## Smoke Test

Forward the selected frontend service:

```bash
kubectl port-forward -n "$NAMESPACE" "svc/$DGD-frontend" 8000:8000
```

In another terminal, send a decision request:

```bash
curl --fail-with-body http://localhost:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-decision",
    "input": "A customer was charged twice and requests a refund.",
    "questions": [{
      "type": "choice",
      "name": "route",
      "instructions": "Choose the responsible team.",
      "choices": [
        {"value": "billing", "description": "Payments and refunds"},
        {"value": "technical", "description": "Software troubleshooting"}
      ]
    }]
  }'
```

Check for a successful response selecting `billing` with finite probabilities.
See the [decision API reference](../../reference/api/decision-apis.md) for the
`/v1/systemone` request format.

## Benchmark

The [AIPerf Job](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-decision/perf/perf.yaml)
uses the template endpoint to send `/v1/systemone` requests. Each request contains
one synthetic 4096-token state and **8 questions with 4 choices each**. It runs 64 warmup
requests followed by 512 measured requests at concurrency 64. Each payload
includes `read_kwargs.decision_attention_layout`, selecting packed mode by
default.

The separate [AIPerf payload template](https://github.com/ai-dynamo/dynamo/blob/main/recipes/nemotron-3.5-decision/perf/payload_q8_c4.j2)
is used only by the benchmark Job to construct HTTP requests. Model serving does
not require this file. Change its layout value to select unpacked mode without
restarting the server.

Use the benchmark settings for the selected target:

<div data-sku="gb300">

```bash
export TOKENIZER=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
export TOKENIZER_REVISION=ef1a265d1bb1cf78685ef48cf249a9e3e0b28535
```

</div>

<div data-sku="rtx6000-pro">

```bash
export TOKENIZER=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
export TOKENIZER_REVISION=ef1a265d1bb1cf78685ef48cf249a9e3e0b28535
```

</div>

<div data-sku="h100">

```bash
export TOKENIZER=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
export TOKENIZER_REVISION=23d5cfcfa6df559b92b1d4be81c7d980055f829e
```

</div>

Run the benchmark client on a separate CPU node with an image supporting that
node's architecture. It requires access to the shared cache for the tokenizer
and saved results. The download Job must cache the selected tokenizer revision
before benchmarking.

Create the benchmark ConfigMap from the template, then run the Job:

```bash
kubectl create configmap nemotron-decision-aiperf-config -n "$NAMESPACE" \
  --from-file=recipes/nemotron-3.5-decision/perf/payload_q8_c4.j2 \
  --dry-run=client -o yaml | kubectl apply -n "$NAMESPACE" -f -
kubectl set env --local -f recipes/nemotron-3.5-decision/perf/perf.yaml \
  INFERENCE_URL="http://${DGD}-frontend:8000" \
  TOKENIZER="$TOKENIZER" TOKENIZER_REVISION="$TOKENIZER_REVISION" \
  ARTIFACT_DIR="/shared-model-cache/aiperf-artifacts/nemotron-decision/$DGD/$(date -u +%Y%m%dT%H%M%SZ)" \
  -o yaml | kubectl apply -n "$NAMESPACE" -f -
kubectl wait -n "$NAMESPACE" --for=condition=complete \
  job/nemotron-decision-aiperf --timeout=2400s
kubectl logs -n "$NAMESPACE" job/nemotron-decision-aiperf
```

After editing the template, reapply the ConfigMap and recreate the benchmark Job.

Inspect the exported summary for errors before comparing runs. With eight
successful answers per request, **questions/s = successful requests/s × 8**.
The benchmark extracts choice labels for AIPerf's response parsing. Their text
length is not the model's native output-token usage. Report questions/s and
request latency for this workload. Token throughput and time to first generated
token from chat workloads are not directly comparable.

### Packed and Unpacked Questions

Both modes accept the same request containing one state and multiple questions.
vLLM processes the questions within that request. Packing does not combine
unrelated HTTP requests or enable cross-request prefix caching.

| Mode | `decision_attention_layout` | Context Processing |
| --- | --- | --- |
| Packed | `state_sees_no_questions` | Process one shared state prefix. State tokens attend only to state. Each question reads the state and its own question. |
| Unpacked | `state_sees_own_question` | Process a separate state-and-question sequence for each question. State tokens can attend to that question. |

For eight questions about a long state, packed execution avoids processing eight
copies of the state. The attention layouts differ, however, so identical scores
or accuracy are not guaranteed. Evaluate answer quality for your workload when
changing modes. The synthetic benchmark measures performance, not accuracy.

#### Serve-Level Default

All checked-in deployment recipes default to packed mode. To choose the default
for an entire deployment, set the value following the worker's `--hf-overrides`
argument in the selected `deploy.yaml`.

**Packed (default):**

```json
{"ar_mode":true,"is_causal":false,"decision_attention_layout":"state_sees_no_questions"}
```

**Unpacked:**

```json
{"ar_mode":true,"is_causal":false,"decision_attention_layout":"state_sees_own_question"}
```

Apply the updated `deploy.yaml` and wait for the worker rollout after changing
this default. To run both modes as separate deployments, give each DGD a unique
name and update the benchmark's `INFERENCE_URL` to match.

#### Per-Request Override

The release image supports an optional top-level `read_kwargs` object on both
`/v1/decisions` and `/v1/systemone`. A request's
`read_kwargs.decision_attention_layout` overrides the serve-level default for
that request only. Other requests keep their own options or the server default.
No worker restart is needed. Omitting `read_kwargs`, or sending `{}`, uses the
serve-level default.

For example, send multiple questions with explicit packed execution:

```bash
curl --fail-with-body http://localhost:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-decision",
    "input": "A customer was charged twice and requests a refund today.",
    "read_kwargs": {
      "decision_attention_layout": "state_sees_no_questions"
    },
    "questions": [
      {
        "type": "choice",
        "name": "route",
        "instructions": "Choose the responsible team.",
        "choices": [
          {"value": "billing", "description": "Payments and refunds"},
          {"value": "technical", "description": "Software troubleshooting"}
        ]
      },
      {
        "type": "predicate",
        "name": "urgent",
        "instructions": "Action is needed today."
      }
    ]
  }'
```

For unpacked execution, change only the layout value to
`state_sees_own_question`. For `/v1/systemone`, add the same `read_kwargs` object
to the System One request body using its `state` and named `questions` schema.
The worker validates the options and rejects unsupported keys or layout values.

This feature requires Dynamo request-option forwarding as well as native vLLM
support. Both are included in the release image.

To benchmark both modes against one deployment, change the layout in
`perf/payload_q8_c4.j2` between `state_sees_no_questions` (packed) and
`state_sees_own_question` (unpacked), then recreate the benchmark ConfigMap using
the command above. Keep the state, questions, concurrency, and server settings
unchanged.

Delete the completed benchmark Job before recreating it because Job specs are
immutable.

## Expected Performance

### Reference Measurements

The recipes target Dynamo’s `vllm-runtime:1.7.1-nemotron-3.5-decision-8b-post.1` image.
Each point used AIPerf `0.13.0`, one GPU,
one aggregated worker (TP1), concurrency **64**, a **4096-token state**, **8 questions with 4 choices each**
per request, **64 warmups**, and **512 measured requests**.
All 512 measured requests succeeded at every point. Batch-invariant mode and
prefix caching were disabled. Latencies cover a complete eight-question request.

<table className="dynamo-variant-table">
<thead>
<tr><th>GPU</th><th>Precision</th><th>Packing</th><th>Questions/s/GPU</th><th>Request p50 (s)</th><th>Request p99 (s)</th></tr>
</thead>
<tbody>
<tr data-highlight-sku="gb300"><td>GB300</td><td>NVFP4</td><td>Packed</td><td>239.30</td><td>2.048</td><td>3.103</td></tr>
<tr data-highlight-sku="gb300"><td>GB300</td><td>NVFP4</td><td>Unpacked</td><td>40.26</td><td>12.641</td><td>13.394</td></tr>
<tr data-highlight-sku="rtx6000-pro"><td>RTX PRO 6000</td><td>NVFP4</td><td>Packed</td><td>61.34</td><td>8.006</td><td>11.207</td></tr>
<tr data-highlight-sku="rtx6000-pro"><td>RTX PRO 6000</td><td>NVFP4</td><td>Unpacked</td><td>10.13</td><td>50.339</td><td>53.357</td></tr>
<tr data-highlight-sku="h100"><td>H100</td><td>BF16</td><td>Packed</td><td>56.68</td><td>8.818</td><td>13.136</td></tr>
<tr data-highlight-sku="h100"><td>H100</td><td>BF16</td><td>Unpacked</td><td>8.83</td><td>57.799</td><td>61.206</td></tr>
</tbody>
</table>

### Decision Index 0.3 Accuracy

The Decision Index 0.3 public suite was evaluated through Dynamo's
`/v1/systemone` API on one GB300 GPU. Each run covered all **140,178 cases** across **43 datasets**, with no request errors.
The runs used `state_sees_own_question` (unpacked), with batch-invariant mode disabled.
The checkpoint revisions below identify these reference accuracy measurements.
Packed accuracy is not reported here.

| Precision | Checkpoint Revision | Public Score |
| --- | --- | --- |
| BF16 | `9a84cf33bffc715b9b7cf2fb2004c19a0ea62507` | **70.80** |
| NVFP4 | `6570924e067f8855e55c3ac971d67403351b0ff0` | **70.32** |

## Notes

- The native worker uses `--endpoint-types none`, disables prefix caching, and
  requires `--logprobs-mode raw_logprobs`. Only aggregated execution is supported.
- The worker command uses `env -u DYN_FORWARDPASS_METRIC_PORT python3` alongside
  `--no-fpm-trace` because operator-injected forward-pass metrics otherwise select
  an incompatible scheduler. The wrapper is needed by this runtime.
- The recipes leave batch-invariant mode at the runtime default. To require it,
  set `VLLM_BATCH_INVARIANT=1` in the worker environment and requalify the deployment.

## Source

[Deployment manifests, model-cache setup, and benchmark Job](https://github.com/ai-dynamo/dynamo/tree/main/recipes/nemotron-3.5-decision)
