# Nemotron Ultra Model Cache

## Required Model View

All Nemotron-3-Ultra profiles use the same worker path.

```text
/opt/models/patched/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4
```

The download Job uses the following Hugging Face repository.

```text
nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4
https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4
```

The DGD recipes expose the same public model ID as the served model name:

```text
nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4
```

Minimum files validated before vLLM startup:

```text
config.json
tokenizer.json
tokenizer_config.json
generation_config.json
ultra_v3_reasoning_parser.py
```

## Manifests

| Manifest | Purpose |
|---|---|
| `model-cache.yaml` | Namespace-local PVC contract for fresh namespaces. Edit `storageClassName` for the target cluster before apply. Do not apply over an existing platform-managed `shared-model-cache` PVC because PVC storage class and capacity are immutable. |
| `model-download.yaml` | No-GPU model population job. Downloads the selected revision into the exact patched model path. |
| `model-validate.yaml` | No-GPU validation job. Fails with an actionable message if the model view is missing. |

## Usage

Run these commands from this directory with `NAMESPACE` set. If the cluster provides
`shared-model-cache`, skip PVC creation. If the cache already contains the required
revision, skip the download and run validation. The validation Job checks the model
files but cannot confirm the checkpoint revision.

```bash
kubectl -n "${NAMESPACE}" apply --dry-run=server -f model-cache.yaml
kubectl -n "${NAMESPACE}" apply -f model-cache.yaml
```

The download Job defaults to `main`. To reproduce the GB300 256K benchmark, use the
checkpoint below. For other profiles, set `MODEL_REVISION` to the desired revision.
Render the Job once so the dry run and the download use the same checkpoint.

```bash
MODEL_REVISION=02462641f13d3af838b904f48195b9bb8a1e4ebc
kubectl set env --local -f model-download.yaml -o yaml \
  MODEL_REVISION="${MODEL_REVISION}" > model-download.rendered.yaml
kubectl -n "${NAMESPACE}" apply --dry-run=server -f model-download.rendered.yaml
kubectl -n "${NAMESPACE}" apply -f model-download.rendered.yaml
kubectl -n "${NAMESPACE}" wait --for=condition=Complete job/nemotron-ultra-model-download --timeout=12h
```

Validate the populated cache before deploying the workers.

```bash
kubectl -n "${NAMESPACE}" apply --dry-run=server -f model-validate.yaml
kubectl -n "${NAMESPACE}" apply -f model-validate.yaml
kubectl -n "${NAMESPACE}" wait --for=condition=Complete job/nemotron-ultra-model-validate --timeout=30m
```
