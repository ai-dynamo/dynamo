<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decision API CUDA qualification

## Freeze the profile

Record the full Dynamo commit, rendered runtime Dockerfile, upstream runtime image digest, built image ID, installed engine package version, GPU and driver, and full worker and native-server arguments. Use the runtime image defaults in `container/context.yaml` for that commit. Build each engine independently from the same clean source revision.

```bash
container/render.py --framework sglang --target runtime --output-short-filename
docker build --build-arg DYNAMO_COMMIT_SHA="$(git rev-parse HEAD)" -f container/rendered.Dockerfile -t decision-qualification:sglang .
cp container/rendered.Dockerfile /tmp/decision-qualification-sglang.Dockerfile
container/render.py --framework vllm --target runtime --output-short-filename
docker build --build-arg DYNAMO_COMMIT_SHA="$(git rev-parse HEAD)" -f container/rendered.Dockerfile -t decision-qualification:vllm .
cp container/rendered.Dockerfile /tmp/decision-qualification-vllm.Dockerfile
```

Use the same local `Qwen/Qwen3-0.6B` snapshot for each worker and its standalone native reference. Record the checkpoint revision and tokenizer and template hashes. For an additional profile such as vLLM with Gemma, record that model and run independently.

## Run a paired deployment

Start a Dynamo frontend with `--enable-systemone-api` and an aggregated token-input worker. Connect both through the same dedicated discovery namespace. Save the worker's advertised decision capability and the frontend model list before testing. Run a standalone engine of the same version and model beside Dynamo. Use the same model context, dtype, attention implementation, and parallel geometry in each process.

| Engine | Dynamo worker | Native reference |
| --- | --- | --- |
| SGLang | `python -m dynamo.sglang` with `--tp 1 --dp-size 1 --pp-size 1 --max-running-requests 1 --disable-overlap-schedule` | `python -m sglang.launch_server` with the same scheduling and model flags. The fixture calls native `/generate` with zero output tokens and explicit candidate IDs |
| vLLM | `python -m dynamo.vllm --systemone-serial` with `--tensor-parallel-size 1 --pipeline-parallel-size 1 --data-parallel-size 1 --max-num-seqs 1 --logprobs-mode raw_logprobs` | `python -m vllm.entrypoints.openai.api_server` with the same scheduler and raw logprob flags. The fixture calls native `/v1/completions` with one output token and explicit candidate IDs |

Run the client from an isolated environment containing `openai==3.26.0`, `typesafe-sdk==0.7.2`, `requests`, the repository pytest plugins, and a tokenizer runtime that supports the pinned model. The commands below use the external client fixtures directly. Run the wire and SDK rows plus the corresponding native row for each engine.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export DYNAMO_DECISION_TEST_MODEL=Qwen/Qwen3-0.6B
export DYNAMO_DECISION_TEST_URL=http://127.0.0.1:8000
export DYNAMO_DECISION_NATIVE_URL=http://127.0.0.1:8001
export DYNAMO_DECISION_REQUIRE_SDKS=1
export DYNAMO_DECISION_TEST_PROFILE=sglang
export DYNAMO_DECISION_TOKENIZER_PATH=/path/to/pinned/snapshot

python -m pytest --noconftest -p pytest_asyncio.plugin -p pytest_timeout -p pytest_benchmark.plugin tests/serve/test_decisions_external.py \
  -k 'wire_contract or sdk_evaluation or native_sglang_numeric_parity' \
  -o junit_family=xunit1 --junitxml=sglang-decisions.xml
```

For vLLM set `DYNAMO_DECISION_TEST_PROFILE=vllm_causal` and select `native_vllm_numeric_parity`. Verify five passes per run and retain the JUnit properties with the paired distributions and maximum absolute differences. Each test compares Dynamo with its own native engine and checks exact input and output token accounting.

## Exercise lifecycle and isolation

On each frontend set `DYN_SYSTEMONE_MAX_INFLIGHT_BRANCHES=64` and give the client the same branch limit. The tests interleave chat and decisions, verify overload and recovery following a client disconnect, and probe request-local cache isolation. To record scheduler idleness separately from frontend recovery, start the Dynamo worker with `DYN_SYSTEM_PORT=8081` and add `--enable-metrics` for SGLang. Then set `DYNAMO_DECISION_WORKER_METRICS_URL=http://127.0.0.1:8081/metrics` for the client.

```bash
export DYNAMO_DECISION_LIFECYCLE_BRANCH_LIMIT=64
python -m pytest --noconftest -p pytest_asyncio.plugin -p pytest_timeout -p pytest_benchmark.plugin tests/serve/test_decision_lifecycle_external.py \
  -o junit_family=xunit1 --junitxml=decision-lifecycle.xml
```

Record the configuration and results per checkpoint. The fixtures qualify serialized text execution with a specific native runtime. Additional checkpoint, device, topology, scheduler, or modality combinations each require their own evidence.
