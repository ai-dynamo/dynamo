---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: verl Integration
subtitle: Run the public verl-recipe Dynamo rollout backend
---

**Experimental.** verl-recipe provides an asynchronous Dynamo rollout backend with a shared frontend, vLLM workers, routing, and colocated policy updates. Use the upstream recipe as the implementation source of truth; this page covers the shortest Dynamo workflow and its support boundary.

<Warning>
The pinned snapshot and the install and launch commands below are a historical reference for `ai-dynamo[vllm]==1.4.*` with vLLM `0.26.0`.
The pinned recipe is incompatible with vLLM `0.32.0` and later because it still passes `wait_for_inflight_requests` to `AsyncLLM.pause_generation`, which vLLM removed in `0.32.0`.
</Warning>

## Integration Shape

| Concern | Current path |
|---|---|
| Training and rollout orchestration | verl and verl-recipe |
| Generation | Dynamo vLLM workers behind one shared frontend |
| Routing | Native Dynamo router in both examples. The validation script disables ThunderAgent, and the colocated V1 preset disables it by default. |
| Policy update | Recipe-owned Ray/ZMQ control with colocated CUDA IPC |
| Service discovery | Recipe-managed etcd and NATS |
| Deployment | Local or multi-node Ray processes; Kubernetes is not required |

The native router and ThunderAgent are different scheduling paths. Choose one before building the environment and do not compare their results as if only a router flag changed.

## Prerequisites

- A Linux GPU environment with `ai-dynamo[vllm]==1.4.*`, vLLM `0.26.0`, and compatible CUDA and PyTorch versions
- `git`, Python 3.12, `pip`, `etcd`, and `nats-server`
- Model and dataset paths visible on every participating node
- One GPU for validation and training, or two GPUs to compare routing policies

## Prepare the Source

The reviewed recipe snapshot is `66f0e2cc`, and its `REQUIRED_VERL.txt` selects the matching core verl commit. The core commit records an older recipe submodule, so use the installer and then set the nested recipe checkout to the same reviewed snapshot.

```bash
git clone https://github.com/verl-project/verl-recipe.git
cd verl-recipe
RECIPE_COMMIT=66f0e2ccb55d65a7be9b6bbda0d1276a909174ac
git checkout --detach "$RECIPE_COMMIT"
./install_verl.sh --recipe dynamo --method git --dest ../verl --yes

git -C ../verl/recipe checkout --detach "$RECIPE_COMMIT"
grep -Fx "COMMIT=$(git -C ../verl rev-parse HEAD)" dynamo/REQUIRED_VERL.txt
```

The recipe does not pin a complete Dynamo/vLLM image for the native-router path. Build one clean environment, record its immutable image and package versions, and keep the Dynamo and nested recipe checkouts clean during validation.

The rollout backend imports `cachetools`, `fastapi`, and `uvicorn`, which the base verl installation can omit. The V1 trainer also requires TransferQueue. Install these dependencies in the active environment and check for conflicts.

```bash
python3 -m pip install cachetools fastapi uvicorn TransferQueue==0.1.11
python3 -m pip check
```

## Run the Validation Smoke

Run the upstream validation-only smoke from the resulting verl checkout. Set the model and data paths for your environment and keep the same shell for training. Both examples use PyTorch scaled dot product attention (`sdpa`) so the trainer can run without FlashAttention 2.

```bash
cd ../verl

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=Qwen/Qwen3-0.6B
export TRAIN_FILE=/data/gsm8k/train.parquet
export TEST_FILE=/data/gsm8k/test.parquet

bash recipe/dynamo/tests/smoke/smoke_vllm_generate.sh \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa
```

The smoke starts recipe-managed etcd, NATS, a Dynamo vLLM worker, and the shared frontend. Check for validation metrics followed by `PASS: Dynamo validation smoke completed`. The validation smoke skips optimizer steps and policy updates.

## Run a Training Iteration

After the smoke passes, run two steps of Group Relative Policy Optimization (GRPO) with the [colocated V1 trainer configuration](https://github.com/verl-project/verl-recipe/blob/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo/config/dynamo_trainer_v1_colocate.yaml). The launcher samples two responses per prompt and sets the micro-batch sizes.

```bash
TOTAL_STEPS=2 bash recipe/dynamo/tests/smoke/smoke_dynamo_v1_colocate.sh \
  ++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_completion_token_ids=true \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa
```

To exercise KV-aware routing, run two single-GPU workers on the same node. Start the metrics sidecar before training so it can discover both workers. Run this block in a subshell so the sidecar stops when training exits.

```bash
(
export VERL_DYNAMO_WORKER_METRICS_DIR=/tmp/verl-dynamo/workers
mkdir -p "$VERL_DYNAMO_WORKER_METRICS_DIR"

python3 recipe/dynamo/metrics_sidecar.py \
  --endpoints-glob "$VERL_DYNAMO_WORKER_METRICS_DIR/*.endpoints" \
  --output /tmp/verl-dynamo/kv-metrics.jsonl \
  --label dynamo-kv \
  --interval 30 &
METRICS_SIDECAR_PID=$!
trap 'kill "$METRICS_SIDECAR_PID" 2>/dev/null || true' EXIT

NGPUS_PER_NODE=2 TOTAL_STEPS=2 \
  bash recipe/dynamo/tests/smoke/smoke_dynamo_v1_colocate.sh \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  ++actor_rollout_ref.rollout.engine_kwargs.dynamo.request_completion_token_ids=true \
  ++actor_rollout_ref.rollout.engine_kwargs.dynamo.router_mode=kv
)
```

Adjust model, data, and resource values for your environment. A passing run must include rollout generation, reward or advantage computation, an actor update, policy synchronization, and generation after the update.

## Verify the Run

Check three boundaries before scaling:

1. **Generation correctness:** The completion token IDs and selected log probabilities consumed by verl match in length and order. Record terminal and canceled attempts separately.
2. **Policy update:** Every intended rollout shard receives the same trainer step through the recipe's CUDA IPC path, stale KV state is handled, and post-update generation succeeds.
3. **Routing:** With ThunderAgent disabled, compare `round-robin` and `kv` using the same prompts, concurrency, cache state, and update cadence. Report useful framework output, not only request throughput.

Set `request_completion_token_ids=true` when the framework must score the exact engine tokens. Use [RL Integration Reference](integration-reference.md#preserve-token-authority) for the shared response checks and [KV-Aware Load Balancing for RL Rollouts](routing.md) for the routing experiment.

## Observe and Recover

The two-GPU example starts the provided metrics sidecar before workers come online. The sidecar rediscovers endpoint files throughout the run and writes per-worker snapshots to `/tmp/verl-dynamo/kv-metrics.jsonl`; starting it only after training leaves no live workers to scrape.

| Symptom | Check first |
|---|---|
| Frontend never becomes ready | etcd/NATS health, worker logs, port reachability, and expected registration count |
| Trainer token scores differ | Completion token IDs, logprob alignment, tokenizer/model version, and response adaptation |
| One shard remains stale | Ray actor, ZMQ bridge, CUDA rank mapping, and per-shard update acknowledgements |
| Cache reuse drops after update | Cache reset, worker wake-up, and the warm-up boundary |
| Shutdown leaves processes | Recipe watchdog and frontend, worker, NATS, then etcd teardown |

See [Profile and Simulate RL Rollouts](operations-and-simulation.md) for request tracing and [Distribute and Update Rollout Weights](weight-updates.md#verl-colocated-update) for the policy-update boundary.

## Current Limitations

- The recipe does not provide one complete native-path Dynamo/vLLM image pin.
- The documented policy update is the recipe's colocated CUDA IPC path, not public Dynamo worker discovery or ModelExpress.
- Multi-node and large-model layouts require separate topology and failure validation.
- Supported status requires an independent run with token correctness, policy refresh, post-update generation, and request, worker, and update recovery.

## Upstream Resources

- [Dynamo rollout backend](https://github.com/verl-project/verl-recipe/tree/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo)
- [Validation trainer configuration](https://github.com/verl-project/verl-recipe/blob/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo/config/dynamo_trainer.yaml)
- [Colocated V1 trainer configuration](https://github.com/verl-project/verl-recipe/blob/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo/config/dynamo_trainer_v1_colocate.yaml)
- [Required verl version](https://github.com/verl-project/verl-recipe/blob/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo/REQUIRED_VERL.txt)
- [Validation smoke](https://github.com/verl-project/verl-recipe/blob/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo/tests/smoke/smoke_vllm_generate.sh)
- [Colocated training smoke](https://github.com/verl-project/verl-recipe/blob/66f0e2ccb55d65a7be9b6bbda0d1276a909174ac/dynamo/tests/smoke/smoke_dynamo_v1_colocate.sh)
