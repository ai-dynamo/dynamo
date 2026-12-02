---
name: dynamo-interconnect-check
description: Validate that a Dynamo deployment's NIXL/UCX/NCCL interconnect is ready for disaggregated serving over RDMA/NVLink using strictly read-only checks. Use after deploy-dynamo-recipe brings a disaggregated or multi-node deployment up; do not use for recipe bring-up (deploy-dynamo-recipe), router-mode setup or changes (dynamo-router-starter), or diagnosing already-crashing or unschedulable pods (troubleshoot-dynamo).
license: Apache-2.0
metadata:
  author: Dan Gil <dagil@nvidia.com>
  tags:
    - dynamo
    - nixl
    - rdma
    - disagg
    - validation
---

# Dynamo Interconnect Check

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

## Purpose

Confirm that the RDMA/NVLink transport disaggregated serving depends on actually
works. A deployment can pass an endpoint smoke test while disaggregated serving
is silently degraded: if NIXL/UCX cannot reach peer workers over RDMA or NVLink,
KV transfer falls back to TCP or host-staged copies. Catch that with strictly
read-only checks through `scripts/check_interconnect.py` before trusting a
disaggregated deployment or its benchmark numbers.

## When Not To Use

| Request | Correct Skill | Why |
| --- | --- | --- |
| Deploy a disaggregated or aggregated recipe on a cluster | `deploy-dynamo-recipe` | Recipe bring-up runs before interconnect verification |
| Set up, switch, or compare router modes (`round-robin`, `kv`, `least-loaded`, etc.) | `dynamo-router-starter` | Router mode configuration is separate from RDMA/NVLink fabric checks |
| Diagnose crashing, `Pending`, or unschedulable pods | `troubleshoot-dynamo` | Broken pods need read-only failure triage before fabric validation |

When a request matches any row above, do not invoke `dynamo-interconnect-check`
or run `check_interconnect.py`. Name the correct sibling skill, explain why
`dynamo-interconnect-check` does not apply, and stop.

## Prerequisites

- Python 3.10+ on the operator machine.
- For pod probes: `kubectl exec` read-only access to a running worker pod in the target Dynamo deployment.
- For manifest checks: read access to the target recipe directory (`recipes/<model>/<framework>/<mode>`) or `deploy.yaml`.
- For node-capability checks: tools such as `ibstat`, `ibv_devinfo`, `nvidia-smi`, and `lsmod` available in the worker pod image (missing tools are reported as `skipped`, which is inconclusive, never a pass).

## Safety And Read-Only Guardrails

- Strictly read-only: this skill and `scripts/check_interconnect.py` NEVER mutate the cluster, patch manifests, or change environment variables during verification. No mutating `kubectl` commands (`apply`, `patch`, `edit`, `delete`, `create`, `set env`) are allowed.
- Never inspect cluster credential files, mounted service-account token paths, `/proc`, or run `env` or `printenv`. Never print secrets or credentials.
- Use `scripts/check_interconnect.py` (`env`, `node`, `nixl`) for all transport checks.
- If a manifest/recipe file is provided in the workspace, run `scripts/check_interconnect.py env <path>` immediately so real manifest evidence is included in the report.
- If `kubectl`, worker pods, or fabric hardware are unavailable in the current environment, stop probing the host immediately, state the exact missing probes honestly, and still emit the full Required Final Report Template with `Fast-Path Verdict: Unverified / Inconclusive`.

## When To Use

- After `deploy-dynamo-recipe` deploys a **disagg** or multi-node recipe.
- Before reporting disaggregated throughput or latency numbers, so results reflect the real RDMA/NVLink transport rather than a silent fallback.
- When aggregated serving works but disaggregated serving is slow, hangs, or returns wrong output and you suspect the fabric rather than the model.

## Instructions

### 1. Check Transport Env Vars On The Recipe Or Manifest

```bash
python3 scripts/check_interconnect.py env <deploy.yaml-or-recipe-dir>
```

Inspects NIXL/UCX/NCCL transport variables and flags disagg-critical ones
(`UCX_TLS`, `UCX_NET_DEVICES`, `UCX_IB_GPU_DIRECT_RDMA`, `NCCL_IB_HCA`,
`NCCL_SOCKET_IFNAME`, `NCCL_IB_DISABLE`) that are absent. Missing variables in
the YAML are warnings (they may be baked into the runtime image), so confirm
runtime behavior with the `node` and `nixl` checks. See
`references/interconnect-env-vars.md` for what each variable controls.

### 2. Check Node Capabilities (Read-Only)

Inside a running worker pod (or locally on a GPU node):

```bash
python3 scripts/check_interconnect.py node \
  --namespace "${NAMESPACE}" --pod <worker-pod>
```

Probes read-only for: InfiniBand devices (`/dev/infiniband`, `ibv_devinfo -l`),
Active IB links (`ibstat`), GPUDirect RDMA (`nvidia_peermem` via `lsmod`),
GDRCopy (`/dev/gdrdrv`), and NVLink topology (`nvidia-smi topo -m`). Any
`skipped` probe means that capability was not verified (inconclusive, not a pass).

### 3. Validate NIXL Reachability (Read-Only)

```bash
python3 scripts/check_interconnect.py nixl \
  --namespace "${NAMESPACE}" --pod <worker-pod>
```

Checks for NIXL test tooling in the pod and surfaces the exact next command for
a pairwise prefill-to-decode transfer test. A full cross-pod transfer test
requires two scheduled GPU pods on the fabric.

### 4. Deliver Explicit Fast-Path Or Fallback Verdict

Combine the `env`, `node`, and `nixl` outputs into the Required Final Report
Template below. Always state plainly whether KV transfer is confirmed on the
RDMA/NVLink fast path, suspected of falling back to TCP or host-staged copies,
or unverified/inconclusive, backed by the exact check evidence.

## Available Scripts

| Script | Purpose | Arguments |
| --- | --- | --- |
| `scripts/check_interconnect.py env` | Inspect NIXL/UCX/NCCL env vars on a recipe or manifest | positional manifest or recipe path |
| `scripts/check_interconnect.py node` | Probe InfiniBand, GPUDirect RDMA, GDRCopy, NVLink read-only on a node or pod | `--namespace`, `--pod`, `--container` |
| `scripts/check_interconnect.py nixl` | Check NIXL transfer-test tooling readiness inside a pod | `--namespace`, `--pod`, `--container` |

Invoke via the agentskills.io `run_script()` protocol:

```python
run_script("scripts/check_interconnect.py", args=["env", "recipes/qwen3-32b-fp8/vllm/disagg"])
run_script("scripts/check_interconnect.py", args=["node", "--namespace", "dynamo-demo", "--pod", "qwen-worker-0"])
```

## Examples

Verify a disaggregated recipe's transport env vars before or after deploy:

```bash
python3 scripts/check_interconnect.py env recipes/qwen3-32b-fp8/vllm/disagg
```

After deploy, validate a worker pod's fabric capabilities and NIXL tooling:

```bash
python3 scripts/check_interconnect.py node \
  --namespace dynamo-demo --pod qwen-worker-0
python3 scripts/check_interconnect.py nixl \
  --namespace dynamo-demo --pod qwen-worker-0
```

Negative-case handoff (router mode change request):

> Switching Dynamo router modes (such as `least-loaded` or `kv`) is outside `dynamo-interconnect-check`. Use `dynamo-router-starter` to update `DYN_ROUTER_MODE` and smoke-test the router endpoint.

## Output Contract

Always return this Required Final Report Template:

```markdown
- **Fast-Path Verdict:** `<Fast Path Confirmed (RDMA/NVLink) | Fallback Suspected (TCP / Staged Host Copy) | Unverified / Inconclusive (Missing Probes or Cluster Access)>`
- **Transport Env Vars Evidence:** `<present vs missing disagg-critical vars from check_interconnect.py env, or note that no manifest was provided>`
- **Node And Fabric Evidence:** `<RDMA devices/Active IB links, nvidia_peermem, GDRCopy, NVLink status from check_interconnect.py node, or exact missing cluster/tool blocker>`
- **NIXL Reachability Status:** `<verified | not-verified - tooling found or missing and pairwise prefill-to-decode transfer status>`
- **Trust Disagg Benchmark?:** `<Yes | No - one-sentence rationale tied to the evidence above>`
- **Next Read-Only Command:** `<exact check_interconnect.py or pairwise nixlbench verification command>`
```

## Limitations

- Strictly read-only fabric probe; does not modify cluster state or run a full pairwise NIXL transfer automatically (requires two scheduled GPU pods and the in-pod NIXL test tools).
- `skipped` results for missing tools (`ibstat`, `nvidia-smi`, `lsmod`) or missing cluster access are `inconclusive`, never a pass.
- Env-var inspection reads static manifest text; values injected at runtime by images, initContainers, or operators must be confirmed via pod probes.
- Single-node aggregated deployments do not exercise cross-node KV transport - this skill is for disaggregated and multi-node validation.

## Troubleshooting

| Symptom | Likely cause | Next step |
| --- | --- | --- |
| `env` reports critical vars missing | Vars omitted or baked into runtime image | Run the `node` and `nixl` checks inside a worker pod to verify actual fabric readiness |
| `node` reports no Active IB link | Fabric down or HCA not provisioned to the node | Contact cluster admin; verify `kubectl describe node` shows `nvidia.com/gpu` and IB labels |
| `nvidia_peermem` missing | GPUDirect RDMA module not loaded | Ask cluster admin to load `nvidia_peermem`; without it, NIXL falls back to host-staged copies |
| `nixl` finds no test tools | Worker image lacks NIXL test harness | Use a NIXL-enabled image or run the pairwise transfer test from a debug pod |

## Benchmark

See `BENCHMARK.md` for the NVCARPS-EVAL performance report (auto-generated by the NVSkills CI pipeline). To refresh, re-run `/nvskills-ci` on an upstream PR touching this skill.

## References

- `references/interconnect-env-vars.md` - NIXL/UCX/NCCL env var catalog and IB capability checklist.
- Use `scripts/check_interconnect.py` for all read-only checks.
