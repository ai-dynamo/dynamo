---
name: dynamo-interconnect-check
description: Validate that a Dynamo disaggregated deployment's NIXL/UCX/NCCL interconnect is ready for RDMA/NVLink serving by inspecting manifest transport environment variables and running non-mutating in-pod fabric and NIXL tooling probes via scripts/check_interconnect.py. Use after deploy-dynamo-recipe brings a disaggregated or multi-node deployment up; do not use for recipe bring-up (deploy-dynamo-recipe), router-mode setup or changes (dynamo-router-starter), or diagnosing already-crashing or unschedulable pods (troubleshoot-dynamo).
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
KV transfer falls back to TCP or host-staged copies. Catch that with
`scripts/check_interconnect.py`, which inspects manifest transport variables and
runs fixed, non-mutating diagnostic probes inside a worker pod, before trusting
a disaggregated deployment or its benchmark numbers.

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
- For pod probes: `kubectl exec` access to a running worker pod in the target Dynamo deployment. The script uses it only to run the fixed diagnostic commands listed under Instructions.
- For manifest checks: read access to the target recipe directory (`recipes/<model>/<framework>/<mode>`) or `deploy.yaml`.
- For node-capability checks: tools such as `ibstat`, `ibv_devinfo`, `nvidia-smi`, and `lsmod` available in the worker pod image (missing tools are reported as `skipped`, which is inconclusive, never a pass).

## Safety And Non-Mutation Guardrails

- Non-mutating: this skill and `scripts/check_interconnect.py` NEVER mutate the cluster, patch manifests, or change environment variables. Manifest checks read YAML text only. Pod checks run `kubectl exec` solely for the fixed diagnostic commands listed under Instructions. No mutating `kubectl` commands (`apply`, `patch`, `edit`, `delete`, `create`, `set`) are allowed.
- Never read cluster credential files, mounted service-account token paths, or kernel process-information filesystems, and never dump a pod's or host's full process environment. Never print secrets or credentials.
- Use `scripts/check_interconnect.py` subcommands `env`, `node`, and `nixl` for all transport checks.
- If a manifest/recipe file is provided in the workspace, run `scripts/check_interconnect.py env <path>` immediately so real manifest evidence is included in the report.
- If `kubectl`, worker pods, or fabric hardware are unavailable in the current environment, stop probing the host immediately, state the exact missing probes honestly, and still emit the full Required Final Report Template with `Fast-Path Verdict: Unverified / Inconclusive`, unless captured `node` or `nixl` probe evidence already shows a warn or fail, in which case apply the Step 5 mapping.

## When To Use

- After `deploy-dynamo-recipe` deploys a **disagg** or multi-node recipe.
- Before reporting disaggregated throughput or latency numbers, so results reflect the real RDMA/NVLink transport rather than a silent fallback.
- When aggregated serving works but disaggregated serving is slow, hangs, or returns wrong output and you suspect the fabric rather than the model.

## Instructions

### 1. Audit Transport Env Vars In The Manifest

Run `scripts/check_interconnect.py env <manifest-or-recipe-dir>` on the
`deploy.yaml` or recipe directory. It reads the YAML text only (no cluster
access) and flags disagg-critical variables (`UCX_TLS`, `UCX_NET_DEVICES`,
`UCX_IB_GPU_DIRECT_RDMA`, `NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`,
`NCCL_IB_DISABLE`) that are absent. Missing variables are warnings because they
may be baked into the runtime image, so confirm runtime behavior with the
`node` and `nixl` probes. See `references/interconnect-env-vars.md` for what
each variable controls.

### 2. Probe Worker Fabric Capabilities

Run `scripts/check_interconnect.py node --namespace "${NAMESPACE}" --pod <worker-pod>`
(add `--container <name>` for multi-container pods). Through `kubectl exec` it
runs only these fixed, non-mutating diagnostics inside the pod: `ls /dev/infiniband`
(`ib-devices`), `ibv_devinfo -l` (`ibv-devinfo`), `ibstat` (`ib-link`, needs a
port in `State: Active`), `lsmod` (`gpudirect-peermem`, needs `nvidia_peermem`),
`ls /dev/gdrdrv` (`gdrcopy`), and `nvidia-smi topo -m` (`gpu-topology`, needs
`NV#` links). Any `skipped` probe means that capability was not verified
(inconclusive, never a pass).

### 3. Probe NIXL Tooling Presence

Run `scripts/check_interconnect.py nixl --namespace "${NAMESPACE}" --pod <worker-pod>`.
This checks tooling presence only: it runs `nixlbench --help`, `nixl_test --help`,
and `ls /usr/local/nixl` inside the worker pod and reports which NIXL test
binaries or install directory exist. It does not move data between pods and
does not print a transfer command. Once tooling is confirmed, a pairwise
prefill-to-decode transfer with the in-image NIXL bench tool is the follow-up
step that actually proves RDMA/NVLink reachability; it needs two scheduled GPU
pods on the fabric and flags that depend on the NIXL build.

### 4. Use Captured Probe Output When Provided

When the user supplies saved JSON from an earlier `node` or `nixl` run (for
example `node-probe-output.json`), read it as the node or NIXL evidence instead
of re-probing. Cite each check `name`, `status`, and `detail`, plus `counts` and
`fast_path_status`. Never invent probe results that were not run or provided.

### 5. Deliver Explicit Fast-Path Or Fallback Verdict

Combine the `env`, `node`, and `nixl` evidence into the Required Final Report
Template below. Map the script's `fast_path_status` as follows:

| `fast_path_status` | Fast-Path Verdict |
| --- | --- |
| `fallback-or-blocker` or `fallback-suspected` | Fallback Suspected (TCP / Staged Host Copy) |
| `inconclusive` | Unverified / Inconclusive |
| `fast-path-signals-ok` | Fast Path Confirmed only after a pairwise NIXL transfer passes; otherwise Unverified / Inconclusive |

A lone `env:disagg-transport` warn with no `node` or `nixl` evidence gives `Unverified / Inconclusive`, because the missing variables may be baked into the image. When multiple subcommand statuses exist, `node` and `nixl` evidence decides the verdict.

A probe whose `detail` is a `kubectl` or API error counts as missing cluster access, so the verdict is `Unverified / Inconclusive`.

A lone `nixl:binary` warn means NIXL tooling is absent in the image, so the verdict is `Unverified / Inconclusive` rather than `Fallback Suspected`.

A `warn` on `ib-link` (`no Active IB port`) means UCX cannot use the `rc` RDMA
transport, so KV transfer fails or hangs, or falls back to TCP when `UCX_TLS` permits it. A
`warn` on `gpudirect-peermem` means RDMA stages through host memory. Set Trust
Disagg Benchmark to No until the `node` probes pass and a pairwise NIXL transfer
succeeds.

### Workflow

Run the three subcommands in order against your own deployment:

```bash
# Fill these in for your deployment.
NAMESPACE="<dynamo-namespace>"
MANIFEST="<manifest-or-recipe-dir>"
WORKER_POD="<worker-pod>"

# 1. Static manifest audit: reads YAML text only, no cluster access.
python3 scripts/check_interconnect.py env "${MANIFEST}"

# 2. Non-mutating in-pod fabric probes: IB devices, IB link state,
#    nvidia_peermem, GDRCopy, NVLink topology.
python3 scripts/check_interconnect.py node --namespace "${NAMESPACE}" --pod "${WORKER_POD}"

# 3. NIXL tooling presence probe in the same worker pod.
python3 scripts/check_interconnect.py nixl --namespace "${NAMESPACE}" --pod "${WORKER_POD}"
```

Each subcommand prints JSON with `checks`, `counts` (`ok`, `warn`, `fail`,
`skipped`), `fast_path_status`, and `verdict`, and exits 1 only when a check
reports `fail`.

## Available Scripts

| Script | Purpose | Arguments |
| --- | --- | --- |
| `scripts/check_interconnect.py env` | Inspect NIXL/UCX/NCCL env vars in a recipe or manifest (static text only) | positional manifest or recipe path |
| `scripts/check_interconnect.py node` | Run non-mutating InfiniBand, GPUDirect RDMA, GDRCopy, and NVLink probes on a node or pod | `--namespace`, `--pod`, `--container` |
| `scripts/check_interconnect.py nixl` | Check NIXL test tooling and install presence inside a pod | `--namespace`, `--pod`, `--container` |

Through the agentskills.io `run_script()` protocol, pass the same subcommand and
flags as `args`, for example
`run_script("scripts/check_interconnect.py", args=["env", "<manifest-or-recipe-dir>"])`.

## Examples

Audit a disaggregated manifest before or after deploy with
`scripts/check_interconnect.py env <manifest-or-recipe-dir>`. A manifest that
sets `UCX_TLS` and `NCCL_IB_DISABLE` but omits `UCX_NET_DEVICES`,
`UCX_IB_GPU_DIRECT_RDMA`, `NCCL_IB_HCA`, and `NCCL_SOCKET_IFNAME` returns a
`warn` on `env:disagg-transport` and `fast_path_status: fallback-suspected`.

A captured `node` result with `ib-devices` ok, `gpu-topology` showing NVLink,
and `ib-link` warn (`no Active IB port`) means the HCA is exposed but its port
is not Active, so cross-node KV transfer fails or hangs, or falls back to TCP when `UCX_TLS` permits it. The
verdict is Fallback Suspected and Trust Disagg Benchmark is No.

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
- **Next Non-Mutating Command:** `<exact check_interconnect.py or pairwise nixlbench verification command>`
```

## Limitations

- Non-mutating probes only; does not modify cluster state. The `nixl` subcommand confirms NIXL tooling presence and does not run or print a pairwise NIXL transfer (that follow-up needs two scheduled GPU pods and the in-pod NIXL bench tool).
- `skipped` results for missing tools (`ibstat`, `nvidia-smi`, `lsmod`) or missing cluster access are `inconclusive`, never a pass.
- Env-var inspection reads static manifest text; values injected at runtime by images, initContainers, or operators must be confirmed via pod probes.
- Single-node aggregated deployments do not exercise cross-node KV transport - this skill is for disaggregated and multi-node validation.

## Troubleshooting

| Symptom | Likely cause | Next step |
| --- | --- | --- |
| `env` reports critical vars missing | Vars omitted or baked into runtime image | Run the `node` and `nixl` checks inside a worker pod to verify actual fabric readiness |
| `node` reports `ib-link` warn (`no Active IB port`) | IB port `Down` or `Polling`: cabling, subnet manager, or fabric fault; UCX cannot use `rc`, so KV fails or hangs, or falls back to TCP when `UCX_TLS` permits it | Contact cluster admin; verify `kubectl describe node` shows `nvidia.com/gpu` and IB labels |
| `nvidia_peermem` missing | GPUDirect RDMA module not loaded | Ask cluster admin to load `nvidia_peermem`; without it, NIXL falls back to host-staged copies |
| `nixl` finds no test tools | Worker image lacks the NIXL test harness | Use a NIXL-enabled image, then run the pairwise transfer follow-up |

## Benchmark

See `BENCHMARK.md` for the NVCARPS-EVAL performance report (auto-generated by the NVSkills CI pipeline). To refresh, re-run `/nvskills-ci` on an upstream PR touching this skill.

## References

- `references/interconnect-env-vars.md` - NIXL/UCX/NCCL env var catalog and IB capability checklist.
- Use `scripts/check_interconnect.py` for all manifest and in-pod checks.
