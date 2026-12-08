---
name: dynamo-profile-with-nsight-operator
description: >-
  Use to profile, trace, or run Nsight Systems (nsys) on a Dynamo frontend, router, or worker on Kubernetes.
  Inspect pod labels with kubectl, configure and unconfigure Nsight Operator profiling with nsight_operator_dynamo.py
  or manage a per-test profile config, check recreated pods and gateway readiness, capture timed nsys windows with
  nsight_operator.py, and poll, download, and verify reports for every expected pod. Use dynamo-deploy-recipe for
  bring-up and dynamo-troubleshoot for failed deployments.
license: Apache-2.0
metadata:
  author: NVIDIA Dynamo Team <dynamo@nvidia.com>
  tags:
    - dynamo
    - kubernetes
    - profiling
    - nsight-systems
---

# Profile with Nsight Operator

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## Purpose

Profile the Dynamo components a user names with `nsys`, in one capture window, and prove that every expected pod
produced a report. Nsight Operator adds `nsys` to selected pods when they are created; this skill chooses the
selectors, configures profiling with Nsight's Dynamo helper or its own profile config, runs the window with Nsight's
CLI, and checks completeness. It does not wrap or replace `nsight_operator_dynamo.py` or `nsight_operator.py`.

Read `docs/fern/pages/kubernetes/operations/nsight-operator-profiling.mdx` when available for the full label table,
settings, and pitfalls. For catalog installs outside the repository, use
https://docs.nvidia.com/dynamo/latest/kubernetes/operations/nsight-operator-profiling. For an offline plan, use the supplied DGD and
pod-label evidence, write the commands for later execution, and mark live readiness, capture, and reports as unverified.

## Prerequisites

- Nsight Operator 26.3 or newer, installed by a cluster admin, and a test namespace with a coordinator and a gateway
  (auto-provisioned or created by the namespace admin). For S3 reports, a `NsightCloudStorageConfig` in the namespace.
  Older operators use other profile-config field names and a CLI without timed windows; ask the user to upgrade.
- `kubectl` rights in the namespace to create `NsightOperatorProfileConfig` and `DynamoGraphDeployment` objects, list
  pods, and port-forward.
- `nsight_operator.py`, and `nsight_operator_dynamo.py` for the helper path, from the NGC "Nsight Operator Resources"
  of the same release as the operator. The helper writes that release's profile-config field names.
- Never print, copy, or log secrets. `autoconfigure` writes the gateway's storage key to `~/.nsight-cloud.conf`;
  where the user allows it, use `configure` and read reports with the user's own credentials instead.

## Required Inputs

- Kube context and namespace.
- DGD name. Use a test DGD; ask before applying, editing, or restarting any DGD.
- The components to record, for example `frontend` or `decode`. Ask if they are not given.
- Warm-up delay and window length. Keep the window at 300 seconds or less.
- The storage config name for S3, or in-cluster storage.

## Instructions

### 1. Preflight

- Pin `--context` and `-n` on every `kubectl` call, as the commands below do, and bound every wait with a timeout.
- `nsight_operator_dynamo.py` and `nsight_operator.py` have no `--context` option; they use the active Kubernetes client
  context. Before each call to either script, check that `kubectl config current-context` prints `<context>`. If it
  does not, stop and ask the user: do not switch the shared client context on your own. With the user's approval,
  run the scripts with an isolated client configuration file whose current context is `<context>`.
- Check that the operator is 26.3 or newer:
  `kubectl --context <context> -n <namespace> explain nsightoperatorprofileconfig.spec.injectionRules.podObjectSelector`
  must succeed, and `python3 nsight_operator.py profiler-start --help` must list `--delay` and `--duration`. If either
  fails, stop and ask the user to upgrade Nsight Operator and use the matching CLI.
- Check the real labels of the DGD's pods, when they exist, before choosing a path in step 2:
  `kubectl --context <context> -n <namespace> get pods -l nvidia.com/dynamo-graph-deployment-name=<dgd> --show-labels`.
  Component types are lowercase; `Frontend` is a component name, not a type. If the workers carry
  `nvidia.com/dynamo-sub-component-type` with type `worker`, use your own profile config (2b): the helper cannot select
  only prefill or only decode workers on those pods.
- Point the CLI at this namespace's gateway: the CLI reads the gateway from `~/.nsight-cloud.conf`, not from the kube
  context. If the namespace already has an Nsight gateway
  (`kubectl --context <context> -n <namespace> get nsightgateways`), run
  `python3 nsight_operator.py autoconfigure -n <namespace>`, or `configure` where the user keeps the storage key off
  this machine, and check that the next `status` succeeds. Otherwise the gateway appears when the first profiled pod is
  admitted; configure the CLI then, in step 4, before the first `status`.
- List existing profile configs in the namespace. Do not reuse or overwrite another test's config, tool-config, or rule
  names. `dynamo-profile-config` belongs to Nsight's helper; never write it by hand.
- If the CLI is configured, run `python3 nsight_operator.py --tag <tag> status` to see whether the tag already holds
  a session. A tag holds one
  session at a time. `<tag>` is `default` on the helper path and the DGD name on the own-config path.

### 2. Configure Profiling

Choose one path and tell the user which one and why.

#### 2a. Nsight's Dynamo Helper

Use the helper when the operator runs with auto-provisioning, in-cluster storage is enough, and no one else profiles in
the namespace with the helper. Its `configure` command applies one profile config named `dynamo-profile-config`, with
a coordinator tool config, on the `default` tag. A second `configure` in the same namespace replaces it.

`python3 nsight_operator_dynamo.py -n <namespace> configure --deployment-name <dgd> --components <types> --nsys-profile-args "-t cuda,nvtx,osrt --cuda-graph-trace=node --python-sampling=true"`

- `-n` goes before the subcommand.
- Pass lowercase component types, such as `frontend`, `worker`, `prefill`, or `decode`. The helper compares them with
  `nvidia.com/dynamo-component-type`, so `Frontend` or `Backend` selects no pod.
- Always pass `--deployment-name`. Without it the helper selects every Dynamo pod in the namespace. It matches pods
  whose name contains the string, so check that no other DGD's name contains it.
- Always pass `--nsys-profile-args`. The default adds `--pytorch=autograd-nvtx`. Keep `--cuda-graph-trace=node`:
  without it, kernels launched by CUDA graphs produce no kernel rows, and step 6 would report the capture as incomplete.
- Never pass `--gpu-metrics`; it applies a DaemonSet whose pods run privileged. Never run the helper's `install` or
  `uninstall`; they install or remove the operator for the whole cluster, which is the cluster admin's job.
- Read the profile config the helper prints, then continue at step 3 with `<tag>` = `default`.

#### 2b. Your Own Profile Config

Use your own config for S3 reports, a tag per DGD, process patterns per component, or when the helper's config would
collide with someone else's. Use the Nsight Operator 26.3 profile-config fields shown here for one vLLM decode rule.

```yaml
apiVersion: nvidia.com/v1
kind: NsightOperatorProfileConfig
metadata:
  name: nsys-my-dgd-test
  namespace: my-namespace
spec:
  nsightToolConfigs:
    - name: my-dgd-test-gpu
      nsightToolArgs: "-t cuda,nvtx,osrt --cuda-graph-trace=node --python-sampling=true"
  injectionRules:
    - name: my-dgd-test-decode
      nsightToolConfigRef: my-dgd-test-gpu
      nsightTags: [my-dgd]
      podObjectSelector:
        matchLabels:
          nvidia.com/dynamo-graph-deployment-name: my-dgd
          nvidia.com/dynamo-component-type: decode
      processIncludePatterns: ['^(.*/)?python(3([.][0-9]+)?)? -m dynamo[.]vllm( .*)?$']
```

- Add one rule per requested component. Select on `nvidia.com/dynamo-graph-deployment-name: <dgd>` plus the component
  label from the page's table that the observed labels support:
  - a component type, for example `nvidia.com/dynamo-component-type: decode`. It matches every component of that type.
  - `nvidia.com/dynamo-sub-component-type: prefill` or `decode` for workers that kept type `worker` across an operator
    upgrade.
  - `nvidia.com/dynamo-component: <component name>`, with the name's case kept, to select one named component when
    several share a type, or a component without a type, such as a standalone router.
- To record only decode workers, write only the decode rule.
- For S3, add `cloudStorageConfigRef` to each rule. Omit it for in-cluster storage.
- Put the same literal tag, the DGD name, on every rule. Use per-test names for the config, the tool configs, and the
  rules.
- Write process patterns with `[.]`, never a backslash.
- The built-in KV router runs in the frontend. For a CPU-only frontend capture, match the `frontend` type, use
  `dynamo[.]frontend` in the process pattern, and use `-t nvtx,osrt --python-sampling=true`. Set `DYN_ENABLE_RUST_NVTX=1`
  on Dynamo 1.6.x or `DYN_NVTX=1` on 1.7.0 and newer before pod creation. The image needs the Rust `nvtx` build feature.
- Leave out `--pytorch=autograd-nvtx`, `--gpu-metrics`, and `--trace-fork-before-exec`.
- Validate with `kubectl --context <context> -n <namespace> apply --dry-run=server -f <file>`, then apply it with
  `kubectl --context <context> -n <namespace> apply -f <file>`. Use the DGD name as `<tag>` in later steps.

### 3. Get Fresh Pods

Only pods created after the config exists are profiled.

- New DGD: apply the config first, then hand the DGD to `dynamo-deploy-recipe` (ask before applying it).
- Running DGD: ask before restarting its pods. Restarting GPU workers can stall on a full cluster.
- Wait until every selected pod is Ready. The first profiled pod in a namespace can wait while Nsight's services start.

### 4. Confirm Injection

- Derive the expected pods from the DGD and the selectors
  (`kubectl --context <context> -n <namespace> get pods -l ...`), never from the agents that happened to register.
- If auto-provisioning is bringing up the namespace's first gateway, poll `get nsightgateways` as in step 1 for a
  bounded 300 s wait. If no gateway appears within 300 s, stop, remove the helper config with `unconfigure` (or, if you
  need it for debugging, note that `dynamo-profile-config` stays applied and must be removed afterward), and report.
  Once the gateway appears, configure
  the CLI as in step 1. Then
  `python3 nsight_operator.py --tag <tag> status` must list one collection agent per expected pod. Ignore
  `otlp-converter-*` entries; they are Nsight's OpenTelemetry converter.
- If a pod is missing, follow Nsight's sidecar injection checks, check the pod's init containers and its
  `nsight-profile.nvidia.com/profiles` annotation, and set `logOutput` on the rule for the process hook's log. Hand
  pod failures to `dynamo-troubleshoot`.

### 5. Capture One Window

- Start the load first: the user's own tool, or `run-aiperf-benchmark`.
- Open the session with `python3 nsight_operator.py --tag <tag> session-begin --title <dgd>`.
- Schedule the window with `python3 nsight_operator.py --tag <tag> profiler-start --delay <warm-up-seconds> --duration <seconds>`.

- Use `nsight_operator.py` windows by default. A window started with `kubectl exec ... nsys start` in one injected pod
  also works, but its report stays only inside that pod's `main` container: it is not uploaded, `ls` does not list it,
  and it is lost if the container restarts. Use it only when the user asks for one exact pod, and copy the report out
  as the docs page shows.

### 6. Collect And Verify

- Reports appear only after the delay, the window, report generation, and the upload. Set a polling deadline of the
  delay plus the window plus 10 minutes, unless the user gives another one, and tell the user the deadline.
- Poll `python3 nsight_operator.py --tag <tag> ls` until every expected pod has a report or the deadline passes.
- After polling, download the available reports with `python3 nsight_operator.py --tag <tag> download -o <dir>`.
  Both `ls` and `download` use the active session by default. Pass `--session <UUID>` to retrieve reports later.
  For S3, the user can also read reports from their bucket with their own credentials.
- Check completeness: every expected pod has a report, and every GPU worker report contains kernel rows
  (`nsys stats --report cuda_gpu_kern_sum <file>`). Report a missing pod or a GPU report without kernels as an
  incomplete capture; do not present partial results as complete.
- If the deadline passed, check `status` and injection for each missing pod, and report the capture as incomplete
  with the reports you have.
- End the session with `python3 nsight_operator.py --tag <tag> session-end`, including after an incomplete capture.
- Then remove the profile config. Remove a test-only DGD with the user's approval. On the helper path,
  check the current context, then run `python3 nsight_operator_dynamo.py -n <namespace> unconfigure`. On the
  own-config path, run
  `kubectl --context <context> -n <namespace> delete nsightoperatorprofileconfig <config name>`.

### 7. Hand Off Analysis

Use `nsys stats`, `nsys recipe`, or the agent skill that ships with recent Nsight Systems releases for analysis. Run
heavy analysis where the reports are, not on shared login hosts.

## Examples

One complete run with Nsight's Dynamo helper, for the frontend and aggregated workers of a test DGD on a namespace with
auto-provisioning and in-cluster storage. Set `CONTEXT` to `<context>` and `NAMESPACE` to `<namespace>`, and replace
`<dgd>` with the DGD name. Ask the user before step 3 recreates pods.

```text
# Inputs: the test context and namespace, the DGD name, and a 30-second warm-up before a 60-second window.
CONTEXT="${CONTEXT:?set the test kube context}"
NAMESPACE="${NAMESPACE:?set the test namespace}"
DGD="<dgd>"
TAG=default          # the helper always uses the default tag
DELAY=30
DURATION=60          # keep the window at 300 seconds or less
SELECTOR="nvidia.com/dynamo-graph-deployment-name=${DGD},nvidia.com/dynamo-component-type in (frontend,worker)"
WORKERS="nvidia.com/dynamo-graph-deployment-name=${DGD},nvidia.com/dynamo-component-type=worker"
K=(kubectl --context "${CONTEXT}" -n "${NAMESPACE}")

# The Nsight scripts use the active client context: stop if it is not the test context.
check_context() {
  [[ "$(kubectl config current-context)" == "${CONTEXT}" ]] || { echo "active context is not ${CONTEXT}" >&2; exit 1; }
}
# Run a check every 15 seconds until it passes or the timeout, in seconds, expires.
wait_until() {
  local deadline=$(( $(date +%s) + $1 )); shift
  until "$@"; do (( $(date +%s) < deadline )) || return 1; sleep 15; done
}
# Pass when every expected pod name appears in an nsight_operator.py listing (status or ls).
all_listed() {
  local out pod
  out=$(python3 nsight_operator.py --tag "${TAG}" "$1") || return 1
  for pod in ${EXPECTED_PODS}; do grep -qF -- "${pod}" <<<"${out}" || return 1; done
}
pods_ready() { "${K[@]}" wait pods -l "${SELECTOR}" --for=condition=Ready --timeout=30s; }
gateway_ready() { [[ -n "$("${K[@]}" get nsightgateways -o name)" ]]; }

# 1. Check the real labels: the types must be lowercase frontend and worker, and no other DGD name may contain DGD.
"${K[@]}" get pods -l "nvidia.com/dynamo-graph-deployment-name=${DGD}" --show-labels

# 2. Configure profiling. The helper applies dynamo-profile-config on the default tag.
check_context
python3 nsight_operator_dynamo.py -n "${NAMESPACE}" configure \
  --deployment-name "${DGD}" \
  --components frontend worker \
  --nsys-profile-args "-t cuda,nvtx,osrt --cuda-graph-trace=node --python-sampling=true"

# 3. Only pods created after the config are profiled. With the user's approval, recreate the selected pods, wait for
#    the replacements, wait for the auto-provisioned gateway, point the CLI at it, and require one agent per pod.
#    On an early failure after configure, run unconfigure, or record that dynamo-profile-config stays applied for
#    debugging and must be removed afterward.
"${K[@]}" delete pods -l "${SELECTOR}"
wait_until 900 pods_ready || { echo "replacement pods not Ready; hand off to dynamo-troubleshoot" >&2; exit 1; }
wait_until 600 gateway_ready || { echo "no Nsight gateway in ${NAMESPACE}" >&2; exit 1; }
check_context
python3 nsight_operator.py autoconfigure -n "${NAMESPACE}"   # or configure, to keep the storage key off this machine
EXPECTED_PODS=$("${K[@]}" get pods -l "${SELECTOR}" -o jsonpath='{.items[*].metadata.name}')
wait_until 300 all_listed status || { echo "an expected pod has no collection agent; check injection" >&2; exit 1; }

# 4. Start the load, then open one session and schedule one timed window.
python3 nsight_operator.py --tag "${TAG}" session-begin --title "${DGD}"
python3 nsight_operator.py --tag "${TAG}" profiler-start --delay "${DELAY}" --duration "${DURATION}"

# 5. Poll ls until every expected pod has a report, within delay + window + 10 minutes.
COMPLETE=yes
wait_until $(( DELAY + DURATION + 600 )) all_listed ls || COMPLETE=no

# 6. Download while the session is active, then check every worker report for GPU kernel rows.
python3 nsight_operator.py --tag "${TAG}" download -o ./nsys-reports
for pod in $("${K[@]}" get pods -l "${WORKERS}" -o jsonpath='{.items[*].metadata.name}'); do
  # Pass the pod if any of its reports has GPU kernel rows. A missing nsys or a failed nsys stats marks it incomplete.
  pod_ok=no
  while IFS= read -r report; do
    if ! out=$(nsys stats --report cuda_gpu_kern_sum "${report}" 2>&1); then
      echo "nsys stats failed for ${report}: ${out}" >&2
      continue
    fi
    if ! grep -q "does not contain" <<<"${out}"; then pod_ok=yes; break; fi
  done < <(find ./nsys-reports -name "*${pod}*.nsys-rep")
  if [[ "${pod_ok}" != yes ]]; then
    echo "incomplete: ${pod} has no report with GPU kernel rows" >&2
    COMPLETE=no
  fi
done
echo "capture complete: ${COMPLETE}"
# An incomplete capture: list the agents to find the missing pods, check their injection, and report partial results.
[[ "${COMPLETE}" == yes ]] || python3 nsight_operator.py --tag "${TAG}" status

# 7. End the session, also after an incomplete capture, then remove the helper's profile config.
python3 nsight_operator.py --tag "${TAG}" session-end
check_context
python3 nsight_operator_dynamo.py -n "${NAMESPACE}" unconfigure
```

## Output Contract

- **Target Pod Labels & Selector** includes namespace, DGD, observed label values, selector, and expected pods or replica counts.
- **Profile Config / Helper Command** includes the per-test YAML or exact helper command, `nsys` arguments, and any NVTX settings.
- **Pod Restart & Gateway Gate** includes restart approval, fresh pod readiness, gateway access, and the expected agent count.
- **Capture Window & Verification Steps** includes tag, session ID when available, delay, start time when observed, duration, polling deadline, report locations by pod, and GPU kernel checks.
- **Cleanup / Unconfigure Command** includes session-end and the command to remove the profile config.
- **Incomplete-Capture Policy** records missing reports, missing kernel rows, and unverified steps. Mark a capture incomplete if any expected report or worker kernel rows are missing. An offline plan leaves the capture unverified.

## Limitations

- A tag holds one session at a time, so one test per tag.
- Selection is per component; all replicas of a component share the tag.
- Tested on Nsight Operator 26.3 with vLLM, SGLang, and TensorRT-LLM, in aggregated and disaggregated DGDs. Not yet
  tested: upload to external S3, workers with more than one GPU, and Dynamo sidecar mode.

## References

- `docs/fern/pages/kubernetes/operations/nsight-operator-profiling.mdx`: the helper, template, labels, settings, and
  pitfalls. For catalog installs outside the repository, use
  https://docs.nvidia.com/dynamo/latest/kubernetes/operations/nsight-operator-profiling.
- [Nsight Operator documentation](https://docs.nvidia.com/nsight-operator/), including the multitenant quickstart and
  the CLI reference.
