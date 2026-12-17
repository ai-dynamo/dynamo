---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Restore Workers with Dynamo Snapshot
subtitle: Capture an initialized TensorRT-LLM worker and verify that a restored worker serves requests
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

NVIDIA Dynamo Snapshot restores initialized workers so new replicas can skip model
initialization. This walkthrough captures a TensorRT-LLM worker, restores it, and
sends a request through the Dynamo frontend. Choose a single-GPU Qwen3 example
or an eight-GPU GLM 5.3 example.

<Warning>
Experimental. Consult the
[backend compatibility matrix](../../../reference/general/compatibility.mdx) before
using another backend or topology.
</Warning>

## Prerequisites

- A Kubernetes cluster with [NVIDIA GPU support](../../installation/install-dynamo.md)
  and enough full GPUs on one node for the selected example, with MIG disabled. Review Snapshot's
  [driver, runtime, and privilege requirements](https://github.com/ai-dynamo/snapshot#prerequisites).
- A storage class that supports `ReadWriteMany` (RWX) for Snapshot artifacts, and a
  writable `model-cache` PersistentVolumeClaim (PVC) in the workload namespace.
  These are separate volumes. See [Model Storage](../../installation/model-storage/overview.md).
- `helm`, `kubectl`, `curl`, and `jq`, plus access to the runtime image registry and
  Hugging Face. The capture Pod downloads the model if it is not cached.

The examples select `runtimeClassName: nvidia`. Use your cluster's RuntimeClass
name, or omit the field if the default runtime provides GPU support.

## Choose an Example

| Example | GPUs on one node | Model cache | Snapshot artifact storage |
| --- | --- | --- | --- |
| [Qwen3-0.6B](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/trtllm/deploy/snapshot/qwen3-0.6b.yaml) | 1 | 10 GiB | 1 TiB |
| [GLM 5.3 NVFP4](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/trtllm/deploy/snapshot/glm-5.3.yaml) | 8 B200s, 1 TiB host memory | 2 TiB, RWX | 4 TiB |

The multi-GPU example uses tensor and expert parallelism across eight GPUs.
Both examples are adapted from [Snapshot's framework recipes](https://github.com/ai-dynamo/snapshot/pull/456).
Dynamo puts the TensorRT-LLM KV cache to sleep before capture and wakes it
after restore. The GLM configuration allocates 10% of free GPU memory to the
cache. DeepSeek V4.1 Flash requires the CSA2 cache manager, which does not
support KV cache sleep in TensorRT-LLM 1.4.0rc5.

Set `RELEASE_VERSION` to your chosen published [Dynamo release](https://github.com/ai-dynamo/dynamo/releases),
without the leading `v`. Use the same value for the
platform chart, runtime image, and example manifest. Replace the storage class
with your cluster's RWX storage class:

```bash
: "${RELEASE_VERSION:?Set RELEASE_VERSION to your published Dynamo release}"
export PLATFORM_NAMESPACE=dynamo-system
export NAMESPACE=dynamo-snapshot
export RWX_STORAGE_CLASS=your-rwx-storage-class
export TRTLLM_IMAGE="nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:${RELEASE_VERSION}"
export RECIPE=qwen3-0.6b
export MODEL=Qwen/Qwen3-0.6B
export DGD=qwen3-0-6b-trtllm-snapshot-restore
export SNAPSHOT_STORAGE_SIZE=1Ti
export CAPTURE_TIMEOUT=20m
export RESTORE_TIMEOUT=5m
```

For the eight-GPU example, replace those recipe settings:

```bash
export RECIPE=glm-5.3
export MODEL=RadixArk/GLM-5.3-NVFP4
export DGD=glm-5-3-trtllm-snapshot-restore
export SNAPSHOT_STORAGE_SIZE=4Ti
export CAPTURE_TIMEOUT=60m
export RESTORE_TIMEOUT=30m
```

Provision `model-cache` in `NAMESPACE` before deploying. The GLM example mounts
it in the frontend as well as the capture and serving Pods, so it needs RWX
access. The storage sizes above are starting allocations; check free space
before capturing, especially if you retain multiple artifacts.

<Steps>
<Step title="Install the platform with Snapshot">

For a test installation, enable the bundled Snapshot chart and the Dynamo
integration together. The platform chart selects the matching Snapshot version;
no separate Snapshot version is needed. If you already use Snapshot 0.2.0,
follow the [upgrade procedure](#upgrade-from-snapshot-020) before upgrading
either Snapshot or Dynamo.

```bash
helm upgrade --install dynamo-platform \
  "https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-${RELEASE_VERSION}.tgz" \
  --namespace "$PLATFORM_NAMESPACE" --create-namespace --reset-then-reuse-values \
  --set global.snapshot.install=true \
  --set dynamo-operator.checkpoint.enabled=true \
  --set-string snapshot.storage.pvc.storageClass="$RWX_STORAGE_CLASS" \
  --set-string snapshot.storage.pvc.size="$SNAPSHOT_STORAGE_SIZE" \
  --wait --timeout 10m

kubectl rollout status deployment/dynamo-platform-snapshot-operator \
  -n "$PLATFORM_NAMESPACE" --timeout=300s
kubectl rollout status daemonset/dynamo-platform-snapshot-agent \
  -n "$PLATFORM_NAMESPACE" --timeout=300s
kubectl get crd snapshotjobs.nvidia.com podsnapshots.nvidia.com
```

For an existing platform release, use its name, namespace, and version.
`--reset-then-reuse-values`, which needs Helm v3.14 or later, preserves the
values you supplied and applies the new defaults across the entire platform
release. Review changes to those defaults before upgrading. Plain
`--reuse-values` would carry over the previous chart's defaults, including
Snapshot timeout keys that newer Snapshot charts refuse. The Snapshot chart creates an RWX
artifact PVC; use `snapshot.storage.pvc` values to customize its size or reuse an
existing claim. See [Snapshot storage configuration](https://github.com/ai-dynamo/snapshot/blob/main/docs/operate/configure-storage.md).

<Note>
If Snapshot is already managed separately, keep `global.snapshot.install=false`
and omit the `snapshot.storage.pvc` settings. Verify that its APIs and agents are
ready before enabling `dynamo-operator.checkpoint.enabled`. Do not install a
second cluster-wide Snapshot operator. Separate installation is recommended for
production; see [Snapshot installation](https://github.com/ai-dynamo/snapshot/blob/main/docs/get-started/installation.md).
</Note>

</Step>
<Step title="Deploy the capture and serving configuration">

Download the selected recipe from the matching release and set the runtime image:

```bash
export EXAMPLE_URL="https://raw.githubusercontent.com/ai-dynamo/dynamo/v${RELEASE_VERSION}/examples/backends/trtllm/deploy/snapshot"
curl --fail --location "$EXAMPLE_URL/$RECIPE.yaml" -o snapshot-template.yaml
sed "s|my-registry/tensorrtllm-runtime:my-tag|${TRTLLM_IMAGE}|g" \
  snapshot-template.yaml > snapshot-restore.yaml
kubectl get pvc model-cache -n "$NAMESPACE"
```

For GLM, download the pinned model before starting capture. This keeps model
download time outside Dynamo's one-hour capture deadline:

```bash
if [ "$RECIPE" = glm-5.3 ]; then
  curl --fail --location "$EXAMPLE_URL/glm-5.3-model-cache.yaml" \
    -o model-cache-template.yaml
  sed "s|my-registry/tensorrtllm-runtime:my-tag|${TRTLLM_IMAGE}|g" \
    model-cache-template.yaml > model-cache-job.yaml
  kubectl apply -n "$NAMESPACE" -f model-cache-job.yaml
  kubectl wait job/glm-5-3-model-cache -n "$NAMESPACE" \
    --for=condition=Complete --timeout=180m
fi
kubectl apply -n "$NAMESPACE" -f snapshot-restore.yaml
```

The example sets `experimental.checkpoint.enabled: true` and
`startupPolicy: WaitForCheckpoint`. Dynamo creates a `SnapshotJob` to initialize
and capture the worker. Serving replicas stay at zero until capture completes,
then start from the resulting `PodSnapshot`.

<Note>
The default policy, `Immediate`, starts serving workers cold while capture runs.
Only Pods created after capture completes restore; existing workers are not
restarted when the snapshot becomes ready.
</Note>

</Step>
<Step title="Verify capture and restore">

Wait for the DGD to report a usable artifact, then verify the worker itself:

```bash
kubectl wait "dgd/$DGD" -n "$NAMESPACE" \
  --for='jsonpath={.status.checkpoints.TRTLLMWorker.ready}=true' --timeout="$CAPTURE_TIMEOUT"
export SNAPSHOT_NAME=$(kubectl get "dgd/$DGD" -n "$NAMESPACE" \
  -o jsonpath='{.status.checkpoints.TRTLLMWorker.checkpointName}')
kubectl get "podsnapshot/$SNAPSHOT_NAME" -n "$NAMESPACE"
kubectl wait "dgd/$DGD" -n "$NAMESPACE" \
  --for=condition=Ready --timeout="$RESTORE_TIMEOUT"

export WORKER_SELECTOR="nvidia.com/dynamo-graph-deployment-name=$DGD,nvidia.com/dynamo-component=TRTLLMWorker,"'!nvidia.com/snapshot-job'
kubectl wait pod -n "$NAMESPACE" -l "$WORKER_SELECTOR" \
  --for=condition=Ready --timeout="$RESTORE_TIMEOUT"
export WORKER_POD=$(kubectl get pod -n "$NAMESPACE" -l "$WORKER_SELECTOR" \
  -o jsonpath='{.items[0].metadata.name}')
kubectl wait "pod/$WORKER_POD" -n "$NAMESPACE" \
  --for=condition=nvidia.com/Restored --timeout="$RESTORE_TIMEOUT"
test "$(kubectl get "pod/$WORKER_POD" -n "$NAMESPACE" \
  -o jsonpath='{.metadata.annotations.nvidia\.com/restore-from}')" = "$SNAPSHOT_NAME"
```

The selector excludes the capture Pod. Success requires both
`nvidia.com/Restored=True` and the expected `nvidia.com/restore-from` annotation;
artifact readiness alone does not prove a successful restore.

</Step>
<Step title="Send a request to the restored worker">

Forward the frontend port in one terminal:

```bash
kubectl port-forward -n "$NAMESPACE" "svc/$DGD-frontend" 8000:8000
```

In another terminal, set `MODEL` to the selected model name and send a request:

```bash
curl --fail --retry 6 --retry-all-errors --retry-delay 5 \
  http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "$(jq -n --arg model "$MODEL" \
    '{model:$model,messages:[{role:"user",content:"What is the capital of France?"}],max_tokens:256,temperature:0,stream:false,chat_template_kwargs:{enable_thinking:false}}')" \
  | jq -e '.choices[0].message.content | select(test("Paris"; "i"))'
```

</Step>
</Steps>

## If a step fails

Inspect the capture conditions and workload events:

```bash
kubectl describe dgd "$DGD" -n "$NAMESPACE"
kubectl get snapshotjobs,podsnapshots -n "$NAMESPACE" \
  -l "nvidia.com/dynamo-graph-deployment-name=$DGD" -o yaml
kubectl get pods -n "$NAMESPACE"
```

- **Capture is pending:** check GPU scheduling, image pulls, the model-cache PVC,
  and Snapshot agent readiness.
- **Capture fails:** inspect the `SnapshotJob` failure reason and capture Pod logs.
  Keep the recipe's `OMPI_MCA_pml=ob1` and `OMPI_MCA_btl=tcp,self` settings.
- **Restore fails:** inspect the worker's `nvidia.com/Restored` condition and
  [Snapshot troubleshooting](https://github.com/ai-dynamo/snapshot/blob/main/docs/troubleshooting/restores.md).

## Clean Up

Stop port forwarding, then delete the example:

```bash
kubectl delete -n "$NAMESPACE" -f snapshot-restore.yaml
if [ "$RECIPE" = glm-5.3 ]; then
  kubectl delete job/glm-5-3-model-cache -n "$NAMESPACE"
fi
```

The default `deletionPolicy: Delete` removes the DGD-managed capture and artifact.
The model-cache PVC and the Snapshot installation remain available for other
workloads. See the [checkpoint configuration reference](../../../reference/kubernetes-api/dynamo-component-deployment.mdx#experimentalspec)
for reuse and retention rules.

## Upgrade from Snapshot 0.2.0

<Warning>
If any worker in a DynamoGraphDeployment (DGD) uses checkpointing, plan for
two worker rollouts. Dynamo uses a shared worker hash, so both updates can
replace **all workers in that DGD**, including workers without checkpointing.
DGDs that do not use checkpointing need no workload changes for this migration.

Reserve enough GPUs to run capture and replacement Pods alongside serving
workers. Without spare capacity the rollout can stall. If the rollout drains
old workers first, service can stop until replacements are ready.
</Warning>

Snapshot 0.3 requires AppArmor or SELinux labels that 0.2.0 captures lack.
The upgraded operator can immediately capture an old worker image that cannot
read the destination environment when the restore proxy skips its entrypoint.

During automatic capture, `Immediate` lets new workers start cold.
`WaitForCheckpoint` keeps new replicas at zero until capture succeeds.
A rolling update can keep old workers serving. With `Recreate`, old workers
stop before replacements start. Plan for downtime in that case.

1. Save each affected DGD manifest. Check which components use automatic
   capture and which use an explicit `checkpointRef`.
2. **Before upgrading either Snapshot or Dynamo**, remove
   `experimental.checkpoint` from all affected components in one update per
   DGD. Choose how to handle traffic before applying this change.

   - **Rolling update.** Allow replacement workers to
     start cold. Wait for the rollout to finish and verify inference.
   - **Use a maintenance window.** If you manage replicas manually and can
     scale all workers to zero, drain traffic first. Set all worker replica
     counts to zero in the same update that removes checkpointing. Wait for
     workers to stop. This avoids starting intermediate cold workers.

   Wait for outstanding captures to finish before upgrading.
3. Upgrade an external Snapshot installation to 0.3.2 or later first. If you
   use the bundled chart with custom timeouts, [migrate the timeout keys](#migrate-custom-timeouts)
   before running Helm. Upgrade the Dynamo platform and wait for the operators
   and Snapshot agents to be ready.
4. Prepare the final manifest from the saved copy. Set worker images to the
   matching Dynamo release. Update any target container image overrides in
   `experimental.checkpoint.job.podTemplate`. A stale override can capture
   the old image even after you change the serving image.
5. For explicit references, take a new snapshot with the upgraded worker and
   operator. Wait for the compatible PodSnapshot to be ready in the consumer's
   namespace and set `checkpointRef` to its name in the final manifest.
6. **Apply the final manifest once per DGD** so the image changes and restored
   checkpoint settings roll out together. For a maintenance window, include
   the saved replica counts in this update. Applying images separately can
   trigger another cold rollout. Wait for captures and the rollout to finish.
7. Verify inference and confirm that a newly created worker restores from the
   expected PodSnapshot. With `Immediate`, check a Pod created after capture
   completes. Workers that started cold keep running when the snapshot becomes
   ready. If you drained traffic, resume it after verification.

### Migrate custom timeouts

If you explicitly set either Snapshot timeout in a bundled 0.2.0 installation,
export the release's user-supplied values before upgrading. Use your platform
release name and namespace.

```bash
helm get values dynamo-platform -n "$PLATFORM_NAMESPACE" -o yaml > platform-overrides.yaml
```

In the exported file, rename each legacy key that is present and keep its value.

| Legacy key | New key |
| --- | --- |
| `snapshot.config.checkpoint.checkpointTimeoutSeconds` | `snapshot.config.checkpoint.timeoutSeconds` |
| `snapshot.config.restore.restoreTimeoutSeconds` | `snapshot.config.restore.timeoutSeconds` |

Run the platform upgrade command above with `--reset-values -f platform-overrides.yaml`
in place of `--reset-then-reuse-values`. This loads the new chart defaults and
your edited overrides. Reusing the old release values would reintroduce the
legacy keys, which Snapshot 0.3.2 rejects.

### Review old automatic snapshots

After you verify the replacement captures and restored workers, list the old
`v2` automatic snapshots for this DGD. The command checks the current DGD's
UID and includes only snapshots with deletion policy `Delete`.

```bash
DGD_UID=$(kubectl get "dgd/$DGD" -n "$NAMESPACE" -o jsonpath='{.metadata.uid}')
kubectl get podsnapshot -n "$NAMESPACE" \
  -l "nvidia.com/dynamo-graph-deployment-name=$DGD" -o json \
  | jq -r --arg uid "${DGD_UID:?Missing DGD UID}" '.items[].metadata
      | .annotations as $a
      | select($a["nvidia.com/dynamo-checkpoint-owner-uid"] == $uid)
      | select($a["nvidia.com/dynamo-auto-checkpoint"] == "true")
      | select($a["nvidia.com/dynamo-snapshot-compatibility-version"] == "v2")
      | select($a["nvidia.com/dynamo-checkpoint-deletion-policy"] == "Delete")
      | .name'
```

To reclaim space, verify that a listed snapshot is no longer in use. Set
`OLD_SNAPSHOT` to that name and delete it individually. Keep snapshots marked
`Retain`.

```bash
kubectl delete "podsnapshot/${OLD_SNAPSHOT:?Choose a verified snapshot}" -n "$NAMESPACE"
```

## Use a Custom Worker Entrypoint

Restore admission accepts a worker container only if it directly runs
`python -m <module>`. The Dynamo modules `dynamo.vllm`, `dynamo.sglang`, and
`dynamo.trtllm` put the Pod into restore standby before they initialize the
engine. A worker that wraps Dynamo in its own `python -m <module>` entrypoint is
accepted as well, and there is no extra annotation or flag to set:
`experimental.checkpoint.enabled: true` is your confirmation that the module
implements the restore contract.

### Honor the standby contract

When the operator shapes a restore Pod, it sets `SNAPSHOT_RESTORE_STANDBY=1` on
the destination container. Your module must call `maybe_run_restore_standby_mode()`
first in `__main__`, before it imports any runtime or backend code:

```python
if __name__ == "__main__":
    from dynamo.common.snapshot.restore_context import maybe_run_restore_standby_mode

    # Must run before any import that initializes the engine or runtime.
    maybe_run_restore_standby_mode()

    from my_worker.main import main

    main()
```

On nodes without the Snapshot restore proxy, the function replaces the restore
container's command with `sleep infinity` so it stays idle during restore. On
other nodes, the restore proxy replaces the command before the module starts.
The node agent writes `refresh-environment` into the control directory in both
cases. Dynamo reads it after `restore-complete` to pick up the restore Pod's
identity and runtime settings.

Set `securityContext.runAsUser` and `securityContext.runAsGroup` on the worker
container in both the capture and restore Pods to the UID and GID the worker
runs as. Snapshot writes `refresh-environment` with mode `0600`, owned by the
user the destination container starts as. If the entrypoint starts as root
and drops privileges, the restored worker cannot read the file. See the
[Snapshot workload contract](https://github.com/ai-dynamo/snapshot/blob/v0.3.2/docs/reference/workload-contract.md#refreshing-the-environment).

### Configure the component

Enable checkpointing and set the custom `command`. Replace the example UID
and GID with the worker's IDs.

```yaml
spec:
  components:
    - name: my-worker
      type: worker
      experimental:
        checkpoint:
          enabled: true
      podTemplate:
        spec:
          containers:
            - name: main
              securityContext:
                runAsUser: 1000
                runAsGroup: 1000
              command: ["python3", "-m", "my_worker"]
```

- The container must directly invoke `python -m <module>` with a non-empty module
  name. Shell wrappers such as `/bin/sh -c ...` and non-Python launchers are
  rejected.
- The module name is not restricted.

<Warning>
Admission cannot inspect your module, so it does not verify the contract. A module
that does not call `maybe_run_restore_standby_mode()` passes admission, still
receives the restore environment and startup probe, and then starts its normal
workload instead of standing by. For example, `dynamo.frontend` does not implement
the hook, so do not run it as a restore destination.
</Warning>
