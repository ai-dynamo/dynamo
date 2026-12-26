<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Component compatibility tests

This suite applies the shared deployment API checks to four SGLang component
pairs: candidate frontend with N-1/N-2 workers, and N-1/N-2 frontends with a
candidate worker. Each pair runs chat and embedding, for eight deployments.
`releases.json` names the latest selected patch release in each historical minor
line. Update it when the candidate advances to a new minor; an absent release
fails setup instead of silently shrinking coverage.

## Shared coverage

`test_dgd.py` owns current/current coverage. The nightly workflow requires the
ordinary SGLang deployment job to succeed before running this suite; skipped
controls do not satisfy the dependency. Pull request CI does not run this suite.
To test a pull request, dispatch `cross-version-compatibility.yml` from the
PR branch with its CI image tags. Manual dispatch invokes the same ordinary
chat and embedding tests first. Both suites call the shared `check_chat_api` and
`check_embedding_api` helpers for unary, streaming, token limits, stop behavior,
and embedding formats, dimensions, batch contents and usage.

Deployments load the chat or embedding YAML from
`examples/backends/sglang/deploy/`, then patch component images, runtime versions
and cache paths with `DeploymentSpec`. `ManagedDeployment` owns readiness,
port forwarding, Pod manifests (including image IDs), logs and cleanup. There is
no image digest resolver, Pod exec, injected inference code, private Docker
runner or per-test ResourceQuota.

## Version-specific configuration

Dynamo 1.5.x SGLang embedding workers require an explicit embedding-shaped
`DYN_HEALTH_CHECK_PAYLOAD` when active health checks are enabled. Their default
canary uses a generation-shaped payload and fails in the embedding handler.
The same-version control and mixed-version suite apply the documented DGD
configuration to embedding workers with runtime version `1.5.x`, using the
served model name and `input: "Test"`.
It keeps readiness and API checks enabled. Chat workers and other worker
versions receive no payload override.

See the [SGLang 1.5.x compatibility requirement](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/general/compatibility.mdx#sglang-15x-embedding-workers).

## Run

### Qualify a published release

Manually dispatch the **Cross-version compatibility** workflow with
`published_release=v1.8.0`. Leave `frontend_tag`, `worker_tag`, `operator_tag`,
and `release_line` empty. The workflow selects the published NGC frontend,
SGLang runtime, and operator images, and installs the platform chart and CRDs
from the release commit. It derives the `1.8` compatibility window, which
selects historical components from `1.7.1` and `1.6.2`.

### Qualify ACR candidate images

Leave `published_release` empty and pass all three candidate image tags
(`frontend_tag`, `worker_tag`, and `operator_tag`). The workflow uses the
platform chart from its source checkout. Set `release_line` for candidates
built from an older release line, such as `1.8`.

### Run the matrix locally

Use Linux amd64 candidate image tags beginning with their runtime version, in
the form `MAJOR.MINOR.PATCH-ci-<sha>-...`. Choose images from the selected
release line. The test requires a shared PVC accessible to both frontend and
worker Pods. Prepare the pinned snapshots in `model-download.yaml`
using a candidate SGLang image, then run:

```bash
python -m pytest tests/deploy/test_n2_compatibility.py \
  --namespace default --image "$WORKER_IMAGE" --frontend-image "$FRONTEND_IMAGE" \
  --model-cache-pvc model-cache --model-cache-mount /models -m k8s -n 0
```

The CI workflow prepares the cache with a GPU-free Job. Local invocations must
prepare it first. The Job writes both pinned snapshots; inference mounts the same
cache and uses offline snapshot paths. The ordinary deploy controls use the same
model IDs and request checks, but do not enforce these snapshot revisions, so
they are functional prerequisites rather than a strict experimental control.

The default compatibility baseline is `DEFAULT_RELEASE_LINE` in
`tests/deploy/n2_matrix.py`, independently of the development version in
`Cargo.toml`. The default `1.9` window tests development images from `main`
against published 1.8.0 and 1.7.1 components. The CI log records the effective
window and each frontend and worker image pair.
Set `N2_RELEASE_LINE` to override the compatibility window for a local run.

### CI preflight and results

Before starting GPU deployments, CI checks that the default
window is one minor ahead of the latest published stable GitHub release and that
all four historical image manifests are available. An explicit window checks
its own image pins and skips the nightly default-window check. Published
release mode also checks the three selected release image manifests. After a
new stable minor ships, add the published image pins to `releases.json` and advance
`DEFAULT_RELEASE_LINE` together. The matrix selects predecessors within one major
version. Crossing a major-version boundary requires explicit release ordering.
Image tags supply
`runtimeVersionOverride` separately for each component, keeping operator health
defaults appropriate for historical runtimes. Kubernetes discovery and TCP
requests are used across the supported window.

CI schedules cases serially to bound GPU use. Each case has its own deployment
name and fixture; there is no cross-test baseline state. Compatibility failures
allow later cases to run. A cleanup failure stops the session after reporting the
current item because resource isolation is no longer established. The outer
workflow tears down its dedicated vCluster after failure or cancellation.

Raw API responses and a version-pair record accompany the normal deploy logs and
JUnit report. A skipped workflow or interrupted matrix provides no evidence for
unexecuted pairs. A successful CPU test run is not GPU compatibility evidence.

This is a static component matrix, not a rolling-upgrade, performance or release
promotion test. Coverage is currently SGLang aggregated chat and embedding.
