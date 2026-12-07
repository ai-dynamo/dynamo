<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deployment Artifact Contract

Canonical deployment artifact layout for `deploy-dynamo-recipe`.

## Deployment Root

- **Standalone mode:** `./deploy-runs/<dgd-name>-<UTC-timestamp>/` (or a user-supplied output directory).
- **Optimization-loop mode:** `<EXP_ROOT>/artifacts/deploy-iter-<NNN>/` (zero-padded iteration `deploy-iter-000`, `deploy-iter-001`, ...).

## Directory Layout

```text
<DEPLOY_ROOT>/
|-- deployment_ledger.json
|-- smoke_test_artifact.json
|-- applied_manifests/
|   |-- model-cache.yaml        # optional, only if recipe uses one
|   |-- model-download.yaml     # optional, normalized from variant manifest
|   |-- model-validate.yaml     # optional, only if recipe ships one
|   `-- deploy.yaml             # run-scoped copy of assigned DGD
|-- smoke/
|   |-- models_body.json
|   `-- api_body.json
`-- logs/                       # created only for targeted failure logs
```

## Required Files

- **`deployment_ledger.json`**: assigned source DGD path and SHA256, Kubernetes context and namespace, DGD name,
  `dgd_uid` (`metadata.uid` of the applied `DynamoGraphDeployment`, or `null` when no DGD was applied),
  final `applied_manifests/` paths, compatibility patches and reasons, readiness state, config-engagement evidence
  (pod-spec fields or startup-log lines), concise diagnostics, blockers, cleanup commands, the endpoint and
  smoke-test result fields, and budget-accounting fields:
  - `endpoint`: the OpenAI-compatible endpoint the smoke test reached (frontend Service, or the worker pod for
    gateway-integrated `gaie` sidecar variants) with its namespace and port.
  - `smoke_test_result`: the smoke-test result - `success` flag, HTTP status codes for `/v1/models` and
    `/v1/chat/completions`, and the `smoke_test_artifact.json` path.
  - `gpus_requested`: total GPUs requested by the manifest.
  - `allocated_at`: timestamp when the first GPU pod scheduled.
  - `torn_down_at`: `null` while live; set by the retiring step inside the retired iteration's own ledger at teardown.
  - `failed_attempts`: append-only list of scheduling-impossible or crashed attempts within this deployment, recorded
    before any fix-and-redeploy (each with its scheduler-event or crash diagnosis).
- **`smoke_test_artifact.json`**: full OpenAI-compatible `api_request`, unmodified `api_response` (or error body),
  HTTP status codes for `/v1/models` and `/v1/chat/completions`, and `success` (`1` only when both HTTP codes are 2xx
  and both structural checks pass, otherwise `0`).

## Artifact Rules

- Copy every manifest used into `applied_manifests/` and never edit handed-off or tracked source files.
- Update run-scoped copies in place when a cluster compatibility patch is required, record every change in
  `deployment_ledger.json`, and do not leave numbered intermediate copies.
- After a successful smoke test, `applied_manifests/` holds exactly one final file per manifest type used.
- Never store secret values, cluster credential contents, tokens, or registry credentials in any artifact.
- Never generate broad namespace dumps, duplicate response copies, or successful pod logs; use `logs/` only for
  targeted failure output beyond the ledger excerpt.
- Before iteration `> 0` in optimization-loop mode, follow the Step 3 retirement confirmation and `dgd_uid` checks in
  `SKILL.md`; treat `NotFound` as already retired, never delete a live DGD whose UID the experiment ledger did not
  record, and delete only after authorization matches the exact context, namespace, and permitted target scope and the
  live DGD UID matches the previous ledger. Keep the previous deployment directory unchanged (except writing
  `torn_down_at` into its `deployment_ledger.json`) and preserve shared PVCs, model-cache jobs, namespaces, and secrets.
