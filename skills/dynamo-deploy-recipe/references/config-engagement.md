<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Config Engagement

Before running AIPerf or declaring a candidate change verified, prove that the intended change reached the live serving
process. Confirm the `DynamoGraphDeployment` reconciled, pods rolled when required, and the expected replicas,
resources, arguments, environment variables, or runtime behavior are active.

Applied YAML and a passing smoke request are not sufficient by themselves. Record durable Kubernetes status, pod spec
fields, or startup-log evidence in `deployment_ledger.json`. Do not benchmark or promote an unconfirmed change.
