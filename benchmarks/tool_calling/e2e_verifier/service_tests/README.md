<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Verifier service tests

These pytest files test the verifier implementation using fixtures and local
HTTP servers. They do not require a deployed model. Actual endpoint scenarios
and family settings live in `../../model_tests/`.

From the repository root:

```bash
python3 -m pytest -q --confcutdir=benchmarks/tool_calling \
  benchmarks/tool_calling/e2e_verifier/service_tests
```
