<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Verifier implementation tests

These pytest tests check the verifier using mocks, response fixtures, and local
HTTP servers. They run on CPU without a deployed model.

- `custom/` checks Custom scenario construction, request and response handling,
  validation, and local HTTP transport.
- `e2e_verifier/` checks suite selection, scoring, artifact contracts, and BFCL
  request capture.
- `utils/` checks the verification wrapper and evidence packaging.

From the repository root:

```bash
python3 -m pip install -r benchmarks/tool_calling/requirements.txt pytest
python3 -m pytest --confcutdir=benchmarks/tool_calling \
  benchmarks/tool_calling/tests -q
```

The model evaluations themselves are defined in
[`tool_calling_probe.py`](../custom/tool_calling_probe.py) and
[`regression_cases.py`](../custom/regression_cases.py), selected by
[`profiles.json`](../e2e_verifier/profiles.json), and configured for each model
family in [`model_profiles.json`](../custom/configs/model_profiles.json). Run
those through the [verifier CLI](../README.md), including for nightly dashboard
evaluations.
