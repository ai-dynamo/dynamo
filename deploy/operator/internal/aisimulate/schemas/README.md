<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISimulate input schemas

Each JSON file is generated from the selected AISim release source's
`aisim.config.CoreRecommendationConfig.model_json_schema(mode="validation")`.
The operator embeds only `latest.json`, which the generator refreshes together with
the versioned snapshot and the `SchemaVersion` constant. Webhook setup compiles it
before registering handlers, so an invalid schema fails startup rather than admission.
Keep historical snapshots when updating the pin; they are not embedded, and Requests
cannot select an older version.

The generator preserves JSON Schema 2020-12, including local references and unions.
It extends only the root envelope with object-valued sections registered by Dynamo's
config adapters and the selected `dgdr_run` output adapter, matching the CLI's
section extraction before core validation. These adapters own their detailed rules.
Python `model_validator` and `field_validator` rules absent from the JSON Schema
remain runtime checks; do not recreate them in Go.

After updating the AISim source pin, install the generator dependencies and regenerate from the repository root. Update the Python version pins when the package version changes.

```bash
python3 -m pip install pydantic==2.13.5 PyYAML
source_dir="$(mktemp -d)/aisim"
python3 container/deps/build_aisimulate.py --root . --source "$source_dir"
export AISIMULATE_SOURCE_DIR="$source_dir"
make -C deploy/operator generate-aisimulate-schema
make -C deploy/operator check-aisimulate-schema
```

The check compares a fresh export with `latest.json`, the versioned snapshot, and the
version registration. Missing snapshots, changed upstream schemas, inconsistent pins,
and a dirty or mismatched source checkout fail the check. Operator CI runs it for
pin-only changes too. `make check` verifies rather than regenerating these external artifacts,
so dependency bumpers must review and commit the schema change explicitly.
