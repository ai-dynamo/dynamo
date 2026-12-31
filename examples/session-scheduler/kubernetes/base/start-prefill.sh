#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Starts a prefill worker. The KV connector needs the pod's address and index, which are
# only known here. All other settings are arguments in deploy.yaml.
set -euo pipefail

: "${POD_INDEX:?is empty. It comes from a pod label that only Grove sets, so the Dynamo operator must run this deployment on Grove. See docs/deployment.md}"

kv_transfer_config=$(python3 - <<'PY'
import json
import os

# The state agent tells workers apart by the last field of this id.
owner = "/".join(
    [
        "01" * 16 + ":" + "02" * 16,
        "03" * 8,
        f"{int(os.environ['POD_INDEX']):032x}",
    ]
)
print(
    json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_load_failure_policy": os.environ["KV_LOAD_FAILURE_POLICY"],
            "kv_connector_extra_config": {
                "connectors": [
                    # Sends KV to decode workers.
                    {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                    # Keeps KV in the DRAM pool that all prefill workers share.
                    {
                        "kv_connector": "MooncakeStoreConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "lookup_async": True,
                            "load_async": True,
                            # DYN_MOONCAKE_VLLM_KEY_PREFIX on the frontend is the same.
                            "cache_prefix": "session-scheduler-example",
                            "reuse_pd_transfer_engine": False,
                        },
                    },
                ],
                "dynamo_state_agent": {
                    "raw_advertise_host": os.environ["POD_IP"],
                    "cache_owner_ids": {"0": owner},
                },
            },
        }
    )
)
PY
)
exec python3 -m dynamo.vllm "$@" --kv-transfer-config "$kv_transfer_config"
