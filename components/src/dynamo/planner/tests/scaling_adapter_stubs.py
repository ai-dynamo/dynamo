# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scaling adapter (DGDSA) objects shared by the planner test suites."""

from typing import Any, Dict


def owned_scaling_adapter(
    component_name: str, *, replicas: int, dgd_name: str = "test-deployment"
) -> Dict[str, Any]:
    return {
        "metadata": {
            "name": f"{dgd_name}-{component_name.lower()}",
            "ownerReferences": [
                {
                    "apiVersion": "nvidia.com/v1beta1",
                    "kind": "DynamoGraphDeployment",
                    "name": dgd_name,
                    "uid": "dgd-uid",
                    "controller": True,
                }
            ],
        },
        "spec": {
            "replicas": replicas,
            "dgdRef": {"name": dgd_name, "componentName": component_name},
        },
    }
