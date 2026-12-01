#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture pre-1.6 multinode history through the published 1.5, 1.6 and 1.7 operators."""

import argparse
import hashlib
import json
from pathlib import Path

import capture_compatibility as capture

RELEASES = {
    "1.5.0": capture.RELEASES["1.5.0"],
    "1.6.0": capture.RELEASE_1_6_0,
    "1.7.0": "1a96a04cc606e5f36c5a473f5127cf9b860679c2",
}
ALIASES = {"DYNAMO_LEADER_ADDRESS", "DYNAMO_RANK"}


def create_dgd(program):
    dgd = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {
            "name": "workers",
            "namespace": f"upgrade-history-1-5-0-sglang-aggregated-multi-{program}",
            "annotations": {"nvidia.com/enable-grove": str(program == "grove").lower()},
        },
        "spec": {
            "backendFramework": "sglang",
            "components": [
                {
                    "name": "frontend",
                    "type": "frontend",
                    "replicas": 1,
                    "podTemplate": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "main",
                                    "image": "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.5.0",
                                    "command": ["python3"],
                                    "args": ["-m", "dynamo.frontend"],
                                }
                            ]
                        }
                    },
                },
                {
                    "name": "worker",
                    "type": "worker",
                    "replicas": 1,
                    "multinode": {"nodeCount": 2},
                    "podTemplate": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "main",
                                    "image": "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.5.0",
                                    "command": ["python3", "-m", "dynamo.sglang"],
                                    "args": ["--model-path", "Qwen/Qwen3-0.6B"],
                                    "resources": {"limits": {"nvidia.com/gpu": "1"}},
                                }
                            ]
                        }
                    },
                },
            ],
        },
    }
    for component in dgd["spec"]["components"]:
        if program == "grove":
            component["minAvailable"] = 1
    return dgd


def observe_multinode(objects):
    """Require both multinode templates and reject the post-1.6 topology aliases."""
    templates = []
    kinds = []
    for obj in objects:
        if obj["kind"] == "PodCliqueSet":
            kinds.append(obj["kind"])
            for clique in obj["spec"]["template"]["cliques"]:
                templates.append(clique["spec"]["podSpec"])
            if len(templates) != 3:
                raise ValueError("Expected frontend, leader and worker Grove templates")
        elif obj["kind"] == "LeaderWorkerSet":
            kinds.append(obj["kind"])
            group = obj["spec"]["leaderWorkerTemplate"]
            for role in ("leaderTemplate", "workerTemplate"):
                templates.append(group[role]["spec"])
    if not kinds or len(templates) < 2:
        raise ValueError("Missing multinode workload templates")
    for template in templates:
        for container in template["containers"]:
            if ALIASES & {entry["name"] for entry in container.get("env", [])}:
                raise ValueError("Pre-1.6 origin acquired multinode topology aliases")
    return {"multinodeWorkloads": kinds, "templatesWithoutAliases": len(templates)}


def scenario(program):
    return capture.Scenario(
        name=f"legacy-multinode-{program}",
        releases=RELEASES,
        creation="1.5.0 CREATE with production mutating admission",
        scope=f"SGLang aggregated multinode {program}; pre-1.6 topology aliases disabled",
        create=lambda: create_dgd(program),
        origin="1.5.0",
        observe=observe_multinode,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", choices=("grove", "component"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--existing-cluster",
        action="store_true",
        help="Use the disposable Kind context named by DYNAMO_CLUSTERTEST_CONTEXT for runtime-controller status",
    )
    arguments = parser.parse_args()
    destination = arguments.output.resolve()
    capture.capture(
        scenario(arguments.program), destination, arguments.existing_cluster
    )
    provenance_path = destination / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["captureSources"]["hack/capture_multinode_history.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
