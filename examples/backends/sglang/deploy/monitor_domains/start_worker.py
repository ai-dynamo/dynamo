# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker entrypoint embedded in the rendered pod spec."""

import json
import os
import sys


def scorer_for_worker(topology, services: dict[str, str]) -> tuple[str, str]:
    if (
        topology.kv_transfer_domain != "zone"
        or topology.kv_transfer_enforcement != "required"
    ):
        raise ValueError("monitored workers require the graph's required zone policy")
    owner = topology.topology_domains.get("zone")
    if owner not in services:
        raise ValueError(f"no scorer configured for worker zone {owner!r}")
    return owner, f"tcp://{services[owner]}:5557"


if __name__ == "__main__":
    from dynamo.common.utils.topology import read_topology_config

    owner, endpoint = scorer_for_worker(
        read_topology_config(), json.loads(os.environ["SCORER_SERVICES"])
    )
    os.environ["DYN_MONITOR_SCORES_OWNER"] = owner
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "dynamo.sglang",
            *sys.argv[1:],
            "--activation-monitor-sidecar-endpoint",
            endpoint,
        ],
    )
