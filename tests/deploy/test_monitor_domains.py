# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path

import pytest

from dynamo.common.utils.topology import TopologyConfig

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]
EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples/backends/sglang/deploy/monitor_domains"
)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_workers_and_frontends_use_one_store_per_zone(mode):
    zones = ["zone-a", "zone-b"]
    render = runpy.run_path(str(EXAMPLE / "render.py"))["render"]
    resources = render(zones, "example/runtime:latest", "/probe", "/model", mode)[
        "items"
    ]
    dgd = next(r for r in resources if r["kind"] == "DynamoGraphDeployment")
    graph = dgd["spec"]
    policy = graph["experimental"]["kvTransferPolicy"]
    assert policy["domain"] == "zone" and policy["enforcement"] == "required"
    stores = [r["spec"] for r in resources if r["kind"] == "Deployment"]
    services = {
        r["metadata"]["name"]: r["spec"] for r in resources if r["kind"] == "Service"
    }
    assert len(stores) == len(services) == len(zones)
    frontend = next(c for c in graph["components"] if c["type"] == "frontend")
    front_env = {
        e["name"]: e["value"]
        for e in frontend["podTemplate"]["spec"]["containers"][0]["env"]
    }
    assert front_env["DYN_ROUTER_MODE"] == "kv"
    origins = json.loads(front_env["DYN_MONITOR_SCORES_ENDPOINTS"])
    workers = [c for c in graph["components"] if c["type"] != "frontend"]
    roles = {"prefill", "decode"} if mode == "disagg" else {"worker"}
    assert sorted(
        (w["type"], w["podTemplate"]["spec"]["nodeSelector"][policy["labelKey"]])
        for w in workers
    ) == sorted((role, zone) for role in roles for zone in zones)
    assert all(w["replicas"] == 1 for w in workers)
    entrypoint = EXAMPLE / "start_worker.py"
    select = runpy.run_path(str(entrypoint))["scorer_for_worker"]
    for worker in workers:
        main = worker["podTemplate"]["spec"]["containers"][0]
        worker_env = {e["name"]: e["value"] for e in main["env"]}
        assert main["command"] == ["python3", "-c", entrypoint.read_text()]
        zone = worker["podTemplate"]["spec"]["nodeSelector"][policy["labelKey"]]
        topo = TopologyConfig({"zone": zone}, "zone", "required")
        owner, ingest = select(topo, json.loads(worker_env["SCORER_SERVICES"]))
        assert owner == zone
        host = origins[owner].removeprefix("http://").removesuffix(":8001")
        assert ingest == f"tcp://{host}:5557"
        svc = services[host]
        assert {p["port"] for p in svc["ports"]} == {5557, 8001}
        matches = [
            s for s in stores if s["template"]["metadata"]["labels"] == svc["selector"]
        ]
        assert len(matches) == 1 and matches[0]["replicas"] == 1
        assert (
            matches[0]["template"]["spec"]["nodeSelector"][policy["labelKey"]] == zone
        )


@pytest.mark.parametrize(
    "zone,enforcement",
    [(None, "required"), ("zone-c", "required"), ("zone-a", "preferred")],
)
def test_worker_rejects_missing_or_unroutable_owner(zone, enforcement):
    select = runpy.run_path(str(EXAMPLE / "start_worker.py"))["scorer_for_worker"]
    topo = TopologyConfig({"zone": zone} if zone else {}, "zone", enforcement)
    with pytest.raises(ValueError):
        select(topo, {"zone-a": "scorer-a"})
