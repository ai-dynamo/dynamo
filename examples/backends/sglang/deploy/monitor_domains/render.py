# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the SGLang aggregate or PD example with one logical score store per zone."""

import argparse
import json
import re
from copy import deepcopy
from pathlib import Path
from string import Template

import yaml

HERE = Path(__file__).resolve().parent
ZONE_LABEL = "topology.kubernetes.io/zone"


def render(domains: list[str], image: str, probe: str, model: str, mode: str) -> dict:
    if mode not in ("agg", "disagg"):
        raise ValueError(f"unknown serving mode {mode!r}")
    services = {zone: f"sglang-scorer-{zone}" for zone in domains}
    if not domains or len(services) != len(domains):
        raise ValueError("supply unique zones")
    for zone, service in services.items():
        if (
            not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", zone)
            or len(service) > 63
        ):
            raise ValueError(
                f"zone {zone!r} cannot be used in a Kubernetes service name"
            )

    items = []
    scorer = Template((HERE / "scorer.yaml.tmpl").read_text())
    for zone, service in services.items():
        manifest = scorer.substitute(
            zone=json.dumps(zone),
            service=json.dumps(service),
            image=json.dumps(image),
            monitor=json.dumps(f"probe={probe}"),
        )
        items.extend(yaml.safe_load_all(manifest))

    dgd = yaml.safe_load((HERE.parent / f"{mode}.yaml").read_text())
    dgd["metadata"]["name"] = "sglang-monitored"
    spec = dgd["spec"]
    spec["experimental"] = {
        "kvTransferPolicy": {
            "domain": "zone",
            "labelKey": ZONE_LABEL,
            "enforcement": "required",
        }
    }
    entrypoint = (HERE / "start_worker.py").read_text()
    components = []
    for component in spec["components"]:
        pod = component["podTemplate"]
        container = pod["spec"]["containers"][0]
        container["image"] = image
        if component["type"] == "frontend":
            origins = {
                zone: f"http://{service}:8001" for zone, service in services.items()
            }
            container["env"] = [
                {"name": "DYN_ROUTER_MODE", "value": "kv"},
                {"name": "DYN_MONITOR_SCORES_ENDPOINTS", "value": json.dumps(origins)},
            ]
            components.append(component)
            continue

        labels = {"sglang-monitor-pool": component["type"]}
        pod["metadata"] = {"labels": labels}
        container["env"] = [{"name": "SCORER_SERVICES", "value": json.dumps(services)}]
        container["command"] = ["python3", "-c", entrypoint]
        args = container["args"]
        for field in ("--model-path", "--served-model-name"):
            args[args.index(field) + 1] = model
        args.extend(
            [
                "--activation-monitor-sidecar-probes",
                json.dumps([{"name": "probe", "checkpoint": probe}]),
                "--activation-monitor-sidecar-input-scores",
            ]
        )
        for zone in domains:
            worker = deepcopy(component)
            worker["name"] = f"{component['type']}-{zone}"
            worker["podTemplate"]["spec"]["nodeSelector"] = {ZONE_LABEL: zone}
            components.append(worker)
    spec["components"] = components
    return {"apiVersion": "v1", "kind": "List", "items": [*items, dgd]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", required=True, metavar="ZONE")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--probe", required=True, help="checkpoint available in the image"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--mode", choices=["agg", "disagg"], default="disagg")
    print(json.dumps(render(**vars(parser.parse_args())), indent=2))
