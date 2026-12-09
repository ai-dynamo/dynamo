# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record what serves every benchmark case, from its base config.

    python extract_engines.py

Reads configs/60traces/<case>.yaml for every case of inputs/catalog.json and
writes inputs/engines.json: the model, the router and the engine of each worker
pool, which the Datasets tab shows; the Static fleet, its GPUs and the latency
objectives of the config, which the builder checks against the other inputs;
and the fingerprint of the config. No trace or result is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent
CONFIGS = ROOT.parents[1] / "configs/60traces"
SCHEMA_VERSION = 1
ENGINE_FIELDS = (
    "system",
    "backend",
    "backend_version",
    "tp_size",
    "attention_dp_size",
    "moe_tp_size",
    "moe_ep_size",
    "extra_args",
    "runtime",
)


def engine_facts(config):
    """What one Static Match Config serves with, and the fleet and objectives it names."""
    backend = config["backend"]
    pools = ("aggregate",) if backend["topology"] == "agg" else ("prefill", "decode")
    (controller,) = backend["autoscalers"]
    (profile,) = config["slo_profiles"]
    if controller["type"] != "static":
        raise ValueError("Engine facts come from a Static config: " + config["name"])
    model = backend["model"]
    engines = {pool: backend["engines"][pool] for pool in pools}
    # The simulator is given the ais_* names. The page shows the others, so a
    # config that states both must state the same.
    if model.get("ais_model_path", model["name"]) != model["name"] or any(
        engine.get("ais_" + key, engine[key]) != engine[key]
        for engine in engines.values()
        for key in ("backend", "backend_version")
    ):
        raise ValueError(
            "Simulated model or backend differs from the named one: " + config["name"]
        )
    workers = {
        pool: controller["config"][
            "num_decode" if pool == "aggregate" else "num_" + pool
        ]
        for pool in pools
    }
    return {
        "topology": backend["topology"],
        "model": model["name"],
        "router": backend["router"]["mode"],
        "engines": {
            pool: {field: engines[pool][field] for field in ENGINE_FIELDS}
            for pool in pools
        },
        "static_workers": workers,
        # A worker's GPUs as the gym counts them: the engine world size.
        "static_gpus": sum(
            workers[pool]
            * engines[pool]["tp_size"]
            * engines[pool]["attention_dp_size"]
            for pool in pools
        ),
        "slo": {key: profile[key] for key in ("ttft_ms", "itl_ms")},
    }


def extract(inputs):
    # Only reading the base configs needs PyYAML: the builder imports this module without it.
    import yaml

    cases = {}
    for case in json.loads((inputs / "catalog.json").read_text())["cases"]:
        path = CONFIGS / (case["case_id"] + ".yaml")
        data = path.read_bytes()
        config = yaml.safe_load(data)
        facts = engine_facts(config)
        # A base config's GPU budget is its Static fleet.
        if facts["static_gpus"] != config["backend"]["gpu_budget"]:
            raise ValueError("GPU budget is not the Static fleet: " + path.name)
        cases[case["case_id"]] = {
            "source_config": {
                "path": "configs/60traces/" + path.name,
                "sha256": hashlib.sha256(data).hexdigest(),
            },
            **facts,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "Static base configs",
        "cases": cases,
    }


def write_engines(inputs):
    value = extract(inputs)
    path = inputs / "engines.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return value


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the saved file without changing it",
    )
    args = parser.parse_args()
    if args.check:
        value = extract(args.inputs)
        if json.loads((args.inputs / "engines.json").read_text()) != value:
            raise ValueError("Saved engine settings differ from the base configs")
    else:
        value = write_engines(args.inputs)
    print(json.dumps({"cases": len(value["cases"])}), flush=True)


if __name__ == "__main__":
    main()
