# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render frontend and worker shell settings for one served model's scorer pool."""

import argparse
import ipaddress
import json
import re
import shlex
from pathlib import Path

import yaml


def advertised_address(address: str) -> str:
    match = re.fullmatch(r"(?:\[([0-9a-fA-F:.]+)\]|([0-9.]+)):([0-9]+)", str(address))
    if not match:
        raise ValueError(f"Expected IP:port or [IPv6]:port for score_http: {address}")
    ipv6, ipv4, port_text = match.groups()
    ip = ipaddress.IPv6Address(ipv6) if ipv6 else ipaddress.IPv4Address(ipv4)
    port = int(port_text)
    if ip.is_unspecified or not 0 < port <= 65535:
        raise ValueError(f"Expected a concrete scorer IP and port: {address}")
    return f"[{ip}]:{port}" if ipv6 else f"{ip}:{port}"


def pool_settings(config, model):
    scorers = config.get("scorers") if isinstance(config, dict) else None
    if not isinstance(scorers, list) or not scorers or not model.strip():
        raise ValueError("Specify a served model and a nonempty scorers list")

    features = {}
    default = None
    for index, scorer in enumerate(scorers):
        if not isinstance(scorer, dict) or scorer.keys() - {"default"} != {
            "score_http",
            "feature_endpoint",
        }:
            raise ValueError(
                f"scorers[{index}] needs score_http, feature_endpoint and optionally default"
            )
        endpoint = scorer["feature_endpoint"]
        address = advertised_address(scorer["score_http"])
        if not isinstance(scorer.get("default", False), bool):
            raise ValueError(f"scorers[{index}].default must be a boolean")
        if scorer.get("default"):
            if default is not None:
                raise ValueError("Mark only one scorer as default")
            default = address
        if not isinstance(endpoint, str) or not re.fullmatch(
            r"(?:tcp|ipc)://.+", endpoint
        ):
            raise ValueError(
                f"Expected a tcp:// or ipc:// feature_endpoint: {endpoint}"
            )
        if address in features or endpoint in features.values():
            raise ValueError(
                f"Duplicate score_http or feature_endpoint in scorers[{index}]"
            )
        features[address] = endpoint

    if len(features) > 1 and default is None:
        raise ValueError("Mark one scorer as default for worker-local requests")
    return {
        "DYN_SGLANG_SCORER_POOLS": {model: list(features)},
        "SGLANG_SCORER_OWNERS": features,
        "SGLANG_SCORER_DEFAULT_OWNER": default or next(iter(features)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--model", required=True, help="SGLang's served model name")
    args = parser.parse_args()
    try:
        settings = pool_settings(yaml.safe_load(args.inventory.read_text()), args.model)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    for name, value in settings.items():
        if not isinstance(value, str):
            value = json.dumps(value, separators=(",", ":"))
        print(f"export {name}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
