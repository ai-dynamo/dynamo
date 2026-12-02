# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render frontend and worker shell settings for one served model's scorer pool."""

import argparse
import hashlib
import ipaddress
import json
import re
import shlex
from pathlib import Path

import yaml


def score_route(address: str) -> tuple[str, str]:
    # The scorer identifies itself by its advertised IP and HTTP port.
    match = re.fullmatch(r"(?:\[([0-9a-fA-F:.]+)\]|([0-9.]+)):([0-9]+)", str(address))
    if not match:
        raise ValueError(f"Expected IP:port or [IPv6]:port for score_http: {address}")
    ipv6, ipv4, port_text = match.groups()
    ip = ipaddress.IPv6Address(ipv6) if ipv6 else ipaddress.IPv4Address(ipv4)
    port = int(port_text)
    if ip.is_unspecified or not 0 < port <= 65535:
        raise ValueError(f"Expected a concrete scorer IP and port: {address}")
    owner = hashlib.blake2s(
        ip.packed + port.to_bytes(2, "big"), digest_size=16
    ).hexdigest()
    origin = f"http://[{ip}]:{port}" if ipv6 else f"http://{ip}:{port}"
    return owner, origin


def pool_settings(config, model):
    scorers = config.get("scorers") if isinstance(config, dict) else None
    if not isinstance(scorers, list) or not scorers or not model.strip():
        raise ValueError("Specify a served model and a nonempty scorers list")

    origins, features = {}, {}
    for index, scorer in enumerate(scorers):
        if not isinstance(scorer, dict) or scorer.keys() != {
            "score_http",
            "feature_endpoint",
        }:
            raise ValueError(f"scorers[{index}] needs score_http and feature_endpoint")
        address = scorer["score_http"]
        endpoint = scorer["feature_endpoint"]
        owner, origin = score_route(address)
        if not isinstance(endpoint, str) or not re.fullmatch(
            r"(?:tcp|ipc)://.+", endpoint
        ):
            raise ValueError(
                f"Expected a tcp:// or ipc:// feature_endpoint: {endpoint}"
            )
        if owner in origins or endpoint in features.values():
            raise ValueError(
                f"Duplicate score_http or feature_endpoint in scorers[{index}]"
            )
        origins[owner] = origin
        features[owner] = endpoint

    return {
        "DYN_MONITOR_SCORES_ENDPOINTS": origins,
        "DYN_SGLANG_SCORER_POOLS": {model: list(origins)},
        "SGLANG_SCORER_OWNERS": features,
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
        print(f"export {name}={shlex.quote(json.dumps(value, separators=(',', ':')))}")


if __name__ == "__main__":
    main()
