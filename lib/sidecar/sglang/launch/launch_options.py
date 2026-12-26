# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the SGLang options needed by the local sidecar listener preflight."""

import argparse
import json
import sys
from urllib.parse import urlsplit


def tcp_port(endpoint: str | None) -> int | str:
    if endpoint and endpoint.startswith("tcp://") and not endpoint.endswith(":*"):
        return urlsplit(endpoint).port or "none"
    return "none"


def publisher_ports(config: str | None) -> tuple[int | str, int | str]:
    if config is None:
        return "default", "none"
    settings = json.loads(config)
    if not isinstance(settings, dict):
        raise ValueError("--kv-events-config must contain a JSON object")
    if settings.get("publisher") != "zmq":
        return "none", "none"
    endpoint = settings.get("endpoint", "tcp://*:5557")
    bind = settings.get("bind")
    if isinstance(bind, str):
        bind = bind.lower() in {"1", "on", "t", "true", "y", "yes"}
    if bind is None:
        # Match ZmqEventPublisher's default wildcard bind behavior. Only TCP
        # listeners are relevant to the range check.
        bind = any(wildcard in endpoint for wildcard in ("*", "::", "0.0.0.0"))
    return tcp_port(endpoint) if bind else "none", tcp_port(
        settings.get("replay_endpoint")
    )


def main() -> None:
    default_kv, *cli = sys.argv[1:]
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument("--dp-size", "--data-parallel-size", type=int, default=1)
    parser.add_argument(
        "--attn-dp-size", "--attention-data-parallel-size", type=int, default=1
    )
    parser.add_argument("--port")
    parser.add_argument("--grpc-port")
    parser.add_argument("--kv-events-config")
    cli_args, _ = parser.parse_known_args(cli)
    for option, value in (
        ("--port", cli_args.port),
        ("--grpc-port", cli_args.grpc_port),
    ):
        if value is not None:
            parser.error(
                f"{option} is managed by the sidecar launcher. "
                "See launcher --help for port overrides"
            )

    merged = cli
    if any(arg.startswith("--config=") for arg in cli):
        parser.error("use --config PATH so SGLang loads the YAML configuration")
    if "--config" in cli:
        # Import SGLang only when reading YAML to keep CLI-only preflight
        # independent of engine imports and runnable by CPU recorder tests.
        from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger

        merged = ConfigArgumentMerger(parser).merge_config_with_args(cli)
    args, _ = parser.parse_known_args(merged)

    # The generated --kv-events-config is a CLI argument and takes precedence
    # over YAML in the routing launchers. An explicit extra CLI override wins.
    config = cli_args.kv_events_config if default_kv == "1" else args.kv_events_config
    publisher, replay = publisher_ports(config)
    print(
        args.attn_dp_size if args.attn_dp_size != 1 else args.dp_size, publisher, replay
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"Invalid SGLang launch options: {exc}")
