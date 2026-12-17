# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line configuration for the Pool Relay component."""

import argparse
import asyncio
import os
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

T = TypeVar("T")

PRODUCER_TUNING_KEYS: tuple[str, ...] = (
    "publication_threshold",
    "publication_delay_ms",
    "recovery_attempt_timeout_ms",
)

WAN_TUNING_KEYS: tuple[str, ...] = (
    "max_message_bytes",
    "keepalive_interval_ms",
    "keepalive_timeout_ms",
    "pool_heartbeat_interval_ms",
    "readiness_heartbeat_interval_ms",
    "snapshot_progress_timeout_ms",
    "load_window_ms",
    "load_fanout_capacity",
    "publication_queue_capacity",
    "publication_queue_bytes",
    "publication_encoding_concurrency",
    "max_catalog_subscribers",
    "max_pool_streams_total",
    "max_subscribers_per_pool",
    "max_initialized_pool_hubs",
    "max_readiness_subscribers",
    "max_load_subscribers",
    "max_serving_load_subscribers",
)

TUNING_KEYS = PRODUCER_TUNING_KEYS + WAN_TUNING_KEYS


@dataclass(frozen=True)
class PoolRelayCliConfig:
    cluster_id: str
    namespaces: tuple[str, ...]
    endpoint_prefixes: tuple[str, ...]
    watch_all: bool
    expected_unique_blocks: int
    bind: str | None
    tuning: tuple[tuple[str, int], ...]
    sources_file: str | None = None
    connection_revision: str | None = None
    global_discovery_url: str | None = None
    routing_pool: str | None = None
    routing_pool_region: str | None = None
    routing_pool_frontends: tuple[str, ...] = ()


class RelayShutdownWaiter(Protocol):
    def wait_for_shutdown(self) -> Awaitable[None]:
        ...


def schedule_awaitable(awaitable: Awaitable[T]) -> asyncio.Future[T]:
    """Schedule coroutine- and extension-backed asyncio awaitables."""

    return asyncio.ensure_future(awaitable)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _csv_values(
    value: str, option: str, parser: argparse.ArgumentParser
) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(","))
    if not values or any(not item for item in values):
        parser.error(f"{option} requires a comma-separated list of non-empty values")
    if len(set(values)) != len(values):
        parser.error(f"{option} must not contain duplicate values")
    return values


def _environment_bool(
    environment: Mapping[str, str], name: str, parser: argparse.ArgumentParser
) -> bool:
    value = environment.get(name)
    if value is None:
        return False
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    parser.error(f"{name} must be a boolean value")


def _numeric_value(
    cli_value: int | None,
    environment: Mapping[str, str],
    environment_name: str,
    default: int,
    parser: argparse.ArgumentParser,
) -> int:
    if cli_value is not None:
        return cli_value
    environment_value = environment.get(environment_name)
    if environment_value is None:
        return default
    try:
        return _positive_int(environment_value)
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(f"{environment_name}: {error}")


def _string_value(
    cli_value: str | None, environment: Mapping[str, str], environment_name: str
) -> str | None:
    if cli_value is not None:
        return cli_value
    return environment.get(environment_name)


def parse_args(
    argv: Sequence[str] | None = None,
    environment: Mapping[str, str] | None = None,
) -> PoolRelayCliConfig:
    """Parse Relay CLI arguments with command-line values taking precedence over env."""

    environment = os.environ if environment is None else environment
    parser = argparse.ArgumentParser(description="Dynamo Pool Relay")
    parser.add_argument("--cluster-id")
    parser.add_argument(
        "--sources-file", help="Live source namespace file (selects file mode)"
    )
    parser.add_argument(
        "--namespaces",
        help="Comma-separated Dynamo namespaces containing inference DGDs",
    )
    parser.add_argument(
        "--namespace-filter",
        help=(
            "Legacy single-namespace discovery filter; equivalent to "
            "--namespaces with one value"
        ),
    )
    parser.add_argument(
        "--watch-all",
        action="store_true",
        default=None,
        help="Watch inference model cards in every Dynamo namespace",
    )
    parser.add_argument(
        "--endpoint-prefix",
        action="append",
        dest="endpoint_prefixes",
        help="Endpoint prefix to include; repeat the option for multiple prefixes",
    )

    parser.add_argument("--expected-unique-blocks", type=_positive_int)

    parser.add_argument("--bind", help="Plaintext WAN gRPC listen address")
    parser.add_argument(
        "--global-discovery-url",
        help="Global Discovery Service root to read Global Router replicas from",
    )
    parser.add_argument(
        "--routing-pool",
        help="Publish this DGD's state to Global Routers as <cluster>/<namespace>/<DGD>",
    )
    parser.add_argument(
        "--routing-pool-region",
        help="Region to register the routing pool in, when Global Discovery takes registrations",
    )
    parser.add_argument(
        "--routing-pool-frontends",
        help="Comma-separated HTTP(S) frontend URLs Global Routers send the routing pool's requests to",
    )

    parsed = parser.parse_args(argv)
    cluster_id = _string_value(parsed.cluster_id, environment, "DYN_CLUSTER_ID")
    if cluster_id is None or not cluster_id.strip():
        parser.error("--cluster-id or DYN_CLUSTER_ID is required")
    if cluster_id != cluster_id.strip():
        parser.error("Cluster ID must not contain surrounding whitespace")

    sources_file = parsed.sources_file
    connection_revision = None
    if sources_file is not None:
        if not sources_file.strip():
            parser.error("--sources-file must not be empty")
        connection_revision = environment.get("DYN_RELAY_CONNECTION_REVISION")
        if connection_revision is not None and not connection_revision.strip():
            parser.error("DYN_RELAY_CONNECTION_REVISION must not be empty")
        if any(
            (
                parsed.namespaces is not None,
                parsed.namespace_filter is not None,
                parsed.watch_all,
                parsed.endpoint_prefixes is not None,
                "DYN_RELAY_NAMESPACES" in environment,
                "DYN_RELAY_WATCH_ALL" in environment,
                "DYN_RELAY_ENDPOINT_PREFIXES" in environment,
            )
        ):
            parser.error("--sources-file cannot be combined with discovery filters")

    configured_cli_scopes = sum(
        (
            parsed.namespaces is not None,
            parsed.namespace_filter is not None,
            bool(parsed.watch_all),
        )
    )
    if configured_cli_scopes > 1:
        parser.error(
            "--namespace-filter, --namespaces, and --watch-all are mutually exclusive"
        )
    if sources_file is not None:
        namespaces: tuple[str, ...] = ()
        watch_all = False
    elif parsed.namespaces is not None:
        namespaces = _csv_values(parsed.namespaces, "--namespaces", parser)
        watch_all = False
    elif parsed.namespace_filter is not None:
        namespace_filter = parsed.namespace_filter
        if not namespace_filter.strip() or namespace_filter != namespace_filter.strip():
            parser.error(
                "--namespace-filter must be non-empty and have no surrounding whitespace"
            )
        namespaces = (namespace_filter,)
        watch_all = False
    elif parsed.watch_all:
        namespaces = ()
        watch_all = True
    else:
        environment_namespaces = environment.get("DYN_RELAY_NAMESPACES")
        environment_watch_all = _environment_bool(
            environment, "DYN_RELAY_WATCH_ALL", parser
        )
        if environment_namespaces is not None and environment_watch_all:
            parser.error(
                "DYN_RELAY_NAMESPACES and DYN_RELAY_WATCH_ALL are mutually exclusive"
            )
        if environment_namespaces is not None:
            namespaces = _csv_values(
                environment_namespaces, "DYN_RELAY_NAMESPACES", parser
            )
            watch_all = False
        elif environment_watch_all:
            namespaces = ()
            watch_all = True
        elif "DYN_RELAY_WATCH_ALL" in environment:
            parser.error("DYN_RELAY_WATCH_ALL=false requires DYN_RELAY_NAMESPACES")
        else:
            # Preserve the fresh-main contract: an omitted namespace filter watches all
            # namespaces. --watch-all exists to make that choice explicit in deployment files.
            namespaces = ()
            watch_all = True

    if parsed.endpoint_prefixes is not None:
        endpoint_prefixes = tuple(parsed.endpoint_prefixes)
    else:
        environment_prefixes = environment.get("DYN_RELAY_ENDPOINT_PREFIXES")
        endpoint_prefixes = (
            _csv_values(environment_prefixes, "DYN_RELAY_ENDPOINT_PREFIXES", parser)
            if environment_prefixes is not None
            else ()
        )
    if any(
        not prefix.strip() or prefix != prefix.strip() for prefix in endpoint_prefixes
    ):
        parser.error(
            "endpoint prefixes must be non-empty and have no surrounding whitespace"
        )
    if len(set(endpoint_prefixes)) != len(endpoint_prefixes):
        parser.error("endpoint prefixes must not contain duplicates")
    if not watch_all and any(
        not any(
            prefix == namespace or prefix.startswith(f"{namespace}.")
            for namespace in namespaces
        )
        for prefix in endpoint_prefixes
    ):
        parser.error("endpoint prefixes must be inside the selected namespaces")

    bind = _string_value(parsed.bind, environment, "DYN_RELAY_BIND")
    if bind is not None and not bind.strip():
        parser.error("--bind must not be empty")

    global_discovery_url = _string_value(
        parsed.global_discovery_url, environment, "DYN_RELAY_GLOBAL_DISCOVERY_URL"
    )
    if global_discovery_url is not None and not global_discovery_url.strip():
        parser.error("--global-discovery-url must not be empty")
    routing_pool = _string_value(
        parsed.routing_pool, environment, "DYN_RELAY_ROUTING_POOL"
    )
    if routing_pool is not None:
        fields = routing_pool.split("/")
        if len(fields) != 3 or any(
            not field
            or field.strip() != field
            or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in field)
            for field in fields
        ):
            parser.error("--routing-pool must be <cluster>/<namespace>/<DGD>")
        if fields[0] != cluster_id:
            parser.error("--routing-pool cluster must match --cluster-id")
        if global_discovery_url is None or bind is None:
            parser.error("--routing-pool requires --global-discovery-url and --bind")
    routing_pool_region = _string_value(
        parsed.routing_pool_region, environment, "DYN_RELAY_ROUTING_POOL_REGION"
    )
    routing_pool_frontends_value = _string_value(
        parsed.routing_pool_frontends, environment, "DYN_RELAY_ROUTING_POOL_FRONTENDS"
    )
    routing_pool_frontends = (
        _csv_values(routing_pool_frontends_value, "--routing-pool-frontends", parser)
        if routing_pool_frontends_value is not None
        else ()
    )
    if routing_pool is None:
        if routing_pool_region is not None or routing_pool_frontends:
            parser.error(
                "--routing-pool-region and --routing-pool-frontends require --routing-pool"
            )
    elif routing_pool_region is not None and (
        not routing_pool_region or routing_pool_region != routing_pool_region.strip()
    ):
        parser.error(
            "--routing-pool-region must be non-empty, without surrounding whitespace"
        )

    tuning: list[tuple[str, int]] = []
    for key in TUNING_KEYS:
        environment_name = f"DYN_RELAY_{key.upper()}"
        environment_value = environment.get(environment_name)
        if environment_value is None:
            continue
        if bind is None and key in WAN_TUNING_KEYS:
            parser.error(f"{environment_name} requires --bind or DYN_RELAY_BIND")
        try:
            tuning.append((key, _positive_int(environment_value)))
        except (ValueError, argparse.ArgumentTypeError) as error:
            parser.error(f"{environment_name}: {error}")

    return PoolRelayCliConfig(
        cluster_id=cluster_id,
        namespaces=namespaces,
        endpoint_prefixes=endpoint_prefixes,
        watch_all=watch_all,
        expected_unique_blocks=_numeric_value(
            parsed.expected_unique_blocks,
            environment,
            "DYN_RELAY_EXPECTED_UNIQUE_BLOCKS",
            1_048_576,
            parser,
        ),
        bind=bind,
        tuning=tuple(tuning),
        sources_file=sources_file,
        connection_revision=connection_revision,
        global_discovery_url=global_discovery_url,
        routing_pool=routing_pool,
        routing_pool_region=routing_pool_region,
        routing_pool_frontends=routing_pool_frontends,
    )


async def monitor_relay(
    relay: RelayShutdownWaiter,
    endpoint_tasks: Sequence[asyncio.Future[object]],
    stop_event: asyncio.Event | None = None,
) -> None:
    """Return when Relay cancellation, a stop signal, or an endpoint task ends."""

    shutdown_waiter: Awaitable[object] = relay.wait_for_shutdown()
    relay_shutdown = schedule_awaitable(shutdown_waiter)
    stop_task = (
        schedule_awaitable(stop_event.wait()) if stop_event is not None else None
    )
    try:
        waiters: set[asyncio.Future[Any]] = {relay_shutdown, *endpoint_tasks}
        if stop_task is not None:
            waiters.add(stop_task)
        done, _pending = await asyncio.wait(
            waiters, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            if task is not relay_shutdown:
                task.result()
        if relay_shutdown in done:
            relay_shutdown.result()
    finally:
        shutdown_tasks = [
            task for task in (relay_shutdown, stop_task) if task is not None
        ]
        for task in shutdown_tasks:
            task.cancel()
        await asyncio.gather(*shutdown_tasks, return_exceptions=True)
