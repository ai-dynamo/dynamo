# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DRAM Guard registrar (proof of concept).

Runs beside a GPU-less KVCR Guard. It tells routers where the Guard is and which blocks it
holds, for the `dram_guard` hint policy:

- input: the Guard's inventory JSONL (KVCR `--inventory-sink-path`), one object per line with
  `removed` (bool), `keys` (list of the Guard's block keys) and `block_hashes` (list; integer
  entries are engine block hashes, other entries are skipped). A Guard that evicts without
  hashes (`block_hashes` null on a `removed` line) is resolved through the keys: the registrar
  remembers key -> hash from the stored lines. Nothing else in the line is read.
- output: delta events on the event plane of `<namespace>.dram_guard.inventory`, in the
  multimodal embedding cache's delta format: `added_keys` / `removed_keys` hold decimal hashes,
  plus an `endpoint=<guard control endpoint>` key and an `instance=<id>` key, re-announced every
  `--announce-seconds`. A new instance id (registrar restart, or the inventory file replaced)
  tells routers to forget what they held for the Guard.

Routers subscribe in `dynamo-router-host` (`dram_guard.rs`). A router that starts after a hash
was published does not learn it: there is no snapshot.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import uuid
from typing import Iterable, Protocol

logger = logging.getLogger(__name__)

ENDPOINT_KEY_PREFIX = "endpoint="
INSTANCE_KEY_PREFIX = "instance="
MAX_TRACKED_KEYS = 1 << 20
COMPONENT = "dram_guard"
ENDPOINT = "inventory"
_U64 = 1 << 64
_dropped_hashes_logged = False
_unresolved_removals_logged = False


class DeltaPublisher(Protocol):
    def publish_delta(self, added_keys: list[str], removed_keys: list[str]) -> None:
        ...


def parse_line(
    line: str, key_hashes: dict[str, int] | None = None
) -> tuple[list[int], list[int]] | None:
    """(stored, removed) engine hashes in one inventory line; None for a line to skip.

    With `key_hashes`, a stored line's keys are remembered against its hashes, and a removed
    line's keys are resolved through it, so a removal without hashes still reaches the router.
    """
    global _dropped_hashes_logged, _unresolved_removals_logged
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict):
        return None
    hashes = event.get("block_hashes") or []
    if not isinstance(hashes, list):
        return None
    # bool is an int subclass: never a hash.
    valid = [
        h % _U64 for h in hashes if isinstance(h, int) and not isinstance(h, bool)
    ]
    if len(valid) != len(hashes) and not _dropped_hashes_logged:
        _dropped_hashes_logged = True
        logger.warning(
            "Skipping non-integer block_hashes in the Guard inventory (logged once); "
            "the Guard's key encoding may not be the engine's integer hash"
        )
    keys = event.get("keys")
    keys = [k for k in keys if isinstance(k, str)] if isinstance(keys, list) else []
    removed = event.get("removed") is True
    if key_hashes is not None:
        if removed:
            for key in keys:
                hash_ = key_hashes.pop(key, None)
                if hash_ is not None and hash_ not in valid:
                    valid.append(hash_)
            if not valid and not hashes and not _unresolved_removals_logged:
                _unresolved_removals_logged = True
                logger.warning(
                    "A removal in the Guard inventory names no known hash (logged once); "
                    "the router keeps holding that block until the Guard instance changes. "
                    "The inventory lines need `keys` and hashes on stored lines"
                )
        elif keys and len(keys) == len(hashes):
            for key, hash_ in zip(keys, hashes):
                if isinstance(hash_, int) and not isinstance(hash_, bool):
                    key_hashes.pop(key, None)
                    key_hashes[key] = hash_ % _U64
            while len(key_hashes) > MAX_TRACKED_KEYS:
                del key_hashes[next(iter(key_hashes))]
    if not valid:
        return None
    return ([], valid) if removed else (valid, [])


class Registrar:
    def __init__(self, publisher: DeltaPublisher, guard_endpoint: str) -> None:
        if not guard_endpoint:
            raise ValueError("guard_endpoint must not be empty")
        self._publisher = publisher
        self._endpoint_key = ENDPOINT_KEY_PREFIX + guard_endpoint
        self._key_hashes: dict[str, int] = {}
        self._instance_key = ""
        self.new_instance()

    def new_instance(self) -> None:
        """Start a new Guard instance: routers drop their holdings when they see its id."""
        self._instance_key = INSTANCE_KEY_PREFIX + uuid.uuid4().hex
        self._key_hashes.clear()

    def announce(self) -> None:
        self._publisher.publish_delta([self._endpoint_key, self._instance_key], [])

    def forward(self, lines: Iterable[str]) -> int:
        """Publish the hashes in `lines` as one delta; returns how many it published.

        A hash that appears more than once keeps only its last operation, so the delta's two
        lists never share a hash.
        """
        last: dict[int, bool] = {}  # hash -> stored?
        for line in lines:
            parsed = parse_line(line, self._key_hashes)
            if parsed is None:
                continue
            for h in parsed[0]:
                last.pop(h, None)
                last[h] = True
            for h in parsed[1]:
                last.pop(h, None)
                last[h] = False
        added = [str(h) for h, stored in last.items() if stored]
        removed = [str(h) for h, stored in last.items() if not stored]
        if added or removed:
            self._publisher.publish_delta(added, removed)
        return len(added) + len(removed)


def _replaced(file, path: str, inode: int) -> bool:
    """Whether `path` no longer names the open file, or the file was truncated."""
    try:
        status = os.stat(path)
    except FileNotFoundError:
        return True
    return status.st_ino != inode or status.st_size < file.tell()


async def follow(path: str, registrar: Registrar, poll_seconds: float = 0.2) -> None:
    """Tail `path` from its start, forwarding complete lines; waits for the file to appear.

    When the file is replaced or truncated (a restarted Guard), starts a new instance and
    re-reads the new file from its start.
    """
    while True:
        while not os.path.exists(path):
            await asyncio.sleep(poll_seconds)
        try:
            file = open(path, encoding="utf-8")
        except FileNotFoundError:
            continue
        with file:
            inode = os.fstat(file.fileno()).st_ino
            pending = ""
            while True:
                # Checked before each read, so a file that shrank below the read offset is
                # seen even when it also has new data.
                if _replaced(file, path, inode):
                    logger.info("Guard inventory file replaced; starting a new instance")
                    registrar.new_instance()
                    registrar.announce()
                    break
                chunk = file.read()
                if chunk:
                    pending += chunk
                    *lines, pending = pending.split("\n")
                    registrar.forward(lines)
                else:
                    await asyncio.sleep(poll_seconds)


async def announce_forever(registrar: Registrar, seconds: float) -> None:
    while True:
        registrar.announce()
        await asyncio.sleep(seconds)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DRAM Guard registrar (PoC)")
    parser.add_argument(
        "--guard-endpoint",
        required=True,
        help="The Guard's KV control endpoint, as workers dial it (tcp://host:port)",
    )
    parser.add_argument(
        "--inventory-jsonl", required=True, help="The Guard's inventory JSONL path"
    )
    parser.add_argument(
        "--namespace",
        default=None,
        help="Defaults to DYN_NAMESPACE; DYN_NAMESPACE_WORKER_SUFFIX is appended, as workers do",
    )
    parser.add_argument("--announce-seconds", type=float, default=10.0)
    args = parser.parse_args(argv)
    from dynamo.common.utils.namespace import get_worker_namespace  # needs the bindings

    # The router host subscribes in the workers' namespace, which carries the worker suffix.
    args.namespace = get_worker_namespace(args.namespace)
    return args


def main() -> None:
    # Imported here so the parsing above runs without the built bindings.
    import uvloop

    from dynamo.llm import MultimodalEmbeddingCachePublisher
    from dynamo.runtime import DistributedRuntime, dynamo_worker
    from dynamo.runtime.logging import configure_dynamo_logging

    configure_dynamo_logging()
    args = parse_args()

    @dynamo_worker()
    async def worker(runtime: DistributedRuntime) -> None:
        publisher = MultimodalEmbeddingCachePublisher()
        await publisher.create_endpoint(
            runtime.endpoint(f"{args.namespace}.{COMPONENT}.{ENDPOINT}")
        )
        registrar = Registrar(publisher, args.guard_endpoint)
        logger.info(
            "DRAM Guard registrar: %s from %s",
            args.guard_endpoint,
            args.inventory_jsonl,
        )
        await asyncio.gather(
            announce_forever(registrar, args.announce_seconds),
            follow(args.inventory_jsonl, registrar),
        )

    uvloop.run(worker())
