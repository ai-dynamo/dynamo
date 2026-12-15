# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from dynamo.dram_guard.registrar import Registrar, parse_args, parse_line

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
]


class _Publisher:
    def __init__(self) -> None:
        self.deltas: list[tuple[list[str], list[str]]] = []

    def publish_delta(self, added_keys: list[str], removed_keys: list[str]) -> None:
        self.deltas.append((added_keys, removed_keys))


def _line(hashes, removed=False, keys=None) -> str:
    # The KVCR Guard's inventory line; only removed and block_hashes are read.
    return json.dumps(
        {
            "guard_index": 0,
            "keys": keys or ["ab"],
            "tier": "dram",
            "removed": removed,
            "block_hashes": hashes,
        }
    )


def test_parse_line_keeps_integer_hashes_only():
    assert parse_line(_line([1, None, "ff", True, -1])) == ([1, 2**64 - 1], [])
    assert parse_line(_line([5], removed=True)) == ([], [5])
    assert parse_line(_line(None)) is None
    assert parse_line("not json") is None


def test_registrar_announces_and_forwards_one_delta():
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.announce()
    published = registrar.forward([_line([1, 2]), "", _line([3], removed=True)])
    assert published == 3
    announced, _ = publisher.deltas[0]
    assert announced[0] == "endpoint=tcp://guard:23280"
    assert announced[1].startswith("instance=")
    assert publisher.deltas[1:] == [(["1", "2"], ["3"])]
    assert registrar.forward([_line(None)]) == 0
    assert len(publisher.deltas) == 2


def test_forward_keeps_the_last_operation_per_hash():
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.forward(
        [
            _line([7], removed=True),
            _line([7]),
            _line([8]),
            _line([8], removed=True),
        ]
    )
    assert publisher.deltas == [(["7"], ["8"])]


def test_parse_line_logs_dropped_hashes_once(caplog):
    from dynamo.dram_guard import registrar

    registrar._dropped_hashes_logged = False
    with caplog.at_level("WARNING", logger=registrar.logger.name):
        parse_line(_line(["ff"]))
        parse_line(_line(["ee"]))
    assert len(caplog.records) == 1


def test_removal_without_hashes_resolves_through_keys():
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.forward([_line([11, 12], keys=["k1", "k2"])])
    # A capacity-only Guard writes removals with null block_hashes.
    registrar.forward([_line(None, removed=True, keys=["k2", "unknown"])])
    assert publisher.deltas == [(["11", "12"], []), ([], ["12"])]
    # The key is forgotten once removed.
    assert registrar.forward([_line(None, removed=True, keys=["k2"])]) == 0


def test_key_map_is_bounded(monkeypatch):
    from dynamo.dram_guard import registrar as module

    monkeypatch.setattr(module, "MAX_TRACKED_KEYS", 2)
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.forward([_line([1, 2, 3], keys=["a", "b", "c"])])
    assert len(registrar._key_hashes) == 2
    assert registrar.forward([_line(None, removed=True, keys=["a"])]) == 0


def test_new_instance_changes_the_announced_id_and_forgets_keys():
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")
    registrar.forward([_line([1], keys=["a"])])
    registrar.announce()
    registrar.new_instance()
    registrar.announce()
    assert publisher.deltas[1][0][1] != publisher.deltas[2][0][1]
    assert registrar._key_hashes == {}


def test_follow_reopens_a_replaced_file(tmp_path):
    import asyncio
    import os

    from dynamo.dram_guard.registrar import follow

    path = tmp_path / "inventory.jsonl"
    path.write_text(_line([1]) + "\n")
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")

    async def run():
        task = asyncio.create_task(follow(str(path), registrar, poll_seconds=0.01))
        await asyncio.sleep(0.1)
        first = registrar._instance_key
        # A restarted Guard: new file at the same path, hashes start over.
        os.unlink(path)
        path.write_text(_line([2]) + "\n")
        await asyncio.sleep(0.2)
        task.cancel()
        return first

    first = asyncio.run(run())
    assert registrar._instance_key != first
    assert (["1"], []) in publisher.deltas
    assert (["2"], []) in publisher.deltas


def test_follow_reopens_a_truncated_file(tmp_path):
    import asyncio

    from dynamo.dram_guard.registrar import follow

    path = tmp_path / "inventory.jsonl"
    path.write_text(_line([1]) + "\n" + _line([3]) + "\n")
    publisher = _Publisher()
    registrar = Registrar(publisher, "tcp://guard:23280")

    async def run():
        task = asyncio.create_task(follow(str(path), registrar, poll_seconds=0.01))
        await asyncio.sleep(0.1)
        path.write_text(_line([2]) + "\n")
        await asyncio.sleep(0.2)
        task.cancel()

    asyncio.run(run())
    assert (["2"], []) in publisher.deltas


def test_namespace_follows_the_worker_namespace(monkeypatch):
    argv = ["--guard-endpoint", "tcp://g:1", "--inventory-jsonl", "/x"]
    monkeypatch.setenv("DYN_NAMESPACE", "ns")
    monkeypatch.setenv("DYN_NAMESPACE_WORKER_SUFFIX", "abc")
    assert parse_args(argv).namespace == "ns-abc"
    assert parse_args(argv + ["--namespace", "other"]).namespace == "other-abc"
    monkeypatch.delenv("DYN_NAMESPACE_WORKER_SUFFIX")
    assert parse_args(argv).namespace == "ns"
