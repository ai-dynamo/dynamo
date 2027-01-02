# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the worker, capture Job and shadow contracts without starting CUDA."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamo.vllm import graph_archive
from dynamo.vllm.graph_archive import ArchiveExists, archive_start

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.timeout(30),
]


@dataclass
class Transfer:
    engine_id: str
    kv_role: str = "kv_consumer"
    kv_connector: str = "NixlConnector"
    kv_buffer_device: str = "cuda"
    kv_connector_module_path: str | None = None
    kv_connector_extra_config: dict = field(default_factory=dict)


@dataclass
class EngineArgs:
    model: str = "example"
    tensor_parallel_size: int = 2
    data_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    num_gpu_blocks_override: int = 512
    load_format: str = "auto"
    master_port: int = 0
    model_loader_extra_config: dict = field(default_factory=dict)
    cuda_graph_persistence: str | None = None
    cuda_graph_persistence_config: str | None = None
    compilation_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            cuda_graph_persistence=None, cuda_graph_persistence_config=None
        )
    )
    enforce_eager = enable_dbo = enable_lora = enable_sleep_mode = False
    speculative_config = spec_method = distributed_executor_backend = None
    kv_transfer_config: Transfer | None = None
    all2all_backend = None


@pytest.fixture(autouse=True)
def isolate_launch(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("VLLM_", "DYN_", "FOUNDRY_", "GMS_")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(graph_archive, "_devices", lambda: ["driver", "device"])
    monkeypatch.setattr(graph_archive.importlib.metadata, "version", lambda name: "1.0")
    sockets = tmp_path / "sockets"
    sockets.mkdir()
    monkeypatch.setenv("GMS_SOCKET_DIR", str(sockets))


def workspace(args):
    toml = Path(args.cuda_graph_persistence_config).read_text()
    return Path(json.loads(toml.removeprefix("workspace_root = ")))


def write_ranks(args, count=2):
    assert args.cuda_graph_persistence == "save"
    for rank in range(count):
        path = workspace(args) / f"rank_{rank}"
        path.mkdir()
        (path / "save_complete.json").write_text("{}")
        (path / "kv_cache_budget.json").write_text('{"available_bytes": 123}')


def test_job_publishes_to_read_only_workers_once(tmp_path):
    args = EngineArgs()
    store = str(tmp_path / "shared")
    with archive_start(args, store, save=False, shadow=False):
        assert args.cuda_graph_persistence is None
    assert not Path(store).exists()
    with archive_start(args, store, save=True, shadow=False):
        assert args.cuda_graph_persistence_config is not None
        config = Path(args.cuda_graph_persistence_config)
        write_ranks(args)
        consumer = EngineArgs()
        with archive_start(consumer, store, save=False, shadow=False):
            assert consumer.cuda_graph_persistence is None
            assert not list(Path(store).glob("*/manifest.json"))
    assert not config.exists()
    assert args.cuda_graph_persistence is None
    with pytest.raises(ArchiveExists), archive_start(
        args, store, save=True, shadow=False
    ):
        pytest.fail("a second Job should never start the engine")
    before = set(Path(store).rglob("*"))
    with archive_start(args, store, save=False, shadow=False):
        assert args.cuda_graph_persistence == "load"
        assert (workspace(args) / "manifest.json").is_file()
    assert before == set(Path(store).rglob("*"))
    args.num_gpu_blocks_override += 1
    with archive_start(args, store, save=False, shadow=False):
        assert args.cuda_graph_persistence is None


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_nixl_archive_preserves_endpoint_and_separates_roles(tmp_path, role):
    store = str(tmp_path)
    job = EngineArgs(kv_transfer_config=Transfer("job", role))
    with archive_start(job, store, save=True, shadow=False):
        write_ranks(job)
    worker = EngineArgs(kv_transfer_config=Transfer("worker", role))
    with archive_start(worker, store, save=False, shadow=False):
        assert worker.cuda_graph_persistence == "load"
        assert worker.kv_transfer_config.engine_id == "worker"
    assert job.kv_transfer_config.engine_id == "job"
    other = "kv_producer" if role == "kv_consumer" else "kv_consumer"
    for transfer in (
        None,
        Transfer("worker", other),
        Transfer("worker", role, kv_connector_extra_config={"backends": ["UCX"]}),
    ):
        worker.kv_transfer_config = transfer
        with archive_start(worker, store, save=False, shadow=False):
            assert worker.cuda_graph_persistence is None


@pytest.mark.parametrize(
    "options",
    [
        {"kv_connector": "MultiConnector"},
        {"kv_connector_module_path": "custom"},
        {"kv_buffer_device": "cpu"},
        {"kv_role": "kv_both"},
        {"kv_connector_extra_config": {"transfer_mode": "push"}},
        {"kv_connector_extra_config": {"bidirectional_kv_xfer": True}},
    ],
)
def test_unsupported_transfer_refused_before_archive_lookup(tmp_path, options):
    args = EngineArgs(kv_transfer_config=Transfer("worker", **options))
    store = tmp_path / "store"
    with pytest.raises(ValueError, match="NixlConnector"), archive_start(
        args, str(store), save=False, shadow=False
    ):
        pytest.fail("invalid engine started")
    assert not store.exists()


def test_shadow_uses_same_store_without_loading_an_ordinary_archive(
    tmp_path, monkeypatch
):
    store = str(tmp_path / "shared")
    args = EngineArgs()
    with archive_start(args, store, save=True, shadow=False):
        write_ranks(args)
    args.load_format = "gms"
    with archive_start(args, store, save=False, shadow=True):
        assert args.cuda_graph_persistence is None
    reader = EngineArgs(
        load_format="gms",
        model_loader_extra_config={"gms_read_only": True},
        master_port=1,
    )
    with archive_start(reader, store, save=False, shadow=True):
        assert reader.model_loader_extra_config["gms_graph_archive"]
        write_ranks(reader)
    assert reader.model_loader_extra_config == {"gms_read_only": True}
    with archive_start(reader, store, save=False, shadow=True):
        assert reader.cuda_graph_persistence == "load"
        path = workspace(reader)
    with archive_start(args, store, save=False, shadow=True):
        assert args.cuda_graph_persistence == "load"
        assert workspace(args) == path
    monkeypatch.setenv("DYN_GMS_SCRATCH_KV_ENABLED", "1")
    with archive_start(args, store, save=False, shadow=True):
        assert args.cuda_graph_persistence is None
    monkeypatch.delenv("DYN_GMS_SCRATCH_KV_ENABLED")
    monkeypatch.setenv("GMS_SOCKET_DIR", str(tmp_path / "other-pod"))
    with archive_start(args, store, save=False, shadow=True):
        assert args.cuda_graph_persistence is None


def test_failed_job_and_incomplete_rank_stay_unpublished(tmp_path):
    args = EngineArgs()
    store = str(tmp_path)
    with pytest.raises(RuntimeError, match="engine failed"), archive_start(
        args, store, save=True, shadow=False
    ):
        write_ranks(args)
        raise RuntimeError("engine failed")
    assert args.cuda_graph_persistence_config is None
    with pytest.raises(RuntimeError, match="every rank"), archive_start(
        args, store, save=True, shadow=False
    ):
        write_ranks(args, 1)
        rank = workspace(args) / "rank_1"
        rank.mkdir()
        (rank / "final_alloc_offset.json").write_text("{}")
    with archive_start(args, store, save=False, shadow=False):
        assert args.cuda_graph_persistence is None


def test_disabled_and_missing_interface(tmp_path):
    args = SimpleNamespace(**vars(EngineArgs()))
    del args.cuda_graph_persistence
    with archive_start(args, None, save=False, shadow=False):
        assert not hasattr(args, "cuda_graph_persistence")
    with archive_start(args, str(tmp_path), save=False, shadow=False):
        assert not hasattr(args, "cuda_graph_persistence")
    with pytest.raises(RuntimeError, match="--cuda-graph-persistence"), archive_start(
        args, str(tmp_path), save=True, shadow=False
    ):
        pytest.fail("capture must fail on an unsupported image")


@pytest.mark.parametrize(
    "save,shadow,options,match",
    [
        (True, True, {"load_format": "gms"}, "cannot be a capture Job"),
        (False, False, {"load_format": "gms"}, "gms-shadow-mode"),
        (
            False,
            True,
            {"load_format": "gms", "num_gpu_blocks_override": None},
            "stable KV",
        ),
        (False, False, {"cuda_graph_persistence": "save"}, "persistence flags"),
        (False, False, {"enforce_eager": True}, "require CUDA graphs"),
        (
            False,
            True,
            {"load_format": "gms", "kv_transfer_config": Transfer("shadow")},
            "GMS shadow",
        ),
        (True, False, {"pipeline_parallel_size": 2}, "pipeline parallelism"),
    ],
)
def test_incompatible_settings_refused(tmp_path, save, shadow, options, match):
    args = EngineArgs()
    for name, value in options.items():
        setattr(args, name, value)
    with pytest.raises(ValueError, match=match), archive_start(
        args, str(tmp_path), save=save, shadow=shadow
    ):
        pytest.fail("invalid engine started")


def test_missing_gpu_identity_falls_back_only_for_consumers(tmp_path, monkeypatch):
    def unavailable():
        raise RuntimeError("no NVML")

    monkeypatch.setattr(graph_archive, "_devices", unavailable)
    args = EngineArgs()
    with archive_start(args, str(tmp_path), save=False, shadow=False):
        assert args.cuda_graph_persistence is None
    with pytest.raises(RuntimeError, match="no NVML"), archive_start(
        args, str(tmp_path), save=True, shadow=False
    ):
        pytest.fail("capture needs an identity")
