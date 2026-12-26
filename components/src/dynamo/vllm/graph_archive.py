# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a graph archive before vLLM resolves its persistence settings."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import json
import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from dynamo.vllm.archive_store import ArchiveMode, GraphArchive, archive_key

try:
    import pynvml
except ImportError:
    pynvml = None

logger = logging.getLogger(__name__)


class ArchiveExists(Exception):
    """A capture Job found a finished archive and can exit before engine startup."""


def _devices() -> list:
    """Resolve CUDA visibility without creating a CUDA context in the parent."""
    if pynvml is None:
        raise RuntimeError("CUDA graph archives need nvidia-ml-py")
    try:
        return _nvml_devices()
    except pynvml.NVMLError as exc:
        raise RuntimeError(f"Cannot identify the GPU: {exc}") from exc


def _nvml_devices() -> list:
    pynvml.nvmlInit()
    try:
        devices = []
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ids = (
            visible.split(",")
            if visible
            else map(str, range(pynvml.nvmlDeviceGetCount()))
        )
        for device in ids:
            device = device.strip()
            handle = (
                pynvml.nvmlDeviceGetHandleByIndex(int(device))
                if device.isdigit()
                else pynvml.nvmlDeviceGetHandleByUUID(device)
            )
            devices.append(
                (
                    pynvml.nvmlDeviceGetName(handle),
                    pynvml.nvmlDeviceGetCudaComputeCapability(handle),
                    pynvml.nvmlDeviceGetMemoryInfo(handle).total,
                )
            )
        return [pynvml.nvmlSystemGetDriverVersion(), devices]
    finally:
        pynvml.nvmlShutdown()


def _identity(args: Any, shadow: bool) -> dict:
    # Drop per-process settings so both failover containers and the capture
    # Job agree. Foundry separately checks the resolved config and GPU layout.
    ignore = {
        "master_addr",
        "master_port",
        "data_parallel_address",
        "data_parallel_rpc_port",
        "mm_shm_cache_buffer_name",
        "served_model_name",
        "hf_token",
        "kv_events_config",
        "disable_log_stats",
        "enable_log_requests",
        "model_loader_extra_config",
    }
    engine = {
        f.name: getattr(args, f.name)
        for f in dataclasses.fields(args)
        if f.name not in ignore
    }
    transfer = args.kv_transfer_config
    if transfer is not None:
        # Each NIXL endpoint needs a unique ID, even when its graphs match a
        # capture Job. Keep the live config intact, including the generated ID.
        engine["kv_transfer_config"] = {
            f.name: getattr(transfer, f.name)
            for f in dataclasses.fields(transfer)
            if f.name != "engine_id"
        }
    engine["loader"] = {
        k: v
        for k, v in (args.model_loader_extra_config or {}).items()
        if k not in {"gms_read_only", "gms_ro_connect_timeout_ms"}
    }
    env = {
        k: v
        for k, v in os.environ.items()
        if k.startswith("VLLM_")
        and not k.endswith(("_ADDR", "_PORT", "_HOST", "_IP"))
        and k not in {"VLLM_CACHE_ROOT", "VLLM_API_KEY", "VLLM_DIST_IDENT"}
    }
    versions: dict[str, str | None] = {}
    for name in (
        "vllm",
        "torch",
        "foundry-core",
        "ai-dynamo",
        "gpu-memory-service",
        "flashinfer-python",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    # Never persist raw launch settings or environment variables.
    return {
        "shadow": shadow,
        "devices": _devices(),
        "versions": versions,
        "scratch_kv": shadow and os.environ.get("DYN_GMS_SCRATCH_KV_ENABLED") == "1",
        "config": archive_key({"engine": engine, "env": env}, ()),
    }


def _check_args(args: Any, shadow: bool, save: bool) -> None:
    if save and shadow:
        raise ValueError("A GMS shadow captures in place and cannot be a capture Job")
    if (args.load_format == "gms") != shadow:
        raise ValueError("GMS archives require --gms-shadow-mode and --load-format gms")
    if shadow and args.num_gpu_blocks_override is None:
        raise ValueError(
            "GMS graph archives require --num-gpu-blocks-override for a stable KV layout"
        )
    if os.environ.get("DYN_SNAPSHOT_CONTROL_DIR"):
        raise ValueError("Snapshot already contains the CUDA graphs")
    if (
        args.enforce_eager
        or args.data_parallel_size != 1
        or args.pipeline_parallel_size != 1
    ):
        raise ValueError(
            "Graph archives require CUDA graphs without data or pipeline parallelism"
        )
    if (
        args.enable_dbo
        or args.speculative_config
        or args.spec_method
        or args.enable_lora
    ):
        raise ValueError(
            "Graph archives do not support DBO, speculative decoding or LoRA"
        )
    if args.distributed_executor_backend not in (None, "mp", "uni"):
        raise ValueError("Graph archives require a local vLLM executor")
    transfer = args.kv_transfer_config
    if transfer is not None:
        if shadow:
            raise ValueError("GMS shadow graph archives do not support KV transfer")
        if (
            transfer.kv_connector != "NixlConnector"
            or transfer.kv_connector_module_path is not None
            or transfer.kv_role not in ("kv_producer", "kv_consumer")
            or transfer.kv_buffer_device != "cuda"
            or transfer.kv_connector_extra_config.get("transfer_mode", "pull") != "pull"
            or transfer.kv_connector_extra_config.get("bidirectional_kv_xfer", False)
        ):
            raise ValueError(
                "Graph archives require the built-in NixlConnector with CUDA "
                "buffers and one-way pull transfer for kv_producer or kv_consumer"
            )
    if args.enable_sleep_mode or args.all2all_backend in (
        "deepep_low_latency",
        "deepep_high_throughput",
        "nixl_ep",
    ):
        raise ValueError("Unsupported graph archive memory layout or transfer backend")
    if os.environ.get("FOUNDRY_VLLM_CONFIG") or os.environ.get("FOUNDRY_VLLM_MODE"):
        raise ValueError("The graph archive manages the Foundry configuration")


@contextlib.contextmanager
def archive_start(
    args: Any, directory: str | None, *, save: bool, shadow: bool
) -> Iterator[None]:
    """Scope vLLM's persistence flags and TOML to engine startup.

    Ordinary consumers never write to the store. GMS readers can publish
    their own capture because an external Job cannot import pod-local weights.
    """
    if not directory:
        if save:
            raise ValueError("--cuda-graph-archive-save requires --cuda-graph-archive")
        yield
        return

    if not hasattr(args, "cuda_graph_persistence"):
        if save:
            raise RuntimeError("Capture needs vLLM with --cuda-graph-persistence")
        logger.warning("vLLM lacks --cuda-graph-persistence, starting natively")
        yield
        return
    _check_args(args, shadow, save)
    if (
        args.cuda_graph_persistence
        or args.cuda_graph_persistence_config
        or args.compilation_config.cuda_graph_persistence
        or args.compilation_config.cuda_graph_persistence_config
    ):
        raise ValueError("Use either a managed graph archive or vLLM persistence flags")

    try:
        identity = _identity(args, shadow)
    except RuntimeError as exc:
        if save:
            raise
        logger.warning("Starting without a CUDA graph archive: %s", exc)
        yield
        return
    archive = GraphArchive(
        Path(directory).absolute(), identity, range(args.tensor_parallel_size)
    )
    ready = None
    read_only = False
    if shadow:
        # A PVC can predate this pod. Never make the first writer try a
        # reader's archive. A successful shadow startup leaves a pod-local
        # hint for a replacement writer. The granted lock is still checked.
        read_only = bool((args.model_loader_extra_config or {}).get("gms_read_only"))
        sockets = os.environ.get("GMS_SOCKET_DIR")
        if sockets:
            ready = Path(sockets) / f"graph-{archive.key}.ready"
        if not read_only and (ready is None or not ready.is_file()):
            yield
            return
        mode = archive.plan(read_only=read_only)
    elif save:
        mode = archive.plan(read_only=True)
        if mode == ArchiveMode.LOAD:
            archive.commit()
            raise ArchiveExists
        if mode != ArchiveMode.SAVE:
            raise RuntimeError("Cannot acquire CUDA graph archive for capture")
    elif archive.readable():
        mode = ArchiveMode.LOAD
    else:
        logger.info("No matching graph archive at %s, starting natively", archive.path)
        yield
        return
    if mode == ArchiveMode.NATIVE:
        yield
        return

    workspace = archive.workspace or archive.path
    previous = args.model_loader_extra_config
    try:
        with tempfile.TemporaryDirectory(prefix="dynamo-graph-") as temp:
            path = Path(temp) / "foundry.toml"
            path.write_text(f"workspace_root = {json.dumps(str(workspace))}\n")
            args.cuda_graph_persistence = mode.value
            args.cuda_graph_persistence_config = str(path)
            if shadow:
                args.model_loader_extra_config = dict(
                    previous or {}, gms_graph_archive=True
                )
            logger.info("CUDA graph archive %s at %s", mode.value, workspace)
            yield
    except BaseException as exc:
        archive.abort(str(exc))
        raise
    finally:
        args.cuda_graph_persistence = args.cuda_graph_persistence_config = None
        args.model_loader_extra_config = previous

    archive.commit()
    if save and not archive.readable():
        raise RuntimeError(
            "Foundry did not complete the CUDA graph archive on every rank"
        )
    if ready is not None and read_only and archive.readable():
        try:
            ready.touch(mode=0o600)
        except OSError as exc:
            logger.warning("Cannot record local shadow startup: %s", exc)
