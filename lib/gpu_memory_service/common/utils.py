# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared utilities for GPU Memory Service."""

import logging
import os
import tempfile
from types import ModuleType
from typing import Any, NoReturn

logger = logging.getLogger(__name__)


# Canonical names for GMS-related environment variables. Defined here so
# operator code, launcher code, and engine integration code all reference
# one source of truth — keeping these in lockstep with the Go-side
# constants in deploy/operator/internal/gms/gms.go.
ENV_SCRATCH_KV_ENABLED = "DYN_GMS_SCRATCH_KV_ENABLED"
ENV_VMM_GRANULARITY = "DYN_GMS_VMM_GRANULARITY"

# Production GMS tags: the per-GPU server child and every engine integration
# serve exactly these logical memory pools, one UDS socket per (device, tag).
GMS_TAGS = ("weights", "kv_cache")

_TRUTHY = ("true", "1", "yes")


def is_truthy_env(name: str) -> bool:
    """True when the named env var is set to a recognized truthy string."""
    return os.environ.get(name, "").lower() in _TRUTHY


def is_scratch_kv_enabled() -> bool:
    """True when this engine should use two-phase (scratch → real) KV allocation."""
    return is_truthy_env(ENV_SCRATCH_KV_ENABLED)


def fail(message: str, *args, exc_info=None) -> NoReturn:
    logger.critical(message, *args, exc_info=exc_info)
    logging.shutdown()
    os._exit(1)


_uuid_cache: dict[int, str] = {}


def invalidate_uuid_cache() -> None:
    """Clear cached GPU UUIDs. Call after CRIU restore when GPU assignment may change."""
    _uuid_cache.clear()


def visible_cuda_devices() -> list[str] | None:
    """Return the ``CUDA_VISIBLE_DEVICES`` entries, or None when it is unset or empty.

    Entry ``i`` names the GPU behind CUDA device ordinal ``i``: an NVML index (which
    assumes ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, as the unset case always has), a GPU
    UUID or a unique prefix of one, or a MIG UUID. Like CUDA, the list ends at the
    first empty or negative entry, so ``CUDA_VISIBLE_DEVICES=-1`` makes no device
    visible. An entry that names no device also ends it; see ``nvml_device_handles``.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return None
    entries: list[str] = []
    for entry in visible.split(","):
        entry = entry.strip()
        if not entry or entry.startswith("-"):
            break
        entries.append(entry)
    return entries


def _nvml_entry_handle(pynvml: ModuleType, entry: str) -> Any:
    """Return the NVML handle of one ``CUDA_VISIBLE_DEVICES`` entry.

    Raises ValueError for an entry CUDA would reject: an index NVML does not have, a
    UUID prefix that matches no GPU or several, or an unknown MIG UUID.
    """
    count = pynvml.nvmlDeviceGetCount()
    if entry.isdecimal():
        if int(entry) >= count:
            raise ValueError(f"{entry!r} is not one of the {count} NVML devices")
        return pynvml.nvmlDeviceGetHandleByIndex(int(entry))
    # NVML wants the full UUID; CUDA also accepts a unique prefix of a GPU UUID.
    gpus = [pynvml.nvmlDeviceGetHandleByIndex(index) for index in range(count)]
    matches = [gpu for gpu in gpus if pynvml.nvmlDeviceGetUUID(gpu).startswith(entry)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"{entry!r} is a prefix of {len(matches)} GPU UUIDs")
    try:
        return pynvml.nvmlDeviceGetHandleByUUID(entry)
    except pynvml.NVMLError as error:
        raise ValueError(f"{entry!r} matches no GPU or MIG UUID") from error


def nvml_device_handles(pynvml: ModuleType) -> list[Any] | None:
    """Return the NVML handles of the CUDA-visible devices in CUDA ordinal order.

    Returns None when ``CUDA_VISIBLE_DEVICES`` is unset or empty. Like CUDA, the list
    stops before the first entry that names no device.
    """
    entries = visible_cuda_devices()
    if entries is None:
        return None
    handles = []
    for entry in entries:
        try:
            handles.append(_nvml_entry_handle(pynvml, entry))
        except ValueError:
            break
    return handles


def nvml_device_handle(pynvml: ModuleType, device: int) -> Any:
    """Return the NVML handle of CUDA device ordinal ``device``.

    CUDA ordinals follow ``CUDA_VISIBLE_DEVICES``; NVML indices do not, because NVML
    always enumerates every GPU the process can open. A process started with
    ``CUDA_VISIBLE_DEVICES=2`` runs on ``cuda:0``, which is NVML device 2. With the
    variable unset or empty, ``device`` is the NVML index.
    """
    entries = visible_cuda_devices()
    if entries is None:
        return pynvml.nvmlDeviceGetHandleByIndex(device)
    if not 0 <= device < len(entries):
        raise ValueError(
            f"CUDA device {device} is not visible "
            f"(CUDA_VISIBLE_DEVICES names {len(entries)} devices)"
        )
    # CUDA ignores every entry after one that names no device.
    for position, entry in enumerate(entries[: device + 1]):
        try:
            handle = _nvml_entry_handle(pynvml, entry)
        except ValueError as error:
            raise ValueError(
                f"CUDA device {device} is not visible: CUDA_VISIBLE_DEVICES entry "
                f"{position} ({error}) ends the visible list"
            ) from error
    return handle


def get_socket_path(device: int, tag: str = "weights") -> str:
    """Get GMS socket path for the given GPU device and tag.

    The socket path is based on GPU UUID, making it stable across different
    device-visibility configurations. UUIDs are cached per device index.

    The device type (CUDA vs XPU) is auto-detected via ``get_vmm_device_type()``.

    Args:
        device: Device ordinal; on CUDA it is numbered through
            ``CUDA_VISIBLE_DEVICES``.

    Returns:
        Socket path
        (e.g., "<tempdir>/gms_GPU-12345678-1234-1234-1234-123456789abc_weights.sock").
    """
    uuid = _uuid_cache.get(device)
    if uuid is None:
        from gpu_memory_service.common.vmm import VMMDeviceType, get_vmm_device_type

        if get_vmm_device_type() == VMMDeviceType.XPU:
            from gpu_memory_service.common.vmm import _sycl_vmm

            _sycl_vmm.ensure_initialized()
            uuid = _sycl_vmm.device_uuid(device)
        else:
            import pynvml

            pynvml.nvmlInit()
            try:
                uuid = pynvml.nvmlDeviceGetUUID(nvml_device_handle(pynvml, device))
            finally:
                pynvml.nvmlShutdown()
        _uuid_cache[device] = uuid
    socket_dir = os.environ.get("GMS_SOCKET_DIR") or tempfile.gettempdir()
    return os.path.join(socket_dir, f"gms_{uuid}_{tag}.sock")


def align_to_granularity(size: int, granularity: int) -> int:
    """Align size up to VMM granularity.

    Args:
        size: Size in bytes
        granularity: Allocation granularity

    Returns:
        Aligned size
    """
    return ((size + granularity - 1) // granularity) * granularity
