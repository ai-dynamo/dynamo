# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA device ordinals map to NVML devices through CUDA_VISIBLE_DEVICES."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from _deps import HAS_GMS

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

import gpu_memory_service.common.vmm as vmm
from gpu_memory_service.common import utils
from gpu_memory_service.common.vmm import VMMDeviceType, cuda_utils

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
]

_GPU_UUIDS = ("GPU-aa11", "GPU-aa22", "GPU-cc33", "GPU-dd44")
_MIG_UUID = "MIG-ee55"


class FakeNvml:
    class NVMLError(Exception):
        pass

    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        pass

    def nvmlDeviceGetCount(self) -> int:
        return len(_GPU_UUIDS)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        return _GPU_UUIDS[index]

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
        if uuid not in (*_GPU_UUIDS, _MIG_UUID):
            raise self.NVMLError("Not Found")
        return uuid

    def nvmlDeviceGetUUID(self, handle: str) -> str:
        return handle

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> SimpleNamespace:
        return SimpleNamespace(free=100 + _GPU_UUIDS.index(handle), total=1000)


@pytest.fixture
def nvml(monkeypatch) -> Iterator[FakeNvml]:
    fake = FakeNvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(vmm, "get_vmm_device_type", lambda: VMMDeviceType.CUDA)
    monkeypatch.setenv("GMS_SOCKET_DIR", "/run/gms")
    utils.invalidate_uuid_cache()
    yield fake
    utils.invalidate_uuid_cache()


@pytest.mark.parametrize("visible", [None, ""])
def test_ordinal_is_the_nvml_index_without_visible_devices(monkeypatch, nvml, visible):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

    assert utils.get_socket_path(2) == "/run/gms/gms_GPU-cc33_weights.sock"
    assert cuda_utils.cuda_device_memory_info(2) == (102, 1000)
    assert cuda_utils.list_cuda_devices() == [0, 1, 2, 3]


def test_ordinal_maps_through_an_index_entry(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")

    assert utils.get_socket_path(0) == "/run/gms/gms_GPU-cc33_weights.sock"
    assert utils.get_socket_path(1, "kv_cache") == "/run/gms/gms_GPU-aa11_kv_cache.sock"
    assert cuda_utils.cuda_device_memory_info(0) == (102, 1000)
    assert cuda_utils.list_cuda_devices() == [0, 1]


@pytest.mark.parametrize("entry", ["GPU-dd44", "GPU-d", _MIG_UUID])
def test_ordinal_maps_through_a_uuid_or_unique_prefix(monkeypatch, nvml, entry):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{entry},GPU-aa2")

    expected = _MIG_UUID if entry == _MIG_UUID else "GPU-dd44"
    assert utils.get_socket_path(0) == f"/run/gms/gms_{expected}_weights.sock"
    assert utils.get_socket_path(1) == "/run/gms/gms_GPU-aa22_weights.sock"
    assert cuda_utils.list_cuda_devices() == [0, 1]


def test_ordinal_outside_the_visible_devices_is_refused(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    with pytest.raises(ValueError, match="CUDA device 1 is not visible"):
        utils.get_socket_path(1)


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("GPU-aa", "'GPU-aa' is a prefix of 2 GPU UUIDs"),
        ("GPU-ff", "'GPU-ff' matches no GPU or MIG UUID"),
        ("99", "'99' is not one of the 4 NVML devices"),
    ],
)
def test_entries_from_one_naming_no_device_are_not_visible(
    monkeypatch, nvml, entry, reason
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"GPU-cc33,{entry},0")

    assert utils.get_socket_path(0) == "/run/gms/gms_GPU-cc33_weights.sock"
    assert cuda_utils.list_cuda_devices() == [0]
    with pytest.raises(ValueError, match=re.escape(f"entry 1 ({reason})")):
        utils.get_socket_path(2)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", entry)
    with pytest.raises(SystemExit, match="no nvidia devices found"):
        cuda_utils.list_cuda_devices()


def test_entries_after_an_empty_or_negative_one_are_not_visible(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,-1,2")
    assert utils.visible_cuda_devices() == ["1"]
    assert cuda_utils.list_cuda_devices() == [0]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(SystemExit, match="no nvidia devices found"):
        cuda_utils.list_cuda_devices()
