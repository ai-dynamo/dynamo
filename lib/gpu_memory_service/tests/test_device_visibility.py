# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA device ordinals map to NVML devices through CUDA_VISIBLE_DEVICES."""

from __future__ import annotations

import sys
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

# NVML enumerates four GPUs; the handle of NVML device i is "nvml-i".
_UUIDS = ["GPU-aaaa", "GPU-bbbb", "GPU-cccc", "GPU-dddd"]


class FakeNvml:
    def __init__(self) -> None:
        self.lookups: list[tuple[str, object]] = []

    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        pass

    def nvmlDeviceGetCount(self) -> int:
        return len(_UUIDS)

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        self.lookups.append(("index", index))
        return f"nvml-{index}"

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
        self.lookups.append(("uuid", uuid))
        return f"nvml-{_UUIDS.index(uuid)}"

    def nvmlDeviceGetUUID(self, handle: str) -> str:
        return _UUIDS[int(handle.removeprefix("nvml-"))]

    def nvmlDeviceGetMemoryInfo(self, handle: str) -> SimpleNamespace:
        index = int(handle.removeprefix("nvml-"))
        return SimpleNamespace(free=100 + index, total=1000)


@pytest.fixture
def nvml(monkeypatch) -> FakeNvml:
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

    assert utils.get_socket_path(2) == "/run/gms/gms_GPU-cccc_weights.sock"
    assert cuda_utils.cuda_device_memory_info(2) == (102, 1000)
    assert cuda_utils.list_cuda_devices() == [0, 1, 2, 3]


def test_ordinal_maps_through_an_index_entry(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")

    assert utils.get_socket_path(0) == "/run/gms/gms_GPU-cccc_weights.sock"
    assert utils.get_socket_path(1, "kv_cache") == "/run/gms/gms_GPU-aaaa_kv_cache.sock"
    assert cuda_utils.cuda_device_memory_info(0) == (102, 1000)
    assert cuda_utils.list_cuda_devices() == [0, 1]
    assert nvml.lookups[:2] == [("index", 2), ("index", 0)]


def test_ordinal_maps_through_a_uuid_entry(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-dddd")

    assert utils.get_socket_path(0) == "/run/gms/gms_GPU-dddd_weights.sock"
    assert nvml.lookups == [("uuid", "GPU-dddd")]
    assert cuda_utils.list_cuda_devices() == [0]


def test_ordinal_outside_the_visible_devices_is_refused(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    with pytest.raises(ValueError, match="CUDA device 1 is not visible"):
        utils.get_socket_path(1)
    assert nvml.lookups == []


def test_entries_after_an_invalid_one_are_not_visible(monkeypatch, nvml):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,-1,2")
    assert utils.visible_cuda_devices() == ["1"]
    assert cuda_utils.list_cuda_devices() == [0]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(SystemExit, match="no nvidia devices found"):
        cuda_utils.list_cuda_devices()
