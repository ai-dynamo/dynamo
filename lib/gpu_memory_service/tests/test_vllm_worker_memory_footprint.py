# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GMS writers and importers must agree on explicitly sized KV layouts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)

pytest.importorskip("vllm")

from gpu_memory_service.integrations.vllm import worker as gms_worker
from vllm.config import CUDAGraphMode

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
]

EXPLICIT_KV_CACHE_MEMORY_BYTES = 64 << 30
REQUESTED_MEMORY = 72 * (1 << 30)
IMPORTED_WEIGHTS_BYTES = 16 * (1 << 30)
WRITER_TORCH_PEAK = 20 * (1 << 30)
# Writer and importer footprints do not cancel exactly; this residue is the
# block-count gap the two measured capacities produced.
FOOTPRINT_RESIDUE = 13 * 32 * 1024
IMPORTER_TORCH_PEAK = WRITER_TORCH_PEAK - IMPORTED_WEIGHTS_BYTES - FOOTPRINT_RESIDUE


class _FakeTorchDevice:
    """The few ``torch.cuda`` calls the measured scratch-KV path makes."""

    def __init__(self, torch_peak: int):
        """Store the peak allocation to report for the selected worker role."""
        self._torch_peak = torch_peak

    def reset_peak_memory_stats(self) -> None:
        """Keep the supplied peak unchanged when profiling starts."""
        pass

    def synchronize(self) -> None:
        """Do nothing because this fake device has no asynchronous work."""
        pass

    def max_memory_allocated(self) -> int:
        """Return the supplied peak allocation in bytes."""
        return self._torch_peak


def _available_memory_for_role(
    monkeypatch, *, importer: bool, kv_cache_memory_bytes: int | None
) -> int:
    """Exercise the worker without initializing a GPU or loading a model."""
    worker = gms_worker.GMSWorker.__new__(gms_worker.GMSWorker)
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=kv_cache_memory_bytes)
    worker.model_config = SimpleNamespace(multimodal_config=None)
    worker.parallel_config = SimpleNamespace(_api_process_count=1, data_parallel_size=1)
    worker.init_snapshot = SimpleNamespace(free_memory=REQUESTED_MEMORY)
    worker.model_runner = SimpleNamespace(
        profile_run=lambda *, randomize_inputs=False: None
    )
    worker.requested_memory = REQUESTED_MEMORY
    # CUDAGraphMode.NONE keeps the cudagraph estimate at zero, so the measured
    # arithmetic below stays readable.
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    )

    torch_peak = IMPORTER_TORCH_PEAK if importer else WRITER_TORCH_PEAK
    monkeypatch.setattr(gms_worker, "is_scratch_kv_enabled", lambda: True)
    monkeypatch.setattr(gms_worker, "has_pending_gms_write", lambda: not importer)
    monkeypatch.setattr(
        gms_worker, "get_imported_weights_bytes", lambda: IMPORTED_WEIGHTS_BYTES
    )
    monkeypatch.setattr(
        gms_worker, "torch_device", lambda: _FakeTorchDevice(torch_peak)
    )

    return worker._determine_available_memory_before_gms_publish()


def test_explicit_kv_cache_memory_bytes_is_identical_for_writer_and_importer(
    monkeypatch,
):
    """An explicitly sized KV cache is a constant, not a measurement."""
    writer = _available_memory_for_role(
        monkeypatch,
        importer=False,
        kv_cache_memory_bytes=EXPLICIT_KV_CACHE_MEMORY_BYTES,
    )
    importer = _available_memory_for_role(
        monkeypatch, importer=True, kv_cache_memory_bytes=EXPLICIT_KV_CACHE_MEMORY_BYTES
    )

    assert writer == importer == EXPLICIT_KV_CACHE_MEMORY_BYTES


def test_measured_path_is_unchanged_without_an_explicit_value(monkeypatch):
    """Without an explicit value the measured accounting must behave as before."""
    writer = _available_memory_for_role(
        monkeypatch, importer=False, kv_cache_memory_bytes=None
    )
    importer = _available_memory_for_role(
        monkeypatch, importer=True, kv_cache_memory_bytes=None
    )

    # Both roles reserve room for the peer. The importer's smaller total
    # footprint should still leave it more room for KV.
    assert 0 < writer < importer < REQUESTED_MEMORY - WRITER_TORCH_PEAK
