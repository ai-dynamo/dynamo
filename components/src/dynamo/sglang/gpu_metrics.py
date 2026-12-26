# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU-Util for the local schedulers of an SGLang LLM worker."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from typing import Any

from dynamo.common.cuda_device import cuda_device_uuid
from dynamo.sglang.capacity import node_local_launch_shape, sglang_dp_layout

try:
    import pynvml
except ImportError:  # Non-CUDA installations do not ship nvidia-ml-py.
    pynvml = None

try:
    from sglang.srt.weight_cache.protocol import compute_local_gpu_id
except ImportError:  # Allow test collection in images without SGLang.
    compute_local_gpu_id = None

_READ_TIMEOUT_S = 1.0


def local_gpu_ordinals(args: Any) -> list[int]:
    if compute_local_gpu_id is None:
        raise RuntimeError("GPU placement requires SGLang's compute_local_gpu_id")

    pp, tp = node_local_launch_shape(args)
    dp, attention_dp = sglang_dp_layout(args)
    # DataParallelController advances by one full PP x TP group per replica.
    stride = args.tp_size * args.pp_size * args.gpu_id_step
    return sorted(
        {
            compute_local_gpu_id(
                p, t, pp, tp, args.base_gpu_id + replica * stride, args.gpu_id_step
            )
            for replica in range(1 if attention_dp else dp)
            for p in range(pp)
            for t in range(tp)
        }
    )


def _read_device(ordinal: int) -> dict[str, Any]:
    row: dict[str, Any] = {"cuda_ordinal": ordinal, "value": None}
    try:
        uuid = cuda_device_uuid(ordinal)
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        # Never attribute a parent GPU's counters to a MIG instance.
        actual = pynvml.nvmlDeviceGetUUID(handle)
        if isinstance(actual, bytes):
            actual = actual.decode("ascii")
        if actual != uuid:
            return {**row, "error": "device_identity_mismatch"}
        row["uuid"] = uuid
        kind, samples = pynvml.nvmlDeviceGetSamples(
            handle, pynvml.NVML_GPU_UTILIZATION_SAMPLES, 0
        )
        if not samples:
            return {**row, "error": "no_sample"}
        if kind != pynvml.NVML_VALUE_TYPE_UNSIGNED_INT:
            return {**row, "error": "invalid_sample"}
        latest = max(samples, key=lambda sample: sample.timeStamp)
        if latest.sampleValue.uiVal > 100 or latest.timeStamp <= 0:
            return {**row, "error": "invalid_sample"}
        row.update(
            value=latest.sampleValue.uiVal,
            sampled_at_unix_seconds=latest.timeStamp / 1_000_000,
        )
    except pynvml.NVMLError_NotSupported:
        row["error"] = "not_supported"
    except (pynvml.NVMLError, RuntimeError, OSError, AttributeError):
        row["error"] = "device_unavailable"
    return row


def _read_node(args: Any) -> dict[str, Any]:
    if args.device != "cuda":
        return {"error": "unsupported_device"}
    if pynvml is None:
        return {"error": "nvml_unavailable"}
    try:
        pynvml.nvmlInit()
        try:
            return {"devices": [_read_device(i) for i in local_gpu_ordinals(args)]}
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return {"error": "nvml_unavailable"}


class GpuMetrics:
    """Share one in-flight driver read, including after a caller times out."""

    def __init__(self, args: Any, group_id: str | None):
        self.args = args
        # Avoid exporting the rendezvous address to the frontend.
        self.group = hashlib.sha256(group_id.encode()).hexdigest() if group_id else None
        self._read: asyncio.Task | None = None

    async def snapshot(self, request: dict) -> AsyncIterator[dict[str, Any]]:
        if self._read is None or self._read.done():
            self._read = asyncio.create_task(asyncio.to_thread(_read_node, self.args))
        try:
            result = await asyncio.wait_for(
                asyncio.shield(self._read), timeout=_READ_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            result = {"error": "gpu_read_timeout"}
        mode = self.args.disaggregation_mode
        yield {
            "role": "aggregated" if mode == "null" else mode,
            "node_rank": self.args.node_rank,
            "nnodes": self.args.nnodes,
            "group": self.group,
            "devices": [],
            **result,
        }
