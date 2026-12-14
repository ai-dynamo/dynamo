# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes


def cuda_device_uuid(ordinal: int) -> str:
    """NVML-format UUID of CUDA device ``ordinal`` in this process.

    Reads the driver API directly: ``cuInit`` and ``cuDeviceGetUuid`` create
    no CUDA context and allocate no device memory.
    """
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    for call, args in (
        ("cuInit", (0,)),
        ("cuDeviceGet", (ctypes.byref(device), int(ordinal))),
        ("cuDeviceGetUuid_v2", (raw, device)),
    ):
        status = getattr(cuda, call)(*args)
        if status != 0:
            raise RuntimeError(f"{call} returned CUDA error {status}")
    value = bytes(raw).hex()
    return f"GPU-{value[:8]}-{value[8:12]}-{value[12:16]}-{value[16:20]}-{value[20:]}"
