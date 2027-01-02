# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch


def release_diffusion_cache() -> None:
    """Release idle blocks without initializing an unused accelerator."""
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_initialized():
        npu.empty_cache()
        if not torch.cuda.is_initialized():
            return
    torch.cuda.empty_cache()
