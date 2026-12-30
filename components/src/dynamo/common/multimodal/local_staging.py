# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch


def prepare_local_copy(embeddings: torch.Tensor) -> Callable[[], torch.Tensor]:
    """Return a host read to finish on the serialization thread.

    CUDA and NPU current streams are thread-local. Enqueue the copy on the
    producer stream and keep the source alive until the worker sees it finish.
    """
    if embeddings.device.type not in ("cuda", "npu"):
        return lambda: embeddings.detach().cpu().contiguous()

    device_module = torch.get_device_module(embeddings.device)
    with device_module.device(embeddings.device):
        source = embeddings.detach().contiguous()
        host = source.to("cpu", non_blocking=True)
        ready = device_module.Event()
        ready.record(device_module.current_stream())

    def finish() -> torch.Tensor:
        with device_module.device(source.device):
            ready.synchronize()
        return host

    return finish
