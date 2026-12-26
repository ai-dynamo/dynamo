# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch


def prepare_local_copy(embeddings: torch.Tensor) -> Callable[[], torch.Tensor]:
    """Return a host read to finish on the serialization thread.

    NPU current streams are thread-local. Record the copy on the producer's
    stream before handing work to the executor. Keep the contiguous source
    alive until its copy finishes without fencing unrelated streams.
    """
    if embeddings.device.type != "npu":
        return lambda: embeddings.detach().cpu().contiguous()

    with torch.npu.device(embeddings.device):
        source = embeddings.detach().contiguous()
        host = source.to("cpu", non_blocking=True)
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream())

    def finish() -> torch.Tensor:
        with torch.npu.device(source.device):
            ready.synchronize()
        return host

    return finish
