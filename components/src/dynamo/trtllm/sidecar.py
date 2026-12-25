# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python launcher for Dynamo's native TensorRT-LLM sidecar."""

import sys

from dynamo._core import backend as _backend
from dynamo.runtime.logging import configure_dynamo_logging


def main(argv: list[str] | None = None) -> None:
    """Run the Dynamo sidecar against a TensorRT-LLM gRPC endpoint.

    With ``--video``, run the video sidecar instead: TensorRT-LLM's VisualGen server
    has no gRPC API (OpenEngine has no video generation RPC), so the video sidecar
    drives trtllm-serve's ``/v1/videos`` API at ``--trtllm-url``. It is the worker of
    ``python -m dynamo.trtllm --modality video_diffusion --trtllm-url <url>``.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    if "--video" in args:
        _run_video_sidecar([arg for arg in args if arg != "--video"])
        return
    configure_dynamo_logging(service_name="dynamo.trtllm.sidecar")
    _backend._run_trtllm_sidecar(args)


def _run_video_sidecar(args: list[str]) -> None:
    import uvloop

    from dynamo.trtllm.main import worker

    uvloop.run(worker(["--modality", "video_diffusion", *args]))


if __name__ == "__main__":
    main()
