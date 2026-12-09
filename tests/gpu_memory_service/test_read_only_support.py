# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only GMS engines either match their writer exactly or refuse to start.

For each case a writer engine loads the model into GMS and generates; a
read-only engine then attaches the published weights on the same GPU and
generates the same prompts. The contract under test:

- the reader's greedy tokens and top-5 logprobs equal the writer's exactly; or
- the reader refuses at startup with a GMS reason (a model or quantization
  method that read-only attach does not support);
- never a reader that serves something else, or fails without saying why.

The BF16 baseline must attach. Runs nightly, so a vLLM bump that changes
what post-processing leaves behind shows up the next day.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys

import pynvml
import pytest

from tests.gpu_memory_service.common.gms import GMSServer
from tests.utils.constants import QWEN

pytestmark = [pytest.mark.nightly, pytest.mark.fault_tolerance]

logger = logging.getLogger(__name__)

_PROBE = "tests.gpu_memory_service.common.read_only_probe"
_TIMEOUT_SECONDS = 600
# The engine's own error line, raised by the read-only attach paths.
_GMS_REFUSAL = re.compile(r"RuntimeError: ((?:\[GMS\]|Load[- ]diff)[^\n]*)")

QWEN_FP8 = "Qwen/Qwen3-0.6B-FP8"
FP8_KV_SCALES = "nm-testing/kv_cache_fp8-e2e"

CASES = [
    # (model, mode, engine args, must attach, needs FP8 hardware)
    pytest.param(
        QWEN,
        "default",
        {},
        True,
        False,
        marks=pytest.mark.model(QWEN),
        id="bf16-default",
    ),
    pytest.param(
        QWEN,
        "load_diff",
        {},
        True,
        False,
        marks=pytest.mark.model(QWEN),
        id="bf16-load-diff",
    ),
    pytest.param(
        QWEN,
        "load_diff",
        {"quantization": "fp8"},
        False,
        True,
        marks=pytest.mark.model(QWEN),
        id="online-fp8-load-diff",
    ),
    pytest.param(
        QWEN_FP8,
        "load_diff",
        {},
        False,
        True,
        marks=pytest.mark.model(QWEN_FP8),
        id="block-fp8-load-diff",
    ),
    pytest.param(
        FP8_KV_SCALES,
        "load_diff",
        {"kv_cache_dtype": "fp8"},
        False,
        True,
        marks=pytest.mark.model(FP8_KV_SCALES),
        id="fp8-kv-scales-load-diff",
    ),
]


def _compute_capability() -> tuple[int, int]:
    """Device 0's compute capability, from NVML: no CUDA context in pytest."""
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetCudaComputeCapability(handle)
    finally:
        pynvml.nvmlShutdown()


def _command(model: str, mode: str, engine_args: dict, out: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        _PROBE,
        "--model",
        model,
        "--mode",
        mode,
        "--engine-args",
        json.dumps(engine_args),
        "--out",
        out,
    ]


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill whatever a probe left in its session (vLLM's engine core)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _tail(path: str, lines: int = 40) -> str:
    with open(path, errors="replace") as f:
        return "".join(f.readlines()[-lines:])


def _refusal(path: str) -> str | None:
    with open(path, errors="replace") as f:
        found = _GMS_REFUSAL.findall(f.read())
    return found[-1] if found else None


@pytest.mark.e2e
@pytest.mark.gpu_1
@pytest.mark.vllm
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("model, mode, engine_args, must_attach, needs_fp8", CASES)
def test_read_only_engine_matches_writer_or_refuses(
    request,
    tmp_path,
    predownload_models,
    model,
    mode,
    engine_args,
    must_attach,
    needs_fp8,
):
    if needs_fp8 and _compute_capability() < (8, 9):
        pytest.skip("FP8 needs compute capability 8.9 or newer")
    writer_out, reader_out = str(tmp_path / "writer.json"), str(
        tmp_path / "reader.json"
    )
    writer_log, reader_log = str(tmp_path / "writer.log"), str(tmp_path / "reader.log")

    probes = []
    with GMSServer(device=0, tag="weights"):
        ready_read, ready_write = os.pipe()
        with open(writer_log, "w") as log:
            writer = subprocess.Popen(
                _command(model, mode, engine_args, writer_out)
                + ["--ready-fd", str(ready_write)],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(ready_write,),
                start_new_session=True,
            )
        probes.append(writer)
        os.close(ready_write)
        try:
            # EOF without "ready" means the writer exited.
            with os.fdopen(ready_read) as ready:
                assert (
                    ready.readline() == "ready\n"
                ), f"writer failed to load {model}:\n{_tail(writer_log)}"
            with open(reader_log, "w") as log:
                reader = subprocess.Popen(
                    _command(model, mode, engine_args, reader_out) + ["--read-only"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            probes.append(reader)
            reader.wait(timeout=_TIMEOUT_SECONDS)
        finally:
            writer.stdin.close()
            try:
                writer.wait(timeout=_TIMEOUT_SECONDS)
            finally:
                for probe in probes:
                    _kill_group(probe)

    if reader.returncode != 0:
        reason = _refusal(reader_log)
        assert (
            reason is not None
        ), f"read-only engine failed without a GMS reason:\n{_tail(reader_log)}"
        assert not must_attach, f"{request.node.callspec.id} must attach: {reason}"
        logger.info("%s refused: %s", request.node.callspec.id, reason)
        return

    with open(writer_out) as f:
        expected = json.load(f)
    with open(reader_out) as f:
        served = json.load(f)
    for want, got in zip(expected, served):
        assert got == want, (
            f"read-only engine served other output on the {want['name']} prompt: "
            f"tokens {got['token_ids']} vs the writer's {want['token_ids']}"
        )
