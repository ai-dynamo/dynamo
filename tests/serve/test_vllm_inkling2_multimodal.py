# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Inkling-2-Mini multimodal serving across Dynamo and vLLM chat processors.

Carve-out (see .ai/test-model-size-guardrails.md): thinkingmachines/Inkling-2-Mini
is the smallest public Inkling 2 checkpoint (`model_type = "inkling2_loop"`) that
exercises Inkling 2's `<|content_image|><|unused_200054|>` chat template,
`Inkling2MultiModalProcessor` token expansion, and 8x8 checkerboard alpha
compositing without EXIF rotation. Skips automatically on vLLM builds that do not
include `vllm.models.inkling2` (such as vLLM 0.34.0).
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import uuid
from io import BytesIO
from typing import Any, Generator

import numpy as np
import pytest
import requests
import torch
from PIL import Image

try:
    from vllm.models.inkling2.processing import Inkling2ImageProcessor
    from vllm.models.inkling2.processing import (
        decode_image as vllm_inkling2_decode_image,
    )

    import dynamo.vllm.instrumented_scheduler  # noqa: F401 -- check vLLM scheduler compat
except ImportError as exc:
    pytest.skip(
        f"Inkling 2 vLLM backend support unavailable in this image ({exc})",
        allow_module_level=True,
    )

from dynamo.common.multimodal.image_loader import inkling2_rgb
from tests.utils.gpu_args import build_vllm_gpu_mem_args
from tests.utils.managed_process import ManagedProcess, check_health_ready
from tests.utils.payloads import check_models_api
from tests.utils.port_utils import reserved_ports

INKLING2_MODEL = os.getenv("DYN_TEST_INKLING2_MODEL", "thinkingmachines/Inkling-2-Mini")

pytestmark = [
    pytest.mark.post_merge,
    pytest.mark.e2e,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_1,
    pytest.mark.h100,
    pytest.mark.profiled_vram_gib(22.4),
    pytest.mark.requested_vllm_kv_cache_bytes(2_500_000_000),
    pytest.mark.model(INKLING2_MODEL),
    pytest.mark.timeout(600),
]


def _make_exif_rgba_png() -> bytes:
    """Build a 120x40 RGBA PNG (3x1 40px patches) with alpha=128 and EXIF Orientation=6."""
    image = Image.new("RGBA", (120, 40), color=(0, 0, 0, 0))
    # Partially transparent pixels over both (204) and (153) checkerboard cells.
    for y in range(8):
        for x in range(8):
            image.putpixel((x, y), (10, 120, 230, 128))
            image.putpixel((x + 8, y), (10, 120, 230, 128))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = BytesIO()
    image.save(buf, format="PNG", exif=exif)
    return buf.getvalue()


def _make_env(namespace: str) -> dict[str, str]:
    env = os.environ.copy()
    env["DYN_NAMESPACE"] = namespace
    env["DYN_REQUEST_PLANE"] = "tcp"
    return env


class _Inkling2Worker(ManagedProcess):
    def __init__(self, request, *, namespace: str, system_port: int):
        super().__init__(
            command=[
                "python3",
                "-m",
                "dynamo.vllm",
                "--model",
                INKLING2_MODEL,
                "--enable-multimodal",
                "--dyn-reasoning-parser",
                "inkling",
                "--dyn-tool-call-parser",
                "inkling",
                "--reasoning-parser",
                "inkling",
                "--enforce-eager",
                "--max-model-len",
                "4096",
                "--max-num-seqs",
                "4",
                "--max-num-batched-tokens",
                "512",
                *build_vllm_gpu_mem_args("0.96"),
                "--kv-events-config",
                json.dumps({"enable_kv_cache_events": False}),
            ],
            env=_make_env(namespace) | {"DYN_SYSTEM_PORT": str(system_port)},
            health_check_urls=[
                (f"http://localhost:{system_port}/health", check_health_ready)
            ],
            timeout=480,
            terminate_all_matching_process_names=False,
            straggler_commands=["-m dynamo.vllm"],
            log_dir=tempfile.mkdtemp(prefix=f"{request.node.name}_worker_"),
        )


class _Inkling2Frontend(ManagedProcess):
    def __init__(
        self,
        request,
        *,
        namespace: str,
        frontend_port: int,
        chat_processor: str,
    ):
        super().__init__(
            command=[
                "python3",
                "-m",
                "dynamo.frontend",
                "--http-port",
                str(frontend_port),
                "--dyn-chat-processor",
                chat_processor,
                "--no-router-kv-events",
            ],
            env=_make_env(namespace),
            health_check_urls=[
                (f"http://localhost:{frontend_port}/v1/models", check_models_api)
            ],
            timeout=240,
            terminate_all_matching_process_names=False,
            straggler_commands=["-m dynamo.frontend"],
            log_dir=tempfile.mkdtemp(
                prefix=f"{request.node.name}_fe_{chat_processor}_"
            ),
        )


@pytest.fixture
def inkling2_worker_ns(
    request, runtime_services_dynamic_ports, predownload_models
) -> Generator[str, None, None]:
    namespace = f"inkling2-mm-{uuid.uuid4().hex[:8]}"
    with reserved_ports(count=1, start_port=15000) as (system_port,):
        with _Inkling2Worker(request, namespace=namespace, system_port=system_port):
            yield namespace


def _chat(port: int, content: list[dict[str, Any]]) -> dict[str, Any]:
    resp = requests.post(
        f"http://localhost:{port}/v1/chat/completions",
        json={
            "model": INKLING2_MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 16,
            "temperature": 0.0,
        },
        timeout=180,
    )
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
    return resp.json()


def test_inkling2_exif_rgba_matches_native_vllm_and_serves_both_chat_processors(
    request, inkling2_worker_ns
):
    raw_png = _make_exif_rgba_png()
    with Image.open(BytesIO(raw_png)) as pil_img:
        pil_img.load()
        converted = inkling2_rgb(pil_img)

    native_rgb = vllm_inkling2_decode_image(raw_png)
    assert np.array_equal(np.asarray(converted), native_rgb)

    native_proc = Inkling2ImageProcessor()
    dynamo_features = native_proc.preprocess([converted])
    native_features = native_proc.preprocess([raw_png])
    assert dynamo_features["vision_grid_thw"].tolist() == [[1, 1, 3]]
    assert torch.equal(
        dynamo_features["vision_grid_thw"], native_features["vision_grid_thw"]
    )
    assert torch.equal(
        dynamo_features["vision_pixels"], native_features["vision_pixels"]
    )

    data_url = "data:image/png;base64," + base64.b64encode(raw_png).decode("ascii")
    prompt_tokens_by_mode: dict[str, tuple[int, int]] = {}

    for mode in ("dynamo", "vllm"):
        with reserved_ports(count=1, start_port=15200) as (fe_port,):
            with _Inkling2Frontend(
                request,
                namespace=inkling2_worker_ns,
                frontend_port=fe_port,
                chat_processor=mode,
            ):
                text_resp = _chat(fe_port, [{"type": "text", "text": "Reply OK."}])
                mm_resp = _chat(
                    fe_port,
                    [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": "Reply OK."},
                    ],
                )
                text_tokens = int(text_resp["usage"]["prompt_tokens"])
                mm_tokens = int(mm_resp["usage"]["prompt_tokens"])
                # Each Inkling 2 image part adds `<|message_user|><|content_image|>` +
                # 3 patch tokens (120x40 -> 1x3 grid) + `<|end_message|>` = +6 tokens
                # (without seed-pad stripping, an extra unembedded 200054 yielded +7).
                assert mm_tokens - text_tokens == 6, (
                    f"{mode}: expected +6 tokens (3 framing + 3 patches), "
                    f"got text={text_tokens}, mm={mm_tokens}"
                )
                prompt_tokens_by_mode[mode] = (text_tokens, mm_tokens)

    assert prompt_tokens_by_mode["dynamo"] == prompt_tokens_by_mode["vllm"]
