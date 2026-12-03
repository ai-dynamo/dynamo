# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end Inkling-2-Mini MM-aware KV routing with the Rust frontend.

Carve-out (see .ai/test-model-size-guardrails.md): thinkingmachines/Inkling-2-Mini
is the smallest public Inkling 2 checkpoint (`model_type = "inkling2_loop"`) that
ships Inkling 2's nested `processor_config.json`, `<|unused_200054|>` added token,
and 40x40 patch grid. Skips automatically on vLLM builds that do not include
`vllm.models.inkling2` (such as vLLM 0.34.0).
"""

from __future__ import annotations

import base64
import json
import math
import os
import tempfile
import time
import uuid
from typing import Any, Generator

import pytest
import requests

try:
    import vllm.models.inkling2.processing  # noqa: F401 -- check vLLM Inkling 2 support

    import dynamo.vllm.instrumented_scheduler  # noqa: F401 -- check vLLM scheduler compat
except ImportError as exc:
    pytest.skip(
        f"Inkling 2 vLLM backend support unavailable in this image ({exc})",
        allow_module_level=True,
    )

from dynamo.prometheus_names import frontend_service, name_prefix
from tests.mm_router.utils import COMMON_PROCESS_KWARGS, make_png_bytes
from tests.utils.gpu_args import build_vllm_gpu_mem_args
from tests.utils.managed_process import ManagedProcess, check_health_ready
from tests.utils.payloads import check_models_api
from tests.utils.port_utils import reserved_ports
from tests.utils.prometheus import find_metric_samples
from tests.utils.router_logs import (
    extract_router_kv_overlap_records,
    wait_for_router_kv_overlap,
)

INKLING2_MODEL = os.getenv("DYN_TEST_INKLING2_MODEL", "thinkingmachines/Inkling-2-Mini")
PATCH_SIZE = 40
REQUESTED_BLOCK_SIZE = 16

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


def _make_env(namespace: str, **extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env["DYN_LOG"] = (
        "info,mm_routing=debug,"
        "dynamo_scheduler=debug,"
        "dynamo_admission=debug,"
        "dynamo_worker_selection=debug,"
        "dynamo_state_sync=debug,"
        "dynamo_router_host=debug,"
        "dynamo_discovery::shared_cache=debug,"
        "dynamo_backend_common::kv_publisher=debug,"
        "dynamo_kv_state_agent=debug"
    )
    env["DYN_NAMESPACE"] = namespace
    env["DYN_REQUEST_PLANE"] = "tcp"
    env.update(extra)
    return env


class _Inkling2RoutingWorker(ManagedProcess):
    def __init__(
        self,
        request,
        *,
        namespace: str,
        system_port: int,
        kv_event_port: int,
    ):
        super().__init__(
            command=[
                "python3",
                "-m",
                "dynamo.vllm",
                "--model",
                INKLING2_MODEL,
                "--enable-multimodal",
                "--block-size",
                str(REQUESTED_BLOCK_SIZE),
                "--enforce-eager",
                "--max-model-len",
                "4096",
                "--max-num-seqs",
                "4",
                "--max-num-batched-tokens",
                "512",
                *build_vllm_gpu_mem_args("0.96"),
                "--kv-events-config",
                json.dumps(
                    {
                        "publisher": "zmq",
                        "topic": "kv-events",
                        "endpoint": f"tcp://*:{kv_event_port}",
                        "enable_kv_cache_events": True,
                    }
                ),
            ],
            env=_make_env(namespace, DYN_SYSTEM_PORT=str(system_port)),
            health_check_urls=[
                (f"http://localhost:{system_port}/health", check_health_ready)
            ],
            timeout=480,
            straggler_commands=["-m dynamo.vllm"],
            log_dir=tempfile.mkdtemp(prefix=f"{request.node.name}_worker_"),
            **COMMON_PROCESS_KWARGS,
        )


class _Inkling2RoutingFrontend(ManagedProcess):
    def __init__(self, request, *, namespace: str, frontend_port: int):
        super().__init__(
            command=[
                "python3",
                "-m",
                "dynamo.frontend",
                "--http-port",
                str(frontend_port),
                "--router-mode",
                "kv",
                "--model-name",
                INKLING2_MODEL,
            ],
            env=_make_env(namespace),
            health_check_urls=[
                (f"http://localhost:{frontend_port}/v1/models", check_models_api)
            ],
            timeout=240,
            straggler_commands=["-m dynamo.frontend"],
            log_dir=tempfile.mkdtemp(prefix=f"{request.node.name}_frontend_"),
            **COMMON_PROCESS_KWARGS,
        )


def _advertised_block_size(frontend_port: int, timeout_s: float = 60.0) -> int:
    metric = f"{name_prefix.FRONTEND}_{frontend_service.MODEL_KV_CACHE_BLOCK_SIZE}"
    deadline = time.monotonic() + timeout_s
    while True:
        resp = requests.get(f"http://localhost:{frontend_port}/metrics", timeout=10)
        resp.raise_for_status()
        samples = find_metric_samples(resp.text, metric, {"model": INKLING2_MODEL})
        if samples and samples[0] > 0:
            return int(samples[0])
        if time.monotonic() >= deadline:
            pytest.fail(f"frontend did not export {metric} for {INKLING2_MODEL}")
        time.sleep(1)


@pytest.fixture(scope="module")
def start_inkling2_mm_services(
    request, mm_runtime_services, predownload_models
) -> Generator[tuple[int, ManagedProcess, int], None, None]:
    namespace = f"router-rust-mm-inkling2-{uuid.uuid4().hex[:8]}"
    with reserved_ports(count=3, start_port=15400) as ports:
        frontend_port, system_port, kv_event_port = ports
        with _Inkling2RoutingWorker(
            request,
            namespace=namespace,
            system_port=system_port,
            kv_event_port=kv_event_port,
        ):
            time.sleep(2)
            with _Inkling2RoutingFrontend(
                request, namespace=namespace, frontend_port=frontend_port
            ) as frontend_proc:
                block_size = _advertised_block_size(frontend_port)
                yield frontend_port, frontend_proc, block_size


def _make_data_uri(color: tuple[int, int, int], side: int) -> str:
    b64 = base64.b64encode(make_png_bytes(color, side)).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _build_payload(image_uris: list[str], prompt: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for uri in image_uris:
        content.append({"type": "image_url", "image_url": {"url": uri}})
    return {
        "model": INKLING2_MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 4,
    }


def _send(
    frontend_port: int,
    frontend_proc: ManagedProcess,
    block_size: int,
    payload: dict[str, Any],
    label: str,
) -> tuple[int, int, int, int | None]:
    pre_logs = frontend_proc.read_logs()
    start_offset = len(pre_logs)
    pre_count = len(extract_router_kv_overlap_records(pre_logs))
    resp = requests.post(
        f"http://localhost:{frontend_port}/v1/chat/completions",
        json=payload,
        timeout=180,
    )
    assert resp.status_code == 200, f"{label}: HTTP {resp.status_code}: {resp.text}"
    usage = resp.json()["usage"]
    overlap, total, recent_logs = wait_for_router_kv_overlap(
        frontend_proc.read_logs,
        start_offset=start_offset,
        pre_request_record_count=pre_count,
        context=label,
        log_label="frontend",
    )
    prompt_tokens = int(usage["prompt_tokens"])
    expected_blocks = math.ceil(prompt_tokens / block_size)
    assert total == expected_blocks, (
        f"{label}: router total_blocks={total} != ceil({prompt_tokens}/{block_size})={expected_blocks}\n"
        f"{recent_logs[-3000:]}"
    )
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    print(
        f"[ROUTER_RUST_MM_INKLING2] {label}: overlap={overlap}/{total} "
        f"prompt_tokens={prompt_tokens} cached_tokens={cached}"
    )
    time.sleep(2)
    return overlap, total, prompt_tokens, cached


def test_inkling2_exact_routing_repeat_hit_and_image_isolation(
    start_inkling2_mm_services,
):
    frontend_port, frontend_proc, block_size = start_inkling2_mm_services
    assert "MM-aware KV routing enabled" in frontend_proc.read_logs()

    k = max(8, math.isqrt(block_size * 3) + 1)
    side = PATCH_SIZE * k
    prompt = (
        "Inkling 2 routing e2e: repeat hit and distinct image isolation. "
        "Please reply briefly."
    )

    _, _, text_tokens, _ = _send(
        frontend_port,
        frontend_proc,
        block_size,
        _build_payload([], prompt),
        "text_only",
    )
    text_blocks = text_tokens // block_size

    payload_a = _build_payload([_make_data_uri((20, 140, 220), side)], prompt)
    payload_b = _build_payload([_make_data_uri((220, 60, 40), side)], prompt)

    a1_overlap, a1_total, a1_tokens, _ = _send(
        frontend_port, frontend_proc, block_size, payload_a, "A_cold"
    )
    a2_overlap, a2_total, _, a2_cached = _send(
        frontend_port, frontend_proc, block_size, payload_a, "A_repeat"
    )
    b1_overlap, b1_total, _, b1_cached = _send(
        frontend_port, frontend_proc, block_size, payload_b, "B_cold"
    )

    # Each Inkling 2 image part adds `<|message_user|><|content_image|>` + k*k patches + `<|end_message|>`.
    assert a1_tokens - text_tokens == 3 + k * k
    assert a1_overlap <= text_blocks
    assert a2_total == a1_total == b1_total
    assert a2_overlap >= max(1, a2_total - 1)
    assert a2_overlap > text_blocks
    assert b1_overlap <= text_blocks
    assert a2_overlap > b1_overlap
    if a2_cached is not None:
        assert a2_cached >= (text_blocks + 1) * block_size
    if b1_cached is not None:
        assert b1_cached <= text_blocks * block_size
