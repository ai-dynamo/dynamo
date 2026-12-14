# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import uuid
from functools import partial

import pytest
import requests

from tests.utils.http_checks import check_health_ready, check_model_registered
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess

MODEL = "Qwen/Qwen3.5-0.8B"
KV_CACHE_BYTES = 512 * 1024**2


@pytest.mark.post_merge
@pytest.mark.gpu_1
@pytest.mark.profiled_vram_gib(3.5)
@pytest.mark.e2e
@pytest.mark.vllm
@pytest.mark.fault_tolerance
@pytest.mark.model(MODEL)
@pytest.mark.requested_vllm_kv_cache_bytes(KV_CACHE_BYTES)
@pytest.mark.timeout(300)
def test_vllm_hybrid_fp8_sleep_wake(
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_models,
):
    """Hybrid FP8 cache wake-up must restore inference, not only return OK."""
    frontend_port = dynamo_dynamic_ports.frontend_port
    system_port = dynamo_dynamic_ports.system_ports[0]
    namespace = {"DYN_NAMESPACE": f"sleep-wake-{uuid.uuid4().hex}"}
    command = [
        sys.executable,
        "-m",
        "dynamo.vllm",
        "--model",
        MODEL,
        "--enable-sleep-mode",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--kv-cache-memory-bytes",
        os.environ.get("_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES", str(KV_CACHE_BYTES)),
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "2048",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--enforce-eager",
    ]
    health_checks = [
        (f"http://localhost:{system_port}/health", check_health_ready),
        (
            f"http://localhost:{frontend_port}/v1/models",
            partial(check_model_registered, model=MODEL),
        ),
    ]
    with DynamoFrontendProcess(
        request, frontend_port=frontend_port, extra_env=namespace
    ), ManagedProcess(
        command=command,
        env={
            **os.environ,
            **namespace,
            "DYN_SYSTEM_PORT": str(system_port),
            "DYN_FORWARDPASS_METRIC_PORT": str(dynamo_dynamic_ports.fpm_port),
        },
        health_check_urls=health_checks,
        timeout=180,
        terminate_all_matching_process_names=False,
        log_dir=f"{request.node.name}_worker",
        display_name="vllm-worker",
    ) as worker:
        for cycle, code in enumerate(("IVORY-7319", "NORTHSTAR-4826", "COBALT-2951")):
            if cycle:
                for route, body in (("sleep", {"level": 1}), ("wake_up", {})):
                    response = requests.post(
                        f"http://localhost:{system_port}/engine/control/{route}",
                        json=body,
                        timeout=30,
                    )
                    response.raise_for_status()
                    assert response.json()["status"] == "ok", response.text
                worker._check_urls(timeout=30)
            for _ in range(3):
                response = requests.post(
                    f"http://localhost:{frontend_port}/v1/completions",
                    json={
                        "model": MODEL,
                        "prompt": (
                            "Copy the code exactly.\nCode: ORANGE-2718\nCopy: ORANGE-2718\n"
                            f"Code: {code}\nCopy:"
                        ),
                        "temperature": 0,
                        "seed": 0,
                        "max_tokens": 24,
                    },
                    timeout=30,
                )
                response.raise_for_status()
                assert worker.proc.poll() is None
                if code in response.json()["choices"][0]["text"]:
                    break
            else:
                pytest.fail(f"Expected {code!r} after three attempts: {response.text}")
