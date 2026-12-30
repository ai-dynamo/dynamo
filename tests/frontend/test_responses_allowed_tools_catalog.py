# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Responses `allowed_tools` keeps the declared catalog in Python processor prompts."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from transformers import AutoTokenizer

from dynamo.common.utils.structural_tag import publish_vllm_structural_tag_backend
from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime
from tests.utils.constants import QWEN
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess

WEATHER_DESCRIPTION = "Get the current weather for a city."
TIME_DESCRIPTION = "Get the local time. Default city is Oslo."

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.core,
    pytest.mark.model(QWEN),
]


def _tool(name, description):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }


async def _serve_capture_worker(capture_path):
    tokenizer = AutoTokenizer.from_pretrained(QWEN)
    runtime = DistributedRuntime(asyncio.get_running_loop(), "etcd", "tcp")
    endpoint = runtime.endpoint("test.allowed-tools-catalog.generate")
    # Publish structural-tag support as vllm_prepost_worker does, so tool
    # guidance reaches sampling_options for the callable-set check.
    runtime_config = ModelRuntimeConfig()
    runtime_config.set_structural_tag({"scope": "always", "schema": "strict"})
    publish_vllm_structural_tag_backend(
        runtime_config,
        SimpleNamespace(structured_outputs_config=SimpleNamespace(backend="auto")),
    )
    await register_model(
        ModelInput.Tokens,
        ModelType.Chat,
        endpoint,
        QWEN,
        model_name=QWEN,
        runtime_config=runtime_config,
        worker_type=WorkerType.Aggregated,
    )

    async def generate(request, context):
        capture_path.write_text(
            json.dumps(
                {
                    "prompt": tokenizer.decode(
                        request["token_ids"], skip_special_tokens=False
                    ),
                    "sampling_options": request.get("sampling_options"),
                }
            ),
            encoding="utf-8",
        )
        yield {"token_ids": tokenizer.encode("done"), "finish_reason": "stop"}

    await endpoint.serve_endpoint(generate)


def _model_registered(response):
    return response.status_code == 200 and any(
        model["id"] == QWEN for model in response.json().get("data", [])
    )


@pytest.mark.timeout(180)
@pytest.mark.profiled_vram_gib(0)
@pytest.mark.parametrize(
    "processor,parser_args",
    [
        pytest.param(
            "sglang",
            ["--tool-call-parser", "qwen25"],
            marks=[pytest.mark.sglang, pytest.mark.gpu_0],
        ),
        # Normal native vLLM frontend startup requires a GPU-visible host.
        pytest.param(
            "vllm",
            ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
            marks=[pytest.mark.vllm, pytest.mark.gpu_1],
        ),
    ],
)
def test_allowed_tools_render_declared_catalog(
    processor,
    parser_args,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    predownload_tokenizers,
    tmp_path,
):
    capture_path = tmp_path / "capture.json"
    frontend_port = dynamo_dynamic_ports.frontend_port
    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_args=[
            "--dyn-chat-processor",
            processor,
            "--discovery-backend",
            "etcd",
            "--request-plane",
            "tcp",
            *parser_args,
        ],
        terminate_all_matching_process_names=False,
    ), ManagedProcess(
        command=[
            "python3",
            "-m",
            "tests.frontend.test_responses_allowed_tools_catalog",
            str(capture_path),
        ],
        health_check_urls=[
            (f"http://localhost:{frontend_port}/v1/models", _model_registered)
        ],
        timeout=60,
        terminate_all_matching_process_names=False,
        log_dir=f"{request.node.name}_capture_worker",
    ):
        for mode in ("auto", "required"):
            capture_path.unlink(missing_ok=True)
            response = requests.post(
                f"http://localhost:{frontend_port}/v1/responses",
                json={
                    "model": QWEN,
                    "input": "What is the weather in Paris?",
                    "tools": [
                        _tool("get_weather", WEATHER_DESCRIPTION),
                        _tool("get_time", TIME_DESCRIPTION),
                    ],
                    "tool_choice": {
                        "type": "allowed_tools",
                        "mode": mode,
                        "tools": [{"type": "function", "name": "get_weather"}],
                    },
                    "max_output_tokens": 16,
                    "stream": False,
                },
                timeout=45,
            )
            assert response.status_code == 200, (processor, mode, response.text)
            captured = json.loads(capture_path.read_text(encoding="utf-8"))
            prompt = captured["prompt"]
            assert WEATHER_DESCRIPTION in prompt, (processor, mode, prompt)
            assert TIME_DESCRIPTION in prompt, (processor, mode, prompt)
            # Engine guidance may name only the allowed tool.
            sampling = json.dumps(captured["sampling_options"])
            assert "get_time" not in sampling, (processor, mode, sampling)
            if mode == "required":
                assert "get_weather" in sampling, (processor, mode, sampling)


if __name__ == "__main__":
    asyncio.run(_serve_capture_worker(Path(sys.argv[1])))
