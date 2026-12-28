# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sparse K3 tool results across both HTTP adapters and frontend processors."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
import requests
from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess

MODEL = "moonshotai/Kimi-K3"

pytestmark = [pytest.mark.pre_merge, pytest.mark.integration, pytest.mark.core]


async def _serve_capture_worker(model_dir, capture_path):
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True
    )
    runtime = DistributedRuntime(asyncio.get_running_loop(), "etcd", "tcp")
    endpoint = runtime.endpoint("test.kimi-sparse.generate")
    await register_model(
        ModelInput.Tokens,
        ModelType.Chat,
        endpoint,
        model_dir,
        model_name=MODEL,
        runtime_config=ModelRuntimeConfig(),
        worker_type=WorkerType.Aggregated,
    )

    async def generate(request, context):
        capture_path.write_text(
            json.dumps(
                {
                    "prompt": tokenizer.decode(
                        request["token_ids"], skip_special_tokens=False
                    )
                }
            ),
            encoding="utf-8",
        )
        yield {"token_ids": tokenizer.encode("done"), "finish_reason": "stop"}

    await endpoint.serve_endpoint(generate)


def _model_registered(response):
    return response.status_code == 200 and any(
        model["id"] == MODEL for model in response.json().get("data", [])
    )


@pytest.mark.timeout(180)
@pytest.mark.profiled_vram_gib(0)
@pytest.mark.parametrize(
    "processor",
    [
        pytest.param("dynamo", marks=[pytest.mark.trtllm, pytest.mark.gpu_0]),
        pytest.param("sglang", marks=[pytest.mark.sglang, pytest.mark.gpu_0]),
        # Normal native vLLM frontend startup requires a GPU-visible host.
        pytest.param("vllm", marks=[pytest.mark.vllm, pytest.mark.gpu_1]),
    ],
)
def test_sparse_second_result_on_both_apis(
    processor,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    tmp_path,
    monkeypatch,
):
    # Keep K3 out of the shared model manifest, which also downloads weights.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    model_dir = snapshot_download(
        MODEL,
        allow_patterns=["*.json", "*.py", "*.tiktoken", "*.model", "*.jinja", "*.txt"],
    )
    capture_path = tmp_path / "prompt.json"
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
            "--trust-remote-code",
        ],
    ), ManagedProcess(
        command=[
            "python3",
            "-m",
            "tests.frontend.test_kimi_k3_tool_history",
            model_dir,
            str(capture_path),
        ],
        health_check_urls=[
            (f"http://localhost:{frontend_port}/v1/models", _model_registered)
        ],
        timeout=60,
        terminate_all_matching_process_names=False,
        log_dir=f"{request.node.name}_capture_worker",
    ):
        chat_history = [
            {"role": "user", "content": "Read both files"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": f"read_{call_id}", "arguments": "{}"},
                    }
                    for call_id in ("a", "b")
                ],
            },
            {"role": "tool", "tool_call_id": "b", "content": "result b"},
        ]
        responses_history = [
            {"type": "message", "role": "user", "content": "Read both files"},
            *[
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": f"read_{call_id}",
                    "arguments": "{}",
                }
                for call_id in ("a", "b")
            ],
            {"type": "function_call_output", "call_id": "b", "output": "result b"},
        ]
        for api, fields in [
            ("chat/completions", {"messages": chat_history, "max_tokens": 4}),
            ("responses", {"input": responses_history, "max_output_tokens": 4}),
        ]:
            capture_path.unlink(missing_ok=True)
            response = requests.post(
                f"http://localhost:{frontend_port}/v1/{api}",
                json={"model": MODEL, "stream": False, **fields},
                timeout=45,
            )
            assert response.status_code == 200, response.text
            prompt = json.loads(capture_path.read_text(encoding="utf-8"))["prompt"]
            assert (
                '<|open|>message role="tool" tool="read_b" index="2"<|sep|>result b'
                in prompt
            ), (processor, api, prompt)
            assert 'tool="read_b" index="1"' not in prompt, (processor, api, prompt)


if __name__ == "__main__":
    asyncio.run(_serve_capture_worker(sys.argv[1], Path(sys.argv[2])))
