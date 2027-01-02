# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


def _write_harmony_model(path):
    from tokenizers import Tokenizer, decoders, models

    tokens = [
        "[UNK]",
        "hello",
        "commentary to=functions.weather",
        '{"city":"Paris"}',
        "<|channel|>",
        "<|message|>",
        "<|return|>",
        "<|call|>",
    ]
    vocab = {token: i for i, token in enumerate(tokens)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.add_special_tokens([token for token in tokens if token.startswith("<|")])
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{{ messages[0].content }}",
                "eos_token": "<|return|>",
                "tokenizer_class": "PreTrainedTokenizerFast",
            }
        )
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpt_oss",
                "architectures": ["GptOssForCausalLM"],
                "vocab_size": len(vocab),
                "max_position_embeddings": 512,
                "eos_token_id": [vocab["<|return|>"], vocab["<|call|>"]],
            }
        )
    )
    return tokenizer


async def _wait_for_model(client, model_name):
    import aiohttp

    async with asyncio.timeout(30):
        while True:
            try:
                async with client.get(f"/v1/models/{model_name}/ready") as response:
                    if response.status == 200:
                        return
            except aiohttp.ClientConnectorError:
                pass  # The HTTP listener is still starting.
            await asyncio.sleep(0.05)


@pytest.mark.timeout(120)
def test_harmony_visible_stop_reaches_sglang_and_frontend(tmp_path):
    from tests.utils.constants import DynamoPortRange
    from tests.utils.port_utils import reserved_ports

    # The bindings own process-wide transport tasks. Isolate their sockets and
    # MDC cache writes from other tests even after shutdown.
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    with reserved_ports(1, DynamoPortRange.FRONTEND) as (port,):
        subprocess.run(
            [sys.executable, __file__, str(model_dir), str(port)],
            env={
                **os.environ,
                "HOME": str(home_dir),
                "PYTHONOPTIMIZE": "0",
                "HF_HUB_OFFLINE": "1",
                "DYN_SELF_HOST_METADATA": "0",
                "DYN_DISABLE_FRONTEND_NVEXT": "0",
                "DYN_TCP_RPC_HOST": "127.0.0.1",
                "DYN_TCP_RESPONSE_STREAM_HOST": "127.0.0.1",
                "DYN_EVENT_PLANE_HOST": "127.0.0.1",
            },
            check=True,
            timeout=105,
        )


async def _exercise_harmony(tmp_path, port):
    import aiohttp

    from dynamo.common.constants import DisaggregationMode
    from dynamo.llm import (
        EngineType,
        EntrypointArgs,
        ModelInput,
        ModelRuntimeConfig,
        ModelType,
        WorkerType,
        make_engine,
        register_model,
        run_input,
    )
    from dynamo.runtime import DistributedRuntime
    from dynamo.sglang.request_handlers.llm.decode_handler import DecodeWorkerHandler

    tokenizer = _write_harmony_model(tmp_path)
    call_token_id = tokenizer.token_to_id("<|call|>")
    tool_call = (
        '<|channel|>commentary to=functions.weather<|message|>{"city":"Paris"}<|call|>'
    )
    output_ids = tokenizer.encode(tool_call).ids
    assert output_ids[-1] == call_token_id

    async def results():
        yield {
            "output_ids": output_ids,
            "meta_info": {
                "id": "sample",
                "finish_reason": {"type": "stop", "matched": call_token_id},
            },
        }

    engine = SimpleNamespace(async_generate=AsyncMock(return_value=results()))
    handler = DecodeWorkerHandler(
        engine,
        SimpleNamespace(
            serving_mode=DisaggregationMode.AGGREGATED,
            server_args=SimpleNamespace(skip_tokenizer_init=True),
            dynamo_args=SimpleNamespace(
                use_sglang_tokenizer=False, enable_rl=False, max_output_tokens=None
            ),
        ),
    )
    requests = []

    async def generate(request, context):
        requests.append(request)
        async for chunk in handler.generate(request, context):
            assert "stop_reason" not in chunk
            yield chunk

    runtime = DistributedRuntime(
        asyncio.get_running_loop(),
        "mem",
        "tcp",
        event_plane="zmq",
        response_plane="tcp",
    )
    tasks = []
    model_name = "harmony-test"
    try:
        endpoint = runtime.endpoint("harmony.backend.generate")
        config = ModelRuntimeConfig()
        config.tool_call_parser = "harmony"
        await register_model(
            ModelInput.Tokens,
            ModelType.Chat,
            endpoint,
            str(tmp_path),
            model_name=model_name,
            worker_type=WorkerType.Aggregated,
            runtime_config=config,
            ignore_weights=True,
        )
        tasks.append(asyncio.ensure_future(endpoint.serve_endpoint(generate)))
        # The dynamic frontend uses the native Dynamo chat processor by default.
        frontend = await make_engine(
            runtime,
            EntrypointArgs(
                EngineType.Dynamic,
                namespace="harmony",
                http_host="127.0.0.1",
                http_port=port,
            ),
        )
        tasks.append(asyncio.ensure_future(run_input(runtime, "http", frontend)))
        async with aiohttp.ClientSession(
            base_url=f"http://127.0.0.1:{port}",
            timeout=aiohttp.ClientTimeout(total=30),
        ) as client:
            await _wait_for_model(client, model_name)
            async with client.post(
                "/v1/chat/completions",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                },
                            },
                        }
                    ],
                    "nvext": {"extra_fields": ["stop_reason"]},
                },
            ) as response:
                assert response.status == 200, await response.text()
                completion = await response.json()

        (request,) = requests
        stops = request["stop_conditions"]
        assert not stops.get("stop_token_ids")
        assert call_token_id not in (stops.get("stop_token_ids_hidden") or [])
        assert call_token_id in stops["stop_token_ids_visible"]
        params = engine.async_generate.await_args.kwargs["sampling_params"]
        assert call_token_id in params["stop_token_ids"]
        (tool,) = completion["choices"][0]["message"]["tool_calls"]
        assert tool["function"]["name"] == "weather"
        assert json.loads(tool["function"]["arguments"]) == {"city": "Paris"}
        stop_reason = completion["nvext"]["stop_reason"]
        assert isinstance(stop_reason, int) and stop_reason == call_token_id
    finally:
        runtime.shutdown()
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)


if __name__ == "__main__":
    asyncio.run(_exercise_harmony(Path(sys.argv[1]), int(sys.argv[2])))
