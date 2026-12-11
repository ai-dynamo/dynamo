# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight token-based worker for vLLM frontend pre/post integration tests."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import uvloop
from transformers import AutoTokenizer
from vllm.config import StructuredOutputsConfig

from dynamo.common.token_budget import TokenBudget, publish_token_budget
from dynamo.common.utils.structural_tag import publish_vllm_structural_tag_backend
from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.llm.exceptions import InvalidArgument, WorkerOverloaded
from dynamo.runtime import DistributedRuntime
from tests.frontend.test_prepost import OUTPUTS_INTERVAL_20
from tests.frontend.test_vllm_prepost_integration import (
    CAPTURE_PATH_ENV,
    ENTRY_INVALID_MARKER,
    ENTRY_OVERLOAD_MARKER,
    TOKEN_BUDGET_LIMIT,
)
from tests.utils.constants import QWEN


class VllmPrepostTestHandler:
    """Captures tokenized requests and streams a fixed token response."""

    def __init__(self, model_name: str = QWEN):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _write_capture(self, request: dict[str, Any]) -> None:
        capture_path = os.environ.get(CAPTURE_PATH_ENV)
        if not capture_path:
            return

        token_ids = request.get("token_ids", [])
        captured = {
            "model": request.get("model"),
            "token_ids": token_ids,
            "stop_conditions": request.get("stop_conditions"),
            "sampling_options": request.get("sampling_options"),
            "output_options": request.get("output_options"),
            "eos_token_ids": request.get("eos_token_ids"),
            "agent_context": request.get("agent_context"),
            "image_cache_scope": request.get("image_cache_scope"),
            "routing": request.get("routing"),
            "decoded_prompt": self.tokenizer.decode(
                token_ids,
                skip_special_tokens=False,
            ),
        }

        path = Path(capture_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(captured), encoding="utf-8")
        tmp_path.replace(path)

    def generate(self, request: dict[str, Any], context):
        # Raise before returning the generator, as a handler that refuses a
        # request at entry does.
        prompt = self.tokenizer.decode(request.get("token_ids", []))
        if ENTRY_INVALID_MARKER in prompt:
            raise InvalidArgument("rejected at handler entry")
        if ENTRY_OVERLOAD_MARKER in prompt:
            raise WorkerOverloaded("overloaded at handler entry")
        return self._stream(request)

    async def _stream(self, request: dict[str, Any]):
        self._write_capture(request)

        for output in OUTPUTS_INTERVAL_20:
            chunk = {"token_ids": list(output.token_ids)}
            if output.finish_reason is not None:
                chunk["finish_reason"] = output.finish_reason
            if output.stop_reason is not None:
                chunk["stop_reason"] = output.stop_reason
            yield chunk


async def main():
    """Register a token-based chat model and stream deterministic responses."""

    runtime = DistributedRuntime(asyncio.get_running_loop(), "etcd", "tcp")
    endpoint = runtime.endpoint("test.vllm-prepost.generate")
    runtime_config = ModelRuntimeConfig()
    runtime_config.set_structural_tag({"scope": "always", "schema": "strict"})
    # As a vLLM worker publishes it: an oversized prompt is rejected, an oversized
    # output limit is capped by the engine.
    publish_token_budget(
        runtime_config,
        TokenBudget(
            combined_limit=TOKEN_BUDGET_LIMIT,
            reject_prompt_overflow=True,
            reject_total_overflow=False,
        ),
    )
    publish_vllm_structural_tag_backend(
        runtime_config,
        SimpleNamespace(
            structured_outputs_config=StructuredOutputsConfig(backend="auto")
        ),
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

    handler = VllmPrepostTestHandler(QWEN)
    await endpoint.serve_endpoint(handler.generate)


if __name__ == "__main__":
    uvloop.run(main())
