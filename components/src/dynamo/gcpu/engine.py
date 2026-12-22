# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from dynamo._core import Context
from dynamo.common.backend.engine import EngineConfig, RawEngine
from dynamo.common.backend.health_check import build_raw_health_check_payload
from dynamo.common.backend.worker import WorkerConfig
from dynamo.gcpu.client import GcpuClient
from dynamo.llm import ModelInput


class GcpuEngine(RawEngine):
    """Aggregated chat backend; GCPU owns tokenization and generation."""

    def __init__(self, client: GcpuClient, served_model_name: str):
        self.client = client
        self.served_model_name = served_model_name

    @classmethod
    async def from_args(
        cls, argv: list[str] | None = None
    ) -> tuple["GcpuEngine", WorkerConfig]:
        parser = argparse.ArgumentParser(description="Experimental GCPU chat backend")
        parser.add_argument(
            "--model", required=True, help="Model ID from GCPU /v1/models"
        )
        parser.add_argument("--served-model-name")
        parser.add_argument("--gcpu-url", default="http://127.0.0.1:8811")
        parser.add_argument("--request-timeout", type=float, default=300)
        parser.add_argument("--namespace", default="dynamo")
        parser.add_argument("--component", default="gcpu")
        parser.add_argument("--endpoint", default="generate")
        parser.add_argument("--discovery-backend", default="etcd")
        parser.add_argument("--request-plane", default="tcp")
        parser.add_argument(
            "--response-plane", default=os.environ.get("DYN_RESPONSE_PLANE")
        )
        parser.add_argument("--event-plane")
        args = parser.parse_args(argv)
        client = GcpuClient(
            args.gcpu_url,
            args.model,
            os.environ.get("GCPU_API_KEY"),
            args.request_timeout,
        )
        name = args.served_model_name or args.model
        return cls(client, name), WorkerConfig(
            namespace=args.namespace,
            component=args.component,
            endpoint=args.endpoint,
            model_name=args.model,
            served_model_name=name,
            model_input=ModelInput.Text,
            endpoint_types="chat",
            discovery_backend=args.discovery_backend,
            request_plane=args.request_plane,
            response_plane=args.response_plane,
            event_plane=args.event_plane,
            enable_kv_routing=False,
            enable_local_indexer=False,
        )

    async def start(self, worker_id: int) -> EngineConfig:
        await self.client.start()
        return EngineConfig(
            model=self.client.model, served_model_name=self.served_model_name
        )

    async def health_check_payload(self) -> dict[str, Any]:
        return build_raw_health_check_payload(
            {
                "model": self.served_model_name,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }
        )

    async def generate(
        self, request: dict[str, Any], context: Context
    ) -> AsyncGenerator[dict[str, Any], None]:
        if context.is_stopped():
            return
        async with aclosing(self.client.generate(request, context.id())) as stream:
            async for chunk in stream:
                if context.is_stopped():
                    return
                chunk["model"] = self.served_model_name
                yield chunk

    async def abort(self, context: Context) -> None:
        await self.client.abort(context.id())

    async def cleanup(self) -> None:
        await self.client.close()
