# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The registration wrapper for a Topology B draft prefill server.

It registers the server's card: a draft-model prefill worker whose ``runtime_data`` carries
the server's address under ``spec_decode_draft_prefill_server``. A frontend started with
``--spec-decode-choose-draft-prefill`` picks one such server for each session and passes its
address, unread, in the session request. The frontend never dispatches to the wrapper, so
it refuses every request.

Command line::

    python -m dynamo.spec_decode_adapter.prefill_server --model-name <draft model> \\
        --server-address <address>

The address is a JSON value, or else a string. An adapter that speaks the reference session
protocol (:mod:`.line_protocol`) passes it on as the open line's ``producer_url``, which must
be a string, such as ``host:port``: another value makes every session request that chose
this server invalid. Optional flags, with their defaults:
``--model-path`` (default: a card with the name only), ``--namespace`` (``dynamo``),
``--component`` (``spec_decode_draft_prefill``), ``--endpoint`` (``generate``),
``--discovery-backend`` (``etcd``), ``--request-plane`` (``tcp``) and ``--event-plane``. Run
one wrapper per draft prefill server, in the target's namespace.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import AsyncGenerator
from typing import Any

from dynamo._core import Context
from dynamo.common.backend.engine import (
    EngineConfig,
    GenerateChunk,
    GenerateRequest,
    LLMEngine,
    LlmRegistration,
)
from dynamo.common.backend.run import run
from dynamo.common.backend.worker import WorkerConfig
from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import BackendProtocol

from .protocol import (
    BLOCK_VERSION,
    DRAFT_PREFILL_SERVER_KEY,
    MODEL_ROLE_DRAFT,
    VERSION_KEY,
)


def _address(value: str) -> Any:
    """The address as given: a JSON value, or else a plain string."""
    try:
        return json.loads(value)
    except ValueError:
        return value


class DraftPrefillServerEngine(LLMEngine):
    """Registers one draft prefill server; serves nothing."""

    def __init__(self, *, model_name: str, address: Any) -> None:
        self.model_name = model_name
        self.address = address

    @classmethod
    async def from_args(
        cls, argv: list[str] | None = None
    ) -> tuple[DraftPrefillServerEngine, WorkerConfig]:
        parser = argparse.ArgumentParser(
            description="Disaggregated speculative decoding, session setting: register a "
            "draft prefill server with the frontend."
        )
        parser.add_argument(
            "--model-name", required=True, help="The draft model's served name."
        )
        parser.add_argument(
            "--model-path",
            default="",
            help="The draft model's path or Hugging Face name, for its card's tokenizer "
            "(default: a card with the name only).",
        )
        parser.add_argument(
            "--server-address",
            required=True,
            help="The server's address, opaque to Dynamo: a JSON value, or else a string.",
        )
        parser.add_argument("--namespace", default="dynamo")
        parser.add_argument("--component", default="spec_decode_draft_prefill")
        parser.add_argument("--endpoint", default="generate")
        parser.add_argument("--discovery-backend", default="etcd")
        parser.add_argument("--request-plane", default="tcp")
        parser.add_argument("--event-plane", default=None)
        args = parser.parse_args(argv)

        engine = cls(model_name=args.model_name, address=_address(args.server_address))
        worker_config = WorkerConfig(
            namespace=args.namespace,
            component=args.component,
            endpoint=args.endpoint,
            model_name=args.model_path,
            served_model_name=args.model_name,
            discovery_backend=args.discovery_backend,
            request_plane=args.request_plane,
            event_plane=args.event_plane,
            disaggregation_mode=DisaggregationMode.PREFILL,
            enable_kv_routing=False,
        )
        return engine, worker_config

    async def start(self, worker_id: int) -> EngineConfig:
        del worker_id
        return EngineConfig(
            model=self.model_name,
            served_model_name=self.model_name,
            runtime_data={DRAFT_PREFILL_SERVER_KEY: self.address},
            llm=LlmRegistration(
                model_role=MODEL_ROLE_DRAFT,
                disagg_spec_decode={VERSION_KEY: BLOCK_VERSION},
            ),
        )

    async def generate(
        self, request: GenerateRequest, context: Context
    ) -> AsyncGenerator[GenerateChunk, None]:
        raise BackendProtocol(
            "a draft prefill server's registration wrapper serves no requests: the "
            "frontend passes the server's address in each session request instead"
        )
        yield  # type: ignore[unreachable]

    async def cleanup(self) -> None:
        pass


def main() -> None:
    run(DraftPrefillServerEngine)


if __name__ == "__main__":
    main()
