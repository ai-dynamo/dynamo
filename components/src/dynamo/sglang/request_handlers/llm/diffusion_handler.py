# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
from typing import Any, AsyncGenerator, Dict, Optional

import sglang as sgl

from dynamo._core import Context
from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang._compat import cache_salt_kwargs
from dynamo.sglang.args import Config
from dynamo.sglang.publisher import DynamoSglangPublisher
from dynamo.sglang.request_handlers.llm.decode_handler import (
    DecodeWorkerHandler,
    _validate_stop_token_ids,
)
from dynamo.sglang.request_handlers.llm.mm_disagg_utils import reject_unconsumed_media
from dynamo.sglang.request_utils import request_cache_salt
from dynamo.sglang.thinking_budget import thinking_budget_requested


class DiffusionWorkerHandler(DecodeWorkerHandler):
    """
    Handler for diffusion language model workers.
    """

    def __init__(
        self,
        engine: sgl.Engine,
        config: Config,
        publisher: Optional[DynamoSglangPublisher] = None,
        generate_endpoint=None,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Initialize diffusion worker handler.

        Args:
            engine: SGLang engine with diffusion algorithm configured.
            config: SGLang and Dynamo configuration.
            publisher: Optional metrics publisher.
            generate_endpoint: The endpoint handle for discovery.
            shutdown_event: Optional event to signal shutdown.
        """
        super().__init__(engine, config, publisher, generate_endpoint, shutdown_event)

        # Validate that diffusion algorithm is configured
        if (
            not hasattr(engine.tokenizer_manager.server_args, "dllm_algorithm")
            or engine.tokenizer_manager.server_args.dllm_algorithm is None
        ):
            logging.error(
                "SGLang engine does not have dllm_algorithm configured. "
                "Diffusion LM behavior may not be active."
                "Please check the SGLang engine configuration."
            )
        else:
            logging.info(
                f"Diffusion worker initialized with algorithm: "
                f"{engine.tokenizer_manager.server_args.dllm_algorithm}"
            )

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate response using diffusion LM.

        Args:
            request: Request dict with input and sampling parameters.
            context: Context object for cancellation handling.

        Yields:
            Response dicts with token_ids or OpenAI-formatted chunks.
        """
        if thinking_budget_requested(request):
            raise InvalidArgument(
                "thinking_token_budget is unsupported by diffusion language model workers"
            )

        nvtx_stages = _nvtx.handler_stages("aggregated", context.id())
        try:
            logging.debug(
                f"Starting diffusion generation for request {context.id()}, "
                f"input_tokens={len(request.get('token_ids', []))}"
            )

            # The diffusion path never forwards media to the engine.
            reject_unconsumed_media(request, consumes_media=False)

            # Get input parameters (tokens or text)
            input_param = self._get_input_param(request)
            _validate_stop_token_ids(self, request)

            # Build sampling parameters
            sampling_params = self._build_sampling_params(request)

            # Generate trace info if tracing is enabled
            trace_header = context.trace_headers() if self.enable_trace else None
            trace_id = context.id() if trace_header else None

            nvtx_stages.engine_start(trace_id)
            async_gen = await self.engine.async_generate(
                **input_param,
                sampling_params=sampling_params,
                stream=True,  # Always stream for Dynamo
                **cache_salt_kwargs(self.engine, request_cache_salt(request)),
                external_trace_header=trace_header,
                rid=trace_id,
            )

            # Process stream output (token-based or text-based)
            if not self.use_sglang_tokenizer:
                async for out in self._process_token_stream(
                    async_gen,
                    context,
                    nvtx_stages=nvtx_stages,
                    num_choices=sampling_params.get("n") or 1,
                ):
                    yield out
            else:
                async for out in self._process_text_stream(
                    async_gen, context, nvtx_stages=nvtx_stages
                ):
                    yield out
        finally:
            nvtx_stages.close()

    def cleanup(self) -> None:
        super().cleanup()
