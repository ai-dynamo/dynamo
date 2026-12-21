# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any, AsyncGenerator, Dict, Optional

import sglang as sgl

from dynamo._core import Context
from dynamo.common.backend import logprobs as _shared_logprobs
from dynamo.common.http.url_validator import UrlValidationPolicy
from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.health_check import HEALTH_CHECK_KEY
from dynamo.sglang._compat import (
    cache_salt_kwargs,
    require_reasoning_kwargs,
    routed_dp_rank_kwargs,
)
from dynamo.sglang._disagg import validate_disagg_parallel_sampling
from dynamo.sglang.agent_session import agent_session_kwargs
from dynamo.sglang.args import Config
from dynamo.sglang.engine_generate import (
    build_native_generate_request,
    native_generate_payload,
    native_generate_stream,
    new_sglang_request_id,
)
from dynamo.sglang.kv_hints import kv_hint_kwargs
from dynamo.sglang.publisher import DynamoSglangPublisher
from dynamo.sglang.request_handlers.handler_base import BaseWorkerHandler
from dynamo.sglang.request_handlers.llm.decode_handler import (
    _apply_model_default_sampling_params,
    _kv_cache_hit_engine_data,
    _model_default_sampling_params,
    _native_payload_is_batched,
    _ordered_cancellation_request_id,
    _raise_if_sglang_error,
    _sampling_option_params,
    _validate_stop_token_ids,
)
from dynamo.sglang.request_handlers.llm.mm_disagg_utils import (
    build_disagg_mm_kwargs,
    engine_consumes_media,
    raise_if_unextracted_multimodal,
    reject_unconsumed_media,
)
from dynamo.sglang.request_handlers.multimodal.nvdec_video_decoder import (
    engine_allowed_media_domains,
    engine_mm_processor_name,
    engine_model_type,
    install_load_video_passthrough,
    resolve_sglang_video_inputs,
    with_sglang_allowed_media_domains,
)
from dynamo.sglang.request_utils import request_cache_salt
from dynamo.sglang.thinking_budget import (
    apply_thinking_budget,
    thinking_budget_requested,
)

# Sentinel value matching u32::MAX from the C/Go prefill-routing ABI.
# This remains as a compatibility fallback for older callers that still encode
# an unresolved data-parallel rank in-band instead of omitting the field.
_DP_RANK_UNSET = 2**32 - 1


class PrefillWorkerHandler(BaseWorkerHandler):
    """Handler for prefill workers in disaggregated serving mode."""

    # Class-level default: __init__ replaces it with UrlValidationPolicy.from_env(),
    # but handlers built via __new__ in unit tests keep None, which skips the
    # video-URL fetch path entirely.
    _url_policy: UrlValidationPolicy | None = None

    def __init__(
        self,
        engine: sgl.Engine,
        config: Config,
        publisher: DynamoSglangPublisher,
        generate_endpoint=None,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        """Initialize prefill worker handler.

        Args:
            engine: The SGLang engine instance.
            config: SGLang and Dynamo configuration.
            publisher: The SGLang publisher instance.
            generate_endpoint: The endpoint handle for discovery registration.
            shutdown_event: Optional event to signal shutdown.
        """
        self.engine = engine
        self.bootstrap_host, self.bootstrap_port = self._get_bootstrap_info(self.engine)
        super().__init__(engine, config, publisher, generate_endpoint, shutdown_event)
        self._consume_tasks: set[asyncio.Task[Any]] = set()
        # Prefill samples the first output token, so it needs the same defaults
        # as decode.
        self._default_sampling_params = _model_default_sampling_params(self.engine)
        # NVDEC hardware decode for H.264/H.265 video input on the engine path:
        # resolve fetched video bytes into an NvdecVideoDecoder so SGLang keeps
        # its own frame-selection policy (see nvdec_video_decoder).
        self._url_policy = with_sglang_allowed_media_domains(
            UrlValidationPolicy.from_env(),
            engine=self.engine,
            server_args=config.server_args,
        )
        install_load_video_passthrough()
        logging.info(
            f"Prefill worker handler initialized - bootstrap host: {self.bootstrap_host}, bootstrap port: {self.bootstrap_port}"
        )

    def cleanup(self) -> None:
        """Shutdown the prefill engine and cleanup resources."""
        # Cancel all pending consume tasks
        for task in self._consume_tasks:
            if not task.done():
                task.cancel()
        self._consume_tasks.clear()

        super().cleanup()
        self.engine.shutdown()
        logging.info("Prefill engine shutdown")

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate prefill output and provide bootstrap info for decode worker.

        Args:
            request: Request dict with 'request', 'sampling_params', and possibly 'bootstrap_room' keys.
            context: Context object for cancellation handling.

        Yields:
            Bootstrap info dict with host, port, and room for decode worker connection.
        """
        nvtx_stages = _nvtx.handler_stages("prefill", context.id())
        try:
            validate_disagg_parallel_sampling(request)
            logging.debug(f"New Request ID: {context.id()}")
            sglang_request_id = new_sglang_request_id()
            logging.debug(
                "Submitted SGLang Request ID: %s, Context: %s",
                sglang_request_id,
                context.id(),
            )

            if "request" in request:
                # DisaggPreprocessedRequest format
                inner_request = request["request"]
                sampling_params = request.get("sampling_params", {})
            else:
                inner_request = request
                sampling_opts = request.get("sampling_options", {})
                stop_conditions = request.get("stop_conditions", {})
                sampling_params = {
                    "n": sampling_opts.get("n"),
                    "max_new_tokens": stop_conditions.get("max_tokens"),
                    **_sampling_option_params(sampling_opts),
                    **self._get_guided_decoding_params(
                        sampling_opts.get("guided_decoding")
                    ),
                }
                sampling_params = {
                    k: v for k, v in sampling_params.items() if v is not None
                }
                _apply_model_default_sampling_params(
                    sampling_params,
                    request,
                    self._default_sampling_params,
                    self.config.dynamo_args.enable_rl,
                )
            native_payload = native_generate_payload(inner_request)
            has_thinking_budget = False
            if native_payload is None:
                self._validate_structural_tag_backend(sampling_params)
                has_thinking_budget = thinking_budget_requested(inner_request)
                sampling_params = apply_thinking_budget(
                    inner_request,
                    sampling_params,
                    self.config.server_args,
                    engine=self.engine,
                )
                sampling_params["n"] = 1
                sampling_params["max_new_tokens"] = 1

            # Use provided bootstrap_info if available (e.g., for health checks with FAKE_BOOTSTRAP_HOST)
            # Otherwise use real bootstrap host/port from engine and generate room locally
            bootstrap_host = self.bootstrap_host
            bootstrap_port = self.bootstrap_port
            bootstrap_room = None

            bootstrap_info_from_req = inner_request.get("bootstrap_info")
            if isinstance(bootstrap_info_from_req, dict):
                # Allow overriding bootstrap_host for fake-transfer mode (health checks)
                if "bootstrap_host" in bootstrap_info_from_req:
                    bootstrap_host = bootstrap_info_from_req["bootstrap_host"]
                    logging.debug(
                        f"Using request-provided bootstrap_host: {bootstrap_host}"
                    )
                if "bootstrap_port" in bootstrap_info_from_req:
                    bootstrap_port = bootstrap_info_from_req["bootstrap_port"]
                    logging.debug(
                        f"Using request-provided bootstrap_port: {bootstrap_port}"
                    )
                bootstrap_room = bootstrap_info_from_req.get("bootstrap_room")
                if bootstrap_room is not None:
                    logging.debug(
                        f"Using router-provided bootstrap_room: {bootstrap_room}"
                    )

            if bootstrap_room is None:
                bootstrap_room = self._generate_bootstrap_room()
                logging.debug(f"Generated bootstrap_room locally: {bootstrap_room}")

            bootstrap_info = {
                "bootstrap_host": bootstrap_host,
                "bootstrap_port": bootstrap_port,
                "bootstrap_room": bootstrap_room,
            }

            input_param = self._get_input_param(inner_request)
            # Native requests forward client stop IDs to the prefill engine; rejecting here
            # also avoids staging KV for a decode leg that would refuse the request.
            _validate_stop_token_ids(self, inner_request)

            # Prefill encodes the media so the KV it transfers carries the vision
            # context; decode extracts the same URLs to match the token layout.
            raise_if_unextracted_multimodal(inner_request)
            reject_unconsumed_media(
                inner_request, consumes_media=engine_consumes_media(self.engine)
            )
            mm_kwargs = build_disagg_mm_kwargs(
                inner_request, routing_labels=self._mm_routing_labels_supported
            )
            if mm_kwargs.get("video_data") and self._url_policy is not None:
                mm_kwargs["video_data"] = await resolve_sglang_video_inputs(
                    mm_kwargs["video_data"],
                    url_policy=self._url_policy,
                    model_type=engine_model_type(self.engine),
                    mm_processor_name=engine_mm_processor_name(self.engine),
                    allowed_media_domains=engine_allowed_media_domains(self.engine),
                    request_id=context.id(),
                )

            routing = inner_request.get("routing") or {}
            priority = routing.get("priority")
            dp_rank = routing.get("dp_rank")

            if dp_rank is not None and dp_rank == _DP_RANK_UNSET:
                dp_rank = None

            trace_header = context.trace_headers() if self.enable_trace else None

            lora_path = self._resolve_lora(inner_request)
            if lora_path:
                logging.debug(
                    f"Prefill request {context.id()} will use LoRA adapter: {lora_path}"
                )

            priority_kwargs = self._priority_kwargs(priority)
            if native_payload is not None:
                input_ids = input_param.get("input_ids")
                native_payload_is_batched = _native_payload_is_batched(
                    {"input_ids": input_ids}
                )
                if not isinstance(input_ids, list):
                    raise ValueError("native SGLang Generate requires token input")
                native_request = build_native_generate_request(
                    native_payload,
                    input_ids=input_ids,
                    request_id=sglang_request_id,
                    priority=priority_kwargs.get("priority"),
                    sampling_overrides={"n": 1, "max_new_tokens": 1},
                    bootstrap_host=bootstrap_host,
                    bootstrap_port=bootstrap_port,
                    bootstrap_room=bootstrap_room,
                    external_trace_header=trace_header,
                    routed_dp_rank=dp_rank,
                    lora_path=lora_path,
                    cache_salt=request_cache_salt(inner_request),
                    kv_hint=inner_request.get("kv_hint"),
                )
                submitted_request_id = _ordered_cancellation_request_id(
                    sglang_request_id,
                    native_request.sampling_params,
                    supported=getattr(self, "_supports_ordered_cancellation", False),
                    batched=native_payload_is_batched,
                )
                # The engine stream is lazy: SGLang submits the request when it is
                # first consumed, after the bootstrap info below has been yielded.
                nvtx_stages.end_prepare(sglang_request_id)
                results = native_generate_stream(self.engine, native_request)
            else:
                submitted_request_id = _ordered_cancellation_request_id(
                    sglang_request_id,
                    sampling_params,
                    supported=getattr(self, "_supports_ordered_cancellation", False),
                    batched=False,
                )
                output_options = inner_request.get("output_options", {}) or {}
                # Prompt logprobs are discarded until the handoff carries their metadata.
                logprob_kwargs = _shared_logprobs.build_sglang_logprob_kwargs(
                    {"logprobs": output_options.get("logprobs")},
                )
                # The engine stream is lazy: SGLang submits the request when it is
                # first consumed, after the bootstrap info below has been yielded.
                nvtx_stages.end_prepare(sglang_request_id)
                results = await self.engine.async_generate(
                    **input_param,
                    **logprob_kwargs,
                    **mm_kwargs,
                    **cache_salt_kwargs(self.engine, request_cache_salt(inner_request)),
                    sampling_params=sampling_params,
                    stream=True,
                    **require_reasoning_kwargs(
                        self.engine,
                        inner_request,
                        thinking_budget_requested=has_thinking_budget,
                    ),
                    bootstrap_host=bootstrap_host,
                    bootstrap_port=bootstrap_port,
                    bootstrap_room=bootstrap_room,
                    external_trace_header=trace_header,
                    rid=sglang_request_id,
                    **routed_dp_rank_kwargs(self.engine, dp_rank),
                    lora_path=lora_path,
                    **priority_kwargs,
                    **agent_session_kwargs(self.engine, inner_request),
                    **kv_hint_kwargs(self.engine, inner_request),
                )
            if inner_request.get(HEALTH_CHECK_KEY):
                # Canary: stream engine output so the Rust canary sees scheduler output.
                # No _cancellation_monitor — probe is bounded (max_tokens=1, FAKE_BOOTSTRAP_HOST).
                nvtx_stages.start_first_output()
                async for res in results:
                    if nvtx_stages.first_output_pending:
                        nvtx_stages.first_output()
                    yield res
                return

            # Yield bootstrap_info for PrefillRouter - required for async generator
            # contract and Rust-side expects disaggregated_params in first output.
            yield {
                "token_ids": [],
                "text": None,
                "finish_reason": None,
                "disaggregated_params": bootstrap_info,
            }

            task = asyncio.create_task(
                self._consume_results(
                    results, submitted_request_id, context, nvtx_stages=nvtx_stages
                )
            )
            self._consume_tasks.add(task)
            task.add_done_callback(self._consume_tasks.discard)

            final_meta_info = await task
            if final_meta_info is None:
                return
            finish_reason = final_meta_info.get("finish_reason")
            if isinstance(finish_reason, dict) and finish_reason.get("type") == "abort":
                # Unsolicited error-bearing aborts raise while consuming the stream.
                # An ordinary backend cancellation must also terminate decode,
                # rather than looking like a successful prefill handoff.
                yield {"token_ids": [], "finish_reason": "cancelled"}
                return
            # Bootstrap happens before prefill runs, so the cache-hit report for
            # this attempt needs its own trailing chunk.
            kv_cache_hit = _kv_cache_hit_engine_data(final_meta_info)
            if kv_cache_hit:
                yield {"token_ids": [], "engine_data": {"kv_cache_hit": kv_cache_hit}}
        finally:
            nvtx_stages.close()

    async def _consume_results(
        self,
        results: AsyncIterator[Any],
        submitted_request_id: str | None,
        context: Context,
        nvtx_stages: Any = _nvtx.NO_STAGES,
    ) -> Optional[Dict[str, Any]]:
        """Consume async generator results without forwarding them.

        Args:
            results: Async generator from engine.async_generate.
            submitted_request_id: Exact engine ID known before output, when supported.
            context: Context object for cancellation handling.

        Returns:
            The finished result's ``meta_info``, or None when the request was
            cancelled or never finished.
        """
        # Preserve the response ID as a fallback if SGLang replaces the submitted ID.
        request_id_future: asyncio.Future[str] = asyncio.Future()
        final_meta_info: Optional[Dict[str, Any]] = None
        async with self._cancellation_monitor(
            request_id_future, context, submitted_request_id
        ) as cancellation_task:
            # The shared iterator briefly drains after abort so SGLang can
            # clean up, then closes a stream that does not terminate.
            nvtx_stages.start_first_output()
            async for res in self._stream_until_cancelled(results, cancellation_task):
                if nvtx_stages.first_output_pending:
                    nvtx_stages.first_output()
                meta_info = res.get("meta_info") or (
                    res.get("engine_data", {})
                    .get("sglang_response", {})
                    .get("meta_info", {})
                )
                if meta_info.get("finish_reason"):
                    final_meta_info = meta_info
                if not request_id_future.done():
                    sglang_request_id = meta_info.get("id")
                    if sglang_request_id:
                        request_id_future.set_result(sglang_request_id)
                        logging.debug(f"New Prefill Request ID: {sglang_request_id}")

                finish_reason = meta_info.get("finish_reason")
                if isinstance(finish_reason, dict):
                    if cancellation_task.done():
                        # SGLang reports our bootstrap-queue abort with status 500.
                        # Keep draining so engine-side request cleanup can finish.
                        continue
                    # Bootstrap has already been sent. Surface failures now so
                    # the router can cancel decode instead of waiting for KV.
                    _raise_if_sglang_error(finish_reason, context)
                    if finish_reason.get("type") == "abort":
                        break

            if cancellation_task.done():
                return None
        return final_meta_info
