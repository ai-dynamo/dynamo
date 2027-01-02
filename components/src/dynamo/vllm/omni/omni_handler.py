# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import copy
import functools
import logging
import os
import random
from contextlib import aclosing
from types import SimpleNamespace
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Coroutine,
    Dict,
    Optional,
    TypeVar,
    Union,
    cast,
)

import PIL.Image
from fsspec.implementations.dirfs import DirFileSystem
from vllm.exceptions import VLLMClientError
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt
from vllm_omni.model_extras import build_image_to_image_prompt, get_model_class_name

from dynamo._core import Context
from dynamo.common.backend.health_check import is_probe
from dynamo.common.multimodal import ImageLoader
from dynamo.common.protocols import sanitize_media_passthrough
from dynamo.common.protocols.audio_protocol import NvCreateAudioSpeechRequest
from dynamo.common.protocols.image_protocol import ImageNvExt, NvCreateImageRequest
from dynamo.common.protocols.video_protocol import NvCreateVideoRequest, VideoNvExt
from dynamo.common.rl import RLAdminValidationError
from dynamo.common.utils.cmaf_video import is_cmaf_request
from dynamo.common.utils.output_modalities import (
    RequestType,
    get_output_modalities,
    parse_request_type,
)
from dynamo.common.utils.video_utils import (
    DEFAULT_VIDEO_NUM_FRAMES,
    compute_num_frames,
    parse_size,
)
from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.llm.exceptions import EngineShutdown, InvalidArgument
from dynamo.vllm.errors import vllm_client_error_to_public_error
from dynamo.vllm.handlers import get_lora_manager
from dynamo.vllm.omni.audio_handler import AudioGenerationHandler
from dynamo.vllm.omni.base_handler import BaseOmniHandler

# Re-exported: EngineInputs moved to its own module so the per-modality
# builders can annotate it without importing this handler.
from dynamo.vllm.omni.engine_inputs import EngineInputs
from dynamo.vllm.omni.health_check import generation_error, has_completed_output
from dynamo.vllm.omni.image_edit import ImageEditLimits, load_image_edit_references
from dynamo.vllm.omni.output_formatter import (
    AudioAggregateState,
    AudioStreamState,
    OutputFormatter,
    _normalize_image_output_options,
)
from dynamo.vllm.omni.request_validation import (
    UNSUPPORTED_JSON_SCHEMA_MESSAGE,
    apply_json_schema_response_format,
    is_json_schema_request,
    is_llm_stage,
    json_schema_stage_index,
    output_modalities_for_request,
)
from dynamo.vllm.omni.utils import (
    audio_output_is_cumulative,
    build_image_generation_prompt,
    ensure_awaited,
    image_generation_negative_prompt_from_request,
    image_generation_sampling_overrides,
    image_generation_size_from_request,
    image_generation_size_from_str,
    streaming_sampling_params,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

DEFAULT_VIDEO_FPS = 16


def _apply_media_passthrough(
    sp: OmniDiffusionSamplingParams, extra_args: Optional[Dict[str, Any]]
) -> None:
    """Hand frontend-forwarded passthrough knobs to the engine.

    The frontend nests a request's unknown top-level fields (an OpenAI
    client's ``extra_body``) under ``extra_args["media_passthrough"]``.
    ``sanitize_media_passthrough`` drops the request if any knob names a
    path/checkpoint or a policy control, then the rest ride ``sp.extra_args``
    to the engine. Nothing is set on the sampling params by attribute name:
    a caller-controlled key must not choose which attribute it writes.
    """
    knobs = sanitize_media_passthrough(extra_args)
    if not knobs:
        return
    existing = getattr(sp, "extra_args", None)
    if isinstance(existing, dict):
        existing.update(knobs)
    else:
        try:
            sp.extra_args = knobs
        except (AttributeError, TypeError):
            logger.warning(
                "Dropping media passthrough knobs %s: sampling params expose "
                "no extra_args",
                sorted(knobs),
            )


class OmniHandler(BaseOmniHandler):
    """Unified handler for multi-stage pipelines using vLLM-Omni.

    Handles image generation/editing, video generation, and audio generation.
    Audio/TTS logic is delegated to AudioGenerationHandler via composition.
    """

    @staticmethod
    def _apply_lora_to_sampling_params(
        sampling_params_list: list | None,
        lora_request: LoRARequest | None,
    ) -> None:
        """Attach LoRA to diffusion sampling params in-place.

        AsyncOmni diffusion stages consume LoRA from OmniDiffusionSamplingParams.
        The top-level generate(lora_request=...) argument is not sufficient for
        diffusion-only paths.
        """
        if lora_request is None or sampling_params_list is None:
            return

        for sp in sampling_params_list:
            if isinstance(sp, OmniDiffusionSamplingParams):
                try:
                    sp.lora_request = lora_request
                except (AttributeError, TypeError) as exc:
                    raise RuntimeError(
                        "OmniDiffusionSamplingParams no longer exposes "
                        "'lora_request'; cannot apply diffusion LoRA"
                    ) from exc

    def _resolve_and_apply_lora(
        self,
        model_name: str | None,
        sampling_params_list: list | None,
    ) -> LoRARequest | None:
        lora_request = super()._resolve_lora_request(model_name)
        self._apply_lora_to_sampling_params(sampling_params_list, lora_request)
        return lora_request

    @staticmethod
    def _extract_lora_name_from_request(request: Any) -> str | None:
        """Best-effort LoRA name extraction for admin unload compatibility.

        Accepts multiple request shapes used by compatibility aliases and
        engine-update forwarding layers.

        Note:
            This is intentionally broader than the base helper
            ``require_lora_unload_request`` (which expects canonical
            ``lora_name``). Omni accepts common alias keys here to remain
            compatible with multiple forwarding layers.
        """
        if not isinstance(request, dict):
            return None

        # Canonical body shape.
        lora_name = request.get("lora_name")
        if isinstance(lora_name, str) and lora_name:
            return lora_name

        # Compatibility shapes that may appear in alias forwarding.
        for key in ("name", "adapter_name", "model"):
            value = request.get(key)
            if isinstance(value, str) and value:
                return value

        return None

    @staticmethod
    def _local_path_from_uri(uri: str) -> str:
        if uri.startswith("file://"):
            return uri[len("file://") :]
        return uri

    @staticmethod
    def _lora_error_payload(
        lora_name: str, message: str, **extra: Any
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": "error",
            "message": message,
            "lora_name": lora_name,
        }
        payload.update(extra)
        return payload

    def __init__(
        self,
        runtime,
        config,
        default_sampling_params: Dict[str, Any],
        shutdown_event: asyncio.Event | None = None,
        media_output_fs: Optional[DirFileSystem] = None,
        media_output_http_url: Optional[str] = None,
        generate_endpoint=None,
    ):
        """Initialize the unified Omni handler.

        Args:
            runtime: Dynamo distributed runtime.
            component: Dynamo component handle.
            config: Parsed Config object from args.py.
            default_sampling_params: Default sampling parameters dict.
            shutdown_event: Optional asyncio event for graceful shutdown.
            media_output_fs: Filesystem for storing generated images/videos.
            media_output_http_url: Base URL for rewriting media paths in responses.
        """
        self._image_edit_limits = ImageEditLimits.from_env()
        super().__init__(
            runtime=runtime,
            config=config,
            default_sampling_params=default_sampling_params,
            shutdown_event=shutdown_event,
        )
        self.media_output_fs = media_output_fs
        self.media_output_http_url = media_output_http_url
        self._image_loader = ImageLoader()
        self._image_edit_loader = ImageLoader(max_pixels=self._image_edit_limits.pixels)
        self.generate_endpoint = generate_endpoint

        # Keep parity with BaseWorkerHandler LoRA resolver contract.
        self._served_model_name = config.served_model_name or config.model
        self._served_model_aliases = tuple(
            getattr(config, "served_model_aliases", ()) or ()
        )
        self.engine_args = SimpleNamespace(model=config.model)

        self.output_formatter = OutputFormatter(
            model_name=config.served_model_name or config.model,
            media_fs=media_output_fs,
            media_http_url=media_output_http_url,
            default_fps=getattr(config, "default_video_fps", 16),
            image_png_compression_level=config.image_png_compression_level,
        )

        # Audio/TTS handler — composition, not inheritance.
        self.audio = AudioGenerationHandler(
            config=config,
            engine_client=self.engine_client,
            media_output_fs=media_output_fs,
            media_output_http_url=media_output_http_url,
        )

    @functools.cached_property
    def _lora_enabled(self) -> bool:
        # Match non-Omni LoRA gating: engine must be started with LoRA support
        # and the LoRA manager must be initialized.
        return bool(getattr(self.config.engine_args, "enable_lora", False)) and (
            get_lora_manager() is not None
        )

    def _parse_lora_unload_request(self, request: Any) -> str:
        # Keep broad key compatibility via _extract_lora_name_from_request,
        # but preserve the shared validation contract by raising
        # RLAdminValidationError when no valid LoRA name is provided.
        lora_name = self._extract_lora_name_from_request(request)
        if not lora_name:
            raise RLAdminValidationError("'lora_name' is required in request")
        return lora_name

    async def _resolve_lora_source_path(self, lora_uri: str) -> tuple[bool, str]:
        if lora_uri.startswith("file://"):
            lora_path = self._local_path_from_uri(lora_uri)
            if not os.path.exists(lora_path):
                return False, f"Local LoRA path does not exist: {lora_path}"
            return True, lora_path
        return await super()._resolve_lora_source_path(lora_uri)

    async def _register_lora_discovery(self, lora_name: str, lora_id: int) -> None:
        if self.generate_endpoint is None:
            logger.debug(
                "Cannot publish LoRA '%s': generate_endpoint=%s",
                lora_name,
                self.generate_endpoint,
            )
            return

        runtime_config = ModelRuntimeConfig()
        model_type = get_output_modalities(
            self.config.output_modalities,
            self.config.model,
        )
        if model_type is None:
            model_type = ModelType.Images

        await register_model(
            model_input=ModelInput.Text,
            model_type=model_type,
            endpoint=self.generate_endpoint,
            model_path=self.config.model,
            kv_cache_block_size=self.config.engine_args.block_size,
            runtime_config=runtime_config,
            user_data={"lora_adapter": True, "lora_id": lora_id},
            lora_name=lora_name,
            base_model_path=self.config.model,
            worker_type=WorkerType.Aggregated,
            needs=[],
            max_gpu_lora_count=self._advertised_gpu_lora_capacity,
        )

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate outputs via the unified OpenAI mode.

        Args:
            request: Raw request dictionary from the Rust frontend.
            context: Dynamo context for request tracking.

        Yields:
            Response dictionaries.
        """
        request_id = context.id()
        assert request_id is not None, "Request ID is required"
        logger.debug(f"Omni Request ID: {request_id}")

        if is_probe(request):
            await self._check_health(request, context, request_id)
            yield {}
            return

        try:
            async with aclosing(
                self._generate_openai_mode(request, context, request_id)
            ) as response:
                async for chunk in response:
                    if error := generation_error(chunk):
                        raise RuntimeError(f"Omni generation failed: {error}")
                    yield chunk
        except VLLMClientError as exc:
            # vLLM request errors (prompt too long, too many multimodal items) are
            # not ValueErrors, so the bindings would otherwise answer 500.
            raise vllm_client_error_to_public_error(exc) from exc

    async def _check_health(
        self, request: Dict[str, Any], context: Context, request_id: str
    ) -> None:
        await ensure_awaited(self.engine_client.check_health())
        if len(request) == 1:
            return

        # A probe acknowledges a complete protocol result, never progress. This
        # also protects releases whose runtime checks only the first response.
        _, request_type = parse_request_type(
            request,
            output_modalities_for_request(request, self.config.output_modalities),
        )
        has_output = False
        async with aclosing(
            self._generate_openai_mode(request, context, request_id)
        ) as response:
            async for chunk in response:
                if not chunk:
                    continue
                if error := generation_error(chunk):
                    raise RuntimeError(f"Omni health check failed: {error}")
                has_output |= has_completed_output(chunk, request_type)
        if not has_output:
            raise RuntimeError("Omni health check produced no completed output")
        await ensure_awaited(self.engine_client.check_health())

    async def _generate_openai_mode(
        self, request: Dict[str, Any], context: Context, request_id: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Single generation path for all request protocols and output modalities."""

        schema_request = is_json_schema_request(request)
        if schema_request:
            json_schema_stage_index(
                request,
                self.engine_client.stage_configs,
                output_modalities=self.config.output_modalities,
            )
        try:
            parsed_request_raw, request_type = parse_request_type(
                request,
                output_modalities_for_request(request, self.config.output_modalities),
            )
        except ValueError as error:
            raise InvalidArgument(str(error)) from error
        parsed_request = cast(
            Union[NvCreateImageRequest, NvCreateVideoRequest, Dict[str, Any]],
            parsed_request_raw,
        )

        # Set by the frontend's CMAF route only: nothing a client sends can
        # select CMAF output on another route.
        cmaf = request_type == RequestType.VIDEO_GENERATION and is_cmaf_request(
            getattr(parsed_request, "extra_args", None)
        )
        if cmaf:
            # A worker that cannot encode the stream says so here, not after
            # the engine has generated a clip nobody can be sent.
            try:
                self.output_formatter.check_cmaf_ready()
            except RuntimeError as error:
                logger.error(
                    "CMAF request %s refused before generation: %s", request_id, error
                )
                raise

        async def preload_inputs() -> EngineInputs:
            """Load request media and build the inputs before generation starts."""
            # Pre-load input image for I2V requests (async I/O before sync build)
            image = None
            if (
                request_type == RequestType.VIDEO_GENERATION
                and isinstance(parsed_request, NvCreateVideoRequest)
                and parsed_request.input_reference is not None
            ):
                try:
                    image = await self._image_loader.load_image(
                        parsed_request.input_reference
                    )
                except (ValueError, PIL.Image.DecompressionBombError) as e:
                    # Keep URLs and inline image data out of the client error.
                    raise InvalidArgument("Failed to load input_reference") from e

            try:
                return await self.build_engine_inputs(
                    parsed_request, request_type, image=image, request_id=request_id
                )
            except ValueError as error:
                raise InvalidArgument(str(error)) from error

        inputs = await self._run_until_context_stops(
            preload_inputs(), context, request_id
        )

        generate_kwargs: Dict[str, Any] = {
            "prompt": inputs.prompt,
            "request_id": request_id,
        }
        if schema_request:
            generate_kwargs["output_modalities"] = ["text"]
        if inputs.request_type == RequestType.AUDIO_GENERATION:
            inputs.sampling_params_list = streaming_sampling_params(
                self.engine_client, inputs.sampling_params_list
            )
        if inputs.sampling_params_list is not None:
            generate_kwargs["sampling_params_list"] = inputs.sampling_params_list
        # Diffusion embeds LoRA in stage params; text LoRA remains top-level.
        if inputs.lora_request is not None and (
            inputs.sampling_params_list is None or schema_request
        ):
            generate_kwargs["lora_request"] = inputs.lora_request

        audio_stream_state = AudioStreamState() if inputs.stream_audio else None
        # Read the coerced params, not the request's: the coercion above is what
        # decides whether the engine emits disjoint deltas or whole-waveform
        # snapshots, so aggregation has to follow its result rather than the
        # model's identity.
        audio_aggregate_state = (
            AudioAggregateState(
                cumulative=audio_output_is_cumulative(inputs.sampling_params_list)
            )
            if inputs.request_type == RequestType.AUDIO_GENERATION
            and not inputs.stream_audio
            else None
        )

        async def create_generator(
            admitted_lora_request: LoRARequest | None,
        ) -> AsyncIterator[Dict[str, Any]]:
            per_request_kwargs = dict(generate_kwargs)
            # Critical: Apply the re-resolved adapter under the admission lock.
            # This ensures that if a hot-swap occurred between build time and lock
            # acquisition, the freshly loaded adapter is used for generation.
            # For diffusion paths, the adapter must be embedded in sampling_params_list
            # because AsyncOmni diffusion stages read LoRA from the params, not from
            # the top-level generate() argument.
            if admitted_lora_request is not None:
                if inputs.sampling_params_list is not None and not schema_request:
                    # Diffusion path: update embedded LoRA in sampling params
                    # This must happen BEFORE generate() is called to take effect
                    self._apply_lora_to_sampling_params(
                        inputs.sampling_params_list, admitted_lora_request
                    )
                else:
                    # LLM path: set top-level lora_request for text generation
                    per_request_kwargs["lora_request"] = admitted_lora_request

            cmaf_streamed = False
            streamed_response = False
            async for stage_output in self.engine_client.generate(**per_request_kwargs):
                if cmaf:
                    if self.output_formatter.streams_cmaf(stage_output):
                        # One encoder session is one stream. A second one would
                        # send the client another init segment and restart the
                        # segment numbers.
                        if cmaf_streamed:
                            raise RuntimeError(
                                "CMAF streaming carries one video per request, but "
                                "the engine returned a second video output"
                            )
                        cmaf_streamed = True
                    # The formatter streams a diffusion stage, whichever way the
                    # runtime labels it, and yields nothing for any other stage.
                    # A failure raises: the frontend reports it in the stream's
                    # terminal error frame.
                    async with aclosing(
                        self.output_formatter.stream_cmaf(
                            stage_output,
                            request_id,
                            fps=inputs.fps,
                            # Generation is over, so the abort monitor has
                            # nothing left to stop: the encode session watches
                            # the request itself.
                            cancelled=(
                                context.async_killed_or_stopped
                                if context is not None
                                else None
                            ),
                        )
                    ) as frames:
                        async for frame in frames:
                            yield {
                                "stage_output": stage_output,
                                "formatted_chunk": frame,
                            }
                    continue

                chunk = await self.output_formatter.format(
                    stage_output,
                    request_id,
                    request_type=inputs.request_type,
                    fps=inputs.fps,
                    response_format=inputs.response_format,
                    output_format=inputs.output_format,
                    # No previous_text: with no sampling_params_list the text stage
                    # streams as DELTA, so each outputs[0].text is new text to emit.
                    speed=inputs.speed,
                    audio_stream_state=audio_stream_state,
                    audio_aggregate_state=audio_aggregate_state,
                    input_images=inputs.input_images,
                    num_inference_steps=inputs.num_inference_steps,
                )
                streamed_response = streamed_response or chunk is not None
                yield {"stage_output": stage_output, "formatted_chunk": chunk}

            if audio_aggregate_state is not None:
                chunk = await self.output_formatter.finish_audio(
                    request_id,
                    audio_aggregate_state,
                    response_format=inputs.response_format,
                    output_format=inputs.output_format,
                    speed=inputs.speed,
                )
                yield {"stage_output": None, "formatted_chunk": chunk}
            elif audio_stream_state is not None and not streamed_response:
                # A streamed request has no final encode to catch an engine
                # stream without audio, so fail it here as finish_audio does.
                yield {
                    "stage_output": None,
                    "formatted_chunk": self.output_formatter.no_audio_response(
                        request_id
                    ),
                }

        async with self._abort_monitor(context, request_id):
            try:
                async for chunk in self._generate_with_lora_admission_lock(
                    inputs.lora_request,
                    create_generator,
                    sampling_params_list=inputs.sampling_params_list,
                ):
                    if chunk and chunk.get("formatted_chunk"):
                        yield chunk["formatted_chunk"]

            except EngineShutdown:
                logger.info(f"Request {request_id} aborted due to shutdown")
                raise
            except Exception as e:
                logger.error(
                    "Error during generation for request %s: %s", request_id, e
                )
                raise

    @staticmethod
    async def _run_until_context_stops(
        work: Coroutine[Any, Any, _T], context: Context | None, request_id: str
    ) -> _T:
        """Await ``work``, cancelling it if the request context stops first.

        Reference downloads need their own stop watcher because preloading
        runs before ``_abort_monitor`` starts.
        """
        if context is None:
            return await work
        stopped = asyncio.ensure_future(context.async_killed_or_stopped())
        task = asyncio.create_task(work)
        try:
            await asyncio.wait((task, stopped), return_when=asyncio.FIRST_COMPLETED)
            if stopped.done() and not task.done():
                logger.debug("Request %s cancelled during input preloading", request_id)
                raise asyncio.CancelledError
            return await task
        finally:
            # Await the cancelled download so its connection and any partially
            # loaded references are released before the request ends.
            for future in (task, stopped):
                if not future.done():
                    future.cancel()
            await asyncio.gather(task, stopped, return_exceptions=True)

    async def _generate_with_lora_admission_lock(
        self,
        lora_request: LoRARequest | None,
        create_generator: Callable[[LoRARequest | None], AsyncIterator[Any]],
        sampling_params_list: list | None = None,
    ) -> AsyncIterator[Any]:
        """Yield engine outputs after atomically admitting a LoRA request.

        Lock behavior depends on the pipeline structure:

        **Single-stage pipelines (pure LLM or pure diffusion)**:
        - Hold lock through first output only
        - Release lock, then stream remaining results (tokens) outside lock
        - This optimization reduces lock contention for high-throughput text generation

        **Multi-stage pipelines (e.g., image-via-chat with LLM + diffusion stages)**:
        - Hold lock through entire generation
        - All stages run inside the lock, ensuring the adapter is protected
        - This is necessary because later stages (diffusion) still depend on the adapter
          after the first stage (LLM) completes

        This ensures that concurrent unload_lora cannot call remove_lora while the
        adapter is in use. This is critical because:

        - For lazy-activated adapters (PREFILL mode): Lock protects vLLM's lazy
          activation bookkeeping from being deleted during admission.
        - For preloaded adapters (AGGREGATED/DECODE mode): Lock prevents the engine
          from removing an adapter while this request is actively using it, which
          could cause generation to fail or produce incorrect results.

        **Performance Note**: For single-stage diffusion (image/video generation),
        the first output is the complete result, so the lock is held for the entire
        generation duration. This means concurrent image/video requests for the same
        adapter are fully serialized, and unload_lora operations block until
        generation completes. For LLM/text stages, the first output is one token,
        so (in single-stage LLM pipelines) the lock is released much earlier and
        throughput is less impacted. For multi-stage pipelines with diffusion,
        the lock must be held through all stages regardless of throughput impact,
        to prevent undefined behavior.

        Args:
            lora_request: Original LoRA request, or None for base model.
            create_generator: Factory that creates an async result iterator for
                the admitted adapter.
            sampling_params_list: The sampling params list from the request. Used to
                detect multi-stage pipelines. If this list has multiple entries, the
                entire generation is kept inside the lock. If None or single-entry,
                the lock is released after the first output (optimization for LLM).
        """
        if lora_request is None:
            # Base model: no lock needed
            async for result in create_generator(lora_request):
                yield result
            return

        # Hold lock through first result to prevent concurrent unload_lora from
        # calling remove_lora while this request is in-flight. This applies to
        # all adapter modes: lazy-activated (PREFILL) and preloaded (AGGREGATED).
        lock = self._get_lora_lock(lora_request.lora_name)
        async with lock:
            # Re-resolve adapter while holding lock; may have been unloaded/reloaded
            admitted_lora_request = self._resolve_lora_request(lora_request.lora_name)
            if admitted_lora_request is None:
                logger.warning(
                    "LoRA adapter %s was unloaded before generation; "
                    "rejecting the request",
                    lora_request.lora_name,
                )
                raise InvalidArgument(
                    f"unknown model or LoRA adapter: '{lora_request.lora_name}'"
                )

            generator = create_generator(admitted_lora_request)
            try:
                first_output = await anext(generator)
            except StopAsyncIteration:
                return

            yield first_output

            # For multi-stage pipelines (e.g., LLM + diffusion), keep lock held
            # for the entire generation. For single-stage, release lock for throughput.
            is_multi_stage = (
                sampling_params_list is not None and len(sampling_params_list) > 1
            )
            if is_multi_stage:
                # Multi-stage: continue streaming inside the lock
                async for result in generator:
                    yield result
                # Lock is released here when exiting the async with block
            else:
                # Single-stage: release lock early and stream remaining results outside
                pass

        # For single-stage pipelines, stream remaining results outside lock
        if sampling_params_list is None or len(sampling_params_list) <= 1:
            async for result in generator:
                yield result

    async def build_engine_inputs(
        self,
        parsed_request: Union[
            NvCreateImageRequest,
            NvCreateVideoRequest,
            NvCreateAudioSpeechRequest,
            Dict[str, Any],
        ],
        request_type: RequestType,
        image: PIL.Image.Image | None = None,
        request_id: str | None = None,
    ) -> EngineInputs:
        """Convert a parsed request into AsyncOmni engine inputs.

        Args:
            parsed_request: Output from parse_request_type -- a Pydantic model
                for image/video/audio requests, or a raw dict for chat completions.
            request_type: The RequestType determined by parse_request_type.
            image: Pre-loaded PIL Image for I2V requests (from input_reference).
            request_id: Final request id, used by audio models (Audex) that bind
                per-request state such as the CFG pair id to it.

        Returns:
            EngineInputs ready for engine_client.generate().
        """
        if request_type == RequestType.CHAT_COMPLETION:
            assert isinstance(parsed_request, dict)
            return self._engine_inputs_from_chat(parsed_request)
        elif request_type == RequestType.IMAGE_GENERATION:
            assert isinstance(parsed_request, NvCreateImageRequest)
            dimensions = image_generation_size_from_str(parsed_request.size)
            inputs = self._engine_inputs_from_image(
                parsed_request, dimensions=dimensions
            )
            model_class_name = get_model_class_name(self.engine_client)
            images = [image] if image is not None else []
            if parsed_request.input_reference is not None:
                images = await load_image_edit_references(
                    parsed_request.input_reference,
                    image_loader=self._image_edit_loader,
                    model_class_name=model_class_name,
                    operator_limit=self._image_edit_limits.images,
                    max_total_pixels=self._image_edit_limits.total_pixels,
                )
            if images:
                inputs.input_images = len(images)
                inputs.prompt.update(
                    build_image_to_image_prompt(
                        model_class_name=model_class_name,
                        prompt=parsed_request.prompt,
                        negative_prompt=(
                            parsed_request.nvext or ImageNvExt()
                        ).negative_prompt,
                        input_image=images,
                        height=dimensions[1],
                        width=dimensions[0],
                    )
                )
            return inputs
        elif request_type == RequestType.VIDEO_GENERATION:
            assert isinstance(parsed_request, NvCreateVideoRequest)
            return self._engine_inputs_from_video(parsed_request, image=image)
        elif request_type == RequestType.AUDIO_GENERATION:
            assert isinstance(parsed_request, NvCreateAudioSpeechRequest)
            return await self.audio.build_engine_inputs(
                parsed_request, request_id=request_id
            )

        raise ValueError(f"Unknown request type: {request_type}")

    def _engine_inputs_from_chat(self, request: Dict[str, Any]) -> EngineInputs:
        """Build engine inputs from a chat completions request dict."""

        schema_stage = (
            json_schema_stage_index(
                request,
                self.engine_client.stage_configs,
                output_modalities=self.config.output_modalities,
            )
            if is_json_schema_request(request)
            else None
        )
        text_prompt = self._extract_text_prompt(request)
        if text_prompt is None:
            raise ValueError("No user message found in chat completion request")

        output_modalities = {
            str(modality).lower() for modality in (self.config.output_modalities or [])
        }
        if schema_stage is not None:
            prompt = OmniTextPrompt(prompt=text_prompt)
            stages = self.engine_client.stage_configs
            defaults = list(self.engine_client.default_sampling_params_list or [])
            if not defaults:
                defaults = [None] * len(stages)
            if len(defaults) != len(stages):
                raise InvalidArgument(UNSUPPORTED_JSON_SCHEMA_MESSAGE)
            sampling_params_list = []
            for default, stage in zip(defaults, stages, strict=True):
                if default is None or isinstance(default, dict):
                    if not is_llm_stage(stage):
                        raise InvalidArgument(UNSUPPORTED_JSON_SCHEMA_MESSAGE)
                    default = SamplingParams(**(default or {}))
                sampling_params_list.append(copy.deepcopy(default))
            sampling_params_list[schema_stage] = apply_json_schema_response_format(
                request, sampling_params_list[schema_stage]
            )
            sampling_params_list = streaming_sampling_params(
                self.engine_client, sampling_params_list
            )
        elif "image" in output_modalities:
            width, height = image_generation_size_from_request(request)
            prompt = build_image_generation_prompt(
                text_prompt,
                height,
                width,
                negative_prompt=image_generation_negative_prompt_from_request(request),
                multi_modal_data=request.get("multi_modal_data"),
            )
            sp = OmniDiffusionSamplingParams(height=height, width=width)
            for arg, value in image_generation_sampling_overrides(
                request, height, width
            ).items():
                if hasattr(sp, arg):
                    setattr(sp, arg, value)
            sampling_params_list = self._build_sampling_params_list(sp)
        else:
            prompt = OmniTextPrompt(prompt=text_prompt)
            sampling_params_list = None

        lora_request = self._resolve_and_apply_lora(
            request.get("model"),
            sampling_params_list,
        )

        return EngineInputs(
            prompt=prompt,
            sampling_params_list=sampling_params_list,
            request_type=RequestType.CHAT_COMPLETION,
            fps=0,
            lora_request=lora_request,
        )

    @staticmethod
    def _update_if_not_none(object: Any, key: str, val: Any) -> None:
        if val is not None:
            setattr(object, key, val)

    def _build_sampling_params_list(
        self, diffusion_sp: OmniDiffusionSamplingParams
    ) -> list:
        # This is in sync with how vllm-omni builds sampling params currently.
        defaults = list(self.engine_client.default_sampling_params_list or [])
        result = []
        for i, default in enumerate(defaults):
            metadata = self.engine_client.engine.get_stage_metadata(i)
            stage_type = getattr(metadata, "stage_type", "llm")
            if stage_type == "diffusion":
                result.append(diffusion_sp)
            else:
                result.append(
                    default.clone() if hasattr(default, "clone") else SamplingParams()
                )
        return result if result else [diffusion_sp]

    def _build_video_sampling_params_list(
        self, req: NvCreateVideoRequest, nvext: VideoNvExt
    ) -> tuple[list, OmniDiffusionSamplingParams]:
        """Clone per-stage model defaults and apply explicit video overrides."""
        defaults = list(self.engine_client.default_sampling_params_list or [])
        if not defaults:
            defaults = [OmniDiffusionSamplingParams()]
            stage_types = ["diffusion"]
        else:
            stage_types = [
                getattr(
                    self.engine_client.engine.get_stage_metadata(i),
                    "stage_type",
                    "llm",
                )
                for i in range(len(defaults))
            ]

        result = []
        output_sp = None
        for default, stage_type in zip(defaults, stage_types, strict=True):
            if stage_type != "diffusion":
                result.append(
                    default.clone() if hasattr(default, "clone") else SamplingParams()
                )
                continue

            sp = (
                copy.deepcopy(default)
                if isinstance(default, OmniDiffusionSamplingParams)
                else OmniDiffusionSamplingParams()
            )
            self._apply_video_sampling_overrides(sp, req, nvext)
            result.append(sp)
            output_sp = sp

        if output_sp is None:
            raise ValueError("Video generation requires a diffusion stage")
        return result, output_sp

    def _apply_video_sampling_overrides(
        self,
        sp: OmniDiffusionSamplingParams,
        req: NvCreateVideoRequest,
        nvext: VideoNvExt,
    ) -> None:
        """Overlay only fields explicitly supplied by a video request.

        `num_frames`, `fps`, and `seconds` arrive at least 1: the shared
        request model bounds them as the frontend does.
        """
        if req.size is not None:
            width, height = parse_size(req.size)
            sp.width = width
            sp.height = height

        if nvext.num_frames is not None:
            sp.num_frames = nvext.num_frames
        elif req.seconds is not None:
            frame_rate = (
                float(nvext.fps) if nvext.fps is not None else sp.resolved_frame_rate
            )
            sp.num_frames = compute_num_frames(
                seconds=req.seconds,
                fps=frame_rate,
                default_fps=int(
                    getattr(self.config, "default_video_fps", DEFAULT_VIDEO_FPS)
                ),
            )
        elif sp.num_frames == 1:
            # vllm-omni uses 1 as the image-model sentinel. It is not a usable
            # video default for pipelines that consume num_frames verbatim.
            sp.num_frames = DEFAULT_VIDEO_NUM_FRAMES

        if nvext.fps is not None:
            sp.fps = nvext.fps
            if hasattr(sp, "frame_rate"):
                sp.frame_rate = float(nvext.fps)

        self._update_if_not_none(sp, "num_inference_steps", nvext.num_inference_steps)
        self._update_if_not_none(sp, "guidance_scale", nvext.guidance_scale)
        self._update_if_not_none(sp, "seed", nvext.seed)
        self._update_if_not_none(sp, "boundary_ratio", nvext.boundary_ratio)
        self._update_if_not_none(sp, "guidance_scale_2", nvext.guidance_scale_2)
        _apply_media_passthrough(sp, req.extra_args)

    def _engine_inputs_from_image(
        self,
        req: NvCreateImageRequest,
        *,
        dimensions: tuple[int, int],
    ) -> EngineInputs:
        """Build engine inputs from an NvCreateImageRequest."""
        output_format = _normalize_image_output_options(
            req.output_format,
            req.response_format,
            quality=req.quality,
            background=req.background,
        )
        width, height = dimensions
        nvext = req.nvext or ImageNvExt()

        prompt = build_image_generation_prompt(
            req.prompt,
            height,
            width,
            negative_prompt=nvext.negative_prompt,
        )
        sp = OmniDiffusionSamplingParams(
            height=height,
            width=width,
        )
        self._update_if_not_none(sp, "num_outputs_per_prompt", req.n)

        self._update_if_not_none(sp, "num_inference_steps", nvext.num_inference_steps)
        self._update_if_not_none(sp, "guidance_scale", nvext.guidance_scale)
        # If seed is not provided, generate a random one to ensure
        # a proper generator is initialized in the backend.
        # This fixes issues where using the default global generator
        # might produce blurry images in some environments.
        sp.seed = (
            nvext.seed if nvext.seed is not None else random.randint(0, 2**32 - 1)
        )
        _apply_media_passthrough(sp, req.extra_args)

        sampling_params_list = self._build_sampling_params_list(sp)
        lora_request = self._resolve_and_apply_lora(req.model, sampling_params_list)

        return EngineInputs(
            prompt=prompt,
            sampling_params_list=sampling_params_list,
            request_type=RequestType.IMAGE_GENERATION,
            response_format=req.response_format,
            output_format=output_format,
            lora_request=lora_request,
            # The engine output does not carry the step count back, so the
            # accounting reports the count the request asked for.
            num_inference_steps=sp.num_inference_steps,
        )

    def _engine_inputs_from_video(
        self,
        req: NvCreateVideoRequest,
        image: PIL.Image.Image | None = None,
    ) -> EngineInputs:
        """Build engine inputs from an NvCreateVideoRequest.

        Args:
            req: Parsed video generation request.
            image: Pre-loaded PIL Image for I2V. When provided, the image is
                attached to the prompt via ``multi_modal_data`` so vllm-omni's
                I2V pipeline pre-process can use it.

        Returns:
            EngineInputs: Validated inputs for video generation.

        Raises:
            ValueError: If the frame rate or output format is unsupported.
        """
        nvext = req.nvext or VideoNvExt()

        output_format = req.output_format.lower() if req.output_format else None
        if output_format not in (None, "mp4"):
            raise ValueError(
                f"Unsupported output_format: {req.output_format!r}; "
                "only 'mp4' is supported"
            )

        prompt = OmniTextPrompt(prompt=req.prompt)
        if nvext.negative_prompt is not None:
            prompt["negative_prompt"] = nvext.negative_prompt

        if image is not None:
            prompt["multi_modal_data"] = {"image": image}
            logger.info(
                "I2V: attached image (%dx%d) to multi_modal_data",
                image.size[0],
                image.size[1],
            )

        sampling_params_list, output_sp = self._build_video_sampling_params_list(
            req, nvext
        )
        lora_request = self._resolve_and_apply_lora(req.model, sampling_params_list)

        model_fps = output_sp.resolved_frame_rate
        output_fps = round(
            model_fps
            if model_fps is not None
            else getattr(self.config, "default_video_fps", DEFAULT_VIDEO_FPS)
        )

        logger.info(
            "Video diffusion request: prompt='%s...', size=%sx%s, frames=%s, fps=%s",
            req.prompt[:50],
            getattr(output_sp, "width", None),
            getattr(output_sp, "height", None),
            getattr(output_sp, "num_frames", None),
            model_fps,
        )

        return EngineInputs(
            prompt=prompt,
            sampling_params_list=sampling_params_list,
            request_type=RequestType.VIDEO_GENERATION,
            fps=output_fps,
            response_format=req.response_format,
            output_format=output_format,
            lora_request=lora_request,
        )
