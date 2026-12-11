# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker initialization factory for vLLM workers."""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Optional

from vllm.config import VllmConfig
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

from dynamo import prometheus_names
from dynamo.common.model_taints import register_model_taint_route
from dynamo.common.rl import first_endpoint_response, register_rl_routes
from dynamo.common.snapshot.lifecycle import elect_and_wake
from dynamo.common.utils.endpoint_types import parse_endpoint_types
from dynamo.common.utils.prometheus import (
    LLMBackendMetrics,
    register_embedding_cache_metrics,
    register_image_loader_metrics,
)
from dynamo.frontend.thinking import apply_default_thinking_mode_to_template_kwargs
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime, Endpoint

from .args import Config
from .cache_info import configure_kv_event_block_size
from .capacity import per_rank_kv_blocks
from .constants import DisaggregationMode
from .dp_topology import get_dp_range_for_worker
from .handlers import (
    BaseWorkerHandler,
    DecodeWorkerHandler,
    EmbeddingWorkerHandler,
    PrefillWorkerHandler,
)
from .health_check import (
    VllmEmbeddingHealthCheckPayload,
    VllmHealthCheckPayload,
    VllmPrefillHealthCheckPayload,
    VllmTranscriptionHealthCheckPayload,
)
from .instrumented_scheduler import ENV_FPM_WORKER_ID, InstrumentedScheduler
from .multimodal_handlers import EncodeWorkerHandler
from .pooling_handlers import ClassifyWorkerHandler
from .publisher import StatLoggerFactory
from .realtime import RealtimeHandler, RealtimeTextHandler, RealtimeTranscriptionHandler
from .state_agent import StateAgentLifecycle, state_agent_settings
from .transcription_handler import TranscriptionWorkerHandler


def _register_request_cache_metrics(
    endpoint: Endpoint,
    handler: Any,
    config: Config,
) -> None:
    """Register cache metrics owned by a vLLM request handler."""
    model_name = config.served_model_name or config.model

    embedding_cache = getattr(handler, "embedding_cache_manager", None)
    if embedding_cache is not None:
        register_embedding_cache_metrics(
            endpoint=endpoint,
            cache=embedding_cache,
            model_name=model_name,
            component_name=config.component,
        )

    if not config.enable_multimodal:
        return
    request_processor = getattr(handler, "_multimodal_request_processor", None)
    image_loader = getattr(request_processor, "image_loader", None)
    if image_loader is not None:
        register_image_loader_metrics(
            endpoint=endpoint,
            loader=image_loader,
            model_name=model_name,
            component_name=config.component,
        )


logger = logging.getLogger(__name__)

# (engine_client, vllm_config, default_sampling_params, cleanup_resource, component_gauges)
# component_gauges is None on the embedding-worker path: pooling engines
# have no KV cache / scheduler gauges, so setup_vllm_engine() skips the
# LLMBackendMetrics registration there.
EngineSetupResult = tuple[AsyncLLM, VllmConfig, Any, Any, Optional[LLMBackendMetrics]]
SnapshotEngineSetupResult = tuple[EngineSetupResult, StatLoggerFactory]

# Utility installed on EngineCore by instrumented_scheduler; retargets a
# snapshot-restored child whose FPM worker id was baked as "".
FPM_SET_WORKER_ID_METHOD_NAME = "set_fpm_worker_id"

# call_utility_async() has no deadline of its own (as of vLLM 0.30.0);
# under DP it fans out to every rank, so this bounds the slowest one.
FPM_SET_WORKER_ID_TIMEOUT_SECONDS = 30.0


def _snapshot_uses_instrumented_scheduler(vllm_config: VllmConfig) -> bool:
    """Whether the snapshot's EngineCore runs an InstrumentedScheduler.

    False only for a user-supplied ``--scheduler-cls``, which has no FPM publisher.
    Resolution errors propagate: the EngineCore already resolved the same class.
    """
    scheduler_cls = vllm_config.scheduler_config.get_scheduler_cls()
    return isinstance(scheduler_cls, type) and issubclass(
        scheduler_cls, InstrumentedScheduler
    )


# Must outlast the executor's TP-worker shutdown (5 s, then SIGTERM and 4 s more)
# plus EngineCore's own teardown. vLLM uses the same value on ROCm.
_ENGINE_CLEANUP_WINDOW_S = 15.0


def _engine_shutdown_timeout(vllm_config: VllmConfig) -> float:
    """Seconds EngineCore gets to exit before vLLM force-kills it."""
    if vllm_config.shutdown_timeout > 0:
        return float(vllm_config.shutdown_timeout)
    # Forwarding vLLM's default 0 would SIGKILL EngineCore and its TP workers at
    # once; VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS (or ROCm's 15 s) still wins.
    window = get_engine_process_shutdown_timeout(0, 0)
    return window if window else _ENGINE_CLEANUP_WINDOW_S


async def _sync_fpm_worker_id(
    engine_client: AsyncLLM, vllm_config: VllmConfig, new_worker_id: str
) -> None:
    """Push ``new_worker_id`` into a restored EngineCore's FPM publisher.

    Raises on failure: a replica publishing an empty id is invisible to the planner.
    """
    if not _snapshot_uses_instrumented_scheduler(vllm_config):
        return

    try:
        await asyncio.wait_for(
            engine_client.engine_core.call_utility_async(
                FPM_SET_WORKER_ID_METHOD_NAME, new_worker_id
            ),
            timeout=FPM_SET_WORKER_ID_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise RuntimeError(
            f"Timed out after {FPM_SET_WORKER_ID_TIMEOUT_SECONDS}s setting FPM "
            f"worker_id {new_worker_id} on the restored engine; an EngineCore rank "
            f"is not answering utility RPCs"
        ) from exc
    except Exception as exc:
        # vLLM surfaces a failed utility as a bare Exception(failure_message).
        raise RuntimeError(
            f"Failed to set FPM worker_id {new_worker_id} on the restored engine; "
            f"this replica would publish an empty worker id and stay invisible to "
            f"the planner"
        ) from exc


async def _sync_fpm_worker_id_or_shutdown(
    engine_client: AsyncLLM, vllm_config: VllmConfig, new_worker_id: str
) -> None:
    """``_sync_fpm_worker_id``, shutting the engine down on failure.

    For realtime and prefill, which have no lifecycle owning the engine yet.
    """
    try:
        await _sync_fpm_worker_id(engine_client, vllm_config, new_worker_id)
    except BaseException:
        try:
            engine_client.shutdown(timeout=_engine_shutdown_timeout(vllm_config))
        except Exception:
            logger.exception(
                "Failed to shut down the restored engine after the FPM worker_id "
                "sync failed"
            )
        raise


SetupVllmEngineFn = Callable[..., EngineSetupResult]
SetupKvEventPublisherFn = Callable[..., Optional[Any]]
SetupKvStateAttachmentOwnerFn = Callable[..., Awaitable[Optional[Any]]]
RegisterVllmModelFn = Callable[..., Awaitable[None]]
SetupFpmRelayFn = Callable[..., Optional[list]]
SetupMetricsCollectionFn = Callable[..., None]


@dataclass
class _WorkerLifecycle:
    """Owns the engine and handler of a prefill, decode, or aggregated worker.

    On exit it shuts the vLLM EngineCore down explicitly. EngineCore is a
    non-daemon child, so leaving it to interpreter exit can block the main
    process forever in multiprocessing's exit-time join.
    """

    engine_client: Optional[AsyncLLM] = None
    vllm_config: Optional[VllmConfig] = None
    handler: Optional[BaseWorkerHandler] = None
    shutdown_event: asyncio.Event | None = None

    def __enter__(self) -> "_WorkerLifecycle":
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        original_error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        try:
            self.cleanup()
        except Exception:
            if original_error is None:
                raise
            logger.exception("Failed to clean up worker after an earlier failure")

    def cleanup(self) -> None:
        """Release resources in reverse construction order."""
        logger.debug("Cleaning up worker")
        if self.shutdown_event is not None:
            self.shutdown_event.set()
        try:
            if self.handler is not None:
                self.handler.cleanup()
        finally:
            if self.engine_client is not None and self.vllm_config is not None:
                self.engine_client.shutdown(
                    timeout=_engine_shutdown_timeout(self.vllm_config)
                )


class WorkerFactory:
    """Factory for creating and initializing vLLM workers."""

    def __init__(
        self,
        setup_vllm_engine_fn: SetupVllmEngineFn,
        setup_kv_event_publisher_fn: SetupKvEventPublisherFn,
        register_vllm_model_fn: RegisterVllmModelFn,
        setup_fpm_relay_fn: SetupFpmRelayFn,
        setup_metrics_collection_fn: SetupMetricsCollectionFn,
        setup_kv_state_attachment_owner_fn: SetupKvStateAttachmentOwnerFn | None = None,
        state_agent_lifecycle: StateAgentLifecycle | None = None,
    ):
        self.setup_vllm_engine = setup_vllm_engine_fn
        self.setup_kv_event_publisher = setup_kv_event_publisher_fn
        self.setup_kv_state_attachment_owner = setup_kv_state_attachment_owner_fn
        self.register_vllm_model = register_vllm_model_fn
        self.setup_fpm_relay = setup_fpm_relay_fn
        self.setup_metrics_collection = setup_metrics_collection_fn
        self.state_agent_lifecycle = state_agent_lifecycle or StateAgentLifecycle()

    async def _setup_kv_routing(
        self,
        config: Config,
        generate_endpoint: Endpoint,
        vllm_config: VllmConfig,
    ) -> Optional[Any]:
        if state_agent_settings(config) is None:
            return self.setup_kv_event_publisher(
                config,
                generate_endpoint,
                vllm_config,
            )

        # NOTE: Source mode is immutable for one worker lifecycle. An opted-in
        # worker never falls back to, or concurrently starts, the ordinary KV
        # publisher; setup failure disables KV routing while serving continues.
        try:
            if self.setup_kv_state_attachment_owner is None:
                raise RuntimeError("KV state-agent attachment setup is unavailable")
            owner = await self.setup_kv_state_attachment_owner(
                config, generate_endpoint, vllm_config
            )
            if owner is not None:
                await self.state_agent_lifecycle.install(owner)
        except Exception:
            logger.exception(
                "KV state-agent attachment setup failed; KV routing remains disabled"
            )
        return None

    async def create(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,
        snapshot_engine: Optional[SnapshotEngineSetupResult] = None,
    ) -> None:
        """Create the appropriate worker based on config flags."""

        if config.realtime:
            await self._create_realtime_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                snapshot_engine=snapshot_engine,
            )
            return

        if config.transcription_worker:
            await self._create_transcription_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                snapshot_engine=snapshot_engine,
            )
            return

        # Embedding worker is selected first because it crosses worker shapes
        # (pooling AsyncLLM, ModelType.Embedding) rather than being a variant
        # of decode. Aggregated-only — exclusivity with disagg modes is
        # enforced earlier in DynamoVllmConfig._validate_embedding_worker_exclusivity.
        if config.embedding_worker:
            await self._create_embedding_worker(
                runtime, config, shutdown_event, shutdown_endpoints
            )
            return

        if config.classify_worker:
            await self._create_classify_worker(
                runtime, config, shutdown_event, shutdown_endpoints
            )
            return

        if config.disaggregation_mode == DisaggregationMode.ENCODE:
            await self._create_multimodal_encode_worker(
                runtime, config, shutdown_event, shutdown_endpoints
            )
        elif config.disaggregation_mode == DisaggregationMode.PREFILL:
            await self._create_prefill_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                snapshot_engine=snapshot_engine,
            )
        else:
            # AGGREGATED or DECODE
            await self._create_decode_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                snapshot_engine=snapshot_engine,
            )
        return

    async def _create_realtime_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,
        snapshot_engine: Optional[SnapshotEngineSetupResult] = None,
    ) -> None:
        """Initialize an aggregated vLLM realtime worker."""

        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        shutdown_endpoints[:] = [generate_endpoint]

        fpm_worker_id = str(generate_endpoint.connection_id())
        if snapshot_engine is not None:
            engine_setup, factory = snapshot_engine
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = engine_setup
            os.environ[ENV_FPM_WORKER_ID] = fpm_worker_id
            factory.bind_endpoint(generate_endpoint)

            await _sync_fpm_worker_id_or_shutdown(
                engine_client, vllm_config, fpm_worker_id
            )
        else:
            factory = StatLoggerFactory(endpoint=generate_endpoint)
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = self.setup_vllm_engine(
                config,
                factory,
                fpm_worker_id=fpm_worker_id,
            )
        await configure_kv_event_block_size(engine_client, vllm_config)
        _, dp_size = get_dp_range_for_worker(vllm_config)
        num_gpu_blocks = per_rank_kv_blocks(
            vllm_config.cache_config.num_gpu_blocks,
            dp_size,
        )
        factory.set_num_gpu_blocks_all(num_gpu_blocks or 0)
        factory.init_publish()

        model_name = config.served_model_name or config.model
        supported_tasks = await engine_client.get_supported_tasks()
        handlers: dict[str, RealtimeTextHandler | RealtimeTranscriptionHandler] = {}
        if "generate" in supported_tasks:
            handlers["realtime"] = RealtimeTextHandler.from_engine(
                engine_client=engine_client,
                model_name=model_name,
                model_path=config.model_source_path,
                chat_template_path=config.custom_jinja_template,
                tool_parser=config.dyn_tool_call_parser,
                reasoning_parser=config.dyn_reasoning_parser,
                default_chat_template_kwargs=apply_default_thinking_mode_to_template_kwargs(
                    {}, config.dyn_default_thinking_mode
                ),
                output_token_limit=config.max_output_tokens,
            )
        if "realtime" in supported_tasks:
            handlers["transcription"] = RealtimeTranscriptionHandler.from_engine(
                engine_client=engine_client,
                model_name=model_name,
                model_path=config.model_source_path,
            )
        if not handlers:
            raise ValueError(
                f"Model {model_name!r} does not support realtime text or transcription"
            )
        handler = RealtimeHandler(handlers)
        self.setup_metrics_collection(config, generate_endpoint, logger)

        await self.register_vllm_model(
            ModelInput.Text,
            ModelType.Realtime,
            generate_endpoint,
            config,
            engine_client,
            vllm_config,
            worker_type=WorkerType.Aggregated,
            needs=[],
        )
        register_model_taint_route(runtime, generate_endpoint)

        metrics_labels = [
            (prometheus_names.labels.MODEL, model_name),
            (prometheus_names.labels.MODEL_NAME, model_name),
        ]
        serve_tasks = []
        if config.endpoint_types != "none":
            if "realtime" not in handlers:
                raise ValueError(
                    f"Serving {config.endpoint_types} endpoints with realtime "
                    f"requires a text generation model, not {model_name!r}"
                )
            serve_tasks.append(
                await self._realtime_chat_endpoint(
                    runtime,
                    config,
                    engine_client,
                    vllm_config,
                    default_sampling_params,
                    shutdown_event,
                    shutdown_endpoints,
                    metrics_labels,
                )
            )
        logger.info(
            "Starting realtime worker endpoint for model: %s",
            model_name,
        )
        serve_tasks.append(
            generate_endpoint.serve_bidirectional_endpoint(
                handler.generate,
                graceful_shutdown=True,
                metrics_labels=metrics_labels,
            )
        )
        try:
            await asyncio.gather(*serve_tasks)
        except Exception as exc:
            logger.error("Realtime worker failed: %s", exc)
            raise
        finally:
            if prometheus_temp_dir is not None:
                prometheus_temp_dir.cleanup()

    async def _realtime_chat_endpoint(
        self,
        runtime: DistributedRuntime,
        config: Config,
        engine_client: Any,
        vllm_config: Any,
        default_sampling_params: Any,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,
        metrics_labels: list,
    ) -> Awaitable[None]:
        """Register the realtime engine's OpenAI endpoints and return their serve task."""
        chat_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}_chat"
        )
        shutdown_endpoints.append(chat_endpoint)
        model_config = getattr(vllm_config, "model_config", None)
        chat_handler = DecodeWorkerHandler(
            runtime,
            config,
            engine_client,
            default_sampling_params,
            getattr(model_config, "max_model_len", None),
            model_config=model_config,
            enable_multimodal=False,
            generate_endpoint=chat_endpoint,
            use_vllm_tokenizer=config.use_vllm_tokenizer,
            shutdown_event=shutdown_event,
            enable_frontend_decoding=config.frontend_decoding,
        )
        chat_handler._first_token_source = await chat_endpoint.first_token_source(
            WorkerType.Aggregated
        )
        await self.register_vllm_model(
            ModelInput.Text if config.use_vllm_tokenizer else ModelInput.Tokens,
            parse_endpoint_types(config.endpoint_types),
            chat_endpoint,
            config,
            engine_client,
            vllm_config,
            worker_type=WorkerType.Aggregated,
            needs=[],
        )
        logger.info(
            "Starting realtime chat endpoint with endpoint types: %s",
            config.endpoint_types,
        )
        return chat_endpoint.serve_endpoint(
            chat_handler.generate,  # type: ignore
            graceful_shutdown=True,
            metrics_labels=metrics_labels,
            health_check_payload=VllmHealthCheckPayload(
                engine_client, use_text_input=config.use_vllm_tokenizer
            ).to_dict(),
        )

    async def _create_multimodal_encode_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,  # mutated in place
    ) -> None:
        """Initialize standalone multimodal encode worker."""
        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        shutdown_endpoints[:] = [generate_endpoint]

        handler = EncodeWorkerHandler(
            config.engine_args,
            config.embedding_transfer_mode,  # type: ignore[arg-type]
            enable_frontend_decoding=config.frontend_decoding,
            embedding_cache_capacity_gb=config.multimodal_embedding_cache_capacity_gb,
        )
        await handler.async_init(runtime)
        register_image_loader_metrics(
            endpoint=generate_endpoint,
            loader=handler.image_loader,
            model_name=config.served_model_name or config.model,
            component_name=config.component,
        )

        # Encode workers register a model card so the frontend's
        # serving-readiness gate can count them. The card carries no OpenAI
        # surface (`ModelType.Empty`) — the encode endpoint isn't routed by
        # the OpenAI dispatch. `needs` is the DNF for an encode worker:
        # either a P+D pair or a single Aggregated peer.
        await register_model(
            ModelInput.Tokens,
            ModelType.Empty,
            generate_endpoint,
            config.model,
            model_name=config.served_model_name or config.model,
            worker_type=WorkerType.Encode,
            needs=[
                [WorkerType.Prefill, WorkerType.Decode],
                [WorkerType.Aggregated],
            ],
        )
        register_model_taint_route(runtime, generate_endpoint)
        logger.info("Starting to serve the encode worker endpoint...")

        try:
            await asyncio.gather(
                generate_endpoint.serve_endpoint(
                    handler.generate, metrics_labels=[("model", config.model)]
                ),
            )
        except Exception as e:
            logger.error(f"Failed to serve encode worker endpoint: {e}")
            raise
        finally:
            handler.cleanup()

    async def _create_transcription_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,
        snapshot_engine: Optional[SnapshotEngineSetupResult] = None,
    ) -> None:
        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        shutdown_endpoints[:] = [generate_endpoint]

        fpm_worker_id = str(generate_endpoint.connection_id())
        if snapshot_engine is not None:
            # A restored snapshot carries the engine together with the stat
            # logger factory it was built with; bind that factory and retarget
            # the FPM worker id the same way the realtime worker does.
            engine_setup, stat_logger_factory = snapshot_engine
            (
                engine_client,
                vllm_config,
                _default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = engine_setup
            os.environ[ENV_FPM_WORKER_ID] = fpm_worker_id
            stat_logger_factory.bind_endpoint(generate_endpoint)
            await _sync_fpm_worker_id_or_shutdown(
                engine_client, vllm_config, fpm_worker_id
            )
        else:
            # Publish engine metrics like the realtime worker: without a stat
            # logger factory the worker would report none.
            stat_logger_factory = StatLoggerFactory(endpoint=generate_endpoint)
            (
                engine_client,
                vllm_config,
                _default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = self.setup_vllm_engine(
                config,
                stat_logger_factory,
                fpm_worker_id=fpm_worker_id,
            )
        _, dp_size = get_dp_range_for_worker(vllm_config)
        stat_logger_factory.set_num_gpu_blocks_all(
            per_rank_kv_blocks(vllm_config.cache_config.num_gpu_blocks, dp_size) or 0
        )
        stat_logger_factory.init_publish()
        handler = TranscriptionWorkerHandler(
            runtime=runtime,
            engine=engine_client,
            config=config,
            shutdown_event=shutdown_event,
        )
        self.setup_metrics_collection(config, generate_endpoint, logger)
        model_name = config.served_model_name or config.model
        health_payload = VllmTranscriptionHealthCheckPayload(model_name).to_dict()
        metric_labels = [
            (prometheus_names.labels.MODEL, model_name),
            (prometheus_names.labels.MODEL_NAME, model_name),
        ]

        register_model_taint_route(runtime, generate_endpoint)
        logger.info("Starting to serve the transcription worker endpoint...")
        try:
            await asyncio.gather(
                generate_endpoint.serve_endpoint(
                    handler.generate,
                    metrics_labels=metric_labels,
                    health_check_payload=health_payload,
                ),
                self.register_vllm_model(
                    ModelInput.Text,
                    ModelType.Transcriptions,
                    generate_endpoint,
                    config,
                    engine_client,
                    vllm_config,
                    worker_type=WorkerType.Aggregated,
                    needs=[],
                ),
            )
        except Exception:
            logger.exception("Failed to serve transcription worker endpoint")
            raise
        finally:
            handler.cleanup()
            if prometheus_temp_dir is not None:
                prometheus_temp_dir.cleanup()

    async def _create_embedding_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,  # mutated in place
    ) -> None:
        """Initialize an aggregated text-embedding worker.

        Pooling models have no KV cache, no decode phase, and no streamed
        output, so several pieces of the decode-worker setup are intentionally
        skipped here:

        - KV-events publisher: no KV cache → nothing to publish.
        - Forward-pass-metrics relay: relays decode-phase ZMQ metrics; no
          decode here.
        - StatLoggerFactory wiring: built around per-batch sampling/decoding
          stats which the pooling engine does not emit.

        The engine itself is the standard ``AsyncLLM`` constructed by
        ``setup_vllm_engine``; pooling vs. generation is selected by the
        user's ``--runner pooling`` argument flowing through ``engine_args``.
        """
        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        shutdown_endpoints[:] = [generate_endpoint]

        fpm_worker_id = str(generate_endpoint.connection_id())
        # Embedding workers run on pooling engines: no KV cache, no
        # scheduler stats, no decode loop. The factory still has to exist
        # because vLLM unconditionally invokes it during AsyncLLM init,
        # but it returns a no-op stat logger and setup_vllm_engine() skips
        # the chat-shaped LLMBackendMetrics registration.
        factory = StatLoggerFactory(
            endpoint=generate_endpoint,
            embedding_worker=True,
        )
        # Chat-style embedding input loads media in this worker. Use dynamo's
        # media connector, as the frontend does, so DYN_MM_ALLOW_REMOTE_URLS
        # applies here too: vLLM's default ``http`` connector fetches any URL.
        # Set it before the engine starts, since vLLM can cache env reads.
        os.environ["VLLM_MEDIA_CONNECTOR"] = "dynamo"
        from dynamo.common.multimodal.media_connector import (
            configure_vllm_media_connector,
        )

        (
            engine_client,
            vllm_config,
            _default_sampling_params,
            engine_cleanup_resource,
            _component_gauges,
        ) = self.setup_vllm_engine(config, factory, fpm_worker_id=fpm_worker_id)
        configure_vllm_media_connector(vllm_config.model_config)

        handler = EmbeddingWorkerHandler(
            runtime=runtime,
            engine=engine_client,
            config=config,
            shutdown_event=shutdown_event,
        )

        embedding_health_check_payload = VllmEmbeddingHealthCheckPayload(
            model_name=config.served_model_name or config.model
        ).to_dict()

        register_model_taint_route(runtime, generate_endpoint)
        logger.info("Starting to serve the embedding worker endpoint...")
        try:
            await asyncio.gather(
                generate_endpoint.serve_endpoint(
                    handler.generate,
                    metrics_labels=[("model", config.model)],
                    health_check_payload=embedding_health_check_payload,
                ),
                self.register_vllm_model(
                    (
                        ModelInput.Tokens
                        if config.embedding_frontend_tokenization
                        else ModelInput.Text
                    ),
                    ModelType.Embedding,
                    generate_endpoint,
                    config,
                    engine_client,
                    vllm_config,
                    # Embedding workers have no prefill/decode split — they
                    # always serve a single pooling pass, so they advertise
                    # as Aggregated with no peer dependencies.
                    worker_type=WorkerType.Aggregated,
                    needs=[],
                ),
            )
        except Exception as e:
            logger.error(f"Failed to serve embedding worker endpoint: {e}")
            raise
        finally:
            handler.cleanup()
            # Attached multi-client AsyncLLMs do not own EngineCore. Close all
            # clients first, then let the parent cleanup resource terminate
            # child endpoints and finally the shared EngineCore.
            try:
                engine_client.shutdown()
            except Exception:
                logger.exception("Failed to shut down embedding AsyncLLM client")
            if engine_cleanup_resource is not None:
                try:
                    engine_cleanup_resource.cleanup()
                except Exception:
                    logger.exception("Failed to clean up embedding engine resources")

    async def _create_classify_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,  # mutated in place
    ) -> None:
        """Initialize an aggregated sequence-classification worker.

        Like the embeddings worker, this uses a pooling ``AsyncLLM`` and skips
        the generation-only KV-cache and scheduler machinery. The combined
        model type advertises both pooling-family endpoints.
        """
        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        shutdown_endpoints[:] = [generate_endpoint]

        fpm_worker_id = str(generate_endpoint.connection_id())
        factory = StatLoggerFactory(
            endpoint=generate_endpoint,
            embedding_worker=True,
        )
        (
            engine_client,
            vllm_config,
            _default_sampling_params,
            _prometheus_temp_dir,
            _component_gauges,
        ) = self.setup_vllm_engine(config, factory, fpm_worker_id=fpm_worker_id)

        handler = ClassifyWorkerHandler(
            runtime=runtime,
            engine=engine_client,
            config=config,
            model_config=getattr(vllm_config, "model_config", None),
            shutdown_event=shutdown_event,
        )

        classify_health_check_payload = VllmEmbeddingHealthCheckPayload(
            model_name=config.served_model_name or config.model
        ).to_dict()

        logger.info("Starting to serve the classify worker endpoint...")
        try:
            await asyncio.gather(
                generate_endpoint.serve_endpoint(
                    handler.generate,
                    metrics_labels=[("model", config.model)],
                    health_check_payload=classify_health_check_payload,
                ),
                self.register_vllm_model(
                    ModelInput.Text,
                    ModelType.Classify | ModelType.Pooling,
                    generate_endpoint,
                    config,
                    engine_client,
                    vllm_config,
                    worker_type=WorkerType.Aggregated,
                    needs=[],
                ),
            )
        except Exception as e:
            logger.error(f"Failed to serve classify worker endpoint: {e}")
            raise
        finally:
            handler.cleanup()

    def _maybe_create_failover_metrics(self, config: Config, generate_endpoint):
        """Create + register per-engine failover metrics (shadow mode only).

        Called before the model loads so ``init`` spans the load and a restarted
        engine re-exposes its persisted switch counters within seconds. Uses a
        dedicated registry surfaced on ``generate_endpoint``'s system /metrics.
        """
        if config.gms_shadow_mode is not True:
            return None
        from gpu_memory_service.failover_lock.failover_metrics import (
            create_failover_metrics,
        )

        persist_dir = os.path.dirname(
            os.path.abspath(
                os.environ.get("FAILOVER_LOCK_PATH", "/shared/failover.lock")
            )
        )
        failover_metrics = create_failover_metrics(
            endpoint=generate_endpoint,
            engine_id=os.environ.get("ENGINE_ID", "0"),
            model_name=config.served_model_name or config.model,
            component_name=config.component,
            persist_dir=persist_dir,
        )
        failover_metrics.set_state("init")
        return failover_metrics

    async def _maybe_wait_for_failover_lock(
        self,
        handler,
        runtime: DistributedRuntime,
        config: Config,
        failover_metrics=None,
    ) -> bool:
        # Shadow mode: sleep → probe → block on lock → wake. True only for a real
        # (contended) failover, not the initial bootup. The election itself is
        # shared with the snapshot restore path, which arrives already paused;
        # a cold-start engine is awake, so it sleeps here first.
        if config.gms_shadow_mode is not True:
            return False

        await handler._pause_controller.pause(1)
        lock = await elect_and_wake(
            handler._pause_controller,
            runtime,
            lock_path=os.environ.get("FAILOVER_LOCK_PATH", "/shared/failover.lock"),
            failover_metrics=failover_metrics,
        )
        return lock is not None and lock.was_contended

    async def _create_decode_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,  # mutated in place
        snapshot_engine: Optional[SnapshotEngineSetupResult] = None,
    ) -> None:
        """
        Instantiate and serve
        """
        with _WorkerLifecycle(shutdown_event=shutdown_event) as lifecycle:
            try:
                await self._run_decode_worker(
                    runtime,
                    config,
                    shutdown_event,
                    shutdown_endpoints,
                    snapshot_engine=snapshot_engine,
                    lifecycle=lifecycle,
                )
            finally:
                await self.state_agent_lifecycle.close()

    async def _run_decode_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,  # mutated in place
        snapshot_engine: Optional[SnapshotEngineSetupResult],
        lifecycle: _WorkerLifecycle,
    ) -> None:
        """Initialize and serve a decode worker."""

        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        clear_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.clear_kv_blocks"
        )
        rl_endpoint = (
            runtime.endpoint(f"{config.namespace}.{config.component}.rl")
            if config.enable_rl
            else None
        )

        shutdown_endpoints[:] = [
            generate_endpoint,
            clear_endpoint,
        ]
        if rl_endpoint is not None:
            shutdown_endpoints.append(rl_endpoint)

        lora_enabled = config.engine_args.enable_lora
        if lora_enabled:
            load_lora_endpoint = runtime.endpoint(
                f"{config.namespace}.{config.component}.load_lora"
            )
            unload_lora_endpoint = runtime.endpoint(
                f"{config.namespace}.{config.component}.unload_lora"
            )
            list_loras_endpoint = runtime.endpoint(
                f"{config.namespace}.{config.component}.list_loras"
            )

            shutdown_endpoints.extend(
                [
                    load_lora_endpoint,
                    unload_lora_endpoint,
                    list_loras_endpoint,
                ]
            )

        # Shadow mode: create metrics + enter 'init' before load, so 'init' spans it.
        failover_metrics = self._maybe_create_failover_metrics(
            config, generate_endpoint
        )

        # Use pre-created engine if provided (checkpoint mode), otherwise create new
        fpm_worker_id = str(generate_endpoint.connection_id())
        if snapshot_engine is not None:
            engine_setup, factory = snapshot_engine
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = engine_setup
            os.environ[ENV_FPM_WORKER_ID] = fpm_worker_id
            factory.bind_endpoint(generate_endpoint)
        else:
            # Factory is created without component_gauges; setup_vllm_engine() will
            # create the gauges after setup_multiprocess_prometheus() and set them
            # on the factory before vLLM calls create_stat_logger().
            factory = StatLoggerFactory(
                endpoint=generate_endpoint,
            )
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = self.setup_vllm_engine(config, factory, fpm_worker_id=fpm_worker_id)
        # Sync after the lifecycle owns the engine, so a failure shuts it down.
        lifecycle.engine_client = engine_client
        lifecycle.vllm_config = vllm_config
        if snapshot_engine is not None:
            await _sync_fpm_worker_id(engine_client, vllm_config, fpm_worker_id)
        await configure_kv_event_block_size(engine_client, vllm_config)

        # TODO Hack to get data, move this to registering in TBD
        _, dp_size = get_dp_range_for_worker(vllm_config)
        per_rank_num_gpu_blocks = per_rank_kv_blocks(
            vllm_config.cache_config.num_gpu_blocks,
            dp_size,
        )
        factory.set_num_gpu_blocks_all(per_rank_num_gpu_blocks or 0)
        factory.init_publish()

        # Currently routing to worker is still controlled by the worker
        # as the worker has logic to determine whether remote encode should be
        # performed
        encode_worker_client = await self._maybe_get_encode_worker_client(
            runtime, config
        )

        handler = DecodeWorkerHandler(
            runtime,
            config,
            engine_client,
            default_sampling_params,
            getattr(getattr(vllm_config, "model_config", None), "max_model_len", None),
            model_config=getattr(vllm_config, "model_config", None),
            enable_multimodal=config.enable_multimodal,
            generate_endpoint=generate_endpoint,
            use_vllm_tokenizer=config.use_vllm_tokenizer,
            shutdown_event=shutdown_event,
            enable_frontend_decoding=config.frontend_decoding,
            encode_worker_client=encode_worker_client,
        )
        lifecycle.handler = handler
        handler.add_temp_dir(prometheus_temp_dir)

        # Set up KV event publisher for prefix caching if enabled
        kv_publishers = await self._setup_kv_routing(
            config,
            generate_endpoint,
            vllm_config,
        )
        if kv_publishers:
            handler.kv_publishers = kv_publishers

        self.setup_metrics_collection(config, generate_endpoint, logger)

        _register_request_cache_metrics(generate_endpoint, handler, config)

        # Register engine routes
        self.register_engine_routes(
            runtime,
            generate_endpoint,
            handler,
            lora_enabled=lora_enabled,
        )

        # Parse endpoint types from --endpoint-types flag
        model_type = parse_endpoint_types(config.endpoint_types)
        logger.info(f"Registering model with endpoint types: {config.endpoint_types}")

        model_input = (
            ModelInput.Text if config.use_vllm_tokenizer else ModelInput.Tokens
        )

        # Warn if custom template provided but chat endpoint not enabled
        if config.custom_jinja_template and "chat" not in config.endpoint_types:
            logger.warning(
                "Custom Jinja template provided (--custom-jinja-template) but 'chat' not in --dyn-endpoint-types. "
                "The chat template will be loaded but the /v1/chat/completions endpoint will not be available."
            )

        was_failover = False
        if snapshot_engine is None:
            was_failover = await self._maybe_wait_for_failover_lock(
                handler, runtime, config, failover_metrics
            )

        # A sleeping shadow has no discovery card; relay only after it is elected.
        # Snapshot restore already elected and synchronized the child's worker ID.
        fpm_relays = self.setup_fpm_relay(config, generate_endpoint, vllm_config)
        if fpm_relays:
            handler.fpm_relays = fpm_relays

        # Model-serving-readiness role.
        # _create_decode_worker handles both DECODE and AGGREGATED disaggregation modes.
        # `--route-to-encoder` adds Encode to the AND-set of required peers
        # (encode workers register their own card in
        # `_create_multimodal_encode_worker`).
        if config.disaggregation_mode == DisaggregationMode.DECODE:
            worker_type = WorkerType.Decode
            needs_set: list[WorkerType] = [WorkerType.Prefill]
        else:
            # AGGREGATED
            worker_type = WorkerType.Aggregated
            needs_set = []
        if config.route_to_encoder:
            needs_set.append(WorkerType.Encode)
        needs: list[list[WorkerType]] = [needs_set] if needs_set else []

        handler._first_token_source = await generate_endpoint.first_token_source(
            worker_type
        )

        await self.register_vllm_model(
            model_input,
            model_type,
            generate_endpoint,
            config,
            engine_client,
            vllm_config,
            worker_type=worker_type,
            needs=needs,
        )
        # Serving now: a failover that got here succeeded. Gated on was_failover
        # (same as the attempt) so bootup isn't counted and success pairs with attempt.
        if failover_metrics is not None:
            failover_metrics.set_state("active")
            if was_failover:
                failover_metrics.record_switch_success()

        health_check_payload = VllmHealthCheckPayload(
            engine_client, use_text_input=config.use_vllm_tokenizer
        ).to_dict()

        try:
            logger.debug("Starting serve_endpoint for decode worker")

            model_metrics_labels = [
                (
                    prometheus_names.labels.MODEL,
                    config.served_model_name or config.model,
                ),
                (
                    prometheus_names.labels.MODEL_NAME,
                    config.served_model_name or config.model,
                ),
            ]

            serve_tasks = [
                # for decode, we want to transfer the in-flight requests to other decode engines,
                # because waiting them to finish can take a long time for long OSLs
                generate_endpoint.serve_endpoint(
                    handler.generate,  # type: ignore
                    graceful_shutdown=True,
                    metrics_labels=model_metrics_labels,
                    health_check_payload=health_check_payload,
                ),
                clear_endpoint.serve_endpoint(
                    handler.clear_kv_blocks,
                    metrics_labels=model_metrics_labels,
                ),
            ]

            if rl_endpoint is not None:
                serve_tasks.append(
                    rl_endpoint.serve_endpoint(
                        handler.rl_dispatch,
                        metrics_labels=model_metrics_labels,
                    )
                )

            if lora_enabled:
                serve_tasks.extend(
                    [
                        load_lora_endpoint.serve_endpoint(
                            handler.load_lora,
                            metrics_labels=model_metrics_labels,
                        ),
                        unload_lora_endpoint.serve_endpoint(
                            handler.unload_lora,
                            metrics_labels=model_metrics_labels,
                        ),
                        list_loras_endpoint.serve_endpoint(
                            handler.list_loras,
                            metrics_labels=model_metrics_labels,
                        ),
                    ]
                )

            await asyncio.gather(*serve_tasks)
            logger.debug("serve_endpoint completed for decode worker")
        except Exception as e:
            logger.error(f"Failed to serve endpoints: {e}")
            raise

    async def _create_prefill_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,
        snapshot_engine: Optional[SnapshotEngineSetupResult] = None,
    ) -> None:
        with _WorkerLifecycle(shutdown_event=shutdown_event) as lifecycle:
            try:
                await self._run_prefill_worker(
                    runtime,
                    config,
                    shutdown_event,
                    shutdown_endpoints,
                    snapshot_engine=snapshot_engine,
                    lifecycle=lifecycle,
                )
            finally:
                await self.state_agent_lifecycle.close()

    async def _run_prefill_worker(
        self,
        runtime: DistributedRuntime,
        config: Config,
        shutdown_event: asyncio.Event,
        shutdown_endpoints: list,  # mutated in place
        snapshot_engine: Optional[SnapshotEngineSetupResult],
        lifecycle: _WorkerLifecycle,
    ) -> None:
        generate_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.{config.endpoint}"
        )
        clear_endpoint = runtime.endpoint(
            f"{config.namespace}.{config.component}.clear_kv_blocks"
        )
        rl_endpoint = (
            runtime.endpoint(f"{config.namespace}.{config.component}.rl")
            if config.enable_rl
            else None
        )
        lora_enabled = config.engine_args.enable_lora
        if lora_enabled:
            load_lora_endpoint = runtime.endpoint(
                f"{config.namespace}.{config.component}.load_lora"
            )
            unload_lora_endpoint = runtime.endpoint(
                f"{config.namespace}.{config.component}.unload_lora"
            )
            list_loras_endpoint = runtime.endpoint(
                f"{config.namespace}.{config.component}.list_loras"
            )

        # Shadow mode: create metrics + enter 'init' before load, so 'init' spans it.
        failover_metrics = self._maybe_create_failover_metrics(
            config, generate_endpoint
        )

        # Use pre-created engine if provided (checkpoint mode), otherwise create new
        fpm_worker_id = str(generate_endpoint.connection_id())
        if snapshot_engine is not None:
            engine_setup, factory = snapshot_engine
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = engine_setup
            factory.bind_endpoint(generate_endpoint)
            os.environ[ENV_FPM_WORKER_ID] = fpm_worker_id

            await _sync_fpm_worker_id_or_shutdown(
                engine_client, vllm_config, fpm_worker_id
            )
        else:
            factory = StatLoggerFactory(endpoint=generate_endpoint)
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                prometheus_temp_dir,
                _component_gauges,
            ) = self.setup_vllm_engine(config, factory, fpm_worker_id=fpm_worker_id)
        # Owned only after the snapshot sync, which shuts the engine down itself
        # on failure; from here on any exit shuts it down through the lifecycle.
        lifecycle.engine_client = engine_client
        lifecycle.vllm_config = vllm_config
        await configure_kv_event_block_size(engine_client, vllm_config)

        _, dp_size = get_dp_range_for_worker(vllm_config)
        per_rank_num_gpu_blocks = per_rank_kv_blocks(
            vllm_config.cache_config.num_gpu_blocks,
            dp_size,
        )
        factory.set_num_gpu_blocks_all(per_rank_num_gpu_blocks or 0)
        factory.init_publish()

        encode_worker_client = await self._maybe_get_encode_worker_client(
            runtime, config
        )

        handler = PrefillWorkerHandler(
            runtime,
            config,
            engine_client,
            default_sampling_params,
            getattr(getattr(vllm_config, "model_config", None), "max_model_len", None),
            model_config=getattr(vllm_config, "model_config", None),
            enable_multimodal=config.enable_multimodal,
            generate_endpoint=generate_endpoint,
            use_vllm_tokenizer=config.use_vllm_tokenizer,
            shutdown_event=shutdown_event,
            enable_frontend_decoding=config.frontend_decoding,
            encode_worker_client=encode_worker_client,
        )
        lifecycle.handler = handler
        handler.add_temp_dir(prometheus_temp_dir)

        # Set up KV event publishers for prefix caching if enabled (one per dp_rank)
        kv_publishers = await self._setup_kv_routing(
            config,
            generate_endpoint,
            vllm_config,
        )
        if kv_publishers:
            handler.kv_publishers = kv_publishers

        self.setup_metrics_collection(config, generate_endpoint, logger)

        _register_request_cache_metrics(generate_endpoint, handler, config)

        # Register engine routes
        self.register_engine_routes(
            runtime,
            generate_endpoint,
            handler,
            lora_enabled=config.engine_args.enable_lora,
        )

        was_failover = False
        if snapshot_engine is None:
            was_failover = await self._maybe_wait_for_failover_lock(
                handler, runtime, config, failover_metrics
            )

        # A sleeping shadow has no discovery card; relay only after it is elected.
        # Snapshot restore already elected and synchronized the child's worker ID.
        fpm_relays = self.setup_fpm_relay(config, generate_endpoint, vllm_config)
        if fpm_relays:
            handler.fpm_relays = fpm_relays

        shutdown_endpoints[:] = [generate_endpoint, clear_endpoint]
        if rl_endpoint is not None:
            shutdown_endpoints.append(rl_endpoint)
        if lora_enabled:
            shutdown_endpoints.extend(
                [load_lora_endpoint, unload_lora_endpoint, list_loras_endpoint]
            )

        # Prefill workers expose no OpenAI surface — the role is carried by
        # `worker_type=Prefill`. We register the legacy `ModelType.Prefill`
        # marker bit (not a surface) so an OLD frontend, which detects prefill
        # via that bit, still routes disaggregated traffic to this worker
        # during the cross-version rollout. A new frontend ignores the bit and
        # dispatches off `worker_type`. When
        # --route-to-encoder is set, Encode joins the AND-set of needs.
        # ModelInput here is the inter-worker contract, not an engine-local
        # tokenization preference: prefill only ever receives token IDs from
        # its decode peer, so this is Tokens regardless of
        # config.use_vllm_tokenizer (which only swaps the frontend↔decode
        # boundary and the engine-local health-check payload below).
        prefill_needs_set: list[WorkerType] = [WorkerType.Decode]
        if config.route_to_encoder:
            prefill_needs_set.append(WorkerType.Encode)
        await self.register_vllm_model(
            ModelInput.Tokens,
            ModelType.Prefill,
            generate_endpoint,
            config,
            engine_client,
            vllm_config,
            worker_type=WorkerType.Prefill,
            needs=[prefill_needs_set],
        )
        # Serving now: a failover that got here succeeded. Gated on was_failover
        # (same as the attempt) so bootup isn't counted and success pairs with attempt.
        if failover_metrics is not None:
            failover_metrics.set_state("active")
            if was_failover:
                failover_metrics.record_switch_success()

        health_check_payload = VllmPrefillHealthCheckPayload(
            engine_client, use_text_input=config.use_vllm_tokenizer
        ).to_dict()

        prefill_metrics_labels = [
            (
                prometheus_names.labels.MODEL,
                config.served_model_name or config.model,
            ),
            (
                prometheus_names.labels.MODEL_NAME,
                config.served_model_name or config.model,
            ),
        ]

        try:
            logger.debug("Starting serve_endpoint for prefill worker")
            serve_tasks = [
                generate_endpoint.serve_endpoint(
                    handler.generate,  # type: ignore
                    graceful_shutdown=True,
                    metrics_labels=prefill_metrics_labels,
                    health_check_payload=health_check_payload,
                ),
                clear_endpoint.serve_endpoint(
                    handler.clear_kv_blocks,  # type: ignore
                    metrics_labels=prefill_metrics_labels,
                ),
            ]
            if rl_endpoint is not None:
                serve_tasks.append(
                    rl_endpoint.serve_endpoint(
                        handler.rl_dispatch,
                        metrics_labels=prefill_metrics_labels,
                    )
                )
            if lora_enabled:
                serve_tasks.extend(
                    [
                        load_lora_endpoint.serve_endpoint(
                            handler.load_lora,
                            metrics_labels=prefill_metrics_labels,
                        ),
                        unload_lora_endpoint.serve_endpoint(
                            handler.unload_lora,
                            metrics_labels=prefill_metrics_labels,
                        ),
                        list_loras_endpoint.serve_endpoint(
                            handler.list_loras,
                            metrics_labels=prefill_metrics_labels,
                        ),
                    ]
                )
            await asyncio.gather(*serve_tasks)
            logger.debug("serve_endpoint completed for prefill worker")
        except Exception as e:
            logger.error(f"Failed to serve endpoints: {e}")
            raise

    async def _maybe_get_encode_worker_client(
        self, runtime: DistributedRuntime, config: Config
    ) -> Optional[Any]:
        """Helper function to get encode worker client if routing to encoder is enabled."""
        if config.route_to_encoder:
            # [gluo NOTE] hardcoded component name
            encode_worker_client = await runtime.endpoint(
                f"{config.namespace}.encode.generate"
            ).client()
            logger.info("Waiting for Encoder Worker Instances ...")
            await encode_worker_client.wait_for_instances()
            logger.info("Connected to encode workers")
            return encode_worker_client
        return None

    def register_engine_routes(
        self,
        runtime: DistributedRuntime,
        generate_endpoint: Endpoint,
        handler: BaseWorkerHandler,
        lora_enabled: bool = False,
    ) -> None:
        """Register all engine routes for this handler.

        Args:
            runtime: The DistributedRuntime instance to register routes on.
            generate_endpoint: Worker endpoint whose model taints can be updated.
        """
        register_model_taint_route(runtime, generate_endpoint)
        runtime.register_engine_route("control/start_profile", handler.start_profile)
        runtime.register_engine_route("control/stop_profile", handler.stop_profile)
        runtime.register_engine_route("control/sleep", handler.sleep)
        runtime.register_engine_route("control/wake_up", handler.wake_up)
        runtime.register_engine_route(
            "control/scale_elastic_ep", handler.scale_elastic_ep
        )
        runtime.register_engine_route("control/ep_capacity", handler.get_ep_capacity)

        rl_routes: dict = {
            "liveness_probe": handler.liveness_probe,
            "pause_generation": handler.pause_generation,
            "resume_generation": handler.resume_generation,
            "flush_cache": handler.flush_cache,
            "abort_request": handler.abort_request,
            "update_weights_from_disk": handler.update_weights_from_disk,
            "update_weights_from_distributed": handler.update_weights_from_distributed,
            "update_weights_from_tensor": handler.update_weights_from_tensor,
            "init_weights_update_group": handler.init_weights_update_group,
            "destroy_weights_update_group": handler.destroy_weights_update_group,
            "get_weight_version": handler.get_weight_version,
            "set_weight_version": handler.set_weight_version,
        }

        if lora_enabled:

            async def load_lora(body: dict) -> dict:
                return await first_endpoint_response(handler.load_lora, body)

            async def unload_lora(body: dict) -> dict:
                return await first_endpoint_response(handler.unload_lora, body)

            rl_routes["load_lora"] = load_lora
            rl_routes["unload_lora"] = unload_lora

        register_rl_routes(
            runtime,
            handler.rl_route_registry,
            rl_routes,
            enable_dispatch=handler.config.enable_rl,
        )

        logger.info(
            "Registered engine routes: control/sleep, control/wake_up, "
            "control/scale_elastic_ep, control/ep_capacity, "
            "control/start_profile, control/stop_profile, "
            "and RL admin routes: %s%s",
            ", ".join(sorted(rl_routes)),
            " (LoRA routes: load_lora, unload_lora)" if lora_enabled else "",
        )
