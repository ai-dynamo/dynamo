# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime (bidirectional) Omni worker initialization.

Serves a ``ModelType.Realtime`` model backed by vLLM-Omni's streaming engine
via ``serve_bidirectional_endpoint``. The frontend discovers it and installs a
typed realtime PushRouter; see ``realtime_handler.RealtimeOmniHandler`` for the
event translation.
"""

import logging

from dynamo import prometheus_names
from dynamo.common.model_taints import register_model_taint_route
from dynamo.common.utils.worker_shutdown import WorkerShutdown, serve_endpoint
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.vllm.main import setup_metrics_collection
from dynamo.vllm.omni.base_handler import BaseOmniHandler
from dynamo.vllm.omni.realtime_handler import RealtimeOmniHandler
from dynamo.vllm.realtime.factories import build_realtime_serving

from .args import OmniConfig
from .utils import streaming_sampling_params

logger = logging.getLogger(__name__)


async def init_omni_realtime(
    runtime: DistributedRuntime,
    config: OmniConfig,
    shutdown: WorkerShutdown,
) -> None:
    """Initialize and serve the realtime bidirectional Omni worker."""
    generate_endpoint = runtime.endpoint(
        f"{config.namespace}.{config.component}.{config.endpoint}"
    )
    shutdown.endpoints.append(generate_endpoint)

    # BaseOmniHandler builds the AsyncOmni engine from the same kwargs the unary
    # Omni worker uses; we only need its engine_client for the realtime bridge.
    base = BaseOmniHandler(
        runtime=runtime,
        config=config,
        default_sampling_params={},
        shutdown_event=shutdown.shutdown_event,
    )

    try:
        sampling_params_list = streaming_sampling_params(base.engine_client)
        model_name = config.served_model_name or config.model
        streaming_input_factory = build_streaming_input_factory(
            config, base.engine_client
        )

        handler = RealtimeOmniHandler(
            engine_client=base.engine_client,
            model_name=model_name,
            streaming_input_factory=streaming_input_factory,
            default_sampling_params_list=sampling_params_list,
        )

        logger.info("Realtime Omni worker initialized for model: %s", config.model)

        setup_metrics_collection(config, generate_endpoint, logger)

        if config.engine_args.data_parallel_rank:
            logger.info(
                "Non-leader DP rank %d; skipping endpoint registration",
                config.engine_args.data_parallel_rank,
            )
            await shutdown.shutdown_event.wait()
            return

        register_model_taint_route(runtime, generate_endpoint)
        model_label = config.served_model_name or config.model
        await register_model(
            ModelInput.Text,
            ModelType.Realtime,
            generate_endpoint,
            config.model,
            config.served_model_name,
            kv_cache_block_size=config.engine_args.block_size,
            # The realtime worker serves the full multi-stage pipeline behind one
            # endpoint, so it registers as Aggregated like the unary Omni worker.
            worker_type=WorkerType.Aggregated,
            needs=[],
        )

        logger.info("Starting to serve realtime Omni worker endpoint...")

        # No health_check_payload: serve_bidirectional_endpoint does not yet
        # support canary probes (the bidirectional engine is stateful and needs
        # a session.update-shaped payload); see the Rust binding's doc comment.
        await serve_endpoint(
            generate_endpoint,
            handler.generate,
            shutdown=shutdown,
            bidirectional=True,
            graceful_shutdown=True,
            metrics_labels=[
                (prometheus_names.labels.MODEL, model_label),
                (prometheus_names.labels.MODEL_NAME, model_label),
            ],
        )
    except Exception as e:
        logger.error("Realtime Omni worker failed: %s", e)
        raise
    finally:
        logger.debug("Cleaning up realtime Omni worker")
        base.cleanup()


def build_streaming_input_factory(config: OmniConfig, engine_client):
    """Build the audio-to-streaming-input adapter from vLLM's realtime serving."""
    model_name = config.served_model_name or config.model
    serving_realtime = build_realtime_serving(
        engine_client=engine_client,
        model_name=model_name,
        model_path=config.model,
    )
    return serving_realtime.transcribe_realtime
