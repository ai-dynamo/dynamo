# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video diffusion worker initialization for TensorRT-LLM backend.

This module handles the initialization and lifecycle of video generation
workers using diffusion models (Wan, Flux, Cosmos, etc.).
"""

import asyncio
import logging
from typing import Optional, Union

from dynamo.common.model_taints import register_model_taint_route
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.trtllm.args import Config


async def init_video_diffusion_worker(
    runtime: DistributedRuntime,
    config: Config,
    shutdown_event: asyncio.Event,
    shutdown_endpoints: Optional[list] = None,
) -> None:
    """Initialize and run the video diffusion worker.

    This function handles video_diffusion modality, loading the appropriate
    diffusion model and serving video generation requests.

    Args:
        runtime: The Dynamo distributed runtime.
        config: Configuration parsed from command line.
        shutdown_event: Event to signal shutdown.
        shutdown_endpoints: Optional list to populate with endpoints for graceful shutdown.
    """
    # A sidecar sends requests to trtllm-serve, which runs VisualGen; only the
    # in-process worker needs it here.
    if not config.trtllm_url:
        # Check tensorrt_llm visual_gen availability early with a clear error message.
        # Without this check, users would get a cryptic ImportError deep inside
        # DiffusionEngine.initialize().
        try:
            import tensorrt_llm.visual_gen  # noqa: F401
        except ImportError:
            raise ImportError(
                "Video diffusion requires TensorRT-LLM with visual_gen support.\n"
                "The visual_gen module is at tensorrt_llm.visual_gen.\n"
                "Install TensorRT-LLM with AIGV support:\n"
                "  pip install tensorrt_llm\n"
                "See: https://github.com/NVIDIA/TensorRT-LLM"
            ) from None

    from dynamo.trtllm.configs.diffusion_config import DiffusionConfig
    from dynamo.trtllm.engines.diffusion_engine import DiffusionEngine
    from dynamo.trtllm.request_handlers.diffusion import VideoGenerationHandler
    from dynamo.trtllm.request_handlers.diffusion.video_sidecar_handler import (
        VideoSidecarHandler,
    )

    logging.info(f"Initializing video diffusion worker with config: {config}")

    if not config.endpoint:
        raise ValueError("endpoint must be configured for video diffusion worker")

    # Build DiffusionConfig from the main Config
    diffusion_config = DiffusionConfig.from_config(config)

    # Get the endpoint from the runtime
    endpoint = runtime.endpoint(
        f"{config.namespace}.{config.component}.{config.endpoint}"
    )

    if shutdown_endpoints is not None:
        shutdown_endpoints[:] = [endpoint]

    engine: Optional[DiffusionEngine] = None
    sidecar: Optional[VideoSidecarHandler] = None
    handler: Union[VideoGenerationHandler, VideoSidecarHandler]
    if diffusion_config.trtllm_url:
        # Sidecar: the trtllm-serve beside this worker runs VisualGen. Register the
        # model only once it can take requests: started side by side, it may still be
        # loading, and the frontend routes to a model as soon as it is registered.
        sidecar = VideoSidecarHandler(diffusion_config)
        handler = sidecar
        await sidecar.wait_ready()
    else:
        # Initialize the diffusion engine (auto-detects pipeline from model_index.json)
        engine = DiffusionEngine(diffusion_config)
        await engine.initialize()

        # Create the request handler
        handler = VideoGenerationHandler(engine, diffusion_config)

    # Register the model with Dynamo's discovery system
    model_name = config.served_model_name or config.model

    # Use ModelType.Videos for video generation
    if not hasattr(ModelType, "Videos"):
        raise RuntimeError(
            "ModelType.Videos not available in dynamo-runtime. "
            "Video diffusion requires a compatible dynamo-runtime version. "
            "See docs/backends/trtllm/README.md for setup instructions."
        )
    model_type = ModelType.Videos

    logging.info(f"Registering model '{model_name}' with ModelType={model_type}")

    # Diffusion has no prefill/decode split: a single worker owns the
    # whole pipeline, so it advertises as Aggregated with no peer
    # dependencies.
    await register_model(
        ModelInput.Text,
        model_type,
        endpoint,
        config.model,
        model_name,
        worker_type=WorkerType.Aggregated,
        needs=[],
    )
    register_model_taint_route(runtime, endpoint)

    logging.info(f"Model registered, serving endpoint: {config.endpoint}")

    # Serve the endpoint
    try:
        await endpoint.serve_endpoint(
            handler.generate,
            graceful_shutdown=True,
        )
    except asyncio.CancelledError:
        logging.info("Endpoint serving cancelled")
    except Exception as e:
        logging.error(f"Error serving endpoint: {e}", exc_info=True)
        raise
    finally:
        handler.cleanup()
        if engine is not None:
            engine.cleanup()
        if sidecar is not None:
            await sidecar.aclose()
