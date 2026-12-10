# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime (bidirectional) Omni worker initialization.

Serves a ``ModelType.Realtime`` model backed by vLLM-Omni's duplex engine
(``DuplexOmni``) via ``serve_bidirectional_endpoint``. The frontend discovers it
and installs a typed realtime PushRouter; see
``realtime_handler.RealtimeOmniHandler`` for the session bridge.
"""

import asyncio
import base64
import logging
from importlib.metadata import version
from typing import Any

import numpy as np
from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
from vllm_omni.entrypoints.duplex_omni import DuplexOmni

from dynamo import prometheus_names
from dynamo.common.model_taints import register_model_taint_route
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.vllm.main import setup_metrics_collection
from dynamo.vllm.omni.base_handler import BaseOmniHandler
from dynamo.vllm.omni.realtime_handler import RealtimeOmniHandler

from .args import OmniConfig
from .utils import resolve_realtime_deploy_config

logger = logging.getLogger(__name__)


class RealtimeDuplexOmni(DuplexOmni):
    """Use a PCM16 encoder for vLLM-Omni runtime images without PyAV."""

    def _create_engine(self, **engine_kwargs) -> DuplexOmniEngine:
        if not version("vllm-omni").startswith(("0.34.", "0.35.")):
            return super()._create_engine(**engine_kwargs)
        # vLLM-Omni 0.34/0.35: audio_encoding.py imports entrypoints.openai ->
        # media_utils.py -> av, which the runtime image excludes. Remove once
        # upstream decouples audio encoding from av.
        return DuplexOmniEngine(
            duplex_audio_encoder=encode_model_audio, **engine_kwargs
        )


def encode_model_audio(
    audio_data: Any,
    sample_rate_hz: int,
    response_format: str,
    speed: float | None,
) -> str | None:
    """Encode model audio as PCM16 at its original rate, without changing speed."""
    if audio_data is None:
        return None
    if response_format not in ("pcm", "pcm16"):
        logger.warning(
            "realtime omni: unsupported output audio format %r", response_format
        )
        return None
    if hasattr(audio_data, "detach"):
        audio_data = audio_data.detach().float().cpu().numpy()
    audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
    if not audio.size:
        return None
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("utf-8")


async def init_omni_realtime(
    runtime: DistributedRuntime,
    config: OmniConfig,
    shutdown_endpoints: list,
    shutdown_event: asyncio.Event,
) -> None:
    """Initialize and serve the realtime bidirectional Omni worker."""
    generate_endpoint = runtime.endpoint(
        f"{config.namespace}.{config.component}.{config.endpoint}"
    )
    shutdown_endpoints[:] = [generate_endpoint]

    # Realtime turns run as duplex sessions, which need a session_mode: duplex
    # deploy profile; resolved before the engine reads stage_configs_path.
    config.stage_configs_path = resolve_realtime_deploy_config(
        config.model,
        trust_remote_code=config.engine_args.trust_remote_code,
        deploy_config_path=config.stage_configs_path,
    )
    logger.info("Realtime Omni deploy profile: %s", config.stage_configs_path)

    # BaseOmniHandler builds the engine from the same kwargs the unary Omni
    # worker uses; we only need its engine_client for the realtime bridge.
    base = BaseOmniHandler(
        runtime=runtime,
        config=config,
        default_sampling_params={},
        shutdown_event=shutdown_event,
        engine_class=RealtimeDuplexOmni,
    )

    handler = RealtimeOmniHandler(
        engine_client=base.engine_client,
        model_name=config.served_model_name or config.model,
        default_output_modalities=config.output_modalities,
    )

    logger.info("Realtime Omni worker initialized for model: %s", config.model)

    setup_metrics_collection(config, generate_endpoint, logger)

    if config.engine_args.data_parallel_rank:
        logger.info(
            "Non-leader DP rank %d; skipping endpoint registration",
            config.engine_args.data_parallel_rank,
        )
        await shutdown_event.wait()
        return

    register_model_taint_route(runtime, generate_endpoint)
    model_label = config.served_model_name or config.model
    try:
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
        await generate_endpoint.serve_bidirectional_endpoint(
            handler.generate,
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
        try:
            await base.engine_client.close_all_sessions(reason="shutdown")
        finally:
            base.cleanup()
