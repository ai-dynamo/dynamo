#  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""
vLLM-specific health check configuration.

This module defines the default health check payload for vLLM backends.
"""

import base64
import io
import logging
import wave
from typing import TYPE_CHECKING, Any, Optional

from dynamo.health_check import HEALTH_CHECK_KEY, HealthCheckPayload

logger = logging.getLogger(__name__)


def _layer_probe_marker(payload: dict[str, Any]) -> dict[str, Any]:
    """Layer HEALTH_CHECK_KEY onto a payload dict (reserved for future use)."""
    payload = dict(payload)
    payload[HEALTH_CHECK_KEY] = True
    return payload


if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm_omni.entrypoints import AsyncOmni


def _get_bos_token_id_from_engine(engine_client) -> int:
    """
    Extract BOS token ID from the vLLM engine client's tokenizer if available.

    Args:
        engine_client: vLLM AsyncLLM engine client

    Returns:
        BOS token ID from the model's tokenizer, or 1 as fallback
    """
    if engine_client is None:
        return 1

    try:
        tokenizer_group = getattr(engine_client, "tokenizer", None)
        if tokenizer_group:
            tokenizer = getattr(tokenizer_group, "tokenizer", None)
            if tokenizer:
                bos_token_id = getattr(tokenizer, "bos_token_id", None)
                if bos_token_id is not None:
                    logger.info(
                        f"Using model's BOS token ID for health check: {bos_token_id}"
                    )
                    return int(bos_token_id)
    except Exception as e:
        logger.debug(f"Failed to get BOS token from engine: {e}")

    logger.debug("Using default BOS token ID (1) for health check")
    return 1


def _sampling_mask_enabled(engine_client) -> bool:
    vllm_config = getattr(engine_client, "vllm_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "return_sampling_mask", False) is True


def _make_default_payload(
    engine_client: Optional["AsyncLLM"], use_text_input: bool
) -> dict:
    sampling_options: dict[str, Any]
    if _sampling_mask_enabled(engine_client):
        # vLLM rejects mask-mode requests unless temperature > 0 and top_k > 0,
        # so a greedy canary fails every probe; the sampled token is never read.
        sampling_options = {"temperature": 1.0, "top_k": 8}
        logger.info(
            "return_sampling_mask is enabled; health check uses sampled "
            "decoding (temperature=1.0, top_k=8)"
        )
    else:
        sampling_options = {"temperature": 0.0}

    stop_conditions = {
        "max_tokens": 1,
        "stop": None,
        "stop_token_ids": None,
        "include_stop_str_in_output": False,
        "ignore_eos": False,
    }

    if use_text_input:
        return {
            "prompt": "Test",
            **sampling_options,
            **stop_conditions,
        }
    else:
        bos_token_id = _get_bos_token_id_from_engine(engine_client)
        return {
            "token_ids": [bos_token_id],
            "sampling_options": sampling_options,
            "stop_conditions": stop_conditions,
        }


class VllmHealthCheckPayload(HealthCheckPayload):
    """
    vLLM-specific health check payload.

    Provides vLLM defaults and inherits environment override support from base class.
    """

    def __init__(self, engine_client=None, use_text_input: bool = False):
        """
        Initialize vLLM health check payload with vLLM-specific defaults.

        Args:
            engine_client: Optional vLLM AsyncLLM engine client to extract BOS token from.
                          If provided, will attempt to use the model's actual BOS token.
            use_text_input: If True, use text-based input (prompt field) instead of token_ids.
                           This should match the use_vllm_tokenizer config setting.
        """

        self.default_payload = _make_default_payload(engine_client, use_text_input)
        super().__init__()

    def to_dict(self) -> dict[str, Any]:
        return _layer_probe_marker(super().to_dict())


class VllmEmbeddingHealthCheckPayload(HealthCheckPayload):
    """
    vLLM-specific health check payload for pooling/embedding workers.

    Embedding workers run an ``AsyncLLM`` in pooling mode and serve the
    ``EmbeddingWorkerHandler.generate`` entry point, which expects the
    OpenAI ``/v1/embeddings`` request shape -- ``{model, input}`` -- not
    the token-id/sampling-options shape the chat health check uses.
    Sending the chat payload through the embedding handler raises
    "missing required 'input' field" and the canary stays unhealthy
    forever, so the runtime's ``/health`` never flips to 200 and any
    caller that waits on it (``health_check_workers=True`` in the test
    harness, K8s readiness probes, etc.) races against worker startup.

    The probe runs a real pooling forward pass with a short input, so
    "healthy" actually means "the engine produced an embedding," not
    just "the process is up." Cost is one small batch every probe
    cycle.
    """

    def __init__(self, model_name: Optional[str] = None):
        """
        Args:
            model_name: served model name to put on ``request["model"]``.
                Optional -- ``EmbeddingWorkerHandler.generate`` falls
                back to ``config.served_model_name`` when the field is
                absent. Passing it keeps the probe self-describing in
                worker logs; omit when the caller doesn't have a
                specific name to advertise.
        """
        self.default_payload: dict[str, Any] = {"input": "probe"}
        if model_name is not None:
            self.default_payload["model"] = model_name
        super().__init__()

    def to_dict(self) -> dict[str, Any]:
        return _layer_probe_marker(super().to_dict())


def _silent_wav_b64() -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x00" * 3_200)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class VllmTranscriptionHealthCheckPayload(HealthCheckPayload):
    """Real, short ASR probe matching TranscriptionWorkerHandler input."""

    def __init__(self, model_name: Optional[str] = None):
        self.default_payload: dict[str, Any] = {
            "audio_b64": _silent_wav_b64(),
            "filename": "health-check.wav",
            "language": "en",
            "response_format": "json",
        }
        if model_name is not None:
            self.default_payload["model"] = model_name
        super().__init__()

    def to_dict(self) -> dict[str, Any]:
        return _layer_probe_marker(super().to_dict())


class VllmRerankHealthCheckPayload(HealthCheckPayload):
    """
    vLLM-specific health check payload for rerank workers.

    ``RerankWorkerHandler.generate`` expects the ``/v1/rerank`` request shape,
    ``{model, query, documents}``. The probe scores one short query/document
    pair, so "healthy" means the engine produced a relevance score.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.default_payload: dict[str, Any] = {
            "query": "probe",
            "documents": ["probe"],
        }
        if model_name is not None:
            self.default_payload["model"] = model_name
        super().__init__()

    def to_dict(self) -> dict[str, Any]:
        return _layer_probe_marker(super().to_dict())


class VllmPrefillHealthCheckPayload(HealthCheckPayload):
    """
    vLLM-specific health check payload for prefill workers in disaggregated mode.

    The prefill handler expects PreprocessedRequest format with sampling_options and stop_conditions.
    """

    def __init__(self, engine_client=None, use_text_input: bool = False):
        """
        Initialize vLLM prefill health check payload with proper PreprocessedRequest structure.

        Args:
            engine_client: Optional vLLM AsyncLLM engine client to extract BOS token from.
                          If provided, will attempt to use the model's actual BOS token.
        """
        self.default_payload = _make_default_payload(engine_client, use_text_input)
        super().__init__()

    def to_dict(self) -> dict[str, Any]:
        return _layer_probe_marker(super().to_dict())


async def get_bos_token_from_omni(async_omni: "AsyncOmni") -> int:
    """
    Extract BOS token ID from AsyncOmni orchestrator's tokenizer.

    Args:
        async_omni: AsyncOmni orchestrator instance

    Returns:
        BOS token ID from the model's tokenizer, or 1 as fallback
    """
    if async_omni is None:
        return 1

    try:
        tokenizer = await async_omni.get_tokenizer()
        if tokenizer and hasattr(tokenizer, "bos_token_id"):
            bos_token_id = tokenizer.bos_token_id
            if bos_token_id is not None:
                logger.info(
                    f"Using model's BOS token ID for Omni health check: {bos_token_id}"
                )
                return int(bos_token_id)
    except Exception as e:
        logger.debug(f"Failed to get BOS token from AsyncOmni: {e}")

    logger.debug("Using default BOS token ID (1) for Omni health check")
    return 1


class VllmOmniHealthCheckPayload(HealthCheckPayload):
    """
    vLLM-Omni-specific health check payload.

    Unlike standard vLLM workers, Omni workers use AsyncOmni which requires
    async access to the tokenizer. Use the async create() classmethod to
    properly initialize with the model's BOS token.
    """

    def __init__(self, bos_token_id: int = 1):
        """
        Initialize vLLM-Omni health check payload with BOS token.

        Args:
            bos_token_id: BOS token ID from the model, or default to 1.
        """
        self.default_payload = {
            "token_ids": [bos_token_id],
            "sampling_options": {
                "temperature": 0.0,
            },
            "stop_conditions": {
                "max_tokens": 1,
                "stop": None,
                "stop_token_ids": None,
                "include_stop_str_in_output": False,
                "ignore_eos": False,
            },
        }
        super().__init__()

    def to_dict(self) -> dict[str, Any]:
        return _layer_probe_marker(super().to_dict())

    @classmethod
    async def create(cls, async_omni: "AsyncOmni") -> "VllmOmniHealthCheckPayload":
        """
        Create VllmOmniHealthCheckPayload by extracting BOS token from AsyncOmni.

        Args:
            async_omni: AsyncOmni orchestrator instance

        Returns:
            VllmOmniHealthCheckPayload instance with proper BOS token
        """
        bos_token_id = await get_bos_token_from_omni(async_omni)
        return cls(bos_token_id)
