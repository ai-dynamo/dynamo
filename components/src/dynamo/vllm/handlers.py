# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import binascii
import functools
import importlib
import inspect
import logging
import math
import os
import sqlite3
import struct
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, closing
from dataclasses import replace
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Final,
    Generic,
    Iterator,
    NoReturn,
    Optional,
    TypeVar,
    cast,
)

import numpy as np
import torch
from vllm import PoolingParams
from vllm.config import ModelConfig
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.inputs import EmbedsPrompt, TextPrompt, TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput
from vllm.renderers.embed_utils import safe_load_prompt_embeds
from vllm.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.v1.engine.exceptions import EngineDeadError
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

from dynamo._core import Context
from dynamo.common.backend import logprobs as _shared_logprobs
from dynamo.common.backend.agent_context import session_id_from_request
from dynamo.common.backend.health_check import is_probe
from dynamo.common.lora.manager import LoRAInfo, get_lora_manager
from dynamo.common.memory.multimodal_embedding_cache_manager import (
    MultimodalEmbeddingCacheManager,
)
from dynamo.common.metadata_upload import _backend_metadata_upload_settings
from dynamo.common.multimodal.embedding_transfer import (
    LocalEmbeddingReceiver,
    NixlReadEmbeddingReceiver,
    NixlWriteEmbeddingReceiver,
)
from dynamo.common.output_token_limit import cap_output_tokens
from dynamo.common.rl import (
    RLAdminValidationError,
    RLRouteRegistry,
    env_bool,
    require_lora_load_request,
    require_lora_unload_request,
)
from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.common.utils.engine_response import normalize_finish_reason
from dynamo.common.utils.guided_json import reject_nonprogressing_guided_json_ref_cycles
from dynamo.common.utils.input_params import (
    InputParamManager,
    resolve_thinking_token_budget,
)
from dynamo.common.utils.structural_tag import (
    publish_vllm_structural_tag_backend,
    publish_vllm_structural_tag_reasoning_policy,
    serialize_structural_tag,
    structural_tag_backend_compatible,
    structural_tag_backend_error,
)
from dynamo.common.utils.time_section import time_and_log_code_section
from dynamo.common.utils.token_ids import normalize_request_token_ids
from dynamo.llm import (
    KvEventPublisher,
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    lora_name_to_id,
    register_model,
    unregister_model,
)
from dynamo.llm.exceptions import (
    Cancelled,
    EngineShutdown,
    InvalidArgument,
    WorkerOverloaded,
)
from dynamo.runtime import Client
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.vllm.kv_connector_protocols import (
    KvConnectorProtocol,
    make_kv_connector_protocol,
)
from dynamo.vllm.kv_hints import publish_kv_hint_capabilities

from .args import Config
from .backend_args import _configured_artifact_router_profile
from .cache_info import get_configured_kv_event_block_size
from .capacity import publish_vllm_token_budget
from .constants import MX_LOAD_FORMATS, DisaggregationMode, EmbeddingTransferMode
from .dp_topology import get_dp_range_for_worker
from .engine_generate import (
    adapt_engine_generate_request,
    explicit_generation_max_tokens,
    publish_engine_generate_capability,
    publish_json_multimodal_capability,
    response_mm_placeholders,
)
from .engine_monitor import VllmEngineMonitor
from .lora_lifecycle import (
    AdminLoRALoadTransaction,
    run_admin_lora_discovery_mutation,
    run_admin_lora_engine_mutation,
    run_lora_mutation,
)
from .lora_state import LoRAState
from .multimodal_utils.custom_encoder import (
    AsyncVisionEncoder,
    CustomEncoderAdapter,
    VisionEncoderBackend,
    create_custom_encoder_adapter,
)
from .multimodal_utils.custom_encoder.handoff import external_encoder_request_conflicts
from .multimodal_utils.custom_encoder.handoff_consumer import (
    ExternalEncoderHandoffConsumer,
)
from .multimodal_utils.prefill_worker_utils import MultiModalEmbeddingLoader
from .multimodal_utils.request_processor import (
    IMAGE_URL_KEY,
    URL_VARIANT_KEY,
    MissingMultimodalHandoffError,
    MmUuids,
    MultimodalTransferError,
    VllmMultimodalRequestProcessor,
)
from .runtime_lora import RuntimeLoRACoordinator
from .state_agent import state_agent_settings

configure_dynamo_logging()
logger = logging.getLogger(__name__)
_FULL_VOCAB_LOGPROBS_SENTINEL = 2**32 - 1


_BUILD_TOK_PARAMS_ACCEPTS_DEFAULT: dict[type[Any], bool] = {}


def _build_tok_params_accepts_default(cls: type[Any]) -> bool:
    """Return whether ``cls.build_tok_params`` accepts ``default_tok_params`` (vLLM 0.35+)."""
    accepted = _BUILD_TOK_PARAMS_ACCEPTS_DEFAULT.get(cls)
    if accepted is None:
        accepted = (
            "default_tok_params"
            in inspect.signature(getattr(cls, "build_tok_params")).parameters
        )
        _BUILD_TOK_PARAMS_ACCEPTS_DEFAULT[cls] = accepted
    return accepted


# Marker set by the Rust conditional-disagg bypass path. When present on a
# DECODE-mode worker, the request runs as local prefill+decode instead of
# expecting KV-transfer metadata from an upstream prefill worker.
BYPASS_REMOTE_PREFILL_ANNOTATION = "x-bypass-remote-prefill"

_DELTA_REQUEST_OUTPUT_KIND = RequestOutputKind.DELTA
_RL_INIT_WEIGHTS_TIMEOUT_ENV = "DYN_RL_INIT_WEIGHTS_TIMEOUT_S"
_RL_INIT_WEIGHTS_TIMEOUT_DEFAULT_S = 30.0
# Ceiling on the Ray GCS round-trips behind get_ep_capacity. The reconciler polls
# that endpoint, so an unbounded wait on a degraded GCS would pile up control
# requests; a capacity read is advisory and stale-or-absent beats slow.
_EP_CAPACITY_RAY_TIMEOUT_S = 5.0


def _discard_orphan_result(fut: "asyncio.Future[dict]") -> None:
    """Retrieve a timed-out snapshot's outcome so asyncio stays quiet about it.

    When ``get_ep_capacity`` times out, its waiter goes away but the future keeps
    running. If that future then fails, nothing ever retrieves the exception and
    asyncio logs a spurious "exception was never retrieved" at GC time. Reading it
    here clears that flag; a later caller awaiting the same future still sees it.
    """
    if not fut.cancelled():
        fut.exception()


_KV_TRANSFER_PARAMS_EXTRA_ARGS_KEY: Final = "kv_transfer_params"
# vLLM fills these extra_args keys from dedicated request fields; never from
# client-supplied `vllm_xargs`.
_RESERVED_VLLM_XARGS_KEYS: Final = frozenset(
    {_KV_TRANSFER_PARAMS_EXTRA_ARGS_KEY, "ec_transfer_params"}
)
_DISTRIBUTED_WEIGHT_UPDATE_RESERVED_KEYS: Final = frozenset(
    {
        "allow_unpaused",
        "engine_rpc",
        "reset_prefix_cache",
        "weight_version",
    }
)
# An object sentinel cannot collide with a caller-supplied version.
_WEIGHT_VERSION_UNDECLARED: Final = object()


def _modelexpress_startup_weight_version(config: Config) -> Any:
    """Return the version enforced by the ModelExpress RL startup loader.

    ModelExpress releases without the RL startup policy leave the version
    undeclared. When the policy is available, its environment modules provide
    the same parsed values used by the loader. The RL loader fails engine
    initialization unless every rank loads the desired version, so a
    subsequently constructed handler serves that version.
    """
    load_format = config.engine_args.load_format
    if load_format not in MX_LOAD_FORMATS:
        return _WEIGHT_VERSION_UNDECLARED

    try:
        modelexpress_envs = importlib.import_module("modelexpress.envs")
        modelexpress_rl_envs = importlib.import_module("modelexpress_rl.envs")
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "modelexpress",
            "modelexpress.envs",
            "modelexpress_rl",
            "modelexpress_rl.envs",
        }:
            raise
        return _WEIGHT_VERSION_UNDECLARED

    if getattr(modelexpress_envs, "MX_LOAD_STRATEGY_CHAIN", None) != "RL":
        return _WEIGHT_VERSION_UNDECLARED
    desired = getattr(modelexpress_rl_envs, "MX_REFIT_DESIRED_VERSION_UID", None)
    return desired if desired is not None else _WEIGHT_VERSION_UNDECLARED


def build_prompt_tokens_details(
    num_cached_tokens: int | None,
) -> dict[str, int] | None:
    """Preserve the distinction between unavailable and zero cached tokens."""
    if num_cached_tokens is None:
        return None
    return {"cached_tokens": num_cached_tokens}


def _rl_init_weights_timeout_s() -> float:
    return float(
        os.environ.get(
            _RL_INIT_WEIGHTS_TIMEOUT_ENV,
            str(_RL_INIT_WEIGHTS_TIMEOUT_DEFAULT_S),
        )
    )


class VllmEnginePauseController:
    def __init__(
        self,
        engine_client: Any,
        *,
        prepare_for_process_checkpoint: bool = False,
    ):
        self._engine_client = engine_client
        self._prepare_for_process_checkpoint = prepare_for_process_checkpoint
        self._is_paused = False
        self._generation_paused = False

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    @property
    def needs_resume_recovery(self) -> bool:
        return self._generation_paused

    async def pause(self, *args: object) -> bool:
        if self._is_paused or self._generation_paused:
            return False

        level = args[0] if args else None
        await self._engine_client.pause_generation()
        self._generation_paused = True
        try:
            if level is None:
                await self._engine_client.sleep()
            else:
                await self._engine_client.sleep(level)
        except Exception:
            try:
                await self._engine_client.resume_generation()
                self._generation_paused = False
            except Exception:
                logger.exception(
                    "Failed to resume generation after native vLLM sleep failure"
                )
            raise
        # Prepare before recording the pause: a failed prepare must not leave
        # the controller claiming paused, or the next resume would issue a
        # checkpoint_restore with no matching prepare.
        if self._prepare_for_process_checkpoint:
            await self._engine_client.checkpoint_prepare()
        self._is_paused = True
        return True

    async def resume(self, tags: list[str] | None = None) -> bool:
        if not self._is_paused and not self._generation_paused:
            return False

        if self._is_paused:
            if self._prepare_for_process_checkpoint:
                await self._engine_client.checkpoint_restore()
            if tags is None:
                await self._engine_client.wake_up()
            else:
                await self._engine_client.wake_up(tags)
        if self._generation_paused:
            await self._engine_client.resume_generation()
            self._generation_paused = False
        return True

    def mark_resumed(self) -> None:
        self._is_paused = False
        self._generation_paused = False


# Helpers for nvext response fields requested through `nvext.extra_fields`.


# Logprobs can be -inf (log of probability 0) for masked/disallowed tokens (e.g.
# via bad_words_token_ids / allowed_token_ids) or full-vocab prompt logprobs.
# JSON has no inf/nan, so pythonize -> serde_json rewrites them to `null`, which
# then fails typed deserialization on the Rust side and SILENTLY DROPS the whole
# logprobs payload. Clamp non-finite logprobs to a large finite-negative
# sentinel so the value survives transport while still meaning "effectively
# impossible".
_MIN_FINITE_LOGPROB = -1e30


def _finite_logprob(value: Any) -> float:
    lp = float(value)
    return lp if math.isfinite(lp) else _MIN_FINITE_LOGPROB


def _serialize_prompt_logprobs(
    raw_prompt_logprobs: list,
) -> list:
    """Convert vLLM's ``RequestOutput.prompt_logprobs`` into the dict shape
    expected by Dynamo's Rust ``PromptLogprobEntry`` (serde deserialization).

    vLLM shape: ``list[dict[int, Logprob] | None]`` where ``Logprob`` has
    ``.logprob``, ``.rank``, ``.decoded_token`` attributes.

    Output shape: ``list[dict[str, {"logprob": float, ...}] | None]``.
    Workers carry it under ``engine_data.prompt_logprobs`` so the Rust
    postprocessor can surface it on ``NvExtResponse.prompt_logprobs`` without
    changing the public ``LLMEngineOutput`` struct shape.

    NOTE: token_id keys are emitted as **strings** (not ints) so that
    pythonize → serde → JSON survives the worker→frontend transport. JSON
    object keys are required to be strings; ``HashMap<u32, _>`` on the Rust
    side deserializes string keys via ``u32::from_str``. Emitting int keys
    here causes the chunk to be silently dropped on pythonize → JSON, which
    surfaces as ``"Stream ended before generation completed"`` on the
    frontend (worker emits cleanly, frontend never sees ``complete_final``).
    """
    result: list = []
    for entry in raw_prompt_logprobs:
        if entry is None:
            result.append(None)
        else:
            converted: Dict[str, Dict[str, Any]] = {}
            for token_id, logprob_obj in entry.items():
                try:
                    key = str(int(token_id))
                except (TypeError, ValueError):
                    # vLLM only emits int token-id keys; skip a non-int key
                    # rather than aborting the whole prompt_logprobs payload.
                    continue
                lp_dict: Dict[str, Any] = {
                    "logprob": _finite_logprob(logprob_obj.logprob),
                }
                rank = getattr(logprob_obj, "rank", None)
                if rank is not None:
                    lp_dict["rank"] = int(rank)
                decoded = getattr(logprob_obj, "decoded_token", None)
                if decoded is not None:
                    lp_dict["decoded_token"] = decoded
                converted[key] = lp_dict
            result.append(converted)
    return result


def _attach_prompt_logprobs_engine_data(
    tok: Dict[str, Any], prompt_logprobs: list
) -> None:
    engine_data = tok.setdefault("engine_data", {})
    if isinstance(engine_data, dict):
        engine_data["prompt_logprobs"] = prompt_logprobs


def _attach_routed_experts_engine_data(
    tok: Dict[str, Any], routed_experts: Dict[str, Any]
) -> None:
    # routed_experts rides the engine's opaque engine_data passthrough (surfaced
    # by the Rust postprocessor as nvext.routed_experts); disaggregated_params
    # stays KV-transfer only. Merge via setdefault so we don't clobber any
    # prompt_logprobs already attached to engine_data on the final chunk.
    engine_data = tok.setdefault("engine_data", {})
    if isinstance(engine_data, dict):
        engine_data["routed_experts"] = routed_experts


def _attach_sampling_mask_engine_data(
    tok: Dict[str, Any], sampling_mask: list[list[int]]
) -> None:
    engine_data = tok.setdefault("engine_data", {})
    if isinstance(engine_data, dict):
        engine_data["sampling_mask"] = sampling_mask


def _iter_nvext_sources(request: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Yield each nvext dict on the request, in priority order:

      1. ``request["nvext"]``               — raw OpenAI shape (SGLang / tests).
      2. ``request["extra_args"]["nvext"]`` — what the Rust preprocessor stashes
         when building PreprocessedRequest from an OpenAI request
         (PreprocessedRequest itself has no nvext field).

    Centralizing this lookup keeps ``_nvext_extra_field_requested``,
    ``_is_token_in_request`` and ``_apply_nvext_cache_salt`` consistent so an
    nvext field is never honored by one helper but silently missed by another.
    """
    extra_args = request.get("extra_args")
    for source in (
        request.get("nvext"),
        extra_args.get("nvext") if isinstance(extra_args, dict) else None,
    ):
        if isinstance(source, dict):
            yield source


def _nvext_extra_field_requested(request: Dict[str, Any], field: str) -> bool:
    """Return True iff the request opted into the given nvext extra field."""
    return any(
        isinstance(source.get("extra_fields"), list) and field in source["extra_fields"]
        for source in _iter_nvext_sources(request)
    )


# Must match DYNAMO_CACHE_SALT_PREFIX in lib/router/kv-events/src/zmq_wire/extra_keys.rs.
_DYNAMO_CACHE_SALT_PREFIX = "dynamo-cache-salt:"


def _apply_nvext_cache_salt(request: Dict[str, Any], prompt: Any) -> None:
    """Pass an internally tagged cache salt to vLLM.

    vLLM publishes cache salts as otherwise-untyped strings in ``extra_keys``
    alongside LoRA and multimodal metadata. The tag lets Dynamo recover the
    namespace without guessing from the user-controlled value. It is removed
    again by the Rust KV-event decoder, so Dynamo's public namespace is
    unchanged.
    """
    if not isinstance(prompt, dict):
        return
    for source in _iter_nvext_sources(request):
        cache_salt = source.get("cache_salt")
        if cache_salt:
            prompt["cache_salt"] = f"{_DYNAMO_CACHE_SALT_PREFIX}{cache_salt}"
            return
    extra_args = request.get("extra_args")
    vllm_tito = extra_args.get("vllm_tito") if isinstance(extra_args, dict) else None
    if isinstance(vllm_tito, dict):
        cache_salt = vllm_tito.get("cache_salt")
        if cache_salt:
            prompt["cache_salt"] = f"{_DYNAMO_CACHE_SALT_PREFIX}{cache_salt}"


def _prompt_token_ids_for_engine_data(
    request: Dict[str, Any],
    prompt: Any,
) -> list[int]:
    prompt_token_ids = (
        prompt.get("prompt_token_ids")
        if isinstance(prompt, dict)
        else request.get("token_ids")
    )
    return list(prompt_token_ids or [])


def _flatten_logprobs(
    log_probs: Any,
) -> Optional[list[float]]:
    """Coerce a per-token logprob sequence into a flat list[float].

    The backend's per-chunk `log_probs` field is one float per emitted
    token (the logprob the engine sampled). Some upstream paths wrap it
    in dicts or nested lists; this helper accepts:
      - list[float]               -> returned as-is
      - list[list[float]]         -> flattened
      - list[dict{logprob: ...}]  -> .logprob extracted
      - None                      -> None

    Any element that isn't coercible to float is dropped silently rather
    than poisoning the entire payload. The trainer treats missing
    per-token logprobs as off-policy correction = 0 for that token, so a
    partial list is preferable to a hard failure.
    """
    if log_probs is None:
        return None
    if not isinstance(log_probs, list):
        return None
    out: list[float] = []
    # deque + popleft/extendleft avoids the O(n^2) of list.pop(0)/front-splice
    # on long RL/TITO logprob payloads. reversed() keeps original token order.
    pending: deque = deque(log_probs)
    while pending:
        item = pending.popleft()
        if isinstance(item, bool):
            # bool is an int subclass; a True/False here is not a real logprob.
            continue
        if isinstance(item, (int, float)):
            out.append(_finite_logprob(item))
        elif isinstance(item, list):
            pending.extendleft(reversed(item))
        elif isinstance(item, dict) and "logprob" in item:
            try:
                out.append(_finite_logprob(item["logprob"]))
            except (TypeError, ValueError):
                continue
    return out or None


def _is_token_in_request(request: Dict[str, Any]) -> bool:
    return any(
        source.get("token_data") or source.get("token_in")
        for source in _iter_nvext_sources(request)
    )


def _accumulate_engine_data(
    tok: Dict[str, Any],
    request_prompt_token_ids: Optional[list[int]],
    accumulated_token_ids: dict[int, list[int]],
    accumulated_log_probs: dict[int, list[float]],
) -> None:
    output_index = int(tok.get("index") or 0)
    token_accumulator = accumulated_token_ids.setdefault(output_index, [])
    logprob_accumulator = accumulated_log_probs.setdefault(output_index, [])

    new_token_ids = tok.get("token_ids")
    if isinstance(new_token_ids, list):
        for t in new_token_ids:
            try:
                token_accumulator.append(int(t))
            except (TypeError, ValueError):
                # Defensive: a malformed token id should degrade (drop the
                # token) rather than abort the whole generation stream.
                continue

    flat_lp = _flatten_logprobs(tok.get("log_probs"))
    if flat_lp:
        logprob_accumulator.extend(flat_lp)

    finish_reason = tok.get("finish_reason")
    if finish_reason is None:
        return

    # An engine error is delivered as a finish_reason like "error: ..."; do not
    # report it to the RL client as a clean finish (which would look like a
    # successful empty completion).
    finished = not (
        isinstance(finish_reason, str) and finish_reason.startswith("error")
    )

    engine_data: Dict[str, Any] = dict(tok.get("engine_data") or {})
    engine_data.update(
        {
            "completion_token_ids": list(token_accumulator),
            "finished": finished,
        }
    )
    if logprob_accumulator:
        # completion_logprobs must stay positionally aligned 1:1 with
        # completion_token_ids — the trainer indexes them together. A dropped or
        # None logprob on any chunk shifts every later logprob onto the wrong
        # token, so emit them only when the counts match; otherwise omit (a
        # silently misaligned list corrupts the off-policy correction).
        if len(logprob_accumulator) == len(token_accumulator):
            engine_data["completion_logprobs"] = list(logprob_accumulator)
        else:
            logger.warning(
                "Dropping completion_logprobs for output index %d: logprob "
                "count %d != token count %d (misaligned)",
                output_index,
                len(logprob_accumulator),
                len(token_accumulator),
            )
    if request_prompt_token_ids and "prompt_token_ids" not in engine_data:
        engine_data["prompt_token_ids"] = list(request_prompt_token_ids)
    tok["engine_data"] = engine_data


def _serialize_routed_experts(
    routed_experts: Any, start: int = 0
) -> Optional[Dict[str, Any]]:
    if routed_experts is None:
        return None

    shape = getattr(routed_experts, "shape", None)
    tobytes = getattr(routed_experts, "tobytes", None)
    if shape is None or not callable(tobytes):
        logger.warning(
            "Unable to serialize routed_experts of type %s",
            type(routed_experts).__name__,
        )
        return None

    return {
        # base64, matching vLLM-native encoding.
        "data": base64.b64encode(tobytes()).decode("ascii"),
        "shape": [int(dim) for dim in shape],
        # Row offset of the first returned routing entry within the full
        # sequence (= SamplingParams.routed_experts_prompt_start; vLLM trims the
        # leading prompt rows). Lets the RL consumer align the completion.
        "start": int(start),
        # Encode dtype so the consumer decodes the raw bytes with the right
        # element type instead of assuming a fixed width.
        "dtype": str(getattr(routed_experts, "dtype", "")),
    }


def build_sampling_params(
    request: Dict[str, Any],
    default_sampling_params: Dict[str, Any],
    model_max_len: int | None = None,
    enable_rl: bool = False,
    max_output_tokens: int | None = None,
) -> SamplingParams:
    """
    Build SamplingParams from a PreprocessedRequest (internal protocol format).

    Args:
        request: The PreprocessedRequest dict with 'sampling_options', 'stop_conditions',
                 and 'output_options'
        default_sampling_params: Default sampling parameters from the model's
            ``generation_config.json`` (vLLM ``ModelConfig.get_diff_sampling_param``).
            Used for non-RL/chat clients that want the model's recommended
            sampling defaults applied transparently.

    Returns:
        SamplingParams configured from the request

    RL token-in requests use vLLM's default sampling values instead of model
    `generation_config.json` sampling overrides. Ordinary token-data requests
    keep generation_config defaults for Gateway/backward-compatible traffic.
    Stop-token defaults from the model config are still applied later.
    """
    if enable_rl and _is_token_in_request(request):
        # Use vLLM defaults without model generation_config overlays.
        sampling_params = SamplingParams()
    else:
        sampling_params = SamplingParams(**default_sampling_params)

    # Handle guided_decoding - convert to StructuredOutputsParams
    sampling_options = dict(request.get("sampling_options") or {})
    extra_args = request.get("extra_args") or {}
    if isinstance(extra_args, dict):
        passthrough_sampling_options = extra_args.get("sampling_options")
        if isinstance(passthrough_sampling_options, dict):
            sampling_options.update(passthrough_sampling_options)
    # `vllm_xargs` becomes SamplingParams.extra_args, as in vLLM's OpenAI server.
    # Connector inputs stay excluded: only the router hint below may set them.
    vllm_xargs = sampling_options.pop("vllm_xargs", None)
    if isinstance(vllm_xargs, dict) and vllm_xargs:
        sampling_params.extra_args = {
            **(sampling_params.extra_args or {}),
            **{
                key: value
                for key, value in vllm_xargs.items()
                if key not in _RESERVED_VLLM_XARGS_KEYS
            },
        }
    guided_decoding = sampling_options.get("guided_decoding")
    if guided_decoding is not None and isinstance(guided_decoding, dict):
        json_schema = guided_decoding.get("json")
        if json_schema is not None:
            reject_nonprogressing_guided_json_ref_cycles(json_schema)
        sampling_params.structured_outputs = StructuredOutputsParams(
            json=json_schema,
            regex=guided_decoding.get("regex"),
            choice=guided_decoding.get("choice"),
            grammar=guided_decoding.get("grammar"),
            whitespace_pattern=guided_decoding.get("whitespace_pattern"),
            structural_tag=serialize_structural_tag(
                guided_decoding.get("structural_tag")
            ),
        )

    # Apply remaining sampling_options
    for key, value in sampling_options.items():
        # Skip guided_decoding - already handled above
        if key == "guided_decoding":
            continue
        if key == "logit_bias" and value is not None:
            sampling_params.logit_bias = {
                int(token_id): float(bias) for token_id, bias in value.items()
            }
            continue
        if key == "bad_words_token_ids" and value is not None:
            # vLLM has no public setter for token-id bad words; we write the
            # private field directly. Guard so a vLLM upgrade that renames it
            # fails loudly here instead of silently dropping the constraint.
            if not hasattr(sampling_params, "_bad_words_token_ids"):
                raise AttributeError(
                    "vLLM SamplingParams._bad_words_token_ids missing; TITO "
                    "bad_words_token_ids passthrough needs updating for this "
                    "vLLM version"
                )
            sampling_params._bad_words_token_ids = value
            continue
        if value is not None and hasattr(sampling_params, key):
            setattr(sampling_params, key, value)

    # routed_experts_prompt_start (RL capture offset) must be a non-negative
    # int; reject bad client values so the worker emits a sane `start` instead
    # of a bogus offset the consumer cannot align (vLLM clamps the upper bound).
    reps = getattr(sampling_params, "routed_experts_prompt_start", None)
    if reps is not None and (
        isinstance(reps, bool) or not isinstance(reps, int) or reps < 0
    ):
        artifact = _backend_metadata_upload_settings(request)
        if artifact is not None and "kind" in artifact:
            raise InvalidArgument("invalid artifact route token start")
        logger.warning(
            "Ignoring invalid routed_experts_prompt_start=%r (want non-negative int)",
            reps,
        )
        sampling_params.routed_experts_prompt_start = 0

    # Apply stop_conditions
    for key, value in request.get("stop_conditions", {}).items():
        if value is not None and hasattr(sampling_params, key):
            # Do not add stop key to sampling params - dynamo handles stop conditions directly
            if key == "stop":
                continue
            setattr(sampling_params, key, value)
        if (
            key == "stop_token_ids_hidden"
            and value is not None
            and hasattr(sampling_params, "stop_token_ids")
        ):
            existing = sampling_params.stop_token_ids or []
            sampling_params.stop_token_ids = list(set(existing).union(value))
        # Dynamo's StopConditions uses `max_thinking_tokens`; vLLM exposes the
        # same concept as `thinking_token_budget` on SamplingParams and
        # enforces it via the builtin thinking-budget logits processor.
        if key == "max_thinking_tokens" and value is not None:
            sampling_params.thinking_token_budget = value

    # Apply output_options (logprobs, prompt_logprobs, etc.)
    output_options = request.get("output_options", {}) or {}
    logprobs, prompt_logprobs = _shared_logprobs.parse_logprob_options(output_options)
    logprobs = -1 if logprobs == _FULL_VOCAB_LOGPROBS_SENTINEL else logprobs
    prompt_logprobs = (
        -1 if prompt_logprobs == _FULL_VOCAB_LOGPROBS_SENTINEL else prompt_logprobs
    )
    # Explicit `logprob_token_ids` replace vLLM's natural top-k selection, so the
    # requested width no longer applies. vLLM's own OpenAI adapters null `logprobs`
    # in this case and let `num_logprobs` derive the width from the id list; mirror
    # that here, otherwise `SamplingParams.verify()` rejects the pair unless the
    # caller happens to set `top_logprobs == len(logprob_token_ids)`.
    if getattr(sampling_params, "logprob_token_ids", None):
        sampling_params.logprobs = None
    elif logprobs is not None:
        sampling_params.logprobs = logprobs
    if prompt_logprobs is not None:
        sampling_params.prompt_logprobs = prompt_logprobs
        explicit_cache_setting = sampling_options.get(
            "skip_reading_prefix_cache",
            (
                extra_args.get("skip_reading_prefix_cache")
                if isinstance(extra_args, dict)
                else None
            ),
        )
        sampling_params.skip_reading_prefix_cache = (
            True if explicit_cache_setting is None else explicit_cache_setting
        )

    # skip_special_tokens is intentionally NOT forwarded to vLLM here: this path
    # forces detokenize=False (below), so vLLM never detokenizes and ignores it.
    # Dynamo detokenizes in the Rust backend, which reads skip_special_tokens
    # directly from the request output_options (lib/frontend/preprocessor/src/backend.rs).

    # Legacy completions use SamplingParams defaults; chat and Responses use
    # the remaining context when the model has no generation limit.
    provided_max_tokens = request.get("stop_conditions", {}).get("max_tokens", None)
    if provided_max_tokens is not None:
        # Clamp before validation so an oversized budget is capped, not rejected.
        provided_max_tokens = cap_output_tokens(provided_max_tokens, max_output_tokens)
    token_ids = request.get("token_ids", [])
    input_length = len(token_ids)
    if model_max_len is not None:
        # vLLM caps prompt + output but rejects output alone above the model length.
        if provided_max_tokens is not None and provided_max_tokens > model_max_len:
            raise InvalidArgument(
                f"max_tokens={provided_max_tokens} cannot be greater than "
                f"max_model_len={model_max_len}. Please request fewer output tokens."
            )
        use_sampling_default = (
            isinstance(extra_args, dict)
            and extra_args.get("request_type") == "completions"
            and not (enable_rl and _is_token_in_request(request))
        )
        max_tokens = (
            sampling_params.max_tokens if use_sampling_default else provided_max_tokens
        )
        if (
            not use_sampling_default
            or max_tokens is not None
            or max_output_tokens is not None
        ):
            sampling_params.max_tokens = get_max_tokens(
                max_model_len=model_max_len,
                max_tokens=max_tokens,
                input_length=input_length,
                default_sampling_params=default_sampling_params,
                override_max_tokens=max_output_tokens,
            )
    sampling_params.max_tokens = cap_output_tokens(
        sampling_params.max_tokens, max_output_tokens, sampling_params.min_tokens
    )

    # Dynamo's internal token path consumes disjoint token deltas. This mirrors
    # the SGLang integration and lets vLLM's stream_interval gate reduce backend
    # bridge pressure before chunks cross into Dynamo.
    sampling_params.detokenize = False
    sampling_params.output_kind = _DELTA_REQUEST_OUTPUT_KIND

    # setattr skips __post_init__ (temperature clamp, _verify_args, greedy reset),
    # and vLLM validates before the process_inputs clone reruns it.
    sampling_params.__post_init__()
    return sampling_params


def _update_kv_transfer_params(
    sampling_params: SamplingParams,
    kv_transfer_params: Mapping[str, Any],
) -> None:
    """Set connector-owned vLLM KV transfer parameters."""
    extra_args = (
        dict(sampling_params.extra_args)
        if isinstance(sampling_params.extra_args, dict)
        else {}
    )
    extra_args[_KV_TRANSFER_PARAMS_EXTRA_ARGS_KEY] = dict(kv_transfer_params)
    sampling_params.extra_args = extra_args


def _build_vllm_kv_hints(request: Mapping[str, Any]) -> KvHintsEnvelope | None:
    """Convert Dynamo's typed KV hint message to vLLM's envelope type."""
    raw_envelope = request.get("kv_hint")
    if raw_envelope is None:
        return None
    if not isinstance(raw_envelope, Mapping):
        raise ValueError("kv_hint must be an object")

    raw_actions = raw_envelope.get("actions")
    if not isinstance(raw_actions, list):
        raise ValueError("kv_hint.actions must be a list")
    actions = []
    for raw_action in raw_actions:
        if not isinstance(raw_action, Mapping):
            raise ValueError("each kv_hint action must be an object")
        payload = raw_action.get("payload")
        if not isinstance(payload, Mapping):
            raise ValueError("kv_hint action payload must be an object")
        actions.append(
            KvHintAction(
                action_id=str(raw_action["action_id"]),
                action_type=str(raw_action["action_type"]),
                action_version=str(raw_action["action_version"]),
                payload=dict(payload),
            )
        )

    envelope = KvHintsEnvelope(
        protocol_version=str(raw_envelope["protocol_version"]),
        message_id=str(raw_envelope["message_id"]),
        actions=actions,
    )

    return envelope


@functools.lru_cache(maxsize=1)
def _response_format_type_adapter():
    # Optional SDK protocol imports must not run during lightweight discovery.
    from pydantic import TypeAdapter
    from vllm.entrypoints.generate.base.protocol import AnyResponseFormat

    return TypeAdapter(AnyResponseFormat)


def build_sampling_params_openai(
    request: Dict[str, Any],
    default_sampling_params: Dict[str, Any],
) -> SamplingParams:
    """
    Build SamplingParams from an OpenAI-compatible request format.

    Args:
        request: The OpenAI-style request dict with parameters like temperature, max_tokens, etc.
        default_sampling_params: Default sampling parameters to initialize with

    Returns:
        SamplingParams configured from the request
    """
    sampling_params = SamplingParams(**default_sampling_params)
    sampling_params.detokenize = True
    if sampling_params.structured_outputs is not None:
        # Native validation records backend selection on this per-request object.
        sampling_params.structured_outputs = replace(sampling_params.structured_outputs)

    response_format = request.get("response_format")
    if response_format is not None:
        # Text workers bypass the Rust response_format -> guided_decoding mapping.
        from pydantic import ValidationError
        from vllm.entrypoints.generate.base.protocol import (
            structured_outputs_from_response_format,
        )

        try:
            typed_format = _response_format_type_adapter().validate_python(
                response_format
            )
        except ValidationError as exc:
            raise InvalidArgument("Invalid response_format") from exc
        if typed_format.type == "json_schema" and (
            typed_format.json_schema is None
            or typed_format.json_schema.json_schema is None
        ):
            raise InvalidArgument("Invalid response_format")
        sampling_params.structured_outputs = structured_outputs_from_response_format(
            sampling_params.structured_outputs, typed_format
        )

    legacy = {
        key: value
        for key in ("json", "regex", "grammar", "choice")
        if (value := request.get(f"guided_{key}")) is not None
        and not (key == "choice" and value == [])
    }
    if "json" in legacy:
        # Match Rust get_guided_json: an explicit legacy schema wins response_format.
        legacy["json_object"] = None
    outputs = sampling_params.structured_outputs
    if legacy or outputs is not None:
        if (whitespace := request.get("guided_whitespace_pattern")) is not None:
            legacy["whitespace_pattern"] = whitespace
        if legacy:
            sampling_params.structured_outputs = (
                replace(outputs, **legacy)
                if outputs is not None
                else StructuredOutputsParams(**legacy)
            )
    if (
        sampling_params.structured_outputs is not None
        and sampling_params.structured_outputs.json is not None
    ):
        reject_nonprogressing_guided_json_ref_cycles(
            sampling_params.structured_outputs.json
        )

    # Map common OpenAI parameters to SamplingParams
    openai_mapping = {
        "n": "n",
        "temperature": "temperature",
        "top_p": "top_p",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "seed": "seed",
        "top_k": "top_k",
        "repetition_penalty": "repetition_penalty",
        "min_p": "min_p",
        "length_penalty": "length_penalty",
        "use_beam_search": "use_beam_search",
    }

    for req_key, param_key in openai_mapping.items():
        if req_key in request and request[req_key] is not None:
            if hasattr(sampling_params, param_key):
                setattr(sampling_params, param_key, request[req_key])

    # Handle max_tokens
    if "max_tokens" in request and request["max_tokens"] is not None:
        sampling_params.max_tokens = request["max_tokens"]

    # Handle stop sequences
    if "stop" in request and request["stop"] is not None:
        sampling_params.stop = request["stop"]

    # Handle ignore_eos (custom extension)
    if "ignore_eos" in request and request["ignore_eos"] is not None:
        sampling_params.ignore_eos = request["ignore_eos"]

    # Handle min_tokens (custom extension)
    if "min_tokens" in request and request["min_tokens"] is not None:
        sampling_params.min_tokens = request["min_tokens"]

    thinking_token_budget = resolve_thinking_token_budget(request)
    if thinking_token_budget is not None:
        sampling_params.thinking_token_budget = thinking_token_budget

    # Same setattr gap as in build_sampling_params.
    sampling_params.__post_init__()
    return sampling_params


def _engine_generate_reasoning_kwargs(
    reasoning_ended: bool | None,
    reasoning_parser_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    if reasoning_ended is None and reasoning_parser_kwargs is None:
        return {}
    return {
        "reasoning_ended": reasoning_ended,
        "reasoning_parser_kwargs": reasoning_parser_kwargs,
    }


def _request_reasoning_metadata(
    request: Mapping[str, Any],
) -> tuple[bool | None, dict[str, Any] | None]:
    reasoning_ended = request.get("reasoning_ended")
    reasoning_parser_kwargs = request.get("reasoning_parser_kwargs")

    extra_args = request.get("extra_args")
    if isinstance(extra_args, dict):
        if reasoning_ended is None:
            reasoning_ended = extra_args.get("reasoning_ended")
        if reasoning_parser_kwargs is None:
            reasoning_parser_kwargs = extra_args.get("reasoning_parser_kwargs")

    return reasoning_ended, reasoning_parser_kwargs


def apply_data_parallel_runtime_config(
    runtime_config: ModelRuntimeConfig, dp_range: tuple[int, int]
) -> None:
    runtime_config.data_parallel_start_rank = dp_range[0]
    runtime_config.data_parallel_size = dp_range[1]


def resolve_rl_weight_world_size(parallel_config: Any) -> int:
    if (
        parallel_config.data_parallel_size != 1
        or parallel_config.distributed_executor_backend == "external_launcher"
    ):
        raise ValueError(
            "Dynamo vLLM RL currently does not support data parallelism and external launcher"
        )
    return parallel_config.world_size


RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")


def _translate_vllm_client_errors(
    generator: AsyncIterator[ResponseT],
    request: dict[str, Any] | None = None,
    request_id: str = "",
) -> AsyncGenerator[ResponseT, None]:
    # Keep exception imports lazy for optional-SDK module discovery.
    from .errors import _translate_vllm_client_errors as translate

    return translate(generator, request, request_id)


def _as_exact_int(value: object) -> Optional[int]:
    """Return ``value`` as an int only if it represents an exact integer.

    Rejects bools and fractional numbers/strings. A bare ``int(value)`` would
    truncate ``1.5`` to ``1`` and coerce ``True`` to ``1``, silently scaling to a
    size the caller never requested.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


class _LoRAAdmissionStack(AsyncExitStack):
    """Own one invocation's pending admission independently of client IDs."""

    def __init__(self):
        super().__init__()
        self.admission_id = uuid.uuid4().hex


class BaseWorkerHandler(ABC, Generic[RequestT, ResponseT]):
    """
    Request handler for the generate and clear_kv_blocks endpoints.

    **Subclass contract for LoRA support**: Subclasses that support LoRA must
    define the following attributes:
    - `_served_model_name` (str): The model name served by this worker
    - `engine_args.model` (str): The base model path/name
    - `_lora_enabled()` (method): Returns bool indicating if LoRA is enabled

    These are required by `_resolve_lora_request()` and other LoRA methods.
    The concrete decode, prefill, and Omni handlers provide examples.
    """

    _benchmark_results: Optional[dict] = None
    max_output_tokens: int | None = None
    _scale_ep_in_progress: bool = False
    # get_ep_capacity single-flight state; see the comment at its call site.
    # run_in_executor hands back an asyncio Future, not a concurrent.futures one.
    _ep_capacity_inflight: Optional["asyncio.Future[dict]"] = None
    _ep_capacity_executor: Optional[ThreadPoolExecutor] = None

    def _validate_structural_tag_backend(self, sampling_params: SamplingParams) -> None:
        structured_outputs = sampling_params.structured_outputs
        if structured_outputs is None or not structured_outputs.structural_tag:
            return

        # The selected worker knows the effective backend, even when workers
        # serving the same model have different structured-output settings.
        backend = self.engine_client.vllm_config.structured_outputs_config.backend
        if not structural_tag_backend_compatible(
            structured_outputs.structural_tag, backend
        ):
            raise InvalidArgument(structural_tag_backend_error(backend))

    @property
    def loaded_loras(self) -> dict[str, LoRAInfo]:
        """Compatibility alias for LoRAState-backed adapter tracking."""
        return self._lora_state.loaded_loras

    @loaded_loras.setter
    def loaded_loras(self, value: dict[str, LoRAInfo]) -> None:
        self._lora_state.loaded_loras = value

    def __init__(
        self,
        runtime,
        config: Config,
        engine,
        default_sampling_params,
        model_max_len: int | None = None,
        model_config: ModelConfig | None = None,
        enable_multimodal: bool = False,
        generate_endpoint=None,
        use_vllm_tokenizer: bool = False,
        shutdown_event: asyncio.Event | None = None,
        enable_frontend_decoding: bool = False,
        encode_worker_client: Optional[Client] = None,
    ):
        self.runtime = runtime
        self.engine_client = engine
        self.default_sampling_params = default_sampling_params
        self.kv_publishers: list[KvEventPublisher] | None = None
        self.fpm_relays: list | None = None
        self.generate_endpoint = generate_endpoint
        self.config = config
        self.engine_monitor = VllmEngineMonitor(runtime, engine, shutdown_event)
        self.temp_dirs: list[tempfile.TemporaryDirectory] = []
        self.model_max_len = model_max_len
        self.model_config = model_config
        self.max_output_tokens = config.max_output_tokens
        if model_config is not None:
            generation_limit = explicit_generation_max_tokens(
                model_config, default_sampling_params
            )
            if generation_limit is not None:
                self.max_output_tokens = cap_output_tokens(
                    self.max_output_tokens, generation_limit
                )
        # Default names used by base _resolve_lora_request(); specialized
        # handlers can override these fields after super().__init__.
        self._served_model_name = config.served_model_name or config.model
        self._served_model_aliases = tuple(config.served_model_aliases or ())
        self.engine_args = config.engine_args
        self.artifact_router_profile = _configured_artifact_router_profile(
            config.artifact_router_profile
        )
        self._lora_state = LoRAState()
        self._runtime_lora_coordinator = RuntimeLoRACoordinator(self)
        runtime_lora_settings = self._runtime_lora_coordinator.settings
        self._lora_capacity = (
            runtime_lora_settings.max_registered_loras
            if runtime_lora_settings is not None
            else None
        )
        # Adapters known to have been handed to vLLM. Prefill registration is
        # metadata-only, but vLLM activates a prefill adapter lazily when an
        # inference request supplies its LoRARequest.
        self._engine_loaded_loras: set[str] = set()
        # Shared lock protecting capacity check and insertion into loaded_loras.
        # Per-adapter locks (via _get_lora_lock) serialize ops on the same adapter,
        # but concurrent loads of *different* adapters need a shared capacity guard
        # to prevent both bypassing the check before either inserts (atomicity).
        self._lora_capacity_guard = asyncio.Lock()
        self._paused: bool = False
        self._weight_version: Any = _modelexpress_startup_weight_version(config)

        embedding_loader = self.init_embedding_loader(config, encode_worker_client)

        # Aggregated partial encoder. The attribute is set here so cleanup() is
        # always safe; the encoder itself is loaded last in __init__ (it starts
        # the actor thread) — see _load_custom_encoder below for why.
        self._custom_encoder: Optional[AsyncVisionEncoder] = None
        self._custom_encoder_adapter: Optional[CustomEncoderAdapter] = None

        self.use_vllm_tokenizer = use_vllm_tokenizer

        self.dp_range = get_dp_range_for_worker(self.engine_client.vllm_config)
        self._pause_controller = VllmEnginePauseController(self.engine_client)
        self._pause_lock = asyncio.Lock()
        self._multimodal_request_processor = VllmMultimodalRequestProcessor(
            model=config.model_source_path,
            engine_client=engine,
            enable_multimodal=enable_multimodal,
            enable_frontend_decoding=enable_frontend_decoding,
            embedding_loader=embedding_loader,
            trust_remote_code=config.engine_args.trust_remote_code,
        )

        # Serialise concurrent scale_elastic_ep calls.  vLLM's elastic-EP
        # bootstrap creates a fresh TCPStore per scale operation and stores it
        # in engine_client._coord_store.  When two callers race through
        # _setup_elastic_ep_reconfig_bootstrap concurrently the first caller's
        # store gets garbage-collected before the new Ray actor has had a chance
        # to connect, causing a 300 s TCPStore timeout on the worker node.
        # One handler is created per worker process (worker_factory.py), so all
        # concurrent HTTP callers share this lock and only one scale operation
        # can mutate _coord_store at a time.
        self._scale_ep_lock = asyncio.Lock()
        self._scale_ep_in_progress = False
        # Created on first Ray-backed get_ep_capacity call so workers that never
        # serve elastic EP do not carry an idle thread.
        self._ep_capacity_inflight = None
        self._ep_capacity_executor = None

        # Initialize InputParamManager for text-in-text-out mode
        tokenizer = None
        if use_vllm_tokenizer and hasattr(engine, "tokenizer"):
            tokenizer = engine.tokenizer
        self.input_param_manager = InputParamManager(tokenizer)

        # Store shutdown event for graceful shutdown monitoring
        self.shutdown_event = shutdown_event
        # Request-plane RL method map served by rl_dispatch on
        # dyn://<namespace>.<component>.rl when --enable-rl / DYN_ENABLE_RL is set.
        rl_world_size = None
        if config.enable_rl:
            rl_world_size = resolve_rl_weight_world_size(
                engine.vllm_config.parallel_config
            )
        self.rl_route_registry = RLRouteRegistry(
            self.runtime,
            logger_=logger,
            world_size=rl_world_size,
        )
        if os.environ.get("DYNAMO_ARTIFACT_CONFIG"):
            self.runtime.register_engine_route(
                "artifact_operations", self.artifact_operation_status
            )

        # Load the custom encoder last. If a later init step raised, executor
        # GC would eventually reap the idle actor thread — but only once the
        # exception's traceback stops pinning `self` (unbounded while the
        # failure is handled upstream), and GC never runs backend.close() or
        # frees the encoder's GPU memory in the meantime. Ordering the encoder
        # after all other fallible setup removes that window by construction.
        self._load_custom_encoder(config)

    @functools.cached_property
    def _lora_enabled(self) -> bool:
        """Conservative default for handlers that don't override LoRA policy.

        LoRA is considered enabled only when the engine args flag is set and a
        LoRA manager is available.
        """
        enable_lora = bool(getattr(self.engine_args, "enable_lora", False))
        return enable_lora and (get_lora_manager() is not None)

    def _load_custom_encoder(self, config: Config) -> None:
        """Import, instantiate, and load the --custom-encoder-class encoder."""
        custom_encoder_class = config.custom_encoder_class
        if not custom_encoder_class:
            return
        module_path, _, class_name = custom_encoder_class.rpartition(".")
        backend_cls = getattr(importlib.import_module(module_path), class_name)
        if not (
            isinstance(backend_cls, type)
            and issubclass(backend_cls, VisionEncoderBackend)
        ):
            raise TypeError(
                f"--custom-encoder-class {custom_encoder_class!r} must resolve to a "
                f"VisionEncoderBackend subclass, got {backend_cls!r}."
            )
        # The author writes the VisionEncoderBackend; Dynamo wraps it in the
        # AsyncVisionEncoder glue, which owns the preprocess pool and
        # ThreadedMicroBatcher actor thread. load() runs backend.build() there
        # (the backend picks its own device) and cleans that thread up on failure.
        backend = backend_cls()
        adapter = create_custom_encoder_adapter(
            backend,
            self.model_config,
            config.engine_args,
        )
        encoder = AsyncVisionEncoder(backend)
        encoder.load(config.model_source_path)
        # Assign only after a successful load so a failed load (which already shut
        # its own thread down) leaves _custom_encoder None.
        self._custom_encoder = encoder
        self._custom_encoder_adapter = adapter
        logger.info(
            "Loaded CustomEncoder %s from %s with %s",
            custom_encoder_class,
            config.model_source_path,
            type(adapter).__name__,
        )

    def _shutdown_worker(self) -> NoReturn:
        logger.warning("Initiating Dynamo Runtime shutdown.")
        self.runtime.shutdown()
        os._exit(1)

    def _shutdown_on_engine_dead(self, e: EngineDeadError) -> NoReturn:
        logger.error(f"vLLM EngineDeadError: {e}")
        self._shutdown_worker()

    def init_embedding_loader(
        self, config: Config, encode_worker_client: Optional[Client] = None
    ) -> Optional[MultiModalEmbeddingLoader]:
        """Initialize the embedding loader with the given encode worker client."""
        # Without encode worker, the embedding will be generated internally by vLLM.
        if encode_worker_client is None:
            return None
        logger.warning(
            "Separate multimodal encode-worker routing only applies to image "
            "inputs, including URL-backed and frontend-decoded images. Video "
            "inputs are processed on the prefill/PD worker instead."
        )
        # Embedding loader consist of two main components:
        # 1) An remote encode worker client and matching embedding receiver,
        #    which can request remote encode and handle the transfer of embeddings
        #    from the encode worker to this prefill worker.
        # 2) A local embedding cache manager, which can store previously fetched embeddings
        #    and used to determine whether remote encode is necessary for a given mm data.
        self.encode_worker_client = encode_worker_client
        if config.embedding_transfer_mode == EmbeddingTransferMode.LOCAL:
            self.embedding_receiver = LocalEmbeddingReceiver()  # type: ignore
        elif config.embedding_transfer_mode == EmbeddingTransferMode.NIXL_WRITE:
            self.embedding_receiver = NixlWriteEmbeddingReceiver()  # type: ignore
        elif config.embedding_transfer_mode == EmbeddingTransferMode.NIXL_READ:
            # [gluo FIXME] can't use pre-registered tensor as NIXL requires descriptors
            # to be at matching size, need to overwrite nixl connect library
            self.embedding_receiver = NixlReadEmbeddingReceiver(max_items=0)  # type: ignore
        else:
            raise ValueError(
                f"Invalid embedding transfer mode: {config.embedding_transfer_mode}"
            )
        # [gluo FIXME/NOTE] This embedding cache manager is purely used for caching embedding
        # results from encode worker, but 'config.multimodal_embedding_cache_capacity_gb' is
        # also used to configure the DynamoMultimodalEmbeddingCacheConnector within the vLLM.
        # This results in duplication of memory and ideally we should have single cache manager
        # which can be used by vLLM internal and here. Then we can explore asynchrous embedding
        # transfer as we can process and block until the embedding is actually used within vLLM.
        self.embedding_cache_manager: MultimodalEmbeddingCacheManager | None = None
        if config.multimodal_embedding_cache_capacity_gb > 0:
            capacity_bytes = int(
                config.multimodal_embedding_cache_capacity_gb * 1024**3
            )
            self.embedding_cache_manager = MultimodalEmbeddingCacheManager(
                capacity_bytes
            )
        return MultiModalEmbeddingLoader(
            encode_worker_client=self.encode_worker_client,  # type: ignore
            receiver=self.embedding_receiver,
            embedding_cache_manager=self.embedding_cache_manager,
        )

    async def sleep(self, body: dict) -> dict:
        """Sleep the engine to release GPU memory and unregister from discovery.

        Args:
            body: Dict with optional 'level' key (1=weights only, 2=weights+buffers, 3=everything)

        Order of operations:
        1. Unregister from discovery - stop accepting new requests
        2. Abort and drain in-flight requests
        3. Sleep engine - safe once generation has stopped
        """
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        level = body.get("level", 1)
        async with self._pause_lock:
            if self._pause_controller.is_paused:
                return {
                    "status": "ok",
                    "message": "Engine already sleeping",
                }
            if self._pause_controller.needs_resume_recovery:
                return {
                    "status": "error",
                    "message": "wake_up required before retrying sleep",
                }

            unregistered = False
            try:
                # Step 1: Unregister endpoint instance before memory transitions.
                if self.generate_endpoint is not None:
                    await self.generate_endpoint.unregister_endpoint_instance()
                    unregistered = True
                    logger.info(
                        "[Sleep] Unregistered endpoint from discovery - worker removed from routing pool"
                    )

                # Step 2: Abort in-flight requests and wait for them to drain so
                # generation is fully paused before unmapping memory.
                if not await self._pause_controller.pause(level):
                    return {
                        "status": "ok",
                        "message": "Engine already sleeping",
                    }

                return {
                    "status": "ok",
                    "message": f"Engine slept (level={level})",
                }
            except Exception as e:
                logger.error(f"Failed to sleep engine: {e}")
                # If pause rolled back cleanly the engine is serving-safe again,
                # but discovery still shows us unregistered and wake_up will
                # early-return. Re-register so the worker rejoins the routing pool.
                if (
                    unregistered
                    and not self._pause_controller.is_paused
                    and not self._pause_controller.needs_resume_recovery
                    and self.generate_endpoint is not None
                ):
                    try:
                        await self.generate_endpoint.register_endpoint_instance()
                        logger.info(
                            "[Sleep] Re-registered endpoint after failed sleep rollback"
                        )
                    except Exception as reg_err:
                        logger.error(
                            f"Failed to re-register endpoint after sleep failure: {reg_err}"
                        )
                return {"status": "error", "message": str(e)}

    async def scale_elastic_ep(self, body: dict) -> dict:
        """Scale the elastic expert-parallelism data-parallel size live.

        Args:
            body: Dict with required 'new_data_parallel_size' key (int).
                Example::

                    {"new_data_parallel_size": 4}

        The vLLM Ray DP backend will spin up / tear down DP workers on the GPUs
        already reserved by the pod, then hot-swap the expert routing table.
        No pod restart is needed.
        """
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        raw_dp_size = body.get("new_data_parallel_size")
        if raw_dp_size is None:
            return {
                "status": "error",
                "message": "Missing required field: new_data_parallel_size",
            }
        new_dp_size = _as_exact_int(raw_dp_size)
        if new_dp_size is None:
            return {
                "status": "error",
                "message": f"new_data_parallel_size must be an integer, got: {raw_dp_size!r}",
            }
        if new_dp_size < 1:
            return {
                "status": "error",
                "message": f"new_data_parallel_size must be >= 1, got: {new_dp_size}",
            }
        parallel_config = self.engine_client.vllm_config.parallel_config
        # Capability gate: control/scale_elastic_ep is registered on every vLLM
        # worker, but elastic EP only works with the Ray DP backend and the
        # feature enabled. On a worker without it, vLLM's scale_elastic_ep raises
        # NotImplementedError / a Ray-backend assertion, which the fail-fast grow
        # handler below would turn into a needless restart of a healthy worker.
        # Reject unsupported configs here, before the engine is touched.
        if not getattr(parallel_config, "enable_elastic_ep", False) or (
            getattr(parallel_config, "data_parallel_backend", "mp") != "ray"
        ):
            return {
                "status": "error",
                "message": (
                    "elastic EP scaling is not enabled on this worker; it requires "
                    "enable_elastic_ep=true and data_parallel_backend=ray"
                ),
            }
        tp_size = parallel_config.tensor_parallel_size
        # Elastic EP sizes the EP world as data_parallel_size * tensor_parallel_size
        # (elastic_execute.py), excluding PCP, and vLLM rejects PCP>1 with DP>1 -- so a
        # PCP>1 engine only runs at DP=1 where a scale is a no-op. Reject it; default 1
        # on engines that predate PCP.
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        if pcp_size > 1:
            return {
                "status": "error",
                "message": (
                    "elastic EP scaling is not supported when "
                    f"prefill_context_parallel_size > 1 (got {pcp_size}); vLLM sizes the "
                    "EP world as data_parallel_size * tensor_parallel_size and does not "
                    "support prefill-context parallelism alongside data parallelism"
                ),
            }
        # Reject a target that collapses the EP world (tensor_parallel_size *
        # data_parallel_size) to a single rank -- EPLB needs more than one EP rank.
        if tp_size * new_dp_size <= 1:
            return {
                "status": "error",
                "message": (
                    "tensor_parallel_size * new_data_parallel_size must be > 1 when "
                    f"elastic EP/ePLB is enabled, but got tensor_parallel_size={tp_size}, "
                    f"new_data_parallel_size={new_dp_size}"
                ),
            }

        logger.info(f"[ElasticEP] Scaling to new_data_parallel_size={new_dp_size}")

        # Early-reject if another scale is already in progress rather than
        # queuing behind it: a queued caller would garbage-collect the first
        # caller's TCPStore before its Ray actor connects, causing a 300 s
        # timeout on the worker node.
        async with self._scale_ep_lock:
            if self._scale_ep_in_progress:
                msg = (
                    "A scale_elastic_ep operation is already in progress; "
                    f"rejecting concurrent request for new_data_parallel_size={new_dp_size}"
                )
                logger.warning("[ElasticEP] %s", msg)
                return {"status": "error", "message": msg}
            self._scale_ep_in_progress = True

        try:
            try:
                await self.engine_client.scale_elastic_ep(new_dp_size)
            except EngineDeadError as dead_err:
                # Engine died mid-grow. Restart it the same way every other engine
                # path here does, so it comes back clean and re-registers.
                logger.error(
                    "[ElasticEP] Engine died during scale to dp=%s: %s",
                    new_dp_size,
                    dead_err,
                )
                self._shutdown_on_engine_dead(dead_err)  # NoReturn: restarts worker
            except Exception as grow_err:
                # Fail fast: vLLM does no rollback or cleanup on a failed scale (its
                # _scale_up_elastic_ep has no except and its /scale_elastic_ep
                # endpoint just returns 500), so a failed grow leaves the engine
                # partial/wedged with no safe way to recover in process. Restart the
                # worker so it comes back clean, rather than fake a recovery that
                # nothing acts on.
                logger.error(
                    "[ElasticEP] Scaling to dp=%s failed: %s. vLLM does not roll "
                    "back a failed scale; restarting the worker to recover a clean "
                    "state.",
                    new_dp_size,
                    grow_err,
                )
                self._shutdown_worker()  # NoReturn: runtime.shutdown() + os._exit(1)

            logger.info(f"[ElasticEP] Scaling to dp={new_dp_size} complete")
            return {
                "status": "ok",
                "message": f"Scaled to data_parallel_size={new_dp_size}",
                "new_data_parallel_size": new_dp_size,
            }
        except Exception as e:
            logger.error(f"[ElasticEP] Scaling failed: {e}")
            return {"status": "error", "message": str(e)}
        finally:
            async with self._scale_ep_lock:
                self._scale_ep_in_progress = False

    async def get_ep_capacity(self, body: dict) -> dict:
        """Read-only elastic-EP capacity: current dp/tp and the idle GPUs to grow into.

        The reconciler that drives ``scale_elastic_ep`` calls this to decide whether a
        scale-up can actually place another rank. That decision is *per node*, not
        cluster-wide: vLLM's add_dp_placement_groups (v1/engine/utils.py) creates one
        STRICT_PACK placement group per new data-parallel rank, so a rank's
        ``tensor_parallel_size`` GPUs must all be idle on a single node. Each entry of
        ``nodes`` therefore carries its own ``available_gpus``, and a caller should
        grow only while some node satisfies ``available_gpus >= tensor_parallel_size``
        (elastic EP forbids pipeline parallelism and scale_elastic_ep above rejects
        prefill-context parallelism, so tensor_parallel_size is the full rank world
        size here). Top-level ``available_gpus`` is the cluster-wide total and can be
        fragmented across nodes -- it is reported for observability, not as a
        placement predicate. The per-node entries are deliberately anonymous: how many
        GPUs are free where is a capacity question, but *which* host they sit on is a
        cluster-topology detail this endpoint has no reason to publish.

        ``data_parallel_size`` is the live size, not the launch-time one: vLLM's
        AsyncLLM.scale_elastic_ep writes the new size back onto this same
        ``parallel_config`` object once a scale completes, so a caller polling this
        endpoint observes the post-scale value.

        The Ray reads are single-flight: callers that arrive while a snapshot is
        already in progress join that one rather than starting another, so
        overlapping polls observe the same GPU numbers and cost one GCS query.

        The response shape is backend-agnostic: ``data_parallel_size``,
        ``tensor_parallel_size``, ``data_parallel_backend`` and
        ``data_parallel_external_lb`` always come from the engine config. The GPU
        totals are Ray-specific -- the ``mp`` DP backend runs the ranks as local
        subprocesses with no Ray cluster to query, so its GPU fields are ``None`` and a
        caller must source capacity another way. Same for the external-LB seam, whose
        one-pod-per-rank capacity lives outside the engine.
        """
        parallel_config = self.engine_client.vllm_config.parallel_config
        # ParallelConfig.data_parallel_backend is "mp" (default) or "ray"; external LB
        # is an orthogonal flag, so report both rather than collapsing them into one.
        backend = parallel_config.data_parallel_backend

        result: dict = {
            "status": "ok",
            "data_parallel_size": parallel_config.data_parallel_size,
            "tensor_parallel_size": parallel_config.tensor_parallel_size,
            "data_parallel_backend": backend,
            "data_parallel_external_lb": parallel_config.data_parallel_external_lb,
            "total_gpus": None,
            "available_gpus": None,
            "used_gpus": None,
            "nodes": None,
        }

        # GPU capacity is backend-specific. Only the Ray DP backend has a cluster to
        # query -- report dp/tp only for anything else and leave the GPU fields null.
        if backend != "ray":
            return result

        # Ray DP backend: per-node GPU totals from ray.nodes(), per-node idle counts
        # from available_resources_per_node(), and the cluster-wide idle count from
        # ray.available_resources(). available_resources_per_node lives under
        # ray._private.state because Ray exposes no public per-node availability API;
        # vLLM's own add_dp_placement_groups imports it from exactly there. Imported
        # lazily so ray is not required at module load in non-elastic-EP deployments.
        try:
            import ray
            from ray._private.state import available_resources_per_node
            from ray.exceptions import RayError
        except ImportError as e:
            logger.warning("[ElasticEP] ray is not importable: %s", e)
            result["status"] = "error"
            result["message"] = f"GPU capacity query failed: {e}"
            return result

        def _snapshot() -> dict:
            """Take all three GCS readings. Runs off the event loop -- see below."""
            idle_by_node_id = available_resources_per_node()
            total_gpus = 0.0
            nodes = []
            for node in ray.nodes():
                if not node.get("Alive", False):
                    continue
                node_gpus = float(node.get("Resources", {}).get("GPU", 0.0))
                total_gpus += node_gpus
                # Ray drops a resource from the availability map once it is fully
                # consumed, so a missing GPU key means zero idle GPUs on that node.
                node_idle = idle_by_node_id.get(node.get("NodeID"), {})
                nodes.append(
                    {
                        "total_gpus": node_gpus,
                        "available_gpus": float(node_idle.get("GPU", 0.0)),
                    }
                )
            available_gpus = float(ray.available_resources().get("GPU", 0.0))
            return {
                "total_gpus": total_gpus,
                "available_gpus": available_gpus,
                "used_gpus": total_gpus - available_gpus,
                "nodes": nodes,
            }

        # ray.nodes(), available_resources_per_node() and ray.available_resources()
        # are blocking gRPC round-trips to the Ray GCS. Running them inline would
        # park this worker's event loop for the duration, stalling token generation
        # and every other control route -- and the reconciler polls this endpoint, so
        # a degraded GCS would do it repeatedly. Off-load to a thread and bound the
        # wait.
        #
        # The timeout frees the caller, not the thread: asyncio cannot interrupt a
        # blocking C call, so a timed-out snapshot keeps running. Two things keep
        # that from turning into unbounded thread growth under a degraded GCS, where
        # every poll would otherwise strand another thread:
        #
        #   1. Single-flight -- a poll that finds a snapshot already in flight waits
        #      on that one instead of starting another, capping outstanding GCS work
        #      at one query no matter how often the endpoint is polled.
        #   2. A dedicated single-worker executor -- stuck queries can never occupy
        #      asyncio's shared default executor, so they cannot starve unrelated
        #      to_thread work elsewhere in this process.
        #
        # Check-and-set below needs no lock: there is no await between the read and
        # the assignment, and handlers run on one event loop thread.
        inflight = self._ep_capacity_inflight
        if inflight is None or inflight.done():
            if self._ep_capacity_executor is None:
                self._ep_capacity_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="ep-capacity"
                )
            inflight = asyncio.get_running_loop().run_in_executor(
                self._ep_capacity_executor, _snapshot
            )
            inflight.add_done_callback(_discard_orphan_result)
            self._ep_capacity_inflight = inflight

        try:
            # shield: this caller timing out must not cancel the shared snapshot out
            # from under any other caller awaiting the same one.
            snapshot: dict = await asyncio.wait_for(
                asyncio.shield(inflight), timeout=_EP_CAPACITY_RAY_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            logger.warning(
                "[ElasticEP] capacity query timed out after %ss",
                _EP_CAPACITY_RAY_TIMEOUT_S,
            )
            msg = f"GPU capacity query timed out after {_EP_CAPACITY_RAY_TIMEOUT_S}s"
            result["status"] = "error"
            result["message"] = msg
            return result
        except RayError as e:
            # A degraded Ray cluster is the one failure this endpoint can report in
            # band -- dp/tp are already populated and still useful to the caller.
            # Anything else (schema or programming errors) propagates.
            logger.warning("[ElasticEP] capacity query failed: %s", e)
            result["status"] = "error"
            result["message"] = f"GPU capacity query failed: {e}"
            return result

        result.update(snapshot)
        return result

    async def wake_up(self, body: dict) -> dict:
        """Wake the engine to restore GPU memory and re-register to discovery.

        Args:
            body: Optional dict with "tags" to request a partial wake.

        Order of operations:
        1. Wake engine - restore GPU memory
        2. Re-register endpoint instance - allow frontend to route requests here again
        """
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        tags = body.get("tags")
        async with self._pause_lock:
            needs_recovery = self._pause_controller.needs_resume_recovery
            if not self._pause_controller.is_paused and not needs_recovery:
                return {"status": "ok", "message": "Engine already awake"}

            try:
                # Step 1: Wake engine first - must be ready before accepting requests
                await self._pause_controller.resume(tags)
                if self.generate_endpoint is not None:
                    await self.generate_endpoint.register_endpoint_instance()
                    logger.info(
                        "[Wake] Re-registered endpoint to discovery - worker added back to routing pool"
                    )
                self._pause_controller.mark_resumed()

                return {
                    "status": "ok",
                    "message": "Engine woke",
                }
            except Exception as e:
                logger.error(f"Failed to wake up engine: {e}")
                return {"status": "error", "message": str(e)}

    async def start_profile(self, body: dict) -> dict:
        """Start profiling on the engine.

        Args:
            body: Dict with profiling parameters. Supported keys:
                - profile_prefix (str|None): Optional prefix for profile output files.
        """
        profile_prefix = body.get("profile_prefix")
        try:
            await self.engine_client.start_profile(profile_prefix=profile_prefix)
            return {"status": "ok", "message": "Profiling started"}
        except Exception as e:
            logger.error(f"Failed to start profiling: {e}")
            return {"status": "error", "message": str(e)}

    async def stop_profile(self, body: dict) -> dict:
        """Stop profiling on the engine.

        Args:
            body: Unused, but required for handler signature.
        """
        try:
            await self.engine_client.stop_profile()
            return {"status": "ok", "message": "Profiling stopped"}
        except Exception as e:
            logger.error(f"Failed to stop profiling: {e}")
            return {"status": "error", "message": str(e)}

    async def rl_dispatch(self, request=None):
        """Request-plane dispatcher for the worker's ``rl`` endpoint."""
        async for response in self.rl_route_registry.dispatch_stream(request):
            yield response

    async def artifact_operation_status(self, body: dict) -> dict:
        """Read receipts on the worker's trusted administrative plane."""
        from dynamo.artifacts.runtime import configured_artifact_runtime

        authority = configured_artifact_runtime()
        if authority is None or not isinstance(body, dict):
            return {"status": "error", "message": "artifact authority unavailable"}
        operation_id = body.get("operation_id")
        if not isinstance(operation_id, str) or len(operation_id) > 128:
            return {"status": "error", "message": "invalid operation identifier"}
        try:
            return await asyncio.to_thread(authority.status, operation_id)
        except KeyError:
            return {"status": "error", "message": "operation not found"}
        except sqlite3.Error as exc:
            logger.warning(
                "Artifact operation status unavailable (%s)", type(exc).__name__
            )
            return {"status": "error", "message": "artifact status unavailable"}

    async def liveness_probe(self, body: dict) -> dict:
        """Engine event-loop liveness probe."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        try:
            if hasattr(self.engine_client, "check_health"):
                await self.engine_client.check_health()
            else:
                await self.engine_client.collective_rpc("liveness_probe", kwargs={})
            return {"status": "ok", "alive": True}
        except EngineDeadError as e:
            self._shutdown_on_engine_dead(e)
        except Exception as e:
            logger.warning(f"[RL] liveness_probe failed: {e}")
            return {"status": "error", "alive": False, "message": str(e)}

    async def pause_generation(self, body: dict) -> dict:
        """Pause generation before a weight update."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        mode = body.get("mode", "keep")
        clear_cache = bool(body.get("clear_cache", False))
        if mode not in ("keep", "wait", "abort"):
            return {
                "status": "error",
                "message": f"Invalid mode '{mode}'; expected keep|wait|abort",
            }
        async with self._pause_lock:
            active_loras = sorted(self._lora_state.active_requests)
            if mode == "keep" and active_loras:
                return {
                    "status": "error",
                    "message": (
                        "Cannot pause generation in keep mode with active LoRA requests: "
                        + ", ".join(active_loras)
                    ),
                }
            try:
                try:
                    await self.engine_client.pause_generation(
                        mode=mode, clear_cache=clear_cache
                    )
                except TypeError:
                    await self.engine_client.pause_generation()
                    if clear_cache:
                        await self.engine_client.reset_prefix_cache()
                self._paused = True
                logger.info(
                    f"[RL] Engine paused (mode={mode}, clear_cache={clear_cache})"
                )
                return {
                    "status": "ok",
                    "message": "Engine paused",
                    "mode": mode,
                    "clear_cache": clear_cache,
                }
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] Failed to pause: {e}")
                return {"status": "error", "message": str(e)}

    async def resume_generation(self, body: dict) -> dict:
        """Resume generation after a weight update."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        # Serialize pause / resume / weight-update so a concurrent resume cannot
        # re-enable generation while an update's collective_rpc is still
        # mutating weights (dynamo-ops).
        async with self._pause_lock:
            try:
                await self.engine_client.resume_generation()
                self._paused = False
                logger.info("[RL] Engine resumed")
                return {"status": "ok", "message": "Engine resumed"}
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] Failed to resume: {e}")
                return {"status": "error", "message": str(e)}

    async def flush_cache(self, body: dict) -> dict:
        """Invalidate prefix / KV cache."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        # Serialize under _pause_lock so a flush cannot race with a locked
        # weight-update / pause / resume mutating engine cache state.
        async with self._pause_lock:
            try:
                await self.engine_client.reset_prefix_cache()
                logger.debug("[RL] Prefix cache flushed")
                return {"status": "ok", "message": "Cache flushed"}
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] Failed to flush cache: {e}")
                return {"status": "error", "message": str(e)}

    async def abort_request(self, body: dict) -> dict:
        """Abort a single in-flight request by request_id."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        request_id = body.get("request_id")
        if not request_id:
            return {"status": "error", "message": "Missing 'request_id' in body"}
        try:
            await self.engine_client.abort(request_id)
            logger.debug(f"[RL] Aborted request {request_id}")
            return {"status": "ok", "request_id": request_id}
        except EngineDeadError as e:
            self._shutdown_on_engine_dead(e)
        except Exception as e:
            logger.error(f"[RL] Failed to abort request {request_id}: {e}")
            return {"status": "error", "message": str(e)}

    async def get_weight_version(self, body: dict) -> dict:
        """Report the worker's current declared weight-version state."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        version = self._weight_version
        is_declared = version is not _WEIGHT_VERSION_UNDECLARED
        return {
            "status": "ok",
            "version": version if is_declared else None,
            "version_declared": is_declared,
        }

    async def set_weight_version(self, body: dict) -> dict:
        """Validate and declare a weight version for subsequent requests."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        if "weight_version" not in body:
            return {"status": "error", "message": "Missing 'weight_version' in body"}
        version = body["weight_version"]
        self._weight_version = version
        logger.info("[RL] Weight version declared")
        return {"status": "ok", "version": version}

    async def update_weights_from_disk(self, body: dict) -> dict:
        """Load weights from a shared filesystem checkpoint."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        # Hold _pause_lock across the paused-state check and the weight RPC so a
        # concurrent resume cannot re-enable generation mid-update (dynamo-ops).
        async with self._pause_lock:
            if not getattr(self, "_paused", False):
                return {
                    "status": "error",
                    "message": (
                        "Worker must be paused via pause_generation() before "
                        "updating weights. Call pause_generation() first, then "
                        "update, then resume_generation()."
                    ),
                }
            path = body.get("model_path")
            if not path:
                return {"status": "error", "message": "Missing 'model_path' in body"}
            version = body.get("weight_version", "unknown")
            rpc = body.get("engine_rpc", "reload_weights")
            kwargs = (
                {"weights_path": path}
                if rpc == "reload_weights"
                else {"weight_path": path}
            )
            try:
                await self.engine_client.collective_rpc(rpc, kwargs=kwargs)
                # Weights changed: any prefix/KV cache computed under the old
                # weights is now stale and must not be reused. Invalidate it
                # while still holding _pause_lock (generation is paused).
                await self.engine_client.reset_prefix_cache()
                if "weight_version" in body:
                    self._weight_version = version
                logger.info(
                    f"[RL] Weights loaded from {path} (version={version}, rpc={rpc})"
                )
                return {
                    "status": "ok",
                    "version": version,
                    "version_declared": "weight_version" in body,
                }
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] update_weights_from_disk failed: {e}")
                return {"status": "error", "message": str(e)}

    async def update_weights_from_distributed(self, body: dict) -> dict:
        """Receive weights via a distributed transport such as NCCL."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        allow_unpaused = body.get("allow_unpaused", False)
        reset_prefix_cache = body.get("reset_prefix_cache", True)
        if not isinstance(allow_unpaused, bool):
            return {
                "status": "error",
                "message": "'allow_unpaused' must be a boolean",
            }
        if not isinstance(reset_prefix_cache, bool):
            return {
                "status": "error",
                "message": "'reset_prefix_cache' must be a boolean",
            }
        if allow_unpaused and reset_prefix_cache:
            return {
                "status": "error",
                "message": (
                    "Unpaused weight updates cannot reset the prefix cache. "
                    "Set 'reset_prefix_cache' to false or pause generation first."
                ),
            }
        async with self._pause_lock:
            if not self._paused and not allow_unpaused:
                return {
                    "status": "error",
                    "message": (
                        "Worker must be paused via pause_generation() before "
                        "updating weights. Call pause_generation() first, then "
                        "update, then resume_generation()."
                    ),
                }
            version = body.get("weight_version", "unknown")
            rpc = body.get("engine_rpc", "update_weights_from_path")
            rpc_kwargs = {
                k: v
                for k, v in body.items()
                if k not in _DISTRIBUTED_WEIGHT_UPDATE_RESERVED_KEYS
            }
            try:
                await self.engine_client.collective_rpc(rpc, kwargs=rpc_kwargs)
                if reset_prefix_cache:
                    # Weights changed: stale prefix/KV cache must be invalidated
                    # before resume so it is not reused under the new weights.
                    await self.engine_client.reset_prefix_cache()
                if "weight_version" in body:
                    self._weight_version = version
                logger.info(
                    f"[RL] Weights received via distributed "
                    f"(version={version}, rpc={rpc})"
                )
                return {
                    "status": "ok",
                    "version": version,
                    "version_declared": "weight_version" in body,
                }
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] update_weights_from_distributed failed: {e}")
                return {"status": "error", "message": str(e)}

    async def update_weights_from_tensor(self, body: dict) -> dict:
        """Not implemented: in-process tensor transfer is not yet supported."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        return {
            "status": "error",
            "message": "update_weights_from_tensor is not implemented",
        }

    async def init_weights_update_group(self, body: dict) -> dict:
        """Initialize the distributed weight-update communication group."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        rpc = body.get("engine_rpc", "init_broadcaster")
        kwargs = {k: v for k, v in body.items() if k != "engine_rpc"}
        async with self._pause_lock:
            try:
                timeout_s = _rl_init_weights_timeout_s()
                rpc_task = asyncio.create_task(
                    self.engine_client.collective_rpc(rpc, kwargs=kwargs)
                )
                try:
                    done, _ = await asyncio.wait({rpc_task}, timeout=timeout_s)
                except asyncio.CancelledError:
                    rpc_task.cancel()
                    await asyncio.gather(rpc_task, return_exceptions=True)
                    raise
                if rpc_task not in done:
                    rpc_task.cancel()
                    await asyncio.gather(rpc_task, return_exceptions=True)
                    logger.error(
                        f"[RL] init_weights_update_group timed out after "
                        f"{timeout_s:.1f} seconds (rpc={rpc}); terminating the "
                        "worker because EngineCore may still be blocked"
                    )
                    self._shutdown_worker()

                await rpc_task
                logger.info(f"[RL] Weight update group initialized (rpc={rpc})")
                return {"status": "ok", "message": "Weight update group initialized"}
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] init_weights_update_group failed: {e}")
                return {"status": "error", "message": str(e)}

    async def destroy_weights_update_group(self, body: dict) -> dict:
        """Tear down the distributed weight-update communication group."""
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return {
                "status": "error",
                "message": "request body must be a JSON object",
            }
        rpc = body.get("engine_rpc", "destroy_broadcaster")
        kwargs = {k: v for k, v in body.items() if k != "engine_rpc"}
        async with self._pause_lock:
            try:
                await self.engine_client.collective_rpc(rpc, kwargs=kwargs)
                logger.info(f"[RL] Weight update group destroyed (rpc={rpc})")
                return {"status": "ok", "message": "Weight update group destroyed"}
            except EngineDeadError as e:
                self._shutdown_on_engine_dead(e)
            except Exception as e:
                logger.error(f"[RL] destroy_weights_update_group failed: {e}")
                return {"status": "error", "message": str(e)}

    @abstractmethod
    def generate(self, request: RequestT, context: Context) -> AsyncIterator[ResponseT]:
        raise NotImplementedError

    async def _monitor_abort(self, context, request_id, is_prefill):
        """
        Background task that monitors for context cancellation and shutdown.
        Aborts the request if either occurs. Raises EngineShutdown if shutdown was triggered.
        """
        wait_for = []
        try:
            # Build list of futures/tasks to wait for
            wait_for.append(context.async_killed_or_stopped())
            shutdown_task = None

            if self.shutdown_event:
                # Create task for shutdown monitoring and add to wait list
                shutdown_task = asyncio.create_task(self.shutdown_event.wait())
                wait_for.append(shutdown_task)

            # Wait for whichever happens first
            done, pending = await asyncio.wait(
                wait_for,
                return_when=asyncio.FIRST_COMPLETED,
            )

            # Cancel the pending task/future
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # Log intent before the abort — synchronous, no await, so it is
            # guaranteed to appear even if this task is concurrently cancelled
            # by _abort_monitor's cleanup.
            logger.debug(
                f"Aborting {'Prefill ' if is_prefill else ''}Request ID: {request_id}"
            )

            # Safe during an in-flight remote KV read: vLLM keeps the blocks
            # of a WAITING_FOR_REMOTE_KVS request until the connector reports
            # the receive done.
            # Shield the abort so a concurrent CancelledError from
            # _abort_monitor cleanup cannot interrupt it mid-flight.
            try:
                await asyncio.shield(self.engine_client.abort(request_id))
            except asyncio.CancelledError:
                logger.debug(
                    f"Abort shielded from cancellation for request "
                    f"{request_id}, continuing in background"
                )
            logger.debug(
                f"Aborted {'Prefill ' if is_prefill else ''}Request ID: {request_id}"
            )

            # Check which event triggered and raise EngineShutdown if shutdown
            if shutdown_task and shutdown_task in done:
                raise EngineShutdown("Engine was shut down during generation.")

        except asyncio.CancelledError:
            # Task was cancelled, normal cleanup if not aborted
            pass
        except EngineShutdown:
            raise
        except Exception as e:
            logger.error(f"Error in abort monitor for request {request_id}: {e}")
        finally:
            to_drain = []
            for task in wait_for:
                if not task.done():
                    task.cancel()
                    to_drain.append(task)
            # Avoid suspending with EngineShutdown in flight. The owner can
            # otherwise cancel this monitor and replace the pending exception.
            if to_drain:
                await asyncio.gather(*to_drain, return_exceptions=True)

    @asynccontextmanager
    async def _abort_monitor(self, context, request_id, is_prefill=False):
        """
        Context manager that creates and automatically cleans up an abort monitoring task.
        If shutdown event was triggered, raises EngineShutdown on exit.
        """
        task = asyncio.create_task(self._monitor_abort(context, request_id, is_prefill))
        try:
            yield task
        finally:
            # Clean up the abort monitoring task
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            else:
                # If the task completed, check if it raised EngineShutdown
                task.result()

    async def clear_kv_blocks(self, request=None):
        try:
            reset_successful = await self.engine_client.reset_prefix_cache(
                reset_connector=True
            )
            if reset_successful is False:
                yield {"status": "error", "message": "KV cache reset failed"}
                return
            yield {"status": "success", "message": "KV cache cleared"}
        except Exception as e:
            yield {"status": "error", "message": str(e)}

    async def get_perf_metrics(self, request=None):
        """Return self-benchmark FPM results, or an error dict if none."""
        result = getattr(self, "_benchmark_results", None)
        if result is None:
            yield {"status": "error", "message": "no benchmark data"}
        else:
            yield result

    def add_temp_dir(self, temp_dir: tempfile.TemporaryDirectory) -> None:
        """Add a temporary directory to be cleaned up later."""
        if temp_dir is not None:
            self.temp_dirs.append(temp_dir)

    def _to_local_dp_rank(self, dp_rank: int | None) -> int | None:
        """Convert global DP rank to local DP rank based on engine config."""
        if dp_rank is None:
            return None
        if dp_rank < self.dp_range[0] or dp_rank >= self.dp_range[0] + self.dp_range[1]:
            logger.warning(
                f"Received DP rank {dp_rank} is out of range [{self.dp_range[0]} - {self.dp_range[0] + self.dp_range[1]}), fallback to vLLM internal DP selection"
            )
            return None
        local_dp_rank = (dp_rank - self.dp_range[0]) % self.dp_range[1]
        logger.debug(
            f"Converted global DP rank {dp_rank} to local DP rank {local_dp_rank}"
        )
        return local_dp_rank

    def _resolve_lora_request(self, model_name: str | None) -> LoRARequest | None:
        """Return a LoRARequest for loaded adapters, or None for base model names.

        Raises InvalidArgument for unknown non-base names when LoRA is enabled.

        **Contract for subclasses**: This method requires the following attributes
        to be defined by subclasses:
        - `self._served_model_name` (str): The model name served by this worker
        - `self._served_model_aliases` (tuple[str, ...]): Additional served-model aliases that should resolve to the base model
        - `self.engine_args.model` (str): The base model path/name from engine args
        - `self._lora_enabled()` (method): Returns bool indicating if LoRA is enabled

        Subclasses that forget to define these will get AttributeError at runtime
        when this method is called. The concrete decode, prefill, and Omni handlers
        provide examples.
        """
        return self._lora_state.resolve_request(
            model_name,
            base_model_names=(
                self._served_model_name,
                self.engine_args.model,
                *self._served_model_aliases,
            ),
            lora_enabled=self._lora_enabled,
        )

    async def _resolve_or_ensure_lora_request(
        self,
        request: Mapping[str, Any],
        request_id: str,
        *,
        admission_id: str | None = None,
    ) -> tuple[LoRARequest | None, bool]:
        """Resolve explicit adapters or load a request-time adapter fail-closed."""
        coordinator = getattr(self, "_runtime_lora_coordinator", None)
        if coordinator is not None:
            runtime_request = await coordinator.ensure_from_request(
                request, request_id, admission_id=admission_id
            )
            if runtime_request is not None:
                return runtime_request, True

        routing = request.get("routing")
        routed_lora_name = (
            routing.get("lora_name") if isinstance(routing, Mapping) else None
        )
        return (
            self._resolve_lora_request(routed_lora_name or request.get("model")),
            False,
        )

    async def _prepare_lora_admission(
        self,
        request: Mapping[str, Any],
        request_id: str,
        context: Context | None = None,
    ) -> tuple[_LoRAAdmissionStack, LoRARequest | None, bool]:
        """Resolve a LoRA while already owning pending-admission cleanup."""
        admission_stack = _LoRAAdmissionStack()
        coordinator = getattr(self, "_runtime_lora_coordinator", None)
        if coordinator is None or not coordinator.enabled:
            lora_request, runtime_lora = await self._resolve_or_ensure_lora_request(
                request, request_id
            )
            return admission_stack, lora_request, runtime_lora

        await admission_stack.enter_async_context(
            coordinator.pending_admission_guard(admission_stack.admission_id)
        )
        try:
            if context is None:
                lora_request, runtime_lora = await self._resolve_or_ensure_lora_request(
                    request, request_id, admission_id=admission_stack.admission_id
                )
            else:
                lora_request, runtime_lora = await self._resolve_lora_until_stopped(
                    request, request_id, admission_stack.admission_id, context
                )
        except BaseException:
            await admission_stack.aclose()
            raise
        return admission_stack, lora_request, runtime_lora

    async def _resolve_lora_until_stopped(
        self,
        request: Mapping[str, Any],
        request_id: str,
        admission_id: str,
        context: Context,
    ) -> tuple[LoRARequest | None, bool]:
        resolution = asyncio.create_task(
            self._resolve_or_ensure_lora_request(
                request, request_id, admission_id=admission_id
            )
        )
        killed = asyncio.ensure_future(context.async_killed_or_stopped())
        shutdown = (
            asyncio.create_task(self.shutdown_event.wait())
            if self.shutdown_event is not None
            else None
        )
        tasks: set[asyncio.Future[Any]] = {resolution, killed}
        if shutdown is not None:
            tasks.add(shutdown)
        try:
            done, _pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            if shutdown is not None and shutdown in done:
                raise EngineShutdown("Engine was shut down during LoRA resolution.")
            if killed in done:
                raise asyncio.CancelledError
            return await resolution
        finally:

            async def finish_waiters():
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

            cancelled, _result, error = await run_lora_mutation(finish_waiters())
            if error is not None:
                raise error
            if cancelled:
                raise asyncio.CancelledError

    def _track_lora_request_activation(self, lora_request: LoRARequest | None) -> None:
        """Record adapters handed to vLLM for request-time lazy activation."""
        if lora_request is not None:
            self._engine_loaded_loras.add(lora_request.lora_name)

    @staticmethod
    def _is_lora_not_loaded_error(error: Exception) -> bool:
        """Return whether vLLM reports an idempotent remove of a missing LoRA."""
        message = str(error).lower()
        return "not loaded" in message or "not found" in message

    async def _restore_in_place_lora(self, lora_name: str, old_info: LoRAInfo) -> None:
        """Restore the original path only after a positive engine acknowledgement."""
        _, restored, error = await run_admin_lora_engine_mutation(
            self._pause_lock,
            lambda: self.engine_client.add_lora(
                LoRARequest(
                    lora_name=lora_name,
                    lora_int_id=old_info.id,
                    lora_path=old_info.path,
                    load_inplace=True,
                )
            ),
            finish_on_cancel=True,
        )
        if error is None and restored is True:
            self._engine_loaded_loras.add(lora_name)
            return
        await self._withdraw_quarantined_lora(lora_name, old_info.id)

    def _max_cpu_loras(self) -> int:
        """Return how many adapters vLLM caches before evicting one."""
        engine_args = self.config.engine_args
        return getattr(engine_args, "max_cpu_loras", None) or engine_args.max_loras

    def _in_place_capacity_error(self, lora_name: str) -> dict[str, Any] | None:
        max_cpu_loras = self._max_cpu_loras()
        if len(self._lora_state.loaded_loras) <= max_cpu_loras:
            return None
        return {
            "status": "error",
            "message": (
                "load_inplace requires every LoRA adapter to fit "
                f"in vLLM's CPU LoRA cache (--max-cpu-loras {max_cpu_loras})"
            ),
            "lora_name": lora_name,
        }

    async def _apply_lora_in_place(
        self, lora_name: str, lora_path: str, old_info: LoRAInfo
    ) -> dict[str, Any]:
        lora_id = old_info.id

        async def apply():
            # No await before submitting the RPC: reserve the current paths
            # against concurrent admissions once pause has been acquired.
            if capacity_error := self._in_place_capacity_error(lora_name):
                return capacity_error
            self._lora_state.mark_stale_path_requests(lora_name)
            # A metadata-only prefill registration has no weights to replace.
            if lora_name in self._engine_loaded_loras:
                added = await self.engine_client.add_lora(
                    LoRARequest(
                        lora_name=lora_name,
                        lora_int_id=lora_id,
                        lora_path=lora_path,
                        load_inplace=True,
                    )
                )
                if added is not True:
                    raise RuntimeError("vLLM rejected the in-place LoRA swap")
            return True

        cancelled, applied, error = await run_admin_lora_engine_mutation(
            self._pause_lock, apply
        )
        if error is not None:
            if isinstance(error, TimeoutError):
                await self._withdraw_quarantined_lora(lora_name, lora_id)
            else:
                restore_cancelled, _, restore_error = await run_lora_mutation(
                    self._restore_in_place_lora(lora_name, old_info)
                )
                cancelled = cancelled or restore_cancelled
                if restore_error is not None:
                    raise restore_error
            if cancelled:
                raise asyncio.CancelledError
            return {
                "status": "error",
                "message": f"Failed to add LoRA '{lora_name}': {error}",
                "lora_name": lora_name,
            }
        if applied is not True:
            if cancelled:
                raise asyncio.CancelledError
            return cast(dict[str, Any], applied)

        self._lora_state.loaded_loras[lora_name] = LoRAInfo(id=lora_id, path=lora_path)
        if cancelled:
            raise asyncio.CancelledError
        logger.info(
            f"Successfully hot-swapped LoRA adapter in place: {lora_name} "
            f"with ID {lora_id}"
        )
        return {
            "status": "success",
            "message": f"LoRA adapter '{lora_name}' hot-swapped successfully",
            "lora_name": lora_name,
            "lora_id": lora_id,
            "hot_swap": True,
        }

    def _quarantine_admin_lora(self, lora_name: str, lora_id: int) -> None:
        # A late RPC can still change this ID. A list result cannot verify the
        # checkpoint path or residency on every data-parallel engine.
        self._lora_state.rollback_reserved_ids.add(lora_id)
        self._lora_state.uncertain_engine_lora_ids.add(lora_id)
        self._lora_state.loaded_loras.pop(lora_name, None)
        self._engine_loaded_loras.discard(lora_name)
        # A different ID for the same name could still reuse its cached KV.
        self._lora_state.admin_quarantined_loras[lora_name] = lora_id
        logger.error(
            "Quarantining LoRA engine ID %s after an uncertain mutation", lora_id
        )

    async def _withdraw_quarantined_lora(self, lora_name: str, lora_id: int) -> None:
        self._quarantine_admin_lora(lora_name, lora_id)
        self._lora_state.discovery_uncertain_loras.add(lora_name)
        cancelled, error = await self._reconcile_uncertain_lora_discovery(
            lora_name, None
        )
        if cancelled:
            raise asyncio.CancelledError
        if error is not None:
            logger.warning("Failed to withdraw quarantined LoRA %s", lora_name)

    async def _rollback_admin_lora_engine(
        self,
        lora_name: str,
        old_info: LoRAInfo | None,
        *,
        old_engine_loaded: bool,
        remove_lora_id: int | None,
    ) -> tuple[bool, BaseException | None]:
        """Remove a candidate adapter and restore the previous engine state."""
        cancellation_requested = False
        failure: BaseException | None = None
        remove_failed = False
        if remove_lora_id is not None:
            cancelled, _removed, error = await run_admin_lora_engine_mutation(
                self._pause_lock,
                lambda: self.engine_client.remove_lora(remove_lora_id),
                finish_on_cancel=True,
            )
            cancellation_requested = cancellation_requested or cancelled
            if error is not None and not (
                isinstance(error, Exception) and self._is_lora_not_loaded_error(error)
            ):
                failure = error
                remove_failed = True
                self._lora_state.rollback_reserved_ids.add(remove_lora_id)
                self._lora_state.uncertain_engine_lora_ids.add(remove_lora_id)
                if isinstance(error, TimeoutError):
                    self._quarantine_admin_lora(lora_name, remove_lora_id)
                logger.error(
                    "Quarantining LoRA engine ID %s after failed rollback removal",
                    remove_lora_id,
                )
            else:
                self._lora_state.rollback_reserved_ids.discard(remove_lora_id)
                self._lora_state.uncertain_engine_lora_ids.discard(remove_lora_id)
            self._engine_loaded_loras.discard(lora_name)

        if (
            old_engine_loaded
            and old_info is not None
            and not (remove_failed and remove_lora_id == old_info.id)
        ):
            cancelled, restored, error = await run_admin_lora_engine_mutation(
                self._pause_lock,
                lambda: self.engine_client.add_lora(
                    LoRARequest(
                        lora_name=lora_name,
                        lora_int_id=old_info.id,
                        lora_path=old_info.path,
                    )
                ),
                finish_on_cancel=True,
            )
            cancellation_requested = cancellation_requested or cancelled
            if error is not None:
                failure = error
                self._lora_state.rollback_reserved_ids.add(old_info.id)
                self._lora_state.uncertain_engine_lora_ids.add(old_info.id)
                if isinstance(error, TimeoutError):
                    self._quarantine_admin_lora(lora_name, old_info.id)
                logger.error(
                    "Quarantining LoRA engine ID %s after failed rollback restore",
                    old_info.id,
                )
                self._engine_loaded_loras.discard(lora_name)
            elif restored is not True:
                failure = RuntimeError("vLLM rejected the rollback adapter")
                self._lora_state.rollback_reserved_ids.add(old_info.id)
                self._lora_state.uncertain_engine_lora_ids.add(old_info.id)
                logger.error(
                    "Quarantining LoRA engine ID %s after rejected rollback restore",
                    old_info.id,
                )
                self._engine_loaded_loras.discard(lora_name)
            else:
                self._engine_loaded_loras.add(lora_name)
                self._lora_state.rollback_reserved_ids.discard(old_info.id)
                self._lora_state.uncertain_engine_lora_ids.discard(old_info.id)

        if failure is None and old_info is not None:
            self._lora_state.loaded_loras[lora_name] = old_info
        else:
            self._lora_state.loaded_loras.pop(lora_name, None)

        return cancellation_requested, failure

    async def _reconcile_uncertain_lora_discovery(
        self, lora_name: str, old_info: LoRAInfo | None
    ) -> tuple[bool, BaseException | None]:
        """Make an ambiguous prior discovery mutation definitive before loading."""
        if lora_name not in self._lora_state.discovery_uncertain_loras:
            return False, None

        async def operation():
            if old_info is None:
                await self._unregister_lora_discovery(lora_name)
            else:
                await self._register_lora_discovery(lora_name, old_info.id)

        cancelled, _result, error = await self._mutate_admin_discovery(
            lora_name, operation
        )
        if error is None:
            self._lora_state.discovery_uncertain_loras.discard(lora_name)
        return cancelled, error

    async def _mutate_admin_discovery(
        self, lora_name: str, operation: Callable[[], Awaitable[Any]]
    ) -> tuple[bool, Any | None, BaseException | None]:
        return await run_admin_lora_discovery_mutation(
            self._lora_state.pending_admin_discovery, lora_name, operation
        )

    async def _reserve_admin_lora_slot(
        self, lora_name: str, lora_capacity: int | None
    ) -> int | None:
        """Reserve a bounded engine ID and placeholder for a new admin adapter."""
        coordinator = getattr(self, "_runtime_lora_coordinator", None)
        if coordinator is not None and coordinator.enabled:
            return await coordinator.reserve_admin_slot(lora_name, lora_capacity)
        async with self._lora_capacity_guard:
            if lora_capacity is None and self._lora_state.has_stale_path_requests():
                lora_capacity = self._max_cpu_loras()
            occupied_slots = len(self._lora_state.loaded_loras) + len(
                self._lora_state.uncertain_engine_lora_ids.union(
                    self._lora_state.admin_quarantined_loras.values()
                )
            )
            if lora_capacity is not None and occupied_slots >= lora_capacity:
                return None
            lora_id = self._lora_state.allocate_lora_id(
                lora_name, lora_name_to_id(lora_name)
            )
            self._lora_state.admin_reserved_ids[lora_name] = lora_id
            self._lora_state.loaded_loras[lora_name] = LoRAInfo(id=-1, path="")
            return lora_id

    def _get_lora_lock(self, lora_name: str) -> asyncio.Lock:
        """Get/create the per-LoRA lock without eagerly allocating a new lock each call."""
        return self._lora_state.get_lock(lora_name)

    def _parse_lora_unload_request(self, request: Any) -> str:
        """Parse and validate a LoRA unload request payload."""
        return require_lora_unload_request(request)

    async def _resolve_lora_source_path(self, lora_uri: str) -> tuple[bool, str]:
        """Resolve a LoRA URI into a local filesystem path.

        Returns:
            (ok, value): on success, (True, local_path); on failure,
            (False, error_message).
        """
        lora_manager = get_lora_manager()
        if lora_manager is None:
            return (
                False,
                "LoRAManager not initialized. Set DYN_LORA_ENABLED=true to enable URI-based LoRA loading.",
            )

        download_result = await lora_manager.download_lora(lora_uri)
        if download_result["status"] != "success":
            return (
                False,
                f"Failed to download LoRA: {download_result.get('message', 'Unknown error')}",
            )

        return True, download_result["local_path"]

    async def _register_lora_discovery(self, lora_name: str, lora_id: int) -> None:
        """Publish a loaded LoRA adapter to discovery.

        Default implementation mirrors the BaseWorkerHandler behavior.
        """
        if self.generate_endpoint is None:
            logger.debug(
                "Cannot publish LoRA '%s': generate_endpoint=%s, config=%s",
                lora_name,
                self.generate_endpoint,
                self.config,
            )
            return

        logger.debug(
            "Publishing LoRA '%s' ModelDeploymentCard to %s",
            lora_name,
            self.generate_endpoint,
        )

        runtime_config = ModelRuntimeConfig()

        if self.config.disaggregation_mode == DisaggregationMode.PREFILL:
            lora_model_type = ModelType.Prefill
            lora_worker_type = WorkerType.Prefill
            lora_needs_set: list[WorkerType] = [WorkerType.Decode]
        elif self.config.disaggregation_mode == DisaggregationMode.DECODE:
            lora_model_type = ModelType.Chat | ModelType.Completions
            lora_worker_type = WorkerType.Decode
            lora_needs_set = [WorkerType.Prefill]
        else:  # AGGREGATED
            lora_model_type = ModelType.Chat | ModelType.Completions
            lora_worker_type = WorkerType.Aggregated
            lora_needs_set = []
        if self.config.route_to_encoder:
            lora_needs_set.append(WorkerType.Encode)

        publish_json_multimodal_capability(
            runtime_config,
            ModelInput.Tokens,
            lora_worker_type,
            self.config.enable_multimodal,
        )
        apply_data_parallel_runtime_config(runtime_config, self.dp_range)
        publish_kv_hint_capabilities(
            runtime_config,
            self.config.engine_args,
            lora_worker_type,
            self.dp_range,
            publish_source_endpoints=state_agent_settings(self.config) is None,
        )
        runtime_config.context_length = self.model_max_len
        publish_vllm_token_budget(runtime_config, self.model_max_len)
        runtime_config.kv_event_publishing_enabled = getattr(
            self.config, "use_kv_events", False
        )
        runtime_config.tool_call_parser = self.config.dyn_tool_call_parser
        runtime_config.reasoning_parser = self.config.dyn_reasoning_parser
        publish_vllm_structural_tag_backend(
            runtime_config, self.engine_client.vllm_config
        )
        publish_vllm_structural_tag_reasoning_policy(
            runtime_config, self.engine_client.vllm_config
        )

        if lora_worker_type in (WorkerType.Aggregated, WorkerType.Decode):
            lora_config = self.engine_client.vllm_config.lora_config
            publish_engine_generate_capability(
                runtime_config,
                ModelInput.Tokens,
                lora_model_type,
                lora_worker_type,
                bool(
                    lora_config
                    and getattr(lora_config, "enable_tower_connector_lora", False)
                ),
            )

        lora_needs: list[list[WorkerType]] = [lora_needs_set] if lora_needs_set else []

        await register_model(
            model_input=ModelInput.Tokens,
            model_type=lora_model_type,
            endpoint=self.generate_endpoint,
            model_path=self.config.model,
            kv_cache_block_size=get_configured_kv_event_block_size(
                self.engine_client.vllm_config
            ),
            runtime_config=runtime_config,
            user_data={"lora_adapter": True, "lora_id": lora_id},
            lora_name=lora_name,
            base_model_path=self.config.model,
            worker_type=lora_worker_type,
            needs=lora_needs,
            # LoRA cards need base-model metadata, not weights.
            ignore_weights=True,
            max_gpu_lora_count=getattr(self.config.engine_args, "max_loras", None),
        )

    async def _unregister_lora_discovery(self, lora_name: str) -> None:
        """Remove a loaded LoRA adapter from discovery."""
        if self.generate_endpoint is None:
            logger.debug(
                "Cannot unregister LoRA '%s': generate_endpoint=%s",
                lora_name,
                self.generate_endpoint,
            )
            return
        await unregister_model(
            endpoint=self.generate_endpoint,
            lora_name=lora_name,
        )

    async def _generate_with_lora_admission_lock(
        self,
        lora_request: LoRARequest | None,
        create_generator: Callable[[LoRARequest | None], AsyncIterator[Any]],
        *,
        request_id: str | None = None,
        admission_id: str | None = None,
        runtime_lora: bool = False,
    ) -> AsyncGenerator[Any, None]:
        """Yield results after atomically admitting a LoRA request.

        Admission is synchronized with pause and adapter mutations. Request
        tracking and runtime leases protect the adapter until its engine
        generator has closed.
        """
        if runtime_lora and lora_request is None:
            raise RuntimeError("runtime LoRA admission requires a LoRA request")
        if lora_request is None:
            async for result in create_generator(lora_request):
                yield result
            return

        lock = self._get_lora_lock(lora_request.lora_name)
        async with lock, self._pause_lock:
            if self._paused:
                raise RuntimeError(
                    f"Cannot admit LoRA request '{lora_request.lora_name}' while "
                    "generation is paused"
                )
            if runtime_lora:
                owner_id = admission_id if admission_id is not None else request_id
                if owner_id is None:
                    raise RuntimeError("runtime LoRA admission requires a request ID")
                admitted_lora_request = (
                    await self._runtime_lora_coordinator.activate_pending_admission(
                        owner_id, lora_request
                    )
                )
            else:
                # Reload the adapter metadata after waiting for lifecycle changes.
                admitted_lora_request = self._resolve_lora_request(
                    lora_request.lora_name
                )
            if admitted_lora_request is None:
                logger.warning(
                    "LoRA adapter %s was unloaded before vLLM admission; "
                    "rejecting the request",
                    lora_request.lora_name,
                )
                raise InvalidArgument(
                    f"unknown model or LoRA adapter: '{lora_request.lora_name}'"
                )
            self._track_lora_request_activation(admitted_lora_request)
            self._lora_state.begin_request(admitted_lora_request.lora_name)

        engine_generator = None
        generation_cancelled = False
        generation_failed = False
        try:
            engine_generator = create_generator(admitted_lora_request)
            async for result in engine_generator:
                yield result
        except asyncio.CancelledError:
            generation_cancelled = True
            raise
        except BaseException:
            generation_failed = True
            raise
        finally:

            async def finish_admission():
                try:
                    close = getattr(engine_generator, "aclose", None)
                    if close is not None:
                        await close()
                finally:
                    try:
                        self._lora_state.end_request(admitted_lora_request.lora_name)
                    finally:
                        if runtime_lora:
                            await self._runtime_lora_coordinator.release_active_admission(
                                admitted_lora_request.lora_name
                            )

            release_cancelled, _released, release_error = await run_lora_mutation(
                finish_admission()
            )
            if generation_cancelled or release_cancelled:
                if release_error is not None:
                    logger.error(
                        "Failed to release active LoRA lease during cancellation: %s",
                        release_error,
                    )
                raise asyncio.CancelledError
            if release_error is not None and generation_failed:
                logger.error(
                    "Failed to release active LoRA lease after generation failure (%s)",
                    type(release_error).__name__,
                )
            elif release_error is not None:
                raise release_error

    def _preload_lora_into_engine(self) -> bool:
        """Whether lifecycle registration should eagerly activate the adapter.

        Prefill keeps the downloaded adapter metadata and supplies its path in
        the inference-time ``LoRARequest``. Decode and aggregated workers must
        be immediately ready to generate and therefore continue to preload.
        """
        return self.config.disaggregation_mode != DisaggregationMode.PREFILL

    async def load_lora(self, request=None):
        """
        Load a LoRA adapter dynamically into the vLLM's AsyncLLM engine.

        Request format:
        {
            "lora_name": str,
            "source": {
                "uri": str  # e.g., "s3://bucket/path" or "file:///path"
            },
            "load_inplace": bool  # optional
        }

        Concurrent calls for the same LoRA are serialized. Re-loading an already
        loaded LoRA is idempotent by default. Set
        ``DYN_LORA_HOTSWAP_ENABLED=true`` to replace an already loaded LoRA with
        a new URI. With ``load_inplace``, the swap reloads the weights under
        in-flight requests instead of waiting for them to drain, and keeps the
        prefix cache (callers isolate it, e.g. with ``cache_salt``).
        Other hot swaps reset the prefix cache only when the checkpoint path
        stays the same. KV blocks held by other requests can prevent a reset.
        Pause generation with ``mode=abort`` or drain the worker before retrying.
        """
        try:
            try:
                load_request = require_lora_load_request(request)
            except RLAdminValidationError as error:
                yield {"status": "error", "message": str(error)}
                return
            lora_name, lora_uri = load_request.lora_name, load_request.uri

            logger.debug("load_lora request keys: %s", list(request.keys()))
            logger.debug("load_lora request: %s", request)

            response = await self._load_admin_lora(
                lora_name, lora_uri, load_inplace=load_request.load_inplace
            )
            yield response
        except Exception as error:
            logger.exception("Failed to load LoRA adapter: %s", error)
            yield {"status": "error", "message": str(error)}

    async def _load_admin_lora(
        self, lora_name: str, lora_uri: str, *, load_inplace: bool
    ) -> dict[str, Any]:
        lock = self._get_lora_lock(lora_name)
        resolved_source = None
        while True:
            async with lock:
                old_info = self._lora_state.loaded_loras.get(lora_name)
                if (
                    old_info is not None
                    and env_bool("DYN_LORA_HOTSWAP_ENABLED")
                    and not self._lora_state.is_runtime_managed(lora_name)
                ):
                    if load_inplace:
                        if capacity_error := self._in_place_capacity_error(lora_name):
                            return capacity_error
                        if resolved_source is not None:
                            path_ok, path = resolved_source
                            if not path_ok:
                                return {"status": "error", "message": path}
                            (
                                cancelled,
                                error,
                            ) = await self._reconcile_uncertain_lora_discovery(
                                lora_name, old_info
                            )
                            if cancelled:
                                raise asyncio.CancelledError
                            if error is not None:
                                raise error
                            return await self._apply_lora_in_place(
                                lora_name, path, old_info
                            )
                    needs_download = resolved_source is None
                else:
                    needs_download = False
                if not needs_download:
                    result = await AdminLoRALoadTransaction(
                        self, lora_name, lora_uri
                    ).run(resolved_source)
                    break

            # Keep serving the current LoRA while the replacement downloads.
            logger.info("Downloading LoRA adapter: %s", lora_name)
            resolved_source = await self._resolve_lora_source_path(lora_uri)

        response: dict[str, Any] = {"status": result.status, "message": result.message}
        if result.lora_name is not None:
            response["lora_name"] = result.lora_name
        if result.lora_id is not None:
            response["lora_id"] = result.lora_id
        if result.hot_swap is not None:
            response["hot_swap"] = result.hot_swap
        return response

    async def unload_lora(self, request=None):
        """
        Unload a LoRA adapter dynamically from the vLLM's AsyncLLM engine.
        Expected request format:
        {
            "lora_name": str,
        }
        """
        try:
            try:
                lora_name = self._parse_lora_unload_request(request)
            except RLAdminValidationError as e:
                yield {"status": "error", "message": str(e)}
                return

            # Serialize load/unload operations per lora_name.
            lock = self._get_lora_lock(lora_name)
            async with lock:
                try:
                    if self._lora_state.is_runtime_managed(lora_name):
                        yield {
                            "status": "error",
                            "message": (
                                "Request-time LoRA adapters cannot be unloaded through "
                                "the admin endpoint"
                            ),
                        }
                        return

                    # Check if the LoRA exists *after* waiting for any in-progress load.
                    lora = self._lora_state.loaded_loras.get(lora_name)
                    if lora is None:
                        yield {
                            "status": "error",
                            "message": f"LoRA adapter '{lora_name}' not found. Available LoRAs: {list(self._lora_state.list_lora_ids())}",
                        }
                        return

                    logger.debug(f"Unloading LoRA adapter: {lora_name}")
                    lora_id = lora.id

                    if lora_name in self._engine_loaded_loras:
                        async with self._pause_lock:
                            if getattr(
                                self, "_paused", False
                            ) and self._lora_state.active_requests.get(lora_name, 0):
                                yield {
                                    "status": "error",
                                    "message": (
                                        f"Cannot unload LoRA '{lora_name}' while generation "
                                        "is paused with active requests; resume generation or "
                                        "abort the requests first"
                                    ),
                                    "lora_name": lora_name,
                                }
                                return
                        await self._lora_state.wait_until_idle(lora_name)

                    # Stop advertising the adapter before mutating engine or
                    # tracking state. Otherwise requests can still route here
                    # after _resolve_lora_request has forgotten the adapter and
                    # silently execute against the base model.
                    unregister_cancelled = False
                    if self.generate_endpoint is not None:
                        logger.debug(
                            f"Unregistering LoRA '{lora_name}' ModelDeploymentCard"
                        )
                        (
                            unregister_cancelled,
                            _unregistered,
                            unregister_error,
                        ) = await self._mutate_admin_discovery(
                            lora_name,
                            lambda: self._unregister_lora_discovery(lora_name),
                        )
                        if unregister_error is None:
                            self._lora_state.discovery_uncertain_loras.discard(
                                lora_name
                            )
                            logger.info(
                                f"Successfully unregistered LoRA '{lora_name}' ModelDeploymentCard"
                            )
                        else:
                            logger.error(
                                f"Failed to unregister LoRA {lora_name} "
                                f"ModelDeploymentCard: {unregister_error}"
                            )
                            (
                                register_cancelled,
                                _registered,
                                register_error,
                            ) = await self._mutate_admin_discovery(
                                lora_name,
                                lambda: self._register_lora_discovery(
                                    lora_name, lora_id
                                ),
                            )
                            if register_error is not None:
                                self._lora_state.discovery_uncertain_loras.add(
                                    lora_name
                                )
                                logger.error(
                                    "Failed to restore discovery for LoRA %s: %s",
                                    lora_name,
                                    register_error,
                                )
                            else:
                                self._lora_state.discovery_uncertain_loras.discard(
                                    lora_name
                                )
                            if unregister_cancelled or register_cancelled:
                                raise asyncio.CancelledError
                            yield {
                                "status": "error",
                                "message": (
                                    f"Failed to unregister LoRA '{lora_name}' from "
                                    f"discovery registry: {unregister_error}"
                                ),
                                "lora_name": lora_name,
                            }
                            return
                    else:
                        logger.debug(
                            f"Cannot unregister LoRA '{lora_name}': generate_endpoint={self.generate_endpoint}"
                        )

                    # Prefill lifecycle registration is metadata-only, but
                    # vLLM may have activated the adapter lazily for an
                    # inference request. Remove only adapters known to have
                    # reached vLLM.
                    remove_cancelled = False
                    if lora_name in self._engine_loaded_loras:
                        (
                            remove_cancelled,
                            removed,
                            remove_error,
                        ) = await run_admin_lora_engine_mutation(
                            self._pause_lock,
                            lambda: self.engine_client.remove_lora(lora_id),
                        )
                        if isinstance(remove_error, TimeoutError):
                            self._quarantine_admin_lora(lora_name, lora_id)
                            if unregister_cancelled or remove_cancelled:
                                raise asyncio.CancelledError
                            raise remove_error
                        if (
                            remove_cancelled
                            and removed is None
                            and remove_error is None
                        ):
                            if self.generate_endpoint is not None:
                                self._lora_state.discovery_uncertain_loras.add(
                                    lora_name
                                )
                                await self._reconcile_uncertain_lora_discovery(
                                    lora_name, lora
                                )
                            raise asyncio.CancelledError
                        if remove_error is not None and not (
                            isinstance(remove_error, Exception)
                            and self._is_lora_not_loaded_error(remove_error)
                        ):
                            (
                                rollback_cancelled,
                                rollback_error,
                            ) = await self._rollback_admin_lora_engine(
                                lora_name,
                                lora,
                                old_engine_loaded=True,
                                remove_lora_id=lora_id,
                            )
                            register_cancelled = False
                            register_error = None
                            if (
                                rollback_error is None
                                and self.generate_endpoint is not None
                            ):
                                (
                                    register_cancelled,
                                    _registered,
                                    register_error,
                                ) = await self._mutate_admin_discovery(
                                    lora_name,
                                    lambda: self._register_lora_discovery(
                                        lora_name, lora_id
                                    ),
                                )
                                if register_error is None:
                                    self._lora_state.discovery_uncertain_loras.discard(
                                        lora_name
                                    )
                                else:
                                    self._lora_state.discovery_uncertain_loras.add(
                                        lora_name
                                    )
                            if rollback_error is not None:
                                self._lora_state.loaded_loras.pop(lora_name, None)
                            if (
                                unregister_cancelled
                                or remove_cancelled
                                or rollback_cancelled
                                or register_cancelled
                            ):
                                raise asyncio.CancelledError
                            failure = rollback_error or register_error or remove_error
                            raise RuntimeError(
                                f"Failed to remove LoRA '{lora_name}': {failure}"
                            )
                        self._engine_loaded_loras.discard(lora_name)
                    del self._lora_state.loaded_loras[lora_name]
                    self._lora_state.discovery_uncertain_loras.discard(lora_name)
                    if unregister_cancelled or remove_cancelled:
                        raise asyncio.CancelledError

                    logger.info(
                        f"Successfully unloaded LoRA adapter: {lora_name} with ID {lora_id}"
                    )
                    yield {
                        "status": "success",
                        "message": f"LoRA adapter '{lora_name}' unloaded successfully",
                        "lora_name": lora_name,
                        "lora_id": lora_id,
                    }
                finally:
                    # Stripes are intentionally retained. Evicting a lock here
                    # can separate a waiting request from a later lifecycle op.
                    pass
        except Exception as e:
            logger.exception(f"Failed to unload LoRA adapter: {e}")
            yield {"status": "error", "message": str(e)}

    async def list_loras(self, request=None):
        """
        List all loaded LoRA adapters.
        Returns a dictionary of lora_name -> lora_id mappings.
        """
        try:
            loras = self._lora_state.list_lora_ids()
            yield {
                "status": "success",
                "loras": loras,
                "count": len(loras),
            }
        except Exception as e:
            logger.error(f"Failed to list LoRA adapters: {e}")
            yield {"status": "error", "message": str(e)}

    async def aclose(self) -> None:
        """Drain asynchronous resources owned by this handler."""
        coordinator = getattr(self, "_runtime_lora_coordinator", None)
        if coordinator is not None:
            await coordinator.close()

    def cleanup(self):
        """Clean up resources including temporary directories."""
        if self._ep_capacity_executor is not None:
            # wait=False on purpose: a snapshot stuck on an unresponsive GCS must
            # not hold up worker shutdown, and the process is going away anyway.
            self._ep_capacity_executor.shutdown(wait=False, cancel_futures=True)
            self._ep_capacity_executor = None
            self._ep_capacity_inflight = None
        if self._custom_encoder is not None:
            # Run backend.close() on the actor thread, then stop it — executor
            # GC would only end the thread, never call close().
            self._custom_encoder.shutdown()
            self._custom_encoder = None
            self._custom_encoder_adapter = None
        for temp_dir in self.temp_dirs:
            try:
                temp_dir.cleanup()
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory: {e}")

    def _decode_prompt_embeds(self, prompt_embeds_base64: str):
        """
        Decode base64-encoded prompt embeddings in PyTorch format.

        Use vllm's safe loader to prevent out-of-bounds writes from maliciously crafted tensors.

        Format: PyTorch tensor serialized with torch.save() and base64-encoded.

        Args:
            prompt_embeds_base64: Base64-encoded PyTorch tensor

        Returns:
            torch.Tensor: Decoded prompt embeddings with dim == 2

        Raises:
            InvalidArgument: If the payload is not valid base64 or the loader
                rejects it as a client input fault.
            ValueError: If the input is not a string (internal contract), or
                any other decoding failure on the caller's payload, including
                `.encode()` failures before the load and tensor operation
                failures after it.
            RuntimeError: If ModelConfig is unavailable.
        """
        from vllm.exceptions import VLLMClientError

        if not isinstance(prompt_embeds_base64, str):
            raise ValueError(
                f"Prompt embeds must be base64 encoded string. Got {type(prompt_embeds_base64)}."
            )

        if self.model_config is None:
            raise RuntimeError(
                "ModelConfig is unavailable for prompt_embeds validation."
            )

        try:
            return safe_load_prompt_embeds(
                self.model_config, prompt_embeds_base64.encode()
            )
        except (MemoryError, torch.OutOfMemoryError):
            # Resource failures are server-side faults. Preserve their type so
            # the bindings return a retryable 5xx instead of a client 400.
            raise
        except VLLMClientError as e:
            raise InvalidArgument(f"Invalid prompt_embeds: {e}") from e
        except binascii.Error as e:
            raise InvalidArgument("prompt_embeds is not valid base64") from e
        except Exception as e:
            raise ValueError(f"Failed to decode prompt_embeds: {e}") from e

    def _create_prompt_from_embeddings(
        self, prompt_embeds_base64: str
    ) -> tuple[EmbedsPrompt, torch.Tensor]:
        """
        Decode prompt embeddings and create EmbedsPrompt for vLLM.

        Args:
            prompt_embeds_base64: Base64-encoded PyTorch tensor

        Returns:
            Tuple of (EmbedsPrompt, tensor) where:
            - EmbedsPrompt: The vLLM prompt input
            - tensor: The decoded tensor (for logging shape/dtype)

        Raises:
            ValueError: If the decoded tensor is not 2-D (internal contract).
            Exception: whatever `_decode_prompt_embeds` raised, unchanged.
        """
        embeddings_tensor = self._decode_prompt_embeds(prompt_embeds_base64)
        if embeddings_tensor.dim() != 2:
            raise ValueError(
                f"prompt embeds should have dim 2 after vllm processing, but found dim {embeddings_tensor.dim()}"
            )

        # EmbedsInputs TypedDict has: {type: 'embeds', prompt_embeds: Tensor, cache_salt?: str}
        prompt = EmbedsPrompt(prompt_embeds=embeddings_tensor)

        return prompt, embeddings_tensor

    def _build_prompt_from_request(
        self,
        request: Dict[str, Any],
        request_id: str,
        multi_modal_data: Dict[str, Any] | None,
        log_prefix: str = "",
        mm_processor_kwargs: Dict[str, Any] | None = None,
        custom_data: Dict[str, Any] | None = None,
        mm_uuids: MmUuids | None = None,
    ) -> TokensPrompt | EmbedsPrompt:
        """
        Build a prompt from request, handling both prompt_embeds and token_ids.

        Args:
            request: The request dict containing either prompt_embeds or token_ids
            request_id: Request ID for logging
            multi_modal_data: Optional multimodal data to attach to TokensPrompt
            log_prefix: Prefix for log messages (e.g., "Prefill " for prefill requests)
            mm_processor_kwargs: Optional multimodal processor kwargs (e.g.
                use_audio_in_video) forwarded to the vLLM engine.

        Returns:
            The vLLM prompt built from prompt embeddings or token IDs.

        Raises:
            InvalidArgument: Prompt embeddings are disabled or fail payload
                validation.
        """
        if "prompt_embeds" in request and request["prompt_embeds"]:
            if not self.config.engine_args.enable_prompt_embeds:
                msg = (
                    "Set `--enable-prompt-embeds` to allow `prompt_embeds` in request."
                )
                logger.error(
                    "Rejected prompt_embeds for %s %s: %s",
                    log_prefix.lower().strip() or "request",
                    request_id,
                    msg,
                )
                raise InvalidArgument(f"Invalid prompt_embeds: {msg}")
            try:
                prompt, tensor = self._create_prompt_from_embeddings(
                    request["prompt_embeds"]
                )
                logger.info(
                    f"{log_prefix}Using prompt embeddings: shape={tensor.shape}, "
                    f"dtype={tensor.dtype}, sequence_length={tensor.shape[0]}, "
                    f"request_id={request_id}"
                )
                return prompt
            except Exception as exc:
                logger.error(
                    "Failed to process prompt_embeds for %s %s: %s",
                    log_prefix.lower().strip() or "request",
                    request_id,
                    exc,
                )
                raise
        # Text-only PD + encoder-worker path.
        # Normal path: use token IDs.
        prompt = self._multimodal_request_processor.build_tokens_prompt(
            request,
            multi_modal_data,
            mm_processor_kwargs,
            custom_data=custom_data,
            mm_uuids=mm_uuids,
        )
        return prompt

    @staticmethod
    def _build_completion_usage(
        request_output: RequestOutput,
        completion_tokens: int | None = None,
    ) -> Dict[str, Any]:
        """
        Build completion usage statistics.

        Args:
            request_output: vLLM RequestOutput object
            completion_tokens: Optional cumulative request-wide generated-token
                               count. DELTA-mode streams maintain this total because
                               each vLLM chunk contains only newly generated tokens.

        Returns:
            Dict with prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details
        """
        prompt_tokens = (
            len(request_output.prompt_token_ids)
            if request_output.prompt_token_ids
            else None
        )

        if completion_tokens is None:
            completion_tokens = sum(
                len(output.token_ids) for output in request_output.outputs
            )

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (
                prompt_tokens + completion_tokens if prompt_tokens is not None else None
            ),
            "prompt_tokens_details": build_prompt_tokens_details(
                getattr(request_output, "num_cached_tokens", None)
            ),
        }

    @staticmethod
    def _kv_cache_hit_engine_data(request_output: RequestOutput) -> Dict[str, Any]:
        """Expose final cache counters for internal router observability."""
        prompt_tokens = request_output.prompt_token_ids
        cached_tokens = request_output.num_cached_tokens
        if prompt_tokens is None or cached_tokens is None:
            return {}
        return {
            "prompt_tokens": len(prompt_tokens),
            "reused_tokens": cached_tokens,
        }

    @staticmethod
    def _extract_logprobs(
        output, num_output_tokens_so_far: int, tokenizer=None
    ) -> tuple[list[float] | None, list[list[dict]] | None]:
        # Emit whenever vLLM returns a dictionary.
        return _shared_logprobs.extract_from_completion_output(
            output,
            num_output_tokens_so_far,
            tokenizer=tokenizer,
            fallback_to_first_on_missing=True,
            include_bytes=True,
        )

    @staticmethod
    def _log_with_lora_context(
        message: str,
        request_id: str,
        lora_request=None,
        level: str = "debug",
        **kwargs,
    ) -> None:
        """
        Log a message with optional LoRA context.

        Args:
            message: Base message to log (can include {lora_info} placeholder)
            request_id: Request ID for correlation
            lora_request: Optional LoRA request object
            level: Log level ("debug" or "info")
            **kwargs: Additional format arguments for the message
        """
        if lora_request:
            lora_info = f" with LoRA {lora_request.lora_name}"
        else:
            lora_info = ""

        formatted_message = message.format(
            request_id=request_id,
            lora_info=lora_info,
            **kwargs,
        )

        if level == "info":
            logger.info(formatted_message)
        else:
            logger.debug(formatted_message)

    def _cap_sampling_params(self, sampling_params: SamplingParams) -> None:
        sampling_params.max_tokens = cap_output_tokens(
            sampling_params.max_tokens,
            self.max_output_tokens,
            sampling_params.min_tokens,
        )

    async def generate_tokens(
        self,
        prompt,
        sampling_params,
        request_id,
        data_parallel_rank=None,
        lora_request=None,
        trace_headers=None,
        priority=0,
        reasoning_ended=None,
        reasoning_parser_kwargs=None,
        session_id=None,
        report_kv_cache_hit=True,
        want_engine_data=False,
        kv_hints=None,
        artifact_session=None,
        emit_routed_experts=True,
        *,
        runtime_lora=False,
        admission_id=None,
        nvtx_stages=_nvtx.NO_STAGES,
    ):
        gen = None
        try:
            # Log LoRA usage for this generation (debug level to avoid log spam)
            self._log_with_lora_context(
                "Starting token generation for request {request_id}{lora_info}",
                request_id,
                lora_request,
            )

            def create_engine_generator(admitted_lora_request):
                # Mark the engine call after LoRA admission, so lock waits stay
                # in prepare rather than first_output.
                nvtx_stages.engine_start()
                return self.engine_client.generate(
                    prompt,
                    sampling_params,
                    request_id,
                    lora_request=admitted_lora_request,
                    data_parallel_rank=data_parallel_rank,
                    trace_headers=trace_headers,
                    priority=priority,
                    session_id=session_id,
                    **({"kv_hints": kv_hints} if kv_hints is not None else {}),
                    **_engine_generate_reasoning_kwargs(
                        reasoning_ended,
                        reasoning_parser_kwargs,
                    ),
                )

            gen = self._generate_with_lora_admission_lock(
                lora_request,
                create_engine_generator,
                request_id=request_id,
                admission_id=admission_id,
                runtime_lora=runtime_lora,
            )

            total_output_tokens_by_index: dict[int, int] = {}
            total_output_tokens = 0
            usage_metadata_by_index: dict[int, tuple[int | None, int | None]] = {}
            raw_routed_experts_by_output: dict[int, Any] = {}
            raw_sampling_mask_by_output: dict[int, Any] = {}
            # vLLM surfaces prompt_logprobs once (at end-of-prefill) and clears
            # them on subsequent chunks, so the generation-finish chunk often
            # carries None. Capture the first non-None payload and attach it to
            # the final chunk instead of reading res.prompt_logprobs there.
            prompt_logprobs_payload: Optional[list] = None
            engine_prompt_token_ids: Optional[list[int]] = None
            async for res in gen:
                # res is vllm's RequestOutput
                if nvtx_stages.first_output_pending:
                    nvtx_stages.first_output()
                if want_engine_data and engine_prompt_token_ids is None:
                    engine_prompt_token_ids = res.prompt_token_ids
                if (
                    prompt_logprobs_payload is None
                    and getattr(res, "prompt_logprobs", None) is not None
                ):
                    prompt_logprobs_payload = _serialize_prompt_logprobs(
                        res.prompt_logprobs
                    )

                if not res.outputs:
                    self._log_with_lora_context(
                        "Request {request_id}{lora_info} returned no outputs",
                        request_id,
                        lora_request,
                    )
                    # Use string format "error: message" for consistency with vLLM's string-based finish_reason
                    # Rust will parse this into FinishReason::Error(message)
                    yield {
                        "finish_reason": "error: No outputs from vLLM engine",
                        "index": 0,
                        "token_ids": [],
                    }
                    break

                prepared_outputs = []
                for output in res.outputs:
                    output_idx = getattr(output, "index", 0) or 0
                    token_ids = list(output.token_ids or [])
                    total_output_tokens_by_index[
                        output_idx
                    ] = total_output_tokens_by_index.get(output_idx, 0) + len(token_ids)
                    finish_reason = getattr(output, "finish_reason", None)
                    stop_reason = getattr(output, "stop_reason", None)
                    if not token_ids and not finish_reason and not stop_reason:
                        continue
                    prepared_outputs.append(
                        (output, output_idx, token_ids, finish_reason, stop_reason)
                    )

                usage_metadata = (
                    len(res.prompt_token_ids) if res.prompt_token_ids else None,
                    getattr(res, "num_cached_tokens", None),
                )
                for (
                    output,
                    output_idx,
                    token_ids,
                    finish_reason,
                    stop_reason,
                ) in prepared_outputs:
                    total_output_tokens += len(token_ids)
                    out: Dict[str, Any] = {
                        "index": output_idx,
                        "token_ids": token_ids,
                    }
                    # Capture the raw routed_experts cheaply here; serialize it
                    # only once on the final chunk (base64-encoding a tensor on
                    # every streamed chunk would be wasted work, since only the
                    # final value is emitted).
                    raw_routed_experts = getattr(output, "routed_experts", None)
                    normalized_finish_reason = (
                        normalize_finish_reason(finish_reason)
                        if finish_reason
                        else None
                    )
                    failed_artifact_terminal = normalized_finish_reason in (
                        "cancelled",
                        "error",
                    ) or (normalized_finish_reason or "").startswith("error:")
                    if artifact_session is not None and not failed_artifact_terminal:
                        await artifact_session.observe_async(
                            output, res.prompt_token_ids
                        )
                    if raw_routed_experts is not None and emit_routed_experts:
                        raw_routed_experts_by_output[output_idx] = raw_routed_experts
                    raw_sampling_mask = getattr(output, "sampling_mask", None)
                    if raw_sampling_mask is not None:
                        raw_sampling_mask_by_output[output_idx] = raw_sampling_mask

                    # vLLM DELTA outputs already align token_ids/logprobs to this chunk.
                    tokenizer = getattr(self.engine_client, "tokenizer", None)
                    log_probs, top_logprobs = self._extract_logprobs(
                        output, 0, tokenizer=tokenizer
                    )
                    if log_probs is not None:
                        out["log_probs"] = log_probs
                    if top_logprobs is not None:
                        out["top_logprobs"] = top_logprobs

                    # The frontend retains prompt/cache metadata and counts output
                    # tokens itself. Send changes and final totals, not per-token usage.
                    if (
                        finish_reason
                        or usage_metadata_by_index.get(output_idx) != usage_metadata
                    ):
                        out[
                            "completion_usage"
                        ] = BaseWorkerHandler._build_completion_usage(
                            request_output=res,
                            completion_tokens=total_output_tokens,
                        )
                        usage_metadata_by_index[output_idx] = usage_metadata

                    if finish_reason:
                        out["finish_reason"] = normalized_finish_reason
                        if engine_prompt_token_ids is not None:
                            out["engine_data"] = {
                                "prompt_token_ids": list(engine_prompt_token_ids)
                            }
                        # With n > 1, later samples hit the prompt blocks earlier
                        # ones just cached, and vLLM keeps the first buffered
                        # sample's count when it merges outputs, so no sample's
                        # count reliably measures prior reuse.
                        kv_cache_hit = (
                            BaseWorkerHandler._kv_cache_hit_engine_data(res)
                            if report_kv_cache_hit and sampling_params.n == 1
                            else {}
                        )
                        if kv_cache_hit:
                            out.setdefault("engine_data", {})[
                                "kv_cache_hit"
                            ] = kv_cache_hit
                        if prompt_logprobs_payload is not None:
                            _attach_prompt_logprobs_engine_data(
                                out, prompt_logprobs_payload
                            )
                        kv_transfer_params = getattr(res, "kv_transfer_params", None)
                        if kv_transfer_params is not None:
                            engine_data = out.setdefault("engine_data", {})
                            if isinstance(engine_data, dict):
                                engine_data["kv_transfer_params"] = kv_transfer_params
                        # Emit the EFFECTIVE trim offset: clamp the requested
                        # routed_experts_prompt_start to the prompt length. vLLM
                        # clamps the returned routing rows the same way, so an
                        # out-of-range request (e.g. start=999 on a 100-token
                        # prompt) would otherwise publish a `start` the consumer
                        # cannot align to the (clamped) tensor.
                        raw_start = int(
                            getattr(sampling_params, "routed_experts_prompt_start", 0)
                            or 0
                        )
                        prompt_len = len(getattr(res, "prompt_token_ids", None) or [])
                        effective_start = min(raw_start, prompt_len)
                        routed_experts = _serialize_routed_experts(
                            raw_routed_experts_by_output.get(output_idx),
                            start=effective_start,
                        )
                        if routed_experts is not None:
                            _attach_routed_experts_engine_data(out, routed_experts)
                        sampling_mask = raw_sampling_mask_by_output.get(output_idx)
                        if sampling_mask is not None:
                            rows = getattr(sampling_mask, "token_ids", None)
                            if rows is None:
                                raise TypeError(
                                    "vLLM sampling mask is missing token_ids"
                                )
                            normalized_rows = [list(row) for row in rows]
                            output_token_count = total_output_tokens_by_index.get(
                                output_idx, 0
                            )
                            if len(normalized_rows) != output_token_count:
                                raise ValueError(
                                    "vLLM sampling mask row count "
                                    f"{len(normalized_rows)} does not match "
                                    f"completion token count {output_token_count}"
                                )
                            _attach_sampling_mask_engine_data(out, normalized_rows)

                        if artifact_session is not None:
                            raw_routed_experts_by_output.pop(output_idx, None)
                            output.routed_experts = None
                            raw_routed_experts = None
                            if not failed_artifact_terminal:
                                out.setdefault("engine_data", {})[
                                    "metadata_upload"
                                ] = await artifact_session.finalize(
                                    release_capture=False
                                )

                        # Log completion with LoRA info (debug level to avoid log spam)
                        self._log_with_lora_context(
                            "Completed token generation for request {request_id}{lora_info}: "
                            "{output_tokens} output tokens, finish_reason={finish_reason}",
                            request_id,
                            lora_request,
                            output_tokens=total_output_tokens_by_index.get(
                                output_idx, 0
                            ),
                            finish_reason=finish_reason,
                        )
                    if stop_reason:
                        out["stop_reason"] = stop_reason
                    yield out

        except EngineDeadError as e:
            logger.error(f"vLLM EngineDeadError: {e}")
            logger.warning("Initiating Dynamo Runtime shutdown.")
            self.runtime.shutdown()
            os._exit(1)
        finally:
            if gen is not None:
                await gen.aclose()


class DecodeWorkerHandler(BaseWorkerHandler):
    def __init__(
        self,
        runtime,
        config: Config,
        engine,
        default_sampling_params,
        model_max_len: int | None = None,
        model_config: ModelConfig | None = None,
        enable_multimodal: bool = False,
        generate_endpoint=None,
        use_vllm_tokenizer: bool = False,
        shutdown_event: asyncio.Event | None = None,
        enable_frontend_decoding: bool = False,
        encode_worker_client: Client | None = None,
        first_token_source: Any | None = None,
    ):
        super().__init__(
            runtime,
            config,
            engine,
            default_sampling_params,
            model_max_len=model_max_len,
            model_config=model_config,
            enable_multimodal=enable_multimodal,
            generate_endpoint=generate_endpoint,
            use_vllm_tokenizer=use_vllm_tokenizer,
            shutdown_event=shutdown_event,
            enable_frontend_decoding=enable_frontend_decoding,
            encode_worker_client=encode_worker_client,
        )
        self._first_token_source = first_token_source
        self._external_encoder_handoff_consumer: Optional[
            ExternalEncoderHandoffConsumer
        ] = None

    async def generate(self, request, context):
        normalize_request_token_ids(request)
        settings = _backend_metadata_upload_settings(request)
        if settings is not None and "kind" in settings and self.use_vllm_tokenizer:
            raise InvalidArgument("artifact capture requires token-in/token-out mode")
        # Use context ID for request tracking and correlation
        request_id = context.id()
        logger.debug(f"Decode Request ID: {request_id}")
        routing = request.get("routing") or {}
        if self._first_token_source is not None:
            self._first_token_source.bind(context, routing.get("dp_rank"))
        self._multimodal_request_processor.validate_multimodal_request(request)
        first_token = True
        first_token_output_seen = False
        nvtx_stages = _nvtx.handler_stages(
            (
                "decode"
                if self.config.disaggregation_mode == DisaggregationMode.DECODE
                else "aggregated"
            ),
            request_id,
        )
        try:
            with time_and_log_code_section(
                f"[DECODE] request: {request_id} generate"
            ) as decode_timer:
                if (
                    self.use_vllm_tokenizer
                    and request.get("encoder_result") is not None
                ):
                    yield {
                        "finish_reason": (
                            "error: external encoder results require token-in/token-out "
                            "mode"
                        ),
                        "index": 0,
                        "token_ids": [],
                    }
                    return
                if self.use_vllm_tokenizer:
                    # Text-in-text-out mode: use InputParamManager and OpenAI-compatible format
                    generator = self._generate_text_mode(
                        request, context, request_id, nvtx_stages=nvtx_stages
                    )
                else:
                    # Token-in-token-out mode: internal protocol format
                    generator = self._generate_token_mode(
                        request, context, request_id, nvtx_stages=nvtx_stages
                    )

                async with (
                    aclosing(generator),
                    aclosing(
                        _translate_vllm_client_errors(generator, request, request_id)
                    ) as translated,
                ):
                    async for chunk in translated:
                        if first_token:
                            decode_timer.stop_interval()
                            first_token = False
                        if not self.use_vllm_tokenizer and not first_token_output_seen:
                            token_ids = chunk.get("token_ids") or []
                            if token_ids:
                                first_token_output_seen = True
                                context.notify_first_token()
                        yield chunk
        finally:
            nvtx_stages.close()

    async def _assemble_custom_encoder_prompt(
        self,
        request: Dict[str, Any],
        request_id: str,
    ) -> EmbedsPrompt | TokensPrompt | None:
        """Run the in-process CustomEncoder and prepare its engine prompt.

        The CustomEncoder consumes image URLs directly and emits artifacts.
        Returns the prepared prompt when images are present, or ``None`` for a
        text-only request with nothing to assemble (non-image modalities are
        rejected below).

        Raises:
            InvalidArgument: the request's multimodal payload is malformed in a
                way checked for directly below. The frontend maps this to HTTP
                400 and forwards the message verbatim, so both messages are
                built here and never interpolate foreign text.
            Exception: whatever the encoder or adapter raised, unchanged. The
                bindings map the exception type to a ``BackendError``, so a
                validation fault (``ValueError``/``TypeError``, which is what
                the adapters raise) still reaches the caller as a 400, while a
                timeout, CUDA fault, or cancellation keeps its own type and its
                retry semantics.
        """
        # Internal invariant: callers guard on `self._custom_encoder is not None`
        # before reaching here. Use an explicit raise (not assert, which is
        # stripped under `python -O`) so a future mis-wire fails loudly.
        if self._custom_encoder is None:
            raise RuntimeError(
                "_assemble_custom_encoder_prompt called without a CustomEncoder"
            )
        if self._custom_encoder_adapter is None:
            raise RuntimeError(
                "_assemble_custom_encoder_prompt called without an adapter"
            )
        mm_map = request.get("multi_modal_data") or {}
        # CustomEncoder handles images only. Reject any non-image modality
        # (video/audio/...) explicitly instead of silently dropping it.
        unsupported = sorted(k for k in mm_map if k != IMAGE_URL_KEY and mm_map.get(k))
        if unsupported:
            msg = (
                "CustomEncoder supports image inputs only; got "
                f"unsupported multimodal data: {unsupported}"
            )
            logger.error("Request %s: %s", request_id, msg)
            raise InvalidArgument(msg)

        image_items = mm_map.get(IMAGE_URL_KEY) or []
        image_urls = [
            item[URL_VARIANT_KEY]
            for item in image_items
            if isinstance(item, dict) and URL_VARIANT_KEY in item
        ]
        if len(image_urls) != len(image_items):
            # At least one image item was malformed — not a dict with a 'Url'
            # key (e.g. a pre-'Decoded' variant the CustomEncoder can't take).
            # Reject the whole request instead of silently dropping images.
            msg = (
                "CustomEncoder received image multimodal data but only "
                f"{len(image_urls)} of {len(image_items)} item(s) had a usable "
                "'Url'; each item must be a dict with a 'Url' key"
            )
            logger.error("Request %s: %s", request_id, msg)
            raise InvalidArgument(msg)

        if not image_urls:
            # No image items at all — and non-image modalities were already
            # rejected above — so there is nothing to assemble → text-only.
            return None

        token_ids: list[int] = request.get("token_ids") or []
        try:
            # AsyncVisionEncoder preprocesses off-thread; its ThreadedMicroBatcher
            # coalesces concurrent calls onto one dedicated actor thread.
            artifacts = await self._custom_encoder.encode(image_urls)
            prepared = self._custom_encoder_adapter.prepare_prompt(
                token_ids,
                artifacts,
            )
        except Exception:
            # Log with the traceback here — this is the last frame that knows
            # which request and which encoder — then re-raise unchanged.
            #
            # Deliberately not converted to `InvalidArgument`: adapter
            # `ValueError`/`TypeError` map to 400, but with a generic
            # body — only `InvalidArgument` carries its message to the client.
            # Coercing the rest would relabel timeouts, CUDA faults, batcher shutdown
            # and cancellations as client errors, suppressing retries — and since
            # `encode()` is co-batched, it could blame a caller for a failure
            # that originated in someone else's request.
            logger.exception("Request %s: CustomEncoder failed", request_id)
            raise

        logger.debug(
            "Request %s: CustomEncoder prepared prompt for %d image(s)",
            request_id,
            len(artifacts),
        )
        return prepared

    async def _assemble_external_encoder_prompt(
        self,
        request: Dict[str, Any],
        request_id: str,
    ) -> EmbedsPrompt:
        """Decode an external encoder result and prepare the vLLM prompt."""

        conflicts = external_encoder_request_conflicts(request)

        if conflicts:
            raise InvalidArgument(
                "encoder_result is authoritative and cannot be combined with "
                "multimodal inputs, transfer data, or routing metadata: "
                f"{sorted(conflicts)}"
            )
        encoder_result = request.get("encoder_result")
        if not isinstance(encoder_result, Mapping):
            raise InvalidArgument("encoder_result must be an object")
        token_ids = request.get("token_ids")
        if not isinstance(token_ids, list):
            raise InvalidArgument("external encoder results require token_ids")
        if self._external_encoder_handoff_consumer is None:
            self._external_encoder_handoff_consumer = ExternalEncoderHandoffConsumer(
                self.model_config,
                self.config.engine_args,
            )
        prompt = await asyncio.to_thread(
            self._external_encoder_handoff_consumer.prepare_prompt,
            encoder_result,
            token_ids,
        )

        logger.debug("Request %s: prepared external encoder prompt", request_id)
        return prompt

    async def _generate_token_mode(
        self, request, context, request_id, nvtx_stages=_nvtx.NO_STAGES
    ):
        """Generate tokens using internal protocol format (token-in-token-out)."""
        # Firstly extract disaggregated params from prefill result if available
        prefill_result = request.get("prefill_result")
        if prefill_result and isinstance(prefill_result, dict):
            # `disaggregated_params` may be explicitly None (prefill error path,
            # or _build_disaggregated_params returning None when empty), so use
            # `or {}` rather than a .get default — the default only applies when
            # the key is absent, not when it is present-but-None.
            disaggregated_params = prefill_result.get("disaggregated_params") or {}
            kv_params = disaggregated_params.get("kv_transfer_params")
        else:
            kv_params = None

        mode = cast(DisaggregationMode, self.config.disaggregation_mode)
        if mode == DisaggregationMode.DECODE and BYPASS_REMOTE_PREFILL_ANNOTATION in (
            request.get("annotations") or []
        ):
            logger.debug(
                "DECODE: conditional-disagg bypass annotation present; "
                "running request as AGG (prefill+decode on this worker)."
            )
            mode = DisaggregationMode.AGGREGATED
        has_external_encoder_result = request.get("encoder_result") is not None
        if has_external_encoder_result and mode != DisaggregationMode.AGGREGATED:
            yield {
                "finish_reason": (
                    "error: external encoder results currently require an "
                    "aggregated vLLM worker"
                ),
                "index": 0,
                "token_ids": [],
            }
            return
        has_mm_data = request.get("multi_modal_data") is not None
        assembled_prompt: EmbedsPrompt | TokensPrompt | None = None
        engine_generate_input = None
        extra_args = request.get("extra_args")
        if isinstance(extra_args, dict) and "vllm_tito" in extra_args:
            engine_generate_input = adapt_engine_generate_request(
                request,
                enable_multimodal=self._multimodal_request_processor.enable_multimodal,
                decode_capable=mode != DisaggregationMode.PREFILL,
                allow_multimodal_features=mode == DisaggregationMode.AGGREGATED,
                vllm_config=self.engine_client.vllm_config,
                default_sampling_params=self.default_sampling_params,
                max_output_tokens=self.max_output_tokens,
            )

        if has_external_encoder_result:
            assembled_prompt = await self._assemble_external_encoder_prompt(
                request, request_id
            )
            multi_modal_data = None
            mm_processor_kwargs = None
            pre_rendered = None
        elif engine_generate_input is not None and not has_mm_data:
            multi_modal_data = None
            mm_processor_kwargs = None
            pre_rendered = engine_generate_input.prompt
        elif (
            mode == DisaggregationMode.AGGREGATED
            and self._custom_encoder is not None
            and has_mm_data
        ):
            # A configured CustomEncoder owns the aggregated image path. Bypass
            # raw-media loading and let its decoder-selected adapter prepare the
            # final engine prompt.
            # Failures propagate as exceptions; the bindings map the type to a
            # typed backend error, so an input fault answers 400 with its
            # message and an engine fault stays a retryable 5xx.
            assembled_prompt = await self._assemble_custom_encoder_prompt(
                request,
                request_id,
            )
            multi_modal_data = None
            mm_processor_kwargs = None
            pre_rendered = None
            custom_data = None
            mm_uuids = None
        else:
            try:
                prepared_input = await self._multimodal_request_processor.prepare_input(
                    request,
                    request_id,
                    context,
                    mode,
                )
            except (MissingMultimodalHandoffError, MultimodalTransferError) as exc:
                logger.error("Request %s: %s", request_id, exc)
                yield {
                    "finish_reason": f"error: {exc}",
                    "index": 0,
                    "token_ids": [],
                }
                return

            request = prepared_input.request
            multi_modal_data = prepared_input.multi_modal_data
            mm_processor_kwargs = prepared_input.mm_processor_kwargs
            pre_rendered = prepared_input.pre_rendered_prompt
            custom_data = prepared_input.custom_data
            mm_uuids = prepared_input.mm_uuids

        # Build prompt from request. `prompt` is either a pre-rendered
        # MultiModalInput dict (fast path) or a TokensPrompt/EmbedsPrompt from
        # `_build_prompt_from_request`. Declare as Any so mypy accepts both
        # branches without spelling out the full union.
        prompt: Any
        with _nvtx.annotate("mm_backend:build_prompt", color="yellow"):
            if assembled_prompt is not None:
                prompt = assembled_prompt
            elif pre_rendered is not None:
                # pre_rendered is a MultiModalInput dict with "type": "multimodal".
                # The engine's InputProcessor.process_inputs() will see the "type"
                # key and skip the HF processor entirely.
                prompt = pre_rendered
                logger.debug(
                    "[mm-routing] Request %s: using pre-rendered MultiModalInput",
                    request_id,
                )
            else:
                prompt = self._build_prompt_from_request(
                    request,
                    request_id,
                    multi_modal_data,
                    mm_processor_kwargs=mm_processor_kwargs,
                    custom_data=custom_data,
                    mm_uuids=mm_uuids,
                )

        _apply_nvext_cache_salt(request, prompt)

        # Build sampling params from request
        sampling_params = (
            engine_generate_input.sampling_params
            if engine_generate_input is not None
            else build_sampling_params(
                request,
                self.default_sampling_params,
                self.model_max_len,
                enable_rl=self.config.enable_rl,
                max_output_tokens=self.max_output_tokens,
            )
        )
        self._validate_structural_tag_backend(sampling_params)

        if kv_params is not None:
            _update_kv_transfer_params(sampling_params, kv_params)
            logger.debug(
                f"Using disaggregated params from prefill for request {request_id}"
            )
        prefill_prompt_tokens_details = (
            prefill_result.get("prompt_tokens_details") if prefill_result else None
        )

        routing = request.get("routing") or {}
        dp_rank = self._to_local_dp_rank(routing.get("dp_rank"))
        priority = (
            engine_generate_input.priority
            if engine_generate_input is not None
            else -int(routing.get("priority", 0))
        )

        trace_headers = context.trace_headers()
        reasoning_ended, reasoning_parser_kwargs = _request_reasoning_metadata(request)
        session_id = session_id_from_request(request)
        # For P/D, apply hints only to prefill workers (kv_params is None).
        kv_hints = _build_vllm_kv_hints(request) if kv_params is None else None

        client_logprob_width = sampling_params.logprobs
        artifact_forced_logprobs = False
        artifact_session = None
        artifact_session_factory: Callable[[], Any] | None = None
        artifact_settings = _backend_metadata_upload_settings(request)
        if artifact_settings is not None and "kind" in artifact_settings:
            from dynamo.artifacts.vllm.capture import (
                CaptureCapacityError,
                VllmArtifactSession,
            )

            if (
                mode != DisaggregationMode.AGGREGATED
                or engine_generate_input is not None
            ):
                raise InvalidArgument(
                    "artifact capture currently requires aggregated token-mode generation"
                )
            contents = artifact_settings.get("contents", [])
            requested_contents = contents if isinstance(contents, list) else []
            needs_logprobs = any(
                name in requested_contents
                for name in ("selected_logprobs", "topk_logprobs")
            )
            if needs_logprobs:
                if sampling_params.logprobs == -1 or getattr(
                    sampling_params, "logprob_token_ids", None
                ):
                    raise InvalidArgument(
                        "artifact logprobs do not support full-vocabulary or custom-token selection"
                    )
                sampling_params.logprobs = max(1, sampling_params.logprobs or 0)
                sampling_params.__post_init__()
                artifact_forced_logprobs = (
                    sampling_params.logprobs != client_logprob_width
                )
            prompt_ids = (
                prompt.get("prompt_token_ids") if isinstance(prompt, dict) else None
            )
            if prompt_ids is None or has_mm_data or has_external_encoder_result:
                raise InvalidArgument("artifact capture requires an exact token prompt")
            artifact_runtime = None
            if artifact_settings.get("mode") != "inline_base64":
                # Object-store delivery needs opendal from the optional
                # artifact-delivery extra, so load it only for these requests.
                from dynamo.artifacts.runtime import (
                    ArtifactAuthorityClosed,
                    configured_artifact_runtime,
                )
                from dynamo.artifacts.storage import ArtifactStorageError

                artifact_runtime = configured_artifact_runtime()
                if artifact_runtime is None:
                    raise InvalidArgument(
                        "artifact delivery authority is not configured"
                    )

            def create_artifact_session():
                try:
                    return VllmArtifactSession.from_request(
                        request,
                        prompt_token_count=len(prompt_ids),
                        max_tokens=sampling_params.max_tokens,
                        choice_count=sampling_params.n,
                        route_capture_enabled=bool(
                            getattr(
                                self.engine_args, "enable_return_routed_experts", False
                            )
                        ),
                        router_profile=self.artifact_router_profile,
                        token_start=(
                            getattr(sampling_params, "routed_experts_prompt_start", 0)
                            if "moe_routes" in requested_contents
                            and getattr(
                                sampling_params, "routed_experts_prompt_start", None
                            )
                            is not None
                            else 0
                        ),
                        logprob_width=(
                            max(1, sampling_params.logprobs or 0)
                            if needs_logprobs
                            else 1
                        ),
                        runtime=artifact_runtime,
                    )
                except CaptureCapacityError as exc:
                    raise WorkerOverloaded(str(exc)) from None
                except ValueError as exc:
                    if artifact_runtime is not None and isinstance(
                        exc, ArtifactAuthorityClosed
                    ):
                        raise WorkerOverloaded(str(exc)) from None
                    raise InvalidArgument(str(exc)) from None
                except RuntimeError as exc:
                    # Storage policy rejects the requested destination before
                    # inference with a credential-safe message.
                    if (
                        artifact_runtime is not None
                        and isinstance(exc, ArtifactStorageError)
                        and exc.code
                        in ("invalid_target", "destination_denied", "expired")
                    ):
                        raise InvalidArgument(str(exc)) from None
                    raise

            artifact_session_factory = create_artifact_session

        (
            admission_stack,
            lora_request,
            runtime_lora,
        ) = await self._prepare_lora_admission(request, request_id, context)
        async with admission_stack:
            if artifact_session_factory is not None:
                artifact_session = admission_stack.enter_context(
                    closing(artifact_session_factory())
                )

            return_token_ids = (
                engine_generate_input is not None
                and engine_generate_input.return_token_ids
            )
            if return_token_ids and prompt.get("multi_modal_data"):
                # Expand images to return their positions in the prompt.
                (prompt,) = await self.engine_client.renderer.render_cmpl_async(
                    [prompt]
                )

            async with self._abort_monitor(context, request_id):
                # nvext.engine_data opt-in: if the client requested
                # `nvext.extra_fields=["engine_data"]`, we accumulate
                # per-chunk token_ids and logprobs and attach them to the
                # FINAL chunk (the one carrying `finish_reason`). The Rust
                # frontend's response builder (delta.rs) gates emission via
                # `NvExtResponseFieldSelection.engine_data` so this payload
                # only reaches clients that asked for it.
                want_engine_data = _nvext_extra_field_requested(request, "engine_data")
                # Fallback when the engine does not report prompt IDs. MITO
                # image expansion can change these during engine preprocessing.
                request_prompt_token_ids = (
                    _prompt_token_ids_for_engine_data(request, prompt)
                    if want_engine_data
                    else None
                )
                response_placeholders = (
                    response_mm_placeholders(prompt) if return_token_ids else None
                )
                accumulated_token_ids: dict[int, list[int]] = {}
                accumulated_log_probs: dict[int, list[float]] = {}
                try:
                    token_generator = self.generate_tokens(
                        prompt,
                        sampling_params,
                        request_id,
                        data_parallel_rank=dp_rank,
                        lora_request=lora_request,
                        runtime_lora=runtime_lora,
                        admission_id=admission_stack.admission_id,
                        trace_headers=trace_headers,
                        priority=priority,
                        reasoning_ended=reasoning_ended,
                        reasoning_parser_kwargs=reasoning_parser_kwargs,
                        session_id=session_id,
                        # Transferred prefill KV counts as cached in vLLM, so a
                        # decode attempt's count would not be local reuse.
                        report_kv_cache_hit=kv_params is None,
                        want_engine_data=want_engine_data or return_token_ids,
                        kv_hints=kv_hints,
                        artifact_session=artifact_session,
                        nvtx_stages=nvtx_stages,
                        emit_routed_experts=(
                            artifact_session is None
                            or want_engine_data
                            or _nvext_extra_field_requested(request, "routed_experts")
                        ),
                    )
                    await admission_stack.enter_async_context(aclosing(token_generator))
                    async for tok in token_generator:
                        if artifact_forced_logprobs:
                            if client_logprob_width is None:
                                tok = {
                                    key: value
                                    for key, value in tok.items()
                                    if key not in ("log_probs", "top_logprobs")
                                }
                            elif client_logprob_width == 0 and "top_logprobs" in tok:
                                tok = {
                                    **tok,
                                    "top_logprobs": [[] for _ in tok["token_ids"]],
                                }
                        if prefill_result is not None and "completion_usage" in tok:
                            tok["completion_usage"][
                                "prompt_tokens_details"
                            ] = prefill_prompt_tokens_details

                        if want_engine_data:
                            _accumulate_engine_data(
                                tok,
                                request_prompt_token_ids,
                                accumulated_token_ids,
                                accumulated_log_probs,
                            )
                        if response_placeholders is not None:
                            tok.setdefault("engine_data", {})[
                                "mm_placeholders"
                            ] = response_placeholders
                            response_placeholders = None
                        yield tok
                except EngineDeadError as e:
                    logger.error(f"vLLM EngineDeadError: {e}")
                    logger.warning("Initiating Dynamo Runtime shutdown.")
                    self.runtime.shutdown()
                    os._exit(1)

    async def _generate_text_mode(
        self, request, context, request_id, nvtx_stages=_nvtx.NO_STAGES
    ):
        """Generate text using OpenAI-compatible format (text-in-text-out)."""
        # Get text input using InputParamManager
        input_data = self.input_param_manager.get_input_param(
            request, use_tokenizer=True
        )

        # Build prompt for vLLM
        if isinstance(input_data, list):
            prompt = TokensPrompt(prompt_token_ids=input_data)
        else:
            prompt = TextPrompt(prompt=input_data)

        _apply_nvext_cache_salt(request, prompt)

        # Build sampling params from OpenAI-style request
        sampling_params = build_sampling_params_openai(
            request, self.default_sampling_params
        )
        self._cap_sampling_params(sampling_params)

        routing = request.get("routing") or {}
        dp_rank = self._to_local_dp_rank(routing.get("dp_rank"))
        priority = -int(routing.get("priority", 0))
        openai_request_id = request.get("id") or request.get("request_id", request_id)
        model_name = request.get("model") or self._served_model_name
        previous_text_per_choice: dict[int, str] = {}
        first_token_output_seen = False

        trace_headers = context.trace_headers()
        session_id = session_id_from_request(request)
        kv_hints = _build_vllm_kv_hints(request)

        async with self._abort_monitor(context, request_id):
            try:
                nvtx_stages.engine_start()
                gen = self.engine_client.generate(
                    prompt,
                    sampling_params,
                    request_id,
                    data_parallel_rank=dp_rank,
                    trace_headers=trace_headers,
                    priority=priority,
                    session_id=session_id,
                    **({"kv_hints": kv_hints} if kv_hints is not None else {}),
                )

                async for res in gen:
                    if nvtx_stages.first_output_pending:
                        nvtx_stages.first_output()
                    if not res.outputs:
                        yield {
                            "id": openai_request_id,
                            "created": int(time.time()),
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ""},
                                    "finish_reason": "error",
                                }
                            ],
                        }
                        break

                    for output in res.outputs:
                        if not first_token_output_seen and getattr(
                            output, "token_ids", None
                        ):
                            first_token_output_seen = True
                            context.notify_first_token()
                        output_idx = getattr(output, "index", 0) or 0
                        previous_text = previous_text_per_choice.get(output_idx, "")
                        # Calculate the delta text (new text since last chunk)
                        delta_text = output.text[len(previous_text) :]

                        choice_data = {
                            "index": output_idx,
                            "delta": {
                                "role": "assistant",
                                "content": delta_text,
                            },
                            "finish_reason": normalize_finish_reason(
                                output.finish_reason
                            ),
                        }

                        chunk = {
                            "id": openai_request_id,
                            "created": int(time.time()),
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [choice_data],
                        }

                        if output.finish_reason:
                            chunk["usage"] = BaseWorkerHandler._build_completion_usage(
                                request_output=res,
                            )

                        yield chunk
                        previous_text_per_choice[output_idx] = output.text

            except EngineDeadError as e:
                logger.error(f"vLLM EngineDeadError: {e}")
                logger.warning("Initiating Dynamo Runtime shutdown.")
                self.runtime.shutdown()
                os._exit(1)


class PrefillWorkerHandler(BaseWorkerHandler):
    def __init__(
        self,
        runtime,
        config: Config,
        engine,
        default_sampling_params,
        model_max_len: int | None = None,
        model_config: ModelConfig | None = None,
        enable_multimodal: bool = False,
        generate_endpoint=None,
        use_vllm_tokenizer: bool = False,
        shutdown_event: asyncio.Event | None = None,
        enable_frontend_decoding: bool = False,
        encode_worker_client: Client | None = None,
    ):
        super().__init__(
            runtime,
            config,
            engine,
            default_sampling_params,
            model_max_len=model_max_len,
            model_config=model_config,
            enable_multimodal=enable_multimodal,
            generate_endpoint=generate_endpoint,
            use_vllm_tokenizer=use_vllm_tokenizer,
            shutdown_event=shutdown_event,
            enable_frontend_decoding=enable_frontend_decoding,
            encode_worker_client=encode_worker_client,
        )

        self._multimodal_request_processor.initialize_prefill_handoff()

    async def generate(self, request, context):
        normalize_request_token_ids(request)
        # Use context ID for request tracking and correlation with decode phase
        settings = _backend_metadata_upload_settings(request)
        if settings is not None and "kind" in settings:
            raise InvalidArgument(
                "artifact capture is unavailable on a prefill-only worker"
            )
        request_id = context.id()
        logger.debug("Prefill Request ID: %s", request_id)
        self._multimodal_request_processor.validate_multimodal_request(request)

        nvtx_stages = _nvtx.handler_stages("prefill", request_id)
        try:
            # Token-in-token-out mode: internal protocol format
            with time_and_log_code_section(f"[PREFILL] request: {request_id} generate"):
                generator = self._generate_token_mode(
                    request, context, request_id, nvtx_stages=nvtx_stages
                )
                async with (
                    aclosing(generator),
                    aclosing(
                        _translate_vllm_client_errors(generator, request, request_id)
                    ) as translated,
                ):
                    async for chunk in translated:
                        yield chunk
        finally:
            nvtx_stages.close()

    def _prefill_kv_protocol(
        self, is_local_probe: bool, sampling_params
    ) -> "KvConnectorProtocol | None":
        """The KV connector for this request, or None for a local health probe.

        A probe runs on this worker and no decode worker consumes it, so it must
        not ask for a handoff. Any caller-supplied transfer parameters are
        dropped as well.
        """
        if is_local_probe:
            if sampling_params.extra_args is not None:
                sampling_params.extra_args = dict(sampling_params.extra_args)
                sampling_params.extra_args.pop(_KV_TRANSFER_PARAMS_EXTRA_ARGS_KEY, None)
            return None

        # One protocol instance per request; carries per-request state
        # (e.g. Mooncake's transfer_id) into the response loop.
        kv_protocol = make_kv_connector_protocol(self.engine_client.vllm_config)
        _update_kv_transfer_params(
            sampling_params,
            kv_protocol.prefill_request_kv_transfer_params(),
        )
        return kv_protocol

    def _prefill_disaggregated_params(
        self,
        kv_protocol: "KvConnectorProtocol | None",
        res,
        multi_modal_data,
        mm_processor_kwargs,
    ) -> "Dict[str, Any] | None":
        """The handoff field for the response, or None when there is no handoff.

        Only one result is generated per prefill request, so the embedding
        params are built here without further conditionals.
        """
        if kv_protocol is None:
            return None
        embedding_params = self._multimodal_request_processor.build_prefill_handoff(
            multi_modal_data=multi_modal_data,
            prompt_token_ids=list(res.prompt_token_ids or []),
            mm_processor_kwargs=mm_processor_kwargs,
        )
        return self._build_disaggregated_params(
            kv_protocol.decode_request_kv_transfer_params(res),
            embedding_params,
        )

    async def _generate_token_mode(
        self, request, context, request_id, nvtx_stages=_nvtx.NO_STAGES
    ):
        """Generate prefill using internal protocol format (token-in-token-out)."""
        # Read the marker first: input preparation below can replace the request.
        is_local_probe = is_probe(request)
        prepared_input = await self._multimodal_request_processor.prepare_input(
            request,
            request_id,
            context,
            DisaggregationMode.PREFILL,
        )
        request = prepared_input.request
        multi_modal_data = prepared_input.multi_modal_data
        mm_processor_kwargs = prepared_input.mm_processor_kwargs

        # Build prompt from request (handles both prompt_embeds and token_ids)
        prompt = self._build_prompt_from_request(
            request,
            request_id,
            multi_modal_data,
            log_prefix="Prefill ",
            mm_processor_kwargs=mm_processor_kwargs,
            mm_uuids=prepared_input.mm_uuids,
        )

        _apply_nvext_cache_salt(request, prompt)

        # Prefill generates only 1 token. Cap it before the builder, whose vLLM
        # checks reject a client min_tokens above max_tokens=1.
        stop_conditions = {
            **(request.get("stop_conditions") or {}),
            "max_tokens": 1,
            "min_tokens": 1,
        }
        sampling_params = build_sampling_params(
            {**request, "stop_conditions": stop_conditions},
            self.default_sampling_params,
            self.model_max_len,
            enable_rl=self.config.enable_rl,
            max_output_tokens=self.max_output_tokens,
        )
        self._validate_structural_tag_backend(sampling_params)

        kv_protocol = self._prefill_kv_protocol(is_local_probe, sampling_params)

        routing = request.get("routing") or {}
        dp_rank = self._to_local_dp_rank(routing.get("dp_rank"))
        priority = -int(routing.get("priority", 0))

        trace_headers = context.trace_headers()
        reasoning_ended, reasoning_parser_kwargs = _request_reasoning_metadata(request)
        session_id = session_id_from_request(request)
        kv_hints = _build_vllm_kv_hints(request)

        # Establish cleanup ownership before resolution can record a pending lease.
        model_name = request.get("model")
        (
            admission_stack,
            lora_request,
            runtime_lora,
        ) = await self._prepare_lora_admission(request, request_id, context)

        async with (
            admission_stack,
            self._abort_monitor(context, request_id, is_prefill=True),
        ):
            if lora_request:
                logger.info(
                    "Prefill request %s will use LoRA adapter %s (ID: %s)",
                    request_id,
                    lora_request.lora_name,
                    lora_request.lora_int_id,
                )
            else:
                logger.debug(
                    f"Prefill request {request_id} has no LoRA specified (model: {model_name})"
                )
            try:

                def create_engine_generator(admitted_lora_request):
                    # Mark the engine call after LoRA admission, so lock waits
                    # stay in prepare rather than first_output.
                    nvtx_stages.engine_start()
                    return self.engine_client.generate(
                        prompt,
                        sampling_params,
                        request_id,
                        data_parallel_rank=dp_rank,
                        lora_request=admitted_lora_request,
                        trace_headers=trace_headers,
                        priority=priority,
                        session_id=session_id,
                        **({"kv_hints": kv_hints} if kv_hints is not None else {}),
                        **_engine_generate_reasoning_kwargs(
                            reasoning_ended,
                            reasoning_parser_kwargs,
                        ),
                    )

                gen = self._generate_with_lora_admission_lock(
                    lora_request,
                    create_engine_generator,
                    request_id=request_id,
                    admission_id=admission_stack.admission_id,
                    runtime_lora=runtime_lora,
                )
            except EngineDeadError as e:
                logger.error(f"vLLM EngineDeadError: {e}")
                logger.warning("Initiating Dynamo Runtime shutdown.")
                self.runtime.shutdown()
                os._exit(1)

            await admission_stack.enter_async_context(aclosing(gen))
            async for res in gen:
                if nvtx_stages.first_output_pending:
                    nvtx_stages.first_output()
                logger.debug(f"kv transfer params: {res.kv_transfer_params}")

                token_ids = res.outputs[0].token_ids if res.outputs else []

                output: Dict[str, Any] = {
                    "token_ids": list(token_ids),
                    "disaggregated_params": self._prefill_disaggregated_params(
                        kv_protocol,
                        res,
                        multi_modal_data,
                        mm_processor_kwargs,
                    ),
                    "completion_usage": BaseWorkerHandler._build_completion_usage(
                        request_output=res,
                    ),
                }
                # Parallel samples make the count unreliable; see generate_tokens.
                kv_cache_hit = (
                    BaseWorkerHandler._kv_cache_hit_engine_data(res)
                    if sampling_params.n == 1
                    else {}
                )
                if kv_cache_hit:
                    output["engine_data"] = {"kv_cache_hit": kv_cache_hit}

                # Log prefill completion with LoRA info
                self._log_with_lora_context(
                    "Prefill completed for request {request_id}{lora_info}: "
                    "generated {token_count} token(s), has_kv_params={has_kv_params}",
                    request_id,
                    lora_request,
                    level="info" if lora_request else "debug",
                    token_count=len(token_ids),
                    has_kv_params=res.kv_transfer_params is not None,
                )

                yield output

    def _build_disaggregated_params(
        self, kv_transfer_params, embedding_params=None, expanded_prompt_token_ids=None
    ):
        disaggregated_params = {}
        if kv_transfer_params is not None:
            disaggregated_params["kv_transfer_params"] = kv_transfer_params
        if embedding_params is not None:
            disaggregated_params["embedding_params"] = embedding_params
        if expanded_prompt_token_ids is not None:
            disaggregated_params[
                "expanded_prompt_token_ids"
            ] = expanded_prompt_token_ids

        return disaggregated_params if disaggregated_params else None


class EmbeddingWorkerHandler:
    """Standalone handler for OpenAI /v1/embeddings requests on vLLM.

    Does NOT inherit BaseWorkerHandler. The base class does generation-only
    init (media loaders, KV-block lookup via get_dp_range_for_worker, embedding
    cache manager) that would either fail or be meaningless on a pooling
    engine. Embedding inference is a single forward pass with no KV cache and
    no streamed decode. Multimodal input arrives as vLLM's chat-style
    ``messages`` and is rendered by vLLM's own renderer, which loads the media.
    """

    def __init__(
        self,
        runtime,
        engine: Any,
        config: Config,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        self.runtime = runtime
        self.engine_client = engine
        self.config = config
        self.shutdown_event = shutdown_event
        # Dead-engine detection: VllmEngineMonitor polls AsyncLLM and triggers
        # shutdown_event + process exit on EngineDeadError. Without this, a
        # crashed pooling engine leaves the endpoint registered and serves
        # failures.
        self.engine_monitor = VllmEngineMonitor(runtime, engine, shutdown_event)
        logger.info("Embedding worker handler initialized")

    def cleanup(self) -> None:
        """Release resources owned by this handler.

        AsyncLLM lifecycle is owned by the worker factory / runtime; the
        engine monitor cancels its background tasks via ``__del__``.
        """
        return None

    async def _monitor_abort(self, context: Context, request_id: str) -> None:
        """Background task: abort the encode if context is cancelled or
        shutdown_event fires. Raises EngineShutdown on shutdown so the
        ``_abort_monitor`` context manager can propagate it.

        Mirrors ``BaseWorkerHandler._monitor_abort`` but trimmed for the
        embedding path (no ``is_prefill``).
        """
        shutdown_task: Optional[asyncio.Task] = None
        wait_for: list[Any] = []
        try:
            # `list[Any]` mirrors BaseWorkerHandler._monitor_abort: the
            # iterable mixes the Future from async_killed_or_stopped() with
            # the Task from shutdown_event.wait().
            wait_for.append(context.async_killed_or_stopped())
            if self.shutdown_event is not None:
                shutdown_task = asyncio.create_task(self.shutdown_event.wait())
                wait_for.append(shutdown_task)

            done, pending = await asyncio.wait(
                wait_for, return_when=asyncio.FIRST_COMPLETED
            )

            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            logger.debug(f"Aborting embedding request ID: {request_id}")
            try:
                await asyncio.shield(self.engine_client.abort(request_id))
            except asyncio.CancelledError:
                logger.debug(
                    f"Abort shielded from cancellation for embedding request "
                    f"{request_id}, continuing in background"
                )

            if shutdown_task is not None and shutdown_task in done:
                raise EngineShutdown("Engine was shut down during embedding.")
        except asyncio.CancelledError:
            pass
        except EngineShutdown:
            raise
        except Exception as e:
            # Unexpected failure in the monitor task — log and propagate so
            # `_abort_monitor.__aexit__` surfaces it via ``task.result()``
            # rather than silently leaving the encode unmanaged.
            logger.error(
                f"Error in embedding abort monitor for request {request_id}: {e}"
            )
            raise
        finally:
            to_drain = []
            for task in wait_for:
                if not task.done():
                    task.cancel()
                    to_drain.append(task)
            if to_drain:
                await asyncio.gather(*to_drain, return_exceptions=True)

    @asynccontextmanager
    async def _abort_monitor(self, context: Context, request_id: str):
        """Create + tear down an abort monitor task around one encode call.

        On exit, re-raises EngineShutdown if the monitor caught a shutdown.
        """
        task = asyncio.create_task(self._monitor_abort(context, request_id))
        try:
            yield task
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            else:
                # Re-raise EngineShutdown if the monitor task raised it.
                task.result()

    async def _render_chat_embedding_input(self, request: dict) -> list[Any]:
        """Render chat-style ``messages`` into one engine prompt per conversation.

        Uses vLLM's own embedding request model and renderer, as ``vllm serve``
        does for ``/v1/embeddings``: the model's chat template (or
        ``--custom-jinja-template``) and multimodal processor see the same
        conversation, and vLLM loads the media of every content part it
        accepts (``image_url``, ``video_url``, ``audio_url``, ``input_audio``),
        subject to the engine's media limits and allowed media sources.

        Input vLLM rejects is a client error rather than a 500. vLLM's typed
        client errors go through ``vllm_client_error_to_http_error``, as on the
        other vLLM request paths: the worker raises their status (422 for
        media that can't be loaded), and the frontend maps it to its error
        class and keeps the message private, since it can name the media URL.
        Other validation failures (a text-only model given media, a malformed
        message) raise ``InvalidArgument``, a 400 with vLLM's message.
        """
        from vllm.entrypoints.pooling.embed.protocol import (
            EmbeddingBatchChatRequest,
            EmbeddingChatRequest,
        )
        from vllm.exceptions import VLLMClientError
        from vllm.renderers.chat_utils import load_chat_template
        from vllm.utils.mistral import is_mistral_tokenizer

        from .errors import vllm_client_error_to_http_error

        messages = request["messages"]
        batched = (
            isinstance(messages, list)
            and bool(messages)
            and isinstance(messages[0], list)
        )
        request_cls = EmbeddingBatchChatRequest if batched else EmbeddingChatRequest
        model_config = self.engine_client.model_config
        renderer = self.engine_client.renderer
        mm_config = model_config.multimodal_config
        try:
            chat_request = request_cls.model_validate(
                {
                    key: request[key]
                    for key in _CHAT_EMBEDDING_REQUEST_FIELDS
                    if request.get(key) is not None
                }
            )
            # ``--custom-jinja-template``, or None for the model's own, as with
            # ``vllm serve`` without ``--chat-template``. vLLM caches the load.
            chat_params = chat_request.build_chat_params(
                load_chat_template(self.config.custom_jinja_template), "auto"
            ).with_defaults(
                {"tokenize": is_mistral_tokenizer(renderer.tokenizer)},
                default_media_io_kwargs=(
                    mm_config.media_io_kwargs if mm_config else None
                ),
            )
            conversations = (
                list(chat_request.messages) if batched else [chat_request.messages]
            )
            # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) omit default_tok_params;
            # remove the 1-arg branch once they ship 0.35.
            if _build_tok_params_accepts_default(type(chat_request)):
                tok_params = chat_request.build_tok_params(
                    model_config, renderer.default_chat_tok_params
                )
            else:
                tok_params = chat_request.build_tok_params(model_config)
            _, engine_prompts = await renderer.render_chat_async(
                conversations,
                chat_params,
                tok_params,
            )
        except VLLMClientError as e:
            raise vllm_client_error_to_http_error(e) from e
        # The other errors vLLM's server answers with 400 (pydantic's
        # ValidationError is a ValueError).
        except (ValueError, TypeError) as e:
            raise InvalidArgument(str(e)) from e
        return list(engine_prompts)

    async def _render_chat_embedding_input_until_stopped(
        self, request: dict, context: Context
    ) -> list[Any]:
        """Render chat-style input unless the request stops first.

        Rendering can download media before any engine request exists, so
        ``_abort_monitor`` has nothing to abort yet. Instead the render is
        raced against the request stopping and the worker shutting down; when
        either wins, the render is canceled and nothing is encoded. Media
        already handed to vLLM's decode thread pool finishes decoding in the
        background. Raises Cancelled if the request stopped (an empty stream
        would aggregate to a successful response with no embeddings), and
        EngineShutdown on shutdown.
        """
        render_task = asyncio.create_task(self._render_chat_embedding_input(request))
        stopped = context.async_killed_or_stopped()
        waiters: list[Any] = [render_task, stopped]
        shutdown_task: Optional[asyncio.Task] = None
        if self.shutdown_event is not None:
            shutdown_task = asyncio.create_task(self.shutdown_event.wait())
            waiters.append(shutdown_task)

        done: set[Any] = set()
        try:
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
            # Also collects a render error nobody will read, so asyncio
            # doesn't log it as never retrieved.
            await asyncio.gather(*waiters, return_exceptions=True)

        if shutdown_task is not None and shutdown_task in done:
            raise EngineShutdown("Engine was shut down during embedding.")
        if stopped in done:
            raise Cancelled("Embedding request stopped while rendering its input")
        return render_task.result()

    async def generate(
        self, request: dict, context: Context
    ) -> AsyncIterator[Dict[str, Any]]:
        """Handle one OpenAI /v1/embeddings request.

        The Rust frontend forwards the request dict directly. Expected keys:
        ``model: str``, ``input: str | list[str] | list[int] | list[list[int]]``.
        Optional ``dimensions`` (Matryoshka dimensionality reduction):
        forwarded to vLLM's pooler, which truncates to N dims and
        re-normalizes; vLLM requires the model to declare Matryoshka support.
        Optional ``encoding_format`` (``"float"`` -- default -- or
        ``"base64"``); when ``"base64"`` is requested, each per-input vector is
        serialized as a base64-encoded string of little-endian ``f32`` bytes
        per the OpenAI spec, so the byte count matches the (possibly reduced)
        dimensionality. Optional ``truncate_prompt_tokens`` is forwarded to
        vLLM's tokenizer path for raw-text inputs. Optional
        ``add_special_tokens`` is also forwarded for raw text; when omitted,
        vLLM's embedding default is retained. Rust-preprocessed and
        caller-supplied token IDs are never modified.

        Instead of ``input``, the request can carry vLLM's chat-style
        ``messages`` (one conversation, or a list of conversations), which may
        contain image, video and audio content parts; see
        ``_render_chat_embedding_input``. Each conversation yields one vector.
        """
        model_name = request.get("model") or self.config.served_model_name or ""
        # Raw OpenAI requests carry 'input' (or chat-style 'messages').
        # Rust-preprocessed embedding requests carry the same logical batch as
        # 'token_ids'.
        token_ids_batch = request.get("token_ids")
        is_tokens_path = token_ids_batch is not None
        messages = None if is_tokens_path else request.get("messages")
        input_field = token_ids_batch if is_tokens_path else request.get("input")
        if input_field is None and messages is None:
            raise InvalidArgument(
                "Embedding request missing required 'input' or 'token_ids' field"
            )

        # Per OpenAI spec, `input` can be:
        #   - str           : single text prompt
        #   - list[str]     : batch of text prompts
        #   - list[int]     : single pre-tokenized prompt (token IDs)
        #   - list[list[int]]: batch of pre-tokenized prompts
        # Token-id forms must be passed to vLLM as TokensPrompt so the engine
        # skips its own tokenizer; the previous str()-coercion path turned
        # `[1, 2, 3]` into three text prompts ("1", "2", "3") instead of one.
        # Chat-style input is rendered below, once its options are validated.
        prompts: list[Any] = (
            [] if messages is not None else _classify_embedding_input(input_field)
        )

        dimensions = request.get("dimensions")
        if dimensions is not None and (
            not isinstance(dimensions, int) or isinstance(dimensions, bool)
        ):
            raise InvalidArgument(
                f"Invalid 'dimensions' type {type(dimensions).__name__}; expected int"
            )
        if dimensions is not None and dimensions < 1:
            raise InvalidArgument(f"dimensions must be >= 1, got {dimensions}")

        # Rust's preprocessed request represents an omitted client format as
        # ``None``. Treat both an absent key and an explicit internal null as
        # the OpenAI default while continuing to reject invalid non-null values.
        encoding_format = request.get("encoding_format")
        if encoding_format is None:
            encoding_format = "float"
        if encoding_format not in ("float", "base64"):
            raise InvalidArgument(
                f"Invalid 'encoding_format' value {encoding_format!r}; "
                "expected 'float' or 'base64'"
            )

        truncate_prompt_tokens = request.get("truncate_prompt_tokens")
        tokenization_kwargs: dict[str, Any] = {}
        if truncate_prompt_tokens is not None:
            if not isinstance(truncate_prompt_tokens, int) or isinstance(
                truncate_prompt_tokens, bool
            ):
                raise InvalidArgument(
                    "Invalid 'truncate_prompt_tokens' type "
                    f"{type(truncate_prompt_tokens).__name__}; expected int"
                )
            if truncate_prompt_tokens < -1:
                raise InvalidArgument(
                    "truncate_prompt_tokens must be >= -1, "
                    f"got {truncate_prompt_tokens}"
                )
            tokenization_kwargs["truncate_prompt_tokens"] = truncate_prompt_tokens

        add_special_tokens = request.get("add_special_tokens")
        if add_special_tokens is not None:
            if not isinstance(add_special_tokens, bool):
                raise InvalidArgument(
                    "Invalid 'add_special_tokens' type "
                    f"{type(add_special_tokens).__name__}; expected bool"
                )
            tokenization_kwargs["add_special_tokens"] = add_special_tokens

        # Request the pooled sentence embedding. With no task, vLLM's
        # encode() resolves to per-token output (the full ``n_tokens x
        # hidden`` hidden-state matrix), so the OpenAI ``/v1/embeddings``
        # response ends up with the wrong shape (dim scales with input
        # length) instead of one vector per input. ``task="embed"`` selects
        # the pooled embedding and runs the model's configured pooler
        # (normalization included for models like Qwen3-Embedding), matching
        # vLLM's own embedding server. ``use_activation`` is intentionally
        # left at the pooler default so per-model behaviour isn't overridden.
        #
        # ``dimensions`` (OpenAI Matryoshka truncation) is forwarded to vLLM
        # rather than applied here: vLLM's pooler truncates to ``dimensions``
        # and then re-normalizes (the correct MRL behaviour) and validates
        # that the model actually supports Matryoshka -- raising rather than
        # silently returning a degraded, un-normalized vector for models that
        # don't. This matches bare ``vllm serve``. Models whose HF config
        # doesn't declare Matryoshka support (e.g. Qwen3-Embedding) must be
        # launched with ``--hf-overrides '{"is_matryoshka": true}'`` for
        # ``dimensions`` requests to be accepted.
        pooling_kwargs: dict[str, Any] = {"task": "embed"}
        if dimensions is not None:
            pooling_kwargs["dimensions"] = dimensions
        pooling_params = PoolingParams(**pooling_kwargs)
        if messages is not None:
            prompts = await self._render_chat_embedding_input_until_stopped(
                request, context
            )
        # Use the per-request context id (same as the chat/completion paths
        # in this file) so concurrent embeddings never collide inside
        # ``AsyncLLM``. ``context.trace_id`` is a distributed-trace id
        # shared by every request in a trace and ``id(context)`` can be
        # reused across short-lived ``Context`` objects, so neither is
        # unique enough to scope a vLLM ``request_id``.
        base_request_id = context.id()

        async def _encode_one(idx: int, prompt: Any):
            request_id = f"{base_request_id}-{idx}"
            encode_arg: Any
            if isinstance(prompt, str):
                encode_arg = prompt
            elif isinstance(prompt, list):
                encode_arg = TokensPrompt(prompt_token_ids=prompt)
            else:
                # Already rendered by vLLM (chat-style input).
                encode_arg = prompt
            final_output = None
            async with self._abort_monitor(context, request_id):
                encode_kwargs: dict[str, Any] = {
                    "prompt": encode_arg,
                    "pooling_params": pooling_params,
                    "request_id": request_id,
                }
                if tokenization_kwargs and isinstance(encode_arg, str):
                    encode_kwargs["tokenization_kwargs"] = tokenization_kwargs

                # Input vLLM rejects here (e.g. a conversation that renders
                # to an empty prompt) is a client error, as with ``vllm serve``.
                async for out in _translate_vllm_client_errors(
                    self.engine_client.encode(**encode_kwargs), request, request_id
                ):
                    final_output = out
            if final_output is None:
                raise RuntimeError(
                    f"vLLM engine.encode produced no output for input index {idx}"
                )
            return final_output

        # Submit every prompt to the engine in the same event-loop tick so
        # vLLM's continuous-batching scheduler can coalesce them into a
        # single forward pass instead of N sequential ones. ``asyncio.gather``
        # returns results in input order, so ``outputs[k]`` matches ``prompts[k]``
        # regardless of engine completion order.
        #
        # Use explicit tasks + a ``finally`` cancellation pass so that if one
        # ``_encode_one`` raises, we cancel siblings still in flight instead
        # of leaving them running -- otherwise vLLM keeps consuming engine
        # capacity for output that this handler will discard.
        tasks = [asyncio.create_task(_encode_one(i, p)) for i, p in enumerate(prompts)]
        try:
            outputs = await asyncio.gather(*tasks)
        finally:
            pending = [t for t in tasks if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        embedding_objects: list[Dict[str, Any]] = []
        token_embeddings: list[str] = []
        prompt_tokens = 0
        for idx, final_output in enumerate(outputs):
            embedding_row = final_output.outputs.data
            token_ids = getattr(final_output, "prompt_token_ids", None) or []
            prompt_tokens += len(token_ids)

            # vLLM rejects an unsupported ``dimensions`` for models that
            # declare a ``matryoshka_dimensions`` list, but a model enabled
            # via ``--hf-overrides '{"is_matryoshka": true}'`` (no explicit
            # list) is only validated for ``dimensions >= 1`` -- the pooler
            # then silently clamps an oversized request to the model's
            # native size (``embeddings[..., :dimensions]``). Surface the
            # same clear error the old post-hoc path raised instead of
            # returning a shorter-than-requested vector to the client.
            # ``.numel()`` is O(1) on a tensor; the non-tensor fallback
            # pays a one-time list conversion, which is rare in practice.
            if dimensions is not None:
                actual_dim = (
                    embedding_row.numel()
                    if isinstance(embedding_row, torch.Tensor)
                    else len(_pooling_output_to_list(embedding_row))
                )
                if actual_dim < dimensions:
                    raise InvalidArgument(
                        f"dimensions={dimensions} exceeds model embedding "
                        f"dimension {actual_dim}"
                    )

            # Always emit base64 over the worker->frontend wire format. The
            # Rust frontend decodes back to float when the client's
            # ``encoding_format`` is float (or unset). 15x1024-float responses
            # serialized as JSON arrays cost ~110 ms in Python json.dumps +
            # Rust serde parse; base64 bytes are ~3x smaller and ~10x faster
            # to (de)serialize. Client-visible wire format is preserved
            # because Rust converts at the HTTP boundary.
            encoded = _pooling_output_to_base64(embedding_row)
            if is_tokens_path:
                token_embeddings.append(encoded)
                continue

            embedding_objects.append(
                {
                    "object": "embedding",
                    "embedding": encoded,
                    "index": idx,
                }
            )

        if is_tokens_path:
            yield {
                "embeddings": token_embeddings,
                "prompt_tokens": prompt_tokens,
                "total_tokens": prompt_tokens,
            }
            return

        yield {
            "object": "list",
            "data": embedding_objects,
            "model": model_name,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": prompt_tokens,
            },
        }


# Fields of a chat-style embedding request that vLLM's request model consumes
# while rendering. ``dimensions`` and ``encoding_format`` are applied by the
# handler itself.
_CHAT_EMBEDDING_REQUEST_FIELDS = (
    "model",
    "messages",
    "add_special_tokens",
    "truncate_prompt_tokens",
)


def _is_token_id(x: Any) -> bool:
    """True iff ``x`` is an int that could be a vLLM token id.

    Filters out ``bool`` (subclass of int) so ``[True, False]`` is not
    accepted as a tokenized prompt.
    """
    return isinstance(x, int) and not isinstance(x, bool)


def _classify_embedding_input(input_field: Any) -> list[Any]:
    """Map an OpenAI ``input`` payload to a list of vLLM-ready prompts.

    Returns a list whose elements are either:
      - ``str``        — passed straight to ``engine.encode`` as text, or
      - ``list[int]``  — wrapped in ``TokensPrompt`` by the caller.

    Rejects mixed lists (e.g. ``["foo", 42]`` or ``[[1, 2], "bar"]``) with
    a clear ``InvalidArgument`` rather than silently coercing.
    """
    if isinstance(input_field, str):
        return [input_field]
    if not isinstance(input_field, list):
        raise InvalidArgument(
            f"Invalid 'input' type {type(input_field).__name__}; "
            "expected str, list[str], list[int], or list[list[int]]"
        )
    if not input_field:
        raise InvalidArgument("Embedding request 'input' must be non-empty")

    first = input_field[0]
    if isinstance(first, str):
        texts: list[str] = []
        for item in input_field:
            if not isinstance(item, str):
                raise InvalidArgument(
                    "'input' list mixes str and non-str entries; pass either "
                    "all strings or all token-id arrays"
                )
            texts.append(item)
        return texts
    if _is_token_id(first):
        token_ids: list[int] = []
        for item in input_field:
            if not _is_token_id(item):
                raise InvalidArgument(
                    "'input' list mixes int and non-int entries; for tokenized "
                    "input pass all integers (single prompt) or list[list[int]]"
                )
            token_ids.append(item)
        # Single tokenized prompt.
        return [token_ids]
    if isinstance(first, list):
        prompts: list[list[int]] = []
        for i, item in enumerate(input_field):
            if not isinstance(item, list):
                raise InvalidArgument(
                    f"'input' list element at index {i} must be a list of "
                    "ints (token IDs); mixed batches are not supported"
                )
            inner: list[int] = []
            for x in item:
                if not _is_token_id(x):
                    raise InvalidArgument(
                        f"'input' list element at index {i} must be a list of "
                        "ints (token IDs); mixed batches are not supported"
                    )
                inner.append(x)
            prompts.append(inner)
        return prompts
    raise InvalidArgument(
        f"Unsupported 'input' element type {type(first).__name__}; "
        "expected str, int, or list[int]"
    )


def _flatten_pooling_tensor(data: "torch.Tensor") -> "np.ndarray":
    """Flatten pooling output to a 1-D little-endian float32 NumPy array.

    Shared by :func:`_pooling_output_to_list` and
    :func:`_pooling_output_to_base64` so the detach/cpu/flatten/cast step isn't
    duplicated. Explicit little-endian ``float32`` matches the OpenAI base64
    wire format. The endian conversion is zero-copy on little-endian hosts and
    performs the required byte swap on a big-endian host.

    vLLM's pooling pipeline can return a tensor with a singleton batch dim
    (shape ``(1, hidden_dim)``) instead of a 1D vector; we flatten unconditionally.
    """
    return (
        data.detach()
        .cpu()
        .flatten()
        .to(torch.float32)
        .contiguous()
        .numpy()
        .astype("<f4", copy=False)
    )


def _pooling_output_to_list(data: Any) -> list[float]:
    """Convert a vLLM PoolingOutput.data tensor (or list) to a flat list[float].

    The OpenAI ``/v1/embeddings`` response expects ``data[].embedding`` to be a
    flat array of floats.
    """
    if isinstance(data, torch.Tensor):
        return _flatten_pooling_tensor(data).tolist()
    if isinstance(data, (list, tuple)):
        # Already a list — flatten one level if it's a list-of-lists.
        if data and isinstance(data[0], (list, tuple)):
            return [float(x) for row in data for x in row]
        return [float(x) for x in data]
    raise TypeError(
        f"Unsupported PoolingOutput.data type {type(data).__name__}; "
        "expected torch.Tensor or list"
    )


def _encode_floats_to_base64(floats: list[float]) -> str:
    """Encode an embedding vector as a base64 string per the OpenAI
    ``encoding_format=base64`` spec: raw little-endian ``float32`` bytes
    are concatenated and base64-encoded with the standard alphabet.

    The Rust frontend decodes this format when the client requests JSON floats.
    """
    packed = struct.pack(f"<{len(floats)}f", *floats)
    return base64.b64encode(packed).decode("ascii")


def _pooling_output_to_base64(data: Any) -> str:
    """Serialize a vLLM ``PoolingOutput.data`` tensor straight to a base64
    float32 string, skipping the intermediate Python ``list[float]`` and the
    ``struct.pack("<{N}f", *floats)`` varargs expansion.

    ``torch -> numpy.tobytes -> base64`` keeps the heavy work in C; output bytes
    are identical to the ``struct``-based path on little-endian hosts.
    """
    if isinstance(data, torch.Tensor):
        vec = _flatten_pooling_tensor(data)
        return base64.b64encode(vec.tobytes()).decode("ascii")
    # Fallback for non-tensor pooling outputs (rare): reuse the list path.
    return _encode_floats_to_base64(_pooling_output_to_list(data))
