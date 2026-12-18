# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Compatibility shim for SGLang internal APIs.

SGLang is pre-1.0 and routinely moves, renames, or introduces APIs between
releases. This module is the single place where we handle those differences
so the rest of the component can import from here without version-specific
try/except blocks.

Policy: support current SGLang release + 1 version back (N and N-1). Each
fallback branch must document which version it covers and when it can be
removed. When the old version falls outside the support window, delete the
fallback and any associated polyfills.

Runtime data-contract notes (not code-level shims):

* ``meta_info["routed_experts"]`` is a base64 UTF-8 string from sglang
  >= 0.5.11. Pass through; do not re-encode.
"""

import argparse
import asyncio
import copy
import importlib
import importlib.util
import inspect
import json
import logging
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType
from typing import Any

from sglang.srt.disaggregation.kv_events import BlockStored
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform as sglang_get_platform

from dynamo.common.utils.token_ids import (
    control_tokens_gained_by_engine,
    gained_control_tokens_check_enabled,
    gained_control_tokens_message,
    hf_added_tokens,
)
from dynamo.llm.exceptions import InvalidArgument

try:
    from sglang.srt.parser.template_detection import detect_reasoning_pattern
except ModuleNotFoundError as exc:
    if exc.name != "sglang.srt.parser.template_detection":
        raise
    # XPU SGLang 0.5.11 predates template detection. Remove after its pin is upgraded.
    detect_reasoning_pattern = None

try:
    from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger
except ModuleNotFoundError as exc:
    if exc.name != "sglang.srt.utils.server_args_config_parser":
        raise
    # Fallback for the separately pinned XPU SGLang 0.5.11.
    # Remove when the XPU pin is upgraded to 0.5.19+.
    from sglang.srt.server_args_config_parser import ConfigArgumentMerger

try:
    from sglang.srt.arg_groups.overrides import (
        model_config_of as sglang_model_config_of,
    )
except ImportError:
    # Fallback for XPU SGLang 0.5.11, which exposes ServerArgs.get_model_config().
    # Remove when the XPU pin is upgraded to 0.5.19+.
    sglang_model_config_of = None

try:
    from sglang.srt.arg_groups.overrides import (
        use_mla_backend as sglang_use_mla_backend,
    )
except ImportError:
    # Fallback for XPU SGLang 0.5.11, which exposes ServerArgs.use_mla_backend().
    # Remove when the XPU pin is upgraded to 0.5.19+.
    sglang_use_mla_backend = None

try:
    from sglang.srt.arg_groups.model_override_base import (
        get_default_attn_backend as sglang_get_default_attn_backend,
    )
except ImportError:
    # The separately pinned XPU SGLang 0.5.11 keeps the default-backend choice
    # inside ServerArgs. Remove when the XPU pin is upgraded to 0.5.19+.
    sglang_get_default_attn_backend = None

try:
    from sglang.srt.configs.model_config import is_deepseek_dsa as sglang_is_dsa_model
except ImportError:
    # The separately pinned XPU SGLang 0.5.11 predates the DSA rename.
    # Remove when the XPU pin is upgraded to 0.5.19+.
    sglang_is_dsa_model = None

try:
    from sglang.srt.runtime_context import publish as _sglang_publish
except ImportError:
    # Fallback for the XPU SGLang 0.5.11 pin.
    # Remove when the XPU pin is upgraded to 0.5.19+.
    _sglang_publish = None

try:
    from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
except ImportError:
    # Fail closed for downstream SGLang builds that omit request-time
    # statistics or dispatch timestamps.
    APIServerReqTimeStats = None


def supports_disagg_prefill_cancel_anytime(engine: Any) -> bool:
    """Return whether aborts can be ordered after scheduler dispatch."""
    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    if not isinstance(getattr(tokenizer_manager, "rid_to_state", None), Mapping):
        return False
    if APIServerReqTimeStats is None:
        return False
    fields = getattr(APIServerReqTimeStats, "__dataclass_fields__", {})
    return "api_server_dispatch_finish_time" in fields


def sglang_request_token_limit(tokenizer_manager: Any) -> int:
    """Return the token limit SGLang checks one request's prompt plus output against.

    SGLang #53454 replaced ``TokenizerManager.context_len`` with ``max_req_len``, the
    scheduler's request length limit (the context length capped by the KV-cache
    capacity), which the engine sets once the scheduler is up. Remove the legacy
    branch when the minimum supported SGLang release contains that change.
    """
    max_req_len = getattr(tokenizer_manager, "max_req_len", None)
    if max_req_len is not None:
        return max_req_len
    return tokenizer_manager.context_len


def get_sglang_model_config(server_args: Any) -> Any:
    """Return the resolved model config across SGLang ServerArgs APIs.

    SGLang #36972 moved ``ServerArgs.get_model_config()`` to the module-level
    ``model_config_of()``. Remove the legacy branch when the minimum supported
    SGLang release contains that move.
    """
    legacy_getter = getattr(server_args, "get_model_config", None)
    if legacy_getter is not None:
        return legacy_getter()
    if sglang_model_config_of is None:
        raise AttributeError("SGLang does not expose a model config accessor")
    return sglang_model_config_of(server_args)


def sglang_uses_mla_backend(server_args: Any) -> bool:
    """Return whether this configuration selects SGLang's MLA attention backend.

    SGLang #36972 moved ``ServerArgs.use_mla_backend()`` to the module-level
    ``use_mla_backend()``. Remove the legacy branch when the minimum supported
    SGLang release contains that move.
    """
    legacy_getter = getattr(server_args, "use_mla_backend", None)
    if legacy_getter is not None:
        return bool(legacy_getter())
    if sglang_use_mla_backend is None:
        raise AttributeError("SGLang does not expose an MLA backend accessor")
    return bool(sglang_use_mla_backend(server_args))


def sglang_default_mla_attention_backend(server_args: Any) -> str | None:
    """Predict the attention backend SGLang picks for an MLA model by itself.

    SGLang only makes that choice inside ``sgl.Engine``, after Dynamo hands the
    arguments over. Return ``None`` when the prediction is unavailable: an
    unknown backend must not be treated as an unsupported one.
    """
    if sglang_get_default_attn_backend is None:
        return None
    try:
        model_config = get_sglang_model_config(server_args)
        hf_config = getattr(model_config, "hf_config", None)
        architectures = getattr(hf_config, "architectures", None) or []
        if any(
            architecture in architectures
            for architecture in (
                "KimiK3ForConditionalGeneration",
                "KimiK31ForConditionalGeneration",
            )
        ):
            # K3 uses split MLA prefill/decode backends; K3.1 uses DSA kernels
            # resolved by SGLang. Defer to the engine rather than applying the
            # generic MLA platform default.
            return None
        # SGLang's DeepSeek-family override picks dsa for DSA models before
        # it falls back to the platform default.
        if sglang_is_dsa_model is not None and sglang_is_dsa_model(hf_config):
            return "dsa"
        backend = sglang_get_default_attn_backend(server_args, True, model_config)
    except Exception as exc:
        logger.warning(
            "Could not predict SGLang's default MLA attention backend; skipping "
            "the decode context parallel backend check: %s",
            exc,
        )
        return None
    return backend if isinstance(backend, str) else None


_SGLANG_DSA_DCP_MODULE = "sglang.srt.layers.attention.dsa.dsa_dcp"
_SGLANG_DSA_SHARDED_DCP_MODULE = "sglang.srt.layers.attention.dsa.dsa_dcp_sharded"


@lru_cache(maxsize=2)
def _sglang_has_dsa_dcp_module(module_name: str) -> bool:
    # SGLang 0.5.23 lacks the sharded DSA DCP module. Remove this probe when
    # min supported version is 1.0.0+.
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def sglang_dsa_supports_decode_context_parallel(server_args: Any) -> bool | None:
    """Check resolved DSA kernels; None defers an unfinished engine selection."""
    if not _sglang_has_dsa_dcp_module(_SGLANG_DSA_DCP_MODULE):
        return False
    resolved = resolved_server_args(server_args)
    prefill = getattr(resolved, "dsa_prefill_backend", None)
    decode = getattr(resolved, "dsa_decode_backend", None)
    if any(
        kernel is not None and kernel not in {"trtllm", "flashmla_kv", "prims_ts"}
        for kernel in (prefill, decode)
    ):
        return False
    if prefill is not None and decode is not None and prefill != decode:
        return False
    # K3.1's sharded DCP path adds FlashMLA, Prims-TS and Rubin TRT-LLM support.
    model_config = get_sglang_model_config(server_args)
    hf_config = getattr(model_config, "hf_config", None)
    kimi_k31 = "KimiK31ForConditionalGeneration" in (
        getattr(hf_config, "architectures", None) or []
    )
    sharded = kimi_k31 and _sglang_has_dsa_dcp_module(_SGLANG_DSA_SHARDED_DCP_MODULE)
    if not sharded:
        if {"flashmla_kv", "prims_ts"} & {prefill, decode}:
            return False
        if sglang_get_platform().device_sm not in (100, 103):
            return False
    elif "prims_ts" in (prefill, decode) and sglang_get_platform().device_sm not in (
        100,
        103,
        107,
    ):
        # SGLang checks the Prims-TS GPU only at backend init.
        return False
    # K3.1's native validator owns its model-specific platform constraints.
    if prefill is None or decode is None:
        return None
    return True


def publish_server_args(server_args: Any, *, role: str) -> None:
    """Publish process-wide SGLang configuration when the API is available."""
    if _sglang_publish is not None:
        _sglang_publish(server_args, role=role)


try:
    from sglang.srt.arg_groups.overrides import declare_resolution
except ImportError:
    # The separately pinned XPU SGLang 0.5.11 predates declarations.
    # Remove when that pin is upgraded to 0.5.19+.
    declare_resolution = None

try:
    from sglang.srt.arg_groups.model_override_base import (
        resolved_view as sglang_resolved_view,
    )
except ImportError:
    # The separately pinned XPU SGLang 0.5.11 stores effective values on
    # ServerArgs directly. Remove when that pin is upgraded to 0.5.19+.
    sglang_resolved_view = None

logger = logging.getLogger(__name__)


def add_sglang_cli_compat(parser: argparse.ArgumentParser) -> None:
    """Keep launch scripts compatible with SGLang's renamed graph options."""
    legacy_flag = "--disable-piecewise-cuda-graph"
    options = parser._option_string_actions
    if legacy_flag in options or "--cuda-graph-backend-prefill" not in options:
        return
    # SGLang 0.5.20 removed the alias supplied by 0.5.19. Preserve its exact
    # translation while launch scripts also support the XPU 0.5.11 pin.
    # Remove when all supported pins accept --cuda-graph-backend-prefill and
    # the launch scripts have migrated to that spelling.
    parser.add_argument(
        legacy_flag,
        dest="cuda_graph_backend_prefill",
        action="store_const",
        const="disabled",
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )


def get_mm_encoder_class() -> type[Any]:
    """Load MMEncoder from the supported SGLang package layout.

    Keep this import deferred because the encoder module imports compiled CUDA
    operators and this compatibility module is also collected on CPU-only CI
    hosts.
    """
    try:
        from sglang.srt.disaggregation.encoder.server import MMEncoder
    except ImportError:
        # Fallback for XPU SGLang 0.5.11.
        # Remove when the XPU pin is upgraded to 0.5.19+.
        from sglang.srt.disaggregation.encode_server import MMEncoder

    return MMEncoder


def get_encoder_preprocessor_modules() -> tuple[ModuleType, ...]:
    """Return importable encoder modules that bind video preprocessing APIs."""
    modules: list[ModuleType] = []
    for module_path in (
        "sglang.srt.disaggregation.encoder.preprocessor",
        # Fallback for XPU SGLang 0.5.11.
        # Remove when the XPU pin is upgraded to 0.5.19+.
        "sglang.srt.disaggregation.encode_server",
    ):
        try:
            modules.append(importlib.import_module(module_path))
        except (ImportError, OSError):
            continue
    return tuple(modules)


async def mm_encode(
    encoder: Any, media_inputs: list[Any], modality: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """Encode media across the supported SGLang MMEncoder APIs."""
    legacy_encode = getattr(encoder, "_encode", None)
    if callable(legacy_encode):
        # Fallback for XPU SGLang 0.5.11.
        # Remove when the XPU pin is upgraded to 0.5.19+.
        return await legacy_encode(media_inputs, modality)

    prepare = getattr(encoder, "_prepare_encode_context", None)
    compute = getattr(encoder, "_compute_embedding", None)
    if not callable(prepare) or not callable(compute):
        raise RuntimeError("SGLang MMEncoder does not expose an encode API")

    request = {
        "req_id": f"dynamo-direct-{uuid.uuid4()}",
        "num_parts": 1,
        "part_idx": 0,
        "mm_items": media_inputs,
        "hashes": None,
    }
    encode_context = await prepare(
        [request],
        modality,
        use_global_cache=False,
    )
    embeddings = await compute(encode_context, keep_on_gpu=False)
    if embeddings is None:
        raise RuntimeError("SGLang MMEncoder returned no embeddings")
    return (
        encode_context.preprocess_result.grid_thw,
        embeddings,
        encode_context.aux_data,
    )


def import_qwen_vl_media_module() -> ModuleType | None:
    """Load the Qwen video constants without importing GPU code until needed."""
    try:
        return importlib.import_module("sglang.srt.multimodal.qwen_vl_media_processing")
    except ImportError:
        pass
    try:
        # Fallback for SGLang 0.5.23, before sglang#46413 moved the Qwen VL
        # media constants. Remove when min supported version is 1.0.0+.
        return importlib.import_module("sglang.srt.multimodal.processors.qwen_vl")
    except ImportError:
        return None


def get_tokenizer_worker_class(server_args: Any) -> type[Any]:
    """Return the tokenizer class a gateway child registers with the router.

    Deferred: the tokenizer manager imports SGLang's runtime stack.
    """
    try:
        from sglang.srt.managers.tokenizer_manager import (
            get_tokenizer_worker_class as _get_class,
        )
    except ImportError:
        # Fallback for SGLang 0.5.23, before sglang#48119 folded TokenizerWorker
        # into TokenizerManager. Remove when min supported version is 1.0.0+.
        from sglang.srt.managers.multi_tokenizer_mixin import (
            get_tokenizer_worker_class as _get_class,
        )
    return _get_class(server_args)


@lru_cache(maxsize=1)
def _warn_require_reasoning_unsupported() -> None:
    logger.warning(
        "Dropping require_reasoning=true because SGLang Engine.async_generate "
        "does not support it; reasoning-aware guided decoding may fail. "
        "Upgrade SGLang to enable this request mode."
    )


def override_server_args(server_args: Any, source: str, **fields: Any) -> None:
    """Declare launcher-stage SGLang configuration fields.

    SGLang 0.5.18+ resolves its effective configuration separately from raw
    ``ServerArgs`` input. Declare pre-engine changes through its resolution API
    so the engine's resolved projection observes them. The separately pinned
    XPU image still uses SGLang 0.5.11, which predates that API; preserve its
    legacy assignment behavior until its engine pin is upgraded.
    """
    if declare_resolution is not None:
        declare_resolution(server_args, source, **fields)
        return

    # XPU compatibility for SGLang 0.5.11. Remove when the XPU SGLang pin is
    # upgraded to 0.5.16+.
    for name, value in fields.items():
        setattr(server_args, name, value)


def resolved_server_args(server_args: Any) -> Any:
    """Return SGLang's effective configuration for one initialized engine.

    Supported CUDA releases keep ``ServerArgs`` raw and expose the effective
    projection through ``resolved_view()``. The separately pinned XPU release
    and Dynamo's non-LLM argument stubs retain effective values on the object
    itself.
    """
    if sglang_resolved_view is not None:
        return sglang_resolved_view(server_args)
    return server_args


@lru_cache(maxsize=32)
def _get_async_generate_supported_kwarg_names(
    async_generate: Any,
) -> frozenset[str] | None:
    """Return supported async_generate keyword names, or None for **kwargs."""
    try:
        signature = inspect.signature(async_generate)
    except (TypeError, ValueError):
        logger.debug(
            "Could not inspect SGLang Engine.async_generate signature; "
            "dropping optional compatibility kwargs"
        )
        return frozenset()

    names: set[str] = set()
    for name, param in signature.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return None
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(name)

    return frozenset(names)


def filter_supported_async_generate_kwargs(
    engine: Any, kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Return only async_generate kwargs accepted by this SGLang engine.

    Both supported CUDA releases accept Dynamo's optional kwargs. The separately
    pinned XPU image still uses SGLang 0.5.11, which predates ``mm_hashes`` and
    ``require_reasoning``. Keep the compatibility boundary narrow: callers
    decide which kwargs are optional, and this helper only drops those optional
    kwargs when the installed engine cannot accept them. Remove this filtering
    when the XPU SGLang pin is upgraded to 0.5.16+.
    """
    async_generate = engine.async_generate
    signature_source = getattr(async_generate, "__func__", async_generate)

    try:
        supported_kwarg_names = _get_async_generate_supported_kwarg_names(
            signature_source
        )
    except TypeError:
        supported_kwarg_names = _get_async_generate_supported_kwarg_names.__wrapped__(
            signature_source
        )

    if supported_kwarg_names is None:
        return kwargs

    return {key: value for key, value in kwargs.items() if key in supported_kwarg_names}


def sglang_has_wide_mm_pad_values() -> bool:
    """Detect the wide event-token format introduced by sglang#43043.

    Both caller hashes and engine-owned identities produce wide values.
    """
    # Every supported pin (CUDA 1.0.0/0.5.23, XPU 0.5.23) has wide pads. The
    # probe stays while callers keep the scalar-pad hash-forwarding path;
    # remove both together.
    try:
        # Deferred: these modules import torch and other SGLang runtime modules.
        from sglang.srt.managers.req_types import MultimodalDataItem
    except ImportError:
        # Fallback for SGLang <= 0.5.23. Remove when all supported pins
        # include the req_types move from sglang#48087.
        try:
            from sglang.srt.managers.schedule_batch import MultimodalDataItem
        except ImportError:
            return False
    return "pad_values" in MultimodalDataItem.__struct_fields__


def sglang_uses_engine_owned_mm_identity(mm_processor: Any = None) -> bool:
    """Whether the active processor rejects caller-supplied image identities."""
    if not sglang_has_wide_mm_pad_values():
        return False
    # Unknown processors on wide-pad builds must not receive identity overrides.
    return mm_processor is None or bool(
        getattr(mm_processor, "uses_wide_image_identity", False)
    )


def supports_mm_routing_labels(engine: Any) -> bool:
    """Whether async_generate accepts per-item routing labels.

    Labels are routing metadata only: SGLang reports them as spans on its KV
    events and never uses them for cache identity.
    """
    if getattr(engine, "async_generate", None) is None:
        return False
    return "mm_routing_labels" in filter_supported_async_generate_kwargs(
        engine, {"mm_routing_labels": None}
    )


def supports_mm_request_cache_scope(engine: Any, server_args: Any) -> bool:
    """Whether the normalizer can translate this worker's routing-label spans.

    SGLang must echo labels and the caller's ``request_cache_salt``; every
    block of the source then gets a Dynamo canonical ID.
    """
    return _supports_mm_request_cache_scope(
        engine, server_args, routing_labels=supports_mm_routing_labels(engine)
    )


def _supports_mm_request_cache_scope(
    engine: Any, server_args: Any, *, routing_labels: bool
) -> bool:
    kv_events_config = getattr(server_args, "kv_events_config", None)
    if not kv_events_config or envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
        return False
    config = json.loads(kv_events_config)
    # SGLang 0.5.23 lacks the request namespace metadata from sglang#52712.
    # Remove the field probe once every supported engine includes that change.
    if not (
        config.get("format") == "dynamo"
        and "request_cache_salt" in BlockStored.__struct_fields__
        and routing_labels
    ):
        return False
    manager = getattr(engine, "tokenizer_manager", None)
    if manager is not None:
        return getattr(manager, "mm_processor", None) is not None
    # Non-leader nodes publish their local attention-DP ranks under the leader's
    # worker ID. They have no tokenizer manager, so use the same conditions
    # SGLang's TokenizerManager uses to initialize the shared model's processor.
    return (
        getattr(server_args, "node_rank", 0) > 0
        and not getattr(server_args, "language_model_only", False)
        and get_sglang_model_config(server_args).is_multimodal
    )


@dataclass(frozen=True)
class MmRoutingMode:
    """How Dynamo routes an engine's media, resolved once per engine.

    The fields stay independent on the wire: a wide-pad build without request
    scope excludes media blocks but keeps native IDs for text.
    """

    # Events carry SGLang's wide pad values; unlabeled media blocks are excluded.
    engine_owned_mm_identity: bool
    # ``async_generate`` accepts ``mm_routing_labels``.
    routing_labels: bool
    # Labeled spans are translated and every block gets a canonical ID.
    request_cache_scope: bool


_MM_ROUTING_MODE_ATTR = "_dynamo_mm_routing_mode"


def sglang_mm_routing_mode(engine: Any, server_args: Any) -> MmRoutingMode:
    """The engine's ``MmRoutingMode``, resolved on first use and kept on the engine
    so registration, KV publishing and request handling agree."""
    mode = getattr(engine, _MM_ROUTING_MODE_ATTR, None)
    if isinstance(mode, MmRoutingMode):
        return mode
    routing_labels = supports_mm_routing_labels(engine)
    mode = MmRoutingMode(
        engine_owned_mm_identity=sglang_has_wide_mm_pad_values(),
        routing_labels=routing_labels,
        request_cache_scope=_supports_mm_request_cache_scope(
            engine, server_args, routing_labels=routing_labels
        ),
    )
    setattr(engine, _MM_ROUTING_MODE_ATTR, mode)
    return mode


def supports_external_mm_hashes(engine: Any) -> bool:
    """Enable safe caller-provided MM hashes when this SGLang accepts them.

    Supported SGLang releases apply caller hashes after some processors have
    already built ``padded_input_ids``. Rebuild that derived field after
    tokenization so the external hash, item pad value, and padded IDs remain
    consistent. The repair is idempotent if upstream already rebuilt them.

    Builds that own multimodal identity never get caller hashes.
    """
    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    mm_proc = getattr(tokenizer_manager, "mm_processor", None)
    if sglang_uses_engine_owned_mm_identity(mm_proc):
        return False
    if "mm_hashes" not in filter_supported_async_generate_kwargs(
        engine, {"mm_hashes": None}
    ):
        return False

    tokenize_one = getattr(tokenizer_manager, "_tokenize_one_request", None)
    if tokenize_one is None or getattr(
        tokenize_one, "_dynamo_rebuilds_external_mm_padding", False
    ):
        return True

    # Deferred: these modules import torch and other SGLang runtime modules.
    # SGLang moved this class to req_types and dropped the schedule_batch
    # re-export (sglang#48087).
    try:
        from sglang.srt.managers.req_types import MultimodalProcessorOutput
    except ImportError:
        # Fallback for SGLang 0.5.23. Remove when min supported version is 1.0.0+.
        from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput

    async def tokenize_with_consistent_mm_padding(obj):
        tokenized = await tokenize_one(obj)
        mm_inputs = getattr(tokenized, "mm_inputs", None)
        if getattr(obj, "mm_hashes", None) and mm_inputs is not None:
            padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
                tokenized.input_ids,
                mm_inputs.mm_items,
            )
            if padded_input_ids is not None:
                mm_inputs.padded_input_ids = padded_input_ids
        return tokenized

    setattr(
        tokenize_with_consistent_mm_padding,
        "_dynamo_rebuilds_external_mm_padding",
        True,
    )
    assert tokenizer_manager is not None
    tokenizer_manager._tokenize_one_request = tokenize_with_consistent_mm_padding

    return True


def _cancel_cuda_ipc_features(tokenizer_manager: Any, tokenized: Any) -> None:
    """Return the CUDA IPC feature slices of a request SGLang does not dispatch."""
    cancel = getattr(tokenizer_manager, "_cancel_cuda_ipc_features", None)
    if cancel is not None:
        cancel((tokenized,))
        return
    # Fallback for SGLang 0.5.23, whose tokenizer manager has no such method:
    # what 1.0.0's does. Remove when min supported version is 1.0.0+.
    pool = getattr(tokenizer_manager.mm_processor, "cudaipc_mmfeature_pool", None)
    if pool is None:
        return
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    for item in tokenized.mm_inputs.mm_items:
        for tensor in (item.feature, item.precomputed_embeddings):
            if isinstance(tensor, CudaIpcTensorTransportProxy):
                pool.cancel_proxy(tensor)


def reject_control_tokens_gained_by_engine(engine: Any) -> None:
    """Make SGLang refuse a media prompt that gained control tokens.

    For a request with media, SGLang's multimodal processor may decode the
    caller's ids and tokenize the text again (see
    ``dynamo.common.utils.token_ids``). Whether it does depends on the model's
    processor, the modality and ``SGLANG_MM_AVOID_RETOKENIZE``, so compare
    what SGLang built with what the caller sent, after tokenization and before
    the request is scheduled.

    A request that fails the comparison is not dispatched, so the CUDA IPC
    feature slices SGLang published for it are handed back.

    Does nothing when ``DYN_REQUEST_CONTROL_TOKENS_AS_TEXT`` is off for this
    worker, and nothing but a warning when the processor's tokenizer lists no
    added tokens to compare by.
    """
    if not gained_control_tokens_check_enabled():
        return
    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    tokenize_one = getattr(tokenizer_manager, "_tokenize_one_request", None)
    # The tokenizer the multimodal processor decodes and tokenizes with. The
    # manager's own tokenizer is None under --skip-tokenizer-init.
    mm_processor = getattr(tokenizer_manager, "mm_processor", None)
    tokenizer = getattr(mm_processor, "_tokenizer", None)
    if getattr(tokenizer_manager, "_dynamo_keeps_caller_control_tokens", False):
        return
    if tokenize_one is None or hf_added_tokens(tokenizer) is None:
        # A text-only model has no multimodal processor and nothing to compare.
        if mm_processor is not None:
            logger.warning(
                "Media prompts are not checked for control tokens gained from "
                "request text: SGLang's tokenizer manager has no "
                "_tokenize_one_request, or its multimodal processor has no "
                "_tokenizer that lists added tokens (a mistral-common one lists none)"
            )
        return
    # SGLang sets padding on its tokenizer while it processes a request, which
    # a concurrent encode on the same object cannot tolerate.
    tokenizer = copy.deepcopy(tokenizer)

    async def tokenize_and_keep_caller_control_tokens(obj):
        tokenized = await tokenize_one(obj)
        caller_ids = getattr(obj, "input_ids", None)
        if caller_ids and getattr(tokenized, "mm_inputs", None) is not None:
            try:
                # May tokenize the whole prompt: keep it off the event loop.
                gained = await asyncio.to_thread(
                    control_tokens_gained_by_engine,
                    tokenizer,
                    caller_ids,
                    tokenized.input_ids,
                )
                if gained:
                    raise InvalidArgument(
                        gained_control_tokens_message("SGLang", gained)
                    )
            except BaseException:
                # Also on cancellation: SGLang never gets `tokenized` to
                # dispatch. With --mm-feature-transport cuda_ipc, tokenizing
                # published its media features in slices that only a scheduler
                # gives back.
                try:
                    _cancel_cuda_ipc_features(tokenizer_manager, tokenized)
                except Exception:
                    # The request's own error goes to the client, not this one.
                    logger.exception(
                        "Failed to return the CUDA IPC feature slices of a "
                        "request SGLang does not dispatch"
                    )
                raise
        return tokenized

    assert tokenizer_manager is not None
    tokenizer_manager._tokenize_one_request = tokenize_and_keep_caller_control_tokens
    tokenizer_manager._dynamo_keeps_caller_control_tokens = True


def cache_salt_kwargs(engine: Any, cache_salt: str | None) -> dict[str, Any]:
    """Preserve cache isolation, rejecting salts an older engine cannot honor."""
    if not cache_salt:
        return {}
    # SGLang 0.5.11 in the XPU image lacks cache_salt. Remove this check when
    # the XPU pin supports the explicit cache_salt argument (0.5.18+).
    kwargs = filter_supported_async_generate_kwargs(engine, {"cache_salt": cache_salt})
    if "cache_salt" not in kwargs:
        raise ValueError("cache_salt is not supported by the installed SGLang engine")
    return kwargs


@lru_cache(maxsize=1)
def _kv_events_config_has_format() -> bool:
    from sglang.srt.disaggregation.kv_events import KVEventsConfig

    return "format" in KVEventsConfig.model_fields


def kv_events_config_with_dynamo_format(kv_events_config: str | None) -> str | None:
    """Publish enabled KV events in the "dynamo" format unless one is set.

    The format carries the LoRA adapter name that the router hashes adapter
    blocks by. SGLang 0.5.19 in the XPU image has no format option; remove the
    check when the XPU pin is upgraded to 0.5.22+.
    """
    if not kv_events_config:
        return kv_events_config
    try:
        config = json.loads(kv_events_config)
    except json.JSONDecodeError:
        return kv_events_config
    if (
        not isinstance(config, dict)
        or config.get("publisher", "null") == "null"
        or "format" in config
        or not _kv_events_config_has_format()
    ):
        return kv_events_config
    config["format"] = "dynamo"
    return json.dumps(config)


@lru_cache(maxsize=32)
def _dp_rank_keyword(async_generate: Any) -> str:
    try:
        param = inspect.signature(async_generate).parameters.get("routed_dp_rank")
    except (TypeError, ValueError):
        param = None
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return "routed_dp_rank"
    # Compatibility with engines predating SGLang #19268 and opaque wrappers.
    # Remove this adapter when all supported engines accept routed_dp_rank.
    return "data_parallel_rank"


def routed_dp_rank_kwargs(engine: Any, dp_rank: int | None) -> dict[str, int]:
    """Pass a selected DP rank using the engine's keyword spelling."""
    if dp_rank is None:
        return {}
    method = engine.async_generate
    signature_source = getattr(method, "__func__", method)
    try:
        keyword = _dp_rank_keyword(signature_source)
    except TypeError:  # Unhashable callable: inspect it without caching.
        keyword = _dp_rank_keyword.__wrapped__(signature_source)
    return {keyword: dp_rank}


def prefill_dp_rank_kwargs(engine: Any, prefill_dp_rank: Any) -> dict[str, Any]:
    """Hand SGLang's decode the prefill DP rank the router already chose.

    Without ``disagg_prefill_dp_rank`` the decode scheduler parks the request
    and resolves the rank over HTTP against the prefill bootstrap server, which
    only learns the room once the prefill scheduler has created its KV sender;
    the prefill forward cannot start before that round trip completes.
    """
    if prefill_dp_rank is None:
        return {}
    return filter_supported_async_generate_kwargs(
        engine, {"disagg_prefill_dp_rank": int(prefill_dp_rank)}
    )


def require_reasoning_kwargs(
    engine: Any,
    request: Mapping[str, Any],
    *,
    thinking_budget_requested: bool = False,
) -> dict[str, Any]:
    """Build the optional SGLang per-request reasoning-gate argument."""
    require_reasoning = bool(request.get("require_reasoning", False))
    kwargs = filter_supported_async_generate_kwargs(
        engine,
        {"require_reasoning": require_reasoning},
    )
    if require_reasoning and "require_reasoning" not in kwargs:
        # The XPU SGLang 0.5.11 pin predates ``require_reasoning``. Keep
        # non-budget requests compatible until that pin is upgraded to 0.5.16+.
        if thinking_budget_requested:
            raise InvalidArgument(
                "thinking_token_budget requires an SGLang engine that supports "
                "per-request require_reasoning"
            )
        _warn_require_reasoning_unsupported()
    return kwargs


def supports_require_reasoning(engine: Any) -> bool:
    """Return whether this SGLang engine supports the reasoning-gate argument."""
    if not hasattr(engine, "async_generate"):
        return False
    return "require_reasoning" in filter_supported_async_generate_kwargs(
        engine,
        {"require_reasoning": False},
    )


@lru_cache(maxsize=16)
def template_always_reasons(template: str) -> bool:
    if detect_reasoning_pattern is None:
        return False
    _, config = detect_reasoning_pattern(template)
    return config is not None and config.special_case == "always"


def supports_full_assistant_ebnf() -> bool:
    """Return whether SGLang applies EBNF to the complete assistant turn."""
    try:
        sampling_params = importlib.import_module(
            "sglang.srt.sampling.sampling_params"
        ).SamplingParams
        return "ebnf_full_assistant" in inspect.signature(sampling_params).parameters
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


_TEXT_ENCODER_COMPONENT = re.compile(r"text_encoder(?:_(\d+))?")


def diffusers_text_encoder_precision_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Supply missing encoder precisions for SGLang's Diffusers memory check.

    SGLang 0.5.23's auto-tuner sizes every weighted encoder, but its generic
    fallback configures only one (sgl-project/sglang#45978). Use the pipeline
    load dtype for the remaining encoders. Remove when the regression test no
    longer reproduces the error in the unpatched auto-tuner.
    Dynamo's diffusion callers do not pass component precision overrides.
    """
    # Keep multimodal imports out of LLM workers, which also use this module.
    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.configs.pipeline_configs.diffusers_generic import (
        DiffusersGenericPipelineConfig,
    )
    from sglang.multimodal_gen.runtime.loader.utils import checkpoint_component_sizes

    # Config resolution can fetch model_index.json for already cached weights.
    pipeline_config = PipelineConfig.from_kwargs(dict(kwargs))
    if not isinstance(pipeline_config, DiffusersGenericPipelineConfig):
        return kwargs

    sizes = checkpoint_component_sizes(
        kwargs["model_path"], subfolder=None, revision=None
    )
    configured = len(pipeline_config.text_encoder_precisions or ())
    filled = sorted(
        name
        for name in sizes or ()
        if (match := _TEXT_ENCODER_COMPONENT.fullmatch(name))
        and int(match.group(1) or 1) - 1 >= configured
    )
    if not filled:
        return kwargs
    component_precisions = {name: pipeline_config.dit_precision for name in filled}
    logger.info(
        "Setting %s precision to %s, the Diffusers pipeline load dtype: SGLang's "
        "Diffusers fallback configures %d text encoder precision(s)",
        ", ".join(filled),
        pipeline_config.dit_precision,
        configured,
    )
    return {**kwargs, "component_precisions": component_precisions}


__all__ = [
    "ConfigArgumentMerger",
    "add_sglang_cli_compat",
    "cache_salt_kwargs",
    "diffusers_text_encoder_precision_kwargs",
    "filter_supported_async_generate_kwargs",
    "get_encoder_preprocessor_modules",
    "get_mm_encoder_class",
    "get_sglang_model_config",
    "get_tokenizer_worker_class",
    "import_qwen_vl_media_module",
    "mm_encode",
    "override_server_args",
    "publish_server_args",
    "reject_control_tokens_gained_by_engine",
    "require_reasoning_kwargs",
    "resolved_server_args",
    "sglang_default_mla_attention_backend",
    "sglang_uses_mla_backend",
    "supports_require_reasoning",
    "supports_full_assistant_ebnf",
    "template_always_reasons",
    "supports_external_mm_hashes",
    "MmRoutingMode",
    "sglang_mm_routing_mode",
    "supports_mm_routing_labels",
    "supports_mm_request_cache_scope",
    "sglang_uses_engine_owned_mm_identity",
    "sglang_has_wide_mm_pad_values",
]


def keep_dynamo_root_logging() -> None:
    """Keep Dynamo's root logging when SGLang 1.0.0 configures the engine.

    SGLang 1.0.0 runs without SGLANG_LOGGING_CONFIG_PATH (see
    ``dynamo.runtime.logging.sglang_logging_config_is_broken``), so the
    engine's main-process ``configure_logger`` falls back to
    ``logging.basicConfig(force=True)``, which replaces the worker's Dynamo
    root handler and level. Restore them after that call. Engine subprocesses
    import their own ``configure_logger`` and keep SGLang's default format.
    Remove together with that check once Dynamo pins an SGLang release that
    includes sgl-project/sglang#50803.
    """
    from dynamo.runtime.logging import get_bool_env_var, sglang_logging_config_is_broken

    # DYN_SKIP_SGLANG_LOG_FORMATTING leaves logging to SGLang's --log-level.
    if (
        get_bool_env_var("DYN_SKIP_SGLANG_LOG_FORMATTING")
        or not sglang_logging_config_is_broken()
    ):
        return
    from sglang.srt.entrypoints import engine

    sglang_configure_logger = engine.configure_logger

    def configure_logger(server_args, prefix: str = "") -> None:
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        sglang_configure_logger(server_args, prefix)
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)

    engine.configure_logger = configure_logger


try:
    from sglang.srt.mem_cache.kv.memory.views import KVLayoutView
except ImportError:
    # SGLang 0.5.23 and the XPU 0.5.11 pin have no KV layout views, so there is
    # nothing to patch. Remove when min supported version is 1.0.0+.
    KVLayoutView = None


def default_kv_view_follows_target_swa_ids() -> None:
    """Give SGLang 1.0.0's KV layout views ``follows_target_swa_ids = False``.

    With ``--enable-unified-memory``, a DFLASH draft runner's
    ``token_to_kv_pool`` is a fused ``DraftMHAView`` or ``DraftMLAView``. These
    views derive from ``KVLayoutView``, not ``KVCache``, so they lack the
    ``KVCache`` default. ``dflash_worker_v2`` and ``hybrid_pool_assembler`` read
    the attribute directly and crash on the first request. ``False`` is the
    right value for a view: SGLang sets ``True`` only on a separately built
    draft pool, never on a fused view. Must run in each scheduler process.
    Remove once Dynamo pins an SGLang release whose views define the attribute.
    """
    if KVLayoutView is None:
        return
    if not hasattr(KVLayoutView, "follows_target_swa_ids"):
        KVLayoutView.follows_target_swa_ids = False
