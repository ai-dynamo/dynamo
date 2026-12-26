# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Compatibility shim for SGLang internal APIs.

SGLang routinely moves, renames, or introduces internal APIs between
releases. This module is the single place where Dynamo adapts to them so the
rest of the component can import from here.

Policy: support exactly one SGLang release, the one Dynamo pins. A bump moves
Dynamo to the new release and deletes any code that only served the old one;
do not keep fallbacks for older releases. The only exception is the XPU image,
which is bumped in its own PR and may lag the CUDA pin; its fallbacks are
marked "XPU only" and are deleted in that bump.

Runtime data-contract notes (not code-level shims):

* ``meta_info["routed_experts"]`` is a base64 UTF-8 string from sglang
  >= 0.5.11. Pass through; do not re-encode.
"""

import argparse
import importlib
import inspect
import json
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    get_default_attn_backend as sglang_get_default_attn_backend,
)
from sglang.srt.arg_groups.model_override_base import (
    resolved_view as sglang_resolved_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.overrides import model_config_of as sglang_model_config_of
from sglang.srt.arg_groups.overrides import use_mla_backend as sglang_use_mla_backend
from sglang.srt.configs.model_config import is_deepseek_dsa as sglang_is_dsa_model
from sglang.srt.disaggregation.kv_events import BlockStored
from sglang.srt.environ import envs
from sglang.srt.parser.template_detection import detect_reasoning_pattern
from sglang.srt.runtime_context import get_platform as sglang_get_platform
from sglang.srt.runtime_context import publish as _sglang_publish
from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger

from dynamo.llm.exceptions import InvalidArgument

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
    """Return SGLang's resolved model config for these server args."""
    return sglang_model_config_of(server_args)


def sglang_uses_mla_backend(server_args: Any) -> bool:
    """Return whether this configuration selects SGLang's MLA attention backend."""
    return bool(sglang_use_mla_backend(server_args))


def sglang_default_mla_attention_backend(server_args: Any) -> str | None:
    """Predict the attention backend SGLang picks for an MLA model by itself.

    SGLang only makes that choice inside ``sgl.Engine``, after Dynamo hands the
    arguments over. Return ``None`` when the prediction is unavailable: an
    unknown backend must not be treated as an unsupported one.
    """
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
        if sglang_is_dsa_model(hf_config):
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


def sglang_dsa_supports_decode_context_parallel(server_args: Any) -> bool | None:
    """Check resolved DSA kernels; None defers an unfinished engine selection."""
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
    sharded = "KimiK31ForConditionalGeneration" in (
        getattr(hf_config, "architectures", None) or []
    )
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
    """Publish process-wide SGLang configuration."""
    _sglang_publish(server_args, role=role)


logger = logging.getLogger(__name__)


def add_sglang_cli_compat(parser: argparse.ArgumentParser) -> None:
    """Keep launch scripts compatible with SGLang's renamed graph options."""
    legacy_flag = "--disable-piecewise-cuda-graph"
    options = parser._option_string_actions
    if legacy_flag in options or "--cuda-graph-backend-prefill" not in options:
        return
    # SGLang 0.5.20 removed this alias; the launch scripts still use it.
    # Remove when the launch scripts have migrated to
    # --cuda-graph-backend-prefill.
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
    from sglang.srt.disaggregation.encoder.server import MMEncoder

    return MMEncoder


def get_encoder_preprocessor_modules() -> tuple[ModuleType, ...]:
    """Return importable encoder modules that bind video preprocessing APIs."""
    modules: list[ModuleType] = []
    try:
        modules.append(
            importlib.import_module("sglang.srt.disaggregation.encoder.preprocessor")
        )
    except (ImportError, OSError):
        pass
    return tuple(modules)


async def mm_encode(
    encoder: Any, media_inputs: list[Any], modality: Any
) -> tuple[Any, Any, dict[str, Any]]:
    """Encode media with SGLang's MMEncoder."""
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


@lru_cache(maxsize=1)
def _warn_require_reasoning_unsupported() -> None:
    logger.warning(
        "Dropping require_reasoning=true because SGLang Engine.async_generate "
        "does not support it; reasoning-aware guided decoding may fail. "
        "Upgrade SGLang to enable this request mode."
    )


def override_server_args(server_args: Any, source: str, **fields: Any) -> None:
    """Declare launcher-stage SGLang configuration fields.

    SGLang resolves its effective configuration separately from raw
    ``ServerArgs`` input. Declare pre-engine changes through its resolution API
    so the engine's resolved projection observes them.
    """
    declare_resolution(server_args, source, **fields)


def resolved_server_args(server_args: Any) -> Any:
    """Return SGLang's effective configuration for one initialized engine.

    SGLang keeps ``ServerArgs`` raw and exposes the effective projection
    through ``resolved_view()``.
    """
    return sglang_resolved_view(server_args)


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

    SGLang 1.0.0 and the XPU image's 0.5.23 accept all of Dynamo's optional
    kwargs except ``parent_session_id``, which neither declares. Callers decide
    which kwargs are optional; this helper drops those the installed engine
    cannot accept.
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
    # The pinned SGLang release has wide pads. The
    # probe stays while callers keep the scalar-pad hash-forwarding path;
    # remove both together.
    try:
        # Deferred: these modules import torch and other SGLang runtime modules.
        from sglang.srt.managers.req_types import MultimodalDataItem
    except ImportError:
        # XPU only: keep until the XPU SGLang version is bumped to 1.0.0.
        # SGLang 0.5.23 keeps this class in schedule_batch (moved by
        # sgl-project/sglang#48087).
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
    # SGLang 1.0.0 (and XPU 0.5.23) lack the request namespace metadata from
    # sgl-project/sglang#52712. Remove the probe at the bump that includes it.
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
    try:
        from sglang.srt.managers.req_types import MultimodalProcessorOutput
    except ImportError:
        # XPU only: keep until the XPU SGLang version is bumped to 1.0.0.
        # SGLang 0.5.23 keeps this class in schedule_batch (moved by
        # sgl-project/sglang#48087).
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


def cache_salt_kwargs(engine: Any, cache_salt: str | None) -> dict[str, Any]:
    """Preserve cache isolation, rejecting salts an older engine cannot honor."""
    if not cache_salt:
        return {}
    # SGLang 1.0.0 and XPU 0.5.23 both accept cache_salt; this check only
    # rejects engines that would silently drop it.
    kwargs = filter_supported_async_generate_kwargs(engine, {"cache_salt": cache_salt})
    if "cache_salt" not in kwargs:
        raise ValueError("cache_salt is not supported by the installed SGLang engine")
    return kwargs


def kv_events_config_with_dynamo_format(kv_events_config: str | None) -> str | None:
    """Publish enabled KV events in the "dynamo" format unless one is set.

    The format carries the LoRA adapter name that the router hashes adapter
    blocks by.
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
        # SGLang 1.0.0 and XPU 0.5.23 both accept require_reasoning; this
        # only covers engines that do not.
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


__all__ = [
    "ConfigArgumentMerger",
    "add_sglang_cli_compat",
    "cache_salt_kwargs",
    "filter_supported_async_generate_kwargs",
    "get_encoder_preprocessor_modules",
    "get_mm_encoder_class",
    "get_sglang_model_config",
    "mm_encode",
    "override_server_args",
    "publish_server_args",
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


try:
    from sglang.srt.mem_cache.kv.memory.views import KVLayoutView
except ImportError:
    # XPU only: keep until the XPU SGLang version is bumped to 1.0.0.
    # SGLang 0.5.23 has no KV layout views, so there is nothing to patch.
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
