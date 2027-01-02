# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
InstrumentedScheduler -- vLLM AsyncScheduler subclass that emits
ForwardPassMetrics over ZMQ PUB on every forward pass completion.

Scheduling modes
----------------
vLLM's EngineCore has two execution modes selected at startup:

* **Sync** (``batch_queue`` is None, uses ``EngineCore.step``):
  ``schedule() -> execute_model() [blocking] -> update_from_output()``
  One schedule per forward pass, CPU blocks while GPU runs.

* **Async** (``batch_queue_size=2``, uses ``step_with_batch_queue``):
  The engine overlaps scheduling with GPU execution to hide CPU overhead.
  ``schedule(N)`` is called and the batch is submitted, then the engine
  returns early.  On the next loop iteration ``schedule(N+1)`` runs
  (while the GPU is still processing batch N), then the engine blocks
  until batch N completes and calls ``update_from_output(N)``.
  This means ``schedule()`` is called **twice** before the first
  ``update_from_output()``.

  ``AsyncScheduler`` handles this by adding *output placeholders* in
  ``_update_after_schedule()``: ``num_output_placeholders += 1`` keeps
  ``num_new_tokens == 1`` for every running request, so the next
  ``schedule()`` can schedule all requests again without waiting for
  the sampled token from ``update_from_output()``.

Why we extend AsyncScheduler (not Scheduler)
---------------------------------------------
vLLM's ``--scheduler-cls`` only accepts a single class; it does not
auto-select between ``Scheduler`` and ``AsyncScheduler`` based on the
engine mode.  We extend ``AsyncScheduler`` because:

1. If we extended ``Scheduler`` (without placeholders), the second
   ``schedule()`` call in async mode would see ``num_new_tokens == 0``
   for all requests already advanced by ``_update_after_schedule``,
   producing partial batches (e.g. 22/28 split of 50 requests) with
   incorrect per-batch ``sum_decode_kv_tokens`` and other metrics.

2. ``AsyncScheduler`` is a thin wrapper (adds placeholders in
   ``_update_after_schedule`` and decrements them in
   ``_update_request_with_output``).  The placeholder logic is
   harmless in sync mode: placeholders are added and immediately
   consumed within the same step (``0 -> 1 -> 0`` per iteration).

3. A single subclass that works correctly in both sync and async
   engine modes avoids the need for mode detection or two classes.

How metrics are measured
------------------------
* **Emission point**: ``update_from_output()``, called once per
  completed GPU forward pass (after the engine pops the batch result).
  Empty batches (``total_num_scheduled_tokens == 0``) are skipped.
* **scheduled_requests**: extracted from the ``SchedulerOutput``
  parameter passed to ``update_from_output`` (the EngineCore always
  passes the correct output for the batch being processed, even in
  async mode where multiple batches are in flight).
* **queued_requests**: computed from vLLM's waiting queues at emit time.
* **wall_time**: approximates the GPU forward pass time for each batch.
  In steady state, measured as the interval between consecutive
  ``update_from_output()`` calls (accurate because CPU scheduling
  overlaps with GPU execution).  For the first batch after engine idle
  (no previous ``update_from_output``), falls back to a per-batch
  ``schedule()``-to-``update_from_output()`` timestamp recorded via a
  FIFO queue.  ``wall_time`` is ``0.0`` only for heartbeats.

Heartbeats are sent when no frame has gone out for ``HEARTBEAT_INTERVAL``,
including while a long forward pass is running.  They have ``wall_time=0``
and empty ``scheduled_requests``, and carry the latest waiting-queue snapshot.
Extra snapshots run on the scheduler thread at most once per heartbeat
interval, plus when an empty snapshot first gains waiting work. Completed
passes reuse their existing scan. Empty heartbeats are
suppressed while scheduler-visible requests, scheduled batches, or pending
connector work remain.
This does not establish EngineCore idleness or invalidate an idle frame
already cached by Planner.

Serialization and ZMQ send are handled by a background thread
(same approach as vLLM's ZmqEventPublisher) so the scheduler
hot path pays for accumulation, bounded snapshots, a constant-time activity
handoff, and queue.put().

Inject via:
    --scheduler-cls "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
"""

from __future__ import annotations

import ctypes
import enum
import hashlib
import inspect
import json
import logging
import math
import os
import platform
import queue
import random
import shutil
import sys
import threading
import time
import uuid
from array import array
from collections import deque
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version as _package_version
from itertools import chain, count
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import msgspec.structs
import vllm
import vllm.envs as vllm_envs
import zmq
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
)
from vllm.v1.engine.core import EngineCore

try:
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
except ImportError:  # vLLM without ring-buffer KV cache groups
    CircularBufferManager = None

try:
    # vLLM <= 0.34.0rc1.dev5xx: one spec class per attention allocation policy.
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
except ImportError:
    # Newer vLLM: the allocation policy moved from the spec class to the group's
    # manager (KVCacheGroup.manager_cls / manager_config), and a group holds a
    # per-layer spec dict instead of one kv_cache_spec.
    FullAttentionSpec = SlidingWindowSpec = None
from vllm.v1.request import Request, RequestStatus

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
    WelfordAccumulator,
    encode,
)
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.vllm.benchmark_additional_config import get_benchmark_config
from dynamo.vllm.benchmark_points import (
    BENCHMARK_MODES,
    FPM_POWER_MIN_WINDOW_S,
    RANDOM_KDA_BOUND,
    RANDOM_KDA_POLICY,
    RANDOM_KDA_REQUEST_PREFIX,
    RANDOM_KDA_WORKER,
    BenchmarkMode,
    BenchmarkPoints,
    DecodePointCandidate,
    PrefillPointCandidate,
)
from dynamo.vllm.kv_groups import kv_group_is_state as _kv_group_is_state
from dynamo.vllm.kv_groups import kv_group_specs as _kv_group_specs
from dynamo.vllm.kv_groups import kv_spec_is_state as _kv_spec_is_state

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.structured_output import StructuredOutputManager

try:
    # nvidia-ml-py; only the power window reads it, which reports nvml_error
    # when it is absent.
    import pynvml
except ImportError:  # pragma: no cover - depends on the environment
    pynvml = None

configure_dynamo_logging()
logger = logging.getLogger(__name__)

DEFAULT_FPM_PORT = 20380
ENV_FPM_PORT = "DYN_FORWARDPASS_METRIC_PORT"
ENV_FPM_WORKER_ID = "DYN_FPM_WORKER_ID"
ENV_FPM_BENCHMARK_OUTPUT_PATH = "DYN_FPM_BENCHMARK_OUTPUT_PATH"
ENV_FPM_BENCH_COLLECT_IMBALANCED = "DYN_FPM_BENCH_COLLECT_IMBALANCED"
ENV_BENCH_CONTENT_SEED = "DYN_BENCH_CONTENT_SEED"
EPHEMERAL_PORT_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"

# Rank artifact schema. Version 3, written only with the power window on, adds
# the ``power`` block to every FPM; without the window the artifact stays 2.
# The block's per-step ``step_wall_times_s`` is the evidence for the
# collector's latency-stability power gate.
BENCHMARK_RESULT_SCHEMA_VERSION = 3
# Hard cap on the iterations of one point's power window.
FPM_POWER_MAX_WINDOW_ITERATIONS = 2000


def _utc_now_rfc3339() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Engine provenance for the self-benchmark artifact
# ---------------------------------------------------------------------------

# Default substituted for indexer_kv_dtype="auto" by the DeepSeek sparse
# indexer (vllm/v1/attention/backends/mla/indexer.py: dsa_indexer_uses_fp4
# calls resolve_indexer_kv_dtype("fp8")). MiniMax M3 uses "bf16"; recording
# the DeepSeek default is the useful case and the raw field is recorded too.
_INDEXER_KV_DTYPE_DEFAULT = "fp8"

# Sparse-indexer topology, read off hf_config when the model has an indexer.
_INDEXER_FIELDS = ("index_topk", "index_n_heads", "index_head_dim")

# JSON-safe scalars of vllm_config.speculative_config. The nested
# *_model_config / *_parallel_config attributes must never be serialised.
_SPECULATIVE_FIELDS = (
    "method",
    "model",
    "num_speculative_tokens",
    "draft_tensor_parallel_size",
)


def _json_safe(value: Any) -> Any:
    """Coerce a vLLM config value into something ``json.dump`` accepts.

    Enums become ``.name``: a plain ``Enum`` is not serialisable at all
    (``AttentionBackendEnum``, ``CUDAGraphMode``) and an ``IntEnum`` would
    silently become a bare integer (``KVQuantMode``). Dataclasses become
    dicts, ``torch`` dtypes become their short name (vLLM's own convention).
    Sets/frozensets become sorted lists -- hash order is per-process, and
    Task 2's cross-rank merge needs a deterministic order, not hash order --
    falling back to sorting by ``str()`` when the elements are not mutually
    comparable. numpy/torch scalars go through ``.item()`` before the
    ``str()`` fallback, and anything else falls back to ``str()``.
    """
    if isinstance(value, enum.Enum):
        return value.name
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        safe_items = [_json_safe(item) for item in value]
        try:
            return sorted(safe_items)
        except TypeError:
            return sorted(safe_items, key=str)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            member.name: _json_safe(getattr(value, member.name, None))
            for member in fields(value)
        }
    to_scalar = getattr(value, "item", None)
    if callable(to_scalar):
        try:
            return _json_safe(to_scalar())
        except Exception:
            logger.debug("Could not convert value via .item()", exc_info=True)
    return str(value).removeprefix("torch.")


def _bench_engine_attention(attention_config: Any, hf_config: Any) -> dict[str, Any]:
    """Attention facts the engine-core process can read.

    Only *requested* values exist here: vLLM resolves the attention backend
    inside the model workers and never writes it back into the config, so the
    ``*_resolved`` fields stay None in the artifact; the launcher's worker
    probe records the resolved values in a sidecar file instead.
    """
    indexer = {
        name: _json_safe(getattr(hf_config, name, None))
        for name in _INDEXER_FIELDS
        if getattr(hf_config, name, None) is not None
    }
    indexer_kv_dtype = None
    resolve = getattr(attention_config, "resolve_indexer_kv_dtype", None)
    if indexer and callable(resolve):
        try:
            indexer_kv_dtype = _json_safe(resolve(_INDEXER_KV_DTYPE_DEFAULT))
        except Exception:
            indexer_kv_dtype = None
            logger.debug(
                "Could not resolve indexer_kv_dtype for engine provenance",
                exc_info=True,
            )
    per_kind = getattr(attention_config, "backend_per_kind", None) or {}
    block: dict[str, Any] = {
        "backend_requested": _json_safe(getattr(attention_config, "backend", None)),
        "backend_per_kind": {
            str(kind): _json_safe(backend) for kind, backend in per_kind.items()
        },
        "mla_prefill_backend_requested": _json_safe(
            getattr(attention_config, "mla_prefill_backend", None)
        ),
        "flash_attn_version": _json_safe(
            getattr(attention_config, "flash_attn_version", None)
        ),
        "use_trtllm_attention": _json_safe(
            getattr(attention_config, "use_trtllm_attention", None)
        ),
        "indexer_kv_dtype": indexer_kv_dtype,
        "indexer_kv_dtype_configured": _json_safe(
            getattr(attention_config, "indexer_kv_dtype", None)
        ),
        "backend_resolved": None,
        "mla_prefill_backend_resolved": None,
        "resolution": "pending_worker_probe",
    }
    if indexer:
        block["indexer"] = indexer
    return block


def _kv_group_policy(group: Any) -> str:
    """'full', 'window' (a finite window), 'state' or 'other' for one group."""
    if _kv_group_is_state(group):
        return "state"
    spec = getattr(group, "kv_cache_spec", None)
    if spec is not None and FullAttentionSpec is not None:
        if isinstance(spec, SlidingWindowSpec):
            return "window" if spec.sliding_window > 0 else "other"
        return "full" if isinstance(spec, FullAttentionSpec) else "other"
    if getattr(group, "sliding_window_reach", 0) > 0:
        # Only SlidingWindowManager and its subclasses report a reach.
        return "window"
    manager_cls = getattr(group, "manager_cls", None)
    if isinstance(manager_cls, type) and issubclass(manager_cls, FullAttentionManager):
        # Subclasses (RSWAManager, SinkFullAttentionManager) count as full, as
        # their FullAttentionSpec subclasses did on older vLLM.
        return "full"
    return "other"


def _kv_manager_group(manager: Any, kv_cache_config: Any) -> Any:
    """The KV cache group a single-type manager allocates for (newer vLLM)."""
    group_id = getattr(manager, "kv_cache_group_id", None)
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    if isinstance(group_id, int) and 0 <= group_id < len(groups):
        return groups[group_id]
    return None


def _kv_manager_specs(manager: Any, kv_cache_config: Any) -> list[Any]:
    """The layer specs a single-type manager allocates for, on either vLLM KV API:
    older managers hold one kv_cache_spec, newer ones a kv_cache_group_id."""
    spec = getattr(manager, "kv_cache_spec", None)
    if spec is not None:
        return [spec]
    group = _kv_manager_group(manager, kv_cache_config)
    return _kv_group_specs(group) if group is not None else []


def _kv_manager_checkpoint_blocks(manager: Any) -> int:
    """Mamba prefill checkpoint blocks: on the spec in older vLLM, in the manager's
    policy params in newer vLLM."""
    spec = getattr(manager, "kv_cache_spec", None)
    if spec is not None:
        return getattr(spec, "num_prefill_checkpoint_blocks", 0)
    params = getattr(getattr(manager, "manager_config", None), "params", None)
    return getattr(params, "num_prefill_checkpoint_blocks", 0)


def _kv_manager_mamba_cache_mode(manager: Any) -> str | None:
    """Resolve Mamba prefix-caching mode across vLLM 0.34 (mamba_cache_mode) and 0.35+ (manager_config.params)."""
    mode = getattr(manager, "mamba_cache_mode", None)
    if mode is not None or getattr(manager, "kv_cache_spec", None) is not None:
        return mode
    params = getattr(getattr(manager, "manager_config", None), "params", None)
    caching = getattr(params, "enable_prefix_caching", None)
    if isinstance(caching, bool):
        return "align" if caching else "none"
    return None


def _bench_engine_kv_cache_spec(spec: Any) -> dict[str, Any]:
    """One kv_cache_spec's identity, geometry and observed attention retention."""
    entry: dict[str, Any] = {
        "type": type(spec).__name__,
        "dtype": _json_safe(getattr(spec, "dtype", None)),
        "head_size": _json_safe(getattr(spec, "head_size", None)),
        "num_kv_heads": _json_safe(getattr(spec, "num_kv_heads", None)),
        "block_size": _json_safe(getattr(spec, "block_size", None)),
    }
    kv_quant_mode = getattr(spec, "kv_quant_mode", None)
    if kv_quant_mode is not None:
        entry["kv_quant_mode"] = _json_safe(kv_quant_mode)
    # FullAttentionSpec can retain a sliding/chunked window when the hybrid
    # allocator is disabled. Missing attributes must stay distinct from None.
    missing = object()
    for name in ("sliding_window", "attention_chunk_size", "non_causal"):
        value = getattr(spec, name, missing)
        if value is not missing:
            entry[name] = _json_safe(value)
    return entry


def _bench_engine_kv_cache(cache_config: Any, kv_cache_config: Any) -> dict[str, Any]:
    """KV-cache facts, including the per-group specs the workers reported.

    ``num_gpu_blocks`` is deliberately NOT recorded here: vLLM writes it
    per engine-core process after profiling with no cross-DP-rank reduction,
    so it is rank-varying data, not engine identity. It is already recorded
    per-rank at ``limits.num_gpu_blocks``.
    """
    groups: list[dict[str, Any]] = []
    for group in getattr(kv_cache_config, "kv_cache_groups", None) or []:
        specs = _kv_group_specs(group)
        if not specs:
            continue
        spec = (
            specs[0]
            if len(specs) == 1
            else SimpleNamespace(
                kv_cache_specs={str(i): s for i, s in enumerate(specs)}
            )
        )
        entry = _bench_engine_kv_cache_spec(spec)
        if getattr(group, "kv_cache_spec", None) is None:
            # Newer vLLM keeps retention on the group's manager policy, not the spec.
            manager_cls = getattr(group, "manager_cls", None)
            if manager_cls is not None:
                entry["manager"] = manager_cls.__name__
            params = getattr(getattr(group, "manager_config", None), "params", None)
            if params is not None:
                entry["manager_params"] = _json_safe(
                    {
                        name: getattr(params, name)
                        for name in getattr(params, "__dataclass_fields__", {})
                    }
                )
            try:
                entry["sliding_window_reach"] = _json_safe(group.sliding_window_reach)
            except Exception:  # noqa: BLE001 - not every policy defines a reach
                pass
        # vLLM's UniformTypeKVCacheSpecs wraps several same-kind specs that
        # differ in per-layer attributes; its own dtype/head_size/
        # num_kv_heads are always None, so fan out the wrapped specs too.
        wrapped_specs = getattr(spec, "kv_cache_specs", None)
        if isinstance(wrapped_specs, dict):
            entry["specs"] = [
                _bench_engine_kv_cache_spec(wrapped)
                for wrapped in wrapped_specs.values()
            ]
        groups.append(entry)
    block: dict[str, Any] = {
        "cache_dtype": _json_safe(getattr(cache_config, "cache_dtype", None)),
        "block_size": _json_safe(getattr(cache_config, "block_size", None)),
        "enable_prefix_caching": _json_safe(
            getattr(cache_config, "enable_prefix_caching", None)
        ),
        "groups": groups,
    }
    layout = getattr(kv_cache_config, "kv_cache_layout", None)
    if layout is not None:
        block["kv_cache_layout"] = _json_safe(layout)
    return block


def _bench_engine_quantization(vllm_config: Any, model_config: Any) -> dict[str, Any]:
    """Quantization as declared by the checkpoint and as resolved by vLLM.

    ``model_config.quantization_config`` is deliberately NOT read: it is the
    user-facing *online*-quantization spec, not the checkpoint dict. The
    normalised checkpoint dict lives on ``model_arch_config``.
    """
    arch_config = getattr(model_config, "model_arch_config", None)
    checkpoint_config = getattr(arch_config, "quantization_config", None)
    quant_config = getattr(vllm_config, "quant_config", None)
    return {
        "method": _json_safe(getattr(model_config, "quantization", None)),
        "checkpoint_config": (
            _json_safe(checkpoint_config)
            if isinstance(checkpoint_config, dict)
            else None
        ),
        "quant_config_class": (
            type(quant_config).__name__ if quant_config is not None else None
        ),
    }


def _bench_engine_versions() -> dict[str, Any]:
    """Engine and runtime versions; every lookup is best-effort."""
    try:
        vllm_version = getattr(vllm, "__version__", None)
    except Exception:
        vllm_version = None
        logger.debug("Could not determine vllm version", exc_info=True)
    try:
        build_commit = getattr(vllm_envs, "VLLM_BUILD_COMMIT", None)
    except Exception:
        build_commit = None
        logger.debug("Could not determine vllm build commit", exc_info=True)
    try:
        dynamo_version = _package_version("ai-dynamo")
    except Exception:
        dynamo_version = None
        logger.debug("Could not determine ai-dynamo package version", exc_info=True)
    return {
        "vllm": _json_safe(vllm_version),
        "vllm_build_commit": _json_safe(build_commit),
        "dynamo": _json_safe(dynamo_version),
        "python": platform.python_version(),
    }


def _bench_capture_engine(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    cudagraph_mode: str,
    cudagraph_capture_sizes: list[int],
    dp_rank: int | None,
) -> dict[str, Any]:
    """One-shot engine provenance for the self-benchmark artifact.

    Every field is read defensively; a missing attribute becomes None and any
    unexpected failure is recorded under ``capture_error``. A provenance gap
    must never cost a collection its measurements. ``cudagraph_mode`` and
    ``cudagraph_capture_sizes`` are the values ``_bench_init`` already
    normalised from ``compilation_config`` for the ``cudagraph`` block in
    ``_bench_write_results``; recording the same values here instead of
    re-deriving them keeps a single source of truth. ``dp_rank`` is likewise
    passed in rather than read from ``parallel_config.data_parallel_rank``:
    see the comment on ``engine["parallel"]["data_parallel_rank"]`` below.
    """
    engine: dict[str, Any] = {}
    try:
        model_config = getattr(vllm_config, "model_config", None)
        cache_config = getattr(vllm_config, "cache_config", None)
        attention_config = getattr(vllm_config, "attention_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        speculative_config = getattr(vllm_config, "speculative_config", None)
        hf_config = getattr(model_config, "hf_config", None)

        engine["attention"] = _bench_engine_attention(attention_config, hf_config)
        engine["kv_cache"] = _bench_engine_kv_cache(cache_config, kv_cache_config)
        engine["kv_cache"]["num_hash_lookahead_tokens"] = _json_safe(
            getattr(vllm_config, "num_hash_lookahead_tokens", 0)
        )
        engine["quantization"] = _bench_engine_quantization(vllm_config, model_config)
        engine["scheduler"] = {
            "max_num_batched_tokens": _json_safe(
                getattr(scheduler_config, "max_num_batched_tokens", None)
            ),
            "max_num_seqs": _json_safe(getattr(scheduler_config, "max_num_seqs", None)),
            "async_scheduling": _json_safe(
                getattr(scheduler_config, "async_scheduling", None)
            ),
            "enable_chunked_prefill": _json_safe(
                getattr(scheduler_config, "enable_chunked_prefill", None)
            ),
            "long_prefill_token_threshold": _json_safe(
                getattr(scheduler_config, "long_prefill_token_threshold", None)
            ),
        }
        engine["model"] = {
            # max_model_len is deliberately NOT recorded here: vLLM's
            # ``--max-model-len -1`` auto-fit lets each engine-core process
            # resolve it from its own workers' available GPU memory, so it
            # is rank-varying data, not engine identity -- the same
            # reasoning that excludes kv_cache's num_gpu_blocks above. It is
            # already recorded per rank at ``limits.max_model_len``.
            "dtype": _json_safe(getattr(model_config, "dtype", None)),
            "model_type": _json_safe(getattr(hf_config, "model_type", None)),
            "architectures": _json_safe(
                getattr(model_config, "architectures", None) or []
            ),
            "model": _json_safe(getattr(model_config, "model", None)),
        }
        engine["parallel"] = {
            "data_parallel_size": _json_safe(
                getattr(parallel_config, "data_parallel_size", None)
            ),
            # The one field that legitimately differs per rank; the merge
            # excludes it from the identical-across-ranks check. Sourced
            # from the resolved dp_rank (self._fpm_dp_rank, computed by
            # _resolve_dp_rank), NOT parallel_config.data_parallel_rank
            # directly: vLLM zeroes that field on every child process for
            # dense (non-MoE) models under external DP (see
            # _resolve_dp_rank's comment), which would silently disagree
            # with this artifact's own ``dp.rank``.
            "data_parallel_rank": _json_safe(dp_rank),
            "tensor_parallel_size": _json_safe(
                getattr(parallel_config, "tensor_parallel_size", None)
            ),
            "pipeline_parallel_size": _json_safe(
                getattr(parallel_config, "pipeline_parallel_size", None)
            ),
            "prefill_context_parallel_size": _json_safe(
                getattr(parallel_config, "prefill_context_parallel_size", None)
            ),
            "decode_context_parallel_size": _json_safe(
                getattr(parallel_config, "decode_context_parallel_size", None)
            ),
            "enable_expert_parallel": _json_safe(
                getattr(parallel_config, "enable_expert_parallel", None)
            ),
            "enable_eplb": _json_safe(getattr(parallel_config, "enable_eplb", None)),
            "all2all_backend": _json_safe(
                getattr(parallel_config, "all2all_backend", None)
            ),
            "eplb_config": _json_safe(getattr(parallel_config, "eplb_config", None)),
        }
        engine["speculative"] = (
            {
                name: _json_safe(getattr(speculative_config, name, None))
                for name in _SPECULATIVE_FIELDS
            }
            if speculative_config is not None
            else None
        )
        engine["graph"] = {
            "cudagraph_mode": cudagraph_mode,
            "cudagraph_capture_sizes": cudagraph_capture_sizes,
            # The worker calls resolve_cudagraph_mode_and_sizes() and rewrites
            # both fields; under a multiproc executor this copy never sees it.
            "resolution": "pre_resolution",
        }
        engine["versions"] = _bench_engine_versions()
        engine["resolved"] = None
        engine["resolution"] = "pending_worker_probe"
    except Exception as error:
        logger.warning("Engine provenance capture failed: %s", error, exc_info=True)
        engine["capture_error"] = str(error)
    return engine


def _ephemeral_port_range(
    path: str = EPHEMERAL_PORT_RANGE_PATH,
) -> tuple[int, int] | None:
    """The kernel's ephemeral port range, or None when it cannot be read.

    Absent on non-Linux hosts, where there is nothing to warn about.
    """
    try:
        with open(path) as f:
            low_text, high_text = f.read().split()[:2]
        low, high = int(low_text), int(high_text)
    except Exception:
        logger.debug("Could not read the ephemeral port range", exc_info=True)
        return None
    return (low, high) if low <= high else None


def _warn_if_fpm_ports_ephemeral(
    base_port: int, dp_size: int, path: str = EPHEMERAL_PORT_RANGE_PATH
) -> str | None:
    """Warn once when the FPM port block sits inside the ephemeral range.

    Each DP rank binds ``base_port + dp_rank``; when ``dp_size > 1`` the
    benchmark synchronizer also binds ``base_port + dp_size``. At
    ``dp_size <= 1`` no synchronizer is ever constructed (see
    ``_bench_init``'s ``if self._bench_dp_size > 1:`` gate), so the only
    bound port is ``base_port`` itself. If the bound block overlaps the
    range the kernel hands out for outbound connections, an unrelated
    connection can take one of those ports first and the bind fails with
    "Address already in use" -- intermittently, and only under load.
    """
    port_range = _ephemeral_port_range(path)
    if port_range is None:
        return None
    try:
        low, high = port_range
        dp_size = int(dp_size)
        first = base_port
        last = base_port + dp_size if dp_size > 1 else base_port
        if last < low or first > high:
            return None
        message = (
            f"FPM ports {first}-{last} overlap this host's ephemeral port range "
            f"{low}-{high}; an outbound connection can take one of them first and "
            f"the publisher bind then fails intermittently. Set "
            f"{ENV_FPM_PORT} to a base below {low}."
        )
        logger.warning(message)
        return message
    except Exception:
        logger.debug("Could not evaluate the FPM port block", exc_info=True)
        return None


def recurrent_shadow_range(
    context: int, headroom: int, block_size: int
) -> tuple[int, int]:
    """State-table positions read/written by admission and its steady steps.

    Keep the state preceding the first query as well as every write position.
    Earlier entries are null placeholders, not allocated token-history pages.
    """
    first = max(0, (context - 1) // block_size)
    end = (context + 1 + headroom + block_size - 1) // block_size
    return first, end


# ---------------------------------------------------------------------------
# Power window: NVML energy over repeated iterations of one point
# ---------------------------------------------------------------------------


class _BenchPowerUnavailable(Exception):
    """A power window cannot be measured; ``reason`` goes into the artifact."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _bench_power_unavailable(reason: str) -> dict:
    """The artifact's ``unavailable`` power block: every key, no zero-fill."""
    return {
        "status": "unavailable",
        "unavailable_reason": reason,
        "gpu_energy": [],
        "window_s": None,
        "window_iterations": None,
        "kv_drift_tokens": None,
        "step_wall_times_s": None,
    }


def _bench_power_block(
    start_mj: Sequence[tuple[str, int]],
    end_mj: Sequence[tuple[str, int]],
    *,
    window_s: float,
    window_iterations: int,
    kv_drift_tokens: int,
    step_wall_times_s: Sequence[float],
    min_window_s: float,
) -> dict:
    """Power block of one finished window from the edge counter readings.

    NVML's total-energy counter is in mJ, which equals W*ms, so the delta is
    the window energy with no unit conversion. A window shorter than the
    minimum (iteration cap reached first), a counter that went backwards
    (wrap or driver reload) or did not advance is reported unavailable,
    never as a short or zero measurement. ``step_wall_times_s`` holds, for
    every forward step completed inside the window and in order (one per
    decode repeat), the interval since the previous non-empty output; the
    collector judges the window's stability from it.
    """
    if window_iterations < 1 or not math.isfinite(window_s) or window_s < min_window_s:
        return _bench_power_unavailable("window_below_minimum")
    gpu_energy = []
    for (gpu_uuid, start), (_, end) in zip(start_mj, end_mj, strict=True):
        if end < start:
            return _bench_power_unavailable("counter_wrap")
        if end == start:
            return _bench_power_unavailable("counter_not_advancing")
        gpu_energy.append({"gpu_uuid": gpu_uuid, "energy_wms": float(end - start)})
    return {
        "status": "measured",
        "unavailable_reason": None,
        "gpu_energy": gpu_energy,
        "window_s": float(window_s),
        "window_iterations": int(window_iterations),
        "kv_drift_tokens": int(kv_drift_tokens),
        "step_wall_times_s": [float(value) for value in step_wall_times_s],
    }


def _bench_nvml_reason(error: Exception) -> str:
    if (
        pynvml is not None
        and isinstance(error, pynvml.NVMLError)
        and getattr(error, "value", None) == pynvml.NVML_ERROR_NO_PERMISSION
    ):
        return "nvml_permission"
    return "nvml_error"


def _bench_power_device_ids(parallel_config: Any, visible: str | None) -> list[int]:
    """CUDA ordinals of the GPUs this attention-DP rank's model workers use.

    Follows vLLM's worker device choice: worker ``i`` runs on the logical GPU
    ``ParallelConfig.get_local_gpu_index(i)`` (vLLM 0.33 and later). On older
    vLLM this mirrors ``gpu_worker.Worker.init_device`` of vLLM 0.32.0, where
    worker ``i`` of DP-local rank ``d`` has logical id ``d * world_size + i``.
    Under in-node multiprocess DP every engine core keeps the full
    ``CUDA_VISIBLE_DEVICES``, and an ``assigned_physical_gpu_ids`` entry names
    a ``CUDA_VISIBLE_DEVICES`` entry by value
    (``Platform.logical_device_id_to_visible_device_id``). The workers inherit
    this process's CUDA environment (or are this process), so each ordinal
    names the worker's GPU here too. Ray, external-launcher and multi-node
    layouts have no local mapping (``get_local_gpu_index`` returns the bare
    local rank there).
    """
    if (
        getattr(parallel_config, "distributed_executor_backend", None)
        in ("ray", "external_launcher")
        or getattr(parallel_config, "data_parallel_backend", None) == "ray"
        or getattr(parallel_config, "nnodes_within_dp", 1) != 1
    ):
        raise _BenchPowerUnavailable("gpu_mapping_unavailable")
    world_size = int(getattr(parallel_config, "world_size", 1) or 1)
    local_gpu_index = getattr(parallel_config, "get_local_gpu_index", None)
    if callable(local_gpu_index):
        logical = [int(local_gpu_index(rank)) for rank in range(world_size)]
    else:
        dp_local_rank = getattr(parallel_config, "data_parallel_rank_local", None)
        if dp_local_rank is None:
            dp_local_rank = getattr(parallel_config, "data_parallel_index", 0) or 0
        logical = [dp_local_rank * world_size + rank for rank in range(world_size)]
    # vLLM treats an empty CUDA_VISIBLE_DEVICES as unset.
    entries = [entry.strip() for entry in (visible or "").split(",") if entry.strip()]
    assigned = getattr(parallel_config, "assigned_physical_gpu_ids", None)
    if assigned is None:
        if entries and max(logical) >= len(entries):
            raise _BenchPowerUnavailable("gpu_mapping_unavailable")
        return logical
    if max(logical) >= len(assigned):
        raise _BenchPowerUnavailable("gpu_mapping_unavailable")
    physical = [int(assigned[device]) for device in logical]
    if not entries:
        return physical
    # vLLM matches UUID entries through NVML indices, which need not follow
    # CUDA order; only integer entries map without NVML.
    if not all(entry.isdigit() for entry in entries):
        raise _BenchPowerUnavailable("gpu_mapping_unavailable")
    visible_ids = [int(entry) for entry in entries]
    if any(device not in visible_ids for device in physical):
        raise _BenchPowerUnavailable("gpu_mapping_unavailable")
    return [visible_ids.index(device) for device in physical]


def _bench_cuda_device_uuid(ordinal: int) -> str:
    """NVML-format UUID of CUDA device ``ordinal`` in this process.

    Reads the driver API directly: ``cuInit`` and ``cuDeviceGetUuid`` create
    no CUDA context and allocate no device memory.
    """
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    for call, args in (
        ("cuInit", (0,)),
        ("cuDeviceGet", (ctypes.byref(device), int(ordinal))),
        ("cuDeviceGetUuid_v2", (raw, device)),
    ):
        status = getattr(cuda, call)(*args)
        if status != 0:
            raise RuntimeError(f"{call} returned CUDA error {status}")
    value = bytes(raw).hex()
    return f"GPU-{value[:8]}-{value[8:12]}-{value[12:16]}-{value[16:20]}-{value[20:]}"


def _bench_open_power_gpus(ordinals: Sequence[int]) -> list[tuple[str, Any]]:
    """NVML handles and UUIDs of the GPUs at CUDA ``ordinals``.

    Each GPU is identified by the UUID CUDA reports for the ordinal the worker
    runs on and opened by that UUID, never by an NVML index: NVML indexes in
    PCI bus order, CUDA by default does not, and other GPUs on the node are
    never touched. A successful open holds one NVML initialization, which
    ``_bench_close_power_gpus`` releases.
    """
    try:
        uuids = [_bench_cuda_device_uuid(ordinal) for ordinal in ordinals]
    except Exception as error:
        logger.warning("Power window: cannot identify the rank's GPUs", exc_info=True)
        raise _BenchPowerUnavailable("gpu_mapping_unavailable") from error
    if pynvml is None:
        logger.warning("Power window: nvidia-ml-py (pynvml) is not installed")
        raise _BenchPowerUnavailable("nvml_error")
    try:
        pynvml.nvmlInit()
    except Exception as error:
        logger.warning("Power window: cannot initialize NVML", exc_info=True)
        raise _BenchPowerUnavailable(_bench_nvml_reason(error)) from error
    try:
        return [
            (uuid_value, pynvml.nvmlDeviceGetHandleByUUID(uuid_value))
            for uuid_value in uuids
        ]
    except Exception as error:
        logger.warning("Power window: cannot open the rank's GPUs", exc_info=True)
        _bench_close_power_gpus()
        raise _BenchPowerUnavailable(_bench_nvml_reason(error)) from error


def _bench_close_power_gpus() -> None:
    """Release the NVML initialization of ``_bench_open_power_gpus``; NVML
    counts initializations, so other NVML users in the process keep theirs.
    Handles of the released initialization must not be used again."""
    try:
        pynvml.nvmlShutdown()
    except Exception:
        logger.warning("Power window: NVML shutdown failed", exc_info=True)


def _bench_read_gpu_energy(gpus: Sequence[tuple[str, Any]]) -> list[tuple[str, int]]:
    """Cumulative NVML energy counter (mJ) of every GPU, in ``gpus`` order."""
    if pynvml is None:
        raise _BenchPowerUnavailable("nvml_error")
    try:
        return [
            (uuid_value, int(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)))
            for uuid_value, handle in gpus
        ]
    except Exception as error:
        logger.warning("Power window: NVML energy read failed", exc_info=True)
        raise _BenchPowerUnavailable(_bench_nvml_reason(error)) from error


@dataclass
class _BenchPowerWindow:
    """One point's power window, from its opening group round to its close."""

    point: BenchmarkPoint
    # NVML handles read at the window's edges.
    gpus: list[tuple[str, Any]]
    # Monotonic time right after the opening round; the window's start edge.
    t0: float
    # Output time the next step interval is measured from: the latency
    # sample's last non-empty output, then each completed repeat's.
    last_output: float
    # Monotonic time by which the outstanding repeat must have completed and
    # drained; reset whenever a repeat is issued.
    deadline: float
    # Start counter readings (mJ); empty when the start read failed.
    start: list[tuple[str, int]]
    # Resident KV tokens at the start (decode); 0 for prefill.
    kv_tokens: int = 0
    # The latency sample's prompts and cache salts (prefill).
    prompts: list[list[int]] = field(default_factory=list)
    salts: list[str] | None = None
    # Group rounds taken so far, including the opening one.
    rounds: int = 1
    dispatched: int = 0
    completed: int = 0
    step_wall_times_s: list[float] = field(default_factory=list)
    stopping: bool = False
    # Why this rank's window is unpowered; the group still iterates.
    failure: str | None = None
    # The next prefill repeat, decided while the previous one runs.
    next_repeat: list[Request] | None = None


# ---------------------------------------------------------------------------
# Benchmark mode dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkConfig:
    mode: BenchmarkMode = "agg"
    randomize_kda_state: bool = False
    hybrid_live_state: bool = False
    warmup_iterations: int = 5
    output_path: str = "/tmp/benchmark_results.json"
    timeout: int = 900
    prefill_max_new_token_samples: int = 64
    prefill_max_kv_read_token_samples: int = 16
    decode_max_kv_read_token_samples: int = 128
    decode_max_batch_size_samples: int = 128
    prefix_max_batch_size_samples: int = 3
    # Cap on the decode batch-size axis, independent of the engine's own
    # max_num_running_reqs: points above the cap are never generated. None
    # keeps the historical behavior (axis runs to the engine limit).
    max_batch_size: int | None = None
    # Measure the manifest's imbalanced prefill points (explicit rows, or a
    # partition) as well as its uniform ones. Those points come from an
    # explicit --benchmark-points-file; see the flag's comment in backend_args
    # for why this defaults off.
    collect_imbalanced: bool = False
    # Minimum power window per point in seconds; 0 disables the window. The
    # latency sample is collected the same way either way.
    power_window_s: float = 0.0


def _bench_point_is_imbalanced(candidate: PrefillPointCandidate) -> bool:
    """Whether this point spreads work unevenly across the batch.

    Carrying explicit rows is not the test: a work-delta manifest writes the
    uniform reference batch as rows too, and that batch is the subtrahend every
    imbalanced label is measured against. Dropping it would leave the spread
    points with nothing to be a difference from.
    """
    if candidate.partition is not None:
        return True
    if candidate.rows is None:
        return False
    return len({tuple(row) for row in candidate.rows}) > 1


def _bench_origin_reason(generated: bool) -> str:
    """The sample reason that records where a manifest point came from.

    ``explicit`` is load-bearing downstream: it means the operator asked for
    this exact point, so an infeasible one is an error and a run-time failure
    aborts rather than skips. A point this class planned itself carries no such
    request and must not borrow that promise.
    """
    return "imbalance" if generated else "explicit"


class _BenchPhase(enum.Enum):
    IDLE = "idle"
    WARMUP = "warmup"
    PREFILL_SWEEP = "prefill_sweep"
    DECODE_SWEEP = "decode_sweep"
    DONE = "done"


EAGER_WARMUP_REASON = "eager_warmup"
# Prefill provenance stamps: how a point that reads past KV got that KV.
PREFILL_REAL_SEED_REASON = "prefill_real_seed"
PREFILL_FAKE_PREFIX_REASON = "prefill_fake_prefix"


@dataclass
class BenchmarkPoint:
    point_type: str  # "prefill" or "decode"
    benchmark_id: int = 0
    total_prefill_tokens: int = 0
    total_kv_read_tokens: int = 0
    batch_size: int = 1
    expected_cudagraph_mode: str = "NONE"
    expected_capture_size: int | None = None
    padding_tokens: int | None = None
    sample_reasons: list[str] = field(default_factory=list)
    # None -> equal split (the historical behaviour). Set only by explicit
    # schema-v2 manifests; the generated grid never populates it.
    partition: dict | None = None
    # Explicit per-request ``[new_tokens, kv_read_tokens]``, from a schema-v3
    # manifest. Takes precedence over ``partition``: regime calibration solves
    # its rows from an inequality on every request and no shape parameter can
    # reproduce them.
    rows: list[list[int]] | None = None


def benchmark_content_point_key(point: dict) -> str:
    """Content coordinates, independent of grid numbering and provenance labels."""
    payload = {
        "point_type": point["point_type"],
        "batch_size": point["batch_size"],
        "total_prefill_tokens": point.get("total_prefill_tokens", 0),
        "total_kv_read_tokens": point.get("total_kv_read_tokens", 0),
        "partition": point.get("partition"),
        "rows": point.get("rows"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass
class BenchmarkPointResult:
    point: BenchmarkPoint
    fpms: list = field(default_factory=list)


@dataclass
class SkippedBenchmarkPoint:
    point: BenchmarkPoint
    reason: str


@dataclass
class _BenchmarkWarmupEvidence:
    kind: str
    requested_shape: dict
    forward_index_start: int | None
    completed_points_before: int
    status: str = "running"
    validation: dict = field(
        default_factory=lambda: {"status": "not_performed", "reason": None}
    )
    forward_index_end: int | None = None
    observed_forward_count: int = 0
    first_scheduled_requests: ScheduledRequestMetrics | None = None
    last_scheduled_requests: ScheduledRequestMetrics | None = None


def _bench_observed_cudagraph(stats: Any | None) -> dict:
    """Copy optional CPU dispatch metadata, never infer mode from a point."""
    if stats is not None:
        try:
            return {
                "status": "observed",
                "runtime_mode": stats.runtime_mode,
                "num_unpadded_tokens": stats.num_unpadded_tokens,
                "num_padded_tokens": stats.num_padded_tokens,
                "num_paddings": stats.num_paddings,
            }
        except AttributeError:
            # A runtime exposing only part of the optional structure does not
            # establish which graph executed. Keep the collection usable.
            pass
    return {
        "status": "unavailable",
        "runtime_mode": None,
        "num_unpadded_tokens": None,
        "num_padded_tokens": None,
        "num_paddings": None,
    }


@dataclass
class _BenchmarkGroupResult:
    rank_results: list[dict]
    stop_requested: bool


@dataclass
class _BenchmarkStageRound:
    """Group view of one warm-up stage round (``_BenchmarkSynchronizer.stage_round``).

    ``all_done`` once every rank has closed its build for the rung; ``ok`` is
    then the group verdict (every rank's local outcome ok), else None.
    """

    all_done: bool
    ok: bool | None


@dataclass(frozen=True)
class _BenchmarkCapacityEnvelope:
    """Rank-local limits that affect synthetic benchmark grid feasibility."""

    max_model_len: int
    max_num_scheduled_tokens: int
    max_num_running_reqs: int
    usable_blocks_without_watermark: int
    usable_blocks_with_watermark: int
    grid_invariants_digest: str
    # KV warm-up eligibility is host-local (dataset availability, model
    # layout); folding it into the negotiated envelope makes every rank take
    # the same real/fake plan before the grid digest is synchronized.
    kvwarm_eligible: bool = True

    @classmethod
    def from_dict(cls, payload: object) -> _BenchmarkCapacityEnvelope:
        if not isinstance(payload, dict):
            raise RuntimeError("attention-DP benchmark capacity must be an object")
        positive_fields = (
            "max_model_len",
            "max_num_scheduled_tokens",
            "max_num_running_reqs",
        )
        nonnegative_fields = (
            "usable_blocks_without_watermark",
            "usable_blocks_with_watermark",
        )
        values: dict[str, int] = {}
        for name in positive_fields:
            value = payload.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RuntimeError(
                    f"attention-DP benchmark capacity has invalid {name}={value!r}"
                )
            values[name] = value
        for name in nonnegative_fields:
            value = payload.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise RuntimeError(
                    f"attention-DP benchmark capacity has invalid {name}={value!r}"
                )
            values[name] = value
        digest = payload.get("grid_invariants_digest")
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError(
                "attention-DP benchmark capacity has invalid grid invariants digest"
            )
        eligible = payload.get("kvwarm_eligible", True)
        if not isinstance(eligible, bool):
            raise RuntimeError(
                f"attention-DP benchmark capacity has invalid kvwarm_eligible={eligible!r}"
            )
        return cls(
            max_model_len=values["max_model_len"],
            max_num_scheduled_tokens=values["max_num_scheduled_tokens"],
            max_num_running_reqs=values["max_num_running_reqs"],
            usable_blocks_without_watermark=values["usable_blocks_without_watermark"],
            usable_blocks_with_watermark=values["usable_blocks_with_watermark"],
            grid_invariants_digest=digest,
            kvwarm_eligible=eligible,
        )

    @classmethod
    def common(
        cls, capacities: Sequence[_BenchmarkCapacityEnvelope]
    ) -> _BenchmarkCapacityEnvelope:
        if not capacities:
            raise RuntimeError("attention-DP benchmark has no capacity reports")
        invariant_digests = {capacity.grid_invariants_digest for capacity in capacities}
        if len(invariant_digests) != 1:
            raise RuntimeError(
                "attention-DP benchmark grid invariants differ across ranks"
            )
        return cls(
            max_model_len=min(capacity.max_model_len for capacity in capacities),
            max_num_scheduled_tokens=min(
                capacity.max_num_scheduled_tokens for capacity in capacities
            ),
            max_num_running_reqs=min(
                capacity.max_num_running_reqs for capacity in capacities
            ),
            usable_blocks_without_watermark=min(
                capacity.usable_blocks_without_watermark for capacity in capacities
            ),
            kvwarm_eligible=all(capacity.kvwarm_eligible for capacity in capacities),
            usable_blocks_with_watermark=min(
                capacity.usable_blocks_with_watermark for capacity in capacities
            ),
            grid_invariants_digest=capacities[0].grid_invariants_digest,
        )


def _benchmark_point_digest(point: BenchmarkPoint) -> str:
    payload = json.dumps(
        asdict(point),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _balanced_partition(
    total: int,
    count: int,
    *,
    unit: int = 1,
    minimum_units: int = 0,
) -> list[int]:
    """Split an exact total as evenly as possible in ``unit`` increments."""
    if count < 1:
        raise ValueError("count must be positive")
    if unit < 1:
        raise ValueError("unit must be positive")
    if total < 0 or total % unit != 0:
        raise ValueError("total must be a non-negative multiple of unit")

    total_units = total // unit
    required_units = count * minimum_units
    if total_units < required_units:
        raise ValueError("total is too small for the requested minimum")

    quotient, remainder = divmod(total_units - required_units, count)
    return [
        (minimum_units + quotient + int(index < remainder)) * unit
        for index in range(count)
    ]


def _imbalanced_partition(
    total: int,
    count: int,
    *,
    unit: int = 1,
    minimum_units: int = 0,
    high_count: int,
    fraction: float,
) -> list[int]:
    """Split an exact total UNEVENLY, conserving the total exactly.

    ``_balanced_partition``'s counterpart. ``high_count`` requests are raised
    to ``mean * (1 + fraction)`` and the remainder absorb the deficit, so the
    sum is bit-for-bit the same as the balanced split of the same total. That
    exactness is the point: intra-batch work-delta modelling subtracts the
    equal-length batch with the SAME totals, and any drift in the conserved
    sum would show up as signal.

    ``unit`` and ``minimum_units`` carry the same meaning as in
    ``_balanced_partition`` -- KV read lengths must stay block-aligned for the
    prefix cache to hit, so the perturbation is applied in whole units.

    Raises ValueError when the requested split cannot be realised (fraction
    too large for the mean, or the low group would fall below the minimum).
    """
    if count < 1:
        raise ValueError("count must be positive")
    if unit < 1:
        raise ValueError("unit must be positive")
    if total < 0 or total % unit != 0:
        raise ValueError("total must be a non-negative multiple of unit")
    if not 0 < high_count < count:
        raise ValueError("high_count must be strictly between 0 and count")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie in (0, 1)")

    total_units = total // unit
    low_count = count - high_count
    if total_units < count * minimum_units:
        raise ValueError("total is too small for the requested minimum")

    mean_units = total_units / count
    high_units = int(round(mean_units * (1.0 + fraction)))
    high_units = max(high_units, minimum_units)
    # Conservation fixes the low group once the high group is chosen.
    low_total_units = total_units - high_units * high_count
    if low_total_units < low_count * minimum_units:
        raise ValueError("fraction too large: low group would fall below the minimum")

    quotient, remainder = divmod(low_total_units, low_count)
    if quotient < minimum_units:
        raise ValueError("fraction too large: low group would fall below the minimum")

    units = [high_units] * high_count
    units.extend(quotient + int(index < remainder) for index in range(low_count))
    if sum(units) != total_units:
        raise ValueError("imbalanced partition failed to conserve the total")
    return [value * unit for value in units]


def _powers_of_two_up_to(limit: int) -> list[int]:
    if limit < 1:
        return []
    values: list[int] = []
    value = 1
    while value <= limit:
        values.append(value)
        value *= 2
    return values


def _uniformly_limit_axis(values: Sequence[int], max_samples: int) -> list[int]:
    """Uniformly select at most ``max_samples``, retaining both endpoints."""
    if max_samples < 2:
        raise ValueError("uniform axis sample limits must be at least 2")
    if len(values) <= max_samples:
        return list(values)

    last_index = len(values) - 1
    intervals = max_samples - 1
    return [
        values[(sample * last_index + intervals // 2) // intervals]
        for sample in range(max_samples)
    ]


def _limit_cudagraph_axis(
    values: Sequence[int],
    capture_sizes: Sequence[int],
    max_samples: int,
) -> list[int]:
    """Limit a graph-aware axis while preserving a small eager tail.

    Values above the largest configured CUDA Graph capture size run eagerly.
    When those eager-tail values are at most 20% of all candidates, retain the
    complete tail and spend the remaining sample budget on the graph-covered
    prefix. If the tail is larger, use the existing uniform whole-axis limit.
    """
    if max_samples < 2:
        raise ValueError("uniform axis sample limits must be at least 2")

    candidates = list(values)
    if len(candidates) <= max_samples:
        return candidates

    captures = [int(size) for size in capture_sizes if int(size) >= 1]
    if not captures:
        return _uniformly_limit_axis(candidates, max_samples)

    max_capture_size = max(captures)
    graph_points = [value for value in candidates if value <= max_capture_size]
    eager_tail = [value for value in candidates if value > max_capture_size]

    # Compare as integers so the inclusive 20% boundary is exact.
    protect_eager_tail = bool(eager_tail) and len(eager_tail) * 5 <= len(candidates)
    graph_budget = max_samples - len(eager_tail)
    if not protect_eager_tail or not graph_points or graph_budget < 1:
        return _uniformly_limit_axis(candidates, max_samples)

    if graph_budget == 1:
        limited_graph_points = [graph_points[0]]
    else:
        limited_graph_points = _uniformly_limit_axis(graph_points, graph_budget)
    return limited_graph_points + eager_tail


def _cudagraph_axis_points(
    capture_sizes: Sequence[int],
    limit: int,
) -> list[int]:
    """Return all ``{C, C+1}`` boundaries plus a geometric eager tail."""
    if limit < 1:
        return []

    configured_captures = sorted(
        {int(size) for size in capture_sizes if int(size) >= 1}
    )
    if not configured_captures:
        return sorted(set(_powers_of_two_up_to(limit) + [limit]))
    captures = [size for size in configured_captures if size <= limit]

    points: set[int] = set()
    for capture_size in captures:
        points.add(capture_size)
        if capture_size < limit:
            points.add(capture_size + 1)

    if configured_captures[-1] <= limit:
        tail: list[int] = []
        value = configured_captures[-1] * 2
        while value < limit:
            tail.append(value)
            value *= 2
        points.update(tail)
    points.add(limit)
    return sorted(points)


# ---------------------------------------------------------------------------
# Attention-DP benchmark synchronization
# ---------------------------------------------------------------------------


class _BenchmarkSynchronizer:
    """Align one measured benchmark iteration across attention-DP ranks.

    Rank 0 owns a ROUTER socket and every other rank owns a DEALER socket. A
    scheduler first constructs its complete measured ``SchedulerOutput``, then
    blocks here until every rank reports the same benchmark point. Rank 0 uses
    a prepare/arm handshake before sending ``GO`` so a rank that disappeared
    after READY cannot release the remaining ranks into an ADP collective. The
    scheduler records its schedule timestamp after ``GO``, so barrier wait is
    excluded from the measured iteration wall time. Small post-GO delivery and
    model-runner launch skew can remain because this operates at scheduler level.

    The KV warm-up stage round (``stage_round``) is a blocking phase like the
    others, but every rank enters it at the same point of every idle step,
    before its forward pass, so no rank ever blocks here while a peer is
    still running the collective forward passes of its build.
    """

    MAX_SYNC_TIMEOUT_SECONDS = 10
    FINAL_GO_GRACE_SECONDS = 1
    # Wait budget of the capacity phase alone. A rank reports its capacity
    # only after proving the host-local inputs of the KV warm-up (dataset
    # download, hash and parse, tokenizer load, content probe), and that
    # work takes far longer on a cold host than the protocol timeout allows
    # between ranks. The phase precedes every measurement, so a long wait
    # costs startup time only.
    CAPACITY_TIMEOUT_SECONDS = 300
    # Stage status a rank reports in a warm-up round (``stage_round``).
    STAGE_PHASES = ("none", "building", "done")

    def __init__(
        self,
        *,
        dp_rank: int,
        dp_size: int,
        master_ip: str,
        port: int,
        timeout: float,
        endpoint: str | None = None,
    ) -> None:
        if dp_size < 2:
            raise ValueError("benchmark synchronization requires dp_size >= 2")
        if not 0 <= dp_rank < dp_size:
            raise ValueError(f"invalid dp_rank={dp_rank} for dp_size={dp_size}")

        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.port = port
        self._timeout_ms = max(
            1,
            min(int(timeout * 1000), self.MAX_SYNC_TIMEOUT_SECONDS * 1000),
        )
        self._run_id = uuid.uuid4().hex if dp_rank == 0 else None
        self._ctx = zmq.Context.instance()

        if dp_rank == 0:
            self._socket = self._ctx.socket(zmq.ROUTER)
            self._socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
            self._endpoint = endpoint or f"tcp://*:{port}"
            self._socket.bind(self._endpoint)
        else:
            self._socket = self._ctx.socket(zmq.DEALER)
            self._socket.setsockopt(zmq.IDENTITY, str(dp_rank).encode())
            self._endpoint = endpoint or f"tcp://{master_ip}:{port}"
            self._socket.connect(self._endpoint)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._cleanup_complete = False
        self._flush_on_close = False

    @property
    def run_id(self) -> str | None:
        return self._run_id

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_ms / 1000

    @property
    def capacity_timeout_seconds(self) -> float:
        return max(self.timeout_seconds, float(self.CAPACITY_TIMEOUT_SECONDS))

    def close(self) -> None:
        linger = (
            self._timeout_ms + int(self.FINAL_GO_GRACE_SECONDS * 1000)
            if self._cleanup_complete or self._flush_on_close
            else 0
        )
        self._socket.close(linger=linger)

    def negotiate_capacity(
        self, local_capacity: _BenchmarkCapacityEnvelope
    ) -> _BenchmarkCapacityEnvelope:
        """Agree on the minimum capacity that every attention-DP rank can run.

        The wait for the peers' reports (rank 0 for every follower's capacity,
        a follower for rank 0's result) runs on the capacity budget; the
        acknowledgement round after it keeps the protocol timeout."""
        message = {
            "type": "capacity",
            "benchmark_id": 0,
            "dp_rank": self.dp_rank,
            "capacity": asdict(local_capacity),
        }
        if self.dp_rank == 0:
            return self._coordinate_capacity(message)

        deadline = time.monotonic() + self.capacity_timeout_seconds
        self._socket.send_json(message)
        reply = self._recv_follower(deadline, 0, "capacity_result")
        common_capacity = _BenchmarkCapacityEnvelope.from_dict(reply.get("capacity"))
        self._socket.send_json(
            {
                "type": "capacity_ack",
                "benchmark_id": 0,
                "dp_rank": self.dp_rank,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        self._recv_follower(deadline, 0, "capacity_commit")
        return common_capacity

    def synchronize_grid(
        self,
        *,
        grid_digest: str,
        expected_points: int,
        missing_phases: Sequence[str],
    ) -> None:
        """Verify that all ranks built the same complete grid before warmup."""
        message = {
            "type": "grid",
            "benchmark_id": 0,
            "dp_rank": self.dp_rank,
            "grid_digest": grid_digest,
            "expected_points": expected_points,
            "missing_phases": list(missing_phases),
        }
        if self.dp_rank == 0:
            self._coordinate_grid(message)
            return

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(message)
        self._recv_follower(deadline, 0, "grid_prepare")
        self._socket.send_json(
            {
                "type": "grid_ack",
                "benchmark_id": 0,
                "dp_rank": self.dp_rank,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        self._recv_follower(deadline, 0, "grid_commit")

    def synchronize(
        self,
        point: BenchmarkPoint,
        output_summary: dict | None = None,
        validation_error: str | None = None,
    ) -> str:
        ready = {
            "type": "ready",
            "dp_rank": self.dp_rank,
            "benchmark_id": point.benchmark_id,
            "point_digest": _benchmark_point_digest(point),
            "output_summary": output_summary or {},
            "validation_error": validation_error,
        }
        if self.dp_rank == 0:
            return self._coordinate(ready)

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(ready)
        self._follower_phase(deadline, point.benchmark_id, "prepare", "prepared")
        deadline = time.monotonic() + self.timeout_seconds
        self._follower_phase(deadline, point.benchmark_id, "arm", "armed")
        go_deadline = (
            time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        )
        reply = self._recv_follower(go_deadline, point.benchmark_id, "go")
        run_id = reply.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise RuntimeError("attention-DP benchmark GO did not include run_id")
        if self._run_id is not None and self._run_id != run_id:
            raise RuntimeError(
                "attention-DP benchmark run_id changed during the sweep: "
                f"expected={self._run_id} actual={run_id}"
            )
        self._run_id = run_id
        return run_id

    def _coordinate_capacity(self, local_message: dict) -> _BenchmarkCapacityEnvelope:
        capacities = [
            _BenchmarkCapacityEnvelope.from_dict(local_message.get("capacity"))
        ]
        identities: dict[int, bytes] = {}
        seen_identities: set[bytes] = set()
        deadline = time.monotonic() + self.capacity_timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, 0)
                seen_identities.add(identity)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "capacity"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(
                        f"invalid attention-DP benchmark capacity: {message}"
                    )
                capacities.append(
                    _BenchmarkCapacityEnvelope.from_dict(message.get("capacity"))
                )
                identities[rank] = identity

            common_capacity = _BenchmarkCapacityEnvelope.common(capacities)
            self._send_to_all(
                identities,
                {
                    "type": "capacity_result",
                    "benchmark_id": 0,
                    "capacity": asdict(common_capacity),
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=0,
                expected_type="capacity_ack",
            )
            self._send_to_all(
                identities,
                {"type": "capacity_commit", "benchmark_id": 0},
            )
            return common_capacity
        except Exception as error:
            self._notify_error(seen_identities, str(error))
            raise

    def _coordinate_grid(self, local_message: dict) -> None:
        expected = {
            "grid_digest": local_message.get("grid_digest"),
            "expected_points": local_message.get("expected_points"),
            "missing_phases": local_message.get("missing_phases"),
        }
        identities: dict[int, bytes] = {}
        seen_identities: set[bytes] = set()
        mismatches: list[str] = []
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, 0)
                seen_identities.add(identity)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "grid"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(
                        f"invalid attention-DP benchmark grid report: {message}"
                    )
                actual = {
                    "grid_digest": message.get("grid_digest"),
                    "expected_points": message.get("expected_points"),
                    "missing_phases": message.get("missing_phases"),
                }
                if actual != expected:
                    mismatches.append(
                        "attention-DP benchmark grid mismatch on "
                        f"rank {rank}: rank0={expected} rank{rank}={actual}"
                    )
                identities[rank] = identity

            if mismatches:
                raise RuntimeError("; ".join(mismatches))
            self._send_to_all(
                identities,
                {"type": "grid_prepare", "benchmark_id": 0},
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=0,
                expected_type="grid_ack",
            )
            self._send_to_all(
                identities,
                {"type": "grid_commit", "benchmark_id": 0},
            )
        except Exception as error:
            self._notify_error(seen_identities, str(error))
            raise

    def collect_result(
        self,
        point: BenchmarkPoint,
        fpms: list[dict],
        *,
        stop_requested: bool = False,
        stop_deadline_monotonic: float | None = None,
    ) -> _BenchmarkGroupResult:
        """Gather one completed iteration and agree whether to stop the sweep."""
        result = {
            "type": "result",
            "dp_rank": self.dp_rank,
            "benchmark_id": point.benchmark_id,
            "point_digest": _benchmark_point_digest(point),
            "fpms": fpms,
            "stop_requested": stop_requested,
        }
        if self.dp_rank == 0:
            return self._coordinate_results(result, stop_deadline_monotonic)

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(result)
        self._recv_follower(deadline, point.benchmark_id, "group_prepare")
        stop_requested = stop_requested or self._deadline_elapsed(
            stop_deadline_monotonic
        )
        self._socket.send_json(
            {
                "type": "group_prepared",
                "dp_rank": self.dp_rank,
                "benchmark_id": point.benchmark_id,
                "stop_requested": stop_requested,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        reply = self._recv_follower(deadline, point.benchmark_id, "group")
        rank_results = reply.get("rank_results")
        if not isinstance(rank_results, list):
            raise RuntimeError("attention-DP benchmark group has no rank results")
        group_stop_requested = reply.get("stop_requested")
        if not isinstance(group_stop_requested, bool):
            raise RuntimeError("attention-DP benchmark group has invalid stop decision")
        self._socket.send_json(
            {
                "type": "group_ack",
                "dp_rank": self.dp_rank,
                "benchmark_id": point.benchmark_id,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        self._recv_follower(deadline, point.benchmark_id, "group_commit")
        return _BenchmarkGroupResult(rank_results, group_stop_requested)

    def abort(self, error: str) -> None:
        """Notify peers before local benchmark cleanup closes the socket."""
        if self.dp_rank == 0:
            self._notify_error(self._all_follower_identities(), f"rank 0: {error}")
            return
        self._socket.send_json(
            {"type": "abort", "dp_rank": self.dp_rank, "error": error}
        )
        self._flush_on_close = True

    def synchronize_boundary(
        self,
        benchmark_id: int,
        stop_requested: bool,
        *,
        stop_deadline_monotonic: float | None = None,
    ) -> bool:
        """Agree whether another benchmark point may start."""
        boundary = {
            "type": "boundary",
            "dp_rank": self.dp_rank,
            "benchmark_id": benchmark_id,
            "stop_requested": stop_requested,
        }
        if self.dp_rank == 0:
            return self._coordinate_boundary(boundary, stop_deadline_monotonic)

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(boundary)
        self._recv_follower(deadline, benchmark_id, "boundary_prepare")
        stop_requested = stop_requested or self._deadline_elapsed(
            stop_deadline_monotonic
        )
        self._socket.send_json(
            {
                "type": "boundary_prepared",
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
                "stop_requested": stop_requested,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds
        reply = self._recv_follower(deadline, benchmark_id, "boundary_decision")
        group_stop_requested = reply.get("stop_requested")
        if not isinstance(group_stop_requested, bool):
            raise RuntimeError("attention-DP benchmark boundary has invalid decision")
        self._socket.send_json(
            {
                "type": "boundary_ack",
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        self._recv_follower(deadline, benchmark_id, "boundary_commit")
        return group_stop_requested

    def synchronize_cleanup(self) -> None:
        """Confirm every rank cleared synthetic state before publishing results."""
        benchmark_id = 0
        ready = {
            "type": "cleanup_ready",
            "dp_rank": self.dp_rank,
            "benchmark_id": benchmark_id,
        }
        if self.dp_rank == 0:
            self._coordinate_cleanup(ready)
            self._cleanup_complete = True
            return

        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(ready)
        self._recv_follower(deadline, benchmark_id, "cleanup_release")
        self._socket.send_json(
            {
                "type": "cleanup_ack",
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
            }
        )
        deadline = time.monotonic() + self.timeout_seconds + self.FINAL_GO_GRACE_SECONDS
        self._recv_follower(deadline, benchmark_id, "cleanup_complete")
        self._cleanup_complete = True

    def stage_round(
        self, seq: int, batch: int | None, phase: str, ok: bool | None
    ) -> _BenchmarkStageRound:
        """Exchange this rank's warm-up stage status with the group; blocking.

        Every attention-DP rank calls this once per idle DECODE_SWEEP step, at
        the same point of the step and before its forward pass, so no rank
        ever waits here while a peer is still inside a collective. ``seq`` is
        this rank's count of rounds, ``phase`` is ``"none"`` (no stage
        active), ``"building"`` or ``"done"``, and ``ok`` is the local outcome
        once done. Rank 0 collects every follower's status and every rank
        receives the same group view in the same step: ``all_done`` once every
        rank is done, with the verdict ``ok`` = every local outcome ok. A
        follower whose ``seq`` or ``batch`` disagrees with rank 0 has fallen
        out of lockstep; that is a protocol error, never a wait. Past the
        protocol timeout it raises TimeoutError; a protocol violation or a
        peer abort raises RuntimeError, like the other phases.

        The prefill sweep's real-seed shots (``_bench_realseed_wait_for_peers``) use
        the same rounds once per PREFILL_SWEEP step, with the point's
        ``benchmark_id`` as ``batch``, while a real-seed point is parked
        between its staging shot and its measured shot.

        Isolation from the point protocol: warm-up rounds run only in the
        DECODE_SWEEP idle steps between a point's result commit (or the grid
        commit) and the next point's injection, and real-seed rounds only
        between a point's staging shot and the admission of its measured
        shot, so no other protocol message is in flight; the only traffic
        is stage_round/stage_round_result plus the abort/error notices every
        phase honours.
        """
        if phase not in self.STAGE_PHASES:
            raise ValueError(f"invalid attention-DP stage round phase: {phase!r}")
        if (phase == "done") != isinstance(ok, bool):
            raise ValueError(
                f"attention-DP stage round status {phase!r} with outcome {ok!r}"
            )
        status = {
            "type": "stage_round",
            "benchmark_id": 0,
            "dp_rank": self.dp_rank,
            "seq": seq,
            "batch": batch,
            "phase": phase,
            "ok": ok,
        }
        if self.dp_rank == 0:
            return self._coordinate_stage_round(status)
        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(status)
        reply = self._recv_follower(deadline, 0, "stage_round_result")
        all_done = reply.get("all_done")
        verdict = reply.get("ok")
        if (
            reply.get("seq") != seq
            or not isinstance(all_done, bool)
            or (all_done and not isinstance(verdict, bool))
            or (not all_done and verdict is not None)
        ):
            raise RuntimeError(f"invalid attention-DP stage round result: {reply}")
        return _BenchmarkStageRound(all_done, verdict)

    def _coordinate_stage_round(self, local: dict) -> _BenchmarkStageRound:
        deadline = time.monotonic() + self.timeout_seconds
        statuses = {self.dp_rank: local}
        identities: dict[int, bytes] = {}
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, 0)
                rank = message.get("dp_rank")
                phase = message.get("phase")
                ok = message.get("ok")
                if (
                    message.get("type") != "stage_round"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                    or phase not in self.STAGE_PHASES
                    or (phase == "done" and not isinstance(ok, bool))
                    or (phase != "done" and ok is not None)
                ):
                    raise RuntimeError(
                        f"invalid attention-DP stage round status: {message}"
                    )
                if (
                    message.get("seq") != local["seq"]
                    or message.get("batch") != local["batch"]
                ):
                    raise RuntimeError(
                        "attention-DP stage round ranks are not in lockstep: rank 0 is at "
                        f"round {local['seq']} batch={local['batch']}, rank {rank} at "
                        f"round {message.get('seq')} batch={message.get('batch')}"
                    )
                identities[rank] = identity
                statuses[rank] = message
            all_done = all(status["phase"] == "done" for status in statuses.values())
            verdict = (
                all(status["ok"] for status in statuses.values()) if all_done else None
            )
            self._send_to_all(
                identities,
                {
                    "type": "stage_round_result",
                    "benchmark_id": 0,
                    "seq": local["seq"],
                    "all_done": all_done,
                    "ok": verdict,
                },
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise
        return _BenchmarkStageRound(all_done, verdict)

    def power_round(
        self, benchmark_id: int, seq: int, want: bool, ok: bool
    ) -> tuple[bool, bool]:
        """One power-window group barrier; blocking.

        Every rank reports whether it wants another window iteration and
        whether it can run one; every rank leaves with the same group view
        ``(any rank wants one, every rank can run one)`` only after all ranks
        arrived, so the window's edges and its iteration count are shared.
        ``seq`` counts the rounds of the point's window; a rank at another
        ``seq`` has fallen out of lockstep, which is a protocol error.
        """
        status = {
            "type": "power_round",
            "benchmark_id": benchmark_id,
            "dp_rank": self.dp_rank,
            "seq": seq,
            "want": want,
            "ok": ok,
        }
        if self.dp_rank == 0:
            return self._coordinate_power_round(status)
        deadline = time.monotonic() + self.timeout_seconds
        self._socket.send_json(status)
        reply = self._recv_follower(deadline, benchmark_id, "power_round_result")
        any_want, all_ok = reply.get("want"), reply.get("ok")
        if (
            reply.get("seq") != seq
            or not isinstance(any_want, bool)
            or not isinstance(all_ok, bool)
        ):
            raise RuntimeError(f"invalid attention-DP power-window result: {reply}")
        return any_want, all_ok

    def _coordinate_power_round(self, local: dict) -> tuple[bool, bool]:
        benchmark_id = local["benchmark_id"]
        deadline = time.monotonic() + self.timeout_seconds
        any_want, all_ok = local["want"], local["ok"]
        identities: dict[int, bytes] = {}
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "power_round"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                    or not isinstance(message.get("want"), bool)
                    or not isinstance(message.get("ok"), bool)
                ):
                    raise RuntimeError(
                        f"invalid attention-DP power-window round: {message}"
                    )
                if message.get("seq") != local["seq"]:
                    raise RuntimeError(
                        "attention-DP power-window ranks are not in lockstep: "
                        f"rank 0 is at round {local['seq']}, rank {rank} at "
                        f"round {message.get('seq')}"
                    )
                identities[rank] = identity
                any_want = any_want or message["want"]
                all_ok = all_ok and message["ok"]
            self._send_to_all(
                identities,
                {
                    "type": "power_round_result",
                    "benchmark_id": benchmark_id,
                    "seq": local["seq"],
                    "want": any_want,
                    "ok": all_ok,
                },
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise
        return any_want, all_ok

    @staticmethod
    def _deadline_elapsed(deadline: float | None) -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def _follower_phase(
        self,
        deadline: float,
        benchmark_id: int,
        receive_type: str,
        send_type: str,
    ) -> None:
        self._recv_follower(deadline, benchmark_id, receive_type)
        self._socket.send_json(
            {
                "type": send_type,
                "dp_rank": self.dp_rank,
                "benchmark_id": benchmark_id,
            }
        )

    def _recv_follower(
        self, deadline: float, benchmark_id: int, expected_type: str
    ) -> dict:
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
        if time.monotonic() >= deadline or not self._socket.poll(
            remaining_ms, zmq.POLLIN
        ):
            raise TimeoutError(
                "timed out waiting for attention-DP benchmark "
                f"{expected_type} for benchmark_id={benchmark_id}"
            )
        return self._read_follower(benchmark_id, expected_type)

    def _read_follower(self, benchmark_id: int, expected_type: str) -> dict:
        """Read and validate one reply that ``poll`` has already announced."""
        reply = self._socket.recv_json()
        if not isinstance(reply, dict):
            raise RuntimeError("invalid attention-DP benchmark reply")
        if reply.get("type") == "error":
            raise RuntimeError(
                "attention-DP benchmark synchronization failed: "
                f"{reply.get('error', reply)}"
            )
        if reply.get("type") != expected_type:
            raise RuntimeError(
                "attention-DP benchmark protocol mismatch: "
                f"expected={expected_type} actual={reply.get('type')}"
            )
        if reply.get("benchmark_id") != benchmark_id:
            raise RuntimeError(
                "attention-DP benchmark message id mismatch: "
                f"expected={benchmark_id} actual={reply.get('benchmark_id')}"
            )
        return reply

    def _coordinate(self, local_ready: dict) -> str:
        expected_id = local_ready["benchmark_id"]
        expected_digest = local_ready["point_digest"]
        expected_summary = local_ready["output_summary"]
        identities: dict[int, bytes] = {}
        validation_errors = []
        if local_ready.get("validation_error"):
            validation_errors.append(f"rank 0: {local_ready['validation_error']}")
        deadline = time.monotonic() + self.timeout_seconds

        try:
            while len(identities) < self.dp_size - 1:
                remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                if time.monotonic() >= deadline or not self._socket.poll(
                    remaining_ms, zmq.POLLIN
                ):
                    raise TimeoutError(
                        "timed out waiting for attention-DP benchmark ranks "
                        f"for benchmark_id={expected_id}; "
                        f"ready_ranks={[0, *sorted(identities)]}"
                    )
                frames = self._socket.recv_multipart()
                if len(frames) != 2:
                    raise RuntimeError(
                        "invalid attention-DP benchmark READY multipart message"
                    )
                identity, payload = frames
                message = json.loads(payload)
                if not isinstance(message, dict):
                    raise RuntimeError("invalid attention-DP benchmark READY message")
                self._raise_if_peer_aborted(identity, message)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "ready"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                ):
                    raise RuntimeError(
                        f"invalid attention-DP benchmark READY message: {message}"
                    )
                if rank in identities:
                    raise RuntimeError(
                        f"duplicate attention-DP benchmark READY from rank {rank}"
                    )
                if identity != str(rank).encode():
                    raise RuntimeError(
                        f"attention-DP benchmark identity mismatch for rank {rank}"
                    )
                if message.get("benchmark_id") != expected_id:
                    validation_errors.append(
                        "attention-DP benchmark id mismatch: "
                        f"rank0={expected_id} rank{rank}="
                        f"{message.get('benchmark_id')}"
                    )
                if message.get("point_digest") != expected_digest:
                    validation_errors.append(
                        "attention-DP benchmark point mismatch for "
                        f"benchmark_id={expected_id} on rank {rank}"
                    )
                if message.get("output_summary") != expected_summary:
                    validation_errors.append(
                        "attention-DP benchmark SchedulerOutput mismatch for "
                        f"benchmark_id={expected_id} on rank {rank}"
                    )
                if message.get("validation_error"):
                    validation_errors.append(
                        f"rank {rank}: {message['validation_error']}"
                    )
                identities[rank] = identity
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

        if validation_errors:
            validation_message = "; ".join(validation_errors)
            self._notify_error(identities.values(), validation_message)
            raise RuntimeError(validation_message)

        assert self._run_id is not None
        try:
            self._send_to_all(
                identities,
                {"type": "prepare", "benchmark_id": expected_id},
            )
            self._coordinate_phase(
                identities,
                deadline,
                benchmark_id=expected_id,
                expected_type="prepared",
            )
            self._send_to_all(
                identities,
                {"type": "arm", "benchmark_id": expected_id},
            )
            self._coordinate_phase(
                identities,
                deadline,
                benchmark_id=expected_id,
                expected_type="armed",
            )
            self._send_to_all(
                identities,
                {
                    "type": "go",
                    "benchmark_id": expected_id,
                    "run_id": self._run_id,
                },
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise
        return self._run_id

    def _coordinate_phase(
        self,
        identities: dict[int, bytes],
        deadline: float,
        *,
        benchmark_id: int,
        expected_type: str,
    ) -> None:
        pending = set(identities)
        identity_to_rank = {
            identity: dp_rank for dp_rank, identity in identities.items()
        }
        while pending:
            identity, message = self._recv_router(deadline, benchmark_id)
            rank = identity_to_rank.get(identity)
            if rank is None or message.get("dp_rank") != rank:
                raise RuntimeError(
                    "attention-DP benchmark phase came from an unknown rank"
                )
            if rank not in pending or message.get("type") != expected_type:
                raise RuntimeError(
                    "attention-DP benchmark phase mismatch: "
                    f"rank={rank} expected={expected_type} "
                    f"actual={message.get('type')}"
                )
            pending.remove(rank)

    def _coordinate_results(
        self,
        local_result: dict,
        stop_deadline_monotonic: float | None,
    ) -> _BenchmarkGroupResult:
        benchmark_id = local_result["benchmark_id"]
        point_digest = local_result["point_digest"]
        deadline = time.monotonic() + self.timeout_seconds
        identities: dict[int, bytes] = {}
        stop_requested = local_result["stop_requested"]
        rank_results = [
            {"dp_rank": 0, "fpms": local_result["fpms"]},
        ]
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "result"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                ):
                    raise RuntimeError(
                        f"invalid attention-DP benchmark result: {message}"
                    )
                if rank in identities or identity != str(rank).encode():
                    raise RuntimeError(
                        f"duplicate or mismatched result from ADP rank {rank}"
                    )
                if message.get("point_digest") != point_digest:
                    raise RuntimeError(
                        "attention-DP benchmark result point mismatch for "
                        f"benchmark_id={benchmark_id} on rank {rank}"
                    )
                fpms = message.get("fpms")
                if not isinstance(fpms, list):
                    raise RuntimeError(
                        f"attention-DP benchmark rank {rank} sent invalid FPMs"
                    )
                rank_stop_requested = message.get("stop_requested")
                if not isinstance(rank_stop_requested, bool):
                    raise RuntimeError(
                        f"attention-DP benchmark rank {rank} sent invalid stop decision"
                    )
                stop_requested = stop_requested or rank_stop_requested
                identities[rank] = identity
                rank_results.append({"dp_rank": rank, "fpms": fpms})

            rank_results.sort(key=lambda result: result["dp_rank"])
            self._send_to_all(
                identities,
                {
                    "type": "group_prepare",
                    "benchmark_id": benchmark_id,
                },
            )
            stop_requested = stop_requested or self._deadline_elapsed(
                stop_deadline_monotonic
            )
            stop_requested = self._coordinate_group_prepared(
                identities,
                benchmark_id,
                stop_requested,
            )
            self._send_to_all(
                identities,
                {
                    "type": "group",
                    "benchmark_id": benchmark_id,
                    "rank_results": rank_results,
                    "stop_requested": stop_requested,
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=benchmark_id,
                expected_type="group_ack",
            )
            self._send_to_all(
                identities,
                {"type": "group_commit", "benchmark_id": benchmark_id},
            )
            return _BenchmarkGroupResult(rank_results, stop_requested)
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

    def _coordinate_group_prepared(
        self,
        identities: dict[int, bytes],
        benchmark_id: int,
        stop_requested: bool,
    ) -> bool:
        deadline = time.monotonic() + self.timeout_seconds
        pending = set(identities)
        identity_to_rank = {
            identity: dp_rank for dp_rank, identity in identities.items()
        }
        while pending:
            identity, message = self._recv_router(deadline, benchmark_id)
            rank = identity_to_rank.get(identity)
            if (
                rank is None
                or message.get("dp_rank") != rank
                or rank not in pending
                or message.get("type") != "group_prepared"
            ):
                raise RuntimeError(
                    "attention-DP benchmark group prepare phase mismatch"
                )
            rank_stop_requested = message.get("stop_requested")
            if not isinstance(rank_stop_requested, bool):
                raise RuntimeError(
                    f"attention-DP benchmark rank {rank} prepared an invalid "
                    "stop decision"
                )
            stop_requested = stop_requested or rank_stop_requested
            pending.remove(rank)
        return stop_requested

    def _coordinate_boundary(
        self,
        local_boundary: dict,
        stop_deadline_monotonic: float | None,
    ) -> bool:
        benchmark_id = local_boundary["benchmark_id"]
        stop_requested = local_boundary["stop_requested"]
        identities: dict[int, bytes] = {}
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                rank_stop_requested = message.get("stop_requested")
                if (
                    message.get("type") != "boundary"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or not isinstance(rank_stop_requested, bool)
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(
                        f"invalid attention-DP benchmark boundary: {message}"
                    )
                identities[rank] = identity
                stop_requested = stop_requested or rank_stop_requested
            self._send_to_all(
                identities,
                {"type": "boundary_prepare", "benchmark_id": benchmark_id},
            )
            stop_requested = stop_requested or self._deadline_elapsed(
                stop_deadline_monotonic
            )
            stop_requested = self._coordinate_boundary_prepared(
                identities,
                benchmark_id,
                stop_requested,
            )
            # Re-sample rank 0 immediately before the decision broadcast so
            # time spent gathering prepared followers cannot release a point.
            stop_requested = stop_requested or self._deadline_elapsed(
                stop_deadline_monotonic
            )
            self._send_to_all(
                identities,
                {
                    "type": "boundary_decision",
                    "benchmark_id": benchmark_id,
                    "stop_requested": stop_requested,
                },
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=benchmark_id,
                expected_type="boundary_ack",
            )
            self._send_to_all(
                identities,
                {"type": "boundary_commit", "benchmark_id": benchmark_id},
            )
            return stop_requested
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

    def _coordinate_boundary_prepared(
        self,
        identities: dict[int, bytes],
        benchmark_id: int,
        stop_requested: bool,
    ) -> bool:
        deadline = time.monotonic() + self.timeout_seconds
        pending = set(identities)
        identity_to_rank = {
            identity: dp_rank for dp_rank, identity in identities.items()
        }
        while pending:
            identity, message = self._recv_router(deadline, benchmark_id)
            rank = identity_to_rank.get(identity)
            if (
                rank is None
                or message.get("dp_rank") != rank
                or rank not in pending
                or message.get("type") != "boundary_prepared"
            ):
                raise RuntimeError(
                    "attention-DP benchmark boundary prepare phase mismatch"
                )
            rank_stop_requested = message.get("stop_requested")
            if not isinstance(rank_stop_requested, bool):
                raise RuntimeError(
                    f"attention-DP benchmark rank {rank} prepared an invalid "
                    "boundary decision"
                )
            stop_requested = stop_requested or rank_stop_requested
            pending.remove(rank)
        return stop_requested

    def _coordinate_cleanup(self, local_ready: dict) -> None:
        benchmark_id = local_ready["benchmark_id"]
        identities: dict[int, bytes] = {}
        deadline = time.monotonic() + self.timeout_seconds
        try:
            while len(identities) < self.dp_size - 1:
                identity, message = self._recv_router(deadline, benchmark_id)
                rank = message.get("dp_rank")
                if (
                    message.get("type") != "cleanup_ready"
                    or not isinstance(rank, int)
                    or not 1 <= rank < self.dp_size
                    or rank in identities
                    or identity != str(rank).encode()
                ):
                    raise RuntimeError(
                        f"invalid attention-DP benchmark cleanup ready: {message}"
                    )
                identities[rank] = identity
            self._send_to_all(
                identities,
                {"type": "cleanup_release", "benchmark_id": benchmark_id},
            )
            self._coordinate_phase(
                identities,
                time.monotonic() + self.timeout_seconds,
                benchmark_id=benchmark_id,
                expected_type="cleanup_ack",
            )
            self._send_to_all(
                identities,
                {"type": "cleanup_complete", "benchmark_id": benchmark_id},
            )
        except Exception as error:
            self._notify_error(self._all_follower_identities(), str(error))
            raise

    def _recv_router(self, deadline: float, benchmark_id: int) -> tuple[bytes, dict]:
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
        if time.monotonic() >= deadline or not self._socket.poll(
            remaining_ms, zmq.POLLIN
        ):
            raise TimeoutError(
                "timed out waiting for attention-DP ranks for "
                f"benchmark_id={benchmark_id}"
            )
        return self._read_router(benchmark_id)

    def _read_router(self, benchmark_id: int) -> tuple[bytes, dict]:
        """Read and validate one message that ``poll`` has already announced."""
        frames = self._socket.recv_multipart()
        if len(frames) != 2:
            raise RuntimeError("invalid attention-DP benchmark multipart message")
        identity, payload = frames
        message = json.loads(payload)
        if not isinstance(message, dict):
            raise RuntimeError("invalid attention-DP benchmark message")
        self._raise_if_peer_aborted(identity, message)
        if message.get("benchmark_id") != benchmark_id:
            raise RuntimeError(
                "attention-DP benchmark id mismatch: "
                f"expected={benchmark_id} actual={message.get('benchmark_id')}"
            )
        return identity, message

    def _all_follower_identities(self) -> tuple[bytes, ...]:
        return tuple(str(rank).encode() for rank in range(1, self.dp_size))

    def _raise_if_peer_aborted(self, identity: bytes, message: dict) -> None:
        if message.get("type") != "abort":
            return
        rank = message.get("dp_rank")
        error = message.get("error")
        if (
            not isinstance(rank, int)
            or not 1 <= rank < self.dp_size
            or identity != str(rank).encode()
            or not isinstance(error, str)
        ):
            raise RuntimeError(f"invalid attention-DP abort message: {message}")
        raise RuntimeError(f"attention-DP benchmark rank {rank} aborted: {error}")

    def _send_to_all(self, identities: dict[int, bytes], message: dict) -> None:
        payload = json.dumps(message).encode()
        for rank in sorted(identities):
            self._socket.send_multipart((identities[rank], payload))

    def _notify_error(self, identities, error: str) -> None:
        payload = json.dumps({"type": "error", "error": error}).encode()
        for identity in identities:
            try:
                self._socket.send_multipart((identity, payload))
                self._flush_on_close = True
            except zmq.ZMQError:
                logger.debug(
                    "Could not notify disconnected ADP benchmark rank",
                    exc_info=True,
                )


# ---------------------------------------------------------------------------
# Background publisher thread
# ---------------------------------------------------------------------------


class _FpmPublisherThread:
    """Background thread that serializes and sends ForwardPassMetrics over ZMQ.

    Also emits a heartbeat when nothing has been sent for HEARTBEAT_INTERVAL.
    Heartbeats carry the latest queue snapshot. Empty heartbeats are suppressed
    while the scheduler reports activity or uncertain completion.
    """

    SHUTDOWN_TIMEOUT: float = 1.0
    HEARTBEAT_INTERVAL: float = 1.0

    def __init__(
        self,
        endpoint: str,
        worker_id: str,
        dp_rank: int,
        max_queue_size: int = 10_000,
        start_paused: bool = False,
    ) -> None:
        """Bind the metrics socket and start publishing, optionally paused."""
        self._queue: queue.Queue[ForwardPassMetrics | None] = queue.Queue(
            maxsize=max_queue_size
        )
        self._seq = count()
        self._worker_id = worker_id
        self._dp_rank = dp_rank
        self._publishing = threading.Event()
        if not start_paused:
            self._publishing.set()
        self._heartbeat_lock = threading.Lock()
        self._heartbeat_state = (QueuedRequestMetrics(), False)

        self._ctx = zmq.Context.instance()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.bind(endpoint)
        # Read socket metadata before the publisher thread takes ownership.
        self.endpoint = self._pub.getsockopt_string(zmq.LAST_ENDPOINT)

        self._running = True
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="fpm-zmq-publisher"
        )
        self._thread.start()

    def publish(self, metrics: ForwardPassMetrics) -> None:
        if not self._running or not self._publishing.is_set():
            return
        try:
            self._queue.put_nowait(metrics)
        except queue.Full:
            pass

    def set_activity(self, active: bool) -> None:
        """Hand off scheduler activity without scanning its mutable queues."""
        with self._heartbeat_lock:
            self._heartbeat_state = (self._heartbeat_state[0], active)

    def set_heartbeat_state(self, queued: QueuedRequestMetrics, active: bool) -> None:
        """Replace the immutable queue snapshot and activity state together."""
        with self._heartbeat_lock:
            self._heartbeat_state = (queued, active)

    def resume(self) -> None:
        """Enable live publishing after startup self-benchmarking finishes."""
        self.set_heartbeat_state(QueuedRequestMetrics(), False)
        self._publishing.set()

    def shutdown(self) -> None:
        self._running = False
        self._publishing.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=self.SHUTDOWN_TIMEOUT)
        try:
            self._pub.close(linger=0)
        except Exception:
            pass

    def _run(self) -> None:
        """Send completed passes and heartbeats that do not report false idle."""
        last_publish = time.monotonic()

        while self._running or not self._queue.empty():
            if not self._publishing.wait(timeout=self.HEARTBEAT_INTERVAL):
                continue
            try:
                metrics = self._queue.get(timeout=self.HEARTBEAT_INTERVAL)
                if metrics is None:
                    break
            except queue.Empty:
                if time.monotonic() - last_publish < self.HEARTBEAT_INTERVAL:
                    continue
                # Keep the activity handoff and heartbeat send ordered. The
                # socket is nonblocking; mutable queues stay on the scheduler.
                with self._heartbeat_lock:
                    queued, active = self._heartbeat_state
                    metrics = ForwardPassMetrics(
                        worker_id=self._worker_id,
                        dp_rank=self._dp_rank,
                        queued_requests=queued,
                    )
                    if active and metrics.is_idle():
                        continue
                    if self._send(metrics):
                        last_publish = time.monotonic()
                continue

            if self._send(metrics):
                last_publish = time.monotonic()

    def _send(self, metrics: ForwardPassMetrics) -> bool:
        """Serialize and send one frame, returning whether it reached ZMQ."""
        try:
            seq = next(self._seq)
            metrics = msgspec.structs.replace(metrics, counter_id=seq)
            payload = encode(metrics)
            seq_bytes = seq.to_bytes(8, "big")
            self._pub.send_multipart((b"", seq_bytes, payload), flags=zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False
        except Exception:
            logger.warning("FPM publisher send failed", exc_info=True)
            return False


# ---------------------------------------------------------------------------
# Scheduler subclass
# ---------------------------------------------------------------------------


# vLLM 0.33 (CPU, XPU and enterprise images) requires Model Runner V1's
# resume fields; remove once they ship 0.34.
_HAS_V1_RESUME_FIELDS = (
    "resumed_req_ids" in inspect.signature(CachedRequestData).parameters
)


class InstrumentedScheduler(AsyncScheduler):
    running: list[Request]

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        structured_output_manager: "StructuredOutputManager",
        block_size: int,
        hash_block_size: int | None = None,
        **kwargs,
    ) -> None:
        """Initialize scheduling, live heartbeat tracking, and startup benchmarking."""
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            **kwargs,
        )
        self._bench_hash_block_size = (
            block_size if hash_block_size is None else hash_block_size
        )

        dp_rank = self._resolve_dp_rank(vllm_config.parallel_config)
        self._fpm_worker_id = os.environ.get(ENV_FPM_WORKER_ID, "")
        self._fpm_dp_rank = dp_rank

        self._inflight_outputs: dict[int, SchedulerOutput] = {}
        self._heartbeat_queued = QueuedRequestMetrics()
        self._heartbeat_snapshot_time = float("-inf")
        self._schedule_times: deque[float] = deque()
        self._last_update_time: float = 0.0
        self._bench_last_output_arrival: float = 0.0
        self._prompt_len_per_req: dict[str, int] = {}
        self._bench_active: bool = False
        self._bench_phase: _BenchPhase = _BenchPhase.IDLE
        self._bench_synchronizer: _BenchmarkSynchronizer | None = None

        base_port = int(os.environ.get(ENV_FPM_PORT, str(DEFAULT_FPM_PORT)))
        _warn_if_fpm_ports_ephemeral(
            base_port,
            int(getattr(vllm_config.parallel_config, "data_parallel_size", 1) or 1),
        )
        self._bench_init(vllm_config)

        port = base_port + dp_rank
        try:
            self._publisher = _FpmPublisherThread(
                f"tcp://*:{port}",
                worker_id=self._fpm_worker_id,
                dp_rank=dp_rank,
                start_paused=self._bench_active,
            )
        except Exception:
            if self._bench_synchronizer is not None:
                self._bench_synchronizer.close()
            raise

        logger.info(
            "InstrumentedScheduler: ZMQ PUB bound on tcp://*:%d "
            "(worker_id=%s, dp_rank=%d)",
            port,
            self._fpm_worker_id,
            dp_rank,
        )

    @staticmethod
    def _resolve_dp_rank(parallel_config) -> int:
        # ``data_parallel_index`` always holds the true global DP rank of the
        # engine process. For dense (non-MoE) models in external DP mode,
        # vLLM resets ``data_parallel_rank`` to 0 in every child process but
        # preserves ``data_parallel_index`` (see ``vllm/v1/engine/core.py``:
        # ``parallel_config.data_parallel_index = dp_rank`` then
        # ``parallel_config.data_parallel_rank = 0``). Reading the rank field
        # would make every DP child compute ``base_port + 0`` and the second
        # ``bind()`` would fail with "Address already in use".
        dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_rank", 0) or 0
        return dp_rank

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------

    def has_requests(self) -> bool:
        if self._bench_active:
            return True
        return super().has_requests()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self._bench_active and self._bench_phase != _BenchPhase.IDLE:
            try:
                output = self._bench_step()
            except Exception as error:
                point = self._bench_current_point
                logger.exception(
                    "Benchmark step failed, cleaning up (benchmark_id=%s)",
                    point.benchmark_id if point is not None else None,
                )
                self._bench_abort(error)
                raise
            if output is not None:
                self.kv_cache_manager.new_step_starts()
                if self.defer_block_free and output.total_num_scheduled_tokens > 0:
                    # Mirror the parent's schedule(): the fence that guards
                    # deferred block frees and CoW retentions advances once
                    # per non-empty step, and update_from_output processes
                    # this output like any other.
                    self.sched_step_seq += 1
                self._update_after_schedule(output)
                try:
                    self._bench_synchronize_output(output)
                except Exception as error:
                    point = self._bench_current_point
                    logger.exception(
                        "Benchmark synchronization failed (benchmark_id=%s)",
                        point.benchmark_id if point is not None else None,
                    )
                    self._bench_abort(error)
                    raise
                self._schedule_times.append(time.monotonic())
                return output

            if (
                self._bench_phase == _BenchPhase.DECODE_SWEEP
                and self._bench_active_req_ids
            ):
                empty = SchedulerOutput(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=CachedRequestData.make_empty(),
                    num_scheduled_tokens={},
                    total_num_scheduled_tokens=0,
                    scheduled_spec_decode_tokens={},
                    scheduled_encoder_inputs={},
                    finished_req_ids=self.finished_req_ids,
                    free_encoder_mm_hashes=[],
                )
                # See _bench_inject_fake_decode for the rationale; the
                # parent scheduler attaches connector metadata to every
                # SchedulerOutput when a connector is configured, so
                # benchmark-built outputs must do the same or the worker
                # asserts on bind_connector_metadata. Use direct
                # attribute access (not getattr-with-default) so a
                # future vLLM bump that drops these attributes from the
                # parent fails loudly instead of being silently masked.
                if self.connector is not None:
                    empty.kv_connector_metadata = self.connector.build_connector_meta(
                        empty
                    )
                if self.ec_connector is not None:
                    empty.ec_connector_metadata = (
                        self.ec_connector.build_connector_meta(empty)
                    )
                self._update_after_schedule(empty)
                return empty

        return self._schedule_and_record_time(throttle_prefills)

    def _schedule_and_record_time(
        self, throttle_prefills: bool = False
    ) -> SchedulerOutput:
        """Dispatch a step and track it until its matching output is processed."""
        self._mark_heartbeat_busy()
        output = super().schedule(throttle_prefills)
        if output.total_num_scheduled_tokens > 0:
            if self._bench_active:
                try:
                    self._bench_synchronize_output(output)
                except Exception as error:
                    point = self._bench_current_point
                    logger.exception(
                        "Benchmark synchronization failed (benchmark_id=%s)",
                        point.benchmark_id if point is not None else None,
                    )
                    self._bench_abort(error)
                    raise
            self._schedule_times.append(time.monotonic())
        if not self._bench_active and output.total_num_scheduled_tokens > 0:
            # Retain the output so a missing completion cannot reuse its id.
            self._inflight_outputs[id(output)] = output
        self._refresh_heartbeat_state()
        return output

    def add_request(self, request: Request) -> None:
        """Mark arrivals busy before vLLM changes its scheduling queues."""
        self._mark_heartbeat_busy()
        super().add_request(request)
        self._refresh_heartbeat_state(allow_snapshot=False)

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        """Finish requests without forgetting batches still awaiting output."""
        self._mark_heartbeat_busy()
        aborted = super().finish_requests(request_ids, finished_status)
        self._refresh_heartbeat_state()
        return aborted

    def _mark_heartbeat_busy(self) -> None:
        """Suppress idle heartbeats while a scheduler mutation is in progress."""
        if not self._bench_active:
            self._publisher.set_activity(True)

    def _refresh_heartbeat_state(
        self, queued: QueuedRequestMetrics | None = None, *, allow_snapshot: bool = True
    ) -> None:
        """Reuse completed-pass snapshots and bound additional queue scans."""
        if self._bench_active:
            return
        waiting = bool(self.waiting) or bool(self.kv_holding_waiting)
        # vLLM 0.33 (CPU, XPU and enterprise images) has no async_kv_waiting
        # queue; remove the check once they ship 0.34.
        if hasattr(self, "async_kv_waiting"):
            waiting = waiting or bool(self.async_kv_waiting)
        now = time.monotonic()
        if queued is not None:
            self._heartbeat_snapshot_time = now
        elif not waiting:
            queued = QueuedRequestMetrics()
        elif allow_snapshot and (
            now - self._heartbeat_snapshot_time >= self._publisher.HEARTBEAT_INTERVAL
            or (
                self._heartbeat_queued.num_prefill_requests == 0
                and self._heartbeat_queued.num_decode_requests == 0
            )
        ):
            # The first waiting work needs a nonempty snapshot before a long
            # pass. Further steps reuse it until the interval or queue drain.
            queued = self._compute_queued()
            self._heartbeat_snapshot_time = now
        else:
            queued = self._heartbeat_queued
        self._heartbeat_queued = queued
        active = (
            waiting
            or bool(self.running)
            or bool(self._inflight_outputs)
            or super().has_requests()
        )
        self._publisher.set_heartbeat_state(queued, active)

    def shutdown(self) -> None:
        if self._bench_active and self._bench_active_req_ids:
            logger.warning(
                "Benchmark interrupted, cleaning up %d requests",
                len(self._bench_active_req_ids),
            )
            self._bench_cleanup_requests()
        if self._bench_synchronizer is not None:
            self._bench_synchronizer.close()
            self._bench_synchronizer = None
        self._publisher.shutdown()
        super().shutdown()

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: "ModelRunnerOutput",
    ):
        if not self._bench_active:
            return self._update_from_output(scheduler_output, model_runner_output)
        try:
            return self._update_from_output(scheduler_output, model_runner_output)
        except Exception as error:
            point = self._bench_current_point
            logger.exception(
                "Benchmark output update failed, cleaning up (benchmark_id=%s)",
                point.benchmark_id if point is not None else None,
            )
            self._bench_abort(error)
            raise

    def _update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: "ModelRunnerOutput",
    ):
        """Process a step's output and update its metrics and heartbeat queue."""
        model_output_arrival = (
            time.monotonic() if scheduler_output.total_num_scheduled_tokens > 0 else 0.0
        )
        self._mark_heartbeat_busy()
        result = super().update_from_output(scheduler_output, model_runner_output)
        if not self._bench_active:
            self._inflight_outputs.pop(id(scheduler_output), None)

        if scheduler_output.total_num_scheduled_tokens > 0:
            t_sched = self._schedule_times.popleft() if self._schedule_times else 0.0
            scheduled = self._extract_scheduled(scheduler_output)
            is_benchmark_point = self._bench_active and (
                self._bench_should_record_scheduled(scheduled)
            )
            if is_benchmark_point and self._bench_steady_fpm_expected():
                # Steady-state sample of a two-step decode point. Under async
                # scheduling its schedule() ran while the admission step was
                # still on the GPU, so the narrow schedule->output span would
                # also count that wait; the inter-update period is the true
                # iteration time (and is what the non-benchmark path reports
                # for production steps).
                wall_time = model_output_arrival - self._last_update_time
                timing_basis = "inter_output"
                timing_start: float | None = self._last_update_time
            else:
                wall_time = self._iteration_wall_time(
                    model_output_arrival,
                    t_sched,
                    is_benchmark_point=is_benchmark_point,
                )
                use_previous_output = (
                    not is_benchmark_point and self._last_update_time > 0
                )
                timing_basis = (
                    "inter_output" if use_previous_output else "schedule_to_output"
                )
                timing_start = (
                    self._last_update_time
                    if use_previous_output
                    else t_sched
                    if t_sched > 0
                    else None
                )
            self._last_update_time = model_output_arrival
            # Unlike _last_update_time, empty steps never clear it: the power
            # window measures its repeats from the latency sample's last output.
            self._bench_last_output_arrival = model_output_arrival

            queued = self._compute_queued()
            self._refresh_heartbeat_state(queued)
            metrics = self._extract_metrics(
                scheduler_output,
                queued,
                wall_time,
                scheduled=scheduled,
            )
            benchmark_sample = None
            if self._bench_active:
                forward_index = self._bench_forward_index
                self._bench_forward_index += 1
                self._bench_observe_warmup(scheduled)
                self._bench_power_step_completed(model_output_arrival)
                if is_benchmark_point:
                    # Older vLLM versions may not expose this optional output
                    # field. Absence is unknown, never evidence of eager mode.
                    stats = getattr(model_runner_output, "cudagraph_stats", None)
                    benchmark_sample = {
                        "forward_index": forward_index,
                        "timing": {
                            "basis": timing_basis,
                            "start_monotonic": timing_start,
                            "end_monotonic": model_output_arrival,
                        },
                        "cudagraph": _bench_observed_cudagraph(stats),
                        # The scheduler decision is not proof of the runner's
                        # executed drafts (V1 and DP may handle it differently).
                        "scheduler_skip_drafts": getattr(
                            scheduler_output, "skip_drafts", None
                        ),
                    }
            self._publish_or_record_metrics(metrics, benchmark_sample)
        else:
            self._last_update_time = 0.0
            self._refresh_heartbeat_state()

        self._cleanup_finished(scheduler_output)
        return result

    def _publish_or_record_metrics(
        self, metrics: ForwardPassMetrics, benchmark_sample: dict | None = None
    ) -> None:
        """Keep benchmark FPMs local; publish only post-benchmark traffic."""
        if not self._bench_active:
            self._publisher.publish(metrics)
            return
        if not self._bench_should_record_fpm(metrics):
            return

        point = self._bench_current_point
        assert point is not None
        benchmark_metrics = msgspec.structs.replace(
            metrics,
            counter_id=point.benchmark_id,
        )
        fpm = json.loads(msgspec.json.encode(benchmark_metrics))
        if benchmark_sample is not None:
            fpm["benchmark_sample"] = {
                "sample_index": len(self._bench_current_fpms),
                **benchmark_sample,
            }
        self._bench_current_fpms.append(fpm)

    # ------------------------------------------------------------------
    # Metric extraction (single-pass with WelfordAccumulator, no lists)
    # ------------------------------------------------------------------

    def _extract_metrics(
        self,
        output: SchedulerOutput,
        queued: QueuedRequestMetrics | None,
        wall_time: float,
        scheduled: ScheduledRequestMetrics | None = None,
    ) -> ForwardPassMetrics:
        return ForwardPassMetrics(
            worker_id=self._fpm_worker_id,
            dp_rank=self._fpm_dp_rank,
            wall_time=wall_time,
            scheduled_requests=(
                scheduled if scheduled is not None else self._extract_scheduled(output)
            ),
            queued_requests=queued or QueuedRequestMetrics(),
        )

    def _iteration_wall_time(
        self,
        now: float,
        t_sched: float,
        *,
        is_benchmark_point: bool,
    ) -> float:
        if is_benchmark_point:
            return now - t_sched if t_sched > 0 else 0.0
        if self._last_update_time > 0:
            return now - self._last_update_time
        return now - t_sched if t_sched > 0 else 0.0

    def _extract_scheduled(self, output: SchedulerOutput) -> ScheduledRequestMetrics:
        new_reqs: list[NewRequestData] = output.scheduled_new_reqs
        cached: CachedRequestData = output.scheduled_cached_reqs
        num_scheduled = output.num_scheduled_tokens

        num_prefill = 0
        sum_prefill_tokens = 0
        prefill_lengths = WelfordAccumulator()
        sum_prefill_kv_tokens = 0
        decode_kv = WelfordAccumulator()

        for req in new_reqs:
            if self._bench_new_request_counts_as_decode(req.req_id):
                decode_kv.add(req.num_computed_tokens)
                continue
            num_prefill += 1
            sum_prefill_tokens += num_scheduled.get(req.req_id, 0)
            prompt_len = len(req.prompt_token_ids) if req.prompt_token_ids else 0
            prefill_lengths.add(prompt_len)
            sum_prefill_kv_tokens += req.num_computed_tokens
            self._prompt_len_per_req[req.req_id] = prompt_len

        for i, req_id in enumerate(cached.req_ids):
            if cached.is_context_phase(req_id):
                num_prefill += 1
                sum_prefill_tokens += num_scheduled.get(req_id, 0)
                prefill_lengths.add(self._prompt_len_per_req.get(req_id, 0))
                sum_prefill_kv_tokens += cached.num_computed_tokens[i]
            else:
                decode_kv.add(cached.num_computed_tokens[i])

        return ScheduledRequestMetrics(
            num_prefill_requests=num_prefill,
            sum_prefill_tokens=sum_prefill_tokens,
            var_prefill_length=prefill_lengths.variance(),
            sum_prefill_kv_tokens=sum_prefill_kv_tokens,
            num_decode_requests=decode_kv.n,
            sum_decode_kv_tokens=decode_kv.s,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    def _bench_new_request_counts_as_decode(self, req_id: str) -> bool:
        """Synthetic decode benchmark requests register as new requests."""
        return (
            getattr(self, "_bench_active", False)
            and getattr(self, "_bench_phase", _BenchPhase.IDLE)
            == _BenchPhase.DECODE_SWEEP
            and req_id in getattr(self, "_bench_active_req_ids", set())
        )

    def _bench_should_record_fpm(self, metrics: ForwardPassMetrics) -> bool:
        """Keep only the forward-pass type represented by the current point."""
        return self._bench_should_record_scheduled(metrics.scheduled_requests)

    def _bench_steady_fpm_expected(self) -> bool:
        """True when the FPM about to be recorded is a steady-state sample.

        The admission FPM of a two-step decode point is already in
        ``_bench_current_fpms``, so the update being processed belongs to
        the steady step. ``_last_update_time`` is the admission step's
        arrival: the steady step is dispatched by the first ``schedule()``
        call after the admission step, so the two updates are adjacent in
        the engine's FIFO and the empty-step zeroing of
        ``_last_update_time`` (empty outputs DO flow through
        ``update_from_output``) can only happen after the steady update.
        Should that adjacency ever break, the ``> 0`` guard fails closed
        to the narrow window instead of recording a garbage timestamp.
        """
        point = getattr(self, "_bench_current_point", None)
        return (
            point is not None
            and point.point_type == "decode"
            and getattr(self, "_bench_expected_fpms", 1) > 1
            and len(getattr(self, "_bench_current_fpms", [])) >= 1
            and self._last_update_time > 0
        )

    def _bench_should_record_scheduled(
        self, scheduled: ScheduledRequestMetrics
    ) -> bool:
        point = getattr(self, "_bench_current_point", None)
        if point is None or self._bench_power_window is not None:
            # Power-window iterations are never FPM samples: they stay out of
            # the point's latency and of measured_iteration_seconds.
            return False
        if point.point_type == "prefill":
            return scheduled.num_prefill_requests > 0
        return scheduled.num_decode_requests > 0

    def _compute_queued(self) -> QueuedRequestMetrics:
        """Classify requests across vLLM's waiting queues by their next work."""
        prefill = WelfordAccumulator()
        decode_kv = WelfordAccumulator()
        waiting_queues: tuple[Iterable[Request], ...] = (
            self.waiting,
            self.kv_holding_waiting,
        )
        # vLLM 0.33 (CPU, XPU and enterprise images) has no async_kv_waiting
        # queue; remove the check once they ship 0.34.
        if hasattr(self, "async_kv_waiting"):
            waiting_queues += (self.async_kv_waiting,)
        for request in chain.from_iterable(waiting_queues):
            if request.status in (
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            ):
                decode_kv.add(request.num_computed_tokens)
            else:
                prefill.add(request.num_tokens)

        return QueuedRequestMetrics(
            num_prefill_requests=prefill.n,
            sum_prefill_tokens=prefill.s,
            var_prefill_length=prefill.variance(),
            num_decode_requests=decode_kv.n,
            sum_decode_kv_tokens=decode_kv.s,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    # ------------------------------------------------------------------
    # State cleanup
    # ------------------------------------------------------------------

    def _cleanup_finished(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids:
            self._prompt_len_per_req.pop(req_id, None)

    # ------------------------------------------------------------------
    # Benchmark mode
    # ------------------------------------------------------------------

    _bench_random_kda: bool = False
    _bench_hybrid_live_state: bool = False
    _bench_content_seed: str = "0"
    _bench_prompt_evidence: dict | None = None
    _bench_forward_index: int = 0
    _bench_warmup_evidence: list[_BenchmarkWarmupEvidence] | None = None
    _bench_active_warmup: _BenchmarkWarmupEvidence | None = None
    _bench_eager_warmup: _BenchmarkWarmupEvidence | None = None
    # Power window (``--benchmark-power-window-s``): the window in progress
    # for the current point, the finished block awaiting the point's save,
    # the CUDA ordinals of this rank's GPUs (None when they cannot be mapped),
    # their open NVML handles (None until the first window), why the rank's
    # GPUs cannot be read (None while they can), and the prompts and salts of
    # the last prefill injection.
    _bench_power_window: _BenchPowerWindow | None = None
    _bench_power_result: dict | None = None
    _bench_power_device_ids: list[int] | None = None
    _bench_power_gpus: list[tuple[str, Any]] | None = None
    _bench_power_gpu_reason: str | None = "gpu_mapping_unavailable"
    _bench_last_prefill: tuple[list[list[int]], list[str] | None] | None = None

    def _bench_init(self, vllm_config: "VllmConfig") -> None:
        """Parse benchmark config and initialise state machine."""
        bench_cfg = get_benchmark_config(vllm_config.additional_config)
        if not bench_cfg:
            self._bench_active = False
            return

        cfg = bench_cfg if isinstance(bench_cfg, dict) else {}
        raw_mode = cfg.get("mode", "agg")
        if not isinstance(raw_mode, str) or raw_mode not in BENCHMARK_MODES:
            raise ValueError("benchmark mode must be one of prefill, decode, or agg")
        mode = cast(BenchmarkMode, raw_mode)
        raw_points = cfg.get("points")
        self._bench_explicit_points = (
            BenchmarkPoints.model_validate(raw_points)
            if raw_points is not None
            else None
        )

        # additional_config values arrive as strings from JSON; coerce to
        # the types that BenchmarkConfig expects.
        _INT_FIELDS = {
            "warmup_iterations",
            "timeout",
            "prefill_max_new_token_samples",
            "prefill_max_kv_read_token_samples",
            "decode_max_kv_read_token_samples",
            "decode_max_batch_size_samples",
            "prefix_max_batch_size_samples",
        }
        for k in _INT_FIELDS:
            if k in cfg and not isinstance(cfg[k], int):
                cfg[k] = int(cfg[k])
        if cfg.get("max_batch_size") is not None and not isinstance(
            cfg["max_batch_size"], int
        ):
            cfg["max_batch_size"] = int(cfg["max_batch_size"])
        # A bool that arrives as JSON text: "false" is a non-empty string and
        # would otherwise turn the collection on.
        if "collect_imbalanced" in cfg and isinstance(cfg["collect_imbalanced"], str):
            cfg["collect_imbalanced"] = cfg["collect_imbalanced"].strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        known = {f.name for f in BenchmarkConfig.__dataclass_fields__.values()}
        config_values = {k: v for k, v in cfg.items() if k in known}
        config_values["mode"] = mode
        self._bench_config = BenchmarkConfig(**config_values)
        self._bench_content_seed = os.environ.get(ENV_BENCH_CONTENT_SEED, "0")
        if not isinstance(self._bench_config.randomize_kda_state, bool):
            raise ValueError("benchmark randomize_kda_state must be a boolean")
        self._bench_random_kda = self._bench_config.randomize_kda_state
        if not isinstance(self._bench_config.hybrid_live_state, bool):
            raise ValueError("benchmark hybrid_live_state must be a boolean")
        self._bench_hybrid_live_state = self._bench_config.hybrid_live_state
        if self._bench_hybrid_live_state and self._bench_random_kda:
            raise ValueError(
                "benchmark hybrid_live_state and randomize_kda_state are mutually exclusive"
            )
        if (
            self._bench_random_kda
            and vllm_config.parallel_config.worker_cls != RANDOM_KDA_WORKER
        ):
            raise ValueError(
                "Random KDA benchmarking requires BenchmarkWorker on every rank"
            )
        if self._bench_config.timeout <= 0:
            raise ValueError("benchmark timeout must be positive")
        power_window_s = float(self._bench_config.power_window_s or 0.0)
        if power_window_s != 0.0 and not (
            math.isfinite(power_window_s) and power_window_s >= FPM_POWER_MIN_WINDOW_S
        ):
            # A shorter window could never be reported as measured.
            raise ValueError(
                "benchmark power_window_s must be 0 (disabled) or a finite value "
                f"of at least {FPM_POWER_MIN_WINDOW_S}"
            )
        self._bench_config.power_window_s = power_window_s
        if (
            self._bench_config.max_batch_size is not None
            and self._bench_config.max_batch_size < 1
        ):
            raise ValueError("benchmark max_batch_size must be positive")
        uniform_sample_limits = {
            "prefill_max_new_token_samples": (
                self._bench_config.prefill_max_new_token_samples
            ),
            "prefill_max_kv_read_token_samples": (
                self._bench_config.prefill_max_kv_read_token_samples
            ),
            "decode_max_kv_read_token_samples": (
                self._bench_config.decode_max_kv_read_token_samples
            ),
            "decode_max_batch_size_samples": (
                self._bench_config.decode_max_batch_size_samples
            ),
        }
        for name, value in uniform_sample_limits.items():
            if value < 2:
                raise ValueError(f"benchmark {name} must be at least 2")
        if self._bench_config.prefix_max_batch_size_samples < 1:
            raise ValueError("benchmark prefix_max_batch_size_samples must be positive")
        self._bench_config.output_path = os.environ.get(
            ENV_FPM_BENCHMARK_OUTPUT_PATH,
            self._bench_config.output_path,
        )
        imbalanced_override = os.environ.get(ENV_FPM_BENCH_COLLECT_IMBALANCED)
        if imbalanced_override is not None:
            flag = imbalanced_override.strip().lower()
            truthy, falsy = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}
            if flag not in truthy | falsy:
                # Silently reading a typo as "off" would turn a deliberately
                # enabled run back into an ordinary sweep, and the results file
                # looks the same either way.
                raise ValueError(
                    f"{ENV_FPM_BENCH_COLLECT_IMBALANCED}={imbalanced_override!r} "
                    f"is not a boolean"
                )
            self._bench_config.collect_imbalanced = flag in truthy

        if (
            self._bench_config.mode in {"decode", "agg"}
            and getattr(vllm_config, "speculative_config", None) is not None
        ):
            raise ValueError(
                "decode self-benchmarking does not yet support speculative "
                "decoding because its CUDA graph key also depends on the "
                "decode query length"
            )

        if (
            self._bench_config.mode in {"decode", "agg"}
            and getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) > 1
        ):
            raise ValueError(
                "decode self-benchmarking does not yet support pipeline "
                "parallelism: the steady-state step neither returns sampled "
                "tokens through new_token_ids (required by non-last PP "
                "stages) nor honors the pp_size decode cadence"
            )

        compilation_config = getattr(vllm_config, "compilation_config", None)
        cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
        self._bench_cudagraph_mode = getattr(cudagraph_mode, "name", None) or "NONE"
        self._bench_cudagraph_capture_sizes = sorted(
            {
                int(size)
                for size in (
                    getattr(compilation_config, "cudagraph_capture_sizes", None) or []
                )
                if int(size) > 0
            }
        )
        self._bench_max_cudagraph_capture_size = int(
            getattr(compilation_config, "max_cudagraph_capture_size", None)
            or (
                self._bench_cudagraph_capture_sizes[-1]
                if self._bench_cudagraph_capture_sizes
                else 0
            )
        )

        mixed_mode = (
            cudagraph_mode.mixed_mode()
            if cudagraph_mode is not None
            and callable(getattr(cudagraph_mode, "mixed_mode", None))
            else cudagraph_mode
        )
        decode_mode = (
            cudagraph_mode.decode_mode()
            if cudagraph_mode is not None
            and callable(getattr(cudagraph_mode, "decode_mode", None))
            else cudagraph_mode
        )
        self._bench_prefill_cudagraph_mode = getattr(mixed_mode, "name", None) or "NONE"
        self._bench_decode_cudagraph_mode = getattr(decode_mode, "name", None) or "NONE"
        self._bench_prefill_capture_sizes = (
            list(self._bench_cudagraph_capture_sizes)
            if self._bench_prefill_cudagraph_mode != "NONE"
            else []
        )
        self._bench_decode_capture_sizes = (
            [
                size
                for size in self._bench_cudagraph_capture_sizes
                if size <= self.max_num_running_reqs
            ]
            if self._bench_decode_cudagraph_mode != "NONE"
            else []
        )

        dp_rank = self._fpm_dp_rank
        if dp_rank > 0:
            base, ext = os.path.splitext(self._bench_config.output_path)
            self._bench_config.output_path = f"{base}_dp{dp_rank}{ext}"

        try:
            os.unlink(self._bench_config.output_path)
        except FileNotFoundError:
            pass

        self._bench_active = True
        self._bench_phase = _BenchPhase.WARMUP
        self._bench_grid: deque[BenchmarkPoint] = deque()
        self._bench_current_point: BenchmarkPoint | None = None
        self._bench_results: list[BenchmarkPointResult] = []
        self._bench_iteration_groups: list[dict] = []
        self._bench_skipped_points: list[SkippedBenchmarkPoint] = []
        self._bench_missing_phases: list[str] = []
        self._bench_current_fpms: list[dict] = []
        self._bench_forward_index = 0
        self._bench_warmup_evidence = []
        self._bench_active_warmup = None
        self._bench_eager_warmup = None
        self._bench_active_req_ids: set[str] = set()
        self._bench_seq = 0
        self._bench_grid_built = False
        self._bench_expected_points = 0
        self._bench_drain_pending = False
        self._bench_prefix_cache_cleared = False
        self._bench_grid_error: str | None = None
        self._bench_grid_digest: str | None = None
        self._bench_local_capacity: _BenchmarkCapacityEnvelope | None = None
        self._bench_negotiated_capacity: _BenchmarkCapacityEnvelope | None = None
        self._bench_started_at: str | None = None
        self._bench_completed_at: str | None = None
        self._bench_start_monotonic: float | None = None
        self._bench_deadline_monotonic: float | None = None
        self._bench_elapsed_seconds: float | None = None
        self._bench_feasible_max_decode_batch_size = 0
        self._bench_sync_pending = False
        self._bench_stop_requested = False
        self._bench_stop_reason: str | None = None
        self._bench_point_deadline = 0.0
        # Steady-state decode measurement (see _bench_make_steady_step):
        # how many extra production-shaped steps remain to dispatch for the
        # current point, and how many FPMs the point must collect before it
        # is saved (decode: admission + steady = 2; prefill: 1).
        self._bench_extra_steps_left = 0
        self._bench_expected_fpms = 1
        self._bench_admission_kv_tokens = 0
        self._bench_point_result_timeout_seconds = (
            float(_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS) * 0.8
        )

        parallel_config = vllm_config.parallel_config
        self._bench_dp_size = parallel_config.data_parallel_size
        # GPUs this attention-DP rank drives, read by the power window.
        self._bench_power_gpus = None
        try:
            self._bench_power_device_ids = _bench_power_device_ids(
                parallel_config, os.environ.get("CUDA_VISIBLE_DEVICES")
            )
            self._bench_power_gpu_reason = None
        except _BenchPowerUnavailable as error:
            self._bench_power_device_ids = None
            self._bench_power_gpu_reason = error.reason
        self._bench_run_id = uuid.uuid4().hex
        if self._bench_dp_size > 1:
            sync_port = (
                int(os.environ.get(ENV_FPM_PORT, str(DEFAULT_FPM_PORT)))
                + self._bench_dp_size
            )
            self._bench_synchronizer = _BenchmarkSynchronizer(
                dp_rank=dp_rank,
                dp_size=self._bench_dp_size,
                master_ip=parallel_config.data_parallel_master_ip,
                port=sync_port,
                timeout=_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS,
            )
            if self._bench_synchronizer.run_id is not None:
                self._bench_run_id = self._bench_synchronizer.run_id
            logger.info(
                "Attention-DP benchmark synchronization enabled: "
                "rank=%d size=%d port=%d",
                dp_rank,
                self._bench_dp_size,
                sync_port,
            )

        # Build block_hasher so benchmark requests work with prefix caching.
        if self.cache_config.enable_prefix_caching:
            caching_hash_fn = get_hash_fn_by_name(
                self.cache_config.prefix_caching_hash_algo
            )
            init_none_hash(caching_hash_fn)
            # vLLM 0.33 hashes the drafter's lookahead tokens too. Earlier
            # runtimes expose neither the config property nor the argument.
            hash_lookahead = getattr(vllm_config, "num_hash_lookahead_tokens", 0)
            self._bench_block_hasher = get_request_block_hasher(
                self._bench_hash_block_size,
                caching_hash_fn,
                **(
                    {"num_hash_lookahead_tokens": hash_lookahead}
                    if hash_lookahead
                    else {}
                ),
            )
        else:
            self._bench_block_hasher = None

        # Vocabulary bound for synthetic token randomization (see
        # _bench_synthetic_token_ids). Zero disables randomization and falls
        # back to all-zero prompts.
        self._bench_vocab_size = 0
        model_config = getattr(vllm_config, "model_config", None)
        get_vocab_size = getattr(model_config, "get_vocab_size", None)
        if callable(get_vocab_size):
            try:
                self._bench_vocab_size = int(get_vocab_size())
            except Exception:
                logger.warning(
                    "Could not determine vocab size; synthetic benchmark "
                    "prompts fall back to all-zero tokens",
                    exc_info=True,
                )
        if self._bench_vocab_size <= 1:
            logger.warning(
                "Synthetic benchmark prompts use all-zero tokens "
                "(vocab_size=%d): MoE routing collapses on constant input and "
                "biases measured latency",
                self._bench_vocab_size,
            )

        # Engine provenance: one snapshot of what this engine was configured
        # with. Worker-resolved facts are recorded later, out of process, by
        # the launcher's one-shot worker probe in a sidecar next to the merged
        # artifact (worker_factory._attach_engine_resolved); this block keeps
        # its placeholders.
        self._bench_engine = _bench_capture_engine(
            vllm_config,
            getattr(self, "kv_cache_config", None),
            cudagraph_mode=self._bench_cudagraph_mode,
            cudagraph_capture_sizes=self._bench_cudagraph_capture_sizes,
            dp_rank=self._fpm_dp_rank,
        )

        logger.info(
            "Benchmark mode enabled: %s (cudagraph_mode=%s, capture_sizes=%s)",
            self._bench_config,
            self._bench_cudagraph_mode,
            self._bench_cudagraph_capture_sizes,
        )

        # Started last so a config validation error above never leaves the
        # engine-core process with automatic gen2 collection disabled.
        from dynamo.vllm import gc_policy as _fpm_gc_policy

        _fpm_gc_policy.start_gc_policy()

    # -- Grid generation ------------------------------------------------

    def _bench_grid_invariants_digest(self) -> str:
        coordinator = getattr(
            getattr(self, "kv_cache_manager", None), "coordinator", None
        )
        managers = getattr(coordinator, "single_type_managers", ())
        manager_layout = []
        for manager in managers:
            manager_layout.append(
                {
                    "type": (
                        f"{type(manager).__module__}.{type(manager).__qualname__}"
                    ),
                    "block_size": getattr(manager, "block_size", None),
                    "admission_cap": self._kvwarm_admission_cap(manager),
                    "mamba_cache_mode": _kv_manager_mamba_cache_mode(manager),
                    "num_prefill_checkpoint_blocks": _kv_manager_checkpoint_blocks(
                        manager
                    ),
                    "num_speculative_blocks": getattr(
                        manager, "num_speculative_blocks", 0
                    ),
                    "cross_attention": isinstance(manager, CrossAttentionManager),
                }
            )
        benchmark_config = {
            name: getattr(self._bench_config, name)
            for name in self._bench_config.__dataclass_fields__
            if name != "output_path"
        }
        scheduler_config = getattr(self, "scheduler_config", None)
        payload = {
            "benchmark_config": benchmark_config,
            "measurement_protocol": self._bench_measurement_protocol(),
            "block_size": self.block_size,
            "hash_block_size": self._bench_hash_block_size,
            "num_hash_lookahead_tokens": getattr(self, "num_hash_lookahead_tokens", 0),
            "cache_block_size": getattr(self.cache_config, "block_size", None),
            "enable_prefix_caching": getattr(
                self.cache_config, "enable_prefix_caching", True
            ),
            "num_lookahead_tokens": getattr(self, "num_lookahead_tokens", 0),
            "long_prefill_token_threshold": getattr(
                scheduler_config, "long_prefill_token_threshold", 0
            ),
            "need_mamba_block_aligned_split": getattr(
                self, "need_mamba_block_aligned_split", False
            ),
            "prefill_real_seed": self._bench_realseed_on(),
            "use_eagle": getattr(
                getattr(self, "kv_cache_manager", None), "use_eagle", False
            ),
            "uses_per_group_cache_lookup": self._bench_uses_per_group_cache_lookup(),
            "manager_layout": manager_layout,
            "prefill_cudagraph_mode": self._bench_prefill_cudagraph_mode,
            "decode_cudagraph_mode": self._bench_decode_cudagraph_mode,
            "prefill_capture_sizes": self._bench_prefill_capture_sizes,
            # ``_bench_decode_capture_sizes`` is filtered by
            # ``max_num_running_reqs`` — a negotiable capacity value that may
            # legitimately differ across ranks — so hash the unfiltered
            # configuration and re-filter after negotiation.
            "decode_capture_sizes": (
                list(self._bench_cudagraph_capture_sizes)
                if self._bench_decode_cudagraph_mode != "NONE"
                else []
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _bench_make_local_capacity(self) -> _BenchmarkCapacityEnvelope:
        available_blocks = self._bench_available_blocks()
        watermark_blocks = max(
            0,
            int(
                getattr(getattr(self, "kv_cache_manager", None), "watermark_blocks", 0)
            ),
        )
        return _BenchmarkCapacityEnvelope(
            max_model_len=int(self.max_model_len),
            max_num_scheduled_tokens=int(self.max_num_scheduled_tokens),
            max_num_running_reqs=int(self.max_num_running_reqs),
            usable_blocks_without_watermark=available_blocks,
            usable_blocks_with_watermark=max(0, available_blocks - watermark_blocks),
            grid_invariants_digest=self._bench_grid_invariants_digest(),
            # Resolve eligibility (and the seeding dataset) here, before the
            # grid digest is negotiated, so a host-local failure demotes the
            # whole group instead of forking one rank onto a different plan.
            # The probe's cost is why the capacity phase waits on its own
            # budget (``_BenchmarkSynchronizer.CAPACITY_TIMEOUT_SECONDS``).
            kvwarm_eligible=(
                self._bench_config.mode in ("decode", "agg")
                and self._kvwarm_warm_eligible()
            ),
        )

    def _bench_capacity_limit(self, name: str) -> int:
        capacity = getattr(self, "_bench_negotiated_capacity", None)
        if capacity is not None:
            return int(getattr(capacity, name))
        return int(getattr(self, name))

    def _bench_grid_usable_blocks(
        self, batch_size: int, *, reserve_watermark: bool = False
    ) -> int:
        capacity = getattr(self, "_bench_negotiated_capacity", None)
        if capacity is None:
            return self._bench_usable_blocks(
                batch_size, reserve_watermark=reserve_watermark
            )
        if reserve_watermark or batch_size > 1:
            return capacity.usable_blocks_with_watermark
        return capacity.usable_blocks_without_watermark

    def _bench_eager_warmup_points(self) -> list[BenchmarkPoint]:
        """One discarded replica per eager shape, executed before the sweep.

        Captured shapes are executed during cudagraph capture at startup, so
        their one-time per-shape costs (first kernel launch and selection,
        allocator pool growth) are paid before any measurement. Eager shapes
        (no capture available) get no such implicit warmup: their first
        execution pays a ~1s one-off (measured 1126ms vs 147ms warm on
        decode batch 513) and a single-sample sweep books that cost as the
        point's latency. Prepending one replica per eager shape - deduped by
        the shape driver: token count for prefill, batch size for decode -
        puts eager and captured points on the same footing. Replicas run
        through the normal injection/lockstep/validation path on every rank
        (grids stay identical by construction) and are dropped at save time.
        """
        seen: set[tuple[str, int]] = set()
        replicas: list[BenchmarkPoint] = []
        for point in self._bench_grid:
            if point.expected_capture_size is not None:
                continue
            key = (
                point.point_type,
                point.total_prefill_tokens
                if point.point_type == "prefill"
                else point.batch_size,
            )
            if key in seen:
                continue
            seen.add(key)
            replicas.append(replace(point, sample_reasons=[EAGER_WARMUP_REASON]))
        return replicas

    def _bench_build_grid(self) -> None:
        """Generate the sweep grid once scheduler limits are known."""
        if self._bench_grid_built:
            return

        local_capacity = self._bench_make_local_capacity()
        self._bench_local_capacity = local_capacity
        synchronizer = getattr(self, "_bench_synchronizer", None)
        if synchronizer is not None:
            common_capacity = synchronizer.negotiate_capacity(local_capacity)
        else:
            common_capacity = local_capacity
        self._bench_negotiated_capacity = common_capacity
        logger.info(
            "Benchmark capacity: rank=%d local=%s common=%s",
            getattr(self, "_fpm_dp_rank", 0),
            asdict(local_capacity),
            asdict(common_capacity),
        )
        # The activation-time filter used the local request limit; re-filter
        # with the negotiated one so every rank builds the decode grid from
        # the same capture list.
        self._bench_decode_capture_sizes = [
            size
            for size in self._bench_decode_capture_sizes
            if size <= common_capacity.max_num_running_reqs
        ]

        self._bench_grid_built = True
        mode = self._bench_config.mode
        explicit_points = self._bench_explicit_points
        if explicit_points is not None:
            self._bench_build_explicit_grid(explicit_points)
        else:
            if mode in ("prefill", "agg"):
                points_before = len(self._bench_grid)
                self._bench_generate_prefill_grid()
                if len(self._bench_grid) == points_before:
                    self._bench_missing_phases.append("prefill")
                    logger.warning("Benchmark prefill phase generated no points")
            if mode in ("decode", "agg"):
                points_before = len(self._bench_grid)
                self._bench_generate_decode_grid()
                if len(self._bench_grid) == points_before:
                    self._bench_missing_phases.append("decode")
                    logger.warning("Benchmark decode phase generated no points")
        warmup_points = self._bench_eager_warmup_points()
        if warmup_points:
            # _bench_pop_next() treats a type mismatch at the queue front as
            # "phase complete", so each warmup block must stay contiguous
            # with its phase's real block; mixed-type warmups prepended as a
            # single run would end PREFILL_SWEEP at the first decode warmup
            # and DECODE_SWEEP at the first real prefill point.
            warmup = {
                point_type: [
                    point for point in warmup_points if point.point_type == point_type
                ]
                for point_type in ("prefill", "decode")
            }
            real = {
                point_type: [
                    point
                    for point in self._bench_grid
                    if point.point_type == point_type
                ]
                for point_type in ("prefill", "decode")
            }
            self._bench_grid = deque(
                warmup["prefill"] + real["prefill"] + warmup["decode"] + real["decode"]
            )
            logger.info(
                "Benchmark grid: prepending %d eager-shape warmup point(s); "
                "their results are discarded",
                len(warmup_points),
            )
        self._bench_expected_points = len(self._bench_grid) - len(warmup_points)
        # Native plans need a distinct key for every execution, including eager
        # replicas and duplicate coordinates. These temporary IDs are translated
        # to the public IDs after warm-up planning finalizes execution order.
        for execution_id, point in enumerate(self._bench_grid, start=1):
            point.benchmark_id = execution_id
        # Finalize execution order BEFORE public numbering: IDs follow execution
        # order, so a soft-timeout artifact holds the contiguous prefix 1..k
        # the native-artifact contract requires, and the grid digest covers
        # the order every rank will actually run.
        self._kvwarm_prepare(mode)
        # Published results must carry contiguous benchmark IDs starting at 1
        # (the native-artifact contract), so real points are numbered first;
        # discarded warmup replicas take IDs after the real range. counter_id
        # stamping uses point.benchmark_id directly, so execution order and
        # ID order are independent.
        real_id = 0
        warmup_id = self._bench_expected_points
        public_ids = {}
        for point in self._bench_grid:
            execution_id = point.benchmark_id
            if EAGER_WARMUP_REASON in point.sample_reasons:
                warmup_id += 1
                point.benchmark_id = warmup_id
            else:
                real_id += 1
                point.benchmark_id = real_id
            public_ids[execution_id] = point.benchmark_id
        if self._kvwarm_native and getattr(self, "_kvwarm_plan", None):
            # Rebase from the old dictionary in one pass: updating it in place
            # could overwrite another execution's key during the permutation.
            # Attention-DP removes uncovered points from the grid
            # (``_kvwarm_prepare``): drop their plan entries and keep their
            # capacity fallbacks without a public ID.
            self._kvwarm_plan = {
                (public_ids[execution_id], batch, kv_tokens): depth
                for (execution_id, batch, kv_tokens), depth in self._kvwarm_plan.items()
                if execution_id in public_ids
            }
            for fallback in self._kvwarm_meta.get("capacity_fallbacks", []):
                fallback["benchmark_id"] = public_ids.get(fallback["benchmark_id"])
        grid_payload = json.dumps(
            [asdict(point) for point in self._bench_grid],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        self._bench_grid_digest = hashlib.sha256(grid_payload).hexdigest()
        if synchronizer is not None:
            synchronizer.synchronize_grid(
                grid_digest=self._bench_grid_digest,
                expected_points=self._bench_expected_points,
                missing_phases=self._bench_missing_phases,
            )
        logger.info("Benchmark grid: %d points (%s mode)", len(self._bench_grid), mode)

    def _bench_build_explicit_grid(
        self, points: BenchmarkPoints, *, generated: bool = False
    ) -> None:
        """Materialize a manifest into grid points.

        ``generated`` marks a manifest this class planned itself rather than one
        the operator wrote. The distinction is not cosmetic: an explicit point
        is a request, so an infeasible one is an error and a failure at run time
        aborts, whereas a planned point is this code's own guess at what the
        scheduler will accept. The planner does not model every scheduler limit,
        so it can emit a point this scheduler rejects -- and with no user
        manifest that would stop engine startup on a run the ordinary generated
        grid would have completed by skipping the same point.
        """
        mode = self._bench_config.mode
        if mode in ("prefill", "agg"):
            prefill_points = list(enumerate(points.prefill))
            if not self._bench_config.collect_imbalanced:
                kept = [
                    (index, candidate)
                    for index, candidate in prefill_points
                    if not _bench_point_is_imbalanced(candidate)
                ]
                skipped = len(prefill_points) - len(kept)
                if skipped:
                    # Say what was dropped. A manifest that silently measures
                    # half its points reads as a complete run in the results
                    # file, and the missing coordinates only surface much later
                    # as unexplained holes in the fit.
                    logger.info(
                        "benchmark: skipping %d/%d imbalanced prefill points "
                        "(enable with --benchmark-collect-imbalanced or %s=1)",
                        skipped,
                        len(prefill_points),
                        ENV_FPM_BENCH_COLLECT_IMBALANCED,
                    )
                prefill_points = kept
            materialized = [
                self._bench_materialize_prefill_candidate(
                    candidate, f"prefill[{index}]", generated=generated
                )
                for index, candidate in prefill_points
            ]
            dropped = sum(1 for point in materialized if point is None)
            if dropped:
                # Only reachable on a planned manifest; an explicit one raises.
                logger.warning(
                    "benchmark: %d/%d planned prefill points are infeasible for "
                    "this scheduler and were skipped",
                    dropped,
                    len(materialized),
                )
            self._bench_grid.extend(
                point for point in materialized if point is not None
            )
        if mode in ("decode", "agg"):
            self._bench_feasible_max_decode_batch_size = (
                self._bench_decode_feasible_max_batch_size()
            )
            decode_points = [
                self._bench_materialize_decode_candidate(
                    candidate, f"decode[{index}]", generated=generated
                )
                for index, candidate in enumerate(points.decode)
            ]
            self._bench_grid.extend(
                point for point in decode_points if point is not None
            )

    def _bench_materialize_prefill_candidate(
        self, candidate: PrefillPointCandidate, path: str, *, generated: bool = False
    ) -> BenchmarkPoint | None:
        if (
            candidate.total_kv_read_tokens > 0
            and not self.cache_config.enable_prefix_caching
        ):
            raise ValueError(f"{path}: total_kv_read_tokens requires prefix caching")
        if not self._bench_prefill_point_feasible(
            candidate.total_prefill_tokens,
            candidate.batch_size,
            candidate.total_kv_read_tokens,
            candidate.partition.model_dump()
            if candidate.partition is not None
            else None,
            candidate.rows,
        ):
            if generated:
                return None
            self._bench_raise_explicit_infeasible(path, candidate)

        capture_size, padding_tokens, reasons = self._bench_cudagraph_metadata(
            candidate.total_prefill_tokens,
            self._bench_prefill_capture_sizes,
            self._bench_capacity_limit("max_num_scheduled_tokens"),
        )
        return BenchmarkPoint(
            point_type="prefill",
            total_prefill_tokens=candidate.total_prefill_tokens,
            total_kv_read_tokens=candidate.total_kv_read_tokens,
            batch_size=candidate.batch_size,
            expected_cudagraph_mode=(
                self._bench_prefill_cudagraph_mode
                if capture_size is not None
                else "NONE"
            ),
            expected_capture_size=capture_size,
            padding_tokens=padding_tokens,
            partition=(
                candidate.partition.model_dump()
                if candidate.partition is not None
                else None
            ),
            rows=candidate.rows,
            sample_reasons=[_bench_origin_reason(generated), *reasons],
        )

    def _bench_materialize_decode_candidate(
        self, candidate: DecodePointCandidate, path: str, *, generated: bool = False
    ) -> BenchmarkPoint | None:
        if (
            candidate.batch_size > self._bench_feasible_max_decode_batch_size
            or not self._bench_decode_point_feasible(
                candidate.batch_size, candidate.total_kv_read_tokens
            )
        ):
            if generated:
                return None
            self._bench_raise_explicit_infeasible(path, candidate)

        capture_size, padding_tokens, reasons = self._bench_cudagraph_metadata(
            candidate.batch_size,
            self._bench_decode_capture_sizes,
            self._bench_feasible_max_decode_batch_size,
        )
        return BenchmarkPoint(
            point_type="decode",
            total_kv_read_tokens=candidate.total_kv_read_tokens,
            batch_size=candidate.batch_size,
            expected_cudagraph_mode=(
                self._bench_decode_cudagraph_mode
                if capture_size is not None
                else "NONE"
            ),
            expected_capture_size=capture_size,
            padding_tokens=padding_tokens,
            sample_reasons=[_bench_origin_reason(generated), *reasons],
        )

    def _bench_raise_explicit_infeasible(
        self,
        path: str,
        candidate: PrefillPointCandidate | DecodePointCandidate,
    ) -> None:
        limits = {
            "max_num_scheduled_tokens": self.max_num_scheduled_tokens,
            "max_num_running_reqs": self.max_num_running_reqs,
            "max_model_len": self.max_model_len,
            "available_kv_blocks": self._bench_available_blocks(),
        }
        raise ValueError(
            f"{path}: explicit benchmark point is infeasible: "
            f"point={candidate.model_dump()} limits={limits}"
        )

    def _bench_generate_prefill_grid(self) -> None:
        max_tokens = self._bench_capacity_limit("max_num_scheduled_tokens")
        if max_tokens < 1:
            logger.warning(
                "max_num_scheduled_tokens=%d too small, skipping prefill grid",
                max_tokens,
            )
            return

        new_token_candidates = _cudagraph_axis_points(
            self._bench_prefill_capture_sizes,
            max_tokens,
        )
        if getattr(self, "need_mamba_block_aligned_split", False):
            # Hybrid align mode splits any chunk that crosses a cache-block boundary at
            # that boundary, so a point whose per-request new-token count is above one
            # block and not block-aligned can never run as planned and fails the
            # feasibility check below. The cudagraph axis (powers of two) has no such
            # values, which leaves small-batch prefill with more than one block of new
            # tokens uncollected -- exactly the steps a served long prompt produces
            # (block-multiple chunks). Add block-multiple totals so those shapes are
            # candidates; the configured sample limit applies to the combined axis.
            new_token_candidates = self._bench_block_aligned_prefill_axis(
                new_token_candidates, max_tokens
            )
        total_prefill_tokens = _limit_cudagraph_axis(
            new_token_candidates,
            self._bench_prefill_capture_sizes,
            self._bench_config.prefill_max_new_token_samples,
        )
        prefill_points: list[BenchmarkPoint] = []
        for total_tokens in total_prefill_tokens:
            for batch_size in self._bench_prefill_batch_sizes(total_tokens):
                for total_kv_read_tokens in self._bench_prefill_kv_read_points(
                    total_tokens, batch_size
                ):
                    if not self._bench_prefill_point_feasible(
                        total_tokens, batch_size, total_kv_read_tokens
                    ):
                        continue
                    (
                        capture_size,
                        padding_tokens,
                        sample_reasons,
                    ) = self._bench_cudagraph_metadata(
                        total_tokens,
                        self._bench_prefill_capture_sizes,
                        max_tokens,
                    )
                    prefill_points.append(
                        BenchmarkPoint(
                            point_type="prefill",
                            total_prefill_tokens=total_tokens,
                            total_kv_read_tokens=total_kv_read_tokens,
                            batch_size=batch_size,
                            expected_cudagraph_mode=(
                                self._bench_prefill_cudagraph_mode
                                if capture_size is not None
                                else "NONE"
                            ),
                            expected_capture_size=capture_size,
                            padding_tokens=padding_tokens,
                            sample_reasons=sample_reasons,
                        )
                    )

        # Generate axes in their natural ascending order, then reverse only the
        # prefill phase so larger workload coordinates run first.  Keep
        # decode ordering and the aggregate prefill-before-decode boundary intact.
        self._bench_grid.extend(reversed(prefill_points))

    def _bench_block_aligned_prefill_axis(
        self, axis: Sequence[int], max_tokens: int
    ) -> list[int]:
        """Union of ``axis`` with the whole-block totals ``k * block_size`` (k >= 2)
        that fit ``max_tokens``: per-request chunks of whole cache blocks are the only
        multi-block chunks a hybrid align-mode scheduler runs unsplit, and every
        small-batch multiple of the block size is itself such a total.
        """
        block_size = int(
            getattr(getattr(self, "cache_config", None), "block_size", 0)
            or self.block_size
            or 0
        )
        if block_size <= 0:
            return list(axis)
        totals = set(int(t) for t in axis)
        totals.update(range(2 * block_size, int(max_tokens) + 1, block_size))
        return sorted(totals)

    def _bench_prefill_batch_sizes(self, total_tokens: int) -> list[int]:
        """Return the smallest configured presets from the legal batch axis."""
        upper_bound = min(
            total_tokens,
            self._bench_capacity_limit("max_num_running_reqs"),
            self._bench_capacity_limit("max_num_scheduled_tokens"),
        )
        legal_batches = [
            batch_size
            for batch_size in range(1, upper_bound + 1)
            if self._bench_prefill_point_feasible(total_tokens, batch_size, 0)
        ]
        if not legal_batches:
            return []

        legal_set = set(legal_batches)
        max_batch = legal_batches[-1]
        presets = [
            value for value in _powers_of_two_up_to(max_batch) if value in legal_set
        ]
        presets.append(max_batch)
        return sorted(set(presets))[: self._bench_config.prefix_max_batch_size_samples]

    @staticmethod
    def _bench_cudagraph_metadata(
        num_tokens: int,
        capture_sizes: Sequence[int],
        axis_limit: int,
    ) -> tuple[int | None, int | None, list[str]]:
        captures = sorted({int(size) for size in capture_sizes if int(size) > 0})
        capture_size = next((size for size in captures if size >= num_tokens), None)
        reasons: list[str] = []
        if num_tokens in captures:
            reasons.append("capture")
        if num_tokens > 1 and num_tokens - 1 in captures:
            reasons.append("post_capture")
        if not captures:
            reasons.append("cudagraph_disabled")
            if num_tokens != axis_limit:
                reasons.append("geometric_axis")
        elif num_tokens > captures[-1]:
            reasons.append("eager_tail")
            if num_tokens != axis_limit:
                reasons.append("geometric_tail")
        if num_tokens == axis_limit:
            reasons.append("engine_limit")
        padding_tokens = capture_size - num_tokens if capture_size is not None else None
        return capture_size, padding_tokens, reasons

    def _bench_prefill_scheduled_tokens_per_req(
        self, isl: int, kv_read_tokens: int
    ) -> int:
        uncached_tokens = max(1, isl - kv_read_tokens)
        threshold = getattr(
            getattr(self, "scheduler_config", None),
            "long_prefill_token_threshold",
            0,
        )
        if 0 < threshold < uncached_tokens:
            scheduled_tokens = threshold
        else:
            scheduled_tokens = uncached_tokens

        if getattr(self, "need_mamba_block_aligned_split", False):
            # Use the installed engine's waiting-request split rule. A copied
            # block-only rule misses finer KDA prefix checkpoints (e.g. a
            # 192-token prompt with a 128-token prefix-match unit runs 128+64).
            # Only lengths are read here: avoid allocating/tokenizing a prompt
            # for every candidate, including million-token contexts.
            request = cast(
                Request,
                SimpleNamespace(
                    num_computed_tokens=0,
                    num_prompt_tokens=isl,
                    num_tokens=isl,
                    shared_prefix_boundary=0,
                ),
            )
            scheduled_tokens = self._mamba_block_aligned_split(
                request,
                scheduled_tokens,
                num_new_local_computed_tokens=kv_read_tokens,
            )

        return scheduled_tokens

    @staticmethod
    def _bench_prefill_new_token_lengths(
        total_prefill_tokens: int,
        batch_size: int,
        partition: dict | None = None,
        rows: list[list[int]] | None = None,
    ) -> list[int]:
        if rows is not None:
            return [int(new_tokens) for new_tokens, _ in rows]
        if partition is not None and partition.get("axis") in ("new", "both"):
            return _imbalanced_partition(
                total_prefill_tokens,
                batch_size,
                minimum_units=1,
                high_count=int(partition["high_count"]),
                fraction=float(partition["fraction"]),
            )
        return _balanced_partition(
            total_prefill_tokens,
            batch_size,
            minimum_units=1,
        )

    def _bench_prefill_kv_read_lengths(
        self,
        total_kv_read_tokens: int,
        batch_size: int,
        partition: dict | None = None,
        rows: list[list[int]] | None = None,
    ) -> list[int]:
        unit = max(1, self._bench_hash_block_size)
        if rows is not None:
            kv_read_lengths = [int(kv_read) for _, kv_read in rows]
            # Prefix cache hits are looked up per block, so a request whose KV
            # read is not a whole number of blocks would be served a different
            # length than the manifest asked for, and the label would be a
            # measurement of some other batch.
            ragged = [n for n in kv_read_lengths if n % unit]
            if ragged:
                raise ValueError(
                    f"explicit kv read lengths {ragged} are not multiples of the "
                    f"hash block size {unit}"
                )
            return kv_read_lengths
        if total_kv_read_tokens == 0:
            return [0] * batch_size
        if partition is not None and partition.get("axis") in ("kv", "both"):
            return _imbalanced_partition(
                total_kv_read_tokens,
                batch_size,
                unit=unit,
                minimum_units=1,
                high_count=int(partition["high_count"]),
                fraction=float(partition["fraction"]),
            )
        return _balanced_partition(
            total_kv_read_tokens,
            batch_size,
            unit=unit,
            minimum_units=1,
        )

    def _bench_prefill_point_feasible(
        self,
        total_prefill_tokens: int,
        batch_size: int,
        total_kv_read_tokens: int,
        partition: dict | None = None,
        rows: list[list[int]] | None = None,
    ) -> bool:
        if (
            total_prefill_tokens < 1
            or total_prefill_tokens
            > self._bench_capacity_limit("max_num_scheduled_tokens")
            or batch_size < 1
            or batch_size > self._bench_capacity_limit("max_num_running_reqs")
        ):
            return False
        try:
            new_token_lengths = self._bench_prefill_new_token_lengths(
                total_prefill_tokens, batch_size, partition, rows
            )
            kv_read_lengths = self._bench_prefill_kv_read_lengths(
                total_kv_read_tokens, batch_size, partition, rows
            )
        except ValueError:
            return False

        proof_tokens = self._bench_prefix_proof_tokens()
        if self.num_spec_tokens > 0:
            # Cached single-token admissions are padded even without EAGLE hashes.
            proof_tokens = max(proof_tokens, 1)
        if proof_tokens and any(
            kv_read_tokens > 0 and new_tokens <= proof_tokens
            for new_tokens, kv_read_tokens in zip(
                new_token_lengths, kv_read_lengths, strict=True
            )
        ):
            # Keep an independent measured tail after the shared tokens that
            # prove the last cache hit, for both EAGLE hashing regimes.
            return False

        prompt_lengths = [
            new_tokens + kv_read_tokens
            for new_tokens, kv_read_tokens in zip(
                new_token_lengths, kv_read_lengths, strict=True
            )
        ]
        max_model_len = self._bench_capacity_limit("max_model_len")
        if any(prompt_len + 1 > max_model_len for prompt_len in prompt_lengths):
            return False
        if any(
            self._bench_prefill_scheduled_tokens_per_req(prompt_len, kv_read_tokens)
            != new_tokens
            for prompt_len, kv_read_tokens, new_tokens in zip(
                prompt_lengths, kv_read_lengths, new_token_lengths, strict=True
            )
        ):
            return False

        required_blocks = sum(
            self._bench_prefill_blocks_per_req(prompt_len, kv_read_tokens)
            for prompt_len, kv_read_tokens in zip(
                prompt_lengths, kv_read_lengths, strict=True
            )
        )
        if total_kv_read_tokens > 0:
            seed_prompt_lengths = [
                self._bench_seed_prompt_len(kv_read_tokens)
                for kv_read_tokens in kv_read_lengths
            ]
            if any(
                prompt_len + 1 > max_model_len for prompt_len in seed_prompt_lengths
            ):
                return False
            seed_required_blocks = sum(
                self._bench_blocks_per_req(
                    prompt_len,
                    has_cache_hit=False,
                    apply_admission_cap=False,
                )
                for prompt_len in seed_prompt_lengths
            )
            required_blocks = max(required_blocks, seed_required_blocks)
        return required_blocks <= self._bench_grid_usable_blocks(batch_size)

    def _bench_prefill_blocks_per_req(self, isl: int, kv_read_tokens: int) -> int:
        tokens_with_lookahead = isl + getattr(self, "num_lookahead_tokens", 0)
        return self._bench_blocks_per_req(
            tokens_with_lookahead,
            has_cache_hit=kv_read_tokens > 0,
            apply_admission_cap=True,
        )

    def _bench_blocks_per_req(
        self,
        num_tokens: int,
        *,
        has_cache_hit: bool = False,
        apply_admission_cap: bool = False,
        resident_chain: bool = False,
    ) -> int:
        """Predict the shared-pool block footprint of one request.

        ``resident_chain``: a prefilled kvwarm chain that stays resident and keeps
        growing across stages holds TWO Mamba 'align' state blocks per group (current +
        previous aligned boundary; vLLM MambaSpec sizes align mode as page_size * (2 +
        num_speculative_blocks)). A freshly injected decode request holds one (+1 when
        it pins a prefix-cache hit). Under-counting the chain footprint let the stage
        plan admit more chains than the pool holds (stage-build deadlock at the pool
        edge)."""
        coordinator = getattr(
            getattr(self, "kv_cache_manager", None), "coordinator", None
        )
        managers = getattr(coordinator, "single_type_managers", ())
        manager_blocks: list[int] = []
        for manager in managers:
            if isinstance(manager, CrossAttentionManager):
                # Synthetic decoder-only requests have no encoder tokens, and
                # the coordinator therefore asks this manager for zero blocks.
                manager_blocks.append(0)
                continue
            block_size = getattr(manager, "block_size", None)
            if not isinstance(block_size, int) or block_size < 1:
                continue

            blocks = math.ceil(num_tokens / block_size)
            admission_cap = self._kvwarm_admission_cap(manager)
            if admission_cap is None and self._kvwarm_circular_table_manager(manager):
                # Newer vLLM's ring has no admission cap and holds one block.
                admission_cap = self._kvwarm_ring_blocks(manager)
            if (
                apply_admission_cap
                and isinstance(admission_cap, int)
                and admission_cap > 0
            ):
                # Sliding-window and chunked-local managers recycle old blocks
                # and expose their peak per-request reservation through this
                # same cap used by vLLM's full-sequence admission check.
                blocks = min(blocks, admission_cap)

            mamba_cache_mode = _kv_manager_mamba_cache_mode(manager)
            speculative_blocks = getattr(manager, "num_speculative_blocks", 0)
            if not isinstance(speculative_blocks, int):
                speculative_blocks = 0
            if mamba_cache_mode == "align":
                # Bound the full state transition, not just the steady state:
                # old/new states can coexist, and FlashKDA reserves an extra
                # prefill checkpoint even without speculative decoding.
                checkpoint_blocks = _kv_manager_checkpoint_blocks(manager)
                blocks = 2 + speculative_blocks + checkpoint_blocks
                if resident_chain and num_tokens < block_size:
                    # A parked kvwarm chain below one cache block has not crossed a
                    # block boundary yet and holds only its live state block; past the
                    # first boundary the allocator bound above applies.
                    blocks = 1 + speculative_blocks
            elif mamba_cache_mode is not None:
                blocks += speculative_blocks

            manager_blocks.append(blocks)

        if manager_blocks:
            # Hybrid layouts allocate independently from one shared physical
            # block pool for every KV-cache group.
            return sum(manager_blocks)
        return math.ceil(num_tokens / self.block_size)

    def _bench_available_blocks(self) -> int:
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        block_pool = getattr(kv_cache_manager, "block_pool", None)
        get_num_free_blocks = getattr(block_pool, "get_num_free_blocks", None)
        if callable(get_num_free_blocks):
            # The live count already excludes the null block and permanent
            # manager reservations such as sink-attention blocks.
            return max(0, int(get_num_free_blocks()))
        return max(0, int(self.cache_config.num_gpu_blocks) - 1)

    def _bench_usable_blocks(
        self, batch_size: int, *, reserve_watermark: bool = False
    ) -> int:
        available_blocks = self._bench_available_blocks()
        if reserve_watermark or batch_size > 1:
            watermark_blocks = getattr(
                getattr(self, "kv_cache_manager", None), "watermark_blocks", 0
            )
            available_blocks -= max(0, int(watermark_blocks))
        return max(0, available_blocks)

    def _bench_prefill_kv_read_points(
        self, total_prefill_tokens: int, batch_size: int
    ) -> list[int]:
        if not getattr(self.cache_config, "enable_prefix_caching", True):
            return [0]

        max_kv_read_tokens = self._bench_max_prefill_kv_read_tokens(
            total_prefill_tokens, batch_size
        )
        hash_block_size = max(1, self._bench_hash_block_size)
        max_blocks = max_kv_read_tokens // hash_block_size
        if max_blocks < batch_size:
            return [0]

        block_presets = [0, batch_size]
        block_presets.extend(
            value for value in _powers_of_two_up_to(max_blocks) if value >= batch_size
        )
        block_presets.append(max_blocks)
        points = [blocks * hash_block_size for blocks in sorted(set(block_presets))]
        return _uniformly_limit_axis(
            points,
            self._bench_config.prefill_max_kv_read_token_samples,
        )

    def _bench_max_prefill_kv_read_tokens(
        self, total_prefill_tokens: int, batch_size: int
    ) -> int:
        try:
            new_token_lengths = self._bench_prefill_new_token_lengths(
                total_prefill_tokens, batch_size
            )
        except ValueError:
            return 0

        hash_block_size = max(1, self._bench_hash_block_size)
        max_blocks = sum(
            max(
                0,
                self._bench_capacity_limit("max_model_len") - new_tokens - 1,
            )
            // hash_block_size
            for new_tokens in new_token_lengths
        )
        if max_blocks < batch_size:
            return 0

        low = batch_size
        high = max_blocks
        best = 0
        while low <= high:
            mid = (low + high) // 2
            total_kv_read_tokens = mid * hash_block_size
            if self._bench_prefill_point_feasible(
                total_prefill_tokens, batch_size, total_kv_read_tokens
            ):
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best * hash_block_size

    def _bench_eagle_cache_drop_tokens(self) -> int:
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        if self._bench_uses_per_group_cache_lookup():
            return 0
        if not getattr(kv_cache_manager, "use_eagle", False):
            return 0
        coordinator = getattr(kv_cache_manager, "coordinator", None)
        if getattr(coordinator, "enable_partial_hash_hits", False):
            # Hybrid align-mode cache lookup drops one fine-grained hash unit.
            return self._bench_hash_block_size
        return self.block_size

    def _bench_realseed_on(self) -> bool:
        """Real-KV seeding for prefill points (``DYN_BENCH_PREFILL_REAL_SEED``,
        default auto).

        Auto: on when the KV-cache layout has a recurrent-state (Mamba/GDN/KDA)
        group, at any attention-DP size; off otherwise.
        Synthetic prefix blocks carry no recurrent state, so a hybrid layout in
        Mamba "align" mode never reports a hit on them: every past-KV prefill
        point would be skipped and the run rejected. Under attention-DP the
        ranks agree on each measured shot's hit before any of them admits it
        (``_bench_realseed_wait_for_peers``).

        Off: a point that reads past KV gets synthetic prefix blocks that are
        registered in the prefix cache but never computed (see
        ``_bench_cache_fake_prefixes``); the measured request then attends
        over whatever those blocks hold. Dense attention does the same work
        regardless of the values, but sparse attention (DeepSeek Sparse
        Attention: score, pick top-k, gather) and hybrid-KV models do
        different work on uncomputed values (paired collections: GLM-5.2
        +19..21% at >=256k tokens per request; DeepSeek-V4-Flash +20..70% at
        chunk-aligned prefixes).

        On: the prefix is computed by a real prefill pass first (staging),
        then an untimed same-shape warm shot absorbs first-execution costs,
        and only then does the timed request hit the real KV in the prefix
        cache. Every timed injection validates the expected hit length and
        skips the point on a miss, so an evicted prefix can never be measured
        silently as a fake one.
        """
        value = os.environ.get("DYN_BENCH_PREFILL_REAL_SEED", "auto").lower()
        if value in ("on", "1", "true"):
            return True
        if value == "auto":
            config = getattr(
                getattr(self, "kv_cache_manager", None), "kv_cache_config", None
            )
            return any(
                _kv_group_is_state(group)
                for group in getattr(config, "kv_cache_groups", None) or []
            )
        return False

    def _bench_realseed_chain(self, batch_size: int) -> dict:
        """Per-batch seeding registry: one fixed cache salt per request slot
        (the salt fixes the prefix content, so any two lengths drawn for it
        are strict prefixes of each other) and the depth already computed per
        slot. Deeper points of the same batch only compute the increment;
        the blocks themselves live in vLLM's prefix cache, so a hit is always
        re-validated at injection."""
        chains = getattr(self, "_bench_rsc", None)
        if chains is None:
            chains = {}
            self._bench_rsc = chains
        chain = chains.get(batch_size)
        if chain is None:
            chain = {
                "salts": [
                    f"__bench_rsc_bp{batch_size}_slot{i}" for i in range(batch_size)
                ],
                "depth": [0] * batch_size,
            }
            chains[batch_size] = chain
        return chain

    def _bench_seed_prompt_len(self, kv_read_tokens: int) -> int:
        if kv_read_tokens == 0:
            return 0
        return kv_read_tokens + self._bench_prefix_proof_tokens()

    def _bench_prefix_proof_tokens(self) -> int:
        # 0.33 replaces EAGLE's trailing block drop with lookahead hashes
        # where supported; KV connectors retain the legacy drop regime.
        return self._bench_eagle_cache_drop_tokens() + getattr(
            self, "num_hash_lookahead_tokens", 0
        )

    def _bench_uses_per_group_cache_lookup(self) -> bool:
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        coordinator = getattr(kv_cache_manager, "coordinator", None)
        return (
            getattr(self, "connector", None) is not None
            and getattr(self, "has_mamba_layers", False)
            and hasattr(coordinator, "find_longest_cache_hit_per_group")
        )

    def _bench_cached_kv_read_tokens(self, req: Request) -> int:
        coordinator = self.kv_cache_manager.coordinator
        if self._bench_uses_per_group_cache_lookup():
            _, per_group_hits = coordinator.find_longest_cache_hit_per_group(
                req.block_hashes,
                req.num_tokens - 1,
            )
            return max(per_group_hits, default=0)
        _, cached_tokens, _ = coordinator.find_longest_cache_hit(
            req.block_hashes,
            req.num_tokens - 1,
        )
        return cached_tokens

    def _bench_generate_decode_grid(self) -> None:
        max_model_len = self._bench_capacity_limit("max_model_len")
        if max_model_len < 3:
            logger.warning("max_model_len too small for decode grid, skipping")
            return

        feasible_max_batch = self._bench_decode_feasible_max_batch_size()
        if self._bench_config.max_batch_size is not None:
            feasible_max_batch = min(
                feasible_max_batch, self._bench_config.max_batch_size
            )
        self._bench_feasible_max_decode_batch_size = feasible_max_batch
        if feasible_max_batch < 1:
            logger.warning("KV cache too small for decode grid, skipping")
            return

        batch_sizes = _limit_cudagraph_axis(
            _cudagraph_axis_points(
                self._bench_decode_capture_sizes,
                feasible_max_batch,
            ),
            self._bench_decode_capture_sizes,
            self._bench_config.decode_max_batch_size_samples,
        )
        for batch_size in batch_sizes:
            (
                capture_size,
                padding_tokens,
                sample_reasons,
            ) = self._bench_cudagraph_metadata(
                batch_size,
                self._bench_decode_capture_sizes,
                feasible_max_batch,
            )
            kv_read_points = _uniformly_limit_axis(
                self._bench_decode_kv_read_points(batch_size),
                self._bench_config.decode_max_kv_read_token_samples,
            )
            for total_kv_read_tokens in kv_read_points:
                if not self._bench_decode_point_feasible(
                    batch_size, total_kv_read_tokens
                ):
                    continue
                self._bench_grid.append(
                    BenchmarkPoint(
                        point_type="decode",
                        total_kv_read_tokens=total_kv_read_tokens,
                        batch_size=batch_size,
                        expected_cudagraph_mode=(
                            self._bench_decode_cudagraph_mode
                            if capture_size is not None
                            else "NONE"
                        ),
                        expected_capture_size=capture_size,
                        padding_tokens=padding_tokens,
                        sample_reasons=sample_reasons,
                    )
                )

    def _bench_decode_feasible_max_batch_size(self) -> int:
        max_model_len = self._bench_capacity_limit("max_model_len")
        max_num_running_reqs = self._bench_capacity_limit("max_num_running_reqs")
        max_num_scheduled_tokens = self._bench_capacity_limit(
            "max_num_scheduled_tokens"
        )
        if max_model_len < 3:
            return 0
        min_blocks_per_request = self._bench_blocks_per_req(2)
        if min_blocks_per_request < 1:
            feasible_max_batch = max_num_running_reqs
        else:
            feasible_max_batch = (
                self._bench_grid_usable_blocks(
                    max_num_running_reqs, reserve_watermark=True
                )
                // min_blocks_per_request
            )
        return max(
            0,
            min(
                max_num_running_reqs,
                max_num_scheduled_tokens,
                feasible_max_batch,
            ),
        )

    @staticmethod
    def _bench_decode_context_lengths(
        total_kv_read_tokens: int, batch_size: int
    ) -> list[int]:
        return _balanced_partition(
            total_kv_read_tokens,
            batch_size,
            minimum_units=1,
        )

    @classmethod
    def _bench_decode_steady_kv_tokens(
        cls, batch_size: int, total_kv_read_tokens: int
    ) -> int:
        """Coordinate the steady step actually measures for this point.

        Mirrors the admission clamp in ``_bench_step_decode``: every request
        is admitted at ``max(1, ctx - 1)`` tokens, so ctx=1 entries run one
        token deeper than their nominal coordinate. Idempotent: coordinates
        at or above ``2 * batch_size`` map to themselves.
        """
        context_lengths = cls._bench_decode_context_lengths(
            total_kv_read_tokens, batch_size
        )
        return sum(max(1, ctx - 1) for ctx in context_lengths) + batch_size

    def _bench_decode_point_feasible(
        self, batch_size: int, total_kv_read_tokens: int
    ) -> bool:
        if batch_size < 1 or batch_size > self._bench_capacity_limit(
            "max_num_running_reqs"
        ):
            return False
        try:
            context_lengths = self._bench_decode_context_lengths(
                total_kv_read_tokens, batch_size
            )
        except ValueError:
            return False
        # A decode point admits at max(1, ctx-1) and measures its steady step
        # one position later, so a request occupies max(ctx, 2) + 1 slots and
        # the runner's post-step bookkeeping writes through slot
        # max(ctx, 2) + 2, which must stay within the negotiated
        # max_model_len (ctx + 2 for the ordinary ctx >= 2 case; one extra
        # slot for clamped ctx = 1 entries, which run one token deeper than
        # their nominal coordinate).
        max_model_len = self._bench_capacity_limit("max_model_len")
        if any(
            max(context_len, 2) + 2 > max_model_len for context_len in context_lengths
        ):
            return False
        required_blocks = sum(
            self._bench_blocks_per_req(max(context_len, 2) + 1)
            for context_len in context_lengths
        )
        return required_blocks <= self._bench_grid_usable_blocks(
            batch_size, reserve_watermark=True
        )

    def _bench_max_decode_kv_read_tokens(self, batch_size: int) -> int:
        low = batch_size
        high = batch_size * (self._bench_capacity_limit("max_model_len") - 2)
        best = 0
        while low <= high:
            mid = (low + high) // 2
            if self._bench_decode_point_feasible(batch_size, mid):
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _bench_decode_kv_read_points(self, batch_size: int) -> list[int]:
        max_kv_read_tokens = self._bench_max_decode_kv_read_tokens(batch_size)
        if max_kv_read_tokens < batch_size:
            return []
        presets = [batch_size]
        presets.extend(
            value
            for value in _powers_of_two_up_to(max_kv_read_tokens)
            if value >= batch_size
        )
        presets.append(max_kv_read_tokens)
        # Normalize every preset to the coordinate its steady step actually
        # measures before IDs and the grid digest are assigned. All presets
        # below 2 * batch_size land on 2 * batch_size (their partitions only
        # contain ctx 1 and 2 entries, which the admission clamp makes
        # indistinguishable), so without deduplication the grid would carry
        # duplicate rows at that coordinate and overweight it in the fit.
        # Normalization never exceeds max_kv_read_tokens: a non-empty ladder
        # always has max_kv_read_tokens >= 2 * batch_size because
        # _bench_decode_point_feasible prices ctx=1 and ctx=2 identically
        # (the max(ctx, 2) floor), so feasibility at batch_size implies
        # feasibility at 2 * batch_size.
        return sorted(
            {
                self._bench_decode_steady_kv_tokens(batch_size, value)
                for value in presets
            }
        )

    # -- Request injection / cleanup ------------------------------------

    @staticmethod
    def _bench_point_content_key(point: BenchmarkPoint) -> str:
        return benchmark_content_point_key(asdict(point))

    def _bench_measurement_protocol(self) -> dict:
        """Shared benchmark policy; input hashes never establish cache equality."""
        content_mode = os.environ.get("DYN_BENCH_PREFILL_CONTENT", "")
        if content_mode not in ("sharegpt", "sharegpt_chain"):
            content_mode = "random"
        return {
            "schema_version": 1,
            "content_identity": "coordinate_rank_slot_v1",
            "content_seed": self._bench_content_seed,
            "synthetic_content": content_mode
            if self._bench_vocab_size > 1
            else "zeros",
            "synthetic_pool_tag": os.environ.get("DYN_BENCH_POOL_TAG", ""),
            "prompt_hash_encoding": "uint32_le",
            "independent_repetitions": 1,
            "timing_metric": "scheduler_wall_time",
            "execution_evidence": {
                "schema_version": 1,
                "sample_field": "benchmark_sample",
                "warmup_field": "warmup_evidence",
                "forward_index_scope": "rank_process",
                "timing_clock": "process_local_monotonic",
                "cudagraph_source": "ModelRunnerOutput.cudagraph_stats",
                "warmup_scope": "request_completion_and_existing_shape_validation",
            },
            "input_evidence_scope": "injected_prompt_token_ids",
            # Async decode may consume GPU-side prev_sampled_token_ids while
            # the CPU request still contains -1 placeholders. Reading those
            # placeholders is not an observation of the model's actual input;
            # synchronizing to copy the device tokens would alter timing.
            "unobserved": [
                "sampled_continuation_token_ids",
                "kv_cache_tensors",
                "recurrent_state_tensors",
                "execution_history_equivalence",
                "warmup_graph_kernel_and_cache_equivalence",
                "decode_real_kv_chain_warmup_history",
            ],
            "preparation": {
                "warmup_iterations": self._bench_config.warmup_iterations,
                "prefill_real_seed": self._bench_realseed_on(),
                "decode_real_kv_warmup": self._kvwarm_flag_on(),
                "giant_kv_threshold": self._kvwarm_giant_threshold(),
                "giant_kv_repeats": self._kvwarm_giant_repeats(),
            },
        }

    def _bench_record_prompt_evidence(self, prompts: Sequence[Sequence[int]]) -> None:
        """Hash actual admission prompts outside forward-pass timing.

        Request IDs/cache salts isolate allocations and are deliberately not
        part of input identity. No output placeholders or sampled continuations
        are hashed, and no worker synchronization is added.
        """
        requests = []
        for slot, tokens in enumerate(prompts):
            encoded = array("I", tokens)
            if sys.byteorder != "little":
                encoded.byteswap()
            requests.append(
                {
                    "slot": slot,
                    "num_tokens": len(tokens),
                    "sha256": hashlib.sha256(encoded.tobytes()).hexdigest(),
                }
            )
        self._bench_prompt_evidence = {
            "status": "recorded",
            "requests": requests,
            "sha256": hashlib.sha256(
                json.dumps(requests, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }

    def _bench_synthetic_token_ids(self, salt: str, length: int) -> list[int]:
        """Deterministic token ids for synthetic benchmark prompts.

        All-zero prompts are not measurement-neutral: an MoE router collapses
        constant input onto a few experts, which skews expert-parallel load
        balance and biases measured latency in both phases.

        Determinism contract: the content seed, data-parallel rank, and stable
        content salt select the token stream. In random mode,
        ``random.Random(seed)`` seeds from a stable hash of that combination,
        and ``choices`` consumes the stream one draw per element, so the same
        inputs yield the same sequence across processes and a shorter draw is
        a strict prefix of a longer one. The fake
        prefix-cache pairing depends on that prefix property: the seed
        request (length = prefix_tokens) and the measuring request
        (length = full prompt) share a salt, so their first prefix_tokens
        ids -- and therefore their block hashes -- are identical.
        """
        vocab_size = getattr(self, "_bench_vocab_size", 0)
        if vocab_size <= 1:
            return [0] * length
        # Mix the attention-DP rank into the seed: stable content salts are
        # otherwise identical across ranks, so
        # without this every rank would inject byte-identical token streams
        # and expert routing would be correlated across the whole DP group --
        # a milder cousin of the constant-input collapse this method removes.
        dp_rank = getattr(self, "_fpm_dp_rank", 0)
        seed = f"content-v1:{self._bench_content_seed}:dp{dp_rank}:{salt}"
        mode = os.environ.get("DYN_BENCH_PREFILL_CONTENT", "")
        if mode == "sharegpt":
            return self._bench_content_pool_ids(seed, length)
        if mode == "sharegpt_chain":
            # Route through the KV-warmup chain tokenizer so benchmark
            # prompts are built exactly like ground-truth serving prompts
            # (same dataset, same concatenation). The offset keeps these
            # derived chain indices clear of the grid's own chain range.
            idx = 20_000_000 + (
                int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big")
                % 1_000_000
            )
            return self._kvwarm_chain_token_ids(idx, length)
        rng = random.Random(seed)
        return rng.choices(range(1, vocab_size), k=length)

    def _bench_content_pool_ids(self, seed: str, length: int) -> list[int]:
        """Deterministic window over a flat pool of real-text token ids.

        Fully random token ids fix the constant-input collapse (see
        ``_bench_synthetic_token_ids``) but still route MoE experts unlike
        real text: uniform ids draw an unnaturally flat expert distribution
        that does not model real-text routing on deep-KV decode.
        ``DYN_BENCH_PREFILL_CONTENT=sharegpt`` feeds prompts from real
        conversations instead.

        Invariants mirrored from the random path:
        - the window START depends only on ``seed`` (never on ``length``),
          wrapping around the pool end, so for one seed any two lengths are
          strict prefixes of each other -- the property the fake prefix-cache
          pairing depends on;
        - the pool order is seeded once per process, so the mapping is
          deterministic across ranks and boots.

        ``DYN_BENCH_POOL_TAG`` re-draws every window (same invariants) so
        repeated boots can vote over content draws as well as boot state.
        """
        pool = getattr(self, "_bench_prefill_pool", None)
        if pool is None:
            texts = self._kvwarm_load_texts()
            tokenizer = self._kvwarm_tokenizer()
            need = 2_400_000
            order = list(range(len(texts)))
            random.Random("bench-prefill-pool").shuffle(order)
            pool = []
            for i in order:
                pool.extend(tokenizer.encode(texts[i], add_special_tokens=False))
                if len(pool) >= need:
                    break
            if len(pool) < 4096:
                raise RuntimeError(
                    "DYN_BENCH_PREFILL_CONTENT=sharegpt: dataset pool too small "
                    f"({len(pool)} tokens; need >= 4096)"
                )
            self._bench_prefill_pool = pool
        n = len(pool)
        tag = os.environ.get("DYN_BENCH_POOL_TAG", "")
        start = random.Random(f"{tag}:{seed}").randrange(0, n)
        if start + length <= n:
            return pool[start : start + length]
        out = pool[start:]
        while len(out) < length:
            out = out + pool
        return out[:length]

    def _bench_cache_fake_prefixes(
        self,
        prefix_lengths: Sequence[int],
        cache_salts: Sequence[str],
        content_salts: Sequence[str] | None = None,
    ) -> bool:
        """Register block-aligned synthetic prefixes without running a model."""
        if len(prefix_lengths) != len(cache_salts):
            raise ValueError("cache_salts must match prefix_lengths")
        if content_salts is not None and len(content_salts) != len(prefix_lengths):
            raise ValueError("content_salts must match prefix_lengths")

        seed_requests: list[Request] = []

        def rollback() -> None:
            free_error: Exception | None = None
            for allocated_req in reversed(seed_requests):
                try:
                    self.kv_cache_manager.free(allocated_req)
                except Exception as error:
                    if free_error is None:
                        free_error = error
            cache_reset = self.kv_cache_manager.reset_prefix_cache()
            if free_error is not None:
                raise RuntimeError(
                    "failed to free partial fake prefix-cache allocation"
                ) from free_error
            if not cache_reset:
                raise RuntimeError(
                    "failed to roll back partial fake prefix-cache allocation"
                )

        allocation_failed = False
        try:
            for index, (prefix_tokens, cache_salt) in enumerate(
                zip(prefix_lengths, cache_salts, strict=True)
            ):
                # A request that reads no cached prefix has nothing to seed, and
                # seeding it would mean handing vLLM an empty prompt, which it
                # rejects outright. The balanced split never produces a zero
                # while the point's total is positive, so this only arises for a
                # mixed calibration batch, where the short rows carry the whole
                # spread by holding no prefix at all. Its salt stays unused, so
                # the measured request finds no hit and reads the zero it asked
                # for.
                if prefix_tokens <= 0:
                    continue
                req = Request(
                    request_id=f"__bench_fake_prefix_{self._bench_seq + index}",
                    # Content salt matches the measuring request; cache_salt
                    # still isolates this allocation from other points.
                    prompt_token_ids=self._bench_synthetic_token_ids(
                        content_salts[index]
                        if content_salts is not None
                        else cache_salt,
                        prefix_tokens,
                    ),
                    sampling_params=SamplingParams(max_tokens=1),
                    pooling_params=None,
                    block_hasher=self._bench_block_hasher,
                    cache_salt=cache_salt,
                )
                seed_requests.append(req)
                new_blocks = self.kv_cache_manager.allocate_slots(
                    req,
                    prefix_tokens,
                    full_sequence_must_fit=True,
                    has_scheduled_reqs=len(seed_requests) > 1,
                )
                if new_blocks is None:
                    allocation_failed = True
                    break
        except Exception:
            rollback()
            raise
        if allocation_failed:
            rollback()
            return False

        try:
            for req in seed_requests:
                # Blocks remain hash-cached with refcount zero. The measured request
                # immediately reacquires them before allocating its new-token slots.
                self.kv_cache_manager.free(req)
        except Exception:
            rollback()
            raise
        # Advance by the full batch, not by the number seeded: the request
        # ids above are derived from the enumerate index, so skipping one
        # must not let the next point reuse an id.
        self._bench_seq += len(prefix_lengths)
        return True

    def _bench_inject_prefill(
        self,
        prompt_lens: Sequence[int],
        max_tokens: int,
        cache_salts: Sequence[str] | None = None,
        expected_kv_read_tokens: Sequence[int] | None = None,
        prompt_token_ids_list: Sequence[Sequence[int]] | None = None,
        content_salts: Sequence[str] | None = None,
        admit: bool = True,
    ) -> int:
        """Build and atomically enqueue a possibly heterogeneous prefill batch.

        ``prompt_token_ids_list`` overrides the salt-derived prompt per
        request (real-seed shots pair a seeded prefix with a fresh tail); the
        salt still names the prefix-cache entry. With ``admit=False`` the
        batch is built and its ``expected_kv_read_tokens`` validated, but
        nothing is enqueued and no state changes.
        """
        built = self._bench_build_prefill_requests(
            prompt_lens,
            max_tokens,
            cache_salts=cache_salts,
            expected_kv_read_tokens=expected_kv_read_tokens,
            prompt_token_ids_list=prompt_token_ids_list,
            content_salts=content_salts,
        )
        if built is None:
            return 0
        requests, prompts = built
        if not admit:
            return len(requests)
        self._bench_record_prompt_evidence(prompts)
        self._bench_last_prefill = (
            prompts,
            list(cache_salts) if cache_salts is not None else None,
        )
        self._bench_admit_requests(requests)
        return len(requests)

    def _bench_admit_requests(self, requests: Sequence[Request]) -> None:
        self._bench_seq += len(requests)
        for req in requests:
            self.add_request(req)
            self._bench_active_req_ids.add(req.request_id)

    def _bench_build_prefill_requests(
        self,
        prompt_lens: Sequence[int],
        max_tokens: int,
        cache_salts: Sequence[str] | None = None,
        expected_kv_read_tokens: Sequence[int] | None = None,
        prompt_token_ids_list: Sequence[Sequence[int]] | None = None,
        content_salts: Sequence[str] | None = None,
    ) -> tuple[list[Request], list[list[int]]] | None:
        """Requests of ``_bench_inject_prefill`` without enqueueing them; None
        when a request's prefix-cache hit differs from its expected length."""
        batch_size = len(prompt_lens)
        if cache_salts is not None and len(cache_salts) != batch_size:
            raise ValueError("cache_salts must match prompt_lens")
        if content_salts is not None and len(content_salts) != batch_size:
            raise ValueError("content_salts must match prompt_lens")
        if prompt_token_ids_list is not None:
            if len(prompt_token_ids_list) != batch_size:
                raise ValueError("prompt_token_ids_list must match prompt_lens")
            for ids, prompt_len in zip(prompt_token_ids_list, prompt_lens, strict=True):
                if len(ids) != prompt_len:
                    raise ValueError(
                        "prompt_token_ids_list entry length "
                        f"{len(ids)} != prompt_len {prompt_len}"
                    )
        if (
            expected_kv_read_tokens is not None
            and len(expected_kv_read_tokens) != batch_size
        ):
            raise ValueError("expected_kv_read_tokens must match prompt_lens")

        requests: list[Request] = []
        prompts: list[list[int]] = []
        shape = json.dumps(list(prompt_lens), separators=(",", ":"))
        # Digest the O(B) shape once per batch: interpolating it into every
        # slot's salt made seeding a batch of B requests O(B^2).
        shape_digest = hashlib.sha256(shape.encode()).hexdigest()
        for index, prompt_len in enumerate(prompt_lens):
            req_id = f"__bench_{self._bench_seq + index}"
            salt = cache_salts[index] if cache_salts is not None else req_id
            content_salt = (
                content_salts[index]
                if content_salts is not None
                else cache_salts[index]
                if cache_salts is not None
                else f"prefill:{shape_digest}:slot{index}"
            )
            prompt = (
                list(prompt_token_ids_list[index])
                if prompt_token_ids_list is not None
                else self._bench_synthetic_token_ids(content_salt, prompt_len)
            )
            req = Request(
                request_id=req_id,
                prompt_token_ids=prompt,
                sampling_params=SamplingParams(max_tokens=max_tokens),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                cache_salt=salt,
            )

            if expected_kv_read_tokens is not None:
                expected_tokens = expected_kv_read_tokens[index]
                actual_kv_read_tokens = self._bench_cached_kv_read_tokens(req)
                if actual_kv_read_tokens != expected_tokens:
                    logger.warning(
                        "Benchmark seed cache validation failed: "
                        "expected_kv_read_tokens=%d "
                        "actual_kv_read_tokens=%d",
                        expected_tokens,
                        actual_kv_read_tokens,
                    )
                    return None

            requests.append(req)
            prompts.append(prompt)
        return requests, prompts

    def _bench_inject_fake_decode(
        self, context_lengths: Sequence[int]
    ) -> SchedulerOutput:
        """Create fake decode requests with pre-allocated KV and return
        a custom SchedulerOutput that registers them with the model runner.

        We pad each synthetic prompt to ``ctx_len + 1`` tokens (rather than
        ``ctx_len``) so the input slot at position ``ctx_len`` -- the one
        the decode iteration reads from -- is part of the request's prompt
        and therefore guaranteed to be a valid in-vocab token id. Without this
        padding the worker's async-scheduler bookkeeping writes a ``-1``
        placeholder into ``token_ids_cpu[req_idx, ctx_len]`` after
        sampling (gpu_model_runner._update_states_after_model_execute, see
        ``sampled_ids = [-1]`` for async scheduling). When the same input
        batch slot gets reused by a later benchmark batch, that ``-1``
        is read as the input token and the embedding lookup OOBs. Padding
        by one keeps the placeholder write at position ``ctx_len + 1``
        (out of the read range) and leaves position ``ctx_len`` untouched.
        Also allocate ``ctx_len + 1`` KV slots so block-table indexing for
        position ``ctx_len`` (block ``ctx_len // block_size`` -- which is
        a NEW block when ``ctx_len % block_size == 0``) stays in range.

        Under the two-step measurement the STEADY step reads the input slot
        at ``ctx_len + 1`` -- exactly where the async placeholder lands. That
        read is safe through production mechanisms, not through padding:
        under async scheduling ``_prepare_input_ids`` takes the
        common-request fast path and scatters the admission step's sampled
        token from ``prev_sampled_token_ids`` on the GPU (the CPU ``-1`` is
        never uploaded); under synchronous scheduling the runner writes the
        real sampled token into that slot. The padding above remains
        load-bearing only for the admission read at ``ctx_len``.
        """
        new_reqs_data: list[NewRequestData] = []
        num_scheduled_tokens: dict[str, int] = {}

        shape = json.dumps(list(context_lengths), separators=(",", ":"))
        # One digest per batch, as in _bench_inject_prefill: a per-slot copy
        # of the O(B) shape made seeding the batch O(B^2).
        shape_digest = hashlib.sha256(shape.encode()).hexdigest()
        for index, ctx_len in enumerate(context_lengths):
            req_id = f"{RANDOM_KDA_REQUEST_PREFIX if self._bench_random_kda else '__bench_'}{self._bench_seq}"
            padded_len = ctx_len + 1
            prompt = self._bench_synthetic_token_ids(
                f"decode:{shape_digest}:slot{index}", padded_len
            )
            req = Request(
                request_id=req_id,
                prompt_token_ids=prompt,
                # ignore_eos: a sampled EOS would end the request mid power
                # window; the forward pass is the same either way.
                sampling_params=SamplingParams(max_tokens=100_000, ignore_eos=True),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                cache_salt=req_id,
            )

            new_blocks = self.kv_cache_manager.allocate_slots(
                req, padded_len, delay_cache_blocks=True
            )
            if new_blocks is None:
                logger.warning(
                    "KV exhausted at ctx_len=%d after %d requests, truncating batch",
                    ctx_len,
                    len(new_reqs_data),
                )
                break

            req.num_computed_tokens = ctx_len
            req.status = RequestStatus.RUNNING
            # Register the request's full blocks in the prefix cache now, in
            # the untimed injection window. allocate_slots() above deferred
            # it, and the async scheduler would otherwise do it inside the
            # admission step's update_from_output, whose Python per-block
            # loop would then be booked into the steady step's inter-update
            # wall time as if it were GPU time.
            self.kv_cache_manager.cache_blocks(req, ctx_len)

            self.requests[req_id] = req
            self.running.append(req)  # type: ignore[has-type]
            self._bench_active_req_ids.add(req_id)
            self._bench_seq += 1

            block_ids = new_blocks.get_block_ids()
            new_reqs_data.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=prompt,
                    mm_features=[],
                    sampling_params=req.sampling_params,
                    pooling_params=None,
                    block_ids=block_ids,
                    num_computed_tokens=ctx_len,
                    lora_request=None,
                    # vLLM's v2 GPU model runner requires `prefill_token_ids`
                    # (asserted non-None in gpu/model_runner.add_requests, used as the
                    # request's `all_token_ids`). vLLM's own scheduler passes
                    # `req._all_token_ids` for new requests; mirror that here for the
                    # synthetic decode requests we build directly.
                    prefill_token_ids=req._all_token_ids,
                )
            )
            num_scheduled_tokens[req_id] = 1

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if getattr(self, "needs_kv_cache_zeroing", False)
            else None
        )

        self._bench_record_prompt_evidence(
            [request.prompt_token_ids for request in new_reqs_data]
        )
        output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=len(new_reqs_data),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=new_block_ids_to_zero,
        )

        # Mirror the parent scheduler's connector-metadata population (see
        # vllm/v1/core/sched/scheduler.py:912-923). Without this, the
        # gpu_model_runner asserts ``scheduler_output.kv_connector_metadata
        # is not None`` whenever a KV connector is configured (e.g. the
        # NixlConnector used by disagg workers), and EngineCore dies the
        # instant the decode sweep tries to run a synthetic batch.
        # Our fake decode reqs have their KV pre-allocated via
        # ``allocate_slots`` above, so ``build_connector_meta`` produces a
        # no-op metadata -- no transfers planned, just a non-None object
        # the worker-side ``bind_connector_metadata`` can consume.
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(
                output
            )

        return output

    def _bench_frees_pending(self) -> bool:
        """Whether blocks the benchmark released still wait behind the
        scheduler's deferred-free fence: a step that may write them is in
        flight, and their return to the pool follows its output (the parent
        drains ``deferred_frees`` in ``update_from_output``)."""
        return bool(self.deferred_frees)

    def _bench_finish_requests(self, req_ids: Sequence[str]) -> None:
        """Retire benchmark-owned requests through the scheduler's own abort
        path instead of editing its bookkeeping by hand.

        ``finish_requests`` removes them from every queue (waiting, skipped
        and running -- a parked chain that is already out of ``running`` is
        left alone) and runs ``_free_request``: the KV-connector and
        encoder-cache callbacks, ``finished_req_ids`` for the worker, the
        deferred-free fence for blocks a step may still write, and the
        ``self.requests`` removal. Requests that vLLM already finished on its
        own are skipped there, so a stale id is harmless.
        """
        if not req_ids:
            return
        self.finish_requests(list(req_ids), RequestStatus.FINISHED_ABORTED)

    def _bench_cleanup_requests(self) -> None:
        """Free all resources held by active benchmark requests."""
        kvwarm_borrowed: set[str] = getattr(self, "_kvwarm_borrowed_ids", set())
        # Shadows are registered with the managers like any request: freeing
        # them drops their shared-prefix references (the chain keeps its own)
        # and returns only the shadow-owned tail.
        kvwarm_borrowed.difference_update(self._bench_active_req_ids)
        self._bench_finish_requests(
            [rid for rid in self._bench_active_req_ids if rid in self.requests]
        )
        self._bench_active_req_ids.clear()
        self._kvwarm_native_active = False
        self._kvwarm_native_resume_ids = set()
        self._schedule_times.clear()
        self._bench_extra_steps_left = 0

    def _bench_clear_prefix_cache(self, *, allow_pending: bool = False) -> bool:
        """Remove all synthetic prefix entries before normal serving starts.

        Returns True once the cache is cleared and False while blocks the
        benchmark released still wait behind the deferred-free fence: the
        DONE step then idles and calls again next step. An abort
        (``allow_pending``) has no later benchmark step, so it attempts the
        reset regardless; when fenced blocks make that attempt fail it warns
        and returns False rather than raising -- the abort re-raises its own
        error into the engine core, which treats it as fatal, so no retry
        would ever run, and the entries carry benchmark-only salts, so an
        engine that does live on merely evicts them by LRU. A failed reset
        with nothing fenced is a leak and raises.
        """
        if self._bench_prefix_cache_cleared:
            return True
        if getattr(self, "_kvwarm_chain_ids", None):
            # KVWARM parked chains still pin blocks (timeout/exception paths skip
            # the busy chain release); return them to the pool first.
            self._kvwarm_shed_chains()
        pending = self._bench_frees_pending()
        if pending and not allow_pending:
            return False
        if self.kv_cache_manager.reset_prefix_cache():
            self._bench_prefix_cache_cleared = True
            logger.info("Benchmark synthetic prefix cache cleared")
            return True
        if pending:
            logger.warning(
                "Synthetic prefix-cache reset skipped: released blocks are still "
                "fenced by an in-flight step; the entries carry benchmark-only "
                "salts and stay until evicted"
            )
            return False
        raise RuntimeError(
            "failed to clear synthetic prefix cache after self-benchmark"
        )

    def _bench_synchronize_output(self, output: SchedulerOutput) -> None:
        """Release one measured point only after every ADP rank is ready."""
        window = self._bench_power_window
        check_window = (
            window is not None
            and window.point.point_type == "prefill"
            and window.failure is None
        )
        if output.total_num_scheduled_tokens <= 0 or not (
            self._bench_sync_pending or check_window
        ):
            return
        point = self._bench_current_point
        if point is None:
            raise RuntimeError("benchmark synchronization has no current point")

        scheduled = self._extract_scheduled(output)
        output_summary = {
            "total_num_scheduled_tokens": output.total_num_scheduled_tokens,
            "num_prefill_requests": scheduled.num_prefill_requests,
            "sum_prefill_tokens": scheduled.sum_prefill_tokens,
            "sum_prefill_kv_tokens": scheduled.sum_prefill_kv_tokens,
            "num_decode_requests": scheduled.num_decode_requests,
            "sum_decode_kv_tokens": scheduled.sum_decode_kv_tokens,
        }
        validation_error = self._bench_output_validation_error(point, output_summary)
        if not self._bench_sync_pending:
            # A prefill repeat of the power window must run the latency
            # sample's shape; a different one leaves the point unpowered.
            if validation_error is not None and window is not None:
                logger.warning(
                    "Power window repeat shape mismatch: %s", validation_error
                )
                window.failure = "window_shape_mismatch"
            return
        if self._bench_synchronizer is not None:
            self._bench_run_id = self._bench_synchronizer.synchronize(
                point,
                output_summary,
                validation_error,
            )
        elif validation_error is not None:
            raise RuntimeError(validation_error)
        self._bench_sync_pending = False
        self._bench_point_deadline = (
            time.monotonic() + self._bench_point_result_timeout_seconds
        )

    def _bench_output_validation_error(
        self, point: BenchmarkPoint, summary: dict
    ) -> str | None:
        if point.point_type == "prefill":
            expected = {
                "total_num_scheduled_tokens": point.total_prefill_tokens,
                "num_prefill_requests": point.batch_size,
                "sum_prefill_tokens": point.total_prefill_tokens,
                "sum_prefill_kv_tokens": point.total_kv_read_tokens,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
            }
        else:
            # The synchronized output is the ADMISSION step, which runs one
            # token short of the point's coordinate (the steady step measured
            # afterwards reads the full context).
            expected = {
                "total_num_scheduled_tokens": point.batch_size,
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": point.batch_size,
                "sum_decode_kv_tokens": self._bench_admission_kv_tokens,
            }
        if summary == expected:
            return None
        return (
            f"benchmark_id={point.benchmark_id} SchedulerOutput does not match "
            f"the point: expected={expected} actual={summary}"
        )

    def _bench_deactivate(self, *, resume_publisher: bool = True) -> None:
        if self._bench_synchronizer is not None:
            self._bench_synchronizer.close()
            self._bench_synchronizer = None
        self._bench_active = False
        self._bench_phase = _BenchPhase.IDLE
        self._bench_sync_pending = False
        self._bench_extra_steps_left = 0
        self._bench_expected_fpms = 1
        self._bench_power_window = None
        self._bench_power_result = None
        if self._bench_power_gpus is not None:
            # The handles die with the NVML initialization they came from.
            self._bench_power_gpus = None
            _bench_close_power_gpus()
        self._schedule_times.clear()
        self._last_update_time = 0.0
        self._bench_last_output_arrival = 0.0
        self._kvwarm_release_heavy_state()
        if resume_publisher:
            self._publisher.resume()
        # Benchmark over: re-enable automatic gen2 collections and reclaim
        # the frozen heap before regular serving resumes.
        from dynamo.vllm import gc_policy as _fpm_gc_policy

        _fpm_gc_policy.stop_gc_policy()

    def _bench_abort(self, error: Exception) -> None:
        self._bench_finish_warmup(str(error))
        if self._bench_eager_warmup is not None:
            self._bench_eager_warmup.status = "failed"
            self._bench_eager_warmup.forward_index_end = self._bench_forward_index
            self._bench_eager_warmup.validation["reason"] = str(error)
            self._bench_eager_warmup = None
        if self._bench_synchronizer is not None:
            try:
                self._bench_synchronizer.abort(str(error))
            except zmq.ZMQError:
                logger.warning(
                    "Failed to notify attention-DP benchmark peers",
                    exc_info=True,
                )
        self._bench_cleanup_requests()
        self._bench_grid_error = str(error)
        cleanup_error: Exception | None = None
        try:
            self._bench_clear_prefix_cache(allow_pending=True)
        except Exception as prefix_error:
            cleanup_error = prefix_error
            self._bench_grid_error = (
                f"{self._bench_grid_error}; prefix-cache cleanup failed: {prefix_error}"
            )
        try:
            self._bench_write_results()
        except Exception:
            logger.exception("Failed to write benchmark failure results")
        self._bench_deactivate(resume_publisher=cleanup_error is None)
        if cleanup_error is not None:
            raise RuntimeError(
                "self-benchmark aborted and synthetic prefix-cache cleanup failed"
            ) from cleanup_error

    # -- State machine --------------------------------------------------

    def _bench_begin_warmup(
        self, kind: str, requested_shape: dict, *, eager: bool = False
    ) -> _BenchmarkWarmupEvidence:
        if self._bench_warmup_evidence is None:
            self._bench_warmup_evidence = []
        record = _BenchmarkWarmupEvidence(
            kind=kind,
            requested_shape=requested_shape,
            forward_index_start=self._bench_forward_index,
            completed_points_before=len(self._bench_results),
        )
        self._bench_warmup_evidence.append(record)
        if eager:
            self._bench_eager_warmup = record
        else:
            self._bench_active_warmup = record
        return record

    def _bench_observe_warmup(self, scheduled: ScheduledRequestMetrics) -> None:
        # Keep at most two shapes per attempt, even when a seed is chunked or
        # the global warmup generates many decode steps. No token/GPU copies.
        for record in (self._bench_active_warmup, self._bench_eager_warmup):
            if record is None:
                continue
            record.observed_forward_count += 1
            if record.first_scheduled_requests is None:
                record.first_scheduled_requests = scheduled
            record.last_scheduled_requests = scheduled

    def _bench_finish_warmup(self, reason: str | None = None) -> None:
        record = self._bench_active_warmup
        if record is None:
            return
        record.status = "failed" if reason is not None else "completed"
        record.forward_index_end = self._bench_forward_index
        record.validation["reason"] = reason
        self._bench_active_warmup = None

    def _bench_finish_eager_warmup(
        self,
        point: BenchmarkPoint,
        *,
        reason: str | None,
        validated: bool,
        failed_dp_rank: int | None = None,
    ) -> None:
        record = self._bench_eager_warmup
        if record is None:
            # Failure before an observed attempt must not manufacture history.
            record = self._bench_begin_warmup("eager_shape", asdict(point), eager=True)
            record.forward_index_start = None
        record.status = "failed" if reason is not None else "completed"
        record.forward_index_end = self._bench_forward_index
        record.validation = {
            "status": ("failed" if reason is not None else "passed")
            if validated
            else "not_performed",
            "reason": reason,
        }
        if validated:
            record.validation["scope"] = "attention_dp_group"
            record.validation["failed_dp_rank"] = failed_dp_rank
        self._bench_eager_warmup = None

    def _bench_start_timing(self) -> None:
        if getattr(self, "_bench_start_monotonic", None) is not None:
            return
        self._bench_started_at = _utc_now_rfc3339()
        self._bench_start_monotonic = time.monotonic()
        self._bench_deadline_monotonic = (
            self._bench_start_monotonic + self._bench_config.timeout
        )

    def _bench_soft_timeout_elapsed(self) -> bool:
        deadline = getattr(self, "_bench_deadline_monotonic", None)
        return deadline is not None and time.monotonic() >= deadline

    def _bench_request_timeout_stop(self, point: BenchmarkPoint) -> None:
        if getattr(self, "_bench_stop_requested", False):
            return
        self._bench_stop_requested = True
        self._bench_stop_reason = "timeout"
        start = getattr(self, "_bench_start_monotonic", None)
        elapsed = 0.0 if start is None else max(0.0, time.monotonic() - start)
        logger.warning(
            "Self-benchmark reached the %ds soft timeout after %.2fs; "
            "benchmark_id=%d is complete, stopping with %d/%d measured points "
            "and continuing engine startup",
            self._bench_config.timeout,
            elapsed,
            point.benchmark_id,
            len(self._bench_results),
            self._bench_expected_points,
        )

    def _bench_transition_to_timeout_done(self) -> bool:
        if not getattr(self, "_bench_stop_requested", False):
            return False
        self._bench_drain_pending = False
        self._bench_phase = _BenchPhase.DONE
        return True

    def _bench_stop_at_timeout_boundary(self, point_type: str) -> bool:
        """Coordinate the soft-timeout decision before starting another point."""
        if getattr(self, "_bench_stop_requested", False):
            return self._bench_transition_to_timeout_done()
        results = getattr(self, "_bench_results", [])
        skipped_points = getattr(self, "_bench_skipped_points", [])
        if not results and not skipped_points:
            return False
        if len(results) == self._bench_expected_points:
            return False
        if not self._bench_grid or self._bench_grid[0].point_type != point_type:
            return False

        next_benchmark_id = self._bench_grid[0].benchmark_id
        stop_requested = self._bench_soft_timeout_elapsed()
        if self._bench_synchronizer is not None:
            stop_requested = self._bench_synchronizer.synchronize_boundary(
                next_benchmark_id,
                stop_requested,
                stop_deadline_monotonic=self._bench_deadline_monotonic,
            )
        if not stop_requested:
            return False

        if results:
            last_point = results[-1].point
        else:
            last_point = skipped_points[-1].point
        self._bench_request_timeout_stop(last_point)
        return self._bench_transition_to_timeout_done()

    def _bench_finish_timing(self) -> None:
        if getattr(self, "_bench_elapsed_seconds", None) is not None:
            return
        self._bench_start_timing()
        start = self._bench_start_monotonic
        assert start is not None
        self._bench_elapsed_seconds = max(0.0, time.monotonic() - start)
        self._bench_completed_at = _utc_now_rfc3339()

    def _bench_step(self) -> SchedulerOutput | None:
        """Advance the benchmark state machine.

        Returns a custom ``SchedulerOutput`` for fake-decode points, or
        ``None`` when normal scheduling should handle the current step
        (prefill / warmup / cleanup cycles).
        """
        self._bench_start_timing()
        self._bench_build_grid()

        if self._bench_phase == _BenchPhase.DECODE_SWEEP and self._kvwarm_step_busy():
            return None  # chain fleet under construction: defer to real chunked prefill
        if self._bench_phase == _BenchPhase.WARMUP:
            return self._bench_step_warmup()
        if self._bench_phase == _BenchPhase.PREFILL_SWEEP:
            return self._bench_step_prefill()
        if self._bench_phase == _BenchPhase.DECODE_SWEEP:
            return self._bench_step_decode()
        if self._bench_phase == _BenchPhase.DONE:
            if not self._bench_clear_prefix_cache():
                return None  # released blocks still fenced: idle, retry next step
            if self._bench_synchronizer is not None:
                self._bench_synchronizer.synchronize_cleanup()
            self._bench_finish_timing()
            self._bench_deactivate()
            self._bench_write_results()
            logger.info("Benchmark complete")
        return None

    def _bench_step_warmup(self) -> SchedulerOutput | None:
        if not self._bench_active_req_ids:
            iters = self._bench_config.warmup_iterations
            if iters > 0:
                self._bench_begin_warmup(
                    "global", {"prompt_lengths": [256], "max_tokens": iters}
                )
                injected = self._bench_inject_prefill(
                    prompt_lens=[256], max_tokens=iters
                )
                if injected != 1:
                    self._bench_finish_warmup("warmup_injection_failed")
                logger.info("Benchmark warmup: 1 prefill + %d decode steps", iters)
            else:
                self._bench_transition_after_warmup()
            return None

        still_alive = any(rid in self.requests for rid in self._bench_active_req_ids)
        if not still_alive:
            self._bench_transition_after_warmup()
        return None

    def _bench_transition_after_warmup(self) -> None:
        self._bench_finish_warmup()
        self._bench_cleanup_requests()
        self._bench_current_fpms.clear()
        mode = self._bench_config.mode
        if mode in ("prefill", "agg"):
            self._bench_phase = _BenchPhase.PREFILL_SWEEP
            logger.info("Benchmark: entering PREFILL_SWEEP")
        else:
            self._bench_phase = _BenchPhase.DECODE_SWEEP
            logger.info("Benchmark: entering DECODE_SWEEP")

    def _bench_drain_if_pending(self) -> bool:
        """If a drain cycle is pending, discard stale FPMs and return True."""
        if not self._bench_drain_pending:
            return False
        self._bench_drain_pending = False
        self._bench_current_fpms.clear()
        self._schedule_times.clear()
        return True

    def _bench_realseed_stage_point(
        self,
        point: BenchmarkPoint,
        kv_read_lengths: Sequence[int],
        new_token_lengths: Sequence[int],
    ) -> None:
        """Real-seed shot 1 (staging): make sure every slot's chain holds real
        KV at least as deep as this point reads, by running each such prefix
        as an ordinary, unbooked prefill. Only slots whose recorded depth is
        short of the need are injected (a slot with no past KV is never
        seeded: vLLM rejects an empty prompt); when no slot needs seeding no
        staging request is injected at all. The point is parked in
        ``_bench_realseed_ready``; the next scheduler pass continues with the
        warm and measured shots.

        The provenance stamp is applied here, before the first possible skip,
        so every row of this point -- measured or skipped for any reason --
        reports ``real_prefix``.
        """
        if PREFILL_REAL_SEED_REASON not in point.sample_reasons:
            point = replace(
                point,
                sample_reasons=[*point.sample_reasons, PREFILL_REAL_SEED_REASON],
            )
        chain = self._bench_realseed_chain(point.batch_size)
        needs = [
            self._bench_seed_prompt_len(kv) if kv > 0 else 0 for kv in kv_read_lengths
        ]
        slots = [
            slot
            for slot, (need, depth) in enumerate(
                zip(needs, chain["depth"], strict=True)
            )
            if need > 0 and need > depth
        ]
        self._bench_realseed_staged = bool(slots)
        if slots:
            self._bench_current_point = None
            self._bench_current_fpms = []
            self._bench_begin_warmup(
                "real_prefix_seed",
                {
                    "point": asdict(point),
                    "prompt_lengths": [needs[slot] for slot in slots],
                },
            )
            injected = self._bench_inject_prefill(
                prompt_lens=[needs[slot] for slot in slots],
                max_tokens=1,
                cache_salts=[chain["salts"][slot] for slot in slots],
            )
            if injected != len(slots):
                self._bench_finish_warmup("real_seed_injection_failed")
                self._bench_skip_point(point, "real_seed_injection_failed")
                logger.warning(
                    "Skipping benchmark prefill point after real-seed staging "
                    "injection failed: %s",
                    point,
                )
                return
            logger.info(
                "Benchmark prefill REAL-SEED staging: kv=%d batch_size=%d "
                "slots=%d chain_depths=%s -> %s",
                point.total_kv_read_tokens,
                point.batch_size,
                len(slots),
                chain["depth"],
                needs,
            )
        self._bench_realseed_ready = (
            point,
            list(kv_read_lengths),
            list(new_token_lengths),
        )
        self._bench_realseed_stage = "warm"

    def _bench_realseed_pending_step(self) -> bool:
        """Real-seed shots 2 and 3 for the parked point, one per scheduler
        pass once the previous shot's requests have drained.

        Shot 2 (warm): the same shape -- seeded prefix plus a throwaway tail
        -- unbooked, so the timed shot does not pay the first-execution cost
        of a new shape. (The collection image measured that cost at +23% on
        DeepSeek-V4-Flash for kv=0 points timed right after a shape change;
        kv=0 points are not covered by this path.)

        Shot 3 (measured): seeded prefix plus a fresh tail; the expected
        prefix-cache hit is validated before the requests are admitted. On a
        miss the point is re-staged once (the depth registry lives in
        scheduler memory while the blocks live in vLLM's LRU prefix cache,
        so an evicted chain is healed by recomputing it) and skipped only on
        a second miss. Under attention-DP the hit is a group decision
        (``_bench_realseed_wait_for_peers``): the shot is admitted only when every rank
        hits, and otherwise every rank re-stages or skips. Returns True when a
        shot was issued (or the point was skipped) and the caller must not
        start a new point.
        """
        pending = getattr(self, "_bench_realseed_ready", None)
        if pending is None:
            return False
        point, kv_read_lengths, new_token_lengths = pending
        # The caller waits for the previous preparation requests to drain.
        # Completion alone does not prove a cache hit or exact shape warming.
        self._bench_finish_warmup()
        chain = self._bench_realseed_chain(point.batch_size)
        # Staging computed each slot's seed, including the proof tokens
        # (see ``_bench_realseed_shot``); record that depth.
        seed_lens = [
            self._bench_seed_prompt_len(kv) if kv > 0 else 0 for kv in kv_read_lengths
        ]
        for slot, seed_len in enumerate(seed_lens):
            if chain["depth"][slot] < seed_len:
                chain["depth"][slot] = seed_len
        if getattr(self, "_bench_realseed_stage", "warm") == "warm":
            self._bench_current_point = None
            self._bench_current_fpms = []
            shot = self._bench_realseed_shot(
                point, kv_read_lengths, new_token_lengths, "rswarm"
            )
            self._bench_begin_warmup(
                "real_prefix_shape",
                {"point": asdict(point), "prompt_lengths": shot["prompt_lens"]},
            )
            injected = self._bench_inject_prefill(max_tokens=1, **shot)
            if injected != point.batch_size:
                self._bench_finish_warmup("real_seed_warm_injection_failed")
                self._bench_realseed_ready = None
                self._bench_realseed_retried = False
                self._bench_skip_point(point, "real_seed_warm_injection_failed")
                logger.warning(
                    "Skipping benchmark prefill point after real-seed warm "
                    "injection failed: %s",
                    point,
                )
                return True
            self._bench_realseed_stage = "measure"
            return True
        # Under attention-DP, ``_bench_realseed_wait_for_peers`` already agreed whether
        # every rank hits, so all ranks admit, re-stage or skip together.
        group_hit = self._bench_realseed_group_hit
        self._bench_realseed_group_hit = None
        if self._bench_synchronizer is not None and group_hit is None:
            raise RuntimeError(
                f"benchmark_id={point.benchmark_id}: attention-DP real-seed "
                "measured shot reached without a group verdict"
            )
        self._bench_realseed_ready = None
        self._bench_realseed_stage = "warm"
        self._bench_current_fpms = []
        self._bench_current_point = point
        self._bench_expected_fpms = 1
        self._bench_extra_steps_left = 0
        if group_hit is False:
            injected = 0
        else:
            # No new_step_starts() here: the seeded blocks were produced by
            # the staging/warm requests, whose forward passes completed before
            # this pass, so vLLM's same-step hit guard does not apply (the
            # fake-prefix path needs it because its blocks have no producer).
            injected = self._bench_inject_prefill(
                max_tokens=1,
                expected_kv_read_tokens=list(kv_read_lengths),
                **self._bench_realseed_shot(
                    point, kv_read_lengths, new_token_lengths, "rsm"
                ),
            )
            if group_hit and injected != point.batch_size:
                # Nothing ran between the group's check and this admission;
                # a local retry here would split the ranks again.
                raise RuntimeError(
                    f"benchmark_id={point.benchmark_id}: real-seed measured "
                    "shot missed the prefix cache after every attention-DP "
                    "rank reported a hit"
                )
        if injected != point.batch_size:
            self._bench_current_point = None
            if not getattr(self, "_bench_realseed_retried", False):
                # The chain the registry believed in is gone (evicted, or a
                # stale depth after a shed): forget it and re-stage once.
                # Under attention-DP every rank does this, including ranks
                # that hit, so the next staging shot has one shape everywhere.
                logger.warning(
                    "Benchmark prefill REAL-SEED hit validation missed; "
                    "re-staging the chain once: %s",
                    point,
                )
                self._bench_realseed_retried = True
                chain["depth"] = [0] * point.batch_size
                self._bench_realseed_stage_point(
                    point, kv_read_lengths, new_token_lengths
                )
                return True
            self._bench_realseed_retried = False
            self._bench_skip_point(point, "real_seed_cache_validation_failed")
            logger.warning(
                "Skipping benchmark prefill point after real-seed cache "
                "validation failed twice: %s",
                point,
            )
            return True
        self._bench_realseed_retried = False
        self._bench_sync_pending = True
        logger.info(
            "Benchmark prefill REAL-SEED measured: total_tokens=%d "
            "total_kv_reads=%d batch_size=%d",
            point.total_prefill_tokens,
            point.total_kv_read_tokens,
            point.batch_size,
        )
        return True

    def _bench_realseed_shot(
        self,
        point: BenchmarkPoint,
        kv_read_lengths: Sequence[int],
        new_token_lengths: Sequence[int],
        tail_tag: str,
    ) -> dict:
        """Prompt lengths, cache salts and prompts of a real-seed warm
        (``"rswarm"``) or measured (``"rsm"``) shot: each slot's seeded
        prefix followed by a tail drawn from ``tail_tag``."""
        chain = self._bench_realseed_chain(point.batch_size)
        # Reproduce the proof tokens after the cached prefix too: either the
        # legacy EAGLE block or the tokens covered by lookahead hashes. Only
        # the remaining tail differs between the warm and measured shots.
        seed_lens = [
            self._bench_seed_prompt_len(kv) if kv > 0 else 0 for kv in kv_read_lengths
        ]
        prompt_lens = [
            new_tokens + kv_read_tokens
            for new_tokens, kv_read_tokens in zip(
                new_token_lengths, kv_read_lengths, strict=True
            )
        ]
        point_key = self._bench_point_content_key(point)
        # Eager warmup must not leave the measured tail in the prefix cache:
        # only the intentionally shared seed prefix may hit.
        if EAGER_WARMUP_REASON in point.sample_reasons:
            tail_tag = f"{tail_tag}_eager_warmup"
        prompts: list[list[int]] = []
        for slot, (prompt_len, seed_len) in enumerate(
            zip(prompt_lens, seed_lens, strict=True)
        ):
            prefix = (
                list(self._bench_synthetic_token_ids(chain["salts"][slot], seed_len))
                if seed_len > 0
                else []
            )
            tail = list(
                self._bench_synthetic_token_ids(
                    f"point:{point_key}:{tail_tag}:slot{slot}",
                    prompt_len - len(prefix),
                )
            )
            prompts.append(prefix + tail)
        # Stable prompt content must not turn a zero-KV slot into a prefix
        # hit when aligned points repeat or content is all zeros. Isolate each
        # warm/measured request; only positive-KV slots reuse the seeded chain.
        cache_salts = [
            chain["salts"][slot] if kv > 0 else f"__bench_{self._bench_seq + slot}"
            for slot, kv in enumerate(kv_read_lengths)
        ]
        return {
            "prompt_lens": prompt_lens,
            "cache_salts": cache_salts,
            "prompt_token_ids_list": prompts,
        }

    def _bench_realseed_wait_for_peers(self) -> bool:
        """Attention-DP only: one round per prefill pass while a real-seed
        point is parked, so every rank admits, re-stages or skips the
        measured shot in the same step.

        Each rank's prefix-cache hit is local: equal grids do not imply equal
        cache residency. If ranks decided alone, a rank that hit would admit
        its measured request and wait at the measured barrier while a rank
        that missed re-staged, and the group would fail at the synchronization
        timeout. Instead a rank reports ``building`` while its staging or warm
        shot is in flight and ``done`` with its local hit once the warm shot
        has drained; the hit is checked without admitting anything. The round
        runs at the top of every pass, busy or idle, so a rank whose shot
        drains later keeps its peers idling in step with it, and no rank waits
        here while a peer is inside a forward pass (see
        ``_kvwarm_stage_round``). The point's ``benchmark_id`` rides in the
        round's ``batch`` field, so ranks on different points fail the
        lockstep check instead of waiting.

        Returns True while this rank is done and a peer is not (the step
        idles). Once every rank is done the verdict (every rank hit) is left
        in ``_bench_realseed_group_hit`` and the pass continues into
        ``_bench_realseed_pending_step``, which applies it.
        """
        synchronizer = self._bench_synchronizer
        pending = self._bench_realseed_ready
        if synchronizer is None or pending is None:
            return False
        point, kv_read_lengths, new_token_lengths = pending
        local_hit = self._bench_realseed_local_hit
        if (
            local_hit is None
            and self._bench_realseed_stage == "measure"
            and not self._bench_active_req_ids
        ):
            local_hit = (
                self._bench_inject_prefill(
                    max_tokens=1,
                    expected_kv_read_tokens=list(kv_read_lengths),
                    admit=False,
                    **self._bench_realseed_shot(
                        point, kv_read_lengths, new_token_lengths, "rsm"
                    ),
                )
                == point.batch_size
            )
            self._bench_realseed_local_hit = local_hit
        self._bench_realseed_round_seq += 1
        view = synchronizer.stage_round(
            self._bench_realseed_round_seq,
            point.benchmark_id,
            "building" if local_hit is None else "done",
            local_hit,
        )
        if not view.all_done:
            return local_hit is not None
        if local_hit is None or not isinstance(view.ok, bool):
            raise RuntimeError(
                f"benchmark_id={point.benchmark_id}: attention-DP real-seed "
                f"round settled without this rank's hit (view={view})"
            )
        self._bench_realseed_local_hit = None
        self._bench_realseed_group_hit = view.ok
        logger.info(
            "Benchmark prefill REAL-SEED hit settled by the group: "
            "benchmark_id=%d local_hit=%s group_hit=%s round=%d",
            point.benchmark_id,
            local_hit,
            view.ok,
            self._bench_realseed_round_seq,
        )
        return False

    def _bench_step_prefill(self) -> SchedulerOutput | None:
        if self._bench_realseed_wait_for_peers():
            return None  # done here; peers are still draining their shots
        if self._bench_drain_if_pending():
            pass  # fall through to inject next point

        elif self._bench_active_req_ids:
            still_alive = any(
                rid in self.requests for rid in self._bench_active_req_ids
            )
            if (
                self._bench_current_point is not None
                and not self._bench_current_fpms
                and self._bench_point_result_timed_out()
            ):
                if self._bench_power_window_pending():
                    # Join the group's opening power round, which reports
                    # latency_sample_incomplete; the save follows next pass.
                    self._bench_power_window_step()
                    return None
                self._bench_save_current_point()
            if self._bench_power_window is not None:
                # Runs while a repeat is in flight too: it prepares the next one.
                self._bench_power_window_step()
                if self._bench_power_window is not None:
                    return None
                # Closed: drained, or past its deadline with the outstanding
                # repeat retired. Save in this pass.
                still_alive = any(
                    rid in self.requests for rid in self._bench_active_req_ids
                )
            if still_alive:
                return None
            if self._bench_power_window_pending():
                self._bench_power_window_step()
                return None
            self._bench_save_current_point()
            self._bench_cleanup_requests()
            if self._bench_transition_to_timeout_done():
                return None
            self._bench_drain_pending = True
            return None

        # A parked real-seed point finishes its remaining shots before any
        # stop decision: it is already half measured and must land as a
        # result or a skipped row, never vanish.
        if self._bench_realseed_pending_step():
            return None
        if self._bench_stop_at_timeout_boundary("prefill"):
            return None

        next_point = self._bench_pop_next("prefill")
        if next_point is None:
            if self._bench_config.mode == "agg":
                self._bench_phase = _BenchPhase.DECODE_SWEEP
                logger.info("Benchmark: entering DECODE_SWEEP")
            else:
                self._bench_phase = _BenchPhase.DONE
            return None
        point = next_point

        self._bench_current_fpms = []
        self._bench_prompt_evidence = None
        new_token_lengths = self._bench_prefill_new_token_lengths(
            point.total_prefill_tokens, point.batch_size, point.partition, point.rows
        )
        kv_read_lengths = self._bench_prefill_kv_read_lengths(
            point.total_kv_read_tokens, point.batch_size, point.partition, point.rows
        )
        if point.total_kv_read_tokens > 0 and self._bench_realseed_on():
            self._bench_realseed_retried = False
            self._bench_realseed_stage_point(point, kv_read_lengths, new_token_lengths)
            return None
        if point.total_kv_read_tokens > 0:
            point = replace(
                point,
                sample_reasons=[*point.sample_reasons, PREFILL_FAKE_PREFIX_REASON],
            )
            cache_salts = [
                f"__bench_kv_seed_{self._bench_seq}_{index}"
                for index in range(point.batch_size)
            ]
            point_key = self._bench_point_content_key(point)
            content_salts = [
                f"point:{point_key}:fake_prefix:slot{index}"
                for index in range(point.batch_size)
            ]
            if not self._bench_cache_fake_prefixes(
                prefix_lengths=[
                    self._bench_seed_prompt_len(kv_read_tokens)
                    for kv_read_tokens in kv_read_lengths
                ],
                cache_salts=cache_salts,
                content_salts=content_salts,
            ):
                self._bench_skip_point(point, "fake_prefix_cache_allocation_failed")
                logger.warning(
                    "Skipping benchmark prefill point after fake prefix-cache "
                    "allocation failed: %s",
                    point,
                )
                return None

            # vLLM blocks same-step prefix hits until the producer's forward
            # pass completes. Synthetic blocks have no producer, so advance
            # only the cache manager's step guard before validating the hit.
            self.kv_cache_manager.new_step_starts()

            self._bench_current_point = point
            self._bench_expected_fpms = 1
            self._bench_extra_steps_left = 0
            injected = self._bench_inject_prefill(
                prompt_lens=[
                    new_tokens + kv_read_tokens
                    for new_tokens, kv_read_tokens in zip(
                        new_token_lengths, kv_read_lengths, strict=True
                    )
                ],
                max_tokens=1,
                cache_salts=cache_salts,
                expected_kv_read_tokens=kv_read_lengths,
                content_salts=content_salts,
            )
            if injected != point.batch_size:
                self._bench_current_point = None
                self._bench_skip_point(point, "fake_prefix_cache_validation_failed")
                logger.warning(
                    "Skipping benchmark prefill point after fake prefix-cache "
                    "validation failed: %s",
                    point,
                )
                return None
            self._bench_sync_pending = True
            logger.info(
                "Benchmark prefill: total_tokens=%d total_kv_reads=%d batch_size=%d",
                point.total_prefill_tokens,
                point.total_kv_read_tokens,
                point.batch_size,
            )
            return None

        self._bench_current_point = point
        self._bench_expected_fpms = 1
        self._bench_extra_steps_left = 0
        injected = self._bench_inject_prefill(
            prompt_lens=new_token_lengths,
            max_tokens=1,
        )
        if injected != point.batch_size:
            self._bench_current_point = None
            self._bench_skip_point(point, "prefill_injection_failed")
            return None
        self._bench_sync_pending = True
        logger.info(
            "Benchmark prefill: total_tokens=%d total_kv_reads=0 batch_size=%d",
            point.total_prefill_tokens,
            point.batch_size,
        )
        return None

    # ------------------------------------------------------------------
    # KVWARM -- real-content KV warmup (design: FIX_DESIGN_DECODE_SWEEP.md #4.5)
    # Mechanism: one fleet of mutually distinct real-text chains per decode
    # batch rung (ShareGPT even-half pool, built through chunked prefill and
    # then parked resident); each measurement point (B, kv) injects shadow
    # requests that borrow the chains' block tables 1:1 (read-only, zero
    # allocation, no manager registration) and runs the original two-step
    # measurement. Chains live in their own registry (_kvwarm_chain_ids),
    # with zero interference with existing benchmark bookkeeping.
    # ------------------------------------------------------------------

    _KVWARM_DEFAULT_DATASET_URL = (
        "https://huggingface.co/datasets/anon8231489123/"
        "ShareGPT_Vicuna_unfiltered/resolve/main/"
        "ShareGPT_V3_unfiltered_cleaned_split.json"
    )
    # Pinned digest of the default dataset. A custom DYN_BENCH_KV_WARMUP_DATASET
    # supplies its own expectation via DYN_BENCH_KV_WARMUP_SHA256.
    _KVWARM_DEFAULT_DATASET_SHA256 = (
        "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
    )
    # Socket-level timeout: a stalled endpoint must fail the download (and
    # with it the warm-up) instead of blocking the scheduler indefinitely.
    _KVWARM_DOWNLOAD_TIMEOUT_S = 60
    _kvwarm_native: bool = False
    # Only the current fleet resumed from a ready native stage has this guarantee.
    _kvwarm_native_active: bool = False
    _kvwarm_stage_point: BenchmarkPoint | None = None
    _kvwarm_native_resume_ids: set[str] | None = None
    _kvwarm_stage_t0: float | None
    _kvwarm_stage_batch: int | None
    # Stage depth by ``_kvwarm_plan_key``: a batch rung, or one native execution.
    _kvwarm_plan: dict
    # Local outcome ``(batch, ok, detail)`` of the active stage once this
    # rank's build has closed, held until the group's round says every rank
    # is done (``_kvwarm_stage_round``).
    _kvwarm_stage_local: tuple[int | None, bool, dict] | None = None
    # Rounds this rank has run; carried in every round so a rank that fell
    # out of lockstep is detected instead of waited for.
    _kvwarm_round_seq: int = 0
    # Real-KV prefill seeding state: per-batch-size seed chains, the parked
    # point with its per-request KV and new-token lengths, which shot
    # ("warm" | "measure") comes next, and whether this point staged.
    _bench_rsc: dict[int, dict] | None = None
    _bench_realseed_ready: tuple[BenchmarkPoint, list[int], list[int]] | None = None
    _bench_realseed_stage: str = "warm"
    _bench_realseed_staged: bool = False
    _bench_realseed_retried: bool = False
    _bench_realseed_local_hit: bool | None = None
    _bench_realseed_group_hit: bool | None = None
    _bench_realseed_round_seq: int = 0

    def _kvwarm_flag_on(self) -> bool:
        """KV warm-up master switch (``DYN_BENCH_KV_WARMUP``, default on)."""
        return os.environ.get("DYN_BENCH_KV_WARMUP", "on").lower() not in (
            "off",
            "0",
            "false",
        )

    def _kvwarm_giant_threshold(self) -> int:
        """Total-KV threshold above which a fake-injected point is measured with
        repeated steady steps; real-KV points always repeat."""
        return int(os.environ.get("DYN_BENCH_GIANT_KV_THRESHOLD", "1000000"))

    def _kvwarm_giant_repeats(self) -> int:
        """Steady-step repeat count for median protection: every real-KV
        decode point and every fake-injected point above the giant threshold."""
        return max(1, int(os.environ.get("DYN_BENCH_GIANT_KV_REPEATS", "3")))

    def _kvwarm_meta_init(self) -> dict:
        """Create (once) and return the KVWARM metadata block for results."""
        meta = getattr(self, "_kvwarm_meta", None)
        if meta is None:
            meta = {
                "enabled": self._kvwarm_flag_on(),
                "warm_eligible": None,
                "skip_reason": None,
                "dataset": None,
                "stages": [],
                "points_real_kv": 0,
                "points_fake_fallback": 0,
                "points_gate_skipped": 0,
                "giant_kv_threshold": self._kvwarm_giant_threshold(),
                "giant_kv_repeats": self._kvwarm_giant_repeats(),
            }
            self._kvwarm_meta = meta
        return meta

    def _kvwarm_state_layer_groups(self) -> list[str]:
        """Recurrent groups, whose exact state no shared chain can provide.

        Native exact-context warm-up admits them: each point computes its own
        state. The shared-chain path still needs random-state mode (private
        synthetic slots) or live-state mode (the chain's deeper live state).
        """
        manager = getattr(self, "kv_cache_manager", None)
        config = getattr(manager, "kv_cache_config", None)
        groups = getattr(config, "kv_cache_groups", None) or []
        names = []
        for group in groups:
            if _kv_group_is_state(group):
                names.append(
                    next(
                        type(spec).__name__
                        for spec in _kv_group_specs(group)
                        if _kv_spec_is_state(spec)
                    )
                )
        return names

    def _kvwarm_native_layout(self) -> bool:
        """Layouts whose decode state must come from each point's own prefill.

        A deep parked chain may have evicted the history a shallower point
        needs (finite windows, including Inkling's convolution cache), and a
        recurrent state cannot be borrowed from a chain at another depth.
        Native allocation and forward execution build both exactly. Necessary,
        not sufficient: the gate also requires experts or state layers.
        """
        policies = [
            _kv_group_policy(group)
            for group in self.kv_cache_manager.kv_cache_config.kv_cache_groups
        ]
        return (
            not self._bench_random_kda
            and any(p in ("window", "state") for p in policies)
            and all(p in ("full", "window", "state") for p in policies)
        )

    def _kvwarm_seed_regime(self, point) -> str:
        """Row-level KV seed provenance for artifact consumers.

        ``real_kv`` / ``fake_fallback`` come from the injection stamp;
        ``legacy`` means the warm-up was switched off; ``skip:<reason>`` means
        the gate rejected the configuration; ``unstamped`` is a decode point
        that never reached injection (e.g. skipped before it). Prefill points
        that read past KV are ``real_prefix`` (real-seed, see
        ``_bench_realseed_on``) or ``fake_prefix`` (synthetic, never-computed
        prefix blocks); prefill points without past KV, or skipped before the
        path was chosen, are ``not_applicable``.
        """
        reasons = list(getattr(point, "sample_reasons", None) or [])
        if getattr(point, "point_type", None) != "decode":
            if PREFILL_REAL_SEED_REASON in reasons:
                return "real_prefix"
            if PREFILL_FAKE_PREFIX_REASON in reasons:
                return "fake_prefix"
            return "not_applicable"
        if "kvwarm_real_kv" in reasons:
            return (
                "real_attention_kv_random_kda" if self._bench_random_kda else "real_kv"
            )
        if "kvwarm_fake_fallback" in reasons:
            return (
                "fake_attention_kv_random_kda"
                if self._bench_random_kda
                else "fake_fallback"
            )
        if not self._kvwarm_flag_on():
            return "legacy"
        meta = getattr(self, "_kvwarm_meta", None) or {}
        if meta.get("warm_eligible") is False:
            return f"skip:{meta.get('skip_reason')}"
        return "unstamped"

    def _kvwarm_release_heavy_state(self) -> None:
        """Drop benchmark-only host state before the scheduler resumes serving.

        The seeding texts, tokenizer, per-chain token caches and the real-text
        prompt pool can hold hundreds of MB; none of it is needed once the
        sweep is over (success or abort).
        """
        if getattr(self, "_kvwarm_chain_ids", None):
            self._kvwarm_shed_chains()
        for attr in (
            "_kvwarm_texts",
            "_kvwarm_tok",
            "_kvwarm_token_cache",
            "_kvwarm_chain_prompts",
            "_bench_prefill_pool",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def _kvwarm_warm_eligible(self) -> bool:
        """Select native exact-context or shared-prefix attention-KV warm-up.

        Random-state mode also admits hybrid MoE without EP: its attention
        prefixes are real, while recurrent states remain private and synthetic.
        Native warm-up instead prefills and continues each point's own requests
        for models with experts or recurrent-state layers whose layout
        qualifies (``_kvwarm_native_layout``); this needs neither expert
        parallelism nor prefix caching.

        The verdict travels in the capacity envelope (see
        ``_bench_make_local_capacity``), so every host-local input the stage
        builds depend on -- dataset, tokenizer, content depth -- is proven
        here, before negotiation, rather than discovered mid-sweep on one
        rank."""
        cached = getattr(self, "_kvwarm_eligible_cache", None)
        if cached is not None:
            return cached
        meta = self._kvwarm_meta_init()
        eligible = False
        reason = None
        if not self._kvwarm_flag_on():
            reason = "flag_off"
        else:
            # Lightweight test schedulers may not carry vllm_config at all;
            # treat that as "cannot prove eligibility" rather than crashing.
            vllm_config = getattr(self, "vllm_config", None)
            model = getattr(vllm_config, "model_config", None)
            hf = getattr(model, "hf_config", None)
            hf_text = getattr(model, "hf_text_config", hf)
            has_experts = any(
                bool(getattr(cfg, key, 0))
                for cfg in (hf, hf_text)
                if cfg is not None
                for key in (
                    "num_local_experts",
                    "num_experts",
                    "n_routed_experts",
                    "moe_num_experts",
                )
            )
            prefix_on = bool(
                getattr(
                    getattr(self, "cache_config", None),
                    "enable_prefix_caching",
                    False,
                )
            )
            # Native for MoE with or without EP, or recurrent-state layers; dense
            # attention-only stays synthetic. TP-only MoE with a qualifying layout
            # stays native, not balanced by construction: Inkling's convolution cache
            # is a SlidingWindowSpec that the layout cannot tell apart from other
            # finite windows, and must stay exact.
            self._kvwarm_native = self._kvwarm_native_layout() and (
                has_experts or bool(self._kvwarm_state_layer_groups())
            )
            if self._kvwarm_native:
                if self._bench_hybrid_live_state:
                    logger.info(
                        "KVWARM: native exact-context warm-up computes the "
                        "recurrent state; --benchmark-hybrid-live-state is unused"
                    )
                reason = self._kvwarm_probe_content()
                eligible = reason is None
                meta["initialization_strategy"] = "native_exact_context"
            elif not has_experts:
                reason = "dense_model_content_insensitive"
            elif not prefix_on:
                # The batch rungs rely on prefix-cache generational extension
                # to deepen incrementally; with prefix cache off a full chain
                # rebuild is prohibitively expensive -- prefer skipping.
                reason = "prefix_caching_disabled"
            elif (
                self._kvwarm_state_layer_groups()
                and not self._bench_random_kda
                and not self._bench_hybrid_live_state
            ):
                reason = "hybrid_state_layers_unsupported"
            elif self._bench_random_kda and not self._kvwarm_random_state_resolved():
                reason = "random_state_manager_unresolved"
            else:
                # TP balances each expert across ranks, but activation and
                # routing still depend on content. Pure-TP MoE needs the same
                # real-KV preparation as EP before timing decode forwards.
                reason = self._kvwarm_probe_content()
                eligible = reason is None
        meta["warm_eligible"] = eligible
        meta["skip_reason"] = reason
        self._kvwarm_eligible_cache = eligible
        if not eligible:
            logger.info("KVWARM: warm-up skipped (%s)", reason)
        return eligible

    def _kvwarm_probe_content(self) -> str | None:
        """Prove the host-local inputs of the warm-up; return the skip reason
        or None when every stage can be built.

        Resolves (downloading and verifying on first use) and parses the
        seeding dataset, builds the tokenizer, then counts tokens until the
        pool is shown to hold one chain at the depth cap. A chain draws each
        conversation at most once (``_kvwarm_chain_token_ids``), so the pool
        must hold at least the deepest chain any stage may ask for; the
        count stops as soon as that bound is reached, so the probe costs at
        most one chain's worth of tokenization. The texts and tokenizer stay
        cached for the stage builds (``_kvwarm_release_heavy_state`` drops
        them afterwards).
        """
        t0 = time.monotonic()
        try:
            texts = self._kvwarm_load_texts()
        except Exception as exc:
            return f"dataset_unavailable: {exc}"
        if not texts:
            return "dataset_empty"
        try:
            tokenizer = self._kvwarm_tokenizer()
        except Exception as exc:
            return f"tokenizer_unavailable: {exc}"
        need = self._kvwarm_depth_cap()
        have = 0
        probed = 0
        for text in texts:
            if have >= need:
                break
            have += len(tokenizer.encode(text, add_special_tokens=False))
            probed += 1
        if have < need:
            return f"content_too_shallow: {have} tokens < {need}"
        logger.info(
            "KVWARM: content probe ok: %d conversations; the first %d hold %d "
            "tokens against a %d-token chain cap (%.1fs)",
            len(texts),
            probed,
            have,
            need,
            time.monotonic() - t0,
        )
        return None

    def _kvwarm_depth_cap(self) -> int:
        """Deepest chain any stage may build. A chain whose prompt reaches
        ``max_model_len - 1`` is reclaimed by the length stop right at its
        prefill completion step (that step already carries the first sampled
        token), so the cap keeps drift headroom below the model length. The
        negotiated length applies once it exists; before negotiation the
        local length stands in, an upper bound of the group's."""
        return self._bench_capacity_limit("max_model_len") - (
            3 if self._kvwarm_native else 4
        )

    # ------- Dataset: three-tier resolution + even-half pool + lazy tokenize -------

    def _kvwarm_resolve_dataset(self) -> str:
        """Return a local dataset path, downloading and verifying on first use."""
        spec = os.environ.get(
            "DYN_BENCH_KV_WARMUP_DATASET", self._KVWARM_DEFAULT_DATASET_URL
        )
        if not spec.startswith(("http://", "https://")):
            if not os.path.exists(spec):
                raise RuntimeError(f"KVWARM dataset path does not exist: {spec}")
            return spec
        cache_root = os.environ.get("DYN_BENCH_KV_WARMUP_CACHE_DIR") or (
            os.path.join(os.environ["HF_HOME"], os.pardir, "fpm_datasets")
            if os.environ.get("HF_HOME")
            else "/tmp/fpm_datasets"
        )
        cache_root = os.path.abspath(cache_root)
        os.makedirs(cache_root, exist_ok=True)
        name = os.path.basename(spec.split("?")[0]) or "kvwarm_dataset.json"
        cached = os.path.join(cache_root, name)
        expected_sha = os.environ.get("DYN_BENCH_KV_WARMUP_SHA256") or (
            self._KVWARM_DEFAULT_DATASET_SHA256
            if spec == self._KVWARM_DEFAULT_DATASET_URL
            else None
        )
        if os.path.exists(cached):
            digest = self._kvwarm_sha256(cached)
            if expected_sha and digest != expected_sha:
                raise RuntimeError(
                    f"KVWARM dataset cache sha mismatch: {digest} != {expected_sha}"
                )
            return cached
        import urllib.request

        logger.info("KVWARM: downloading dataset %s -> %s", spec, cached)
        # Per-process temp name: same-host ranks may download concurrently;
        # the final os.replace is atomic and both produce identical bytes.
        tmp = f"{cached}.{os.getpid()}.part"
        with urllib.request.urlopen(
            spec, timeout=self._KVWARM_DOWNLOAD_TIMEOUT_S
        ) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        digest = self._kvwarm_sha256(tmp)
        if expected_sha and digest != expected_sha:
            os.unlink(tmp)
            raise RuntimeError(
                f"KVWARM dataset download sha mismatch: {digest} != {expected_sha}"
            )
        os.replace(tmp, cached)
        logger.info("KVWARM: dataset cached (sha256=%s)", digest)
        return cached

    @staticmethod
    def _kvwarm_sha256(path: str) -> str:
        """Stream-hash ``path`` (sha256 hex digest)."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _kvwarm_load_texts(self) -> list:
        """ShareGPT conversations -> texts; the even hash half feeds collection
        (the odd half is reserved for held-out evaluation). An empty result
        is a verdict for the gate (``dataset_empty``), not an error."""
        texts = getattr(self, "_kvwarm_texts", None)
        if texts is not None:
            return texts
        path = self._kvwarm_resolve_dataset()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        texts = []
        for item in data:
            convs = item.get("conversations") or []
            body = "\n".join(
                str(turn.get("value", "")) for turn in convs if turn.get("value")
            )
            if len(body) < 64:
                continue
            digest = hashlib.sha256(body.encode("utf-8", "ignore")).digest()
            if digest[0] % 2 == 0:  # even pool = collection; odd pool = eval
                texts.append(body)
        meta = self._kvwarm_meta_init()
        meta["dataset"] = {
            "path": path,
            "sha256": self._kvwarm_sha256(path),
            "collection_pool": "conversation_sha256_even",
            "conversations": len(texts),
        }
        self._kvwarm_texts = texts
        return texts

    def _kvwarm_tokenizer(self):
        """Lazily construct and cache the seeding-text tokenizer."""
        tok = getattr(self, "_kvwarm_tok", None)
        if tok is None:
            from transformers import AutoTokenizer

            model = self.vllm_config.model_config
            tok = AutoTokenizer.from_pretrained(
                model.tokenizer,
                trust_remote_code=bool(getattr(model, "trust_remote_code", False)),
            )
            self._kvwarm_tok = tok
        return tok

    def _kvwarm_chain_token_ids(self, chain_index: int, depth: int) -> list:
        """Deterministic chain assembly: seed = (content seed, dp_rank, chain);
        conversation-level shuffle and packing. Per-chain caches grow
        monotonically -- across generations a chain only extends, never
        recomputes (prefix-cache hits also require the chain prefix to be
        byte-stable)."""
        cache = getattr(self, "_kvwarm_token_cache", None)
        if cache is None:
            cache = {}
            self._kvwarm_token_cache = cache
        tokens, cursor, order = cache.get(chain_index, ([], 0, None))
        if order is None:
            texts = self._kvwarm_load_texts()
            seed = f"content-v1:{self._bench_content_seed}:{self._fpm_dp_rank}:{chain_index}"
            rng = random.Random(seed)
            order = list(range(len(texts)))
            rng.shuffle(order)
        if len(tokens) < depth:
            texts = self._kvwarm_load_texts()
            tok = self._kvwarm_tokenizer()
            while len(tokens) < depth and cursor < len(order):
                tokens.extend(
                    tok.encode(texts[order[cursor]], add_special_tokens=False)
                )
                cursor += 1
            if len(tokens) < depth:
                raise RuntimeError(
                    f"KVWARM: dataset too small for chain depth {depth} "
                    f"(got {len(tokens)} tokens)"
                )
        cache[chain_index] = (tokens, cursor, order)
        return tokens[:depth]

    # ------- Ladder plan: derived entirely from the grid + the pool -------

    @staticmethod
    def _kvwarm_order_decode_points(decode_pts: list) -> list:
        """Depth-descending reorder that leaves warmup replicas at the head.

        Warmup replicas (e.g. eager-shape warmups tagged ``eager_warmup`` by
        the grid builder) must execute before the first real point of their
        shape, so they are exempt from the reorder and keep their original
        relative order at the head of the decode segment.
        """
        pinned = [
            p for p in decode_pts if EAGER_WARMUP_REASON in (p.sample_reasons or [])
        ]
        sortable = [
            p for p in decode_pts if EAGER_WARMUP_REASON not in (p.sample_reasons or [])
        ]
        sortable.sort(key=lambda p: (-p.batch_size, -p.total_kv_read_tokens))
        return pinned + sortable

    def _kvwarm_prepare(self, mode: str) -> None:
        """Plan warm-up stages and reorder the decode grid for chain reuse."""
        if mode not in ("decode", "agg"):
            return
        if not self._kvwarm_flag_on():
            return
        meta = self._kvwarm_meta_init()
        if not self._kvwarm_warm_eligible():
            return
        negotiated = getattr(self, "_bench_negotiated_capacity", None)
        if negotiated is not None and not getattr(negotiated, "kvwarm_eligible", True):
            # A peer rank could not warm up (dataset, layout); the group
            # follows the least capable rank so every rank runs one plan.
            meta["warm_eligible"] = False
            meta["skip_reason"] = "peer_ineligible"
            self._kvwarm_eligible_cache = False
            logger.info("KVWARM: warm-up skipped (peer_ineligible)")
            return
        # Point reordering: the decode segment runs in (batch desc, kv desc)
        # order. Execution order is contractually decoupled from benchmark_id
        # order (see the grid-numbering comment), so reordering is legal.
        points = list(self._bench_grid)
        decode_pts = [p for p in points if p.point_type == "decode"]
        other_pts = [p for p in points if p.point_type != "decode"]
        decode_pts = self._kvwarm_order_decode_points(decode_pts)
        self._bench_grid = deque(other_pts + decode_pts)
        # Warmup depth per batch rung = max(ctx) of its deepest warmable point
        # + 1 + steady-write headroom, capped by pool feasibility. Every
        # real-KV point runs the repeat count of steady steps (see
        # ``_bench_step_decode``), so the headroom is the repeat count for
        # every point, giant or not: it must reserve the same span as
        # ``_kvwarm_point_need`` and the block check in
        # ``_kvwarm_register_shadow``, otherwise a covered point's shadow can
        # need one block more than its chain holds.
        if self._kvwarm_native:
            plan: dict = {}
            for point in decode_pts:
                contexts = self._bench_decode_context_lengths(
                    point.total_kv_read_tokens, point.batch_size
                )
                injected = [max(1, context - 1) for context in contexts]
                required = self._kvwarm_native_required_blocks(injected)
                usable = self._bench_grid_usable_blocks(
                    point.batch_size, reserve_watermark=True
                )
                depth = max(injected)
                plan[self._kvwarm_plan_key(point)] = (
                    depth
                    if required <= usable and depth <= self._kvwarm_depth_cap()
                    else 0
                )
                if required > usable:
                    meta.setdefault("capacity_fallbacks", []).append(
                        {
                            "benchmark_id": point.benchmark_id,
                            "batch": point.batch_size,
                            "total_kv_read_tokens": point.total_kv_read_tokens,
                            "depth": depth,
                            "required_blocks": required,
                            "usable_blocks": usable,
                        }
                    )
                    logger.warning(
                        "KVWARM: native point batch=%d kv=%d needs %d blocks, "
                        "pool has %d; using fake-KV fallback",
                        point.batch_size,
                        point.total_kv_read_tokens,
                        required,
                        usable,
                    )
        else:
            repeats = self._kvwarm_giant_repeats()
            margin = 1 + repeats
            plan = {}
            rung_ctxs: dict = {}
            for p in decode_pts:
                ctxs = self._bench_decode_context_lengths(
                    p.total_kv_read_tokens, p.batch_size
                )
                want = min(max(ctxs) + margin, self._kvwarm_depth_cap())
                plan[p.batch_size] = max(plan.get(p.batch_size, 0), want)
                rung_ctxs.setdefault(p.batch_size, set()).update(int(c) for c in ctxs)
            # Shadows own private tail blocks (the admission write plus the steady
            # headroom) on top of the shared chain prefix, drawn from the same pool
            # while the chains are parked. Reserve them per request and per KV
            # group; otherwise a rung whose chains fill the pool dies at injection
            # ("Cannot get N free blocks from the pool").
            # The pool figure is the group's negotiated one (the smallest rank's;
            # local before negotiation), like the depth cap: the plan decides
            # which rung every rank builds and which points it warms, and the
            # stage round (``_kvwarm_stage_round``) relies on every rank
            # agreeing on both.
            worst_case_tail = self._kvwarm_shadow_tail_blocks(repeats)
            for batch, depth in list(plan.items()):
                # Reserve the tails the rung's OWN points take (exact per-group arithmetic
                # at each measured context), bounded by the worst case; the worst case alone
                # (two blocks per group) over-reserves on hybrids.
                shadow_tail_blocks = min(
                    worst_case_tail,
                    max(
                        (
                            # the shadow is admitted at ctx - 1 with ``repeats`` steady
                            # steps (``_bench_step_decode`` / ``_kvwarm_inject_borrowed``);
                            # the recurrent read slot can cross a block boundary between
                            # ctx and ctx - 1, so reserve at the admission geometry
                            self._kvwarm_shadow_tail_blocks_for(
                                max(1, ctx - 1), max(1, repeats)
                            )
                            for ctx in rung_ctxs.get(batch, ())
                        ),
                        default=worst_case_tail,
                    ),
                )
                usable = self._bench_grid_usable_blocks(batch, reserve_watermark=True)
                # Plan against a margin of the pool: the per-request footprint estimate is a
                # lower bound (block-boundary rounding, transient Mamba boundary blocks),
                # and a stage whose chains do not ALL fit loses its real coverage, so a
                # small margin buys full stages. Under attention-DP every rank must build
                # the same stages: leave more headroom (a per-rank stall would desynchronize
                # the ranks) -- 15% for DP>1, 5% otherwise.
                pool_margin = 0.85 if getattr(self, "_bench_dp_size", 1) > 1 else 0.95
                pool = int(usable * pool_margin)
                while depth > 8 and (
                    (
                        self._bench_blocks_per_req(
                            depth, apply_admission_cap=True, resident_chain=True
                        )
                        + shadow_tail_blocks
                    )
                    * batch
                    > pool
                ):
                    depth -= 1
                required = (
                    self._bench_blocks_per_req(
                        depth, apply_admission_cap=True, resident_chain=True
                    )
                    + shadow_tail_blocks
                ) * batch
                # The margin only steers the depth trim above; whether a stage is built at
                # all is decided against the full pool, as upstream does (a rung already at
                # the depth floor is not demoted by the margin).
                if required > usable:
                    # Reaching the depth floor does not prove the fleet fits.
                    # This also covers an initially short chain below the floor.
                    # Preserve the points with explicit fake-KV provenance, but
                    # do not build a stage that violates the warmup pool budget.
                    meta.setdefault("capacity_fallbacks", []).append(
                        {
                            "batch": batch,
                            "depth": depth,
                            "required_blocks": required,
                            "usable_blocks": usable,
                        }
                    )
                    logger.warning(
                        "KVWARM: batch=%d depth=%d needs %d blocks including "
                        "shadow reserves, pool has %d; using fake-KV fallback",
                        batch,
                        depth,
                        required,
                        usable,
                    )
                    depth = 0
                plan[batch] = depth
            # Slot budget: a stage parks ``batch`` chains on the worker and measures each of
            # its points by injecting ``batch`` shadow requests on top, so ``2 * batch``
            # request slots must exist (worker asserts "No free indices" otherwise). Rungs
            # above that fall back to fake injection (measured after the chains are
            # released). On models whose max_num_seqs is memory-capped (Mamba/KDA state
            # blocks) this bites at batch > max_num_seqs / 2.
            try:
                slots = int(self._bench_capacity_limit("max_num_running_reqs"))
            except (AttributeError, TypeError, ValueError):
                # capacity unknown (e.g. partially constructed scheduler): leave the plan alone
                slots = 0
            if slots > 0:
                for batch in [b for b in plan if 2 * b > slots]:
                    plan.pop(batch)
        self._kvwarm_plan = plan
        # Second reordering: all warmed points first, fake fallbacks last --
        # fake injection fills the whole pool and evicts the chains' cached
        # blocks; interleaved between generations it demotes incremental
        # deepening back to full rebuilds.
        warmed_pts = [p for p in decode_pts if self._kvwarm_plan_covers(p)]
        fake_pts = [p for p in decode_pts if not self._kvwarm_plan_covers(p)]
        if getattr(self, "_bench_dp_size", 1) > 1 and fake_pts:
            # Attention-DP: fake injection is not rank-consistent on the small per-rank
            # pools (TP1): points truncate or OOM on some ranks, get skipped, and the
            # group_prepare barrier times out (observed dep4: dozens of
            # measured_decode_context_mismatch skips then "timed out waiting for
            # attention-DP benchmark group_prepare"). Keep the grid real-KV only under
            # DP; renumber so published ids stay contiguous and 1-based. Explicit
            # manifest points carry the contract "measured or rejected with an error":
            # never drop them silently.
            explicit = [pt for pt in fake_pts if "explicit" in pt.sample_reasons]
            if explicit:
                coords = ", ".join(
                    f"(batch={pt.batch_size}, total_kv_read_tokens={pt.total_kv_read_tokens})"
                    for pt in explicit
                )
                raise RuntimeError(
                    "KVWARM: attention-DP runs measure real-KV points only, and the "
                    f"warm-up plan cannot cover explicit decode point(s) {coords} "
                    "(rung depth trimmed by the per-rank pool / slot budget, or a "
                    "native point's footprint exceeds the per-rank pool); lower "
                    "the requested batch or context, or run without attention-DP"
                )
            logger.warning(
                "KVWARM: attention-DP (dp_size=%d): dropping %d fake-fallback decode "
                "points; grid is real-KV only",
                self._bench_dp_size,
                len(fake_pts),
            )
            fake_pts = []
            # Eager warm-up replicas are executed but their results are discarded
            # (``_bench_save_current_point``): count only real points, as
            # ``_bench_build_grid`` does; it assigns the final IDs afterwards.
            self._bench_expected_points = sum(
                EAGER_WARMUP_REASON not in pt.sample_reasons
                for pt in other_pts + warmed_pts
            )
            if not warmed_pts:
                # The filter emptied the decode phase (e.g. a per-rank slot budget
                # below two requests): the phase was generated, so
                # ``_bench_build_grid`` did not record it as missing. Record it here
                # so the artifact cannot report a complete, usable run with no decode
                # measurements.
                missing = getattr(self, "_bench_missing_phases", None)
                if missing is None:
                    missing = self._bench_missing_phases = []
                if "decode" not in missing:
                    missing.append("decode")
                logger.warning(
                    "KVWARM: attention-DP warm-up plan covers no decode point; "
                    "decode phase recorded as missing"
                )
        self._bench_grid = deque(other_pts + warmed_pts + fake_pts)
        self._kvwarm_chain_ids: list = []
        self._kvwarm_chain_prompts: dict = {}
        self._kvwarm_borrowed_ids: set = set()
        self._kvwarm_stage_batch = None
        self._kvwarm_stage_point = None
        self._kvwarm_native_resume_ids = set()
        self._kvwarm_building = False
        self._kvwarm_stage_local = None
        self._kvwarm_round_seq = 0
        self._kvwarm_seq = 0
        logger.info(
            "KVWARM: prepared %d stage plans over %d decode points",
            len(plan),
            len(decode_pts),
        )

    # ------- Warmup state machine (intercepts before phase dispatch) -------

    @staticmethod
    def _kvwarm_admission_cap(manager) -> int | None:
        cap = getattr(manager, "max_admission_blocks_per_request", None)
        return cap if isinstance(cap, int) and cap > 0 else None

    def _kvwarm_circular_table_manager(self, manager) -> bool:
        """True for groups whose block table is a fixed-length circular buffer rather
        than a position-indexed table (GLM5-Next's k-pool tail: one block per request,
        excluded from prefix caching). Sliding-window / chunked-local groups are
        admission-capped too, but keep positional tables with null placeholders for
        expired positions, so they take the positional path.
        """
        spec = getattr(manager, "kv_cache_spec", None)
        if spec is None:
            # Newer vLLM: the group's manager class is the allocation policy. Its
            # CircularBufferManager has no admission cap, and a bounded-replay
            # window is also left out of prefix caching but stays positional.
            config = getattr(
                getattr(self, "kv_cache_manager", None), "kv_cache_config", None
            )
            group = _kv_manager_group(manager, config)
            manager_cls = getattr(group, "manager_cls", None)
            return (
                CircularBufferManager is not None
                and isinstance(manager_cls, type)
                and issubclass(manager_cls, CircularBufferManager)
            )
        if self._kvwarm_admission_cap(manager) is None:
            return False
        return getattr(spec, "participates_in_prefix_caching", True) is False

    def _kvwarm_ring_blocks(self, manager) -> int:
        """Blocks a circular table holds per request: its admission cap, or the one
        block that newer vLLM's CircularBufferManager claims."""
        return self._kvwarm_admission_cap(manager) or 1

    def _kvwarm_live_state_manager(self, manager) -> bool:
        """Recurrent-state groups served by live-state borrowing (hybrid live-state mode,
        random mode off).
        """
        # Keyed on the KV-cache spec like the eligibility gate ("Mamba" in the spec
        # name) and the random-state path (``kv_spec_is_state``), not on
        # manager class names, so a vLLM rename or subclass cannot silently route a
        # recurrent group to the positional path. The k-pool tail is not a recurrent
        # state table; it is served by the circular-table predicate.
        specs = self._kvwarm_manager_specs(manager)
        return (
            self._bench_hybrid_live_state
            and not self._bench_random_kda
            and any(_kv_spec_is_state(spec) for spec in specs)
        )

    def _kvwarm_random_state_manager(self, manager) -> bool:
        """Recurrent-state managers served by private random-state blocks. The
        manager's specs resolve through the same group binding (and predicate) that
        ``_kv_group_is_state`` uses, on either vLLM KV API."""
        return self._bench_random_kda and any(
            _kv_spec_is_state(spec) for spec in self._kvwarm_manager_specs(manager)
        )

    def _kvwarm_random_state_resolved(self) -> bool:
        """Every recurrent-state group maps to a manager the random-state path
        recognizes. Otherwise registration would share chain blocks positionally
        for an unmatched state manager, which random mode exists to prevent."""
        managers = getattr(
            getattr(getattr(self, "kv_cache_manager", None), "coordinator", None),
            "single_type_managers",
            (),
        )
        matched = sum(1 for m in managers if self._kvwarm_random_state_manager(m))
        return matched >= len(self._kvwarm_state_layer_groups())

    def _kvwarm_manager_specs(self, manager) -> list:
        config = getattr(
            getattr(self, "kv_cache_manager", None), "kv_cache_config", None
        )
        return _kv_manager_specs(manager, config)

    def _kvwarm_shadow_tail_blocks_for(self, ctx_len: int, headroom: int) -> int:
        """Private tail blocks one shadow at ``ctx_len`` takes across the KV-cache groups
        (the exact arithmetic of ``_kvwarm_register_shadow`` /
        ``_kvwarm_shadow_pool_shortfall``): the write positions ctx .. ctx+headroom
        minus the shared full prefix blocks; random-state groups their state-table span;
        admission-capped groups their whole (capped) table. The worst case
        (``_kvwarm_shadow_tail_blocks``) charges two blocks per group for any context;
        on a hybrid with many small groups that alone pushes the large rungs over the
        pool.
        """
        coordinator = getattr(
            getattr(self, "kv_cache_manager", None), "coordinator", None
        )
        managers = getattr(coordinator, "single_type_managers", ())
        if not managers:
            block_size = int(getattr(self.cache_config, "block_size", 16) or 16)
            return -(-(ctx_len + 1 + headroom) // block_size) - ctx_len // block_size
        need = 0
        for manager in managers:
            bs = int(
                getattr(
                    manager, "block_size", getattr(self.cache_config, "block_size", 16)
                )
            )
            if self._kvwarm_circular_table_manager(manager):
                # Fixed ring, whatever the mode.
                need += self._kvwarm_ring_blocks(manager)
                continue
            if self._kvwarm_random_state_manager(
                manager
            ) or self._kvwarm_live_state_manager(manager):
                first, end = recurrent_shadow_range(ctx_len, headroom, bs)
                need += end - first
                continue
            need += -(-(ctx_len + 1 + headroom) // bs) - ctx_len // bs
        return need

    def _kvwarm_shadow_tail_blocks(self, repeats: int) -> int:
        """Bound private attention tails and recurrent-state write positions."""
        coordinator = getattr(
            getattr(self, "kv_cache_manager", None), "coordinator", None
        )
        managers = getattr(coordinator, "single_type_managers", ())
        headroom = max(2, int(repeats))
        if not managers:
            block_size = int(getattr(self.cache_config, "block_size", 16) or 16)
            return 1 + -(-headroom // block_size)
        return sum(
            1
            + -(
                -(
                    headroom
                    + int(
                        self._kvwarm_random_state_manager(manager)
                        or (
                            self._kvwarm_live_state_manager(manager)
                            and not self._kvwarm_circular_table_manager(manager)
                        )
                    )
                )
                // manager.block_size
            )
            for manager in managers
        )

    def _kvwarm_plan_key(self, point) -> int | tuple[int, int, int]:
        if self._kvwarm_native:
            return (
                point.benchmark_id,
                point.batch_size,
                self._bench_decode_steady_kv_tokens(
                    point.batch_size, point.total_kv_read_tokens
                ),
            )
        return point.batch_size

    def _kvwarm_native_required_blocks(self, context_lengths: list[int]) -> int:
        """Native fleet peak, including admission and repeated steady writes.

        Each align-mode state group adds one block per stage: a prefill that
        ends on a hash boundary inside a Mamba block registers its own partial
        tail in that group's manager, and the first decode's admission check
        then asks the group for one block more than it allocates. The
        coordinator sums the asks over groups.
        """
        repeats = min(
            self._kvwarm_giant_repeats(),
            max(
                1,
                self._bench_capacity_limit("max_model_len") - 2 - max(context_lengths),
            ),
        )
        align_headroom = sum(
            _kv_manager_mamba_cache_mode(manager) == "align"
            for manager in self.kv_cache_manager.coordinator.single_type_managers
        )
        return align_headroom + sum(
            self._bench_blocks_per_req(
                context + 1 + repeats + self.num_lookahead_tokens,
                apply_admission_cap=True,
            )
            for context in context_lengths
        )

    def _kvwarm_native_pool_shortfall(self) -> int:
        """Check the remaining native allocation headroom before ranks agree."""
        manager = self.kv_cache_manager
        contexts = [
            len(self._kvwarm_chain_prompts[req_id]) for req_id in self._kvwarm_chain_ids
        ]
        resident = sum(
            not block.is_null
            for group in manager.coordinator.single_type_managers
            for req_id in self._kvwarm_chain_ids
            for block in group.req_to_blocks[req_id]
        )
        required = self._kvwarm_native_required_blocks(contexts)
        return max(0, required - resident - manager.block_pool.get_num_free_blocks())

    def _kvwarm_plan_covers(self, point) -> bool:
        """Plan-level coverage decision (independent of live chains): the shared
        source of truth for chain building and injection dispatch."""
        plan = getattr(self, "_kvwarm_plan", None)
        if not plan:
            return False
        depth = plan.get(self._kvwarm_plan_key(point), 0)
        if not depth:
            return False
        if self._kvwarm_native:
            return True
        ctxs = self._bench_decode_context_lengths(
            point.total_kv_read_tokens, point.batch_size
        )
        need = self._kvwarm_point_need()
        return max(max(1, c - 1) for c in ctxs) + need <= depth

    def _kvwarm_step_busy(self) -> bool:
        """DECODE_SWEEP phase: chain-fleet build/park/turnover. True = hand this
        step back to the real scheduler.

        Under attention-DP every idle step runs one stage round
        (``_kvwarm_stage_round``): each rank reports whether it is still
        building, and the group settles the rung in the same step on every
        rank, so the rung's first point is injected on the same step
        everywhere and no rank ever blocks in the point's READY barrier while
        a peer still runs a collective.

        Chains shed while their last step is still in flight leave their
        blocks behind the deferred-free fence; every shed branch then yields
        the step (an idle pass for the real scheduler) until the in-flight
        output has drained them, so nothing draws from a pool that is still
        owed those blocks.

        The soft timeout is read from the local clock, so two ranks can
        evaluate the same step on opposite sides of the deadline: one starts
        the next build while the other heads for the timeout boundary and
        waits there for a peer that is building, and the group aborts on the
        protocol timeout. The window is the ranks' skew on that one step;
        closing it takes a group decision before every build, which this
        code does not make."""
        if not getattr(self, "_kvwarm_plan", None):
            return False
        if self._bench_active_req_ids or self._bench_current_point is not None:
            return False
        if self._kvwarm_building:
            if self._bench_soft_timeout_elapsed() or getattr(
                self, "_bench_stop_requested", False
            ):
                # Soft timeout mid-build: never finish this fleet. Close the
                # stage as failed so the group leaves the rung the same way.
                closed = self._kvwarm_stage_outcome(False, {"soft_timeout": True})
            else:
                closed = self._kvwarm_monitor_build()
            if self._bench_synchronizer is None:
                # dp=1: the build's steps, and the step that closes it, stay
                # idle steps for the real scheduler, as before.
                return closed
        if self._bench_synchronizer is not None and self._kvwarm_stage_round():
            return True
        grid = self._bench_grid
        nxt = grid[0] if grid and grid[0].point_type == "decode" else None
        if nxt is None:
            self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        if self._bench_soft_timeout_elapsed() or getattr(
            self, "_bench_stop_requested", False
        ):
            # Soft timeout: never build another fleet. Release the chains and
            # let the decode step reach the coordinated timeout boundary.
            if self._kvwarm_chain_ids:
                self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        if not self._kvwarm_plan_covers(nxt):
            # Fake-fallback points need the whole pool: release the chains back
            # to the pool first, then let fake injection proceed.
            if self._kvwarm_chain_ids:
                self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        new_native_point = self._kvwarm_native and (
            not self._kvwarm_chain_ids
            or self._kvwarm_stage_point is None
            or self._kvwarm_plan_key(self._kvwarm_stage_point)
            != self._kvwarm_plan_key(nxt)
        )
        if self._kvwarm_stage_batch != nxt.batch_size or new_native_point:
            self._kvwarm_shed_chains()
            if self._bench_frees_pending():
                return True  # the next fleet would draw from blocks still fenced
            if self._kvwarm_native:
                self._kvwarm_start_stage(
                    nxt.batch_size,
                    self._kvwarm_plan[self._kvwarm_plan_key(nxt)],
                    point=nxt,
                )
            else:
                self._kvwarm_start_stage(
                    nxt.batch_size, self._kvwarm_plan[nxt.batch_size]
                )
            return True
        return False

    def _kvwarm_start_stage(
        self, batch: int, depth: int, *, point: BenchmarkPoint | None = None
    ) -> None:
        """Launch real prefills, at each admission context for finite windows."""
        depths = [depth] * batch
        if self._kvwarm_native:
            if point is None:
                raise ValueError("native KV warm-up requires an exact benchmark point")
            depths = [
                max(1, context - 1)
                for context in self._bench_decode_context_lengths(
                    point.total_kv_read_tokens, batch
                )
            ]
        self._kvwarm_stage_point = point
        t0 = time.monotonic()
        for i, request_depth in enumerate(depths):
            tokens = self._kvwarm_chain_token_ids(i, request_depth)
            req_id = f"__kvwarm_chain_{self._kvwarm_seq}"
            self._kvwarm_seq += 1
            req = Request(
                request_id=req_id,
                prompt_token_ids=tokens,
                sampling_params=SamplingParams(max_tokens=100_000, ignore_eos=True),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                # Only shared-prefix stages reuse salts across generations.
                # Native points own all writable blocks, including partial tails.
                cache_salt=(
                    f"__kvwarm_native_{self._fpm_dp_rank}_{req_id}"
                    if self._kvwarm_native
                    else f"__kvwarm_{self._fpm_dp_rank}_{i}"
                ),
            )
            self.add_request(req)
            self._kvwarm_chain_ids.append(req_id)
            self._kvwarm_chain_prompts[req_id] = tokens
        self._kvwarm_stage_batch = batch
        self._kvwarm_building = True
        self._kvwarm_stage_t0 = t0
        logger.info("KVWARM: stage build batch=%d depth=%d", batch, depth)

    def _kvwarm_monitor_build(self) -> bool:
        """Track chain prefills for the active stage; True while building."""
        pending = False
        vanished = []
        for req_id in self._kvwarm_chain_ids:
            req = self.requests.get(req_id)
            if req is None:
                # Length-stop / exception reclaim: drop the chain and degrade
                # (points that lose coverage fall back to fake) -- not fatal.
                logger.warning(
                    "KVWARM: chain %s vanished during build; degrading", req_id
                )
                vanished.append(req_id)
                continue
            target = len(self._kvwarm_chain_prompts[req_id])
            if self._kvwarm_native and req.num_computed_tokens > target:
                return self._kvwarm_stage_outcome(False, {"context_overshoot": req_id})
            if req.num_computed_tokens >= target:
                running = self.running  # type: ignore[has-type]
                if any(r.request_id == req_id for r in running):
                    # Park: leave the scheduler's view; blocks and requests
                    # stay resident.
                    self.running = [r for r in running if r.request_id != req_id]
                if getattr(req, "num_output_placeholders", 0) > 0:
                    # Async scheduling advances num_computed_tokens when a step is
                    # scheduled, not when its output lands. Parking stops new steps;
                    # the stage is ready only once every parked chain's in-flight
                    # tokens drained, so no shadow reads KV still being written.
                    pending = True
            else:
                pending = True
        if vanished:
            # A partially built fleet cannot serve its stage: surviving chains
            # would only pin KV that the next stage or fake injection needs. Fail
            # the whole stage and release the survivors. The points the stage
            # served lose real-KV coverage: every point of the batch rung for
            # shared chains, the one point for native prefills. Outside
            # attention-DP they take the fake-injection fallback; under
            # attention-DP they are skipped, because fake injection is not
            # rank-consistent.
            logger.warning(
                "KVWARM: %d chain(s) of stage batch=%s vanished during the "
                "build; failing the stage, its points fall back to fake injection "
                "(skipped under attention-DP)",
                len(vanished),
                self._kvwarm_stage_batch,
            )
            return self._kvwarm_stage_outcome(False, {"vanished": len(vanished)})
        if pending:
            return True
        if self._kvwarm_native:
            shortfall = self._kvwarm_native_pool_shortfall()
            if shortfall:
                return self._kvwarm_stage_outcome(False, {"pool_shortfall": shortfall})
        elif self._bench_synchronizer is not None:
            # Under attention-DP the rung's verdict is shared, so the pool
            # check injection repeats per point runs here for the whole rung
            # first: a rank skipping one point on its own would fork the
            # group. The per-point check stays as the last line of defence.
            shortfall = self._kvwarm_stage_shadow_shortfall(self._kvwarm_stage_batch)
            if shortfall:
                logger.warning(
                    "KVWARM: pool short of %d block(s) for the shadows of stage "
                    "batch=%s; failing the stage for the group",
                    shortfall,
                    self._kvwarm_stage_batch,
                )
                return self._kvwarm_stage_outcome(False, {"pool_shortfall": shortfall})
        secs = time.monotonic() - getattr(self, "_kvwarm_stage_t0", time.monotonic())
        return self._kvwarm_stage_outcome(
            True,
            {
                "depth": max(
                    (len(v) for v in self._kvwarm_chain_prompts.values()),
                    default=0,
                ),
                "build_seconds": round(secs, 3),
            },
        )

    def _kvwarm_stage_outcome(self, ok: bool, detail: dict) -> bool:
        """Close the build of the active stage with its local outcome.

        A failed build releases its chains at once (a partial or unusable
        fleet only pins KV). Without a synchronizer the outcome is final and
        settles here; under attention-DP it waits in ``_kvwarm_stage_local``
        for the round in which every rank reports done
        (``_kvwarm_stage_round``). True either way: the step is idle.
        """
        batch = self._kvwarm_stage_batch
        if self._kvwarm_native and self._kvwarm_stage_point is not None:
            detail = {
                "benchmark_id": self._kvwarm_stage_point.benchmark_id,
                "total_kv_read_tokens": self._kvwarm_stage_point.total_kv_read_tokens,
                **detail,
            }
        self._kvwarm_building = False
        if not ok:
            self._kvwarm_shed_chains()
        if self._bench_synchronizer is None:
            self._kvwarm_stage_settle(batch, ok, detail)
            return True
        self._kvwarm_stage_local = (batch, ok, detail)
        return True

    def _kvwarm_stage_round(self) -> bool:
        """One stage round per idle step: exchange this rank's stage status
        with the group and apply the group's view.

        True when the stage machinery owns this step (a build chunk for the
        real scheduler, or an idle step while peers finish or the rung is
        settled); False when nothing is pending and the shared-state decisions
        of ``_kvwarm_step_busy`` may run. Every rank runs the round at the
        same point of the same step and blocks in it, so the group view
        arrives in the same step everywhere and the rung's first point is
        injected on the same step by every rank; no rank waits here while a
        peer is inside a forward pass. Attention-DP only: without a
        synchronizer the local outcome settled in ``_kvwarm_stage_outcome``."""
        local = self._kvwarm_stage_local
        synchronizer = self._bench_synchronizer
        if synchronizer is None:
            raise RuntimeError("attention-DP warm-up round without a synchronizer")
        if local is not None:
            batch, ok, _ = local
            phase = "done"
        else:
            batch = self._kvwarm_stage_batch
            ok = None
            phase = "building" if self._kvwarm_building else "none"
        self._kvwarm_round_seq += 1
        view = synchronizer.stage_round(self._kvwarm_round_seq, batch, phase, ok)
        if not view.all_done:
            return phase != "none"
        if local is None:
            raise RuntimeError(
                "attention-DP warm-up round settled a stage this rank never closed"
            )
        verdict = view.ok
        if not isinstance(verdict, bool):
            raise RuntimeError(
                "attention-DP warm-up round settled a stage without a verdict"
            )
        batch, _, detail = local
        self._kvwarm_stage_local = None
        logger.info(
            "KVWARM: stage batch=%s settled by the group (ok=%s) at round %d",
            batch,
            verdict,
            self._kvwarm_round_seq,
        )
        if not verdict:
            detail = {**detail, "group_fallback": True}
            self._kvwarm_shed_chains()
        self._kvwarm_stage_settle(batch, verdict, detail)
        return True

    def _kvwarm_stage_settle(self, batch: int | None, ok: bool, detail: dict) -> None:
        """Record the final outcome of a stage. A failed stage has its plan
        depth zeroed, so the points it served lose coverage
        (``_kvwarm_plan_covers`` reads the plan): the whole batch rung for
        shared chains, the one point for native prefills. Outside attention-DP
        they take the fake-injection fallback; under attention-DP they are
        skipped, because fake injection is not rank-consistent."""
        meta = self._kvwarm_meta_init()
        if ok:
            meta["stages"].append({"batch": batch, **detail})
            logger.info(
                "KVWARM: stage ready batch=%s (%.1fs)",
                batch,
                detail.get("build_seconds", 0.0),
            )
            return
        if self._kvwarm_native and self._kvwarm_stage_point is not None:
            self._kvwarm_plan[self._kvwarm_plan_key(self._kvwarm_stage_point)] = 0
        elif batch is not None:
            self._kvwarm_plan[batch] = 0
        meta["stages"].append({"batch": batch, "failed": True, **detail})
        logger.warning(
            "KVWARM: stage batch=%s failed (%s); its points fall back to fake "
            "injection (skipped under attention-DP)",
            batch,
            detail,
        )

    def _kvwarm_stage_shadow_shortfall(self, batch: int | None) -> int:
        """Free blocks the pool lacks for the shadows of the most demanding
        point this stage will serve, with its chains parked (0 when every
        point fits). Same per-point arithmetic as ``_kvwarm_inject_borrowed``
        (``_kvwarm_shadow_pool_shortfall``), with the full repeat count as
        headroom, so it bounds what injection will ask for."""
        headroom = self._kvwarm_giant_repeats()
        worst = 0
        for point in self._bench_grid:
            if (
                point.point_type != "decode"
                or point.batch_size != batch
                or not self._kvwarm_plan_covers(point)
            ):
                continue
            ctxs = self._bench_decode_context_lengths(
                point.total_kv_read_tokens, point.batch_size
            )
            injected = [max(1, ctx - 1) for ctx in ctxs]
            worst = max(worst, self._kvwarm_shadow_pool_shortfall(injected, headroom))
        return worst

    def _kvwarm_shed_chains(self) -> None:
        """Retire every chain, parked or still building, and return its blocks.

        A parked chain is still RUNNING (only removed from ``self.running``);
        a building one sits in the waiting or running queue mid chunked
        prefill. The scheduler's abort path handles both, and blocks a step
        may still write stay behind the deferred-free fence (callers wait on
        ``_bench_frees_pending`` before drawing from the pool).
        """
        self._bench_finish_requests(list(getattr(self, "_kvwarm_chain_ids", [])))
        self._kvwarm_chain_ids = []
        self._kvwarm_chain_prompts = {}
        self._kvwarm_stage_batch = None
        self._kvwarm_building = False
        # Preserve the exact point until its local/group outcome settles:
        # failed native stages retire only that point's plan entry.

    # ------- Shadow injection: borrow chain blocks, original two-step flow -------

    def _kvwarm_point_need(self) -> int:
        """Chain depth a real-KV decode point needs beyond its injected
        context: the admission write at ``injected`` plus one steady write per
        repeated step, i.e. ``1 + repeats``. Every real-KV point runs the
        repeat count of steady steps whatever its size
        (``_bench_step_decode``), and ``_kvwarm_register_shadow`` checks the
        chain blocks against the same ``injected + 1 + headroom`` span, so
        this is the single figure both the plan margin and coverage use."""
        return 1 + self._kvwarm_giant_repeats()

    def _kvwarm_covers(self, point, injected_lengths) -> bool:
        """Whether the parked chains can serve every request of ``point``."""
        if not getattr(self, "_kvwarm_plan", None):
            return False
        if self._kvwarm_building or self._kvwarm_stage_batch is None:
            return False
        chains = self._kvwarm_chain_ids
        if len(chains) < point.batch_size:
            return False
        if self._kvwarm_native:
            return (
                self._kvwarm_stage_point is not None
                and self._kvwarm_plan_key(self._kvwarm_stage_point)
                == self._kvwarm_plan_key(point)
                and all(
                    (request := self.requests.get(chains[i])) is not None
                    and request.num_computed_tokens == injected
                    and request.num_output_placeholders == 0
                    and len(self._kvwarm_chain_prompts[chains[i]]) == injected
                    for i, injected in enumerate(injected_lengths)
                )
            )
        need = self._kvwarm_point_need()
        return all(
            injected + need <= len(self._kvwarm_chain_prompts[chains[i]])
            for i, injected in enumerate(injected_lengths)
        )

    def _kvwarm_register_shadow(
        self, req_id: str, chain_id: str, ctx_len: int, headroom: int
    ) -> tuple[tuple[list[int], ...], list[int]]:
        """Register a measurement shadow with the KV-cache managers.

        The shadow shares the chain's full prefix blocks (reference-counted,
        never written) and owns private tail blocks for every position it
        writes (the admission token plus ``headroom`` steady steps). The tail
        is a copy-on-write fork of the chain's blocks when the manager offers
        CoW; otherwise it is zero-filled (the few sub-block slots below
        ``ctx_len`` then read zeros -- measurement-local, timing-neutral).
        With random KDA enabled, recurrent groups use private sparse state
        tables instead of chain blocks. The GPU worker initializes those slots
        after zeroing, before executing admission.
        Returns the shadow's block table per group and the block ids to zero.

        Registration is all-or-nothing across KV-cache groups. Every group's
        geometry is checked and its private tail taken from the pool before
        any chain block is referenced or any table written, so a chain too
        shallow for a later group or a pool that cannot supply its tail
        unwinds to a shadow that holds nothing: the tails already taken go
        back to the pool (``free_blocks`` drops the single reference
        ``get_new_blocks`` gave them) and no group is left with a
        half-registered shadow or an over-referenced chain prefix.

        Everything here runs in the untimed admission window; the measured
        steady steps allocate nothing.
        """
        manager = self.kv_cache_manager
        block_pool = manager.block_pool
        managers = manager.coordinator.single_type_managers
        staged: list[tuple[Any, int, list, list, list]] = []
        try:
            for mgr in managers:
                bs = int(
                    getattr(
                        mgr, "block_size", getattr(self.cache_config, "block_size", 16)
                    )
                )
                if self._kvwarm_random_state_manager(mgr):
                    # Recurrent state at a deep chain position cannot be
                    # truncated to this point's context. Allocate private
                    # states instead; the worker initializes their values.
                    # TODO: Support real KDA by checkpointing recurrent and
                    # conv state at each admission prefix (measured context
                    # minus one), then copying into private slots after native
                    # zeroing and outside timed steps. Advance warmup contexts
                    # in ascending order and bound snapshot residency; validate
                    # against normal prefill/decode and preserve source state.
                    first, end = recurrent_shadow_range(ctx_len, headroom, bs)
                    fresh = block_pool.get_new_blocks(end - first)
                    staged.append(
                        (mgr, first, [block_pool.null_block] * first, [], fresh)
                    )
                    continue
                n_shared = ctx_len // bs
                n_total = -(-(ctx_len + 1 + headroom) // bs)
                chain_blocks = list(mgr.req_to_blocks[chain_id])
                is_circular = self._kvwarm_circular_table_manager(mgr) and len(
                    chain_blocks
                ) <= self._kvwarm_ring_blocks(mgr)
                # A circular table (k-pool tail) is a fixed ring, never a positional
                # state table: it keeps its own geometry even when live-state mode is on
                # (the manager matches both predicates).
                is_live_state = (
                    not is_circular
                    and self._kvwarm_live_state_manager(mgr)
                    and bool(chain_blocks)
                )
                if is_live_state:
                    # Recurrent state is read at ceil(ctx/bs)-1 and written at the
                    # admission and steady positions (``recurrent_shadow_range``); at an
                    # exact block boundary the read slot is the last SHARED entry, which
                    # may be a pruned/null checkpoint. Fork the whole read/write span
                    # privately.
                    n_shared, n_total = recurrent_shadow_range(ctx_len, headroom, bs)
                if is_circular:
                    # Circular fixed-length table (k-pool tail): the chain holds ``cap``
                    # blocks whatever its depth and the runner's table for the group has
                    # ``cap`` columns, so the shadow shares nothing and forks the
                    # chain's block(s) instead of walking positional indices.
                    n_shared = 0
                    n_total = len(chain_blocks)
                    tail_src = list(chain_blocks)
                else:
                    if n_total > len(chain_blocks):
                        raise RuntimeError(
                            f"KVWARM: chain {chain_id} too shallow for shadow {req_id}: "
                            f"needs {n_total} blocks, has {len(chain_blocks)}"
                        )
                    tail_src = chain_blocks[n_shared:n_total]
                if is_live_state:
                    # Live-state mode for recurrent groups: the state has no
                    # per-position history and the only valid state a chain holds is in
                    # its LIVE (last) block. Entries below it are align-mode retention
                    # checkpoints that may already be evicted and recycled; a shadow at
                    # ctx << chain depth forked from chain_blocks[ctx // bs] copies a
                    # stale block, its hidden state degenerates and MoE routing
                    # collapses (2-3x too-fast decode steps measured on GLM-5.3-Flash).
                    # Fork the private span from the live block instead: a valid,
                    # deeper-context state.
                    tail_src = [chain_blocks[-1]] * len(tail_src)
                fresh = block_pool.get_new_blocks(len(tail_src))
                staged.append((mgr, n_shared, chain_blocks[:n_shared], tail_src, fresh))
        except Exception:
            for _, _, _, _, fresh in staged:
                block_pool.free_blocks(fresh)
            raise
        table: list[list[int]] = []
        zero_ids: list[int] = []
        for mgr, n_shared, shared, tail_src, fresh in staged:
            random_state = self._kvwarm_random_state_manager(mgr)
            if not random_state:
                block_pool.touch(shared)
            apply_cow = getattr(mgr, "_apply_cow", None)
            if not random_state and callable(apply_cow):
                # Production redirects a *prefix-cache hit* to a CoW block, so
                # the source carries the request's hit-ref and the retained
                # release after the copy consumes exactly that ref. Give the
                # chain's tail blocks the same hit-ref here, otherwise the
                # release drops the chain's own reference (1 -> 0) and the
                # chain keeps pointing at a recycled block.
                block_pool.touch(tail_src)
                mgr.req_to_blocks[req_id] = shared + tail_src
                for offset, (src, dst) in enumerate(zip(tail_src, fresh)):
                    apply_cow(req_id, n_shared + offset, src, dst)
            else:
                mgr.req_to_blocks[req_id] = shared + fresh
                zero_ids.extend(b.block_id for b in fresh)
            cached = getattr(mgr, "num_cached_block", None)
            if isinstance(cached, dict):
                # The shared prefix is already hashed by the chain; only the
                # shadow-owned (salted) tail may be cached under its own hash.
                cached[req_id] = n_shared
            table.append([b.block_id for b in mgr.req_to_blocks[req_id]])
        return tuple(table), zero_ids

    def _kvwarm_shadow_pool_shortfall(self, context_lengths, headroom: int) -> int:
        """Free blocks the pool lacks for the private tails of these shadows
        (0 when they fit). Uses the per-context reserve of
        ``_kvwarm_shadow_tail_blocks_for`` so planning, this check and the
        allocation in ``_kvwarm_register_shadow`` agree."""
        manager = self.kv_cache_manager
        free_fn = getattr(manager.block_pool, "get_num_free_blocks", None)
        if not callable(free_fn):
            return 0
        need = sum(
            self._kvwarm_shadow_tail_blocks_for(ctx_len, headroom)
            for ctx_len in context_lengths
        )
        return max(0, need - int(free_fn()))

    def _kvwarm_take_cow_copies(self) -> list:
        """Drain the copy-on-write forks queued by shadow registration and
        release their retention references at once; returns the copies.

        vLLM retains both endpoints of a pending copy until the step that
        runs it has been processed, so a same-step free cannot recycle them.
        A shadow's endpoints are held for longer than that anyway: the source
        is a chain block the parked chain owns until the point's cleanup
        sheds it, and the destination sits in the shadow's own block table
        until the shadow is finished, both in the untimed window after the
        steady steps. Releasing the retentions here, instead of through the
        parent's deferred-free fence, keeps that release out of the admission
        step's ``update_from_output``, which under ``defer_block_free`` falls
        inside the steady step's measured inter-update window. Managers
        without copy-on-write have nothing to drain.
        """
        take_copies = getattr(self.kv_cache_manager, "take_kv_cache_block_copies", None)
        if not callable(take_copies):
            return []
        copies, retained = take_copies()
        if retained:
            self.kv_cache_manager.block_pool.free_blocks(retained)
        return copies

    def _kvwarm_inject_borrowed(self, context_lengths) -> "SchedulerOutput":
        """Real-content counterpart of _bench_inject_fake_decode: the prompt is
        the chain's real token prefix; the block table shares the chain's
        prefix blocks and owns a private tail for the write positions (see
        ``_kvwarm_register_shadow``). Registration happens here, in the
        untimed admission window."""
        new_reqs_data: list = []
        num_scheduled_tokens: dict = {}
        zero_ids: list[int] = []
        # Steady steps this point will run (the repeat count, clipped only at
        # the model length): the shadow writes positions ctx .. ctx+headroom,
        # which is exactly what ``_kvwarm_point_need`` (1 + repeats) and the
        # plan margin reserve.
        headroom = max(1, int(getattr(self, "_bench_extra_steps_left", 1)))
        shortfall = self._kvwarm_shadow_pool_shortfall(context_lengths, headroom)
        if shortfall > 0:
            # Not enough free blocks for the private tails: register nothing
            # and hand back an empty step; the caller's injection-shortfall
            # path skips the point (explicit points still fail loudly there).
            # Under attention-DP the stage check (``_kvwarm_monitor_build``)
            # has already covered the rung, so this is the last line of
            # defence rather than the decision point.
            logger.warning(
                "KVWARM: pool short of %d block(s) for %d shadow tail(s); "
                "skipping point instead of over-referencing the chains",
                shortfall,
                len(context_lengths),
            )
            context_lengths = []
        try:
            for index, ctx_len in enumerate(context_lengths):
                chain_id = self._kvwarm_chain_ids[index]
                chain_req = self.requests[chain_id]
                chain_tokens = self._kvwarm_chain_prompts[chain_id]
                req_id = f"{RANDOM_KDA_REQUEST_PREFIX if self._bench_random_kda else '__bench_'}{self._bench_seq}"
                self._bench_seq += 1
                block_ids, req_zero_ids = self._kvwarm_register_shadow(
                    req_id, chain_id, ctx_len, headroom
                )
                zero_ids.extend(req_zero_ids)
                prompt = list(chain_tokens[: ctx_len + 1])
                req = Request(
                    request_id=req_id,
                    prompt_token_ids=prompt,
                    # ignore_eos: a sampled EOS would route the shadow through the
                    # normal stop path, freeing chain blocks it never owned.
                    sampling_params=SamplingParams(max_tokens=100_000, ignore_eos=True),
                    pooling_params=None,
                    block_hasher=self._bench_block_hasher,
                    cache_salt=req_id,
                )
                req.num_computed_tokens = ctx_len
                req.status = RequestStatus.RUNNING
                self.requests[req_id] = req
                self.running.append(req)  # type: ignore[has-type]
                self._bench_active_req_ids.add(req_id)
                self._kvwarm_borrowed_ids.add(req_id)
                new_reqs_data.append(
                    NewRequestData(
                        req_id=req_id,
                        prompt_token_ids=prompt,
                        mm_features=[],
                        sampling_params=req.sampling_params,
                        pooling_params=None,
                        block_ids=block_ids,
                        num_computed_tokens=ctx_len,
                        lora_request=None,
                        prefill_token_ids=req._all_token_ids,
                    )
                )
                num_scheduled_tokens[req_id] = 1
                del chain_req  # blocks only; never mutate the chain request itself
        except Exception:
            # Shadows registered before the failure queued forks that will
            # never reach the worker; drop them now so their retentions do
            # not outlive the shadows the abort path is about to finish (a
            # block left referenced fails the prefix-cache reset).
            self._kvwarm_take_cow_copies()
            raise
        self._bench_record_prompt_evidence(
            [request.prompt_token_ids for request in new_reqs_data]
        )
        output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=len(new_reqs_data),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=zero_ids or None,
        )
        copies = self._kvwarm_take_cow_copies()
        if copies:
            # The forks of the chain tails run with this admission step.
            output.kv_cache_block_copies = copies
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(
                output
            )
        return output

    def _kvwarm_resume_native(self) -> SchedulerOutput | None:
        """Continue the prefills themselves; their private window state is exact."""
        req_ids = self._kvwarm_chain_ids
        # The stage prompts are this point's injected input. The admission
        # token is a sampled continuation, which prompt evidence never covers.
        self._bench_record_prompt_evidence(
            [self._kvwarm_chain_prompts[req_id] for req_id in req_ids]
        )
        self._kvwarm_native_active = True
        self._kvwarm_native_resume_ids = set(req_ids)
        self._bench_active_req_ids.update(req_ids)
        self.running.extend(self.requests[req_id] for req_id in req_ids)
        self._kvwarm_chain_ids = []
        self._kvwarm_chain_prompts = {}
        return self._bench_make_steady_step()

    def _bench_make_steady_step(self) -> SchedulerOutput | None:
        """One production-shaped decode step for the injected requests.

        A decode point's first step admits its requests as brand-new
        (``scheduled_new_reqs``: full prompt arrays, first-touch bookkeeping)
        -- a shape that production decode traffic never has after its prefill.
        The step built here goes out through ``scheduled_cached_reqs`` exactly
        like a real decode iteration: a per-request delta instead of the full
        token arrays. Only this step's FPM is recorded.

        Mirrors the parent scheduler's running-request branch
        (vllm/v1/core/sched/scheduler.py); ``delay_cache_blocks=True`` matches
        the admission injection and skips the allocation-time prefix-cache
        commit (the async scheduler still caches blocks on output updates --
        isolation is guaranteed by the per-request cache salts and the
        post-benchmark ``reset_prefix_cache``).
        """
        allocation = self._bench_allocate_steady_step()
        if allocation is None:
            return None
        return self._bench_steady_step_output(*allocation)

    def _bench_allocate_steady_step(
        self, *, power_window: bool = False
    ) -> tuple[list[Request], dict[str, Any]] | None:
        """Slots for one steady decode step, or None when they do not fit.

        Kept apart from ``_bench_steady_step_output`` so the power window can
        allocate before its group round and build the step only once the
        group goes ahead.
        """
        reqs = [
            request
            for request in self.running
            if request.request_id in self._bench_active_req_ids
            and not request.is_finished()
        ]
        if not reqs:
            return None
        kvwarm_borrowed: set[str] = getattr(self, "_kvwarm_borrowed_ids", set())
        new_blocks: dict[str, Any] = {}
        try:
            for request in reqs:
                if request.request_id in kvwarm_borrowed and not power_window:
                    # KVWARM shadow: blocks borrowed from a parked chain; depth headroom
                    # already covers the steady write -- zero allocation. A power
                    # window outgrows that headroom, so there the shadow extends its
                    # own table like any request (see _bench_power_decode_step).
                    new_blocks[request.request_id] = None
                    continue
                blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    1,
                    num_lookahead_tokens=getattr(self, "num_lookahead_tokens", 0),
                    delay_cache_blocks=True,
                )
                if blocks is None:
                    if self._kvwarm_native_active and not power_window:
                        # The stage already proved fleet headroom on every rank.
                        # The power window's extra steps were never planned:
                        # its caller reports the failure to the group instead.
                        # A partial allocation cannot be retried safely or skipped
                        # on one rank while peers execute a collective.
                        raise RuntimeError(
                            "native KV warm-up allocation failed after stage readiness"
                        )
                    if self._kvwarm_native:
                        self._kvwarm_take_cow_copies()
                    return None
                new_blocks[request.request_id] = blocks
        except Exception:
            if self._kvwarm_native:
                self._kvwarm_take_cow_copies()
            raise
        return reqs, new_blocks

    def _bench_steady_step_output(
        self, reqs: list[Request], new_blocks: dict[str, Any]
    ) -> SchedulerOutput:
        native_resumes = self._kvwarm_native_resume_ids or set()
        resumed: set[str] = set()
        v1_resume_fields: dict[str, Any] = {}
        if _HAS_V1_RESUME_FIELDS:
            # V1 dropped parked requests from its persistent batch. Restore their
            # full native tables and sampled token history. V2 retains the table
            # until finish and only accepts appended block deltas.
            if native_resumes and not self.use_v2_model_runner:
                resumed = native_resumes
            v1_resume_fields = {
                "resumed_req_ids": resumed,
                "all_token_ids": {
                    request.request_id: request.all_token_ids.copy()
                    for request in reqs
                    if request.request_id in native_resumes
                },
            }
        cached = CachedRequestData(
            req_ids=[request.request_id for request in reqs],
            new_token_ids=[],
            new_block_ids=[
                (
                    self.kv_cache_manager.get_block_ids(request.request_id)
                    if request.request_id in resumed
                    else new_blocks[request.request_id].get_block_ids(allow_none=True)
                    if new_blocks[request.request_id] is not None
                    else None
                )
                for request in reqs
            ],
            num_computed_tokens=[request.num_computed_tokens for request in reqs],
            num_output_tokens=[
                max(1, request.num_output_tokens + request.num_output_placeholders)
                for request in reqs
            ],
            **v1_resume_fields,
        )
        output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached,
            num_scheduled_tokens={request.request_id: 1 for request in reqs},
            total_num_scheduled_tokens=len(reqs),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=(
                (self.kv_cache_manager.take_new_block_ids() or None)
                if getattr(self, "needs_kv_cache_zeroing", False)
                else None
            ),
        )
        if self._kvwarm_native:
            copies, retained = self.kv_cache_manager.take_kv_cache_block_copies()
            if copies:
                self._free_cow_retained_blocks(retained, self.sched_step_seq + 1)
                output.kv_cache_block_copies = copies
        self._kvwarm_native_resume_ids = set()
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(
                output
            )
        return output

    def _bench_step_decode(self) -> SchedulerOutput | None:
        if self._bench_drain_if_pending():
            pass  # fall through to inject next point

        elif self._bench_active_req_ids:
            if (
                getattr(self, "_bench_extra_steps_left", 0) > 0
                and not self._bench_point_result_timed_out()
            ):
                # The steady step deliberately does NOT re-arm the READY/GO
                # barrier: production decode steps have no per-step barrier
                # either (ranks stay aligned through the collectives), and a
                # ZMQ round between the admission and steady updates would be
                # counted into the steady step's inter-update wall_time under
                # synchronous scheduling. Group agreement on the point is
                # still enforced at collect_result.
                steady = self._bench_make_steady_step()
                if steady is not None:
                    self._bench_extra_steps_left -= 1
                    return steady
                # Defensive: feasibility reserved ctx+1 slots per request, so
                # this should be unreachable. Wait out the point deadline; the
                # admission-only FPM then fails shape validation and the point
                # is skipped through the normal group-synchronized save path.
                return None
            if len(self._bench_current_fpms) < getattr(self, "_bench_expected_fpms", 1):
                if not self._bench_point_result_timed_out():
                    return None
            if self._bench_power_window_pending():
                output = self._bench_power_window_step()
                if output is not None or self._bench_power_window_pending():
                    return output
                # The window closed in this pass. After a repeat deadline it
                # can close with that repeat in flight: retire the point's
                # requests now so no late output is recorded as its sample.
            self._bench_save_current_point()
            self._bench_cleanup_requests()
            if self._bench_transition_to_timeout_done():
                return None
            self._bench_drain_pending = True
            return None

        if self._bench_frees_pending():
            # The previous point's blocks are still fenced by an in-flight
            # step; injecting now would find the pool short of them.
            return None
        if self._bench_stop_at_timeout_boundary("decode"):
            return None

        point = self._bench_pop_next("decode")
        if point is None:
            self._bench_phase = _BenchPhase.DONE
            return None

        context_lengths = self._bench_decode_context_lengths(
            point.total_kv_read_tokens, point.batch_size
        )
        # Steady-state measurement: admit the requests one token short so the
        # SECOND step -- a production-shaped decode step -- reads the point's
        # context. A request must keep at least one computed token, so ctx=1
        # entries are clamped; the point is then recorded at the coordinate
        # the steady step actually measures.
        injected_lengths = [max(1, ctx - 1) for ctx in context_lengths]
        self._bench_admission_kv_tokens = sum(injected_lengths)
        steady_kv_tokens = self._bench_admission_kv_tokens + point.batch_size
        if steady_kv_tokens != point.total_kv_read_tokens:
            point = replace(
                point,
                total_kv_read_tokens=steady_kv_tokens,
                sample_reasons=[*point.sample_reasons, "context_clamped"],
            )
        kvwarm_real = self._kvwarm_covers(point, injected_lengths)
        if (
            not kvwarm_real
            and self._kvwarm_flag_on()
            and getattr(self, "_bench_dp_size", 1) > 1
            and self._kvwarm_warm_eligible()
        ):
            # Attention-DP grids are real-KV only (``_kvwarm_prepare``); a point reaches
            # here without coverage only when its rung's stage failed afterwards (group
            # verdict, so every rank sees the same point). Fake injection is not
            # rank-consistent, so record a skip instead -- explicit points raise in the
            # skip path.
            logger.warning(
                "KVWARM: attention-DP point without real-KV coverage (stage failed): "
                "skipping %s",
                point,
            )
            self._bench_skip_point(point, "stage_failed_under_attention_dp")
            self._bench_current_point = None
            self._bench_extra_steps_left = 0
            return None
        if self._kvwarm_flag_on():
            meta = self._kvwarm_meta_init()
            stamp: str | None
            if kvwarm_real:
                meta["points_real_kv"] += 1
                stamp = "kvwarm_real_kv"
            elif meta.get("warm_eligible") is False:
                # The gate rejected the whole configuration, so every point uses
                # synthetic KV and none fell back: no real-KV attempt existed. The
                # row regime reads skip:<reason> (``_kvwarm_seed_regime``); the
                # reason says why, for example dense_model_content_insensitive
                # (synthetic KV is correct by construction) or dataset_empty.
                meta["points_gate_skipped"] += 1
                stamp = None
            else:
                meta["points_fake_fallback"] += 1
                stamp = "kvwarm_fake_fallback"
            if stamp is not None:
                point = replace(point, sample_reasons=[*point.sample_reasons, stamp])
        self._bench_current_point = point
        self._bench_current_fpms = []
        self._bench_prompt_evidence = None
        self._bench_extra_steps_left = 1
        self._bench_expected_fpms = 2
        if self._kvwarm_flag_on() and (
            kvwarm_real or point.total_kv_read_tokens >= self._kvwarm_giant_threshold()
        ):
            # Warmed points allocate nothing at steady state, so extra steps
            # are nearly free: median protection covers all of them,
            # eliminating sporadic timer migration; fake points keep median
            # protection for giants only.
            # Giant-KV timing guard (HANDOVER #6.1): repeat the steady step
            # and take the median. A fake-injected giant that cannot fit the
            # extra steps at the pool boundary degrades to the legacy
            # two-step flow (warmed shadows allocate nothing, unaffected).
            repeats = self._kvwarm_giant_repeats()
            # Model-length cap: after step k, total = ctx+k <= max_model_len,
            # and runner bookkeeping writes through +1 (points at the cap
            # fall back to the legacy single steady step automatically).
            # Use the negotiated limit so every DP rank executes the same steps.
            max_ctx = max(injected_lengths) + 1
            repeats = min(
                repeats,
                max(1, self._bench_capacity_limit("max_model_len") - 1 - max_ctx),
            )
            if not kvwarm_real:
                multi = sum(
                    self._bench_blocks_per_req(
                        max(c, 2) + repeats, apply_admission_cap=True
                    )
                    for c in injected_lengths
                )
                if multi > self._bench_usable_blocks(
                    point.batch_size, reserve_watermark=True
                ):
                    repeats = 1
            self._bench_extra_steps_left = repeats
            self._bench_expected_fpms = repeats + 1
        logger.info(
            "Benchmark decode: total_kv_reads=%d batch_size=%d",
            point.total_kv_read_tokens,
            point.batch_size,
        )
        output = (
            self._kvwarm_resume_native()
            if kvwarm_real and self._kvwarm_native
            else self._kvwarm_inject_borrowed(injected_lengths)
            if kvwarm_real
            else self._bench_inject_fake_decode(injected_lengths)
        )
        if output is None or output.total_num_scheduled_tokens != point.batch_size:
            logger.warning(
                "Skipping benchmark decode point after request injection produced "
                "%d of %d requests: %s",
                output.total_num_scheduled_tokens if output is not None else 0,
                point.batch_size,
                point,
            )
            self._bench_cleanup_requests()
            self._bench_skip_point(point, "decode_injection_failed")
            self._bench_current_point = None
            self._bench_extra_steps_left = 0
            return None
        self._bench_sync_pending = True
        return output

    def _bench_pop_next(self, point_type: str) -> BenchmarkPoint | None:
        while self._bench_grid:
            pt = self._bench_grid[0]
            if pt.point_type == point_type:
                point = self._bench_grid.popleft()
                if EAGER_WARMUP_REASON in point.sample_reasons:
                    self._bench_begin_warmup("eager_shape", asdict(point), eager=True)
                return point
            break
        return None

    def _bench_point_result_timed_out(self) -> bool:
        return (
            self._bench_point_deadline > 0
            and time.monotonic() >= self._bench_point_deadline
        )

    # -- Power window ---------------------------------------------------

    def _bench_power_window_s(self) -> float:
        config = getattr(self, "_bench_config", None)
        return float(getattr(config, "power_window_s", 0.0) or 0.0)

    def _bench_power_window_pending(self) -> bool:
        """Whether the current point still owes its power window."""
        if self._bench_power_window_s() <= 0:
            return False
        point = getattr(self, "_bench_current_point", None)
        return (
            point is not None
            and EAGER_WARMUP_REASON not in point.sample_reasons
            and self._bench_power_result is None
        )

    def _bench_take_power_result(self) -> dict | None:
        """The current point's power block (None with the window off);
        consumed by the point's save."""
        result = self._bench_power_result
        self._bench_power_result = None
        return result

    def _bench_power_round(
        self, point: BenchmarkPoint, seq: int, want: bool, ok: bool
    ) -> tuple[bool, bool]:
        if self._bench_synchronizer is None:
            return want, ok
        return self._bench_synchronizer.power_round(point.benchmark_id, seq, want, ok)

    def _bench_power_window_round(
        self, window: _BenchPowerWindow, want: bool, ok: bool
    ) -> tuple[bool, bool]:
        seq = window.rounds
        window.rounds += 1
        return self._bench_power_round(window.point, seq, want, ok)

    def _bench_power_repeat_timeout_s(self) -> float:
        """How long an issued repeat may take to complete and drain: the
        point deadline's budget, which stays below the group round timeout,
        so an overdue rank still reaches its peers' round in time."""
        return float(
            getattr(
                self,
                "_bench_point_result_timeout_seconds",
                float(_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS) * 0.8,
            )
        )

    def _bench_power_repeat_overdue(self, window: _BenchPowerWindow) -> bool:
        """Whether an issued repeat is still outstanding past its deadline."""
        if time.monotonic() < window.deadline:
            return False
        if window.completed < window.dispatched:
            return True
        return window.point.point_type == "prefill" and (
            any(req_id in self.requests for req_id in self._bench_active_req_ids)
            or self._bench_frees_pending()
        )

    def _bench_power_step_completed(self, arrival: float) -> None:
        """Count one finished forward step of an open window and keep the
        interval since the previous non-empty output (``arrival`` is this
        step's output time). The window keeps its own anchor because an
        empty step clears ``_last_update_time``, which would otherwise turn
        an interval into a schedule-to-output span. The first interval
        starts at the latency sample's last output, so it also covers the
        window's opening barrier and NVML start read."""
        window = self._bench_power_window
        if window is not None:
            window.completed += 1
            window.step_wall_times_s.append(arrival - window.last_output)
            window.last_output = arrival

    def _bench_power_kv_tokens(self) -> int:
        return sum(
            self.requests[req_id].num_computed_tokens
            for req_id in self._bench_active_req_ids
            if req_id in self.requests
        )

    def _bench_power_window_step(self) -> SchedulerOutput | None:
        """Advance the current point's power window by one scheduler pass.

        The latency sample is already recorded. The point then repeats until
        the elapsed time since the window's opening group barrier reaches
        ``power_window_s``. Every repeat is decided in a group round
        (``power_round``) before it is issued, so all ranks run the same
        iterations and stop together. Decode repeats go out back to back;
        a prefill repeat is decided and built while the previous one runs and
        is admitted as soon as that one drained. A closing round follows the
        completion of every issued iteration, and the NVML counters are read
        right after the opening and the closing round. No repeat is an FPM
        sample, so none of them enters the point's latency or
        ``measured_iteration_seconds``.

        A repeat that has not completed and drained by its deadline
        (``_bench_power_repeat_timeout_s`` after it was issued) makes this
        rank refuse the next repeat, which stops the group in that round. The
        rank then retires its outstanding prefill requests and closes the
        window as ``window_step_timeout``; the caller saves the point in the
        same pass.
        """
        point = self._bench_current_point
        assert point is not None
        prefill = point.point_type == "prefill"
        window = self._bench_power_window
        if window is None:
            if prefill and self._bench_frees_pending():
                return None  # open only once the latency sample has drained
            window = self._bench_power_open(point)
            if window is None:
                return None
        if self._bench_power_repeat_overdue(window):
            if not window.stopping:
                window.next_repeat = None
                self._bench_power_decide(point, window, overdue=True)
            window.failure = window.failure or "window_step_timeout"
            logger.warning(
                "Power window of benchmark_id=%d: repeat %d did not complete "
                "within %.1fs; closing the window",
                point.benchmark_id,
                window.dispatched,
                self._bench_power_repeat_timeout_s(),
            )
            if prefill:
                self._bench_finish_requests(
                    [rid for rid in self._bench_active_req_ids if rid in self.requests]
                )
            self._bench_power_close(window)
            return None
        if prefill:
            if not window.stopping and window.next_repeat is None:
                window.next_repeat = self._bench_power_decide(point, window)
            if (
                window.completed < window.dispatched
                or any(req_id in self.requests for req_id in self._bench_active_req_ids)
                or self._bench_frees_pending()
            ):
                return None
            if window.stopping:
                self._bench_power_close(window)
                return None
            assert window.next_repeat is not None
            # Every earlier repeat has drained and freed; drop its IDs so the
            # per-pass scans over the active set stay one repeat long instead
            # of growing with the window (their cost lands inside the
            # energy window).
            self._bench_active_req_ids.clear()
            self._bench_admit_requests(window.next_repeat)
            window.next_repeat = None
            self._bench_power_dispatched(window)
            return None
        if window.stopping:
            if window.completed == window.dispatched:
                self._bench_power_close(window)
            return None
        allocation = self._bench_power_decide(point, window)
        if allocation is None:
            return None
        self._bench_power_dispatched(window)
        return self._bench_steady_step_output(*allocation)

    def _bench_power_dispatched(self, window: _BenchPowerWindow) -> None:
        window.dispatched += 1
        window.deadline = time.monotonic() + self._bench_power_repeat_timeout_s()

    def _bench_power_decide(
        self, point: BenchmarkPoint, window: _BenchPowerWindow, *, overdue: bool = False
    ) -> Any:
        """Group decision on the next repeat: its prepared inputs, or None
        once the group stops (``window.stopping``). An ``overdue`` rank
        refuses the repeat, which stops the group."""
        elapsed = time.monotonic() - window.t0
        capped = window.dispatched >= FPM_POWER_MAX_WINDOW_ITERATIONS
        want = not capped and elapsed < self._bench_power_window_s()
        candidate: Any = None
        cause: str | None = "window_step_timeout" if overdue else None
        if not capped and not overdue:
            # Prepared before the round: a rank that cannot run the next
            # repeat must say so before any rank issues it.
            candidate, cause = (
                self._bench_power_prefill_requests(point, window)
                if point.point_type == "prefill"
                else self._bench_power_decode_step(point)
            )
        any_want, all_ok = self._bench_power_window_round(
            window, want, not overdue and (capped or candidate is not None)
        )
        if any_want and all_ok:
            return candidate
        if any_want:
            # The group stopped before the window reached its minimum.
            if cause is not None:
                logger.warning(
                    "Power window of benchmark_id=%d stopped after %d "
                    "iteration(s): %s",
                    point.benchmark_id,
                    window.dispatched,
                    cause,
                )
            window.failure = window.failure or cause or "window_step_unavailable"
        if candidate is not None and self._kvwarm_native:
            # A dropped decode allocation keeps its slots until the point's
            # cleanup; its copy-on-write forks must not reach a later step.
            self._kvwarm_take_cow_copies()
        window.stopping = True
        return None

    def _bench_power_open(self, point: BenchmarkPoint) -> _BenchPowerWindow | None:
        """Opening group barrier and start readings; None when the group
        cannot run the window (the point then reports ``unavailable``)."""
        if self._bench_power_gpus is None and self._bench_power_gpu_reason is None:
            if self._bench_power_device_ids is None:
                self._bench_power_gpu_reason = "gpu_mapping_unavailable"
            else:
                try:
                    self._bench_power_gpus = _bench_open_power_gpus(
                        self._bench_power_device_ids
                    )
                except _BenchPowerUnavailable as error:
                    self._bench_power_gpu_reason = error.reason
        local_reason = self._bench_power_gpu_reason
        if local_reason is None and (
            len(self._bench_current_fpms) < self._bench_expected_fpms
        ):
            local_reason = "latency_sample_incomplete"
        _, all_ok = self._bench_power_round(point, 0, True, local_reason is None)
        if not all_ok:
            self._bench_power_result = _bench_power_unavailable(
                local_reason or "power_window_peer_unavailable"
            )
            return None
        assert self._bench_power_gpus is not None
        t0 = time.monotonic()
        window = _BenchPowerWindow(
            point=point,
            gpus=self._bench_power_gpus,
            t0=t0,
            # The latency sample's last output; t0 only if none was recorded.
            last_output=self._bench_last_output_arrival or t0,
            deadline=t0 + self._bench_power_repeat_timeout_s(),
            start=[],
        )
        try:
            window.start = _bench_read_gpu_energy(window.gpus)
        except _BenchPowerUnavailable as error:
            # Keep running the group's iterations; only this rank is unpowered.
            window.failure = error.reason
        if point.point_type == "prefill":
            assert self._bench_last_prefill is not None
            prompts, salts = self._bench_last_prefill
            window.prompts, window.salts = prompts, salts
        else:
            window.kv_tokens = self._bench_power_kv_tokens()
        self._bench_power_window = window
        return window

    def _bench_power_close(self, window: _BenchPowerWindow) -> None:
        """Closing group barrier, end readings and the point's power block."""
        point = window.point
        self._bench_power_window_round(window, False, True)
        window_s = time.monotonic() - window.t0
        failure = window.failure
        end: list[tuple[str, int]] = []
        if failure is None:
            try:
                end = _bench_read_gpu_energy(window.gpus)
            except _BenchPowerUnavailable as error:
                failure = error.reason
        # Decode repeats append one token per request per iteration, so the
        # resident KV grows by batch_size tokens per repeat; prefill repeats
        # are new requests and move no resident KV.
        drift = (
            0
            if point.point_type == "prefill"
            else self._bench_power_kv_tokens() - window.kv_tokens
        )
        result = (
            _bench_power_unavailable(failure)
            if failure is not None
            else _bench_power_block(
                window.start,
                end,
                window_s=window_s,
                window_iterations=window.dispatched,
                kv_drift_tokens=drift,
                step_wall_times_s=window.step_wall_times_s,
                min_window_s=self._bench_power_window_s(),
            )
        )
        self._bench_power_result = result
        self._bench_power_window = None
        logger.info(
            "Power window benchmark_id=%d: %d iteration(s) in %.3fs, %s (%s)",
            point.benchmark_id,
            window.dispatched,
            window_s,
            result["status"],
            result["unavailable_reason"],
        )

    def _bench_power_decode_step(
        self, point: BenchmarkPoint
    ) -> tuple[tuple[list[Request], dict[str, Any]] | None, str | None]:
        """Slots for the next decode repeat over the resident requests, or why
        there are none."""
        requests = [
            request
            for request in self.running
            if request.request_id in self._bench_active_req_ids
            and not request.is_finished()
        ]
        if len(requests) != point.batch_size:
            return None, "window_request_finished"
        borrowed: set[str] = getattr(self, "_kvwarm_borrowed_ids", set())
        if any(request.request_id in borrowed for request in requests) and not all(
            type(manager) is FullAttentionManager
            and self._kvwarm_admission_cap(manager) is None
            for manager in self.kv_cache_manager.coordinator.single_type_managers
        ):
            # A KV warm-up shadow owns private tail blocks for the latency
            # sample's steady steps only. Past them it extends its own table,
            # a plain append only on positional full-attention groups. V1
            # limitation: other layouts (hybrid, sliding window, Mamba) keep
            # latency without power; follow-up is per-layout tail extension
            # with GPU validation.
            return None, "kvwarm_shadow_headroom"
        max_model_len = self._bench_capacity_limit("max_model_len")
        if any(request.num_computed_tokens + 2 > max_model_len for request in requests):
            return None, "max_model_len_reached"
        allocation = self._bench_allocate_steady_step(power_window=True)
        if allocation is None:
            return None, "kv_capacity_exhausted"
        return allocation, None

    def _bench_power_prefill_requests(
        self, point: BenchmarkPoint, window: _BenchPowerWindow
    ) -> tuple[list[Request] | None, str | None]:
        """Next prefill repeat: the latency sample's prompts with fresh suffixes.

        Each request keeps the prefix tokens it read from the prefix cache and
        its cache salt, so it hits exactly the staged prefix again; the rest
        is drawn from the same synthetic generator under a per-repeat salt, so
        no block of it hits an earlier repeat. A cached-token count that
        differs from the latency sample's leaves the point unpowered rather
        than measuring a different prefill shape.
        """
        kv_read_lengths = self._bench_prefill_kv_read_lengths(
            point.total_kv_read_tokens, point.batch_size, point.partition, point.rows
        )
        point_key = self._bench_point_content_key(point)
        repeat = window.dispatched
        prompts = []
        for slot, (prompt, kv_read_tokens) in enumerate(
            zip(window.prompts, kv_read_lengths, strict=True)
        ):
            prefix_len = (
                self._bench_seed_prompt_len(kv_read_tokens) if kv_read_tokens > 0 else 0
            )
            prompts.append(
                list(prompt[:prefix_len])
                + list(
                    self._bench_synthetic_token_ids(
                        f"point:{point_key}:power{repeat}:slot{slot}",
                        len(prompt) - prefix_len,
                    )
                )
            )
        built = self._bench_build_prefill_requests(
            [len(prompt) for prompt in prompts],
            max_tokens=1,
            cache_salts=window.salts,
            expected_kv_read_tokens=kv_read_lengths,
            prompt_token_ids_list=prompts,
        )
        if built is None:
            return None, "prefill_cache_mismatch"
        return built[0], None

    def _bench_save_current_point(self) -> None:
        if self._bench_current_point is not None:
            point = self._bench_current_point
            power = self._bench_take_power_result()
            local_fpms = list(self._bench_current_fpms)
            raw_fpms = deepcopy(local_fpms)
            reduction = "single_step"
            sample_indices = list(range(len(local_fpms)))
            expected_fpms = getattr(self, "_bench_expected_fpms", 1)
            if expected_fpms > 2 and len(local_fpms) >= 2:
                # Giant-KV median: several adjacent steady steps, counting however
                # many actually ran (later steady steps at pool-boundary
                # points may fail allocation and stop early; median_of
                # records what happened); coordinates come from the first
                # steady step; with only admission left, fall back to the
                # original path and let shape validation skip the point.
                steadies = local_fpms[1:expected_fpms]
                walls = sorted(float(f.get("wall_time", 0.0)) for f in steadies)
                chosen = dict(steadies[0])
                chosen["wall_time"] = walls[len(walls) // 2]
                chosen["kvwarm_giant_median_of"] = len(steadies)
                chosen["kvwarm_steady_sample"] = True
                local_fpms = [chosen]
                reduction = "adjacent_upper_median"
                sample_indices = list(range(1, 1 + len(steadies)))
            elif expected_fpms > 1 and len(local_fpms) >= expected_fpms:
                # Keep only the steady-state sample; the admission step is
                # scaffolding. A rank that reached the deadline with the
                # admission FPM alone sends it through collect_result
                # unchanged: the shape validator rejects it
                # (sum_decode_kv_tokens mismatch) and every rank skips the
                # point together -- no rank ever bypasses the barrier. Both
                # save paths mark the sample they keep as a recorded steady
                # step, which the giant off-by-batch correction requires.
                chosen = dict(local_fpms[-1])
                chosen["kvwarm_steady_sample"] = True
                local_fpms = [chosen]
                reduction = "last_step"
                sample_indices = [len(raw_fpms) - 1]
            if len(local_fpms) == 1:
                # A median combines several raw samples; its copied shape is
                # not the execution that supplied its wall time. Observations
                # stay attached only to their raw sample identities.
                local_fpms[0].pop("benchmark_sample", None)
                local_fpms[0]["benchmark_measurement"] = {
                    "schema_version": 1,
                    "point_key": self._bench_point_content_key(point),
                    "dp_rank": self._fpm_dp_rank,
                    "prompts": self._bench_prompt_evidence
                    or {"status": "unavailable", "sha256": None, "requests": []},
                    "preparation": {
                        "grid_digest": self._bench_grid_digest,
                        "completed_points_before": len(self._bench_results),
                        "kv_seed_regime": self._kvwarm_seed_regime(point),
                        "warmup_records_before": len(self._bench_warmup_evidence)
                        if self._bench_warmup_evidence is not None
                        else None,
                    },
                    "expected_internal_samples": expected_fpms,
                    "raw_fpms": raw_fpms,
                    "estimate": {
                        "method": reduction,
                        "raw_sample_indices": sample_indices,
                    },
                }
                if power is not None:
                    # Exchanged with the FPM, so the group copy carries it too.
                    local_fpms[0]["power"] = power
            if self._bench_synchronizer is not None:
                group_result = self._bench_synchronizer.collect_result(
                    point,
                    local_fpms,
                    stop_deadline_monotonic=self._bench_deadline_monotonic,
                )
            else:
                group_result = _BenchmarkGroupResult(
                    rank_results=[{"dp_rank": self._fpm_dp_rank, "fpms": local_fpms}],
                    stop_requested=self._bench_soft_timeout_elapsed(),
                )
            rank_results = group_result.rank_results

            expected_ranks = list(range(self._bench_dp_size))
            actual_ranks = [result.get("dp_rank") for result in rank_results]
            if actual_ranks != expected_ranks:
                raise RuntimeError(
                    "attention-DP benchmark result ranks do not match: "
                    f"expected={expected_ranks} actual={actual_ranks}"
                )

            wall_times: list[float] = []
            validation_failure: tuple[int, str] | None = None
            measured_decode_totals: dict[int, int] = {}
            for result in rank_results:
                dp_rank = result["dp_rank"]
                fpms = result.get("fpms")
                if isinstance(fpms, list) and not fpms:
                    # The point deadline elapsed before this rank recorded a
                    # single FPM (the first pass at a fresh giant shape can
                    # outlast the deadline where a kernel JIT-compiles or the
                    # backend is simply slower than the validation platform).
                    # The deadline contract is a group-synchronized skip --
                    # the same funnel an admission-only shape mismatch takes
                    # -- not a sweep abort.
                    if validation_failure is None:
                        validation_failure = (dp_rank, "no_fpm_before_deadline")
                    continue
                if not isinstance(fpms, list) or len(fpms) != 1:
                    raise RuntimeError(
                        "each self-benchmark point must produce exactly one FPM: "
                        f"benchmark_id={point.benchmark_id} rank={dp_rank} "
                        f"count={len(fpms) if isinstance(fpms, list) else 'invalid'}"
                    )
                fpm = fpms[0]
                if fpm.get("counter_id") != point.benchmark_id:
                    raise RuntimeError(
                        "self-benchmark FPM counter mismatch: "
                        f"rank={dp_rank} benchmark_id={point.benchmark_id} "
                        f"counter_id={fpm.get('counter_id')}"
                    )
                if fpm.get("dp_rank") != dp_rank:
                    raise RuntimeError(
                        "self-benchmark FPM rank mismatch: "
                        f"result_rank={dp_rank} fpm_rank={fpm.get('dp_rank')}"
                    )
                wall_times.append(float(fpm.get("wall_time", 0.0)))
                reason = self._bench_fpm_validation_failure(point, fpm)
                if reason is not None and validation_failure is None:
                    validation_failure = (dp_rank, reason)
                if point.point_type == "decode":
                    measured_decode_totals[dp_rank] = int(
                        fpm.get("scheduled_requests", {}).get(
                            "sum_decode_kv_tokens", -1
                        )
                    )
            if (
                point.point_type == "decode"
                and validation_failure is None
                and len(set(measured_decode_totals.values())) > 1
            ):
                # Giant fake-KV points may run one batch short of the plan; the
                # normalization below must move every rank to the SAME coordinate,
                # otherwise the rank artifacts disagree and the merge rejects them.
                odd = next(
                    r
                    for r, m in measured_decode_totals.items()
                    if m != measured_decode_totals[rank_results[0]["dp_rank"]]
                )
                validation_failure = (odd, "giant_measured_coordinate_mismatch")

            if EAGER_WARMUP_REASON in point.sample_reasons:
                self._bench_finish_eager_warmup(
                    point,
                    reason=validation_failure[1] if validation_failure else None,
                    validated=True,
                    failed_dp_rank=validation_failure[0]
                    if validation_failure
                    else None,
                )
                # Warmup replicas are best-effort scaffolding and must be
                # discarded BEFORE the shape-validation skip: recording one
                # as a skipped point would flip the published artifact to
                # unusable/invalid (both gates require skipped_points == 0)
                # even though every real measurement succeeded.
                if validation_failure is not None:
                    logger.warning(
                        "Discarding eager-shape warmup result with mismatched "
                        "shape on ADP rank %d: point=%s reason=%s",
                        validation_failure[0],
                        point,
                        validation_failure[1],
                    )
                else:
                    logger.debug("Discarding eager-shape warmup result: %s", point)
                self._bench_current_point = None
                self._bench_current_fpms = []
                self._bench_point_deadline = 0.0
                if group_result.stop_requested:
                    self._bench_request_timeout_stop(point)
                return

            if validation_failure is not None:
                dp_rank, reason = validation_failure
                logger.warning(
                    "Skipping benchmark point after measured shape mismatch "
                    "on ADP rank %d: point=%s reason=%s",
                    dp_rank,
                    point,
                    reason,
                )
                self._bench_skip_point(point, reason)
                self._bench_current_point = None
                self._bench_current_fpms = []
                self._bench_point_deadline = 0.0
                if group_result.stop_requested:
                    self._bench_request_timeout_stop(point)
                return

            if point.point_type == "decode":
                # Benign giant-KV fake off-by-batch (accepted by
                # _bench_fpm_validation_failure): the steady step measured one token per
                # request short of the declared coordinate. Record the point AT THE
                # MEASURED coordinate so the artifact stays self-consistent -- the
                # collector re-checks scheduled.sum_decode_kv_tokens ==
                # point.total_kv_read_tokens exactly and fails the whole cell otherwise.
                measured = set(measured_decode_totals.values())
                if len(measured) == 1:
                    m = measured.pop()
                    if m > 0 and m != point.total_kv_read_tokens:
                        point = replace(
                            point,
                            total_kv_read_tokens=m,
                            sample_reasons=[
                                *point.sample_reasons,
                                "giant_fake_off_by_batch",
                            ],
                        )
                        # Every rank keyed its measurement evidence at the
                        # declared coordinate before the exchange; the merge
                        # requires point_key to name the recorded point.
                        point_key = self._bench_point_content_key(point)
                        for fpm in local_fpms + [
                            fpm for result in rank_results for fpm in result["fpms"]
                        ]:
                            measurement = fpm.get("benchmark_measurement")
                            if isinstance(measurement, dict):
                                measurement["point_key"] = point_key
            self._bench_results.append(
                BenchmarkPointResult(
                    point=point,
                    fpms=local_fpms,
                )
            )
            self._bench_iteration_groups.append(
                {
                    "benchmark_id": point.benchmark_id,
                    "point": asdict(point),
                    "expected_dp_ranks": expected_ranks,
                    "complete": True,
                    "wall_time": max(wall_times, default=0.0),
                    "rank_results": rank_results,
                }
            )
            if (
                group_result.stop_requested
                and len(self._bench_results) < self._bench_expected_points
            ):
                self._bench_request_timeout_stop(point)
        self._bench_current_point = None
        self._bench_current_fpms = []
        self._bench_point_deadline = 0.0

    def _bench_fpm_validation_failure(
        self, point: BenchmarkPoint, fpm: dict
    ) -> str | None:
        scheduled = fpm.get("scheduled_requests", {})
        batch_size_key = (
            "num_prefill_requests"
            if point.point_type == "prefill"
            else "num_decode_requests"
        )
        if scheduled.get(batch_size_key) != point.batch_size:
            return "measured_batch_size_mismatch"
        if point.point_type == "prefill":
            if scheduled.get("sum_prefill_tokens") != point.total_prefill_tokens:
                return "measured_prefill_tokens_mismatch"
            if scheduled.get("sum_prefill_kv_tokens") != point.total_kv_read_tokens:
                return "measured_kv_read_mismatch"
        elif scheduled.get("sum_decode_kv_tokens") != point.total_kv_read_tokens:
            # Giant-KV fake points: the repeated-steady-step fake path measures exactly
            # one token per request short of the declared coordinate (measured ==
            # declared - batch, all requests admitted). That is a <0.1% context shift on
            # a giant point; ``_bench_save_current_point`` records it at the MEASURED
            # coordinate instead of skipping the point and failing the strict
            # all-or-nothing publish gate. The admission step has the same total, so
            # the correction requires a recorded steady sample (``kvwarm_steady_sample``,
            # set by both save paths): a point that hit its deadline with the admission
            # FPM alone stays a validation skip. Fake means any warm-up point without
            # real KV: gate-skipped points take the same path but carry no stamp.
            measured = scheduled.get("sum_decode_kv_tokens")
            if (
                self._kvwarm_flag_on()
                and "kvwarm_real_kv" not in (point.sample_reasons or ())
                and point.total_kv_read_tokens >= self._kvwarm_giant_threshold()
                and measured == point.total_kv_read_tokens - point.batch_size
                and bool(fpm.get("kvwarm_steady_sample"))
            ):
                return None
            return "measured_decode_context_mismatch"
        return None

    def _bench_skip_point(self, point: BenchmarkPoint, reason: str) -> None:
        if "explicit" in point.sample_reasons:
            raise RuntimeError(
                f"benchmark_id={point.benchmark_id}: "
                f"explicit benchmark point failed: {reason}"
            )
        if EAGER_WARMUP_REASON in point.sample_reasons:
            self._bench_finish_eager_warmup(point, reason=reason, validated=False)
            # Warmup replicas are best-effort scaffolding on EVERY failure
            # path, not just shape validation: fake-prefix allocation,
            # injection shortfall, and validation failures all land here,
            # and a single skipped-point entry flips the published artifact
            # to unusable/invalid (both gates require skipped_points == 0).
            logger.warning(
                "Discarding failed eager-shape warmup replica instead of "
                "recording a skipped point: reason=%s point=%s",
                reason,
                point,
            )
            return
        self._bench_skipped_points.append(
            SkippedBenchmarkPoint(point=point, reason=reason)
        )

    # -- Results output -------------------------------------------------

    def _bench_write_results(self) -> None:
        self._bench_finish_timing()
        completed_points = len(self._bench_results)
        skipped_points = len(self._bench_skipped_points)
        missing_phases = list(getattr(self, "_bench_missing_phases", []))
        error = getattr(self, "_bench_grid_error", None)
        dp_size = getattr(self, "_bench_dp_size", 1)
        iteration_groups = list(getattr(self, "_bench_iteration_groups", []))
        measured_iteration_seconds = sum(
            float(group.get("wall_time", 0.0)) for group in iteration_groups
        )
        elapsed_seconds = float(self._bench_elapsed_seconds or 0.0)
        timing_valid = (
            bool(self._bench_started_at)
            and bool(self._bench_completed_at)
            and measured_iteration_seconds <= elapsed_seconds + 1e-12
        )
        coverage_complete = completed_points == self._bench_expected_points
        stop_reason = getattr(self, "_bench_stop_reason", None)
        status = (
            "failed"
            if error is not None
            else "partial"
            if stop_reason is not None and not coverage_complete
            else "complete"
        )
        usable = (
            error is None
            and completed_points > 0
            and len(iteration_groups) == completed_points
            and all(group.get("complete") for group in iteration_groups)
            and skipped_points == 0
            and not missing_phases
            and timing_valid
        )
        output = {
            "schema_version": BENCHMARK_RESULT_SCHEMA_VERSION
            if self._bench_power_window_s() > 0
            else 2,
            **(
                {"kvwarm": self._kvwarm_meta}
                if getattr(self, "_kvwarm_meta", None) is not None
                else {}
            ),
            "artifact_type": "rank",
            "status": status,
            "valid": coverage_complete
            and len(iteration_groups) == completed_points
            and all(group.get("complete") for group in iteration_groups)
            and skipped_points == 0
            and not missing_phases
            and error is None
            and timing_valid,
            "usable": usable,
            "stop_reason": stop_reason if status == "partial" else None,
            "timing_valid": timing_valid,
            "run_id": getattr(self, "_bench_run_id", None),
            "grid_digest": getattr(self, "_bench_grid_digest", None),
            "timing": {
                "started_at": self._bench_started_at,
                "completed_at": self._bench_completed_at,
                "benchmark_elapsed_seconds": elapsed_seconds,
                "measured_iteration_seconds": measured_iteration_seconds,
            },
            "dp": {
                "rank": getattr(self, "_fpm_dp_rank", 0),
                "size": dp_size,
            },
            "synchronization": {
                "enabled": dp_size > 1,
                "coordinator_rank": 0,
                "port": (
                    int(os.environ.get(ENV_FPM_PORT, str(DEFAULT_FPM_PORT))) + dp_size
                    if dp_size > 1
                    else None
                ),
            },
            "coverage": {
                "expected_points": self._bench_expected_points,
                "completed_points": completed_points,
                "skipped_points": skipped_points,
            },
            # Without the power window the config reads exactly as before it.
            "config": {
                key: value
                for key, value in asdict(self._bench_config).items()
                if key != "power_window_s" or value
            },
            "limits": {
                "max_num_scheduled_tokens": self.max_num_scheduled_tokens,
                "max_num_running_reqs": self.max_num_running_reqs,
                "max_model_len": self.max_model_len,
                "block_size": self.block_size,
                "num_gpu_blocks": self.cache_config.num_gpu_blocks,
                "configured_max_batch_size": self.max_num_running_reqs,
                "feasible_max_batch_size": getattr(
                    self, "_bench_feasible_max_decode_batch_size", 0
                ),
            },
            "recurrent_state": {
                "initialization": "random" if self._bench_random_kda else "unchanged",
                "policy": RANDOM_KDA_POLICY if self._bench_random_kda else None,
                "uniform_bound": RANDOM_KDA_BOUND if self._bench_random_kda else None,
            },
            "measurement_protocol": self._bench_measurement_protocol(),
            "warmup_evidence": {
                "status": "recorded"
                if self._bench_warmup_evidence is not None
                else "unavailable",
                "records": [
                    msgspec.to_builtins(asdict(record))
                    for record in self._bench_warmup_evidence or []
                ],
            },
            "measurement_policy": {
                "decode": "steady_state_second_step",
                "prefill": "single_step",
            },
            # Provenance for the synthetic prompt content: a vocab-size
            # lookup failure silently reverts prompts to all-zeros, whose
            # MoE bias this schema exists to rule out -- consumers must be
            # able to tell the two artifact populations apart.
            "synthetic_prompts": {
                "mode": (
                    "salted_random"
                    if getattr(self, "_bench_vocab_size", 0) > 1
                    else "zeros"
                ),
                "vocab_size": getattr(self, "_bench_vocab_size", 0),
            },
            "capacity": {
                "common": (
                    asdict(negotiated_capacity)
                    if (
                        negotiated_capacity := getattr(
                            self, "_bench_negotiated_capacity", None
                        )
                    )
                    is not None
                    else None
                ),
            },
            "cudagraph": {
                "mode": getattr(self, "_bench_cudagraph_mode", "NONE"),
                "prefill_mode": getattr(self, "_bench_prefill_cudagraph_mode", "NONE"),
                "decode_mode": getattr(self, "_bench_decode_cudagraph_mode", "NONE"),
                "max_capture_size": getattr(
                    self, "_bench_max_cudagraph_capture_size", 0
                ),
                "capture_sizes": getattr(self, "_bench_cudagraph_capture_sizes", []),
                "prefill_capture_sizes": getattr(
                    self, "_bench_prefill_capture_sizes", []
                ),
                "decode_capture_sizes": getattr(
                    self, "_bench_decode_capture_sizes", []
                ),
            },
            **(
                {"engine": self._bench_engine}
                if getattr(self, "_bench_engine", None) is not None
                else {}
            ),
            "results": [
                {
                    "point": asdict(r.point),
                    "kv_seed_regime": self._kvwarm_seed_regime(r.point),
                    "fpms": r.fpms,
                }
                for r in self._bench_results
            ],
            "iteration_groups": iteration_groups,
            "skipped_points": [
                {
                    "point": asdict(skipped.point),
                    "kv_seed_regime": self._kvwarm_seed_regime(skipped.point),
                    "reason": skipped.reason,
                }
                for skipped in self._bench_skipped_points
            ],
            "missing_phases": missing_phases,
            "error": error,
        }
        dest = self._bench_config.output_path
        tmp = dest + ".tmp"
        with open(tmp, "w") as f:
            json.dump(output, f, indent=2)
        os.replace(tmp, dest)
        logger.info(
            "Benchmark results written to %s (%d points)",
            dest,
            len(self._bench_results),
        )


# TODO(upstream-vllm): remove once vLLM exposes a way to update scheduler
# identity after engine construction. In snapshot mode the engine is built
# before the Dynamo runtime exists, so the FPM worker_id is baked as "".
def _install_fpm_worker_id_utility() -> None:
    if hasattr(EngineCore, "set_fpm_worker_id"):
        return

    def set_fpm_worker_id(self, new_worker_id: str) -> None:
        scheduler = self.scheduler
        if not isinstance(scheduler, InstrumentedScheduler):
            raise RuntimeError(
                f"scheduler is {type(scheduler).__name__}, not InstrumentedScheduler"
            )
        scheduler._fpm_worker_id = new_worker_id
        scheduler._publisher._worker_id = new_worker_id

    EngineCore.set_fpm_worker_id = set_fpm_worker_id


_install_fpm_worker_id_utility()
