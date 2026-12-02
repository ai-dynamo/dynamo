# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import math
from typing import Any

import pandas as pd
from aisim.generator.aggregators import collect_generator_params
from aisim.generator.context_parallel import (
    ContextParallelUnsupportedError,
    context_parallel_params,
)
from aisim.generator.rendering import apply_defaults
from aisim_core.sdk.config import has_video_input
from aisim_core.sdk.perf_database import get_database

from dynamo.profiler.aic.task_v2 import Task


def _msa_sparse_implementation(task_config) -> str | None:
    """Optimized-path wrapper over utils.msa_sparse_implementation (the
    single decision point shared with the naive generator entry point)."""
    from aisim.generator.utils import msa_sparse_implementation

    return msa_sparse_implementation(
        getattr(task_config, "primary_backend_name", None) or "",
        task_config.primary_model_path,
        task_config.primary_system_name,
    )


def _msa_sparse_algorithm(task_config) -> str | None:
    """Optimized-path wrapper over utils.msa_sparse_algorithm (shared with naive)."""
    from aisim.generator.utils import msa_sparse_algorithm

    return msa_sparse_algorithm(
        getattr(task_config, "primary_backend_name", None) or "",
        task_config.primary_model_path,
    )


def _model_has_kda(model_path: str) -> bool:
    from aisim.generator.utils import model_has_kda

    return model_has_kda(model_path)


def _vllm_dsa_kv_cache_dtype(task_config, gemm_quant_mode) -> str | None:
    """Optimized-path wrapper over utils.vllm_dsa_kv_cache_dtype: NVFP4 DSA
    checkpoints on vLLM must render an explicit fp8 kv-cache dtype."""
    from aisim.generator.utils import vllm_dsa_kv_cache_dtype

    return vllm_dsa_kv_cache_dtype(
        getattr(task_config, "primary_backend_name", None) or "",
        task_config.primary_model_path,
        gemm_quant_mode,
    )


def _deep_merge(target: dict, extra: dict | None) -> dict:
    """
    Recursively merge the contents of the 'extra' dictionary into 'target',
    performing a deep merge for nested dictionaries.

    Args:
        target: The base dictionary to update.
        extra: An optional dictionary whose values will be merged into 'target'.

    Returns:
        The modified 'target' dictionary with merged values from 'extra'.

    Example:
        >>> a = {'a': 1, 'b': {'c': 2}}
        >>> b = {'b': {'d': 3}, 'e': 4}
        >>> _deep_merge(a, b)
        {'a': 1, 'b': {'c': 2, 'd': 3}, 'e': 4}
    """
    if not extra:
        return target
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            target[key] = _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def _series_val(series: pd.Series, key: str, default=None):
    val = series.get(key, default)
    if val is None:
        return default
    if isinstance(val, float) and math.isnan(val):
        return default
    if pd.isna(val):
        return default
    return val


def _safe_int(val, default: int = 0) -> int:
    try:
        if val is None:
            return default
        if isinstance(val, float) and math.isnan(val):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        if isinstance(val, float) and math.isnan(val):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def task_config_to_generator_config(
    task_config: Task,
    result_df: pd.Series,
    generator_overrides: dict | None = None,
    num_gpus_per_node: int | None = None,
) -> dict:
    """Convert a task config/result row into unified generator parameters.

    Args:
        task_config: The Task that produced the result.
        result_df: A single row (pd.Series) from the best_configs DataFrame.
        generator_overrides: Optional overrides dict from CLI flags.
        num_gpus_per_node: If set, overrides the NodeConfig.num_gpus_per_node
            in the generated config.
    """

    # Fail closed: rendering an EPD row would emit a deploy config that
    # contradicts the recommendation.
    if (
        getattr(task_config, "enable_epd", False)
        or _safe_int(_series_val(result_df, "(e)workers", 0), 0) > 0
    ):
        raise ValueError(
            "EPD results are not supported by the generator bridge yet: the dedicated "
            "encode pool ((a)/(e) columns) is not mapped into deployment configs."
        )

    overrides = copy.deepcopy(generator_overrides or {})

    # The deployment generator has no video benchmark schema yet. Refuse to
    # save a text-only artifact for a task whose estimate included video
    # encoder work; callers may still estimate it normally without --save-dir.
    _has_video_workload = has_video_input(
        num_videos=getattr(task_config, "num_videos_per_request", 0),
        video_height=getattr(task_config, "video_height", 0),
        video_width=getattr(task_config, "video_width", 0),
        video_frames=getattr(task_config, "video_frames", 0),
        num_video_tokens=getattr(task_config, "num_video_tokens", 0),
    )
    if _has_video_workload:
        raise NotImplementedError(
            "Saved deployment artifacts do not support video workloads yet; "
            "run without --save-dir or use an image workload."
        )

    # Encoder parallelism is deployment-relevant only when the task models an
    # image workload (same gate as the BenchConfig seeding below); text-only
    # tasks must not grow multimodal engine flags.
    _num_images = getattr(task_config, "num_images_per_request", None)
    encoder_dp: bool | None = None
    if (
        (getattr(task_config, "image_height", 0) or 0) > 0
        and (getattr(task_config, "image_width", 0) or 0) > 0
        and (_num_images is None or _num_images > 0)
    ):
        encoder_dp = bool(getattr(task_config, "enable_encoder_dp", True))
    attention_backend = getattr(task_config, "attention_backend", None)

    def _build_worker_params(
        prefix: str, extra_overrides: dict | None
    ) -> tuple[dict, int]:
        workers = _safe_int(_series_val(result_df, f"{prefix}workers", 1), 1)
        tp = _safe_int(_series_val(result_df, f"{prefix}tp", 1), 1)
        pp = _safe_int(_series_val(result_df, f"{prefix}pp", 1), 1)
        dp = _safe_int(_series_val(result_df, f"{prefix}dp", 1), 1)
        moe_tp = _safe_int(_series_val(result_df, f"{prefix}moe_tp", 1), 1)
        moe_ep = _safe_int(_series_val(result_df, f"{prefix}moe_ep", 1), 1)
        # Prefill CP is a swept column of the result frame; decode CP is the
        # task's per-role scalar (dcp_size / prefill_dcp_size / decode_dcp_size).
        cp = _safe_int(_series_val(result_df, f"{prefix}cp", 1), 1)
        dcp_attr = {
            "": "dcp_size",
            "(p)": "prefill_dcp_size",
            "(d)": "decode_dcp_size",
        }.get(prefix, "dcp_size")
        dcp = _safe_int(getattr(task_config, dcp_attr, 1), 1)
        bs = _safe_int(_series_val(result_df, f"{prefix}bs", 1), 1)
        memory = _safe_float(_series_val(result_df, f"{prefix}memory", None), None)

        quant = {
            "gemm_quant_mode": _series_val(result_df, f"{prefix}gemm", None),
            "moe_quant_mode": _series_val(result_df, f"{prefix}moe", None),
            "kvcache_quant_mode": _series_val(result_df, f"{prefix}kvcache", None),
            "fmha_quant_mode": _series_val(result_df, f"{prefix}fmha", None),
            "comm_quant_mode": _series_val(result_df, f"{prefix}comm", None),
        }

        worker_payload: dict[str, Any] = {
            "tensor_parallel_size": tp,
            "pipeline_parallel_size": pp,
            "data_parallel_size": dp,
            "moe_tensor_parallel_size": moe_tp,
            "moe_expert_parallel_size": moe_ep,
            "max_batch_size": bs,
            **{k: v for k, v in quant.items() if v is not None},
            # Raw task-derived CP knobs; validated ONCE below, after the
            # Workers.<role> overrides have had their say.
            **{
                k: v
                for k, v in (
                    ("context_parallel_size", cp),
                    ("decode_context_parallel_size", dcp),
                )
                if v != 1
            },
            **{
                k: v
                for k, v in (
                    ("dcp_comm_backend", getattr(task_config, "dcp_comm", None)),
                )
                if v is not None
            },
        }

        if memory is not None:
            worker_payload["memory"] = memory
        if quant.get("kvcache_quant_mode"):
            worker_payload["kv_cache_dtype"] = quant["kvcache_quant_mode"]
        # NVFP4 DSA checkpoints pin the KV cache to FP8; vLLM's `auto`
        # spelling of it is rejected by the sparse-MLA selector (utils docstring)
        _dsa_kv = _vllm_dsa_kv_cache_dtype(task_config, quant.get("gemm_quant_mode"))
        if _dsa_kv is not None:
            worker_payload["kv_cache_dtype"] = _dsa_kv
        if encoder_dp is not None:
            worker_payload["enable_encoder_dp"] = encoder_dp
        if attention_backend is not None:
            worker_payload["attention_backend"] = attention_backend

        worker_payload = _deep_merge(worker_payload, extra_overrides)

        # The single decision point sees the EFFECTIVE knobs (task values, then
        # overrides) exactly once: it rejects malformed values (2.5, "x", True)
        # and knobs the backend version cannot launch, and derives cp_strategy.
        effective = context_parallel_params(
            backend=task_config.primary_backend_name,
            backend_version=getattr(task_config, "primary_backend_version", None),
            context_parallel_size=worker_payload.pop("context_parallel_size", 1),
            decode_context_parallel_size=worker_payload.pop(
                "decode_context_parallel_size", 1
            ),
            dcp_comm_backend=worker_payload.pop("dcp_comm_backend", None),
            architecture=getattr(task_config, "architecture", None),
            model_family=getattr(task_config, "model_family", None) or None,
        )
        # cp_strategy follows the architecture (SGLang rejects zigzag for DSA
        # at startup); an override may only restate it.
        requested_strategy = worker_payload.pop("cp_strategy", None)
        if requested_strategy is not None and requested_strategy != effective.get(
            "cp_strategy"
        ):
            raise ContextParallelUnsupportedError(
                f"Workers override cp_strategy={requested_strategy!r} does not match the strategy this "
                f"model requires ({effective.get('cp_strategy')!r}); drop the override or fix the model"
            )
        worker_payload.update(effective)
        # Prefill CP ranks are extra attention GPUs (folded into --tp by the
        # SGLang rules, an expanded world size on vLLM); decode CP adds none.
        if "gpus_per_worker" not in worker_payload:
            worker_payload["gpus_per_worker"] = (
                _safe_int(worker_payload.get("tensor_parallel_size"), tp)
                * _safe_int(worker_payload.get("pipeline_parallel_size"), pp)
                * _safe_int(worker_payload.get("data_parallel_size"), dp)
                * effective.get("context_parallel_size", 1)
            )
        effective_attention_backend = worker_payload.get("attention_backend")
        if effective_attention_backend is not None:
            # Task normalization promotes CLI strings to AttentionBackend
            # StrEnum members. Keep the generator bridge payload limited to
            # serialization-safe primitives after task/override merging.
            effective_attention_backend = str(effective_attention_backend)
            worker_payload["attention_backend"] = effective_attention_backend
        if effective_attention_backend == "default":
            worker_payload.pop("attention_backend")
        elif (
            task_config.primary_backend_name == "sglang"
            and effective_attention_backend == "fla"
        ):
            raise ValueError(
                f"SGLang {task_config.primary_backend_version} rejects attention_backend='fla'; "
                "use 'default' to let SGLang choose its attention backend or select a supported named backend."
            )
        return worker_payload, max(workers, 1)

    backend_name = task_config.primary_backend_name
    prefix_tokens = _safe_int(
        _series_val(result_df, "prefix", task_config.prefix), task_config.prefix
    )

    # Fetch num_gpus_per_node from system config (unless caller provided an override)
    if num_gpus_per_node is None:
        num_gpus_per_node = 8
        try:
            db = get_database(
                system=task_config.primary_system_name,
                backend=task_config.primary_backend_name,
                version=task_config.primary_backend_version,
            )
            if db and "node" in db.system_spec:
                num_gpus_per_node = db.system_spec["node"].get("num_gpus_per_node", 8)
        except Exception:
            pass

    service_cfg = {
        "model_path": task_config.primary_model_path,
        "served_model_path": task_config.primary_model_path,
        "include_frontend": True,
        "prefix": prefix_tokens,
    }
    service_cfg = _deep_merge(service_cfg, overrides.get("ServiceConfig"))
    service_cfg = apply_defaults("ServiceConfig", service_cfg, backend=backend_name)

    model_cfg = {
        "prefix": prefix_tokens,
        "is_moe": task_config.is_moe,
        "nextn": task_config.nextn,
        "nextn_accepted": task_config.nextn_accepted if task_config.nextn else None,
        "msa_sparse_implementation": _msa_sparse_implementation(task_config),
        "msa_sparse_algorithm": _msa_sparse_algorithm(task_config),
        # KDA linear-attention layers: vllm.rule caps the decode batch (see there)
        "has_kda": _model_has_kda(task_config.primary_model_path),
    }
    model_cfg = {k: v for k, v in model_cfg.items() if v is not None}
    model_cfg = _deep_merge(model_cfg, overrides.get("ModelConfig"))
    model_cfg = apply_defaults("ModelConfig", model_cfg, backend=backend_name)

    dyn_cfg = {
        "mode": task_config.serving_mode,
    }
    dyn_cfg = _deep_merge(dyn_cfg, overrides.get("DynConfig"))
    dyn_cfg = apply_defaults("DynConfig", dyn_cfg, backend=backend_name)

    generator_dynamo_version = overrides.get("generator_dynamo_version")
    k8s_cfg = {}
    k8s_cfg = _deep_merge(k8s_cfg, overrides.get("K8sConfig"))
    k8s_cfg = apply_defaults(
        "K8sConfig",
        k8s_cfg,
        backend=backend_name,
        extra_context={"generator_dynamo_version": generator_dynamo_version},
    )
    sflow_cfg = {}
    sflow_cfg = _deep_merge(sflow_cfg, overrides.get("SflowConfig"))
    sflow_cfg = apply_defaults("SflowConfig", sflow_cfg, backend=backend_name)

    worker_overrides = overrides.get("Workers", {})
    worker_count_overrides = (
        overrides.get("WorkerCounts") or overrides.get("WorkerConfig") or {}
    )

    # Recommend mode sets total_gpus to the escalation budget, not the actual
    # recommendation.  Prefer the per-row total_gpus_needed when present.
    effective_total_gpus = (
        _safe_int(_series_val(result_df, "total_gpus_needed", None), None)
        or task_config.total_gpus
    )

    if task_config.serving_mode == "agg":
        agg_params, agg_workers = _build_worker_params("", worker_overrides.get("agg"))
        if effective_total_gpus:
            tp = agg_params.get("tensor_parallel_size", 1)
            pp = agg_params.get("pipeline_parallel_size", 1)
            dp = agg_params.get("data_parallel_size", 1)
            # gpus_per_worker already counts the prefill-CP ranks.
            gpus_per_replica = agg_params.get("gpus_per_worker") or tp * pp * dp
            agg_workers = effective_total_gpus // gpus_per_replica
        prefill_params, prefill_workers = None, 0
        decode_params, decode_workers = None, 0
    else:
        agg_params, agg_workers = None, 0
        prefill_params, prefill_workers = _build_worker_params(
            "(p)", worker_overrides.get("prefill")
        )
        decode_params, decode_workers = _build_worker_params(
            "(d)", worker_overrides.get("decode")
        )

        # Scale disagg workers based on total GPU count (similar to agg mode)
        if effective_total_gpus and prefill_params and decode_params:
            p_tp = prefill_params.get("tensor_parallel_size", 1)
            p_pp = prefill_params.get("pipeline_parallel_size", 1)
            p_dp = prefill_params.get("data_parallel_size", 1)
            # gpus_per_worker already counts the prefill-CP ranks.
            prefill_gpus_per_worker = (
                prefill_params.get("gpus_per_worker") or p_tp * p_pp * p_dp
            )

            d_tp = decode_params.get("tensor_parallel_size", 1)
            d_pp = decode_params.get("pipeline_parallel_size", 1)
            d_dp = decode_params.get("data_parallel_size", 1)
            decode_gpus_per_worker = (
                decode_params.get("gpus_per_worker") or d_tp * d_pp * d_dp
            )

            # Each replica uses prefill_workers_per_replica prefill workers + decode_workers_per_replica decode workers
            # For simplicity, assume 1:1 prefill:decode ratio per replica
            gpus_per_replica = (prefill_workers * prefill_gpus_per_worker) + (
                decode_workers * decode_gpus_per_worker
            )
            if gpus_per_replica > 0:
                replicas = effective_total_gpus // gpus_per_replica
                prefill_workers = replicas * prefill_workers
                decode_workers = replicas * decode_workers

    if agg_params:
        agg_workers = _safe_int(worker_count_overrides.get("agg_workers"), agg_workers)
    if prefill_params:
        prefill_workers = _safe_int(
            worker_count_overrides.get("prefill_workers"), prefill_workers
        )
    if decode_params:
        decode_workers = _safe_int(
            worker_count_overrides.get("decode_workers"), decode_workers
        )

    # Multimodal encode workers: the default sweep models the encoder colocated
    # with prefill/agg, so no encode worker is derived here.  Inject explicit
    # workers via --generator-set Workers.encode.* + WorkerConfig.encode_workers.
    # Absent -> no encode worker, output unchanged.
    encode_override = worker_overrides.get("encode")
    encode_params = None
    encode_workers = 0
    if isinstance(encode_override, dict) and encode_override:
        encode_params = dict(encode_override)
        e_tp = _safe_int(encode_params.get("tensor_parallel_size"), 1)
        e_pp = _safe_int(encode_params.get("pipeline_parallel_size"), 1)
        e_dp = _safe_int(encode_params.get("data_parallel_size"), 1)
        encode_params.setdefault("gpus_per_worker", e_tp * e_pp * e_dp)
        encode_workers = _safe_int(worker_count_overrides.get("encode_workers"), 1)

    sla_cfg = {
        "isl": task_config.isl,
        "osl": task_config.osl,
        "ttft": _safe_float(
            _series_val(result_df, "ttft", task_config.ttft), task_config.ttft
        ),
        "tpot": _safe_float(
            _series_val(result_df, "tpot", task_config.tpot), task_config.tpot
        ),
    }
    sla_cfg = _deep_merge(sla_cfg, overrides.get("SlaConfig"))

    # Seed BenchConfig from the Task's multimodal image workload so image args
    # reach bench_run.sh / k8s_bench.yaml. Without this, image_batch_size falls
    # back to the schema default 0 and the templates emit a text-only benchmark
    # even for image workloads. Explicit BenchConfig overrides win via merge.
    image_height = getattr(task_config, "image_height", 0) or 0
    image_width = getattr(task_config, "image_width", 0) or 0
    # Default only a missing/None image count to 1. A deliberate
    # num_images_per_request=0 ("disable the image encoder", used with 448x448
    # dimensions by the web UI) must survive so the templates omit image args.
    image_batch_size = getattr(task_config, "num_images_per_request", None)
    if image_batch_size is None:
        image_batch_size = 1
    bench_cfg: dict[str, Any] = {}
    if image_height > 0 and image_width > 0:
        bench_cfg = {
            "image_batch_size": image_batch_size,
            "image_width_mean": image_width,
            "image_height_mean": image_height,
        }
    bench_cfg = _deep_merge(bench_cfg, overrides.get("BenchConfig"))

    params = collect_generator_params(
        service=service_cfg,
        k8s=k8s_cfg,
        prefill_params=prefill_params,
        decode_params=decode_params,
        agg_params=agg_params,
        prefill_workers=prefill_workers if prefill_params else 0,
        decode_workers=decode_workers if decode_params else 0,
        agg_workers=agg_workers if agg_params else 0,
        num_gpus_per_node=num_gpus_per_node,
        sla=sla_cfg,
        bench=bench_cfg,
        sflow=sflow_cfg,
        dyn_config=dyn_cfg,
        backend=backend_name,
        generator_dynamo_version=generator_dynamo_version,
        encode_params=encode_params,
        encode_workers=encode_workers if encode_params else None,
    )

    params = _deep_merge(params, overrides.get("Params"))
    # Expose SDK's system identifier to templates via NodeConfig.system_name.
    # Use primary_system_name: for disagg, the shared top-level system_name is
    # empty (phase-specific prefill/decode systems carry the value), so reading
    # system_name here would blank NodeConfig and drop all hardware facts.
    #
    # NodeConfig.system_name (and the hardware facts derived from it) is global,
    # while disagg prefill/decode can request different systems. Heterogeneous
    # placement is out of scope here, so fail fast rather than silently applying
    # the prefill system's node selectors/env to both workers.
    system_name = task_config.primary_system_name
    if task_config.serving_mode == "disagg":
        prefill_system = getattr(task_config, "prefill_system_name", system_name)
        decode_system = getattr(task_config, "decode_system_name", system_name)
        if prefill_system != decode_system:
            raise ValueError(
                "Generator artifacts currently require matching prefill/decode systems; "
                f"got prefill={prefill_system!r}, decode={decode_system!r}"
            )
    params.setdefault("NodeConfig", {})["system_name"] = system_name
    rule_name = overrides.get("rule")
    if rule_name:
        params["rule"] = rule_name
    if "preserve_engine_limits" in overrides:
        params["preserve_engine_limits"] = bool(overrides["preserve_engine_limits"])
    if overrides.get("SlurmConfig"):
        params["SlurmConfig"] = copy.deepcopy(overrides["SlurmConfig"])
    params["ModelConfig"] = model_cfg
    # Preserve LlmdConfig overrides (e.g. vllm_image, kustomize_base_path) so the
    # llm-d artifacts honor them. The bridge handles the other config sections
    # explicitly but omitted this one, so the llm-d templates fell back to their
    # defaults. Matches the naive generator's behavior.
    llmd_config = copy.deepcopy(overrides.get("LlmdConfig") or {})
    if llmd_config:
        params["LlmdConfig"] = llmd_config
    return params


def task_config_to_request(
    task_config: Task,
    result_df: pd.Series,
    generator_overrides: dict | None = None,
    num_gpus_per_node: int | None = None,
):
    """Convert a task config/result row into a typed ``GeneratorRequest``.

    Built on top of :func:`task_config_to_generator_config` so it stays
    byte-equivalent with the legacy dict path (proven by the request round-trip
    gate). The dict-returning function above is kept unchanged for the dynamo
    profiler and existing callers; this is the typed alternative used when a
    caller wants to go through ``api.generate_from_request``.
    """
    from aisim.generator.request import from_legacy_params

    params = task_config_to_generator_config(
        task_config, result_df, generator_overrides, num_gpus_per_node
    )
    # Task exposes the backend via primary_backend_name (matching the dict bridge);
    # fall back to backend_name for duck-typed/legacy callers.
    backend = getattr(task_config, "primary_backend_name", None) or getattr(
        task_config, "backend_name", None
    )
    return from_legacy_params(params, backend=backend)
