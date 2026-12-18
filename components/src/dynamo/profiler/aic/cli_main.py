# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/src/aiconfigurator/cli/main.py

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd
import yaml
from aisim_core.sdk import common, perf_database
from aisim_core.sdk.errors import (
    ExperimentOutcome,
    NoFeasibleConfigError,
    is_expected_cli_error,
)
from aisim_core.sdk.rust_engine_step import validate_engine_step_backend

from dynamo.profiler.aic.cli_utils import (
    load_match_rank,
    merge_experiment_results_by_mode,
    process_experiment_result,
)
from dynamo.profiler.aic.picking import _extract_best_latencies
from dynamo.profiler.aic.task_v2 import Task, _warn_large_ep_flag

logger = logging.getLogger(__name__)


def _get_system_data_root(system_name: str) -> str | None:
    """Resolve a system's perf-data root (the dir holding either
    <family>/<backend>/<version> or legacy <backend>/<version> subtrees)."""
    for systems_root in perf_database.get_systems_paths():
        system_yaml = os.path.join(systems_root, f"{system_name}.yaml")
        if not os.path.isfile(system_yaml):
            continue
        with open(system_yaml, encoding="utf-8") as fh:
            system_spec = yaml.safe_load(fh) or {}
        data_dir = system_spec.get("data_dir")
        if not data_dir:
            return None
        return os.path.join(systems_root, data_dir)
    return None


def _database_mode_requires_declared_perf_database(database_mode: str | None) -> bool:
    return (database_mode or "").upper() in {
        common.DatabaseMode.SILICON.name,
        common.DatabaseMode.HYBRID.name,
    }


def _resolve_version_for_matching(
    system_name: str, backend_name: str, backend_version: str | None
) -> str | None:
    """Alias-aware form of a requested version for membership checks.

    `get_supported_databases` enumerates resolved LITERALS, so every
    comparison against it must resolve the requested alias per
    (system, backend) first — otherwise `--backend-version current` is
    rejected while its literal passes. Raw versions pass through untouched
    (allow_unlisted: matching decides membership, not the slot gate);
    unresolvable aliases (gate off / slot unpopulated) fall back to the raw
    string so the membership check fails with the normal guidance.
    """
    if backend_version is None:
        return None
    try:
        return perf_database.resolve_query_version(
            system_name, backend_name, backend_version, allow_unlisted=True
        )
    except (ValueError, KeyError):
        return backend_version


def _ensure_backend_version_available(
    system_name: str,
    backend_name: str,
    backend_version: str | None = None,
) -> None:
    """
    Validate that the backend is supported for the given system and version.

    Args:
        system_name: System name (e.g., 'gb200_sxm')
        backend_name: Backend name (e.g., 'vllm')
        backend_version: Backend database version. Default is None, which means latest version.
    Raises:
        SystemExit: If the backend is not supported for the given system and version.
    """
    supported = perf_database.get_supported_databases()
    backends = supported.get(system_name, {}).keys()
    if backend_name not in backends:
        logger.error(
            "Backend %s is not supported for system %s. Supported backends: %s",
            backend_name,
            system_name,
            ", ".join(sorted(backends)),
        )
        raise SystemExit(1)

    versions = supported.get(system_name, {}).get(backend_name, [])
    if backend_version in ("current", "previous", "next"):
        # An alias that fails to resolve deserves the alias-specific error
        # ("has no 'previous' version; available slots: ..."), not the
        # generic missing-directory guidance that circularly suggests aliases.
        try:
            backend_version = perf_database.resolve_query_version(
                system_name, backend_name, backend_version
            )
        except ValueError as e:
            # User-facing gate message: no traceback wanted, so not
            # logger.exception.
            logger.error("%s", e)  # noqa: TRY400
            raise SystemExit(1) from e
    else:
        backend_version = _resolve_version_for_matching(
            system_name, backend_name, backend_version
        )
    if backend_version is None or backend_version in versions:
        return

    # Old-style raw-version escape: the loader-level unlisted-version gate
    # (perf_database resolve) honors this variable; the precheck must not be
    # stricter than the loader, or the documented escape is unreachable.
    if os.environ.get("AIC_ALLOW_UNLISTED_VERSIONS", "").lower() in (
        "1",
        "true",
        "yes",
    ):
        logger.warning(
            "AIC_ALLOW_UNLISTED_VERSIONS is set: querying raw version %s/%s on %s "
            "outside the queryable slots %s. This data is not maintained to the "
            "queryable bar; results may have partial op coverage.",
            backend_name,
            backend_version,
            system_name,
            versions,
        )
        return

    systems_paths = perf_database.get_systems_paths()
    systems_paths_display = ", ".join(systems_paths) if systems_paths else "<none>"

    logger.error(
        "No perf database for system=%s backend=%s version=%s.",
        system_name,
        backend_name,
        backend_version,
    )
    system_data_root = _get_system_data_root(system_name)
    if system_data_root:
        logger.error(
            "Searched: %s (backend=%s, version=%s; both family-first <family>/<backend>/<version> "
            "and legacy <backend>/<version> layouts)",
            system_data_root,
            backend_name,
            backend_version,
        )
    logger.error("Configured systems paths: %s", systems_paths_display)
    if versions:
        logger.error("Available versions: %s", ", ".join(versions))
        logger.error(
            "Fix: switch --backend-version to one of the available slot versions "
            "or the aliases current / previous / next, or remove "
            "--backend-version to use current. Versions outside the slots "
            "are data coordinates, not queryable versions "
            "(see systems/query_versions.yaml).",
        )
        logger.error(
            "Old-style raw-version query (data outside the slots is not "
            "maintained to the queryable bar): re-run the same command with "
            "AIC_ALLOW_UNLISTED_VERSIONS=1.",
        )
    else:
        logger.error("Available versions: none")
        logger.error(
            "Fix: no database was found for system=%s backend=%s in current --systems-paths.",
            system_name,
            backend_name,
        )
        logger.error(
            "Try adding a path that contains this database via --systems-paths. "
            'Example: --systems-paths "default,/path/to/extra/systems".'
        )
    raise SystemExit(1)


def build_default_tasks(
    model_path: str,
    total_gpus: int,
    system: str,
    decode_system: str | None = None,
    backend: str = "trtllm",
    backend_version: str | None = None,
    database_mode: str = "SILICON",
    transfer_policy: str | list | None = None,
    isl: int = 4000,
    osl: int = 1000,
    image_height: int = 0,
    image_width: int = 0,
    num_images: int = 1,
    enable_encoder_dp: bool = True,
    enable_epd: bool = False,
    encoder_tp: list[int] | None = None,
    encoder_system: str | None = None,
    encoder_latency_correction: float = 1.0,
    ttft: float = 2000.0,
    tpot: float = 30.0,
    request_latency: float | None = None,
    prefix: int = 0,
    nextn: int | str = 0,
    nextn_accepted: float | None = None,
    enable_chunked_prefill: bool = False,
    free_gpu_memory_fraction: float | None = None,
    max_seq_len: int | None = None,
    enable_wideep: bool = False,
    moe_backend: str | None = None,
    attention_backend: str | None = None,
    engine_step_backend: str | None = None,
    forward_model: str | None = None,
    serving_mode: str = "auto",
    video_height: int = 0,
    video_width: int = 0,
    video_frames: int = 0,
    num_videos: int = 0,
    num_video_tokens: int = 0,
) -> dict[str, Task]:
    """Build task configs for the selected default-mode serving modes.

    Args:
        model_path: HuggingFace model path or local path.
        total_gpus: Total number of GPUs for deployment.
        system: System name (GPU type).
        decode_system: System for disagg decode workers. Defaults to `system`.
        backend: Backend name ('trtllm', 'sglang', 'vllm', 'auto').
            Use 'auto' to sweep across all backends.
        backend_version: Backend database version. Default is latest.
        database_mode: Database mode for performance estimation.
        isl: Input sequence length.
        osl: Output sequence length.
        video_height: Video frame height in pixels.
        video_width: Video frame width in pixels.
        video_frames: Frames per video.
        num_videos: Number of videos per request.
        num_video_tokens: Explicit post-merge tokens per video. Requires
            ``video_frames``; zero derives the token count from dimensions.
        ttft: Time to first token target in ms.
        tpot: Time per output token target in ms.
        request_latency: Optional end-to-end request latency target (ms).
        prefix: Prefix cache length.
        nextn: MTP draft length, or ``"auto"`` to use the checkpoint's
            ``num_nextn_predict_layers`` (absent/0 keeps MTP disabled).
            Default 0 (disabled); never enabled implicitly.
        nextn_accepted: Average accepted draft tokens per decode step
            (0 <= nextn_accepted <= nextn). Required when the draft depth
            resolves to > 0; never inferred.
        enable_chunked_prefill: Whether to enable chunked prefill for finer context token sweep.
        enable_wideep: DEPRECATED and ignored (warns once): large-EP is explored
            automatically from data coverage inside the single MoE task per
            serving mode. Restrict with *_moe_ep_candidates in an exp YAML.
        moe_backend: Explicit SGLang MoE backend override ('deepep_moe' is
            deprecated and ignored; 'megamoe' is a real kernel selection).
        engine_step_backend: Engine-step latency backend. The compiled Rust
            engine is the only step executor; "rust" is the only accepted
            value (the deprecated "python" no-op was removed).
        forward_model: Forward-pass modeling mode ("op_level" or "fpm"). None
            keeps the default. Both evaluate on the compiled engine ("fpm"
            through its native FpmForward operation).
        serving_mode: Serving modes to build. ``"auto"`` and ``"all"`` both build
            agg and disagg, and an explicit mode builds only that mode.

    Returns:
        Task objects keyed by serving mode and, when requested, backend.
    """
    engine_step_backend = validate_engine_step_backend(engine_step_backend)

    # Deprecated large-EP knobs: warn once, then ignore (the flag is NOT
    # forwarded to the tasks; an explicit moe_backend value still passes
    # through unchanged — 'deepep_moe' is inert in modeling, 'megamoe' real).
    if enable_wideep:
        _warn_large_ep_flag("enable_wideep")
    if moe_backend == "deepep_moe":
        _warn_large_ep_flag("moe_backend=deepep_moe")

    decode_system = decode_system or system
    if serving_mode not in ("auto", "all", "agg", "disagg"):
        raise ValueError(
            f"Invalid serving_mode: {serving_mode!r}. Use 'auto', 'all', 'agg', or 'disagg'."
        )
    if serving_mode in ("auto", "all"):
        modes_to_sweep = {"agg", "disagg"}
    else:
        modes_to_sweep = {serving_mode}
    if enable_epd and not (modes_to_sweep & {"agg", "disagg"}):
        raise ValueError("enable_epd requires an agg or disagg experiment.")
    needs_disagg = "disagg" in modes_to_sweep

    backends_to_sweep = (
        [b.value for b in common.BackendName] if backend == "auto" else [backend]
    )
    if backend == "auto" and moe_backend == "megamoe":
        backends_to_sweep = [common.BackendName.sglang.value]

    if backend == "auto":
        supported = perf_database.get_supported_databases()
        available = []
        requires_declared_perf_database = (
            _database_mode_requires_declared_perf_database(database_mode)
        )
        for backend_name in backends_to_sweep:
            sys_backends = supported.get(system, {})
            if not requires_declared_perf_database:
                sys_versions = sys_backends.get(backend_name, [])
                resolved_bv = _resolve_version_for_matching(
                    system, backend_name, backend_version
                )
                if not sys_versions:
                    logger.warning(
                        "No measured database for backend %s on system=%s; including it for %s estimates.",
                        backend_name,
                        system,
                        database_mode,
                    )
                elif resolved_bv is not None and resolved_bv not in sys_versions:
                    logger.warning(
                        "No measured database version %s for backend %s on system=%s; including it for %s estimates.",
                        backend_version,
                        backend_name,
                        system,
                        database_mode,
                    )
                available.append(backend_name)
                continue
            if backend_name not in sys_backends:
                logger.warning(
                    "Skipping backend %s: not supported for system %s.",
                    backend_name,
                    system,
                )
                continue
            if backend_version is not None and _resolve_version_for_matching(
                system, backend_name, backend_version
            ) not in sys_backends.get(backend_name, []):
                logger.warning(
                    "Skipping backend %s: version %s not available for system %s.",
                    backend_name,
                    backend_version,
                    system,
                )
                continue
            available.append(backend_name)
        if not available:
            logger.error(
                "No backends available for system %s. Supported backends: %s",
                system,
                ", ".join(sorted(supported.get(system, {}).keys())),
            )
            raise SystemExit(1)
        backends_to_sweep = available
    elif _database_mode_requires_declared_perf_database(database_mode):
        _ensure_backend_version_available(system, backend, backend_version)
        if needs_disagg and decode_system != system:
            _ensure_backend_version_available(decode_system, backend, backend_version)
    else:
        supported = perf_database.get_supported_databases()
        systems_to_check = [("system", system)]
        if needs_disagg:
            systems_to_check = [("prefill", system), ("decode", decode_system)]
        for role, sys_name in systems_to_check:
            versions = supported.get(sys_name, {}).get(backend, [])
            resolved_bv = _resolve_version_for_matching(
                sys_name, backend, backend_version
            )
            if resolved_bv is not None and versions and resolved_bv not in versions:
                logger.warning(
                    "No measured database version %s for %s system=%s backend=%s; using %s estimates.",
                    backend_version,
                    role,
                    sys_name,
                    backend,
                    database_mode,
                )
            elif not versions:
                logger.warning(
                    "No measured database for %s system=%s backend=%s; using estimate-only version with %s mode.",
                    role,
                    sys_name,
                    backend,
                    database_mode,
                )

    def _disagg_backend_available(backend_name: str) -> bool:
        if (
            decode_system == system
            or not _database_mode_requires_declared_perf_database(database_mode)
        ):
            return True
        supported = perf_database.get_supported_databases()
        decode_versions = supported.get(decode_system, {}).get(backend_name, [])
        if not decode_versions:
            logger.warning(
                "Skipping disagg for backend %s: not supported for decode system %s.",
                backend_name,
                decode_system,
            )
            return False
        if (
            backend_version is not None
            and _resolve_version_for_matching(
                decode_system, backend_name, backend_version
            )
            not in decode_versions
        ):
            logger.warning(
                "Skipping disagg for backend %s: version %s not available for decode system %s.",
                backend_name,
                backend_version,
                decode_system,
            )
            return False
        return True

    global_kwargs: dict[str, Any] = {
        "isl": isl,
        "osl": osl,
        "prefix": prefix,
        "ttft": ttft,
        "tpot": tpot,
        "request_latency": request_latency,
        "total_gpus": total_gpus,
        "database_mode": database_mode,
        "transfer_policy": transfer_policy,
        "free_gpu_memory_fraction": free_gpu_memory_fraction,
        "max_seq_len": max_seq_len,
        "attention_backend": attention_backend,
        "engine_step_backend": engine_step_backend,
    }
    if forward_model is not None:
        global_kwargs["forward_model"] = forward_model
    if nextn == "auto" or (isinstance(nextn, int) and nextn > 0):
        global_kwargs["nextn"] = nextn
        global_kwargs["nextn_accepted"] = nextn_accepted

    if image_height or image_width or (num_images and num_images != 1):
        global_kwargs["image_height"] = image_height
        global_kwargs["image_width"] = image_width
        global_kwargs["num_images_per_request"] = num_images
    if video_height or video_width or video_frames or num_videos or num_video_tokens:
        global_kwargs["video_height"] = video_height
        global_kwargs["video_width"] = video_width
        global_kwargs["video_frames"] = video_frames
        global_kwargs["num_videos_per_request"] = num_videos
        global_kwargs["num_video_tokens"] = num_video_tokens
    if not enable_encoder_dp:
        global_kwargs["enable_encoder_dp"] = False

    def _sglang_moe_backend_override(backend_name: str) -> str | None:
        # An explicit --moe-backend applies to SGLang tasks only (matches the
        # legacy behavior); the deprecated enable_wideep flag no longer spells
        # deepep_moe here — large EP is coverage-driven inside the one task.
        if backend_name != common.BackendName.sglang.value:
            return None
        return moe_backend

    def _make_agg(backend_name: str, moe_backend_value: str | None) -> Task:
        return Task(
            serving_mode="agg",
            model_path=model_path,
            system_name=system,
            backend_name=backend_name,
            backend_version=backend_version,
            enable_chunked_prefill=enable_chunked_prefill,
            moe_backend=moe_backend_value,
            enable_epd=enable_epd,
            encoder_tp_candidates=encoder_tp,
            encoder_system_name=encoder_system,
            encoder_latency_correction=encoder_latency_correction,
            **global_kwargs,
        )

    def _make_disagg(backend_name: str, moe_backend_value: str | None) -> Task:
        return Task(
            serving_mode="disagg",
            prefill_model_path=model_path,
            decode_model_path=model_path,
            prefill_system_name=system,
            decode_system_name=decode_system,
            prefill_backend_name=backend_name,
            decode_backend_name=backend_name,
            prefill_backend_version=backend_version,
            decode_backend_version=backend_version,
            prefill_enable_chunked_prefill=enable_chunked_prefill,
            moe_backend=moe_backend_value,
            enable_epd=enable_epd,
            encoder_tp_candidates=encoder_tp,
            encoder_system_name=encoder_system,
            encoder_latency_correction=encoder_latency_correction,
            **global_kwargs,
        )

    # ONE task per (model, serving mode): the flag-driven wideep/non-wideep
    # variants and the flag-conditioned extra SGLang DeepEP sweeps are gone.
    # Each MoE task auto-explores the fused AND (when perf data covers the
    # model shape) the multi-node large-EP regimes per parallel tuple, so the
    # frontier is the union of what the removed variants produced.
    tasks: dict[str, Task] = {}

    for backend_name in backends_to_sweep:
        backend_moe = _sglang_moe_backend_override(backend_name)

        if "agg" in modes_to_sweep:
            exp_name = f"agg_{backend_name}" if backend == "auto" else "agg"
            tasks[exp_name] = _make_agg(backend_name, backend_moe)

        if "disagg" not in modes_to_sweep:
            continue
        if not _disagg_backend_available(backend_name):
            continue
        if total_gpus < 2:
            logger.warning("Skipping disagg since it requires at least 2 GPUs.")
            continue

        exp_name = f"disagg_{backend_name}" if backend == "auto" else "disagg"
        tasks[exp_name] = _make_disagg(backend_name, backend_moe)

    if not tasks:
        logger.error(
            "No task configs could be built for serving_mode=%s.", serving_mode
        )
        raise SystemExit(1)
    return tasks


def _execute_tasks(
    tasks: dict[str, Task],
    mode: str,
    top_n: int = 5,
    target_request_rate: float | None = None,
    target_concurrency: float | None = None,
    max_total_gpus: int | None = None,
    strict_sla: bool = False,
    inclusive_tpot: bool = False,
    parallel_experiments: bool = False,
) -> tuple[
    str,
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, float],
    dict[str, dict[str, float]],
    dict[str, ExperimentOutcome],
]:
    """
    Execute task configs and return the chosen experiment, best configs, results, best
    throughputs, and estimated latencies.

    Args:
        tasks: Dictionary mapping experiment names to Task objects to execute.
        mode: Execution mode ('default' or 'exp').
        top_n: Number of top configurations to return for each experiment.
        target_request_rate: If set, activates load-match picking (minimize
            GPUs for the given request rate in req/s).
        target_concurrency: If set, activates load-match picking (minimize
            GPUs for the given number of concurrent requests).
        max_total_gpus: Optional upper bound on total GPUs for load-match.
        strict_sla: When True, enforce both TTFT and TPOT SLA constraints
            during picking.
        inclusive_tpot: When True, replace TPOT in terminal and CSV output
            with (ttft + tpot * (osl - 1)) / osl.

    Returns:
        tuple:
            - The experiment name with the overall best throughput ("chosen experiment").
            - Dictionary of best config DataFrames per experiment (or per serving mode if merged).
            - Dictionary of Pareto frontier DataFrames per experiment (or mode).
            - Dictionary of best throughput values per experiment (or mode).
            - Dictionary of estimated latencies per experiment. Each value is a
              dict with keys ``"ttft"``, ``"tpot"``, ``"request_latency"``
              extracted from the rank-1 config.
    """
    results: dict[str, dict[str, pd.DataFrame]] = {}
    outcomes: dict[str, ExperimentOutcome] = {}
    start_time = time.time()

    def _run_one(exp_name: str, task) -> tuple[str, dict | None, ExperimentOutcome]:
        """Run a single experiment and return (name, result_or_None, outcome)."""
        try:
            logger.info("Starting experiment: %s", exp_name)
            logger.debug("Task config: \n%s", task.to_yaml())
            pareto_df = task.run()
            if pareto_df is not None and not pareto_df.empty:
                logger.info(
                    "Experiment %s completed with %d results.", exp_name, len(pareto_df)
                )
                return exp_name, {"pareto_df": pareto_df}, ExperimentOutcome(exp_name)
            db_mode = getattr(task, "database_mode", None)
            hybrid_hint = (
                " For frontier/new models without silicon data, try --database-mode HYBRID."
                if db_mode == common.DatabaseMode.SILICON.name
                else ""
            )
            # Load-target runs (recommend / auto-recommend) manage the GPU budget
            # internally, so --total-gpus advice would point at an ignored flag.
            gpu_hint = (
                "(2) the model does not fit — try a quantized model; "
                if target_request_rate is not None or target_concurrency is not None
                else "(2) the model does not fit — try a larger --total-gpus value or a quantized model; "
            )
            msg = (
                f"Experiment {exp_name} returned no results. Possible causes: "
                "(1) TTFT/TPOT constraints are too tight — try relaxing --ttft or --tpot; "
                f"{gpu_hint}"
                f"(3) no perf data in the database for this configuration.{hybrid_hint}"
            )
            logger.warning(msg)
            return exp_name, None, ExperimentOutcome(exp_name)
        except NoFeasibleConfigError as exc:
            msg = f"Experiment {exp_name} found no SLA-feasible configuration: {exc}"
            logger.warning(msg)
            return exp_name, None, ExperimentOutcome(exp_name, error=exc)
        except Exception as exc:
            if is_expected_cli_error(exc):
                logger.log(
                    logging.ERROR, "Error running experiment %s: %s", exp_name, exc
                )
                logger.debug("Traceback for experiment %s", exp_name, exc_info=True)
            else:
                logger.exception("Error running experiment %s", exp_name)
            return exp_name, None, ExperimentOutcome(exp_name, error=exc)

    if parallel_experiments and len(tasks) >= 2:
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futures = {pool.submit(_run_one, n, t): n for n, t in tasks.items()}
            for future in as_completed(futures):
                exp_name, task_result, outcome = future.result()
                outcomes[exp_name] = outcome
                if task_result is not None:
                    results[exp_name] = task_result
    else:
        for exp_name, task in tasks.items():
            exp_name, task_result, outcome = _run_one(exp_name, task)
            outcomes[exp_name] = outcome
            if task_result is not None:
                results[exp_name] = task_result

    if len(results) < 1:
        first_config = next(iter(tasks.values()), None)
        db_mode = getattr(first_config, "database_mode", None) if first_config else None
        if db_mode == common.DatabaseMode.SILICON.name:
            logger.error(
                "No successful experiment runs to compare. "
                "If this is a frontier or newly-released model, retry with --database-mode HYBRID "
                "to extend coverage beyond the silicon database."
            )
        else:
            logger.error("No successful experiment runs to compare.")
        for outcome in outcomes.values():
            if outcome.error is not None:
                logger.error(
                    "  -> Experiment %s failed: %s", outcome.experiment, outcome.error
                )
        return "none", {}, {}, {}, {}, outcomes

    best_configs: dict[str, pd.DataFrame] = {}
    best_throughputs: dict[str, float] = {}
    best_latencies: dict[str, dict[str, float]] = {}
    pareto_fronts: dict[str, pd.DataFrame | None] = {}
    pareto_x_axis: dict[str, str] = {}
    for name, task_result in results.items():
        task = tasks[name]
        (
            best_config_df,
            best_throughput,
            pareto_frontier_df,
            x_axis_col,
            latencies,
        ) = process_experiment_result(
            task,
            task_result,
            top_n,
            target_request_rate=target_request_rate,
            target_concurrency=target_concurrency,
            max_total_gpus=max_total_gpus,
            strict_sla=strict_sla,
        )
        best_configs[name] = best_config_df
        best_throughputs[name] = best_throughput
        best_latencies[name] = latencies
        pareto_fronts[name] = pareto_frontier_df
        pareto_x_axis[name] = x_axis_col

    if mode == "default" and len(tasks) > 2:
        (
            best_configs,
            best_throughputs,
            pareto_fronts,
            pareto_x_axis,
        ) = merge_experiment_results_by_mode(
            tasks, best_configs, pareto_fronts, pareto_x_axis, top_n
        )

        best_latencies = {
            name: _extract_best_latencies(df)
            for name, df in best_configs.items()
            if not df.empty
        }

    if target_request_rate is not None or target_concurrency is not None:
        ranks = {}
        for name, df in best_configs.items():
            if not df.empty:
                row = df.iloc[0]
                ranks[name] = load_match_rank(row, tasks[row.get("_task_key", name)])
        chosen_exp = min(ranks, key=ranks.__getitem__, default="none")
    else:
        chosen_exp = max(
            best_throughputs, key=best_throughputs.__getitem__, default="none"
        )

    end_time = time.time()
    logger.info("All experiments completed in %.2f seconds", end_time - start_time)

    return (
        chosen_exp,
        best_configs,
        pareto_fronts,
        best_throughputs,
        best_latencies,
        outcomes,
    )
