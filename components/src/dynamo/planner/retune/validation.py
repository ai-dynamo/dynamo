# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks of ``PlannerConfig.retune`` that need the replay, router or DGDR.

``PlannerConfig`` runs them through ``config/retune_extension.py`` when it
validates a configuration with a ``retune`` section.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from aisim.config.common import Choices

from dynamo.planner.config.planner_config import (
    DgdrExecutorConfig,
    PlannerConfig,
    RetuneConfig,
    RetuneObjective,
    is_multiple_of,
)
from dynamo.planner.retune.domains import (
    describe_grid,
    expand_planner_domain,
    expand_router_domain,
    grid_size,
    parse_retune_section,
    required_history_seconds,
    throughput_intervals,
)

# The objectives that divide by provisioned GPUs; with scaling, the others
# favor the candidates that provision the most.
RETUNE_PER_GPU_OBJECTIVES: tuple[RetuneObjective, ...] = (
    "GoodputPerGPU",
    "ThroughputPerGPU",
)
# Live retune (``retune.executor: dgdr``) limits. A sweep must end this long
# before the next window's launch: harvest, the decision write and clean-up
# run in that margin.
DGDR_TIMEOUT_MARGIN_SECONDS = 600.0
# DGDR v1beta2 ``spec.recommendation.maxCandidates`` maximum: one Request (a
# grid shard) carries at most this many router points.
DGDR_MAX_SHARD_POINTS = 100
# History buckets per throughput interval one DGDR Request carries as its
# inner planners' load-predictor warmup (Scenario 2), and each Candidate
# again as its replayable config: it bounds the objects' size.
DGDR_MAX_WARMUP_BUCKETS = 1024
# Router knobs a DGDR v1beta2 Request can search, by public name
# (``contracts.DGDR_ROUTER_KNOBS``); the Request's router section has no
# place for the retune extension knobs.
_DGDR_ROUTER_SECTION_KEYS = frozenset(
    {
        "overlap_score_credit",
        "prefill_load_scale",
        "temperature",
        "policy",
        "prefill_load_model",
    }
)
_DGDR_ENGINE_MODES = {"agg": "aggregated", "disagg": "disaggregated"}
_DGDR_ENGINE_ROLES = {"agg": ("aggregated",), "disagg": ("prefill", "decode")}
# ``parallelism.preset`` entry keys: AISimulate requires all of these plus
# ``replicas``, which the executor sets from the DGD spec at each launch.
_DGDR_PRESET_KEYS = ("tensor", "pipeline", "attention_data", "moe_tensor", "moe_expert")
# The pinned AISimulate recommend runs prefill_context only at 1, and its
# preset entry schema has no decode_context. When the pin moves, update this
# tuple together with _validate_dgdr_parallelism (its decode_context branch,
# the "optionally prefill_context: 1" message and the prefill_context == 1
# check), test_pinned_aisimulate_rejects_decode_context and the preset rules
# in docs/fern/pages/kubernetes/auto-deployment/planner-live-retune.md.
_DGDR_PRESET_OPTIONAL_KEYS = ("prefill_context",)
# Scheduler knobs AISimulate searches over a default domain when omitted.
_DGDR_SCHEDULER_KNOBS = ("max_batched_tokens", "max_sequences")


def dgdr_rounds(points: int, parallelism: int) -> int:
    """Evaluation rounds of a DGDR Run that scores ``points`` candidates.

    The AISimulate optimizer evaluates the first candidate alone, then
    ``parallelism`` candidates at a time.
    """

    if points < 1:
        raise ValueError(f"a DGDR shard has at least one point, got {points}")
    if parallelism < 1:
        raise ValueError(f"parallelism must be at least 1, got {parallelism}")
    return 1 + math.ceil((points - 1) / parallelism)


def dgdr_need_seconds(
    points: int,
    dgdr: DgdrExecutorConfig,
    *,
    needs_cut: bool,
    needs_history: bool = False,
) -> float:
    """Wall-clock seconds one DGDR shard of ``points`` candidate points needs.

    ``cut_budget`` (when the window file must still be cut) + another
    ``cut_budget`` (when the history must still be read and the predictor
    pre-sweep run, Scenario 2) + Run Job start-up +
    ``dgdr_rounds(points, run.parallelism)`` rounds of
    ``candidate_timeout``. ``parallelism`` is the configured value; Job
    resources may lower it, so this is optimistic.
    """

    rounds = dgdr_rounds(points, dgdr.run.parallelism)
    cut = dgdr.cut_budget_seconds if needs_cut else 0.0
    history = dgdr.cut_budget_seconds if needs_history else 0.0
    return (
        cut
        + history
        + dgdr.job_startup_seconds
        + rounds * dgdr.run.candidate_timeout_seconds
    )


def balanced_shard_parts(
    sizes: Sequence[int], max_shards: int, *, parallelism: int
) -> tuple[int, ...]:
    """How many chunks to cut each router grid dimension into for DGDR sharding.

    ``sizes`` are the value counts of the grid dimensions. Cutting dimension
    ``i`` into ``parts[i]`` contiguous chunks whose sizes differ by at most
    one gives ``prod(parts)`` Cartesian shards, the largest with
    ``largest_shard_points(sizes, parts)`` points. Of the parts with
    ``prod(parts) <= max_shards``, returns the one that minimizes, in order:

    1. whether the largest shard exceeds ``DGDR_MAX_SHARD_POINTS``, and when
       every split does, its points (so the caller reports the smallest);
    2. the largest shard's wall time, its ``dgdr_rounds`` with
       ``parallelism``;
    3. the shard count, the largest shard's points, then the parts.

    P13 calls it with ``parallelism=run.parallelism``; the live executor
    must plan each window's shards with the same call, so that both see the
    same largest shard. The default 3 x 9 x 4 grid with ``max_shards=3`` and
    ``parallelism=8`` gives ``(1, 3, 1)``, three shards of 36 points.
    """

    if max_shards < 1:
        raise ValueError(f"max_shards must be at least 1, got {max_shards}")
    if any(size < 1 for size in sizes):
        raise ValueError(f"every grid dimension needs a value, got sizes {sizes}")
    if parallelism < 1:
        raise ValueError(f"parallelism must be at least 1, got {parallelism}")

    def splits(index: int, budget: int):
        if index == len(sizes):
            yield ()
            return
        for part in range(1, min(sizes[index], budget) + 1):
            for rest in splits(index + 1, budget // part):
                yield (part, *rest)

    def rank(parts: tuple[int, ...]) -> tuple[Any, ...]:
        largest = largest_shard_points(sizes, parts)
        if largest > DGDR_MAX_SHARD_POINTS:
            return (True, largest, math.prod(parts), parts)
        rounds = dgdr_rounds(largest, parallelism)
        return (False, rounds, math.prod(parts), largest, parts)

    return min(splits(0, max_shards), key=rank)


def largest_shard_points(sizes: Sequence[int], parts: Sequence[int]) -> int:
    """Points in the largest shard of ``balanced_shard_parts``' split."""

    return math.prod(
        math.ceil(size / part) for size, part in zip(sizes, parts, strict=True)
    )


def _validate_dgdr_engine(
    engine: Mapping[str, Any], planner_mode: str, backend: str
) -> None:
    """P5: ``retune.dgdr.engine`` pins one engine with scalars only.

    The section is the Request's ``inputOverrides.engine`` merge patch, so
    any AISimulate search domain left in it (a ``choices`` or ``range``
    mapping, a parallelism preset list or a default domain) would make the
    Run search engine settings next to the router knobs. A written
    ``backend`` must be the deployed one (``PlannerConfig.backend``), which
    every Request names and which fills an omitted ``backend``.
    """

    name = "retune.dgdr.engine"
    _check_dgdr_engine_scalars(engine, (name,))
    written = engine.get("backend")
    if written is not None and written != backend:
        raise ValueError(
            f"{name}.backend {written!r} differs from the deployed backend "
            f"{backend!r} (P5); remove it or set it to {backend!r}"
        )
    expected_mode = _DGDR_ENGINE_MODES[planner_mode]
    if engine.get("mode") != expected_mode:
        raise ValueError(
            f"{name}.mode must be {expected_mode!r} for planner mode "
            f"{planner_mode!r} (P5), got {engine.get('mode')!r}; an omitted mode "
            "searches both aggregated and disaggregated engines"
        )
    for key, owner in (("model", "model"), ("hardware", "sku")):
        if key in engine:
            raise ValueError(
                f"{name}.{key} would override the Request's typed field (P5); "
                f"set retune.dgdr.{owner} instead"
            )
    workers = engine.get("workers")
    if not isinstance(workers, Mapping):
        raise ValueError(
            f"{name}.workers must be a mapping that pins every worker role of "
            f"planner mode {planner_mode!r} (P5)"
        )
    used = _DGDR_ENGINE_ROLES[planner_mode]
    for role, worker in workers.items():
        if role not in used and worker is not None:
            raise ValueError(
                f"{name}.workers.{role} is not a worker role of planner mode "
                f"{planner_mode!r}; write it as null or remove it (P5)"
            )
    for role in used:
        path = f"{name}.workers.{role}"
        worker = workers.get(role)
        if not isinstance(worker, Mapping):
            raise ValueError(
                f"{path} is required for planner mode {planner_mode!r} (P5)"
            )
        _validate_dgdr_parallelism(worker.get("parallelism"), f"{path}.parallelism")
        scheduler = worker.get("scheduler")
        scheduler = scheduler if isinstance(scheduler, Mapping) else {}
        for knob in _DGDR_SCHEDULER_KNOBS:
            if not _is_positive_int(scheduler.get(knob)):
                raise ValueError(
                    f"{path}.scheduler.{knob} must be a positive integer (P5); "
                    "omitted, AISimulate searches its default domain"
                )


def _validate_dgdr_parallelism(parallelism: Any, path: str) -> None:
    preset = parallelism.get("preset") if isinstance(parallelism, Mapping) else None
    if not (
        isinstance(preset, list) and len(preset) == 1 and isinstance(preset[0], Mapping)
    ):
        raise ValueError(
            f"{path}.preset must be a list of exactly one mapping with "
            f"{', '.join(_DGDR_PRESET_KEYS)} (P5); got {preset!r}"
        )
    others = sorted(set(parallelism) - {"preset"})
    if others:
        raise ValueError(
            f"{path} sets {others} next to preset; pin the parallelism in the "
            "single preset entry (P5)"
        )
    entry = preset[0]
    if "decode_context" in entry:
        raise ValueError(
            f"{path}.preset[0].decode_context is not accepted (P5); the pinned "
            "AISimulate preset schema has no decode_context"
        )
    missing = [key for key in _DGDR_PRESET_KEYS if key not in entry]
    unknown = sorted(
        set(entry) - set(_DGDR_PRESET_KEYS) - set(_DGDR_PRESET_OPTIONAL_KEYS)
    )
    if missing or unknown:
        raise ValueError(
            f"{path}.preset[0] must set exactly {', '.join(_DGDR_PRESET_KEYS)} "
            "and optionally prefill_context: 1 "
            f"(P5); missing={missing}, unknown={unknown}"
        )
    for key, value in entry.items():
        if not _is_positive_int(value):
            raise ValueError(
                f"{path}.preset[0].{key} must be a positive integer (P5), got {value!r}"
            )
    if entry.get("prefill_context", 1) != 1:
        raise ValueError(
            f"{path}.preset[0].prefill_context must be 1 or omitted (P5); "
            "AISimulate recommend rejects context parallelism above 1, "
            f"got {entry['prefill_context']!r}"
        )


def _check_dgdr_engine_scalars(value: Any, path: tuple[str, ...]) -> None:
    dotted = ".".join(path)
    if isinstance(value, Mapping):
        domain = sorted({"choices", "range"} & set(value))
        if domain:
            raise ValueError(
                f"{dotted} is a search domain ({domain[0]}); every "
                "retune.dgdr.engine value must be a scalar (P5)"
            )
        for key, item in value.items():
            if key == "replicas":
                raise ValueError(
                    f"{dotted}.replicas must not be set: the DGD spec provides "
                    "replicas at each launch (P5)"
                )
            _check_dgdr_engine_scalars(item, (*path, str(key)))
    elif isinstance(value, list):
        # Only workers.<role>.parallelism.preset is a list; its shape is
        # checked per used role.
        if not (
            len(path) == 5
            and path[1] == "workers"
            and path[3:] == ("parallelism", "preset")
        ):
            raise ValueError(
                f"{dotted} is a list; every retune.dgdr.engine value except "
                "workers.<role>.parallelism.preset must be a scalar (P5)"
            )
        for index, item in enumerate(value):
            _check_dgdr_engine_scalars(item, (*path[:-1], f"{path[-1]}[{index}]"))
    elif value is not None and not isinstance(value, (str, int, float)):
        raise ValueError(f"{dotted} must be a scalar, got {type(value).__name__} (P5)")


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def validate(config: PlannerConfig) -> None:
    """Check ``config.retune`` against the rest of the planner configuration.

    ``retune`` is never modified: ``history_seconds=None`` is resolved by
    the retune controller, and the search domains stay as written
    (``retune.domains`` expands them wherever the grid is needed).
    """

    retune = config.retune
    if retune is None:
        return
    if config.mode not in ("agg", "disagg"):
        raise ValueError(
            f"retune requires mode='agg' or mode='disagg', got {config.mode!r}"
        )
    if retune.executor == "dgdr":
        # Before the domain expansion, whose errors assume replay.
        _validate_live_retune(config, retune)
    if config.scaling_enabled() and retune.objective not in RETUNE_PER_GPU_OBJECTIVES:
        raise ValueError(
            f"retune.objective {retune.objective!r} does not divide by "
            "GPUs, so with load or throughput scaling it favors the "
            "candidates that provision the most GPUs; use "
            f"{' or '.join(RETUNE_PER_GPU_OBJECTIVES)}, or retune with "
            "fixed replicas (enable_load_scaling and "
            "enable_throughput_scaling both false)"
        )
    if not is_multiple_of(
        retune.interval_seconds, config.scheduling.scale_interval_seconds
    ):
        raise ValueError(
            "retune.interval_seconds must be a multiple of "
            "scheduling.scale_interval_seconds "
            f"({config.scheduling.scale_interval_seconds}s)"
        )
    planner_domain = expand_planner_domain(config)
    router_domain = expand_router_domain(retune)

    if retune.history_seconds is not None:
        required = required_history_seconds(config, planner_domain)
        if retune.history_seconds < required:
            raise ValueError(
                f"retune.history_seconds must be >= {required:g}s "
                "(the largest throughput_adjustment_interval_seconds x "
                "max(prophet_window_size, kalman_min_points) over the "
                "current predictor and the load_predictor candidates) to "
                "warm throughput predictors"
            )

    if not router_domain and planner_domain.empty:
        raise ValueError("retune requires a non-empty router or planner search domain")
    size = grid_size(router_domain) * len(planner_domain.points)
    if size > retune.max_candidates:
        description = describe_grid(
            router_domain, planner_domain.grid, len(planner_domain.points)
        )
        raise ValueError(
            f"retune grid has {size} candidates, exceeding "
            f"retune.max_candidates={retune.max_candidates} "
            f"({description}); an omitted AISimulate knob searches its "
            "default domain, so pin knobs with a scalar to shrink the grid"
        )
    if retune.executor == "dgdr":
        _validate_live_retune_budget(config, retune, router_domain, planner_domain)


def _validate_live_retune(config: PlannerConfig, retune: RetuneConfig) -> None:
    """Configuration premises P1, P2, P3 and P5 of live retune.

    A live planner sweeps through DGDR v1beta2 Requests in the Kubernetes
    namespace of its DGD, retunes the frontend router only (Scenario 1),
    and decides when a sweep returns; the frontend-side premises are
    checked at runtime against the DGD.
    """

    dgdr = retune.dgdr
    if dgdr is None:  # RetuneConfig requires it with executor dgdr
        raise ValueError("retune.dgdr is required iff retune.executor is 'dgdr'")
    if config.environment != "kubernetes":
        raise ValueError(
            "retune.executor 'dgdr' requires environment='kubernetes' (P1), "
            f"got {config.environment!r}"
        )
    latency = retune.decision_latency_seconds
    if latency == "measured":
        if retune.decision_latency_scale != 1.0:
            raise ValueError(
                "retune.executor 'dgdr' decides when the sweep returns, so "
                "decision_latency_seconds: measured requires "
                "decision_latency_scale 1 (P1), got "
                f"{retune.decision_latency_scale}"
            )
    elif latency != 0:
        raise ValueError(
            "retune.executor 'dgdr' decides when the sweep returns, so "
            "retune.decision_latency_seconds must be 0 or 'measured' (P1), "
            f"got {latency}"
        )
    if retune.timeout_seconds is None:
        raise ValueError(
            "retune.executor 'dgdr' requires an explicit "
            "retune.timeout_seconds (P1): the sweep deadline, window cut "
            "included"
        )
    limit = retune.interval_seconds - DGDR_TIMEOUT_MARGIN_SECONDS
    if retune.timeout_seconds > limit:
        raise ValueError(
            f"retune.timeout_seconds must be <= interval_seconds - "
            f"{DGDR_TIMEOUT_MARGIN_SECONDS:g} = {limit:g} with executor "
            f"'dgdr' (P1), got {retune.timeout_seconds:g}"
        )
    if retune.router is None:
        raise ValueError(
            "retune.executor 'dgdr' requires retune.router (P2): every DGDR "
            "Request sets the three router knobs; to retune the Planner "
            "alone, pin overlap_score_credit, prefill_load_scale and "
            "temperature to the frontend's startup values with scalars"
        )
    _validate_live_retune_router(retune)
    _validate_dgdr_engine(dgdr.engine, config.mode, config.backend)
    # Claim paths: the planner, the frontends and the Run Jobs mount the
    # same claim, and clean-up deletes under these directories. A DGDR
    # trace path rejects empty, '.' and '..' segments.
    dirs: dict[str, list[str]] = {}
    for name in ("segments_dir", "windows_dir"):
        value = getattr(dgdr, name)
        dirs[name] = value.split("/")
        if any(segment in ("", ".", "..") for segment in dirs[name]):
            raise ValueError(
                f"retune.dgdr.{name} must be a relative directory inside "
                "the claim: '/'-separated names without empty, '.' or "
                f"'..' segments, got {value!r}"
            )
    if not PurePosixPath(dgdr.mount_path).is_absolute():
        raise ValueError(
            f"retune.dgdr.mount_path must be absolute, got {dgdr.mount_path!r}"
        )
    segments, windows = dirs["segments_dir"], dirs["windows_dir"]
    shorter = min(len(segments), len(windows))
    if segments[:shorter] == windows[:shorter]:
        raise ValueError(
            "retune.dgdr.segments_dir and retune.dgdr.windows_dir must not "
            f"contain one another, got {dgdr.segments_dir!r} and "
            f"{dgdr.windows_dir!r}"
        )


def _validate_live_retune_router(retune: RetuneConfig) -> None:
    """P3: the router domain fits the DGDR v1beta2 router section.

    A Request searches ``overlap_score_credit``, ``prefill_load_scale``
    and ``temperature`` of a ``kv_router`` with ``prefill_load_model:
    none``; ``RouterRetuneConfig`` already pins the policy.
    """

    spec = retune.router
    if not isinstance(spec, Mapping):
        return
    extra = sorted(set(spec) - _DGDR_ROUTER_SECTION_KEYS)
    if extra:
        raise ValueError(
            f"retune.router {extra} cannot be searched with executor 'dgdr' "
            "(P3): a DGDR Request searches only overlap_score_credit, "
            "prefill_load_scale and temperature"
        )
    if "prefill_load_model" not in spec:
        return
    model = parse_retune_section("router", spec).prefill_load_model
    if "type" not in model.model_fields_set:
        return
    written = (
        list(model.type.choices) if isinstance(model.type, Choices) else [model.type]
    )
    if written != ["none"]:
        raise ValueError(
            "retune.router.prefill_load_model.type must be 'none' with "
            f"executor 'dgdr' (P3), got {written}"
        )


def _validate_live_retune_budget(
    config: PlannerConfig,
    retune: RetuneConfig,
    router_domain: Mapping[str, Sequence[float]],
    planner_domain: Any,
) -> None:
    """P13: the largest grid shard can finish within the sweep deadline.

    The baseline can fall in any grid shard, and a window whose baseline
    shard cannot finish fails with ``launch_too_late``, so the largest
    shard must fit. The domain is the widest one: a zero startup credit
    only narrows it at runtime, and folding inactive fields to the
    baseline's values only merges planner points. With scaling, the
    planner points are one more shard dimension, the history read and
    the predictor pre-sweep take another ``cut_budget_seconds``, and the
    warmup a Request carries is bounded by ``DGDR_MAX_WARMUP_BUCKETS``
    buckets per throughput interval.
    """

    dgdr = retune.dgdr
    if dgdr is None or retune.timeout_seconds is None:
        # _validate_live_retune rejects both first.
        raise ValueError("retune.executor 'dgdr' requires dgdr and timeout_seconds")
    scaling = config.scaling_enabled()
    if scaling:
        intervals = throughput_intervals(config, planner_domain.points)
        history_s = retune.history_seconds
        if history_s is None:
            history_s = required_history_seconds(config, planner_domain)
        if intervals and history_s / min(intervals) > DGDR_MAX_WARMUP_BUCKETS:
            raise ValueError(
                f"retune history of {history_s:g}s at the shortest throughput "
                f"interval {min(intervals)}s is "
                f"{math.ceil(history_s / min(intervals))} warmup buckets, more "
                f"than the {DGDR_MAX_WARMUP_BUCKETS} a DGDR Request carries "
                "(P13); lower retune.history_seconds or the predictor window"
            )
    sizes = [len(values) for values in router_domain.values()]
    if scaling:
        sizes.append(len(planner_domain.points))
    parts = balanced_shard_parts(
        sizes, dgdr.run.max_shards, parallelism=dgdr.run.parallelism
    )
    points = largest_shard_points(sizes, parts)
    if points > DGDR_MAX_SHARD_POINTS:
        raise ValueError(
            f"the retune grid of {math.prod(sizes)} points cannot be "
            f"split into at most retune.dgdr.run.max_shards="
            f"{dgdr.run.max_shards} Cartesian shards of at most "
            f"{DGDR_MAX_SHARD_POINTS} points (P13); the largest would have "
            f"{points}. Raise max_shards or pin router knobs with a scalar"
        )
    need = dgdr_need_seconds(points, dgdr, needs_cut=True, needs_history=scaling)
    if need > retune.timeout_seconds:
        rounds = dgdr_rounds(points, dgdr.run.parallelism)
        history = (
            f"cut_budget_seconds {dgdr.cut_budget_seconds:g} for the history + "
            if scaling
            else ""
        )
        raise ValueError(
            f"the largest retune grid shard ({points} points) needs "
            f"{need:g}s: {history}cut_budget_seconds {dgdr.cut_budget_seconds:g} + "
            f"job_startup_seconds {dgdr.job_startup_seconds:g} + {rounds} "
            f"rounds x candidate_timeout_seconds "
            f"{dgdr.run.candidate_timeout_seconds:g}, more than "
            f"retune.timeout_seconds={retune.timeout_seconds:g} (P13), so "
            "every window would fail launch_too_late. Raise timeout_seconds "
            "or run.parallelism, add run.max_shards, or shrink the grid"
        )
