# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility entry points spanning shared offline and Dynamo online replay."""

import functools
import json
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict, overload

from typing_extensions import Unpack

from dynamo._core import AisPerfConfig, KvRouterConfig
from dynamo._core import run_mocker_offline_replay as _run_mocker_offline_replay
from dynamo._core import (
    run_mocker_synthetic_trace_replay as _run_mocker_synthetic_trace_replay,
)
from dynamo._core import run_mocker_trace_replay as _run_mocker_trace_replay
from dynamo.common.ais_perf_model import (
    AIS_OLD_INPUTS_REMOVE_IN,
    engine_perf_config,
    normalized_config,
    router_perf_config,
    set_timing_model,
)
from dynamo.common.configuration.utils import Deprecated
from dynamo.replay.report import (
    PlannerReplayDetails,
    ReplayReport,
    ReplayTelemetryDetails,
)

if TYPE_CHECKING:
    from dynamo.planner.config.planner_config import PlannerConfig
    from dynamo.planner.core.types import RetuneInputs, TrafficObservation

_AGENTIC_MODEL_PROJECTION_POLICY = "project_to_configured_target"
# Set while a retune sweep replays its candidates: the replay or the Planner
# that runs the sweep already warned about its deprecated inputs.
_OLD_INPUTS_WARNED: ContextVar[bool] = ContextVar("old_inputs_warned", default=False)


def _planner_replay_adapter():
    """Load Planner replay lazily to break the replay.api/mocker import cycle.

    ``dynamo.replay.planner`` imports ``dynamo.mocker``, whose package
    initializer imports ``dynamo.replay.api`` for compatibility wrappers.
    Importing Planner at module scope therefore fails in spawned workers while
    this module is still partially initialized.
    """

    from dynamo.replay.planner import planner_replay_adapter

    return planner_replay_adapter


@dataclass(frozen=True)
class TelemetryOptions:
    """Optional policy-neutral telemetry for an offline replay.

    In-memory capture is the default only when no callback or JSONL sink is set.
    """

    sample_interval_ms: float = 1_000.0
    capture_in_memory: bool | None = None
    callback: Callable[[dict[str, Any]], None] | None = None
    jsonl_path: str | os.PathLike[str] | None = None


class _CommonReplayOptions(TypedDict, total=False):
    extra_engine_args: Any
    prefill_engine_args: Any
    decode_engine_args: Any
    router_config: Any
    ais_perf_config: Any
    router_ais_perf_model: Any
    ais_perf_model: Any
    num_workers: int
    num_prefill_workers: int
    num_decode_workers: int
    replay_concurrency: int | None
    router_mode: Literal["round_robin", "kv_router"]
    arrival_speedup_ratio: float
    model_name: str | None
    sla_ttft_ms: float | None
    sla_itl_ms: float | None
    sla_e2e_ms: float | None
    planner_config: Any
    performance_model_metadata: dict[str, Any] | None
    benchmark_granularity: int
    capture_per_request: bool
    capture_planner_details: bool
    telemetry_options: TelemetryOptions | None
    kv_event_lag_ms: float | None


class _TraceReplayOptions(_CommonReplayOptions, total=False):
    conversation_affinity: dict[str, Any] | None
    agentic_lanes: int | None
    agentic_snapshot: dict[str, Any] | None
    agentic_warmup: bool
    agentic_warmup_policy: Literal["repeated_prefixes", "live_trajectory_v1"] | None
    agentic_profile: dict[str, Any] | None
    execution_model: str | None
    weka_nested_timestamp_basis: Literal["auto", "absolute", "relative"] | None
    weka_client: Literal["recorded", "agentx"] | None
    weka_chat_template: dict[str, int] | None
    trace_block_size: int | None
    trace_format: str
    trace_shared_prefix_ratio: float
    trace_num_prefix_groups: int
    report_jsonl_path: str | os.PathLike[str] | None
    max_sim_time_ms: float | None
    # Internal; not part of the public API.
    _planner_warmup_observations: "Sequence[TrafficObservation] | None"
    _deterministic: bool


class _SyntheticReplayOptions(_CommonReplayOptions, total=False):
    request_rate: float | None
    arrival_interval_ms: float | None
    arrival_seed: int
    turns_per_session: int
    shared_prefix_ratio: float
    num_prefix_groups: int
    inter_turn_delay_ms: float
    accumulate_session_deltas: bool


def _normalize_trace_files(trace_files):
    if isinstance(trace_files, (str, os.PathLike)):
        return [trace_files]
    return list(trace_files)


def _has_ais_load_model(router_config: KvRouterConfig) -> bool:
    """Return whether the router config selects the AIS prefill load model."""
    # The object has no attribute for it, so read its JSON form.
    load_model = json.loads(router_config.to_json())["router_prefill_load_model"]
    return load_model in ("ais", "aic")


def _perf_model_inputs(
    *,
    ais_perf_config: Any,
    router_ais_perf_model: Any,
    ais_perf_model: Any,
    router_mode: str,
    router_config: Any,
    extra_engine_args: Any,
    prefill_engine_args: Any,
    decode_engine_args: Any,
) -> tuple[Any, Any, Any, Any]:
    """Return the router perf config object and the three engine args to run with.

    The caller's engine args are not changed. The warning for a deprecated
    ``ais_perf_config`` names the line that called the caller.
    """
    for keyword, value in (
        ("router_ais_perf_model", router_ais_perf_model),
        ("ais_perf_model", ais_perf_model),
    ):
        if value is not None and not isinstance(
            value, (str, os.PathLike, Mapping, list, tuple)
        ):
            raise ValueError(
                f"{keyword}= takes a file path, inline JSON, a config or a list of "
                f"configs, not {type(value).__name__}"
            )
    if ais_perf_config is not None and router_ais_perf_model is not None:
        raise ValueError(
            "ais_perf_config= cannot be combined with router_ais_perf_model="
        )
    disaggregated = prefill_engine_args is not None or decode_engine_args is not None
    native_config = ais_perf_config
    # A router config of another type is left to the native replay to reject.
    ais_load_model = (
        router_mode == "kv_router"
        and isinstance(router_config, KvRouterConfig)
        and _has_ais_load_model(router_config)
    )
    if router_ais_perf_model is not None:
        if router_mode != "kv_router":
            raise ValueError("router_ais_perf_model= requires router_mode='kv_router'")
        if router_config is None or (
            isinstance(router_config, KvRouterConfig) and not ais_load_model
        ):
            raise ValueError(
                "router_ais_perf_model= requires router_config with "
                "router_prefill_load_model='ais'"
            )
        try:
            router_perf_model = router_perf_config(
                router_ais_perf_model, "prefill" if disaggregated else "aggregated"
            )
        except ValueError as error:
            # ais_perf_model= can raise the same text, so the error says
            # which keyword it is about.
            raise ValueError(f"router_ais_perf_model: {error}") from error
        native_config = AisPerfConfig(config=router_perf_model)
    elif ais_perf_config is None and ais_load_model:
        raise ValueError(
            "router_prefill_load_model='ais' requires router_ais_perf_model="
        )
    if ais_perf_model is not None:
        engine_args = {
            "extra_engine_args": extra_engine_args,
            "prefill_engine_args": prefill_engine_args,
            "decode_engine_args": decode_engine_args,
        }
        roles = (
            {"prefill": "prefill_engine_args", "decode": "decode_engine_args"}
            if disaggregated
            else {"aggregated": "extra_engine_args"}
        )
        for role, name in roles.items():
            # A disaggregated role needs engine.worker_type in its engine
            # args, so they are not created here: the native check reports
            # the missing ones.
            if disaggregated and engine_args[name] is None:
                continue
            config = engine_perf_config(ais_perf_model, role)
            # Only a check: the engine gets the config as resolved, without
            # the defaults the normalized form adds.
            normalized_config(config)
            engine_args[name] = set_timing_model(
                engine_args[name],
                config,
                engine_args_name=name,
                perf_model_name="ais_perf_model",
            )
        extra_engine_args = engine_args["extra_engine_args"]
        prefill_engine_args = engine_args["prefill_engine_args"]
        decode_engine_args = engine_args["decode_engine_args"]
    if ais_perf_config is not None and not _OLD_INPUTS_WARNED.get():
        Deprecated("router_ais_perf_model=", remove_in=AIS_OLD_INPUTS_REMOVE_IN).warn(
            "ais_perf_config=", stacklevel=3
        )
    return (
        native_config,
        extra_engine_args,
        prefill_engine_args,
        decode_engine_args,
    )


def _retune_inputs(
    config: "PlannerConfig",
    *,
    trace_files: Sequence[str | os.PathLike[str]],
    trace_format: str,
    replay_concurrency: int | None,
    agentic_lanes: int | None,
    agentic_snapshot: dict[str, Any] | None,
    agentic_warmup: bool,
    agentic_profile: dict[str, Any] | None,
    max_sim_time_ms: float | None,
    extra_engine_args: Any,
    prefill_engine_args: Any,
    decode_engine_args: Any,
    router_mode: Literal["round_robin", "kv_router"],
    router_config: KvRouterConfig | None,
    ais_perf_config: Any,
    performance_model_metadata: dict[str, Any] | None,
    model_name: str | None,
    kv_event_lag_ms: float | None,
    benchmark_granularity: int,
    arrival_speedup_ratio: float,
) -> "RetuneInputs":
    """Derive planner retune inputs from this ``run_trace_replay`` call.

    Every retune candidate replays one recorded window against the engine of
    the outer replay, so the engine is pinned from the outer kwargs and the
    trace time axis from the outer trace. Retune is open-loop and reads
    ``dynamo.request.trace.v1`` files only, so it rejects the agentic replay
    options and a trace whose requests carry ``agent_context`` (an agentic
    Dynamo trace). ``execution_model`` is not an input: it only names the
    target model of agentic rows, and ``DynamoReplayRunner`` sets it for every
    performance-model engine, agentic or not. ``aisimulate predict --stack
    dynamo`` replays through this function too, so each error also names the
    AISimulate setting.
    """

    retune = config.retune
    if retune is not None and retune.executor != "local":
        # Replay runs local sweeps only; executor 'dgdr' needs a live
        # Planner, so do not silently replay it as a local sweep.
        raise ValueError(
            f"planner.retune executor {retune.executor!r} is not supported in "
            "replay; replay retune runs executor 'local'"
        )
    if trace_format != "dynamo":
        raise ValueError(
            "planner.retune replays a Dynamo request trace: it requires "
            "trace_format='dynamo' (in aisimulate predict, traffic.source.format: "
            f"dynamo); got {trace_format!r}"
        )
    if replay_concurrency is not None:
        raise ValueError(
            "planner.retune replays open-loop traffic at the trace timestamps; "
            "replay_concurrency (in aisimulate predict, traffic.load.type: "
            "concurrency) is not supported"
        )
    agentic_options = {
        "agentic_lanes": agentic_lanes is not None,
        "agentic_snapshot": agentic_snapshot is not None,
        "agentic_warmup": bool(agentic_warmup),
        "agentic_profile": agentic_profile is not None,
    }
    if rejected := sorted(name for name, used in agentic_options.items() if used):
        raise ValueError(
            "planner.retune replays open-loop traffic; agentic replay options "
            "(in aisimulate predict, traffic.load.agentic_*) are not supported: "
            f"{rejected}"
        )
    if max_sim_time_ms is not None:
        raise ValueError(
            "planner.retune replays complete windows; max_sim_time_ms (in "
            "aisimulate predict, traffic.stop.max_virtual_time_seconds) is not "
            "supported"
        )

    # Lazy imports: the planner and replay-config modules import
    # ``dynamo.mocker``, whose package initializer imports this module (see
    # ``_planner_replay_adapter``).
    from dynamo.planner.config.planner_config import RetuneEngineSpec
    from dynamo.planner.core.types import RetuneInputs
    from dynamo.planner.offline.trace_data import detect_trace_format
    from dynamo.planner.retune.window import read_trace_history, trace_origin_ms
    from dynamo.replay.config import load_engine_args

    # Pin the engine shape the outer replay runs (prefill and decode args make
    # it disaggregated whatever the planner mode); the controller rejects a
    # shape that does not match the planner mode.
    engine = RetuneEngineSpec(
        extra_engine_args=load_engine_args(extra_engine_args),
        prefill_engine_args=load_engine_args(prefill_engine_args),
        decode_engine_args=load_engine_args(decode_engine_args),
        router_mode=router_mode,
        router_config=json.loads((router_config or KvRouterConfig()).to_json()),
        ais_perf_config=(
            None if ais_perf_config is None else ais_perf_config.to_dict()
        ),
        performance_model_metadata=performance_model_metadata,
        model_name=model_name,
        kv_event_lag_ms=kv_event_lag_ms,
        benchmark_granularity=benchmark_granularity,
    )
    trace_paths = tuple(os.fspath(path) for path in trace_files)
    row_counts: dict[str, int] = {}
    origin_ms = trace_origin_ms(trace_paths, row_counts=row_counts)
    if agentic_requests := row_counts["agent_context_stripped"]:
        # Retune windows drop agent_context, so candidates would replay
        # open-loop traffic that the outer agentic replay never ran.
        raise ValueError(
            "planner.retune replays open-loop traffic; the trace has "
            f"{agentic_requests} requests with agent_context (an agentic "
            "Dynamo trace)"
        )
    history_paths: tuple[str, ...] = ()
    # Only an inner planner that scales on throughput reads the history (to
    # warm its predictors), so other configs leave the warmup trace alone.
    warmup_trace = config.load_predictor_warmup_trace
    if config.enable_throughput_scaling and warmup_trace is not None:
        if detect_trace_format(warmup_trace) == "mooncake":
            raise ValueError(
                "planner.retune with throughput scaling reads "
                "load_predictor_warmup_trace as recorded history, which needs "
                "a dynamo.request.trace.v1 trace on the replayed trace's "
                "absolute time axis; Mooncake timestamps are relative"
            )
        history_paths = (warmup_trace,)
        # History and windows are read on one time axis; an overlapping
        # history would count requests twice in predictor warmup.
        overlap = read_trace_history(history_paths, origin_ms, math.inf, math.inf)
        if overlap:
            raise ValueError(
                "planner.retune history (load_predictor_warmup_trace) must end "
                "at or before the first replayed request on the same absolute "
                f"time axis; {overlap} history requests arrive at "
                f"or after {origin_ms:.0f} ms"
            )
    return RetuneInputs(
        engine=engine,
        trace_paths=trace_paths,
        history_paths=history_paths,
        trace_origin_ms=origin_ms,
        arrival_speedup_ratio=arrival_speedup_ratio,
    )


def _read_planner_config(planner_config) -> "PlannerConfig":
    """Read a planner config given as a dict, a file path or inline JSON."""
    # Imported on first use: ``dynamo.mocker`` imports this module, and the
    # Planner package needs AISimulate.
    from dynamo.planner.config.planner_config import PlannerConfig

    if isinstance(planner_config, dict):
        planner_config = json.dumps(planner_config)
    return PlannerConfig.from_config_arg(planner_config)


def _warn_old_planner_config(config: "PlannerConfig") -> None:
    """Warn about a planner config with deprecated ``ais_perf_model`` keys.

    Call it once the planner adapter is built, so no config error follows the
    warning. The warning names the line that called the public replay function,
    two frames above ``_run_with_planner``.
    """
    if _OLD_INPUTS_WARNED.get():
        return
    # Imported on first use: ``dynamo.mocker`` imports this module, and the
    # Planner package needs AISimulate.
    from dynamo.planner.config.planner_config import (
        AIS_PERF_MODEL_NEW_FORM,
        ais_perf_model_old_form_names,
    )

    old = ais_perf_model_old_form_names(config.ais_perf_model)
    if old:
        Deprecated(AIS_PERF_MODEL_NEW_FORM, remove_in=AIS_OLD_INPUTS_REMOVE_IN).warn(
            old, stacklevel=4
        )


@contextmanager
def _old_inputs_already_warned() -> Iterator[None]:
    """Replay without the warnings for a deprecated planner config or keyword."""
    token = _OLD_INPUTS_WARNED.set(True)
    try:
        yield
    finally:
        _OLD_INPUTS_WARNED.reset(token)


def _materialize_offline_report(
    native,
    *,
    planner: PlannerReplayDetails | None,
    execution_model: str | None = None,
) -> ReplayReport:
    summary = dict(native.summary)
    _add_agentic_model_projection(summary, execution_model)
    native_telemetry = native.telemetry
    telemetry = (
        None
        if native_telemetry is None
        else ReplayTelemetryDetails(
            sample_interval_ms=float(native_telemetry["sample_interval_ms"]),
            samples=list(native_telemetry["samples"]),
        )
    )
    return ReplayReport(
        summary=summary,
        per_request=native.per_request,
        coverage=native.coverage,
        planner=planner,
        telemetry=telemetry,
    )


def _run_with_planner(
    run: Callable[[Any], Any],
    *,
    planner_config,
    extra_engine_args,
    prefill_engine_args,
    decode_engine_args,
    performance_model_metadata,
    benchmark_granularity,
    capture_planner_details,
    retune_inputs_factory=None,
    warmup_observations=None,
    execution_model=None,
):
    """Run an offline replay that a Planner scales and return its report.

    ``run`` takes the scaling policy and returns the native report.
    """
    parsed_planner_config = _read_planner_config(planner_config)
    adapter_scope = _planner_replay_adapter()(
        extra_engine_args=extra_engine_args,
        prefill_engine_args=prefill_engine_args,
        decode_engine_args=decode_engine_args,
        planner_config_arg=parsed_planner_config,
        performance_model_metadata=performance_model_metadata,
        benchmark_granularity=benchmark_granularity,
        capture_details=capture_planner_details,
        retune_inputs_factory=retune_inputs_factory,
        warmup_observations=warmup_observations,
    )
    with adapter_scope as adapter:
        _warn_old_planner_config(parsed_planner_config)
        native = run(adapter)
        return _materialize_offline_report(
            native,
            planner=adapter.finalize(native.lifecycle_operations),
            execution_model=execution_model,
        )


def _normalize_execution_model(
    trace_format: str, execution_model: str | None
) -> str | None:
    if execution_model is not None:
        if not isinstance(execution_model, str):
            raise TypeError("execution_model must be a string or None")
        execution_model = execution_model.strip()
        if not execution_model:
            raise ValueError("execution_model must be non-empty")
    if (
        trace_format in {"weka", "agentic_mooncake", "agentic-mooncake"}
        and execution_model is None
    ):
        raise ValueError("agentic execution requires a configured target model")
    return execution_model


def _add_agentic_model_projection(
    summary: dict[str, Any], execution_model: str | None
) -> None:
    graph = summary.get("agentic_graph")
    if not isinstance(graph, dict):
        return
    if execution_model is None:
        raise ValueError(
            "agentic execution did not declare its configured target model"
        )
    source_models = graph.get("source_models")
    if not isinstance(source_models, list) or not all(
        isinstance(model, str) and model for model in source_models
    ):
        raise ValueError("agentic graph did not report valid source_models")
    summary["agentic_model_projection"] = {
        "policy": _AGENTIC_MODEL_PROJECTION_POLICY,
        "source_models": source_models,
        "target_model": execution_model,
    }


def _with_planner_telemetry(replay_kwargs: dict[str, Any], adapter) -> dict[str, Any]:
    """Add the telemetry sampling a Planner's ``burst_scaling`` options read.

    They emulate the frontend's latency histograms from the completion
    feedback of the replay telemetry. A caller that configured telemetry
    keeps its sinks and sampling interval; the Planner's callback is chained
    after the caller's. A scaling policy without ``telemetry_request`` asks
    for nothing.
    """
    telemetry_request = getattr(adapter, "telemetry_request", None)
    request = telemetry_request() if telemetry_request is not None else None
    if request is None:
        return replay_kwargs
    callback, interval_ms = request
    kwargs = dict(replay_kwargs)
    if "telemetry_sample_interval_ms" not in kwargs:
        kwargs.update(
            capture_telemetry=False,
            telemetry_sample_interval_ms=interval_ms,
            telemetry_callback=callback,
            telemetry_jsonl_path=None,
        )
        return kwargs
    caller_callback = kwargs.get("telemetry_callback")
    if caller_callback is None:
        kwargs["telemetry_callback"] = callback
    else:

        def chained(sample: dict[str, Any]) -> None:
            caller_callback(sample)
            callback(sample)

        kwargs["telemetry_callback"] = chained
    return kwargs


def _telemetry_kwargs(options: TelemetryOptions | None) -> dict[str, Any]:
    if options is None:
        return {}
    capture_in_memory = options.capture_in_memory
    if capture_in_memory is None:
        capture_in_memory = options.callback is None and options.jsonl_path is None
    if (
        not capture_in_memory
        and options.callback is None
        and options.jsonl_path is None
    ):
        raise ValueError("TelemetryOptions needs at least one sink")
    return {
        "capture_telemetry": capture_in_memory,
        "telemetry_sample_interval_ms": options.sample_interval_ms,
        "telemetry_callback": options.callback,
        "telemetry_jsonl_path": options.jsonl_path,
    }


def run_traffic_replay(
    traffic: Mapping[str, Any],
    *,
    extra_engine_args=None,
    prefill_engine_args=None,
    decode_engine_args=None,
    router_config: KvRouterConfig | None = None,
    ais_perf_config: AisPerfConfig | None = None,
    num_workers: int = 1,
    num_prefill_workers: int = 1,
    num_decode_workers: int = 1,
    router_mode: Literal["round_robin", "kv_router"] = "round_robin",
    conversation_affinity: dict[str, Any] | None = None,
    report_jsonl_path: str | os.PathLike[str] | None = None,
    model_name: str | None = None,
    sla_ttft_ms: float | None = None,
    sla_itl_ms: float | None = None,
    sla_e2e_ms: float | None = None,
    planner_config=None,
    performance_model_metadata: dict[str, Any] | None = None,
    benchmark_granularity: int = 8,
    capture_per_request: bool = False,
    capture_planner_details: bool = True,
    telemetry_options: TelemetryOptions | None = None,
    kv_event_lag_ms: float | None = None,
    planner_warmup_observations: "Sequence[TrafficObservation] | None" = None,
    deterministic: bool = False,
    users_schedule: str | os.PathLike[str] | None = None,
    refusal_log_path: str | os.PathLike[str] | None = None,
    overlap_refresh_after_s: float | None = None,
    handoff_latency_ms: float = 0.0,
) -> ReplayReport:
    """Replay offline the workload AISim's traffic builder makes from ``traffic``.

    ``traffic`` is the payload AISim's engine stack sends to that builder
    (``aisim.runner.materialize_runtime_traffic``), so both stacks replay the
    same requests. The traffic carries its cap on the requests in flight and
    its ``max_sim_time_ms``; a ``kv_capacity_fraction`` load is sized from the
    workers' KV capacity.

    ``ais_perf_config`` is the router's resolved perf config, and the engine
    args already carry their timing model: :func:`run_trace_replay` documents
    the keywords that resolve to them, and the remaining arguments.

    ``users_schedule``, ``refusal_log_path``, ``overlap_refresh_after_s`` and
    ``handoff_latency_ms`` are documented at
    :func:`dynamo._core.run_mocker_offline_replay`.
    """
    native_kwargs = {
        "extra_engine_args": extra_engine_args,
        "prefill_engine_args": prefill_engine_args,
        "decode_engine_args": decode_engine_args,
        "router_config": router_config,
        "ais_perf_config": ais_perf_config,
        "num_workers": num_workers,
        "num_prefill_workers": num_prefill_workers,
        "num_decode_workers": num_decode_workers,
        "router_mode": router_mode,
        "conversation_affinity": conversation_affinity,
        "report_jsonl_path": report_jsonl_path,
        "model_name": model_name,
        "sla_ttft_ms": sla_ttft_ms,
        "sla_itl_ms": sla_itl_ms,
        "sla_e2e_ms": sla_e2e_ms,
        "capture_per_request": capture_per_request,
        "capture_planner_details": capture_planner_details,
        "kv_event_lag_ms": kv_event_lag_ms,
        "deterministic": deterministic,
        "users_schedule": users_schedule,
        "refusal_log_path": refusal_log_path,
        "overlap_refresh_after_s": overlap_refresh_after_s,
        "handoff_latency_ms": handoff_latency_ms,
        **_telemetry_kwargs(telemetry_options),
    }
    execution_model = traffic.get("execution_model")
    if planner_config is None:
        if planner_warmup_observations:
            raise ValueError("planner_warmup_observations requires a planner_config")
        native = _run_mocker_offline_replay(traffic, **native_kwargs)
        return _materialize_offline_report(
            native, planner=None, execution_model=execution_model
        )
    if conversation_affinity is not None:
        raise ValueError(
            "conversation_affinity requires fixed workers, without a Planner"
        )
    retune_inputs_factory = None
    if traffic.get("source_type") == "trace":
        retune_inputs_factory = functools.partial(
            _retune_inputs,
            trace_files=traffic.get("trace_paths")
            or ([traffic["trace_path"]] if "trace_path" in traffic else []),
            trace_format=traffic.get("trace_format", "mooncake"),
            replay_concurrency=traffic.get("replay_concurrency"),
            agentic_lanes=traffic.get("agentic_lanes"),
            agentic_snapshot=traffic.get("agentic_snapshot"),
            agentic_warmup=traffic.get("agentic_warmup", False),
            agentic_profile=traffic.get("agentic_profile"),
            max_sim_time_ms=traffic.get("max_sim_time_ms"),
            extra_engine_args=extra_engine_args,
            prefill_engine_args=prefill_engine_args,
            decode_engine_args=decode_engine_args,
            router_mode=router_mode,
            router_config=router_config,
            ais_perf_config=ais_perf_config,
            performance_model_metadata=performance_model_metadata,
            model_name=model_name,
            kv_event_lag_ms=kv_event_lag_ms,
            benchmark_granularity=benchmark_granularity,
            arrival_speedup_ratio=traffic.get("arrival_speedup_ratio", 1.0),
        )
    return _run_with_planner(
        lambda adapter: _run_mocker_offline_replay(
            traffic,
            **_with_planner_telemetry(native_kwargs, adapter),
            scaling_policy=adapter,
        ),
        planner_config=planner_config,
        extra_engine_args=extra_engine_args,
        prefill_engine_args=prefill_engine_args,
        decode_engine_args=decode_engine_args,
        performance_model_metadata=performance_model_metadata,
        benchmark_granularity=benchmark_granularity,
        capture_planner_details=capture_planner_details,
        retune_inputs_factory=retune_inputs_factory,
        warmup_observations=planner_warmup_observations,
        execution_model=execution_model,
    )


@overload
def run_trace_replay(
    trace_files,
    *,
    replay_mode: Literal["offline"] = "offline",
    **kwargs: Unpack[_TraceReplayOptions],
) -> ReplayReport:
    ...


@overload
def run_trace_replay(
    trace_files,
    *,
    replay_mode: Literal["online"],
    **kwargs: Unpack[_TraceReplayOptions],
) -> dict[str, Any]:
    ...


@overload
def run_trace_replay(
    trace_files,
    *,
    replay_mode: str,
    **kwargs: Unpack[_TraceReplayOptions],
) -> ReplayReport | dict[str, Any]:
    ...


def run_trace_replay(
    trace_files,
    *,
    extra_engine_args=None,
    prefill_engine_args=None,
    decode_engine_args=None,
    router_config=None,
    ais_perf_config=None,
    router_ais_perf_model=None,
    ais_perf_model=None,
    num_workers=1,
    num_prefill_workers=1,
    num_decode_workers=1,
    replay_concurrency=None,
    agentic_lanes=None,
    agentic_snapshot=None,
    agentic_warmup=False,
    agentic_warmup_policy=None,
    agentic_profile=None,
    conversation_affinity=None,
    replay_mode="offline",
    router_mode="round_robin",
    arrival_speedup_ratio=1.0,
    trace_block_size=None,
    trace_format="mooncake",
    trace_shared_prefix_ratio=0.0,
    trace_num_prefix_groups=0,
    report_jsonl_path=None,
    max_sim_time_ms=None,
    model_name=None,
    sla_ttft_ms=None,
    sla_itl_ms=None,
    sla_e2e_ms=None,
    planner_config=None,
    performance_model_metadata=None,
    benchmark_granularity=8,
    capture_per_request=False,
    capture_planner_details=True,
    execution_model=None,
    weka_nested_timestamp_basis=None,
    weka_client=None,
    weka_chat_template=None,
    telemetry_options=None,
    kv_event_lag_ms=None,
    # Internal: a retune sweep's inner planner is warmed with the history it
    # already bucketed instead of its load_predictor_warmup_trace.
    _planner_warmup_observations=None,
    # Internal: replay with the canonical router seed and ordinal request ids
    # (common random numbers). Retune sweeps and every trace replay through
    # the Sweeper's Dynamo runner set it.
    _deterministic=False,
) -> ReplayReport | dict[str, Any]:
    """Run trace replay.

    ``wall_time_ms`` and derived throughput measure Rust runtime construction
    and execution. Planner creation and bootstrap happen before that boundary.
    ``weka_nested_timestamp_basis`` overrides Weka nested timestamp interpretation;
    omitting it retains AISimulate's automatic selection. ``weka_client`` and
    ``weka_chat_template`` are AISimulate's Weka import options and need
    ``trace_format='weka'``. Omitting them keeps the recorded client and the
    trace's own token counts.

    ``kv_event_lag_ms`` delays the KV cache events (blocks stored and removed)
    the router's indexer observes by that much simulated time. Prefill and
    request completions stay immediate, as a live router observes them in-band
    on the response path. ``None`` or ``0`` keeps synchronous updates. Offline
    KV-router replay only.

    ``agentic_snapshot``, ``agentic_warmup``, ``agentic_warmup_policy`` and
    ``agentic_profile`` use AISimulate workload controls on the existing offline
    trace path. Native validation owns their schemas and lifecycle constraints.

    ``conversation_affinity`` enables native hard binding for AgentX conversations:
    ``{"mode": "session" | "sibling_group", "ttl_seconds": 300}``. It requires
    offline KV-router replay with fixed workers; omission preserves normal routing.

    Pass ``TelemetryOptions`` to enable policy-neutral sampling; omitting it
    leaves telemetry disabled. Callbacks and JSONL writes run synchronously on
    the replay loop, so their latency contributes to replay wall time. The
    final buffered-file flush happens after the simulator finalizes
    ``wall_time_ms``; time the outer API call when measuring end-to-end
    persistence overhead. JSONL output is opened lazily on the first sample.
    If a later write fails, replay fails; completed prior lines remain, and the
    failing final line may be partial.

    ``ais_perf_model`` gives the engines an AIS perf model and
    ``router_ais_perf_model`` gives the KV router the one its ``ais`` prefill
    load model reads. Each takes a file path, inline JSON, one config or a
    list of configs with one ``worker_type`` each. ``ais_perf_model`` sets
    ``engine.timing_model`` for every role the replay runs: ``prefill`` and
    ``decode`` when prefill or decode engine args are given, ``aggregated``
    otherwise. It creates aggregated engine args when none are given and is an
    error with engine args that already write ``engine.timing_model``. For a
    disaggregated replay pass both ``prefill_engine_args`` and
    ``decode_engine_args``: neither is created.
    ``router_ais_perf_model`` requires ``router_mode="kv_router"`` and a
    ``router_config`` with ``router_prefill_load_model="ais"``, and a KV
    router with that load model requires ``router_ais_perf_model``; it reads
    the ``prefill`` entry of a disaggregated replay and the ``aggregated``
    entry otherwise. ``ais_perf_config`` is deprecated: use
    ``router_ais_perf_model``. A ``planner_config`` that writes
    ``ais_perf_model`` with ``roles`` or ``dataset_profiles`` is deprecated
    too and warns once.
    """
    if isinstance(agentic_lanes, bool) or (
        agentic_lanes is not None and not isinstance(agentic_lanes, int)
    ):
        raise TypeError("agentic_lanes must be an integer or None")
    if weka_nested_timestamp_basis is not None:
        if not isinstance(weka_nested_timestamp_basis, str):
            raise TypeError("weka_nested_timestamp_basis must be a string or None")
        if weka_nested_timestamp_basis not in {"auto", "absolute", "relative"}:
            raise ValueError(
                "weka_nested_timestamp_basis must be 'auto', 'absolute', or 'relative'"
            )
        if trace_format != "weka":
            raise ValueError("weka_nested_timestamp_basis requires trace_format='weka'")
    for name, value in (
        ("weka_client", weka_client),
        ("weka_chat_template", weka_chat_template),
    ):
        if value is not None and trace_format != "weka":
            raise ValueError(f"{name} requires trace_format='weka'")
    execution_model = _normalize_execution_model(trace_format, execution_model)
    trace_files = _normalize_trace_files(trace_files)
    (
        ais_perf_config,
        extra_engine_args,
        prefill_engine_args,
        decode_engine_args,
    ) = _perf_model_inputs(
        ais_perf_config=ais_perf_config,
        router_ais_perf_model=router_ais_perf_model,
        ais_perf_model=ais_perf_model,
        router_mode=router_mode,
        router_config=router_config,
        extra_engine_args=extra_engine_args,
        prefill_engine_args=prefill_engine_args,
        decode_engine_args=decode_engine_args,
    )
    replay_kwargs = {
        "extra_engine_args": extra_engine_args,
        "prefill_engine_args": prefill_engine_args,
        "decode_engine_args": decode_engine_args,
        "router_config": router_config,
        "ais_perf_config": ais_perf_config,
        "num_workers": num_workers,
        "num_prefill_workers": num_prefill_workers,
        "num_decode_workers": num_decode_workers,
        "replay_concurrency": replay_concurrency,
        "agentic_lanes": agentic_lanes,
        "agentic_snapshot": agentic_snapshot,
        "agentic_warmup": agentic_warmup,
        "agentic_warmup_policy": agentic_warmup_policy,
        "agentic_profile": agentic_profile,
        "conversation_affinity": conversation_affinity,
        "replay_mode": replay_mode,
        "router_mode": router_mode,
        "arrival_speedup_ratio": arrival_speedup_ratio,
        "trace_block_size": trace_block_size,
        "trace_format": trace_format,
        "trace_shared_prefix_ratio": trace_shared_prefix_ratio,
        "trace_num_prefix_groups": trace_num_prefix_groups,
        "report_jsonl_path": report_jsonl_path,
        "max_sim_time_ms": max_sim_time_ms,
        "model_name": model_name,
        "execution_model": execution_model,
        "weka_nested_timestamp_basis": weka_nested_timestamp_basis,
        "weka_client": weka_client,
        "weka_chat_template": weka_chat_template,
        "sla_ttft_ms": sla_ttft_ms,
        "sla_itl_ms": sla_itl_ms,
        "sla_e2e_ms": sla_e2e_ms,
        "capture_per_request": capture_per_request,
        "capture_planner_details": capture_planner_details,
        "kv_event_lag_ms": kv_event_lag_ms,
        "deterministic": _deterministic,
    }
    replay_kwargs.update(_telemetry_kwargs(telemetry_options))
    if capture_per_request and replay_mode == "online":
        raise ValueError(
            "capture_per_request only supports replay_mode='offline'; "
            "use report_jsonl_path for online request records"
        )
    if planner_config is not None:
        if conversation_affinity is not None:
            raise ValueError(
                "conversation_affinity requires fixed workers, without a Planner"
            )
        # Planner replay is offline-only; reject controls the
        # planner path ignores so callers fail fast instead of silently getting an
        # offline planner run (matches the CLI's guardrails).
        if replay_mode != "offline":
            raise ValueError(
                "planner_config replay only supports replay_mode='offline'"
            )
        if trace_format != "dynamo" and len(trace_files) != 1:
            raise ValueError(
                f"planner_config replay with trace_format={trace_format!r} "
                "requires exactly one trace file"
            )
        if trace_format == "dynamo" and not trace_files:
            raise ValueError(
                "planner_config replay with trace_format='dynamo' "
                "requires at least one trace file"
            )
        retune_inputs_factory = functools.partial(
            _retune_inputs,
            trace_files=trace_files,
            trace_format=trace_format,
            replay_concurrency=replay_concurrency,
            agentic_lanes=agentic_lanes,
            agentic_snapshot=agentic_snapshot,
            agentic_warmup=agentic_warmup,
            agentic_profile=agentic_profile,
            max_sim_time_ms=max_sim_time_ms,
            extra_engine_args=extra_engine_args,
            prefill_engine_args=prefill_engine_args,
            decode_engine_args=decode_engine_args,
            router_mode=router_mode,
            router_config=router_config,
            ais_perf_config=ais_perf_config,
            performance_model_metadata=performance_model_metadata,
            model_name=model_name,
            kv_event_lag_ms=kv_event_lag_ms,
            benchmark_granularity=benchmark_granularity,
            arrival_speedup_ratio=arrival_speedup_ratio,
        )
        return _run_with_planner(
            lambda adapter: _run_mocker_trace_replay(
                trace_files,
                **_with_planner_telemetry(replay_kwargs, adapter),
                scaling_policy=adapter,
            ),
            planner_config=planner_config,
            extra_engine_args=extra_engine_args,
            prefill_engine_args=prefill_engine_args,
            decode_engine_args=decode_engine_args,
            performance_model_metadata=performance_model_metadata,
            benchmark_granularity=benchmark_granularity,
            capture_planner_details=capture_planner_details,
            retune_inputs_factory=retune_inputs_factory,
            warmup_observations=_planner_warmup_observations,
            execution_model=execution_model,
        )
    result = _run_mocker_trace_replay(
        trace_files,
        **replay_kwargs,
        scaling_policy=None,
    )
    if replay_mode == "online":
        if isinstance(result, dict):
            _add_agentic_model_projection(result, execution_model)
        return result
    return _materialize_offline_report(
        result,
        planner=None,
        execution_model=execution_model,
    )


@overload
def run_synthetic_trace_replay(
    input_tokens,
    output_tokens,
    request_count,
    *,
    replay_mode: Literal["offline"] = "offline",
    **kwargs: Unpack[_SyntheticReplayOptions],
) -> ReplayReport:
    ...


@overload
def run_synthetic_trace_replay(
    input_tokens,
    output_tokens,
    request_count,
    *,
    replay_mode: Literal["online"],
    **kwargs: Unpack[_SyntheticReplayOptions],
) -> dict[str, Any]:
    ...


@overload
def run_synthetic_trace_replay(
    input_tokens,
    output_tokens,
    request_count,
    *,
    replay_mode: str,
    **kwargs: Unpack[_SyntheticReplayOptions],
) -> ReplayReport | dict[str, Any]:
    ...


def run_synthetic_trace_replay(
    input_tokens,
    output_tokens,
    request_count,
    *,
    extra_engine_args=None,
    prefill_engine_args=None,
    decode_engine_args=None,
    router_config=None,
    ais_perf_config=None,
    router_ais_perf_model=None,
    ais_perf_model=None,
    num_workers=1,
    num_prefill_workers=1,
    num_decode_workers=1,
    replay_concurrency=None,
    replay_mode="offline",
    router_mode="round_robin",
    arrival_speedup_ratio=1.0,
    request_rate=None,
    arrival_interval_ms=None,
    arrival_seed=42,
    turns_per_session=1,
    shared_prefix_ratio=0.0,
    num_prefix_groups=0,
    inter_turn_delay_ms=0.0,
    accumulate_session_deltas=False,
    model_name=None,
    sla_ttft_ms=None,
    sla_itl_ms=None,
    sla_e2e_ms=None,
    planner_config=None,
    performance_model_metadata=None,
    benchmark_granularity=8,
    capture_per_request=False,
    capture_planner_details=True,
    telemetry_options=None,
    kv_event_lag_ms=None,
) -> ReplayReport | dict[str, Any]:
    """Run synthetic replay with the same optional ``TelemetryOptions`` and
    ``kv_event_lag_ms`` contracts as :func:`run_trace_replay`.

    ``accumulate_session_deltas`` treats ``input_tokens`` as each turn's new
    input: every later turn's prompt starts with the session's earlier prompts
    and generated outputs. It requires ``replay_mode="offline"``.

    ``arrival_seed`` seeds request-arrival generation only, not KV-router worker
    selection. With ``router_mode="kv_router"``, equal-cost workers are selected
    randomly even at router temperature zero. A fixed arrival seed therefore
    does not guarantee identical routing, prefix reuse, or latency across runs,
    including offline replay.

    ``ais_perf_model``, ``router_ais_perf_model``, the deprecated
    ``ais_perf_config`` and the warning for a deprecated ``planner_config``
    work as in :func:`run_trace_replay`.
    """
    (
        ais_perf_config,
        extra_engine_args,
        prefill_engine_args,
        decode_engine_args,
    ) = _perf_model_inputs(
        ais_perf_config=ais_perf_config,
        router_ais_perf_model=router_ais_perf_model,
        ais_perf_model=ais_perf_model,
        router_mode=router_mode,
        router_config=router_config,
        extra_engine_args=extra_engine_args,
        prefill_engine_args=prefill_engine_args,
        decode_engine_args=decode_engine_args,
    )
    replay_kwargs = {
        "extra_engine_args": extra_engine_args,
        "prefill_engine_args": prefill_engine_args,
        "decode_engine_args": decode_engine_args,
        "router_config": router_config,
        "ais_perf_config": ais_perf_config,
        "num_workers": num_workers,
        "num_prefill_workers": num_prefill_workers,
        "num_decode_workers": num_decode_workers,
        "replay_concurrency": replay_concurrency,
        "replay_mode": replay_mode,
        "router_mode": router_mode,
        "arrival_speedup_ratio": arrival_speedup_ratio,
        "request_rate": request_rate,
        "arrival_interval_ms": arrival_interval_ms,
        "arrival_seed": arrival_seed,
        "turns_per_session": turns_per_session,
        "shared_prefix_ratio": shared_prefix_ratio,
        "num_prefix_groups": num_prefix_groups,
        "inter_turn_delay_ms": inter_turn_delay_ms,
        "accumulate_session_deltas": accumulate_session_deltas,
        "model_name": model_name,
        "sla_ttft_ms": sla_ttft_ms,
        "sla_itl_ms": sla_itl_ms,
        "sla_e2e_ms": sla_e2e_ms,
        "capture_per_request": capture_per_request,
        "capture_planner_details": capture_planner_details,
        "kv_event_lag_ms": kv_event_lag_ms,
    }
    replay_kwargs.update(_telemetry_kwargs(telemetry_options))
    if capture_per_request and replay_mode == "online":
        raise ValueError("capture_per_request only supports replay_mode='offline'")
    if planner_config is not None:
        if replay_mode != "offline":
            raise ValueError(
                "planner_config replay only supports replay_mode='offline'"
            )
        return _run_with_planner(
            lambda adapter: _run_mocker_synthetic_trace_replay(
                input_tokens,
                output_tokens,
                request_count,
                **_with_planner_telemetry(replay_kwargs, adapter),
                scaling_policy=adapter,
            ),
            planner_config=planner_config,
            extra_engine_args=extra_engine_args,
            prefill_engine_args=prefill_engine_args,
            decode_engine_args=decode_engine_args,
            performance_model_metadata=performance_model_metadata,
            benchmark_granularity=benchmark_granularity,
            capture_planner_details=capture_planner_details,
        )
    result = _run_mocker_synthetic_trace_replay(
        input_tokens,
        output_tokens,
        request_count,
        **replay_kwargs,
        scaling_policy=None,
    )
    if replay_mode == "online":
        return result
    return _materialize_offline_report(result, planner=None)
