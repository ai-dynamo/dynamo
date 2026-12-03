# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo-backed implementation of the Sweeper replay-runner contract.

This is a compatibility composition over the current Dynamo replay API.  Sweeper
passes only a serializable ``ReplaySpec``; this module resolves Dynamo runtime
hooks and translates the neutral spec to the existing replay entry points.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Any

from aisim.runner import EngineReplayRunnerFactory, materialize_engine_launch_config
from aisim.sweeper.provider import JSONValue, RuntimeHookSpec
from aisim.sweeper.replay import (
    HookCapability,
    ReplayOutputRequirements,
    ReplayReport,
    ReplaySpec,
    RunnerCapabilities,
)

from dynamo.llm import KvRouterConfig
from dynamo.mocker.config import normalize_mocker_config, performance_config
from dynamo.planner.core.types import TrafficObservation
from dynamo.replay.api import (
    TelemetryOptions,
    run_synthetic_trace_replay,
    run_trace_replay,
)

_PLANNER_HOOK = HookCapability(
    provider="dynamo.planner",
    kind="scaling_policy",
    api_version=1,
)
_ROUTER_HOOK = HookCapability(
    provider="dynamo.router",
    kind="placement_policy",
    api_version=1,
)
_REPLAY_SPEC_API_VERSION = 1


@dataclass(frozen=True)
class DynamoReplayRunnerFactory:
    """Serializable factory for the current Dynamo offline replay composition."""

    trace_block_size: int = 512
    benchmark_granularity: int = 8

    def capabilities(self) -> RunnerCapabilities:
        """Advertise the backend/topology and Dynamo hook support."""

        engine_capabilities = EngineReplayRunnerFactory().capabilities()
        return RunnerCapabilities(
            # Runner-owned constant: do not inherit the consumer package's default,
            # otherwise an old Dynamo wheel can self-certify against a newer spec.
            replay_spec_api_version=_REPLAY_SPEC_API_VERSION,
            supported_backend_topologies=tuple(
                (backend, topology)
                for backend, topology in engine_capabilities.supported_backend_topologies
                if backend in ("vllm", "sglang", "trtllm")
                and topology in ("agg", "disagg")
            ),
            supported_hooks=(_PLANNER_HOOK, _ROUTER_HOOK),
            supports_disaggregated_attention_dp=(
                engine_capabilities.supports_disaggregated_attention_dp
            ),
            supported_execution_modes=("offline",),
            supported_trace_formats=(
                "mooncake",
                "mooncake-delta",
                "agentic_mooncake",
                "applied_compute_agentic",
                "dynamo",
                "weka",
            ),
            supports_agentic_lanes=engine_capabilities.supports_agentic_lanes,
            supports_agentic_host_offload=(
                engine_capabilities.supports_agentic_host_offload
            ),
            supports_generic_speculation=(
                engine_capabilities.supports_generic_speculation
            ),
            supports_mtp_expected_acceptance=(
                engine_capabilities.supports_mtp_expected_acceptance
            ),
            supports_mtp_host_offload=engine_capabilities.supports_mtp_host_offload,
            # The composed mocker path preserves HBM-only MTP and decode-speedup
            # support. The shared G2 gate and native guard reject that combination.
            supports_agentic_speculative_decoding=True,
            supports_agentic_snapshots=engine_capabilities.supports_agentic_snapshots,
            supports_agentic_warmup=engine_capabilities.supports_agentic_warmup,
            supports_agentic_live_warmup=(
                engine_capabilities.supports_agentic_live_warmup
            ),
            supports_agentic_profile=engine_capabilities.supports_agentic_profile,
            # Engine args, state cache included, reach AISimulate's engine config.
            supports_state_cache=engine_capabilities.supports_state_cache,
            supports_weka_client=engine_capabilities.supports_weka_client,
            supports_weka_chat_template=(
                engine_capabilities.supports_weka_chat_template
            ),
            # The mocker maps the engine's `Disk` residency events to the router's
            # disk tier, so a role may carry `kvcr.g3`.
            supports_kvcr_g3=True,
            # Full AgentX runtime conformance remains a separate checkpoint.
            # Keep the public runner honest about the narrower integration here.
            supported_agentic_topologies=tuple(
                topology
                for topology in engine_capabilities.supported_agentic_topologies
                if topology in ("agg", "disagg")
            ),
            supported_agentic_backends=engine_capabilities.supported_agentic_backends,
            agentic_qualification="functional_only",
            # The AIS model config carries these to replay timing and capacity.
            supported_engine_model_controls=(
                "gemm_quant_mode",
                "kvcache_quant_mode",
                "fmha_quant_mode",
            ),
        )

    def create(self, worker_id: int) -> DynamoReplayRunner:
        """Create one reusable worker-local runner."""

        return DynamoReplayRunner(
            worker_id=worker_id,
            capabilities=self.capabilities(),
            trace_block_size=self.trace_block_size,
            benchmark_granularity=self.benchmark_granularity,
        )


@dataclass
class DynamoReplayRunner:
    """Translate neutral replay specifications to the current Dynamo replay API."""

    worker_id: int
    capabilities: RunnerCapabilities
    trace_block_size: int = 512
    benchmark_granularity: int = 8

    def run(
        self,
        spec: ReplaySpec,
        *,
        output_requirements: ReplayOutputRequirements | None = None,
    ) -> ReplayReport:
        """Execute one trace or synthetic replay with requested Dynamo hooks."""

        output_requirements = output_requirements or ReplayOutputRequirements()
        self.capabilities.require_compatible(spec)
        execution_model = self._execution_target_model(spec)
        (
            planner_config,
            router_mode,
            router_config,
            ais_perf_config,
            conversation_affinity,
            ais_perf_config_from_engine,
        ) = self._resolve_hooks(spec.runtime_hooks)
        if ais_perf_config_from_engine:
            deployment = spec.backend_deployment
            role = "aggregated" if deployment.deployment_mode == "agg" else "prefill"
            ais_perf_config = performance_config(self._engine_args(deployment, role))
            if ais_perf_config is None:
                raise ValueError(
                    "router.ais_perf_model: {use: engine} needs an AIS perf model "
                    f"on the {role} engine; it has none"
                )
        planner_warmup = self._planner_warmup(spec.runtime_hooks)
        common: dict[str, Any] = {
            "router_mode": router_mode,
            "router_config": router_config,
            "router_ais_perf_model": ais_perf_config,
            "arrival_speedup_ratio": self._arrival_speedup_ratio(spec),
            "replay_concurrency": self._effective_in_flight_cap(spec),
            "planner_config": planner_config,
            "performance_model_metadata": (
                getattr(spec.backend_deployment, "performance_model_metadata", {})
            ),
            "benchmark_granularity": self.benchmark_granularity,
            # Sweeper uses the lightweight default. CLI and other callers can
            # explicitly request detailed output through the Runner contract.
            "capture_per_request": output_requirements.capture_per_request,
            "capture_planner_details": output_requirements.include_raw_report,
            "telemetry_options": (
                TelemetryOptions(
                    sample_interval_ms=output_requirements.telemetry_sample_interval_ms
                )
                if output_requirements.capture_telemetry
                else None
            ),
            **self._goodput_sla_kwargs(spec),
        }

        if planner_warmup is not None:
            # A live retune sweep's candidate warms its load predictor with
            # the recorded history before the window.
            if not self._is_trace(spec):
                raise ValueError("planner warmup observations require a trace replay")
            common["_planner_warmup_observations"] = planner_warmup
        if conversation_affinity is not None:
            if not self._is_trace(spec):
                raise ValueError("conversation_affinity requires an agentic trace")
            common["conversation_affinity"] = conversation_affinity
        if self._is_trace(spec):
            report = self._run_trace(spec, common, execution_model=execution_model)
        else:
            common.update(self._synthetic_kwargs(spec))
            report = self._run_synthetic(spec, common)

        metrics, metadata = self._normalize_report(report, output_requirements)
        trace_format = spec.workload.get("trace_format")
        agentic_lanes = spec.workload.get("agentic_lanes")
        if (
            "agentic_graph" in metadata
            or trace_format in {"weka", "agentic_mooncake"}
            or (trace_format == "dynamo" and agentic_lanes is not None)
        ):
            metadata.update(
                agentic_qualification=self.capabilities.agentic_qualification,
                agentic_input_format=trace_format,
                agentic_lanes=agentic_lanes,
            )
        self._require_goodput_metric(metrics, spec)
        return ReplayReport(metrics=metrics, metadata=metadata)

    def close(self) -> None:
        """Release runner-local resources.

        The current replay entry points are call-scoped and retain no resources
        between candidates.
        """

    @staticmethod
    def _planner_warmup(
        hooks: tuple[RuntimeHookSpec, ...],
    ) -> list[TrafficObservation] | None:
        """The Planner hook's ``warmup_observations`` rows, if it has any."""

        for hook in hooks:
            if not _PLANNER_HOOK.supports(hook):
                continue
            rows = hook.config.get("warmup_observations")
            if rows is None:
                return None
            if not isinstance(rows, list) or not all(
                isinstance(row, list) for row in rows
            ):
                raise TypeError(
                    "Dynamo Planner hook warmup_observations must be a list of rows"
                )
            return [TrafficObservation(*row) for row in rows]
        return None

    @staticmethod
    def _resolve_hooks(
        hooks: tuple[RuntimeHookSpec, ...],
    ) -> tuple[
        dict[str, JSONValue] | None,
        str,
        KvRouterConfig | None,
        dict[str, JSONValue] | None,
        dict[str, JSONValue] | None,
        bool,
    ]:
        planner_config: dict[str, JSONValue] | None = None
        router_mode = "round_robin"
        router_config: KvRouterConfig | None = None
        ais_perf_config: dict[str, JSONValue] | None = None
        conversation_affinity = None
        # Set when the router takes the perf model of the engine it routes to.
        ais_perf_config_from_engine = False
        planner_seen = False
        router_seen = False
        for hook in hooks:
            if _PLANNER_HOOK.supports(hook):
                if planner_seen:
                    raise ValueError(
                        "ReplaySpec contains multiple Planner scaling hooks"
                    )
                planner_seen = True
                raw_config = hook.config.get("planner_config")
                if not isinstance(raw_config, dict):
                    raise TypeError(
                        "Dynamo Planner hook config requires a planner_config mapping"
                    )
                planner_config = raw_config
                continue
            if _ROUTER_HOOK.supports(hook):
                if router_seen:
                    raise ValueError(
                        "ReplaySpec contains multiple Router placement hooks"
                    )
                router_seen = True
                conversation_affinity = hook.config.get("conversation_affinity")
                router_mode = str(hook.config.get("router_mode", "kv_router"))
                raw_config = hook.config.get("router_config")
                if not isinstance(raw_config, dict):
                    raise TypeError(
                        "Dynamo Router hook config requires a router_config mapping"
                    )
                router_config = KvRouterConfig.from_json(json.dumps(raw_config))
                raw_ais = hook.config.get("ais_perf_config")
                raw_from_engine = hook.config.get("ais_perf_config_from_engine")
                if raw_from_engine is not None and raw_from_engine is not True:
                    raise TypeError(
                        "Dynamo Router ais_perf_config_from_engine must be true "
                        "or absent"
                    )
                ais_perf_config_from_engine = raw_from_engine is True
                if raw_ais is not None:
                    if not isinstance(raw_ais, dict):
                        raise TypeError(
                            "Dynamo Router AIS config must be a mapping or null"
                        )
                    if ais_perf_config_from_engine:
                        raise ValueError(
                            "Dynamo Router hook config has both ais_perf_config "
                            "and ais_perf_config_from_engine"
                        )
                    ais_perf_config = raw_ais
                continue
            raise ValueError(
                f"unsupported Dynamo runtime hook "
                f"{hook.provider}:{hook.kind}@{hook.api_version}"
            )
        return (
            planner_config,
            router_mode,
            router_config,
            ais_perf_config,
            conversation_affinity,
            ais_perf_config_from_engine,
        )

    @staticmethod
    def _is_trace(spec: ReplaySpec) -> bool:
        return (
            spec.workload.get("trace_path") is not None
            or spec.workload.get("trace_paths") is not None
        )

    @staticmethod
    def _arrival_speedup_ratio(spec: ReplaySpec) -> float:
        if DynamoReplayRunner._is_trace(spec):
            return _float_value(
                spec.workload.get("arrival_speedup_ratio", 1.0),
                "arrival_speedup_ratio",
            )
        return 1.0

    @staticmethod
    def _effective_in_flight_cap(spec: ReplaySpec) -> int | None:
        if DynamoReplayRunner._is_trace(spec):
            value = spec.workload.get("replay_concurrency")
            return (
                _int_value(value, "replay_concurrency") if value is not None else None
            )
        if spec.concurrency is not None:
            return spec.concurrency
        value = spec.workload.get("concurrency")
        if value is not None:
            return _int_value(value, "concurrency")
        if spec.workload.get("kv_load_ratio") is not None:
            return _kv_load_concurrency(spec)
        return None

    @staticmethod
    def _goodput_sla_kwargs(spec: ReplaySpec) -> dict[str, float | None]:
        raw_sla = spec.goal.get("sla")
        if not isinstance(raw_sla, dict):
            return {}
        return {
            "sla_ttft_ms": _optional_float(raw_sla.get("ttft_ms"), "sla.ttft_ms"),
            "sla_itl_ms": _optional_float(raw_sla.get("itl_ms"), "sla.itl_ms"),
            "sla_e2e_ms": _optional_float(raw_sla.get("e2e_ms"), "sla.e2e_ms"),
        }

    @staticmethod
    def _execution_target_model(spec: ReplaySpec) -> str | None:
        if not DynamoReplayRunner._is_trace(spec):
            return None
        trace_format = spec.workload.get("trace_format", "mooncake")
        if trace_format not in {"weka", "agentic_mooncake", "dynamo"}:
            return None

        deployment = spec.backend_deployment
        if deployment.deployment_mode == "agg":
            role = "aggregated"
            raw_engine_args = deployment.agg_engine_args
        else:
            role = "decode"
            raw_engine_args = deployment.decode_engine_args

        # Accept both the upstream wire spelling and the canonical AIS identity.
        candidates: list[Any] = []
        metadata = deployment.performance_model_metadata.get(role)
        if isinstance(metadata, Mapping):
            config = metadata.get("config")
            if isinstance(config, Mapping):
                candidates += [config.get("model_path"), config.get("model")]
        if isinstance(raw_engine_args, Mapping):
            candidates.append(raw_engine_args.get("aic_model_path"))
            rank = raw_engine_args.get("rank", raw_engine_args)
            if isinstance(rank, Mapping):
                ais_config = rank.get("ais_perf_config")
                if isinstance(ais_config, Mapping):
                    candidates.append(ais_config.get("model"))
                timing = rank.get("timing_model")
                if isinstance(timing, Mapping) and isinstance(
                    timing.get("config"), Mapping
                ):
                    candidates.append(timing["config"].get("model"))
        for model in candidates:
            if isinstance(model, str) and model.strip():
                return model.strip()
        if trace_format == "dynamo":
            # The native loader distinguishes standard from agentic Dynamo
            # traces and enforces a target model only for the latter.
            return None
        raise ValueError("agentic execution requires a configured target model")

    @staticmethod
    def _engine_args(deployment, role: str) -> dict[str, JSONValue]:
        payload = getattr(
            deployment,
            "agg_engine_args" if role == "aggregated" else f"{role}_engine_args",
        )
        if payload is None:
            raise ValueError("ReplaySpec is missing required engine arguments")
        try:
            launch = materialize_engine_launch_config(
                deployment.backend,
                deployment.backend_version,
                deployment.parallel_config,
                payload,
                role,
            )
        except ValueError as exc:
            if (
                "native_host_offload with speculative decoding requires canonical mtp speculation"
                in str(exc)
                and isinstance(payload, Mapping)
                and _has_canonical_mtp_host_offload(payload)
            ):
                launch = _materialize_canonical_mtp_host_offload(
                    deployment, payload, role
                )
            else:
                raise
        return normalize_mocker_config(launch)

    def _run_trace(
        self,
        spec: ReplaySpec,
        common: dict[str, Any],
        *,
        execution_model: str | None,
    ):
        deployment = spec.backend_deployment
        raw_paths = spec.workload.get("trace_paths")
        trace_files: str | list[str]
        if raw_paths is not None:
            if not isinstance(raw_paths, list) or not all(
                isinstance(path, str) for path in raw_paths
            ):
                raise TypeError("trace workload trace_paths must be a string list")
            trace_files = raw_paths
        else:
            trace_path = spec.workload["trace_path"]
            if not isinstance(trace_path, str):
                raise TypeError("trace workload requires a string trace_path")
            trace_files = trace_path
        trace_format = spec.workload.get("trace_format", "mooncake")
        if not isinstance(trace_format, str):
            raise TypeError("trace workload requires a string trace_format")
        agentic_lanes = spec.workload.get("agentic_lanes")
        workload_options = {
            name: spec.workload[name]
            for name in (
                "agentic_snapshot",
                "agentic_warmup",
                "agentic_warmup_policy",
                "agentic_profile",
                "weka_client",
                "weka_chat_template",
            )
            if name in spec.workload
        }
        trace_block_size = spec.workload.get("trace_block_size")
        # Weka and Dynamo traces carry their source block size in the trace
        # metadata. Leave it unset so AISimulate can validate and use that
        # embedded value instead of imposing the synthetic-workload default.
        if trace_format not in {"weka", "dynamo"} and trace_block_size is None:
            trace_block_size = self.trace_block_size
        # Trace replays use ordinal request ids and the canonical router seed,
        # so a candidate's score depends only on its configuration and the
        # trace.
        if deployment.deployment_mode == "agg":
            return run_trace_replay(
                trace_files=trace_files,
                trace_format=trace_format,
                weka_nested_timestamp_basis=spec.workload.get(
                    "weka_nested_timestamp_basis"
                ),
                trace_block_size=trace_block_size,
                max_sim_time_ms=spec.workload.get("max_sim_time_ms"),
                agentic_lanes=agentic_lanes,
                **workload_options,
                execution_model=execution_model,
                extra_engine_args=self._engine_args(deployment, "aggregated"),
                num_workers=deployment.num_workers,
                _deterministic=True,
                **common,
            )
        return run_trace_replay(
            trace_files=trace_files,
            trace_format=trace_format,
            weka_nested_timestamp_basis=spec.workload.get(
                "weka_nested_timestamp_basis"
            ),
            trace_block_size=trace_block_size,
            max_sim_time_ms=spec.workload.get("max_sim_time_ms"),
            agentic_lanes=agentic_lanes,
            **workload_options,
            execution_model=execution_model,
            prefill_engine_args=self._engine_args(deployment, "prefill"),
            decode_engine_args=self._engine_args(deployment, "decode"),
            num_prefill_workers=deployment.num_prefill_workers,
            num_decode_workers=deployment.num_decode_workers,
            _deterministic=True,
            **common,
        )

    def _run_synthetic(self, spec: ReplaySpec, common: dict[str, Any]):
        deployment = spec.backend_deployment
        if deployment.deployment_mode == "agg":
            return run_synthetic_trace_replay(
                extra_engine_args=self._engine_args(deployment, "aggregated"),
                num_workers=deployment.num_workers,
                **common,
            )
        return run_synthetic_trace_replay(
            prefill_engine_args=self._engine_args(deployment, "prefill"),
            decode_engine_args=self._engine_args(deployment, "decode"),
            num_prefill_workers=deployment.num_prefill_workers,
            num_decode_workers=deployment.num_decode_workers,
            **common,
        )

    @staticmethod
    def _synthetic_kwargs(spec: ReplaySpec) -> dict[str, JSONValue]:
        workload = spec.workload
        request_rate = workload.get("request_rate")
        rate: float | None = None
        raw_interval = workload.get("arrival_interval_ms")
        arrival_interval_ms = (
            _float_value(raw_interval, "arrival_interval_ms")
            if raw_interval is not None
            else None
        )
        if request_rate is not None:
            rate = _float_value(request_rate, "request_rate")
            if rate <= 0.0:
                raise ValueError(
                    f"synthetic replay requires a positive request_rate, got {rate}"
                )
        if rate is not None and arrival_interval_ms is not None:
            raise ValueError("synthetic replay cannot set both rate and interval")
        load: float
        if spec.concurrency is not None:
            load = float(spec.concurrency)
        elif workload.get("concurrency") is not None:
            load = _float_value(workload["concurrency"], "concurrency")
        elif rate is not None:
            load = rate
        elif arrival_interval_ms is not None and arrival_interval_ms > 0:
            load = 1000.0 / arrival_interval_ms
        elif workload.get("kv_load_ratio") is not None:
            load = float(_kv_load_concurrency(spec))
        else:
            raise ValueError(
                "synthetic replay requires concrete concurrency or request_rate"
            )
        raw_count = workload.get("request_count")
        request_count = (
            _int_value(raw_count, "request_count")
            if raw_count is not None
            else max(
                1,
                round(
                    _float_value(workload["num_request_ratio"], "num_request_ratio")
                    * load
                ),
            )
        )
        load_type = str(workload.get("load_type", "constant_rate"))
        return {
            "input_tokens": _int_value(workload["isl"], "isl"),
            "output_tokens": _int_value(workload["osl"], "osl"),
            "request_count": request_count,
            "request_rate": rate if load_type == "poisson" else None,
            "arrival_interval_ms": (
                arrival_interval_ms
                if arrival_interval_ms is not None
                else (1000.0 / rate if rate is not None else None)
            )
            if load_type != "poisson"
            else None,
            "arrival_seed": _int_value(
                workload.get("arrival_seed", 42), "arrival_seed"
            ),
            "turns_per_session": _int_value(
                workload.get("turns_per_session", 1), "turns_per_session"
            ),
            "shared_prefix_ratio": _float_value(
                workload.get("shared_prefix_ratio", 0.0), "shared_prefix_ratio"
            ),
            "num_prefix_groups": _int_value(
                workload.get("num_prefix_groups", 0), "num_prefix_groups"
            ),
            "inter_turn_delay_ms": _float_value(
                workload.get("inter_turn_delay_ms", 0.0), "inter_turn_delay_ms"
            ),
            # Session sources author each turn's new input; replay prefixes it
            # with the earlier turns, as AISimulate's engine stack does.
            "accumulate_session_deltas": (
                workload.get("source_type") == "synthetic-session"
            ),
        }

    @staticmethod
    def _normalize_report(
        report: Any,
        output_requirements: ReplayOutputRequirements,
    ) -> tuple[dict[str, float], dict[str, JSONValue]]:
        metadata: dict[str, JSONValue] = {}
        if hasattr(report, "summary"):
            trace_report = dict(report.summary)
            planner = getattr(report, "planner", None)
            if planner is not None:
                trace_report["planner_total_ticks"] = float(planner.total_ticks)
                metadata["planner_total_ticks"] = int(planner.total_ticks)
        elif hasattr(report, "trace_report"):
            trace_report = dict(report.trace_report)
            if hasattr(report, "total_ticks"):
                trace_report["planner_total_ticks"] = float(report.total_ticks)
                metadata["planner_total_ticks"] = int(report.total_ticks)
        else:
            trace_report = dict(report)

        for name in (
            "agentic_graph",
            "agentic_model_projection",
            "agentic_snapshots",
            "agentic_phases",
            "agentic_profile",
        ):
            value = trace_report.get(name)
            if isinstance(value, (dict, list)):
                metadata[name] = value
        resolved_weka_basis = trace_report.get("weka_nested_timestamp_basis")
        if isinstance(resolved_weka_basis, str):
            metadata["weka_nested_timestamp_basis"] = resolved_weka_basis

        metrics: dict[str, float] = {}
        for name, value in trace_report.items():
            if isinstance(value, Real):
                metrics[str(name)] = float(value)
        if (
            output_requirements.include_raw_report
            or output_requirements.capture_per_request
        ):
            if hasattr(report, "to_dict"):
                native_report = report.to_dict()
            elif hasattr(report, "trace_report"):
                native_report = {"trace_report": dict(report.trace_report)}
            else:
                native_report = dict(report)
            metadata["native_report"] = native_report
        if output_requirements.capture_telemetry:
            metadata["telemetry"] = report.telemetry.to_dict()
        return metrics, metadata

    @staticmethod
    def _require_goodput_metric(metrics: dict[str, float], spec: ReplaySpec) -> None:
        if "goodput_output_throughput_tok_s" in metrics:
            return
        target = str(_plain(spec.goal.get("target", "throughput")))
        raw_objectives = spec.goal.get("pareto_objectives")
        objectives = (
            {str(_plain(item)) for item in raw_objectives}
            if target == "pareto" and isinstance(raw_objectives, list)
            else {target}
        )
        if not objectives.intersection({"goodput", "goodput_per_gpu"}):
            return
        raise RuntimeError(
            "Dynamo replay did not emit goodput_output_throughput_tok_s for a "
            "goodput objective; install a replay version with per-request SLA "
            "accounting"
        )


def _plain(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _has_canonical_mtp_host_offload(payload: Mapping[str, JSONValue]) -> bool:
    rank = payload.get("rank", payload)
    if not isinstance(rank, Mapping) or rank.get("native_host_offload") is None:
        return False
    timing = rank.get("timing_model")
    identity = timing.get("config") if isinstance(timing, Mapping) else None
    return any(
        isinstance(spec, Mapping) and spec.get("kind") == "mtp"
        for spec in (
            rank.get("speculation"),
            identity.get("speculation") if isinstance(identity, Mapping) else None,
        )
    )


def _materialize_canonical_mtp_host_offload(
    deployment, payload: Mapping[str, JSONValue], role: str
) -> dict[str, JSONValue]:
    """Work around aisim-core rewriting provider='aic' -> 'ais' before
    EngineLaunchConfig::has_canonical_mtp_timing() checks provider == 'aic'."""
    from aisim import _runtime
    from aisim.runner import _materialize_engine_role, _startup_delay_ms

    descriptor = _materialize_engine_role(
        deployment.backend,
        deployment.backend_version,
        deployment.parallel_config,
        payload,
        role,
    )
    descriptor["rank"]["worker_type"] = role
    host_offload = descriptor["rank"].pop("native_host_offload", None)
    launch = json.loads(
        _runtime.engine_launch_from_replay_role_json(
            json.dumps(descriptor, allow_nan=False),
            _startup_delay_ms(payload) / 1000.0,
        )
    )
    if host_offload is not None:
        launch["engine"]["native_host_offload"] = host_offload
    timing = launch["engine"].get("timing_model")
    if isinstance(timing, dict) and timing.get("provider") == "ais":
        timing["provider"] = "aic"
    return launch


def _numeric_value(value: JSONValue, name: str) -> str | int | float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(f"replay field {name} must be numeric")
    return value


def _float_value(value: JSONValue, name: str) -> float:
    return float(_numeric_value(value, name))


def _int_value(value: JSONValue, name: str) -> int:
    return int(_numeric_value(value, name))


def _optional_float(value: JSONValue, name: str) -> float | None:
    return _float_value(value, name) if value is not None else None


def _kv_load_concurrency(spec: ReplaySpec) -> int:
    """Resolve direct-predict KV-relative load from concrete engine capacity."""

    ratio = _float_value(spec.workload["kv_load_ratio"], "kv_load_ratio")
    if not math.isfinite(ratio) or ratio < 0.0:
        raise ValueError(f"kv_load_ratio must be finite and non-negative, got {ratio}")
    deployment = spec.backend_deployment
    if deployment.deployment_mode == "disagg":
        replicas = deployment.num_decode_workers
        role = "decode"
    else:
        replicas = deployment.num_workers
        role = "aggregated"
    args = DynamoReplayRunner._engine_args(deployment, role)
    capacity_tokens = (
        args["engine"]["num_gpu_blocks"]
        * args["engine"]["block_size"]
        * max(args["dp_size"], 1)
        * max(replicas, 1)
    )
    expected_tokens = _int_value(spec.workload["isl"], "isl") + (
        _int_value(spec.workload["osl"], "osl") // 2
    )
    if expected_tokens <= 0 or capacity_tokens < expected_tokens:
        raise ValueError(
            f"{role} KV capacity {capacity_tokens} tokens cannot hold one "
            f"request averaging {expected_tokens} tokens"
        )
    return max(1, int(ratio * (capacity_tokens // expected_tokens)))
