# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo-backed implementation of the Sweeper replay-runner contract.

Sweeper passes only a serializable ``ReplaySpec``. This module resolves Dynamo
runtime hooks and replays the workload AISim's traffic builder makes from
the spec, the same workload AISim's engine stack replays.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from numbers import Real
from typing import Any, Literal, cast

from aisim.runner import (
    EngineReplayRunnerFactory,
    materialize_engine_launch_config,
    materialize_runtime_traffic,
)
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
from dynamo.replay.api import TelemetryOptions, _perf_model_inputs, run_traffic_replay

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
    """Replay neutral replay specifications on Dynamo's router and planner."""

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
        is_trace = self._is_trace(spec)
        if planner_warmup is not None and not is_trace:
            # A live retune sweep's candidate warms its load predictor with
            # the recorded history before the window.
            raise ValueError("planner warmup observations require a trace replay")
        if conversation_affinity is not None and not is_trace:
            raise ValueError("conversation_affinity requires an agentic trace")
        names_source = spec.workload.get("source_type") is not None
        if not names_source:
            spec = _with_named_source_and_load(spec)
        traffic = materialize_runtime_traffic(
            spec, trace_block_size=self.trace_block_size
        )
        if not names_source and not is_trace:
            # Turns of such a workload never carried the session's earlier turns.
            traffic["accumulate_session_history"] = False
        if execution_model is not None:
            traffic["execution_model"] = execution_model
        deployment = spec.backend_deployment
        if deployment.deployment_mode == "agg":
            engines: dict[str, Any] = {
                "extra_engine_args": self._engine_args(deployment, "aggregated"),
                "num_workers": deployment.num_workers,
            }
        else:
            engines = {
                "prefill_engine_args": self._engine_args(deployment, "prefill"),
                "decode_engine_args": self._engine_args(deployment, "decode"),
                "num_prefill_workers": deployment.num_prefill_workers,
                "num_decode_workers": deployment.num_decode_workers,
            }
        # The router's perf config, resolved as run_trace_replay resolves its
        # router_ais_perf_model keyword.
        router_ais_perf_config, *_ = _perf_model_inputs(
            ais_perf_config=None,
            router_ais_perf_model=ais_perf_config,
            ais_perf_model=None,
            router_mode=router_mode,
            router_config=router_config,
            extra_engine_args=engines.get("extra_engine_args"),
            prefill_engine_args=engines.get("prefill_engine_args"),
            decode_engine_args=engines.get("decode_engine_args"),
        )
        sla = self._goodput_sla_kwargs(spec)
        report = run_traffic_replay(
            traffic,
            **engines,
            router_mode=router_mode,
            router_config=router_config,
            ais_perf_config=router_ais_perf_config,
            conversation_affinity=conversation_affinity,
            planner_config=planner_config,
            planner_warmup_observations=planner_warmup,
            performance_model_metadata=(
                getattr(spec.backend_deployment, "performance_model_metadata", {})
            ),
            benchmark_granularity=self.benchmark_granularity,
            # Sweeper uses the lightweight default. CLI and other callers can
            # explicitly request detailed output through the Runner contract.
            capture_per_request=output_requirements.capture_per_request,
            capture_planner_details=output_requirements.include_raw_report,
            telemetry_options=(
                TelemetryOptions(
                    sample_interval_ms=output_requirements.telemetry_sample_interval_ms
                )
                if output_requirements.capture_telemetry
                else None
            ),
            # Trace replays use ordinal request ids and the canonical router
            # seed, so a candidate's score depends only on its configuration
            # and the trace.
            deterministic=is_trace,
            sla_ttft_ms=sla.get("sla_ttft_ms"),
            sla_itl_ms=sla.get("sla_itl_ms"),
            sla_e2e_ms=sla.get("sla_e2e_ms"),
        )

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
        Literal["round_robin", "kv_router"],
        KvRouterConfig | None,
        dict[str, JSONValue] | None,
        dict[str, JSONValue] | None,
        bool,
    ]:
        planner_config: dict[str, JSONValue] | None = None
        router_mode: Literal["round_robin", "kv_router"] = "round_robin"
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
                # The replay binding rejects any other mode.
                router_mode = cast(
                    Literal["round_robin", "kv_router"],
                    str(hook.config.get("router_mode", "kv_router")),
                )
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


def _optional_float(value: JSONValue, name: str) -> float | None:
    return _float_value(value, name) if value is not None else None


def _with_named_source_and_load(spec: ReplaySpec) -> ReplaySpec:
    """Name the source and load of a workload written without ``source_type``.

    Such a workload has no ``load_type`` either. A request rate without one is
    a constant arrival interval.
    """
    workload = dict(spec.workload)
    if DynamoReplayRunner._is_trace(spec):
        workload["source_type"] = "trace"
        load_type = (
            "trace_timestamps"
            if workload.get("replay_concurrency") is None
            else "concurrency"
        )
    else:
        workload["source_type"] = "synthetic-session"
        if workload.get("turns_per_session") is None:
            workload["turns_per_session"] = 1
        concurrency = spec.concurrency
        if concurrency is None:
            concurrency = workload.get("concurrency")
        if concurrency is not None:
            workload["concurrency"] = concurrency
            load_type = "concurrency"
        elif workload.get("kv_load_ratio") is not None:
            load_type = "kv_capacity_fraction"
        else:
            load_type = "constant_rate"
    # A dumped config holds the key with a null value.
    if workload.get("load_type") is None:
        workload["load_type"] = load_type
    return replace(spec, workload=workload)
