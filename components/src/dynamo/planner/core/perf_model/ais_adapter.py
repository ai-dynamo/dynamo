# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planner AIS adapter for forward-pass performance modeling.

The AISimulate core wheel owns forward-pass estimates, tuning, and correction. The
Planner-owned engine-query layer derives queue drain, TTFT/ITL, and sustainable
engine capacity while this adapter keeps Planner policy local: next-request
synthesis, prefix-cache discounts, and attention-DP grouping.
"""

from __future__ import annotations

import json
import logging
import math
import os
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional

import msgspec
from aisim_core.datasets import prepare_execution_profile
from aisim_core.sdk import ForwardPassPerfModelConfig

from dynamo._internal.ais import op_data_errors
from dynamo.common.ais_perf_model import engine_perf_config
from dynamo.common.forward_pass_metrics import (
    FPM_VERSION,
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import (
    AISPerfModelSpec,
    PlannerConfig,
    ais_perf_model_role_config,
)
from dynamo.planner.core.perf_model.engine_query import (
    AggPrefillWorkload,
    AISCoreEnginePerfModel,
    EngineCapacityRequest,
    EnginePerfLimits,
    WorkerType,
)
from dynamo.planner.core.types import EngineCapabilities

logger = logging.getLogger(__name__)

_ENGINE_MODEL_EXCEPTIONS = (RuntimeError, ValueError, TypeError)
_ENGINE_MODEL_INIT_EXCEPTIONS = (ImportError, RuntimeError)

_OP_DATA_ERRORS = op_data_errors()

DEFAULT_MAX_NUM_BATCHED_TOKENS = 8192
DEFAULT_MAX_NUM_SEQS = 512
DEFAULT_MAX_KV_TOKENS = 2_000_000

# Upper bound on the applied KV hit rate discount. A full 1.0 reading would
# zero out queued/avg prefill tokens and could mask a genuine backlog; cap
# at 0.95 so the planner always sees *some* work ahead.
_MAX_KV_HIT_RATE_DISCOUNT = 0.95


def _clamp_kv_hit_rate(kv_hit_rate: Optional[float]) -> float:
    """Clamp a raw hit rate into the usable discount range.

    Returns 0.0 for ``None`` / NaN (no discount), otherwise clamps into
    ``[0.0, _MAX_KV_HIT_RATE_DISCOUNT]``.
    """
    if kv_hit_rate is None or math.isnan(kv_hit_rate):
        return 0.0
    return max(0.0, min(_MAX_KV_HIT_RATE_DISCOUNT, float(kv_hit_rate)))


@dataclass(frozen=True)
class PlannerEngineCapacity:
    """Normalized capacity result consumed by planner throughput scaling."""

    rps: float
    ttft_ms: Optional[float] = None
    itl_ms: Optional[float] = None
    e2e_latency_ms: Optional[float] = None
    eligible: bool = True


class _MovingAverage:
    """Fixed-window average for next-request synthesis, skipping leading zeros."""

    def __init__(self, max_len: int) -> None:
        self._max_len = max(1, max_len)
        self._values: list[float] = []
        self._sum = 0.0
        self._seen_nonzero = False

    def add_after_first_nonzero(self, value: float) -> None:
        if value > 0.0:
            self._seen_nonzero = True
        if not self._seen_nonzero:
            return
        value = max(0.0, value)
        self._values.append(value)
        self._sum += value
        if len(self._values) > self._max_len:
            self._sum -= self._values.pop(0)

    @property
    def has_samples(self) -> bool:
        return bool(self._values)

    @property
    def value(self) -> float:
        if not self._values:
            return 0.0
        return self._sum / len(self._values)


class PlannerEnginePerfModel:
    """Planner-facing wrapper around the AISimulate core engine-query layer.

    ``worker_type`` is one of ``prefill``, ``decode``, or ``aggregated``.
    """

    def __init__(
        self,
        *,
        worker_type: WorkerType,
        config: PlannerConfig,
        capabilities: Optional[EngineCapabilities],
    ) -> None:
        self._worker_type = worker_type
        self._config = config
        self._capabilities = capabilities
        self._engine_model: Optional[AISCoreEnginePerfModel] = None
        self._engine_model_key: Optional[tuple[Any, ...]] = None
        # Keep prepared inputs alive across limit changes and model rebuilds.
        self._profile_directory: Optional[TemporaryDirectory] = None
        self._profile_source: Optional[tuple[str, str]] = None
        self._profile_config: Optional[dict[str, Any]] = None
        # The config or list of configs the resolved entry was read from: the
        # files it names are read once, and again only when the value changes.
        self._written_perf_model: Any = None
        self._resolved_perf_model: Optional[dict[str, Any]] = None
        # Retained history is canonical; pending marks that the active engine
        # model has not successfully consumed the complete history.
        self._pending_iterations: list[list[ForwardPassMetrics]] = []
        self._retained_iterations: list[list[ForwardPassMetrics]] = []
        self._avg_isl = _MovingAverage(config.max_num_fpm_samples)
        self._avg_decode_length = _MovingAverage(config.max_num_fpm_samples)
        # Keep live workload state across AIS estimator rebuilds.
        self._agg_prefill_workload = (
            AggPrefillWorkload(config.max_num_fpm_samples)
            if worker_type == "aggregated"
            else None
        )

        self._init_engine_model()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def update_capabilities(self, capabilities: Optional[EngineCapabilities]) -> None:
        track_decode_worker = self._worker_type == "decode" and (
            self._config.ais_perf_model is None
            or (
                self._config.backend == "vllm"
                and self._capabilities is not None
                and self._capabilities.data_parallel_size is not None
            )
        )
        if track_decode_worker:
            previous_geometry = (
                self._attention_dp_size() or 1,
                self._effective_speculative_nextn(),
            )
        self._capabilities = capabilities
        if track_decode_worker and previous_geometry != (
            self._attention_dp_size() or 1,
            self._effective_speculative_nextn(),
        ):
            # Retained FPMs don't identify the previous speculation depth or
            # support replay under a different attention-DP rank count.
            self._retained_iterations.clear()
            self._pending_iterations.clear()
        if self._engine_model is None:
            self._init_engine_model()
            return
        if self._model_key() != self._engine_model_key:
            self._engine_model = None
            self._engine_model_key = None
            self._init_engine_model()

    def _init_engine_model(self) -> None:
        model_key = self._model_key()
        limits = self._build_limits()
        if limits is None:
            logger.debug(
                "Engine limits are incomplete; delaying AIS perf model init for %s",
                self._worker_type,
            )
            return

        # Set when the fallback estimator refuses the config, so the error
        # below does not advise a fallback_policy the config already has.
        fallback_refusal: Optional[ValueError] = None
        fallback_data_unavailable = False
        ais_config: dict[str, Any] = {}
        try:
            ais_config = self._build_ais_config()
            try:
                self._engine_model = self._best_available(ais_config, limits)
            except _OP_DATA_ERRORS as e:
                # AISimulate never applies fallback_policy to missing data, so
                # the Planner applies it: fpm_regression reads no op data.
                if not _falls_back_without_op_data(ais_config):
                    raise
                logger.warning(
                    "AISimulate op-latency data for %s is unavailable; "
                    "falling back to estimation_mode=fpm_regression "
                    "(estimation_mode=%s, fallback_policy=%s): %s",
                    self._worker_type,
                    ais_config.get("estimation_mode"),
                    ais_config.get("fallback_policy"),
                    e,
                )
                fallback_config = {
                    **ais_config,
                    "estimation_mode": "fpm_regression",
                    "systems_paths": [],
                }
                try:
                    self._engine_model = self._best_available(fallback_config, limits)
                except _OP_DATA_ERRORS:
                    fallback_data_unavailable = True
                    raise
                except ValueError as fallback_error:
                    # Some configs, such as ngram speculation, need op-level
                    # timing; report the missing data rather than this.
                    fallback_refusal = fallback_error
                    raise e from fallback_error
            diagnostics = self._engine_diagnostics()
            logger.info(
                "Initialized AIS engine perf model for %s with source=%s readiness=%s",
                self._worker_type,
                diagnostics.get("source", "unknown"),
                diagnostics.get("readiness", "unknown"),
            )
            self._engine_model_key = model_key
        except _OP_DATA_ERRORS as e:
            if fallback_data_unavailable:
                fallback_advice = (
                    "; the fpm_regression fallback also could not load the "
                    "configured dataset"
                )
            elif fallback_refusal is None:
                fallback_advice = (
                    ", or set fallback_policy: allow to use an estimator that "
                    "needs no op-latency data"
                )
            else:
                fallback_advice = (
                    "; the fpm_regression fallback, which needs no op-latency "
                    f"data, cannot serve this config: {fallback_refusal}"
                )
            pin_advice = []
            for setting in ("AISIM_DATASET", "AISIM_DATA_LOCAL"):
                if os.environ.get(setting):
                    pin_advice.append(
                        f"; {setting}={os.environ[setting]} remains authoritative "
                        "for every estimator; populate that dataset in AISIM_DATA_CACHE "
                        "or provide its local copy with AISIM_DATA_LOCAL"
                    )
            roots = ais_config.get("systems_paths") or ()
            has_default = any(
                isinstance(r, str) and r.lower() == "default" for r in roots
            )
            has_other = any(
                not isinstance(r, str) or r.lower() != "default" for r in roots
            )
            if has_default:
                omit_advice = (
                    ", or omit 'default' from systems_paths" if has_other else ""
                )
                for setting in (
                    "AISIM_OP_LATENCY_DATASET",
                    "AISIM_OP_LATENCY_LOCAL",
                ):
                    if os.environ.get(setting):
                        pin_advice.append(
                            f"; {setting}={os.environ[setting]} pins the default "
                            f"op-latency root; fix or unset it{omit_advice}"
                        )
            fallback_advice += "".join(pin_advice)
            logger.error(
                "Failed to initialize AIS engine perf model for %s: the AISimulate "
                "op-latency data could not be loaded. The perf model stays "
                "unavailable. To recover, pre-seed AISIM_DATA_CACHE, set "
                "AISIM_OP_LATENCY_LOCAL to a local copy of the dataset, or set "
                "systems_paths to existing directories%s. Cause: %s",
                self._worker_type,
                fallback_advice,
                e,
            )
            self._engine_model = None
            self._engine_model_key = None
            return
        except _ENGINE_MODEL_INIT_EXCEPTIONS as e:
            logger.warning(
                "Failed to initialize AIS engine perf model for %s; "
                "perf model will stay unavailable until capabilities/config are fixed: %s",
                self._worker_type,
                e,
            )
            self._engine_model = None
            self._engine_model_key = None
            return

        try:
            if self._retained_iterations:
                self._engine_model.tune_with_fpms(self._retained_iterations)
                self._pending_iterations.clear()
        except _ENGINE_MODEL_EXCEPTIONS as e:
            if not self._pending_iterations:
                self._pending_iterations = list(self._retained_iterations)
            logger.warning(
                "Initialized AIS engine perf model for %s, but replaying retained "
                "observations failed; keeping the model available: %s",
                self._worker_type,
                e,
            )

    def _best_available(
        self, ais_config: dict[str, Any], limits: EnginePerfLimits
    ) -> AISCoreEnginePerfModel:
        return AISCoreEnginePerfModel.best_available(
            ais_config=ais_config,
            worker_type=self._worker_type,
            limits=limits,
            max_observations=self._config.max_num_fpm_samples,
            attention_dp_size=self._attention_dp_size() or 1,
            prefill_workload=self._agg_prefill_workload,
        )

    def _engine_diagnostics(self) -> dict[str, Any]:
        if self._engine_model is None:
            return {}
        try:
            diagnostics = self._engine_model.diagnostics()
            return diagnostics if isinstance(diagnostics, dict) else {}
        except _ENGINE_MODEL_EXCEPTIONS as e:
            logger.warning("AIS perf model diagnostics failed: %s", e)
            return {}

    def _engine_ready(self) -> bool:
        return self._engine_diagnostics().get("readiness") == "ready"

    def _limit_values(self) -> Optional[tuple[int, int, int]]:
        caps = self._capabilities
        if caps is None:
            return None
        if caps.max_num_batched_tokens is not None and caps.max_num_batched_tokens <= 0:
            return None
        if caps.max_num_seqs is not None and caps.max_num_seqs <= 0:
            return None
        if caps.max_kv_tokens is not None and caps.max_kv_tokens <= 0:
            return None

        # Match the historical engine-query defaults when the planner has a
        # capability object but an individual runtime limit has not been
        # published yet. This keeps the FPM regression path usable for tests
        # and partial worker metadata while still rejecting explicit invalid
        # values above.
        max_num_batched_tokens = (
            caps.max_num_batched_tokens or DEFAULT_MAX_NUM_BATCHED_TOKENS
        )
        max_num_seqs = caps.max_num_seqs or DEFAULT_MAX_NUM_SEQS
        max_kv_tokens = caps.max_kv_tokens or DEFAULT_MAX_KV_TOKENS
        return (max_num_batched_tokens, max_num_seqs, max_kv_tokens)

    def _build_limits(self) -> Optional[EnginePerfLimits]:
        values = self._limit_values()
        if values is None:
            return None
        max_num_batched_tokens, max_num_seqs, max_kv_tokens = values
        return EnginePerfLimits(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            max_kv_tokens=max_kv_tokens,
            decode_uses_batched_token_budget=self._decode_uses_batched_token_budget(),
        )

    def _decode_uses_batched_token_budget(self) -> bool:
        caps = self._capabilities
        # Only an advertised vLLM budget bounds ordinary decode on this path.
        if (
            self._worker_type != "decode"
            or self._config.backend != "vllm"
            or caps is None
            or caps.max_num_batched_tokens is None
            or self._attention_dp_size() is None
            or self._effective_speculative_nextn() > 0
        ):
            return False
        role = (
            self._configured_role() if self._config.ais_perf_model is not None else {}
        )
        return not (role.get("speculation") or role.get("nextn"))

    def _build_options(self) -> dict[str, int]:
        values = self._limit_values()
        if values is None:
            raise ValueError("engine limits must be available before building options")
        max_num_batched_tokens, max_num_seqs, max_kv_tokens = values
        return {
            "max_observations": self._config.max_num_fpm_samples,
            "min_observations": self._config.load_min_observations,
            "bucket_count": self._config.fpm_sample_bucket_size,
            "max_num_tokens": max_num_batched_tokens,
            "max_batch_size": max_num_seqs,
            "max_kv_tokens": max_kv_tokens,
        }

    def _configured_role(self) -> dict[str, Any]:
        spec = self._config.ais_perf_model
        if spec is None:
            raise ValueError("AIS role configuration is absent")
        if not isinstance(spec, AISPerfModelSpec):
            if self._written_perf_model != spec:
                # What a source named with `from` gives is checked here for
                # the first time; a config without `from` was checked when
                # the Planner config was loaded.
                self._resolved_perf_model = ais_perf_model_role_config(
                    self._worker_type, engine_perf_config(spec, self._worker_type)
                )
                self._written_perf_model = deepcopy(spec)
            if self._resolved_perf_model is None:
                raise RuntimeError("AIS perf model entry was not resolved")
            return self._resolved_perf_model
        source = spec.dataset_profiles.get(self._worker_type)
        if source is None:
            return spec.roles[self._worker_type]
        key = (source.root, source.manifest)
        if key != self._profile_source:
            directory = TemporaryDirectory(prefix="dynamo-ais-profile-")
            try:
                prepared = prepare_execution_profile(
                    Path(source.root),
                    source.manifest,
                    Path(directory.name) / "prepared",
                )
                normalized = ais_perf_model_role_config(self._worker_type, prepared)
            except BaseException:
                directory.cleanup()
                raise
            if self._profile_directory is not None:
                self._profile_directory.cleanup()
            self._profile_directory = directory
            self._profile_source = key
            self._profile_config = normalized
        if self._profile_config is None:
            raise RuntimeError("AIS dataset profile was not prepared")
        return self._profile_config

    def _build_ais_config(self) -> dict[str, Any]:
        spec = self._config.ais_perf_model
        if spec is None:
            config = asdict(
                ForwardPassPerfModelConfig(
                    model=self._config.model_name
                    or f"dynamo-planner:{self._config.namespace}",
                    system="unprofiled",
                    backend="vllm"
                    if self._config.backend == "mocker"
                    else self._config.backend,
                    worker_type=self._worker_type,
                    attention_dp=self._attention_dp_size() or 1,
                    estimation_mode="fpm_regression",
                )
            )
        else:
            config = deepcopy(self._configured_role())
        if self._capabilities is not None:
            block_size = self._capabilities.kv_cache_block_size
            if block_size is not None:
                if config.get("kv_block_size") not in (None, block_size):
                    raise ValueError(
                        "AIS kv_block_size conflicts with worker capabilities"
                    )
                config["kv_block_size"] = block_size
        nextn = self._effective_speculative_nextn()
        if self._worker_type != "prefill" and nextn > 0:
            speculation = config.get("speculation")
            if speculation is not None:
                if speculation["params"]["num_speculative_tokens"] != nextn:
                    raise ValueError(
                        "AIS speculation depth conflicts with worker capabilities"
                    )
            else:
                if config.get("nextn", 0) not in (0, nextn):
                    raise ValueError("AIS nextn conflicts with worker capabilities")
                config["nextn"] = nextn

        # Reuse upstream's legacy-options migration, including bucket_count's
        # square-root mapping (16 total buckets means a 4 by 4 grid).
        defaults = ForwardPassPerfModelConfig.from_legacy_engine_config(
            {
                "schema_version": 1,
                "model_name": config["model"],
                "system_name": config["system"],
                "backend": config["backend"],
                "tp_size": config["tp"],
                "pp_size": config["pp"],
            },
            self._worker_type,
            self._build_options(),
        ).estimator_config
        config["estimator_config"] = _merge_estimator_controls(
            defaults, config.get("estimator_config", {})
        )
        return config

    def _model_key(self) -> Optional[tuple[Any, ...]]:
        limits = self._build_limits()
        if limits is None:
            return None
        return (
            self._worker_type,
            limits,
            json.dumps(self._build_ais_config(), sort_keys=True, separators=(",", ":")),
        )

    def _effective_speculative_nextn(self) -> int:
        caps = self._capabilities
        if caps is not None and caps.speculative_nextn and caps.speculative_nextn > 0:
            return int(caps.speculative_nextn)
        return max(0, int(self._config.speculative_nextn or 0))

    def _attention_dp_size(self) -> Optional[int]:
        if self._config.ais_perf_model is not None:
            return self._configured_role()["attention_dp"]
        caps = self._capabilities
        if self._worker_type == "decode" and caps is not None:
            return caps.data_parallel_size
        return None

    # ------------------------------------------------------------------
    # Observation and bootstrap
    # ------------------------------------------------------------------

    def add_observations(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics]
    ) -> None:
        valid: dict[tuple[str, int], ForwardPassMetrics] = {}
        for key, fpm in fpm_stats.items():
            if self._is_supported_fpm(fpm):
                valid[key] = fpm
                self._observe_for_next_request(fpm)
        if not valid:
            return
        iterations = self._iteration_groups(valid, for_query=False)
        if self._agg_prefill_workload is not None:
            self._agg_prefill_workload.observe_iterations(
                iterations, attention_dp_size=self._attention_dp_size() or 1
            )
        self._tune(iterations)
        if (
            self._engine_model is not None
            and self._worker_type == "aggregated"
            and self._config.load_agg_itl_estimate == "expected"
        ):
            self._engine_model.observe_load_tick(iterations)

    def load_benchmark_fpms(
        self, fpms: list[ForwardPassMetrics], *, predicted_symmetric: bool = False
    ) -> None:
        valid = [fpm for fpm in fpms if self._is_supported_fpm(fpm)]
        if not valid:
            return
        # Benchmark prefill sizes calibrate engine cost, not the live workload.
        for fpm in valid:
            self._observe_decode_length(fpm.scheduled_requests)
        if predicted_symmetric:
            # Offline replay predicts each balanced step using a per-rank
            # workload. Only these synthetic samples have known rank alignment.
            ranks = range(self._attention_dp_size() or 1)
            self._tune(
                [
                    [msgspec.structs.replace(fpm, dp_rank=rank) for rank in ranks]
                    for fpm in valid
                ]
            )
        else:
            self._tune(self._iteration_groups_from_list(valid))

    def _observe_for_next_request(self, fpm: ForwardPassMetrics) -> None:
        scheduled = fpm.scheduled_requests
        if scheduled.num_prefill_requests > 0:
            self._avg_isl.add_after_first_nonzero(
                scheduled.sum_prefill_tokens / scheduled.num_prefill_requests
            )
        else:
            self._avg_isl.add_after_first_nonzero(0.0)
        self._observe_decode_length(scheduled)

    def _observe_decode_length(self, scheduled: ScheduledRequestMetrics) -> None:
        if scheduled.num_decode_requests > 0:
            self._avg_decode_length.add_after_first_nonzero(
                scheduled.sum_decode_kv_tokens / scheduled.num_decode_requests
            )

    def _tune(self, iterations: list[list[ForwardPassMetrics]]) -> None:
        if not iterations:
            return
        self._remember_iterations(iterations)
        if self._engine_model is not None:
            try:
                # A failed replay may have partially mutated this model. Only a
                # fresh model may replay retained history without duplication.
                self._engine_model.tune_with_fpms(iterations)
            except _ENGINE_MODEL_EXCEPTIONS as e:
                logger.warning("AIS perf model tuning failed: %s", e)
        else:
            self._pending_iterations.extend(iterations)
            self._pending_iterations = self._pending_iterations[
                -self._observation_history_limit() :
            ]

    def _observation_history_limit(self) -> int:
        default = self._config.max_num_fpm_samples
        spec = self._config.ais_perf_model
        if spec is None:
            return default
        controls = self._configured_role().get("estimator_config", {})
        return max(
            controls.get(estimator, {})
            .get("sampling", {})
            .get("max_observations", default)
            for estimator in ("fpm_regression", "correction")
        )

    def _remember_iterations(self, iterations: list[list[ForwardPassMetrics]]) -> None:
        self._retained_iterations.extend(iterations)
        self._retained_iterations = self._retained_iterations[
            -self._observation_history_limit() :
        ]

    def _is_supported_fpm(self, fpm: ForwardPassMetrics) -> bool:
        if fpm.version != FPM_VERSION:
            logger.warning(
                "Skipping unsupported FPM version %s; planner supports version %s",
                fpm.version,
                FPM_VERSION,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Query grouping
    # ------------------------------------------------------------------

    def query_groups(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics]
    ) -> list[tuple[str, list[ForwardPassMetrics]]]:
        """Group live FPMs for query-time estimates.

        Native AIS estimates require one FPM per attention-DP rank. When the
        engine model is unavailable, preserve legacy rank-local behavior.
        """
        groups = self._iteration_groups(fpm_stats, for_query=True)
        return [(self._group_label(group), group) for group in groups]

    def _iteration_groups(
        self,
        fpm_stats: dict[tuple[str, int], ForwardPassMetrics],
        *,
        for_query: bool,
    ) -> list[list[ForwardPassMetrics]]:
        should_group_for_engine = self._engine_model is not None if for_query else True
        if should_group_for_engine:
            dp_size = self._attention_dp_size()
            if dp_size is not None and dp_size > 1:
                by_worker: dict[str, list[ForwardPassMetrics]] = {}
                for (worker_id, _dp_rank), fpm in fpm_stats.items():
                    by_worker.setdefault(worker_id, []).append(fpm)
                return [
                    self._local_rank_group(group, dp_size)
                    for group in by_worker.values()
                ]
        return [
            [fpm]
            for (_worker_id, _dp_rank), fpm in sorted(
                fpm_stats.items(), key=lambda item: item[0]
            )
        ]

    @staticmethod
    def _local_rank_group(
        group: list[ForwardPassMetrics], dp_size: int
    ) -> list[ForwardPassMetrics]:
        ordered = sorted(group, key=lambda item: item.dp_rank)
        start = ordered[0].dp_rank
        # Hybrid workers report global ranks but AIS expects local indices.
        # An incomplete or malformed group stays subject to AIS validation.
        if (
            start > 0
            and len(ordered) == dp_size
            and all(fpm.dp_rank == start + index for index, fpm in enumerate(ordered))
        ):
            return [
                msgspec.structs.replace(fpm, dp_rank=index)
                for index, fpm in enumerate(ordered)
            ]
        return ordered

    def _iteration_groups_from_list(
        self, fpms: list[ForwardPassMetrics]
    ) -> list[list[ForwardPassMetrics]]:
        # Bootstrap FPMs loaded from profiler/AIC interpolation are flat
        # historical samples. They do not encode which records belonged to the
        # same attention-DP iteration. For ADP>1, skip AIS bootstrap tuning
        # instead of sending singleton-rank iterations to a model that requires
        # one FPM per rank.
        # TODO: consume grouped per-rank bootstrap data when profiling exports
        # iteration/rank grouping for attention-DP workloads.
        dp_size = self._attention_dp_size()
        if dp_size is not None and dp_size > 1:
            logger.info(
                "Skipping AIS bootstrap tuning for %s because flat bootstrap "
                "FPMs do not preserve attention-DP rank groups",
                self._worker_type,
            )
            return []
        # For single-rank workers, each flat sample is one complete iteration.
        return [[fpm] for fpm in fpms]

    @staticmethod
    def _group_label(group: list[ForwardPassMetrics]) -> str:
        if not group:
            return "unknown"
        worker_id = group[0].worker_id
        if len(group) == 1:
            return f"{worker_id}:dp{group[0].dp_rank}"
        ranks = ",".join(str(fpm.dp_rank) for fpm in group)
        return f"{worker_id}:dp[{ranks}]"

    # ------------------------------------------------------------------
    # Planner query helpers
    # ------------------------------------------------------------------

    def estimate_queued_prefill_time(
        self,
        metrics_by_rank: list[ForwardPassMetrics],
        *,
        max_num_batched_tokens: int,
        kv_hit_rate: Optional[float] = None,
        queue_scale: float = 1.0,
        decode_scale: float = 1.0,
        include_queued_decode: bool = False,
        add_next_request: bool = True,
    ) -> Optional[float]:
        """Estimate next-request TTFT in seconds from queued prefill work.

        FPM v1 queued prefill does not know KV reuse. The planner applies the
        router-provided prefix-cache discount before calling the engine model.
        AIS query failures are treated as unavailable estimates so load
        scaling can skip the current tick.
        """
        if self._engine_model is None:
            return None
        if add_next_request and not self.has_live_prefill:
            return None

        scale = 1.0 - _clamp_kv_hit_rate(kv_hit_rate)
        fpms = [
            self._synthetic_prefill_fpm(
                fpm,
                queue_scale=queue_scale,
                decode_scale=decode_scale,
                include_queued_decode=include_queued_decode,
                prefill_scale=scale,
                add_next_request=add_next_request,
            )
            for fpm in metrics_by_rank
        ]
        try:
            result = self._engine_model.get_queued_prefill_time(fpms)
        except _ENGINE_MODEL_EXCEPTIONS as e:
            logger.warning("AIS queued prefill estimate failed: %s", e)
            return None
        return result

    def estimate_idle_prefill_time(
        self, isl: float, *, kv_hit_rate: Optional[float] = None
    ) -> Optional[float]:
        """Seconds to prefill one request of ``isl`` input tokens on an
        otherwise idle engine (nothing queued ahead, no decode load): the
        lowest TTFT any fleet size can give that request, before network
        and router overheads. Unlike ``estimate_queued_prefill_time`` it
        does not depend on the FPM-derived ``avg_isl``. None when the
        engine model is unavailable or the query fails."""
        if self._engine_model is None or self._worker_type == "decode":
            return None
        if not math.isfinite(isl) or isl <= 0:
            return None
        tokens = self._ceil_nonnegative(isl * (1.0 - _clamp_kv_hit_rate(kv_hit_rate)))
        ranks = self._attention_dp_size() or 1
        # The request lands on one attention-DP rank; the others are idle.
        fpms = [
            ForwardPassMetrics(
                version=FPM_VERSION,
                worker_id="",
                dp_rank=rank,
                wall_time=0.0,
                scheduled_requests=ScheduledRequestMetrics(),
                queued_requests=QueuedRequestMetrics(
                    num_prefill_requests=1 if rank == 0 else 0,
                    sum_prefill_tokens=tokens if rank == 0 else 0,
                ),
            )
            for rank in range(ranks)
        ]
        try:
            return self._engine_model.get_queued_prefill_time(fpms)
        except _ENGINE_MODEL_EXCEPTIONS as e:
            logger.warning("AIS idle prefill estimate failed: %s", e)
            return None

    def estimate_scheduled_decode_itl(
        self,
        metrics_by_rank: list[ForwardPassMetrics],
        *,
        decode_scale: float = 1.0,
        include_queued_decode: bool = True,
        include_queued_prefill_as_kv: bool = False,
        add_next_request: bool = True,
        expected: bool = False,
    ) -> Optional[float]:
        """Estimate next-request ITL in seconds from scheduled decode work.

        ``expected`` (aggregated only) asks for the mean decode-pass duration
        instead of a pass that carries a typical prefill.

        AIS query failures are treated as unavailable estimates so load
        scaling can skip the current tick.
        """
        if self._engine_model is None:
            return None

        fpms = [
            self._synthetic_decode_fpm(
                fpm,
                decode_scale=decode_scale,
                include_queued_decode=include_queued_decode,
                include_queued_prefill_as_kv=include_queued_prefill_as_kv,
                add_next_request=add_next_request,
            )
            for fpm in metrics_by_rank
        ]
        try:
            if expected and self._worker_type == "aggregated":
                result = self._engine_model.get_scheduled_decode_itl(
                    fpms, expected=True, prefill_share_scale=decode_scale
                )
            else:
                result = self._engine_model.get_scheduled_decode_itl(fpms)
        except _ENGINE_MODEL_EXCEPTIONS as e:
            logger.warning("AIS scheduled decode estimate failed: %s", e)
            return None
        return result

    def find_engine_capacity_rps(
        self,
        *,
        isl: float,
        osl: float,
        ttft_sla_ms: Optional[float] = None,
        itl_sla_ms: Optional[float] = None,
        e2e_latency_sla_ms: Optional[float] = None,
        kv_hit_rate: Optional[float] = None,
        accept_length: float = 1.0,
    ) -> Optional[PlannerEngineCapacity]:
        """Estimate sustainable single-engine RPS for one request shape.

        AIS query failures are treated as unavailable estimates so throughput
        scaling can skip the current decision.
        """
        if self._engine_model is None:
            return None
        if isl <= 0:
            return None
        if self._worker_type != "prefill" and osl <= 0:
            return None
        accept_length = max(1.0, float(accept_length))
        try:
            request = EngineCapacityRequest(
                isl=math.ceil(isl),
                osl=max(1, math.ceil(osl)),
                ttft_sla_s=_ms_to_seconds(ttft_sla_ms),
                itl_sla_s=_ms_to_seconds(itl_sla_ms),
                e2e_latency_sla_s=_ms_to_seconds(e2e_latency_sla_ms),
                kv_hit_rate=kv_hit_rate,
                accept_length=(
                    accept_length if self._worker_type != "prefill" else 1.0
                ),
            )
            result = self._engine_model.find_engine_capacity_rps(request)
        except _ENGINE_MODEL_EXCEPTIONS as e:
            logger.warning("AIS capacity query failed: %s", e)
            return None
        if result is None:
            return None
        return PlannerEngineCapacity(
            rps=result.rps,
            ttft_ms=_seconds_to_ms(result.ttft_s),
            itl_ms=_seconds_to_ms(result.itl_s),
            e2e_latency_ms=_seconds_to_ms(result.e2e_latency_s),
            eligible=result.eligible,
        )

    # ------------------------------------------------------------------
    # Readiness and moving-average accessors used by load scaling and query
    # synthesis. Direct legacy prediction/capacity calls should not go through
    # this adapter; use the engine-query helpers above or the regression
    # classes directly in regression-specific tests.
    # ------------------------------------------------------------------

    def has_valid_engine_limits(self) -> bool:
        """Whether worker metadata permits an engine model, independent of warmup."""
        return self._limit_values() is not None

    def has_sufficient_data(self) -> bool:
        if self._engine_model is not None and self._engine_ready():
            return True
        return False

    @property
    def num_observations(self) -> int:
        value = self._engine_diagnostics().get("retained_observations", 0)
        return int(value) if isinstance(value, int) else 0

    @property
    def min_observations(self) -> int:
        return self._config.load_min_observations

    @property
    def has_live_prefill(self) -> bool:
        """Whether live FPMs have supplied a next-request prefill estimate."""
        return self._avg_isl.has_samples

    @property
    def avg_isl(self) -> float:
        return self._avg_isl.value

    @property
    def avg_decode_length(self) -> float:
        return self._avg_decode_length.value

    # ------------------------------------------------------------------
    # Synthetic FPM builders
    # ------------------------------------------------------------------

    def _synthetic_prefill_fpm(
        self,
        fpm: ForwardPassMetrics,
        *,
        queue_scale: float,
        decode_scale: float,
        include_queued_decode: bool,
        prefill_scale: float,
        add_next_request: bool,
    ) -> ForwardPassMetrics:
        queued = fpm.queued_requests
        scheduled = fpm.scheduled_requests
        queued_tokens = float(queued.sum_prefill_tokens) * queue_scale
        queued_requests = float(queued.num_prefill_requests) * queue_scale
        if add_next_request and self.avg_isl > 0:
            queued_tokens += self.avg_isl
            queued_requests += 1.0
        queued_tokens *= prefill_scale

        decode_kv = float(scheduled.sum_decode_kv_tokens)
        decode_requests = float(scheduled.num_decode_requests)
        if include_queued_decode:
            decode_kv += float(queued.sum_decode_kv_tokens)
            decode_requests += float(queued.num_decode_requests)
        decode_kv *= decode_scale
        decode_requests *= decode_scale

        return self._replace_fpm(
            fpm,
            scheduled=ScheduledRequestMetrics(
                num_decode_requests=self._ceil_nonnegative(decode_requests),
                sum_decode_kv_tokens=self._ceil_nonnegative(decode_kv),
            ),
            queued=QueuedRequestMetrics(
                num_prefill_requests=self._ceil_nonnegative(queued_requests),
                sum_prefill_tokens=self._ceil_nonnegative(queued_tokens),
            ),
        )

    def _synthetic_decode_fpm(
        self,
        fpm: ForwardPassMetrics,
        *,
        decode_scale: float,
        include_queued_decode: bool,
        include_queued_prefill_as_kv: bool,
        add_next_request: bool,
    ) -> ForwardPassMetrics:
        queued = fpm.queued_requests
        scheduled = fpm.scheduled_requests

        prefill_tokens = float(scheduled.sum_prefill_tokens)
        prefill_requests = float(scheduled.num_prefill_requests)
        if self._worker_type == "aggregated":
            # Match the old aggregated ITL path: per-iteration scheduled
            # prefill is intentionally not used for decode load decisions.
            # The engine-query layer falls back to its learned average
            # prefill/decode mix.
            prefill_tokens = 0.0
            prefill_requests = 0.0

        decode_kv = float(scheduled.sum_decode_kv_tokens)
        decode_requests = float(scheduled.num_decode_requests)
        if include_queued_decode:
            decode_kv += float(queued.sum_decode_kv_tokens)
            decode_requests += float(queued.num_decode_requests)
        if include_queued_prefill_as_kv:
            decode_kv += float(queued.sum_prefill_tokens)
            decode_requests += float(queued.num_prefill_requests)
        decode_kv *= decode_scale
        decode_requests *= decode_scale
        if add_next_request and self.avg_decode_length > 0:
            decode_kv += self.avg_decode_length
            decode_requests += 1.0

        return self._replace_fpm(
            fpm,
            scheduled=ScheduledRequestMetrics(
                num_prefill_requests=self._ceil_nonnegative(prefill_requests),
                sum_prefill_tokens=self._ceil_nonnegative(prefill_tokens),
                num_decode_requests=self._ceil_nonnegative(decode_requests),
                sum_decode_kv_tokens=self._ceil_nonnegative(decode_kv),
            ),
            queued=QueuedRequestMetrics(),
        )

    @staticmethod
    def _replace_fpm(
        fpm: ForwardPassMetrics,
        *,
        scheduled: ScheduledRequestMetrics,
        queued: QueuedRequestMetrics,
    ) -> ForwardPassMetrics:
        return ForwardPassMetrics(
            version=FPM_VERSION,
            worker_id=fpm.worker_id,
            dp_rank=fpm.dp_rank,
            counter_id=fpm.counter_id,
            wall_time=0.0,
            scheduled_requests=scheduled,
            queued_requests=queued,
        )

    @staticmethod
    def _ceil_nonnegative(value: float) -> int:
        if value <= 0:
            return 0
        return math.ceil(value)


def _ms_to_seconds(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return value / 1000.0


def _seconds_to_ms(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return value * 1000.0


def _merge_estimator_controls(
    defaults: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Apply explicit canonical settings without dropping future SDK fields."""
    result = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_estimator_controls(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _falls_back_without_op_data(ais_config: dict[str, Any]) -> bool:
    """Whether the config permits an estimator that needs no op-latency data.

    ``auto`` searches every mode even with ``deny``; ``allow`` and
    ``regression`` permit the regression estimator.
    """
    return ais_config.get("estimation_mode") == "auto" or ais_config.get(
        "fallback_policy"
    ) in ("allow", "regression")
