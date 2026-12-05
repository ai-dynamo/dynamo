# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RAPID search strategy: AIC simulation + picking + DGD generation."""

import logging

import pandas as pd
import yaml
from aisim.generator.api import generate_backend_artifacts
from aisim.generator.naive import build_naive_generator_params

from dynamo.profiler.aic.cli_main import _execute_tasks, build_default_tasks
from dynamo.profiler.aic.module_bridge import task_config_to_generator_config
from dynamo.profiler.aic.task_v2 import Task
from dynamo.profiler.utils.config import clamp_total_gpus_to_budget
from dynamo.profiler.utils.dgdr_v1beta1_types import DynamoGraphDeploymentRequestSpec
from dynamo.profiler.utils.model_cache_paths import model_cache_path_in_pvc
from dynamo.profiler.utils.profile_common import (
    derive_backend_image,
    needs_mocker_ais_perf_model,
    needs_profile_data,
    resolve_model_path,
)
from dynamo.profiler.utils.sla_candidates import collect_sla_candidates

logger = logging.getLogger(__name__)


def _build_k8s_overrides(
    dgdr: DynamoGraphDeploymentRequestSpec,
    backend: str,
) -> dict:
    """Extract K8s overrides (image, PVC) from a DGDR spec."""
    overrides: dict = {
        "k8s_image": derive_backend_image(dgdr.image, backend),
    }
    if dgdr.modelCache:
        if dgdr.modelCache.pvcName:
            overrides["k8s_pvc_name"] = dgdr.modelCache.pvcName
        if dgdr.modelCache.pvcMountPath:
            overrides["k8s_pvc_mount_path"] = dgdr.modelCache.pvcMountPath
        if dgdr.modelCache.pvcModelPath:
            overrides["k8s_model_path_in_pvc"] = model_cache_path_in_pvc(
                dgdr.modelCache.pvcMountPath,
                dgdr.modelCache.pvcModelPath,
            )
    return overrides


def _generate_dgd_from_pick(
    dgdr: DynamoGraphDeploymentRequestSpec,
    best_config_df: pd.DataFrame,
    chosen_exp: str,
    task_configs: dict[str, Task],
    picking_mode: str = "default",
) -> dict | None:
    """Generate a DGD config dict from the rank-1 picked result via AIC's generator."""
    if best_config_df is None or best_config_df.empty:
        return None

    row = best_config_df.iloc[0]

    tc = task_configs.get(chosen_exp)
    # TODO: temporary workaround — when backend="auto", AIC's
    # merge_experiment_results_by_mode collapses e.g. "agg_vllm" into "agg",
    # but task_configs retains the original keys. Reconstruct the key from
    # the winning row's backend column. Proper fix: AIC should return the
    # original task config key alongside the merged chosen experiment name.
    if tc is None and "backend" in row.index:
        tc = task_configs.get(f"{chosen_exp}_{row['backend']}")
    if tc is None:
        return None

    original_total_gpus = tc.total_gpus
    try:
        if picking_mode == "autoscale":
            # pick_autoscale returns rows with (p)workers=1 / (d)workers=1 by
            # construction; the planner handles runtime scaling. AIC's
            # module_bridge rescales workers by total_gpus // gpus_per_replica
            # whenever total_gpus is truthy, which would override the picker's
            # intent. Zeroing total_gpus here disables that rescale so the
            # picker's workers=1 flows through unchanged.
            tc.total_gpus = 0
        elif "total_gpus_needed" in row.index:
            clamped_total_gpus, was_clamped = clamp_total_gpus_to_budget(
                row["total_gpus_needed"],
                original_total_gpus,
            )
            # Enforce DGDR hardware budget as a hard cap in rapid mode.
            # Some AIC pickers expose total_gpus_needed as a ranking signal rather
            # than a strict feasibility constraint.
            if was_clamped:
                logger.warning(
                    "Picked config requests %d GPUs but DGDR budget is %d; "
                    "clamping generated deployment to budget.",
                    int(row["total_gpus_needed"]),
                    original_total_gpus,
                )
                # The generator sizes workers from the row's own total when it
                # has one, so cap that as well.
                row = row.copy()
                row["total_gpus_needed"] = clamped_total_gpus
            tc.total_gpus = clamped_total_gpus

        k8s_overrides = _build_k8s_overrides(dgdr, tc.primary_backend_name)
        cfg = task_config_to_generator_config(
            task_config=tc,
            result_df=row,
            generator_overrides={"K8sConfig": k8s_overrides} if k8s_overrides else None,
        )
    finally:
        tc.total_gpus = original_total_gpus

    service_cfg = cfg.get("ServiceConfig")
    if isinstance(service_cfg, dict):
        service_cfg["model_path"] = dgdr.model
        service_cfg["served_model_path"] = dgdr.model

    artifacts = generate_backend_artifacts(
        params=cfg,
        backend=tc.primary_backend_name,
        backend_version=tc.primary_backend_version,
        use_dynamo_generator=True,
    )
    dgd_yaml = artifacts.get("k8s_deploy.yaml", "")
    if dgd_yaml:
        return yaml.safe_load(dgd_yaml)
    return None


# Fallback backend when AIC simulation is unavailable and no concrete backend is specified.
_DEFAULT_NAIVE_BACKEND = "vllm"

# build_naive_generator_params seeds its own SlaConfig with these; kept only
# to detect and report substitution, since the declared values are forwarded.
_NAIVE_GENERATOR_DEFAULT_ISL = 4000
_NAIVE_GENERATOR_DEFAULT_OSL = 1000


def _run_naive_fallback(
    dgdr: DynamoGraphDeploymentRequestSpec,
    model: str,
    total_gpus: int,
    system: str,
    backend: str,
    isl: int | None,
    osl: int | None,
) -> dict:
    """Handle the AIC-unsupported path via naive config generation."""
    if backend == "auto":
        backend = _DEFAULT_NAIVE_BACKEND
        logger.info("Auto backend resolved to '%s' for naive fallback.", backend)
    logger.info(
        "AIC does not support this combo — falling back to naive config generation."
    )

    sla = dgdr.sla
    if sla is not None and sla.e2eLatency is not None:
        requested_sla = f"e2eLatency={sla.e2eLatency:.1f}ms"
    elif sla is not None and sla.ttft is not None and sla.itl is not None:
        requested_sla = f"ttft={sla.ttft:.1f}ms, itl={sla.itl:.1f}ms"
    else:
        requested_sla = "requested SLA"
    logger.warning(
        "SLA is unverified (%s): no performance estimates are available for "
        "model=%s, system=%s, backend=%s. Naive fallback will generate a default "
        "configuration that may not meet the requested SLA.",
        requested_sla,
        model,
        system,
        backend,
    )

    # WorkloadSpec.isl/osl are Optional and an explicit null reaches here intact,
    # so substitute the generator's own defaults rather than overriding with None.
    if isl is None:
        isl = _NAIVE_GENERATOR_DEFAULT_ISL
    if osl is None:
        osl = _NAIVE_GENERATOR_DEFAULT_OSL

    if isl != _NAIVE_GENERATOR_DEFAULT_ISL or osl != _NAIVE_GENERATOR_DEFAULT_OSL:
        logger.warning(
            "Declared workload (isl=%d, osl=%d) differs from the naive generator "
            "defaults (isl=%d, osl=%d); forwarding the declared values so the "
            "generated worker is sized for the requested sequence length.",
            isl,
            osl,
            _NAIVE_GENERATOR_DEFAULT_ISL,
            _NAIVE_GENERATOR_DEFAULT_OSL,
        )

    # The generator derives max_seq_len from SlaConfig during generation, so the
    # declared workload must be an input; patching the params after is too late.
    generator_params = build_naive_generator_params(
        model_name=model,
        total_gpus=total_gpus,
        system_name=system,
        backend_name=backend,
        generator_overrides={"SlaConfig": {"isl": isl, "osl": osl}},
    )

    k8s_overrides = _build_k8s_overrides(dgdr, backend)
    generator_params.setdefault("K8sConfig", {}).update(k8s_overrides)

    # Generate DGD through the dynamo config modifier (build_dgd_config),
    # which loads the clean base YAML and produces proper command/args arrays.
    artifacts = generate_backend_artifacts(
        params=generator_params,
        backend=backend,
        use_dynamo_generator=True,
    )
    dgd_yaml = artifacts.get("k8s_deploy.yaml", "")
    dgd_config = yaml.safe_load(dgd_yaml) if dgd_yaml else None

    return {
        "best_config_df": pd.DataFrame(),
        "best_latencies": {"ttft": 0.0, "tpot": 0.0, "request_latency": 0.0},
        "dgd_config": dgd_config,
        "chosen_exp": "agg",
        "resolved_backend": backend,
    }


def _run_autoscale_sim(
    dgdr: DynamoGraphDeploymentRequestSpec,
    model: str,
    system: str,
    backend: str,
    total_gpus: int,
    isl: int,
    osl: int,
    target_ttft: float,
    target_tpot: float,
    request_latency: float | None,
) -> dict:
    """Build a Task, run autoscale simulation, collect latencies, generate DGD."""
    # TODO(AIC): the autoscale path constructs Task directly; BackendName("auto")
    # is not a valid enum value, so resolve "auto" to a concrete backend here.
    # AIC should add native auto-backend support in the autoscale path.
    if backend == "auto":
        backend = _DEFAULT_NAIVE_BACKEND
        logger.info("Auto backend resolved to '%s' for autoscale simulation.", backend)

    planner_cfg = dgdr.features.planner if dgdr.features else None
    if planner_cfg and planner_cfg.enable_throughput_scaling:
        logger.warning(
            "Throughput-based scaling enabled — only disagg mode is supported."
        )

    local_or_hf_model = resolve_model_path(dgdr)
    task = Task(
        serving_mode="disagg",
        prefill_model_path=local_or_hf_model,
        decode_model_path=local_or_hf_model,
        prefill_system_name=system,
        decode_system_name=system,
        prefill_backend_name=backend,
        decode_backend_name=backend,
        total_gpus=total_gpus,
        isl=isl,
        osl=osl,
        ttft=target_ttft,
        tpot=target_tpot,
        request_latency=request_latency,
    )
    pareto_df = task.run(autoscale=True)
    best_latencies = {"ttft": 0.0, "tpot": 0.0, "request_latency": 0.0}
    if pareto_df is not None and not pareto_df.empty:
        row = pareto_df.iloc[0]
        best_latencies["ttft"] = float(row.get("ttft", 0.0))
        best_latencies["tpot"] = float(row.get("tpot", 0.0))
        best_latencies["request_latency"] = float(row.get("request_latency", 0.0))

    task_configs = {"disagg": task}
    dgd_config = _generate_dgd_from_pick(
        dgdr, pareto_df, "disagg", task_configs, "autoscale"
    )
    return {
        "best_config_df": pareto_df,
        "best_latencies": best_latencies,
        "dgd_config": dgd_config,
        "chosen_exp": "disagg",
        "task_configs": task_configs,
        "resolved_backend": backend,
    }


def _run_default_sim(
    dgdr: DynamoGraphDeploymentRequestSpec,
    model: str,
    system: str,
    backend: str,
    total_gpus: int,
    isl: int,
    osl: int,
    target_ttft: float,
    target_tpot: float,
    request_latency: float | None,
    picking_mode: str,
) -> dict:
    """Build default task_configs, apply load_match kwargs, run simulation, generate DGD."""
    local_or_hf_model = resolve_model_path(dgdr)
    task_configs = build_default_tasks(
        model_path=local_or_hf_model,
        total_gpus=total_gpus,
        system=system,
        backend=backend,
        isl=isl,
        osl=osl,
        ttft=target_ttft,
        tpot=target_tpot,
        request_latency=request_latency,
    )

    load_kwargs: dict = {}
    if picking_mode == "load_match" and dgdr.workload is not None:
        load_kwargs["target_request_rate"] = dgdr.workload.requestRate
        load_kwargs["target_concurrency"] = dgdr.workload.concurrency
        load_kwargs["max_total_gpus"] = total_gpus

    chosen, best_configs, pareto_fronts, _, best_latencies_map, _ = _execute_tasks(
        task_configs,
        mode="default",
        top_n=5,
        **load_kwargs,
    )

    # File-based interpolation and rapid mocker AIC specs both require separate
    # prefill/decode picks. If AIC picked an aggregated config, override to the
    # best available disaggregated alternative for the downstream consumer.
    requires_disagg = needs_profile_data(dgdr) or needs_mocker_ais_perf_model(dgdr)
    if chosen == "agg" and requires_disagg:
        disagg_key = next(
            (k for k in best_configs if "disagg" in k and not best_configs[k].empty),
            None,
        )
        if disagg_key:
            logger.info(
                "AIC picked aggregated config but separate prefill/decode picks "
                "are required — "
                "overriding to '%s' to support mocker/throughput-scaling.",
                disagg_key,
            )
            chosen = disagg_key
        else:
            logger.warning(
                "AIC picked aggregated config and no disaggregated alternative "
                "is available; separate prefill/decode performance data will "
                "be unavailable."
            )

    best_config_df = best_configs.get(chosen, pd.DataFrame())
    best_latencies = best_latencies_map.get(
        chosen, {"ttft": 0.0, "tpot": 0.0, "request_latency": 0.0}
    )

    dgd_config = _generate_dgd_from_pick(
        dgdr, best_config_df, chosen, task_configs, picking_mode
    )

    # Every config AIC found that meets the SLA, not only the rank-1 pick,
    # so users can choose a different trade-off.
    sla_candidates_df = collect_sla_candidates(
        pareto_fronts,
        best_configs,
        target_ttft=target_ttft,
        target_tpot=target_tpot,
        target_request_latency=request_latency,
        chosen_exp=chosen,
    )

    # When backend="auto" AIC expands to per-backend task configs; the winning
    # row carries the concrete backend name so downstream consumers (e.g.
    # run_interpolation) can use it without re-encountering "auto".
    resolved_backend = backend
    if (
        backend == "auto"
        and not best_config_df.empty
        and "backend" in best_config_df.columns
    ):
        resolved_backend = best_config_df.iloc[0]["backend"]

    return {
        "best_config_df": best_config_df,
        "best_latencies": best_latencies,
        "dgd_config": dgd_config,
        "chosen_exp": chosen,
        "task_configs": task_configs,
        "resolved_backend": resolved_backend,
        "sla_candidates_df": sla_candidates_df,
    }


def run_rapid(
    dgdr: DynamoGraphDeploymentRequestSpec,
    picking_mode: str,
    aic_supported: bool,
    model: str,
    system: str,
    backend: str,
    total_gpus: int,
    isl: int,
    osl: int,
    target_ttft: float,
    target_tpot: float,
    request_latency: float | None,
) -> dict:
    """Run AIC simulation and picking.  Returns a result dict with
    ``best_config_df``, ``best_latencies``, and ``dgd_config``.
    """
    if not aic_supported:
        return _run_naive_fallback(dgdr, model, total_gpus, system, backend, isl, osl)
    if picking_mode == "autoscale":
        return _run_autoscale_sim(
            dgdr,
            model,
            system,
            backend,
            total_gpus,
            isl,
            osl,
            target_ttft,
            target_tpot,
            request_latency,
        )
    return _run_default_sim(
        dgdr,
        model,
        system,
        backend,
        total_gpus,
        isl,
        osl,
        target_ttft,
        target_tpot,
        request_latency,
        picking_mode,
    )
