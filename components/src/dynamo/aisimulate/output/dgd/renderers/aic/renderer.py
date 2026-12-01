# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render a Sweeper result through AIC's typed generator bridge."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import Any

from dynamo.aisimulate.output.dgd.renderers.base import (
    CandidateLike,
    CandidateMaterializationError,
    DGDGenerationOptions,
    patch_dgd_manifest,
)
from dynamo.common.gpu_topology import physical_gpu_count


def _load_generator_api() -> tuple[Any, Any]:
    """Load the Sweeper-result bridge shipped by AISimulate."""
    try:
        generator_api = importlib.import_module("aisim.generator.api")
        generator_request = importlib.import_module("aisim.generator.request")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "the AIC renderer requires the AISimulate generator"
        ) from exc

    return generator_request.from_sweeper_candidate, generator_api.generate_from_request


def _generator_overrides(
    options: DGDGenerationOptions, *, dgd_name: str
) -> dict[str, Any]:
    k8s: dict[str, Any] = {
        "k8s_image": options.runtime_image,
        "name_prefix": dgd_name,
    }
    if options.namespace:
        k8s["k8s_namespace"] = options.namespace
    return {
        "generator_dynamo_version": options.dynamo_runtime_version,
        "K8sConfig": k8s,
        "NodeConfig": {"num_gpus_per_node": options.num_gpus_per_node},
    }


def _correct_worker_topology(request: Any, candidate: CandidateLike) -> Any:
    """Replace AIC's multiplicative GPU estimate with the evaluated topology."""
    roles = {}
    for role, sizing in request.topology.roles.items():
        gpus_per_worker = physical_gpu_count(
            tensor=sizing.tensor_parallel_size or 1,
            pipeline=sizing.pipeline_parallel_size or 1,
            attention_data=sizing.data_parallel_size or 1,
            moe_tensor=sizing.moe_tensor_parallel_size or 1,
            moe_expert=sizing.moe_expert_parallel_size or 1,
        ) * sizing.extra.get("context_parallel_size", 1)
        roles[role] = replace(
            sizing,
            extra={**sizing.extra, "gpus_per_worker": gpus_per_worker},
        )
    expected_gpus = sum(
        request.topology.workers[role] * sizing.extra["gpus_per_worker"]
        for role, sizing in roles.items()
    )
    candidate_used_gpus = getattr(candidate, "used_gpus", None)
    if candidate_used_gpus is None:
        candidate_used_gpus = candidate.config.get("used_gpus")
    if candidate_used_gpus is not None and candidate_used_gpus != expected_gpus:
        raise CandidateMaterializationError(
            "candidate GPU count cannot be lowered losslessly: "
            f"used_gpus={candidate_used_gpus}, topology={expected_gpus}"
        )
    return replace(
        request,
        topology=replace(request.topology, roles=roles),
    )


def render(
    candidate: CandidateLike,
    workload: Any,
    options: DGDGenerationOptions,
    *,
    dgd_name: str,
) -> str:
    """Lower one Sweeper result through AIC and Dynamo's v1 templates."""
    from_sweeper_candidate, generate_from_request = _load_generator_api()
    request = _correct_worker_topology(
        from_sweeper_candidate(
            candidate.config,
            workload=workload,
            deployment_target="dynamo-python",
            generator_overrides=_generator_overrides(options, dgd_name=dgd_name),
        ),
        candidate,
    )
    artifacts = generate_from_request(request)
    rendered = artifacts.get("k8s_deploy.yaml")
    if not rendered:
        raise CandidateMaterializationError(
            "AIC generator did not return k8s_deploy.yaml"
        )
    return patch_dgd_manifest(
        rendered,
        candidate,
        options,
        dgd_name=dgd_name,
    )
