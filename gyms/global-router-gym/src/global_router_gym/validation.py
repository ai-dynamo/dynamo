# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic cross-reference validation and execution-target capability checks."""

from __future__ import annotations

from dataclasses import dataclass, field

from global_router_gym.schema import (
    EventExecutionRecord,
    ExecutionTarget,
    FixedEndpointRouting,
    FixedModelBinding,
    FromTraceModelBinding,
    MixtureModelBinding,
    ModelBinding,
    ScenarioEvent,
    ScenarioSpec,
    WeightedEndpointRouting,
)


class CapabilityError(ValueError):
    """Raised when a scenario requires features unsupported by the ExecutionTarget."""


@dataclass
class ValidationResult:
    """Outcome of validating a ScenarioSpec (optionally against an ExecutionTarget)."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skipped_events: list[EventExecutionRecord] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# Capability matrix: which event types each execution mode implements natively.
# Live modes can add support for pool_outage/pool_scale via K8s/AWS adapters,
# while network shaping and affinity store outages are virtual-replay native.
SUPPORTED_EVENTS_BY_MODE: dict[str, set[str]] = {
    "virtual_replay": {
        "pool_outage",
        "pool_restore",
        "pool_scale",
        "link_degrade",
        "relay_drop",
        "affinity_store_outage",
    },
    "deployed_mocker": {
        "pool_outage",
        "pool_restore",
        "pool_scale",
    },
    "real_hardware": set(),
}

# Providers that can mutate cluster workloads (pool outage/restore/scale) at runtime.
MUTATING_INFRA_PROVIDERS: set[str] = {"local_processes", "kubernetes", "aws_cdk"}


def _referenced_models(binding: ModelBinding) -> set[str]:
    if isinstance(binding, FixedModelBinding):
        return {binding.fixed}
    if isinstance(binding, FromTraceModelBinding):
        return {binding.from_trace.default, *binding.from_trace.map.values()}
    if isinstance(binding, MixtureModelBinding):
        return {entry.model for entry in binding.mixture}
    return set()


def validate_scenario(spec: ScenarioSpec) -> ValidationResult:
    """Validate internal cross-references across topology, fleet, router, traffic, and events."""
    result = ValidationResult()

    regions = set(spec.topology.regions)
    zones_by_region = {r: set(zs) for r, zs in spec.topology.zones.items()}
    pool_ids = {pool.id for pool in spec.fleet.pools}
    pool_models = {pool.model for pool in spec.fleet.pools}
    ingress_ids = {ing.id for ing in spec.global_router.ingresses}
    endpoint_ids = set(spec.global_router.endpoints.keys())
    tenant_ids = {t.id for t in spec.tenants}
    stream_ids = {s.id for s in spec.traffic.streams}

    # 1. Topology links
    for idx, link in enumerate(spec.topology.network.links):
        if link.from_region not in regions:
            result.errors.append(
                f"topology.network.links[{idx}].from references unknown region {link.from_region!r}"
            )
        if link.to_region not in regions:
            result.errors.append(
                f"topology.network.links[{idx}].to references unknown region {link.to_region!r}"
            )

    # 2. Fleet pools
    for pool in spec.fleet.pools:
        if pool.region not in regions:
            result.errors.append(
                f"fleet pool {pool.id!r} references unknown region {pool.region!r}"
            )
        if pool.zone is not None:
            valid_zones = zones_by_region.get(pool.region, set())
            if valid_zones and pool.zone not in valid_zones:
                result.errors.append(
                    f"fleet pool {pool.id!r} references unknown zone {pool.zone!r} "
                    f"for region {pool.region!r}"
                )

    # 3. Global Router ingresses & endpoints
    for ingress in spec.global_router.ingresses:
        if ingress.region not in regions:
            result.errors.append(
                f"global_router ingress {ingress.id!r} references unknown region {ingress.region!r}"
            )
        if ingress.zone is not None:
            valid_zones = zones_by_region.get(ingress.region, set())
            if valid_zones and ingress.zone not in valid_zones:
                result.errors.append(
                    f"global_router ingress {ingress.id!r} references unknown zone {ingress.zone!r}"
                )

    for ep_name, ep in spec.global_router.endpoints.items():
        if isinstance(ep.routing, FixedEndpointRouting):
            if ep.routing.fixed not in ingress_ids:
                result.errors.append(
                    f"global_router.endpoints[{ep_name!r}] references unknown ingress "
                    f"{ep.routing.fixed!r}"
                )
        elif isinstance(ep.routing, WeightedEndpointRouting):
            for ing_id in ep.routing.weighted:
                if ing_id not in ingress_ids:
                    result.errors.append(
                        f"global_router.endpoints[{ep_name!r}] references unknown ingress {ing_id!r}"
                    )

    # 4. Traffic streams
    for stream in spec.traffic.streams:
        if stream.tenant not in tenant_ids:
            result.errors.append(
                f"traffic stream {stream.id!r} references unknown tenant {stream.tenant!r}"
            )
        if stream.endpoint not in endpoint_ids:
            result.errors.append(
                f"traffic stream {stream.id!r} references unknown endpoint {stream.endpoint!r}"
            )
        for region in stream.client_regions:
            if region not in regions:
                result.errors.append(
                    f"traffic stream {stream.id!r} client_regions references unknown region {region!r}"
                )
        for model in _referenced_models(stream.model):
            if model not in pool_models:
                result.errors.append(
                    f"traffic stream {stream.id!r} targets model {model!r} which no pool serves "
                    f"(available: {sorted(pool_models)})"
                )

    # 5. Events
    for idx, event in enumerate(spec.events):
        if event.at_ms > spec.duration_ms:
            result.warnings.append(
                f"events[{idx}] ({event.type}) at_ms={event.at_ms} exceeds scenario duration_ms={spec.duration_ms}"
            )
        _validate_event_targets(event, idx, regions, pool_ids, result)

    # 6. Objectives
    for tenant_id in spec.objectives.per_tenant:
        if tenant_id not in tenant_ids:
            result.errors.append(
                f"objectives.per_tenant references unknown tenant {tenant_id!r}"
            )
    for stream_id in spec.objectives.per_stream:
        if stream_id not in stream_ids:
            result.errors.append(
                f"objectives.per_stream references unknown stream {stream_id!r}"
            )

    return result


def _validate_event_targets(
    event: ScenarioEvent,
    idx: int,
    regions: set[str],
    pool_ids: set[str],
    result: ValidationResult,
) -> None:
    if event.type in ("pool_outage", "pool_restore", "pool_scale", "relay_drop"):
        if event.pool not in pool_ids:
            result.errors.append(
                f"events[{idx}] ({event.type}) references unknown pool {event.pool!r}"
            )
    elif event.type == "link_degrade":
        if event.from_region not in regions:
            result.errors.append(
                f"events[{idx}] (link_degrade) references unknown from region {event.from_region!r}"
            )
        if event.to_region not in regions:
            result.errors.append(
                f"events[{idx}] (link_degrade) references unknown to region {event.to_region!r}"
            )
    elif event.type == "affinity_store_outage":
        if event.region is not None and event.region not in regions:
            result.errors.append(
                f"events[{idx}] (affinity_store_outage) references unknown region {event.region!r}"
            )


def _supported_events_for_target(target: ExecutionTarget) -> set[str]:
    supported = set(SUPPORTED_EVENTS_BY_MODE[target.mode])
    if target.mode == "deployed_mocker" and target.live is not None:
        if target.live.infrastructure.provider not in MUTATING_INFRA_PROVIDERS:
            # Attached-only (`existing`) infrastructure cannot take down or scale pools.
            supported.clear()
    return supported


def validate_scenario_for_target(
    spec: ScenarioSpec,
    target: ExecutionTarget,
    *,
    raise_on_error: bool = True,
) -> ValidationResult:
    """Validate ScenarioSpec + capability compatibility with ExecutionTarget.

    Unsupported events fail fast by default (`target.unsupported_events == "fail"`).
    When `target.unsupported_events == "skip"`, unsupported events are recorded in
    `ValidationResult.skipped_events` so they surface explicitly in the report.
    """
    result = validate_scenario(spec)

    supported_events = _supported_events_for_target(target)
    provider = (
        target.live.infrastructure.provider
        if target.live is not None
        else "aisim_virtual"
    )

    for event in spec.events:
        if event.type not in supported_events:
            reason = (
                f"event {event.type!r} at {event.at_ms}ms is not supported for "
                f"mode={target.mode!r} (provider={provider!r})"
            )
            if target.unsupported_events == "fail":
                result.errors.append(
                    f"{reason}; set unsupported_events: skip in ExecutionTarget to run without it"
                )
            else:
                result.warnings.append(f"SKIPPED: {reason}")
                result.skipped_events.append(
                    EventExecutionRecord(
                        at_ms=event.at_ms,
                        type=event.type,
                        status="skipped",
                        reason=reason,
                    )
                )

    # Live-mode endpoint checks for `existing` provider
    if (
        target.mode in ("deployed_mocker", "real_hardware")
        and target.live is not None
        and target.live.infrastructure.provider == "existing"
    ):
        infra = target.live.infrastructure
        for stream in spec.traffic.streams:
            has_named = stream.endpoint in infra.endpoints
            has_regional = all(
                region in infra.regional_endpoints for region in stream.client_regions
            )
            if not has_named and not has_regional:
                result.errors.append(
                    f"existing infrastructure target must map endpoint {stream.endpoint!r} "
                    f"in live.infrastructure.endpoints or all client_regions "
                    f"{sorted(stream.client_regions)} in live.infrastructure.regional_endpoints"
                )

    # Informative warning when virtual-only network parameters are present on live runs
    if (
        target.mode in ("deployed_mocker", "real_hardware")
        and spec.topology.network.links
    ):
        result.warnings.append(
            "topology.network.links are used for virtual_replay simulation only; "
            f"{target.mode} measures actual network latency"
        )

    if raise_on_error and not result.ok:
        raise CapabilityError("\n".join(result.errors))

    return result
