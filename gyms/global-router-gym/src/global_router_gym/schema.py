# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned v0.1 schemas for Global Router Gym scenarios, targets, and reports."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1"


class StrictModel(BaseModel):
    """Base schema rejecting unknown keys so YAML typos fail fast."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# 1. Geography & Network Fabric (virtual-clock model; descriptive for live)
# ---------------------------------------------------------------------------


class LinkProfile(StrictModel):
    """Baseline latency, bandwidth, and optional egress cost for a network hop."""

    rtt_ms: float = Field(ge=0.0)
    jitter_ms: float = Field(default=0.0, ge=0.0)
    bandwidth_gbps: float | None = Field(default=None, gt=0.0)
    per_conn_mbps: float | None = Field(default=None, gt=0.0)
    egress_cost_per_gb: float = Field(default=0.0, ge=0.0)


class NetworkDefaults(StrictModel):
    same_zone: LinkProfile = Field(
        default_factory=lambda: LinkProfile(rtt_ms=0.5, bandwidth_gbps=100.0)
    )
    same_region_cross_zone: LinkProfile = Field(
        default_factory=lambda: LinkProfile(
            rtt_ms=2.0, bandwidth_gbps=25.0, egress_cost_per_gb=0.01
        )
    )
    client_to_ingress: LinkProfile = Field(
        default_factory=lambda: LinkProfile(rtt_ms=15.0, per_conn_mbps=100.0)
    )


class RegionLink(StrictModel):
    from_region: str = Field(alias="from", min_length=1)
    to_region: str = Field(alias="to", min_length=1)
    symmetric: bool = True
    rtt_ms: float = Field(ge=0.0)
    jitter_ms: float = Field(default=0.0, ge=0.0)
    bandwidth_gbps: float | None = Field(default=None, gt=0.0)
    per_conn_mbps: float | None = Field(default=None, gt=0.0)
    egress_cost_per_gb: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _reject_self_link(self) -> RegionLink:
        if self.from_region == self.to_region:
            raise ValueError(
                f"region link 'from' and 'to' must differ, got {self.from_region!r}"
            )
        return self


class NetworkModel(StrictModel):
    defaults: NetworkDefaults = Field(default_factory=NetworkDefaults)
    links: list[RegionLink] = Field(default_factory=list)
    bytes_per_token: float = Field(default=4.0, gt=0.0)


class TopologySpec(StrictModel):
    regions: list[str] = Field(min_length=1)
    zones: dict[str, list[str]] = Field(default_factory=dict)
    network: NetworkModel = Field(default_factory=NetworkModel)

    @model_validator(mode="after")
    def _validate_regions_and_zones(self) -> TopologySpec:
        if len(set(self.regions)) != len(self.regions):
            raise ValueError("topology.regions must not contain duplicates")
        region_set = set(self.regions)
        for region, zone_list in self.zones.items():
            if region not in region_set:
                raise ValueError(
                    f"topology.zones references unknown region {region!r}"
                )
            if len(set(zone_list)) != len(zone_list):
                raise ValueError(
                    f"topology.zones[{region!r}] contains duplicate zones"
                )
        return self


# ---------------------------------------------------------------------------
# 2. Fleet (DGD Pools)
# ---------------------------------------------------------------------------


class KvCacheSpec(StrictModel):
    block_size: int = Field(default=64, gt=0)
    prefix_caching: bool = True
    num_gpu_blocks: int | None = Field(default=None, gt=0)
    host_offload_blocks: int | None = Field(default=None, gt=0)


class ParallelismSpec(StrictModel):
    replicas: int = Field(default=1, ge=1)
    tensor: int = Field(default=1, ge=1)
    pipeline: int = Field(default=1, ge=1)
    attention_data: int = Field(default=1, ge=1)


class EngineSpec(StrictModel):
    """Canonical engine config compatible with AISim/Dynamo Mocker configs."""

    mode: Literal["aggregated", "disaggregated"] = "aggregated"
    hardware: str = "h100_sxm"
    backend: Literal["vllm", "sglang", "trtllm"] = "vllm"
    context_length: int = Field(default=32768, gt=0)
    max_batched_tokens: int = Field(default=8192, gt=0)
    max_sequences: int = Field(default=256, gt=0)
    replicas: int = Field(default=1, ge=1)
    prefill_replicas: int | None = Field(default=None, ge=1)
    decode_replicas: int | None = Field(default=None, ge=1)
    parallelism: ParallelismSpec | None = None
    kv_cache: KvCacheSpec = Field(default_factory=KvCacheSpec)
    speedup_ratio: float = Field(default=1.0, gt=0.0)
    # Optional pass-through for raw AISim/Dynamo engine override blocks
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_disagg_replicas(self) -> EngineSpec:
        if self.mode == "disaggregated":
            if self.prefill_replicas is None:
                self.prefill_replicas = self.replicas
            if self.decode_replicas is None:
                self.decode_replicas = self.replicas
        return self


class LocalRouterSpec(StrictModel):
    mode: Literal["round_robin", "kv_router"] = "kv_router"
    kv_event_lag_ms: float = Field(default=0.0, ge=0.0)
    use_kv_events: bool = True
    overlap_score_weight: float = Field(default=1.0, ge=0.0)
    router_temperature: float = Field(default=0.0, ge=0.0)


class RelaySpec(StrictModel):
    report_window_ms: int = Field(default=1000, gt=0)
    fresh_windows: int = Field(default=3, ge=1)
    replicas: int = Field(default=1, ge=1)


class PoolSpec(StrictModel):
    id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    zone: str | None = None
    model: str = Field(min_length=1)
    frontends: int = Field(default=1, ge=1)
    engine: EngineSpec = Field(default_factory=EngineSpec)
    local_router: LocalRouterSpec = Field(default_factory=LocalRouterSpec)
    relay: RelaySpec = Field(default_factory=RelaySpec)
    # Optional explicit capacity hint for Mocker / fast validation
    max_concurrency: int | None = Field(default=None, gt=0)


class FleetSpec(StrictModel):
    pools: list[PoolSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_pool_ids(self) -> FleetSpec:
        ids = [pool.id for pool in self.pools]
        if len(set(ids)) != len(ids):
            raise ValueError("fleet.pools must have unique pool IDs")
        return self


# ---------------------------------------------------------------------------
# 3. Global Router / Global Frontend Layer
# ---------------------------------------------------------------------------


class BreakerSpec(StrictModel):
    failures: int = Field(default=5, ge=1)
    cooldown_ms: int = Field(default=5000, gt=0)


class AffinityStoreSpec(StrictModel):
    type: Literal["memory", "dynamodb", "dynamodb_mrec"] = "memory"
    scope: str = Field(default="default", min_length=1)
    policy_namespace: str = Field(default="headroom-v1", min_length=1)
    read_latency_ms: float = Field(default=0.0, ge=0.0)
    write_latency_ms: float = Field(default=0.0, ge=0.0)
    replication_lag_ms: float = Field(default=0.0, ge=0.0)
    timeout_ms: int = Field(default=20, gt=0)
    cache_ttl_ms: int = Field(default=1000, ge=0)
    cache_entries: int = Field(default=100_000, ge=1)
    breaker: BreakerSpec = Field(default_factory=BreakerSpec)


class GlobalRouterPolicySpec(StrictModel):
    type: Literal["round_robin", "least_in_flight", "affinity", "selection_core"] = (
        "affinity"
    )
    headroom_factor: float = Field(default=2.0, gt=0.0)
    session_idle_secs: int = Field(default=1800, ge=1)
    rtt_probe_interval_ms: int = Field(default=30_000, gt=0)
    affinity_store: AffinityStoreSpec = Field(default_factory=AffinityStoreSpec)


class IngressSpec(StrictModel):
    id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    zone: str | None = None
    replicas: int = Field(default=1, ge=1)
    replica_lb: Literal["round_robin", "random", "source_hash"] = "round_robin"


class FixedEndpointRouting(StrictModel):
    fixed: str = Field(min_length=1)


class WeightedEndpointRouting(StrictModel):
    weighted: dict[str, float] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_weights(self) -> WeightedEndpointRouting:
        if any(weight <= 0.0 for weight in self.weighted.values()):
            raise ValueError("endpoint routing weights must be positive")
        return self


class EndpointSpec(StrictModel):
    routing: Literal["nearest_ingress"] | FixedEndpointRouting | WeightedEndpointRouting = (
        "nearest_ingress"
    )


class GlobalRouterSpec(StrictModel):
    policy: GlobalRouterPolicySpec = Field(default_factory=GlobalRouterPolicySpec)
    ingresses: list[IngressSpec] = Field(min_length=1)
    endpoints: dict[str, EndpointSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ingress_ids(self) -> GlobalRouterSpec:
        ids = [ingress.id for ingress in self.ingresses]
        if len(set(ids)) != len(ids):
            raise ValueError("global_router.ingresses must have unique IDs")
        return self


# ---------------------------------------------------------------------------
# 4. Tenants & Multi-Model Traffic Streams (AIPerf-native sources)
# ---------------------------------------------------------------------------


class TenantSpec(StrictModel):
    id: str = Field(min_length=1)
    tier: Literal["enterprise", "standard", "batch"] = "standard"
    credential_id: str | None = None


class FixedModelBinding(StrictModel):
    fixed: str = Field(min_length=1)


class TraceModelMapping(StrictModel):
    map: dict[str, str] = Field(default_factory=dict)
    default: str = Field(min_length=1)


class FromTraceModelBinding(StrictModel):
    from_trace: TraceModelMapping


class ModelMixtureEntry(StrictModel):
    model: str = Field(min_length=1)
    weight: float = Field(gt=0.0)


class MixtureModelBinding(StrictModel):
    mixture: list[ModelMixtureEntry] = Field(min_length=1)
    scope: Literal["per_session", "per_request"] = "per_session"


ModelBinding = FixedModelBinding | FromTraceModelBinding | MixtureModelBinding


class AiperfPublicSource(StrictModel):
    kind: Literal["aiperf_public"] = "aiperf_public"
    dataset: str = Field(min_length=1)
    filters: dict[str, str] = Field(default_factory=dict)


class AiperfCustomSource(StrictModel):
    kind: Literal["aiperf_custom"] = "aiperf_custom"
    custom_dataset_type: str = Field(min_length=1)
    path: str = Field(min_length=1)
    block_size: int | None = Field(default=None, gt=0)


class AiperfSyntheticSource(StrictModel):
    kind: Literal["aiperf_synthetic"] = "aiperf_synthetic"
    generator: Literal[
        "agentic_code", "synthetic_text", "multiturn_chat", "classifier"
    ] = "agentic_code"
    num_sessions: int = Field(default=100, ge=1)
    turns_per_session: int = Field(default=6, ge=1)
    prompt_tokens_mean: int = Field(default=1024, ge=1)
    prompt_tokens_stddev: float = Field(default=0.0, ge=0.0)
    output_tokens_mean: int = Field(default=128, ge=1)
    output_tokens_stddev: float = Field(default=0.0, ge=0.0)
    shared_prefix_ratio: float = Field(default=0.7, ge=0.0, le=1.0)
    tool_wait_ms_mean: float = Field(default=250.0, ge=0.0)
    seed: int = 42


TrafficSource = Annotated[
    AiperfPublicSource | AiperfCustomSource | AiperfSyntheticSource,
    Field(discriminator="kind"),
]


class PoissonArrival(StrictModel):
    type: Literal["poisson"] = "poisson"
    rate_per_sec: float = Field(gt=0.0)
    seed: int = 42


class GammaArrival(StrictModel):
    type: Literal["gamma"] = "gamma"
    rate_per_sec: float = Field(gt=0.0)
    cv: float = Field(gt=0.0)
    seed: int = 42


class SinusoidalArrival(StrictModel):
    type: Literal["sinusoidal"] = "sinusoidal"
    base_rate_per_sec: float = Field(gt=0.0)
    amplitude_per_sec: float = Field(ge=0.0)
    period_ms: float = Field(gt=0.0)
    phase_rad: float = 0.0
    seed: int = 42

    @model_validator(mode="after")
    def _non_negative_min_rate(self) -> SinusoidalArrival:
        if self.amplitude_per_sec > self.base_rate_per_sec:
            raise ValueError(
                "sinusoidal amplitude_per_sec cannot exceed base_rate_per_sec"
            )
        return self


class TraceArrival(StrictModel):
    type: Literal["trace_timestamps"] = "trace_timestamps"
    speedup: float = Field(default=1.0, gt=0.0)


ArrivalProcess = Annotated[
    PoissonArrival | GammaArrival | SinusoidalArrival | TraceArrival,
    Field(discriminator="type"),
]


class StreamExecutionSpec(StrictModel):
    """Execution semantics for a traffic stream (v0.1 defaults to closed_loop_sessions)."""

    mode: Literal["closed_loop_sessions", "fixed_schedule", "fixed_concurrency"] = (
        "closed_loop_sessions"
    )
    session_arrival: ArrivalProcess | None = None
    num_sessions: int | None = Field(default=None, ge=1)
    max_concurrency: int | None = Field(default=None, ge=1)
    speedup: float = Field(default=1.0, gt=0.0)
    duration_ms: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_mode_params(self) -> StreamExecutionSpec:
        if self.mode == "closed_loop_sessions" and self.session_arrival is None:
            self.session_arrival = PoissonArrival(rate_per_sec=1.0)
        if self.mode == "fixed_concurrency" and self.max_concurrency is None:
            raise ValueError(
                "fixed_concurrency mode requires execution.max_concurrency"
            )
        return self


class TrafficStreamSpec(StrictModel):
    id: str = Field(min_length=1)
    tenant: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    client_regions: dict[str, float] = Field(min_length=1)
    model: ModelBinding
    session_header: Literal["x-dynamo-session-id", "subagent_group", "none"] = (
        "x-dynamo-session-id"
    )
    source: TrafficSource
    execution: StreamExecutionSpec = Field(default_factory=StreamExecutionSpec)

    @model_validator(mode="after")
    def _validate_client_regions(self) -> TrafficStreamSpec:
        if any(weight <= 0.0 for weight in self.client_regions.values()):
            raise ValueError("traffic.streams[].client_regions weights must be positive")
        return self


class TrafficSpec(StrictModel):
    streams: list[TrafficStreamSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_stream_ids(self) -> TrafficSpec:
        ids = [stream.id for stream in self.streams]
        if len(set(ids)) != len(ids):
            raise ValueError("traffic.streams must have unique IDs")
        return self


# ---------------------------------------------------------------------------
# 5. Perturbation / Control-Plane Events
# ---------------------------------------------------------------------------


class PoolOutageEvent(StrictModel):
    at_ms: float = Field(ge=0.0)
    type: Literal["pool_outage"] = "pool_outage"
    pool: str = Field(min_length=1)
    duration_ms: float | None = Field(default=None, gt=0.0)


class PoolRestoreEvent(StrictModel):
    at_ms: float = Field(ge=0.0)
    type: Literal["pool_restore"] = "pool_restore"
    pool: str = Field(min_length=1)


class PoolScaleEvent(StrictModel):
    at_ms: float = Field(ge=0.0)
    type: Literal["pool_scale"] = "pool_scale"
    pool: str = Field(min_length=1)
    replicas: int = Field(ge=0)


class LinkDegradeEvent(StrictModel):
    at_ms: float = Field(ge=0.0)
    type: Literal["link_degrade"] = "link_degrade"
    from_region: str = Field(alias="from", min_length=1)
    to_region: str = Field(alias="to", min_length=1)
    rtt_ms: float | None = Field(default=None, ge=0.0)
    bandwidth_gbps: float | None = Field(default=None, gt=0.0)
    duration_ms: float | None = Field(default=None, gt=0.0)


class RelayDropEvent(StrictModel):
    at_ms: float = Field(ge=0.0)
    type: Literal["relay_drop"] = "relay_drop"
    pool: str = Field(min_length=1)
    duration_ms: float | None = Field(default=None, gt=0.0)


class AffinityStoreOutageEvent(StrictModel):
    at_ms: float = Field(ge=0.0)
    type: Literal["affinity_store_outage"] = "affinity_store_outage"
    region: str | None = None
    duration_ms: float | None = Field(default=None, gt=0.0)


ScenarioEvent = Annotated[
    PoolOutageEvent
    | PoolRestoreEvent
    | PoolScaleEvent
    | LinkDegradeEvent
    | RelayDropEvent
    | AffinityStoreOutageEvent,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# 6. Evaluation Objectives
# ---------------------------------------------------------------------------


class ObjectiveThresholds(StrictModel):
    ttft_p50_ms: float | None = Field(default=None, gt=0.0)
    ttft_p95_ms: float | None = Field(default=None, gt=0.0)
    ttft_p99_ms: float | None = Field(default=None, gt=0.0)
    itl_p95_ms: float | None = Field(default=None, gt=0.0)
    e2e_p95_ms: float | None = Field(default=None, gt=0.0)
    error_rate_max: float | None = Field(default=None, ge=0.0, le=1.0)
    local_region_share_min: float | None = Field(default=None, ge=0.0, le=1.0)
    session_stickiness_min: float | None = Field(default=None, ge=0.0, le=1.0)
    max_pool_load_imbalance: float | None = Field(default=None, ge=0.0, le=1.0)
    recovery_deadline_ms: float | None = Field(default=None, gt=0.0)


class ObjectivesSpec(StrictModel):
    global_thresholds: ObjectiveThresholds = Field(
        default_factory=ObjectiveThresholds, alias="global"
    )
    per_tenant: dict[str, ObjectiveThresholds] = Field(default_factory=dict)
    per_stream: dict[str, ObjectiveThresholds] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Top-Level ScenarioSpec
# ---------------------------------------------------------------------------


class ScenarioSpec(StrictModel):
    schema_version: Literal["0.1"] = SCHEMA_VERSION
    name: str = Field(min_length=1)
    description: str = ""
    duration_ms: float = Field(default=120_000.0, gt=0.0)
    topology: TopologySpec
    fleet: FleetSpec
    global_router: GlobalRouterSpec
    tenants: list[TenantSpec] = Field(min_length=1)
    traffic: TrafficSpec
    events: list[ScenarioEvent] = Field(default_factory=list)
    objectives: ObjectivesSpec = Field(default_factory=ObjectivesSpec)

    @model_validator(mode="after")
    def _unique_tenants(self) -> ScenarioSpec:
        ids = [tenant.id for tenant in self.tenants]
        if len(set(ids)) != len(ids):
            raise ValueError("tenants must have unique IDs")
        return self


# ---------------------------------------------------------------------------
# ExecutionTarget (decoupled from ScenarioSpec)
# ---------------------------------------------------------------------------


class VirtualReplayConfig(StrictModel):
    determinism: Literal["canonical_v1", "random"] = "canonical_v1"
    seed: int = 42
    max_sim_time_ms: float | None = Field(default=None, gt=0.0)
    capture_per_request: bool = True
    telemetry_interval_ms: float = Field(default=1000.0, gt=0.0)


class AwsCdkConfig(StrictModel):
    stack_prefix: str = Field(default="sachal-gr", min_length=1)
    regions: list[str] = Field(default_factory=lambda: ["us-east-2", "us-west-2"])
    reuse_existing: bool = True
    cdk_dir: str = "examples/global-router/cdk"
    bastion_prefix: str | None = None
    cluster_names: dict[str, str] = Field(default_factory=dict)


class LocalProcessesConfig(StrictModel):
    base_port: int = Field(default=18000, ge=1024, le=60000)
    global_frontend_bin: str = "dynamo-global-frontend"
    work_dir: str = ".local-run"


class InfrastructureSpec(StrictModel):
    provider: Literal["existing", "local_processes", "kubernetes", "aws_cdk"] = "existing"
    # Logical endpoint name -> live base URL (used by `existing` or overrides)
    endpoints: dict[str, str] = Field(default_factory=dict)
    # Optional per-region endpoint URLs for nearest_ingress routing
    regional_endpoints: dict[str, str] = Field(default_factory=dict)
    # Optional metrics URLs per ingress ID (defaults to `<endpoint>/metrics`)
    metrics_urls: dict[str, str] = Field(default_factory=dict)
    aws_cdk: AwsCdkConfig | None = None
    local_processes: LocalProcessesConfig | None = None


class AiperfDriverConfig(StrictModel):
    coordinator: Literal["local", "kubernetes", "aws_ssm"] = "local"
    start_barrier_sec: float = Field(default=5.0, ge=0.0)
    timeout_sec: float = Field(default=60.0, gt=0.0)
    extra_args: list[str] = Field(default_factory=list)
    use_builtin_http_fallback: bool = False


class LiveExecutionConfig(StrictModel):
    infrastructure: InfrastructureSpec = Field(default_factory=InfrastructureSpec)
    aiperf: AiperfDriverConfig = Field(default_factory=AiperfDriverConfig)
    scrape_metrics_interval_sec: float = Field(default=5.0, gt=0.0)


class ExecutionTarget(StrictModel):
    schema_version: Literal["0.1"] = SCHEMA_VERSION
    mode: Literal["virtual_replay", "deployed_mocker", "real_hardware"]
    unsupported_events: Literal["fail", "skip"] = "fail"
    virtual_replay: VirtualReplayConfig | None = None
    live: LiveExecutionConfig | None = None

    @model_validator(mode="after")
    def _ensure_mode_block(self) -> ExecutionTarget:
        if self.mode == "virtual_replay":
            if self.virtual_replay is None:
                self.virtual_replay = VirtualReplayConfig()
        else:
            if self.live is None:
                self.live = LiveExecutionConfig()
        return self


# ---------------------------------------------------------------------------
# Unified EvalReport (shared across all 3 execution modes)
# ---------------------------------------------------------------------------


class LatencyStats(StrictModel):
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    mean_ms: float | None = None


class SliceMetrics(StrictModel):
    requests_total: int = 0
    requests_ok: int = 0
    requests_error: int = 0
    error_rate: float = 0.0
    sessions_completed: int = 0
    sessions_incomplete: int = 0
    input_tokens_total: int = 0
    output_tokens_total: int = 0
    ttft: LatencyStats = Field(default_factory=LatencyStats)
    itl: LatencyStats = Field(default_factory=LatencyStats)
    e2e: LatencyStats = Field(default_factory=LatencyStats)
    local_region_share: float | None = None
    session_stickiness: float | None = None
    estimated_egress_gb: float | None = None


class PoolReportMetrics(StrictModel):
    pool_id: str
    region: str
    model: str
    requests_total: int = 0
    requests_error: int = 0
    peak_in_flight: int = 0
    avg_load: float | None = None
    ttft: LatencyStats = Field(default_factory=LatencyStats)


class EventExecutionRecord(StrictModel):
    at_ms: float
    type: str
    status: Literal["executed", "skipped", "failed"]
    reason: str | None = None


class ObjectiveResult(StrictModel):
    scope: str
    metric: str
    threshold: float
    observed: float | None = None
    passed: bool


class RunProvenance(StrictModel):
    scenario_name: str
    scenario_schema_version: str = SCHEMA_VERSION
    execution_mode: Literal["virtual_replay", "deployed_mocker", "real_hardware"]
    infrastructure_provider: str | None = None
    started_at_utc: str
    finished_at_utc: str
    duration_sec: float
    latency_accounting_notes: list[str] = Field(default_factory=list)
    skipped_events_count: int = 0


class EvalReport(StrictModel):
    schema_version: Literal["0.1"] = SCHEMA_VERSION
    provenance: RunProvenance
    summary: SliceMetrics
    per_tenant: dict[str, SliceMetrics] = Field(default_factory=dict)
    per_stream: dict[str, SliceMetrics] = Field(default_factory=dict)
    per_pool: dict[str, PoolReportMetrics] = Field(default_factory=dict)
    events: list[EventExecutionRecord] = Field(default_factory=list)
    objectives: list[ObjectiveResult] = Field(default_factory=list)
    passed: bool = True
    raw_metrics: dict[str, Any] = Field(default_factory=dict)
