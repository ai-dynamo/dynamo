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

import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, fields
from enum import Enum
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Dict, Literal, Optional, Protocol, Union, cast
from urllib.parse import parse_qsl, urlsplit

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from dynamo.common.ais_perf_model import config_to_dict, load_document
from dynamo.planner.config.aic_interpolation_spec import AICInterpolationSpec
from dynamo.planner.config.batch_policy_config import BatchSchedulingPolicyConfig
from dynamo.planner.config.decision_endpoint import decision_endpoint_origin
from dynamo.planner.config.defaults import SLAPlannerDefaults
from dynamo.planner.config.fleet_bounds import MAX_POLICY_FLEETS, feasible_fleet_count
from dynamo.planner.plugins.registry.config import PluginRegistrationConfig
from dynamo.planner.plugins.types import HoldPolicy

logger = logging.getLogger(__name__)

_PROMETHEUS_LABEL_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_http_url(value: str, *, field_name: str) -> str:
    """Validate a service URL without normalizing its path or trailing slash."""

    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{field_name} must be an absolute http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            f"{field_name} must not contain credentials; use a mounted secret"
        )
    return value


def _batch_redis_url_default() -> SecretStr | None:
    value = os.environ.get("DYN_PLANNER_BATCH_REDIS_URL")
    return SecretStr(value) if value else None


class MinimumEndpointConfig(Protocol):
    """Configuration fields used to resolve component endpoint floors."""

    min_endpoint: int
    prefill_min_endpoint: Optional[int]
    decode_min_endpoint: Optional[int]


def resolve_min_endpoint(
    config: MinimumEndpointConfig, component: Literal["prefill", "decode"]
) -> int:
    """Return the configured minimum for one planner role.

    ``min_endpoint`` supplies a role's value when its role-specific value is
    unset.
    """

    value = (
        config.prefill_min_endpoint
        if component == "prefill"
        else config.decode_min_endpoint
    )
    return config.min_endpoint if value is None else value


def _prometheus_ssl_verify_default() -> bool:
    return os.environ.get("PROMETHEUS_SSL_VERIFY", "false").lower() in (
        "1",
        "true",
        "yes",
    )


def _gcd_seconds(values: list[float]) -> float:
    """Return a millisecond-resolution gcd for second-based intervals."""
    millis = [round(v * 1000.0) for v in values]
    gcd_ms = millis[0]
    for value in millis[1:]:
        gcd_ms = math.gcd(gcd_ms, value)
    return gcd_ms / 1000.0


def _is_multiple_of(value: float, base: float) -> bool:
    if base <= 0:
        return False
    ratio = value / base
    return math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9)


class PlannerPreDeploymentSweepMode(str, Enum):
    None_ = "none"
    Rapid = "rapid"
    Thorough = "thorough"


class AISDatasetProfileSpec(BaseModel):
    """One execution-profile manifest in an already downloaded local dataset."""

    model_config = ConfigDict(extra="forbid")

    root: str = Field(min_length=1)
    manifest: str = Field(min_length=1)

    @field_validator("root")
    @classmethod
    def absolute_root(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("dataset root must be an absolute local path")
        return value


def ais_perf_model_role_config(
    worker_type: str, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the perf model config of one worker type, checked, with every default.

    ``config`` holds AISimulate ``ForwardPassPerfModelConfig`` keys and no
    ``from``. A ``worker_type`` it writes must be ``worker_type``. AISimulate
    checks the values and reads the paths the config names, so those must
    exist where this is called. Unset or ``default`` ``systems_paths`` entries
    are left for the estimator build: they name the pinned op-latency dataset,
    which AISimulate downloads on first use. A wrong config is a
    ``ValueError``.
    """
    # Operator schema generation imports this module without the optional
    # estimator runtime. Require AIS only when validating an AIS config.
    # The package root loads native APIs lazily and types them as object;
    # import the typed native module directly.
    from aisim_core._native import RustForwardPassPerfModel
    from aisim_core.sdk import ForwardPassPerfModelConfig

    written = deepcopy(dict(config))
    if written.get("worker_type", worker_type) != worker_type:
        raise ValueError(f"AIS role {worker_type!r} conflicts with worker_type")
    written["worker_type"] = worker_type
    try:
        # Use the installed SDK's fields/defaults; never duplicate its
        # expanding schema or discard an unrecognized input field.
        request = ForwardPassPerfModelConfig(**written)
        payload = config_to_dict(request)
        payload["systems_paths"] = [
            entry for entry in payload["systems_paths"] if entry != "default"
        ]
        # AISimulate exposes native APIs lazily through module __getattr__.
        cast(Any, RustForwardPassPerfModel).normalize_config(json.dumps(payload))
        # Keep authored roots portable and controls explicit; to_dict()
        # resolves package/env roots on the machine doing validation.
        return asdict(request)
    except TypeError as error:
        raise ValueError(f"invalid AIS config for {worker_type}: {error}") from error


class AISPerfModelSpec(BaseModel):
    """Role-indexed AISimulate canonical configurations.

    The SDK owns the estimator schema. Dynamo binds each configuration to
    its deployment role.
    """

    model_config = ConfigDict(extra="forbid")

    roles: dict[Literal["prefill", "decode", "aggregated"], dict[str, Any]] = Field(
        default_factory=dict
    )
    dataset_profiles: dict[
        Literal["prefill", "decode", "aggregated"], AISDatasetProfileSpec
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def distinct_sources(self):
        if self.roles.keys() & self.dataset_profiles.keys():
            raise ValueError("each AIS role must have exactly one configuration source")
        return self

    @field_validator("roles")
    @classmethod
    def validate_role_identity(
        cls, roles: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        return {
            role: ais_perf_model_role_config(role, config)
            for role, config in roles.items()
        }


# What PlannerConfig.ais_perf_model holds: the deprecated mapping with roles
# and dataset_profiles, one perf model config, or a list of configs.
AISPerfModelValue = Union[AISPerfModelSpec, dict[str, Any], list[dict[str, Any]]]

# How messages name the form of ais_perf_model that replaces roles and
# dataset_profiles.
AIS_PERF_MODEL_NEW_FORM = (
    "ais_perf_model with one perf model config or a list of configs "
    "(one per worker_type)"
)
_AIS_PERF_MODEL_OLD_KEYS = frozenset({"roles", "dataset_profiles"})


def ais_perf_model_old_form_names(value: Any) -> list[str]:
    """Return the deprecated keys an ``ais_perf_model`` value is written with.

    The list is empty for ``None`` and for one config or a list of configs.
    """
    if not isinstance(value, AISPerfModelSpec):
        return []
    names = []
    if value.roles:
        names.append("ais_perf_model.roles")
    if value.dataset_profiles:
        names.append("ais_perf_model.dataset_profiles")
    return names or ["ais_perf_model.roles"]


def _ais_perf_model_config_keys() -> set[str]:
    """Return the keys one perf model config can have."""
    try:
        # Operator schema generation imports this module without the optional
        # estimator runtime; without it no key can be told apart.
        from aisim_core.sdk import ForwardPassPerfModelConfig
    except ImportError:
        return set()
    return {"from", *(field.name for field in fields(ForwardPassPerfModelConfig))}


def _reject_unknown_config_keys(value: Any, config_keys: set[str]) -> None:
    """Raise ``ValueError`` for keys that no perf model config has.

    ``value`` is one config or a list of configs that the loader accepted; a
    key written without a value is not looked at.
    """
    if not config_keys:
        # Without the estimator runtime no key can be told apart.
        return
    bare = isinstance(value, Mapping)
    for position, config in enumerate([value] if bare else value, start=1):
        unknown = sorted(
            key
            for key, item in config.items()
            if item is not None and key not in config_keys
        )
        if unknown:
            # Entries are counted from 1, as in the loader's own errors.
            where = "ais_perf_model" if bare else f"ais_perf_model: entry {position}"
            raise ValueError(f"{where}: unknown keys: {', '.join(unknown)}")


class ExternalPluginEntry(BaseModel):
    """One entry in the static external-plugin registration list.

    The planner reads this list at startup and calls
    ``await registry.register(RegisterRequest(...))`` for each entry —
    same code path an external plugin would hit through the gRPC
    gateway, so behaviour is identical to dynamic registration.

    Sourced from PlannerConfig (which itself comes from a ConfigMap in
    K8s). The plugin process must already be running and reachable at
    ``endpoint`` when the planner starts; if it isn't, the entry's
    register fails and is logged but the planner keeps booting (a bad
    plugin entry must NOT take down the planner).
    """

    model_config = ConfigDict(extra="forbid")

    plugin_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier; must not collide with builtin "
        "plugin_ids (e.g. ``builtin_load_propose``).",
    )
    plugin_type: Literal["predict", "propose", "reconcile", "constrain"] = Field(
        ...,
        description="Stage this plugin participates in.",
    )
    priority: int = Field(
        ...,
        description=(
            "Stage priority — smaller number = more authoritative in this "
            "stage. The number's *meaning* is uniform but the *mechanism* "
            "by which it takes effect differs between the merge stages "
            "(parallel) and PREDICT (sequential chain):\n"
            "  • PROPOSE / RECONCILE / CONSTRAIN: plugins run in parallel; "
            "    smallest-priority SET wins on conflict (type-aware merge). "
            "    AT_LEAST / AT_MOST clamps stack regardless of priority — "
            "    AT_LEAST = max of floors, AT_MOST = min of ceilings.\n"
            "  • PREDICT: plugins run sequentially in priority-ASCENDING "
            "    order (smallest priority number runs first). Partial-merge "
            "    is first-writer-wins per prediction field — once a plugin "
            "    sets a field, later (larger-priority) plugins can only "
            "    fill the fields left as None. The smallest-priority "
            "    plugin is therefore the most authoritative: it writes "
            "    first and its values are immutable for the rest of the "
            "    chain. Only the smallest-priority plugin should set "
            "    ``final=True`` to terminate the chain. Setting "
            "    ``final=True`` on a non-smallest-priority plugin still "
            "    breaks the chain at that point (skipping larger-"
            "    priority-number fallback plugins) — which may be "
            "    intentional (cost / policy override) or a config "
            "    mistake; chain_augment cannot tell. The event is "
            "    recorded on ``ChainAugmentOutcome.chain_break_warnings`` "
            "    (surfaced via ``PipelineOutcome.audit_events``) for "
            "    operator audit; a Prometheus counter is deferred to a "
            "    follow-up observability PR."
        ),
    )
    endpoint: str = Field(
        ...,
        min_length=1,
        description=(
            "Wire endpoint where the plugin is reachable. Must start with "
            "``grpc://host:port`` (TCP). ``inproc://`` is rejected by "
            "``register()`` since static-config plugins are out-of-process "
            "by definition."
        ),
    )
    auth_token: str = Field(
        default="",
        description="Bearer token validated by the registry's "
        "``AuthValidator``. PR #1 only ships ``static_secret`` (shared "
        "secret) — populate it from a mounted ``Secret`` rather than "
        "hard-coding in the ConfigMap. K8s SA / SPIFFE JWT support "
        "lands in a follow-up PR.",
    )
    protocol_version: str = Field(
        default="1.0",
        description="Plugin protocol version. Must match planner's "
        "supported range (``[1.0, 1.0]`` today).",
    )
    version: str = Field(
        default="v1",
        description="Plugin's own version string — surfaced in "
        "ListPlugins for debugging / canary identification.",
    )
    execution_interval_seconds: float = Field(
        default=0.0,
        ge=0,
        description="0.0 means ``run every tick``; positive value "
        "throttles to ``every N seconds`` (PluginScheduler enforces).",
    )
    hold_policy: HoldPolicy = Field(
        default=HoldPolicy.HOLD_LAST,
        description="What to do when this plugin is throttled by "
        "execution_interval. ``HOLD_LAST`` reuses the cached result "
        "(typical for static-config plugins); ``ACCEPT_WHEN_IDLE`` "
        "treats it as no-opinion when not due.",
    )
    needs: list[str] = Field(
        default_factory=list,
        description="Capability list (consumed by type-aware merge); "
        "empty in v1 (no plugin yet uses needs declaration).",
    )
    requires_produced_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Hard dependency on earlier-stage produced fields. Each "
            "entry is a dot-path into ``PipelineContext`` (e.g. "
            '``"predictions"``, ``"observations.traffic"``). The '
            "scheduler skips this plugin for the current tick if any "
            "listed field is unset on the live context; skipped ticks "
            "do NOT advance the plugin's anchor, so the next tick that "
            "has the field still fires it.  Empty/unset = no gating."
        ),
    )
    observation_window_seconds: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Aggregation window the plugin wants for windowed observation "
            "types in ``needs`` (currently ``observations.traffic``). "
            "0.0 = ``scale_interval`` freshness; ``N > 0`` = Prometheus "
            "aggregates over the last ``N`` seconds.  Enforced at "
            "register-time to be ``>= scale_interval_seconds`` — a "
            "smaller window than the pipeline tick rate is degenerate."
        ),
    )

    @field_validator("hold_policy", mode="before")
    @classmethod
    def _coerce_hold_policy(cls, v):
        # IntEnum doesn't auto-accept string names from JSON/YAML
        # config (Pydantic just sees ``"HOLD_LAST"`` and tries the int
        # path). ConfigMap authors think in names, so accept either:
        # ``"HOLD_LAST"`` / ``"ACCEPT_WHEN_IDLE"`` (case-insensitive)
        # OR the raw integer the IntEnum already accepts.
        if isinstance(v, str):
            try:
                return HoldPolicy[v.upper()]
            except KeyError:
                raise ValueError(
                    f"hold_policy must be one of {[p.name for p in HoldPolicy]}, "
                    f"got {v!r}"
                )
        return v


class GatewayConfig(BaseModel):
    """Plugin-registry gRPC gateway config.

    When ``enabled=True``, the planner stands up a gRPC server hosting
    the public ``PluginRegistry`` service so external plugin processes
    can register / heartbeat / unregister themselves over the network.
    See ``plugins/registry/README.md`` for the Register/Heartbeat
    protocol and ``plugins/registry/gateway.py`` for the server
    implementation.

    Default ``enabled=False`` keeps existing deployments unchanged.
    Operators opt in explicitly.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description=(
            "Open the gRPC gateway at ``listen``. Required for "
            "self-registering plugins. Static-config plugins"
            "registered via ``external_plugins`` do NOT need this."
        ),
    )
    listen: str = Field(
        default="unix:///var/run/dynamo/planner/registry.sock",
        description=(
            "Bind address, passed verbatim to gRPC's "
            "``add_insecure_port`` / ``add_secure_port``. Both accept "
            "gRPC's URI scheme: ``unix:/abs/path`` (or "
            "``unix:///abs/path``) for an in-Pod socket file — useful "
            "when plugins register from inside the same Pod and the "
            "Pod boundary is the trust boundary. ``host:port`` (e.g. "
            "``0.0.0.0:9099``) for TCP. mTLS for the cross-Pod TCP "
            "case lands in a follow-up PR; PR #1 callers either bind "
            "on an in-Pod ``unix:`` socket path (Pod-local trust) or "
            "pair TCP with K8s NetworkPolicy / Pod-to-Pod identity."
        ),
    )
    allow_insecure: bool = Field(
        default=False,
        description=(
            "Permit binding a plaintext (no-TLS) gRPC gateway on a TCP "
            "``host:port`` listen. Default False fails closed: a TCP "
            "listen with no server credentials is rejected, because the "
            "gateway receives plugins' shared-secret ``auth_token`` and a "
            "plaintext TCP bind would expose it on the wire. Mirrors the "
            "outbound ``transport.allow_insecure_grpc`` gate. ``unix:`` "
            "(Pod-local) listens are always allowed — the Pod boundary is "
            "the trust boundary. Set True only when TCP plaintext is "
            "acceptable (e.g. a trusted mesh / NetworkPolicy-isolated net)."
        ),
    )


class SchedulingConfig(BaseModel):
    """Planner-level scheduling config.

    Controls plugin-pipeline scheduling and how long each tick may run.
    """

    model_config = ConfigDict(extra="forbid")

    tick_max_duration_seconds: float = Field(
        default=30.0,
        gt=0,
        description=(
            "Outermost wall-clock deadline wrapping the entire 4-stage plugin "
            "pipeline. Replay does not apply it: a replay tick runs to "
            "completion, so its decisions do not depend on host speed."
        ),
    )
    external_plugins: list[ExternalPluginEntry] = Field(
        default_factory=list,
        description=(
            "Static external plugin registration list. Each entry "
            "is registered at planner startup via the same code path "
            "the gRPC gateway would use — so behaviour is "
            "identical between static-config and self-register models. "
            "Per-entry register failures are logged but do not crash the planner."
        ),
    )
    gateway: GatewayConfig = Field(
        default_factory=GatewayConfig,
        description=("gRPC registration gateway config. Default disabled."),
    )
    scale_interval_seconds: float = Field(
        default=5.0,
        gt=0.0,
        description=(
            "Base pipeline cadence for the orchestrator path. Pipeline "
            "fires one tick per ``scale_interval_seconds`` regardless of "
            "individual plugin intervals; per-plugin throttling via "
            "``RegisterRequest.execution_interval_seconds`` then governs "
            "which plugins actually fire each tick. Must be <= every "
            "plugin's ``execution_interval_seconds`` and a divisor of "
            "every plugin's ``observation_window_seconds`` so windows "
            "align to tick boundaries."
        ),
    )


class BatchGatewaySourceConfig(BaseModel):
    """Batch Gateway API settings for native batch-demand observation."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(
        ...,
        min_length=1,
        description="Base URL of the OpenAI-compatible Batch Gateway API.",
    )
    tenant: str = Field(
        ...,
        min_length=1,
        description=(
            "Dedicated Batch Gateway tenant observed by this single-pool POC. "
            "Sent as the X-MaaS-Username header."
        ),
    )
    request_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
        description="Per-request timeout for Batch Gateway API calls.",
    )
    page_size: int = Field(
        default=100,
        ge=1,
        le=100,
        description="Batch list page size accepted by the Gateway API.",
    )
    max_pages: int = Field(
        default=100,
        ge=1,
        le=10_000,
        description=(
            "Maximum list pages scanned per observation. Reaching the bound "
            "fails the observation instead of returning a partial job set."
        ),
    )
    max_jobs: int = Field(
        default=10_000,
        ge=1,
        le=10_000,
        description=(
            "Maximum listed jobs retained per observation (hard-capped at "
            "10,000 for bounded in-process memory). Reaching the bound while "
            "more jobs may exist fails closed."
        ),
    )
    collection_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        allow_inf_nan=False,
        description="Aggregate deadline for one complete Gateway observation.",
    )
    detail_concurrency: int = Field(
        default=16,
        ge=1,
        le=100,
        description="Maximum concurrent nonterminal batch detail requests.",
    )

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return _validate_http_url(value, field_name="batch gateway base_url")


class BatchMetricsConfig(BaseModel):
    """Direct OpenMetrics scrape endpoints used by batch-aware planning."""

    model_config = ConfigDict(extra="forbid")

    frontend_metrics_url: str = Field(
        ...,
        min_length=1,
        description=(
            "Direct /metrics URL for the Dynamo frontend serving the shared pool."
        ),
    )
    dispatcher_metrics_url: str = Field(
        ...,
        min_length=1,
        description="Direct /metrics URL for the llm-d Async dispatcher.",
    )
    online_match_labels: dict[str, str] = Field(
        ...,
        description=(
            "Exact frontend metric labels selecting online traffic. The POC "
            "uses streaming requests for online traffic and unary requests for "
            "batch traffic. A model label is required so the corresponding "
            "per-model active-request gauge can be selected safely."
        ),
    )
    request_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
        description="Per-scrape timeout for both direct OpenMetrics endpoints.",
    )

    @field_validator("frontend_metrics_url")
    @classmethod
    def _validate_frontend_metrics_url(cls, value: str) -> str:
        return _validate_http_url(value, field_name="frontend_metrics_url")

    @field_validator("dispatcher_metrics_url")
    @classmethod
    def _validate_dispatcher_metrics_url(cls, value: str) -> str:
        return _validate_http_url(value, field_name="dispatcher_metrics_url")

    @field_validator("online_match_labels")
    @classmethod
    def _validate_online_match_labels(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError(
                "online_match_labels must explicitly distinguish online traffic"
            )
        if "model" not in value:
            raise ValueError(
                "online_match_labels must include the frontend model label"
            )
        for label_name, label_value in value.items():
            if not _PROMETHEUS_LABEL_NAME.fullmatch(label_name):
                raise ValueError(
                    f"online_match_labels contains invalid label name {label_name!r}"
                )
            if not label_value:
                raise ValueError("online_match_labels values must be non-empty strings")
        return dict(value)


class BatchRedisActuatorConfig(BaseModel):
    """Redis connection and key used to publish leased drain limits."""

    model_config = ConfigDict(extra="forbid")

    url: SecretStr | None = Field(
        default_factory=_batch_redis_url_default,
        validate_default=True,
        exclude=True,
        description=(
            "Redis URL loaded from DYN_PLANNER_BATCH_REDIS_URL by default. "
            "Excluded from serialized Planner config."
        ),
    )
    control_key: str = Field(
        ...,
        min_length=1,
        description="Exact llm-d Async Redis hash key for the configured pool.",
    )
    connect_timeout_seconds: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Redis connection timeout.",
    )
    socket_timeout_seconds: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Redis command read/write timeout.",
    )

    @field_validator("url")
    @classmethod
    def _validate_redis_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw_url = value.get_secret_value()
        parsed = urlsplit(raw_url)
        if parsed.scheme not in ("redis", "rediss") or not parsed.netloc:
            raise ValueError("batch Redis url must be an absolute redis(s) URL")
        return value


class BatchPoolConfig(BaseModel):
    """Capacity and deadline assumptions for the aggregate batch pool."""

    model_config = ConfigDict(extra="forbid")

    pool_id: str = Field(..., min_length=1)
    work_class: str = Field(..., min_length=1)
    safe_rps_per_ready_replica: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
    )
    cold_start_margin_seconds: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )
    finalization_margin_seconds: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )
    max_observation_age_seconds: float = Field(
        default=60.0,
        ge=0,
        allow_inf_nan=False,
    )
    drain_lease_duration_seconds: float = Field(
        default=60.0,
        gt=0,
        allow_inf_nan=False,
        description=("Lifetime of each fail-closed llm-d Async drain-limit lease."),
    )
    min_replicas: int = Field(
        default=0,
        ge=0,
        description=(
            "Minimum replica floor while batch work is active and exact warm "
            "replica target after all batch, online, and dispatcher work is "
            "authoritatively idle."
        ),
    )
    max_replicas: int = Field(..., ge=0)
    scale_from_zero_replicas: int = Field(
        default=1,
        ge=1,
        description=(
            "Replica floor requested when a fresh, valid active batch job is "
            "observed while the pool has zero ready replicas."
        ),
    )
    max_batch_admission_rps: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def _validate_replica_range(self) -> "BatchPoolConfig":
        if self.max_replicas < self.min_replicas:
            raise ValueError("max_replicas must be >= min_replicas")
        if self.scale_from_zero_replicas > self.max_replicas:
            raise ValueError("scale_from_zero_replicas must be <= max_replicas")
        return self


class BatchSchedulingConfig(BaseModel):
    """Opt-in native Planner integration for one aggregate batch pool."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    gateway: BatchGatewaySourceConfig | None = None
    metrics: BatchMetricsConfig | None = None
    redis: BatchRedisActuatorConfig | None = None
    pool: BatchPoolConfig | None = None

    @model_validator(mode="after")
    def _validate_enabled_dependencies(self) -> "BatchSchedulingConfig":
        if not self.enabled:
            return self

        missing = [
            field_name
            for field_name in ("gateway", "metrics", "pool")
            if getattr(self, field_name) is None
        ]
        if missing:
            raise ValueError(
                "batch_scheduling.enabled=True requires: " + ", ".join(missing)
            )
        return self

    def to_policy_config(self) -> "BatchSchedulingPolicyConfig":
        """Translate validated Planner config into the pure policy contract."""

        if not self.enabled or self.pool is None:
            raise ValueError("batch scheduling must be enabled and configured")

        pool = self.pool
        return BatchSchedulingPolicyConfig(
            pool_id=pool.pool_id,
            work_class=pool.work_class,
            safe_rps_per_ready_replica=pool.safe_rps_per_ready_replica,
            cold_start_margin_s=pool.cold_start_margin_seconds,
            finalization_margin_s=pool.finalization_margin_seconds,
            max_observation_age_s=pool.max_observation_age_seconds,
            drain_lease_duration_s=pool.drain_lease_duration_seconds,
            min_replicas=pool.min_replicas,
            max_replicas=pool.max_replicas,
            scale_from_zero_replicas=pool.scale_from_zero_replicas,
            max_batch_admission_rps=pool.max_batch_admission_rps,
        )


class RetuneEngineSpec(BaseModel):
    """Pinned engine that every retune candidate replay runs against.

    A typed allowlist of ``dynamo.replay.run_trace_replay`` keyword arguments,
    derived by the replay host from the outer run. ``router_config`` is the
    startup ``KvRouterConfig`` snapshot in its JSON (serde) form, so it can
    cross process boundaries.
    """

    model_config = ConfigDict(extra="forbid")

    extra_engine_args: dict[str, Any] | None = Field(
        default=None,
        description="Aggregated engine args (mode='agg').",
    )
    prefill_engine_args: dict[str, Any] | None = Field(
        default=None,
        description="Prefill engine args (mode='disagg'); set with decode_engine_args.",
    )
    decode_engine_args: dict[str, Any] | None = Field(
        default=None,
        description="Decode engine args (mode='disagg'); set with prefill_engine_args.",
    )
    router_mode: Literal["round_robin", "kv_router"] = "kv_router"
    router_config: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Startup KvRouterConfig JSON. Every candidate replay uses this "
            "snapshot merged with the candidate's router parameters."
        ),
    )
    ais_perf_config: dict[str, Any] | None = Field(
        default=None,
        description="AisPerfConfig.to_dict() of the deployed engine, if any.",
    )
    performance_model_metadata: dict[str, Any] | None = None
    model_name: str | None = Field(
        default=None, min_length=1, description="Served model name."
    )
    kv_event_lag_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    benchmark_granularity: int = Field(default=8, gt=0)

    @model_validator(mode="after")
    def _validate_engine_shape(self) -> "RetuneEngineSpec":
        if (self.prefill_engine_args is None) != (self.decode_engine_args is None):
            raise ValueError(
                "prefill_engine_args and decode_engine_args must be set together"
            )
        if self.is_disagg and self.extra_engine_args is not None:
            raise ValueError(
                "extra_engine_args (agg) cannot be combined with "
                "prefill_engine_args/decode_engine_args (disagg)"
            )
        return self

    @property
    def is_disagg(self) -> bool:
        """True when the spec pins a disaggregated prefill/decode engine."""

        return self.prefill_engine_args is not None

    def replay_kwargs(
        self, router_overrides: Mapping[str, float] | None = None
    ) -> dict[str, Any]:
        """Return ``run_trace_replay`` engine kwargs for one candidate.

        ``router_config`` is ``KvRouterConfig.from_json`` of the startup
        snapshot merged with ``router_overrides``; ``ais_perf_config`` is
        returned as ``router_ais_perf_model``, or as the deprecated
        ``ais_perf_config`` (the native object) when its worker type is not the
        one the replay's router reads. Called inside sweep worker processes,
        because the native objects cannot be pickled.
        """

        # Planner config validation and schema generation must not load the
        # native extension; only replay workers construct these objects.
        from dynamo.llm import AisPerfConfig, KvRouterConfig

        # Every field but the pinned perf config is a run_trace_replay kwarg
        # under its own name; model_dump deep-copies.
        kwargs = self.model_dump()
        perf_config = kwargs.pop("ais_perf_config")
        disaggregated = (
            self.prefill_engine_args is not None or self.decode_engine_args is not None
        )
        router_worker_type = "prefill" if disaggregated else "aggregated"
        if (
            perf_config is not None
            and perf_config.get("worker_type") != router_worker_type
        ):
            # Only the deprecated ais_perf_config= of the outer replay pins such
            # a config: it takes any worker type, and router_ais_perf_model=
            # would refuse this one.
            kwargs["ais_perf_config"] = AisPerfConfig(config=perf_config)
        else:
            kwargs["router_ais_perf_model"] = perf_config
        overrides = dict(router_overrides or {})
        if self.router_config is not None or overrides:
            kwargs["router_config"] = KvRouterConfig.from_json(
                json.dumps({**(self.router_config or {}), **overrides})
            )
        return kwargs


# Retune scoring metrics: the DGDR v1beta2 ``spec.objective.metric`` values,
# spelled the same so a Request can carry the metric unchanged.
RetuneObjective = Literal[
    "Throughput",
    "ThroughputPerGPU",
    "ThroughputPerUser",
    "TTFT",
    "E2ELatency",
    "Goodput",
    "GoodputPerGPU",
]
# The objectives that divide by provisioned GPUs; with scaling, the others
# favor the candidates that provision the most.
RETUNE_PER_GPU_OBJECTIVES: tuple[RetuneObjective, ...] = (
    "GoodputPerGPU",
    "ThroughputPerGPU",
)


class DgdrRunConfig(BaseModel):
    """How each DGDR v1beta2 Run of a live retune sweep evaluates its points."""

    model_config = ConfigDict(extra="forbid")

    parallelism: int = Field(
        default=8,
        ge=1,
        description=(
            "AISimulate optimizer.parallelism of each Run. The Run Job's CPU "
            "and memory may lower the effective value."
        ),
    )
    candidate_timeout_seconds: float = Field(
        default=1800.0,
        gt=0,
        allow_inf_nan=False,
        description="AISimulate optimizer.candidate_timeout_seconds of each Run.",
    )
    max_shards: int = Field(
        default=3,
        ge=1,
        le=16,
        description=(
            "Most grid shards (Requests) per window. A shard is a Cartesian "
            "sub-grid of at most 100 points; off-grid points and the CRN probe "
            "are extra single-point Requests and do not count."
        ),
    )


# Kubernetes request timeout of the live retune supervisor
# (``SupervisorSettings``).
LIVE_RETUNE_K8S_TIMEOUT_SECONDS = 5.0


def live_retune_lease_margin_seconds(k8s_timeout_s: float) -> float:
    """How long before the leadership Lease could expire local leadership
    ends."""

    return 3.0 * k8s_timeout_s


def live_retune_io_timeout_seconds(k8s_timeout_s: float) -> float:
    """I/O budget of one blocking Kubernetes call, such as a whole renewal
    (a GET and a replace): a backstop, the client applies the request
    timeout too."""

    return 2.0 * k8s_timeout_s + 1.0


def live_retune_min_lease_seconds(k8s_timeout_s: float) -> float:
    """Shortest leadership Lease the live supervisor can keep renewing.

    Local leadership ends the lease margin before the Lease could expire,
    counted from the send of the renewal that granted it. That renewal may
    use a whole I/O budget, and the next one starts at least one I/O budget
    before local leadership ends, so two budgets must fit. Lease rounds are
    single renewals: an initialization renews concurrently instead of
    delaying the next one.
    """

    margin_s = live_retune_lease_margin_seconds(k8s_timeout_s)
    return margin_s + 2.0 * live_retune_io_timeout_seconds(k8s_timeout_s)


class DgdrExecutorConfig(BaseModel):
    """Live retune through DGDR v1beta2 (``retune.executor: dgdr``).

    The planner cuts each window from the frontend request traces on a shared
    RWX claim, creates DGDR v1beta2 Requests that replay it, scores their
    Candidates and applies the winner to the frontends' routers.
    """

    model_config = ConfigDict(extra="forbid")

    phase_seconds: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Window phase: windows are [phase + k*interval, phase + (k+1)*interval) "
            "in epoch seconds, so they survive planner restarts."
        ),
    )
    claim_name: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional legacy claim name; when supplied it must match the Planner component's retune.traceStorage.claimName.",
    )
    mount_path: str = Field(
        default="/trace",
        min_length=1,
        description="Where the planner container mounts claim_name.",
    )
    segments_dir: str = Field(
        default="segments",
        min_length=1,
        description="Claim-relative directory of frontend trace segments: <segments_dir>/<dgd>/<pod>/.",
    )
    windows_dir: str = Field(
        default="windows",
        min_length=1,
        description=(
            "Claim-relative directory of window files: "
            "<windows_dir>/<dgd>/<window_end_ms>-<selection>.jsonl.gz, where "
            "<selection> is a digest of the window's start, end and cutoff."
        ),
    )
    model: str = Field(
        min_length=1,
        description="HF repo id the workers serve (worker --model); AISimulate resolves it.",
    )
    sku: str = Field(min_length=1, description="spec.hardware.gpu.sku of each Request.")
    engine: dict[str, Any] = Field(
        description=(
            "AISimulate public engine section with every leaf a scalar "
            "(mode, backend, backend_version, context_length, "
            "workers.<role>.parallelism.preset, scheduler, kv_cache). Replicas "
            "come from the DGD spec at each launch and must not be set here."
        ),
    )
    cut_budget_seconds: float = Field(
        default=900.0,
        gt=0,
        allow_inf_nan=False,
        description="Deadline of the subprocess that cuts a window file.",
    )
    job_startup_seconds: float = Field(
        default=300.0,
        ge=0,
        allow_inf_nan=False,
        description="Run Job start-up time reserved when deciding whether a shard can still finish.",
    )
    run: DgdrRunConfig = Field(default_factory=DgdrRunConfig)
    keep_requests: int = Field(
        default=5,
        ge=0,
        description="Windows whose terminal Requests are kept for audit.",
    )
    max_window_rows: int = Field(
        default=5_000_000,
        ge=1,
        description="A window with more requests fails (window_too_large).",
    )
    promote_last_advisory: bool = Field(
        default=False,
        description=(
            "When switching from advisory to active, apply the last advisory "
            "recommendation if it is recent and its fingerprint still matches."
        ),
    )
    lease_duration_seconds: float = Field(
        default=60.0,
        allow_inf_nan=False,
        # Not ge=: it would reject before _lease_fits_two_renewals explains.
        json_schema_extra={
            "minimum": live_retune_min_lease_seconds(LIVE_RETUNE_K8S_TIMEOUT_SECONDS)
        },
        description=(
            "Leadership Lease duration. Renewed every third of it, or sooner "
            "so that a renewal that uses its whole I/O budget ends before "
            "local leadership does (the duration minus the lease margin). "
            "At least 37 s: the 15 s lease margin plus two 11 s renewal I/O "
            "budgets, with the 5 s Kubernetes request timeout."
        ),
    )
    actuator_interval_seconds: float = Field(
        default=15.0,
        gt=0,
        allow_inf_nan=False,
        description="Period of the router actuator and reconciler rounds.",
    )

    @field_validator("lease_duration_seconds")
    @classmethod
    def _lease_fits_two_renewals(cls, value: float) -> float:
        timeout_s = LIVE_RETUNE_K8S_TIMEOUT_SECONDS
        minimum_s = live_retune_min_lease_seconds(timeout_s)
        if value < minimum_s:
            raise ValueError(
                "retune.dgdr.lease_duration_seconds must be at least the lease "
                "margin + 2 x the I/O budget of one renewal "
                f"({live_retune_lease_margin_seconds(timeout_s):g}s + 2 x "
                f"{live_retune_io_timeout_seconds(timeout_s):g}s = {minimum_s:g}s "
                f"with the {timeout_s:g}s Kubernetes request timeout)"
            )
        return value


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


class RetuneConfig(BaseModel):
    """Periodic replay-based retune of router and planner runtime parameters.

    Every ``interval_seconds`` the planner replays the previous window of
    recorded traffic against a grid of candidate parameters and applies the
    best point by ``objective`` (SLA goodput per GPU by default; see
    ``retune.sweep.score_summary``). ``router`` and ``planner`` are search
    domains in the AISimulate recommendation syntax of the Dynamo router and
    planner adapters (``RouterRetuneConfig``, ``PlannerRetuneConfig``), stored
    as written; ``retune.domains`` expands them into a grid keyed by live
    names. Either may be the literal ``"default"``; ``None`` searches nothing.
    Under ``PlannerConfig.advisory`` a decision that would apply is recorded
    as ``advisory`` and nothing is applied.
    """

    model_config = ConfigDict(extra="forbid")

    interval_seconds: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Window length and decision cadence. Must be a multiple of "
            "scheduling.scale_interval_seconds."
        ),
    )
    grace_seconds: float = Field(
        default=60.0,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Delay after a window ends before its sweep launches; must cover "
            "p99 request latency plus the trace flush interval."
        ),
    )
    history_seconds: Optional[float] = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Trace history before each window used to warm planner predictors. "
            "None resolves to the minimum the planner's predictors need "
            "(0 when throughput scaling is off)."
        ),
    )
    decision_latency_seconds: (
        Annotated[float, Field(ge=0, allow_inf_nan=False)] | Literal["measured"]
    ) = Field(
        default=0.0,
        description=(
            "Delay from sweep launch to decision. A number is a fixed delay; "
            "'measured' is the sweep's own wall-clock time (at most "
            "timeout_seconds) times decision_latency_scale. The floor is one "
            "planner tick."
        ),
    )
    decision_latency_scale: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Multiplier on the measured sweep time. A value other than 1 "
            "requires decision_latency_seconds: measured; above 1 it also "
            "needs timeout_seconds <= interval_seconds / scale."
        ),
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Wall-clock sweep deadline after which sweep workers are killed. "
            "None means interval_seconds."
        ),
    )
    objective: RetuneObjective = Field(
        default="GoodputPerGPU",
        description=(
            "Metric each candidate is scored on, named as DGDR v1beta2 "
            "objective.metric. TTFT and E2ELatency (mean, ms) are minimized; "
            "the others are maximized. With load or throughput scaling, only "
            "GoodputPerGPU and ThroughputPerGPU are accepted."
        ),
    )
    sla_ttft_ms: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "TTFT SLA of the Goodput and GoodputPerGPU objectives. None uses "
            "the planner's ttft_ms."
        ),
    )
    sla_itl_ms: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "ITL SLA of the Goodput and GoodputPerGPU objectives. None uses "
            "the planner's itl_ms."
        ),
    )
    min_improvement_percentage: float = Field(
        default=3.0,
        ge=0,
        lt=100,
        allow_inf_nan=False,
        description=(
            "Apply a candidate only if it beats the current point's score on "
            "the same window by more than this percentage of that score: "
            "higher for a maximized objective, lower for TTFT and E2ELatency."
        ),
    )
    max_candidates: int = Field(
        default=512,
        ge=1,
        description="Upper bound on the expanded grid size.",
    )
    max_parallel: int = Field(
        default=2,
        ge=1,
        description="Number of sweep worker processes.",
    )
    router: Literal["default"] | dict[str, Any] | None = Field(
        default=None,
        description=(
            "Router search domain in the AISimulate recommend syntax: public "
            "knobs overlap_score_credit, prefill_load_scale and temperature, "
            "plus the retune extension knobs, each a scalar, {choices: [...]} "
            "or {range: {min, max, step}}. An omitted AISimulate knob searches "
            "its AISimulate default domain; a scalar pins it. 'default' is the "
            "AISimulate default domain; null does not search the router."
        ),
    )
    executor: Literal["local", "dgdr"] = Field(
        default="local",
        description=(
            "Where sweeps run: local worker processes (replay) or DGDR v1beta2 "
            "Requests (live; requires dgdr)."
        ),
    )
    dgdr: DgdrExecutorConfig | None = Field(
        default=None,
        description="Live DGDR executor settings; required iff executor is dgdr.",
    )
    planner: Literal["default"] | dict[str, Any] | None = Field(
        default=None,
        description=(
            "Planner search domain in the AISimulate recommend syntax, limited "
            "to what a running planner can change: the load_sensitivity and "
            "load_predictor groups and the runtime knobs. 'default' searches "
            "the applicable AISimulate default domain; null does not search "
            "the planner. ttft_ms and itl_ms are never searched."
        ),
    )

    @field_validator("router", "planner")
    @classmethod
    def _validate_domain_syntax(
        cls, value: Literal["default"] | dict[str, Any] | None, info: ValidationInfo
    ) -> Literal["default"] | dict[str, Any] | None:
        """Parse a section with its adapter schema; store it as written.

        Catches what needs no planner context: syntax, unknown and live names
        (with the public name to use), and knobs fixed at startup.
        """

        if value is None or value == "default":
            return value
        section = info.field_name
        if not value:
            raise ValueError(
                f"retune.{section} is empty; write 'default' to search the "
                f"default domain, or remove it to keep every {section} "
                "parameter unchanged"
            )
        # Imported on use: the adapter schemas import AISimulate and this
        # module.
        from dynamo.planner.retune.domains import parse_retune_section

        parse_retune_section(section, value)  # type: ignore[call-overload]
        return value

    @model_validator(mode="after")
    def _validate_executor(self) -> "RetuneConfig":
        if (self.executor == "dgdr") != (self.dgdr is not None):
            raise ValueError("retune.dgdr is required iff retune.executor is 'dgdr'")
        return self

    @model_validator(mode="after")
    def _validate_timing(self) -> "RetuneConfig":
        timeout = self.effective_timeout_seconds
        if self.decision_latency_seconds == "measured":
            # A measured latency is at most timeout * scale; keep it within
            # the window so a decision lands before the next launch.
            if not (
                timeout <= self.interval_seconds
                and self.decision_latency_scale * timeout <= self.interval_seconds
            ):
                raise ValueError(
                    "retune with decision_latency_seconds: measured requires "
                    "timeout_seconds <= interval_seconds and "
                    "decision_latency_scale * timeout_seconds <= interval_seconds "
                    "(timeout_seconds defaults to interval_seconds); got "
                    f"timeout_seconds={timeout}, decision_latency_scale * "
                    f"timeout_seconds={self.decision_latency_scale * timeout}, "
                    f"interval_seconds={self.interval_seconds}"
                )
            return self
        if self.decision_latency_scale != 1.0:
            raise ValueError(
                "decision_latency_scale other than 1.0 requires "
                "decision_latency_seconds: measured"
            )
        if not (self.decision_latency_seconds <= timeout <= self.interval_seconds):
            raise ValueError(
                "retune requires decision_latency_seconds <= timeout_seconds "
                "<= interval_seconds (timeout_seconds defaults to "
                f"interval_seconds); got {self.decision_latency_seconds}, "
                f"{timeout}, {self.interval_seconds}"
            )
        return self

    @property
    def effective_timeout_seconds(self) -> float:
        """Sweep deadline, defaulting to ``interval_seconds``."""

        if self.timeout_seconds is None:
            return self.interval_seconds
        return self.timeout_seconds

    def scoring_sla(self, ttft_ms: float, itl_ms: float) -> tuple[float, float]:
        """Return the scoring ``(ttft_ms, itl_ms)``; unset values use the planner's.

        Only the Goodput objectives score against it.
        """

        return (
            ttft_ms if self.sla_ttft_ms is None else self.sla_ttft_ms,
            itl_ms if self.sla_itl_ms is None else self.sla_itl_ms,
        )


class BurstSignalsConfig(BaseModel):
    """How the burst-scaling options read the frontend's Prometheus series.

    The options under ``burst_scaling`` use the request counters and the TTFT,
    ITL, input-length and output-length histograms of the frontend, sampled
    once per scrape. Every window they use is a whole number of scrapes.
    """

    model_config = ConfigDict(extra="forbid")

    scrape_interval_seconds: float = Field(
        default=5.0,
        gt=0.0,
        description=(
            "Scrape interval of the frontend metrics in Prometheus. Every "
            "burst-scaling window must be a multiple of it."
        ),
    )
    lag_scrapes: int = Field(
        default=1,
        ge=1,
        description=(
            "The newest sample used is this many scrape intervals old, so "
            "that a sample is read only once Prometheus has ingested it. "
            "Replay delays the emulated series by the same amount."
        ),
    )
    max_staleness_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description=(
            "Live only. When Prometheus has returned nothing newer than "
            "this, the burst-scaling options stand down (the planner "
            "decides as it does without them) until samples arrive again. "
            "Also how long the series wait for a frontend that Prometheus "
            "fails to scrape before they go on without it."
        ),
    )
    backfill_seconds: float = Field(
        default=600.0,
        ge=0.0,
        description=(
            "Live only. History read from Prometheus when the planner "
            "starts, so that the rolling windows are filled from the "
            "first tick."
        ),
    )
    replay_telemetry_interval_ms: float = Field(
        default=100.0,
        gt=0.0,
        description=(
            "Replay only. Sampling interval of the replay telemetry that "
            "emulates the frontend histograms. Requests completed in one "
            "interval enter the input-length histogram at their mean "
            "length, so use a small value for traces with mixed lengths."
        ),
    )


class BurstThroughputConfig(BaseModel):
    """Burst-scaling options of the throughput loop. All off by default."""

    model_config = ConfigDict(extra="forbid")

    peak_demand: bool = Field(
        default=False,
        description=(
            "Size the throughput loop for the peak of the recent arrival "
            "rate instead of the predicted mean alone: demand = "
            "max(predicted demand, the peak_demand_quantile of the rolling "
            "peak_demand_window_seconds arrival rate over the last "
            "peak_demand_history_seconds)."
        ),
    )
    peak_demand_window_seconds: float = Field(
        default=10.0,
        gt=0.0,
        description=(
            "Window of the rolling arrival rate of peak_demand. Shorter "
            "windows follow bursts more closely and provision more."
        ),
    )
    peak_demand_history_seconds: float = Field(
        default=180.0,
        gt=0.0,
        description="How far back peak_demand looks for the peak.",
    )
    peak_demand_quantile: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Quantile of the rolling rate peak_demand uses (1.0 = max).",
    )

    sla_feedback: bool = Field(
        default=False,
        description=(
            "Calibrate the throughput loop's target utilization from the "
            "SLA misses the frontend observed. Each throughput interval: "
            "lower the utilization by sla_feedback_decrease when the TTFT "
            "miss share is above sla_feedback_miss_high or the mean ITL is "
            "above the SLA; raise it by sla_feedback_increase after "
            "sla_feedback_good_intervals intervals below "
            "sla_feedback_miss_low. Starts from "
            "throughput_target_utilization."
        ),
    )
    sla_feedback_min_utilization: float = Field(default=0.5, gt=0.0, le=1.0)
    sla_feedback_max_utilization: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.5,
        description=(
            "Upper bound of the calibrated utilization. None = "
            "throughput_target_utilization, so the feedback only ever adds "
            "capacity to the configured sizing."
        ),
    )
    sla_feedback_miss_high: float = Field(default=0.05, ge=0.0, le=1.0)
    sla_feedback_miss_low: float = Field(default=0.01, ge=0.0, le=1.0)
    sla_feedback_decrease: float = Field(
        default=0.07,
        ge=0.0,
        lt=1.0,
        description="Relative decrease of the utilization on an SLA miss.",
    )
    sla_feedback_increase: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="Absolute increase of the utilization once the SLA holds.",
    )
    sla_feedback_good_intervals: int = Field(default=2, ge=1)
    sla_feedback_min_requests: int = Field(
        default=50,
        ge=1,
        description="Requests the window must hold for its miss share to count.",
    )
    sla_feedback_itl: bool = Field(
        default=True,
        description=(
            "Also treat a window mean ITL above "
            "sla_feedback_itl_threshold * itl_ms as a miss."
        ),
    )
    sla_feedback_itl_threshold: float = Field(default=1.0, gt=0.0)
    sla_feedback_itl_margin: float = Field(
        default=0.9,
        gt=0.0,
        le=1.0,
        description=(
            "The utilization is raised only while the mean ITL is below "
            "this fraction of the ITL threshold."
        ),
    )
    sla_feedback_guard_scale_up: bool = Field(
        default=True,
        description=(
            "Do not lower the utilization for misses of an interval in "
            "which replicas were still starting."
        ),
    )
    sla_feedback_window_seconds: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Window of the miss share. None = the throughput interval.",
    )
    sla_feedback_hold_seconds: float = Field(
        default=1800.0,
        ge=0.0,
        description="After a decrease the utilization is not raised for this long.",
    )
    sla_feedback_feasibility: bool = Field(
        default=True,
        description=(
            "Do not count TTFT misses that no fleet size can fix: see "
            "burst_scaling.load.observed_latency_feasibility."
        ),
    )
    sla_feedback_feasibility_threshold: float = Field(default=1.0, gt=0.0)

    @property
    def enabled(self) -> bool:
        return self.peak_demand or self.sla_feedback

    @model_validator(mode="after")
    def _validate(self) -> "BurstThroughputConfig":
        if self.sla_feedback_miss_low > self.sla_feedback_miss_high:
            raise ValueError("sla_feedback_miss_low must be <= sla_feedback_miss_high")
        if (
            self.sla_feedback_max_utilization is not None
            and self.sla_feedback_max_utilization < self.sla_feedback_min_utilization
        ):
            raise ValueError(
                "sla_feedback_max_utilization must be >= sla_feedback_min_utilization"
            )
        return self


class BurstLoadConfig(BaseModel):
    """Burst-scaling options of the load loop (``optimization_target: sla``).
    All off by default."""

    model_config = ConfigDict(extra="forbid")

    scale_down_floor: bool = Field(
        default=False,
        description=(
            "Refuse a scale-down from n to n-1 replicas unless n-1 replicas "
            "still serve the peak of the recent arrival rate: the "
            "scale_down_floor_quantile of the rolling "
            "scale_down_floor_window_seconds rate over the last "
            "scale_down_floor_history_seconds."
        ),
    )
    scale_down_floor_window_seconds: float = Field(default=10.0, gt=0.0)
    scale_down_floor_history_seconds: float = Field(default=300.0, gt=0.0)
    scale_down_floor_quantile: float = Field(default=1.0, ge=0.0, le=1.0)

    sizing_utilization: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.5,
        description=(
            "Share of the perf model's per-replica capacity that "
            "scale_down_floor counts on. None = "
            "throughput_target_utilization (or the value sla_feedback "
            "calibrated)."
        ),
    )
    request_shape_window_seconds: float = Field(
        default=60.0,
        gt=0.0,
        description=(
            "Window of the mean input and output length used for the "
            "perf-model capacity queries of the load-loop options."
        ),
    )

    observed_latency: bool = Field(
        default=False,
        description=(
            "Also scale up when the latency the frontend observed breaks "
            "the SLA, whatever the engines' own estimates say: the share "
            "of requests with a TTFT above the SLA over "
            "observed_latency_window_seconds exceeds "
            "observed_latency_ttft_miss_share, or the mean ITL exceeds "
            "observed_latency_itl_threshold * itl_ms."
        ),
    )
    observed_latency_window_seconds: float = Field(default=20.0, gt=0.0)
    observed_latency_min_requests: int = Field(
        default=20,
        ge=1,
        description=(
            "Requests the window must hold for the TTFT trigger to fire. "
            "The ITL trigger has no request minimum."
        ),
    )
    observed_latency_ttft_miss_share: float = Field(default=0.10, ge=0.0, le=1.0)
    observed_latency_itl_threshold: float = Field(default=1.1, gt=0.0)
    observed_latency_settle: bool = Field(
        default=True,
        description=(
            "Ignore the observed latency until the window it reads starts "
            "after the pool's ready replica count last changed."
        ),
    )
    observed_latency_feasibility: bool = Field(
        default=True,
        description=(
            "Do not scale for TTFT misses that no fleet size can fix. The "
            "perf model gives the prefill time of a request on an idle "
            "engine, the lowest TTFT it can get. Requests long enough for "
            "that to reach observed_latency_feasibility_threshold * "
            "ttft_ms are not counted as misses; when the mean input length "
            "is that long, misses are counted against idle prefill time + "
            "ttft_ms instead, so a growing queue still scales the pool."
        ),
    )
    observed_latency_feasibility_threshold: float = Field(default=1.0, gt=0.0)
    observed_latency_min_utilization: Optional[float] = Field(
        default=0.5,
        gt=0.0,
        le=1.5,
        description=(
            "Upper bound of an observed-latency scale-up: the pool is not "
            "taken above ceil(peak arrival rate / (per-replica capacity * "
            "this)). None = no bound."
        ),
    )

    learned_capacity: bool = Field(
        default=True,
        description=(
            "With observed_latency. When the observed latency triggers a "
            "scale-up at n ready replicas, remember learned_capacity_margin "
            "* (peak arrival rate of the last "
            "learned_capacity_window_seconds) / n as a per-replica rate "
            "the pool could not serve within the SLA. For "
            "learned_capacity_hold_seconds, scale_down_floor counts on "
            "no more than that per replica, so "
            "the pool is not shrunk back to the size that broke the SLA. "
            "A lower rate learnt earlier stands until its own hold ends."
        ),
    )
    learned_capacity_margin: float = Field(default=0.95, gt=0.0, le=1.0)
    learned_capacity_window_seconds: float = Field(default=60.0, gt=0.0)
    learned_capacity_hold_seconds: float = Field(default=1800.0, ge=0.0)

    effect_check: bool = Field(
        default=True,
        description=(
            "With observed_latency. Once the replicas of an emitted "
            "observed-latency scale-up serve, the excess over the trigger "
            "threshold must have dropped by effect_check_gain (relative), "
            "unless the arrival rate rose by more than "
            "effect_check_rate_tolerance. After effect_check_strikes "
            "scale-ups in a row without effect the trigger is disabled "
            "for effect_check_hold_seconds and a warning is logged."
        ),
    )
    effect_check_gain: float = Field(default=0.25, ge=0.0, le=1.0)
    effect_check_rate_tolerance: float = Field(default=0.10, ge=0.0)
    effect_check_strikes: int = Field(default=2, ge=1)
    effect_check_hold_seconds: float = Field(default=1800.0, ge=0.0)

    @property
    def enabled(self) -> bool:
        return self.scale_down_floor or self.observed_latency


class BurstScalingConfig(BaseModel):
    """Opt-in scaling options for bursty arrivals. Everything is off by
    default, and with everything off the planner decides exactly as before.

    The throughput loop sizes for the mean arrival rate of its interval and
    the load loop reacts to the latest engine snapshot; neither sees a burst
    shorter than its interval. These options add the request counters and
    latency histograms of the frontend (as scraped by Prometheus) as a
    second source of evidence for both loops.
    """

    model_config = ConfigDict(extra="forbid")

    signals: BurstSignalsConfig = Field(default_factory=BurstSignalsConfig)
    throughput: BurstThroughputConfig = Field(default_factory=BurstThroughputConfig)
    load: BurstLoadConfig = Field(default_factory=BurstLoadConfig)

    @property
    def enabled(self) -> bool:
        """False when the planner must decide exactly as without this
        block; nothing then reads the frontend series."""
        return self.throughput.enabled or self.load.enabled

    @model_validator(mode="after")
    def _validate_windows(self) -> "BurstScalingConfig":
        """A window is evaluated over whole scrapes: a rate needs two
        samples, a histogram share three."""
        if not self.enabled:
            return self
        step = self.signals.scrape_interval_seconds
        thpt, load = self.throughput, self.load

        def need(section: str, name: str, min_scrapes: int) -> None:
            value = getattr(getattr(self, section), name)
            ratio = value / step
            if abs(ratio - round(ratio)) > 1e-9 or ratio < min_scrapes - 1e-9:
                raise ValueError(
                    f"burst_scaling.{section}.{name}={value!r} must be a "
                    f"multiple of the {step:g} s scrape interval and at least "
                    f"{min_scrapes} scrape(s)"
                )

        if thpt.peak_demand:
            need("throughput", "peak_demand_window_seconds", 2)
            need("throughput", "peak_demand_history_seconds", 1)
        if thpt.sla_feedback and thpt.sla_feedback_window_seconds is not None:
            need("throughput", "sla_feedback_window_seconds", 3)
        if load.scale_down_floor or load.observed_latency:
            need("load", "scale_down_floor_window_seconds", 2)
            need("load", "scale_down_floor_history_seconds", 1)
        if load.observed_latency:
            need("load", "observed_latency_window_seconds", 3)
            need("load", "learned_capacity_window_seconds", 1)
        if load.enabled:
            need("load", "request_shape_window_seconds", 3)
        return self


class MpcScalingConfig(BaseModel):
    """Opt-in model predictive control of the fleet (Dynamo-MPC). Off by
    default.

    One policy decides both pools: at every step it forecasts the arrival
    rate, predicts TTFT and ITL of the candidate fleets with a performance
    model of the engines (``ais_perf_model``) over a horizon that covers the
    cold-start delay, and takes the fleet with the most requests within
    ``ttft_ms`` and ``itl_ms`` per GPU-second. It replaces the load and
    throughput loops and learns from the outcomes of completed requests.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    feedback: Literal["frontend", "telemetry"] = Field(
        default="frontend",
        description=(
            "Where the outcomes of completed requests come from. 'frontend': "
            "the frontend's Prometheus series, which a live planner reads and "
            "replay emulates. 'telemetry': the per-request completion feedback "
            "of replay telemetry; replay only."
        ),
    )
    adjustment_interval_seconds: int = Field(
        default=5,
        gt=0,
        description="Seconds between decisions; a multiple of scale_interval_seconds.",
    )
    cold_start_seconds: float = Field(
        default=30.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Time a new worker takes to serve; the plan covers it.",
    )
    max_replicas: int = Field(
        default=16, ge=1, description="Most workers of one pool the policy plans."
    )
    rho_scale: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Multiplies the efficiency weight: above one gives up more requests "
            "within the objectives for a GPU-second, below one fewer."
        ),
    )
    patience: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Scales what a removal must have saved before a worker is removed."
        ),
    )
    target_margin: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "When set, take the smallest fleet whose predicted latency stays "
            "within this multiple of the objectives, or the closest one."
        ),
    )
    burst_sigma: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Standard deviations of arrivals in one interval that count as "
            "the start of a burst; 0 leaves early burst detection off."
        ),
    )
    scale_up: bool = Field(default=True, description="Allow the fleet to grow.")
    scale_down: bool = Field(default=True, description="Allow the fleet to shrink.")
    short_output_itl: Literal["skip", "fail"] = Field(
        default="skip",
        description=(
            "With feedback 'telemetry': whether a request of one output "
            "token, which has no ITL, is waived or counted as missing the ITL "
            "objective. The frontend's series cannot tell such a request "
            "apart, so 'fail' is refused with feedback 'frontend'."
        ),
    )

    @model_validator(mode="after")
    def _validate_feedback(self) -> "MpcScalingConfig":
        _refuse_unobservable_short_outputs(self, "mpc_scaling")
        return self


def _refuse_unobservable_short_outputs(block: Any, name: str) -> None:
    if block.feedback == "frontend" and block.short_output_itl == "fail":
        raise ValueError(
            f"{name}.short_output_itl 'fail' needs feedback 'telemetry': the "
            "frontend's series cannot tell a request of one output token apart"
        )


class AgentScalingConfig(BaseModel):
    """Opt-in scaling by a decision model (Dynamo-Agent). Off by default.

    At every step the admissible fleets and the measured outcomes go to a
    decision model behind ``base_url``; its choice is validated and applied
    only at or above ``min_confidence``. It replaces the load and throughput
    loops. The model sees no forecast and no other policy's recommendation.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    feedback: Literal["frontend", "telemetry"] = Field(
        default="frontend",
        description=(
            "Where the outcomes of completed requests come from. 'frontend': "
            "the frontend's Prometheus series, which a live planner reads and "
            "replay emulates. 'telemetry': the per-request completion feedback "
            "of replay telemetry; replay only."
        ),
    )
    base_url: Optional[str] = Field(
        default=None,
        description="Origin of the decision endpoint, e.g. http://127.0.0.1:8000.",
    )
    model: Optional[str] = Field(
        default=None, description="Name of the decision model the endpoint serves."
    )
    api_key_env: Optional[str] = Field(
        default=None,
        description=(
            "Environment variable that holds the endpoint's bearer token; "
            "only sent over https or to loopback."
        ),
    )
    adjustment_interval_seconds: int = Field(
        default=15,
        gt=0,
        description="Seconds between decisions; a multiple of scale_interval_seconds.",
    )
    cold_start_seconds: float = Field(
        default=30.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Time a new worker takes to serve; told to the model.",
    )
    max_replicas: int = Field(
        default=16, ge=1, description="Most workers of one pool the model may choose."
    )
    step: int = Field(
        default=1, ge=1, description="Most workers a pool changes by in one decision."
    )
    timeout_seconds: float = Field(
        default=4.0,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Time allowed for one decision. Must be shorter than "
            "plugin_registration.transport.request_timeout_seconds and "
            "scheduling.tick_max_duration_seconds, which bound the plugin "
            "call that makes it."
        ),
    )
    min_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="A choice below this confidence leaves the fleet as it is.",
    )
    history_ticks: int = Field(
        default=4, ge=1, description="Earlier decisions the model is shown."
    )
    decision_log: Optional[str] = Field(
        default=None,
        description="File that receives one JSON row per decision.",
    )
    short_output_itl: Literal["skip", "fail"] = Field(
        default="skip",
        description=(
            "With feedback 'telemetry': whether a request of one output "
            "token, which has no ITL, is waived or counted as missing the ITL "
            "objective. The frontend's series cannot tell such a request "
            "apart, so 'fail' is refused with feedback 'frontend'."
        ),
    )

    @model_validator(mode="after")
    def _validate_endpoint(self) -> "AgentScalingConfig":
        _refuse_unobservable_short_outputs(self, "agent_scaling")
        if not self.enabled:
            return self
        if not self.base_url or not self.model or not self.model.strip():
            raise ValueError("agent_scaling.enabled requires base_url and model")
        decision_endpoint_origin(self.base_url, self.api_key_env)
        return self


# Validation context key. True when the caller adds the perf model of the
# replayed engines after validation, as the AISimulate replay runner does for
# ``mpc_scaling``: ``ais_perf_model`` may then be unset.
AIS_PERF_MODEL_FROM_ENGINE = "ais_perf_model_from_engine"


def _enabled(value: Any) -> bool:
    """Whether a raw ``enabled`` value validates to true."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on", "y", "t")
    return value is True or value == 1


@lru_cache(maxsize=None)
def _strict_field_adapter(name: str) -> TypeAdapter[Any]:
    """Validate one value exactly as strict runtime reconfiguration would."""

    field = PlannerConfig.model_fields[name]
    if not field.metadata:
        return TypeAdapter(field.annotation)
    return TypeAdapter(Annotated[(field.annotation, *field.metadata)])


class PlannerConfig(BaseModel):
    """Pydantic configuration for the Dynamo Planner.

    Defines the JSON/YAML config consumed by ``python -m dynamo.planner``.
    Defaults are sourced from SLAPlannerDefaults.
    """

    pre_deployment_sweeping_mode: Optional[PlannerPreDeploymentSweepMode] = Field(
        default=PlannerPreDeploymentSweepMode.Rapid,
        description=(
            "Controls optional pre-deployment perf-model bootstrap data. "
            '"none" skips bootstrap data, "rapid" uses AI Configurator to '
            'simulate engine performance, and "thorough" uses real GPUs to '
            "measure engine performance (takes several hours)."
        ),
    )

    environment: Literal[
        "kubernetes", "virtual", "global-planner"
    ] = SLAPlannerDefaults.environment
    namespace: str = Field(
        default_factory=lambda: os.environ.get("DYN_NAMESPACE", "dynamo"),
        exclude=True,
    )
    backend: Literal["vllm", "sglang", "trtllm", "mocker"] = SLAPlannerDefaults.backend
    mode: Literal["disagg", "prefill", "decode", "agg"] = SLAPlannerDefaults.mode
    optimization_target: Literal["throughput", "latency", "load", "sla"] = Field(
        default="throughput",
        description=(
            "Scaling optimization target. "
            "'throughput' (default) and 'latency' use static thresholds on queue "
            "depth and KV cache utilization — no SLA targets or profiling needed. "
            "'load' uses user-defined prefill queue token and decode KV "
            "utilization thresholds. "
            "'sla' uses the AISimulate performance model to target specific "
            "ttft_ms/itl_ms values."
        ),
    )

    log_dir: Optional[str] = SLAPlannerDefaults.log_dir
    throughput_adjustment_interval_seconds: int = Field(
        default=SLAPlannerDefaults.throughput_adjustment_interval_seconds,
        validation_alias=AliasChoices(
            "throughput_adjustment_interval_seconds",
            "throughput_adjustment_interval",
        ),
    )
    max_throughput_scaling_replicas: int = Field(
        default=SLAPlannerDefaults.max_throughput_scaling_replicas,
        gt=0,
        description=(
            "Maximum replica-count change per component produced by one "
            "throughput-scaling observation. The same limit applies to scale-up "
            "and scale-down. Hard endpoint, GPU-budget, and power-budget recovery "
            "may override this limit."
        ),
    )
    throughput_require_eligible_capacity: bool = Field(
        default=SLAPlannerDefaults.throughput_require_eligible_capacity,
        description=(
            "Do not size a pool from a capacity estimate that misses the "
            "SLA (reason capacity_misses_sla). While it misses, the pool has "
            "no throughput lower bound, so load scaling may scale it down, "
            "and the other pool of a disaggregated deployment is still "
            "sized. An estimate at the SLA boundary can flip between ticks. "
            "When false (default) the estimate is used and a warning is "
            "logged."
        ),
    )
    throughput_target_utilization: float = Field(
        default=SLAPlannerDefaults.throughput_target_utilization,
        gt=0,
        le=2,
        description=(
            "Share of the per-worker capacity throughput sizing plans for: "
            "replicas = ceil(demand / (utilization * capacity)). Below 1 "
            "leaves headroom. Above 1 plans fewer replicas than the perf "
            "model asks for, for a model that underestimates the capacity. "
            "1.0 (default) sizes at the capacity."
        ),
    )
    throughput_mode: Literal["floor", "feedforward"] = Field(
        default=SLAPlannerDefaults.throughput_mode,
        description=(
            "How throughput scaling acts next to load scaling. 'floor' "
            "(default): the replica count sized on a throughput tick is a "
            "lower bound for load scaling. 'feedforward': that count is "
            "applied only when load scaling scales a pool up or the demand "
            "has risen, and an idle deployment steps down to it. Requires "
            "mode 'disagg' or 'agg', optimization_target 'sla', "
            "enable_throughput_scaling and enable_load_scaling."
        ),
    )
    max_gpu_budget: int = Field(default=SLAPlannerDefaults.max_gpu_budget, ge=-1)
    min_gpu_budget: int = Field(default=SLAPlannerDefaults.min_gpu_budget, ge=-1)
    """Per-DGD GPU floor enforced by the local planner. -1 disables (default).

    When set alongside ``max_gpu_budget`` with ``min == max``, the local
    planner pins the per-DGD total and only redistributes replicas between
    prefill and decode. Tolerance band:
    ``[min_gpu_budget - tolerance, max_gpu_budget + tolerance]`` where
    ``tolerance`` is the largest effective per-replica GPU cost among the
    pools being adjusted. It can exceed the inference-engine width when a
    replica contains independently allocated GPU sidecars. Integer worker
    steps from pools with different costs cannot always exactly cancel.

    This is per-DGD scope. The GlobalPlanner has a separate cluster-wide
    ``min_total_gpus`` flag for cross-DGD enforcement; the two are
    orthogonal and can both be set.
    """
    min_endpoint: int = Field(
        default=SLAPlannerDefaults.min_endpoint,
        ge=0,
        description=(
            "Minimum endpoints for aggregated mode. In disaggregated mode, this "
            "value applies to both prefill and decode unless a role-specific "
            "value is set. In prefill-only or decode-only mode, it supplies the "
            "active role when the corresponding role-specific value is unset. "
            "Must be nonnegative; 0 permits scale-to-zero."
        ),
    )
    prefill_min_endpoint: Optional[int] = Field(
        default=SLAPlannerDefaults.prefill_min_endpoint,
        ge=1,
        description=(
            "Minimum prefill endpoints in disagg and prefill modes. When set, "
            "replaces the prefill value supplied by min_endpoint."
        ),
    )
    decode_min_endpoint: Optional[int] = Field(
        default=SLAPlannerDefaults.decode_min_endpoint,
        ge=1,
        description=(
            "Minimum decode endpoints in disagg and decode modes. When set, "
            "replaces the decode value supplied by min_endpoint."
        ),
    )
    control_api_port: int = Field(
        default=SLAPlannerDefaults.control_api_port,
        ge=0,
        le=65535,
        description=(
            "Port for the localhost-only runtime endpoint and GPU-budget API. "
            "Set to 0 to disable the API."
        ),
    )

    enable_runtime_reconfiguration: bool = Field(
        default=False,
        description=(
            "Expose /engine/planner on DYN_SYSTEM_PORT. Restrict this management "
            "listener to trusted callers; no application authentication is added."
        ),
    )
    runtime_warmup_trace_dir: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Directory containing traces permitted for runtime predictor warmup. Required when using warmup_trace.",
    )

    decode_engine_num_gpu: Optional[int] = None
    prefill_engine_num_gpu: Optional[int] = None

    profile_results_dir: str = SLAPlannerDefaults.profile_results_dir

    aic_interpolation: Optional[AICInterpolationSpec] = Field(
        default=None,
        description=(
            "AIConfigurator interpolation spec populated by the profiler in "
            "rapid mode. When set, the planner runs the AIC sweep in-process "
            "at bootstrap and uses the resulting FPMs to seed the regression "
            "models (priority 2 between the get_perf_metrics endpoint and "
            "the legacy profile_results_dir file loader)."
        ),
    )
    ais_perf_model: Optional[AISPerfModelValue] = Field(
        default=None,
        description=(
            "AISimulate perf model of the workers the Planner scales: one perf "
            "model config (a mapping), or a list of configs with one "
            "worker_type each (prefill, decode or aggregated). A config holds "
            "AISimulate ForwardPassPerfModelConfig keys, or `from` to take "
            "them from a template file, a dataset or a state snapshot. The "
            "value is stored as written. A config without `from` is checked "
            "when the Planner config is loaded; a config with `from` is read "
            "and checked when the Planner first needs the model. The SDK owns "
            "estimator selection, tuning, and validation; new configs default "
            "to auto selection with fallback denied. The older mapping with "
            "`roles` and `dataset_profiles` is deprecated."
        ),
    )

    @field_validator("ais_perf_model", mode="before")
    @classmethod
    def read_ais_perf_model_form(cls, value: Any) -> Any:
        if value is None or isinstance(value, AISPerfModelSpec):
            return value
        if isinstance(value, str):
            raise ValueError(
                "ais_perf_model must be a perf model config (a mapping) or a list "
                "of configs, not a string; a file path is not read here"
            )
        if isinstance(value, Mapping):
            other_keys = value.keys() - _AIS_PERF_MODEL_OLD_KEYS
            if not other_keys:
                return AISPerfModelSpec.model_validate(value)
            config_keys = _ais_perf_model_config_keys()
            if _AIS_PERF_MODEL_OLD_KEYS & value.keys():
                if other_keys & config_keys:
                    raise ValueError(
                        "ais_perf_model mixes the old form (roles, dataset_profiles) "
                        f"with other keys ({', '.join(sorted(map(str, other_keys)))}); "
                        "write one form"
                    )
                # A misspelled key of the old form keeps that form's error.
                return AISPerfModelSpec.model_validate(value)
            if config_keys and not other_keys & config_keys:
                # No key of either form: the old form's error names each key.
                return AISPerfModelSpec.model_validate(value)
        elif isinstance(value, list):
            config_keys = _ais_perf_model_config_keys()
        else:
            return AISPerfModelSpec.model_validate(value)
        # Only the syntax and the names of the keys are checked here: no file
        # the value names is opened. The values of the configs the mode uses
        # are checked with the mode, in _validate_config.
        load_document(value)
        _reject_unknown_config_keys(value, config_keys)
        return deepcopy(value)

    @model_validator(mode="before")
    @classmethod
    def reject_retired_perf_model_config(cls, values):
        if isinstance(values, dict) and "aic_perf_model" in values:
            raise ValueError(
                f"aic_perf_model is no longer supported; use {AIS_PERF_MODEL_NEW_FORM}"
            )
        return values

    ttft_ms: float = Field(
        default=SLAPlannerDefaults.ttft_ms,
        validation_alias=AliasChoices("ttft_ms", "ttft"),
        gt=0,
        allow_inf_nan=False,
    )
    itl_ms: float = Field(
        default=SLAPlannerDefaults.itl_ms,
        validation_alias=AliasChoices("itl_ms", "itl"),
        gt=0,
        allow_inf_nan=False,
    )

    # Load predictor settings
    load_predictor: Literal[
        "constant", "arima", "prophet", "kalman"
    ] = SLAPlannerDefaults.load_predictor
    load_predictor_log1p: bool = SLAPlannerDefaults.load_predictor_log1p
    prophet_window_size: int = Field(
        default=SLAPlannerDefaults.prophet_window_size, gt=0
    )
    load_predictor_warmup_trace: Optional[str] = None

    # Kalman filter settings
    kalman_q_level: float = Field(
        default=SLAPlannerDefaults.kalman_q_level, ge=0, allow_inf_nan=False
    )
    kalman_q_trend: float = Field(
        default=SLAPlannerDefaults.kalman_q_trend, ge=0, allow_inf_nan=False
    )
    kalman_r: float = Field(
        default=SLAPlannerDefaults.kalman_r, ge=0, allow_inf_nan=False
    )
    kalman_min_points: int = Field(default=SLAPlannerDefaults.kalman_min_points, gt=0)

    # Prometheus settings
    metric_pulling_prometheus_endpoint: str = Field(
        default_factory=lambda: os.environ.get(
            "PROMETHEUS_ENDPOINT",
            "http://prometheus-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090",
        ),
        exclude=True,
    )
    metric_pulling_prometheus_token: Optional[str] = Field(
        default_factory=lambda: os.environ.get("PROMETHEUS_TOKEN"),
        exclude=True,
        description=(
            "Optional bearer token sent as `Authorization: Bearer <token>` on "
            "every PromQL request. Useful for hardened monitoring stacks "
            "(OpenShift thanos-querier, OAuth-proxied Prometheus). Token is "
            "read once at startup."
        ),
    )
    metric_pulling_prometheus_token_file: Optional[str] = Field(
        default_factory=lambda: os.environ.get("PROMETHEUS_TOKEN_FILE"),
        exclude=True,
        description=(
            "Optional path to a file containing a bearer token. When set, "
            "the token is re-read before every PromQL request so rotated "
            "tokens (Kubernetes projected ServiceAccount tokens, OpenShift "
            "OAuth SA tokens) are picked up without restarting the planner."
        ),
    )
    metric_pulling_prometheus_ssl_verify: bool = Field(
        default_factory=_prometheus_ssl_verify_default,
        exclude=True,
        description=(
            "Verify the upstream Prometheus TLS certificate. Default False "
            "preserves the previous PrometheusConnect(disable_ssl=True) "
            "behavior. Set True for hardened monitoring stacks; pair with "
            "an injected CA bundle if the upstream uses a private CA."
        ),
    )
    metric_pulling_prometheus_extra_query_params: Optional[Dict[str, str]] = Field(
        default_factory=lambda: (
            dict(
                parse_qsl(
                    os.environ.get("PROMETHEUS_EXTRA_QUERY_PARAMS", ""),
                    strict_parsing=True,
                )
            )
            or None
        ),
        exclude=True,
        description=(
            "Fixed key/value pairs appended as URL query parameters on every PromQL "
            "request. Set via PROMETHEUS_EXTRA_QUERY_PARAMS as a URL query string, "
            "e.g. `namespace=my-ns&tenant=foo`."
        ),
    )
    metric_pulling_prometheus_ca_bundle: Optional[str] = Field(
        default_factory=lambda: os.environ.get("PROMETHEUS_CA_BUNDLE"),
        exclude=True,
        validate_default=True,
        description=(
            "Path to a CA bundle for verifying the upstream Prometheus TLS certificate. "
            "Setting this field enables TLS verification against the given bundle, "
            "regardless of ssl_verify."
        ),
    )
    metric_pulling_prometheus_request_timeout_seconds: float = Field(
        default_factory=lambda: float(
            os.environ.get(
                "DYN_PLANNER_PROMETHEUS_REQUEST_TIMEOUT_SECONDS",
                SLAPlannerDefaults.metric_pulling_prometheus_request_timeout_seconds,
            )
        ),
        validate_default=True,
        gt=0,
        exclude=True,
        description=(
            "Connection and read inactivity timeout in seconds for each Prometheus "
            "API request. This is not a total wall-clock deadline: a response that "
            "continues delivering data can run longer. Failed requests are not "
            "retried within the same collection cycle."
        ),
    )

    @field_validator("metric_pulling_prometheus_ca_bundle", mode="after")
    @classmethod
    def _validate_ca_bundle_path(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not Path(v).is_file():
            raise ValueError(
                f"metric_pulling_prometheus_ca_bundle path does not exist or is not a file: {v!r}. "
                "Check that PROMETHEUS_CA_BUNDLE points to a valid CA bundle file."
            )
        return v

    metric_reporting_prometheus_port: int = Field(
        default_factory=lambda: int(os.environ.get("PLANNER_PROMETHEUS_PORT", 0))
    )
    throughput_metrics_source: Literal[
        "frontend", "router"
    ] = SLAPlannerDefaults.throughput_metrics_source

    model_name: Optional[str] = None

    # Global planner environment
    global_planner_namespace: Optional[str] = None
    global_planner_managed_allocation: bool = Field(
        default=False,
        description=(
            "Set when the Global Planner runs managed_allocation. Stable "
            "same-count recommendations are then published as demand, so a "
            "hold can cancel older retained demand."
        ),
    )

    # Scaling mode flags
    enable_throughput_scaling: bool = SLAPlannerDefaults.enable_throughput_scaling
    enable_load_scaling: bool = SLAPlannerDefaults.enable_load_scaling

    # Load-based scaling settings
    load_adjustment_interval_seconds: int = Field(
        default=SLAPlannerDefaults.load_adjustment_interval_seconds,
        gt=0,
        validation_alias=AliasChoices(
            "load_adjustment_interval_seconds", "load_adjustment_interval"
        ),
        description=(
            "Interval for perf-model tuning AND load-based "
            "scaling decisions. Even when only throughput-based scaling is enabled, "
            "live FPM observations are fed into the perf model at this interval to "
            "keep the performance model accurate. Must be shorter than "
            "throughput_adjustment_interval_seconds when both scaling modes are enabled."
        ),
    )
    max_num_fpm_samples: int = Field(
        default=SLAPlannerDefaults.max_num_fpm_samples, gt=0
    )
    fpm_sample_bucket_size: int = Field(
        default=SLAPlannerDefaults.fpm_sample_bucket_size, gt=0
    )
    load_scaling_down_sensitivity: int = Field(
        default=SLAPlannerDefaults.load_scaling_down_sensitivity, ge=0, le=100
    )
    prefill_scale_up_queue_tokens: Optional[int] = Field(
        default=SLAPlannerDefaults.prefill_scale_up_queue_tokens,
        ge=0,
        description=(
            "Prefill queue token count that triggers scale-up when "
            "optimization_target='load'."
        ),
    )
    prefill_scale_down_queue_tokens: Optional[int] = Field(
        default=SLAPlannerDefaults.prefill_scale_down_queue_tokens,
        ge=0,
        description=(
            "Prefill queue token count that allows scale-down when "
            "optimization_target='load'."
        ),
    )
    decode_scale_up_kv_rate: Optional[float] = Field(
        default=SLAPlannerDefaults.decode_scale_up_kv_rate,
        ge=0,
        le=100,
        validation_alias=AliasChoices("decode_scale_up_kv_rate"),
        description=(
            "Decode KV utilization percentage that triggers scale-up when "
            "optimization_target='load'. Accepts 0-100."
        ),
    )
    decode_scale_down_kv_rate: Optional[float] = Field(
        default=SLAPlannerDefaults.decode_scale_down_kv_rate,
        ge=0,
        le=100,
        description=(
            "Decode KV utilization percentage that allows scale-down when "
            "optimization_target='load'. Accepts 0-100."
        ),
    )
    load_min_observations: int = SLAPlannerDefaults.load_min_observations

    # --- Load-scaling gates (0 / None = off) and the aggregated ITL estimate ---
    load_agg_itl_estimate: Literal["worst_case", "expected"] = Field(
        default=SLAPlannerDefaults.load_agg_itl_estimate,
        description=(
            "Aggregated ITL estimate used by SLA load scaling. 'worst_case' "
            "(default) is the duration of a forward pass that carries a typical "
            "prefill. 'expected' estimates the mean inter-token latency as "
            "1 / ((1 - s) / T_decode_only + s / T_mixed), where s is the share "
            "of the decode passes sampled on recent load ticks (the last "
            "completed pass of each engine) that carried prefill. On average "
            "the estimate is at or below the mean inter-token latency, and "
            "closer to it as runs of passes with prefill get longer."
        ),
    )
    load_scale_cooldown_seconds: float = Field(
        default=SLAPlannerDefaults.load_scale_cooldown_seconds,
        ge=0,
        description=(
            "After a load-scaling change of a pool, hold further "
            "load-scaling changes of that pool (scale-ups included) for this "
            "many seconds. Each pool of a disaggregated deployment has its "
            "own cooldown. A raise to the throughput lower bound is not held "
            "by the cooldown and restarts it. 0 disables."
        ),
    )
    load_scale_down_min_completion_ratio: Optional[float] = Field(
        default=SLAPlannerDefaults.load_scale_down_min_completion_ratio,
        gt=0,
        le=1,
        description=(
            "Hold load-driven scale-downs while in-flight work is growing: "
            "over the last traffic window (one throughput adjustment "
            "interval, at least a minute) fewer requests completed than this "
            "fraction of the requests that arrived, with at least 20 "
            "arrivals. Idle pools are exempt. Needs request arrival and "
            "completion counts; without them the check never applies. None "
            "disables."
        ),
    )
    load_scale_down_spacing_request_factor: float = Field(
        default=SLAPlannerDefaults.load_scale_down_spacing_request_factor,
        ge=0,
        description=(
            "Minimum time between two load-driven scale-downs of the same "
            "pool, as a multiple of the observed mean request duration (at "
            "most 600 s). Idle pools are exempt. No spacing until a request "
            "duration has been observed. 0 disables."
        ),
    )
    load_scale_down_hold_share_ticks: float = Field(
        default=SLAPlannerDefaults.load_scale_down_hold_share_ticks,
        ge=0,
        le=100,
        description=(
            "A load-driven scale-down of a pool must be asked for on "
            "floor(k * G / g) consecutive load ticks, with k this value, G "
            "the GPUs of the ready fleet and g the GPUs of one replica of the "
            "pool: the smaller a replica's share of the fleet, the longer "
            "the hold. Idle pools are exempt. 0 disables."
        ),
    )

    speculative_nextn: int = Field(
        default=SLAPlannerDefaults.speculative_nextn,
        ge=0,
        description=(
            "Manual fallback speculative decoding depth. Worker MDC "
            "runtime_config.runtime_data.spec_decode.nextn takes precedence "
            "when present."
        ),
    )

    # Advisory mode: compute, log and report scaling decisions without
    # executing them, live and in planner-in-the-loop replay; retune records
    # a decision that would apply as advisory and applies nothing.
    advisory: bool = SLAPlannerDefaults.advisory

    # --- Power-aware budget (read-only caps; DGD-owned) ---
    #
    # Per-GPU caps are NOT configured here. They are authored on each worker
    # component's ``podTemplate.metadata.annotations``
    # (``dynamo.nvidia.com/gpu-power-limit``), applied to Pods by the operator,
    # and enforced by the Power Agent. The operator projects those caps into
    # component status; the Planner combines them with ``total_gpu_power_limit`` to project and clamp a
    # power budget. It never writes per-GPU caps. These inputs are
    # process-static; changing the total budget requires a Planner restart.
    enable_power_awareness: bool = Field(
        default=False,
        description=(
            "Enable power-aware budget projection and budget-gated replica "
            "scaling. Per-GPU caps are read from operator-projected DGD component "
            "status; this planner combines them with total_gpu_power_limit "
            "to publish power-budget gauges and clamp scale-up. Requires "
            "total_gpu_power_limit, environment='kubernetes', and "
            "mode in ('disagg', 'prefill', 'decode'). Not supported for "
            "mode='agg'."
        ),
    )
    total_gpu_power_limit: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Total GPU power budget in watts for this DGD. Required when "
            "enable_power_awareness=True; changing it requires a Planner "
            "restart. Recommended formula: "
            "(rack_capacity_W × headroom_factor) − non_gpu_overhead with "
            "headroom_factor ≈ 0.85–0.9. Used for the power-budget gauges and "
            "as the projected ceiling the final budget clamp holds scaling to — "
            "a bound on projected draw from the requested caps, not a proven "
            "hardware limit (see the Power Agent for effective enforcement)."
        ),
    )

    # Diagnostics report settings
    report_interval_hours: Optional[float] = Field(
        default=24.0,
        description=(
            "Generate an HTML diagnostics report every N hours (simulated time). "
            "Set to None to disable periodic report generation."
        ),
    )
    report_output_dir: str = Field(
        default="./planner_reports",
        description="Directory for HTML diagnostics reports.",
    )
    report_filename: Optional[str] = Field(
        default=None,
        description=(
            "Fixed filename for HTML diagnostics reports. "
            "When set, reports are written to report_output_dir/report_filename "
            "instead of the default timestamped name."
        ),
    )
    report_write_gzip_log: bool = Field(
        default=True,
        description=(
            "Write a compressed JSONL diagnostics log next to each HTML report. "
            "The gzip sidecar uses the same report basename with .log.jsonl.gz."
        ),
    )
    live_dashboard_port: int = Field(
        default=8080,
        description=(
            "Port for the live diagnostics dashboard HTTP server. "
            "Set to 0 to disable. When enabled, visit "
            "http://<host>:<port>/ to view a real-time Plotly report of "
            "accumulated snapshots."
        ),
    )

    scheduling: SchedulingConfig = Field(
        default_factory=SchedulingConfig,
        description=(
            "Plugin-pipeline scheduling config — see ``SchedulingConfig`` docstring."
        ),
    )

    batch_scheduling: BatchSchedulingConfig = Field(
        default_factory=BatchSchedulingConfig,
        description=(
            "Opt-in native batch scheduling for one Kubernetes aggregate pool."
        ),
    )

    plugin_registration: PluginRegistrationConfig = Field(
        default_factory=PluginRegistrationConfig,
        description=(
            "Plugin registry config — auth validators, transport, "
            "heartbeat, in-process plugins, admin RBAC. Default leaves "
            "``auth.trusted_sources`` empty, which falls back to "
            "``AllowUnauthenticatedAuth`` in the orchestrator (DEV ONLY — "
            "logs WARN on startup). Production: set "
            "``auth.trusted_sources=['static_secret']`` and populate "
            "``auth.static_secrets`` from a mounted ``Secret``. "
            "K8s SA / SPIFFE JWT support lands in a follow-up PR."
        ),
    )

    burst_scaling: BurstScalingConfig = Field(
        default_factory=BurstScalingConfig,
        description=(
            "Opt-in scaling options for bursty arrivals, driven by the "
            "frontend's request counters and latency histograms in "
            "Prometheus. All off by default — see ``BurstScalingConfig``."
        ),
    )

    mpc_scaling: MpcScalingConfig = Field(
        default_factory=MpcScalingConfig,
        description=(
            "Opt-in model predictive control of the fleet in place of the "
            "load and throughput loops. Off by default — see "
            "``MpcScalingConfig``."
        ),
    )

    agent_scaling: AgentScalingConfig = Field(
        default_factory=AgentScalingConfig,
        description=(
            "Opt-in scaling by a decision model in place of the load and "
            "throughput loops. Off by default — see ``AgentScalingConfig``."
        ),
    )

    retune: RetuneConfig | None = Field(
        default=None,
        description=(
            "Opt-in periodic replay-based retune of router and planner runtime "
            "parameters. executor 'local' runs in planner-in-the-loop replay; "
            "a live Kubernetes planner requires executor 'dgdr' "
            "(experimental). Setting both enable_load_scaling and "
            "enable_throughput_scaling explicitly to false with retune set "
            "runs retune-only with fixed replicas."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_unset_retune(self, handler: SerializerFunctionWrapHandler):
        # Keep serialized configs without retune (profiler output, replay
        # digests) identical to those written before the section existed.
        # No return annotation: pydantic then keeps the full field-level
        # serialization JSON schema instead of a generic object.
        data = handler(self)
        if self.retune is None:
            data.pop("retune", None)
        # Same for burst_scaling while it is left at its all-off default.
        if not self.burst_scaling.model_fields_set:
            data.pop("burst_scaling", None)
        for name in ("mpc_scaling", "agent_scaling"):
            if not getattr(self, name).model_fields_set:
                data.pop(name, None)
        return data

    @model_validator(mode="before")
    @classmethod
    def _default_scale_interval_from_builtin_intervals(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        scheduling = data.get("scheduling")
        if isinstance(scheduling, dict) and "scale_interval_seconds" in scheduling:
            return data
        if scheduling is not None and not isinstance(scheduling, dict):
            return data

        # A whole-fleet policy runs alone: its interval is the pipeline's.
        for name, default in (("mpc_scaling", 5), ("agent_scaling", 15)):
            policy = data.get(name)
            if isinstance(policy, BaseModel):
                policy = policy.model_dump()
            if isinstance(policy, dict) and _enabled(policy.get("enabled")):
                updated = dict(data)
                updated["scheduling"] = {
                    **(scheduling or {}),
                    "scale_interval_seconds": policy.get(
                        "adjustment_interval_seconds", default
                    ),
                }
                return updated

        load_interval = data.get(
            "load_adjustment_interval_seconds",
            data.get(
                "load_adjustment_interval",
                SLAPlannerDefaults.load_adjustment_interval_seconds,
            ),
        )
        if load_interval is None:
            return data
        raw_throughput_enabled = data.get(
            "enable_throughput_scaling",
            SLAPlannerDefaults.enable_throughput_scaling,
        )
        if isinstance(raw_throughput_enabled, str):
            throughput_enabled = raw_throughput_enabled.lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        else:
            throughput_enabled = bool(raw_throughput_enabled)
        optimization_target = data.get("optimization_target", "throughput")
        throughput_enabled = throughput_enabled and optimization_target == "sla"
        try:
            intervals = [float(load_interval)]
        except (TypeError, ValueError):
            return data
        if throughput_enabled:
            throughput_interval = data.get(
                "throughput_adjustment_interval_seconds",
                data.get(
                    "throughput_adjustment_interval",
                    SLAPlannerDefaults.throughput_adjustment_interval_seconds,
                ),
            )
            if throughput_interval is None:
                return data
            try:
                intervals.append(float(throughput_interval))
            except (TypeError, ValueError):
                return data

        updated = dict(data)
        updated_scheduling = dict(scheduling or {})
        updated_scheduling["scale_interval_seconds"] = _gcd_seconds(intervals)
        updated["scheduling"] = updated_scheduling
        return updated

    @model_validator(mode="after")
    def _validate_config(self, info: ValidationInfo) -> "PlannerConfig":
        if self.mode == "prefill" and self.decode_min_endpoint is not None:
            raise ValueError("decode_min_endpoint is not supported when mode='prefill'")
        if self.mode == "decode" and self.prefill_min_endpoint is not None:
            raise ValueError("prefill_min_endpoint is not supported when mode='decode'")
        if self.mode == "agg" and (
            self.prefill_min_endpoint is not None
            or self.decode_min_endpoint is not None
        ):
            raise ValueError(
                "prefill_min_endpoint and decode_min_endpoint are not supported "
                "when mode='agg'; use min_endpoint"
            )

        if self.burst_scaling.enabled:
            if self.optimization_target != "sla":
                # Any other target scales on static thresholds and never
                # reaches the options.
                raise ValueError("burst_scaling requires optimization_target='sla'")
            if self.throughput_metrics_source != "frontend":
                raise ValueError(
                    "burst_scaling reads the frontend's request counters and "
                    "latency histograms; it requires "
                    "throughput_metrics_source='frontend'"
                )
            feedback = self.burst_scaling.throughput
            if (
                feedback.sla_feedback
                and feedback.sla_feedback_max_utilization is None
                and feedback.sla_feedback_min_utilization
                > self.throughput_target_utilization
            ):
                # The upper bound defaults to throughput_target_utilization;
                # a lower bound above it would raise the utilization on a miss.
                raise ValueError(
                    "burst_scaling.throughput.sla_feedback_min_utilization="
                    f"{feedback.sla_feedback_min_utilization} must be <= "
                    "throughput_target_utilization="
                    f"{self.throughput_target_utilization} (or set "
                    "sla_feedback_max_utilization)"
                )

        if self.burst_scaling.enabled and self.retune is not None:
            # A retune sweep scores its candidates on replays of the planner;
            # the options have not been validated inside those replays, and
            # a live sweep's Runs do not receive them.
            raise ValueError("burst_scaling is not supported together with retune")

        if self.batch_scheduling.enabled:
            if self.environment != "kubernetes":
                raise ValueError(
                    "batch_scheduling.enabled=True requires environment='kubernetes'"
                )
            if self.mode != "agg":
                raise ValueError("batch_scheduling.enabled=True requires mode='agg'")

            pool = self.batch_scheduling.pool
            if pool is None:
                raise ValueError("batch_scheduling.enabled=True requires: pool")
            gateway = self.batch_scheduling.gateway
            if gateway is None:
                raise ValueError("batch_scheduling.enabled=True requires: gateway")
            metrics = self.batch_scheduling.metrics
            if metrics is None:
                raise ValueError("batch_scheduling.enabled=True requires: metrics")
            if not self.advisory:
                redis_config = self.batch_scheduling.redis
                if redis_config is None:
                    raise ValueError(
                        "batch_scheduling.enabled=True requires: redis unless "
                        "Planner advisory mode is enabled"
                    )
                if redis_config.url is None:
                    raise ValueError(
                        "non-advisory batch scheduling requires redis.url or "
                        "DYN_PLANNER_BATCH_REDIS_URL"
                    )
            if pool.max_replicas < self.effective_decode_min_endpoint:
                raise ValueError(
                    "batch_scheduling.pool.max_replicas must be >= the effective "
                    f"aggregate endpoint minimum ({self.effective_decode_min_endpoint})"
                )
            if self.advisory:
                minimum_lease_s = 0.0
            else:
                redis_config = self.batch_scheduling.redis
                if redis_config is None:
                    raise ValueError(
                        "non-advisory batch scheduling requires Redis timing config"
                    )
                observation_budget_s = max(
                    gateway.collection_timeout_seconds,
                    metrics.request_timeout_seconds,
                )
                redis_actuation_budget_s = 2.0 * (
                    redis_config.connect_timeout_seconds
                    + redis_config.socket_timeout_seconds
                )
                minimum_lease_s = (
                    observation_budget_s
                    + 2.0 * self.scheduling.tick_max_duration_seconds
                    + self.scheduling.scale_interval_seconds
                    + 2.0 * redis_actuation_budget_s
                )
            if (
                not self.advisory
                and pool.drain_lease_duration_seconds < minimum_lease_s
            ):
                raise ValueError(
                    "batch_scheduling.pool.drain_lease_duration_seconds must be "
                    "at least max(gateway collection timeout, metrics request "
                    "timeout) + 2 * tick maximum duration + scale cadence + "
                    "two bounded Redis applications (two attempts each) "
                    f"({minimum_lease_s}s)"
                )

        if self.report_interval_hours is not None:
            if (
                not math.isfinite(self.report_interval_hours)
                or self.report_interval_hours <= 0
            ):
                raise ValueError(
                    "report_interval_hours must be a positive finite number or None"
                )

        sqrt = math.isqrt(self.fpm_sample_bucket_size)
        if sqrt * sqrt != self.fpm_sample_bucket_size:
            raise ValueError(
                f"fpm_sample_bucket_size must be a perfect square, "
                f"got {self.fpm_sample_bucket_size}"
            )

        # Power-awareness validation. Per-GPU caps come from operator-projected
        # DGD component status, not this config, so the only required knob is
        # the total budget — and a Kubernetes connector to read the DGD.
        if self.enable_power_awareness:
            if self.total_gpu_power_limit is None:
                raise ValueError(
                    "total_gpu_power_limit is required when enable_power_awareness=True. "
                    "Recommended: (rack_capacity_W × headroom_factor) − non_gpu_overhead "
                    "with headroom_factor ≈ 0.85–0.9. Setting this incorrectly "
                    "could silently cap your cluster — there is no safe default."
                )
            if self.environment != "kubernetes":
                raise ValueError(
                    "enable_power_awareness=True requires environment='kubernetes'. "
                    "Per-GPU caps are read from DGD component status, which only "
                    "the Kubernetes connector resolves; virtual/replay and "
                    "global-planner modes have no DGD with authoritative caps."
                )
            if self.mode == "agg":
                raise ValueError(
                    "enable_power_awareness=True is not supported with mode='agg'. "
                    "The Kubernetes deployment-validation and GPU-count paths use the "
                    "typed decode role resolver, which does not follow the generic "
                    "type:worker fallback used by the power parser. Power awareness "
                    "is supported for mode='disagg', 'prefill', and 'decode'."
                )

        if self.environment == "global-planner" and not self.global_planner_namespace:
            raise ValueError(
                "global_planner_namespace is required when environment='global-planner'. "
                "Please specify the namespace where GlobalPlanner is running."
            )
        if (
            self.global_planner_managed_allocation
            and self.environment != "global-planner"
        ):
            raise ValueError(
                "global_planner_managed_allocation requires environment='global-planner'"
            )

        # A whole-fleet policy takes the place of the load and throughput
        # loops: it turns both off, and a config that sets either one to true
        # is refused.
        policy = self.fleet_policy()
        if policy is not None:
            if self.mpc_scaling.enabled and self.agent_scaling.enabled:
                raise ValueError("mpc_scaling and agent_scaling cannot both be enabled")
            if self.mode not in ("agg", "disagg"):
                raise ValueError(f"{policy} requires mode 'agg' or 'disagg'")
            if self.optimization_target != "sla":
                raise ValueError(
                    f"{policy} scales to ttft_ms and itl_ms; set "
                    "optimization_target='sla'"
                )
            for name in ("enable_load_scaling", "enable_throughput_scaling"):
                if name in self.model_fields_set and getattr(self, name):
                    raise ValueError(
                        f"{policy} replaces load and throughput scaling; "
                        f"{name} must be false"
                    )
            self.enable_load_scaling = False
            self.enable_throughput_scaling = False
            if self.retune is not None or self.burst_scaling.enabled:
                raise ValueError(
                    f"{policy} cannot be combined with retune or burst_scaling, "
                    "which tune the load and throughput loops"
                )
            settings = getattr(self, policy)
            interval = settings.adjustment_interval_seconds
            tick = self.scheduling.scale_interval_seconds
            ratio = interval / tick if math.isfinite(tick) and tick > 0 else 0.0
            if round(ratio) < 1 or abs(ratio - round(ratio)) > 1e-9:
                raise ValueError(
                    f"{policy}.adjustment_interval_seconds={interval} must be a "
                    f"multiple of scheduling.scale_interval_seconds={tick:g}"
                )
            if policy == "mpc_scaling":
                from_engine = (info.context or {}).get(AIS_PERF_MODEL_FROM_ENGINE)
                if self.ais_perf_model is None and not from_engine:
                    raise ValueError("mpc_scaling requires ais_perf_model")
                if (
                    isinstance(self.ais_perf_model, AISPerfModelSpec)
                    and self.ais_perf_model.dataset_profiles
                ):
                    raise ValueError(
                        "mpc_scaling reads ais_perf_model as perf model configs, "
                        "not as dataset_profiles"
                    )
            if policy == "agent_scaling":
                if self.max_gpu_budget <= 0:
                    raise ValueError("agent_scaling requires max_gpu_budget")
                # The plugin call that makes the decision is bounded twice.
                call = self.plugin_registration.transport.request_timeout_seconds
                deadline = min(call, self.scheduling.tick_max_duration_seconds)
                if settings.timeout_seconds >= deadline:
                    raise ValueError(
                        f"agent_scaling.timeout_seconds={settings.timeout_seconds:g} "
                        "must be shorter than plugin_registration.transport."
                        "request_timeout_seconds and scheduling."
                        f"tick_max_duration_seconds ({deadline:g})"
                    )
            if settings.feedback == "frontend":
                signals = self.burst_scaling.signals
                if signals.scrape_interval_seconds != 5.0:
                    raise ValueError(
                        f"{policy} reads one feedback sample per scrape of 5 s; "
                        "burst_scaling.signals.scrape_interval_seconds must be 5"
                    )
                if signals.lag_scrapes != 1:
                    # A sample is one lag old when it becomes readable and up
                    # to one scrape older when a tick reads it; the policies
                    # refuse feedback older than 10 s.
                    raise ValueError(
                        f"{policy} refuses feedback older than 10 s; "
                        "burst_scaling.signals.lag_scrapes must be 1"
                    )
            errors = self.fleet_policy_limit_errors(
                *self.active_min_endpoints(), self.max_gpu_budget
            )
            if errors:
                raise ValueError("; ".join(errors))

        # Retune-only mode needs both flags explicitly false, so a config that
        # relies on easy-mode forcing keeps autoscaling when retune is added.
        retune_only = (
            self.retune is not None
            and {"enable_load_scaling", "enable_throughput_scaling"}
            <= self.model_fields_set
            and not self.enable_load_scaling
            and not self.enable_throughput_scaling
        )

        # A retune-only planner never runs load scaling, so its thresholds
        # are not required.
        if self.optimization_target == "load" and not retune_only:
            if self.mode in ("disagg", "prefill"):
                if (
                    self.prefill_scale_up_queue_tokens is None
                    or self.prefill_scale_down_queue_tokens is None
                ):
                    raise ValueError(
                        "optimization_target='load' requires "
                        "prefill_scale_up_queue_tokens and "
                        "prefill_scale_down_queue_tokens for prefill scaling"
                    )
                if (
                    self.prefill_scale_up_queue_tokens
                    <= self.prefill_scale_down_queue_tokens
                ):
                    raise ValueError(
                        "prefill_scale_up_queue_tokens must be greater than "
                        "prefill_scale_down_queue_tokens"
                    )
            if self.mode in ("disagg", "decode", "agg"):
                if (
                    self.decode_scale_up_kv_rate is None
                    or self.decode_scale_down_kv_rate is None
                ):
                    raise ValueError(
                        "optimization_target='load' requires "
                        "decode_scale_up_kv_rate and decode_scale_down_kv_rate "
                        "for decode scaling"
                    )
                if self.decode_scale_up_kv_rate <= self.decode_scale_down_kv_rate:
                    raise ValueError(
                        "decode_scale_up_kv_rate must be greater than "
                        "decode_scale_down_kv_rate"
                    )

        # Easy mode: force load scaling on, throughput scaling off
        if self.optimization_target != "sla" and not retune_only:
            if self.optimization_target == "load" and self.enable_throughput_scaling:
                logger.warning(
                    "optimization_target='load' disables throughput-based scaling; "
                    "using reactive load-based scaling only"
                )
            self.enable_load_scaling = True
            self.enable_throughput_scaling = False
            if (
                self.ttft_ms != SLAPlannerDefaults.ttft_ms
                or self.itl_ms != SLAPlannerDefaults.itl_ms
            ):
                logger.warning(
                    "optimization_target=%s ignores ttft_ms/itl_ms values; "
                    "set optimization_target='sla' to use SLA-based scaling",
                    self.optimization_target,
                )

        # At least one scaling mode must be enabled, except in retune-only mode
        # and under a whole-fleet policy
        if (
            not self.enable_throughput_scaling
            and not self.enable_load_scaling
            and not retune_only
            and policy is None
        ):
            message = (
                "At least one scaling mode must be enabled "
                "(enable_throughput_scaling or enable_load_scaling)"
            )
            if self.retune is not None:
                message += (
                    "; retune-only mode requires both flags to be set "
                    "explicitly to false"
                )
            raise ValueError(message)

        if self.enable_throughput_scaling:
            if (
                self.pre_deployment_sweeping_mode is None
                or self.pre_deployment_sweeping_mode
                == PlannerPreDeploymentSweepMode.None_
            ):
                logger.warning(
                    "pre_deployment_sweeping_mode is 'none' or unset while "
                    "throughput scaling is enabled; the AISimulate performance model "
                    "will start from native AISimulate estimates when available or "
                    "from live FPM regression after enough observations."
                )
            if (
                self.pre_deployment_sweeping_mode == PlannerPreDeploymentSweepMode.Rapid
                and self.aic_interpolation is None
            ):
                logger.warning(
                    "pre_deployment_sweeping_mode='rapid' but aic_interpolation "
                    "is not set; planner will use ais_perf_model, live FPM "
                    "tuning, or profile_results_dir files if the "
                    "get_perf_metrics endpoint is unavailable."
                )

        if self.ais_perf_model is not None:
            required_roles = {
                "disagg": ("prefill", "decode"),
                "prefill": ("prefill",),
                "decode": ("decode",),
                "agg": ("aggregated",),
            }[self.mode]
            if isinstance(self.ais_perf_model, AISPerfModelSpec):
                for role in required_roles:
                    if (
                        role not in self.ais_perf_model.roles
                        and role not in self.ais_perf_model.dataset_profiles
                    ):
                        raise ValueError(
                            f"ais_perf_model.roles.{role} or dataset_profiles.{role} "
                            f"is required for mode={self.mode!r}"
                        )
            else:
                document = load_document(self.ais_perf_model)
                entries = {}
                for role in required_roles:
                    try:
                        entries[role] = document.select(role)
                    except ValueError as error:
                        written = ", ".join(document.worker_types)
                        raise ValueError(
                            f"ais_perf_model: mode={self.mode!r} needs an entry for "
                            f"worker type {role!r}; it has: "
                            f"{written or 'one config without worker_type'}"
                        ) from error
                # Imported here like the other AISimulate imports of this
                # module: operator schema generation runs without AISimulate.
                from aisim_core.data.fetch import DataFetchError

                for role, entry in entries.items():
                    if "from" in entry:
                        # Its source is read when the Planner first needs the
                        # model: the file need not exist where this runs.
                        continue
                    try:
                        ais_perf_model_role_config(role, entry)
                    # AISimulate reports perf data it cannot find as a
                    # RuntimeError, and data it cannot download as a
                    # DataFetchError.
                    except (
                        ValueError,
                        OSError,
                        RuntimeError,
                        DataFetchError,
                    ) as error:
                        raise ValueError(
                            f"ais_perf_model entry for {role}: {error}"
                        ) from error

        # With a whole-fleet policy the loops are off and their intervals
        # unused; the policy's own interval was checked with it.
        intervals = (
            [] if policy is not None else [float(self.load_adjustment_interval_seconds)]
        )
        if self.enable_throughput_scaling:
            if self.throughput_adjustment_interval_seconds <= 0:
                raise ValueError(
                    "throughput_adjustment_interval_seconds must be > 0 "
                    "when throughput scaling is enabled"
                )
            intervals.append(float(self.throughput_adjustment_interval_seconds))
        for interval in intervals:
            if not _is_multiple_of(interval, self.scheduling.scale_interval_seconds):
                raise ValueError(
                    "scheduling.scale_interval_seconds must evenly divide "
                    "load_adjustment_interval_seconds and, when throughput "
                    "scaling is enabled, throughput_adjustment_interval_seconds"
                )

        if self.enable_load_scaling:
            if self.enable_throughput_scaling:
                if (
                    self.load_adjustment_interval_seconds
                    >= self.throughput_adjustment_interval_seconds
                ):
                    raise ValueError(
                        f"load_adjustment_interval_seconds ({self.load_adjustment_interval_seconds}s) "
                        f"must be shorter than throughput_adjustment_interval_seconds ({self.throughput_adjustment_interval_seconds}s). "
                        "Load-based scaling is the fast reactive loop; throughput-based is the "
                        "slow predictive loop."
                    )

        # Load gates and throughput options, checked against the enable
        # flags the planner runs with (the easy-mode rewrite has run).
        for name, value in (
            ("load_scale_cooldown_seconds", self.load_scale_cooldown_seconds),
            (
                "load_scale_down_spacing_request_factor",
                self.load_scale_down_spacing_request_factor,
            ),
        ):
            # A lower bound alone lets inf through.
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.throughput_mode == "feedforward":
            if self.optimization_target != "sla":
                # Any other target runs load scaling alone.
                raise ValueError(
                    "throughput_mode='feedforward' requires optimization_target='sla'"
                )
            if not (self.enable_throughput_scaling and self.enable_load_scaling):
                # The model sizes what the load loop triggers.
                raise ValueError(
                    "throughput_mode='feedforward' requires "
                    "enable_throughput_scaling and enable_load_scaling"
                )
            if self.mode not in ("disagg", "agg"):
                raise ValueError(
                    "throughput_mode='feedforward' requires mode 'disagg' or 'agg'"
                )

        if self.retune is not None:
            self._validate_retune(self.retune)

        return self

    def _validate_retune(self, retune: RetuneConfig) -> None:
        """Check ``retune`` against the rest of the planner configuration.

        ``retune`` is never modified: ``history_seconds=None`` is resolved by
        the retune controller, and the search domains stay as written
        (``retune.domains`` expands them wherever the grid is needed).
        """

        # The module imports this one at module scope; import it on use.
        from dynamo.planner.retune.domains import (
            describe_grid,
            expand_planner_domain,
            expand_router_domain,
            grid_size,
            required_history_seconds,
        )

        if self.mode not in ("agg", "disagg"):
            raise ValueError(
                f"retune requires mode='agg' or mode='disagg', got {self.mode!r}"
            )
        if retune.executor == "dgdr":
            # Before the domain expansion, whose errors assume replay.
            self._validate_live_retune(retune)
        if self.scaling_enabled() and retune.objective not in RETUNE_PER_GPU_OBJECTIVES:
            raise ValueError(
                f"retune.objective {retune.objective!r} does not divide by "
                "GPUs, so with load or throughput scaling it favors the "
                "candidates that provision the most GPUs; use "
                f"{' or '.join(RETUNE_PER_GPU_OBJECTIVES)}, or retune with "
                "fixed replicas (enable_load_scaling and "
                "enable_throughput_scaling both false)"
            )
        if not _is_multiple_of(
            retune.interval_seconds, self.scheduling.scale_interval_seconds
        ):
            raise ValueError(
                "retune.interval_seconds must be a multiple of "
                "scheduling.scale_interval_seconds "
                f"({self.scheduling.scale_interval_seconds}s)"
            )
        planner_domain = expand_planner_domain(self)
        router_domain = expand_router_domain(retune)

        if retune.history_seconds is not None:
            required = required_history_seconds(self, planner_domain)
            if retune.history_seconds < required:
                raise ValueError(
                    f"retune.history_seconds must be >= {required:g}s "
                    "(the largest throughput_adjustment_interval_seconds x "
                    "max(prophet_window_size, kalman_min_points) over the "
                    "current predictor and the load_predictor candidates) to "
                    "warm throughput predictors"
                )

        if not router_domain and planner_domain.empty:
            raise ValueError(
                "retune requires a non-empty router or planner search domain"
            )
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
            self._validate_live_retune_budget(retune, router_domain, planner_domain)

    def _validate_live_retune(self, retune: RetuneConfig) -> None:
        """Configuration premises P1, P2, P3 and P5 of live retune.

        A live planner sweeps through DGDR v1beta2 Requests in the Kubernetes
        namespace of its DGD, retunes the frontend router only (Scenario 1),
        and decides when a sweep returns; the frontend-side premises are
        checked at runtime against the DGD.
        """

        dgdr = retune.dgdr
        if dgdr is None:  # RetuneConfig requires it with executor dgdr
            raise ValueError("retune.dgdr is required iff retune.executor is 'dgdr'")
        if self.environment != "kubernetes":
            raise ValueError(
                "retune.executor 'dgdr' requires environment='kubernetes' (P1), "
                f"got {self.environment!r}"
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
        self._validate_live_retune_router(retune)
        _validate_dgdr_engine(dgdr.engine, self.mode, self.backend)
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

    @staticmethod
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
        # Imported on use: the adapter schema imports this module.
        from aisim.config.common import Choices

        from dynamo.planner.retune.domains import parse_retune_section

        model = parse_retune_section("router", spec).prefill_load_model
        if "type" not in model.model_fields_set:
            return
        written = (
            list(model.type.choices)
            if isinstance(model.type, Choices)
            else [model.type]
        )
        if written != ["none"]:
            raise ValueError(
                "retune.router.prefill_load_model.type must be 'none' with "
                f"executor 'dgdr' (P3), got {written}"
            )

    def _validate_live_retune_budget(
        self,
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
        scaling = self.scaling_enabled()
        if scaling:
            # Imported on use: the module imports this one at module scope.
            from dynamo.planner.retune.domains import (
                required_history_seconds,
                throughput_intervals,
            )

            intervals = throughput_intervals(self, planner_domain.points)
            history_s = retune.history_seconds
            if history_s is None:
                history_s = required_history_seconds(self, planner_domain)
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

    def _validate_retune_planner_grid(
        self,
        grid: Mapping[str, Sequence[Any]],
        public_names: Mapping[str, str],
        *,
        load_scaling: Optional[bool] = None,
        throughput_scaling: Optional[bool] = None,
    ) -> dict[str, list[Any]]:
        """Reject planner grid fields that are inert in this configuration.

        ``grid`` is keyed by ``PlannerConfig`` field; ``public_names`` gives
        the ``retune.planner`` name to report. ``load_scaling`` and
        ``throughput_scaling`` say whether some grid point scales that way
        (default: this config does). Each value must pass the field's strict
        validation, as a runtime reconfiguration would. Returns the grid with
        validated values (``80`` becomes ``80.0`` for a float field), so
        candidates compare equal to the live config by key.
        """

        if load_scaling is None:
            load_scaling = self.enable_load_scaling
        if throughput_scaling is None:
            throughput_scaling = self.enable_throughput_scaling
        validated: dict[str, list[Any]] = {}
        for key, values in grid.items():
            name = f"retune.planner.{public_names.get(key, key)}"
            if key == "max_throughput_scaling_replicas":
                relevant = throughput_scaling
                requirement = "enable_throughput_scaling"
            elif key == "load_scaling_down_sensitivity":
                relevant = load_scaling
                requirement = "enable_load_scaling"
            elif key in (
                "prefill_scale_up_queue_tokens",
                "prefill_scale_down_queue_tokens",
            ):
                relevant = self.optimization_target == "load" and self.mode != "agg"
                requirement = "optimization_target='load' with a prefill role"
            elif key in ("decode_scale_up_kv_rate", "decode_scale_down_kv_rate"):
                relevant = self.optimization_target == "load"
                requirement = "optimization_target='load'"
            else:
                # The scaling-policy fields: expand_planner_domain keeps only
                # the policies that apply.
                relevant = True
                requirement = ""
            if not relevant:
                raise ValueError(
                    f"{name} has no effect here; it requires {requirement}"
                )
            adapter = _strict_field_adapter(key)
            validated[key] = []
            for value in values:
                try:
                    validated[key].append(adapter.validate_python(value, strict=True))
                except ValidationError as error:
                    message = "; ".join(
                        item["msg"] for item in error.errors(include_input=False)
                    )
                    raise ValueError(
                        f"{name} value {value!r} is invalid: {message}"
                    ) from None
        return validated

    @classmethod
    def from_config_arg(cls, config_arg: str) -> "PlannerConfig":
        """Create a PlannerConfig from a CLI --config argument.

        Auto-detects whether the argument is a file path (JSON/YAML) or an
        inline JSON string, loads it, and validates.
        """
        path = Path(config_arg)
        try:
            is_file = path.is_file()
        except OSError:
            # Path component too long (e.g. inline JSON string passed as config arg)
            is_file = False
        if is_file:
            return cls._load_from_file(path)

        # Try parsing as inline JSON
        try:
            data = json.loads(config_arg)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"--config value is neither a valid file path nor valid JSON: {e}"
            ) from e

        return cls.model_validate(data)

    @property
    def fpm_max_age_seconds(self) -> float:
        """Freshness window of live FPM samples: three load intervals."""
        return 3.0 * self.load_adjustment_interval_seconds

    @classmethod
    def _load_from_file(cls, path: Path) -> "PlannerConfig":
        suffix = path.suffix.lower()
        text = path.read_text()

        if suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        elif suffix == ".json":
            data = json.loads(text)
        else:
            # Try JSON first, then YAML
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                try:
                    data = yaml.safe_load(text)
                except ImportError:
                    raise ValueError(
                        f"Could not parse config file '{path}'. "
                        "For YAML support, install pyyaml."
                    )

        return cls.model_validate(data)

    def fleet_policy(self) -> Optional[Literal["mpc_scaling", "agent_scaling"]]:
        """The whole-fleet scaling policy that is on, if one is."""
        if self.mpc_scaling.enabled:
            return "mpc_scaling"
        if self.agent_scaling.enabled:
            return "agent_scaling"
        return None

    def fleet_policy_limit_errors(
        self,
        prefill_min_endpoint: Optional[int],
        decode_min_endpoint: Optional[int],
        max_gpu_budget: int,
        prefill_gpus: Optional[int] = None,
        decode_gpus: Optional[int] = None,
    ) -> list[str]:
        """Why the enabled whole-fleet policy cannot run within these limits,
        at startup and after a runtime update.

        ``agent_scaling`` needs a GPU budget, a policy plans at most
        ``max_replicas`` workers of a pool, and the limits must leave it
        between one and ``MAX_POLICY_FLEETS`` fleets to choose from. Without
        a GPU budget the replica bounds alone limit the fleets. With one
        their number depends on the GPUs of a worker (``prefill_gpus``,
        ``decode_gpus``): it is checked where they are known, and by the
        policy when it is built.
        """
        policy = self.fleet_policy()
        if policy is None:
            return []
        errors = []
        if policy == "agent_scaling" and max_gpu_budget <= 0:
            errors.append("agent_scaling requires max_gpu_budget")
        floors = [
            floor
            for floor in (prefill_min_endpoint, decode_min_endpoint)
            if floor is not None
        ]
        limit = getattr(self, policy).max_replicas
        if floors and max(floors) > limit:
            errors.append(
                f"{policy}.max_replicas ({limit}) is below the minimum endpoints "
                f"({max(floors)})"
            )
        if errors:
            return errors
        disagg = self.mode == "disagg"
        bounds: dict[str, Any] = {
            "topology": self.mode,
            # Neither policy plans a pool without workers.
            "min_prefill": max(1, prefill_min_endpoint or 0),
            "max_prefill": limit,
            "min_decode": max(1, decode_min_endpoint or 0),
            "max_decode": limit,
        }
        if max_gpu_budget <= 0:
            fleets = feasible_fleet_count(
                gpu_budget=2 * limit,
                prefill_gpus=1 if disagg else 0,
                decode_gpus=1,
                **bounds,
            )
            if fleets > MAX_POLICY_FLEETS:
                errors.append(
                    f"{policy}.max_replicas={limit} leaves more than "
                    f"{MAX_POLICY_FLEETS} fleets without a GPU budget; lower it "
                    "or set max_gpu_budget"
                )
        elif decode_gpus and (prefill_gpus or not disagg):
            fleets = feasible_fleet_count(
                gpu_budget=max_gpu_budget,
                prefill_gpus=prefill_gpus if disagg else 0,
                decode_gpus=decode_gpus,
                **bounds,
            )
            if fleets == 0:
                smallest = bounds["min_decode"] * decode_gpus + (
                    bounds["min_prefill"] * (prefill_gpus or 0) if disagg else 0
                )
                errors.append(
                    f"max_gpu_budget={max_gpu_budget} is below the {smallest} "
                    f"GPUs of the smallest fleet {policy} plans"
                )
            elif fleets > MAX_POLICY_FLEETS:
                errors.append(
                    f"{policy}.max_replicas={limit} and max_gpu_budget="
                    f"{max_gpu_budget} leave more than {MAX_POLICY_FLEETS} "
                    "fleets; lower one of them"
                )
        return errors

    def reads_frontend_series(self) -> bool:
        """Whether something reads the frontend's Prometheus series: a
        ``burst_scaling`` option, or a whole-fleet policy for its feedback."""
        policy = self.fleet_policy()
        return self.burst_scaling.enabled or (
            policy is not None and getattr(self, policy).feedback == "frontend"
        )

    def scaling_enabled(self) -> bool:
        return (
            self.enable_throughput_scaling
            or self.enable_load_scaling
            or self.fleet_policy() is not None
        )

    @property
    def effective_prefill_min_endpoint(self) -> int:
        """Return the effective prefill endpoint minimum."""

        return resolve_min_endpoint(self, "prefill")

    @property
    def effective_decode_min_endpoint(self) -> int:
        """Return the effective decode endpoint minimum."""

        return resolve_min_endpoint(self, "decode")

    def active_min_endpoints(self) -> tuple[Optional[int], Optional[int]]:
        """Return effective ``(prefill, decode)`` floors for the active mode."""

        if self.mode == "prefill":
            return self.effective_prefill_min_endpoint, None
        if self.mode in ("decode", "agg"):
            return None, self.effective_decode_min_endpoint
        return (
            self.effective_prefill_min_endpoint,
            self.effective_decode_min_endpoint,
        )


if __name__ == "__main__":
    from pathlib import Path

    schema = PlannerConfig.model_json_schema()

    output_path = Path(__file__).parent / "planner_config_json_schema.json"
    output_path.write_text(json.dumps(schema, indent=2))
    print(f"PlannerConfig JSON schema written to {output_path}")
