# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Prometheus metrics utilities for Dynamo components.

This module provides shared functionality for collecting and exposing Prometheus metrics
from backend engines (SGLang, vLLM, etc.) via Dynamo's metrics endpoint.

Note: Engine metrics take time to appear after engine initialization,
while Dynamo runtime metrics are available immediately after component creation.
"""

import enum
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Pattern

from dynamo._core import Endpoint
from dynamo.prometheus_names import kvstats, labels, model_info, name_prefix

# Import CollectorRegistry and Gauge only for type hints to avoid importing prometheus_client at module load time.
# prometheus_client must be imported AFTER set_prometheus_multiproc_dir() is called.
# See main.py worker() function for detailed explanation.
if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

    from dynamo.common.memory import MultimodalEmbeddingCacheManager
    from dynamo.common.multimodal.image_loader import ImageLoader

# Auto-label injection: always injects dynamo_namespace, dynamo_component, dynamo_endpoint labels
# into engine metrics based on the endpoint hierarchy.
#
# Rust counterpart: lib/metrics/src/lib.rs create_metric() function
# Label constants defined in: lib/metrics/src/prometheus_names.rs labels module


# Single source of truth for embedding cache metric names.
EMBEDDING_CACHE_METRIC_PREFIX = f"{name_prefix.COMPONENT}_embedding_cache"


class EmbeddingCacheMetrics(str, enum.Enum):
    """Prometheus metric names for the multimodal embedding cache."""

    HITS_TOTAL = f"{EMBEDDING_CACHE_METRIC_PREFIX}_hits_total"
    MISSES_TOTAL = f"{EMBEDDING_CACHE_METRIC_PREFIX}_misses_total"
    EVICTIONS_TOTAL = f"{EMBEDDING_CACHE_METRIC_PREFIX}_evictions_total"
    UTILIZATION = f"{EMBEDDING_CACHE_METRIC_PREFIX}_utilization"
    CURRENT_BYTES = f"{EMBEDDING_CACHE_METRIC_PREFIX}_current_bytes"
    ENTRIES = f"{EMBEDDING_CACHE_METRIC_PREFIX}_entries"


# Single source of truth for image loader metric names.
IMAGE_LOADER_METRIC_PREFIX = f"{name_prefix.COMPONENT}_image"


class ImageLoaderMetrics(str, enum.Enum):
    """Prometheus metric names for the multimodal image loader."""

    CACHE_ENTRIES = f"{IMAGE_LOADER_METRIC_PREFIX}_cache_entries"
    SHARED_CACHE_GET_DURATION_SECONDS = (
        f"{IMAGE_LOADER_METRIC_PREFIX}_shared_cache_get_duration_seconds"
    )
    SHARED_CACHE_SET_DURATION_SECONDS = (
        f"{IMAGE_LOADER_METRIC_PREFIX}_shared_cache_set_duration_seconds"
    )


_SHARED_IMAGE_CACHE_DURATION_BUCKETS = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
)


# Comma-separated metric name prefixes that are appended to each backend's
# built-in allowlist, so custom engine components can expose their metrics.
EXTRA_METRIC_PREFIXES_ENV_VAR = "DYN_EXTRA_METRIC_PREFIXES"


def get_extra_metric_prefixes() -> list[str]:
    """Parse DYN_EXTRA_METRIC_PREFIXES into a list of metric name prefixes.

    Segments are stripped of surrounding whitespace and empty segments are
    ignored. Prefixes must match the engine's metric names exactly (e.g.
    "myconnector_", "vllm:")
    """
    raw = os.environ.get(EXTRA_METRIC_PREFIXES_ENV_VAR, "")
    return [prefix.strip() for prefix in raw.split(",") if prefix.strip()]


# Optional TTL (seconds) for caching rendered /metrics exposition text in
# register_engine_metrics_callback(). Set to 0 to disable caching.
ENGINE_METRICS_CACHE_TTL_ENV_VAR = "DYN_ENGINE_METRICS_CACHE_TTL_S"
# Default short TTL for MultiProcessCollector /metrics exposition callbacks
# (e.g. SGLang), preventing high-rate scrapes from saturating the Python GIL
# while reading multiprocess mmap files.
DEFAULT_MULTIPROC_METRICS_CACHE_TTL_S = 1.0


def get_engine_metrics_cache_ttl(default_ttl_s: float = 0.0) -> float:
    """Resolve /metrics exposition cache TTL in seconds.

    ``DYN_ENGINE_METRICS_CACHE_TTL_S`` overrides ``default_ttl_s`` when set.
    Non-positive values disable caching and return ``0.0``.
    """
    fallback = max(0.0, float(default_ttl_s)) if math.isfinite(default_ttl_s) else 0.0
    raw = os.environ.get(ENGINE_METRICS_CACHE_TTL_ENV_VAR)
    if raw is None or not raw.strip():
        return fallback
    try:
        parsed = float(raw.strip())
    except ValueError:
        logging.warning(
            "Invalid %s=%r; falling back to %.3fs",
            ENGINE_METRICS_CACHE_TTL_ENV_VAR,
            raw,
            fallback,
        )
        return fallback
    if not math.isfinite(parsed):
        logging.warning(
            "Non-finite %s=%r; falling back to %.3fs",
            ENGINE_METRICS_CACHE_TTL_ENV_VAR,
            raw,
            fallback,
        )
        return fallback
    return max(0.0, parsed)


class _InFlightScrape:
    """Singleflight state shared by threads waiting on an active scrape."""

    __slots__ = ("done", "result", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: Optional[str] = None
        self.error: Optional[BaseException] = None


class _ExpositionCache:
    """Thread-safe short-TTL cache with singleflight coalescing for /metrics."""

    def __init__(
        self,
        collect_fn: Callable[[], str],
        ttl_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._collect_fn = collect_fn
        self._ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._cached_value: Optional[str] = None
        self._cached_at: float = float("-inf")
        self._in_flight: Optional[_InFlightScrape] = None

    def get(self) -> str:
        with self._lock:
            now = self._clock()
            if self._cached_value is not None and (now - self._cached_at) < self._ttl_s:
                return self._cached_value
            if self._in_flight is not None:
                flight = self._in_flight
                is_leader = False
            else:
                flight = _InFlightScrape()
                self._in_flight = flight
                is_leader = True

        if not is_leader:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return flight.result or ""

        try:
            result = self._collect_fn()
        except BaseException as exc:
            flight.error = exc
            with self._lock:
                self._in_flight = None
            flight.done.set()
            raise

        flight.result = result
        with self._lock:
            if result:
                self._cached_value = result
                self._cached_at = self._clock()
            self._in_flight = None
        flight.done.set()
        return result


def register_engine_metrics_callback(
    endpoint: Endpoint,
    registry: "CollectorRegistry",
    metric_prefix_filters: Optional[list[str]] = None,
    exclude_prefixes: Optional[list[str]] = None,
    inject_custom_labels: Optional[dict[str, str]] = None,
    namespace_name: Optional[str] = None,
    component_name: Optional[str] = None,
    endpoint_name: Optional[str] = None,
    model_name: Optional[str] = None,
    cache_ttl_s: Optional[float] = None,
) -> None:
    """
    Register a callback to expose engine Prometheus metrics via Dynamo's metrics endpoint.

    This registers a callback that is invoked when /metrics is scraped, passing through
    engine-specific metrics alongside Dynamo runtime metrics.

    Automatically injects dynamo_namespace, dynamo_component, dynamo_endpoint, worker_id,
    model, and model_name labels when namespace_name and component_name are provided.

    Label Precedence (highest to lowest):
    1. Existing labels from source metrics - never changed, never overwritten
    2. Auto-injected labels (dynamo_*, worker_id, model*) - added by Dynamo automatically
    3. Custom labels (inject_custom_labels) - user-provided, lowest precedence

    If inject_custom_labels contains keys that conflict with auto-injected labels,
    a warning is logged and the auto-injected value takes precedence.

    Args:
        endpoint: Dynamo endpoint object with metrics.register_prometheus_expfmt_callback()
        registry: Prometheus registry to collect from (e.g., REGISTRY or CollectorRegistry)
        metric_prefix_filters: List of prefixes to filter metrics (e.g., ["vllm:"], ["vllm:", "lmcache:"], or None for no filtering)
        exclude_prefixes: List of metric name prefixes to exclude (e.g., ["python_", "process_"])
        inject_custom_labels: Optional dict of custom labels to inject (e.g. {"lora_adapter": "my-lora"}).
                      Injected at collection time without modifying source metrics.
                      Reserved labels (le, quantile) will raise ValueError.
                      Auto-labels (dynamo_namespace, dynamo_component, dynamo_endpoint, worker_id,
                      model, model_name) are added automatically and should not be in inject_custom_labels.
        namespace_name: Explicit namespace name for auto-labels (from config.namespace)
        component_name: Explicit component name for auto-labels (from config.component)
        endpoint_name: Explicit endpoint name for auto-labels (from config.endpoint, defaults to "generate")
        model_name: Model name/path for auto-labels (from config.model, injected as both 'model' and 'model_name')
        cache_ttl_s: Optional short-TTL cache duration in seconds for /metrics exposition text
            (coalescing concurrent scrapes). Overridden by DYN_ENGINE_METRICS_CACHE_TTL_S when set.

    Example:
        from prometheus_client import REGISTRY
        # Auto-labels: automatically adds hierarchy labels
        register_engine_metrics_callback(
            generate_endpoint, REGISTRY,
            metric_prefix_filters=["vllm:"],
            namespace_name="prod", component_name="worker", endpoint_name="generate"
        )

        # Include multiple metric prefixes
        register_engine_metrics_callback(
            generate_endpoint, REGISTRY, metric_prefix_filters=["vllm:", "lmcache:"]
        )

        # With filtering and prefixing for TensorRT-LLM
        register_engine_metrics_callback(
            generate_endpoint, REGISTRY,
            exclude_prefixes=["python_", "process_"],
            metric_prefix_filters=["trtllm_"],
        )

        # Inject additional labels (auto-labels are added automatically)
        register_engine_metrics_callback(
            generate_endpoint, REGISTRY,
            metric_prefix_filters=["vllm:"],
            inject_custom_labels={"lora_adapter": "my-lora"}
        )
    """

    # Auto-inject hierarchy labels
    final_inject_labels = inject_custom_labels.copy() if inject_custom_labels else {}

    if namespace_name and component_name:
        # Extract hierarchy information
        # Mirrors Rust auto-label injection in lib/metrics/src/lib.rs create_metric()
        endpoint_name_final = endpoint_name or "generate"

        # Add auto-labels using constants from prometheus_names.labels
        # These align with Rust auto-labels defined in lib/metrics/src/prometheus_names.rs
        auto_labels = {
            labels.NAMESPACE: namespace_name,  # "dynamo_namespace"
            labels.COMPONENT: component_name,  # "dynamo_component"
            labels.ENDPOINT: endpoint_name_final,  # "dynamo_endpoint"
        }

        # Add worker_id label from connection_id (discovery instance ID).
        # This provides a stable per-worker identity label so metrics from different
        # workers serving the same endpoint can be distinguished without relying on
        # Kubernetes labels. Mirrors Rust auto-label injection in create_metric().
        try:
            conn_id = endpoint.connection_id()
            auto_labels[labels.WORKER_ID] = format(conn_id, "x")
        except Exception as e:
            logging.debug(
                f"Could not obtain connection_id for worker_id label injection: {e}"
            )

        # Add model labels if model_name is provided
        if model_name:
            auto_labels[labels.MODEL] = model_name  # "model" (OpenAI standard)
            auto_labels[labels.MODEL_NAME] = (
                model_name  # "model_name" (engine-native compatibility)
            )

        # Validate that user didn't provide conflicting auto-labels
        # Warn but don't error - custom labels have lower precedence than auto-labels
        if inject_custom_labels:
            for key in auto_labels:
                if key in inject_custom_labels:
                    logging.warning(
                        f"Custom label '{key}' conflicts with auto-injected label. "
                        f"Auto-injected value takes precedence. Custom value '{inject_custom_labels[key]}' ignored."
                    )

        # Merge labels with correct precedence:
        # 1. Existing labels (from source metrics) - never overwritten
        # 2. Auto-labels (dynamo_*, worker_id, model*) - injected by Dynamo
        # 3. Custom labels (inject_custom_labels) - user-provided, lowest precedence
        # Put custom labels first, then overwrite with auto-labels (higher precedence)
        final_inject_labels = {**final_inject_labels, **auto_labels}
        logging.debug(
            f"Auto-injecting labels: "
            f"namespace={namespace_name}, component={component_name}, endpoint={endpoint_name_final}, model={model_name}"
        )

    effective_cache_ttl_s = get_engine_metrics_cache_ttl(
        0.0 if cache_ttl_s is None else cache_ttl_s
    )

    def _collect_expfmt() -> str:
        return get_prometheus_expfmt(
            registry,
            metric_prefix_filters=metric_prefix_filters,
            exclude_prefixes=exclude_prefixes,
            inject_custom_labels=final_inject_labels if final_inject_labels else None,
        )

    if effective_cache_ttl_s > 0.0:
        expfmt_cache = _ExpositionCache(_collect_expfmt, ttl_s=effective_cache_ttl_s)
        get_expfmt: Callable[[], str] = expfmt_cache.get
    else:

        def get_expfmt() -> str:
            """Callback to return engine Prometheus metrics in exposition format"""
            return _collect_expfmt()

    def get_typed() -> list:
        """Callback returning engine metrics as a typed structure."""
        return get_prometheus_typed(
            registry,
            metric_prefix_filters=metric_prefix_filters,
            exclude_prefixes=exclude_prefixes,
            inject_custom_labels=final_inject_labels or None,
        )

    # Two independent surfaces: /metrics renders the engine's own exposition
    # text, OTLP exports the same metrics handed over as a structure. Both are
    # registered here so an engine cannot end up on only one of them.
    endpoint.metrics.register_prometheus_expfmt_callback(get_expfmt)
    endpoint.metrics.register_prometheus_typed_callback(get_typed)


def get_prometheus_typed(
    registry: "CollectorRegistry",
    metric_prefix_filters: Optional[list[str]] = None,
    exclude_prefixes: Optional[list[str]] = None,
    inject_custom_labels: Optional[dict[str, str]] = None,
) -> list:
    """Collect a registry as a typed structure rather than exposition text.

    Returns ``[(name, help, type, unit, [(sample, [(label, value)], value, ts)])]``,
    which pyo3 extracts natively. Nothing is serialized to a string on either
    side, so the family name, type and help arrive authoritative instead of
    being re-derived from ``# TYPE`` lines by a parser.

    ``generate_latest`` flattens this same structure; :func:`get_prometheus_expfmt`
    remains for ``/metrics``, where the engine's own rendering is what consumers
    already scrape.
    """
    if inject_custom_labels:
        # Injected at collection time, exactly as the text path does, so
        # dynamo_namespace / dynamo_component / worker_id reach the typed form
        # too. Dropping this would silently unlabel every engine metric.
        from prometheus_client import CollectorRegistry as _Registry

        from dynamo.common.utils.label_injecting_collector import (
            LabelInjectingCollector,
        )

        wrapped = _Registry()
        wrapped.register(LabelInjectingCollector(registry, inject_custom_labels))
        registry = wrapped

    # Compile only when a filter was actually requested: an empty prefix tuple
    # compiles to a pattern that matches everything, which would exclude every
    # family rather than none.
    include = (
        _compile_include_pattern(tuple(metric_prefix_filters))
        if metric_prefix_filters
        else None
    )
    exclude = (
        _compile_exclude_pattern(tuple(exclude_prefixes)) if exclude_prefixes else None
    )

    out = []
    for metric in registry.collect():
        if include and not include.match(metric.name):
            continue
        if exclude and exclude.match(metric.name):
            continue
        out.append(
            (
                metric.name,
                metric.documentation,
                metric.type,
                # UNIT metadata. The spec requires it reach OTLP when declared;
                # the proto model has no field for it, so it travels alongside.
                metric.unit,
                # The sample timestamp is carried, not dropped: standard
                # prometheus_client metrics leave it None, but a custom
                # collector or a federated source can set it, and defaulting to
                # the collection instant would silently relabel a stale sample.
                [
                    (
                        s.name,
                        list(s.labels.items()),
                        float(s.value),
                        s.timestamp if s.timestamp is None else float(s.timestamp),
                    )
                    for s in metric.samples
                ],
            )
        )
    return out


@lru_cache(maxsize=64)
def _compile_exclude_pattern(exclude_prefixes: tuple[str, ...]) -> Pattern:
    """Compile and cache regex for excluding metric prefixes.

    Args take tuple not list - lru_cache requires hashable args (tuples are hashable, lists are not).
    """
    escaped_prefixes = [re.escape(prefix) for prefix in exclude_prefixes]
    prefixes_regex = "|".join(escaped_prefixes)
    return re.compile(rf"^(# (HELP|TYPE) )?({prefixes_regex})")


@lru_cache(maxsize=64)
def _compile_include_pattern(metric_prefixes: tuple[str, ...]) -> Pattern:
    """Compile and cache regex for including metrics by prefix.

    Args take tuple not list - lru_cache requires hashable args (tuples are hashable, lists are not).
    Supports multiple prefixes with OR logic (e.g., ("vllm:", "lmcache:")).
    """
    escaped_prefixes = [re.escape(prefix) for prefix in metric_prefixes]
    prefixes_regex = "|".join(escaped_prefixes)
    return re.compile(rf"^(# (HELP|TYPE) )?({prefixes_regex})")


def get_prometheus_expfmt(
    registry: "CollectorRegistry",
    metric_prefix_filters: Optional[list[str]] = None,
    exclude_prefixes: Optional[list[str]] = None,
    inject_custom_labels: Optional[dict[str, str]] = None,
) -> str:
    """
    Get Prometheus metrics from a registry formatted as text using the standard text encoder.

    Collects all metrics from the registry and returns them in Prometheus text exposition format.
    Optionally filters metrics by prefix, excludes certain prefixes, adds a prefix, and injects labels.

    IMPORTANT: prometheus_client is imported lazily here because it must be imported AFTER
    set_prometheus_multiproc_dir() is called by SGLang's engine initialization. Importing
    at module level causes prometheus_client to initialize in single-process mode before
    PROMETHEUS_MULTIPROC_DIR is set, which breaks TokenizerMetricsCollector metrics.

    Args:
        registry: Prometheus registry to collect from.
                 Pass CollectorRegistry with MultiProcessCollector for SGLang.
                 Pass REGISTRY for vLLM single-process mode.
        metric_prefix_filters: Optional list of prefixes to filter displayed metrics (e.g., ["vllm:"] or ["vllm:", "lmcache:"]).
                             If None, returns all metrics. Supports single string or list of strings. (default: None)
        exclude_prefixes: List of metric name prefixes to exclude (e.g., ["python_", "process_"])
        inject_custom_labels: Optional dict of custom labels to inject at collection time.
                      Example: {"lora_adapter": "my-lora"}
                      Reserved labels (le, quantile) will raise ValueError.

                      Label Precedence (highest to lowest):
                      1. Existing labels from source metrics - never changed
                      2. Auto-injected labels (via register_engine_metrics_callback)
                      3. Custom labels (inject_custom_labels) - lowest precedence

    Returns:
        Formatted metrics text in Prometheus exposition format. Returns empty string on error.

    Example:
        # Filter to include only vllm and lmcache metrics
        get_prometheus_expfmt(registry, metric_prefix_filters=["vllm:", "lmcache:"])

        # Filter out python_/process_ metrics (TRT-LLM natively outputs trtllm_* prefix)
        get_prometheus_expfmt(registry, metric_prefix_filters=["trtllm_"])

        # Inject labels (custom labels, not auto-injected ones)
        get_prometheus_expfmt(
            registry, metric_prefix_filters=["vllm:"],
            inject_custom_labels={"lora_adapter": "my-lora"}
        )
    """
    from prometheus_client import CollectorRegistry, generate_latest

    try:
        # If label injection requested, wrap registry with custom collector
        if inject_custom_labels:
            # Delayed import: LabelInjectingCollector imports prometheus_client.registry.Collector
            # at module level. This import must happen AFTER set_prometheus_multiproc_dir() is
            # called by SGLang's engine initialization. Importing at the top of this file would
            # trigger prometheus_client initialization too early (before PROMETHEUS_MULTIPROC_DIR
            # is set), breaking multiprocess metrics collection.
            from dynamo.common.utils.label_injecting_collector import (
                LabelInjectingCollector,
            )

            # Create temporary registry with label-injecting collector
            temp_registry = CollectorRegistry()
            temp_registry.register(
                LabelInjectingCollector(registry, inject_custom_labels)
            )
            registry = temp_registry

        # Generate metrics in Prometheus text format
        metrics_text = generate_latest(registry).decode("utf-8")

        if metric_prefix_filters or exclude_prefixes:
            lines = []

            # Get cached compiled patterns
            exclude_line_pattern = None
            if exclude_prefixes:
                exclude_line_pattern = _compile_exclude_pattern(tuple(exclude_prefixes))

            # Build include pattern if needed
            include_pattern = None
            if metric_prefix_filters:
                filter_tuple: tuple[str, ...] = tuple(metric_prefix_filters)
                include_pattern = _compile_include_pattern(filter_tuple)

            for line in metrics_text.split("\n"):
                if not line.strip():
                    continue

                # Skip excluded lines entirely
                if exclude_line_pattern and exclude_line_pattern.match(line):
                    continue

                # Apply include filter if specified
                if include_pattern and not include_pattern.match(line):
                    continue

                lines.append(line)

            result = "\n".join(lines)
            if result and not result.endswith("\n"):
                result += "\n"
            return result
        else:
            # Ensure metrics_text ends with newline
            if metrics_text and not metrics_text.endswith("\n"):
                metrics_text += "\n"
            return metrics_text

    except Exception as e:
        logging.error(f"Error getting metrics: {e}")
        return ""


def gather_with_labels(
    registry: "CollectorRegistry",
    auto_labels: Mapping[str, str],
    *,
    prefix_filters: Optional[list[str]] = None,
    exclude_prefixes: Optional[list[str]] = None,
) -> str:
    """Scrape ``registry`` into Prometheus exposition text with
    ``auto_labels`` injected at collection time. Existing labels on the
    source metrics win over auto-labels of the same name.

    Lives here (as a leaf utility next to :func:`get_prometheus_expfmt`)
    so ``dynamo.common.backend.metrics`` can import it without dragging
    in the broader backend module.
    """
    return get_prometheus_expfmt(
        registry,
        metric_prefix_filters=prefix_filters,
        exclude_prefixes=exclude_prefixes,
        inject_custom_labels=dict(auto_labels) if auto_labels else None,
    )


class LLMBackendMetrics:
    """Engine-side gauges in the `dynamo_component_` namespace.

    Lifecycle gauges that the framework times (cleanup, drain) live
    Rust-side via `dynamo_backend_common::LifecycleGauges` — they emit
    regardless of engine opt-in. `model_load_time_seconds` stays here for
    parity with the legacy entry points (both legacy `main.py` and the
    unified bridge populate it).

    Usage:
        metrics = LLMBackendMetrics(registry, model_name="Qwen/Qwen3-0.6B", component_name="backend")
        metrics.set_total_blocks("0", 1000)
        metrics.set_gpu_cache_usage("0", 0.75)
    """

    def __init__(
        self,
        registry: Optional["CollectorRegistry"] = None,
        model_name: str = "",
        component_name: str = "",
    ) -> None:
        """Create per-rank engine gauges plus `model_load_time_seconds`."""
        from prometheus_client import Gauge

        self.total_blocks = Gauge(
            f"{name_prefix.COMPONENT}_{kvstats.TOTAL_BLOCKS}",
            "Total number of KV cache blocks available on the worker.",
            labelnames=[labels.MODEL, labels.COMPONENT, labels.DP_RANK],
            registry=registry,
            multiprocess_mode="max",
        )
        self.gpu_cache_usage_percent = Gauge(
            f"{name_prefix.COMPONENT}_{kvstats.GPU_CACHE_USAGE_PERCENT}",
            "GPU cache usage as a percentage (0.0-1.0).",
            labelnames=[labels.MODEL, labels.COMPONENT, labels.DP_RANK],
            registry=registry,
            multiprocess_mode="max",
        )
        self.kv_cache_hit_rate = Gauge(
            f"{name_prefix.COMPONENT}_{kvstats.KV_CACHE_HIT_RATE}",
            "Prefix cache hit rate (0.0-1.0). Portable across engines.",
            labelnames=[labels.MODEL, labels.COMPONENT, labels.DP_RANK],
            registry=registry,
            multiprocess_mode="max",
        )
        self.model_load_time = Gauge(
            f"{name_prefix.COMPONENT}_{model_info.LOAD_TIME_SECONDS}",
            "Model load time in seconds.",
            labelnames=[labels.MODEL, labels.COMPONENT],
            registry=registry,
            multiprocess_mode="max",
        )
        self.model_name = model_name
        self.component_name = component_name

    def set_total_blocks(self, dp_rank: str, value: int) -> None:
        self.total_blocks.labels(
            **{
                labels.MODEL: self.model_name,
                labels.COMPONENT: self.component_name,
                labels.DP_RANK: dp_rank,
            }
        ).set(value)

    def set_gpu_cache_usage(self, dp_rank: str, value: float) -> None:
        self.gpu_cache_usage_percent.labels(
            **{
                labels.MODEL: self.model_name,
                labels.COMPONENT: self.component_name,
                labels.DP_RANK: dp_rank,
            }
        ).set(value)

    def set_kv_cache_hit_rate(self, dp_rank: str, value: float) -> None:
        self.kv_cache_hit_rate.labels(
            **{
                labels.MODEL: self.model_name,
                labels.COMPONENT: self.component_name,
                labels.DP_RANK: dp_rank,
            }
        ).set(value)

    def set_model_load_time(self, value: float) -> None:
        self.model_load_time.labels(
            **{labels.MODEL: self.model_name, labels.COMPONENT: self.component_name}
        ).set(value)


def register_embedding_cache_metrics(
    endpoint: "Endpoint",
    cache: "MultimodalEmbeddingCacheManager",
    model_name: str = "",
    component_name: str = "",
) -> None:
    """Register Prometheus metrics for a MultimodalEmbeddingCacheManager instance.

    Creates a dedicated CollectorRegistry to avoid prometheus_client import-ordering
    issues with SGLang's multiprocess mode. Counters use delta-based increments
    derived from the cache's monotonic stats. A threading.Lock protects against
    concurrent scrape races (axum may serve /metrics from multiple threads).

    Must be called AFTER engine initialization to ensure prometheus_client is safe
    to import.

    Thread safety note:
        The callback reads cache.stats from the axum HTTP thread while the asyncio
        event loop thread mutates the cache. Under CPython, individual attribute reads
        (ints, len()) are GIL-protected, so the worst case is a slightly inconsistent
        snapshot within a single scrape (e.g., hits incremented but misses not yet).
        This is acceptable for monitoring metrics — values are eventually consistent.
        The threading.Lock only serializes concurrent scrapes against each other.

    Args:
        endpoint: Dynamo Endpoint with metrics.register_prometheus_expfmt_callback().
        cache: The MultimodalEmbeddingCacheManager instance to observe.
        model_name: Model name for the 'model' label.
        component_name: Component name for the 'dynamo_component' label.
    """
    # Lazy import: prometheus_client must be imported AFTER set_prometheus_multiproc_dir()
    # in SGLang's multiprocess mode. This matches the existing pattern used by
    # get_prometheus_expfmt() and LLMBackendMetrics.__init__() in this file.
    from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest

    registry = CollectorRegistry()
    label_names = [labels.MODEL, labels.COMPONENT]
    label_values = {labels.MODEL: model_name, labels.COMPONENT: component_name}

    ECM = EmbeddingCacheMetrics

    # Counters (delta-incremented from cache's monotonic stats on each scrape)
    hits_counter = Counter(
        ECM.HITS_TOTAL,
        "Total embedding cache hits.",
        labelnames=label_names,
        registry=registry,
    )
    misses_counter = Counter(
        ECM.MISSES_TOTAL,
        "Total embedding cache misses.",
        labelnames=label_names,
        registry=registry,
    )
    evictions_counter = Counter(
        ECM.EVICTIONS_TOTAL,
        "Total embedding cache evictions.",
        labelnames=label_names,
        registry=registry,
    )

    # Gauges (snapshot values set on each scrape)
    utilization_gauge = Gauge(
        ECM.UTILIZATION,
        "Cache memory utilization ratio (0.0-1.0).",
        labelnames=label_names,
        registry=registry,
    )
    current_bytes_gauge = Gauge(
        ECM.CURRENT_BYTES,
        "Current cache memory usage in bytes.",
        labelnames=label_names,
        registry=registry,
    )
    entries_gauge = Gauge(
        ECM.ENTRIES,
        "Number of entries in the cache.",
        labelnames=label_names,
        registry=registry,
    )
    # Initialize all labeled metrics so they appear in output from the first scrape,
    # even before any cache activity (Prometheus best practice: export zeros, not absent).
    hits_counter.labels(**label_values)
    misses_counter.labels(**label_values)
    evictions_counter.labels(**label_values)

    lock = threading.Lock()
    prev_state = {"hits": 0, "misses": 0, "evictions": 0}

    def _refresh_locked() -> None:
        """Fold the cache's monotonic stats into the registry. Caller holds `lock`.

        Safe to call from either callback: increments are deltas against
        ``prev_state``, which advances on every call, so whichever surface
        collects next sees only what has accumulated since.
        """
        stats = cache.stats

        # Delta-based counter increments from monotonic source values
        delta_hits = stats["hits"] - prev_state["hits"]
        delta_misses = stats["misses"] - prev_state["misses"]
        delta_evictions = stats["evictions"] - prev_state["evictions"]

        if delta_hits > 0:
            hits_counter.labels(**label_values).inc(delta_hits)
        if delta_misses > 0:
            misses_counter.labels(**label_values).inc(delta_misses)
        if delta_evictions > 0:
            evictions_counter.labels(**label_values).inc(delta_evictions)

        prev_state["hits"] = stats["hits"]
        prev_state["misses"] = stats["misses"]
        prev_state["evictions"] = stats["evictions"]

        # Set gauge snapshots
        utilization_gauge.labels(**label_values).set(stats["utilization"])
        current_bytes_gauge.labels(**label_values).set(stats["current_bytes"])
        entries_gauge.labels(**label_values).set(stats["entries"])

    def _collect_embedding_cache_metrics() -> str:
        """Callback invoked on each /metrics scrape."""
        with lock:
            _refresh_locked()
            return generate_latest(registry).decode("utf-8")

    def _collect_embedding_cache_typed() -> list:
        """Same metrics, handed over typed for the OTLP export."""
        with lock:
            _refresh_locked()
            return get_prometheus_typed(registry)

    # Registered on both surfaces: /metrics renders the exposition text, OTLP
    # exports the same registry typed. Registering only one would leave these
    # metrics visible on a Prometheus dashboard and absent from the collector.
    endpoint.metrics.register_prometheus_expfmt_callback(
        _collect_embedding_cache_metrics
    )
    endpoint.metrics.register_prometheus_typed_callback(_collect_embedding_cache_typed)
    logging.info(
        "Registered embedding cache metrics (model=%s, component=%s)",
        model_name,
        component_name,
    )


def register_image_loader_metrics(
    endpoint: "Endpoint",
    loader: "ImageLoader",
    model_name: str = "",
    component_name: str = "",
) -> None:
    """Register Prometheus metrics for an ImageLoader instance.

    Same mechanics as register_embedding_cache_metrics: a dedicated
    CollectorRegistry (avoids prometheus_client import-ordering issues with
    SGLang's multiprocess mode) and a threading.Lock against concurrent scrape
    races. Shared-cache operation latencies are drained from the loader's
    pending sample buffer and observed into the histograms once per scrape.

    Must be called AFTER engine initialization to ensure prometheus_client is
    safe to import.

    Args:
        endpoint: Dynamo Endpoint with metrics.register_prometheus_expfmt_callback().
        loader: The ImageLoader instance to observe.
        model_name: Model name for the 'model' label.
        component_name: Component name for the 'dynamo_component' label.
    """
    from prometheus_client import CollectorRegistry, Gauge, Histogram, generate_latest

    registry = CollectorRegistry()
    label_names = [labels.MODEL, labels.COMPONENT]
    label_values = {labels.MODEL: model_name, labels.COMPONENT: component_name}

    ILM = ImageLoaderMetrics

    shared_cache_get_duration_histogram = Histogram(
        ILM.SHARED_CACHE_GET_DURATION_SECONDS,
        "Shared encoded-image cache GET latency in seconds by terminal outcome "
        "and encoded payload size bucket.",
        labelnames=label_names + ["outcome", "size_bucket"],
        registry=registry,
        buckets=_SHARED_IMAGE_CACHE_DURATION_BUCKETS,
    )
    shared_cache_set_duration_histogram = Histogram(
        ILM.SHARED_CACHE_SET_DURATION_SECONDS,
        "Shared encoded-image cache SET latency in seconds by terminal outcome "
        "and encoded payload size bucket.",
        labelnames=label_names + ["outcome", "size_bucket"],
        registry=registry,
        buckets=_SHARED_IMAGE_CACHE_DURATION_BUCKETS,
    )
    entries_gauge = Gauge(
        ILM.CACHE_ENTRIES,
        "Number of entries in the image cache.",
        labelnames=label_names,
        registry=registry,
    )

    lock = threading.Lock()

    def _refresh_locked() -> None:
        shared_cache_stats = loader.shared_image_cache_stats
        if shared_cache_stats is not None:
            shared_cache_durations = shared_cache_stats.snapshot_and_drain()
            for (
                operation,
                outcome,
                size_bucket,
            ), samples in shared_cache_durations.items():
                histogram = (
                    shared_cache_get_duration_histogram
                    if operation == "get"
                    else shared_cache_set_duration_histogram
                )
                for duration in samples:
                    histogram.labels(
                        **label_values,
                        outcome=outcome,
                        size_bucket=size_bucket,
                    ).observe(duration)

        entries_gauge.labels(**label_values).set(loader.cache_entries)

    def _collect_image_loader_metrics() -> str:
        """Callback invoked on each /metrics scrape."""
        with lock:
            _refresh_locked()
            return generate_latest(registry).decode("utf-8")

    def _collect_image_loader_typed() -> list:
        """Return the same image-loader metrics for OTLP export."""
        with lock:
            _refresh_locked()
            return get_prometheus_typed(registry)

    endpoint.metrics.register_prometheus_expfmt_callback(_collect_image_loader_metrics)
    endpoint.metrics.register_prometheus_typed_callback(_collect_image_loader_typed)
    logging.info(
        "Registered image loader metrics (model=%s, component=%s)",
        model_name,
        component_name,
    )
