# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Filtering semantics of the typed engine-metrics contract.

Whether the typed form carries what the engines actually emit is asserted
end to end against live deployments -- see ``MetricsPayload`` in
``tests/utils/payloads.py``, which runs against real vLLM, SGLang and
TensorRT-LLM. Constructed registries cannot answer that question honestly,
since they only contain shapes someone thought to write down.

What is left here is the part a real engine cannot exercise: which filter
inputs select which families.
"""

import pytest
from prometheus_client import CollectorRegistry, Counter, Histogram

from dynamo.common.utils.prometheus import (
    EXTRA_METRIC_PREFIXES_ENV_VAR,
    get_extra_metric_prefixes,
    get_prometheus_expfmt,
    get_prometheus_typed,
    register_engine_metrics_callback,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
]


def test_filtering_is_family_level_in_the_typed_contract():
    """The two contracts filter on different things, and this pins which.

    The text form matches each rendered *line*, so its names carry the
    ``_total`` / ``_created`` suffixes. The typed form matches the *family*
    name from ``collect()``, which does not. For the prefix filters actually
    used (``vllm:``, ``sglang:``, ``trtllm_``, ``python_``, ``process_``) both
    agree, because family and sample names share the prefix.

    They diverge only for a filter naming a suffixed sample. Family-level is
    the intended behaviour here: filtering part of a histogram would leave a
    family whose buckets and ``_count`` disagree.
    """
    registry = CollectorRegistry()
    Counter("vllm:request_success", "Successful requests", registry=registry).inc(3)

    families = [m.name for m in registry.collect()]
    samples = [sample.name for m in registry.collect() for sample in m.samples]
    assert families == ["vllm:request_success"]
    assert "vllm:request_success_total" in samples

    assert len(get_prometheus_typed(registry, metric_prefix_filters=["vllm:"])) == 1

    # A suffixed sample name is not the family name, so it selects nothing.
    # Documented as intentional rather than discovered later as a surprise.
    assert (
        get_prometheus_typed(
            registry, metric_prefix_filters=["vllm:request_success_total"]
        )
        == []
    )

    # A whole family is kept or dropped together: never a partial histogram.
    Histogram(
        "vllm:latency_seconds", "Latency", buckets=[0.1, 1.0], registry=registry
    ).observe(0.5)
    typed = get_prometheus_typed(registry, metric_prefix_filters=["vllm:latency"])
    assert len(typed) == 1
    # (name, help, type, unit, samples)
    sample_names = {s[0] for s in typed[0][4]}
    assert {
        "vllm:latency_seconds_bucket",
        "vllm:latency_seconds_sum",
        "vllm:latency_seconds_count",
    } <= sample_names


def test_registered_callback_carries_auto_labels_into_typed_samples():
    """The registered callback must hand its computed labels to the typed path.

    ``register_engine_metrics_callback`` derives Dynamo's auto-labels
    (dynamo_namespace, dynamo_component, dynamo_endpoint, model) and is the
    only place they are attached to engine metrics. If it computes them but
    does not pass them down, every engine series loses its identity in both
    ``/metrics`` and the OTLP attributes built from the same families -- and
    nothing downstream can tell which worker or model it came from.
    """
    registry = CollectorRegistry()
    Counter("engine_requests", "Engine requests", registry=registry).inc()
    Histogram("engine_latency", "Engine latency", registry=registry).observe(0.5)

    captured = []

    class FakeMetrics:
        def register_prometheus_expfmt_callback(self, callback):
            pass

        def register_prometheus_typed_callback(self, callback):
            captured.append(callback)

    class FakeEndpoint:
        metrics = FakeMetrics()

        def connection_id(self):
            return 0xABC

    register_engine_metrics_callback(
        FakeEndpoint(),
        registry,
        inject_custom_labels={"lora_adapter": "my-lora"},
        namespace_name="ns",
        component_name="worker",
        endpoint_name="generate",
        model_name="Qwen/Qwen3-0.6B",
    )

    assert captured, "callback was never registered"
    families = captured[0]()
    assert families, "expected typed families"

    expected = {
        "dynamo_namespace": "ns",
        "dynamo_component": "worker",
        "dynamo_endpoint": "generate",
        "model": "Qwen/Qwen3-0.6B",
        "lora_adapter": "my-lora",
    }
    for _name, _help_text, _type, _unit, samples in families:
        for sample_name, sample_labels, _value, _timestamp in samples:
            got = dict(sample_labels)
            for key, value in expected.items():
                assert (
                    got.get(key) == value
                ), f"{sample_name} lost label {key}={value}: {got}"


def test_extra_metric_prefixes_unset_returns_empty(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(EXTRA_METRIC_PREFIXES_ENV_VAR, raising=False)
    assert get_extra_metric_prefixes() == []


def test_extra_metric_prefixes_pass_expfmt_filter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(EXTRA_METRIC_PREFIXES_ENV_VAR, "myconnector_")

    registry = CollectorRegistry()
    Counter("builtin_requests_total", "builtin", registry=registry).inc()
    Counter("myconnector_hits_total", "custom component", registry=registry).inc()
    Counter("unrelated_total", "not allowlisted", registry=registry).inc()

    output = get_prometheus_expfmt(
        registry,
        metric_prefix_filters=["builtin_", *get_extra_metric_prefixes()],
    )

    assert "builtin_requests_total" in output
    assert "myconnector_hits_total" in output
    assert "# HELP myconnector_hits_total" in output
    assert "unrelated_total" not in output


@pytest.mark.parametrize(
    ("prefix_filters", "exclude_prefixes", "expected_present", "expected_absent"),
    [
        pytest.param(
            None,
            None,
            [
                "python_gc_objects_total",
                "trtllm_latency_seconds",
                "sglang:requests_total",
            ],
            [],
            id="no_filtering",
        ),
        pytest.param(
            ["trtllm_"],
            None,
            ["# HELP trtllm_latency_seconds", "trtllm_latency_seconds_count"],
            [
                "python_gc_objects_total",
                "sglang:requests_total",
                "trtllm_trtllm_latency_seconds",
            ],
            id="prefix_filter_trtllm",
        ),
        pytest.param(
            ["sglang:"],
            ["python_"],
            ["# HELP sglang:requests_total", "sglang:requests_total"],
            ["python_gc_objects_total", "trtllm_latency_seconds"],
            id="prefix_filter_sglang",
        ),
        pytest.param(
            None,
            ["python_", "trtllm_", "sglang:"],
            [],
            [
                "python_gc_objects_total",
                "trtllm_latency_seconds",
                "sglang:requests_total",
            ],
            id="empty_result",
        ),
    ],
)
def test_get_prometheus_expfmt_filtering(
    prefix_filters, exclude_prefixes, expected_present, expected_absent
):
    registry = CollectorRegistry()
    Counter("python_gc_objects", "GC objects", registry=registry).inc()
    Histogram(
        "trtllm_latency_seconds", "Latency", buckets=[0.1], registry=registry
    ).observe(0.05)
    Counter("sglang:requests", "SGLang requests", registry=registry).inc(2)

    result = get_prometheus_expfmt(
        registry,
        metric_prefix_filters=prefix_filters,
        exclude_prefixes=exclude_prefixes,
    )

    for token in expected_present:
        assert token in result
    for token in expected_absent:
        assert token not in result
    if expected_present:
        assert result.endswith("\n")
    else:
        assert result == ""


def test_get_prometheus_expfmt_error_handling():
    class BrokenRegistry:
        def collect(self):
            raise RuntimeError("Registry error")

    assert get_prometheus_expfmt(BrokenRegistry()) == ""
