# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Prometheus utilities."""

import threading
import time
from unittest.mock import Mock, patch

import pytest

from dynamo.common.utils.prometheus import (
    DEFAULT_MULTIPROC_METRICS_CACHE_TTL_S,
    ENGINE_METRICS_CACHE_TTL_ENV_VAR,
    _ExpositionCache,
    get_engine_metrics_cache_ttl,
    get_prometheus_expfmt,
    register_engine_metrics_callback,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.post_merge,
]


class TestGetPrometheusExpfmt:
    """Test class for get_prometheus_expfmt function."""

    SAMPLE_METRICS = """# HELP python_gc_objects_collected_total Objects collected during gc
# TYPE python_gc_objects_collected_total counter
python_gc_objects_collected_total{generation="0"} 123.0
# HELP process_cpu_seconds_total Total user and system CPU time spent in seconds
# TYPE process_cpu_seconds_total counter
process_cpu_seconds_total 45.6
# HELP sglang:prompt_tokens_total Number of prefill tokens processed
# TYPE sglang:prompt_tokens_total counter
sglang:prompt_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 8128902.0
# HELP sglang:generation_tokens_total Number of generation tokens processed
# TYPE sglang:generation_tokens_total counter
sglang:generation_tokens_total{model_name="meta-llama/Llama-3.1-8B-Instruct"} 7557572.0
# HELP sglang:cache_hit_rate The cache hit rate
# TYPE sglang:cache_hit_rate gauge
sglang:cache_hit_rate{model_name="meta-llama/Llama-3.1-8B-Instruct"} 0.0075
"""

    def test_sglang_use_case(self):
        """Test SGLang use case: filter to sglang: metrics and exclude python_/process_."""
        registry = Mock()

        with patch(
            "prometheus_client.generate_latest",
            return_value=self.SAMPLE_METRICS.encode("utf-8"),
        ):
            result = get_prometheus_expfmt(
                registry,
                metric_prefix_filters=["sglang:"],
                exclude_prefixes=["python_", "process_"],
            )

        # Should only contain sglang: metrics
        assert "sglang:prompt_tokens_total" in result
        assert "sglang:generation_tokens_total" in result
        assert "sglang:cache_hit_rate" in result
        assert "# HELP sglang:prompt_tokens_total" in result

        # Should not contain excluded metrics
        assert "python_gc_objects_collected_total" not in result
        assert "process_cpu_seconds_total" not in result

        # Check specific content
        assert 'model_name="meta-llama/Llama-3.1-8B-Instruct"' in result
        assert "8128902.0" in result  # prompt tokens value
        assert result.endswith("\n")


class TestEngineMetricsExpositionCache:
    """Tests for short-TTL /metrics caching and singleflight coalescing."""

    def test_ttl_cache_reuses_snapshot_until_expiry(self):
        now = [100.0]
        calls = 0

        def collect() -> str:
            nonlocal calls
            calls += 1
            return f"sglang:counter {calls}\n"

        cache = _ExpositionCache(collect, ttl_s=1.0, clock=lambda: now[0])

        assert cache.get() == "sglang:counter 1\n"
        now[0] = 100.5
        assert cache.get() == "sglang:counter 1\n"
        assert calls == 1

        now[0] = 101.0
        assert cache.get() == "sglang:counter 2\n"
        assert calls == 2

    def test_concurrent_scrapes_coalesce_to_single_collection(self):
        started = threading.Event()
        release = threading.Event()
        calls = 0

        def collect() -> str:
            nonlocal calls
            calls += 1
            started.set()
            assert release.wait(timeout=5.0)
            return "sglang:tokens_total 42.0\n"

        # Tiny TTL ensures followers share the in-flight leader result via
        # singleflight rather than relying solely on post-completion TTL hits.
        cache = _ExpositionCache(collect, ttl_s=0.001)
        results: list[str] = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                results.append(cache.get())
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        threads[0].start()
        assert started.wait(timeout=5.0)
        for t in threads[1:]:
            t.start()
        time.sleep(0.05)
        release.set()
        for t in threads:
            t.join(timeout=5.0)

        assert not errors
        assert calls == 1
        assert results == ["sglang:tokens_total 42.0\n"] * 8

    def test_empty_result_not_cached_and_exception_does_not_deadlock(self):
        now = [10.0]
        responses: list[object] = ["", RuntimeError("scrape failed"), "sglang:ok 1\n"]
        calls = 0

        def collect() -> str:
            nonlocal calls
            item = responses[calls]
            calls += 1
            if isinstance(item, BaseException):
                raise item
            return str(item)

        cache = _ExpositionCache(collect, ttl_s=2.0, clock=lambda: now[0])

        assert cache.get() == ""
        with pytest.raises(RuntimeError, match="scrape failed"):
            cache.get()
        assert cache.get() == "sglang:ok 1\n"
        assert cache.get() == "sglang:ok 1\n"
        assert calls == 3

    def test_env_var_overrides_and_disables_cache_ttl(self, monkeypatch):
        monkeypatch.delenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, raising=False)
        assert get_engine_metrics_cache_ttl() == 0.0
        assert (
            get_engine_metrics_cache_ttl(DEFAULT_MULTIPROC_METRICS_CACHE_TTL_S)
            == DEFAULT_MULTIPROC_METRICS_CACHE_TTL_S
        )

        monkeypatch.setenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, "2.5")
        assert get_engine_metrics_cache_ttl(1.0) == 2.5

        monkeypatch.setenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, "0")
        assert get_engine_metrics_cache_ttl(1.0) == 0.0

        monkeypatch.setenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, "not-a-number")
        assert get_engine_metrics_cache_ttl(1.0) == 1.0

        monkeypatch.setenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, "nan")
        assert get_engine_metrics_cache_ttl(1.0) == 1.0

    def test_register_callback_caches_expfmt_when_ttl_enabled(self, monkeypatch):
        monkeypatch.delenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, raising=False)
        registered: list = []

        class _FakeMetrics:
            def register_prometheus_expfmt_callback(self, cb):
                registered.append(cb)

            def register_prometheus_typed_callback(self, _cb):
                pass

        class _FakeEndpoint:
            metrics = _FakeMetrics()

            def connection_id(self):
                return 1

        calls = 0

        def fake_expfmt(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            return f"sglang:requests_total {calls}\n"

        with patch(
            "dynamo.common.utils.prometheus.get_prometheus_expfmt",
            side_effect=fake_expfmt,
        ):
            register_engine_metrics_callback(
                _FakeEndpoint(),
                Mock(),
                metric_prefix_filters=["sglang:"],
                cache_ttl_s=1.0,
            )
            assert len(registered) == 1
            first = registered[0]()
            second = registered[0]()

        assert first == "sglang:requests_total 1\n"
        assert second == "sglang:requests_total 1\n"
        assert calls == 1

    def test_register_callback_uncached_when_disabled_by_env(self, monkeypatch):
        monkeypatch.setenv(ENGINE_METRICS_CACHE_TTL_ENV_VAR, "0")
        registered: list = []

        class _FakeMetrics:
            def register_prometheus_expfmt_callback(self, cb):
                registered.append(cb)

            def register_prometheus_typed_callback(self, _cb):
                pass

        class _FakeEndpoint:
            metrics = _FakeMetrics()

            def connection_id(self):
                return 1

        calls = 0

        def fake_expfmt(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            return f"sglang:requests_total {calls}\n"

        with patch(
            "dynamo.common.utils.prometheus.get_prometheus_expfmt",
            side_effect=fake_expfmt,
        ):
            register_engine_metrics_callback(
                _FakeEndpoint(),
                Mock(),
                metric_prefix_filters=["sglang:"],
                cache_ttl_s=1.0,
            )
            first = registered[0]()
            second = registered[0]()

        assert first == "sglang:requests_total 1\n"
        assert second == "sglang:requests_total 2\n"
        assert calls == 2
