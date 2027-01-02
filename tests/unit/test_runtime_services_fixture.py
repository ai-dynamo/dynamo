# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ``runtime_services`` fixture environment isolation."""

import os
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]
pytest_plugins = ["pytester"]


class _FakeService:
    """Minimal context-manager stand-in for NatsServer / EtcdServer."""

    def __init__(self, port: int):
        self.port = port
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.exited = True
        return False


def _fake_nats_server(_request, port: int = 4222, **_kwargs) -> _FakeService:
    return _FakeService(port)


def _fake_etcd_server(_request, port: int = 2379, **_kwargs) -> _FakeService:
    return _FakeService(port)


@pytest.fixture
def tests_conftest(request: pytest.FixtureRequest) -> ModuleType:
    """Return the loaded tests/conftest.py plugin module."""
    conftest_path = (Path(__file__).resolve().parents[1] / "conftest.py").resolve()
    for plugin in request.config.pluginmanager.get_plugins():
        plugin_file = getattr(plugin, "__file__", None)
        if plugin_file and Path(plugin_file).resolve() == conftest_path:
            return plugin
    pytest.fail("tests/conftest.py plugin was not loaded")


def test_runtime_services_overrides_session_env_for_started_servers(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tests_conftest: ModuleType,
) -> None:
    monkeypatch.setenv("NATS_SERVER", "nats://localhost:4223")
    monkeypatch.setenv("ETCD_ENDPOINTS", "http://localhost:2380")
    monkeypatch.setattr(tests_conftest, "NatsServer", _fake_nats_server)
    monkeypatch.setattr(tests_conftest, "EtcdServer", _fake_etcd_server)

    nats_proc, etcd_proc = request.getfixturevalue("runtime_services")

    assert nats_proc is not None and nats_proc.entered
    assert etcd_proc is not None and etcd_proc.entered
    assert os.environ["NATS_SERVER"] == "nats://localhost:4222"
    assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2379"


@pytest.mark.parametrize(
    ("discovery_backend", "request_plane"),
    [
        ("file", "nats"),
        ("etcd", "tcp"),
        ("file", "tcp"),
    ],
    indirect=True,
)
def test_runtime_services_clears_stale_env_for_unstarted_services(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tests_conftest: ModuleType,
    discovery_backend: str,
    request_plane: str,
) -> None:
    monkeypatch.delenv("DYN_EVENT_PLANE", raising=False)
    monkeypatch.setenv("NATS_SERVER", "nats://localhost:4223")
    monkeypatch.setenv("ETCD_ENDPOINTS", "http://localhost:2380")
    monkeypatch.setattr(tests_conftest, "NatsServer", _fake_nats_server)
    monkeypatch.setattr(tests_conftest, "EtcdServer", _fake_etcd_server)

    nats_proc, etcd_proc = request.getfixturevalue("runtime_services")

    if request_plane == "nats":
        assert nats_proc is not None and nats_proc.entered
        assert os.environ["NATS_SERVER"] == "nats://localhost:4222"
    else:
        assert nats_proc is None
        assert "NATS_SERVER" not in os.environ

    if discovery_backend == "etcd":
        assert etcd_proc is not None and etcd_proc.entered
        assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2379"
    else:
        assert etcd_proc is None
        assert "ETCD_ENDPOINTS" not in os.environ


@pytest.mark.parametrize(
    ("discovery_backend", "request_plane"),
    [("etcd", "tcp")],
    indirect=True,
)
def test_runtime_services_preserves_nats_server_when_event_plane_is_nats(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tests_conftest: ModuleType,
    discovery_backend: str,
    request_plane: str,
) -> None:
    monkeypatch.setenv("DYN_EVENT_PLANE", "nats")
    monkeypatch.setenv("NATS_SERVER", "nats://localhost:4223")
    monkeypatch.setenv("ETCD_ENDPOINTS", "http://localhost:2380")
    monkeypatch.setattr(tests_conftest, "NatsServer", _fake_nats_server)
    monkeypatch.setattr(tests_conftest, "EtcdServer", _fake_etcd_server)

    nats_proc, etcd_proc = request.getfixturevalue("runtime_services")

    assert nats_proc is None
    assert etcd_proc is not None and etcd_proc.entered
    assert os.environ["NATS_SERVER"] == "nats://localhost:4223"
    assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2379"


@pytest.fixture
def patched_session_env(
    monkeypatch: pytest.MonkeyPatch, tests_conftest: ModuleType
) -> None:
    """Seed session-style NATS/etcd endpoints and patch server classes before fixture setup."""
    monkeypatch.delenv("DYN_EVENT_PLANE", raising=False)
    monkeypatch.setenv("NATS_SERVER", "nats://localhost:4223")
    monkeypatch.setenv("ETCD_ENDPOINTS", "http://localhost:2380")
    monkeypatch.setattr(tests_conftest, "NatsServer", _fake_nats_server)
    monkeypatch.setattr(tests_conftest, "EtcdServer", _fake_etcd_server)


@pytest.mark.parametrize(
    ("discovery_backend", "request_plane", "event_plane"),
    [("etcd", "tcp", "nats")],
    indirect=True,
)
def test_runtime_services_preserves_nats_server_before_event_plane_arg(
    patched_session_env: None,
    runtime_services: tuple[_FakeService | None, _FakeService | None],
    event_plane: str,
) -> None:
    nats_proc, etcd_proc = runtime_services

    assert event_plane == "nats"
    assert nats_proc is None
    assert etcd_proc is not None and etcd_proc.entered
    assert os.environ["NATS_SERVER"] == "nats://localhost:4223"
    assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2379"


def test_runtime_services_restores_session_env_after_teardown(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", str(repo_root))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("NATS_SERVER", raising=False)
    monkeypatch.delenv("ETCD_ENDPOINTS", raising=False)

    pytester.makepyfile(
        test_sequence="""
        import os
        import pytest
        import tests.conftest as tests_conftest

        pytest_plugins = ["tests.conftest"]


        class _FakeServer:
            def __init__(self, port):
                self.port = port

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False


        @pytest.fixture(scope="session")
        def fake_session_env():
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("NATS_SERVER", "nats://localhost:4223")
                mp.setenv("ETCD_ENDPOINTS", "http://localhost:2380")
                yield


        @pytest.fixture(autouse=True)
        def patch_servers(monkeypatch):
            monkeypatch.setattr(
                tests_conftest, "NatsServer", lambda _req, port=4222, **_kw: _FakeServer(port)
            )
            monkeypatch.setattr(
                tests_conftest, "EtcdServer", lambda _req, port=2379, **_kw: _FakeServer(port)
            )


        def test_first_session_consumer(fake_session_env):
            assert os.environ["NATS_SERVER"] == "nats://localhost:4223"
            assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2380"


        def test_middle_runtime_services(fake_session_env, runtime_services):
            assert os.environ["NATS_SERVER"] == "nats://localhost:4222"
            assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2379"


        def test_later_session_consumer(fake_session_env):
            assert os.environ["NATS_SERVER"] == "nats://localhost:4223"
            assert os.environ["ETCD_ENDPOINTS"] == "http://localhost:2380"
        """
    )

    result = pytester.runpytest("-o", "addopts=", "-o", "filterwarnings=")
    result.assert_outcomes(passed=3)
