# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import stat
import sys
import tempfile
import types
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest

from dynamo.vllm import nixl_telemetry
from dynamo.vllm.nixl_telemetry import allow_nixl_telemetry_capture

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

_NIXL_ENV_VARS = (
    "NIXL_TELEMETRY_ENABLE",
    "NIXL_TELEMETRY_EXPORTER",
    "NIXL_TELEMETRY_DIR",
    "NIXL_TELEMETRY_PROMETHEUS_PORT",
    "NIXL_TELEMETRY_MULTIPROC_DIR",
    "NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US",
)

_SHARED_DIR_NAME = f"nixl-telemetry-{os.getuid()}-19090"


@pytest.fixture(autouse=True)
def _clean_nixl_env(monkeypatch, tmp_path):
    for var in _NIXL_ENV_VARS:
        # setenv first, so teardown also restores a variable the plugin set.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    # Derived directories go under tmp_path, not the real temp directory.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(nixl_telemetry, "version", lambda _name: "1.5.2")


def _set_prometheus(monkeypatch, enable="y", port="19090"):
    if enable is not None:
        monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", enable)
    monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus")
    monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", port)


@pytest.mark.parametrize("value", ["n", "N", "no", "false", "disable", "0"])
def test_false_enable_switches_to_collect_only(monkeypatch, value):
    monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", value)
    monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus")
    monkeypatch.setenv("NIXL_TELEMETRY_DIR", "/tmp/x")
    monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", "19090")

    assert allow_nixl_telemetry_capture() is True

    assert "NIXL_TELEMETRY_ENABLE" not in os.environ
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "NOP"
    assert "NIXL_TELEMETRY_DIR" not in os.environ
    assert os.environ["NIXL_TELEMETRY_PROMETHEUS_PORT"] == "19090"


@pytest.mark.parametrize("value", ["bogus", " off ", "n ", " y", ""])
def test_garbage_enable_untouched(monkeypatch, value):
    _set_prometheus(monkeypatch, enable=value)
    monkeypatch.setenv("NIXL_TELEMETRY_DIR", "/tmp/x")

    assert allow_nixl_telemetry_capture() is False

    assert os.environ["NIXL_TELEMETRY_ENABLE"] == value
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus"
    assert os.environ["NIXL_TELEMETRY_DIR"] == "/tmp/x"
    assert "NIXL_TELEMETRY_MULTIPROC_DIR" not in os.environ


# Unset enable counts: vLLM asks for capture, so NIXL builds the exporter then too.
@pytest.mark.parametrize("value", ["y", "1", "true", "TRUE", None])
def test_prometheus_switches_to_one_shared_port(monkeypatch, tmp_path, value):
    _set_prometheus(monkeypatch, enable=value)

    assert allow_nixl_telemetry_capture() is True

    assert os.environ.get("NIXL_TELEMETRY_ENABLE") == value
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus_mp"
    assert os.environ["NIXL_TELEMETRY_PROMETHEUS_PORT"] == "19090"
    directory = tmp_path / _SHARED_DIR_NAME
    assert os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"] == str(directory)
    assert stat.S_IMODE(directory.stat().st_mode) & 0o777 == 0o700


def test_second_call_changes_nothing(monkeypatch):
    _set_prometheus(monkeypatch)
    assert allow_nixl_telemetry_capture() is True
    switched = dict(os.environ)

    assert allow_nixl_telemetry_capture() is False
    assert dict(os.environ) == switched


def test_processes_derive_one_directory_per_port(monkeypatch, tmp_path):
    """Ray actors that do not inherit the driver's changes meet in one directory."""
    _set_prometheus(monkeypatch)
    allow_nixl_telemetry_capture()
    first = os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"]

    _set_prometheus(monkeypatch)
    monkeypatch.delenv("NIXL_TELEMETRY_MULTIPROC_DIR")
    allow_nixl_telemetry_capture()
    assert os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"] == first

    _set_prometheus(monkeypatch, port="0x4a9a")
    monkeypatch.delenv("NIXL_TELEMETRY_MULTIPROC_DIR")
    allow_nixl_telemetry_capture()
    assert os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"] == str(
        tmp_path / f"nixl-telemetry-{os.getuid()}-19098"
    )


def test_configured_directory_is_kept(monkeypatch):
    _set_prometheus(monkeypatch)
    monkeypatch.setenv("NIXL_TELEMETRY_MULTIPROC_DIR", "/run/nixl")

    assert allow_nixl_telemetry_capture() is True

    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus_mp"
    assert os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"] == "/run/nixl"


def test_shared_port_exporter_gets_a_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "y")
    monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus_mp")
    monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", "19090")

    assert allow_nixl_telemetry_capture() is True

    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus_mp"
    assert os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"] == str(
        tmp_path / _SHARED_DIR_NAME
    )


@pytest.mark.parametrize("exporter", [None, "doca", "NOP", "PROMETHEUS"])
def test_other_exporters_untouched(monkeypatch, exporter):
    monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "y")
    if exporter is not None:
        monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", exporter)

    assert allow_nixl_telemetry_capture() is False

    assert os.environ.get("NIXL_TELEMETRY_EXPORTER") == exporter
    assert "NIXL_TELEMETRY_MULTIPROC_DIR" not in os.environ


@pytest.mark.parametrize("port", ["0", "abc", "99999"])
def test_invalid_port_left_for_nixl(monkeypatch, port):
    _set_prometheus(monkeypatch, port=port)

    assert allow_nixl_telemetry_capture() is False

    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus"
    assert "NIXL_TELEMETRY_MULTIPROC_DIR" not in os.environ


def _missing(_name):
    raise PackageNotFoundError("nixl")


@pytest.mark.parametrize(
    "installed", [lambda _name: "1.4.1", lambda _name: "1.3.2", _missing]
)
def test_nixl_without_shared_port_exporter_keeps_prometheus(monkeypatch, installed):
    monkeypatch.setattr(nixl_telemetry, "version", installed)
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is False

    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus"
    assert "NIXL_TELEMETRY_MULTIPROC_DIR" not in os.environ


@pytest.mark.parametrize("installed", ["1.5.0", "1.6.0rc1", "2.0.0"])
def test_nixl_with_shared_port_exporter_switches(monkeypatch, installed):
    monkeypatch.setattr(nixl_telemetry, "version", lambda _name: installed)
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is True
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus_mp"


@pytest.mark.parametrize(
    "installed, switched", [("1.5.0", True), ("1.5.2", True), ("1.4.1", False)]
)
def test_nixl_rocm_without_meta_package(monkeypatch, installed, switched):
    def lookup(name):
        if name == "nixl":
            raise PackageNotFoundError("nixl")
        assert name == "nixl-rocm", name
        return installed

    monkeypatch.setattr(nixl_telemetry, "version", lookup)
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is switched

    expected = "prometheus_mp" if switched else "prometheus"
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == expected
    assert ("NIXL_TELEMETRY_MULTIPROC_DIR" in os.environ) is switched


@pytest.mark.parametrize("planted", ["world-writable", "symlink"])
def test_unsafe_shared_directory_falls_back_to_private_one(
    monkeypatch, tmp_path, caplog, planted
):
    shared = tmp_path / _SHARED_DIR_NAME
    if planted == "world-writable":
        shared.mkdir()
        shared.chmod(0o777)
    else:
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        shared.symlink_to(tmp_path / "elsewhere")
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is True

    directory = os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"]
    assert directory != str(shared)
    assert os.path.dirname(directory) == str(tmp_path)
    assert stat.S_IMODE(os.stat(directory).st_mode) & 0o777 == 0o700
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus_mp"
    assert "not a private directory" in caplog.text


def test_no_usable_directory_keeps_prometheus(monkeypatch, tmp_path):
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("")
    monkeypatch.setattr(tempfile, "tempdir", str(not_a_directory))
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is False

    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus"
    assert "NIXL_TELEMETRY_MULTIPROC_DIR" not in os.environ


def test_no_temporary_directory_keeps_prometheus(monkeypatch, caplog):
    def no_temporary_directory():
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(tempfile, "gettempdir", no_temporary_directory)
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is False

    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == "prometheus"
    assert "NIXL_TELEMETRY_MULTIPROC_DIR" not in os.environ
    assert "no directory" in caplog.text


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
def test_restrictive_umask_keeps_owner_access(monkeypatch, tmp_path, existing):
    shared = tmp_path / _SHARED_DIR_NAME
    if existing:
        shared.mkdir()
        shared.chmod(0o500)
    _set_prometheus(monkeypatch)

    previous = os.umask(0o277)
    try:
        assert allow_nixl_telemetry_capture() is True
    finally:
        os.umask(previous)

    assert os.environ["NIXL_TELEMETRY_MULTIPROC_DIR"] == str(shared)
    assert stat.S_IMODE(shared.stat().st_mode) & 0o777 == 0o700


@pytest.mark.parametrize("bounds, switched", [(32, True), (33, False)])
def test_histogram_bounds_beyond_shared_store_keep_prometheus(
    monkeypatch, caplog, bounds, switched
):
    monkeypatch.setenv(
        "NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US",
        ",".join(str(10 * (i + 1)) for i in range(bounds)),
    )
    _set_prometheus(monkeypatch)

    assert allow_nixl_telemetry_capture() is switched

    expected = "prometheus_mp" if switched else "prometheus"
    assert os.environ["NIXL_TELEMETRY_EXPORTER"] == expected
    assert ("NIXL_TELEMETRY_MULTIPROC_DIR" in os.environ) is switched
    assert ("holds at most 32" in caplog.text) is not switched


def test_headless_clears_false_enable_before_workers(monkeypatch):
    monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "n")
    monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus")
    monkeypatch.setenv("NIXL_TELEMETRY_DIR", "/tmp/x")
    monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", "19090")

    seen = {}

    def run_headless(_args):
        seen["enable"] = os.environ.get("NIXL_TELEMETRY_ENABLE")
        seen["exporter"] = os.environ.get("NIXL_TELEMETRY_EXPORTER")
        seen["directory"] = os.environ.get("NIXL_TELEMETRY_DIR")
        seen["port"] = os.environ.get("NIXL_TELEMETRY_PROMETHEUS_PORT")

    def package(name: str) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__path__ = []
        module.__package__ = name
        return module

    # headless imports vLLM argument types. Stub that module when this test
    # runs without vLLM installed, and drop the stub import afterward.
    loaded_headless = "dynamo.vllm.headless" in sys.modules
    if not loaded_headless and "dynamo.vllm.args" not in sys.modules:
        args_mod = types.ModuleType("dynamo.vllm.args")
        args_mod.Config = object
        monkeypatch.setitem(sys.modules, "dynamo.vllm.args", args_mod)
    for name in ("vllm", "vllm.entrypoints", "vllm.entrypoints.cli"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, package(name))
    serve = types.ModuleType("vllm.entrypoints.cli.serve")
    serve.run_headless = run_headless
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.serve", serve)

    try:
        from dynamo.vllm.headless import run_dynamo_headless

        run_dynamo_headless(
            SimpleNamespace(engine_args=SimpleNamespace(load_format="auto"))
        )
    finally:
        if not loaded_headless:
            sys.modules.pop("dynamo.vllm.headless", None)

    assert seen == {
        "enable": None,
        "exporter": "NOP",
        "directory": None,
        "port": "19090",
    }
