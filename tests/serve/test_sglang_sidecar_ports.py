# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.port_utils import allocate_contiguous_ports, deallocate_ports

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.timeout(30),
]
LAUNCH = Path(__file__).resolve().parents[2] / "lib/sidecar/sglang/launch"


@pytest.fixture
def listener_ports():
    ports = allocate_contiguous_ports(count=1, block_size=6, start_port=16000)
    try:
        yield ports
    finally:
        deallocate_ports(ports)


def _launch(tmp_path, script, options, ports):
    # Record every child, including the frontend. No process binds a port.
    recorder = tmp_path / "python3"
    recorder.write_text(
        '#!/bin/sh\ncase "$1" in\n'
        '    */launch_options.py) exec "$TEST_PYTHON" "$@" ;;\n'
        'esac\necho "$*" >> "$RECORD"\n'
    )
    recorder.chmod(0o755)
    record = tmp_path / "calls"
    result = subprocess.run(
        ["bash", str(LAUNCH / script), *options],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "SGLANG_PYTHON": str(recorder),
            "DYNAMO_SIDECAR_BIN": str(recorder),
            "DYN_LAUNCH_WAIT_ALL": "1",
            "RECORD": str(record),
            "TEST_PYTHON": sys.executable,
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            **{name: str(port) for name, port in ports.items()},
        },
        capture_output=True,
        text=True,
        start_new_session=True,
        timeout=10,
    )
    return result, record


def _assert_invalid_launch(tmp_path, script, options, ports, *details):
    result, record = _launch(tmp_path, script, options, ports)
    assert result.returncode != 0
    assert not record.exists()
    for detail in details:
        assert detail in result.stderr


def test_disaggregated_workers_reject_overlapping_rank_ranges(tmp_path, listener_ports):
    first, second, third = listener_ports[:3]
    _assert_invalid_launch(
        tmp_path,
        "disagg.sh",
        ["--attn-dp-size", "2"],
        {"SGLANG_PREFILL_GRPC_PORT": first, "SGLANG_DECODE_HTTP_PORT": second},
        f"SGLANG_PREFILL_GRPC_PORT [{first}-{second}]",
        f"SGLANG_DECODE_HTTP_PORT [{second}-{third}]",
    )


def test_aggregated_workers_check_indexed_grpc_override(tmp_path, listener_ports):
    first, second, third, _, fallback, _ = listener_ports
    _assert_invalid_launch(
        tmp_path,
        "agg_kv_router.sh",
        ["--dp-size=2"],
        {
            "SGLANG_WORKER1_HTTP_PORT": second,
            "SGLANG_WORKER2_GRPC_PORT": fallback,
            "DYN_ENGINE_GRPC_PORT2": first,
        },
        f"SGLANG_WORKER1_HTTP_PORT [{second}-{third}]",
        f"SGLANG_WORKER2_GRPC_PORT [{first}-{second}]",
    )


def test_four_worker_launch_checks_indexed_http_override(tmp_path, listener_ports):
    port, fallback = listener_ports[:2]
    _assert_invalid_launch(
        tmp_path,
        "disagg_kv_router.sh",
        [],
        {
            "SGLANG_PREFILL2_HTTP_PORT": port,
            "SGLANG_DECODE2_HTTP_PORT": fallback,
            "DYN_ENGINE_HTTP_PORT4": port,
        },
        f"SGLANG_PREFILL2_HTTP_PORT [{port}-{port}]",
        f"SGLANG_DECODE2_HTTP_PORT [{port}-{port}]",
    )


def test_one_worker_rejects_its_own_overlapping_rank_ranges(tmp_path, listener_ports):
    first, second, third = listener_ports[:3]
    _assert_invalid_launch(
        tmp_path,
        "disagg.sh",
        ["--attn-dp-size=2"],
        {"SGLANG_PREFILL_HTTP_PORT": first, "SGLANG_PREFILL_GRPC_PORT": second},
        f"SGLANG_PREFILL_HTTP_PORT [{first}-{second}]",
        f"SGLANG_PREFILL_GRPC_PORT [{second}-{third}]",
    )


@pytest.mark.parametrize(
    ("script", "port_name"),
    [("disagg.sh", "SGLANG_DECODE_GRPC_PORT"), ("agg.sh", "SGLANG_HTTP_PORT")],
)
def test_listener_range_cannot_extend_past_max_port(tmp_path, script, port_name):
    _assert_invalid_launch(
        tmp_path,
        script,
        ["--attn-dp-size=2"],
        {port_name: 65535},
        f"{port_name} [65535-65536]",
    )


def test_adjacent_listener_ranges_are_allowed(tmp_path, listener_ports):
    prefill_http, _, prefill_grpc, _, decode_http, _ = listener_ports
    result, record = _launch(
        tmp_path,
        "disagg.sh",
        ["--attn-dp-size=2", "--host", "0.0.0.0"],
        {
            "SGLANG_PREFILL_HTTP_PORT": prefill_http,
            "SGLANG_PREFILL_GRPC_PORT": prefill_grpc,
            "SGLANG_DECODE_HTTP_PORT": decode_http,
            "SGLANG_DECODE_GRPC_PORT": 65534,
        },
    )
    assert result.returncode == 0, result.stderr
    engines = [
        line
        for line in record.read_text().splitlines()
        if "sglang.launch_server" in line
    ]
    assert len(engines) == 2
    assert all("--host 0.0.0.0 " in line for line in engines)
    assert any(
        line.endswith(f"--port {decode_http} --grpc-port 65534") for line in engines
    )


def test_router_rejects_duplicate_fixed_system_ports(tmp_path, listener_ports):
    port = listener_ports[0]
    _assert_invalid_launch(
        tmp_path,
        "agg_kv_router.sh",
        [],
        {"DYN_SYSTEM_PORT": port, "DYN_SYSTEM_PORT2": port},
        f"DYN_SYSTEM_PORT1 [{port}-{port}]",
        f"DYN_SYSTEM_PORT2 [{port}-{port}]",
    )


@pytest.mark.parametrize("port", [0, -1])
def test_router_accepts_ephemeral_or_disabled_system_ports(tmp_path, port):
    result, record = _launch(
        tmp_path,
        "agg_kv_router.sh",
        [],
        {"DYN_SYSTEM_PORT1": port, "DYN_SYSTEM_PORT2": port},
    )
    assert result.returncode == 0, result.stderr
    assert record.read_text().count("sglang.launch_server") == 2


def test_router_rejects_zmq_rank_overlapping_engine_range(tmp_path, listener_ports):
    first, second, third = listener_ports[:3]
    _assert_invalid_launch(
        tmp_path,
        "agg_kv_router.sh",
        ["--dp-size", "2"],
        {"DYN_VLLM_KV_EVENT_PORT1": first, "SGLANG_WORKER2_GRPC_PORT": second},
        f"SGLANG_WORKER1_KV_EVENT_PORT [{first}-{second}]",
        f"SGLANG_WORKER2_GRPC_PORT [{second}-{third}]",
    )


def test_router_rejects_duplicate_zmq_publishers(tmp_path, listener_ports):
    port = listener_ports[0]
    _assert_invalid_launch(
        tmp_path,
        "agg_kv_router.sh",
        [],
        {"SGLANG_WORKER1_KV_EVENT_PORT": port, "SGLANG_WORKER2_KV_EVENT_PORT": port},
        f"SGLANG_WORKER1_KV_EVENT_PORT [{port}-{port}]",
        f"SGLANG_WORKER2_KV_EVENT_PORT [{port}-{port}]",
    )


def test_router_preserves_zmq_override_that_does_not_bind(tmp_path, listener_ports):
    port = listener_ports[0]
    result, record = _launch(
        tmp_path,
        "agg_kv_router.sh",
        [
            "--kv-events-config",
            f'{{"publisher":"zmq","endpoint":"tcp://127.0.0.1:{port}"}}',
        ],
        {"SGLANG_WORKER1_KV_EVENT_PORT": port, "SGLANG_WORKER2_KV_EVENT_PORT": port},
    )
    assert result.returncode == 0, result.stderr
    assert record.read_text().count(f'"endpoint":"tcp://127.0.0.1:{port}"') == 2


def test_epd_rejects_encoder_http_and_language_grpc_overlap(tmp_path, listener_ports):
    port = listener_ports[0]
    _assert_invalid_launch(
        tmp_path,
        "disagg_multimodal_e_pd.sh",
        ["--single-gpu"],
        {"DYN_ENGINE_HTTP_PORT1": port, "DYN_ENGINE_GRPC_PORT2": port},
        f"DYN_ENGINE_HTTP_PORT1 [{port}-{port}]",
        f"DYN_ENGINE_GRPC_PORT2 [{port}-{port}]",
    )


@pytest.mark.sglang
def test_yaml_listener_count_and_cli_precedence(tmp_path, listener_ports):
    pytest.importorskip("sglang.srt.utils.server_args_config_parser")
    config = tmp_path / "engine.yaml"
    config.write_text("tp-size: 2\nattention-data-parallel-size: 2\n")
    first, second, third = listener_ports[:3]
    ports = {"SGLANG_PREFILL_GRPC_PORT": first, "SGLANG_DECODE_HTTP_PORT": second}
    _assert_invalid_launch(
        tmp_path,
        "disagg.sh",
        ["--config", str(config)],
        ports,
        f"SGLANG_PREFILL_GRPC_PORT [{first}-{second}]",
        f"SGLANG_DECODE_HTTP_PORT [{second}-{third}]",
    )
    result, record = _launch(
        tmp_path, "disagg.sh", ["--attn-dp-size=1", "--config", str(config)], ports
    )
    assert result.returncode == 0, result.stderr
    assert record.read_text().count("sglang.launch_server") == 2


@pytest.mark.parametrize("name", ["--port", "--grpc-port"])
def test_rejects_overriding_launcher_managed_ports(tmp_path, listener_ports, name):
    _assert_invalid_launch(
        tmp_path,
        "agg.sh",
        [f"{name}={listener_ports[0]}"],
        {},
        "is managed by the sidecar launcher",
    )


def test_multinode_rejects_invalid_zmq_port_before_arithmetic(tmp_path):
    _assert_invalid_launch(
        tmp_path,
        "multinode_kv_router_sidecar.sh",
        [],
        {
            "NODE_RANK": 0,
            "DIST_INIT_ADDR": "localhost",
            "SGLANG_KV_EVENT_PORT": "invalid",
        },
        "Invalid SGLang KV event port for SGLANG_KV_EVENT_PORT",
    )
