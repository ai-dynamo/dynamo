# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end live runner tests against an in-process mock Global Frontend SSE server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from global_router_gym.infra import export_cdk_environment_config
from global_router_gym.live_runner import run_live_scenario
from global_router_gym.loaders import load_scenario
from global_router_gym.schema import ExecutionTarget

GYM_ROOT = Path(__file__).resolve().parents[1]


class _MockGlobalFrontendState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests = 0
        self.sessions_seen: set[str] = set()
        self.hits = 0
        self.misses = 0
        self.auth_headers: list[str] = []


def _start_mock_server() -> tuple[ThreadingHTTPServer, _MockGlobalFrontendState, str]:
    state = _MockGlobalFrontendState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/metrics":
                with state.lock:
                    body = (
                        f'dynamo_global_frontend_requests_total{{pool="us-east-2/dynamo/pool-a",region="us-east-2",local="true",status="200"}} {state.requests}\n'
                        f'dynamo_global_frontend_affinity_lookups_total{{outcome="hit"}} {state.hits}\n'
                        f'dynamo_global_frontend_affinity_lookups_total{{outcome="miss"}} {state.misses}\n'
                        f'dynamo_global_frontend_affinity_store_writes_total{{reason="create"}} {state.misses}\n'
                        f'dynamo_global_frontend_affinity_store_writes_total{{reason="move"}} 0\n'
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            sid = self.headers.get("x-dynamo-session-id")
            auth = self.headers.get("Authorization")
            with state.lock:
                state.requests += 1
                if auth:
                    state.auth_headers.append(auth)
                if sid:
                    if sid in state.sessions_seen:
                        state.hits += 1
                    else:
                        state.sessions_seen.add(sid)
                        state.misses += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Hello", " from", " mocker"):
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, state, f"http://{host}:{port}"


@pytest.mark.unit
@pytest.mark.pre_merge
def test_live_runner_e2e_against_mock_global_frontend(tmp_path: Path):
    server, state, base_url = _start_mock_server()
    try:
        spec = load_scenario(GYM_ROOT / "scenarios" / "01_single_region_baseline.yaml")
        target = ExecutionTarget.model_validate(
            {
                "mode": "deployed_mocker",
                "live": {
                    "infrastructure": {
                        "provider": "existing",
                        "endpoints": {"main": base_url},
                        "regional_endpoints": {"us-east-2": base_url},
                    },
                    "aiperf": {
                        "coordinator": "local",
                        "start_barrier_sec": 0.1,
                        "use_builtin_http_fallback": True,
                    },
                },
            }
        )
        report, plans = run_live_scenario(
            spec,
            target,
            output_dir=tmp_path / "run",
            max_sessions_per_cohort=3,
            duration_override_ms=15_000.0,
        )
        assert report is not None
        assert len(plans) == 1
        assert report.passed
        assert report.summary.requests_ok == 18  # 3 sessions * 6 turns
        assert report.summary.error_rate == 0.0
        assert report.summary.ttft.p50_ms is not None
        assert report.summary.session_stickiness == pytest.approx(1.0)
        assert report.summary.local_region_share == pytest.approx(1.0)
        assert (tmp_path / "run" / "report.json").is_file()
        assert all(h == "Bearer tok_coding_default" for h in state.auth_headers)
    finally:
        server.shutdown()


@pytest.mark.unit
@pytest.mark.pre_merge
def test_export_cdk_config_matches_pr_18331_shape():
    spec = load_scenario(GYM_ROOT / "scenarios" / "03_locality_vs_congestion.yaml")
    cfg = export_cdk_environment_config(
        spec,
        account="197002356433",
        stack_prefix="sachal-gr-ddb",
        image_tag="v0.1.0",
    )
    assert cfg["stores"]["homeRegion"] == "us-east-2"
    assert cfg["stores"]["replicaRegions"] == ["us-west-2"]
    assert cfg["stores"]["affinityTableName"] == "sachal-gr-ddb-affinity"
    assert cfg["stores"]["discoveryTableName"] == "sachal-gr-ddb-discovery"
    assert [r["id"] for r in cfg["regions"]] == ["us-east-2", "us-west-2"]
    assert cfg["regions"][0]["global"]["discoveryMode"] == "registrations"
    assert cfg["regions"][0]["pools"][0]["workload"]["model"] == "Qwen/Qwen3-0.6B"
