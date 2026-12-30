# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
# Optional-dependency preflight must run before the simulation imports.

"""One traffic configuration replays the same requests on both stacks.

The Dynamo stack and AISim's engine stack build the workload with the same
traffic builder, so per request they agree on input length, output length and
arrival time, and on prefix reuse where one worker serves every request. With an
AIS performance model both price a forward pass alike, so latencies agree too.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip(
    "aisim.sweeper",
    reason="AI Simulate is an optional Dynamo simulation dependency",
)

from aisim.runner import EngineReplayRunnerFactory
from aisim.sweeper.provider import AdapterReplaySpec, RuntimeHookSpec
from aisim.sweeper.replay import (
    BackendDeploymentSpec,
    ReplayOutputRequirements,
    ReplaySpec,
)

from dynamo.replay.simulation import DynamoReplayRunnerFactory

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.planner,
    pytest.mark.timeout(60),
]

_BLOCK_SIZE = 16


def _engine_args(**extra) -> dict:
    return {
        "engine_type": "vllm",
        "block_size": _BLOCK_SIZE,
        "num_gpu_blocks": 1024,
        "max_num_batched_tokens": 2048,
        "max_num_seqs": 8,
        "timing_model": {"type": "fixed", "prefill_ms": 3, "decode_ms": 2},
        **extra,
    }


def _adapters(router: str) -> dict:
    if router == "round-robin":
        return {}
    return {
        "dynamo.router": AdapterReplaySpec(
            runtime_hooks=(
                RuntimeHookSpec(
                    provider="dynamo.router",
                    kind="placement_policy",
                    api_version=1,
                    config={"router_mode": "kv_router", "router_config": {}},
                ),
            )
        )
    }


def _deployment(mode: str, replicas: int) -> BackendDeploymentSpec:
    if mode == "agg":
        return BackendDeploymentSpec(
            deployment_mode="agg",
            backend="vllm",
            backend_version="0.11.0",
            agg_engine_args=_engine_args(),
            num_workers=replicas,
        )
    return BackendDeploymentSpec(
        deployment_mode="disagg",
        backend="vllm",
        backend_version="0.11.0",
        prefill_engine_args=_engine_args(worker_type="prefill"),
        decode_engine_args=_engine_args(worker_type="decode"),
        num_prefill_workers=replicas,
        num_decode_workers=replicas,
    )


def _synthetic(source_type: str, **load) -> dict:
    workload = {
        "source_type": source_type,
        "isl": 96,
        "osl": 6,
        "request_count": 12,
        **load,
    }
    if source_type == "synthetic-session":
        # Sessions share a prefix within three groups and carry earlier turns.
        workload.update(
            turns_per_session=3,
            shared_prefix_ratio=0.5,
            num_prefix_groups=3,
            inter_turn_delay_ms=20.0,
        )
    return workload


_LOADS = {
    "concurrency": {"load_type": "concurrency", "concurrency": 3},
    "poisson": {"load_type": "poisson", "request_rate": 40.0, "arrival_seed": 7},
    "constant-rate": {"load_type": "constant_rate", "request_rate": 40.0},
    # Half of 1024 blocks of 16 tokens holds 82 requests of 96 + 6 // 2 tokens.
    "kv-capacity": {
        "load_type": "kv_capacity_fraction",
        "kv_load_ratio": 0.05,
        "request_count": None,
        "num_request_ratio": 1.5,
    },
}


def _write_mooncake(path, trace_format: str) -> str:
    """Four sessions of three turns.

    A Mooncake-delta row holds only its turn's new input; a Mooncake row holds
    the whole prompt, which carries the earlier turns.
    """
    delta = trace_format == "mooncake-delta"
    rows = []
    for session in range(4):
        hash_ids: list[int] = []
        for turn in range(3):
            hash_ids = [*hash_ids, 100 * session + turn] if turn else [1, 2, session]
            row = {
                "session_id": f"session-{session}",
                "input_length": _BLOCK_SIZE * (1 if delta and turn else len(hash_ids)),
                "output_length": 4 + turn,
                "hash_ids": hash_ids[-1:] if delta and turn else hash_ids,
            }
            if turn == 0:
                row["timestamp"] = 1000.0 + 35.0 * session
            else:
                row["delay"] = 15.0
            rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _trace(trace_format: str, **load) -> dict:
    return {
        "source_type": "trace",
        "trace_format": trace_format,
        "trace_block_size": _BLOCK_SIZE,
        **load,
    }


_TRACE_LOADS = {
    "trace-timestamps": {"load_type": "trace_timestamps", "arrival_speedup_ratio": 2.0},
    "concurrency": {"load_type": "concurrency", "replay_concurrency": 2},
}

# (workload, deployment mode, replicas, Dynamo router)
_CASES = {
    "synthetic/concurrency/agg/round-robin": (
        _synthetic("synthetic", **_LOADS["concurrency"]),
        "agg",
        1,
        "round-robin",
    ),
    "synthetic/poisson/agg/kv-router-x2": (
        _synthetic("synthetic", **_LOADS["poisson"]),
        "agg",
        2,
        "kv-router",
    ),
    "synthetic/constant-rate/disagg/round-robin": (
        _synthetic("synthetic", **_LOADS["constant-rate"]),
        "disagg",
        1,
        "round-robin",
    ),
    "synthetic/kv-capacity/agg/round-robin-x2": (
        _synthetic("synthetic", **_LOADS["kv-capacity"]),
        "agg",
        2,
        "round-robin",
    ),
    "synthetic/kv-capacity/disagg/kv-router": (
        _synthetic("synthetic", **_LOADS["kv-capacity"]),
        "disagg",
        1,
        "kv-router",
    ),
    "session/concurrency/agg/kv-router": (
        _synthetic("synthetic-session", **_LOADS["concurrency"]),
        "agg",
        1,
        "kv-router",
    ),
    "session/poisson/disagg/kv-router": (
        _synthetic("synthetic-session", **_LOADS["poisson"]),
        "disagg",
        1,
        "kv-router",
    ),
    "session/constant-rate/agg/round-robin": (
        _synthetic("synthetic-session", **_LOADS["constant-rate"]),
        "agg",
        1,
        "round-robin",
    ),
    "session/kv-capacity/agg/kv-router": (
        _synthetic("synthetic-session", **_LOADS["kv-capacity"]),
        "agg",
        1,
        "kv-router",
    ),
    "mooncake/trace-timestamps/agg/round-robin": (
        _trace("mooncake", **_TRACE_LOADS["trace-timestamps"]),
        "agg",
        1,
        "round-robin",
    ),
    "mooncake/concurrency/disagg/kv-router": (
        _trace("mooncake", **_TRACE_LOADS["concurrency"]),
        "disagg",
        1,
        "kv-router",
    ),
    "mooncake-delta/trace-timestamps/agg/kv-router": (
        _trace("mooncake-delta", **_TRACE_LOADS["trace-timestamps"]),
        "agg",
        1,
        "kv-router",
    ),
    "mooncake-delta/concurrency/agg/round-robin": (
        _trace("mooncake-delta", **_TRACE_LOADS["concurrency"]),
        "agg",
        1,
        "round-robin",
    ),
    "mooncake-delta/trace-timestamps/disagg/round-robin-x2": (
        _trace("mooncake-delta", **_TRACE_LOADS["trace-timestamps"]),
        "disagg",
        2,
        "round-robin",
    ),
}


def _requests(factory, spec: ReplaySpec, fields: tuple[str, ...]) -> list[tuple]:
    report = (
        factory()
        .create(0)
        .run(
            spec, output_requirements=ReplayOutputRequirements(capture_per_request=True)
        )
    )
    records = report.metadata["native_report"]["per_request"]
    return sorted(tuple(record[field] for field in fields) for record in records)


@pytest.mark.parametrize("case", _CASES)
def test_both_stacks_replay_the_same_requests(tmp_path, case: str) -> None:
    workload, mode, replicas, router = _CASES[case]
    workload = {key: value for key, value in workload.items() if value is not None}
    trace = workload["source_type"] == "trace"
    if trace:
        workload["trace_path"] = _write_mooncake(
            tmp_path / "trace.jsonl", workload["trace_format"]
        )
    spec = ReplaySpec(
        backend_deployment=_deployment(mode, replicas),
        workload=workload,
        goal={"target": "throughput"},
    )
    fields = ("turn_index", "input_length", "output_length")
    if trace:
        # The trace names its sessions, so each result is matched to its request.
        fields = ("session_id", *fields)
    if replicas == 1:
        # One worker per role serves the requests in the same order under
        # either router, so completion-driven arrivals and reuse agree too.
        fields += ("arrival_time_ms", "reused_input_tokens")
    elif workload["source_type"] == "synthetic" and "concurrency" not in workload:
        fields += ("arrival_time_ms",)

    dynamo = _requests(
        DynamoReplayRunnerFactory,
        ReplaySpec(**{**vars(spec), "adapters": _adapters(router)}),
        fields,
    )
    engine = _requests(EngineReplayRunnerFactory, spec, fields)

    assert dynamo == engine
    assert len(dynamo) >= 12
    if trace:
        assert {request[:2] for request in dynamo} == {
            (f"session-{session}", turn) for session in range(4) for turn in range(3)
        }


@pytest.mark.parametrize(
    ("attention_dp", "nextn"),
    [(1, 0), (2, 0), (1, 2)],
    ids=["plain", "attention-dp", "speculative"],
)
def test_both_stacks_price_ais_passes_alike(attention_dp: int, nextn: int) -> None:
    model = {
        "backend": "vllm",
        "system": "h200_sxm",
        "backend_version": "current",
        "model": "Qwen/Qwen3-32B",
        "tp": 1,
        "attention_dp": attention_dp,
        "worker_type": "aggregated",
        "kv_block_size": 64,
        "nextn": nextn,
        "estimation_mode": "op_level",
    }
    engine_args = _engine_args(
        block_size=64,
        num_gpu_blocks=4096,
        max_num_batched_tokens=1024,
        max_num_seqs=32,
        dp_size=attention_dp,
        timing_model={"type": "external", "provider": "aic", "config": model},
    )
    if nextn:
        engine_args.update(aic_nextn=nextn, aic_nextn_accept_rates="0.7,0.5,0,0,0")
    spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg",
            backend="vllm",
            backend_version="current",
            agg_engine_args=engine_args,
            num_workers=1,
        ),
        # Prompts longer than the token budget arrive while earlier requests
        # decode, so passes mix prefill chunks with decode work.
        workload={
            "source_type": "synthetic",
            "isl": 2000,
            "osl": 32,
            "request_count": 24,
            "load_type": "poisson",
            "request_rate": 8.0,
            "arrival_seed": 7,
        },
        goal={"target": "throughput"},
    )
    fields = ("arrival_time_ms", "ttft_ms", "e2e_latency_ms")

    dynamo = _requests(DynamoReplayRunnerFactory, spec, fields)
    engine = _requests(EngineReplayRunnerFactory, spec, fields)

    assert len(dynamo) == len(engine) == 24
    for request, expected in zip(dynamo, engine):
        assert request == pytest.approx(expected, rel=1e-6)
