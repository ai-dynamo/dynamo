# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline replay of a users schedule through a policy file with a request classifier."""

import json

import pytest

from dynamo.llm import KvRouterConfig
from dynamo.replay.api import run_traffic_replay

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
]

_USERS = 4


def _engine(worker_type: str) -> dict:
    return {
        "engine": {
            "worker_type": worker_type,
            "block_size": 4,
            "num_gpu_blocks": 128,
            "max_num_batched_tokens": 64,
            "kv_cache_bytes_per_token": 2048,
            "native_host_offload": {
                "num_host_blocks": 256,
                "scope": "cluster_shared",
                "kv_layout_id": "test",
            },
        }
    }


def _replay(tmp_path, classifier: dict, **settings):
    (tmp_path / "templates.jsonl").write_text(
        '{"schema":"aisim.users.templates","block_size":4,"templates":1}\n'
        '{"i":0,"blocks":3,"nodes":[["t0r0","main",12,4,0.0,[],-1,0,[0,1,2]]]}\n'
    )
    schedule = tmp_path / "schedule.json"
    user = {"cls": "default", "tenant": "a", "entries": [{"tmpl": 0}, {"tmpl": 0}]}
    schedule.write_text(
        json.dumps(
            {
                "schema": "aisim.users.schedule",
                "horizon_s": 60.0,
                "client_headers": True,
                "templates": "templates.jsonl",
                "plan": [user] * _USERS,
            }
        )
    )
    policy = tmp_path / "policy.yaml"
    policy.write_text(json.dumps({"request_classifier": classifier}))
    return run_traffic_replay(
        # The schedule replaces this traffic.
        {
            "source_type": "synthetic",
            "load_type": "concurrency",
            "concurrency": 1,
            "isl": 12,
            "osl": 4,
            "request_count": 1,
        },
        prefill_engine_args=_engine("prefill"),
        decode_engine_args=_engine("decode"),
        num_prefill_workers=2,
        num_decode_workers=2,
        router_mode="kv_router",
        router_config=KvRouterConfig(
            router_policy_config=str(policy), shared_cache_type="vllm_mooncake"
        ),
        capture_per_request=True,
        deterministic=True,
        users_schedule=schedule,
        refusal_log_path=tmp_path / "refusals.jsonl",
        **settings,
    )


def test_users_replay_runs_a_shipped_classifier(tmp_path):
    classifier = {"type": "output_length_prediction"}
    report = _replay(tmp_path, classifier, overlap_refresh_after_s=10.0)
    assert report.summary["completed_requests"] == 2 * _USERS
    log = [json.loads(line) for line in (tmp_path / "refusals.jsonl").open()]
    assert [row["kind"] for row in log] == ["offer"] * 2 * _USERS

    slower = _replay(tmp_path, classifier, handoff_latency_ms=110.0)
    added_ms = [
        with_latency["e2e_latency_ms"] - without["e2e_latency_ms"]
        for with_latency, without in zip(slower.per_request, report.per_request)
    ]
    assert all(ms > 100.0 for ms in added_ms), added_ms


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"handoff_latency_ms": -1.0}, "handoff_latency_ms must be finite"),
        ({"overlap_refresh_after_s": -1.0}, "overlap_refresh_after_s"),
    ],
)
def test_users_replay_rejects_a_negative_time(tmp_path, settings, match):
    with pytest.raises(ValueError, match=match):
        _replay(tmp_path, {"type": "output_length_prediction"}, **settings)
