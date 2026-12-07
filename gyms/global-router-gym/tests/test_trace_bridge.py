# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AIPerf-to-Agentic-Mooncake trace bridge and multi-model resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from global_router_gym.loaders import load_scenario
from global_router_gym.trace_bridge import (
    AGENTIC_MOONCAKE_SCHEMA,
    bridge_jsonl_trace_to_agentic_mooncake,
    synthesize_agentic_mooncake_rows,
)

GYM_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
@pytest.mark.pre_merge
def test_synthesize_agentic_mooncake_preserves_prefix_growth():
    spec = load_scenario(GYM_ROOT / "scenarios" / "04_affinity_vs_balancing.yaml")
    header, rows = synthesize_agentic_mooncake_rows(
        spec.traffic.streams[0], block_size=64, max_sessions=5
    )
    assert header["schema"] == AGENTIC_MOONCAKE_SCHEMA
    assert header["block_size"] == 64
    assert len(rows) == 5 * 15

    # Turns within a session strictly grow their prefix hash chain and depend on the prior turn
    sess0 = [r for r in rows if r["session_id"] == rows[0]["session_id"]]
    assert sess0[0]["depends_on"] == []
    for prev, curr in zip(sess0, sess0[1:]):
        assert curr["depends_on"] == [prev["request_id"]]
        assert curr["hash_ids"][: len(prev["hash_ids"])] == prev["hash_ids"]
        assert len(curr["hash_ids"]) > len(prev["hash_ids"])


@pytest.mark.unit
@pytest.mark.pre_merge
def test_bridge_jsonl_maps_multi_model_trace(tmp_path: Path):
    spec = load_scenario(
        GYM_ROOT / "scenarios" / "07_isp_multi_tenant_multi_region.yaml"
    )
    coding_stream = spec.traffic.streams[
        0
    ]  # from_trace: claude-sonnet->frontier-70b, claude-haiku->fast-8b

    src_trace = tmp_path / "tracelab_sample.jsonl"
    src_trace.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "session_id": "s1",
                        "model": "claude-sonnet",
                        "input_length": 512,
                        "output_length": 64,
                        "hash_ids": [1, 2, 3, 4],
                    }
                ),
                json.dumps(
                    {
                        "session_id": "s1",
                        "model": "claude-haiku",
                        "input_length": 768,
                        "output_length": 32,
                        "hash_ids": [1, 2, 3, 4, 5, 6],
                    }
                ),
                json.dumps(
                    {
                        "session_id": "s2",
                        "model": "unknown-model",
                        "input_length": 256,
                        "output_length": 16,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_path = bridge_jsonl_trace_to_agentic_mooncake(
        src_trace, tmp_path / "bridged.jsonl", stream=coding_stream, block_size=64
    )
    lines = [
        json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()
    ]
    assert lines[0]["schema"] == AGENTIC_MOONCAKE_SCHEMA
    rows = lines[1:]
    assert [r["model"] for r in rows] == ["frontier-70b", "fast-8b", "frontier-70b"]
    assert rows[1]["depends_on"] == [rows[0]["request_id"]]
    assert rows[2]["hash_ids"]  # synthesized when absent in raw trace
