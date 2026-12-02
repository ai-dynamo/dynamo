# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS

import pytest

from dynamo.vllm.prefill_progress import ConfirmedPrefill, attach_booking

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.vllm,
]


def test_progress_uses_confirmed_chunk_and_original_attempt():
    progress = ConfirmedPrefill()
    params = NS(extra_args=None)
    attach_booking(params, "router-id", {"progress_booking": (12, 9)})
    request = NS(num_prompt_tokens=40, num_preemptions=0, sampling_params=params)
    active = {"engine-id": request}
    output = NS(
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        scheduled_new_reqs=[NS(req_id="engine-id", num_computed_tokens=12)],
        num_scheduled_tokens={"engine-id": 4},
    )
    if progress.page is None:
        pytest.skip("Linux shared progress pages unavailable")
    try:
        progress.scheduled(output, active)
        assert (
            progress.confirmed(
                output, NS(kv_connector_output=None, req_id_to_index={}), active, 0
            )
            is None
        )
        progress.scheduled(output, active)
        row = progress.confirmed(
            output,
            NS(kv_connector_output=None, req_id_to_index={"engine-id": 0}),
            active,
            0,
        )
        assert row["attempts"] == [("router-id", 12, 9, 24)]
        original = bytes(progress.page[:8])
        progress.invalidate()
        assert progress.page[:8] != original
        progress.resume_snapshot()
        assert progress.page[:8] == original
        request.num_preemptions += 1
        assert (
            progress.confirmed(
                output, NS(kv_connector_output=None, req_id_to_index={}), active, 0
            )
            is None
        )
    finally:
        progress.close()


def test_unavailable_progress_page_preserves_native_fallback(monkeypatch):
    monkeypatch.setattr("dynamo.vllm.prefill_progress.fcntl", None)
    progress = ConfirmedPrefill()
    progress.invalidate()
    progress.scheduled(None, {})
    assert progress.confirmed(None, None, {}, 0) is None
    assert not progress.pending
    progress.close()


def test_completed_prompt_stays_at_zero_during_decode():
    progress = ConfirmedPrefill()
    if progress.page is None:
        pytest.skip("Linux shared progress pages unavailable")
    try:
        params = NS(extra_args=None)
        attach_booking(params, "tracked", {"progress_booking": (12, 1)})
        active = {
            "tracked": NS(
                num_prompt_tokens=8, num_preemptions=0, sampling_params=params
            ),
            "unbooked": NS(sampling_params=None),
        }
        output = NS(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=NS(
                req_ids=["tracked", "unbooked"], num_computed_tokens=[4, 0]
            ),
            num_scheduled_tokens={"tracked": 4, "unbooked": 1},
        )
        result = NS(kv_connector_output=None, req_id_to_index={"tracked": 0})
        progress.scheduled(output, active)
        assert progress.confirmed(output, result, active, 0)["attempts"] == [
            ("tracked", 12, 1, 0)
        ]
        output.scheduled_cached_reqs.num_computed_tokens[0] = 8
        progress.scheduled(output, active)
        assert progress.confirmed(output, result, active, 0)["attempts"] == [
            ("tracked", 12, 1, 0)
        ]
        del active["tracked"]
        assert progress.confirmed(output, result, active, 0) is None
    finally:
        progress.close()
