# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS

from dynamo.vllm.prefill_progress import ConfirmedPrefill, attach_booking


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
    assert progress.page is not None
    try:
        progress.scheduled(output, active)
        assert progress.confirmed(output, NS(req_id_to_index={}), active, 0) is None
        progress.scheduled(output, active)
        row = progress.confirmed(
            output, NS(req_id_to_index={"engine-id": 0}), active, 0
        )
        assert row["attempts"] == [("router-id", 12, 9)]
        assert row["remaining"] == 24
        original = bytes(progress.page[:8])
        progress.invalidate()
        assert progress.page[:8] != original
        progress.resume_snapshot()
        assert progress.page[:8] == original
        request.num_preemptions += 1
        assert progress.confirmed(output, NS(req_id_to_index={}), active, 0) is None
    finally:
        progress.close()
