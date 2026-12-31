# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_canonical_capacity_forwards_scheduler_options(monkeypatch):
    import aisim.capacity

    from dynamo._internal.ais import estimate_canonical_num_gpu_blocks

    calls = []

    def materialize(raw):
        calls.append(raw)
        return {**raw, "num_gpu_blocks": 123}

    monkeypatch.setattr(aisim.capacity, "materialize_aic_num_gpu_blocks", materialize)
    config = {
        "model": "model",
        "system": "h200_sxm",
        "backend": "vllm",
        "worker_type": "aggregated",
        "systems_paths": ["first", "second"],
    }
    assert (
        estimate_canonical_num_gpu_blocks(config, block_size=64, max_num_seqs=128)
        == 123
    )
    assert calls == [
        {
            "block_size": 64,
            "max_num_seqs": 128,
            "timing_model": {
                "type": "external",
                "provider": "aic",
                "config": {
                    **config,
                    "estimation_mode": "auto",
                    "fallback_policy": "deny",
                },
            },
        }
    ]


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("resolved", [False, True])
def test_resolved_capacity_skips_pin_verification(monkeypatch, resolved, pinned):
    import aisim.capacity
    from aisim_core.data.ensure import ensuring

    from dynamo._internal import ais

    resolver_calls = []
    prepared = []

    def resolve(config):
        resolver_calls.append(config)
        return dict(config)

    def materialize(raw):
        prepared.append(ensuring())
        return {**raw, "num_gpu_blocks": 123}

    monkeypatch.delenv("AISIM_DATASET", raising=False)
    if pinned:
        monkeypatch.setenv("AISIM_DATA_LOCAL", "/pinned")
    else:
        monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.setattr(ais, "resolve_config_systems_paths", resolve)
    monkeypatch.setattr(aisim.capacity, "materialize_aic_num_gpu_blocks", materialize)
    config = {"model": "model", "system": "h200_sxm", "backend": "vllm"}
    assert ais.estimate_canonical_num_gpu_blocks(config, resolved=resolved) == 123
    assert len(resolver_calls) == (0 if resolved else 1)
    # Only a verified environment pin skips best_available's own dataset lookup.
    assert prepared == [resolved and pinned]
    assert not ensuring()
