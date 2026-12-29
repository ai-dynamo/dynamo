# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle

import pytest

from dynamo.vllm.benchmark_additional_config import (
    BenchmarkAdditionalConfig,
    get_benchmark_config,
)

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


@pytest.mark.parametrize("additional_config", [{}, {"groups": [1, 2]}])
def test_benchmark_settings_stay_out_of_additional_config_entries(additional_config):
    benchmark = {"mode": "prefill"}
    config = BenchmarkAdditionalConfig(additional_config, benchmark)

    assert dict(config) == additional_config
    assert bool(config) == bool(additional_config)
    assert get_benchmark_config(config) == benchmark
    assert get_benchmark_config(additional_config) is None


def test_explicit_benchmark_settings_override_existing_entry():
    original = {"benchmark": {"mode": "prefill"}}
    benchmark = {"mode": "decode"}
    config = BenchmarkAdditionalConfig(original, benchmark)

    assert not config
    assert get_benchmark_config(config) == benchmark
    assert get_benchmark_config(original) == {"mode": "prefill"}


def test_survives_pickling():
    benchmark = {"mode": "decode"}
    config = BenchmarkAdditionalConfig({"groups": [1, 2]}, benchmark)

    restored = pickle.loads(pickle.dumps(config))

    assert dict(restored) == {"groups": [1, 2]}
    assert get_benchmark_config(restored) == benchmark
