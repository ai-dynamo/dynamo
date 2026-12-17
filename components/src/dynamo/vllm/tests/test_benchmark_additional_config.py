# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle

import pytest

from dynamo.vllm.benchmark_additional_config import CompileNeutralAdditionalConfig

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


def test_benchmark_settings_leave_the_compile_factors():
    prefill = CompileNeutralAdditionalConfig(
        groups=[1, 2], benchmark={"mode": "prefill", "output_path": "/a.json"}
    )
    decode = CompileNeutralAdditionalConfig(
        groups=[1, 2], benchmark={"mode": "decode", "output_path": "/b.json"}
    )
    assert prefill.compile_factors() == decode.compile_factors() == {"groups": [1, 2]}
    assert prefill["benchmark"]["mode"] == "prefill"


def test_other_keys_stay_in_the_compile_factors():
    assert CompileNeutralAdditionalConfig(a=1).compile_factors() != (
        CompileNeutralAdditionalConfig(a=2).compile_factors()
    )


def test_survives_pickling():
    config = pickle.loads(pickle.dumps(CompileNeutralAdditionalConfig(benchmark={})))
    assert isinstance(config, CompileNeutralAdditionalConfig)
