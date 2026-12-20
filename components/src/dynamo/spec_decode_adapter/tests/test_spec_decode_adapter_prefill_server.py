# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The draft prefill server's registration wrapper."""

import pytest

from dynamo._core import Context
from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import BackendProtocol
from dynamo.spec_decode_adapter.prefill_server import DraftPrefillServerEngine

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.parametrize(
    "address, published",
    [
        ("10.0.0.1:7000", "10.0.0.1:7000"),
        ('{"host": "10.0.0.1", "port": 7000}', {"host": "10.0.0.1", "port": 7000}),
    ],
)
async def test_the_wrapper_registers_a_draft_prefill_server(address, published):
    engine, config = await DraftPrefillServerEngine.from_args(
        ["--model-name", "draft-model", "--server-address", address]
    )
    assert config.disaggregation_mode == DisaggregationMode.PREFILL
    assert config.served_model_name == "draft-model"
    assert config.enable_kv_routing is False

    registration = await engine.start(0)
    assert registration.model == "draft-model"
    assert registration.runtime_data == {"spec_decode_draft_prefill_server": published}
    assert registration.llm.model_role == "draft"
    assert registration.llm.disagg_spec_decode == {"version": 1}
    assert registration.llm.draft_decoder is None


async def test_the_wrapper_serves_no_requests():
    engine, _ = await DraftPrefillServerEngine.from_args(
        ["--model-name", "draft-model", "--server-address", "s1"]
    )
    with pytest.raises(BackendProtocol):
        await anext(engine.generate({"token_ids": [1]}, Context()))
