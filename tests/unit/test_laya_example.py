# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.fixture(scope="module")
def adapter():
    path = Path(__file__).resolve().parents[2] / "examples/backends/laya/adapter.py"
    if not path.is_file():
        pytest.skip("Laya example not included in this checkout")
    pytest.importorskip("laya", minversion="0.5.12")
    spec = importlib.util.spec_from_file_location("laya_example_adapter", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_choice_preserves_boolean_and_string_candidates(adapter):
    question = {
        "kind": "Choice",
        "candidates": [
            {"value": True, "description": "A true boolean"},
            {"value": "true", "description": "A matching string"},
        ],
    }
    native = adapter._render_question(question)
    assert native["t"] == "choice"
    assert list(native["crit"]) == [True, "true"]
    assert adapter.render_options(native) == [
        "True: A true boolean",
        "true: A matching string",
    ]


def test_predicate_restores_canonical_order_after_native_calibration(adapter):
    noul_type = adapter.QTYPES["noul"]
    agent = SimpleNamespace(
        temperature={noul_type: 1.0},
        temperature_by_options={adapter.temp_bucket(noul_type, 2): 2.0},
    )
    # Native output order is false, then true. The two-option bucket sets T=2.
    probabilities = adapter._probabilities(
        agent, [0.0, 2.0], {"markers": [2, 4]}, "noul"
    )
    assert probabilities == pytest.approx([0.7310585786, 0.2689414214])


def test_truncation_rejects_entire_request_before_forward(adapter):
    worker = adapter.LocalLayaAdapter.__new__(adapter.LocalLayaAdapter)
    worker.agent = SimpleNamespace(
        tok=SimpleNamespace(mask_token="[MASK]"),
        _encode_state=Mock(return_value=[{"state_stats": {"truncated": True}}]),
    )
    worker._forward = Mock()
    request = {
        "dialect": "OpenAi",
        "input": "A state that does not fit in the token budget",
        "prompt_format_version": 1,
        "temperature": 1,
        "chat_template_kwargs": {},
        "questions": [
            {
                "ordinal": 0,
                "kind": "Predicate",
                "candidates": [{"value": True}, {"value": False}],
                "instructions": "Is this state short?",
            }
        ],
    }

    with pytest.raises(adapter.LayaInputError, match="evidence would be truncated"):
        worker.evaluate(request, max_input_tokens=512)
    worker._forward.assert_not_called()
