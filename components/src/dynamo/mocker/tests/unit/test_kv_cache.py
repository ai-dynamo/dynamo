# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamo.mocker.utils import kv_cache

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.unit,
]


@pytest.mark.parametrize(
    ("head_config", "expected_bytes"),
    [
        pytest.param({"head_dim": 256}, 344_064, id="explicit-head-dim"),
        pytest.param({"head_dim": None}, 301_056, id="null-head-dim"),
    ],
)
def test_compute_kv_bytes_uses_explicit_head_dim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    head_config: dict[str, int | None],
    expected_bytes: int,
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 42,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "hidden_size": 3584,
                "torch_dtype": "bfloat16",
                **head_config,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "transformers", None)

    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) == expected_bytes


def test_compute_kv_bytes_uses_explicit_head_dim_from_autoconfig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def from_pretrained(model_path: str, **kwargs: object) -> SimpleNamespace:
        assert model_path == "org/model"
        return SimpleNamespace(
            num_hidden_layers=42,
            num_attention_heads=16,
            num_key_value_heads=8,
            hidden_size=3584,
            head_dim=256,
            torch_dtype="bfloat16",
        )

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=from_pretrained)),
    )

    assert kv_cache.compute_kv_bytes_per_token("org/model") == 344_064


@pytest.mark.parametrize(
    "invalid_head_dim",
    [
        pytest.param("256", id="str"),
        pytest.param(128.5, id="float"),
        pytest.param(True, id="bool"),
        pytest.param(0, id="zero"),
        pytest.param(-64, id="negative"),
    ],
)
def test_compute_kv_bytes_rejects_invalid_head_dim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invalid_head_dim: object,
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 42,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "hidden_size": 3584,
                "head_dim": invalid_head_dim,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "transformers", None)

    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) is None
