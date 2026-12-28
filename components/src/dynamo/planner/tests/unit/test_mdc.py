# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the shared MDC helpers.

These cover the pure transform shared by KubernetesConnector and
VirtualConnector (see PR #8042 review): parsing ``card_json`` /
``runtime_config`` into ``WorkerInfo``, the prefill/decode heuristic,
and the LoRA-card filter.
"""

import pytest

from dynamo.planner.config.defaults import SubComponentType
from dynamo.planner.connectors.mdc import (
    MdcEntry,
    is_model_card,
    is_prefill_card,
    select_entry,
    worker_info_from_mdc,
)
from dynamo.planner.core.types import PrefillKVAllocation

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


# ── is_model_card ──────────────────────────────────────────────────


class TestIsModelCard:
    def test_model_wrapper_accepted(self):
        assert is_model_card({"type": "Model"})

    def test_lora_wrapper_rejected(self):
        assert not is_model_card({"type": "LoRA"})

    def test_missing_type_rejected(self):
        assert not is_model_card({})

    @pytest.mark.parametrize(
        "wrapper",
        [
            {"type": "Model", "model_suffix": "adapter"},
            {"type": "Model", "model_suffix": ""},
            {"type": "Model", "card_json": {"lora": {"name": "adapter"}}},
            {"type": "Model", "card_json": {"lora": {}}},
        ],
    )
    def test_runtime_adapter_registration_rejected(self, wrapper):
        assert not is_model_card(wrapper)

    def test_null_adapter_fields_are_base_model(self):
        assert is_model_card(
            {"type": "Model", "model_suffix": None, "card_json": {"lora": None}}
        )


# ── is_prefill_card ────────────────────────────────────────────────


class TestIsPrefillCard:
    # The prefill role is carried by the card's `worker_type` field.

    def test_worker_type_prefill(self):
        assert is_prefill_card({"worker_type": "prefill"})

    def test_worker_type_decode(self):
        assert not is_prefill_card({"worker_type": "decode"})

    def test_worker_type_aggregated(self):
        assert not is_prefill_card({"worker_type": "aggregated"})

    def test_worker_type_case_insensitive(self):
        assert is_prefill_card({"worker_type": "Prefill"})
        assert is_prefill_card({"worker_type": "PREFILL"})

    def test_missing_worker_type_defaults_to_not_prefill(self):
        assert not is_prefill_card({})

    def test_null_worker_type_is_not_prefill(self):
        # A missing/legacy card serializes worker_type as null -> Python None.
        assert not is_prefill_card({"worker_type": None})


# ── worker_info_from_mdc ──────────────────────────────────────────


def _card(worker_type: str = "decode", **runtime_config_overrides) -> dict:
    """Build a minimal realistic card_json payload."""
    return {
        "display_name": "meta-llama/Llama-3.1-8B",
        "model_type": 2,  # Completions
        "worker_type": worker_type,
        "kv_cache_block_size": 16,
        "architectural_max_context_length": 32768,
        "runtime_config": {
            "total_kv_blocks": 1024,
            "max_num_seqs": 256,
            "max_num_batched_tokens": 8192,
            "context_length": 8192,
            **runtime_config_overrides,
        },
    }


class TestWorkerInfoFromMdc:
    def test_happy_path_populates_all_fields(self):
        entry = MdcEntry(
            card_json=_card(),
            component="backend",
            endpoint="generate",
        )
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.model_name == "meta-llama/Llama-3.1-8B"
        assert info.component_name == "backend"
        assert info.endpoint == "generate"
        assert info.total_kv_blocks == 1024
        assert info.max_num_seqs == 256
        assert info.max_num_batched_tokens == 8192
        assert info.kv_cache_block_size == 16
        assert info.context_length == 8192

    @pytest.mark.parametrize(
        ("allocation", "expected"),
        [
            ({"block_size": 16, "max_admission_blocks": None}, PrefillKVAllocation(16)),
            (
                {"block_size": 16, "max_admission_blocks": 261, "reserved_blocks": 1},
                PrefillKVAllocation(16, max_admission_blocks=261, reserved_blocks=1),
            ),
            (
                {
                    "block_size": 16,
                    "max_admission_blocks": None,
                    "reserved_blocks": 1,
                    "lookahead_tokens": 4,
                    "watermark": 0.25,
                },
                PrefillKVAllocation(
                    16, reserved_blocks=1, lookahead_tokens=4, watermark=0.25
                ),
            ),
            ({"block_size": 16}, None),
        ],
    )
    def test_prefill_kv_allocation_metadata(self, allocation, expected):
        entry = MdcEntry(
            card_json=_card(runtime_data={"prefill_kv_allocation": allocation}),
            component="backend",
            endpoint="generate",
        )
        info = worker_info_from_mdc(entry, SubComponentType.PREFILL, backend="vllm")
        assert info.prefill_kv_allocation == expected

    @pytest.mark.parametrize("mixed_chunk", [True, False, None])
    def test_sglang_mixed_chunk_metadata(self, mixed_chunk):
        chunk = 256 if mixed_chunk else 0
        runtime_data = {"prefill_page_size": 64}
        if mixed_chunk is not None:
            runtime_data.update(
                enable_mixed_chunk=mixed_chunk, prefill_chunk_size=chunk
            )
        entry = MdcEntry(
            card_json=_card(runtime_data=runtime_data),
            component="backend",
            endpoint="generate",
        )
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="sglang")
        assert info.sglang_mixed_chunk is mixed_chunk
        assert info.sglang_prefill_chunk_size == (
            None if mixed_chunk is None else chunk
        )
        assert info.sglang_prefill_page_size == 64

    def test_runtime_data_spec_decode_nextn_populates_worker_info(self):
        entry = MdcEntry(
            card_json=_card(
                runtime_data={
                    "spec_decode": {
                        "nextn": 2,
                        "method": "eagle3",
                        "source": "backend_config",
                    }
                }
            ),
            component="backend",
            endpoint="generate",
        )
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.speculative_nextn == 2

    @pytest.mark.parametrize(
        "runtime_data",
        [
            {},
            {"spec_decode": {}},
            {"spec_decode": {"nextn": 0}},
            {"spec_decode": {"nextn": "bad"}},
        ],
    )
    def test_invalid_spec_decode_nextn_is_ignored(self, runtime_data):
        entry = MdcEntry(card_json=_card(runtime_data=runtime_data))
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.speculative_nextn is None

    def test_missing_wrapper_fields_fall_back_to_defaults(self):
        entry = MdcEntry(card_json=_card())
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        # From VllmComponentName
        assert info.component_name == "backend"
        assert info.endpoint == "generate"
        assert info.k8s_name == "decode"

    def test_prefill_defaults(self):
        entry = MdcEntry(card_json=_card(worker_type="prefill"))
        info = worker_info_from_mdc(entry, SubComponentType.PREFILL, backend="vllm")
        assert info.component_name == "prefill"
        assert info.k8s_name == "prefill"

    def test_model_name_fallback_invoked_when_card_missing(self):
        card = _card()
        del card["display_name"]
        entry = MdcEntry(card_json=card)

        info = worker_info_from_mdc(
            entry,
            SubComponentType.DECODE,
            backend="vllm",
            model_name_fallback=lambda: "from-dgd-args",
        )
        assert info.model_name == "from-dgd-args"

    def test_model_name_fallback_not_invoked_when_card_has_it(self):
        called = []
        entry = MdcEntry(card_json=_card())

        info = worker_info_from_mdc(
            entry,
            SubComponentType.DECODE,
            backend="vllm",
            model_name_fallback=lambda: (called.append(1), "other")[1],
        )
        assert info.model_name == "meta-llama/Llama-3.1-8B"
        assert not called

    def test_k8s_name_override(self):
        entry = MdcEntry(card_json=_card())
        info = worker_info_from_mdc(
            entry,
            SubComponentType.DECODE,
            backend="vllm",
            k8s_name_override="custom-decode-svc",
        )
        assert info.k8s_name == "custom-decode-svc"

    def test_partial_runtime_config_populates_available_fields(self):
        card = _card()
        del card["runtime_config"]["max_num_seqs"]
        entry = MdcEntry(card_json=card)
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.max_num_batched_tokens == 8192
        assert info.max_num_seqs is None

    def test_missing_runtime_config(self):
        card = _card()
        del card["runtime_config"]
        entry = MdcEntry(card_json=card)
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.max_num_batched_tokens is None
        assert info.total_kv_blocks is None
        # Non-runtime_config fields still populate
        assert info.kv_cache_block_size == 16
        assert info.context_length == 32768

    def test_non_dict_runtime_config_treated_as_missing(self):
        card = _card()
        card["runtime_config"] = "not-a-dict"
        entry = MdcEntry(card_json=card)
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.max_num_batched_tokens is None
        assert info.total_kv_blocks is None
        assert info.max_num_seqs is None
        assert info.context_length == 32768

    def test_runtime_context_zero_does_not_fall_back(self):
        entry = MdcEntry(card_json=_card(context_length=0))
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.context_length == 0

    def test_empty_card_json(self):
        entry = MdcEntry(card_json={})
        info = worker_info_from_mdc(entry, SubComponentType.DECODE, backend="vllm")
        assert info.component_name == "backend"
        assert info.max_num_batched_tokens is None
        assert info.model_name is None

    def test_fallback_exception_produces_none_model_name(self):
        card = _card()
        del card["display_name"]
        entry = MdcEntry(card_json=card)

        def _raise():
            raise RuntimeError("boom")

        info = worker_info_from_mdc(
            entry,
            SubComponentType.DECODE,
            backend="vllm",
            model_name_fallback=_raise,
        )
        assert info.model_name is None


# ── select_entry ───────────────────────────────────────────────────


class TestSelectEntry:
    def test_selects_prefill_entry(self):
        entries = [
            MdcEntry(card_json={**_card(), "model_type": 2}, component="backend"),
            MdcEntry(card_json=_card(worker_type="prefill"), component="prefill"),
        ]
        hit = select_entry(entries, SubComponentType.PREFILL)
        assert hit is not None
        assert hit.component == "prefill"

    def test_selects_decode_entry(self):
        entries = [
            MdcEntry(card_json={**_card(), "model_type": 2}, component="backend"),
            MdcEntry(card_json=_card(worker_type="prefill"), component="prefill"),
        ]
        hit = select_entry(entries, SubComponentType.DECODE)
        assert hit is not None
        assert hit.component == "backend"

    def test_component_filter_skips_mismatched(self):
        # Simulates a LoRA wrapper that slipped past is_model_card but points
        # at a different component — should be skipped when we know the
        # expected component.
        entries = [
            MdcEntry(card_json={**_card(), "model_type": 2}, component="lora-adapter"),
            MdcEntry(card_json={**_card(), "model_type": 2}, component="backend"),
        ]
        hit = select_entry(
            entries, SubComponentType.DECODE, expected_component="backend"
        )
        assert hit is not None
        assert hit.component == "backend"

    def test_returns_none_when_no_match(self):
        entries = [
            MdcEntry(card_json={**_card(), "model_type": 2}, component="backend"),
        ]
        assert select_entry(entries, SubComponentType.PREFILL) is None
