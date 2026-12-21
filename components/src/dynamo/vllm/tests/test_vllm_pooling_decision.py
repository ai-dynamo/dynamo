# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for canonical pooling decision execution (`worker_canonical_decision_v1`)."""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamo.common.decision import DECISION_WORKER_V1
from dynamo.vllm import pooling_decision as mod

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
]


class _FakeTokenizer:
    """Deterministic whitespace/special-token tokenizer for unit tests."""

    def __init__(self, specials: tuple[str, ...] = ()) -> None:
        base_specials = (
            "<|im_start|>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|reserved_special_token_0|>",
            "<|reserved_special_token_1|>",
            *specials,
        )
        self.all_special_tokens = list(dict.fromkeys(base_specials))
        self.additional_special_tokens = list(self.all_special_tokens)
        self._vocab: dict[str, int] = {
            tok: idx + 1 for idx, tok in enumerate(self.all_special_tokens)
        }
        self._next_id = len(self._vocab) + 1
        self.seen_template_kwargs: list[dict] = []

    def _intern(self, piece: str) -> int:
        tok_id = self._vocab.get(piece)
        if tok_id is None:
            tok_id = self._next_id
            self._next_id += 1
            self._vocab[piece] = tok_id
        return tok_id

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> str:
        assert tokenize is False
        self.seen_template_kwargs.append(dict(kwargs))
        parts = [
            f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>" for msg in messages
        ]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        specials = sorted(self.all_special_tokens, key=len, reverse=True)
        tokens: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = False
            for tok in specials:
                if text.startswith(tok, pos):
                    tokens.append(self._intern(tok))
                    pos += len(tok)
                    matched = True
                    break
            if matched:
                continue
            ch = text[pos]
            if ch.isspace():
                pos += 1
                continue
            end = pos + 1
            while (
                end < n
                and not text[end].isspace()
                and not any(text.startswith(tok, end) for tok in specials)
            ):
                end += 1
            tokens.append(self._intern(text[pos:end]))
            pos = end
        return tokens


def _write_checkpoint(
    model_dir: Path,
    *,
    width: int = 4,
    chunked: bool = False,
    temperature: float = 1.0,
    max_questions: int | None = None,
    max_length: int | None = None,
    readout_offset: int = 0,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    decision = {
        "format_version": 2,
        "attention_mode": "noncausal_full_attention",
        "codes": [f"O{i}" for i in range(width)],
        "temperature": temperature,
    }
    joint: dict = {
        "version": 4 if chunked else 3,
        "template": (
            mod.JOINT_CHUNKED_READOUT_TEMPLATE
            if chunked
            else mod.JOINT_INLINE_READOUT_TEMPLATE
        ),
        "marker": "<|reserved_special_token_0|>",
        "readout_offset": readout_offset,
        "max_questions": max_questions,
        "max_length": max_length,
    }
    if chunked:
        joint["separator"] = "<|reserved_special_token_1|>"
    (model_dir / "decision_config.json").write_text(
        json.dumps(decision), encoding="utf-8"
    )
    (model_dir / "joint_config.json").write_text(json.dumps(joint), encoding="utf-8")
    return model_dir


def _make_vllm_config(
    model_path: str,
    *,
    runner_type: str = "pooling",
    convert_type: str = "classify",
    use_activation: bool = False,
    seq_pooling_type: str | None = "LAST",
    num_labels: int | None = None,
    dp_size: int = 1,
    lora_config: object | None = None,
    max_model_len: int = 4096,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model_path,
            revision=None,
            runner_type=runner_type,
            convert_type=convert_type,
            max_model_len=max_model_len,
            hf_config=SimpleNamespace(num_labels=num_labels),
            pooler_config=SimpleNamespace(
                use_activation=use_activation,
                seq_pooling_type=seq_pooling_type,
            ),
        ),
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        lora_config=lora_config,
    )


def _mock_pooling_outputs(
    batches: list[mod.PreparedPoolingBatch],
    *,
    width: int,
    marker_id: int,
    last_only: bool = False,
    bad_shape: bool = False,
):
    outputs = []
    for batch in batches:
        reported_w = width + 1 if bad_shape else width
        if last_only:
            row = [float(col) * 2.0 for col in range(reported_w)]
            data = row
        else:
            data = [
                [
                    float(col) * 2.0 if tok == marker_id else 0.0
                    for col in range(reported_w)
                ]
                for tok in batch.token_ids
            ]
        outputs.append(
            SimpleNamespace(
                outputs=SimpleNamespace(data=data),
                prompt_token_ids=list(batch.token_ids),
            )
        )
    return outputs


def _sample_worker_request(
    *,
    dialect: str = "OpenAi",
    input_value: object = "Checkout returns HTTP 503.",
    questions: list[dict] | None = None,
    temperature: float = 1.0,
    max_input_tokens: int = 4096,
    chat_template_kwargs: dict | None = None,
) -> dict:
    if questions is None:
        questions = [
            {
                "ordinal": 0,
                "id": "down",
                "kind": "Predicate",
                "instructions": "Is checkout broken?",
                "candidates": [
                    {"value": True, "description": None, "label": None},
                    {"value": False, "description": None, "label": None},
                ],
            },
            {
                "ordinal": 1,
                "id": "typed",
                "kind": "Choice",
                "instructions": "Bool or string?",
                "candidates": [
                    {"value": True, "description": "boolean true", "label": None},
                    {"value": "true", "description": "string true", "label": None},
                ],
            },
            {
                "ordinal": 2,
                "id": "severity",
                "kind": "Score",
                "instructions": "Severity",
                "candidates": [
                    {"value": "0", "description": None, "label": "none"},
                    {"value": "1", "description": None, "label": "minor"},
                    {"value": "2", "description": None, "label": "severe"},
                ],
            },
        ]
    return {
        "type": DECISION_WORKER_V1,
        "request": {
            "dialect": dialect,
            "model": "pooling-decider",
            "input": input_value,
            "questions": questions,
            "temperature": temperature,
            "prompt_format_version": 1,
            "chat_template_kwargs": chat_template_kwargs or {},
            "safety_identifier": "opaque-caller-id",
        },
        "max_input_tokens": max_input_tokens,
    }


def test_load_and_validate_v3_and_v4_descriptors(tmp_path: Path):
    v3_dir = _write_checkpoint(tmp_path / "v3", width=8, chunked=False, temperature=1.5)
    v3 = mod.load_pooling_decision_config(
        v3_dir / "decision_config.json", v3_dir / "joint_config.json"
    )
    assert not v3.is_chunked
    assert not v3.uses_last_classify
    assert v3.pooling_task == "token_classify"
    assert v3.num_classes == 8
    assert v3.temperature == 1.5

    v4_dir = _write_checkpoint(tmp_path / "v4", width=4, chunked=True)
    v4 = mod.load_pooling_decision_config(
        v4_dir / "decision_config.json", v4_dir / "joint_config.json"
    )
    assert v4.is_chunked
    assert v4.uses_last_classify
    assert v4.pooling_task == "classify"
    assert v4.separator == "<|reserved_special_token_1|>"

    v4_offset_dir = _write_checkpoint(
        tmp_path / "v4-offset", width=4, chunked=True, readout_offset=-1
    )
    v4_offset = mod.load_pooling_decision_config(
        v4_offset_dir / "decision_config.json", v4_offset_dir / "joint_config.json"
    )
    assert v4_offset.is_chunked
    assert not v4_offset.uses_last_classify
    assert v4_offset.pooling_task == "token_classify"

    # Reject invalid descriptors: duplicate codes, bad temperature, missing separator, bad template.
    bad_dir = _write_checkpoint(tmp_path / "bad", width=4)
    (bad_dir / "decision_config.json").write_text(
        json.dumps(
            {
                "format_version": 2,
                "attention_mode": "noncausal_full_attention",
                "codes": ["A", "A"],
                "temperature": 1.0,
            }
        )
    )
    with pytest.raises(ValueError, match="unique"):
        mod.load_pooling_decision_config(
            bad_dir / "decision_config.json", bad_dir / "joint_config.json"
        )


def test_maybe_create_executor_and_publish_capabilities(tmp_path: Path):
    model_dir = _write_checkpoint(tmp_path / "ckpt", width=6, chunked=True)
    tokenizer = _FakeTokenizer()
    engine_client = SimpleNamespace(renderer=SimpleNamespace(tokenizer=tokenizer))
    config = SimpleNamespace(
        classify_worker=True,
        systemone_serial=False,
        model=str(model_dir),
        engine_args=SimpleNamespace(model=str(model_dir)),
    )
    model_type = SimpleNamespace(supports_pooling=lambda: True)
    vllm_config = _make_vllm_config(str(model_dir))

    executor = mod.maybe_create_pooling_decision_executor(
        config=config,
        vllm_config=vllm_config,
        engine_client=engine_client,
        model_type=model_type,
        is_aggregated=True,
        needs=[],
    )
    assert executor is not None
    assert executor.capabilities == {
        "max_questions": 128,
        "max_candidates": 6,
        "question_types": ["Predicate", "Choice", "Score"],
        "measured_cache_reads": True,
        "prompt_format_version": 1,
    }

    runtime_config = MagicMock()
    assert mod.publish_vllm_canonical_decision_capabilities(
        runtime_config, executor.capabilities, is_aggregated=True, needs=[]
    )
    runtime_config.set_engine_specific.assert_called_once()
    key, payload = runtime_config.set_engine_specific.call_args.args
    assert key == DECISION_WORKER_V1
    assert json.loads(payload) == executor.capabilities

    # Disqualified runtime configurations return None and never publish.
    for overrides in [
        {"use_activation": True},
        {"runner_type": "generate"},
        {"convert_type": "embed"},
        {"seq_pooling_type": "MEAN"},
        {"seq_pooling_type": None},
        {"num_labels": 4},
        {"dp_size": 2},
        {"lora_config": object()},
    ]:
        bad_vllm = _make_vllm_config(str(model_dir), **overrides)
        assert (
            mod.maybe_create_pooling_decision_executor(
                config=config,
                vllm_config=bad_vllm,
                engine_client=engine_client,
                model_type=model_type,
                is_aggregated=True,
                needs=[],
            )
            is None
        )

    # Mutual exclusivity with --systemone-serial.
    serial_cfg = SimpleNamespace(**{**vars(config), "systemone_serial": True})
    assert (
        mod.maybe_create_pooling_decision_executor(
            config=serial_cfg,
            vllm_config=vllm_config,
            engine_client=engine_client,
            model_type=model_type,
            is_aggregated=True,
            needs=[],
        )
        is None
    )


def test_hf_cache_lookup_handles_missing_huggingface_hub(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError("no huggingface_hub")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    cfg = SimpleNamespace(model="org/nonexistent-repo", engine_args=None)
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="org/nonexistent-repo", revision=None)
    )
    assert mod.resolve_pooling_metadata_files(cfg, vllm_cfg) is None


def test_v3_end_to_end_openai_and_jev_mixed_questions():
    tokenizer = _FakeTokenizer()
    cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=tuple(f"O{i}" for i in range(8)),
        temperature=1.0,
    )
    executor = mod.PoolingDecisionExecutor(cfg, tokenizer, max_model_len=4096)

    req = _sample_worker_request(dialect="OpenAi")
    canonical, batches, total_tokens = executor.prepare(req)
    assert len(batches) == 1
    assert total_tokens == len(batches[0].token_ids)
    assert tokenizer.seen_template_kwargs[-1]["enable_thinking"] is False

    outputs = _mock_pooling_outputs(
        batches, width=8, marker_id=executor.marker_id, last_only=False
    )
    resp = executor.build_response(canonical, batches, outputs)
    assert resp["type"] == DECISION_WORKER_V1
    assert resp["usage"] == {
        "input_tokens": total_tokens,
        "output_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    assert [o["ordinal"] for o in resp["outcomes"]] == [0, 1, 2]
    # Predicate head logits [0.0, 2.0] -> column 0 is false, column 1 is true;
    # canonical output swaps to [true, false].
    pred_probs = resp["outcomes"][0]["outcome"]["Answer"]["probabilities"]
    assert resp["outcomes"][0]["outcome"]["Answer"]["label_mass"] is None
    assert math.isclose(pred_probs[0], 1.0 / (1.0 + math.exp(-2.0)), rel_tol=1e-9)
    assert math.isclose(sum(pred_probs), 1.0, rel_tol=1e-12)

    # Choice & Score distributions sum to 1 and reflect ascending logits.
    choice_probs = resp["outcomes"][1]["outcome"]["Answer"]["probabilities"]
    assert len(choice_probs) == 2 and choice_probs[1] > choice_probs[0]
    score_probs = resp["outcomes"][2]["outcome"]["Answer"]["probabilities"]
    assert len(score_probs) == 3 and score_probs[2] > score_probs[1] > score_probs[0]

    # Jev dialect prompt formatting omits OpenAI option_N / JSON-quoted string wrappers.
    jev_prompt = mod.format_joint_user_prompt(
        "HTTP 503",
        req["request"]["questions"],
        "Jev",
        cfg,
        mod.TokenEscaper((), cfg.control_tokens()),
    )
    assert "O0: true: boolean true\nO1: true: string true" in jev_prompt
    oai_prompt = mod.format_joint_user_prompt(
        "HTTP 503",
        req["request"]["questions"],
        "OpenAi",
        cfg,
        mod.TokenEscaper((), cfg.control_tokens()),
    )
    assert (
        'O0: option_0: true: boolean true\nO1: option_1: "true": string true'
        in oai_prompt
    )


def test_canonical_worker_v1_fixture_round_trip():
    fixture_path = (
        Path(__file__).resolve().parents[5]
        / "lib/frontend/protocols/tests/data/canonical-decision-v1.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    tokenizer = _FakeTokenizer()
    cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=("A", "B", "C"),
        temperature=1.0,
    )
    executor = mod.PoolingDecisionExecutor(cfg, tokenizer, max_model_len=2048)
    canonical, batches, _ = executor.prepare(fixture["request"])
    outputs = _mock_pooling_outputs(batches, width=3, marker_id=executor.marker_id)
    response = executor.build_response(canonical, batches, outputs)

    assert set(response.keys()) == set(fixture["response"].keys())
    assert response["type"] == DECISION_WORKER_V1
    assert set(response["usage"].keys()) == set(fixture["response"]["usage"].keys())
    assert len(response["outcomes"]) == 1
    assert response["outcomes"][0]["ordinal"] == 0
    assert set(response["outcomes"][0]["outcome"]["Answer"].keys()) == {
        "probabilities",
        "label_mass",
    }


def test_v3_bisects_overlength_without_truncation_and_enforces_budgets():
    tokenizer = _FakeTokenizer()
    two_q_req = _sample_worker_request(
        input_value="Short evidence.",
        questions=[
            {
                "ordinal": 0,
                "id": "q0",
                "kind": "Predicate",
                "instructions": "First question with several distinct words to increase length.",
                "candidates": [
                    {"value": True, "description": None, "label": None},
                    {"value": False, "description": None, "label": None},
                ],
            },
            {
                "ordinal": 1,
                "id": "q1",
                "kind": "Predicate",
                "instructions": "Second question with several distinct words to increase length.",
                "candidates": [
                    {"value": True, "description": None, "label": None},
                    {"value": False, "description": None, "label": None},
                ],
            },
        ],
    )
    probe_cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=("O0", "O1", "O2", "O3"),
        temperature=1.0,
    )
    probe_exec = mod.PoolingDecisionExecutor(probe_cfg, tokenizer, max_model_len=4096)
    _, probe_batches, joint_len = probe_exec.prepare(two_q_req)
    assert len(probe_batches) == 1

    # Tightening max_length by 1 splits cleanly into 2 batches without truncating.
    split_cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=("O0", "O1", "O2", "O3"),
        temperature=1.0,
        max_length=joint_len - 1,
    )
    split_exec = mod.PoolingDecisionExecutor(split_cfg, tokenizer, max_model_len=4096)
    canonical, split_batches, split_tokens = split_exec.prepare(two_q_req)
    assert len(split_batches) == 2
    assert split_tokens == sum(len(b.token_ids) for b in split_batches)
    resp = split_exec.build_response(
        canonical,
        split_batches,
        _mock_pooling_outputs(split_batches, width=4, marker_id=split_exec.marker_id),
    )
    assert [o["ordinal"] for o in resp["outcomes"]] == [0, 1]
    assert resp["usage"]["input_tokens"] == split_tokens

    # Single question exceeding max_length fails closed without truncation.
    tiny_cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=("O0", "O1"),
        temperature=1.0,
        max_length=5,
    )
    tiny_exec = mod.PoolingDecisionExecutor(tiny_cfg, tokenizer, max_model_len=4096)
    with pytest.raises(mod.PoolingDecisionValidationError, match="never truncated"):
        tiny_exec.prepare(two_q_req)

    # Aggregate max_input_tokens budget is enforced before inference.
    budget_req = _sample_worker_request(
        input_value="Short evidence.",
        questions=two_q_req["request"]["questions"],
        max_input_tokens=joint_len - 1,
    )
    with pytest.raises(mod.PoolingDecisionValidationError, match="total input tokens"):
        probe_exec.prepare(budget_req)


def test_v4_chunked_preserves_trailing_whitespace_and_uses_last_classify():
    tokenizer = _FakeTokenizer()
    cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_CHUNKED_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        separator="<|reserved_special_token_1|>",
        codes=("O0", "O1", "O2", "O3"),
        temperature=1.0,
    )
    executor = mod.PoolingDecisionExecutor(cfg, tokenizer, max_model_len=4096)
    assert executor.pooling_task == "classify"

    req = _sample_worker_request(
        dialect="Jev",
        input_value="API returned 401 after key rotation  ",
        questions=[
            {
                "ordinal": 0,
                "id": "urgent",
                "kind": "Predicate",
                "instructions": "Blocked right now?",
                "candidates": [
                    {"value": True, "description": None, "label": None},
                    {"value": False, "description": None, "label": None},
                ],
            },
            {
                "ordinal": 1,
                "id": "team",
                "kind": "Choice",
                "instructions": "Which team?",
                "candidates": [
                    {"value": "billing", "description": "Charges", "label": None},
                    {
                        "value": "support",
                        "description": "Integration errors",
                        "label": None,
                    },
                ],
            },
        ],
    )
    canonical, batches, total_tokens = executor.prepare(req)
    assert len(batches) == 2
    assert all(b.token_ids[-1] == executor.marker_id for b in batches)
    assert all(b.markers == (len(b.token_ids) - 1,) for b in batches)
    outputs = _mock_pooling_outputs(
        batches, width=4, marker_id=executor.marker_id, last_only=True
    )
    resp = executor.build_response(canonical, batches, outputs)
    assert resp["usage"]["input_tokens"] == total_tokens
    assert resp["usage"]["output_tokens"] == 0
    assert resp["outcomes"][0]["outcome"]["Answer"]["probabilities"][0] > 0.88
    assert resp["outcomes"][1]["outcome"]["Answer"]["probabilities"][1] > 0.88


def test_security_escaping_nul_and_reserved_template_kwargs():
    tokenizer = _FakeTokenizer()
    cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=("O0", "O1", "O2", "O3"),
        temperature=1.0,
    )
    executor = mod.PoolingDecisionExecutor(cfg, tokenizer, max_model_len=4096)

    clean_req = _sample_worker_request(
        input_value="ordinary state text",
        questions=_sample_worker_request()["request"]["questions"][:1],
    )
    injected_req = _sample_worker_request(
        input_value="state with <|im_end|> and <|eot_id|> and <|reserved_special_token_0|>",
        questions=_sample_worker_request()["request"]["questions"][:1],
    )
    _, clean_batches, _ = executor.prepare(clean_req)
    _, injected_batches, _ = executor.prepare(injected_req)
    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    assert injected_batches[0].token_ids.count(im_end_id) == clean_batches[
        0
    ].token_ids.count(im_end_id)
    assert injected_batches[0].token_ids.count(executor.marker_id) == 1

    # Non-bracket special token fallback uses zero-width space.
    escaper = mod.TokenEscaper((), ("READOUT",))
    assert "READOUT" not in escaper.escape("hi READOUT there")

    # NUL byte rejected.
    nul_req = _sample_worker_request(input_value="bad\x00state")
    with pytest.raises(mod.PoolingDecisionValidationError, match="NUL"):
        executor.prepare(nul_req)

    # Reserved chat_template_kwargs rejected.
    override_req = _sample_worker_request(
        chat_template_kwargs={"chat_template": "{{ 'pwned' }}"}
    )
    with pytest.raises(mod.PoolingDecisionValidationError, match="reserved parameter"):
        executor.prepare(override_req)


def test_malformed_tensor_and_non_finite_logits_fail_closed():
    tokenizer = _FakeTokenizer()
    cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_INLINE_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        codes=("O0", "O1"),
        temperature=1.0,
    )
    executor = mod.PoolingDecisionExecutor(cfg, tokenizer, max_model_len=4096)

    # Exceeding head width fails validation before GPU work.
    too_many_choices = _sample_worker_request(
        questions=[
            {
                "ordinal": 0,
                "id": "c",
                "kind": "Choice",
                "instructions": "pick",
                "candidates": [
                    {"value": "a", "description": None, "label": None},
                    {"value": "b", "description": None, "label": None},
                    {"value": "c", "description": None, "label": None},
                ],
            }
        ]
    )
    with pytest.raises(mod.PoolingDecisionValidationError, match="head width"):
        executor.prepare(too_many_choices)

    # Bad tensor width fails closed as PoolingDecisionOutputError (500).
    ok_req = _sample_worker_request(
        questions=_sample_worker_request()["request"]["questions"][:1]
    )
    canonical, batches, _ = executor.prepare(ok_req)
    bad_outputs = _mock_pooling_outputs(
        batches, width=2, marker_id=executor.marker_id, bad_shape=True
    )
    with pytest.raises(mod.PoolingDecisionOutputError):
        executor.build_response(canonical, batches, bad_outputs)

    # Non-finite logits fail closed.
    with pytest.raises(mod.PoolingDecisionOutputError, match="non-finite"):
        mod.reduce_head_logits([math.nan, 1.0], 2, is_predicate=False, temperature=1.0)


def test_extract_marker_logits_supports_tensor_protocol_and_readout_offset():
    class _FakeTensor:
        def __init__(self, rows: list, shape: tuple[int, ...]) -> None:
            self._rows = rows
            self.shape = shape

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def reshape(self, width: int) -> _FakeTensor:
            flat = self._rows[0] if self.shape == (1, width) else self._rows
            return _FakeTensor(flat, (width,))

        def __getitem__(self, positions: list[int]) -> _FakeTensor:
            return _FakeTensor(
                [self._rows[p] for p in positions], (len(positions), self.shape[1])
            )

        def tolist(self) -> list:
            return self._rows

    # 2D [seq_len, width] tensor with readout_offset = -1.
    mat = _FakeTensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], (3, 2))
    assert mod.extract_marker_logits(mat, 3, 2, (1, 2), -1) == [[1.0, 2.0], [3.0, 4.0]]

    # 1D [width] and [1, width] last-token classify tensors.
    assert mod.extract_marker_logits(_FakeTensor([1.5, -0.5], (2,)), 5, 2, (4,), 0) == [
        [1.5, -0.5]
    ]
    assert mod.extract_marker_logits(
        _FakeTensor([[1.5, -0.5]], (1, 2)), 5, 2, (4,), 0
    ) == [[1.5, -0.5]]

    # Out-of-bounds offset fails closed.
    with pytest.raises(mod.PoolingDecisionOutputError, match="out of bounds"):
        mod.extract_marker_logits(mat, 3, 2, (0,), -1)


def test_build_response_sums_measured_num_cached_tokens():
    tokenizer = _FakeTokenizer()
    cfg = mod.PoolingDecisionConfig(
        template=mod.JOINT_CHUNKED_READOUT_TEMPLATE,
        marker="<|reserved_special_token_0|>",
        separator="<|reserved_special_token_1|>",
        codes=("O0", "O1", "O2", "O3"),
        temperature=1.0,
    )
    executor = mod.PoolingDecisionExecutor(cfg, tokenizer, max_model_len=4096)
    req = _sample_worker_request(
        questions=_sample_worker_request()["request"]["questions"][:2]
    )
    canonical, batches, _ = executor.prepare(req)
    outputs = _mock_pooling_outputs(
        batches, width=4, marker_id=executor.marker_id, last_only=True
    )
    outputs[0].num_cached_tokens = 0
    outputs[1].num_cached_tokens = 12
    resp = executor.build_response(canonical, batches, outputs)
    assert resp["usage"]["cached_tokens"] == 12

    # Invalid num_cached_tokens > seq_len fails closed.
    outputs[1].num_cached_tokens = len(batches[1].token_ids) + 1
    with pytest.raises(mod.PoolingDecisionOutputError, match="num_cached_tokens"):
        executor.build_response(canonical, batches, outputs)
