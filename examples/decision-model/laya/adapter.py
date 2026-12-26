# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pack and score bounded canonical decisions with the pinned Laya encoder."""

import json
import math
from pathlib import Path

import laya
import torch
from laya.agent import _amp_context, _option_logits
from laya.common import (
    QTYPES,
    collate_items,
    encode_text,
    render_criterion,
    render_options,
    serialize_state,
    temp_bucket,
)

MODEL_ID = "convaiinnovations/laya"
MODEL_REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
LAYA_VERSION = "0.5.12"
_CHECKPOINT_DIGESTS = {
    "encoder/config.json": "bf3ab80598fdccf414855a2ce80f22859e4492d06ca8a62ddd1cfb63972f8979",
    "model.safetensors": "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c",
    "rl_agent_config.json": "ae287b56bbcf5f8c4f4541ae9dfd00c914c4c48b940b8398c3058af37ba92bbd",
    "tokenizer/tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
    "tokenizer/tokenizer_config.json": "50044de60daaa73df97d262e15a40d4faf0160e7d742df64b377877a1320dd12",
}
PROTOCOL = "worker_canonical_decision_v1"
MAX_QUESTIONS = 8
MAX_CANDIDATES = 8
MAX_REQUEST_BYTES = 32_768


class LayaInputError(ValueError):
    """Request does not fit the bounded Laya execution profile."""


def _render_state(request):
    state = request["input"]
    if request["dialect"] != "OpenAi" or isinstance(state, str):
        return state
    messages = []
    for message in state:
        content = message["content"]
        if isinstance(content, str):
            messages.append(content)
            continue
        parts = []
        for part in content:
            if part["type"] == "input_text":
                parts.append(part["text"])
            elif part["type"] == "input_json":
                parts.append(part["data"])
            else:
                raise LayaInputError("Laya supports text and structured evidence only")
        messages.append(parts[0] if len(parts) == 1 else parts)
    return messages[0] if len(messages) == 1 else messages


def _render_question(question):
    candidates = question["candidates"]
    kind = question["kind"]
    if not 2 <= len(candidates) <= MAX_CANDIDATES:
        raise LayaInputError("Laya requires 2–8 candidates for each question")
    if kind == "Predicate":
        if (
            len(candidates) != 2
            or candidates[0]["value"] is not True
            or candidates[1]["value"] is not False
        ):
            raise RuntimeError("invalid canonical predicate ordering")
        native_kind = "noul"
        criteria = {str(c["value"]).lower(): c.get("description") for c in candidates}
    elif kind == "Choice":
        native_kind = "choice"
        # The keys retain Python bool/string identity, and render_options uses str(key)
        # as the checkpoint normally does. Identical rendered spans fail preflight.
        criteria = {c["value"]: c.get("description") for c in candidates}
        if len(criteria) != len(candidates):
            raise LayaInputError("Laya choice candidates have duplicate identities")
    elif kind == "Score":
        native_kind = "score"
        criteria = []
        for c in candidates:
            label, description = c.get("label"), c.get("description")
            if label is None:
                criteria.append(description)
            else:
                criteria.append(
                    f"{label}: {render_criterion(description)}"
                    if description
                    else label
                )
    else:
        raise LayaInputError("question is unsupported by Laya")
    instructions = question.get("instructions")
    return {
        "t": native_kind,
        "crit": criteria,
        "ins": "" if instructions is None else render_criterion(instructions),
    }


def _token_len(tok, text):
    return len(encode_text(tok, text, add_special_tokens=False)["input_ids"])


def _validate_row(tok, question, row):
    if row["state_stats"]["truncated"]:
        raise LayaInputError("Laya context limit exceeded: evidence would be truncated")
    if row["options"]["options_distinct"] != row["options"]["options"]:
        raise LayaInputError(
            "Laya candidate text must remain distinguishable after tokenization"
        )
    markers, ids = row["markers"], row["ids"]
    instruction = f"{question['t']} question: {question['ins']}"
    options = render_options(question)
    if any(tok.mask_token in text for text in [instruction, *options]):
        raise LayaInputError("Laya input contains a reserved option marker")
    if _token_len(tok, instruction) != markers[0] - 2:
        raise LayaInputError("Laya question instructions would be truncated")
    # Following each marker is its option span; the last span ends before the
    # head's closing SEP, then comes the exact state span and the final SEP.
    head_separator = len(ids) - row["state_stats"]["state_tokens_used"] - 2
    ends = [*markers[1:], head_separator]
    if len(markers) != len(options) or any(
        _token_len(tok, " " + option) != end - start - 1
        for option, start, end in zip(options, markers, ends, strict=True)
    ):
        raise LayaInputError("Laya option text would be truncated")


def _probabilities(agent, logits, row, kind):
    if not all(math.isfinite(x) for x in logits):
        raise RuntimeError("Laya returned nonfinite head logits")
    qtype = QTYPES[kind]
    temp = agent.temperature_by_options.get(
        temp_bucket(qtype, len(row["markers"])), agent.temperature[qtype]
    )
    peak = float(max(logits))
    weights = [math.exp((float(x) - peak) / temp) for x in logits]
    total = math.fsum(weights)
    probabilities = [x / total for x in weights]
    # Native noul readout is [false, true], canonical is [true, false].
    return list(reversed(probabilities)) if kind == "noul" else probabilities


class LocalLayaAdapter:
    def __init__(self, model_path, device="cuda"):
        if laya.__version__ != LAYA_VERSION:
            raise RuntimeError(f"Laya {LAYA_VERSION} is required")
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the Laya GPU profile")
        path = Path(model_path).resolve(strict=True)
        if not path.is_dir():
            raise ValueError(
                "--model-path must point to the pinned checkpoint directory"
            )
        self.agent = laya.Agent(
            str(path),
            device=device,
            vegaml=False,
            backend="eager",
            expected_sha256=_CHECKPOINT_DIGESTS,
        )
        if self.agent.device.type != torch.device(device).type:
            raise RuntimeError("Laya did not load on the configured device")
        if (self.agent.cfg["max_len"], self.agent.cfg["head_max_len"]) != (512, 192):
            raise RuntimeError("unexpected limits in the pinned Laya checkpoint")
        self.forward_count = 0

    def _prepare(self, request, max_input_tokens):
        if (
            request["prompt_format_version"] != 1
            or request["temperature"] != 1
            or request["chat_template_kwargs"]
        ):
            raise LayaInputError("Laya does not accept prompt or temperature overrides")
        if not 1 <= len(request["questions"]) <= MAX_QUESTIONS:
            raise LayaInputError("Laya requires 1–8 questions")
        if len(json.dumps(request, ensure_ascii=False).encode()) > MAX_REQUEST_BYTES:
            raise LayaInputError("Laya input exceeds the request byte budget")
        state = _render_state(request)
        if self.agent.tok.mask_token in serialize_state(state):
            raise LayaInputError("Laya evidence contains a reserved option marker")
        ids = [str(q["ordinal"]) for q in request["questions"]]
        internal = dict(
            zip(ids, map(_render_question, request["questions"]), strict=True)
        )
        if len(internal) != len(ids):
            raise RuntimeError("duplicate canonical question ordinal")
        try:
            rows = self.agent._encode_state(state, ids, internal)
        except ValueError as error:
            raise LayaInputError(
                "Laya context cannot fit every option marker"
            ) from error
        for key, row in zip(ids, rows, strict=True):
            _validate_row(self.agent.tok, internal[key], row)
        if sum(len(row["ids"]) for row in rows) > max_input_tokens:
            raise LayaInputError(
                "Laya request exceeds the aggregate input token budget"
            )
        return rows, [internal[key]["t"] for key in ids]

    def prepare(self, request, max_input_tokens):
        """Expose the exact checked rows for offline boundaries and parity evidence."""
        return self._prepare(request, max_input_tokens)[0]

    def _forward(self, rows):
        agent = self.agent
        batch = collate_items([rows], agent.tok.pad_token_id)
        input_tokens = int(batch["attention_mask"].sum())
        with (
            torch.inference_mode(),
            _amp_context(agent.device, agent.dtype, agent._amp_enabled_for(len(rows))),
        ):
            self.forward_count += 1
            # Native eager head forward with the same autocast and packing, without
            # Agent._infer's implicit CUDA-to-CPU fallback.
            inputs = {
                key: batch[key].to(agent.device)
                for key in (
                    "input_ids",
                    "attention_mask",
                    "marker_pos",
                    "marker_mask",
                    "qtype",
                    "position_ids",
                    "option_ids",
                )
                if key in batch
            }
            logits, _ = agent.model(**inputs)
            output = logits.float().cpu().numpy()
        return output, input_tokens

    def evaluate(self, request, max_input_tokens, *, before_forward=None):
        rows, kinds = self._prepare(request, max_input_tokens)
        if before_forward is not None:
            before_forward()
        output, input_tokens = self._forward(rows)
        outcomes = []
        for question, logits, row, kind in zip(
            request["questions"],
            _option_logits(output, rows, 0),
            rows,
            kinds,
            strict=True,
        ):
            probabilities = _probabilities(self.agent, logits, row, kind)
            outcomes.append(
                {
                    "ordinal": question["ordinal"],
                    "outcome": {
                        "Answer": {"probabilities": probabilities, "label_mass": None}
                    },
                }
            )
        return {
            "type": PROTOCOL,
            "outcomes": outcomes,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": 0,
                # Encoder inference does not reuse any cached prompt tokens.
                "cached_tokens": 0,
                "reasoning_tokens": 0,
            },
        }
