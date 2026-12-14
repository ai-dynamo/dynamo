# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multimodal content normalization on the sglang chat-processor path.

Regression coverage for the bug where ``apply_chat_template`` ran on raw
OpenAI messages: VLM templates branch on ``type == 'image'`` while OpenAI
sends ``image_url``, so placeholders never rendered.
"""

import json

import pytest

from dynamo.frontend.sglang_prepost import preprocess_chat_request
from dynamo.frontend.sglang_prompt_renderer import (
    _normalize_messages_for_template,
    build_prompt_renderer,
)
from dynamo.frontend.utils import PreprocessError

# Needs sglang packages (gpu_1 container) but allocates no GPU VRAM.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
]

# A list-iterating template; this is what makes sglang's detector report the
# "openai" content format that drives normalization.
_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message.content is iterable and message.content is not string %}"
    "{% for chunk in message.content %}"
    "{% if chunk.type == 'image' %}<IMG>"
    "{% elif chunk.type == 'video' %}<VID>"
    "{% elif chunk.type == 'audio' %}<AUD>"
    "{% elif chunk.type == 'text' %}{{ chunk.text }}"
    "{% endif %}{% endfor %}{% endif %}{% endfor %}"
)


def _url_chunk(kind: str) -> dict:
    return {"type": f"{kind}_url", f"{kind}_url": {"url": "x://m"}}


@pytest.fixture
def tokenizer():
    class Tokenizer:
        chat_template = _TEMPLATE

    return Tokenizer()


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_url_chunk_normalized_to_bare_type(tokenizer, kind):
    messages = [{"role": "user", "content": [_url_chunk(kind)]}]
    out = _normalize_messages_for_template(messages, tokenizer)
    assert [c["type"] for c in out[0]["content"]] == [kind]


def test_input_audio_gets_audio_slot_in_order(tokenizer):
    input_audio = {
        "type": "input_audio",
        "input_audio": {"data": "AA==", "format": "wav"},
    }
    content = [_url_chunk("audio"), input_audio, _url_chunk("audio")]
    messages = [{"role": "user", "content": content}]
    out = _normalize_messages_for_template(messages, tokenizer)
    assert [c["type"] for c in out[0]["content"]] == ["audio", "audio", "audio"]
    # The caller's messages are shared with extract_mm_urls().
    assert messages[0]["content"][1] is input_audio


def test_text_only_passes_through(tokenizer):
    messages = [{"role": "user", "content": "hello"}]
    assert _normalize_messages_for_template(messages, tokenizer) == messages


def test_preprocess_feeds_normalized_chunks_to_template():
    class Tokenizer:
        chat_template = _TEMPLATE

        def apply_chat_template(self, messages, **_):
            self.seen = messages[0]["content"]
            return [42 if c["type"] == "image" else 1 for c in self.seen]

        def encode(self, prompt):
            raise AssertionError("text path must not be taken")

    tok = Tokenizer()
    request = {
        "model": "fake-vlm",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    _url_chunk("image"),
                ],
            }
        ],
    }

    result = preprocess_chat_request(
        request,
        tokenizer=tok,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
    )

    assert 42 in result.prompt_token_ids
    assert [c["type"] for c in tok.seen] == ["text", "image"]


# Qwen/Qwen2-Audio-7B-Instruct's template: it joins ``message['content']`` with
# ``+``, so sglang's detector reports the "string" content format.
_QWEN2_AUDIO_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}{% endif %}"
    "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
_AUDIO_SPAN = "<|audio_bos|><|AUDIO|><|audio_eos|>"
_TRANSCRIBE = "Transcribe the speech. Output only the spoken words."


class _Qwen2AudioTokenizer:
    chat_template = _QWEN2_AUDIO_TEMPLATE

    def apply_chat_template(self, messages, **_):
        self.seen = messages
        return [1]


def _render_qwen2_audio(tmp_path, clips, text):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2_audio"}))
    tok = _Qwen2AudioTokenizer()
    messages = [
        {
            "role": "user",
            "content": [_url_chunk("audio")] * clips + [{"type": "text", "text": text}],
        }
    ]
    renderer = build_prompt_renderer(tok, model_path=str(tmp_path))
    renderer.render(
        {}, messages=messages, template_tools=None, resolved_responses_template=None
    )
    return tok.seen


def test_qwen2_audio_renders_inline_and_url_clips_in_order(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2_audio"}))
    tok = _Qwen2AudioTokenizer()
    inline = {
        "type": "input_audio",
        "input_audio": {"data": "AA==", "format": "wav"},
    }
    messages = [
        {
            "role": "user",
            "content": [
                inline,
                _url_chunk("audio"),
                {"type": "text", "text": _TRANSCRIBE},
            ],
        }
    ]
    renderer = build_prompt_renderer(tok, model_path=str(tmp_path))
    renderer.render(
        {}, messages=messages, template_tools=None, resolved_responses_template=None
    )

    assert tok.seen == [{"role": "user", "content": _spans(1, 2) + _TRANSCRIBE}]
    assert messages[0]["content"][0] is inline


def _spans(*clips):
    return "".join(f"Audio {n}: {_AUDIO_SPAN}\n" for n in clips)


@pytest.mark.parametrize(
    "clips, text",
    [
        (1, _TRANSCRIBE),
        (2, _TRANSCRIBE),
        # The text already holds the clip's span, so none is added.
        (1, f"{_spans(1)}{_TRANSCRIBE}"),
        # Missing spans go next to the present ones, in clip order.
        (2, f"{_spans(1)}{_TRANSCRIBE}"),
        (3, f"{_spans(2)}{_TRANSCRIBE}"),
    ],
    ids=[
        "one-clip",
        "two-clips",
        "span-in-text",
        "first-span-in-text",
        "middle-span-in-text",
    ],
)
def test_qwen2_audio_renders_one_placeholder_per_clip(tmp_path, clips, text):
    seen = _render_qwen2_audio(tmp_path, clips, text)

    expected = _spans(*range(1, clips + 1)) + _TRANSCRIBE
    assert seen == [{"role": "user", "content": expected}]


@pytest.mark.parametrize(
    "clips, text",
    [
        (1, f"{_spans(2, 2)}{_TRANSCRIBE}"),
        (1, f"{_spans(1, 1)}{_TRANSCRIBE}"),
        (2, f"{_spans(2, 1)}{_TRANSCRIBE}"),
    ],
    ids=["unknown-clip", "repeated-span", "out-of-order"],
)
def test_qwen2_audio_rejects_mismatched_spans(tmp_path, clips, text):
    with pytest.raises(PreprocessError):
        _render_qwen2_audio(tmp_path, clips, text)
