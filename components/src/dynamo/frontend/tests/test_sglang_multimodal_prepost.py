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

# Needs sglang packages (gpu_1 container) but allocates no GPU VRAM.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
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


@pytest.mark.parametrize("clips", [1, 2])
def test_qwen2_audio_renders_one_placeholder_per_clip(tmp_path, clips):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2_audio"}))

    class Tokenizer:
        chat_template = _QWEN2_AUDIO_TEMPLATE

        def apply_chat_template(self, messages, **_):
            self.seen = messages
            return [1]

    tok = Tokenizer()
    messages = [
        {
            "role": "user",
            "content": [_url_chunk("audio")] * clips
            + [{"type": "text", "text": _TRANSCRIBE}],
        }
    ]
    renderer = build_prompt_renderer(tok, model_path=str(tmp_path))
    renderer.render(
        {}, messages=messages, template_tools=None, resolved_responses_template=None
    )

    # The same user content the Rust frontend renders for this model.
    expected = "".join(f"Audio {n}: {_AUDIO_SPAN}\n" for n in range(1, clips + 1))
    assert tok.seen == [{"role": "user", "content": expected + _TRANSCRIBE}]


def test_string_template_without_audio_placeholder_keeps_text_only():
    class Tokenizer:
        chat_template = _QWEN2_AUDIO_TEMPLATE

    messages = [
        {
            "role": "user",
            "content": [_url_chunk("audio"), {"type": "text", "text": _TRANSCRIBE}],
        }
    ]
    assert _normalize_messages_for_template(messages, Tokenizer()) == [
        {"role": "user", "content": _TRANSCRIBE}
    ]
