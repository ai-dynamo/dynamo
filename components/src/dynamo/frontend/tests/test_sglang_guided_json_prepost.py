#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Regression tests for guided-JSON content decoding in SglangStreamingPostProcessor.

When a request asks for guided JSON as the answer content (``json_object`` /
``json_schema`` without ``require_reasoning``), the post-processor drops the
tool-call and reasoning parsers because there is nothing left to parse: the
model's answer is already structured JSON. The Inkling framing markers around
that JSON (``<|message_model|>`` ... ``<|end_message|>``) are special tokens,
so they must be stripped, or the raw framing leaks into the API response and
the client receives invalid JSON. See ai-dynamo/dynamo#18951. A special token
inside a JSON string value is data, though, and must survive: the same token
id spells both, so stripping is by JSON string position, not by token id.

These tests use a synthetic tokenizer that models HF ``decode`` semantics
faithfully for this purpose: ids that spell special tokens are dropped when
``skip_special_tokens=True``, while ordinary tokens are kept.
"""

import json
import time

import pytest
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.parser.reasoning_parser import GptOssDetector, ReasoningParser

from dynamo.frontend.sglang_prepost import SglangStreamingPostProcessor

# Needs sglang packages (gpu_1 container), but does not allocate GPU VRAM.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.core,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
]

# Token ids and their decoded pieces. Ids 0, 1, 3, 4 are the Inkling framing
# special tokens; ids 2, 5, 6, 7 are ordinary tokens. Note id 6 spells a
# marker literally, but as ordinary text inside a JSON string value.
FRAMED_IDS = [0, 1, 2, 3, 4]
FRAMED_LITERAL_IDS = [0, 1, 5, 6, 7, 3, 4]
BARE_IDS = [2]


class _SyntheticTokenizer:
    """Minimal tokenizer with HF-like skip_special_tokens semantics."""

    _pieces = {
        0: "<|message_model|>",
        1: "<|content_text|>",
        2: '{"value":123}',
        3: "<|end_message|>",
        4: "<|content_model_end_sampling|>",
        5: '{"text": "a ',
        6: "<|end_message|>",
        7: ' b"}',
        8: "[",
        9: "123]",
        10: "[gMASK]",
    }
    _special_ids = {0, 1, 3, 4, 10}
    all_special_tokens = [
        "<|message_model|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "[gMASK]",
    ]

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(
            self._pieces[token_id]
            for token_id in token_ids
            if not skip_special_tokens or token_id not in self._special_ids
        )


def _reasoning_parser(model_type="qwen3"):
    return ReasoningParser(model_type=model_type, stream_reasoning=True)


def _stream_content(post, token_ids, batch_size):
    """Feed token ids through the post-processor in batches, return content."""
    parts = []
    for i in range(0, len(token_ids), batch_size):
        batch = token_ids[i : i + batch_size]
        choice = post.process_output(
            {
                "token_ids": batch,
                "finish_reason": "stop" if i + batch_size >= len(token_ids) else None,
            }
        )
        if choice:
            parts.append(choice["delta"].get("content") or "")
    return "".join(parts)


def _stream_content_and_logprob_tokens(post, batches, finish_reason="stop"):
    """Feed batches with logprobs; return (content, logprob token strings)."""
    parts = []
    tokens = []
    for index, batch in enumerate(batches):
        choice = post.process_output(
            {
                "token_ids": batch,
                "log_probs": [-0.1] * len(batch),
                "finish_reason": finish_reason if index == len(batches) - 1 else None,
            }
        )
        if choice:
            parts.append(choice["delta"].get("content") or "")
            logprobs = choice.get("logprobs") or {}
            tokens.extend(entry["token"] for entry in logprobs.get("content") or [])
    return "".join(parts), tokens


class TestGuidedJsonFraming:
    """Guided JSON as answer content must decode to clean JSON (#18951)."""

    def test_framed_json_decodes_to_valid_json(self):
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        assert post.reasoning_parser is None
        assert post._fast_plain_text is True
        # Decoding keeps markers visible; framing is stripped by position.
        assert post._skip_special_tokens is False

        content = _stream_content(post, FRAMED_IDS, batch_size=len(FRAMED_IDS))
        assert content == '{"value":123}'
        assert json.loads(content) == {"value": 123}

    def test_framed_json_streamed_in_small_batches(self):
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        content = _stream_content(post, FRAMED_IDS, batch_size=2)
        assert content == '{"value":123}'
        assert json.loads(content) == {"value": 123}

    def test_literal_marker_spelling_inside_json_string_survives(self):
        # The marker spelling here is ordinary text inside a string value,
        # not a special token, so token-level skipping must keep it.
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        content = _stream_content(post, FRAMED_LITERAL_IDS, batch_size=3)
        assert content == '{"text": "a <|end_message|> b"}'
        assert json.loads(content) == {"text": "a <|end_message|> b"}

    def test_special_token_inside_json_string_survives(self):
        # Id 3 is the special token itself, here inside a JSON string value:
        # it is data, while the same id framing the JSON is stripped.
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        content = _stream_content(post, [0, 1, 5, 3, 7, 3, 4], batch_size=2)
        assert content == '{"text": "a <|end_message|> b"}'
        assert json.loads(content) == {"text": "a <|end_message|> b"}

    def test_bare_json_passes_through(self):
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        content = _stream_content(post, BARE_IDS, batch_size=1)
        assert content == '{"value":123}'


class TestGuidedJsonKeepsParsers:
    """The parser drop only applies to the guided-JSON content case."""

    def test_non_guided_keeps_reasoning_parser(self):
        parser = _reasoning_parser()
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=parser,
            guided_json_is_content=False,
        )
        assert post.reasoning_parser is parser
        assert post._fast_plain_text is False
        assert post._skip_special_tokens is False

    def test_guided_json_keeps_gpt_oss_reasoning_parser(self):
        # GPT-OSS still uses Harmony channels without the reasoning gate.
        parser = _reasoning_parser(model_type="gpt-oss")
        assert isinstance(parser.detector, GptOssDetector)
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=parser,
            guided_json_is_content=True,
        )
        assert post.reasoning_parser is parser
        assert post._fast_plain_text is False
        assert post._skip_special_tokens is False

    def test_guided_json_keeps_json_array_tool_parser(self):
        # Forced tool-call JSON arrays are still parsed, not plain content.
        parser = JsonArrayParser()
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=parser,
            reasoning_parser=None,
            guided_json_is_content=True,
        )
        assert post.tool_call_parser is parser
        assert post._fast_plain_text is False
        assert post._skip_special_tokens is False

    def test_explicit_skip_special_tokens_false_is_honored(self):
        # An explicit caller opt-out still wins, per resolve_skip_special_tokens.
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            skip_special_tokens=False,
        )
        assert post.reasoning_parser is None
        assert post._skip_special_tokens is False


class TestLocalStopLogprobTrimming:
    """Local stop trimming must drop framing-token logprobs after the stop."""

    def _post(self, stop_strings):
        return SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings=stop_strings,
        )

    def test_local_stop_trims_framing_logprobs_after_ordinary_marker(self):
        # The stop string is spelled by ordinary token 6 inside the JSON;
        # framing specials 3/4 after it are omitted from display text, so
        # their logprobs must still be trimmed with the suppressed suffix.
        post = self._post({"<|end_message|>"})
        content, tokens = _stream_content_and_logprob_tokens(post, [FRAMED_LITERAL_IDS])
        assert content == '{"text": "a '
        assert tokens == [
            "<|message_model|>",
            "<|content_text|>",
            '{"text": "a ',
        ]

    def test_local_stop_trims_trailing_framing_keeps_initial_framing(self):
        # Token 2 straddles the stop; trailing framing 3/4 is trimmed
        # with it, while initial framing 0/1 keeps its logprobs.
        post = self._post({"123}"})
        content, tokens = _stream_content_and_logprob_tokens(post, [FRAMED_IDS])
        assert content == '{"value":'
        assert tokens == ["<|message_model|>", "<|content_text|>"]

    def test_streamed_local_stop_trims_framing_logprobs(self):
        # First batch ends in a possible stop prefix (held back with its
        # logprob); the second completes the stop and adds framing.
        post = self._post({"<|end_message|> b"})
        content, tokens = _stream_content_and_logprob_tokens(
            post, [[0, 1, 5, 6], [7, 3, 4]]
        )
        assert content == '{"text": "a '
        assert tokens == [
            "<|message_model|>",
            "<|content_text|>",
            '{"text": "a ',
        ]


class TestGuidedJsonReviewRegressions:
    """Framing removal must compose with stops, GLM output, and streaming."""

    def _post(self, **kwargs):
        return SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            **kwargs,
        )

    def test_stop_string_inside_framing_marker_does_not_trigger(self):
        # "end_message" occurs only inside the trailing framing special
        # token, which display decoding removes; it must not cut the
        # marker in half or finish the response early.
        post = self._post(stop_strings={"end_message"})
        content = _stream_content(post, FRAMED_IDS, batch_size=len(FRAMED_IDS))
        assert content == '{"value":123}'
        assert post.locally_finished is False

    def test_glm_output_strips_framing_after_json(self):
        # The GLM branch returns before _process_text; a length-limited
        # batch carrying EOS/framing after a complete object must not
        # append the marker spelling in either response mode.
        for stream in (True, False):
            post = self._post(native_glm_stream=stream)
            choice = post.process_output(
                {"token_ids": [2, 3], "finish_reason": "length"}
            )
            choices = choice if isinstance(choice, list) else [choice]
            content = "".join(c["delta"].get("content") or "" for c in choices)
            assert content == '{"value":123}', stream

    def test_framing_token_missing_from_all_special_tokens_is_stripped(self):
        # Some tokenizers (e.g. Qwen3.6) skip a special token such as
        # <tts_pad> under skip_special_tokens=True without listing it in
        # all_special_tokens. Framing identification must follow the
        # tokenizer's actual skip behavior, not that list: outside a
        # JSON string the token is framing and must not break the JSON,
        # inside a string value it is data and must survive.
        class _IncompleteSpecialTokensTokenizer(_SyntheticTokenizer):
            _pieces = {**_SyntheticTokenizer._pieces, 11: "<tts_pad>"}
            _special_ids = _SyntheticTokenizer._special_ids | {11}

        tokenizer = _IncompleteSpecialTokensTokenizer()
        assert "<tts_pad>" not in tokenizer.all_special_tokens
        assert tokenizer.decode([11], skip_special_tokens=True) == ""

        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        choice = post.process_output({"token_ids": [2, 11], "finish_reason": "length"})
        content = choice["delta"].get("content") or ""
        assert content == '{"value":123}'
        assert json.loads(content) == {"value": 123}

        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        content = _stream_content(post, [5, 11, 7, 11], batch_size=2)
        assert content == '{"text": "a <tts_pad> b"}'
        assert json.loads(content) == {"text": "a <tts_pad> b"}

    def test_streamed_array_bracket_is_not_buffered_as_framing(self):
        # A standalone ordinary "[" starts a JSON array even though the
        # registered special token "[gMASK]" starts with the same
        # character; it must be emitted in the first chunk.
        post = self._post()
        first = post.process_output({"token_ids": [8], "finish_reason": None})
        assert first is not None
        assert first["delta"].get("content") == "["
        rest = post.process_output({"token_ids": [9], "finish_reason": "stop"})
        assert rest["delta"].get("content") == "123]"


class TestGuidedJsonSecondReviewRegressions:
    """String state, classification caching, and bounded scans."""

    def test_string_state_tracked_before_first_marker_learned(self):
        # all_special_tokens is empty and the only special token is
        # unlisted, so the first chunk is scanned with an empty marker
        # set. It opens a JSON string; if quote state is not tracked
        # from that chunk, the unlisted token learned in the next
        # chunk is stripped from inside the string, the closing quote
        # is read as an opener, and trailing framing leaks.
        class _NoListedSpecialsTokenizer(_SyntheticTokenizer):
            _pieces = {**_SyntheticTokenizer._pieces, 11: "<tts_pad>"}
            _special_ids = _SyntheticTokenizer._special_ids | {11}
            all_special_tokens = []

        post = SglangStreamingPostProcessor(
            tokenizer=_NoListedSpecialsTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        first = post.process_output({"token_ids": [5], "finish_reason": None})
        assert first["delta"].get("content") == '{"text": "a '
        rest = post.process_output(
            {"token_ids": [11, 7, 11], "finish_reason": "length"}
        )
        assert rest["delta"].get("content") == '<tts_pad> b"}'
        assert json.loads('{"text": "a <tts_pad> b"}') == {"text": "a <tts_pad> b"}

    def test_skip_classification_shared_across_processors(self):
        # Classifying an unseen id costs standalone decodes; a second
        # processor (request) sharing the tokenizer must reuse the
        # first one's classification instead of decoding again.
        class _CountingTokenizer(_SyntheticTokenizer):
            _pieces = {**_SyntheticTokenizer._pieces, 11: "<tts_pad>"}
            _special_ids = _SyntheticTokenizer._special_ids | {11}

            def __init__(self):
                self.single_decodes = 0

            def decode(self, token_ids, skip_special_tokens=True):
                if len(token_ids) == 1:
                    self.single_decodes += 1
                return super().decode(
                    token_ids, skip_special_tokens=skip_special_tokens
                )

        tokenizer = _CountingTokenizer()
        for _ in range(2):
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
            )
            assert post._skipped_token_spelling(11) == "<tts_pad>"
            assert post._skipped_token_spelling(2) is None
            if tokenizer.single_decodes:
                first_request_decodes = tokenizer.single_decodes
            assert tokenizer.single_decodes == first_request_decodes
        # Two unseen ids, two decodes each, paid once per tokenizer.
        assert first_request_decodes == 4

    def _post(self):
        return SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )

    def test_discarded_framing_not_mistaken_for_stop_suffix(self):
        # The stop suffix was spelled by ordinary token 6; framing
        # token 3 after it spells the same marker but contributed no
        # display text, so both entries belong to the trimmed span.
        post = self._post()
        post._pending_logprobs_content = [
            {"token": "<|end_message|>"},
            {"token": "<|end_message|>"},
        ]
        post._pending_logprobs_token_ids = [6, 3]
        assert post._trailing_logprobs_count("<|end_message|>") == 2

    def test_trailing_logprobs_count_is_not_combinatorial(self):
        # Many display-omitted entries with distinct spellings: a
        # search over decoded candidate strings grows combinatorially
        # here, while the suffix-length DP stays linear and finds no
        # covering span for text none of them spell.
        post = self._post()
        post._pending_logprobs_content = [{"token": chr(0x100 + i)} for i in range(60)]
        post._pending_logprobs_token_ids = [3] * 60
        assert post._trailing_logprobs_count("x" * 20) == 0

    def test_stop_on_second_marker_spelling_keeps_first_logprob(self):
        # Inside the JSON string both spellings are visible data: token
        # 6 spells the marker as ordinary text, token 3 is the special
        # token itself. The stop matches only the second spelling (it
        # is the one followed by " b"), so the first spelling is sent
        # and its logprob must be kept. Matching the suppressed text
        # against token spellings instead prefers the reading that
        # uses ordinary token 6 for the stop and discards its logprob
        # even though its text was emitted.
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={"<|end_message|> b"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [[5, 6, 3, 7]])
        assert content == '{"text": "a <|end_message|>'
        assert tokens == ['{"text": "a ', "<|end_message|>"]

    def test_stop_spanning_special_token_run_is_linear(self):
        # A stop string spanning a long run of the same special token
        # preserved inside a JSON string: deciding which logprobs the
        # held stop prefix covers must use the tokens' actual spans in
        # one pass, not a suffix-matching search whose state count
        # grows with both the run and the held text.
        run = 6000
        post = SglangStreamingPostProcessor(
            tokenizer=_SyntheticTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={"<|end_message|>" * run + " b"},
        )
        start = time.perf_counter()
        content, tokens = _stream_content_and_logprob_tokens(
            post, [[5] + [3] * run, [7]]
        )
        elapsed = time.perf_counter() - start
        assert content == '{"text": "a '
        assert tokens == ['{"text": "a ']
        assert elapsed < 5.0

    def test_framing_scan_is_linear_in_chunk_length(self):
        # Outside a JSON string the scan must not copy the remaining
        # text at each character; a long chunk with framing at the
        # end strips only the framing.
        post = self._post()
        text = "a" * 120_000 + "<|end_message|>"
        assert post._strip_guided_framing(text, flush=True) == "a" * 120_000


class TestGuidedJsonThirdReviewRegressions:
    """Byte fallback and shifted piece boundaries must keep spans exact."""

    def test_shifted_piece_boundaries_do_not_keep_suppressed_logprob(self):
        # Standalone, token 1 spells "foo" (leading space stripped)
        # and the byte tokens spell one replacement character each:
        # 3 + 1 + 1 = 5. In context the batch decodes to " fooé",
        # also length 5, but every boundary is shifted. Spans inferred
        # from the standalone lengths would end token 1 at offset 3
        # and keep its logprob for a stop on "oé", even though the
        # final "o" of its text is suppressed.
        class _ShiftedTokenizer:
            all_special_tokens = []

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    {1: b" foo", 2: b"\xc3", 3: b"\xa9", 9: b"ctx"}[token_id]
                    for token_id in token_ids
                )
                text = raw.decode("utf-8", errors="replace")
                if token_ids and token_ids[0] == 1:
                    text = text[1:] if text.startswith(" ") else text
                return text

        for stop, expected_content, expected_tokens in [
            ("oé", " fo", []),
            ("é", " foo", ["foo"]),
        ]:
            post = SglangStreamingPostProcessor(
                tokenizer=_ShiftedTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={stop},
                prompt_token_ids=[9],
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [[1, 2, 3]])
            assert content == expected_content, stop
            assert tokens == expected_tokens, stop

    def _byte_fallback_tokenizer(self):
        class _ByteFallbackTokenizer(_SyntheticTokenizer):
            _pieces = {
                **_SyntheticTokenizer._pieces,
                20: "\ufffd",
                21: "\ufffd",
            }

            def decode(self, token_ids, skip_special_tokens=True):
                out = []
                index = 0
                while index < len(token_ids):
                    if list(token_ids[index : index + 2]) == [20, 21]:
                        out.append("é")
                        index += 2
                        continue
                    token_id = token_ids[index]
                    if not skip_special_tokens or token_id not in self._special_ids:
                        out.append(self._pieces[token_id])
                    index += 1
                return "".join(out)

        return _ByteFallbackTokenizer()

    def test_byte_fallback_completing_stop_keeps_first_marker_logprob(self):
        # The stop is completed by a byte-fallback character after
        # the second marker spelling. The byte pieces do not align
        # with the decoded text, but that must not discard the whole
        # segment's spans and send the suffix through spelling
        # matching, which prefers ordinary token 6 for the stop and
        # drops its logprob even though its text was emitted.
        for batches in ([[5, 6, 3, 20, 21]], [[5, 6, 3, 20], [21]]):
            post = SglangStreamingPostProcessor(
                tokenizer=self._byte_fallback_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={"<|end_message|>é"},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, batches)
            assert content == '{"text": "a <|end_message|>'
            assert tokens == ['{"text": "a ', "<|end_message|>"]

    def test_byte_fallback_completing_long_run_stop_is_linear(self):
        # Same completion after a long run of one special token
        # inside a string: the run's spans are exact, only the byte
        # cluster at the end is inexact, so trimming stays one pass
        # over the spans instead of a suffix-matching search over
        # every pending entry.
        run = 6000
        post = SglangStreamingPostProcessor(
            tokenizer=self._byte_fallback_tokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={"<|end_message|>" * run + "é"},
        )
        start = time.perf_counter()
        content, tokens = _stream_content_and_logprob_tokens(
            post, [[5] + [3] * run + [20, 21]]
        )
        elapsed = time.perf_counter() - start
        assert content == '{"text": "a '
        assert tokens == ['{"text": "a ']
        assert elapsed < 5.0


class TestGuidedJsonFourthReviewRegressions:
    """Contextual span ends, framing-held scores, and cluster decode cost."""

    def _space_strip_tokenizer(self, pieces):
        # SentencePiece-style decode: one leading space is stripped from
        # the start of the decoded sequence, so a token whose raw piece
        # starts with spaces spells one fewer space standalone than it
        # contributes after existing text.
        class _SpaceStripTokenizer:
            all_special_tokens = []

            def __init__(self):
                self.multi_decodes = 0

            def decode(self, token_ids, skip_special_tokens=True):
                if len(token_ids) > 1:
                    self.multi_decodes += 1
                text = "".join(pieces[token_id] for token_id in token_ids)
                return text[1:] if text.startswith(" ") else text

        return _SpaceStripTokenizer()

    def test_double_space_token_span_uses_contextual_end(self):
        # Token 1 is a double-space token: standalone it spells one
        # space, but after the prompt it contributes both spaces of
        # "  X". A stop on " X" suppresses its second space, so its
        # logprob must be dropped with the X token's; ending its span
        # after the first space (the standalone spelling) keeps it.
        tokenizer = self._space_strip_tokenizer({9: "ctx", 1: "  ", 2: "X"})
        assert tokenizer.decode([1]) == " "
        for stop, expected_content, expected_tokens in [
            (" X", " ", []),
            ("X", "  ", [" "]),
            ("  X", "", []),
        ]:
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={stop},
                prompt_token_ids=[9],
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [[1, 2]])
            assert content == expected_content, stop
            assert tokens == expected_tokens, stop

        # Same shift with text after the extra space: token 1 spells
        # " foo" standalone but contributes "  foo" in context, and a
        # stop starting at its second space suppresses part of it.
        tokenizer = self._space_strip_tokenizer({9: "ctx", 1: "  foo", 2: "bar"})
        assert tokenizer.decode([1]) == " foo"
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={" foobar"},
            prompt_token_ids=[9],
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [[1, 2]])
        assert content == " "
        assert tokens == []

    def test_framing_held_bracket_logprob_held_until_stop_resolves(self):
        # The tokenizer advertises a framing marker starting with
        # "]", so the framing filter holds an ordinary closing
        # bracket at the end of a guided-JSON batch. The stop matcher
        # has not seen that bracket yet: sending its logprob with the
        # earlier content would score text a stop completed by the
        # next batch (stop="],") then suppresses.
        class _BracketMarkerTokenizer:
            _pieces = {1: "[1", 2: "]", 3: ",", 4: "2]", 99: "<eos>"}
            all_special_tokens = ["]<|end_message|>"]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(self._pieces[token_id] for token_id in token_ids)

        def make_post():
            return SglangStreamingPostProcessor(
                tokenizer=_BracketMarkerTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={"],"},
            )

        post = make_post()
        first = post.process_output(
            {"token_ids": [1, 2], "log_probs": [-0.1, -0.2], "finish_reason": None}
        )
        assert first["delta"].get("content") == "[1"
        assert [e["token"] for e in first["logprobs"]["content"]] == ["[1"]
        content, tokens = _stream_content_and_logprob_tokens(post, [[3]])
        assert content == ""
        assert tokens == []

        # A hidden stop score queued after the held bracket carries
        # an empty span at the display end; it must be held and
        # dropped with the bracket, not released once the comma
        # completes the stop.
        post = SglangStreamingPostProcessor(
            tokenizer=_BracketMarkerTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={"],"},
            eos_token_ids=[99],
        )
        first = post.process_output(
            {
                "token_ids": [1, 2, 99],
                "log_probs": [-0.1, -0.2, -0.3],
                "finish_reason": None,
                "stop_terminated": True,
                "stop_reason": 99,
            }
        )
        assert first["delta"].get("content") == "[1"
        assert [e["token"] for e in first["logprobs"]["content"]] == ["[1"]
        content, tokens = _stream_content_and_logprob_tokens(post, [[3]])
        assert content == ""
        assert tokens == []

        # When the held bracket resolves as ordinary content instead,
        # its held logprob is released with the following text.
        post = make_post()
        first = post.process_output(
            {"token_ids": [1, 2], "log_probs": [-0.1, -0.2], "finish_reason": None}
        )
        assert [e["token"] for e in first["logprobs"]["content"]] == ["[1"]
        content, tokens = _stream_content_and_logprob_tokens(post, [[4]])
        assert content == "]2]"
        assert tokens == ["]", "2]"]

    def test_space_prefixed_batch_cluster_decodes_are_bounded(self):
        # Twenty "▁foo" tokens after existing text: standalone each
        # spells "foo", in context each contributes " foo", so no
        # anchor built from standalone spellings occurs in the
        # decoded text for most cluster endpoints. Those endpoints
        # must be skipped without decoding, and the one viable
        # endpoint must not re-decode every prefix per attempt --
        # an ordinary stop that never matches cannot cost ~200
        # tokenizer calls for a 20-token batch.
        tokenizer = self._space_strip_tokenizer({9: "ctx", 1: " foo"})
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"STOP"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [[9]])
        assert (content, tokens) == ("ctx", ["ctx"])
        tokenizer.multi_decodes = 0
        content, tokens = _stream_content_and_logprob_tokens(post, [[1] * 20])
        assert content == " foo" * 20
        assert tokens == ["foo"] * 20
        # One incremental decode plus one contextual prefix decode
        # per token, with slack; the rejected-endpoint scan used to
        # decode every prefix for every endpoint (~210 calls).
        assert tokenizer.multi_decodes <= 30

    def test_single_space_token_span_uses_contextual_end(self):
        # Token 2 is a single-space token: standalone it spells ""
        # (its only space is stripped), but after "foo" it
        # contributes the first of the three trailing spaces. The
        # next token's standalone spelling is one space, which
        # matches at the cursor, so an empty span for token 2 would
        # keep its logprob when the stop suppresses its space.
        tokenizer = self._space_strip_tokenizer({9: "ctx", 1: "foo", 2: " ", 3: "  "})
        assert tokenizer.decode([2]) == ""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"  "},
            prompt_token_ids=[9],
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [[1, 2, 3]])
        assert content == "foo"
        assert tokens == ["foo"]


class TestGuidedJsonFifthReviewRegressions:
    """Consecutive byte-fallback characters keep separate spans."""

    def _byte_tokenizer(self):
        # Byte-fallback ids are 100 + byte value. Decoding an
        # incomplete UTF-8 sequence yields one replacement
        # character per byte, so the prefix decodes of one emoji
        # are "�", "��", "���", then shrink to "🙂" when the
        # last byte completes it.
        class _ByteTokenizer:
            _pieces = {
                0: b"<|message_model|>",
                3: b"<|end_message|>",
                5: b'{"text": "',
                6: b'"}',
            }
            _special_ids = {0, 3}
            all_special_tokens = ["<|message_model|>", "<|end_message|>"]

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    bytes([token_id - 100])
                    if token_id >= 100
                    else self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                out = []
                index = 0
                while index < len(raw):
                    for size in (1, 2, 3, 4):
                        chunk = raw[index : index + size]
                        try:
                            char = chunk.decode("utf-8")
                        except UnicodeDecodeError:
                            continue
                        if len(char) == 1 and char.encode("utf-8") == chunk:
                            out.append(char)
                            index += size
                            break
                    else:
                        out.append("\ufffd")
                        index += 1
                return "".join(out)

        return _ByteTokenizer()

    @staticmethod
    def _byte_ids(text):
        return [100 + byte for byte in text.encode("utf-8")]

    def test_consecutive_byte_fallback_characters_keep_first_logprobs(self):
        # Both emoji are byte-fallback ids in one scored batch and
        # the stop covers the second: completing the first emoji
        # shrinks its decoded prefix from three replacement
        # characters to one, which must not span both emoji
        # jointly and drop the first one's logprobs with the stop.
        ids = self._byte_ids("🙂🙂X")
        batches = [[ids], [[token_id] for token_id in ids]] + [
            [ids[:split], ids[split:]] for split in range(1, len(ids))
        ]
        for batch in batches:
            post = SglangStreamingPostProcessor(
                tokenizer=self._byte_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"🙂X"},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, batch)
            assert content == "🙂", batch
            assert tokens == ["", "", "", "🙂"], batch

        # Mixed widths, including a replacement character spelled
        # by its own three byte ids: each completed character is
        # separated, so a stop after it keeps exactly its bytes.
        ids = self._byte_ids("é€🙂�🙂X")
        for stop, expected_content, expected_count in [
            ("�🙂X", "é€🙂", 9),
            ("🙂X", "é€🙂�", 12),
        ]:
            post = SglangStreamingPostProcessor(
                tokenizer=self._byte_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={stop},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == expected_content, stop
            assert len(tokens) == expected_count, stop

    def test_consecutive_byte_fallback_in_guided_and_glm_output(self):
        # The same separation inside a guided-JSON string, through
        # both the plain guided path and the GLM branch.
        for native_glm_stream in (None, True, False):
            kwargs = {}
            if native_glm_stream is not None:
                kwargs["native_glm_stream"] = native_glm_stream
            for batches in (
                [[0, 5] + self._byte_ids("🙂🙂X") + [6, 3]],
                [[0, 5] + self._byte_ids("🙂"), self._byte_ids("🙂X") + [6, 3]],
            ):
                post = SglangStreamingPostProcessor(
                    tokenizer=self._byte_tokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                    stop_strings={"🙂X"},
                    **kwargs,
                )
                content, tokens = _stream_content_and_logprob_tokens(post, batches)
                assert content == '{"text": "🙂', native_glm_stream
                assert tokens == [
                    "<|message_model|>",
                    '{"text": "',
                    "",
                    "",
                    "",
                    "🙂",
                ], native_glm_stream

    def _whole_run_byte_tokenizer(self):
        # Whole-run byte fallback: an incomplete trailing sequence
        # replaces the completed non-ASCII characters of the same
        # byte run, so the prefix decodes of two emoji are "�",
        # "��", "���", "🙂", then back to "�" when the second
        # emoji starts, and only "🙂🙂" once it completes.
        class _WholeRunTokenizer:
            _pieces = {
                0: b"<|message_model|>",
                3: b"<|end_message|>",
                5: b'{"text": "',
                6: b'"}',
            }
            _special_ids = {0, 3}
            all_special_tokens = ["<|message_model|>", "<|end_message|>"]

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    bytes([token_id - 100])
                    if token_id >= 100
                    else self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for cut in range(len(raw), -1, -1):
                    try:
                        head = raw[:cut].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        continue
                tail = raw[cut:]
                if not tail:
                    return head
                ascii_head = "".join(char for char in head if ord(char) < 128)
                return ascii_head + "\ufffd" * len(tail)

        return _WholeRunTokenizer()

    def test_whole_run_byte_fallback_keeps_first_logprobs(self):
        # Starting the second emoji temporarily replaces the
        # completed first one in prefix decodes; that must not
        # group both characters into one span.
        ids = self._byte_ids("🙂🙂X")
        batches = [[ids], [[token_id] for token_id in ids]] + [
            [ids[:split], ids[split:]] for split in range(1, len(ids))
        ]
        for batch in batches:
            post = SglangStreamingPostProcessor(
                tokenizer=self._whole_run_byte_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"🙂X"},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, batch)
            assert content == "🙂", batch
            assert tokens == ["", "", "", "🙂"], batch

        # ASCII before the run survives the replacement; the
        # completed emoji after it still separates.
        ids = self._byte_ids("a🙂🙂X")
        post = SglangStreamingPostProcessor(
            tokenizer=self._whole_run_byte_tokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"🙂X"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [ids])
        assert content == "a🙂"
        assert tokens == ["a", "", "", "", "🙂"]

    def test_long_byte_fallback_run_keeps_visible_logprobs(self):
        # Nine emoji are 36 byte ids: no anchor built from byte
        # pieces occurs in the completed text inside the 32-token
        # cluster window, so the search must advance at completed
        # characters instead of spanning the whole run jointly.
        # A chunk ending mid-character joins the batches first.
        for make_tokenizer in (
            self._byte_tokenizer,
            self._whole_run_byte_tokenizer,
        ):
            ids = self._byte_ids("🙂" * 9 + "X")
            for batch in ([ids], [ids[:2], ids[2:]], [ids[:18], ids[18:]]):
                post = SglangStreamingPostProcessor(
                    tokenizer=make_tokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=None,
                    stop_strings={"🙂X"},
                )
                content, tokens = _stream_content_and_logprob_tokens(post, batch)
                assert content == "🙂" * 8, batch
                assert tokens == ["", "", "", "🙂"] * 8, batch

        # A longer run of genuine replacement characters, each
        # spelled by its own byte ids, likewise keeps the visible
        # characters' scores under either decoder, as does a long
        # mixed-width run ending in a genuine character.
        for make_tokenizer in (
            self._byte_tokenizer,
            self._whole_run_byte_tokenizer,
        ):
            ids = self._byte_ids("�" * 12 + "X")
            post = SglangStreamingPostProcessor(
                tokenizer=make_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"�X"},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == "�" * 11
            assert len(tokens) == 33

            ids = self._byte_ids("é€🙂�" * 6 + "X")
            post = SglangStreamingPostProcessor(
                tokenizer=make_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"�X"},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == "é€🙂�" * 5 + "é€🙂"
            assert len(tokens) == 69

    def test_long_byte_fallback_run_in_guided_and_glm_output(self):
        ids = self._byte_ids("🙂" * 9 + "X")
        for native_glm_stream in (None, True, False):
            kwargs = {}
            if native_glm_stream is not None:
                kwargs["native_glm_stream"] = native_glm_stream
            post = SglangStreamingPostProcessor(
                tokenizer=self._whole_run_byte_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={"🙂X"},
                **kwargs,
            )
            content, tokens = _stream_content_and_logprob_tokens(
                post, [[0, 5] + ids + [6, 3]]
            )
            assert content == '{"text": "' + "🙂" * 8, native_glm_stream
            assert tokens == (
                ["<|message_model|>", '{"text": "'] + ["", "", "", "🙂"] * 8
            ), native_glm_stream

    def test_replacement_token_before_byte_character_drops_its_bytes(self):
        # A genuine replacement character in one token (or two in
        # one token) before a byte-fallback character: whole-run
        # replacement hides it when the next character starts, and
        # the first byte of the stopped character must not span
        # empty at the boundary and keep its score. The double
        # token straddling a stop likewise drops whole.
        def make_tokenizer(whole_run, strip_space=False):
            base = (
                self._whole_run_byte_tokenizer()
                if whole_run
                else self._byte_tokenizer()
            )
            base._pieces = {
                **base._pieces,
                7: "\ufffd".encode(),
                8: "\ufffd\ufffd".encode(),
                9: b"\xef\xbf",
                10: b"\xbd",
                11: " \U0001f642".encode(),
                12: b" \xc3",
                13: b"\xa9",
            }
            if strip_space:
                decode = base.decode

                def stripping_decode(token_ids, skip_special_tokens=True):
                    text = decode(token_ids, skip_special_tokens)
                    return text[1:] if text.startswith(" ") else text

                base.decode = stripping_decode
            return base

        for whole_run in (True, False):
            post = SglangStreamingPostProcessor(
                tokenizer=make_tokenizer(whole_run),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"\U0001f642"},
            )
            ids = self._byte_ids("a") + [7] + self._byte_ids("\U0001f642")
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == "a\ufffd", whole_run
            assert len(tokens) == 2, (whole_run, tokens)

            post = SglangStreamingPostProcessor(
                tokenizer=make_tokenizer(whole_run),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"\U0001f642"},
            )
            content, tokens = _stream_content_and_logprob_tokens(
                post, [[8] + self._byte_ids("\U0001f642")]
            )
            assert content == "\ufffd\ufffd", whole_run
            assert len(tokens) == 1, (whole_run, tokens)

            post = SglangStreamingPostProcessor(
                tokenizer=make_tokenizer(whole_run),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"\ufffdX"},
            )
            content, tokens = _stream_content_and_logprob_tokens(
                post, [[7, 8] + self._byte_ids("X")]
            )
            assert content == "\ufffd\ufffd", whole_run
            assert len(tokens) == 1, (whole_run, tokens)

        # A long run of single-token replacement characters before
        # a stopped byte character keeps exactly the run's scores.
        post = SglangStreamingPostProcessor(
            tokenizer=make_tokenizer(True),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"\U0001f642"},
        )
        content, tokens = _stream_content_and_logprob_tokens(
            post, [[7] * 12 + self._byte_ids("\U0001f642")]
        )
        assert content == "\ufffd" * 12
        assert len(tokens) == 12, tokens

        # A replacement character split across ordinary tokens
        # after a double token: its first half spells two
        # replacement characters standalone, yet both halves form
        # the stopped character and drop.
        post = SglangStreamingPostProcessor(
            tokenizer=make_tokenizer(False),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"\ufffdX"},
        )
        content, tokens = _stream_content_and_logprob_tokens(
            post, [[8, 9, 10] + self._byte_ids("X")]
        )
        assert content == "\ufffd\ufffd"
        assert len(tokens) == 1, tokens

        # A space-plus-half-character token after a stripped-space
        # emoji token carries the visible space and forms the
        # stopped character, so it drops with the stop.
        post = SglangStreamingPostProcessor(
            tokenizer=make_tokenizer(True, strip_space=True),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"\u00e9"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [[11, 12, 13]])
        assert content == "\U0001f642 "
        assert tokens == ["\U0001f642"]

    def test_genuine_replacement_run_before_byte_character_drops_it(self):
        # Whole-run replacement hides a genuine replacement run
        # behind the next character's first byte, so the run plus
        # that byte decodes as a single replacement character.
        # Advancing there strands the byte with an empty span at
        # the run's boundary and keeps its score when a stop
        # suppresses its character; the advance is only proven
        # once what follows resynchronizes.
        tokenizer = self._whole_run_byte_tokenizer()
        tokenizer._pieces = {
            **tokenizer._pieces,
            7: "\ufffd".encode(),
            8: "\ufffd\ufffd".encode(),
        }
        for ids, stop, expected in [
            ([8, 7] + self._byte_ids("\u20ac\u00e9 "), "\u20ac", "\ufffd\ufffd\ufffd"),
            ([7, 7] + self._byte_ids("\ufffd "), "\ufffd ", "\ufffd\ufffd"),
        ]:
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={stop},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == expected, ids
            assert len(tokens) == 2, (ids, tokens)

    def _lossy_byte_tokenizer(self):
        # Standard lossy UTF-8: an incomplete sequence renders as a
        # single replacement character however many bytes it has, so
        # EF and EF BF both decode to one U+FFFD.
        class _LossyByteTokenizer:
            _pieces = {
                0: b"<|message_model|>",
                3: b"<|end_message|>",
                5: b'{"text": "',
                6: b'"}',
            }
            _special_ids = {0, 3}
            all_special_tokens = ["<|message_model|>", "<|end_message|>"]

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    bytes([token_id - 100])
                    if token_id >= 100
                    else self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                return raw.decode("utf-8", "replace")

        return _LossyByteTokenizer()

    def test_length_limited_incomplete_bytes_keep_their_logprobs(self):
        # A length-limited response ending mid-character: the
        # incomplete bytes render as one replacement character and
        # every requested score is returned when no stop matches.
        # Spanning the last byte past the end of the text made the
        # terminal flush withhold its score as unresolved framing.
        cases = [
            ([100 + 0xEF, 100 + 0xBF], "\ufffd"),
            (self._byte_ids("a") + [100 + 0xEF, 100 + 0xBF], "a\ufffd"),
            ([100 + byte for byte in b"\xf0\x9f\x99"], "\ufffd"),
            (self._byte_ids("\ufffd"), "\ufffd"),
            (self._byte_ids("a\ufffd"), "a\ufffd"),
        ]
        for ids, expected in cases:
            for batches in ([ids], [[token_id] for token_id in ids]):
                post = SglangStreamingPostProcessor(
                    tokenizer=self._lossy_byte_tokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=None,
                    stop_strings={"ZZZ"},
                )
                content, tokens = _stream_content_and_logprob_tokens(
                    post, batches, finish_reason="length"
                )
                assert content == expected, batches
                assert len(tokens) == len(ids), batches

        # The same tail inside guided JSON, plain and GLM.
        for native_glm_stream in (None, True, False):
            kwargs = {}
            if native_glm_stream is not None:
                kwargs["native_glm_stream"] = native_glm_stream
            ids = [0, 5, 100 + 0xEF, 100 + 0xBF, 6, 3]
            post = SglangStreamingPostProcessor(
                tokenizer=self._lossy_byte_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={"ZZZ"},
                **kwargs,
            )
            content, tokens = _stream_content_and_logprob_tokens(
                post, [ids], finish_reason="length"
            )
            assert content == '{"text": "\ufffd"}', native_glm_stream
            assert len(tokens) == len(ids), native_glm_stream

    def test_long_scored_byte_run_scales_linearly(self):
        # Reconstructing a coalesced byte run one character at a
        # time must not copy the remaining text or the preceding
        # token list for each character: eight times the run costs
        # roughly eight times the work, not the square.
        def run(count):
            ids = self._byte_ids("\U0001f642" * count)
            post = SglangStreamingPostProcessor(
                tokenizer=self._whole_run_byte_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"ZZZ"},
            )
            start = time.perf_counter()
            content, tokens = _stream_content_and_logprob_tokens(
                post, [ids], finish_reason="length"
            )
            elapsed = time.perf_counter() - start
            assert content == "\U0001f642" * count
            assert len(tokens) == len(ids)
            return elapsed

        small = min(run(512) for _ in range(3))
        large = run(4096)
        assert large < 14 * small + 0.25, (small, large)

    def test_punctuation_cleanup_deleted_space_keeps_visible_logprob(self):
        # Tokenizer cleanup removes a space before punctuation and
        # contractions, so a two-space token followed by a period
        # decodes to " .": one space survives in the response, the
        # other is deleted. Assigning the period to the two-space
        # token's span drops its logprob when a stop on "." leaves
        # the surviving space in the content.
        class _CleanupTokenizer:
            _pieces = {
                1: "  ",
                2: ".",
                3: "   ",
                4: "hi",
                5: "do ",
                6: "n't",
                7: "word ",
                8: "'s",
                9: "( ",
            }
            all_special_tokens = []

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(self._pieces[token_id] for token_id in token_ids)
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return (
                    text.replace(" n't", "n't").replace(" 's", "'s").replace("( ", "(")
                )

        tokenizer = _CleanupTokenizer()
        assert tokenizer.decode([1, 2]) == " ."
        for ids, stop, expected_content, expected_tokens in [
            ([1, 2], ".", " ", ["  "]),
            ([3, 2], ".", "  ", ["   "]),
            ([3, 2], " .", " ", []),
            ([4, 1, 2], ".", "hi ", ["hi", "  "]),
            ([5, 6], "n't", "do", ["do "]),
            ([7, 8], "'s", "word", ["word "]),
            ([9, 4], "hi", "(", ["("]),
            ([1, 2], "ZZZ", " .", ["  ", "."]),
        ]:
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={stop},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == expected_content, (ids, stop)
            assert tokens == expected_tokens, (ids, stop)

    def test_genuine_replacement_run_search_stops_at_first_candidate(self):
        # Advancing through a long genuine replacement-character
        # run chunk by chunk: once a cluster search has found the
        # validated candidate it will return, it must not keep
        # probing the rest of the 32-token window. The long prefix
        # decodes are therefore bounded by the first cluster's
        # window, however long the run is, instead of repeating
        # per character in the interior.
        def run(count):
            tokenizer = self._byte_tokenizer()
            decode = tokenizer.decode
            long_decodes = 0

            def counting_decode(token_ids, skip_special_tokens=True):
                nonlocal long_decodes
                if len(token_ids) > 8:
                    long_decodes += 1
                return decode(token_ids, skip_special_tokens)

            tokenizer.decode = counting_decode
            ids = self._byte_ids("\ufffd" * count)
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"ZZZ"},
            )
            content, tokens = _stream_content_and_logprob_tokens(
                post, [ids], finish_reason="length"
            )
            assert content == "\ufffd" * count
            assert len(tokens) == len(ids)
            return long_decodes

        assert run(80) <= 40

    def test_framing_held_ids_wait_for_stop_resolution(self):
        # A marker beginning with "]]" holds two ordinary brackets
        # in framing lookahead. Their IDs are not final yet: a stop
        # on the first bracket, found only when a later batch
        # releases them, drops the second. Reporting both IDs (and
        # counting both in usage) before that resolution leaves a
        # post-stop token in completion_token_ids and usage.
        class _DoubleBracketTokenizer:
            _pieces = {1: "[1", 2: "]", 3: "x", 4: "a"}
            all_special_tokens = ["]]ab<|end_message|>"]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(self._pieces[token_id] for token_id in token_ids)

        def make_post(stop):
            return SglangStreamingPostProcessor(
                tokenizer=_DoubleBracketTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={stop},
            )

        post = make_post("]")
        first = post.process_output({"token_ids": [2, 2], "finish_reason": None})
        assert first is None
        assert post.undecoded_token_count == 2
        second = post.process_output({"token_ids": [3], "finish_reason": None})
        assert post.locally_finished
        assert (second["delta"].get("content") or "") == ""
        # Second bracket and the x both follow the stop; only the
        # first bracket, which completes it, is reported.
        assert post.post_stop_token_count() == 2

        # Text before the held brackets streams, but the bracket
        # IDs still wait.
        post = make_post("]")
        first = post.process_output({"token_ids": [1, 2, 2], "finish_reason": None})
        assert first["delta"].get("content") == "[1"
        assert post.undecoded_token_count == 2
        post.process_output({"token_ids": [3], "finish_reason": None})
        assert post.post_stop_token_count() == 2

        # The held text can also grow before it resolves: "]]a"
        # is still a marker prefix, so all three IDs wait, and a
        # stop on the first bracket drops the other two plus the
        # releasing token.
        post = make_post("]")
        post.process_output({"token_ids": [2, 2], "finish_reason": None})
        assert post.undecoded_token_count == 2
        post.process_output({"token_ids": [4], "finish_reason": None})
        assert post.undecoded_token_count == 3
        post.process_output({"token_ids": [3], "finish_reason": None})
        assert post.locally_finished
        assert post.post_stop_token_count() == 3

        # Released as content with no stop match, every held ID
        # becomes reportable and nothing is dropped.
        post = make_post("]z")
        post.process_output({"token_ids": [2, 2], "finish_reason": None})
        assert post.undecoded_token_count == 2
        second = post.process_output({"token_ids": [3], "finish_reason": None})
        assert second["delta"].get("content") == "]]x"
        assert post.undecoded_token_count == 0
        assert post.post_stop_token_count() == 0

        # A terminal flush releases the brackets the same way.
        post = make_post("]")
        post.process_output({"token_ids": [2, 2], "finish_reason": None})
        assert post.undecoded_token_count == 2
        post.process_output({"token_ids": [], "finish_reason": "length"})
        assert post.locally_finished
        assert post.post_stop_token_count() == 1

    def test_framing_held_context_stays_bounded_across_batches(self):
        # Successive batches that each end in held text must not
        # accumulate the released prefix as decode context for the
        # hold: ",[1]" releases the previous bracket and holds the
        # next, and a stream of "]" holds the last two while
        # releasing one per batch. Either way the saved context
        # grew with the response and was recopied per batch --
        # quadratic copying for a one-character hold, even with
        # logprobs disabled and an unmatched stop.
        class _DoubleBracketTokenizer:
            _pieces = {1: "[1", 2: "]", 3: "x", 5: ","}
            all_special_tokens = ["]]ab<|end_message|>"]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(self._pieces[token_id] for token_id in token_ids)

        def make_post():
            return SglangStreamingPostProcessor(
                tokenizer=_DoubleBracketTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={"ZZZ"},
            )

        post = make_post()
        content = ""
        for _ in range(50):
            delta = post.process_output({"token_ids": [5, 1, 2], "finish_reason": None})
            content += delta["delta"].get("content") or ""
            assert len(post._guided_framing_pending_context_ids) <= 8
            assert post.undecoded_token_count == 1
        delta = post.process_output({"token_ids": [3], "finish_reason": None})
        content += delta["delta"].get("content") or ""
        assert content == ",[1]" * 50 + "x"
        assert post.undecoded_token_count == 0
        assert post.post_stop_token_count() == 0

        post = make_post()
        content = ""
        for _ in range(50):
            delta = post.process_output({"token_ids": [2], "finish_reason": None})
            if delta is not None:
                content += delta["delta"].get("content") or ""
            assert len(post._guided_framing_pending_context_ids) <= 8
        assert post.undecoded_token_count == 2
        delta = post.process_output({"token_ids": [3], "finish_reason": None})
        content += delta["delta"].get("content") or ""
        assert content == "]" * 50 + "x"
        assert post.undecoded_token_count == 0
        assert post.post_stop_token_count() == 0

    def test_framing_held_context_does_not_split_utf8(self):
        # The bounded saved context can start inside a UTF-8
        # sequence: '[["éaaaaaa"]]' holds both closing brackets
        # for a marker beginning with "]]", and the eight IDs
        # before them start on the continuation byte of é.
        # Re-decoding that invalid run when an empty terminal
        # frame releases the brackets renders replacement
        # characters where the original decode had "]", so a
        # stop on the first bracket counted both held IDs in
        # usage and completion_token_ids. The saved context must
        # land on a verified decode boundary, and the kept count
        # resolves from the held tokens' original ranges.
        for make_tokenizer in (
            self._whole_run_byte_tokenizer,
            self._byte_tokenizer,
            self._lossy_byte_tokenizer,
        ):
            for text in (
                '[["\u00e9aaaaaa"]]',
                '[["\U0001f642aaaa"]]',
                '[["\u00e9aaaaaaaaaa"]]',
            ):
                tokenizer = make_tokenizer()
                tokenizer.all_special_tokens = [
                    *tokenizer.all_special_tokens,
                    "]]ab<|end_message|>",
                ]
                post = SglangStreamingPostProcessor(
                    tokenizer=tokenizer,
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                    stop_strings={"]"},
                )
                first = post.process_output(
                    {"token_ids": self._byte_ids(text), "finish_reason": None}
                )
                assert first["delta"].get("content") == text[:-2], text
                assert post.undecoded_token_count == 2, text
                assert len(post._guided_framing_pending_context_ids) <= 8, text
                post.process_output({"token_ids": [], "finish_reason": "length"})
                assert post.locally_finished, text
                # Only the second bracket follows the stop.
                assert post.post_stop_token_count() == 1, text

        # Released by a later batch instead of a terminal frame,
        # and with the hold growing one bracket at a time: the
        # releasing token follows the stop as well.
        tokenizer = self._whole_run_byte_tokenizer()
        tokenizer.all_special_tokens = [
            *tokenizer.all_special_tokens,
            "]]ab<|end_message|>",
        ]

        def make_post():
            return SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={"]"},
            )

        post = make_post()
        post.process_output(
            {"token_ids": self._byte_ids('[["\u00e9aaaaaa"]]'), "finish_reason": None}
        )
        assert post.undecoded_token_count == 2
        post.process_output({"token_ids": self._byte_ids("x"), "finish_reason": None})
        assert post.locally_finished
        assert post.post_stop_token_count() == 2

        post = make_post()
        post.process_output(
            {"token_ids": self._byte_ids('[["\u00e9aaaaaa"]'), "finish_reason": None}
        )
        assert post.undecoded_token_count == 1
        post.process_output({"token_ids": self._byte_ids("]"), "finish_reason": None})
        assert post.undecoded_token_count == 2
        post.process_output({"token_ids": [], "finish_reason": "length"})
        assert post.locally_finished
        assert post.post_stop_token_count() == 1

    def test_cleanup_stop_resolves_on_generated_suffix(self):
        # Punctuation cleanup rewrites the previous batch's tail:
        # "hi  " plus two period IDs decodes to "hi ." then
        # "hi ..", so only the second period contributes "." to
        # the incremental output. A stop on "." completes at the
        # second period and both IDs stay in completion usage,
        # even though the first prefix already ends with ".".
        class _CleanupTokenizer:
            _pieces = {1: "  ", 2: ".", 4: "hi"}
            all_special_tokens = []

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(self._pieces[token_id] for token_id in token_ids)
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        post = SglangStreamingPostProcessor(
            tokenizer=_CleanupTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"."},
        )
        first = post.process_output({"token_ids": [4, 1], "finish_reason": None})
        assert first["delta"].get("content") == "hi  "
        post.process_output({"token_ids": [2, 2], "finish_reason": None})
        assert post.locally_finished
        assert post.post_stop_token_count() == 0

        # A trailing token after the completing period still drops.
        post = SglangStreamingPostProcessor(
            tokenizer=_CleanupTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"."},
        )
        post.process_output({"token_ids": [4, 1], "finish_reason": None})
        post.process_output({"token_ids": [2, 2, 4], "finish_reason": None})
        assert post.locally_finished
        assert post.post_stop_token_count() == 1

    def test_large_cleanup_batch_stop_search_is_bounded(self):
        # Alternating two-space and period IDs decode to repeated
        # " ." pairs under punctuation cleanup. No standalone
        # anchor matches inside the cluster search window, so the
        # batch gets one joint span; resolving a stop at the end
        # by scanning every growing prefix decoded each prefix in
        # turn -- quadratic copying in the synchronous flush.
        # With logprobs enabled the shared span must not drop
        # every score either: only the "hi" score follows the
        # boundary, and resolving that within the joint span
        # keeps multi-token tokenizer calls logarithmic in the
        # batch size (single-token calls are the per-token
        # logprob spellings).
        class _CleanupTokenizer:
            _pieces = {1: "  ", 2: ".", 4: "hi"}
            all_special_tokens = []

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(self._pieces[token_id] for token_id in token_ids)
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        def run(pairs):
            tokenizer = _CleanupTokenizer()
            decode = tokenizer.decode
            calls = 0
            decoded_ids = 0

            def counting_decode(token_ids, skip_special_tokens=True):
                nonlocal calls, decoded_ids
                calls += len(token_ids) > 1
                decoded_ids += len(token_ids)
                return decode(token_ids, skip_special_tokens)

            tokenizer.decode = counting_decode
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"hi"},
            )
            token_ids = [1, 2] * pairs + [4]
            choice = post.process_output(
                {
                    "token_ids": token_ids,
                    "log_probs": [-0.1] * len(token_ids),
                    "finish_reason": None,
                }
            )
            assert choice["delta"].get("content") == " ." * pairs
            assert len(choice["logprobs"]["content"]) == 2 * pairs
            assert post.locally_finished
            assert post.post_stop_token_count() == 0
            return calls, decoded_ids

        small_calls, _ = run(100)
        large_calls, large_ids = run(400)
        assert large_calls <= small_calls + 8, (small_calls, large_calls)
        assert large_ids <= 20 * 801, large_ids

    def _cleanup_whole_run_tokenizer(self):
        # Punctuation cleanup plus whole-run byte fallback: ids
        # 1/2 are a two-space and a period token, 3 is "hi", 9 is
        # "ab", and byte-fallback ids are 100 + byte value. An
        # incomplete trailing sequence replaces the completed
        # non-ASCII characters of the same byte run.
        class _CleanupWholeRunTokenizer:
            _pieces = {1: b"  ", 2: b".", 3: b"hi", 9: b"ab"}
            all_special_tokens = []

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    bytes([token_id - 100])
                    if token_id >= 100
                    else self._pieces[token_id]
                    for token_id in token_ids
                )
                for cut in range(len(raw), -1, -1):
                    try:
                        head = raw[:cut].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        continue
                tail = raw[cut:]
                if tail:
                    ascii_head = "".join(char for char in head if ord(char) < 128)
                    text = ascii_head + "\ufffd" * len(tail)
                else:
                    text = head
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        return _CleanupWholeRunTokenizer()

    def test_joint_cleanup_span_stop_survives_byte_dip(self):
        # Cleanup removes every standalone anchor in the cluster
        # window, so twenty " ." pairs, three emoji and three
        # ASCII tokens share one joint span. Prefix 48 completes
        # the stop; prefix 49 starts the third emoji and the
        # whole-run decoder temporarily hides the first two, so
        # bisecting on covering or reaching ruled prefix 48 out
        # and counted the third emoji's IDs toward usage. The
        # retained pairs keep their scores, resolved within the
        # shared span.
        ids = [1, 2] * 20 + self._byte_ids("🙂🙂🙂abc")
        post = SglangStreamingPostProcessor(
            tokenizer=self._cleanup_whole_run_tokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"🙂🙂"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [ids])
        assert content == " ." * 20
        assert tokens == ["  ", "."] * 20
        assert post.post_stop_token_count() == 7

    def test_joint_span_score_boundary_inside_region(self):
        # The score boundary can sit inside a joint span whose
        # last token contributes text the following token deletes
        # (a trailing space cleanup removes), and inside the
        # region a pending stop suffix holds back: neither drops
        # or holds the whole group.
        ids = [1, 2] * 9 + [9] + [1, 2] * 7 + [3]
        post = SglangStreamingPostProcessor(
            tokenizer=self._cleanup_whole_run_tokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"b . ."},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [ids])
        assert content == " ." * 9 + "a"
        assert len(tokens) == 18

        post = SglangStreamingPostProcessor(
            tokenizer=self._cleanup_whole_run_tokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={".hi"},
        )
        choice = post.process_output(
            {
                "token_ids": [1, 2] * 20,
                "log_probs": [-0.1] * 40,
                "finish_reason": None,
            }
        )
        assert choice["delta"].get("content") == (" ." * 20)[:-1]
        assert len(choice["logprobs"]["content"]) == 39
        choice = post.process_output(
            {"token_ids": [3], "log_probs": [-0.1], "finish_reason": None}
        )
        assert post.locally_finished
        assert not (choice.get("logprobs") or {}).get("content")

    def test_mixed_cleanup_byte_cluster_keeps_retained_scores(self):
        # A cluster mixing cleanup pairs with whole-run byte
        # characters: a displaced core matching repeated text
        # later in the cluster assigned ends past the group and
        # spans ran backwards across groups, so the first
        # crossing span dropped retained scores; and the first
        # byte of a stopped character could end empty at the
        # boundary, keeping its score.
        ids = (
            self._byte_ids("€")
            + [5, 5, 1, 2, 6]
            + self._byte_ids("é🙂")
            + [5]
            + self._byte_ids("€€")
            + [1, 2, 1, 2, 6, 5]
            + self._byte_ids("🙂🙂")
        )
        # Ids 5/6 spell "," and " x" in this tokenizer.
        tokenizer = self._cleanup_whole_run_tokenizer()
        tokenizer._pieces = {**tokenizer._pieces, 5: b",", 6: b" x"}
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"🙂🙂"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [ids])
        assert content == "€,, . xé🙂,€€ . . x,"
        assert len(tokens) == 27

        ids = [3, 5, 1, 2] + self._byte_ids("€") + [6] + self._byte_ids("é🙂")
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"é"},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [ids])
        assert content == "hi, .€ x"
        assert len(tokens) == 8
        assert post.post_stop_token_count() == 4

    def test_replacement_run_stop_not_ruled_out_by_incomplete_next_char(self):
        # Prefix 52 completes four byte-encoded replacement
        # characters. Prefix 55 is three bytes into the emoji:
        # the whole-run decoder hides the four completed
        # characters and emits three replacement glyphs for the
        # incomplete sequence, and that shorter text happens to
        # match the final text's prefix. Treating it as a
        # verified boundary below the stop ruled prefix 52 out
        # and kept the emoji's IDs in usage.
        ids = [1, 2] * 20 + self._byte_ids("\ufffd" * 4 + "🙂abc")
        post = SglangStreamingPostProcessor(
            tokenizer=self._cleanup_whole_run_tokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"\ufffd" * 4},
        )
        content, tokens = _stream_content_and_logprob_tokens(post, [ids])
        assert content == " ." * 20
        assert tokens == ["  ", "."] * 20
        assert post.post_stop_token_count() == 7

        # The same coincidence at other batch sizes and run
        # lengths: the completing prefix is the one that first
        # spells the stop, however the incomplete next character
        # renders behind it.
        for pairs, run, stop_len, post_stop in (
            (17, 2, 2, 11),
            (21, 5, 3, 13),
            (25, 3, 3, 7),
            # A long genuine run: every prefix in it ends with a
            # replacement character, so the score boundary before
            # it must still resolve within the joint span.
            (20, 400, 400, 7),
        ):
            ids = [1, 2] * pairs + self._byte_ids("\ufffd" * run + "🙂abc")
            post = SglangStreamingPostProcessor(
                tokenizer=self._cleanup_whole_run_tokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"\ufffd" * stop_len},
            )
            content, tokens = _stream_content_and_logprob_tokens(post, [ids])
            assert content == " ." * pairs, (pairs, run, stop_len)
            assert len(tokens) == 2 * pairs, (pairs, run, stop_len)
            assert post.post_stop_token_count() == post_stop, (pairs, run, stop_len)

    def test_joint_span_held_by_framing_keeps_scores_before_stop(self):
        # Twenty cleanup pairs inside a JSON string, then the
        # closing quote and both brackets, share one joint span.
        # A marker beginning "]]" holds the brackets in framing
        # lookahead, so the group was skipped when joint-span
        # metadata was recorded. The empty terminal flush
        # releases them and stop="]" then dropped every score in
        # the group, including scores for text already returned.
        tokenizer = self._cleanup_whole_run_tokenizer()
        tokenizer._pieces = {
            **tokenizer._pieces,
            10: b'[["',
            11: b'"',
            12: b"]",
        }
        tokenizer.all_special_tokens = ["]]ab<|end_message|>"]
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={"]"},
        )
        opening = post.process_output({"token_ids": [10], "finish_reason": None})
        assert opening["delta"].get("content") == '[["'
        ids = [1, 2] * 20 + [11, 12, 12]
        first = post.process_output(
            {
                "token_ids": ids,
                "log_probs": [-0.1] * len(ids),
                "finish_reason": None,
            }
        )
        assert first["delta"].get("content") == " ." * 20 + '"'
        assert not (first.get("logprobs") or {}).get("content")
        second = post.process_output(
            {"token_ids": [], "log_probs": [], "finish_reason": "length"}
        )
        assert post.locally_finished
        assert not (second["delta"].get("content") or "")
        tokens = [
            e["token"] for e in (second.get("logprobs") or {}).get("content") or []
        ]
        assert tokens == ["  ", "."] * 20 + ['"']
        assert post.post_stop_token_count() == 1

        # The boundary can also sit inside the held text, the
        # hold can grow before it releases, and a stop before
        # the held text settles the group without the hold ever
        # resolving: in each case the scores for returned text
        # survive and the suppressed ones drop.
        def run(stop, batches):
            tokenizer = self._cleanup_whole_run_tokenizer()
            tokenizer._pieces = {
                **tokenizer._pieces,
                10: b'[["',
                11: b'"',
                12: b"]",
                13: b"x",
                14: b"a",
                15: b"ab",
            }
            tokenizer.all_special_tokens = ["]]ab<|end_message|>"]
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                stop_strings={stop},
            )
            post.process_output({"token_ids": [10], "finish_reason": None})
            content, tokens = _stream_content_and_logprob_tokens(
                post, batches, finish_reason="length"
            )
            return post, content, tokens

        pairs_and_quote = ["  ", "."] * 20 + ['"']
        # Released by the next batch, stop on the second bracket.
        post, content, tokens = run("]x", [ids, [13]])
        assert content == " ." * 20 + '"]'
        assert tokens == pairs_and_quote + ["]"]
        assert post.post_stop_token_count() == 0
        # The hold grows to "]]a" before the terminal flush.
        post, content, tokens = run("]a", [ids, [14], []])
        assert content == " ." * 20 + '"]'
        assert tokens == pairs_and_quote + ["]"]
        assert post.post_stop_token_count() == 0
        # One bracket at a time into the hold.
        post, content, tokens = run("]", [[1, 2] * 20 + [11, 12], [12], []])
        assert content == " ." * 20 + '"'
        assert tokens == pairs_and_quote
        assert post.post_stop_token_count() == 1
        # Stop inside the string, before the held brackets.
        post, content, tokens = run("a", [[1, 2] * 20 + [15, 11, 12, 12]])
        assert content == " ." * 20
        assert tokens == ["  ", "."] * 20
        assert post.post_stop_token_count() == 3

    def test_structural_spelling_marker_needs_its_special_token(self):
        # A registered special token spelled "]]" cannot be told
        # apart from two ordinary closing brackets by spelling:
        # stripping every occurrence deletes the delimiters of
        # {"v":[[0]]} and returns invalid guided JSON. Only an
        # occurrence the special id itself generated is framing;
        # inside a string even that is data.
        class _StructuralMarkerTokenizer:
            _pieces = {
                1: '{"v":[[0',
                2: "]",
                3: "}",
                4: "]]",  # the special token
                5: '{"v":"]]',
                6: '"}',
                7: '{"v":"',
            }
            _special_ids = {4}
            all_special_tokens = ["]]"]
            all_special_ids = [4]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        def run(batches):
            post = SglangStreamingPostProcessor(
                tokenizer=_StructuralMarkerTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        # Ordinary brackets close the nested arrays, however they
        # are batched; a lone bracket is not held back either.
        assert run([[1, 2, 2, 3]]) == '{"v":[[0]]}'
        assert run([[1], [2], [2], [3]]) == '{"v":[[0]]}'
        assert run([[1, 2], [2, 3]]) == '{"v":[[0]]}'
        # The special token after the JSON value is framing.
        assert run([[1, 2, 2, 3, 4]]) == '{"v":[[0]]}'
        assert run([[1, 2, 2, 3], [4]]) == '{"v":[[0]]}'
        # Inside a string the special token is data, and ordinary
        # brackets after it still close the value.
        assert run([[5, 6]]) == '{"v":"]]" }'.replace(" ", "")
        assert run([[7, 4, 6]]) == '{"v":"]]" }'.replace(" ", "")
        assert run([[1, 4, 3]]) == '{"v":[[0}'
        # Unlisted in all_special_tokens, the special token is
        # still framing at its own offset and nowhere else.
        tokenizer = _StructuralMarkerTokenizer()
        tokenizer.all_special_tokens = []
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        assert _stream_content(post, [1, 2, 2, 3, 4], batch_size=5) == '{"v":[[0]]}'

    def test_long_replacement_run_stop_search_is_bounded(self):
        # Twenty cleanup pairs make the batch one joint span, and
        # every prefix inside a long genuine replacement run ends
        # with a replacement character. Distrusting all of them
        # as possible incomplete tails made each search probe
        # walk back the full cluster window: about 200
        # growing-prefix decodes for 400 replacement characters,
        # even with logprobs disabled. An incomplete tail renders
        # at most three glyphs, so a longer verbatim run is a
        # genuine boundary and the search stays logarithmic.
        def run(run_length):
            tokenizer = self._cleanup_whole_run_tokenizer()
            decode = tokenizer.decode
            calls = 0
            decoded_ids = 0

            def counting_decode(token_ids, skip_special_tokens=True):
                nonlocal calls, decoded_ids
                calls += len(token_ids) > 1
                decoded_ids += len(token_ids)
                return decode(token_ids, skip_special_tokens)

            tokenizer.decode = counting_decode
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={"hi"},
            )
            token_ids = [1, 2] * 20 + self._byte_ids("\ufffd" * run_length) + [3]
            choice = post.process_output(
                {"token_ids": token_ids, "finish_reason": None}
            )
            assert choice["delta"].get("content") == (" ." * 20 + "\ufffd" * run_length)
            assert post.locally_finished
            assert post.post_stop_token_count() == 0
            return calls, decoded_ids

        small_calls, _ = run(100)
        large_calls, large_ids = run(400)
        assert large_calls <= small_calls + 8, (small_calls, large_calls)
        assert large_ids <= 30 * 1241, large_ids


class TestGuidedJsonSixthReviewRegressions:
    """Ordinary spellings, shared-range offsets, and deferral cost."""

    def test_ordinary_spelling_marker_needs_its_special_token(self):
        # A registered special token spelled "1" was stripped by
        # spelling wherever it occurred, silently turning an
        # ordinary 12 into 2. Any spelling ordinary text could
        # produce -- digits, letters, punctuation, or a mix -- is
        # framing only where its special token generated it; a
        # marker using a character guided JSON cannot contain
        # outside a string ("<|im_end|>") still strips by spelling.
        for spelling in (
            "1",
            "12",
            "a",
            "true",
            "e",
            "-",
            ".",
            "1.5",
            "x!",
            "hello",
            "[gMASK]",
            "im_end",
        ):

            class _OrdinaryMarkerTokenizer:
                _pieces = {
                    1: '{"v":12}',
                    2: '{"v":"',
                    3: '"}',
                    4: spelling,  # the special token
                    5: '{"v":12}' + spelling,  # ordinary spelling
                    6: spelling + '{"v":12}',
                }
                _special_ids = {4}
                all_special_tokens = [spelling]
                all_special_ids = [4]

                def decode(self, token_ids, skip_special_tokens=True):
                    return "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )

            def run(batches, tokenizer=None, **kwargs):
                post = SglangStreamingPostProcessor(
                    tokenizer=tokenizer or _OrdinaryMarkerTokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                    **kwargs,
                )
                parts = []
                for index, batch in enumerate(batches):
                    choice = post.process_output(
                        {
                            "token_ids": batch,
                            "finish_reason": (
                                "stop" if index == len(batches) - 1 else None
                            ),
                        }
                    )
                    for item in choice if isinstance(choice, list) else [choice]:
                        if item:
                            parts.append(item["delta"].get("content") or "")
                return "".join(parts)

            # Ordinary occurrences survive, however batched; the
            # special token framing the JSON is stripped, and
            # inside a string it is data.
            assert run([[5]]) == '{"v":12}' + spelling, spelling
            assert run([[6]]) == spelling + '{"v":12}', spelling
            assert run([[1, 4]]) == '{"v":12}', spelling
            assert run([[4, 1]]) == '{"v":12}', spelling
            assert run([[1], [4]]) == '{"v":12}', spelling
            assert run([[2, 4, 3]]) == '{"v":"' + spelling + '"}', spelling
            # Unlisted in all_special_tokens, the token is learned
            # from its skip behavior -- and learning it must not
            # make later ordinary occurrences framing.
            tokenizer = _OrdinaryMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[1, 4]], tokenizer) == '{"v":12}', spelling
            tokenizer = _OrdinaryMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[4], [5]], tokenizer) == '{"v":12}' + spelling, spelling
            # The GLM branch strips framing before its own parsing,
            # so a genuine "[gMASK]" goes and an ordinary 12 stays.
            if spelling == "[gMASK]":
                for stream in (True, False):
                    assert run([[4, 1]], native_glm_stream=stream) == '{"v":12}', stream

        # A distinctive marker cannot collide with ordinary guided
        # JSON outside a string, so it still strips by spelling
        # even when ordinary tokens spelled it.
        class _DistinctiveMarkerTokenizer:
            _pieces = {1: '{"v":12}', 4: "<|im_end|>", 5: '{"v":12}<|im_end|>'}
            _special_ids = {4}
            all_special_tokens = ["<|im_end|>"]
            all_special_ids = [4]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        post = SglangStreamingPostProcessor(
            tokenizer=_DistinctiveMarkerTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        assert _stream_content(post, [5], batch_size=1) == '{"v":12}'

        # An ordinary digit that could start a longer ordinary
        # spelling marker is not held back: the special token
        # decodes atomically, so it cannot be half of one.
        class _NumericMarkerTokenizer:
            _pieces = {1: '{"v":1', 2: "2}", 3: "12"}
            _special_ids = {3}
            all_special_tokens = ["12"]
            all_special_ids = [3]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        post = SglangStreamingPostProcessor(
            tokenizer=_NumericMarkerTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        first = post.process_output({"token_ids": [1], "finish_reason": None})
        assert first["delta"].get("content") == '{"v":1'
        rest = post.process_output({"token_ids": [2], "finish_reason": "stop"})
        assert rest["delta"].get("content") == "2}"

    def test_cleanup_joint_span_special_offset_resolved(self):
        # Twenty two-space/period pairs inside a string value make
        # the terminal batch one joint span under punctuation
        # cleanup, so the special token after the object shared a
        # range covering the rest of the batch. Its length did not
        # match its spelling, no offset was set, and the filter
        # emitted "]]" after the object as invalid JSON. The known
        # special id's offset is resolved by prefix decoding when
        # the general ranges are shared.
        class _CleanupSpecialTokenizer:
            _pieces = {
                1: b"  ",
                2: b".",
                10: b'{"v":"',
                11: b'"}',
                12: b"]]",  # special
                13: b"1",  # special
                14: b'{"v":12}',
                15: b"]",
            }
            _special_ids = {12, 13}
            all_special_tokens = ["]]", "1"]
            all_special_ids = [12, 13]

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                text = raw.decode("utf-8")
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        def run(batches):
            post = SglangStreamingPostProcessor(
                tokenizer=_CleanupSpecialTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        pairs = [1, 2] * 20
        base = '{"v":"' + " ." * 20 + '"}'
        assert run([[10] + pairs + [11, 12]]) == base
        assert run([[10] + pairs + [11, 13]]) == base
        assert run([[10] + pairs + [11, 12, 13]]) == base
        assert run([[10] + pairs, [11, 12]]) == base
        # Ordinary brackets after the same joint span are content,
        # a special before ordinary text still strips, and inside
        # the string the special token is data.
        assert run([[10] + pairs + [11, 15, 15]]) == base + "]]"
        assert run([[10] + pairs + [11, 12, 14]]) == base + '{"v":12}'
        assert run([[10] + pairs + [12, 11]]) == '{"v":"' + " ." * 20 + ']]"}'

    def test_joint_span_framing_deferral_is_linear(self):
        # The joint-span-held-by-framing batch at scale: every
        # token shares one span overlapping the two held brackets,
        # so every score is deferred. Deduplicating each deferred
        # entry by rebuilding the list made that quadratic in a
        # synchronous flush; a first-time span cannot already have
        # a deferred entry, so appending is enough.
        tokenizer = (
            TestGuidedJsonFifthReviewRegressions()._cleanup_whole_run_tokenizer()
        )
        tokenizer._pieces = {
            **tokenizer._pieces,
            10: b'[["',
            11: b'"',
            12: b"]",
        }
        tokenizer.all_special_tokens = ["]]ab<|end_message|>"]
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={"]"},
        )
        opening = post.process_output({"token_ids": [10], "finish_reason": None})
        assert opening["delta"].get("content") == '[["'
        pairs = 16_000
        ids = [1, 2] * pairs + [11, 12, 12]
        start = time.perf_counter()
        first = post.process_output(
            {
                "token_ids": ids,
                "log_probs": [-0.1] * len(ids),
                "finish_reason": None,
            }
        )
        elapsed = time.perf_counter() - start
        assert first["delta"].get("content") == " ." * pairs + '"'
        assert not (first.get("logprobs") or {}).get("content")
        assert elapsed < 5.0, elapsed
        second = post.process_output(
            {"token_ids": [], "log_probs": [], "finish_reason": "length"}
        )
        tokens = [
            entry["token"]
            for entry in (second.get("logprobs") or {}).get("content") or []
        ]
        assert tokens == ["  ", "."] * pairs + ['"']
        assert post.post_stop_token_count() == 1


class TestGuidedJsonSeventhReviewRegressions:
    """Contextual marker whitespace, quoted markers, mixed scoring."""

    def test_marker_spelling_located_within_contextual_whitespace(self):
        # SentencePiece-style decode strips one leading space from a
        # standalone sequence, so the special token below spells "1"
        # alone but contributes " 1" after "{}". Its verified range
        # covers both characters; requiring the range to spell the
        # marker exactly (or a prefix decode to append exactly "1")
        # rejected the offset and emitted "{} 1" as invalid JSON.
        # The spelling is located within the verified range instead;
        # the contextual whitespace is the token's own contribution
        # and goes with it, as skipping the id would remove both.
        for spelling in ("1", "true", "[gMASK]"):

            class _ContextualMarkerTokenizer:
                _pieces = {
                    1: "{}",
                    2: " " + spelling,  # special token
                    3: "{} " + spelling,  # ordinary occurrence
                    4: '{"v":"',
                    5: '"}',
                }
                _special_ids = {2}
                all_special_tokens = [spelling]
                all_special_ids = [2]

                def decode(self, token_ids, skip_special_tokens=True):
                    text = "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )
                    return text[1:] if text.startswith(" ") else text

            def run(batches, tokenizer=None):
                post = SglangStreamingPostProcessor(
                    tokenizer=tokenizer or _ContextualMarkerTokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                )
                parts = []
                for index, batch in enumerate(batches):
                    choice = post.process_output(
                        {
                            "token_ids": batch,
                            "finish_reason": (
                                "stop" if index == len(batches) - 1 else None
                            ),
                        }
                    )
                    if choice:
                        parts.append(choice["delta"].get("content") or "")
                return "".join(parts)

            assert (
                _ContextualMarkerTokenizer().decode([2], skip_special_tokens=False)
                == spelling
            )
            assert run([[1, 2]]) == "{}", spelling
            assert run([[1], [2]]) == "{}", spelling
            assert run([[2, 1]]) == "{}", spelling
            # Ordinary occurrences and in-string data survive.
            assert run([[3]]) == "{} " + spelling, spelling
            assert run([[4, 2, 5]]) == '{"v":" ' + spelling + '"}', spelling
            # Learned from skip behavior when unlisted, same result.
            tokenizer = _ContextualMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[1, 2]], tokenizer) == "{}", spelling

        # Contextual whitespace around a quoted marker (findings
        # one and two combined) and after a cleanup joint span,
        # where the offset is proven by prefix decoding rather
        # than an exact range.
        class _ContextualQuotedTokenizer:
            _pieces = {
                1: b"  ",
                2: b".",
                10: b'{"v":"',
                11: b'"}',
                12: b' "<tag>"',  # special, contextual leading space
                13: b'{"v":"<tag>"}',
            }
            _special_ids = {12}
            all_special_tokens = ['"<tag>"']
            all_special_ids = [12]

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                text = raw.decode("utf-8")
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text[1:] if text.startswith(" ") else text

        def run_quoted(batches):
            post = SglangStreamingPostProcessor(
                tokenizer=_ContextualQuotedTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        assert run_quoted([[13, 12]]) == '{"v":"<tag>"}'
        pairs = [1, 2] * 20
        base = '{"v":"' + " ." * 20 + '"}'
        assert run_quoted([[10] + pairs + [11, 12]]) == base
        assert run_quoted([[10] + pairs + [12, 11]]) == (
            '{"v":"' + " ." * 20 + ' "<tag>""}'
        )

    def test_quoted_marker_spelling_needs_its_special_token(self):
        # A registered marker spelled '"<tag>"', quotes included, can
        # be produced by ordinary ids as a JSON string value. The
        # "<" exempted it from the offset check and the scanner
        # tested the full match at the opening quote, before
        # entering the string, stripping the value to {"v":}. A
        # marker containing a quote can cross into a string, so it
        # needs a verified special-token offset like an ordinary
        # spelling.
        for spelling in ('"<tag>"', '"a|b"', '<tag>"'):

            class _QuotedMarkerTokenizer:
                _pieces = {
                    1: '{"v":' + spelling + "}",  # ordinary value
                    2: spelling,  # special token
                    3: '{"v":1}',
                    4: '{"v":"',
                    5: '"}',
                }
                _special_ids = {2}
                all_special_tokens = [spelling]
                all_special_ids = [2]

                def decode(self, token_ids, skip_special_tokens=True):
                    return "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )

            def run(batches, tokenizer=None):
                post = SglangStreamingPostProcessor(
                    tokenizer=tokenizer or _QuotedMarkerTokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                )
                parts = []
                for index, batch in enumerate(batches):
                    choice = post.process_output(
                        {
                            "token_ids": batch,
                            "finish_reason": (
                                "stop" if index == len(batches) - 1 else None
                            ),
                        }
                    )
                    if choice:
                        parts.append(choice["delta"].get("content") or "")
                return "".join(parts)

            assert run([[1]]) == '{"v":' + spelling + "}", spelling
            assert run([[3, 2]]) == '{"v":1}', spelling
            assert run([[2, 3]]) == '{"v":1}', spelling
            assert run([[3], [2]]) == '{"v":1}', spelling
            # Inside a string the special token is data.
            assert run([[4, 2, 5]]) == '{"v":"' + spelling + '"}', spelling
            # Unlisted: learned from skip behavior, and learning it
            # must not make a later ordinary value framing.
            tokenizer = _QuotedMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[3, 2]], tokenizer) == '{"v":1}', spelling
            tokenizer = _QuotedMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[2], [1]], tokenizer) == '{"v":' + spelling + "}", spelling

    def test_mixed_scored_unscored_frames_keep_first_scores(self):
        # One frame per flush: "A" plus the first byte of "é" with
        # scores, then the final byte plus "A" and the first byte of
        # a second "é" without scores, then the final byte and "Z"
        # without scores. The decoder releases "AéAéZ" together and
        # the reverse entry match associated the first occurrence's
        # scores with the repeated ids of the second, so a stop on
        # "AéZ" removed both scores for the retained "Aé". Each
        # score's generated-token position is recorded when queued.
        tokenizer = TestGuidedJsonFifthReviewRegressions()._byte_tokenizer()
        a_id = 100 + ord("A")
        z_id = 100 + ord("Z")
        first_byte, second_byte = (100 + byte for byte in "é".encode())

        def run(frames, stop):
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={stop},
            )
            parts = []
            tokens = []
            for index, (batch, scored) in enumerate(frames):
                payload = {
                    "token_ids": batch,
                    "finish_reason": "stop" if index == len(frames) - 1 else None,
                }
                if scored:
                    payload["log_probs"] = [-0.1] * len(batch)
                choice = post.process_output(payload)
                if choice:
                    parts.append(choice["delta"].get("content") or "")
                    logprobs = choice.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
            return "".join(parts), tokens

        frames = [
            ([a_id, first_byte], True),
            ([second_byte, a_id, first_byte], False),
            ([second_byte, z_id], False),
        ]
        content, tokens = run(frames, "AéZ")
        assert content == "Aé"
        assert tokens == ["A", ""]
        # Without the stop both scored tokens are still reported
        # once, for the first occurrence.
        content, tokens = run(frames, "STOP")
        assert content == "AéAéZ"
        assert tokens == ["A", ""]
        # Scoring every frame also keeps the score of the token
        # completing the retained "é".
        content, tokens = run([(batch, True) for batch, _ in frames], "AéZ")
        assert content == "Aé"
        assert tokens == ["A", "", "é"]
        # Scoring only a later frame keeps exactly that frame's
        # retained scores, not the repeated ids' first occurrence.
        batches = [batch for batch, _ in frames]
        content, tokens = run(list(zip(batches, [False, True, False])), "AéZ")
        assert (content, tokens) == ("Aé", ["é"])
        content, tokens = run(list(zip(batches, [False, False, True])), "AéZ")
        assert (content, tokens) == ("Aé", [])

        # A hidden stop id between the held scored frame and the
        # release leaves a gap in generated positions; deriving
        # held positions by subtraction misassigned the spans and
        # kept scores for suppressed text.
        eos_id = 100 + ord("X")
        for stop, expected_content, expected_tokens in [
            ("Aé", "", []),
            ("AéZ", "Aé", ["A", "", "X"]),
        ]:
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                stop_strings={stop},
                eos_token_ids=[eos_id],
            )
            parts = []
            tokens = []
            frames = [
                {
                    "token_ids": [a_id, first_byte, eos_id],
                    "log_probs": [-0.1, -0.2, -0.3],
                    "finish_reason": None,
                    "stop_terminated": True,
                    "stop_reason": eos_id,
                },
                {
                    "token_ids": [second_byte, a_id, first_byte],
                    "finish_reason": None,
                },
                {
                    "token_ids": [second_byte, z_id],
                    "finish_reason": "stop",
                },
            ]
            for payload in frames:
                choice = post.process_output(payload)
                if choice:
                    parts.append(choice["delta"].get("content") or "")
                    logprobs = choice.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
            assert "".join(parts) == expected_content, stop
            assert tokens == expected_tokens, stop


class TestGuidedJsonEighthReviewRegressions:
    """Whitespace spellings, contextual whitespace stops, shared ranges."""

    def test_whitespace_edged_marker_spelling_strips(self):
        # A skipped id spelled "]] " decodes verbatim after "{}".
        # Locating the spelling by trimming the verified piece
        # first compared "]]" against the unchanged spelling
        # "]] ", so the exact range and both prefix fallbacks
        # missed and the client received invalid JSON. An exact
        # piece matches before contextual whitespace is considered,
        # for every whitespace-edged or all-whitespace spelling.
        for spelling in (
            "]] ",
            " ]]",
            " ] ] ",
            "\t]]\n",
            " ",
            "  ",
            "1 ",
            " 1",
            '"<tag>" ',
            "[gMASK] ",
        ):

            class _WhitespaceMarkerTokenizer:
                _pieces = {
                    1: "{}",
                    2: spelling,  # special token
                    3: "{}" + spelling,  # ordinary occurrence
                    4: '{"v":"',
                    5: '"}',
                    6: spelling + "{}",  # ordinary, leading
                }
                _special_ids = {2}
                all_special_tokens = [spelling]
                all_special_ids = [2]

                def decode(self, token_ids, skip_special_tokens=True):
                    return "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )

            def run(batches, tokenizer=None, **kwargs):
                post = SglangStreamingPostProcessor(
                    tokenizer=tokenizer or _WhitespaceMarkerTokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                    **kwargs,
                )
                parts = []
                for index, batch in enumerate(batches):
                    choice = post.process_output(
                        {
                            "token_ids": batch,
                            "finish_reason": (
                                "stop" if index == len(batches) - 1 else None
                            ),
                        }
                    )
                    for item in choice if isinstance(choice, list) else [choice]:
                        if item:
                            parts.append(item["delta"].get("content") or "")
                return "".join(parts)

            assert run([[1, 2]]) == "{}", spelling
            assert run([[2, 1]]) == "{}", spelling
            assert run([[1], [2]]) == "{}", spelling
            assert run([[2], [1]]) == "{}", spelling
            # Ordinary occurrences and in-string data survive.
            assert run([[3]]) == "{}" + spelling, spelling
            assert run([[6]]) == spelling + "{}", spelling
            assert run([[4, 2, 5]]) == '{"v":"' + spelling + '"}', spelling
            # Learned from skip behavior when unlisted, and learning
            # it must not make a later ordinary occurrence framing.
            tokenizer = _WhitespaceMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[1, 2]], tokenizer) == "{}", spelling
            tokenizer = _WhitespaceMarkerTokenizer()
            tokenizer.all_special_tokens = []
            assert run([[2], [3]], tokenizer) == "{}" + spelling, spelling
            if spelling == "[gMASK] ":
                for stream in (True, False):
                    assert run([[2, 1]], native_glm_stream=stream) == "{}", stream

        # A declared special whose standalone spelling the decoder
        # strips entirely (a raw-space token spelling "" alone)
        # still contributes its space in context; that space is
        # framing outside a string and data inside one, while an
        # ordinary space token keeps both readings.
        class _EmptySpellingTokenizer:
            _pieces = {1: "{}", 2: " ", 3: " ", 4: "x", 5: '{"v":"', 6: '"}'}
            _special_ids = {2}
            all_special_tokens = []
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                return text[1:] if text.startswith(" ") else text

        def run_empty(batches, **kwargs):
            post = SglangStreamingPostProcessor(
                tokenizer=_EmptySpellingTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                **kwargs,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": "stop" if index == len(batches) - 1 else None,
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        assert run_empty([[1, 2]]) == "{}"
        assert run_empty([[2, 1]], prompt_token_ids=[4], stop_strings={" "}) == "{}"
        assert run_empty([[5, 2, 6]]) == '{"v":" "}'
        assert run_empty([[1, 3]]) == "{} "
        assert run_empty([[3, 1]], prompt_token_ids=[4], stop_strings={" "}) == ""

    def test_contextual_marker_whitespace_does_not_trigger_stop(self):
        # With an ordinary prompt suffix, the leading special "1"
        # contributes " 1" before "{}". Stripping only the spelling
        # left its contextual space for stop matching, so
        # stop=" " returned an empty stopped completion even
        # though the complete object was generated. The verified
        # piece is the token's whole contribution and strips
        # whole, as skipping the id would remove both characters.
        class _ContextualStopTokenizer:
            _pieces = {1: "{}", 2: " 1", 3: " ", 4: "x", 5: '{"v":"', 6: '"}'}
            _special_ids = {2}
            all_special_tokens = ["1"]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                return text[1:] if text.startswith(" ") else text

        def run(batches, scored=False, **kwargs):
            post = SglangStreamingPostProcessor(
                tokenizer=_ContextualStopTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                **kwargs,
            )
            parts = []
            tokens = []
            for index, batch in enumerate(batches):
                payload = {
                    "token_ids": batch,
                    "finish_reason": "stop" if index == len(batches) - 1 else None,
                }
                if scored:
                    payload["log_probs"] = [-0.1] * len(batch)
                choice = post.process_output(payload)
                if choice:
                    parts.append(choice["delta"].get("content") or "")
                    logprobs = choice.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
            return "".join(parts), tokens, post.post_stop_token_count()

        for stop in (" ", " {", " {}"):
            content, _, post_stop = run(
                [[2, 1]], prompt_token_ids=[4], stop_strings={stop}
            )
            assert content == "{}", stop
            assert post_stop == 0, stop
        # Trailing and split-batch forms, and a following object
        # the leftover space used to cut off.
        assert run([[1, 2]], stop_strings={" "})[0] == "{}"
        assert run([[1, 2, 1]], stop_strings={" "})[0] == "{}{}"
        assert run([[2], [1]], prompt_token_ids=[4], stop_strings={" "})[0] == "{}"
        # Scores follow the retained object, not the framing space.
        content, tokens, _ = run(
            [[2, 1]], prompt_token_ids=[4], stop_strings={" "}, scored=True
        )
        assert content == "{}"
        assert tokens == ["1", "{}"]

        # A distinctive marker needs no offset proof by spelling,
        # but its contextual whitespace is still the token's own:
        # " <|im_end|>" after the object strips whole, while an
        # ordinary occurrence leaves its space behind.
        class _DistinctiveContextualTokenizer:
            _pieces = {1: "{}", 2: " <|im_end|>", 3: "{} <|im_end|>", 4: "x"}
            _special_ids = {2}
            all_special_tokens = ["<|im_end|>"]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                return text[1:] if text.startswith(" ") else text

        def run_distinctive(batches, **kwargs):
            post = SglangStreamingPostProcessor(
                tokenizer=_DistinctiveContextualTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                **kwargs,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": "stop" if index == len(batches) - 1 else None,
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        assert run_distinctive([[1, 2]], stop_strings={" "}) == "{}"
        assert (
            run_distinctive([[2, 1]], prompt_token_ids=[4], stop_strings={" "}) == "{}"
        )
        assert run_distinctive([[3]]) == "{} "

        # An ordinary space still triggers the stop, and inside a
        # string the special token's space is data that can too.
        assert run([[3, 1]], prompt_token_ids=[4], stop_strings={" "})[0] == ""
        assert run([[5, 2, 6]], stop_strings={" "})[0] == '{"v":"'

        # A decoder that inserts the contextual whitespace only in
        # a sequence decode, at stream start with no prompt.
        class _SequenceWhitespaceTokenizer:
            _pieces = {1: "{}", 2: " 1", 3: " "}
            _special_ids = {2}
            all_special_tokens = ["1"]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                if len(token_ids) == 1 and text.startswith(" "):
                    return text[1:]
                return text

        post = SglangStreamingPostProcessor(
            tokenizer=_SequenceWhitespaceTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={" "},
        )
        choice = post.process_output({"token_ids": [2, 1], "finish_reason": "stop"})
        assert choice["delta"].get("content") == "{}"
        # But an ordinary leading space in the same decoder is
        # preserved and still stops.
        post = SglangStreamingPostProcessor(
            tokenizer=_SequenceWhitespaceTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={" "},
        )
        choice = post.process_output({"token_ids": [3, 2, 1], "finish_reason": "stop"})
        assert not choice["delta"].get("content")

        # The same marker inside a string, split so its leading
        # space starts the second frame: the skipped decode
        # locates the closing quote and realigning there dropped
        # the second " 1" from the value. Inside a string the
        # piece is data and survives every split.
        for batches in (
            [[5, 2], [2, 6]],
            [[5], [2], [2], [6]],
            [[5, 2], [2, 2, 6]],
            [[5, 2, 2, 6]],
        ):
            expected = '{"v":"' + " 1" * sum(b.count(2) for b in batches) + '"}'
            assert run(batches)[0] == expected, batches
        # An ordinary space after the marker, split across
        # frames inside the string, is data too: the skipped
        # decode strips it at its own start and must not
        # attribute it to the context.
        assert run([[5], [2], [3, 1], [6]])[0] == '{"v":" 1 {}"}'
        assert run([[5, 2], [3, 6]])[0] == '{"v":" 1 "}'

    def test_shared_range_marker_offsets_do_not_copy_the_range(self):
        # Twenty cleanup pairs followed by a long run of special
        # "1" ids inside the string: the pairs defeat the anchors,
        # so every special shares the range from after the opening
        # quote to the batch end. Slicing that range out per id
        # before checking whether it was shared copied most of
        # the batch once per special, quadratic even with stops
        # and logprobs disabled. The shared check comes first and
        # the range is tested in place.
        class _CleanupRunTokenizer:
            _pieces = {1: b"  ", 2: b".", 10: b'{"v":"', 11: b'"}', 12: b"1"}
            _special_ids = {12}
            all_special_tokens = ["1"]
            all_special_ids = [12]

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                text = raw.decode("utf-8")
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        class _CountingStr(str):
            copied = 0

            def __getitem__(self, key):
                result = super().__getitem__(key)
                if isinstance(key, slice):
                    _CountingStr.copied += len(result)
                return result

        tokenizer = _CleanupRunTokenizer()
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
        )
        run_length = 2_000
        token_ids = [10] + [1, 2] * 20 + [12] * run_length + [11]
        text = _CountingStr(tokenizer.decode(token_ids, skip_special_tokens=False))
        _CountingStr.copied = 0
        offsets = post._framing_marker_offsets(token_ids, text, [], 0, {"1"})
        assert len(offsets) == run_length
        # No slice of the shared range: copied characters stay
        # within a small multiple of the text, not its square.
        assert _CountingStr.copied <= 4 * len(text), _CountingStr.copied
        # End to end the run inside the string is data, unchanged.
        choice = post.process_output({"token_ids": token_ids, "finish_reason": "stop"})
        assert choice["delta"].get("content") == (
            '{"v":"' + " ." * 20 + "1" * run_length + '"}'
        )


class TestGuidedJsonNinthReviewRegressions:
    """Cleanup-rewritten context, empty specials, whitespace markers."""

    def test_cleanup_rewrite_of_marker_context_keeps_comma(self):
        # One frame holds "[1" plus a skipped id spelled "1 ";
        # the next holds ",2]". Cleanup deletes the marker's
        # trailing space before the comma, inside what the
        # incremental decode treats as its context, so slicing
        # the new decode by the old context length ate the comma
        # and the client received "[12]". The same marker in a
        # single batch leaked, because cleanup had already
        # deleted its trailing space from the batch text and
        # neither the range nor the prefix proof matched the
        # spelling verbatim. Distinctive whitespace-edged
        # spellings ("<|end|> ") leaked the same way.
        for spelling in ("1 ", "1  ", "<|end|> ", " ]] "):

            class _CleanupMarkerTokenizer:
                _pieces = {
                    1: "[1",
                    2: spelling,  # special token
                    3: ",2]",
                    4: "[1" + spelling.strip() + ",2]",  # ordinary
                    5: ",",
                    6: "2]",
                    7: '{"v":"',
                    8: '"}',
                    9: " ",
                }
                _special_ids = {2}
                all_special_tokens = [spelling]
                all_special_ids = [2]

                def decode(self, token_ids, skip_special_tokens=True):
                    text = "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )
                    for punct in ".,!?;:":
                        text = text.replace(" " + punct, punct)
                    return text

            def run(batches, scored=False, **kwargs):
                post = SglangStreamingPostProcessor(
                    tokenizer=_CleanupMarkerTokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                    **kwargs,
                )
                parts = []
                tokens = []
                for index, batch in enumerate(batches):
                    payload = {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                    if scored:
                        payload["log_probs"] = [-0.1] * len(batch)
                    choice = post.process_output(payload)
                    for item in choice if isinstance(choice, list) else [choice]:
                        if item:
                            parts.append(item["delta"].get("content") or "")
                            logprobs = item.get("logprobs") or {}
                            tokens.extend(
                                entry["token"]
                                for entry in logprobs.get("content") or []
                            )
                return "".join(parts), tokens

            for batches in ([[1, 2, 3]], [[1, 2], [3]], [[1], [2, 3]], [[1], [2], [3]]):
                assert run(batches)[0] == "[1,2]", (spelling, batches)
            # The comma the cleanup used to eat is stop-matchable,
            # and scores follow the retained text.
            content, tokens = run([[1, 2], [3]], scored=True, stop_strings={","})
            assert content == "[1", spelling
            assert tokens == ["[1", spelling], spelling
            # Split the second frame into "," and "2]" ids: the
            # rewritten delta lets stop matching find the comma,
            # and the accounting must use the same realignment
            # or it consumes the comma again and keeps "2]" in
            # completion usage (post-stop count checked in the
            # tenth-round regressions).
            content, tokens = run([[1, 2], [5, 6]], scored=True, stop_strings={","})
            assert content == "[1", spelling
            assert tokens == ["[1", spelling], spelling
            # Another framing marker interrupting the next
            # frame's display text must not make the comma
            # unfindable: the display aligns around the marker.
            for batches in ([[1, 2], [5, 2, 6]], [[1, 2], [2, 5, 6]]):
                assert run(batches)[0] == "[1,2]", (spelling, batches)
            # Inside a string the marker and the comma are both
            # data; the space cleanup would delete was already
            # streamed, and the comma still arrives.
            assert run([[7, 2], [5, 8]])[0] == ('{"v":"' + spelling + ',"}'), spelling
            # An ordinary space token before the comma, split
            # across frames, keeps the comma as well.
            assert run([[1, 9], [5, 6]])[0] == "[1 ,2]", spelling
            # An ordinary occurrence of the trimmed spelling,
            # with no special token in the segment, is content.
            assert run([[4]])[0] == "[1" + spelling.strip() + ",2]", spelling
            for stream in (True, False):
                assert (
                    run([[1, 2], [3]], native_glm_stream=stream)[0] == "[1,2]"
                ), spelling

    def test_empty_special_does_not_steal_ordinary_space(self):
        # After an ordinary prompt suffix, a declared special
        # contributing no text precedes an ordinary token
        # contributing " {}" (spelling "{}" standalone). The
        # cluster fallback assigned the space to the empty
        # special's range and the filter stripped it as framing,
        # so stop=" " never matched and the client received the
        # object the stop should have preceded. A whitespace-only
        # spelling proves its span by prefix decoding, which
        # shows the space arriving with the ordinary token; a
        # genuine raw-space special still strips (see the eighth
        # round's empty-spelling cases).
        class _EmptySpecialTokenizer:
            _pieces = {1: "", 2: " {}", 3: "x", 4: "  {}", 5: '{"v":"', 6: '"}'}
            _special_ids = {1}
            all_special_tokens = []
            all_special_ids = [1]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                return text[1:] if text.startswith(" ") else text

        def run(batches, scored=False, **kwargs):
            post = SglangStreamingPostProcessor(
                tokenizer=_EmptySpecialTokenizer(),
                tool_call_parser=None,
                reasoning_parser=_reasoning_parser(),
                guided_json_is_content=True,
                **kwargs,
            )
            parts = []
            tokens = []
            for index, batch in enumerate(batches):
                payload = {
                    "token_ids": batch,
                    "finish_reason": "stop" if index == len(batches) - 1 else None,
                }
                if scored:
                    payload["log_probs"] = [-0.1] * len(batch)
                choice = post.process_output(payload)
                if choice:
                    parts.append(choice["delta"].get("content") or "")
                    logprobs = choice.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
            return "".join(parts), tokens

        for batches in ([[1, 2]], [[1], [2]], [[1, 1, 2]]):
            content, tokens = run(
                batches, scored=True, prompt_token_ids=[3], stop_strings={" "}
            )
            assert content == "", batches
            assert tokens == [], batches
            assert run(batches, prompt_token_ids=[3])[0] == " {}", batches
        # Two ordinary spaces: neither is the special's.
        assert run([[1, 4]], prompt_token_ids=[3], stop_strings={"  "})[0] == ""
        assert run([[1, 4]], prompt_token_ids=[3])[0] == "  {}"
        # Inside a string the ordinary space is data and stops.
        assert run([[5, 1, 2, 6]], stop_strings={" "})[0] == '{"v":"'

    def test_whitespace_only_marker_at_stream_start_strips_whole(self):
        # A whitespace-only marker contributing two spaces in a
        # batch but one in a singleton decode, at stream start:
        # its exact range covered one space, so one framing
        # space leaked and stop=" " cut the complete object to
        # an empty completion. Split across frames the extra
        # space landed in the next frame's delta instead. The
        # span is proven by prefix decoding (and, split, by the
        # display evolution of the context), so the whole
        # contribution strips; an ordinary space still stops.
        for raw, spelling, stop in (
            ("  ", " ", " "),
            ("   ", "  ", " "),
            ("\t\t", "\t", "\t"),
        ):

            class _WhitespaceMarkerTokenizer:
                _pieces = {1: "{}", 2: raw, 3: " ", 4: "x", 5: '{"v":"', 6: '"}'}
                _special_ids = {2}
                all_special_tokens = [spelling]
                all_special_ids = [2]

                def decode(self, token_ids, skip_special_tokens=True):
                    text = "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )
                    if len(token_ids) == 1 and text[:1].isspace():
                        return text[1:]
                    return text

            def run(batches, scored=False, **kwargs):
                post = SglangStreamingPostProcessor(
                    tokenizer=_WhitespaceMarkerTokenizer(),
                    tool_call_parser=None,
                    reasoning_parser=_reasoning_parser(),
                    guided_json_is_content=True,
                    **kwargs,
                )
                parts = []
                tokens = []
                for index, batch in enumerate(batches):
                    payload = {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                    if scored:
                        payload["log_probs"] = [-0.1] * len(batch)
                    choice = post.process_output(payload)
                    if choice:
                        parts.append(choice["delta"].get("content") or "")
                        logprobs = choice.get("logprobs") or {}
                        tokens.extend(
                            entry["token"] for entry in logprobs.get("content") or []
                        )
                return "".join(parts), tokens

            for batches in ([[2, 1]], [[2], [1]], [[2, 2, 1]], [[1, 2]]):
                content, tokens = run(batches, scored=True, stop_strings={stop})
                assert content == "{}", (raw, batches)
                if batches == [[2, 1]]:
                    assert tokens == [spelling, "{}"], (raw, tokens)
            assert run([[2, 1]], prompt_token_ids=[4], stop_strings={stop})[0] == "{}"
            # Ordinary whitespace and in-string data still stop.
            assert run([[3, 1]], stop_strings={" "})[0] == "", raw
            assert run([[5, 2, 6]], stop_strings={stop})[0] == '{"v":"', raw
            # An ordinary space beside the marker keeps its own
            # character: bounding the strip to the special's
            # verified contribution leaves it for stop matching
            # instead of assigning the whole leading run to the
            # special, in either order and split across frames.
            assert run([[2, 3, 1]])[0] == " {}", raw
            assert run([[3, 2, 1]])[0] == " {}", raw
            assert run([[2, 3, 2, 1]])[0] == " {}", raw
            assert run([[2], [3, 3]])[0] == "  ", raw
            assert run([[2], [2]])[0] == "", raw
            if stop == " ":
                assert run([[2, 3, 1]], stop_strings={stop})[0] == "", raw
                assert run([[3, 2, 1]], stop_strings={stop})[0] == "", raw


class TestGuidedJsonTenthReviewRegressions:
    """Quoted data loss, stop accounting, ordinary whitespace."""

    @staticmethod
    def _run(tokenizer, batches, **kwargs):
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            **kwargs,
        )
        parts = []
        tokens = []
        for index, batch in enumerate(batches):
            choice = post.process_output(
                {
                    "token_ids": batch,
                    "log_probs": [-0.1] * len(batch),
                    "finish_reason": "stop" if index == len(batches) - 1 else None,
                }
            )
            for item in choice if isinstance(choice, list) else [choice]:
                if item:
                    parts.append(item["delta"].get("content") or "")
                    logprobs = item.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
        return "".join(parts), tokens, post.post_stop_token_count()

    def test_stop_accounting_uses_the_realigned_delta(self):
        # The display delta is realigned around a rewritten
        # context; counting prefix decodes by slicing the old
        # context length consumed the stop character again and
        # kept the following token in completion usage.
        class _CleanupTokenizer:
            _pieces = {1: "[1", 2: "1 ", 3: ",", 4: "2]"}
            _special_ids = {2}
            all_special_tokens = ["1 "]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        content, tokens, post_stop = self._run(
            _CleanupTokenizer(), [[1, 2], [3, 4]], stop_strings={","}
        )
        assert content == "[1"
        assert tokens == ["[1", "1 "]
        assert post_stop == 1

        # A lone ordinary space decodes to nothing standalone,
        # so prefix counting credited the next token with
        # completing a stop on that space and kept the token
        # after it. The verified piece restores it, beside a
        # whitespace marker in either order as well.
        class _WhitespaceTokenizer:
            _pieces = {1: "{}", 2: "  ", 3: " "}
            _special_ids = {2}
            all_special_tokens = [" "]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                if len(token_ids) == 1 and text[:1].isspace():
                    return text[1:]
                return text

        for batches, expected_post_stop in (
            ([[3, 1]], 1),
            ([[2, 3, 1]], 1),
            ([[3, 2, 1]], 2),
        ):
            content, _, post_stop = self._run(
                _WhitespaceTokenizer(), batches, stop_strings={" "}
            )
            assert content == "", batches
            assert post_stop == expected_post_stop, batches

    def test_split_whitespace_frames_neither_duplicate_nor_drop(self):
        # A lone ordinary space promoted to decode context
        # alone re-emitted its hidden space in the next delta;
        # an empty special before it made the realignment drop
        # it instead. Sequence-inserted markers in a run and
        # inside a string keep their own boundaries.
        class _WhitespaceTokenizer:
            _pieces = {1: "{}", 2: "  ", 3: " ", 5: '{"v":"', 6: '"}'}
            _special_ids = {2}
            all_special_tokens = [" "]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                if len(token_ids) == 1 and text[:1].isspace():
                    return text[1:]
                return text

        assert self._run(_WhitespaceTokenizer(), [[1], [3], [3, 1]])[0] == "{}  {}"
        assert self._run(_WhitespaceTokenizer(), [[5], [3], [6]])[0] == '{"v":" "}'
        assert self._run(_WhitespaceTokenizer(), [[5], [2], [6]])[0] == '{"v":"  "}'

        class _EmptySpecialTokenizer:
            _pieces = {1: "{}", 2: " ", 3: " "}
            _special_ids = {2}
            all_special_tokens = []
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                return text[1:] if text.startswith(" ") else text

        assert self._run(_EmptySpecialTokenizer(), [[2], [3]])[0] == " "
        assert self._run(_EmptySpecialTokenizer(), [[2, 3, 1]])[0] == " {}"

        class _SequenceMarkerTokenizer:
            _pieces = {1: "{}", 2: " 1", 5: '{"v":"', 6: '"}'}
            _special_ids = {2}
            all_special_tokens = ["1"]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                if len(token_ids) == 1 and text.startswith(" "):
                    return text[1:]
                return text

        assert self._run(_SequenceMarkerTokenizer(), [[2, 2, 1]])[0] == "{}"
        assert (
            self._run(_SequenceMarkerTokenizer(), [[5, 1], [2, 6, 2]])[0]
            == '{"v":"{} 1"}'
        )


class TestGuidedJsonEleventhReviewRegressions:
    """Shared-prefix markers, plain-chat context, whitespace runs."""

    @staticmethod
    def _run(tokenizer, batches, scored=False, **kwargs):
        kwargs.setdefault("guided_json_is_content", True)
        kwargs.setdefault("reasoning_parser", _reasoning_parser())
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            **kwargs,
        )
        parts = []
        tokens = []
        for index, batch in enumerate(batches):
            payload = {
                "token_ids": batch,
                "finish_reason": "stop" if index == len(batches) - 1 else None,
            }
            if scored:
                payload["log_probs"] = [-0.1] * len(batch)
            choice = post.process_output(payload)
            for item in choice if isinstance(choice, list) else [choice]:
                if item:
                    parts.append(item["delta"].get("content") or "")
                    logprobs = item.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
        return "".join(parts), tokens, post.post_stop_token_count()

    def test_marker_sharing_prefix_with_next_value_keeps_comma(self):
        # The comma-loss realignment matched display text
        # greedily, so an interleaved marker spelled "12 "
        # ahead of the value "13]" had its shared "1" consumed
        # as display; the gap then started at "2", where no
        # spelling matches, alignment failed, and the length
        # slice ate the comma again ("[113]"). Alignment now
        # branches at every position -- match, or gap over
        # framing starting there -- so the marker is skipped
        # whole however much of it the value shares.
        for context_spelling, marker_spelling, value in (
            ("1 ", "12 ", "13]"),
            ("1 ", "13 ", "13]"),
            ("1 ", "1 ", "13]"),
            ("x ", "xy ", "xyz]"),
            ("1 ", "12", "13]"),
            ("1 ", " 12 ", "13]"),
            ("<|e|> ", "12 ", "13]"),
        ):

            class _SharedPrefixTokenizer:
                _pieces = {
                    1: "[1",
                    2: context_spelling,
                    3: ",",
                    4: marker_spelling,
                    5: value,
                    6: '{"v":"',
                    7: '"}',
                }
                _special_ids = {2, 4}
                all_special_tokens = [context_spelling, marker_spelling]
                all_special_ids = [2, 4]

                def decode(self, token_ids, skip_special_tokens=True):
                    text = "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )
                    for punct in ".,!?;:":
                        text = text.replace(" " + punct, punct)
                    return text

            expected = "[1," + value
            for batches in (
                [[1, 2], [3, 4, 5]],
                [[1, 2], [4, 3, 5]],
                [[1, 2, 3, 4, 5]],
                [[1], [2], [3], [4], [5]],
                [[1, 2], [3, 4, 4, 5]],
            ):
                content, _, _ = self._run(_SharedPrefixTokenizer(), batches)
                assert content == expected, (marker_spelling, batches)
            # The comma stays stop-matchable, and accounting
            # counts the marker and value after it as post-stop.
            content, _, post_stop = self._run(
                _SharedPrefixTokenizer(),
                [[1, 2], [3, 4, 5]],
                scored=True,
                stop_strings={","},
            )
            assert content == "[1", marker_spelling
            assert post_stop == 2, marker_spelling
            # Inside a string the same marker is data.
            content, _, _ = self._run(_SharedPrefixTokenizer(), [[6, 4], [7]])
            assert content == '{"v":"' + marker_spelling + '"}', marker_spelling

        # Legitimate framing pieces in one pending batch are
        # unbounded: a fixed alignment cap lost the comma
        # again at 65 interleaved markers, so the gap budget
        # scales with the pending ids. The same shared-prefix
        # marker inside a string keeps its comma too, where
        # alignment may gap over it only to accept the
        # earliest boundary, whose slice contains it whole.
        class _ManyMarkersTokenizer:
            _pieces = {
                1: "[1",
                2: "1 ",
                3: ",",
                4: "12 ",
                5: "13]",
                6: '{"v":"',
                7: '13]"}',
            }
            _special_ids = {2, 4}
            all_special_tokens = ["1 ", "12 "]
            all_special_ids = [2, 4]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        for count in (65, 200):
            content, _, _ = self._run(
                _ManyMarkersTokenizer(), [[1, 2], [3] + [4] * count + [5]]
            )
            assert content == "[1,13]", count
            content, _, post_stop = self._run(
                _ManyMarkersTokenizer(),
                [[1, 2], [3] + [4] * count + [5]],
                scored=True,
                stop_strings={","},
            )
            assert content == "[1", count
            assert post_stop == count + 1, count
        content, _, _ = self._run(_ManyMarkersTokenizer(), [[6, 2], [3, 4, 7]])
        assert content == '{"v":"1 ,12 13]"}'

    def test_plain_chat_word_piece_does_not_extend_decode_context(self):
        # Keeping a lone token's preceding context was meant
        # for whitespace whose standalone decode hides part of
        # it, but it applied to ordinary word pieces too: " n"
        # spells "n" alone, so "do n" was retained as context,
        # the next decode's contraction cleanup rewrote it to
        # "don't", and the length slice emitted only "t" --
        # plain chat received "do nt". Retention is
        # whitespace-only now; the apostrophe survives (the
        # already-streamed space cannot be retracted), and a
        # lone ordinary space still neither duplicates nor
        # drops.
        class _PlainTokenizer:
            _pieces = {
                1: "do",
                2: " n",
                3: "'t",
                4: "can",
                5: " hello",
                6: " world",
                7: "{}",
                8: " ",
            }
            _special_ids = set()
            all_special_tokens = []
            all_special_ids = []

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(self._pieces[token_id] for token_id in token_ids)
                text = text.replace(" n't", "n't")
                return text[1:] if text.startswith(" ") else text

        plain = {"guided_json_is_content": False, "reasoning_parser": None}
        assert self._run(_PlainTokenizer(), [[1], [2], [3]], **plain)[0] == "do n't"
        assert self._run(_PlainTokenizer(), [[4], [2], [3]], **plain)[0] == "can n't"
        assert self._run(_PlainTokenizer(), [[1, 2, 3]], **plain)[0] == "don't"
        assert self._run(_PlainTokenizer(), [[5], [6]], **plain)[0] == "hello world"
        assert self._run(_PlainTokenizer(), [[7], [8], [7]], **plain)[0] == "{} {}"
        assert self._run(_PlainTokenizer(), [[7], [8], [7]])[0] == "{} {}"

    def test_whitespace_run_gap_check_is_linear(self):
        # A whitespace-only marker, an ordinary tab, and a
        # long run of ordinary spaces: every space matched
        # the marker spelling and rescanned the remaining
        # run, so one synchronous gap check was quadratic in
        # the run length (the attempt cap applied only after
        # the scan returned), and the tab was eaten besides.
        # Gap ends are bounded by the spellings and the run
        # end is cached, so the check is linear and the
        # ordinary whitespace survives whole.
        class _WhitespaceRunTokenizer:
            _pieces = {1: "{}", 2: "  ", 3: "\t", 4: " "}
            _special_ids = {2}
            all_special_tokens = [" "]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                if len(token_ids) == 1 and text[:1].isspace():
                    return text[1:]
                return text

        for count in (0, 1, 5):
            content, _, _ = self._run(
                _WhitespaceRunTokenizer(), [[1], [2, 3] + [4] * count + [1]]
            )
            assert content == "{}\t" + " " * count + "{}", count
            content, _, _ = self._run(
                _WhitespaceRunTokenizer(), [[1], [2] + [4] * count + [1]]
            )
            assert content == "{}" + " " * count + "{}", count
        count = 20_000
        start = time.perf_counter()
        content, _, _ = self._run(
            _WhitespaceRunTokenizer(), [[1], [2, 3] + [4] * count + [1]]
        )
        elapsed = time.perf_counter() - start
        assert content == "{}\t" + " " * count + "{}"
        assert elapsed < 5.0, elapsed

    def test_plain_chat_cleanup_does_not_eat_the_stop(self):
        # A lone space token is retained with its context
        # because its standalone decode strips it. Cleanup
        # then deletes that space before the next frame's
        # comma, and slicing by the old context length ate
        # the comma itself: a stop on it never matched and
        # the tail streamed past the stop. The pending
        # contribution after the deleted hidden whitespace
        # is the delta now; whitespace already emitted keeps
        # the old slice (see the cleanup stop test above).
        class _PlainCleanupTokenizer:
            _pieces = {1: "hello", 2: " ", 3: ",", 4: "tail", 5: ".", 6: "!"}
            _special_ids = set()
            all_special_tokens = []
            all_special_ids = []

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(self._pieces[token_id] for token_id in token_ids)
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text[1:] if text.startswith(" ") else text

        plain = {"guided_json_is_content": False, "reasoning_parser": None}
        for punct_id, punct in ((3, ","), (5, "."), (6, "!")):
            content, _, post_stop = self._run(
                _PlainCleanupTokenizer(),
                [[1], [2], [punct_id], [4]],
                stop_strings={punct},
                **plain,
            )
            assert content == "hello ", punct
            content, _, post_stop = self._run(
                _PlainCleanupTokenizer(),
                [[1], [2], [punct_id, 4]],
                stop_strings={punct},
                **plain,
            )
            assert content == "hello ", punct
            assert post_stop == 1, punct
            content, _, _ = self._run(
                _PlainCleanupTokenizer(), [[1], [2], [punct_id], [4]], **plain
            )
            assert content == "hello " + punct + "tail", punct
            # The space flushed in the same batch as ``hello``
            # was already emitted; cleanup deleting it before
            # the punctuation must not eat the stop either.
            content, _, post_stop = self._run(
                _PlainCleanupTokenizer(),
                [[1, 2], [punct_id, 4]],
                stop_strings={punct},
                **plain,
            )
            assert content == "hello ", punct
            assert post_stop == 1, punct

    def test_string_state_from_earlier_frame_preserves_space(self):
        # The string opens in one frame, ``x`` follows, then a
        # skipped two-space token, a comma and the close.
        # Cleanup leaves one surviving space in the raw delta;
        # the rolling decode context holds only ``x``, so
        # alignment read the frame as outside the string and
        # advanced past that space, dropping it from the
        # value. The framing filter's stream state knows the
        # string is open.
        class _StringSpaceTokenizer:
            _pieces = {
                1: '{"v":"',
                2: "x",
                3: "  ",
                4: ",",
                5: '"}',
                6: "y",
                7: 'x"',
            }
            _special_ids = {3}
            all_special_tokens = ["  "]
            all_special_ids = [3]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        for batches in (
            [[1], [2], [3, 4, 5]],
            [[1, 2], [3, 4, 5]],
            [[1], [2, 6], [3, 4, 5]],
            [[1], [2], [3], [4, 5]],
        ):
            content, _, _ = self._run(_StringSpaceTokenizer(), batches)
            # Split before the comma, both spaces already
            # streamed and cannot be retracted by cleanup.
            expected = (
                '{"v":"xy ,"}'
                if [2, 6] in batches
                else '{"v":"x  ,"}'
                if [3] in batches
                else '{"v":"x ,"}'
            )
            assert content == expected, batches
        # A string closed in the previous frame reads as
        # opening in the rolling context alone (``x"``); the
        # stream state says closed, so the surviving space
        # outside the string drops like every other batching.
        content, _, _ = self._run(_StringSpaceTokenizer(), [[1], [7], [3, 4, 5]])
        assert content == '{"v":"x","}'
        # Stop accounting re-decodes prefixes after the filter
        # closed the string; judged by the frame's starting
        # state, the closing token follows the comma stop.
        content, _, post_stop = self._run(
            _StringSpaceTokenizer(),
            [[1], [2], [3, 4, 5]],
            scored=True,
            stop_strings={","},
        )
        assert content == '{"v":"x '
        assert post_stop == 1

    def test_ambiguous_markers_dead_landings_keep_comma(self):
        # Each ``12 `` marker before an ordinary ``13`` also
        # makes the ``2`` spelling (a separate skipped id at
        # the batch end) available as a dead gap once the
        # shared ``1`` is matched as display, with landings
        # either side of its space. Counting dead landings
        # against the same budget as the selected alignment
        # exhausted it at 100 markers and the slice dropped
        # the comma; selected gaps consume text and dead
        # branches are bounded by visited states instead.
        class _AmbiguousTokenizer:
            _pieces = {
                1: "[1",
                2: "1 ",
                3: ",",
                4: "12 ",
                5: "13",
                6: "]",
                7: "2",
            }
            _special_ids = {2, 4, 7}
            all_special_tokens = ["1 ", "12 ", "2"]
            all_special_ids = [2, 4, 7]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        for count in (100, 200):
            content, _, _ = self._run(
                _AmbiguousTokenizer(),
                [[1, 2], [3] + [4, 5] * count + [6, 7]],
            )
            assert content == "[1," + "13" * count + "]", count
            content, _, post_stop = self._run(
                _AmbiguousTokenizer(),
                [[1, 2], [3] + [4, 5] * count + [6, 7]],
                scored=True,
                stop_strings={","},
            )
            assert content == "[1", count
            assert post_stop == 2 * count + 2, count

    def test_many_distinct_markers_gap_check_is_linear(self):
        # Distinct markers sharing a first character after a
        # cleanup-shifted comma: every gap check scanned all
        # spellings, so aligning across n markers was
        # quadratic in one synchronous flush. The prefix
        # index walks only the text present.
        count = 3000
        pieces = {1: "[1", 2: "1 ", 3: ",", 4: "13]"}
        pieces.update({100 + i: f"<|extra_{i}|>" for i in range(count)})

        class _DistinctTokenizer:
            _pieces = pieces
            _special_ids = {2} | {100 + i for i in range(count)}
            all_special_tokens = ["1 "] + [f"<|extra_{i}|>" for i in range(count)]
            all_special_ids = [2] + [100 + i for i in range(count)]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        start = time.perf_counter()
        content, _, _ = self._run(
            _DistinctTokenizer(),
            [[1, 2], [3] + [100 + i for i in range(count)] + [4]],
        )
        elapsed = time.perf_counter() - start
        assert content == "[1,13]"
        assert elapsed < 5.0, elapsed
        # One distinct marker per batch the other way: the
        # marker index is cached and each spelling joins it
        # once, instead of rescanning every registered and
        # discovered marker on every delta.
        start = time.perf_counter()
        content, _, _ = self._run(
            _DistinctTokenizer(),
            [[1, 2], [3]] + [[100 + i] for i in range(count)] + [[4]],
        )
        elapsed = time.perf_counter() - start
        assert content == "[1,13]"
        assert elapsed < 5.0, elapsed


class TestGuidedJsonTwelfthReviewRegressions:
    """Alignment provenance, held opening quote, marker-index scans."""

    @staticmethod
    def _run(tokenizer, batches, scored=False, **kwargs):
        kwargs.setdefault("guided_json_is_content", True)
        kwargs.setdefault("reasoning_parser", _reasoning_parser())
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            **kwargs,
        )
        parts = []
        tokens = []
        for index, batch in enumerate(batches):
            payload = {
                "token_ids": batch,
                "finish_reason": "stop" if index == len(batches) - 1 else None,
            }
            if scored:
                payload["log_probs"] = [-0.1] * len(batch)
            choice = post.process_output(payload)
            for item in choice if isinstance(choice, list) else [choice]:
                if item:
                    parts.append(item["delta"].get("content") or "")
                    logprobs = item.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
        return "".join(parts), tokens, post.post_stop_token_count()

    def test_digit_run_dead_branches_keep_comma(self):
        # A skipped ``12`` ahead of 512 ordinary ``1`` IDs,
        # with skipped ``2`` and ``11`` IDs after the bracket:
        # matching display first consumed the marker's ``1``,
        # gapped over its ``2``, and entered the digit run one
        # digit in credit, where skipping pairs through the
        # ``11`` spelling branches in combinations no path can
        # complete. The search hit its visited-state cap before
        # trying the valid gap over ``12`` and the length slice
        # ate the comma. Branch order follows provenance now --
        # gap at a verified skipped token's start, match
        # elsewhere -- and a search that still hits the cap
        # preserves the located candidate instead of refusing
        # it. The symmetric case, ordinary text spelling
        # ``12`` ahead of the run, keeps its digits too.
        class _DigitRunTokenizer:
            _pieces = {
                1: "[1",
                2: "1 ",
                3: ",",
                4: "12",
                5: "1",
                6: "]",
                7: "2",
                8: "11",
                9: "12 ",
                10: " 12",
                13: "12",
            }
            _special_ids = {2, 4, 7, 8, 9, 10}
            all_special_tokens = ["1 ", "12", "2", "11", "12 ", " 12"]
            all_special_ids = [2, 4, 7, 8, 9, 10]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        for marker in (4, 9, 10):
            for count in (512, 1000):
                content, _, _ = self._run(
                    _DigitRunTokenizer(),
                    [[1, 2], [3, marker] + [5] * count + [6, 7, 8]],
                )
                assert content == "[1," + "1" * count + "]", (marker, count)
                content, _, post_stop = self._run(
                    _DigitRunTokenizer(),
                    [[1, 2], [3, marker] + [5] * count + [6, 7, 8]],
                    scored=True,
                    stop_strings={","},
                )
                assert content == "[1", (marker, count)
                assert post_stop == count + 4, (marker, count)
        for count in (512, 1000):
            content, _, _ = self._run(
                _DigitRunTokenizer(),
                [[1, 2], [3, 13] + [5] * count + [6, 7, 8]],
            )
            assert content == "[1,12" + "1" * count + "]", count

    def test_quoted_space_survives_held_opening_quote(self):
        # The string value starts ``"<x``, a prefix of the
        # registered ``"<xyz>"`` marker, spelled across
        # ordinary tokens. Framing lookahead held the opening
        # quote across batches, so the filter had not entered
        # the string when the next frame aligned, and the
        # rolling decode context held only ``x``: alignment
        # read the frame as outside the string and advanced
        # past the surviving space of a skipped two-space
        # token, dropping it from the value. A gated prefix
        # spelled by trailing ordinary tokens is not held
        # now, and the frame's string state accounts for
        # held text either way.
        class _HeldQuoteTokenizer:
            _pieces = {
                1: '{"v":',
                2: '"',
                3: "<",
                4: "x",
                5: "  ",
                6: ",",
                7: '"}',
                8: '"<xyz>"',
                9: 'yz>"',
                10: "<x",
                13: '"',
                14: "}",
            }
            _special_ids = {5, 8}
            all_special_tokens = ["  ", '"<xyz>"']
            all_special_ids = [5, 8]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        for batches in (
            [[1, 2, 3], [4], [5, 6, 7]],
            [[1, 2, 10], [5, 6, 7]],
            [[1], [2], [3], [4], [5, 6, 7]],
            [[1, 2, 3, 4], [5, 6, 7]],
        ):
            content, _, _ = self._run(_HeldQuoteTokenizer(), batches)
            assert content == '{"v":"<x ,"}', batches
        content, _, post_stop = self._run(
            _HeldQuoteTokenizer(),
            [[1, 2, 3], [4], [5, 6, 7]],
            scored=True,
            stop_strings={","},
        )
        assert content == '{"v":"<x '
        assert post_stop == 1
        # Completing the marker spelling with ordinary tokens
        # is string data, and a string closed before the
        # two-space token drops its space outside the string
        # like every other batching.
        content, _, _ = self._run(_HeldQuoteTokenizer(), [[1, 2, 3], [4], [9, 7]])
        assert content == '{"v":"<xyz>""}'
        content, _, _ = self._run(
            _HeldQuoteTokenizer(), [[1, 2, 3], [4, 13], [5, 6, 14]]
        )
        assert content == '{"v":"<x",}'

    def test_structural_spelling_does_not_rescan_ordinary_run(self):
        # An all-space special of length m strips only
        # through a verified offset and never holds a partial
        # tail, yet it sat in the marker trie, restarting its
        # walk at every one of n ordinary spaces between JSON
        # elements: an O(n * min(n, m)) flush even when the
        # special id never appeared. Structural-only spellings
        # join neither index now; the special itself still
        # strips at its offset, and bracket spellings behave
        # the same way.
        for spelling, ordinary in (
            (" " * 4000, " " * 40000),
            ("[" * 2000, "[" * 20000),
            ("]" * 2000, "]" * 20000),
        ):

            class _StructuralTokenizer:
                _pieces = {1: "{}", 2: ordinary, 3: spelling}
                _special_ids = {3}
                all_special_tokens = [spelling]
                all_special_ids = [3]

                def decode(self, token_ids, skip_special_tokens=True):
                    return "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )

            start = time.perf_counter()
            content, _, _ = self._run(_StructuralTokenizer(), [[1], [2, 1]])
            elapsed = time.perf_counter() - start
            assert content == "{}" + ordinary + "{}"
            assert elapsed < 5.0, elapsed
            content, _, _ = self._run(_StructuralTokenizer(), [[1, 3, 1]])
            assert content == "{}{}"

    def test_gated_and_long_prefix_markers_do_not_rescan_run(self):
        # The same rescan through the other indexes: a gated
        # marker spelled with a long digit run made the
        # partial-tail check walk a trie from every position
        # in the tail window, and a non-gated marker with a
        # long ordinary prefix before its distinctive
        # character restarted the match walk at every
        # character of an ordinary run. Tail candidates are
        # hashed suffixes and long match lengths are checked
        # by hash, verified exactly, so both flushes are
        # linear and the markers still strip when present.
        class _GatedDigitTokenizer:
            _pieces = {1: "[", 2: "1" * 30000, 3: "]", 4: "1" * 10000}
            _special_ids = {4}
            all_special_tokens = ["1" * 10000]
            all_special_ids = [4]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        start = time.perf_counter()
        content, _, _ = self._run(_GatedDigitTokenizer(), [[1], [2], [3]])
        elapsed = time.perf_counter() - start
        assert content == "[" + "1" * 30000 + "]"
        assert elapsed < 5.0, elapsed
        content, _, _ = self._run(_GatedDigitTokenizer(), [[1, 4, 2, 3]])
        assert content == "[" + "1" * 30000 + "]"

        marker = "a" * 2000 + "<|x|>"

        class _LongPrefixTokenizer:
            _pieces = {1: "{}", 2: "a" * 20000, 3: marker}
            _special_ids = {3}
            all_special_tokens = [marker]
            all_special_ids = [3]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        start = time.perf_counter()
        content, _, _ = self._run(_LongPrefixTokenizer(), [[1], [2, 1]])
        elapsed = time.perf_counter() - start
        assert content == "{}" + "a" * 20000 + "{}"
        assert elapsed < 5.0, elapsed
        content, _, _ = self._run(_LongPrefixTokenizer(), [[1, 3, 1]])
        assert content == "{}{}"


class TestGuidedJsonThirteenthReviewRegressions:
    """Overlapping spellings, hash collisions, unrelated lengths."""

    @staticmethod
    def _run(tokenizer, batches, **kwargs):
        kwargs.setdefault("guided_json_is_content", True)
        kwargs.setdefault("reasoning_parser", None)
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            **kwargs,
        )
        parts = []
        for index, batch in enumerate(batches):
            choice = post.process_output(
                {
                    "token_ids": batch,
                    "finish_reason": "stop" if index == len(batches) - 1 else None,
                }
            )
            for item in choice if isinstance(choice, list) else [choice]:
                if item:
                    parts.append(item["delta"].get("content") or "")
        return "".join(parts)

    def test_overlapping_marker_spelling_keeps_ordinary_delimiter(self):
        # ``]<|end|>`` and ``<|end|>`` are separate specials:
        # ordinary ``[0]`` followed by the shorter marker
        # spells the longer one across the boundary, and
        # stripping by spelling ate the closing bracket.
        # The same composition at the other edge
        # (``<|end|]`` ahead of ``[0]``), between two markers
        # (``<|a|>]<|b|>`` around an ordinary bracket), and
        # after an ordinary digit (``1<|end|>``) must keep
        # the ordinary text; each longer marker still strips
        # at the offset its own token generated.
        class _OverlapTokenizer:
            _pieces = {
                1: "[0]",
                2: "<|end|>",
                3: "]<|end|>",
                4: "<|end|]",
                5: "<|a|>]<|b|>",
                6: "<|a|>",
                7: "<|b|>",
                8: "[0",
                9: "]",
                10: "1<|end|>",
                11: "1",
            }
            _special_ids = {2, 3, 4, 5, 6, 7, 10}
            all_special_tokens = [
                "<|end|>",
                "]<|end|>",
                "<|end|]",
                "<|a|>]<|b|>",
                "<|a|>",
                "<|b|>",
                "1<|end|>",
            ]
            all_special_ids = [2, 3, 4, 5, 6, 7, 10]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        run = lambda batches: self._run(_OverlapTokenizer(), batches)  # noqa: E731
        assert run([[1, 2]]) == "[0]"
        assert run([[1], [2]]) == "[0]"
        assert run([[3]]) == ""
        assert run([[2, 1]]) == "[0]"
        assert run([[4, 1]]) == "[0]"
        assert run([[8, 6, 9, 7]]) == "[0]"
        assert run([[8, 5]]) == "[0"
        assert run([[11, 2]]) == "1"
        assert run([[10]]) == ""

    def test_long_marker_hash_collision_keeps_both_spellings(self):
        # Two long specials share a hash key: the 131-point
        # difference between ``é`` and ``f`` cancels the
        # difference between ``B`` and ``C`` at the next
        # position. One spelling overwrote the other in the
        # whole-marker hash, so the overwritten marker
        # leaked after a JSON value; the same collision in
        # the prefix hash kept only one representative, so
        # a split spelling was not held and leaked in two
        # pieces. Every spelling for a key is kept and
        # checked exactly now.
        prefix = "x" * 33
        markers = [prefix + "<|éB|>", prefix + "<|fC|>"]

        class _CollisionTokenizer:
            _pieces = {1: "{}", 2: markers[0], 3: markers[1]}
            _special_ids = {2, 3}
            all_special_tokens = markers
            all_special_ids = [2, 3]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        content = self._run(_CollisionTokenizer(), [[1, 2, 3, 1]])
        assert content == "{}{}"
        for marker in markers:
            pieces = {1: "{}", 2: marker[:36], 3: marker[36:]}

            class _SplitTokenizer:
                _pieces = pieces
                _special_ids = {2, 3}
                all_special_tokens = markers
                all_special_ids = [2, 3]

                def decode(self, token_ids, skip_special_tokens=True):
                    return "".join(self._pieces[token_id] for token_id in token_ids)

            content = self._run(_SplitTokenizer(), [[1, 2], [3, 1]])
            assert content == "{}{}", marker

    def test_unrelated_long_lengths_do_not_rescan_digit_run(self):
        # A marker beginning with 33 ``1`` characters sent a
        # long ordinary JSON number into the long-length
        # loop at nearly every digit, trying every
        # registered long length from unrelated branches:
        # O(n * m) in one flush. Long candidates now come
        # from the trie branch the walk actually reached,
        # and a digit-prefixed spelling strips only at its
        # verified offset, so the number is one pass and
        # the marker still strips when generated.
        digit_marker = "1" * 33 + "<"
        unrelated = ["<y" + "y" * length + ">" for length in range(30, 830)]

        class _LengthsTokenizer:
            _pieces = {1: "[", 2: "1" * 30000, 3: "]", 4: digit_marker}
            _special_ids = {4}
            all_special_tokens = [digit_marker] + unrelated
            all_special_ids = [4]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        start = time.perf_counter()
        content = self._run(_LengthsTokenizer(), [[1], [2], [3]])
        elapsed = time.perf_counter() - start
        assert content == "[" + "1" * 30000 + "]"
        assert elapsed < 5.0, elapsed
        content = self._run(_LengthsTokenizer(), [[1, 4, 2, 3]])
        assert content == "[" + "1" * 30000 + "]"


class TestGuidedJsonFourteenthReviewRegressions:
    """Composed spellings, single-score joint span, shared prefixes."""

    @staticmethod
    def _run(tokenizer, batches, scored_batches=(), **kwargs):
        kwargs.setdefault("guided_json_is_content", True)
        kwargs.setdefault("reasoning_parser", None)
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            **kwargs,
        )
        parts = []
        tokens = []
        for index, batch in enumerate(batches):
            payload = {
                "token_ids": batch,
                "finish_reason": "stop" if index == len(batches) - 1 else None,
            }
            if index in scored_batches:
                payload["log_probs"] = [-0.1] * len(batch)
            choice = post.process_output(payload)
            for item in choice if isinstance(choice, list) else [choice]:
                if item:
                    parts.append(item["delta"].get("content") or "")
                    logprobs = item.get("logprobs") or {}
                    tokens.extend(
                        entry["token"] for entry in logprobs.get("content") or []
                    )
        return "".join(parts), tokens, post.post_stop_token_count()

    def test_composed_marker_spelling_keeps_ordinary_text(self):
        # ``<|end`` followed by an ordinary ``]`` spells the
        # registered ``<|end]`` across the token boundary, and
        # stripping that longer spelling by text removed the
        # bracket. The ordinary piece can sit at either edge
        # or between two specials, and it need not be a whole
        # segment between distinctive characters: it merges
        # with the neighbouring special's spelling (``true``
        # after ``<|end``, ``1`` before ``end|>``). A marker
        # whose spelling partitions into registered specials
        # plus ordinary JSON text strips only at its own
        # generating offset; each longer marker below still
        # strips there, and inside a string it is data.
        pieces = {
            1: "[0",
            2: "<|end",
            3: "<|end]",
            4: "end|>",
            5: "]end|>",
            6: "<|a",
            7: "b|>",
            8: "<|a]b|>",
            9: "true",
            10: "<|endtrue",
            11: "1end|>",
            12: "[",
            13: "]",
            14: "1",
            15: "<|end1",
            16: ",end|>",
            17: "[1",
            18: ",",
            19: "2]",
            20: "]]",
            21: "a|>",
            22: "]]]a|>",
            23: "[0]",
            24: '{"v":"',
            25: '"}',
        }
        special_ids = {2, 3, 4, 5, 6, 7, 8, 10, 11, 15, 16, 20, 21, 22}
        spellings = [pieces[token_id] for token_id in sorted(special_ids)]

        def tokenizer(listed=True):
            class _ComposedTokenizer:
                _pieces = pieces
                _special_ids = special_ids
                all_special_tokens = spellings if listed else []
                all_special_ids = sorted(special_ids) if listed else []

                def decode(self, token_ids, skip_special_tokens=True):
                    return "".join(
                        self._pieces[token_id]
                        for token_id in token_ids
                        if not skip_special_tokens or token_id not in self._special_ids
                    )

            return _ComposedTokenizer()

        cases = [
            ([[1, 2, 13]], "[0]"),
            ([[1], [2], [13]], "[0]"),
            ([[1, 2], [13]], "[0]"),
            ([[23, 3]], "[0]"),
            ([[3, 23]], "[0]"),
            ([[1, 13, 4]], "[0]"),
            ([[5, 23]], "[0]"),
            ([[1, 6, 13, 7]], "[0]"),
            ([[1, 8]], "[0"),
            ([[12, 2, 9, 13]], "[true]"),
            ([[12, 10, 13]], "[]"),
            ([[12, 14, 4, 13]], "[1]"),
            ([[12, 11, 13]], "[]"),
            ([[12, 2, 14, 13]], "[1]"),
            ([[12, 15, 13]], "[]"),
            ([[17, 18, 4, 19]], "[1,2]"),
            ([[17, 16, 19]], "[12]"),
            ([[1, 20, 13, 21]], "[0]"),
            ([[1, 22]], "[0"),
            ([[24, 3, 25]], '{"v":"<|end]"}'),
            # A gated special inside a held suffix: ``]`` plus
            # the ``]]`` special is a prefix of ``]]]a|>``, and
            # holding it carried the special spelling into the
            # next batch without its offset, where it leaked.
            ([[13, 20], [17]], "][1"),
            ([[20, 13], [17]], "][1"),
        ]
        for batches, expected in cases:
            content, _, _ = self._run(tokenizer(), batches)
            assert content == expected, batches
        # Unlisted specials are learned from the ids that
        # generate them: the longer marker can be indexed
        # before the shorter one is ever seen, and learning
        # the shorter one afterwards must still protect the
        # ordinary bracket it composes with.
        content, _, _ = self._run(tokenizer(listed=False), [[3], [1, 2, 13]])
        assert content == "[0]"
        content, _, _ = self._run(tokenizer(listed=False), [[2], [1, 2, 13]])
        assert content == "[0]"

    def test_composed_spellings_match_oracle(self):
        # Random sequences of ordinary JSON fragments and
        # registered specials, batched at random: the oracle
        # keeps every ordinary fragment and strips every
        # special, whichever longer spellings the pieces
        # compose across their boundaries. Equality checks
        # both directions -- ordinary text eaten as part of
        # a composed marker, and a marker leaked as content.
        import random

        ordinary = ["[", "]", "{", "}", "1", "0", ",", ":", "true", " "]
        specials = [
            "<|end",
            "<|end]",
            "end|>",
            "]end|>",
            "<|a",
            "b|>",
            "<|a]b|>",
            "<|endtrue",
            "]]",
            "a|>",
            "]]]a|>",
            "<|im_end|>",
        ]
        pieces = {}
        special_ids = set()
        for index, spelling in enumerate(ordinary):
            pieces[index] = spelling
        for index, spelling in enumerate(specials):
            pieces[len(ordinary) + index] = spelling
            special_ids.add(len(ordinary) + index)

        class _OracleTokenizer:
            _pieces = pieces
            _special_ids = special_ids
            all_special_tokens = specials
            all_special_ids = sorted(special_ids)

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        rng = random.Random(20261225)
        for trial in range(300):
            ids = [rng.randrange(len(pieces)) for _ in range(rng.randrange(13))]
            batches = []
            index = 0
            while index < len(ids):
                size = rng.randrange(1, 5)
                batches.append(ids[index : index + size])
                index += size
            if not batches:
                batches = [[]]
            expected = "".join(
                pieces[token_id] for token_id in ids if token_id not in special_ids
            )
            content, _, _ = self._run(_OracleTokenizer(), batches)
            assert content == expected, (trial, ids, batches)

    def test_single_scored_joint_span_entry_keeps_visible_score(self):
        # Punctuation cleanup with ``stop="hi"``: one scored
        # byte of a U+FFFD is held by incremental decoding,
        # then the rest of that character, another U+FFFD,
        # twenty two-space/period pairs and ``hi`` arrive
        # unscored and share one joint fallback span. The
        # single scored entry carried the group's metadata,
        # but the boundary resolution only ran for a run of
        # two or more scored entries, so stop trimming
        # dropped its score even though the client receives
        # both replacement characters. The scored byte can
        # also sit inside the group, behind an unscored held
        # byte; either way its visible score is retained.
        class _CleanupByteTokenizer:
            _pieces = {1: b"  ", 2: b".", 3: b"hi"}
            all_special_tokens = []

            def decode(self, token_ids, skip_special_tokens=True):
                raw = b"".join(
                    bytes([token_id - 100])
                    if token_id >= 100
                    else self._pieces[token_id]
                    for token_id in token_ids
                )
                for cut in range(len(raw), -1, -1):
                    try:
                        head = raw[:cut].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        continue
                tail = raw[cut:]
                if tail:
                    ascii_head = "".join(char for char in head if ord(char) < 128)
                    text = ascii_head + "\ufffd" * len(tail)
                else:
                    text = head
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        replacement = [100 + byte for byte in "\ufffd".encode()]
        rest = replacement + [1, 2] * 20 + [3]
        content, tokens, _ = self._run(
            _CleanupByteTokenizer(),
            [[replacement[0]], replacement[1:] + rest],
            scored_batches={0},
            guided_json_is_content=False,
            stop_strings={"hi"},
        )
        assert content == "\ufffd\ufffd" + " ." * 20
        assert len(tokens) == 1
        content, tokens, _ = self._run(
            _CleanupByteTokenizer(),
            [[replacement[0]], [replacement[1]], [replacement[2]] + rest],
            scored_batches={1},
            guided_json_is_content=False,
            stop_strings={"hi"},
        )
        assert content == "\ufffd\ufffd" + " ." * 20
        assert len(tokens) == 1

    def test_shared_marker_prefixes_do_not_rescan_digit_run(self):
        # Two gated markers share a prefix of n ``1`` digits.
        # Every suffix of an ordinary digit run then had a
        # prefix bucket containing both markers, and the
        # hold check sliced and compared both spellings at
        # every suffix length before the ordinary-tail check
        # could release the digits: O(n^2) character work in
        # one flush, with neither special id present.
        # Markers sharing an exact prefix share one prefix
        # entry now, with their gating flags aggregated, so
        # the run is one pass and both markers still strip
        # at their generating offsets.
        prefix = "1" * 200000
        markers = [prefix + "<|a|>", prefix + "<|b|>"]

        class _SharedPrefixTokenizer:
            _pieces = {1: "[", 2: "1" * 400000, 3: "]", 4: markers[0], 5: markers[1]}
            _special_ids = {4, 5}
            all_special_tokens = markers
            all_special_ids = [4, 5]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        # Index the markers first so the timing below is the
        # digit-run flush alone, not one-time index building.
        post = SglangStreamingPostProcessor(
            tokenizer=_SharedPrefixTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            guided_json_is_content=True,
        )
        opening = post.process_output({"token_ids": [1], "finish_reason": None})
        assert opening["delta"].get("content") == "["
        start = time.perf_counter()
        digits = post.process_output({"token_ids": [2], "finish_reason": None})
        elapsed = time.perf_counter() - start
        assert digits["delta"].get("content") == "1" * 400000
        assert elapsed < 2.0, elapsed
        closing = post.process_output({"token_ids": [3], "finish_reason": "stop"})
        assert closing["delta"].get("content") == "]"
        content, _, _ = self._run(_SharedPrefixTokenizer(), [[1, 4, 5, 2, 3]])
        assert content == "[" + "1" * 400000 + "]"


class TestGuidedJsonFifteenthReviewRegressions:
    """Cleanup-composed overlap and learned-marker indexing."""

    _run = staticmethod(TestGuidedJsonFourteenthReviewRegressions._run)

    def test_cleanup_composed_marker_keeps_ordinary_digits(self):
        # Cleanup deletes the trailing space of ``end|>tag ``
        # before the comma, so ordinary ``1`` plus that verified
        # special plus ``,`` spells the longer registered
        # ``1end|>tag,`` in the batch text. The composition
        # check compares standalone spellings (with the space),
        # so the longer marker stayed eligible for text
        # matching and the scanner skipped from the ordinary
        # ``1`` across the verified span and the comma,
        # returning ``[2]`` for ``[1,2]``. A spelling match
        # must not cross the start of a verified marker span;
        # the longer marker still strips at its own offset,
        # and inside a string both spellings are data.
        pieces = {
            1: "[1",
            2: "end|>tag ",  # special
            3: ",2]",
            4: "1end|>tag,",  # special
            5: "[",
            6: "2]",
            7: '{"v":"',
            8: '"}',
            9: "[11",
            10: "11end|>tag,",  # special
        }
        special_ids = {2, 4, 10}

        class _CleanupOverlapTokenizer:
            _pieces = pieces
            _special_ids = special_ids
            all_special_tokens = [pieces[token_id] for token_id in sorted(special_ids)]
            all_special_ids = sorted(special_ids)

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        cases = [
            ([[1, 2, 3]], "[1,2]"),
            ([[1, 2], [3]], "[1,2]"),
            ([[1], [2, 3]], "[1,2]"),
            ([[9, 2, 3]], "[11,2]"),
            ([[5, 4, 6]], "[2]"),
            ([[5, 10, 6]], "[2]"),
            ([[7, 2, 8]], '{"v":"end|>tag "}'),
            ([[7, 4, 8]], '{"v":"1end|>tag,"}'),
        ]
        for batches, expected in cases:
            content, _, _ = self._run(_CleanupOverlapTokenizer(), batches)
            assert content == expected, batches

    def test_learning_distinct_unlisted_markers_is_not_quadratic(self):
        # One distinct unlisted ``<|extra_NNNN|>`` marker per
        # flush: each discovery used to copy and scan every
        # previously learned candidate for a substring match,
        # n(n-1)/2 candidate visits on the streaming path even
        # though fixed-width spellings cannot contain one
        # another. Candidates are indexed by the substrings
        # they contain now, so a discovery visits only the
        # candidates it can actually compose. Learning a
        # shorter marker afterwards still gates the candidate
        # it composes with an ordinary bracket.
        count = 6000
        pieces = {1: "[", 2: "]", 3: "<|extra_0001", 4: "[0"}
        pieces.update({100 + i: f"<|extra_{i:04d}|>" for i in range(count)})
        special_ids = {3} | {100 + i for i in range(count)}

        class _LearnedMarkersTokenizer:
            _pieces = pieces
            _special_ids = special_ids
            all_special_tokens = []
            all_special_ids = sorted(special_ids)

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        post = SglangStreamingPostProcessor(
            tokenizer=_LearnedMarkersTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            guided_json_is_content=True,
        )
        opening = post.process_output({"token_ids": [1], "finish_reason": None})
        assert opening["delta"].get("content") == "["
        start = time.perf_counter()
        for i in range(count):
            choice = post.process_output(
                {"token_ids": [100 + i], "finish_reason": None}
            )
            assert not (choice and choice["delta"].get("content"))
        elapsed = time.perf_counter() - start
        assert elapsed < 2.0, elapsed
        closing = post.process_output({"token_ids": [2], "finish_reason": "stop"})
        assert closing["delta"].get("content") == "]"
        # The shorter special learned last composes the first
        # candidate with an ordinary bracket; that candidate
        # must gate, so the bracket survives.
        content, _, _ = self._run(_LearnedMarkersTokenizer(), [[100], [3], [4, 3, 2]])
        assert content == "[0]"


class TestRemainingFurionReviewRegressions:
    def test_erased_cleanup_whitespace_does_not_exhaust_marker_resolution(self):
        class _CleanupWhitespaceTokenizer(_SyntheticTokenizer):
            _pieces = {
                **_SyntheticTokenizer._pieces,
                20: "[1",
                21: " ",
                22: ",1",
                23: ",",
                24: "2",
                25: "]",
            }
            _special_ids = _SyntheticTokenizer._special_ids | {21}
            all_special_tokens = [*_SyntheticTokenizer.all_special_tokens, " "]
            all_special_ids = sorted(_special_ids)

            def decode(self, token_ids, skip_special_tokens=True):
                text = super().decode(token_ids, skip_special_tokens)
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        token_ids = [20] + [21, 22] * 5 + [23, 21, 24, 25]
        post = SglangStreamingPostProcessor(
            tokenizer=_CleanupWhitespaceTokenizer(),
            tool_call_parser=None,
            reasoning_parser=_reasoning_parser(),
            guided_json_is_content=True,
            stop_strings={" "},
        )

        assert _stream_content(post, token_ids, batch_size=len(token_ids)) == (
            "[1,1,1,1,1,1,2]"
        )

    def test_retired_candidate_states_are_pruned_and_reusable(self):
        class _CountingChildren(set):
            traversed = 0

            def __iter__(self):
                type(self).traversed += len(self)
                return super().__iter__()

        index = [[[-1, 0, {}, None, None]], {}]
        active = "<|end|>"
        run_length = 256
        retired = "x" + "1" * run_length + active
        SglangStreamingPostProcessor._candidate_index_add(index, active)
        SglangStreamingPostProcessor._candidate_index_add(index, retired)
        assert SglangStreamingPostProcessor._candidates_containing(index, "x") == {
            retired
        }

        states, _ = index
        for state in states:
            if state[4] is not None:
                state[4] = _CountingChildren(state[4])
        _CountingChildren.traversed = 0
        SglangStreamingPostProcessor._candidate_index_remove(index, retired)

        assert SglangStreamingPostProcessor._candidates_containing(index, active) == {
            active
        }
        for length in range(1, run_length // 2 + 1):
            assert (
                SglangStreamingPostProcessor._candidates_containing(index, "1" * length)
                == set()
            )
        assert _CountingChildren.traversed <= 4 * run_length

        # A later add can suffix-link to a state whose retired label
        # was cleared; its new candidate must still be discoverable.
        SglangStreamingPostProcessor._candidate_index_add(index, "x")
        assert SglangStreamingPostProcessor._candidates_containing(index, "x") == {"x"}

    def test_pruned_state_ancestor_links_are_restored(self):
        index = [[[-1, 0, {}, None, None]], {}]
        processor = SglangStreamingPostProcessor
        processor._candidate_index_add(index, "1z>0z>")
        processor._candidate_index_add(index, "z>0z>")
        processor._candidate_index_remove(index, "1z>0z>")
        processor._candidate_index_add(index, "1z>")
        assert processor._candidates_containing(index, "z>") == {
            "1z>",
            "z>0z>",
        }

    def test_empty_specials_do_not_hide_framing_space(self):
        # A declared special decoding to empty text resolved
        # zero-width without advancing the text cursor past the
        # ordinary text before it, so the framing space after
        # the comma was judged at that stale position, also
        # resolved zero-width, and reached stop=" ": one empty
        # special already returned "[1," for "[1,2]", and five
        # exhausted offset resolution the same way. An ordinary
        # space in the same position still stops.
        class _EmptySpecialTokenizer:
            _pieces = {1: "[1", 2: "", 3: ",", 4: " ", 5: "2]", 6: ",1", 7: " "}
            _special_ids = {2, 4}
            all_special_tokens = [" "]
            all_special_ids = [2, 4]

            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        def run(batches, **kwargs):
            post = SglangStreamingPostProcessor(
                tokenizer=_EmptySpecialTokenizer(),
                tool_call_parser=None,
                reasoning_parser=None,
                guided_json_is_content=True,
                **kwargs,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        for count in (1, 2, 5, 8):
            assert run([[1] + [2] * count + [3, 4, 5]], stop_strings={" "}) == (
                "[1,2]"
            ), count
        assert run([[1, 2, 6, 2, 6, 2, 3, 4, 5]], stop_strings={" "}) == "[1,1,1,2]"
        assert run([[1] + [2, 4] * 4 + [3, 5]], stop_strings={" "}) == "[1,2]"
        for batches in ([[1, 2, 3, 4, 5]], [[1, 2], [3, 4, 5]], [[1], [2], [3, 4, 5]]):
            assert run(batches, stop_strings={" "}) == "[1,2]", batches
        assert run([[1, 2, 3, 4, 5]]) == "[1,2]"
        # Id 7 is an ordinary space: the stop still matches it.
        assert run([[1, 2, 3, 7, 5]], stop_strings={" "}) == "[1,"

    def test_cleanup_across_removed_framing_does_not_stop(self):
        # Punctuation cleanup runs in the decode, before framing
        # removal: "[1 " + framing id + ",2]" kept its space
        # because the marker separated it from the comma, and
        # removing the marker left "[1 ,2]", so stop=" ,"
        # truncated a complete array. Excluding the verified
        # framing id from the decode lets cleanup delete the
        # space, as token-level skipping did. Split across
        # batches the space is already streamed, so the text
        # keeps it but the artificial stop match is suppressed.
        # Without cleanup the space is real and still stops.
        class _CleanupTokenizer:
            _pieces = {
                1: "[1 ",
                2: "<|frame|>",
                3: ",2]",
                4: '{"v":"a ',
                5: ' b"}',
                6: '{"a" ',
                7: ":2}",
                8: "[1  ",
                9: " ,2]",
                10: ",2 ",
                11: ",3]",
            }
            _special_ids = {2}
            all_special_tokens = ["<|frame|>"]
            all_special_ids = [2]

            def decode(self, token_ids, skip_special_tokens=True):
                text = "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )
                for punct in ".,!?;:":
                    text = text.replace(" " + punct, punct)
                return text

        class _NoCleanupTokenizer(_CleanupTokenizer):
            def decode(self, token_ids, skip_special_tokens=True):
                return "".join(
                    self._pieces[token_id]
                    for token_id in token_ids
                    if not skip_special_tokens or token_id not in self._special_ids
                )

        def run(tokenizer, batches, **kwargs):
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer,
                tool_call_parser=None,
                reasoning_parser=None,
                guided_json_is_content=True,
                **kwargs,
            )
            parts = []
            for index, batch in enumerate(batches):
                choice = post.process_output(
                    {
                        "token_ids": batch,
                        "finish_reason": (
                            "stop" if index == len(batches) - 1 else None
                        ),
                    }
                )
                if choice:
                    parts.append(choice["delta"].get("content") or "")
            return "".join(parts)

        cleanup = _CleanupTokenizer()
        assert run(cleanup, [[1, 2, 3]], stop_strings={" ,"}) == "[1,2]"
        assert run(cleanup, [[1, 2, 3]]) == "[1,2]"
        assert run(cleanup, [[6, 2, 7]], stop_strings={" :"}) == '{"a":2}'
        assert run(cleanup, [[1, 2, 10, 2, 11]], stop_strings={" ,"}) == "[1,2,3]"
        for batches in ([[1, 2], [3]], [[1], [2, 3]], [[1], [2], [3]]):
            assert run(cleanup, batches, stop_strings={" ,"}) == "[1 ,2]", batches
        # Two spaces: cleanup deletes one, the other still stops.
        assert run(cleanup, [[8, 2, 3]]) == "[1 ,2]"
        assert run(cleanup, [[8, 2, 3]], stop_strings={" ,"}) == "[1"
        # A space after the marker is the one cleanup deletes;
        # the space before it remains and still stops.
        assert run(cleanup, [[1, 2, 9]]) == "[1 ,2]"
        assert run(cleanup, [[1, 2, 9]], stop_strings={" ,"}) == "[1"
        # Inside a string the marker and space are data.
        assert run(cleanup, [[4, 2, 5]], stop_strings={" ,"}) == (
            '{"v":"a <|frame|> b"}'
        )
        # No cleanup: the space is real in every batching.
        plain = _NoCleanupTokenizer()
        assert run(plain, [[1, 2, 3]]) == "[1 ,2]"
        assert run(plain, [[1, 2, 3]], stop_strings={" ,"}) == "[1"
        assert run(plain, [[1, 2], [3]], stop_strings={" ,"}) == "[1"

    def test_retired_clone_states_do_not_rescan(self):
        # Register "<|end|>" and "x" + m ones + "<|end|>", learn
        # "x" to retire the long marker, then learn the same
        # spelling with "y" and retire it too. Inserting the
        # second marker cloned the digit-run state and attached
        # the already retired target, keeping its suffix chain
        # connected; each lookup then pruned only the deepest
        # dead link, so discoveries of "1", "11", ... rescanned
        # the chain quadratically. Reinserting a live candidate
        # under the retired chain must stay discoverable without
        # restoring that quadratic walk either.
        class _CountingChildren(set):
            traversed = 0

            def __iter__(self):
                type(self).traversed += len(self)
                return super().__iter__()

        processor = SglangStreamingPostProcessor
        run_length = 256
        active = "<|end|>"
        index = [[[-1, 0, {}, None, None]], {}]
        processor._candidate_index_add(index, active)
        for prefix in ("x", "y"):
            marker = prefix + "1" * run_length + active
            processor._candidate_index_add(index, marker)
            assert processor._candidates_containing(index, prefix) == {marker}
            processor._candidate_index_remove(index, marker)

        def queries(expected):
            _CountingChildren.traversed = 0
            for length in range(1, run_length // 2 + 1):
                for state in index[0]:
                    if state[4] is not None and not isinstance(
                        state[4], _CountingChildren
                    ):
                        state[4] = _CountingChildren(state[4])
                assert (
                    processor._candidates_containing(index, "1" * length) == expected
                ), length
            assert _CountingChildren.traversed <= 8 * run_length

        queries(set())
        assert processor._candidates_containing(index, active) == {active}
        live = "z" + "1" * run_length + active
        processor._candidate_index_add(index, live)
        queries({live})
        processor._candidate_index_remove(index, live)
        queries(set())
        assert processor._candidates_containing(index, active) == {active}
