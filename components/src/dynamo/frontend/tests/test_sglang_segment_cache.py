#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0
"""Segment token-id cache of the SGLang preprocess workers (DYN_SGLANG_SEGMENT_CACHE)."""

import zlib
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool

import pytest

import dynamo.frontend.sglang_processor as sglang_processor_module
from dynamo.frontend.sglang_processor import (
    SegmentCacheConfig,
    StickyPreprocessPool,
    _init_sticky_worker,
    _install_segment_memo,
    _request_session_id,
    _SegmentIdCache,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.sglang,
    pytest.mark.core,
]

SPECIALS = {"<|user|>": 900001, "<|assistant|>": 900002, "<|end|>": 900003}


class SegmentTokenizer:
    """Encodes a chat prompt one segment at a time, as tokenizers with
    ``_encode_chat_segments`` do: a segment's ids depend only on its text and
    whether special tokens are allowed in it."""

    chat_template = ""

    def __init__(self):
        self.piece_calls = 0

    def _encode_text_piece(self, text, allow_special_tokens=True):
        self.piece_calls += 1
        if allow_special_tokens and text in SPECIALS:
            return [SPECIALS[text]]
        ids = []
        for word in text.split(" "):
            ids.append(zlib.crc32(word.encode()) % 100_000)
            ids.append(220)  # the space
        return ids[:-1]

    def _encode_chat_segments(self, segments):
        ids = []
        for text, allow_special in segments:
            ids.extend(self._encode_text_piece(text, allow_special))
        return ids

    def apply_chat_template(self, messages, tokenize=True, **kwargs):
        segments = []
        for message in messages:
            segments.append((f"<|{message['role']}|>", True))
            segments.append((message["content"], False))
            segments.append(("<|end|>", True))
        segments.append(("<|assistant|>", True))
        return self._encode_chat_segments(segments)


def _history(turns):
    """A multi-turn agent history: every turn appends a tool-heavy user message
    and the assistant's answer to everything before it."""
    messages = []
    for turn in range(turns):
        body = " ".join(f"line{turn}-{i} <|end|> data" for i in range(40))
        messages.append({"role": "user", "content": f"turn {turn}: {body}"})
        messages.append({"role": "assistant", "content": f"answer {turn} ok"})
    return messages


def _config(**kwargs):
    return SegmentCacheConfig(enabled=True, **kwargs)


@pytest.fixture(autouse=True)
def _restore_worker_globals(monkeypatch):
    for name in [n for n in vars(sglang_processor_module) if n.startswith("_w_")]:
        monkeypatch.setattr(
            sglang_processor_module, name, getattr(sglang_processor_module, name)
        )


def test_verify_multi_turn_history_matches_uncached_ids():
    reference = SegmentTokenizer()
    cached = SegmentTokenizer()
    memo = _install_segment_memo(cached, 0, _config(verify=10**6))
    assert memo is not None
    for turns in range(1, 7):
        messages = _history(turns)
        assert cached.apply_chat_template(messages) == reference.apply_chat_template(
            messages
        )
    assert memo.counts["hits"] > 0
    assert memo.counts["verified"] == memo.counts["hits"]
    assert memo.counts["mismatches"] == 0
    assert not memo.off


def test_next_turn_encodes_only_new_segments():
    reference = SegmentTokenizer()
    cached = SegmentTokenizer()
    memo = _install_segment_memo(cached, 0, _config())
    for turns in range(1, 6):
        reference.piece_calls = cached.piece_calls = 0
        messages = _history(turns)
        assert cached.apply_chat_template(messages) == reference.apply_chat_template(
            messages
        )
    # The last turn re-encodes the whole history without the cache; with it,
    # only the two messages that turn added (the role and end markers hit).
    assert reference.piece_calls == 3 * len(messages) + 1
    assert cached.piece_calls == 2
    assert memo.counts["misses"] > 0 and memo.counts["hit_tokens"] > 0


def test_callers_get_copies():
    reference = SegmentTokenizer()._encode_text_piece("a b c", False)
    tokenizer = SegmentTokenizer()
    _install_segment_memo(tokenizer, 0, _config())
    tokenizer._encode_text_piece("a b c", False).append(-1)  # the miss
    tokenizer._encode_text_piece("a b c", False).append(-2)  # a hit
    assert tokenizer._encode_text_piece("a b c", False) == reference


def test_key_includes_allow_special_tokens():
    reference = SegmentTokenizer()
    tokenizer = SegmentTokenizer()
    _install_segment_memo(tokenizer, 0, _config())
    for allow in (True, False, True, False):
        assert tokenizer._encode_text_piece(
            "<|end|>", allow
        ) == reference._encode_text_piece("<|end|>", allow)


def test_budget_bounds_memory():
    cache = _SegmentIdCache(budget_bytes=4096)
    for i in range(200):
        cache.put((f"text {i}", False), tuple(range(20)))
        assert cache.bytes <= cache.budget
    assert cache.evictions > 0
    assert cache.get(("text 199", False)) == tuple(range(20))
    assert cache.get(("text 0", False)) is None
    assert not cache.put(("x" * 10_000, False), (1,))  # larger than the budget


def test_verify_mismatch_returns_uncached_and_turns_cache_off():
    reference = SegmentTokenizer()
    tokenizer = SegmentTokenizer()
    memo = _install_segment_memo(tokenizer, 0, _config(verify=1))
    text = "some segment"
    tokenizer._encode_text_piece(text, False)
    memo.cache.items[(text, False)] = ((1, 2, 3), memo.cache.items[(text, False)][1])
    assert tokenizer._encode_text_piece(text, False) == reference._encode_text_piece(
        text, False
    )
    assert memo.counts["mismatches"] == 1 and memo.off and len(memo.cache) == 0
    assert tokenizer._encode_text_piece(text, False) == reference._encode_text_piece(
        text, False
    )


def test_tokenizer_without_segment_encoder_is_unchanged():
    class PlainTokenizer:
        def encode(self, text):
            return [1]

    tokenizer = PlainTokenizer()
    assert _install_segment_memo(tokenizer, 0, _config()) is None
    assert not hasattr(tokenizer, "_encode_text_piece")


def test_config_from_env():
    assert SegmentCacheConfig.from_env({}) == SegmentCacheConfig()
    assert not SegmentCacheConfig.from_env({}).enabled
    config = SegmentCacheConfig.from_env(
        {
            "DYN_SGLANG_SEGMENT_CACHE": "1",
            "DYN_SGLANG_SEGMENT_CACHE_MB": "64",
            "DYN_SGLANG_SEGMENT_CACHE_VERIFY": "8",
            "DYN_SGLANG_SEGMENT_CACHE_WORKERS": "2",
            "DYN_SGLANG_SEGMENT_CACHE_LOG_EVERY": "10",
        }
    )
    assert config == SegmentCacheConfig(True, 64, 8, 2, 10)
    assert config.caches_worker(1) and not config.caches_worker(2)
    for name, value in (
        ("DYN_SGLANG_SEGMENT_CACHE_MB", "0"),
        ("DYN_SGLANG_SEGMENT_CACHE_VERIFY", "x"),
        ("DYN_SGLANG_SEGMENT_CACHE_LOG_EVERY", "0"),
    ):
        with pytest.raises(ValueError, match=name):
            SegmentCacheConfig.from_env({"DYN_SGLANG_SEGMENT_CACHE": "1", name: value})


class InlineExecutor:
    """A one-worker executor that runs its initializer and tasks in this process."""

    created = []
    broken_next = 0

    def __init__(self, max_workers, initializer, initargs):
        assert max_workers == 1
        self.initializer, self.initargs = initializer, initargs
        self.tasks = []
        InlineExecutor.created.append(self)

    def submit(self, fn, *args, **kwargs):
        if InlineExecutor.broken_next:
            InlineExecutor.broken_next -= 1
            raise BrokenProcessPool("worker died")
        self.tasks.append(args)
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


@pytest.fixture
def inline_pool():
    InlineExecutor.created, InlineExecutor.broken_next = [], 0
    pool = StickyPreprocessPool(4, ("model",), _config(), executor=InlineExecutor)
    yield pool
    pool.shutdown()


def test_pool_workers_get_their_index_and_config(inline_pool):
    assert [e.initializer for e in inline_pool.executors] == [_init_sticky_worker] * 4
    assert [e.initargs[0] for e in inline_pool.executors] == [0, 1, 2, 3]
    assert all(e.initargs[2:] == ("model",) for e in inline_pool.executors)


def test_pool_keeps_a_session_on_one_worker(inline_pool):
    sessions = [f"session-{i}" for i in range(16)]
    for _ in range(3):
        for session in sessions:
            inline_pool.submit_for_session(session, len, [session])
    workers = {}
    for index, executor in enumerate(inline_pool.executors):
        for (args,) in executor.tasks:
            workers.setdefault(args[0], set()).add(index)
    assert all(len(indexes) == 1 for indexes in workers.values())
    assert len({i for indexes in workers.values() for i in indexes}) > 1
    assert inline_pool.counts["sticky"] == 48


def test_pool_spreads_unkeyed_requests(inline_pool):
    for _ in range(4):
        assert inline_pool.submit(len, "warmup").result() == 6
    assert [len(e.tasks) for e in inline_pool.executors] == [1, 1, 1, 1]
    assert inline_pool.counts["unkeyed"] == 4
    assert inline_pool.inflight == [0, 0, 0, 0]


def test_pool_replaces_a_dead_worker(inline_pool):
    InlineExecutor.broken_next = 1
    index = inline_pool.pick("s")
    assert inline_pool.submit_for_session("s", len, "abc").result() == 3
    assert inline_pool.counts["restarts"] == 1
    assert len(InlineExecutor.created) == 5
    assert inline_pool.executors[index] is InlineExecutor.created[-1]
    assert inline_pool.inflight == [0, 0, 0, 0]


def test_sticky_worker_init_installs_the_memo(monkeypatch):
    def fake_init_worker(model_path):
        sglang_processor_module._w_tokenizer = SegmentTokenizer()

    monkeypatch.setattr(sglang_processor_module, "_init_worker", fake_init_worker)
    config = _config(cached_workers=1)
    _init_sticky_worker(0, config, "model")
    memo = sglang_processor_module._w_segment_memo
    assert memo is not None and memo.index == 0
    tokenizer = sglang_processor_module._w_tokenizer
    assert tokenizer._encode_text_piece == memo.encode_piece
    _init_sticky_worker(1, config, "model")  # beyond cached_workers: no cache
    assert sglang_processor_module._w_segment_memo is None
    assert "_encode_text_piece" not in vars(sglang_processor_module._w_tokenizer)


def test_request_session_id():
    class Context:
        def __init__(self, metadata):
            self.metadata = metadata

    assert _request_session_id({}, Context({"session-id": " s1 "})) == "s1"
    body = {"nvext": {"agent_context": {"session_id": "s2"}}}
    assert _request_session_id(body, None) == "s2"
    assert _request_session_id(body, Context({})) == "s2"
    assert _request_session_id({}, Context({"session-id": ""})) is None
    assert _request_session_id({"nvext": "x"}, None) is None
