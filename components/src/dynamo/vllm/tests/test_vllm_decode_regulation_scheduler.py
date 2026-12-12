# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DecodeRegulationScheduler driven through vLLM's real ``schedule()`` and
``update_from_output()`` with async scheduling, as vLLM's own scheduler tests
do: no model weights, no GPU work.

The skip sets ``next_decode_eligible_step``, which vLLM itself only writes for
pipeline-parallel microbatching. These tests run it where upstream never does:
async scheduling, one pipeline stage, a request left out of a step with an
output placeholder outstanding."""

import json
import socket
from collections import deque

import pytest

# Collected without vLLM by the marker report; runs in the vLLM jobs.
pytest.importorskip("vllm.v1.core.sched.scheduler")

import torch  # noqa: E402
from vllm.config import (  # noqa: E402
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    register_all_kvcache_specs,
)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402

from dynamo.vllm.decode_regulation_scheduler import (  # noqa: E402
    DecodeRegulationScheduler,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

BLOCK_SIZE = 16
EOS_TOKEN_ID = 2
K = 4

# A one-layer OPT config: the scheduler reads the model config, never weights.
_TINY_OPT = {
    "architectures": ["OPTForCausalLM"],
    "model_type": "opt",
    "hidden_size": 16,
    "ffn_dim": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "vocab_size": 512,
    "max_position_embeddings": 2048,
    "word_embed_proj_dim": 16,
    "do_layer_norm_before": True,
    "bos_token_id": 2,
    "eos_token_id": EOS_TOKEN_ID,
    "pad_token_id": 1,
    "torch_dtype": "float16",
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_TINY_OPT))
    # Every decode costs 10 ms against the 18.48 ms target: the interactive
    # request alone fits, and no regulated decode fits beside it.
    monkeypatch.setenv("DYN_DECODE_REGULATION_MODE", "class_blind")
    monkeypatch.setenv("DYN_DECODE_REGULATION_PRIORITY_MIN", "1")
    monkeypatch.setenv("DYN_DECODE_REGULATION_COEFFS", "0,10,0")
    monkeypatch.setenv("DYN_DECODE_REGULATION_K", str(K))
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", str(_free_port()))

    model_config = ModelConfig(
        model=str(tmp_path),
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        enable_chunked_prefill=True,
        async_scheduling=True,
        is_encoder_decoder=False,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    # An explicit device: no GPU is needed, and CPU-only runners have no
    # platform for vLLM to detect.
    vllm_config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    cache_config.num_gpu_blocks = 1000
    register_all_kvcache_specs(vllm_config)
    sched = DecodeRegulationScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
        log_stats=True,
    )
    # Steps here take microseconds; keep the bias at 1 so the 10 ms model holds.
    sched._reg_policy.observe = lambda *_: None
    yield sched
    sched.shutdown()


def _requests(max_tokens: dict, priority: dict) -> list:
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    reqs = []
    for i, rid in enumerate(max_tokens):
        sp = SamplingParams(max_tokens=max_tokens[rid], ignore_eos=True)
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        reqs.append(
            Request(
                request_id=rid,
                prompt_token_ids=[i + 3] * 10,
                sampling_params=sp,
                pooling_params=None,
                block_hasher=hasher,
                priority=-priority.get(rid, 0),  # Dynamo negates its priority
            )
        )
    return reqs


def _runner_output(out) -> ModelRunnerOutput:
    req_ids = list(out.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[7] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _run(sched, reqs, max_steps=500):
    """Drive the scheduler as the async engine does: step N+1 is scheduled
    before step N's output arrives. Returns each step's scheduled request ids."""
    for r in reqs:
        sched.add_request(r)
    history, inflight = [], deque()
    max_placeholders = 0
    for _ in range(max_steps):
        out = sched.schedule()
        if out.num_scheduled_tokens:
            history.append(set(out.num_scheduled_tokens))
            inflight.append(out)
        max_placeholders = max(
            max_placeholders, *(r.num_output_placeholders for r in reqs)
        )
        if len(inflight) > 1 or (inflight and not out.num_scheduled_tokens):
            done = inflight.popleft()
            sched.update_from_output(done, _runner_output(done))
        if not inflight and sched.get_num_unfinished_requests() == 0:
            break
    return history, max_placeholders


def _gaps(history, rid):
    """Lengths of the runs of steps without ``rid``, between its first and last."""
    steps = [i for i, ids in enumerate(history) if rid in ids]
    return [b - a - 1 for a, b in zip(steps, steps[1:]) if b - a > 1]


def test_skipped_requests_decode_every_token_exactly_once(scheduler):
    tokens = {"chat": 60, "a0": 30, "a1": 30, "a2": 30}
    reqs = _requests(tokens, priority={"chat": 1})
    history, max_placeholders = _run(scheduler, reqs)

    assert scheduler.get_num_unfinished_requests() == 0
    for r in reqs:
        # Every token generated once: none lost or duplicated by a skip.
        assert r.num_output_tokens == tokens[r.request_id], r.request_id
        assert r.num_output_placeholders == 0, r.request_id
    # Async scheduling keeps at most two steps in flight (one scheduled, one
    # executing); a skipped request never accumulates more placeholders.
    assert max_placeholders <= 2
    # The interactive request is never left out once decoding.
    assert _gaps(history, "chat") == []


def test_regulated_requests_skip_and_meet_the_progress_bound(scheduler):
    tokens = {"chat": 120, "a0": 30, "a1": 30, "a2": 30}
    reqs = _requests(tokens, priority={"chat": 1})
    history, _ = _run(scheduler, reqs)

    for rid in ("a0", "a1", "a2"):
        gaps = _gaps(history, rid)
        assert gaps, f"{rid} was never skipped"
        # Each skip lasts exactly one step, and K - 1 in a row at most.
        assert max(gaps) <= K - 1, (rid, gaps)
    assert scheduler._reg_cfg.enabled  # never failed open


def test_no_regulation_without_an_interactive_request(scheduler):
    tokens = {"a0": 20, "a1": 20, "a2": 20}
    reqs = _requests(tokens, priority={})
    history, _ = _run(scheduler, reqs)

    assert all(_gaps(history, rid) == [] for rid in tokens)
    assert all(r.num_output_tokens == 20 for r in reqs)
