# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the deep, *non-public* vLLM internals dynamo's vLLM backend
relies on.

The ``InstrumentedScheduler`` (self-benchmark mode, ``--benchmark-mode``) subclasses
vLLM's V1 ``AsyncScheduler`` and constructs ``NewRequestData`` / ``SchedulerOutput``
objects directly. vLLM even warns at runtime that this scheduler interface "is not
public and compatibility may not be maintained." Because the coupling is to internal
classes/fields rather than imports alone, a vLLM version bump can break a benchmark
worker *at runtime* (e.g. an ``AssertionError`` deep in the GPU model runner) with no
import or compile error — and only on GPU CI.

These tests assert the contract up front so such breaks surface in fast unit CI.

Concrete motivating break (vLLM 0.21 -> 0.22): vLLM added the now-required
``NewRequestData.prefill_token_ids`` field — the v2 GPU model runner asserts it is not
None and uses it as the request's ``all_token_ids``. ``InstrumentedScheduler``'s
hand-built ``NewRequestData`` for synthetic decode requests had to start populating it
(``_bench_inject_fake_decode``). The first test below guards exactly that field.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from typing import get_args

import pytest

# Module-level vLLM import so the real site-packages ``vllm`` loads (matches the
# pattern in test_vllm_instrumented_scheduler.py / test_vllm_unit.py).
import vllm  # noqa: F401,E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def test_instrumented_scheduler_internal_imports_resolve():
    """Every deep vLLM symbol ``instrumented_scheduler`` imports must still exist.

    Catches vLLM renames/moves (the ImportError class of breakage) in unit CI.
    """
    required = {
        "vllm.sampling_params": ["SamplingParams"],
        "vllm.utils.hashing": ["get_hash_fn_by_name"],
        "vllm.v1.core.kv_cache_utils": ["get_request_block_hasher", "init_none_hash"],
        "vllm.v1.core.sched.async_scheduler": ["AsyncScheduler"],
        "vllm.v1.core.sched.output": [
            "CachedRequestData",
            "NewRequestData",
            "SchedulerOutput",
        ],
        "vllm.v1.request": ["Request", "RequestStatus"],
    }
    missing = []
    for mod_name, symbols in required.items():
        module = importlib.import_module(mod_name)
        missing += [f"{mod_name}.{s}" for s in symbols if not hasattr(module, s)]
    assert not missing, (
        "vLLM internal symbols the InstrumentedScheduler imports are gone "
        f"(likely a vLLM rename/move): {missing}"
    )


def test_new_request_data_has_fields_instrumented_scheduler_sets():
    """``InstrumentedScheduler._bench_inject_fake_decode`` builds ``NewRequestData``
    directly. Guard the fields it sets — notably ``prefill_token_ids``, which vLLM
    >=0.22's v2 GPU model runner requires (asserted non-None, used as all_token_ids).
    """
    from vllm.v1.core.sched.output import NewRequestData

    field_names = {f.name for f in dataclasses.fields(NewRequestData)}
    needed = {
        "req_id",
        "prompt_token_ids",
        "mm_features",
        "sampling_params",
        "pooling_params",
        "block_ids",
        "num_computed_tokens",
        "lora_request",
        "prefill_token_ids",
    }
    missing = needed - field_names
    assert not missing, (
        "vLLM NewRequestData no longer has fields InstrumentedScheduler sets "
        f"{sorted(missing)} — update _bench_inject_fake_decode."
    )


def test_scheduler_output_new_connector_field_remains_optional():
    from vllm.v1.core.sched.output import SchedulerOutput

    fields = {field.name: field for field in dataclasses.fields(SchedulerOutput)}
    field_name = "kv_connector_block_state"
    assert field_name in fields, (
        f"vLLM SchedulerOutput.{field_name} is gone — re-audit Dynamo's "
        "direct SchedulerOutput construction."
    )
    assert fields[field_name].default is None, (
        f"vLLM SchedulerOutput.{field_name} became required — update every "
        "InstrumentedScheduler constructor."
    )


def test_async_scheduler_has_methods_instrumented_scheduler_overrides():
    """Guard the ``AsyncScheduler`` methods ``InstrumentedScheduler`` overrides /
    calls via ``super()``."""
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    for method in (
        "schedule",
        "update_from_output",
        "has_requests",
        "shutdown",
        "add_request",
    ):
        assert hasattr(AsyncScheduler, method), (
            f"vLLM AsyncScheduler.{method} is gone — the InstrumentedScheduler "
            "override/super() call is stale."
        )


def test_kv_cache_manager_has_methods_instrumented_scheduler_uses():
    """Guard the ``KVCacheManager`` methods the InstrumentedScheduler calls through
    ``self.kv_cache_manager`` while building synthetic benchmark batches."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    for method in ("allocate_slots", "new_step_starts", "take_new_block_ids"):
        assert hasattr(
            KVCacheManager, method
        ), f"vLLM KVCacheManager.{method} is gone — InstrumentedScheduler relies on it."


def test_request_exposes_all_token_ids():
    """``InstrumentedScheduler`` passes ``req._all_token_ids`` as
    ``NewRequestData.prefill_token_ids`` (mirroring vLLM's own scheduler). Guard that
    private attribute so a rename is caught here, not at runtime."""
    from vllm.v1.request import Request

    src = inspect.getsource(Request)
    # [gluo NOTE] the test suit will attempt to import vllm-omni at conftest for test
    # selection. However, omni will monkeypatch Request so naive source inspection will
    # fail (only see OmniRequest's source) walk MRO so a subclass (OmniRequest) still gets
    # the base that defines it
    src = "".join(
        inspect.getsource(c) for c in Request.__mro__ if c.__module__.startswith("vllm")
    )
    assert "_all_token_ids" in src

    assert "_all_token_ids" in src, (
        "vllm.v1.request.Request no longer exposes `_all_token_ids` — "
        "InstrumentedScheduler relies on it for NewRequestData.prefill_token_ids."
    )


def test_model_config_exposes_get_vocab_size():
    """``InstrumentedScheduler._bench_init`` bounds synthetic prompt token ids
    with ``model_config.get_vocab_size()``. The call site degrades gracefully
    (falls back to all-zero prompts), but that fallback reintroduces the MoE
    routing-collapse bias the randomization exists to remove -- so a vLLM
    rename must fail loudly here, not silently flip benchmarks back to
    zeros."""
    from vllm.config import ModelConfig

    assert callable(
        getattr(ModelConfig, "get_vocab_size", None)
    ), "vLLM ModelConfig.get_vocab_size is gone — synthetic prompt randomization relies on it."


def test_vllm_freezes_serving_heap_with_freeze_gc_heap():
    """``dynamo.vllm.gc_policy.stop_gc_policy`` re-establishes vLLM's serving
    freeze after a benchmark by mirroring ``freeze_gc_heap`` (collect, then
    ``gc.freeze()``). If vLLM drops or renames that baseline, the mirrored
    re-freeze must be revisited rather than silently diverge."""
    from vllm.utils.gc_utils import freeze_gc_heap
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu_worker import Worker

    assert callable(freeze_gc_heap)
    # The re-freeze only makes sense while vLLM itself installs the baseline
    # in both processes the benchmark touches.
    assert "freeze_gc_heap()" in inspect.getsource(EngineCore.__init__)
    assert "freeze_gc_heap()" in inspect.getsource(Worker)


def test_kvwarm_treats_circular_buffer_manager_as_one_block_ring():
    """KVWARM must give vLLM's ``CircularBufferManager`` (DeepSeek-V4.1's
    compressor, GLM5-Next's k-pool tail) the ring geometry the manager itself
    allocates: one block per request, whatever the context. The real manager
    carries a spec and no admission cap; a positional reading demands
    ``ceil((ctx + 1 + headroom) / bs)`` blocks from a one-block chain and
    fails registration as "too shallow"."""
    from types import SimpleNamespace

    import torch
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
    from vllm.v1.kv_cache_interface import CircularBufferSpec

    from dynamo.vllm.instrumented_scheduler import InstrumentedScheduler

    block_size = 8
    spec = CircularBufferSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=False, hash_block_size=8)
    mgr = CircularBufferManager(
        spec,
        pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    assert isinstance(mgr.kv_cache_spec, CircularBufferSpec)
    assert mgr.max_admission_blocks_per_request is None

    ctx_len, headroom = 64, 2
    mgr.allocate_new_blocks("chain", ctx_len, ctx_len)
    chain = list(mgr.req_to_blocks["chain"])

    stub = InstrumentedScheduler.__new__(InstrumentedScheduler)
    stub.kv_cache_manager = SimpleNamespace(
        block_pool=pool, coordinator=SimpleNamespace(single_type_managers=[mgr])
    )
    stub.cache_config = SimpleNamespace(block_size=block_size)
    stub._bench_hybrid_live_state = False
    stub._bench_random_kda = False

    assert InstrumentedScheduler._kvwarm_circular_table_manager(stub, mgr)
    assert InstrumentedScheduler._kvwarm_shadow_tail_blocks_for(
        stub, ctx_len, headroom
    ) == len(chain)

    (table,), zero_ids = InstrumentedScheduler._kvwarm_register_shadow(
        stub, "shadow", "chain", ctx_len, headroom
    )
    assert len(table) == len(chain)
    assert table[0] != chain[0].block_id
    assert zero_ids == []
    assert [(src.block_id, dst.block_id) for src, dst in mgr._pending_cow_copies] == [
        (chain[0].block_id, table[0])
    ]
    assert mgr.req_to_blocks["chain"] == chain


def test_config_fields_recurrent_kv_layout_reads_exist():
    """``dynamo.vllm.cache_info.recurrent_kv_layout`` decides from these config
    fields whether a hybrid worker may publish recurrent checkpoint events, and
    fails closed when one is missing. Its own tests use fakes, so a vLLM rename
    would leave them green and fail every worker started with
    ``DYN_VLLM_RECURRENT_KV_EVENTS`` at startup."""
    from vllm.config.cache import CacheConfig, MambaCacheMode
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.config.parallel import ParallelConfig
    from vllm.config.vllm import VllmConfig

    needed = {
        VllmConfig: {
            "additional_config",
            "cache_config",
            "kv_transfer_config",
            "parallel_config",
            "speculative_config",
        },
        CacheConfig: {
            "block_size",
            "enable_prefix_caching",
            "mamba_cache_mode",
            "prefix_match_unit",
        },
        ParallelConfig: {
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
        },
        KVTransferConfig: {"kv_connector", "kv_connector_extra_config"},
    }
    missing = [
        f"{config.__name__}.{name}"
        for config, names in needed.items()
        for name in sorted(names - {field.name for field in dataclasses.fields(config)})
    ]
    assert not missing, (
        f"vLLM config fields recurrent_kv_layout reads are gone: {missing} — "
        "update dynamo.vllm.cache_info."
    )
    assert "align" in get_args(MambaCacheMode), (
        "vLLM no longer has mamba_cache_mode='align', the only mode "
        "recurrent_kv_layout accepts."
    )


def test_cache_group_metadata_has_the_kinds_cache_info_matches():
    """``configure_kv_event_block_size`` fetches the engine's cache groups with
    this utility, and ``cache_info`` tells recurrent from attention groups by
    their ``kind`` string."""
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_interface import KVCacheSpecKind

    from dynamo.vllm.cache_info import MAIN_ATTENTION_KV_CACHE_KINDS

    assert callable(getattr(EngineCore, "get_kv_cache_group_metadata", None))
    kinds = {kind.value for kind in KVCacheSpecKind}
    missing = (MAIN_ATTENTION_KV_CACHE_KINDS | {"mamba"}) - kinds
    assert not missing, (
        f"vLLM KVCacheSpecKind no longer has {sorted(missing)} — "
        "update dynamo.vllm.cache_info."
    )
