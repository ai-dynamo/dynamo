# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import msgspec
import pytest
import pytest_asyncio
import zmq
import zmq.asyncio

torch = pytest.importorskip("torch")
pytest.importorskip("vllm.v1.core.kv_cache_manager")

from dynamo.llm import (  # noqa: E402
    KvEventPublisher,
    KvRouter,
    KvRouterConfig,
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime  # noqa: E402
from dynamo.vllm.cache_info import (  # noqa: E402
    configure_kv_event_block_size,
    recurrent_kv_layout,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest_asyncio.fixture
async def runtime(monkeypatch):
    monkeypatch.setenv("DYN_ROUTER_MIN_INITIAL_WORKERS", "0")
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "mem", "tcp", event_plane="zmq"
    )
    try:
        yield runtime
    finally:
        runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_dcp_events_match_configured_block_size(monkeypatch, runtime):
    """Check DCP events use effective block sizes without changing the cache config."""
    from vllm.distributed.kv_events import KVEventBatch
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
    monkeypatch.setattr(
        kv_cache_utils,
        "NONE_HASH",
        getattr(kv_cache_utils, "NONE_HASH", None),
        raising=False,
    )
    kv_cache_utils.init_none_hash(sha256)
    try:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import (
            AttentionSpec,
            KVCacheGroup,
            ManagerConfig,
        )

        group = KVCacheGroup(
            kv_cache_specs={
                "full": AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                    dcp_sharded=True,
                )
            },
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            block_size=16,
            dcp_sharded=True,
        )
    except ImportError:
        # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU); remove once they ship 0.35.
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

        group = KVCacheGroupSpec(
            layer_names=["full"],
            kv_cache_spec=FullAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16
            ),
        )
    cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[group],
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=128,
        scheduler_block_size=32,
        hash_block_size=32,
        dcp_world_size=2,
        enable_kv_cache_events=True,
    )
    core = EngineCore.__new__(EngineCore)
    core.scheduler = SimpleNamespace(
        kv_cache_config=cache_config, kv_cache_manager=manager
    )
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_async=AsyncMock(
                side_effect=lambda method: getattr(core, method)()
            )
        )
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16), additional_config={}
    )
    block_size = await configure_kv_event_block_size(engine, config)
    tokens = list(range(1, 97))
    request = Request(
        request_id="dcp-prefix",
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=kv_cache_utils.get_request_block_hasher(32, sha256),
    )
    assert manager.allocate_slots(request, num_new_tokens=len(tokens)) is not None
    batch = KVEventBatch(ts=0.0, events=manager.take_events(), data_parallel_rank=0)

    endpoint = runtime.endpoint("dcp.worker.generate")
    await endpoint.register_endpoint_instance()
    runtime_config = ModelRuntimeConfig()
    runtime_config.kv_event_publishing_enabled = True
    # Tensor registration supplies discovery metadata without loading a model.
    await register_model(
        ModelInput.Tensor,
        ModelType.TensorBased,
        endpoint,
        "cpu-dcp",
        worker_type=WorkerType.Aggregated,
        runtime_config=runtime_config,
    )
    with zmq.asyncio.Context() as context, context.socket(zmq.XPUB) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        publisher = KvEventPublisher(
            endpoint,
            kv_block_size=block_size,
            enable_local_indexer=True,
            zmq_endpoint=f"tcp://127.0.0.1:{port}",
            zmq_topic="kv-events",
        )
        try:
            router = KvRouter(endpoint, block_size, KvRouterConfig(use_kv_events=True))
            assert await asyncio.wait_for(socket.recv(), timeout=5) == b"\x01kv-events"
            payload = msgspec.msgpack.encode(batch)
            deadline = asyncio.get_running_loop().time() + 10
            next_send = 0.0
            seq = 0
            while True:
                # The router's subscription is not observable, so an early publish can be
                # lost; resend with the next engine sequence, as a real engine would.
                if asyncio.get_running_loop().time() >= next_send:
                    await socket.send_multipart(
                        [b"kv-events", seq.to_bytes(8, "big"), payload]
                    )
                    seq += 1
                    next_send = asyncio.get_running_loop().time() + 0.1
                scores = await router.get_overlap_scores(tokens, include_shared=False)
                if any(
                    row["worker_id"] == endpoint.connection_id()
                    and row["dp_rank"] == 0
                    and row["device_blocks"] == 3
                    for row in scores["workers"]
                ):
                    break
                assert (
                    asyncio.get_running_loop().time() < deadline
                ), f"Expected three matching DCP prefix blocks, got {scores}"
                await asyncio.sleep(0.01)
            assert scores["block_size"] == 32
            assert scores["num_blocks"] == 3
            assert config.cache_config.block_size == 16
        finally:
            publisher.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_hybrid_dcp_checkpoints_match_engine_hits(monkeypatch, runtime):
    """A linear-attention + MLA hybrid under DCP: the Mamba-kind groups keep a block
    DCP times smaller than the attention block. The router credits a prefix only up
    to a recurrent checkpoint that ends an attention block, which is what the engine
    can resume from."""
    from vllm.distributed.kv_events import KVEventBatch
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    try:
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
        )
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    except ImportError:
        pytest.skip("needs the vLLM 0.35 KV cache group API")

    monkeypatch.setenv("VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES", "1")
    monkeypatch.setattr(
        kv_cache_utils,
        "NONE_HASH",
        getattr(kv_cache_utils, "NONE_HASH", None),
        raising=False,
    )
    kv_cache_utils.init_none_hash(sha256)

    recurrent_block, dcp = 4, 4
    attention_block = recurrent_block * dcp
    groups = [
        KVCacheGroup(
            kv_cache_specs={
                f"kda{i}": MambaSpec(
                    block_size=recurrent_block, shapes=((8,),), dtypes=(torch.float16,)
                )
            },
            manager_config=MambaManager.config(enable_prefix_caching=True),
            block_size=recurrent_block,
        )
        for i in range(3)
    ]
    groups.append(
        KVCacheGroup(
            kv_cache_specs={
                "mla": AttentionSpec(
                    block_size=recurrent_block,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                    dcp_sharded=True,
                )
            },
            manager_config=FullAttentionManager.config(),
            block_size=recurrent_block,
            dcp_sharded=True,
        )
    )
    cache_config = KVCacheConfig(
        num_blocks=256, kv_cache_tensors=[], kv_cache_groups=groups
    )
    manager = KVCacheManager(
        cache_config,
        max_model_len=256,
        scheduler_block_size=attention_block,
        hash_block_size=recurrent_block,
        dcp_world_size=dcp,
        enable_kv_cache_events=True,
    )

    def request(request_id, tokens):
        return Request(
            request_id=request_id,
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=kv_cache_utils.get_request_block_hasher(
                recurrent_block, sha256
            ),
        )

    # (prompt, prefill chunk, credited tokens). One prefill of 40 tokens leaves its
    # only recurrent state inside the third attention block, so nothing is
    # resumable; chunks of 8 leave a state at every attention block end.
    cases = [
        (list(range(1, 41)), 40, 0),
        (list(range(1001, 1065)), 8, 64),
        (list(range(2001, 2049)), 48, 48),
    ]
    batches = []
    for index, (tokens, chunk, _) in enumerate(cases):
        req = request(f"hybrid-{index}", tokens)
        while req.num_computed_tokens < len(tokens):
            step = min(chunk, len(tokens) - req.num_computed_tokens)
            assert manager.allocate_slots(req, num_new_tokens=step) is not None
            req.num_computed_tokens += step
        batches.append(
            msgspec.msgpack.encode(
                KVEventBatch(ts=0.0, events=manager.take_events(), data_parallel_rank=0)
            )
        )
    probes = [tokens + list(range(9001, 9009)) for tokens, _, _ in cases]
    for probe, (_, _, credited) in zip(probes, cases, strict=True):
        _, engine_hit, _ = manager.get_computed_blocks(request("probe", probe))
        assert engine_hit == credited

    core = EngineCore.__new__(EngineCore)
    core.scheduler = SimpleNamespace(
        kv_cache_config=cache_config, kv_cache_manager=manager
    )
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(
            call_utility_async=AsyncMock(
                side_effect=lambda method: getattr(core, method)()
            )
        )
    )
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=recurrent_block,
            prefix_match_unit=None,
            enable_prefix_caching=True,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp, prefill_context_parallel_size=1
        ),
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={},
    )
    block_size = await configure_kv_event_block_size(engine, config)
    assert block_size == attention_block
    layout = recurrent_kv_layout(config, enabled=True)
    assert layout.recurrent_groups == [0, 1, 2]

    endpoint = runtime.endpoint("dcphybrid.worker.generate")
    await endpoint.register_endpoint_instance()
    runtime_config = ModelRuntimeConfig()
    runtime_config.kv_event_publishing_enabled = True
    runtime_config.set_engine_specific(
        "kv_cache_group_layout_v1", json.dumps(layout.runtime_metadata())
    )
    await register_model(
        ModelInput.Tensor,
        ModelType.TensorBased,
        endpoint,
        "cpu-dcp-hybrid",
        worker_type=WorkerType.Aggregated,
        runtime_config=runtime_config,
    )

    async def credited_tokens(router, probe):
        scores = await router.get_overlap_scores(probe, include_shared=False)
        rows = [
            row
            for row in scores["workers"]
            if row["worker_id"] == endpoint.connection_id() and row["dp_rank"] == 0
        ]
        return rows[0]["device_blocks"] * block_size if rows else 0

    with zmq.asyncio.Context() as context, context.socket(zmq.XPUB) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        publisher = KvEventPublisher(
            endpoint,
            kv_block_size=block_size,
            enable_local_indexer=True,
            zmq_endpoint=f"tcp://127.0.0.1:{port}",
            zmq_topic="kv-events",
            recurrent_groups=layout.recurrent_groups,
        )
        try:
            router = KvRouter(endpoint, block_size, KvRouterConfig(use_kv_events=True))
            assert await asyncio.wait_for(socket.recv(), timeout=5) == b"\x01kv-events"
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 10
            next_send = 0.0
            seq = 0
            while True:
                if loop.time() >= next_send:
                    for payload in batches:
                        await socket.send_multipart(
                            [b"kv-events", seq.to_bytes(8, "big"), payload]
                        )
                        seq += 1
                    next_send = loop.time() + 0.1
                # The last batch is applied after the earlier ones.
                if await credited_tokens(router, probes[-1]) == cases[-1][2]:
                    break
                assert (
                    loop.time() < deadline
                ), "the last prompt's checkpoint never arrived"
                await asyncio.sleep(0.01)
            for probe, (_, _, credited) in zip(probes, cases, strict=True):
                assert await credited_tokens(router, probe) == credited
        finally:
            publisher.shutdown()
