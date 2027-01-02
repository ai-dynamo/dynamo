# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import pathlib

import pytest

from dynamo._core import ModelDeploymentCard
from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime

pytestmark = [
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

SGLANG_WORKER_GROUP_ID_KEY = "sglang_worker_group_id"
ENDPOINT_PATH = "test.sglang.generate"


def _runtime() -> DistributedRuntime:
    return DistributedRuntime(asyncio.get_running_loop(), "file", "tcp")


@pytest.fixture
async def make_runtime(temp_file_store):
    """Create runtimes on demand and shut down every one created, even on error."""
    runtimes: list[DistributedRuntime] = []

    def make() -> DistributedRuntime:
        runtime = _runtime()
        runtimes.append(runtime)
        return runtime

    yield make
    for runtime in runtimes:
        runtime.shutdown()


async def _register_leader(
    runtime: DistributedRuntime, group_id, endpoint_path=ENDPOINT_PATH
):
    endpoint = runtime.endpoint(endpoint_path)
    await endpoint.register_endpoint_instance()

    runtime_config = ModelRuntimeConfig()
    runtime_config.data_parallel_size = 2
    runtime_config.set_engine_specific(
        SGLANG_WORKER_GROUP_ID_KEY,
        json.dumps(group_id),
    )
    await register_model(
        ModelInput.Tensor,
        ModelType.TensorBased,
        endpoint,
        "tensor",
        runtime_config=runtime_config,
        worker_type=WorkerType.Aggregated,
    )
    return endpoint.connection_id()


@pytest.mark.asyncio
async def test_wait_for_instance_by_runtime_data_resolves_current_snapshot(
    temp_file_store,
):
    leader = _runtime()
    resolver = _runtime()
    try:
        leader_id = await _register_leader(leader, "group-a")
        client = await resolver.endpoint(ENDPOINT_PATH).client()

        worker_id = await client.wait_for_instance_by_runtime_data(
            SGLANG_WORKER_GROUP_ID_KEY,
            "group-a",
            timeout_s=5.0,
        )

        assert worker_id == leader_id
    finally:
        leader.shutdown()
        resolver.shutdown()


@pytest.mark.asyncio
async def test_wait_for_instance_by_runtime_data_resolves_from_watch_event(
    temp_file_store,
):
    leader = _runtime()
    resolver = _runtime()
    try:
        client = await resolver.endpoint(ENDPOINT_PATH).client()
        wait_task = asyncio.ensure_future(
            client.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "group-a",
                timeout_s=5.0,
            )
        )
        await asyncio.sleep(0)

        leader_id = await _register_leader(leader, "group-a")

        assert await wait_task == leader_id
    finally:
        leader.shutdown()
        resolver.shutdown()


@pytest.mark.asyncio
async def test_wait_for_instance_by_runtime_data_times_out_without_match(
    temp_file_store,
):
    resolver = _runtime()
    try:
        client = await resolver.endpoint(ENDPOINT_PATH).client()

        with pytest.raises(TimeoutError, match="last_match_count=0"):
            await client.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "missing-group",
                timeout_s=0.1,
            )
    finally:
        resolver.shutdown()


@pytest.mark.asyncio
async def test_wait_for_instance_by_runtime_data_matches_only_json_strings(
    temp_file_store,
):
    leader = _runtime()
    resolver = _runtime()
    try:
        await _register_leader(leader, 123)
        client = await resolver.endpoint(ENDPOINT_PATH).client()

        with pytest.raises(TimeoutError, match="last_match_count=0"):
            await client.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "123",
                timeout_s=0.1,
            )
    finally:
        leader.shutdown()
        resolver.shutdown()


@pytest.mark.asyncio
async def test_wait_for_instance_by_runtime_data_links_two_multinode_groups(
    temp_file_store,
):
    leader_a = _runtime()
    leader_b = _runtime()
    nonleader_a = _runtime()
    nonleader_b = _runtime()
    try:
        client_a = await nonleader_a.endpoint(ENDPOINT_PATH).client()
        client_b = await nonleader_b.endpoint(ENDPOINT_PATH).client()
        wait_a = asyncio.ensure_future(
            client_a.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "group-a",
                timeout_s=5.0,
            )
        )
        wait_b = asyncio.ensure_future(
            client_b.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "group-b",
                timeout_s=5.0,
            )
        )
        await asyncio.sleep(0)

        leader_a_id = await _register_leader(leader_a, "group-a")
        leader_b_id = await _register_leader(leader_b, "group-b")

        assert await wait_a == leader_a_id
        assert await wait_b == leader_b_id
    finally:
        leader_a.shutdown()
        leader_b.shutdown()
        nonleader_a.shutdown()
        nonleader_b.shutdown()


@pytest.mark.asyncio
async def test_wait_for_instance_by_runtime_data_links_two_late_subscribers(
    temp_file_store,
):
    leader_a = _runtime()
    leader_b = _runtime()
    nonleader_a = _runtime()
    nonleader_b = _runtime()
    try:
        leader_a_id = await _register_leader(leader_a, "group-a")
        leader_b_id = await _register_leader(leader_b, "group-b")

        client_a = await nonleader_a.endpoint(ENDPOINT_PATH).client()
        client_b = await nonleader_b.endpoint(ENDPOINT_PATH).client()

        assert (
            await client_a.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "group-a",
                timeout_s=5.0,
            )
            == leader_a_id
        )
        assert (
            await client_b.wait_for_instance_by_runtime_data(
                SGLANG_WORKER_GROUP_ID_KEY,
                "group-b",
                timeout_s=5.0,
            )
            == leader_b_id
        )
    finally:
        leader_a.shutdown()
        leader_b.shutdown()
        nonleader_a.shutdown()
        nonleader_b.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_wait_for_instances_by_runtime_data_returns_all_sorted_matches(
    make_runtime,
):
    leader_a = make_runtime()
    leader_b = make_runtime()
    leader_other = make_runtime()
    resolver = make_runtime()
    leader_a_id = await _register_leader(leader_a, "group-a")
    leader_b_id = await _register_leader(leader_b, "group-a")
    await _register_leader(leader_other, "group-b")
    client = await resolver.endpoint(ENDPOINT_PATH).client()

    expected_ids = sorted([leader_a_id, leader_b_id])
    worker_ids = await client.wait_for_instances_by_runtime_data(
        SGLANG_WORKER_GROUP_ID_KEY,
        "group-a",
        2,
        timeout_s=5.0,
    )
    assert worker_ids == expected_ids

    # Each lookup starts a new watcher that sees the registered records one at
    # a time, so min_count=1 may return before the second match arrives.
    worker_ids = await client.wait_for_instances_by_runtime_data(
        SGLANG_WORKER_GROUP_ID_KEY,
        "group-a",
        1,
        timeout_s=5.0,
    )
    assert worker_ids
    assert worker_ids == sorted(worker_ids)
    assert set(worker_ids) <= set(expected_ids)


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_wait_for_instances_by_runtime_data_times_out_below_min_count(
    make_runtime,
):
    leader = make_runtime()
    resolver = make_runtime()
    await _register_leader(leader, "group-a")
    client = await resolver.endpoint(ENDPOINT_PATH).client()

    with pytest.raises(
        TimeoutError,
        match="Timed out waiting for 2 endpoint instances.*last_match_count=1",
    ):
        await client.wait_for_instances_by_runtime_data(
            SGLANG_WORKER_GROUP_ID_KEY,
            "group-a",
            2,
            timeout_s=1.0,
        )

    with pytest.raises(ValueError, match="min_count must be positive"):
        client.wait_for_instances_by_runtime_data(
            SGLANG_WORKER_GROUP_ID_KEY,
            "group-a",
            0,
        )


async def _next_matching(watch, predicate, timeout=5.0):
    """The next item from a runtime config watch that satisfies `predicate`."""

    async def scan():
        async for configs in watch:
            if predicate(configs):
                return configs
        raise AssertionError("the runtime config watch stopped")

    return await asyncio.wait_for(scan(), timeout)


@pytest.mark.parametrize(
    "value", ["group-a", 123, 1.5, True, [1, "a"], {"host": "h", "port": 1}, None]
)
def test_get_engine_specific_returns_the_stored_value(value):
    config = ModelRuntimeConfig()
    config.set_engine_specific(SGLANG_WORKER_GROUP_ID_KEY, json.dumps(value))

    result = config.get_engine_specific(SGLANG_WORKER_GROUP_ID_KEY)

    assert result == value
    assert type(result) is type(value)
    assert config.get_engine_specific("missing") is None


@pytest.mark.asyncio
async def test_watch_runtime_configs_keys_each_instance_config_by_instance_id(
    temp_file_store,
):
    leader_a = _runtime()
    leader_b = _runtime()
    other = _runtime()
    reader = _runtime()
    try:
        a_id = await _register_leader(leader_a, "group-a")
        b_id = await _register_leader(leader_b, "group-b")
        # A config on another endpoint of the same component is not listed.
        await _register_leader(other, "group-c", endpoint_path="test.sglang.other")
        client = await reader.endpoint(ENDPOINT_PATH).client()

        configs = await _next_matching(
            client.watch_runtime_configs(), lambda c: a_id in c and b_id in c
        )

        assert set(configs) == {a_id, b_id}
        assert all(
            isinstance(config, ModelRuntimeConfig) for config in configs.values()
        )
        assert all(config.data_parallel_size == 2 for config in configs.values())
        groups = {
            instance_id: config.get_engine_specific(SGLANG_WORKER_GROUP_ID_KEY)
            for instance_id, config in configs.items()
        }
        assert groups == {a_id: "group-a", b_id: "group-b"}
    finally:
        leader_a.shutdown()
        leader_b.shutdown()
        other.shutdown()
        reader.shutdown()


@pytest.mark.asyncio
async def test_watch_runtime_configs_waits_for_a_model(temp_file_store):
    worker = _runtime()
    reader = _runtime()
    try:
        await worker.endpoint(ENDPOINT_PATH).register_endpoint_instance()
        client = await reader.endpoint(ENDPOINT_PATH).client()
        # Nothing else holds the iterator: the pending anext keeps it running.
        first = asyncio.ensure_future(anext(client.watch_runtime_configs()))

        # An instance that serves the endpoint but has no model is not listed.
        await asyncio.sleep(0.3)
        assert not first.done()

        worker_id = await _register_leader(worker, "group-a")
        assert list(await asyncio.wait_for(first, 5.0)) == [worker_id]
    finally:
        worker.shutdown()
        reader.shutdown()


@pytest.mark.asyncio
async def test_watch_runtime_configs_reports_instance_that_leaves(temp_file_store):
    leader = _runtime()
    reader = _runtime()
    try:
        leader_id = await _register_leader(leader, "group-a")
        client = await reader.endpoint(ENDPOINT_PATH).client()
        watch = client.watch_runtime_configs()
        await _next_matching(watch, lambda c: list(c) == [leader_id])

        leader.shutdown()

        await _next_matching(watch, lambda c: c == {})
    finally:
        leader.shutdown()
        reader.shutdown()


@pytest.mark.asyncio
async def test_watch_runtime_configs_return_copies(temp_file_store):
    leader_a = _runtime()
    leader_b = _runtime()
    reader = _runtime()
    try:
        a_id = await _register_leader(leader_a, "group-a")
        client = await reader.endpoint(ENDPOINT_PATH).client()
        watch = client.watch_runtime_configs()
        first = await _next_matching(watch, lambda c: a_id in c)

        first[a_id].set_engine_specific(
            SGLANG_WORKER_GROUP_ID_KEY, json.dumps("changed")
        )
        b_id = await _register_leader(leader_b, "group-b")

        second = await _next_matching(watch, lambda c: b_id in c)
        assert second[a_id].get_engine_specific(SGLANG_WORKER_GROUP_ID_KEY) == (
            "group-a"
        )
    finally:
        leader_a.shutdown()
        leader_b.shutdown()
        reader.shutdown()


@pytest.mark.asyncio
async def test_watch_runtime_configs_stops_when_runtime_shuts_down(temp_file_store):
    leader = _runtime()
    reader = _runtime()
    try:
        leader_id = await _register_leader(leader, "group-a")
        client = await reader.endpoint(ENDPOINT_PATH).client()
        watch = client.watch_runtime_configs()
        await _next_matching(watch, lambda c: leader_id in c)

        reader.shutdown()

        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(watch), 5.0)
    finally:
        leader.shutdown()
        reader.shutdown()


# ---------------------------------------------------------------------------
# Cross-version compat: prefill registers the legacy ModelType.Prefill
# marker bit (dual-emit). register_model must accept it while still rejecting a
# genuine OpenAI surface on a prefill worker. These cases all raise during the
# synchronous validation prologue — before any model-card load — so the test is
# fully offline (no HF download).
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_prefill_dual_emit_model_type_validation(temp_file_store):
    rt = _runtime()
    try:
        ep = rt.endpoint("test.prefill.generate")
        await ep.register_endpoint_instance()

        prefill = dict(worker_type=WorkerType.Prefill, needs=[[WorkerType.Decode]])

        # REJECT: a prefill worker must not expose an OpenAI surface.
        with pytest.raises(ValueError, match="surface"):
            await register_model(ModelInput.Tokens, ModelType.Chat, ep, "m", **prefill)

        # REJECT: prefill receives pre-tokenized requests.
        with pytest.raises(ValueError, match="ModelInput"):
            await register_model(ModelInput.Text, ModelType.Prefill, ep, "m", **prefill)

        # REJECT: worker_type is required.
        with pytest.raises(ValueError, match="worker_type"):
            await register_model(ModelInput.Tokens, ModelType.Empty, ep, "m")

        # ACCEPT (dual-emit): worker_type=Prefill + ModelType.Prefill passes the
        # surface gate. Prove it WITHOUT loading a model card by tripping the
        # *later* non-empty-needs check: if the surface gate had rejected the
        # Prefill marker bit, the error would mention "surface", not "needs".
        with pytest.raises(ValueError, match="needs"):
            await register_model(
                ModelInput.Tokens,
                ModelType.Prefill,
                ep,
                "m",
                worker_type=WorkerType.Prefill,
                needs=[],
            )

        # ACCEPT: the surface-less Empty form is still allowed for prefill too.
        with pytest.raises(ValueError, match="needs"):
            await register_model(
                ModelInput.Tokens,
                ModelType.Empty,
                ep,
                "m",
                worker_type=WorkerType.Prefill,
                needs=[],
            )
    finally:
        rt.shutdown()


@pytest.mark.asyncio
async def test_lora_registration_persists_base_and_lora_model_cards(temp_file_store):
    rt = _runtime()
    try:
        ep = rt.endpoint("test.ns.generate")
        await ep.register_endpoint_instance()

        await register_model(
            ModelInput.Tensor,
            ModelType.TensorBased,
            ep,
            "base-model",
            worker_type=WorkerType.Aggregated,
        )
        await register_model(
            ModelInput.Tensor,
            ModelType.TensorBased,
            ep,
            "base-model",
            worker_type=WorkerType.Aggregated,
            lora_name="adapterA",
            base_model_path="base-model",
        )

        model_card_files = sorted(pathlib.Path(temp_file_store).glob("v1/mdc/**/*"))
        model_card_json = [
            json.loads(path.read_text()) for path in model_card_files if path.is_file()
        ]

        base_cards = [
            card
            for card in model_card_json
            if card["card_json"]["display_name"] == "base-model"
        ]
        lora_cards = [
            card
            for card in model_card_json
            if card["card_json"]["display_name"] == "adapterA"
        ]

        assert len(base_cards) == 1
        assert len(lora_cards) == 1

        # Base card may omit source_path when it equals display_name/model_name
        # to preserve legacy MDC checksums.
        assert base_cards[0]["card_json"].get("source_path") in (None, "base-model")

        assert lora_cards[0]["card_json"]["source_path"] == "base-model"
        assert lora_cards[0]["card_json"]["lora"] == {"name": "adapterA"}
        # model_suffix is the slugified LoRA name
        assert lora_cards[0]["model_suffix"] == "adaptera"
    finally:
        rt.shutdown()


@pytest.mark.asyncio
async def test_tensor_registration_preserves_distinct_source_path(temp_file_store):
    rt = _runtime()
    try:
        ep = rt.endpoint("test.tensor_source_path.generate")
        await ep.register_endpoint_instance()

        await register_model(
            ModelInput.Tensor,
            ModelType.TensorBased,
            ep,
            "/models/base",
            model_name="served-name",
            worker_type=WorkerType.Aggregated,
        )

        model_card_files = sorted(pathlib.Path(temp_file_store).glob("v1/mdc/**/*"))
        model_card_json = [
            json.loads(path.read_text()) for path in model_card_files if path.is_file()
        ]

        matching_cards = [
            card
            for card in model_card_json
            if card["card_json"]["display_name"] == "served-name"
        ]

        assert len(matching_cards) == 1
        assert matching_cards[0]["card_json"]["source_path"] == "/models/base"
        assert "lora" not in matching_cards[0]["card_json"]
    finally:
        rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    ("model_type", "card_type", "skip_assets"),
    [(ModelType.Audios, "Audios", True), (ModelType.Actions, "Actions", False)],
)
async def test_external_registration_skips_model_assets(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    model_type: ModelType,
    card_type: str,
    skip_assets: bool,
):
    monkeypatch.setenv("DYN_FILE_KV", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    rt = _runtime()
    try:
        ep = rt.endpoint("test.external.generate")
        await ep.register_endpoint_instance()

        model_name = "external/proxy"
        await register_model(
            ModelInput.Text,
            model_type,
            ep,
            model_name,
            worker_type=WorkerType.Aggregated,
            model_aliases=["proxy-alias"],
            skip_model_assets=skip_assets,
        )

        model_card_files = tmp_path.glob("v1/mdc/**/*")
        cards = [
            json.loads(path.read_text()) for path in model_card_files if path.is_file()
        ]
        assert len(cards) == 1
        card = cards[0]["card_json"]
        assert card["display_name"] == model_name
        assert card["model_type"] == card_type
        assert card["model_info"] is None
        assert card["aliases"] == ["proxy-alias"]
    finally:
        rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_action_registration_rejects_token_input(temp_file_store):
    rt = _runtime()
    try:
        with pytest.raises(ValueError, match=r"Actions requires ModelInput\.Text"):
            await register_model(
                ModelInput.Tokens,
                ModelType.Chat | ModelType.Actions,
                rt.endpoint("test.policy.generate"),
                "policy",
                worker_type=WorkerType.Aggregated,
            )
    finally:
        rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_audio_registration_preserves_builder_metadata_and_checksum(
    temp_file_store, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        json.dumps({"model_type": "test_audio", "max_position_embeddings": 2048})
    )
    rt = _runtime()
    try:
        for component, model_type in (
            ("audio", ModelType.Audios),
            ("full_builder", ModelType.Chat),
        ):
            ep = rt.endpoint(f"test.{component}.generate")
            await ep.register_endpoint_instance()
            await register_model(
                ModelInput.Text,
                model_type,
                ep,
                str(model_path),
                model_name="tts",
                model_aliases=["tts-alias"],
                worker_type=WorkerType.Aggregated,
                self_host_metadata=False,
            )

        cards = [
            json.loads(path.read_text())["card_json"]
            for path in pathlib.Path(temp_file_store).glob("v1/mdc/**/*")
            if path.is_file()
        ]
        assert len(cards) == 2
        audio = next(card for card in cards if card["model_type"] == "Audios")
        full_builder = next(card for card in cards if card["model_type"] == "Chat")
        assert audio["model_info"] is not None
        assert audio["architectural_max_context_length"] == 2048
        assert "context_length" not in audio
        assert audio["kv_cache_block_size"] == 16
        assert audio["aliases"] == ["tts-alias"]

        # Chat still uses the original builder path. Normalize only the surface;
        # all metadata and the native checksum-derived directory must match.
        full_builder["model_type"] = "Audios"
        assert audio == full_builder
        assert ModelDeploymentCard.from_json_str(json.dumps(audio)).local_dir() == (
            ModelDeploymentCard.from_json_str(json.dumps(full_builder)).local_dir()
        )
    finally:
        rt.shutdown()
