# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OmniStageRouter."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dynamo.common.protocols.image_protocol import NvCreateImageRequest
from dynamo.common.utils.output_modalities import RequestType
from dynamo.llm.exceptions import InvalidArgument

try:
    from dynamo.vllm.omni import stage_router
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
]


class _Chunk:
    def __init__(self, payload):
        self._payload = payload

    def data(self):
        return self._payload


class _StageClient:
    def __init__(self, handler):
        self._handler = handler

    async def round_robin(self, request):
        async def _gen():
            payload = await self._handler(request)
            yield _Chunk(payload)

        return _gen()


def _make_stage_cfg(stage_id: int):
    return SimpleNamespace(
        stage_id=stage_id,
        engine_args=SimpleNamespace(model_stage=f"stage{stage_id}"),
    )


def _make_router(stage_configs, stage_clients, formatter=None, output_modalities=None):
    router = stage_router.OmniStageRouter.__new__(stage_router.OmniStageRouter)
    router.config = SimpleNamespace(
        output_modalities=output_modalities,
        model="test-model",
        served_model_name=None,
    )
    router.stage_configs = stage_configs
    router.stage_clients = stage_clients
    router._formatter = formatter or AsyncMock()
    return router


def _patched_generate(router, request, request_id="req-1", request_type="chat"):
    return (
        patch(
            "dynamo.vllm.omni.stage_router.parse_request_type",
            return_value=(None, request_type),
        ),
        patch("dynamo.vllm.omni.stage_router.uuid.uuid4", return_value=request_id),
    )


def test_router_loads_stage_configs_from_model_deploy_config():
    config = SimpleNamespace(
        model="zai-org/GLM-Image",
        served_model_name=None,
        media_output_fs_url=None,
        media_output_http_url=None,
        default_video_fps=16,
        image_png_compression_level=0,
    )
    stage_configs = [_make_stage_cfg(0)]

    with (
        patch(
            "dynamo.vllm.omni.stage_router.resolve_stage_configs",
            return_value=("/deploy/glm_image.yaml", stage_configs),
        ) as resolve_stage_configs,
        patch("dynamo.vllm.omni.stage_router.OutputFormatter") as output_formatter,
    ):
        router = stage_router.OmniStageRouter(config, "/deploy/glm_image.yaml")

    resolve_stage_configs.assert_called_once_with(
        config.model,
        trust_remote_code=False,
        deploy_config_path="/deploy/glm_image.yaml",
    )
    output_formatter.assert_called_once_with(
        model_name=config.model,
        media_fs=None,
        media_http_url=None,
        default_fps=16,
        image_png_compression_level=0,
    )
    assert router.stage_configs == stage_configs


@pytest.mark.asyncio
@pytest.mark.parametrize("output_modalities", [["image"], ["IMAGE"], []])
async def test_stage_router_advertises_no_image_edits(output_modalities):
    """Stage-router discovery must reject edits, including fallback image output."""
    config = SimpleNamespace(
        namespace="test",
        component="router",
        endpoint="generate",
        model="test-model",
        served_model_name="served-model",
        output_modalities=output_modalities,
        stage_configs_path="stages.yaml",
    )
    router = _make_router([_make_stage_cfg(0)], {})
    generate_endpoint = SimpleNamespace(serve_endpoint=AsyncMock())
    stage_client = SimpleNamespace(wait_for_instances=AsyncMock())
    stage_endpoint = SimpleNamespace(client=AsyncMock(return_value=stage_client))
    runtime = MagicMock()
    runtime.endpoint.side_effect = [generate_endpoint, stage_endpoint]
    shutdown_endpoints = []

    with (
        patch.object(stage_router, "OmniStageRouter", return_value=router),
        patch.object(stage_router, "setup_metrics_collection"),
        patch.object(
            stage_router, "register_model", new_callable=AsyncMock
        ) as register,
        patch.object(stage_router, "register_model_taint_route"),
    ):
        await stage_router.init_omni_stage_router(runtime, config, shutdown_endpoints)

    register.assert_awaited_once()
    assert register.call_args.kwargs["user_data"] == {
        "image_edits": {"schema_version": 1, "max_input_images": 0}
    }
    assert shutdown_endpoints == [generate_endpoint]
    generate_endpoint.serve_endpoint.assert_awaited_once()


# ── issue-004: opaque router ──────────────────────────────


@pytest.mark.asyncio
async def test_generate_passes_stage_connector_refs_opaquely():
    """Router must pass stage_connector_refs from stage output to next stage unchanged."""
    stage1_received = {}

    async def stage0_handler(request):
        return {
            "original_prompt": {"prompt": "hi"},
            "stage_connector_refs": {"0": {"shm_name": "abc", "size": 42}},
            "finished": True,
        }

    async def stage1_handler(request):
        stage1_received.update(request)
        return {"shm_meta": {"x": 1}, "finished": True}

    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = {"finished": True}
    router = _make_router(
        stage_configs=[_make_stage_cfg(0), _make_stage_cfg(1)],
        stage_clients={
            "stage0": _StageClient(stage0_handler),
            "stage1": _StageClient(stage1_handler),
        },
        formatter=mock_formatter,
    )

    p1, p2 = _patched_generate(router, {"prompt": "x"})
    with p1, p2:
        with patch.object(
            stage_router, "shm_deserialize", return_value=SimpleNamespace()
        ):
            [c async for c in router.generate({"prompt": "x"}, None)]

    # Router must forward stage_connector_refs and original_prompt verbatim — never inspect them.
    assert stage1_received["stage_connector_refs"] == {
        "0": {"shm_name": "abc", "size": 42}
    }
    assert stage1_received["original_prompt"] == {"prompt": "hi"}
    assert stage1_received["request_id"] == "req-1"
    # 'finished' must be stripped — it is a router signal, not a stage protocol field.
    assert "finished" not in stage1_received


@pytest.mark.asyncio
async def test_generate_concurrent_requests_have_independent_connector_refs():
    """Concurrent requests must carry independent stage_connector_refs (no cross-leakage)."""
    stage1_refs_by_request: dict = {}
    event = asyncio.Event()

    async def stage0_handler(request):
        rid = request["request_id"]
        return {
            "original_prompt": {"prompt": "x"},
            "stage_connector_refs": {"0": f"ref-for-{rid}"},
            "finished": True,
        }

    async def stage1_handler(request):
        rid = request["request_id"]
        if rid == "req-A":
            await event.wait()
        else:
            event.set()
        stage1_refs_by_request[rid] = request.get("stage_connector_refs")
        return {"shm_meta": {"x": 1}, "finished": True}

    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = {"finished": True}
    router = _make_router(
        stage_configs=[_make_stage_cfg(0), _make_stage_cfg(1)],
        stage_clients={
            "stage0": _StageClient(stage0_handler),
            "stage1": _StageClient(stage1_handler),
        },
        formatter=mock_formatter,
    )

    async def run_one(request_id):
        with patch(
            "dynamo.vllm.omni.stage_router.parse_request_type",
            return_value=(None, "chat"),
        ):
            with patch(
                "dynamo.vllm.omni.stage_router.uuid.uuid4", return_value=request_id
            ):
                with patch.object(
                    stage_router, "shm_deserialize", return_value=SimpleNamespace()
                ):
                    return [c async for c in router.generate({"prompt": "x"}, None)]

    await asyncio.gather(run_one("req-A"), run_one("req-B"))

    assert stage1_refs_by_request["req-A"] == {"0": "ref-for-req-A"}
    assert stage1_refs_by_request["req-B"] == {"0": "ref-for-req-B"}


@pytest.mark.asyncio
async def test_generate_stage_error_stops_pipeline():
    """Error from any stage must immediately stop the pipeline; later stages must not run."""
    stage1_called = False

    async def stage0_handler(request):
        return {"error": "thinker exploded", "finished": True}

    async def stage1_handler(request):
        nonlocal stage1_called
        stage1_called = True
        return {"shm_meta": {"x": 1}, "finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0), _make_stage_cfg(1)],
        stage_clients={
            "stage0": _StageClient(stage0_handler),
            "stage1": _StageClient(stage1_handler),
        },
    )

    p1, p2 = _patched_generate(router, {"prompt": "x"})
    with p1, p2:
        chunks = [c async for c in router.generate({"prompt": "x"}, None)]

    assert chunks == [{"error": "thinker exploded", "finished": True}]
    assert not stage1_called


# ── existing tests (formatting + error paths) ────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "nvext, expected_steps",
    [(None, {}), ({"num_inference_steps": 4}, {"num_inference_steps": 4})],
)
async def test_generate_delegates_formatting_to_output_formatter(nvext, expected_steps):
    """Final stage output should be deserialized and passed to OutputFormatter."""
    fake_result = SimpleNamespace(final_output_type="image")
    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = {"data": [{"b64_json": "abc"}]}

    async def stage0_handler(request):
        return {"shm_meta": {"some": "meta"}, "finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _StageClient(stage0_handler)},
        formatter=mock_formatter,
    )

    request = {
        "prompt": "x",
        "response_format": "b64_json",
        "output_format": "JPEG",
        "nvext": nvext,
    }
    with patch.object(stage_router, "shm_deserialize", return_value=fake_result):
        with patch(
            "dynamo.vllm.omni.stage_router.parse_request_type",
            return_value=(
                NvCreateImageRequest(**request),
                RequestType.IMAGE_GENERATION,
            ),
        ):
            with patch(
                "dynamo.vllm.omni.stage_router.uuid.uuid4", return_value="req-fmt"
            ):
                chunks = [c async for c in router.generate(request, context=None)]

    assert chunks == [{"data": [{"b64_json": "abc"}]}]
    mock_formatter.format.assert_awaited_once_with(
        fake_result,
        "req-fmt",
        request_type=RequestType.IMAGE_GENERATION,
        response_format="b64_json",
        output_format="jpeg",
        **expected_steps,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("enum_values", [("ok",), ()], ids=["valid", "invalid"])
async def test_json_schema_without_stage_metadata_rejected_before_stage_dispatch(
    streaming, enum_values
):
    client = SimpleNamespace(round_robin=AsyncMock())
    router = _make_router(
        [_make_stage_cfg(0)], {"stage0": client}, output_modalities=["text"]
    )
    request = {
        "messages": [{"role": "user", "content": "Respond with JSON"}],
        "stream": streaming,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "string", "enum": list(enum_values)},
            },
        },
    }

    with pytest.raises(InvalidArgument) as caught:
        _ = [chunk async for chunk in router.generate(request, context=None)]

    assert str(caught.value) == (
        "response_format.type=json_schema is not supported by this "
        "Dynamo vLLM-Omni configuration"
    )
    client.round_robin.assert_not_awaited()
    router._formatter.format.assert_not_awaited()


def _text_stage_cfg(stage_id=0, **overrides):
    config = _make_stage_cfg(stage_id)
    config.stage_type = "llm"
    config.is_comprehension = True
    config.final_output = True
    config.final_output_type = "text"
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "output_modalities",
    [
        ("text", "audio"),
        ("audio", "text"),
        ("text", "image"),
        ("image", "text"),
        ("text", "video"),
        ("video", "text"),
    ],
    ids=lambda modes: "-".join(modes),
)
async def test_json_schema_forwarded_raw_to_supported_single_text_stage(
    streaming, output_modalities
):
    received = []

    async def stage0_handler(request):
        received.append(request)
        return {"shm_meta": {"name": "result"}, "finished": True}

    modalities = list(output_modalities)
    router = _make_router(
        [_text_stage_cfg()],
        {"stage0": _StageClient(stage0_handler)},
        output_modalities=modalities,
    )

    async def format_output(_output, _request_id, request_type, _context, **_kwargs):
        assert request_type == RequestType.CHAT_COMPLETION
        yield {"choices": [{"delta": {"content": "ok"}}]}

    router._format_output = format_output
    request = {
        "messages": [{"role": "user", "content": "Respond with JSON"}],
        "stream": streaming,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "string", "enum": ["ok"]},
            },
        },
    }

    chunks = [chunk async for chunk in router.generate(request, context=None)]

    assert chunks == [{"choices": [{"delta": {"content": "ok"}}]}]
    assert len(received) == 1
    assert received[0]["response_format"] == request["response_format"]
    assert "sampling_params_list" not in received[0]
    assert router.config.output_modalities is modalities
    assert modalities == list(output_modalities)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "topology", ["text-then-audio", "later-text", "ambiguous-text"]
)
async def test_json_schema_rejects_unsupported_staged_topology(topology, streaming):
    text = _text_stage_cfg()
    other = _text_stage_cfg(1, is_comprehension=False, final_output_type="audio")
    if topology == "later-text":
        text, other = (
            _text_stage_cfg(0, is_comprehension=False, final_output=False),
            _text_stage_cfg(1),
        )
    elif topology == "ambiguous-text":
        other = _text_stage_cfg(1)
    clients = {
        "stage0": SimpleNamespace(round_robin=AsyncMock()),
        "stage1": SimpleNamespace(round_robin=AsyncMock()),
    }
    router = _make_router([text, other], clients, output_modalities=["text"])
    request = {
        "messages": [{"role": "user", "content": "Respond with JSON"}],
        "stream": streaming,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "string"}},
        },
    }

    with pytest.raises(InvalidArgument, match="not supported"):
        _ = [chunk async for chunk in router.generate(request, context=None)]

    for client in clients.values():
        client.round_robin.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_image_output_format_is_rejected_before_stage_call():
    stage_called = False

    async def stage0_handler(request):
        nonlocal stage_called
        stage_called = True
        return {"shm_meta": {"x": 1}, "finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _StageClient(stage0_handler)},
        output_modalities=["image"],
    )
    request = {"prompt": "x", "output_format": "gif"}

    with pytest.raises(InvalidArgument, match="Unsupported output_format"):
        [chunk async for chunk in router.generate(request, context=None)]

    assert not stage_called


@pytest.mark.asyncio
@pytest.mark.parametrize("modality", ["image", "IMAGE"])
@pytest.mark.parametrize(
    "reference",
    [
        "https://example.com/image.png?signature=private",
        "data:image/png;base64,aW1hZ2U=",
        ["https://example.com/image.png"],
        ["https://example.com/first.png", "https://example.com/second.png"],
    ],
    ids=["url", "data-url", "singleton-array", "multiple-images"],
)
async def test_stage_router_rejects_edit_references_before_dispatch(
    modality, reference
):
    """Older frontends must not let image edits reach stages that ignore references."""
    client = SimpleNamespace(round_robin=AsyncMock())
    router = _make_router(
        [_make_stage_cfg(0)], {"stage0": client}, output_modalities=[modality]
    )
    with pytest.raises(InvalidArgument) as error:
        async for _ in router.generate(
            {"prompt": "edit", "input_reference": reference}, context=None
        ):
            pytest.fail("Unsupported image edits must not yield a generation result")

    assert str(error.value) == "Image edits are not supported by the Omni stage router"
    client.round_robin.assert_not_awaited()
    router._formatter.format.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_yields_error_when_no_shm_meta():
    """When final stage returns no shm_meta, generate yields an error."""

    async def stage0_handler(request):
        return {"finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _StageClient(stage0_handler)},
    )

    with patch(
        "dynamo.vllm.omni.stage_router.parse_request_type",
        return_value=(None, "chat"),
    ):
        with patch("dynamo.vllm.omni.stage_router.uuid.uuid4", return_value="r"):
            chunks = [c async for c in router.generate({"prompt": "x"}, context=None)]

    assert chunks == [{"error": "No SHM output from final stage", "finished": True}]


# ── issue-007: router forwards raw request to stage 0 ────────────


@pytest.mark.asyncio
async def test_generate_forwards_raw_request_to_stage0():
    """Stage 0 must receive the raw request fields + request_id (no router parsing)."""
    stage0_received = {}

    async def stage0_handler(request):
        stage0_received.update(request)
        return {"shm_meta": {"x": 1}, "finished": True}

    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = {"finished": True}
    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _StageClient(stage0_handler)},
        formatter=mock_formatter,
    )

    request = {
        "prompt": "a dog",
        "size": "832x480",
        "nvext": {"num_inference_steps": 30},
    }
    with patch(
        "dynamo.vllm.omni.stage_router.parse_request_type",
        return_value=(None, "video_generation"),
    ):
        with patch("dynamo.vllm.omni.stage_router.uuid.uuid4", return_value="req-raw"):
            with patch.object(
                stage_router, "shm_deserialize", return_value=SimpleNamespace()
            ):
                [c async for c in router.generate(request, None)]

    assert stage0_received["request_id"] == "req-raw"
    assert stage0_received["prompt"] == "a dog"
    assert stage0_received["size"] == "832x480"
    assert stage0_received["nvext"] == {"num_inference_steps": 30}


# ── Context normalization: audio data_source vs non-audio ─────────────────


class TestStageRouterContextNormalization:
    """generate() normalizes audio data_source/response_format before calling formatter."""

    def _make_router_with_formatter(self, mock_formatter):
        """One-stage router with a controllable formatter."""
        return _make_router(
            stage_configs=[_make_stage_cfg(0)],
            stage_clients={},  # overridden per test
            formatter=mock_formatter,
        )

    @pytest.mark.asyncio
    async def test_audio_request_maps_data_source_to_response_format(self):
        """data_source present: formatter sees response_format=data_source, output_format=response_format."""
        formatter_calls: list = []

        async def fake_format(result, req_id, *, request_type, **ctx):
            formatter_calls.append(ctx)
            return {"finished": True}

        mock_formatter = MagicMock()
        mock_formatter.format = fake_format

        async def stage0_handler(request):
            return {"shm_meta": {"x": 1}, "finished": True}

        router = _make_router(
            stage_configs=[_make_stage_cfg(0)],
            stage_clients={"stage0": _StageClient(stage0_handler)},
            formatter=mock_formatter,
            output_modalities=["audio"],
        )

        request = {"prompt": "hi", "data_source": "url", "response_format": "mp3"}
        p1, p2 = _patched_generate(
            router, request, request_type=RequestType.AUDIO_GENERATION
        )
        with p1, p2:
            with patch.object(
                stage_router, "shm_deserialize", return_value=SimpleNamespace()
            ):
                [c async for c in router.generate(request, None)]

        assert len(formatter_calls) == 1
        ctx = formatter_calls[0]
        assert ctx["response_format"] == "url"  # data_source
        assert ctx["output_format"] == "mp3"  # response_format (codec)

    @pytest.mark.asyncio
    async def test_audio_request_b64_json_maps_correctly(self):
        formatter_calls: list = []

        async def fake_format(result, req_id, *, request_type, **ctx):
            formatter_calls.append(ctx)
            return {"finished": True}

        mock_formatter = MagicMock()
        mock_formatter.format = fake_format

        async def stage0_handler(request):
            return {"shm_meta": {"x": 1}, "finished": True}

        router = _make_router(
            stage_configs=[_make_stage_cfg(0)],
            stage_clients={"stage0": _StageClient(stage0_handler)},
            formatter=mock_formatter,
            output_modalities=["audio"],
        )

        request = {"prompt": "hi", "data_source": "b64_json", "response_format": "opus"}
        p1, p2 = _patched_generate(
            router, request, request_type=RequestType.AUDIO_GENERATION
        )
        with p1, p2:
            with patch.object(
                stage_router, "shm_deserialize", return_value=SimpleNamespace()
            ):
                [c async for c in router.generate(request, None)]

        ctx = formatter_calls[0]
        assert ctx["response_format"] == "b64_json"
        assert ctx["output_format"] == "opus"

    @pytest.mark.asyncio
    async def test_non_audio_request_passes_through_unchanged(self):
        """No data_source: response_format and output_format passed as-is."""
        formatter_calls: list = []

        async def fake_format(result, req_id, *, request_type, **ctx):
            formatter_calls.append(ctx)
            return {"finished": True}

        mock_formatter = MagicMock()
        mock_formatter.format = fake_format

        async def stage0_handler(request):
            return {"shm_meta": {"x": 1}, "finished": True}

        router = _make_router(
            stage_configs=[_make_stage_cfg(0)],
            stage_clients={"stage0": _StageClient(stage0_handler)},
            formatter=mock_formatter,
        )

        request = {"prompt": "cat", "response_format": "url", "output_format": "mp4"}
        p1, p2 = _patched_generate(router, request)
        with p1, p2:
            with patch.object(
                stage_router, "shm_deserialize", return_value=SimpleNamespace()
            ):
                [c async for c in router.generate(request, None)]

        ctx = formatter_calls[0]
        assert ctx["response_format"] == "url"
        assert ctx["output_format"] == "mp4"

    @pytest.mark.asyncio
    async def test_no_format_fields_omitted_from_context(self):
        """Fields not present in request are not forwarded to formatter."""
        formatter_calls: list = []

        async def fake_format(result, req_id, *, request_type, **ctx):
            formatter_calls.append(ctx)
            return {"finished": True}

        mock_formatter = MagicMock()
        mock_formatter.format = fake_format

        async def stage0_handler(request):
            return {"shm_meta": {"x": 1}, "finished": True}

        router = _make_router(
            stage_configs=[_make_stage_cfg(0)],
            stage_clients={"stage0": _StageClient(stage0_handler)},
            formatter=mock_formatter,
        )

        request = {"prompt": "cat"}
        p1, p2 = _patched_generate(router, request)
        with p1, p2:
            with patch.object(
                stage_router, "shm_deserialize", return_value=SimpleNamespace()
            ):
                [c async for c in router.generate(request, None)]

        ctx = formatter_calls[0]
        assert "response_format" not in ctx
        assert "output_format" not in ctx


@pytest.mark.asyncio
async def test_format_output_uses_connector_deserialized_object_directly():
    """Connector path should pass deserialized object straight to formatter."""
    formatted = {"finished": True}
    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = formatted

    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={},
        formatter=mock_formatter,
    )
    final_obj = SimpleNamespace(final_output_type="text", outputs=[])
    connector = MagicMock()
    connector.get.return_value = (final_obj, 10)
    router.connectors = {stage_router._connector_key(0, "router"): connector}

    stage_output = SimpleNamespace(
        stage_connector_refs={"0": {"rdma": "meta"}},
        shm_meta=None,
    )

    chunks = [
        c
        async for c in router._format_output(
            stage_output,
            request_id="req-connector",
            request_type=RequestType.CHAT_COMPLETION,
            ctx={},
            final_stage_id=0,
        )
    ]

    assert chunks == [formatted]
    connector.get.assert_called_once_with(
        "0", "router", "req-connector", metadata={"rdma": "meta"}
    )
    mock_formatter.format.assert_awaited_once_with(
        final_obj,
        "req-connector",
        request_type=RequestType.CHAT_COMPLETION,
    )


@pytest.mark.asyncio
async def test_format_output_restores_completion_attrs_from_engine_inputs_wrapper():
    """Connector payload wrapper is restored before formatting."""
    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = {"finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={},
        formatter=mock_formatter,
    )
    completion = SimpleNamespace(token_ids=[1, 2, 3])
    wrapped = {
        "engine_inputs": SimpleNamespace(
            outputs=[completion], final_output_type="text"
        ),
        "_dynamo_completion_output_attrs": [
            {
                "cumulative_token_ids": [1, 2, 3],
                "multimodal_output": {"hidden": True},
            }
        ],
    }
    connector = MagicMock()
    connector.get.return_value = (wrapped, 32)
    router.connectors = {stage_router._connector_key(0, "router"): connector}

    stage_output = SimpleNamespace(
        stage_connector_refs={"0": {"rdma": "meta"}},
        shm_meta=None,
    )
    _ = [
        c
        async for c in router._format_output(
            stage_output,
            request_id="req-wrap",
            request_type=RequestType.CHAT_COMPLETION,
            ctx={},
            final_stage_id=0,
        )
    ]

    restored = wrapped["engine_inputs"].outputs[0]
    assert restored.cumulative_token_ids == [1, 2, 3]
    assert restored.multimodal_output == {"hidden": True}


# ── CMAF streaming ───────────────────────────────────────────


def _cmaf_router(formatter):
    """A one-stage router whose final stage reports an SHM payload."""

    async def stage0_handler(request):
        return {"shm_meta": {"some": "meta"}, "finished": True}

    return _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _StageClient(stage0_handler)},
        formatter=formatter,
    )


async def _router_chunks(router, request, result):
    """Run ``router.generate`` for a video request whose final output is ``result``."""
    with patch.object(stage_router, "shm_deserialize", return_value=result):
        with patch(
            "dynamo.vllm.omni.stage_router.parse_request_type",
            return_value=(None, RequestType.VIDEO_GENERATION),
        ):
            with patch("dynamo.vllm.omni.stage_router.uuid.uuid4", return_value="r"):
                return [c async for c in router.generate(request, context=None)]


@pytest.mark.asyncio
async def test_cmaf_route_flag_streams_the_final_output(fake_cmaf_encoder):
    """The frontend's CMAF route flag switches the router to the CMAF stream."""
    import numpy as np

    from dynamo.vllm.omni.output_formatter import OutputFormatter

    result = SimpleNamespace(
        final_output_type="video",
        images=[np.zeros((20, 8, 8, 3), dtype=np.float32)],
        multimodal_output={"fps": 24},
    )
    router = _cmaf_router(OutputFormatter(model_name="test-model"))
    request = {"prompt": "x", "nvext": {"fps": 16}, "extra_args": {"cmaf_stream": True}}

    chunks = await _router_chunks(router, request, result)

    assert [chunk["cmaf"] for chunk in chunks] == [
        "cmaf:metadata",
        "cmaf:init",
        "cmaf:segment:1",
        "cmaf:segment:2",
        "cmaf:segment:3",
    ]
    # The generated frame rate wins over the request's, as on the batch path.
    assert fake_cmaf_encoder.enc.fps == 24
    assert fake_cmaf_encoder.enc.closed
    assert fake_cmaf_encoder.ready_checks == 1


@pytest.mark.asyncio
async def test_a_router_that_cannot_encode_refuses_before_any_stage_runs(
    fake_cmaf_encoder, caplog
):
    """The ffmpeg binary and the segment length are checked before the stages.

    The router encodes the stream, so it is the process that can tell. The
    client is told which request failed; the path stays in the log.
    """
    from dynamo.vllm.omni.output_formatter import OutputFormatter

    private = "'/opt/private/ffmpeg' (from DYN_FFMPEG_PATH) is not an executable file"
    fake_cmaf_encoder.ready_error = RuntimeError(
        f"CMAF streaming needs an ffmpeg binary, but {private}."
    )
    stage_calls = []

    async def stage0_handler(request):
        stage_calls.append(request)
        return {"shm_meta": {"some": "meta"}, "finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _StageClient(stage0_handler)},
        formatter=OutputFormatter(model_name="test-model"),
    )

    with caplog.at_level(logging.ERROR, logger=stage_router.logger.name):
        chunks = await _router_chunks(
            router, {"prompt": "x", "extra_args": {"cmaf_stream": True}}, None
        )

    assert stage_calls == [], "a stage generated a clip that cannot be streamed"
    assert len(chunks) == 1
    assert chunks[0]["status"] == "failed"
    assert chunks[0]["error"] == "CMAF video stream failed (request r)"
    assert "/opt/private" not in repr(chunks)
    assert "CMAF request r refused before generation" in caplog.text
    assert private in caplog.text
    assert fake_cmaf_encoder.built == 0


@pytest.mark.asyncio
async def test_nothing_a_client_sends_selects_cmaf_in_the_router():
    """Without the route flag the router answers with the ordinary response."""
    mock_formatter = AsyncMock()
    mock_formatter.format.return_value = {"data": [{"url": "http://x/v.mp4"}]}
    router = _cmaf_router(mock_formatter)
    request = {
        "prompt": "x",
        "nvext": {"annotations": ["cmaf", "cmaf_stream"]},
        "extra_args": {"media_passthrough": {"cmaf_stream": True}},
    }

    chunks = await _router_chunks(
        router, request, SimpleNamespace(final_output_type="video")
    )

    assert chunks == [{"data": [{"url": "http://x/v.mp4"}]}]
    mock_formatter.format.assert_awaited_once()
    mock_formatter.stream_cmaf.assert_not_called()


@pytest.mark.asyncio
async def test_cmaf_failure_becomes_a_failed_response_not_a_bare_end(
    fake_cmaf_encoder, caplog
):
    """A failure after frames went out still ends the stream with an error.

    The error the client gets names the request and nothing else: the
    encoder's own text, which can quote ffmpeg's stderr, stays in the log.
    """
    import numpy as np

    from dynamo.vllm.omni.output_formatter import OutputFormatter

    private = "PRIVATE-SENTINEL /srv/models/secret.bin: Permission denied"

    class _Failing(fake_cmaf_encoder.cls):
        async def finish(self):
            """Fail like an ffmpeg exit after frames went out."""
            raise RuntimeError(
                f"ffmpeg libvpx-vp9 CMAF encode failed (exit 1): {private}"
            )
            yield  # unreachable; keeps finish an async generator

    fake_cmaf_encoder.cls = _Failing
    result = SimpleNamespace(
        final_output_type="video", images=[np.zeros((8, 8, 8, 3), dtype=np.float32)]
    )
    router = _cmaf_router(OutputFormatter(model_name="test-model"))

    with caplog.at_level(logging.ERROR, logger=stage_router.logger.name):
        chunks = await _router_chunks(
            router, {"prompt": "x", "extra_args": {"cmaf_stream": True}}, result
        )

    assert [chunk["cmaf"] for chunk in chunks[:-1]] == ["cmaf:metadata", "cmaf:init"]
    assert chunks[-1]["status"] == "failed"
    assert chunks[-1]["error"] == "CMAF video stream failed (request r)"
    assert chunks[-1]["cmaf"] is None
    assert "PRIVATE-SENTINEL" not in repr(chunks)
    # The operator still gets the detail, under the same request id.
    assert "CMAF stream failed for r: ffmpeg libvpx-vp9" in caplog.text
    assert private in caplog.text
    assert fake_cmaf_encoder.enc.closed


@pytest.mark.asyncio
async def test_cmaf_fetch_failure_becomes_a_failed_response(caplog):
    """A final stage that delivers nothing is reported, not streamed as empty."""
    from dynamo.vllm.omni.output_formatter import OutputFormatter

    router = _cmaf_router(OutputFormatter(model_name="test-model"))
    stage_output = SimpleNamespace(stage_connector_refs=None, shm_meta=None)

    with caplog.at_level(logging.ERROR, logger=stage_router.logger.name):
        chunks = [c async for c in router._stream_cmaf(stage_output, "r", {})]

    assert len(chunks) == 1
    assert chunks[0]["status"] == "failed"
    assert chunks[0]["error"] == "CMAF video stream failed (request r)"
    assert "Final stage produced no output" in caplog.text
