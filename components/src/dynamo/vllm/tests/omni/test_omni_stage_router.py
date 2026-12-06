# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OmniStageRouter."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dynamo.common.protocols.image_protocol import NvCreateImageRequest
from dynamo.common.utils.output_modalities import RequestType
from dynamo.llm.exceptions import InvalidArgument

try:
    from dynamo.vllm.omni import stage_router, stage_worker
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

    async def round_robin(self, request, context=None):
        async def _gen():
            payload = await self._handler(request)
            yield _Chunk(payload)

        return _gen()


class _Context:
    def __init__(self):
        self._stopped = asyncio.Event()

    def id(self):
        return "ctx-id"

    def is_stopped(self):
        return self._stopped.is_set()

    async def async_killed_or_stopped(self):
        await self._stopped.wait()
        return True

    def stop_generating(self):
        self._stopped.set()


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
            [c async for c in router.generate({"prompt": "x"}, _Context())]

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
                    return [
                        c async for c in router.generate({"prompt": "x"}, _Context())
                    ]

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
        chunks = [c async for c in router.generate({"prompt": "x"}, _Context())]

    assert chunks == [{"error": "thinker exploded", "finished": True}]
    assert not stage1_called


class _WorkerClient:
    """Runs a real OmniStageWorker. Like the runtime, the stage request gets the
    caller's context when one is passed and a fresh, never-stopped one otherwise."""

    def __init__(self, worker):
        self._worker = worker

    async def round_robin(self, request, context=None):
        async def _gen():
            async for out in self._worker.generate(request, context or _Context()):
                yield _Chunk(out)

        return _gen()


class _StepEngine:
    """AsyncOmni stand-in: runs up to `steps` steps; abort() ends generation early."""

    engine = None

    def __init__(self, steps, on_step):
        self.steps, self.on_step = steps, on_step
        self.ran, self.aborted, self.abort_done = 0, [], False

    async def generate(self, prompt, request_id="", *, sampling_params_list=None):
        while self.ran < self.steps and not self.aborted:
            self.ran += 1
            self.on_step(self.ran)
            await asyncio.sleep(0)
        yield SimpleNamespace(request_id=request_id)

    async def abort(self, request_id):
        self.aborted.append(request_id)
        for _ in range(3):  # the engine-side abort takes a few loop turns
            await asyncio.sleep(0)
        self.abort_done = True

    async def get_tokenizer(self):
        return None


@pytest.mark.asyncio
async def test_client_disconnect_aborts_stage_engine_and_skips_later_stages():
    """Issue #19347: a disconnect mid-stage aborts that stage's engine and the
    router neither dispatches later stages nor formats output."""
    context = _Context()
    engine = _StepEngine(
        steps=1000, on_step=lambda n: n == 3 and context.stop_generating()
    )
    worker = stage_worker.OmniStageWorker(
        engine=engine,
        stage_config=SimpleNamespace(stage_type="llm", engine_input_source=[]),
        connectors={},
        stage_id=0,
    )
    stage1_called = False

    async def stage1_handler(request):
        nonlocal stage1_called
        stage1_called = True
        return {"shm_meta": {"x": 1}, "finished": True}

    router = _make_router(
        stage_configs=[_make_stage_cfg(0), _make_stage_cfg(1)],
        stage_clients={
            "stage0": _WorkerClient(worker),
            "stage1": _StageClient(stage1_handler),
        },
    )
    parsed = {
        "engine_inputs": "x",
        "original_prompt": "x",
        "sampling_params_list": None,
    }

    p1, p2 = _patched_generate(router, {"prompt": "x"})
    with (
        p1,
        p2,
        patch.object(
            stage_worker, "parse_omni_request", AsyncMock(return_value=parsed)
        ),
        patch.object(stage_worker, "shm_write_bytes", return_value={"name": "req-1"}),
        patch.object(stage_worker, "serialize_obj", return_value=b""),
    ):
        chunks = [c async for c in router.generate({"prompt": "x"}, context)]
    for _ in range(5):
        await asyncio.sleep(0)

    assert engine.aborted == ["req-1"]
    assert engine.abort_done
    assert engine.ran < engine.steps
    assert not stage1_called
    router._formatter.format.assert_not_awaited()
    assert chunks == [{"error": "Request cancelled", "finished": True}]


@pytest.mark.asyncio
async def test_stopped_context_skips_next_stage_when_cancel_frame_is_lost():
    """If the stage's cancel frame never arrives, the router still must not
    dispatch the next stage once the client is gone."""
    context = _Context()
    stage1_called = False

    async def stage0_handler(request):
        context.stop_generating()
        return {}  # stream closed with no error frame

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
        chunks = [c async for c in router.generate({"prompt": "x"}, context)]

    assert not stage1_called
    assert chunks == []


@pytest.mark.asyncio
async def test_stage_worker_skips_engine_when_already_stopped():
    """A stage request that arrives already stopped must not start the engine:
    an abort sent before the engine registers the request would be lost."""
    context = _Context()
    context.stop_generating()
    engine = _StepEngine(steps=1000, on_step=lambda n: None)
    worker = stage_worker.OmniStageWorker(
        engine=engine,
        stage_config=SimpleNamespace(stage_type="llm", engine_input_source=[]),
        connectors={},
        stage_id=0,
    )
    parsed = {
        "engine_inputs": "x",
        "original_prompt": "x",
        "sampling_params_list": None,
    }

    with patch.object(
        stage_worker, "parse_omni_request", AsyncMock(return_value=parsed)
    ):
        chunks = [c async for c in worker.generate({"request_id": "req-1"}, context)]

    assert chunks == [{"error": "Request cancelled", "finished": True}]
    assert engine.ran == 0


@pytest.mark.asyncio
async def test_stage_worker_skips_upstream_registration_when_stopped_during_fetch():
    """A stop while fetching stage inputs must return before code2wav's request
    is registered with the output processor, which only generate cleans up."""
    context = _Context()
    engine = _StepEngine(steps=1000, on_step=lambda n: None)
    worker = stage_worker.OmniStageWorker(
        engine=engine,
        stage_config=SimpleNamespace(stage_type="llm", engine_input_source=[]),
        connectors={},
        stage_id=1,
    )
    upstream = SimpleNamespace(engine_outputs=[SimpleNamespace(outputs=[object()])])

    async def fetch(refs, request_id):
        context.stop_generating()
        return [upstream]

    with (
        patch.object(worker, "_fetch_stage_inputs", side_effect=fetch),
        patch.object(worker, "_build_engine_core_request_from_upstream") as build,
    ):
        chunks = [
            c
            async for c in worker.generate(
                {"request_id": "req-1", "stage_connector_refs": {"0": {}}}, context
            )
        ]

    build.assert_not_called()
    assert chunks == [{"error": "Request cancelled", "finished": True}]
    assert engine.ran == 0


@pytest.mark.asyncio
async def test_completed_stage_stops_watching_for_disconnect():
    """A disconnect after the stage finished must not abort it (no leaked watcher)."""
    context = _Context()
    engine = _StepEngine(steps=2, on_step=lambda n: None)
    worker = stage_worker.OmniStageWorker(
        engine=engine,
        stage_config=SimpleNamespace(stage_type="llm", engine_input_source=[]),
        connectors={},
        stage_id=0,
    )
    router = _make_router(
        stage_configs=[_make_stage_cfg(0)],
        stage_clients={"stage0": _WorkerClient(worker)},
    )
    parsed = {
        "engine_inputs": "x",
        "original_prompt": "x",
        "sampling_params_list": None,
    }

    p1, p2 = _patched_generate(router, {"prompt": "x"})
    with (
        p1,
        p2,
        patch.object(
            stage_worker, "parse_omni_request", AsyncMock(return_value=parsed)
        ),
        patch.object(stage_worker, "shm_write_bytes", return_value={"name": "req-1"}),
        patch.object(stage_worker, "serialize_obj", return_value=b""),
        patch.object(stage_router, "shm_deserialize", return_value=SimpleNamespace()),
    ):
        [c async for c in router.generate({"prompt": "x"}, context)]

    context.stop_generating()
    for _ in range(5):
        await asyncio.sleep(0)
    assert engine.ran == 2
    assert engine.aborted == []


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
                chunks = [c async for c in router.generate(request, context=_Context())]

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
        [chunk async for chunk in router.generate(request, context=_Context())]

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
            {"prompt": "edit", "input_reference": reference}, context=_Context()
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
            chunks = [
                c async for c in router.generate({"prompt": "x"}, context=_Context())
            ]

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
                [c async for c in router.generate(request, _Context())]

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
                [c async for c in router.generate(request, _Context())]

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
                [c async for c in router.generate(request, _Context())]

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
                [c async for c in router.generate(request, _Context())]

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
                [c async for c in router.generate(request, _Context())]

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
