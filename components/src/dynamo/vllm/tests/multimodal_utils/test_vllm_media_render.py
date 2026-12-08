# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import socket
from types import SimpleNamespace

import pytest
from aiohttp import web

from dynamo.common.utils.prometheus import register_media_render_metrics
from dynamo.llm.exceptions import InvalidArgument
from dynamo.vllm.multimodal_utils import media_render as mod

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    # vLLM's decode_mm_kwargs_item base64-decodes into immutable bytes, so
    # torch.frombuffer warns before vLLM clones the inline tensor.
    pytest.mark.filterwarnings("ignore:The given buffer is not writable:UserWarning"),
]

# A MultiModalKwargsItem as vLLM's Generate API encodes it.
_KWARGS = (
    "gaxwaXhlbF92YWx1ZXOCpGRhdGGTpXVpbnQ4kQPHAwMBAgOlZmllbGSS"
    "p2JhdGNoZWSBq2tlZXBfb25fY3B1wg=="
)
_IMAGE, _VIDEO, _BEGIN, _END = 99, 98, 10, 11


def _render_response(
    modality: str, run: list[int], identifier: str, is_embed=None
) -> dict:
    """Return a chat render body whose one item expands to `run`."""
    return {
        "token_ids": [1, _BEGIN, *run, _END, 2],
        "features": {
            "mm_hashes": {modality: [identifier]},
            "mm_placeholders": {
                modality: [{"offset": 2, "length": len(run), "is_embed": is_embed}]
            },
            "kwargs_data": {modality: [_KWARGS]},
        },
    }


def _rendered(run: list[int], identifier: str, is_embed=None) -> mod.RenderedItem:
    body = _render_response("image", run, identifier, is_embed)
    return mod.parse_rendered_item(json.dumps(body).encode(), "image")


def _image_request(url: str = "https://a/1.png", **extra) -> dict:
    return {
        "token_ids": [_IMAGE],
        "multi_modal_data": {"image_url": [{"Url": url}]},
        **extra,
    }


def test_placeholder_token_ids_reads_the_model_config():
    config = SimpleNamespace(image_token_id=_IMAGE, video_token_id=_VIDEO)
    assert mod.placeholder_token_ids(config) == {"image": _IMAGE, "video": _VIDEO}
    with pytest.raises(ValueError, match="image_token_id"):
        mod.placeholder_token_ids(SimpleNamespace())
    with pytest.raises(ValueError, match="distinct"):
        mod.placeholder_token_ids(
            SimpleNamespace(image_token_id=_IMAGE, video_token_id=_IMAGE)
        )


def test_media_items_keep_order_urls_and_identities():
    items = mod.media_items(
        {
            "image_url": [{"Url": "https://a/1.png"}, {"UuidOnly": "u2"}],
            "video_url": ["https://a/v.mp4"],
        },
        {"image": ["u1", "u2"]},
    )
    assert items == [
        mod.MediaItem("image", "https://a/1.png", "u1"),
        mod.MediaItem("image", None, "u2"),
        mod.MediaItem("video", "https://a/v.mp4", None),
    ]
    with pytest.raises(InvalidArgument, match="audio_url"):
        mod.media_items({"audio_url": ["https://a/a.wav"]}, None)


def test_splice_puts_each_run_at_its_placeholder():
    items = [
        mod.MediaItem("image", "https://a/1.png", "frontend-hash"),
        mod.MediaItem("image", "https://a/2.png", None),
    ]
    rendered = [
        _rendered([_IMAGE] * 3, "content:one"),
        _rendered([_IMAGE] * 2, "content:two", is_embed=[False, True]),
    ]
    token_ids = [1, _BEGIN, _IMAGE, _END, 5, _BEGIN, _IMAGE, _END, 2]

    engine_input = mod.splice_rendered_items(
        token_ids, items, rendered, {"image": _IMAGE}
    )

    assert engine_input["type"] == "multimodal"
    assert engine_input["prompt_token_ids"] == [
        1, _BEGIN, _IMAGE, _IMAGE, _IMAGE, _END, 5, _BEGIN, _IMAGE, _IMAGE, _END, 2,
    ]  # fmt: skip
    first, second = engine_input["mm_placeholders"]["image"]
    assert (first.offset, first.length, first.is_embed) == (2, 3, None)
    assert (second.offset, second.length) == (8, 2)
    assert second.is_embed.tolist() == [False, True]
    assert engine_input["mm_hashes"] == {"image": ["frontend-hash", "content:two"]}
    assert len(engine_input["mm_kwargs"]["image"]) == 2


@pytest.mark.parametrize(
    ("token_ids", "match"),
    [
        ([_IMAGE, _IMAGE], "more media placeholders"),
        ([1, 2], "fewer media placeholders"),
    ],
)
def test_splice_refuses_a_count_mismatch(token_ids, match):
    items = [mod.MediaItem("image", "https://a/1.png", None)]
    with pytest.raises(InvalidArgument, match=match):
        mod.splice_rendered_items(
            token_ids, items, [_rendered([_IMAGE], "c")], {"image": _IMAGE}
        )


def test_splice_refuses_a_modality_the_model_lacks():
    items = [mod.MediaItem("video", "https://a/v.mp4", None)]
    with pytest.raises(InvalidArgument, match="no video input"):
        mod.splice_rendered_items(
            [_VIDEO], items, [_rendered([_VIDEO], "c")], {"image": _IMAGE}
        )


def test_parse_refuses_a_response_without_features():
    payload = json.dumps({"token_ids": [1, 2]}).encode()
    with pytest.raises(RuntimeError, match="no image features"):
        mod.parse_rendered_item(payload, "image")


@pytest.fixture
async def render_server():
    """Serve a chat render endpoint that answers from `server.replies`."""
    server = SimpleNamespace(bodies=[], replies={})

    async def render(request: web.Request) -> web.Response:
        body = await request.json()
        server.bodies.append(body)
        part = body["messages"][0]["content"][0]
        url = part[part["type"]]["url"]
        status, reply = server.replies[url]
        return web.json_response(reply, status=status)

    app = web.Application()
    app.router.add_post(mod.RENDER_PATH, render)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host, port = runner.addresses[0][:2]
    server.url = f"http://{host}:{port}"
    yield server
    await runner.cleanup()


def _client(url: str, reuse: bool = True, **tokens) -> mod.MediaRenderClient:
    return mod.MediaRenderClient(url, tokens or {"image": _IMAGE}, reuse)


@pytest.mark.asyncio
async def test_render_renders_each_item_and_counts_it(render_server):
    render_server.replies = {
        "https://a/1.png": (200, _render_response("image", [_IMAGE] * 4, "c:1")),
        "https://a/v.mp4": (200, _render_response("video", [_VIDEO] * 2, "c:v")),
    }
    client = _client(render_server.url + "/", image=_IMAGE, video=_VIDEO)
    request = {
        "token_ids": [1, _IMAGE, 2, _VIDEO, 3],
        "multi_modal_data": {
            "image_url": [{"Url": "https://a/1.png"}],
            "video_url": [{"Url": "https://a/v.mp4"}],
        },
        "multi_modal_uuids": {"image_url": ["client-uuid"]},
    }

    engine_input = await client.render(request, {"image": ["client-uuid"]})

    assert engine_input["prompt_token_ids"] == [1, *[_IMAGE] * 4, 2, *[_VIDEO] * 2, 3]
    assert engine_input["mm_hashes"] == {"image": ["client-uuid"], "video": ["c:v"]}
    assert [body["mm_payload"] for body in render_server.bodies] == ["tensors"] * 2
    assert all("mm_processor_kwargs" not in body for body in render_server.bodies)
    assert client.item_counts == {("image", "uuid"): 1, ("video", "url"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"mm_processor_kwargs": {"fps": 1}},
        {"extra_args": {"mm_processor_kwargs": {"fps": 1}}},
        {"media_io_kwargs": {"image": {"rgba_background_color": [0, 0, 0]}}},
    ],
)
async def test_render_refuses_kwargs_the_server_rejects(render_server, extra):
    client = _client(render_server.url)
    with pytest.raises(InvalidArgument, match="not supported"):
        await client.render(_image_request(**extra), None)
    assert render_server.bodies == []


@pytest.mark.asyncio
async def test_render_applies_the_worker_url_policy(render_server, monkeypatch):
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "0")
    client = _client(render_server.url)
    with pytest.raises(InvalidArgument, match="DYN_MM_ALLOW_REMOTE_URLS"):
        await client.render(_image_request(), None)
    assert render_server.bodies == []


@pytest.mark.asyncio
async def test_render_reuses_the_run_of_a_rendered_uuid(render_server):
    render_server.replies = {
        "https://a/1.png": (200, _render_response("image", [_IMAGE] * 3, "c:1")),
    }
    client = _client(render_server.url)
    with_media = _image_request(multi_modal_uuids={"image_url": ["u"]})
    uuid_only = {
        "token_ids": [1, _IMAGE, 2],
        "multi_modal_data": {"image_url": [{"UuidOnly": "u"}]},
        "multi_modal_uuids": {"image_url": ["u"]},
    }

    await client.render(with_media, {"image": ["u"]})
    engine_input = await client.render(uuid_only, {"image": ["u"]})

    assert engine_input["prompt_token_ids"] == [1, _IMAGE, _IMAGE, _IMAGE, 2]
    assert engine_input["mm_hashes"] == {"image": ["u"]}
    assert engine_input["mm_kwargs"]["image"] == [None]
    assert len(render_server.bodies) == 1
    assert client.item_counts == {("image", "uuid"): 1, ("image", "uuid_only"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse", [True, False])
async def test_render_refuses_a_uuid_it_cannot_reuse(render_server, reuse):
    render_server.replies = {
        "https://a/1.png": (200, _render_response("image", [_IMAGE] * 3, "c:1")),
    }
    client = _client(render_server.url, reuse=reuse)
    if not reuse:
        # Without an engine cache a rendered UUID is not kept for reuse.
        await client.render(
            _image_request(multi_modal_uuids={"image_url": ["u"]}), {"image": ["u"]}
        )
    uuid_only = {
        "token_ids": [_IMAGE],
        "multi_modal_data": {"image_url": [{"UuidOnly": "u"}]},
        "multi_modal_uuids": {"image_url": ["u"]},
    }
    with pytest.raises(InvalidArgument, match="without media"):
        await client.render(uuid_only, {"image": ["u"]})
    assert client.item_counts["image", "uuid_only_refused"] == 1


@pytest.mark.asyncio
async def test_render_keeps_no_run_for_a_request_it_refuses(render_server):
    render_server.replies = {
        "https://a/1.png": (200, _render_response("image", [_IMAGE] * 3, "c:1")),
    }
    client = _client(render_server.url)
    request = _image_request(multi_modal_uuids={"image_url": ["u"]})
    request["token_ids"] = [1, 2]
    with pytest.raises(InvalidArgument, match="fewer media placeholders"):
        await client.render(request, {"image": ["u"]})
    assert client._reusable_run(mod.MediaItem("image", None, "u")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error"), [(400, InvalidArgument), (503, RuntimeError)]
)
async def test_render_maps_server_errors(render_server, status, error):
    render_server.replies = {"https://a/1.png": (status, {"error": "no"})}
    with pytest.raises(error):
        await _client(render_server.url).render(_image_request(), None)


@pytest.mark.asyncio
async def test_render_reports_an_unreachable_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with pytest.raises(RuntimeError, match="could not be reached"):
        await _client(f"http://127.0.0.1:{port}").render(_image_request(), None)


def test_media_render_metrics_report_item_counts():
    callbacks = []
    endpoint = SimpleNamespace(
        metrics=SimpleNamespace(
            register_prometheus_expfmt_callback=callbacks.append,
            register_prometheus_typed_callback=lambda _: None,
        )
    )
    counts = {("image", "uuid_only"): 2}
    register_media_render_metrics(endpoint, counts, "m", "backend")
    text = callbacks[0]()
    assert "dynamo_component_media_render_items_total{" in text
    assert 'modality="image"' in text and 'source="uuid_only"' in text
    assert text.rstrip().endswith("2.0")
