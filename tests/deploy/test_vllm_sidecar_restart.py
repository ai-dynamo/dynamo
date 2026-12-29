# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restart only the native vLLM sidecar in a disposable deployment (DEP #14897)."""

import asyncio
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import grpc
import pytest
import requests
from google.protobuf import descriptor_pb2, message_factory
from kr8s.objects import Pod

from tests.deploy.dgd_utils import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    TEST_PROMPT,
    DeploymentSpec,
    ManagedDeployment,
    _get_workspace_dir,
)
from tests.deploy.efa_utils import runtime_version_override
from tests.deploy.response_checks import validate_chat_structure
from tests.utils.router_nvext import require_router_worker_id, router_nvext_extra_body


def _engine_instance_id(port: int) -> str:
    # The deploy test runner has no vLLM Python stubs. Decode just ServerInfo
    # field 3 from vllm-project/vllm's rust/proto/control.proto.
    proto = descriptor_pb2.FileDescriptorProto(
        name="control.proto", package="vllm", syntax="proto3"
    )
    proto.message_type.add(name="ServerInfo").field.add(
        name="instance_id",
        number=3,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_STRING,
    )
    server_info = message_factory.GetMessages([proto])["vllm.ServerInfo"]
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        get_info = channel.unary_unary(
            "/vllm.Control/GetServerInfo",
            response_deserializer=server_info.FromString,
        )
        instance_id = get_info(b"", timeout=10).instance_id
    assert instance_id, "vLLM returned an empty ServerInfo.instance_id"
    return instance_id


def _worker_id(metadata: dict, model: str) -> int | None:
    # The process-local Kubernetes discovery store starts empty on each boot.
    # The worker ID itself can be stable across restarts in the same Pod.
    keys = ("namespace", "component", "endpoint", "instance_id")
    for card in metadata["model_cards"].values():
        if card["card_json"]["display_name"] != model:
            continue
        for endpoint in metadata["endpoints"].values():
            if all(endpoint[k] == card[k] for k in keys):
                return card["instance_id"]
    return None


async def _wait_for_serving(
    metadata_url: str, chat_url: str, model: str, *, expect_cache_hit: bool = False
) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "max_tokens": DEFAULT_MAX_TOKENS,
        "temperature": DEFAULT_TEMPERATURE,
        "seed": 0,
        **router_nvext_extra_body(["worker_id"]),
    }

    async def send_chat() -> requests.Response:
        return await asyncio.to_thread(
            requests.post, chat_url, json=payload, timeout=30
        )

    deadline = time.monotonic() + 120
    last = "waiting for the worker"
    while time.monotonic() < deadline:
        try:
            metadata = await asyncio.to_thread(requests.get, metadata_url, timeout=5)
            metadata.raise_for_status()
        except (requests.ConnectionError, requests.Timeout) as exc:
            # Kubelet can report a running sidecar before its ports are bound.
            last = str(exc)
        else:
            worker_id = _worker_id(metadata.json(), model)
            last = f"no registered endpoint for {model}"
            if worker_id is not None:
                response = await send_chat()
                # Frontend discovery can lag behind the sidecar's registration.
                if response.status_code not in (404, 503):
                    break
                last = (
                    f"frontend returned {response.status_code}: {response.text[:200]}"
                )
        await asyncio.sleep(1)
    else:
        pytest.fail(f"Worker did not register and serve through the frontend: {last}")

    # Retry empty model output once, without restarting discovery or the deployment.
    for attempt in range(2):
        if attempt:
            response = await send_chat()
        assert response.status_code == 200, (response.status_code, response.text[:200])
        body = response.json()
        result = validate_chat_structure(body, DEFAULT_MAX_TOKENS)
        assert result.model == model, result.model
        route = require_router_worker_id(body)
        assert route["decode_worker_id"] == worker_id
        usage = result.usage
        assert usage is not None
        if expect_cache_hit:
            details = usage.prompt_tokens_details
            assert details and (details.cached_tokens or 0) > 0, f"Cold cache: {usage}"
        content = result.choices[0].message.content or ""
        if usage.completion_tokens > 0 and content.strip():
            return
    pytest.fail("Empty model output after two chat requests")


@dataclass(frozen=True)
class _WorkerState:
    pod_uid: str
    engine_id: str
    engine_restarts: int
    sidecar_id: str | None
    sidecar_restarts: int
    ready: bool


def _worker_state(worker: Pod) -> _WorkerState:
    worker.refresh()
    assert not worker.metadata.get("deletionTimestamp"), "Worker Pod is terminating"
    main = next(c for c in worker.status["containerStatuses"] if c["name"] == "main")
    runtime = next(
        c for c in worker.status["initContainerStatuses"] if c["name"] == "runtime"
    )
    return _WorkerState(
        pod_uid=worker.metadata.uid,
        engine_id=main["containerID"],
        engine_restarts=main["restartCount"],
        sidecar_id=runtime.get("containerID"),
        sidecar_restarts=runtime["restartCount"],
        ready=main["ready"] and runtime["ready"] and "running" in runtime["state"],
    )


async def _restart_sidecar(worker: Pod) -> _WorkerState:
    before = await asyncio.to_thread(_worker_state, worker)
    assert before.ready and before.engine_id and before.sidecar_id, before
    # Only signal the native sidecar in its own PID namespace. A wrapper,
    # shared PID namespace or a different entrypoint must fail closed.
    await asyncio.to_thread(
        worker.exec,
        [
            "/bin/sh",
            "-ec",
            'test /proc/1/exe -ef "$(command -v dynamo-vllm-sidecar)" && kill -TERM 1',
        ],
        container="runtime",
        timeout=10,
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        current = await asyncio.to_thread(_worker_state, worker)
        assert current.pod_uid == before.pod_uid
        assert current.engine_restarts == before.engine_restarts
        assert current.engine_id == before.engine_id
        delta = current.sidecar_restarts - before.sidecar_restarts
        assert 0 <= delta <= 1, f"Sidecar restart count changed by {delta}"
        if (
            delta == 1
            and current.sidecar_id
            and current.sidecar_id != before.sidecar_id
            and current.ready
        ):
            return current
        await asyncio.sleep(1)
    pytest.fail(f"Kubelet did not restart only the sidecar: {current}")


# vLLM runs in the Pod. A vllm marker would require it on the pytest host
# and select this opt-in deployment test in GPU jobs without Kubernetes flags.
@pytest.mark.k8s
@pytest.mark.deploy
@pytest.mark.gpu_1
@pytest.mark.fault_tolerance
@pytest.mark.post_merge
@pytest.mark.e2e
@pytest.mark.timeout(1500)
async def test_vllm_sidecar_restart(
    request: pytest.FixtureRequest,
    image: str | None,
    namespace: str | None,
    unused_tcp_port_factory: Callable[[], int],
) -> None:
    frontend_image = request.config.getoption("--frontend-image")
    sidecar_image = request.config.getoption("--sidecar-image")
    if not namespace or not image or not frontend_image or not sidecar_image:
        pytest.skip(
            "Requires --namespace, --image, --frontend-image and --sidecar-image"
        )

    manifest = Path(_get_workspace_dir()) / "lib/sidecar/vllm/deploy/agg.yaml"
    spec = DeploymentSpec(str(manifest))
    spec.name = f"vllm-restart-{secrets.token_hex(4)}"
    spec.set_image(image, service_name="worker")
    spec.set_image(frontend_image, service_name="Frontend")
    # In engine-primary deployments the sidecar carries the worker's Dynamo
    # version. The operator needs an explicit version for unversioned builds.
    for service, runtime_image in (
        ("worker", sidecar_image),
        ("Frontend", frontend_image),
    ):
        if version := runtime_version_override(runtime_image):
            spec.set_runtime_version(version, service)
    raw = spec.spec()
    raw["metadata"].setdefault("annotations", {})[
        "nvidia.com/dynamo-discovery-backend"
    ] = "kubernetes"
    component = next(c for c in raw["spec"]["components"] if c["name"] == "worker")
    pod = component["podTemplate"]["spec"]
    runtime = next(c for c in pod["initContainers"] if c["name"] == "runtime")
    runtime["image"] = sidecar_image
    engine = next(c for c in pod["containers"] if c["name"] == "main")
    engine["args"].append("--enable-prefix-caching")
    model = engine["command"][2]  # vllm serve MODEL
    grpc_port = engine["readinessProbe"]["grpc"]["port"]

    async with ManagedDeployment(
        log_dir=request.node.name,
        deployment_spec=spec,
        namespace=namespace,
        skip_service_restart=True,
        readiness_timeout=900,
    ) as deployment:
        pods = deployment.get_pods()
        (worker,) = pods["worker"]
        (frontend,) = pods["Frontend"]
        # Let the OS pick free ports. kr8s' "auto" can pick a bound port
        # that has no listener, e.g. one still in TIME_WAIT.
        with (
            frontend.portforward(spec.port, unused_tcp_port_factory()) as front_port,
            worker.portforward(
                spec.system_port, unused_tcp_port_factory()
            ) as meta_port,
            worker.portforward(grpc_port, unused_tcp_port_factory()) as engine_port,
        ):
            chat_url = f"http://127.0.0.1:{front_port}{spec.endpoint}"
            metadata_url = f"http://127.0.0.1:{meta_port}/metadata"
            await _wait_for_serving(metadata_url, chat_url, model)
            await _wait_for_serving(
                metadata_url, chat_url, model, expect_cache_hit=True
            )

            before = await asyncio.to_thread(_engine_instance_id, engine_port)
            restarted = await _restart_sidecar(worker)
            await _wait_for_serving(metadata_url, chat_url, model)
            after = await asyncio.to_thread(_engine_instance_id, engine_port)
            assert after == before
            assert await asyncio.to_thread(_worker_state, worker) == restarted
