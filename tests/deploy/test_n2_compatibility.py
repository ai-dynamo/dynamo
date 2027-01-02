# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run shared deployment API checks against four mixed-version component pairs."""

import asyncio
import json
import logging
import os
import time
import uuid
from functools import partial
from pathlib import Path

import pytest
import requests

from tests.deploy.api_checks import check_chat_api, check_embedding_api
from tests.deploy.dgd_utils import ManagedDeployment
from tests.deploy.n2_matrix import DEFAULT_RELEASE_LINE, RELEASE_CATALOG, version_matrix
from tests.deploy.n2_utils import (
    MODELS,
    compatibility_spec,
    lacks_bounded_discovery_persistence,
)
from tests.utils.client import send_request, wait_for_model_availability
from tests.utils.output_paths import resolve_test_output_path

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
WORKER_REPLACEMENT_TIMEOUT = 600


@pytest.fixture(scope="module")
def version_pairs(request):
    frontend = request.config.getoption("--frontend-image")
    worker = request.config.getoption("--image")
    if not frontend or not worker:
        raise pytest.UsageError("N-2 requires --frontend-image and --image")
    if not request.config.getoption("--model-cache-pvc"):
        raise pytest.UsageError("N-2 requires a prepared shared --model-cache-pvc")
    line = os.environ.get("N2_RELEASE_LINE") or DEFAULT_RELEASE_LINE
    releases = json.loads(RELEASE_CATALOG.read_text())
    pairs = version_matrix(releases, line, frontend, worker)
    logger.info("N-2 compatibility release line: %s", line)
    for pair in pairs:
        logger.info("%s: frontend=%s worker=%s", pair.name, pair.frontend, pair.worker)
    return pairs


@pytest.fixture
async def mixed_deployment(request, version_pairs, pair_index, scenario, namespace):
    pair = version_pairs[pair_index]
    output = Path(resolve_test_output_path(request.node.name))
    output.mkdir(parents=True, exist_ok=True)
    spec = compatibility_spec(
        ROOT,
        pair,
        scenario,
        "n2-" + uuid.uuid4().hex[:10],
        request.config.getoption("--model-cache-pvc"),
        request.config.getoption("--model-cache-mount"),
    )
    spec.save(str(output / "deployment.yaml"))
    (output / "versions.json").write_text(
        json.dumps(
            {
                "pair": pair.name,
                "frontend": pair.frontend,
                "worker": pair.worker,
                "scenario": scenario,
            },
            indent=2,
        )
    )
    managed = ManagedDeployment(
        str(output),
        spec,
        namespace,
        skip_service_restart=True,
        readiness_timeout=1200,
        fail_fast_startup=True,
    )
    try:
        async with managed as deployment:
            yield deployment, output, pair.worker
    finally:
        if managed.cleanup_errors:
            # Stop after pytest reports this item's original failure and teardown.
            request.session.shouldstop = (
                "N-2 cleanup failed; remaining pairs are not validated"
            )


@pytest.mark.k8s
@pytest.mark.deploy
@pytest.mark.core
@pytest.mark.post_merge
@pytest.mark.e2e
# No framework marker: cross-version-compatibility.yml selects this file with
# -m k8s and supplies --frontend-image and --model-cache-pvc. A sglang marker
# makes the sglang runtime jobs collect it without those options.
@pytest.mark.gpu_1
@pytest.mark.timeout(1500)
@pytest.mark.parametrize("scenario", ["embedding", "chat"])
@pytest.mark.parametrize(
    "pair_index",
    range(4),
    ids=["old-frontend-1", "old-worker-1", "old-frontend-2", "old-worker-2"],
)
async def test_n2_compatibility(mixed_deployment, scenario):
    deployment, output, worker_image = mixed_deployment
    model = MODELS[scenario][0]
    pods = await asyncio.to_thread(deployment.get_pods, ["Frontend"])
    assert len(pods["Frontend"]) == 1
    forward = await asyncio.to_thread(
        deployment.port_forward, pods["Frontend"][0], 8000
    )
    assert forward is not None, "Frontend port forwarding failed"
    base = f"http://127.0.0.1:{forward.local_port}"
    endpoint = "/v1/embeddings" if scenario == "embedding" else "/v1/chat/completions"
    payload = {"model": model, "input": "test"} if scenario == "embedding" else None
    wait_for_model = partial(
        wait_for_model_availability, base, endpoint, model, logger, payload=payload
    )
    available = await asyncio.to_thread(wait_for_model)
    # Only a model the frontend never listed matches the unpublished-worker
    # case; any other failure stays a hard failure.
    if (
        not available
        and lacks_bounded_discovery_persistence(worker_image)
        and not await asyncio.to_thread(_model_listed, base, model)
    ):
        await _replace_unpublished_worker(deployment, worker_image)
        available = await asyncio.to_thread(wait_for_model)
    assert available, f"Model {model} did not become available"
    check_api = check_embedding_api if scenario == "embedding" else check_chat_api

    def send_with_retry(url, payload, *, timeout, method, stream):
        nonlocal forward
        response, forward = deployment.send_request_with_port_forward_retry(
            pod=pods["Frontend"][0],
            remote_port=8000,
            endpoint=endpoint,
            payload=payload,
            timeout=timeout,
            port_forward=forward,
            request_sender=partial(send_request, stream=stream),
        )
        return response

    await asyncio.to_thread(
        check_api,
        base + endpoint,
        model,
        output / "responses",
        request_sender=send_with_retry,
    )


def _model_listed(base: str, model: str) -> bool:
    response = requests.get(f"{base}/v1/models", timeout=30)
    response.raise_for_status()
    return any(entry.get("id") == model for entry in response.json()["data"])


async def _replace_unpublished_worker(deployment, worker_image: str) -> None:
    (stalled,) = (await asyncio.to_thread(deployment.get_pods, ["decode"]))["decode"]
    await asyncio.to_thread(
        deployment.get_pod_manifest_logs_metrics, "decode", stalled, ".before-restart"
    )
    await deployment._capture_discovery_state()
    logger.warning(
        "Worker %s never published its model. %s lacks bounded Kubernetes "
        "discovery writes (#17575, #17409); deleting the pod once to retry "
        "registration",
        stalled.name,
        worker_image,
    )
    await asyncio.to_thread(stalled.delete)

    # Wait for the new pod itself: the DGD can still report Ready before the
    # controller sees the deletion.
    def replacement_ready() -> bool:
        pods = deployment.get_pods(["decode"])["decode"]
        return any(pod.name != stalled.name and pod.ready() for pod in pods)

    deadline = time.monotonic() + WORKER_REPLACEMENT_TIMEOUT
    while time.monotonic() < deadline:
        if await asyncio.to_thread(replacement_ready):
            return
        await asyncio.sleep(5)
    raise TimeoutError(
        f"No Ready worker replaced {stalled.name} within "
        f"{WORKER_REPLACEMENT_TIMEOUT}s"
    )
