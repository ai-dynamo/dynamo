# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two rollout pools, one per GPU type, through one weight update.

Each pool is a frontend and two CPU stand-in workers (rollout_pool_worker.py) in
its own Dynamo namespace. The pools share one discovery store, and the slow
pool's namespace starts with the fast pool's one, so only namespace scoping
keeps them apart. Two layouts set up that scoping:

- namespace: each frontend gets its pool's namespace, and nothing else.
- operator: the variables the Dynamo operator sets. Frontends match a namespace
  prefix in strict mode, and workers add a generation suffix to the namespace.

The test drives the pools the way an RL harness drives Python vLLM workers. It
finds the workers through /v1/rl/workers and sends each GRPO group to one pool as
one request with n choices. Through the RL routes it then refits one worker
under a "keep" pause, which freezes a running sample, and every worker under a
"wait" pause, which lets a running sample finish. Every checkpoint adds its own
offset to the token ids, so a sample's tokens, and its text, show which weights
produced it.
"""

import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlparse
from uuid import uuid4

import pytest
import requests

from tests.fault_tolerance.migration.utils import managed_processes_concurrently
from tests.rl.rollout_pool_worker import NOT_PAUSED
from tests.utils.constants import DynamoPortRange
from tests.utils.http_checks import check_health_ready, check_model_registered
from tests.utils.managed_process import DynamoFrontendProcess, ManagedProcess
from tests.utils.port_utils import ServicePorts, reserved_ports

logger = logging.getLogger(__name__)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.gpu_0,
    pytest.mark.core,
]

REPO_ROOT = Path(__file__).resolve().parents[2]
# TinyLlama v1.1's config and tokenizer, without weights: enough for a frontend
# to serve a model whose tokens come from a stand-in worker.
SAMPLE_MODEL_DIR = (
    REPO_ROOT / "lib/frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
)
MODEL = "rollout-pool-test"
WORKERS_PER_POOL = 2
# Seconds per generated token: the two pools stand for two GPU types.
TOKEN_DELAY = MappingProxyType({"fast": 0.002, "slow": 0.02})
# Each checkpoint's "weights" add this offset to every generated token id.
TOKEN_OFFSET = MappingProxyType({"v1": 1000, "v2": 2000})
PROMPT = (1, 450, 4996, 17354, 1701)
MAX_TOKENS = 8
GROUPS, GROUP_SIZE = 4, 4
# A slow-pool sample that is still running when a pause starts: about 1 s.
RUNNING_MAX_TOKENS = 50
# What register_engine_routes in the vLLM worker registers without LoRA.
RL_ROUTES = frozenset(
    {
        "liveness_probe",
        "pause_generation",
        "resume_generation",
        "flush_cache",
        "abort_request",
        "update_weights_from_disk",
        "update_weights_from_distributed",
        "update_weights_from_tensor",
        "init_weights_update_group",
        "destroy_weights_update_group",
        "get_weight_version",
        "set_weight_version",
    }
)
# Namespace scoping the test sets itself; inherited values would change it.
SCOPE_VARIABLES = (
    "DYN_NAMESPACE_PREFIX",
    "DYN_NAMESPACE_PREFIX_STRICT",
    "DYN_NAMESPACE_WORKER_SUFFIX",
)
# One test item takes about 7 s in a CPU pod; the timeout is three times that.
TIMEOUT = 21
# Every wait and HTTP call ends within this many seconds of the start, which
# leaves time to stop the processes (about 1 s) before the timeout.
BUDGET = 18


@dataclass
class Pool:
    """One rollout pool: a frontend and its workers in one Dynamo namespace."""

    name: str
    # The namespace the pool's frontend is scoped to.
    namespace: str
    # The namespace the pool's workers register in.
    worker_namespace: str
    http_port: int
    rl_port: int
    system_ports: tuple[int, ...]
    frontend_env: dict[str, str]
    worker_env: dict[str, str]
    # The weight version the harness believes the pool serves.
    version: str = "v1"
    # Worker instance id -> system URL, as /v1/rl/workers reports them.
    workers: dict[int, str] = field(default_factory=dict)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}"


@dataclass(frozen=True)
class Group:
    """One GRPO group as the harness records it."""

    name: str
    # The pool the harness sent the group to.
    pool: str
    # The weight version the harness believed that pool served at the time.
    believed: str
    worker_id: int
    # The text of each choice, in index order.
    texts: tuple[str, ...]


def _ok(**fields: object) -> dict:
    return {"status": "ok", **fields}


def _error(message: str) -> dict:
    return {"status": "error", "message": message}


def _left(deadline: float) -> float:
    """Return the seconds left before the deadline; fail once it has passed."""
    left = deadline - time.monotonic()
    assert left > 0, "the test used up its time budget"
    return left


def _wait_until(predicate: Callable[[], object], what: str, deadline: float) -> None:
    """Poll predicate until it returns a truthy value; fail at the deadline."""
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.1)


def _tokens(version: str, count: int) -> list[int]:
    """The token ids a stand-in worker generates on `version`'s weights."""
    return [TOKEN_OFFSET[version] + position for position in range(count)]


def _pool(
    layout: str,
    name: str,
    namespace: str,
    http_port: int,
    rl_port: int,
    system_ports: tuple[int, ...],
) -> Pool:
    if layout == "namespace":
        frontend_env = {"DYN_NAMESPACE": namespace}
        worker_env = {"DYN_NAMESPACE": namespace}
        worker_namespace = namespace
    else:
        # What the operator sets for a runtime of 1.6.0 or later. The workers
        # of one generation share one suffix.
        suffix = uuid4().hex[:8]
        frontend_env = {
            "DYN_NAMESPACE": namespace,
            "DYN_NAMESPACE_PREFIX": namespace,
            "DYN_NAMESPACE_PREFIX_STRICT": "true",
        }
        worker_env = {"DYN_NAMESPACE": namespace, "DYN_NAMESPACE_WORKER_SUFFIX": suffix}
        worker_namespace = f"{namespace}-{suffix}"
    return Pool(
        name,
        namespace,
        worker_namespace,
        http_port,
        rl_port,
        system_ports,
        frontend_env,
        worker_env,
    )


def _worker(
    request: pytest.FixtureRequest,
    pool: Pool,
    index: int,
    checkpoint: Path,
    settings: Mapping[str, str],
    deadline: float,
) -> ManagedProcess:
    system_port = pool.system_ports[index]
    return ManagedProcess(
        command=[
            sys.executable,
            "-m",
            "tests.rl.rollout_pool_worker",
            "--namespace",
            pool.namespace,
            "--model-path",
            str(checkpoint),
            "--tokenizer",
            str(SAMPLE_MODEL_DIR),
            "--served-model-name",
            MODEL,
            "--token-delay",
            str(TOKEN_DELAY[pool.name]),
        ],
        env={
            **os.environ,
            **settings,
            **pool.worker_env,
            "DYN_SYSTEM_PORT": str(system_port),
            # /health turns ready once both endpoints serve.
            "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS": '["generate", "rl"]',
        },
        health_check_urls=[
            (f"http://127.0.0.1:{system_port}/health", check_health_ready)
        ],
        timeout=_left(deadline),
        working_dir=str(REPO_ROOT),
        log_dir=f"{request.node.name}_{pool.name}",
        terminate_all_matching_process_names=False,
        display_output=True,
        display_name=f"{pool.name}-worker-{index}",
    )


def _frontend(
    request: pytest.FixtureRequest,
    pool: Pool,
    settings: Mapping[str, str],
    deadline: float,
) -> DynamoFrontendProcess:
    frontend = DynamoFrontendProcess(
        request,
        frontend_port=pool.http_port,
        extra_args=["--discovery-backend", "file", "--request-plane", "tcp"],
        extra_env={
            **settings,
            **pool.frontend_env,
            "DYN_ENABLE_RL": "true",
            "DYN_RL_PORT": str(pool.rl_port),
        },
        display_name=f"{pool.name}-frontend",
    )
    # Ready once it serves the model and lists every worker of the pool. The
    # model check waits 1 s more, for the completions 404 race of the frontend.
    frontend.health_check_urls = [
        (f"{pool.url}/v1/models", partial(check_model_registered, model=MODEL))
    ]
    frontend.health_check_funcs = [partial(_rl_listing, pool)]
    frontend.timeout = _left(deadline)
    return frontend


def _rl_listing(pool: Pool, timeout: float) -> dict | None:
    """Return the pool's RL worker listing once every worker of the pool answered.

    As a readiness check, ManagedProcess passes the time it has left as timeout.
    """
    url = f"http://127.0.0.1:{pool.rl_port}/v1/rl/workers"
    response = requests.get(url, timeout=timeout)
    if response.status_code != 200:
        return None
    listing = response.json()
    answered = [worker for worker in listing["workers"] if "system_url" in worker]
    return listing if len(answered) >= WORKERS_PER_POOL else None


def _admin(
    system_url: str, route: str, deadline: float, body: dict | None = None
) -> dict:
    # RL handlers report their errors as HTTP 200 with status "error".
    response = requests.post(
        f"{system_url}/engine/{route}", json=body, timeout=_left(deadline)
    )
    assert response.status_code == 200, response.text
    return response.json()


def _resume(system_url: str, deadline: float) -> None:
    assert _admin(system_url, "resume_generation", deadline) == _ok(
        message="Engine resumed"
    )


def _state(system_url: str, deadline: float) -> dict:
    """Read a stand-in worker's instance id, pause flags and request counts."""
    return _admin(system_url, "test/state", deadline)


def _discover(pool: Pool, deadline: float) -> None:
    """Record the pool's workers from its RL listing, and check the listing."""
    listing = _rl_listing(pool, _left(deadline))
    assert listing is not None, f"the {pool.name} RL listing lost a worker"
    assert listing["namespace"] == pool.namespace, listing
    assert len(listing["workers"]) == WORKERS_PER_POOL, listing
    for worker in listing["workers"]:
        assert "error" not in worker, worker
        assert worker["namespace"] == pool.worker_namespace, worker
        rl_url = f"dyn://{pool.worker_namespace}.backend.rl"
        assert worker["request_plane_url"] == rl_url, worker
        assert worker["model"] == MODEL, worker
        assert worker["world_size"] == 1, worker
        assert set(worker["routes"]) == RL_ROUTES, worker
        pool.workers[worker["instance_id"]] = worker["system_url"]
    ports = {urlparse(url).port for url in pool.workers.values()}
    assert ports == set(pool.system_ports), listing
    # The listing pairs each instance id with that worker's own system server.
    for instance_id, system_url in pool.workers.items():
        assert _state(system_url, deadline)["instance_id"] == instance_id, system_url


def _complete(
    pool: Pool,
    deadline: float,
    *,
    n: int = 1,
    max_tokens: int = MAX_TOKENS,
    worker_id: int | None = None,
) -> requests.Response:
    """Send one completion request to the pool's frontend.

    worker_id pins the request to that worker, as a harness does to probe one.
    """
    extra_fields = ["worker_id"]
    if n == 1:
        # The frontend returns token ids only for a request with one choice.
        extra_fields.append("completion_token_ids")
    headers = {}
    if worker_id is not None:
        headers["x-dynamo-worker-instance-id"] = str(worker_id)
    return requests.post(
        f"{pool.url}/v1/completions",
        json={
            "model": MODEL,
            "prompt": list(PROMPT),
            "max_tokens": max_tokens,
            "n": n,
            "nvext": {"extra_fields": extra_fields},
        },
        headers=headers,
        timeout=_left(deadline),
    )


def _sample(response: requests.Response, worker_id: int) -> tuple[list[int], str]:
    """Check a pinned one-choice response; return its token ids and text."""
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["choices"]) == 1, body
    choice = body["choices"][0]
    assert choice["finish_reason"] == "length", body
    assert body["nvext"]["worker_id"]["decode_worker_id"] == worker_id, body
    return body["nvext"]["completion_token_ids"], choice["text"]


def _assert_rejected(response: requests.Response) -> None:
    # vLLM fails a request that reaches a "wait" or "abort" pause at once, with
    # a retryable error; the frontend returns it as a server error.
    assert response.status_code >= 500, response.text


def _probe(pool: Pool, worker_id: int, version: str, deadline: float) -> str:
    """Send one request pinned to a worker; check that `version` produced it."""
    tokens, text = _sample(_complete(pool, deadline, worker_id=worker_id), worker_id)
    assert tokens == _tokens(version, MAX_TOKENS), (pool.name, worker_id, version)
    return text


def _reference_text(pools: Sequence[Pool], version: str, deadline: float) -> str:
    """Probe every worker; return the one text that `version`'s tokens decode to."""
    texts = {
        _probe(pool, worker_id, version, deadline)
        for pool in pools
        for worker_id in pool.workers
    }
    assert len(texts) == 1, texts
    return texts.pop()


def _rollout(pools: Sequence[Pool], round_name: str, deadline: float) -> list[Group]:
    """Send each GRPO group to one pool as one request with GROUP_SIZE choices."""
    sent = []
    with ThreadPoolExecutor(GROUPS) as executor:
        for index in range(GROUPS):
            pool = pools[index % len(pools)]
            future = executor.submit(_complete, pool, deadline, n=GROUP_SIZE)
            sent.append((f"{round_name}-g{index}", pool, pool.version, future))
    groups = []
    for name, pool, believed, future in sent:
        response = future.result()
        assert response.status_code == 200, response.text
        body = response.json()
        choices = sorted(body["choices"], key=lambda choice: choice["index"])
        assert [choice["index"] for choice in choices] == list(range(GROUP_SIZE))
        assert {choice["finish_reason"] for choice in choices} == {"length"}, body
        worker_id = body["nvext"]["worker_id"]["decode_worker_id"]
        texts = tuple(choice["text"] for choice in choices)
        groups.append(Group(name, pool.name, believed, worker_id, texts))
    logger.info("%s: %s", round_name, Counter((g.pool, g.worker_id) for g in groups))
    return groups


def _check_round(
    groups: Sequence[Group],
    pools: Sequence[Pool],
    version_of_text: Mapping[str, str],
) -> None:
    pool_of = {worker: pool.name for pool in pools for worker in pool.workers}
    for group in groups:
        # The pool the group was sent to served it ...
        assert pool_of.get(group.worker_id) == group.pool, group
        # ... on the weights the harness believed that pool had.
        served = {version_of_text.get(text) for text in group.texts}
        assert served == {group.believed}, (group, served)
    for pool in pools:
        # Round robin gives each worker of a pool one of the pool's groups.
        used = {group.worker_id for group in groups if group.pool == pool.name}
        assert used == set(pool.workers), (pool.name, used)


def _checkpoint(directory: Path, token_offset: int) -> Path:
    directory.mkdir()
    (directory / "weights.json").write_text(json.dumps({"token_offset": token_offset}))
    return directory


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("num_system_ports", [2 * WORKERS_PER_POOL], indirect=True)
@pytest.mark.parametrize("layout", ["namespace", "operator"])
def test_two_rollout_pools_one_refit(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dynamo_dynamic_ports: ServicePorts,
    layout: str,
) -> None:
    deadline = time.monotonic() + BUDGET
    for name in SCOPE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    checkpoints = {
        version: _checkpoint(tmp_path / version, offset)
        for version, offset in TOKEN_OFFSET.items()
    }
    settings = {
        "DYN_FILE_KV": str(tmp_path / "discovery"),
        "DYN_RESPONSE_PLANE": "tcp",
        # Canary requests would reach workers the test is counting on.
        "DYN_HEALTH_CHECK_ENABLED": "false",
        "CUDA_VISIBLE_DEVICES": "",
    }

    with ExitStack() as stack:
        http_port, *rl_ports = stack.enter_context(
            reserved_ports(3, DynamoPortRange.FRONTEND.value)
        )
        http_ports = (dynamo_dynamic_ports.frontend_port, http_port)
        system_ports = dynamo_dynamic_ports.system_ports
        base = f"rollout-{uuid4().hex}"
        pools = [
            _pool(
                layout,
                name,
                namespace,
                http_ports[index],
                rl_ports[index],
                tuple(system_ports[2 * index : 2 * index + 2]),
            )
            for index, (name, namespace) in enumerate(
                (("fast", base), ("slow", f"{base}-slow"))
            )
        ]
        slow = pools[1]
        workers = [
            _worker(request, pool, index, checkpoints["v1"], settings, deadline)
            for pool in pools
            for index in range(WORKERS_PER_POOL)
        ]
        frontends = [_frontend(request, pool, settings, deadline) for pool in pools]
        # Exit runs in reverse, so the frontends stop before the workers.
        stack.enter_context(managed_processes_concurrently(*workers, *frontends))
        for pool in pools:
            _discover(pool, deadline)
        admin_urls = [url for pool in pools for url in pool.workers.values()]

        # Workers start on v1 weights; the harness declares that version.
        for url in admin_urls:
            assert _admin(url, "liveness_probe", deadline) == _ok(alive=True)
            assert _admin(url, "flush_cache", deadline) == _ok(message="Cache flushed")
            assert _admin(url, "get_weight_version", deadline) == _ok(
                version=None, version_declared=False
            )
            v1 = {"weight_version": "v1"}
            assert _admin(url, "set_weight_version", deadline, v1) == _ok(version="v1")
        assert _admin(admin_urls[0], "set_weight_version", deadline) == _error(
            "Missing 'weight_version' in body"
        )
        version_of_text = {_reference_text(pools, "v1", deadline): "v1"}

        _check_round(_rollout(pools, "round1", deadline), pools, version_of_text)

        # Weights change only while paused, and a bad pause mode is refused.
        update = {"model_path": str(checkpoints["v2"]), "weight_version": "v2"}
        for url in admin_urls:
            assert _admin(url, "update_weights_from_disk", deadline, update) == _error(
                NOT_PAUSED
            )
        assert _admin(
            admin_urls[0], "pause_generation", deadline, {"mode": "bogus"}
        ) == _error("Invalid mode 'bogus'; expected keep|wait|abort")

        # Refit one slow worker under a "keep" pause, which freezes its running
        # sample at the next token.
        kept_id = max(slow.workers)
        kept_url = slow.workers[kept_id]
        generated = _state(kept_url, deadline)["generated"]
        with ExitStack() as keep:
            executor = keep.enter_context(ThreadPoolExecutor(2))
            # The resume runs when the block ends, also after a failure, and
            # before the executor waits for the requests the pause holds.
            keep.callback(_resume, kept_url, deadline)
            frozen = executor.submit(
                _complete,
                slow,
                deadline,
                max_tokens=RUNNING_MAX_TOKENS,
                worker_id=kept_id,
            )
            _wait_until(
                lambda: _state(kept_url, deadline)["generated"] > generated,
                "the frozen sample's first token",
                deadline,
            )
            assert _admin(
                kept_url, "pause_generation", deadline, {"mode": "keep"}
            ) == _ok(message="Engine paused", mode="keep", clear_cache=False)
            # A "keep" pause accepts a new request and holds it.
            held = executor.submit(_complete, slow, deadline, worker_id=kept_id)
            _wait_until(
                lambda: _state(kept_url, deadline)["waiting"] == 2,
                "the frozen and the held request to wait at the paused worker",
                deadline,
            )
            assert not frozen.done() and not held.done()
            assert _admin(kept_url, "update_weights_from_disk", deadline, update) == (
                _ok(version="v2", version_declared=True)
            )
        # The resume let the frozen sample go on under v2, mid-sample; the held
        # request ran on v2 only.
        tokens, _ = _sample(frozen.result(), kept_id)
        switch = sum(token < TOKEN_OFFSET["v2"] for token in tokens)
        assert 0 < switch < RUNNING_MAX_TOKENS, tokens
        expected = _tokens("v1", switch) + _tokens("v2", RUNNING_MAX_TOKENS)[switch:]
        assert tokens == expected
        assert _sample(held.result(), kept_id)[0] == _tokens("v2", MAX_TOKENS)
        # The refit reached the worker that the listing pairs with kept_url, and
        # no other.
        for pool in pools:
            for worker_id in pool.workers:
                version = "v2" if worker_id == kept_id else "v1"
                _probe(pool, worker_id, version, deadline)

        # Refit every worker while a slow-pool sample is still running.
        draining_id = min(slow.workers)
        draining_url = slow.workers[draining_id]
        pause = {"mode": "wait", "clear_cache": True}
        with ThreadPoolExecutor(1 + len(admin_urls)) as executor:
            running = executor.submit(
                _complete,
                slow,
                deadline,
                max_tokens=RUNNING_MAX_TOKENS,
                worker_id=draining_id,
            )
            _wait_until(
                lambda: _state(draining_url, deadline)["in_flight"],
                "the running sample to start",
                deadline,
            )
            pauses = [
                executor.submit(_admin, url, "pause_generation", deadline, pause)
                for url in admin_urls
            ]
            # A "wait" pause fails new requests from its start, while the worker
            # drains the running sample.
            _wait_until(
                lambda: _state(draining_url, deadline)["rejecting"],
                "the drain to start",
                deadline,
            )
            _assert_rejected(_complete(slow, deadline, worker_id=draining_id))
            for future in pauses:
                assert future.result() == _ok(message="Engine paused", **pause)

            # Load v2 at once: a sample still running now would show v2 tokens
            # from here on.
            missing = {"model_path": str(tmp_path / "missing"), "weight_version": "v2"}
            failed = _admin(draining_url, "update_weights_from_disk", deadline, missing)
            assert failed["status"] == "error", failed
            assert _admin(draining_url, "update_weights_from_disk", deadline) == (
                _error("Missing 'model_path' in body")
            )
            # Neither error changed the version or ended the pause: the update
            # below needs the pause.
            assert _admin(draining_url, "get_weight_version", deadline) == _ok(
                version="v1", version_declared=True
            )
            for url in admin_urls:
                assert _admin(url, "update_weights_from_disk", deadline, update) == (
                    _ok(version="v2", version_declared=True)
                )
                assert _admin(url, "get_weight_version", deadline) == _ok(
                    version="v2", version_declared=True
                )

            # The pause waited for the running sample, so the sample is whole
            # and every one of its tokens came from the v1 weights.
            tokens, _ = _sample(running.result(), draining_id)
            assert tokens == _tokens("v1", RUNNING_MAX_TOKENS)

        # Neither pool serves until its workers resume.
        for pool in pools:
            _assert_rejected(_complete(pool, deadline))
        for url in admin_urls:
            _resume(url, deadline)
        for pool in pools:
            pool.version = "v2"
        v2_text = _reference_text(pools, "v2", deadline)
        assert v2_text not in version_of_text, v2_text
        version_of_text[v2_text] = "v2"

        _check_round(_rollout(pools, "round2", deadline), pools, version_of_text)
