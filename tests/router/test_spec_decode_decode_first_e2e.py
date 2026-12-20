# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated speculative decoding, Topology A (`decode_first`), end to end with
mocker workers: a target model whose decoders name a draft model, target prefill
workers, and draft prefill workers registered under the draft model's name.

C1: clients never see the draft model. C3: a block at an unknown version is treated
as no block and logged once. A1-A14: the frontend offers the chosen decoder the models
with a prefill worker that can push to it, runs one prefill per accepted model, and
stops every leg when any of them fails or the client leaves.

Requests name themselves with the `spec_decode_test_id:<id>` annotation and inject
faults with `spec_decode_fault:<fault>[=<n>]`. Each mocker logs when a leg of a named
request starts and ends, and a decoder logs the offer it got and what it accepted.
With a fault directory, a fault fires once per test id, so a retry succeeds.

Each A case runs a fast pass before merge and, nightly, a sweep with one frontend for
each routing mode and Migration setting against the same workers. C2 runs an older
frontend, from the venv a variable names, against these workers."""

import asyncio
import base64
import itertools
import json
import logging
import re
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import aiohttp
import pytest

from tests.router.e2e_harness import (
    DECODE_FIRST_FRONTEND_VENV,
    PLAIN_DISAGG_FRONTEND_VENV,
    TEST_PROMPT,
    allocate_frontend_ports,
    build_test_payload,
    complete_chat,
    migrates,
    older_frontend_python,
    routing_passes,
    wait_for_model_ready,
)
from tests.router.helper import get_runtime, poll_for_worker_instances, topology_env
from tests.router.mocker_process import (
    DisaggMockerProcess,
    launch_disagg_workers,
    wait_for_disagg_workers,
)
from tests.router.router_process import KVRouterProcess
from tests.utils.constants import ROUTER_MODEL_NAME

logger = logging.getLogger(__name__)

TARGET = ROUTER_MODEL_NAME
DRAFT = f"{ROUTER_MODEL_NAME}-draft"
BLOCK_SIZE = 16
REQUESTS = 3
UNKNOWN_VERSION_LOG = "Ignoring a disagg_spec_decode block at an unknown version"
BOUND_LOG = "Speculative-decoding draft set bound"

# The token the draft's prompt leaves out. A real draft drops the target's image token;
# here `<|im_start|>`, which every chat prompt of the test model carries, stands in for it,
# so that every prompt has a token to drop.
DROPPED_TOKEN = 151644
IMAGE_URL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
    "DwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
DECODE_FIRST_BLOCK = {"version": 1, "order": "decode_first"}
DRAFT_BLOCK = {"version": 1, "prompt": {"drop_token_ids": [DROPPED_TOKEN]}}
# Seconds a decoder has to accept the offer; the late-acceptance fault waits longer.
ACCEPTANCE_TIMEOUT = 2.0
LATE_ACCEPTANCE_MS = 5000

# Leg outcomes the mockers log. A leg the frontend stopped ends `cancelled`, or
# `dropped` when its stream was dropped before it ended.
STOPPED = frozenset({"cancelled", "dropped"})
# A prefill of a served request completes, or is stopped once decode has finished.
PREFILL_DONE = frozenset({"completed"}) | STOPPED

# Each test carries its own scheduling marker: the sweeps run nightly.
pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.router,
    pytest.mark.model(TARGET),
]

PREFILL_ARGS = {"speedup_ratio": 10.0, "block_size": BLOCK_SIZE, "decode_first": True}


def _frontend(
    request,
    namespace: str,
    port: int,
    router_mode: str = "kv",
    migration_limit: int = 0,
    acceptance_timeout: float = ACCEPTANCE_TIMEOUT,
    python: Optional[str] = None,
) -> KVRouterProcess:
    return KVRouterProcess(
        request,
        BLOCK_SIZE,
        port,
        namespace,
        "etcd",
        request_plane="nats",
        router_mode=router_mode,
        extra_env={
            "DYN_MIGRATION_LIMIT": str(migration_limit),
            "DYN_SPEC_DECODE_ACCEPTANCE_TIMEOUT": str(acceptance_timeout),
        },
        python=python,
    )


def _target_workers(request, namespace: str, block: dict, num_decoders: int):
    """Target prefill and decode workers; the decoders name DRAFT and carry `block`."""
    return launch_disagg_workers(
        request,
        namespace,
        "prefill_first",
        prefill_mocker_args=PREFILL_ARGS,
        decode_mocker_args={
            **PREFILL_ARGS,
            "model_role": "target",
            "draft_model": DRAFT,
            "disagg_spec_decode": block,
        },
        num_prefill_mockers=1,
        num_decode_mockers=num_decoders,
        enable_disagg_bootstrap=False,
    )


async def _serve_target(port: int) -> None:
    """Waits until the target is ready, then requires REQUESTS completions to succeed."""
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=30)
    ) as session:
        await wait_for_model_ready(session, port, TARGET)
        for _ in range(REQUESTS):
            assert await complete_chat(session, port, TARGET)


async def _check_draft_hidden(port: int) -> None:
    """The draft model is not listed, and every request naming it gets 404."""
    base = f"http://localhost:{port}/v1"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=30)
    ) as session:
        async with session.get(f"{base}/models") as response:
            assert response.status == 200
            listed = {model["id"] for model in (await response.json())["data"]}
        assert TARGET in listed
        assert DRAFT not in listed
        for path in (f"models/{DRAFT}", f"models/{DRAFT}/ready"):
            async with session.get(f"{base}/{path}") as response:
                assert response.status == 404, path
        async with session.post(
            f"{base}/chat/completions", json=build_test_payload(DRAFT)
        ) as response:
            assert response.status == 404, await response.text()


def _wait_for_log(frontend, text: str, timeout: float = 30) -> str:
    deadline = time.monotonic() + timeout
    while True:
        logs = frontend.read_logs()
        if text in logs:
            return logs
        if time.monotonic() > deadline:
            pytest.fail(f"the frontend never logged {text!r}")
        time.sleep(0.2)


@pytest.mark.pre_merge
@pytest.mark.timeout(240)
def test_draft_model_is_bound_but_hidden(request, runtime_services_dynamic_ports):
    """C1: the target links its draft model's prefill set, and serves; the draft
    model is not listed, and a request naming it gets 404."""
    namespace = "spec-decode-c1"
    frontend_port = allocate_frontend_ports(request, 1)[0]
    with ExitStack() as stack:
        frontend = stack.enter_context(_frontend(request, namespace, frontend_port))
        draft_prefill = stack.enter_context(
            DisaggMockerProcess(
                request,
                namespace=namespace,
                worker_type="prefill",
                mocker_args={
                    **PREFILL_ARGS,
                    "model_name": DRAFT,
                    "model_role": "draft",
                    "disagg_spec_decode": {"version": 1},
                },
                component_name="draft_prefill",
            )
        )
        wait_for_disagg_workers(draft_prefill, "etcd", "nats", None)
        stack.enter_context(
            _target_workers(
                request, namespace, {"version": 1, "order": "decode_first"}, 1
            )
        )
        asyncio.run(_serve_target(frontend_port))
        asyncio.run(_check_draft_hidden(frontend_port))
        logs = _wait_for_log(frontend, BOUND_LOG)
        assert DRAFT in logs
        assert UNKNOWN_VERSION_LOG not in logs


@pytest.mark.pre_merge
@pytest.mark.timeout(240)
def test_unknown_block_version_is_no_block(request, runtime_services_dynamic_ports):
    """C3: decoders whose block has a version this frontend does not know are served
    as plain decode-first decoders, and the frontend logs the version once."""
    namespace = "spec-decode-c3"
    frontend_port = allocate_frontend_ports(request, 1)[0]
    with ExitStack() as stack:
        frontend = stack.enter_context(_frontend(request, namespace, frontend_port))
        stack.enter_context(
            _target_workers(
                request, namespace, {"version": 99, "order": "decode_first"}, 2
            )
        )
        asyncio.run(_serve_target(frontend_port))
        logs = frontend.read_logs()
        assert logs.count(UNKNOWN_VERSION_LOG) == 1, "logged once for both decoders"
        assert "Linked speculative-decoding target" not in logs


# --- Topology A: what the workers log -------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_FIELD = re.compile(r"(\w+)=(\S+)")


def _log_events(text: str, message: str, test_id: str) -> list[dict[str, str]]:
    """The fields of every `message` line logged for `test_id`, in order. A field's
    first value wins over the span fields that follow it; string values lose their
    quotes."""
    events = []
    for line in _ANSI.sub("", text).splitlines():
        _, found, fields = line.partition(message)
        if not found:
            continue
        event: dict[str, str] = {}
        for key, value in _FIELD.findall(fields):
            event.setdefault(key, value.strip('"'))
        if event.get("test_id") == test_id:
            events.append(event)
    return events


@dataclass
class Leg:
    """One leg of a request, as its worker logged it."""

    where: str
    role: str
    model: str
    request_id: str
    prompt_tokens: int
    images: int
    outcome: Optional[str] = None

    @property
    def name(self) -> str:
        if self.role == "decode":
            return "decode"
        return "draft" if self.model == DRAFT else "target"


class Workers:
    """A deployment's worker processes, by label, and what their logs say."""

    def __init__(self) -> None:
        self.processes: dict[str, DisaggMockerProcess] = {}
        self.instances: Counter[str] = Counter()

    def add(self, label: str, process: DisaggMockerProcess) -> None:
        """Adds a started process once its workers are discoverable."""
        self.instances[process.component_name] += process.num_workers
        expected = self.instances[process.component_name]

        async def wait() -> None:
            runtime = get_runtime(store_backend="etcd", request_plane="nats")
            endpoint = runtime.endpoint(
                f"{process.namespace}.{process.component_name}.generate"
            )
            await poll_for_worker_instances(endpoint, expected)

        asyncio.run(wait())
        self.processes[label] = process

    def legs(self, test_id: str) -> list[Leg]:
        """Every leg of `test_id`, in log order within each worker process."""
        legs = []
        for where, process in self.processes.items():
            logs = process.read_logs()
            ended = _log_events(logs, "spec-decode leg ended", test_id)
            for event in _log_events(logs, "spec-decode leg started", test_id):
                leg = Leg(
                    where=where,
                    role=event["role"],
                    model=event["model"],
                    request_id=event["request_id"],
                    prompt_tokens=int(event["prompt_tokens"]),
                    images=int(event["images"]),
                )
                key = (leg.role, leg.model, leg.request_id)
                for index, end in enumerate(ended):
                    if (end["role"], end["model"], end["request_id"]) == key:
                        leg.outcome = ended.pop(index)["outcome"]
                        break
                legs.append(leg)
        return legs

    def stopped(self, test_id: str, timeout: float = 10) -> list[Leg]:
        """Waits until every leg of `test_id` has ended, and returns them all."""
        deadline = time.monotonic() + timeout
        while True:
            legs = self.legs(test_id)
            running = [leg for leg in legs if leg.outcome is None]
            if not running:
                return legs
            if time.monotonic() > deadline:
                pytest.fail(f"{test_id}: legs still running {timeout}s on: {running}")
            time.sleep(0.2)

    def offers(self, test_id: str) -> list[tuple[list[str], list[str]]]:
        """Each offer a decoder got for `test_id`, and what it accepted."""
        offers = []
        for process in self.processes.values():
            for event in _log_events(
                process.read_logs(), "spec-decode offer answered", test_id
            ):
                offers.append(
                    (json.loads(event["offered"]), json.loads(event["accepted"]))
                )
        return offers


def _by_name(legs: list[Leg]) -> dict[str, list[Leg]]:
    named: dict[str, list[Leg]] = {}
    for leg in legs:
        named.setdefault(leg.name, []).append(leg)
    return named


def _check_legs(legs: list[Leg], expected: Mapping[str, Any]) -> None:
    """One leg per expected name, none other, each ending as expected: an outcome,
    or a set of outcomes."""
    named = _by_name(legs)
    assert sorted(named) == sorted(expected), legs
    for name, outcome in expected.items():
        allowed = {outcome} if isinstance(outcome, str) else outcome
        assert len(named[name]) == 1, legs
        assert named[name][0].outcome in allowed, legs


def _check_served(legs: list[Leg], prefills: list[str]) -> None:
    """Decode completed, and exactly the `prefills` ran."""
    _check_legs(
        legs, {"decode": "completed", **{name: PREFILL_DONE for name in prefills}}
    )


def _models(prefills: list[str]) -> list[str]:
    return [TARGET if name == "target" else DRAFT for name in prefills]


# --- Topology A: requests -------------------------------------------------------------


def _payload(
    test_id: str,
    annotations: tuple[str, ...] = (),
    *,
    stream: bool = False,
    max_tokens: int = 10,
    content: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "model": TARGET,
        "messages": [{"role": "user", "content": content or TEST_PROMPT}],
        "stream": stream,
        "max_tokens": max_tokens,
        "nvext": {"annotations": [f"spec_decode_test_id:{test_id}", *annotations]},
    }


async def _post(port: int, path: str, payload: dict[str, Any]) -> tuple[int, str]:
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=60)
    ) as session:
        async with session.post(
            f"http://localhost:{port}/v1/{path}", json=payload
        ) as response:
            return response.status, await response.text()


def _send(
    port: int,
    test_id: str,
    *annotations: str,
    content: Optional[str] = None,
    max_tokens: int = 10,
) -> tuple[int, str]:
    """One non-streaming chat completion; returns its status and body."""
    payload = _payload(test_id, annotations, content=content, max_tokens=max_tokens)
    return asyncio.run(_post(port, "chat/completions", payload))


def _send_image(port: int, test_id: str, text: str) -> tuple[int, str]:
    """A chat completion with one image, in a message of its own."""
    payload = _payload(test_id, content=text)
    payload["messages"].append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe it."},
                {"type": "image_url", "image_url": {"url": IMAGE_URL}},
            ],
        }
    )
    return asyncio.run(_post(port, "chat/completions", payload))


async def _ready(ports: list[int]) -> None:
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=30)
    ) as session:
        for port in ports:
            await wait_for_model_ready(session, port, TARGET)


def _wait_for_offer(
    workers: Workers, port: int, test_id: str, models: list[str], timeout: float = 30
) -> None:
    """Sends requests until decoders are offered `models`, as discovery catches up."""
    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        probe = f"{test_id}-probe{attempt}"
        status, body = _send(port, probe)
        assert status == 200, f"{probe}: {body}"
        offers = workers.offers(probe)
        if offers and offers[0][0] == models:
            return
        if time.monotonic() > deadline:
            pytest.fail(f"decoders were never offered {models}; last offer {offers}")
        attempt += 1
        time.sleep(0.5)


# --- Topology A: deployments ----------------------------------------------------------


def _start_frontends(
    request, stack: ExitStack, namespace: str, frontends: Mapping[str, dict]
) -> dict[str, KVRouterProcess]:
    ports = allocate_frontend_ports(request, len(frontends))
    return {
        label: stack.enter_context(_frontend(request, namespace, port, **options))
        for (label, options), port in zip(frontends.items(), ports)
    }


def _decoders(
    request,
    namespace: str,
    *,
    num: int = 1,
    speedup: float = 10.0,
    fault_dir=None,
    env: Optional[dict[str, str]] = None,
    label: Optional[str] = None,
) -> DisaggMockerProcess:
    return DisaggMockerProcess(
        request,
        namespace=namespace,
        worker_type="decode",
        mocker_args={
            **PREFILL_ARGS,
            "speedup_ratio": speedup,
            "model_role": "target",
            "draft_model": DRAFT,
            "disagg_spec_decode": DECODE_FIRST_BLOCK,
            "spec_decode_fault_dir": fault_dir,
        },
        num_mockers=num,
        env_overrides=env,
        log_label=label,
    )


def _target_prefill(
    request,
    namespace: str,
    *,
    speedup: float = 10.0,
    fault_dir=None,
    env: Optional[dict[str, str]] = None,
    label: Optional[str] = None,
    plain_prefill: bool = False,
) -> DisaggMockerProcess:
    return DisaggMockerProcess(
        request,
        namespace=namespace,
        worker_type="prefill",
        mocker_args={
            **PREFILL_ARGS,
            "speedup_ratio": speedup,
            "spec_decode_fault_dir": fault_dir,
            "spec_decode_plain_prefill": plain_prefill,
        },
        env_overrides=env,
        log_label=label,
    )


def _draft_prefill(
    request,
    namespace: str,
    *,
    block: Optional[dict] = None,
    speedup: float = 10.0,
    fault_dir=None,
    env: Optional[dict[str, str]] = None,
    label: Optional[str] = None,
) -> DisaggMockerProcess:
    return DisaggMockerProcess(
        request,
        namespace=namespace,
        worker_type="prefill",
        mocker_args={
            **PREFILL_ARGS,
            "speedup_ratio": speedup,
            "model_name": DRAFT,
            "model_role": "draft",
            "disagg_spec_decode": block or DRAFT_BLOCK,
            "spec_decode_fault_dir": fault_dir,
        },
        component_name="draft_prefill",
        env_overrides=env,
        log_label=label,
    )


def _wait_bound(frontends: Mapping[str, KVRouterProcess]) -> None:
    """Waits until every frontend serves the target and has bound its draft set."""
    asyncio.run(_ready([frontend.port for frontend in frontends.values()]))
    for frontend in frontends.values():
        _wait_for_log(frontend, BOUND_LOG)
    # Prefill workers reach the offer through discovery; let it settle.
    time.sleep(1)


def _deploy(
    request,
    stack: ExitStack,
    tmp_path,
    namespace: str,
    frontends: Mapping[str, dict],
    *,
    speedup: float = 10.0,
    plain_prefill: bool = False,
    older: bool = False,
) -> tuple[dict[str, int], Workers]:
    """Frontends, two target decoders, a target prefill worker and a draft prefill
    worker whose card has a drop list; faults fire once per test id. Returns each
    frontend's port, and the workers. Older frontends are only waited for to serve
    the target: they bind no draft set."""
    fault_dir = tmp_path / "faults"
    fault_dir.mkdir()
    started = _start_frontends(request, stack, namespace, frontends)
    workers = Workers()
    options = {"speedup": speedup, "fault_dir": fault_dir}
    workers.add(
        "draft_prefill",
        stack.enter_context(_draft_prefill(request, namespace, **options)),
    )
    workers.add(
        "target_prefill",
        stack.enter_context(
            _target_prefill(request, namespace, plain_prefill=plain_prefill, **options)
        ),
    )
    workers.add(
        "decoders",
        stack.enter_context(_decoders(request, namespace, num=2, **options)),
    )
    if older:
        asyncio.run(_ready([frontend.port for frontend in started.values()]))
    else:
        _wait_bound(started)
    return {label: frontend.port for label, frontend in started.items()}, workers


# --- Topology A: cases ----------------------------------------------------------------


@pytest.mark.parametrize("frontends", routing_passes(["kv-off"], 240, 300))
def test_each_accepted_model_gets_a_prefill_of_its_own(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A1: the decoder accepts both models: one prefill in each model's pool, and
    tokens returned. A2: it accepts the target only, the draft only, or none: one,
    one or zero prefills."""
    with ExitStack() as stack:
        ports, workers = _deploy(request, stack, tmp_path, "spec-decode-a1", frontends)
        for label, port in ports.items():
            test_id = f"a1-{label}"
            status, body = _send(port, test_id)
            assert status == 200, f"{test_id}: {body}"
            assert json.loads(body)["choices"][0]["message"]["content"]
            legs = workers.stopped(test_id)
            _check_served(legs, ["target", "draft"])
            assert workers.offers(test_id) == [([TARGET, DRAFT], [TARGET, DRAFT])]
            assert {leg.name: leg.where for leg in legs} == {
                "decode": "decoders",
                "target": "target_prefill",
                "draft": "draft_prefill",
            }

            for mode, prefills in (
                ("target", ["target"]),
                ("draft", ["draft"]),
                ("none", []),
            ):
                test_id = f"a2-{mode}-{label}"
                status, body = _send(port, test_id, f"spec_decode_accept:{mode}")
                assert status == 200, f"{test_id}: {body}"
                _check_served(workers.stopped(test_id), prefills)
                assert workers.offers(test_id) == [
                    ([TARGET, DRAFT], _models(prefills))
                ], test_id


# Each failure case: its fault, the status without Migration, and how the first
# attempt's legs end. With Migration, the first attempt ends the same way, and a retry
# with a new offer and new prefills serves the request.
#
# Requests that fail ask for enough tokens that decode is still running when it is
# stopped.
FAILING_MAX_TOKENS = 300
FAILURES: dict[str, tuple[str, int, Mapping[str, Any]]] = {
    "a5": ("decoder_refuse", 529, {"decode": "refused"}),
    "a6": (
        f"decoder_delay_accept={LATE_ACCEPTANCE_MS}",
        529,
        {"decode": STOPPED},
    ),
    "a7": (
        "draft_prefill_fail",
        503,
        {"decode": STOPPED, "target": PREFILL_DONE, "draft": "refused"},
    ),
    "a8": (
        "decoder_fail_after=2",
        503,
        {"decode": "failed", "target": PREFILL_DONE, "draft": PREFILL_DONE},
    ),
}


@pytest.mark.parametrize("frontends", routing_passes(["kv-off", "kv-on"], 300, 600))
def test_failures_with_and_without_migration(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A5: decoder full at the offer: 529. A6: acceptance late: 529. A7: the draft
    prefill fails after the acceptance: decode and the target prefill stopped, 503.
    A8: the decoder dies during tokens: prefills stopped, 503. With Migration, each
    is retried with a new offer and served."""
    with ExitStack() as stack:
        ports, workers = _deploy(request, stack, tmp_path, "spec-decode-a5", frontends)
        for (case, (fault, status_off, first_attempt)), (
            label,
            port,
        ) in itertools.product(FAILURES.items(), ports.items()):
            # A refused decoder answers no offer.
            offers = 0 if case == "a5" else 1
            test_id = f"{case}-{label}"
            status, body = _send(
                port,
                test_id,
                f"spec_decode_fault:{fault}",
                max_tokens=FAILING_MAX_TOKENS,
            )
            if not migrates(label):
                assert status == status_off, f"{test_id}: {status} {body}"
                _check_legs(workers.stopped(test_id), first_attempt)
                assert len(workers.offers(test_id)) == offers, f"{test_id}: retried"
                continue

            assert status == 200, f"{test_id}: {status} {body}"
            named = _by_name(workers.stopped(test_id))
            assert sorted(named) == ["decode", "draft", "target"], named
            # Within a worker, the first attempt's leg is logged before the retry's.
            first = {name: legs[0] for name, legs in named.items() if len(legs) > 1}
            retry = {name: legs[-1] for name, legs in named.items()}
            assert sorted(first) == sorted(first_attempt), named
            _check_legs(list(first.values()), first_attempt)
            _check_served(list(retry.values()), ["target", "draft"])
            assert workers.offers(test_id)[offers:] == [
                ([TARGET, DRAFT], [TARGET, DRAFT])
            ], f"{test_id}: {workers.offers(test_id)}"


@pytest.mark.parametrize("frontends", routing_passes(["kv-off", "kv-on"], 240, 300))
def test_acceptance_outside_the_format_is_not_retried(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A10: an acceptance naming a model that was not offered, or at an unknown
    version, fails with 502, and Migration does not retry it."""
    with ExitStack() as stack:
        ports, workers = _deploy(request, stack, tmp_path, "spec-decode-a10", frontends)
        for fault in ("decoder_accept_unoffered", "decoder_accept_version=2"):
            for label, port in ports.items():
                test_id = f"a10-{fault.split('=')[0]}-{label}"
                status, body = _send(
                    port,
                    test_id,
                    f"spec_decode_fault:{fault}",
                    max_tokens=FAILING_MAX_TOKENS,
                )
                assert status == 502, f"{test_id}: {status} {body}"
                _check_legs(workers.stopped(test_id), {"decode": STOPPED})
                assert len(workers.offers(test_id)) == 1, f"{test_id}: retried"


async def _leave(
    port: int,
    test_id: str,
    annotations: tuple[str, ...],
    *,
    chunks: int,
    max_tokens: int,
) -> None:
    """Streams a request and leaves: after `chunks` data chunks or, with `chunks=0`,
    after a second without any."""
    payload = _payload(test_id, annotations, stream=True, max_tokens=max_tokens)
    async with aiohttp.ClientSession() as session:

        async def read() -> None:
            async with session.post(
                f"http://localhost:{port}/v1/chat/completions", json=payload
            ) as response:
                assert response.status == 200, await response.text()
                seen = 0
                async for line in response.content:
                    if line.startswith(b"data:"):
                        seen += 1
                        if seen >= chunks:
                            response.close()
                            return
                pytest.fail(f"{test_id}: the stream ended before the client left")

        if chunks:
            await asyncio.wait_for(read(), timeout=30)
        else:
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(read(), timeout=1)


# A long acceptance limit, so that only the client's leaving stops decode.
@pytest.mark.parametrize(
    "frontends", routing_passes(["kv-off"], 240, 300, acceptance_timeout=60)
)
def test_the_client_leaving_stops_every_leg(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A9: the client leaves before the acceptance, during the prefills, or during
    the tokens; every leg stops at once."""
    cases = {
        # Before the acceptance, which comes long after the client leaves: decode is
        # stopped, and no prefill starts.
        "a9-acceptance": (("spec_decode_fault:decoder_delay_accept=30000",), 0),
        # During the prefills: the draft's prefill is still waiting.
        "a9-prefills": (("spec_decode_fault:draft_prefill_delay=30000",), 1),
        # During the tokens.
        "a9-tokens": ((), 5),
    }
    expected = {
        "a9-acceptance": {"decode": STOPPED},
        "a9-prefills": {"decode": STOPPED, "target": PREFILL_DONE, "draft": STOPPED},
        "a9-tokens": {"decode": STOPPED, "target": PREFILL_DONE, "draft": PREFILL_DONE},
    }
    with ExitStack() as stack:
        # Slow workers, so that decode is still running when the client leaves.
        ports, workers = _deploy(
            request, stack, tmp_path, "spec-decode-a9", frontends, speedup=1.0
        )
        for (case, (annotations, chunks)), (label, port) in itertools.product(
            cases.items(), ports.items()
        ):
            test_id = f"{case}-{label}"
            asyncio.run(
                _leave(port, test_id, annotations, chunks=chunks, max_tokens=2000)
            )
            # Far sooner than any of these legs would end by itself.
            _check_legs(workers.stopped(test_id, timeout=3), expected[case])


@pytest.mark.parametrize("frontends", routing_passes(["kv-off"], 300, 360))
def test_models_without_prefill_workers_are_not_offered(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A4: no prefill workers at all: the model is ready, the offer is empty, and the
    request is served. A3: no draft prefill workers: the offer lists the target only.
    A14: without a drop list on the draft's cards, a prompt with images gets 400."""
    namespace = "spec-decode-a3"
    with ExitStack() as stack:
        started = _start_frontends(request, stack, namespace, frontends)
        ports = {label: frontend.port for label, frontend in started.items()}
        workers = Workers()
        workers.add("decoders", stack.enter_context(_decoders(request, namespace)))
        asyncio.run(_ready(list(ports.values())))
        for label, port in ports.items():
            test_id = f"a4-{label}"
            status, body = _send(port, test_id)
            assert status == 200, f"{test_id}: {body}"
            _check_served(workers.stopped(test_id), [])
            assert workers.offers(test_id) == [([], [])], test_id

        workers.add(
            "target_prefill", stack.enter_context(_target_prefill(request, namespace))
        )
        for label, port in ports.items():
            test_id = f"a3-{label}"
            _wait_for_offer(workers, port, test_id, [TARGET])
            status, body = _send(port, test_id)
            assert status == 200, f"{test_id}: {body}"
            _check_served(workers.stopped(test_id), ["target"])
            assert workers.offers(test_id) == [([TARGET], [TARGET])], test_id

        workers.add(
            "draft_prefill",
            stack.enter_context(
                _draft_prefill(request, namespace, block={"version": 1})
            ),
        )
        for label, port in ports.items():
            _wait_for_log(started[label], BOUND_LOG)
            _wait_for_offer(workers, port, f"a14-text-{label}", [TARGET, DRAFT])
            test_id = f"a14-images-{label}"
            status, body = _send_image(port, test_id, "Here is a picture:")
            assert status == 400, f"{test_id}: {body}"
            assert "does not take images" in body, body
            assert workers.legs(test_id) == []


# KV-transfer domains: which prefill workers each holds, besides one target decoder.
ZONES = {
    "zone-a": ["target", "draft"],
    "zone-b": ["target"],
    "zone-c": ["draft"],
}


def _decoder_zone(legs: list[Leg], test_id: str) -> str:
    decoders = [leg.where for leg in legs if leg.name == "decode"]
    assert len(decoders) == 1, f"{test_id}: {legs}"
    return decoders[0].split("/")[-1]


@pytest.mark.parametrize(
    "frontends",
    routing_passes(["kv-off", "round-robin-off", "random-off"], 420, 720),
)
def test_kv_transfer_domains_and_images(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A11: in KV, round-robin and random routing, the offer and every prefill stay in
    the chosen decoder's KV-transfer domain; a domain without a draft prefill worker
    leaves the draft out of the offer. A12: with a drop list, a prompt with images
    reaches the target's prefill whole and the draft's prefill without the dropped
    tokens or the image. A13: a prompt with images and no target prefill worker in
    the decoder's domain gets 503 before decode is dispatched; with Migration, a
    retry may find a decoder whose domain has one. A14: video, audio and prompt
    embeddings get 400."""
    namespace = "spec-decode-a11"
    with ExitStack() as stack:
        started = _start_frontends(request, stack, namespace, frontends)
        workers = Workers()
        for zone, prefills in ZONES.items():
            env = topology_env(tmp_path, zone, {"zone": zone})
            if "draft" in prefills:
                process = _draft_prefill(
                    request, namespace, env=env, label=f"draft-{zone}"
                )
                workers.add(f"draft_prefill/{zone}", stack.enter_context(process))
            if "target" in prefills:
                process = _target_prefill(request, namespace, env=env, label=zone)
                workers.add(f"target_prefill/{zone}", stack.enter_context(process))
            process = _decoders(request, namespace, env=env, label=zone)
            workers.add(f"decoders/{zone}", stack.enter_context(process))
        _wait_bound(started)

        for label, frontend in started.items():
            _check_domains_and_images(workers, label, frontend.port)


def _check_domains_and_images(workers: Workers, label: str, port: int) -> None:
    """A11-A14 through the frontend `label` names."""
    # A11: text prompts, distinct so that KV routing spreads them.
    zones: Counter[str] = Counter()
    for index in range(12):
        test_id = f"a11-{label}-{index}"
        content = f"{index} {label}: {TEST_PROMPT}"
        status, body = _send(port, test_id, content=content)
        assert status == 200, f"{test_id}: {body}"
        legs = workers.stopped(test_id)
        zone = _decoder_zone(legs, test_id)
        zones[zone] += 1
        _check_served(legs, ZONES[zone])
        assert all(leg.where.endswith(zone) for leg in legs), legs
        models = _models(ZONES[zone])
        assert workers.offers(test_id) == [(models, models)], test_id
    if label.startswith("round-robin"):
        assert set(zones) == set(ZONES), zones

    # A12 and A13: prompts with images. Round robin gives each decoder some.
    refused, served_with_draft = 0, 0
    for index in range(6):
        test_id = f"a12-{label}-{index}"
        status, body = _send_image(port, test_id, f"Picture {index}:")
        if status == 503:
            # A13: the decoder's domain has no target prefill worker; with Migration,
            # neither had the retries'.
            refused += 1
            assert workers.legs(test_id) == [], f"{test_id}: decode dispatched"
            continue
        assert status == 200, f"{test_id}: {status} {body}"
        legs = workers.stopped(test_id)
        zone = _decoder_zone(legs, test_id)
        assert zone != "zone-c", f"{test_id}: served without a target prefill"
        _check_served(legs, ZONES[zone])
        named = {leg.name: leg for leg in legs}
        assert named["decode"].images == named["target"].images == 1, legs
        assert named["target"].prompt_tokens == named["decode"].prompt_tokens
        if "draft" in named:
            # The mocker refuses a draft prompt that still has a dropped token.
            served_with_draft += 1
            assert named["draft"].images == 0, legs
            assert named["draft"].prompt_tokens < named["target"].prompt_tokens
    if label == "round-robin-off":
        assert refused >= 1, "no image prompt reached a decoder in zone-c"
        assert served_with_draft >= 1, "no image prompt reached a decoder in zone-a"

    # A14: input the draft cannot take.
    for kind in ("video", "audio"):
        test_id = f"a14-{kind}-{label}"
        payload = _payload(test_id)
        part = {"url": f"https://example.com/clip.{kind}"}
        payload["messages"].append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "And this?"},
                    {"type": f"{kind}_url", f"{kind}_url": part},
                ],
            }
        )
        status, body = asyncio.run(_post(port, "chat/completions", payload))
        assert status == 400, f"{test_id}: {status} {body}"
        assert "speculative decoding does not take" in body, body
        assert workers.legs(test_id) == []
    payload = {
        "model": TARGET,
        "prompt_embeds": base64.b64encode(bytes(128)).decode(),
        "max_tokens": 4,
    }
    status, body = asyncio.run(_post(port, "completions", payload))
    assert status == 400, f"a14-embeds-{label}: {status} {body}"
    assert "does not take prompt embeddings" in body, body


# --- C2: older frontends --------------------------------------------------------------


async def _draft_listing(port: int) -> tuple[list[str], int, str]:
    """The models a frontend lists, and the status and body of a request naming the
    draft model."""
    base = f"http://localhost:{port}/v1"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=30)
    ) as session:
        async with session.get(f"{base}/models") as response:
            assert response.status == 200
            listed = sorted(model["id"] for model in (await response.json())["data"])
        async with session.post(
            f"{base}/chat/completions", json=build_test_payload(DRAFT)
        ) as response:
            return listed, response.status, await response.text()


def _describe(legs: list[Leg]) -> list[str]:
    return [f"{leg.name}@{leg.where}:{leg.outcome}" for leg in legs]


def _check_prefill_first(workers: Workers, test_id: str, status: int, body: str):
    """A request an older frontend served ran the target's prefill, whose result the
    decoder took: a decode-first decoder that decoded with no prefill at all would
    have counted the prompt's KV as pushed. Returns the legs."""
    legs = workers.stopped(test_id)
    logger.info(
        "C2 %s: status %s, legs %s, offers %s, body %s",
        test_id,
        status,
        _describe(legs),
        workers.offers(test_id),
        body[:200],
    )
    if status == 200:
        assert json.loads(body)["choices"][0]["message"]["content"], body
        _check_legs(legs, {"decode": "completed", "target": PREFILL_DONE})
        assert workers.offers(test_id) == [], f"{test_id}: an older frontend offered"
    return legs


def _check_draft_unlisted(port: int, test_id: str) -> None:
    """An older frontend lists the target, not the draft model, and does not serve a
    request naming the draft: it knows the draft only by its prefill workers' set."""
    listed, status, body = asyncio.run(_draft_listing(port))
    logger.info(
        "C2 %s: listed %s; a request naming %s: %s %s",
        test_id,
        listed,
        DRAFT,
        status,
        body[:200],
    )
    assert TARGET in listed, listed
    assert DRAFT not in listed, listed
    # The frontends this was run with answer 503, "not ready": the draft has no decoder.
    assert status in (404, 503), f"{test_id}: {status} {body}"


def _settle(workers: Workers, port: int, test_id: str, timeout: float = 30) -> None:
    """Sends requests until the frontend's prefill routing is active: a request no
    longer gets 503. A request served meanwhile must have run its prefill."""
    deadline = time.monotonic() + timeout
    for attempt in itertools.count():
        probe = f"{test_id}-probe{attempt}"
        status, body = _send(port, probe)
        _check_prefill_first(workers, probe, status, body)
        if status != 503:
            return
        if time.monotonic() > deadline:
            pytest.fail(f"{test_id}: still 503 after {timeout}s: {body}")
        time.sleep(0.5)


@pytest.mark.nightly
@pytest.mark.timeout(240)
def test_a_decode_first_frontend_admits_the_target_only(
    request, runtime_services_dynamic_ports, tmp_path
):
    """C2: a frontend with decode-first disaggregation but no speculative decoding
    sends the decoders no offer, so each admits the target alone, whose prefill is the
    only one: the request is served. The draft model is not listed."""
    python = older_frontend_python(DECODE_FIRST_FRONTEND_VENV)
    with ExitStack() as stack:
        ports, workers = _deploy(
            request,
            stack,
            tmp_path,
            "spec-decode-c2-a",
            {"older": {"python": python}},
            older=True,
        )
        port = ports["older"]
        _settle(workers, port, "c2-a")
        for index in range(REQUESTS):
            test_id = f"c2-a-{index}"
            status, body = _send(port, test_id)
            assert status == 200, f"{test_id}: {status} {body}"
            legs = _check_prefill_first(workers, test_id, status, body)
            assert {leg.name: leg.where for leg in legs} == {
                "decode": "decoders",
                "target": "target_prefill",
            }
        _check_draft_unlisted(port, "c2-a")


@pytest.mark.nightly
@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "plain_prefill", [True, False], ids=["plain-prefill", "refused-prefill"]
)
def test_a_frontend_from_before_decode_first(
    request, runtime_services_dynamic_ports, tmp_path, plain_prefill
):
    """C2: a frontend from before decode-first disaggregation runs the target's prefill
    first, without an admission, then decode with the prefill's result; it never offers
    the draft. A prefill worker that runs such a prefill as a plain one serves the
    request, its decoder computing the prompt's KV itself; one that refuses it fails the
    request with an error naming the missing admission. Never wrong output. The draft
    model is not listed."""
    python = older_frontend_python(PLAIN_DISAGG_FRONTEND_VENV)
    with ExitStack() as stack:
        ports, workers = _deploy(
            request,
            stack,
            tmp_path,
            "spec-decode-c2-plain",
            {"older": {"python": python}},
            plain_prefill=plain_prefill,
            older=True,
        )
        port = ports["older"]
        _settle(workers, port, "c2-plain")
        for index in range(REQUESTS):
            test_id = f"c2-plain-{index}"
            status, body = _send(port, test_id)
            legs = _check_prefill_first(workers, test_id, status, body)
            if plain_prefill:
                assert status == 200, f"{test_id}: {status} {body}"
                assert {leg.name: leg.where for leg in legs} == {
                    "decode": "decoders",
                    "target": "target_prefill",
                }
            else:
                assert status == 400, f"{test_id}: {status} {body}"
                assert "needs a decode admission" in body, body
                assert legs == [], f"{test_id}: {legs}"
        _check_draft_unlisted(port, "c2-plain")
