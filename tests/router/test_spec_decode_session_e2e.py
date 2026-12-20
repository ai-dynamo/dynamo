# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated speculative decoding, Topology B (`session`), end to end: a target model
whose mocker decoders are each paired with a draft decoder, a target prefill mocker, and for
each draft decoder an adapter in front of a fake session service.

B1-B11: the frontend opens a session on an adapter paired with a live decoder while the
target prefill runs, dispatches decode with the session's descriptor to a decoder paired
with the session's draft decoder, and stops the session when decode ends, or every leg when
any of them fails or the client leaves. The target prefill is the exception: before decode,
it is stopped only when it can stop at any time, which the mocker's cannot. It completes,
and a decode leg sent stopped frees the KV it staged. Other cases check what the session
protocol carries: the seed, the token limit, the cache salt and the draft prefill server's
address; and how the adapter handles a stale "full", a request the draft decoder will never
take, a session it never releases, and a standby rank.

Requests name themselves with `spec_decode_test_id:<id>`. Mocker faults come from
`spec_decode_fault:<fault>[=<n>]` annotations. The session protocol's open line carries no
annotations, so session service faults come from a plan file keyed by the request's seed
(`dynamo.spec_decode_adapter.faults`): every request carries a seed of its own, and its plan
names it in the fake services' logs. With the shared fault directory each fault fires once
per request, so a retry succeeds. Every case checks the status, which legs ran and how they
ended, that every session the services opened has ended, and that the adapters' admission
permits are back to zero.

These cases read the fake services' logs and plans, so they run against the fake services
only; the fake's own tests (`dynamo.spec_decode_adapter.tests`) can run against another
session service.

Each B case runs a fast pass before merge and, nightly, a sweep with one frontend for each
routing mode and Migration setting against the same workers. C2 runs an older frontend,
from the venv a variable names, against these workers."""

import asyncio
import itertools
import json
import logging
import os
import re
import struct
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional
from urllib.error import HTTPError
from urllib.request import urlopen

import aiohttp
import pytest
from huggingface_hub import hf_hub_download

from dynamo.spec_decode_adapter.faults import (
    CLOSE_AFTER_PREFILLED,
    FULL,
    INVALID,
    NEVER_RELEASE,
    SLOW_PREFILLED,
    SLOW_READY,
    write_plan,
)
from tests.router.e2e_harness import (
    DECODE_FIRST_FRONTEND_VENV,
    PLAIN_DISAGG_FRONTEND_VENV,
    ROUTING_MODES,
    SWEEP,
    TEST_PROMPT,
    allocate_frontend_ports,
    build_test_payload,
    frontend_options,
    migrates,
    older_frontend_python,
    routing_passes,
    wait_for_model_ready,
)
from tests.router.helper import get_runtime, poll_for_worker_instances, topology_env
from tests.router.mocker_process import DisaggMockerProcess
from tests.router.router_process import KVRouterProcess
from tests.utils.constants import ROUTER_MODEL_NAME, DynamoPortRange
from tests.utils.managed_process import ManagedProcess
from tests.utils.port_utils import allocate_ports, deallocate_ports

logger = logging.getLogger(__name__)

TARGET = ROUTER_MODEL_NAME
DRAFT = f"{ROUTER_MODEL_NAME}-draft"
BLOCK_SIZE = 16
SESSION_BLOCK = {"version": 1, "order": "session"}
# The context length the target decoders publish: a session target needs one, to fill a
# request's missing max_tokens.
DECODER_CONTEXT_LENGTH = 4096
# S: the sessions each draft decoder, and so each adapter, takes at once.
SESSIONS = 2
ADAPTER_COMPONENT = "spec_decode_adapter"
SERVER_COMPONENT = "spec_decode_draft_prefill"
BOUND_LOG = "Speculative-decoding draft set bound"
# The frontend's wait for "ready", in the deployments that test it.
SESSION_TIMEOUT = 2.0
# How long a frontend holds back a worker that refused it as overloaded, in seconds.
OVERLOAD_LEASE = 1.0
# The test id the fake services log for a request without a session plan: one whose seed
# the frontend filled in.
UNPLANNED = "-"

# Leg outcomes. A mocker leg the frontend stopped ends `cancelled`, or `dropped` when its
# stream was dropped before it ended; a prefill of a served request completes.
STOPPED = frozenset({"cancelled", "dropped"})
PREFILL_DONE = frozenset({"completed"}) | STOPPED
# How the legs of a served request end.
SERVED = {"target": "completed", "session": "released", "decode": "completed"}

PREFILL_ARGS = {"speedup_ratio": 10.0, "block_size": BLOCK_SIZE}

# Each test carries its own scheduling marker: the sweeps run nightly.
pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.router,
    pytest.mark.model(TARGET),
]


# --- What the processes log -----------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_FIELD = re.compile(r"(\w+)=(\S+)")


def _log_events(text: str, message: str, test_id: str) -> list[dict[str, str]]:
    """The fields of every `message` line logged for `test_id`, in order. A field's first
    value wins over the span fields that follow it; string values lose their quotes."""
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
    """One leg of a request, as its worker logged it: the target's prefill or decode, or
    the session request an adapter served."""

    where: str
    role: str
    request_id: str
    outcome: Optional[str] = None
    # A session leg's opens on the session service, the adapter's retries included.
    attempts: Optional[str] = None

    @property
    def name(self) -> str:
        return {"prefill": "target", "session": "session"}.get(self.role, self.role)

    @property
    def draft_decoder(self) -> str:
        """The draft decoder of the adapter or decoder that ran the leg."""
        return self.where.split("/")[-1]


@dataclass
class ServiceSession:
    """A session a fake service took for a request."""

    draft_decoder: str
    session: str
    ready: bool
    outcome: Optional[str]


@dataclass
class OpenLine:
    """An open line a fake service received, with its fields as logged: compact JSON, a
    string without its quotes."""

    draft_decoder: str
    fields: dict[str, str]


def _metric_values(port: int, name: str) -> list[float]:
    with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        text = response.read().decode()
    return [
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith(name) and not line.startswith("#")
    ]


class Deployment:
    """A Topology B deployment: frontends, workers and fake session services, by label,
    and what their logs say."""

    def __init__(self, request, stack: ExitStack, tmp_path, namespace: str) -> None:
        self.request = request
        self.stack = stack
        self.namespace = namespace
        self.tmp_path = tmp_path
        self.fault_dir = tmp_path / "faults"
        self.fault_dir.mkdir()
        # Each KV-transfer domain's worker environment, by domain.
        self._zones: dict[str, dict[str, str]] = {}
        self.frontends: dict[str, KVRouterProcess] = {}
        self.processes: dict[str, Any] = {}
        # Each adapter's metrics port, by draft decoder.
        self.adapter_ports: dict[str, int] = {}
        self._instances: Counter[str] = Counter()
        # Each request's seed, by test id: what its session plan is keyed by.
        self.seeds: dict[str, int] = {}
        self._next_seed = itertools.count(1000)

    # Processes ------------------------------------------------------------------------

    def _ports(self, count: int, base: DynamoPortRange) -> list[int]:
        ports = allocate_ports(count, base.value)
        self.request.addfinalizer(lambda: deallocate_ports(ports))
        return ports

    def start_frontends(self, frontends: Mapping[str, dict]) -> None:
        ports = allocate_frontend_ports(self.request, len(frontends))
        for (label, options), port in zip(frontends.items(), ports):
            self.frontends[label] = self.stack.enter_context(
                _frontend(self.request, self.namespace, port, **options)
            )

    def port(self, label: str) -> int:
        return self.frontends[label].port

    def _wait_registered(self, component: str, count: int) -> None:
        self._instances[component] += count
        expected = self._instances[component]

        async def wait() -> None:
            runtime = get_runtime(store_backend="etcd", request_plane="nats")
            endpoint = runtime.endpoint(f"{self.namespace}.{component}.generate")
            await poll_for_worker_instances(endpoint, expected)

        asyncio.run(wait())

    def add_target_prefill(
        self, *, num: int = 1, speedup: float = 10.0, zone: Optional[str] = None
    ) -> None:
        """`num` target prefill workers, in the KV-transfer domain `zone` if any."""
        process = DisaggMockerProcess(
            self.request,
            namespace=self.namespace,
            worker_type="prefill",
            mocker_args={
                **PREFILL_ARGS,
                "speedup_ratio": speedup,
                "spec_decode_fault_dir": self.fault_dir,
            },
            num_mockers=num,
            env_overrides=self._zone_env(zone),
            log_label=zone,
        )
        label = f"target_prefill/{zone}" if zone else "target_prefill"
        self.processes[label] = self.stack.enter_context(process)
        self._wait_registered(process.component_name, process.num_workers)

    def _zone_env(self, zone: Optional[str]) -> Optional[dict[str, str]]:
        """The environment that puts a worker in the KV-transfer domain `zone`."""
        if zone is None:
            return None
        if zone not in self._zones:
            self._zones[zone] = topology_env(self.tmp_path, zone, {"zone": zone})
        return self._zones[zone]

    def add_decoders(
        self,
        draft_decoder: str,
        *,
        num: int = 1,
        block: Optional[dict] = None,
        speedup: float = 10.0,
        zone: Optional[str] = None,
    ) -> None:
        """`num` target decoders paired with `draft_decoder`, in the KV-transfer domain
        `zone` if any."""
        process = DisaggMockerProcess(
            self.request,
            namespace=self.namespace,
            worker_type="decode",
            mocker_args={
                **PREFILL_ARGS,
                "speedup_ratio": speedup,
                "max_model_len": DECODER_CONTEXT_LENGTH,
                "model_role": "target",
                "draft_model": DRAFT,
                "disagg_spec_decode": block or SESSION_BLOCK,
                "spec_decode_draft_decoder": draft_decoder,
                "spec_decode_fault_dir": self.fault_dir,
            },
            num_mockers=num,
            env_overrides=self._zone_env(zone),
            log_label=draft_decoder,
        )
        self.processes[f"decoders/{draft_decoder}"] = self.stack.enter_context(process)
        self._wait_registered(process.component_name, process.num_workers)

    def add_draft_decoder(
        self,
        draft_decoder: str,
        *,
        release_timeout: float = 5.0,
        open_retry_timeout: Optional[float] = None,
        separate_cache_salts: bool = False,
    ) -> None:
        """A fake session service for `draft_decoder`, and its adapter, with the adapter's
        release limit, its retry of a "full" answer (its default without one), and whether
        it separates cache salts."""
        service_port, metrics_port = self._ports(2, DynamoPortRange.SERVE)
        adapter_flags = ["--release-timeout", str(release_timeout)]
        if open_retry_timeout is not None:
            adapter_flags += ["--open-retry-timeout", str(open_retry_timeout)]
        if separate_cache_salts:
            adapter_flags.append("--separate-cache-salts")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        service = ManagedProcess(
            command=[
                sys.executable,
                "-m",
                "dynamo.spec_decode_adapter.fake_service",
                "--port",
                str(service_port),
                "--capacity",
                str(SESSIONS),
                "--fault-dir",
                str(self.fault_dir),
            ],
            env=env,
            timeout=30,
            display_output=True,
            health_check_ports=[service_port],
            log_dir=self.request.node.name,
            terminate_all_matching_process_names=False,
            display_name=f"spec-decode-session-service-{draft_decoder}",
        )
        self.processes[f"service/{draft_decoder}"] = self.stack.enter_context(service)
        adapter = ManagedProcess(
            command=[
                sys.executable,
                "-m",
                "dynamo.spec_decode_adapter",
                "--model-name",
                DRAFT,
                "--namespace",
                self.namespace,
                "--component",
                ADAPTER_COMPONENT,
                "--draft-decoder",
                draft_decoder,
                "--max-sessions",
                str(SESSIONS),
                "--session-service",
                f"127.0.0.1:{service_port}",
                *adapter_flags,
                "--discovery-backend",
                "etcd",
                "--request-plane",
                "nats",
            ],
            env={**env, "DYN_SYSTEM_PORT": str(metrics_port)},
            timeout=60,
            display_output=True,
            log_dir=self.request.node.name,
            terminate_all_matching_process_names=False,
            display_name=f"spec-decode-adapter-{draft_decoder}",
        )
        self.processes[f"adapter/{draft_decoder}"] = self.stack.enter_context(adapter)
        self.adapter_ports[draft_decoder] = metrics_port
        self._wait_registered(ADAPTER_COMPONENT, 1)

    def add_standby_adapter(self, draft_decoder: str) -> int:
        """An adapter for `draft_decoder` on node rank 1, as the operator starts one on
        each Pod but the first of a draft decoder that spans several nodes; returns the
        port of its probes. Its session service is an address where nothing listens: a
        standby opens no session."""
        unused_port, system_port = self._ports(2, DynamoPortRange.SERVE)
        process = ManagedProcess(
            command=[
                sys.executable,
                "-m",
                "dynamo.spec_decode_adapter",
                "--model-name",
                DRAFT,
                "--namespace",
                self.namespace,
                "--component",
                ADAPTER_COMPONENT,
                "--draft-decoder",
                draft_decoder,
                "--max-sessions",
                str(SESSIONS),
                "--session-service",
                f"127.0.0.1:{unused_port}",
                "--discovery-backend",
                "etcd",
                "--request-plane",
                "nats",
            ],
            env={
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "DYNAMO_RANK": "1",
                "DYN_SYSTEM_PORT": str(system_port),
                # As the operator sets it on worker Pods.
                "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS": '["generate"]',
            },
            timeout=60,
            display_output=True,
            health_check_urls=[f"http://127.0.0.1:{system_port}/health"],
            log_dir=self.request.node.name,
            terminate_all_matching_process_names=False,
            display_name=f"spec-decode-adapter-standby-{draft_decoder}",
        )
        self.processes[f"standby/{draft_decoder}"] = self.stack.enter_context(process)
        return system_port

    def add_draft_prefill_server(self, address: Any) -> None:
        """The registration wrapper of a draft prefill server at `address`."""
        process = ManagedProcess(
            command=[
                sys.executable,
                "-m",
                "dynamo.spec_decode_adapter.prefill_server",
                "--model-name",
                DRAFT,
                "--server-address",
                json.dumps(address),
                "--namespace",
                self.namespace,
                "--component",
                SERVER_COMPONENT,
                "--discovery-backend",
                "etcd",
                "--request-plane",
                "nats",
            ],
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            timeout=60,
            display_output=True,
            log_dir=self.request.node.name,
            terminate_all_matching_process_names=False,
            display_name="spec-decode-draft-prefill-server",
        )
        self.processes["draft_prefill_server"] = self.stack.enter_context(process)
        self._wait_registered(SERVER_COMPONENT, 1)

    def wait_bound(self) -> None:
        """Waits until every frontend serves the target and has bound its adapters."""
        asyncio.run(_ready([frontend.port for frontend in self.frontends.values()]))
        for frontend in self.frontends.values():
            _wait_for_log(frontend, BOUND_LOG)

    # Requests --------------------------------------------------------------------------

    def plan(self, test_id: str, faults: Optional[Mapping[str, Any]] = None) -> int:
        """The seed of `test_id`'s request, whose session plan this writes: `faults` for
        the fake services to inject, by name (`dynamo.spec_decode_adapter.faults`)."""
        if test_id not in self.seeds:
            self.seeds[test_id] = next(self._next_seed)
        seed = self.seeds[test_id]
        write_plan(self.fault_dir, seed, faults, test_id=test_id)
        return seed

    def payload(
        self,
        test_id: str,
        annotations: Iterable[str] = (),
        *,
        session_faults: Optional[Mapping[str, Any]] = None,
        stream: bool = False,
        max_tokens: int = 10,
        content: Optional[str] = None,
        cache_salt: Optional[str] = None,
    ) -> dict[str, Any]:
        """A chat completion named `test_id`, with mocker fault `annotations`, and a seed
        of its own whose plan holds `session_faults`."""
        return _payload(
            test_id,
            tuple(annotations),
            seed=self.plan(test_id, session_faults),
            stream=stream,
            max_tokens=max_tokens,
            content=content,
            cache_salt=cache_salt,
        )

    def send(
        self,
        label: str,
        test_id: str,
        *annotations: str,
        session_faults: Optional[Mapping[str, Any]] = None,
        content: Optional[str] = None,
        max_tokens: int = 10,
        cache_salt: Optional[str] = None,
    ) -> tuple[int, str]:
        """One non-streaming chat completion through the frontend `label`; returns its
        status and body."""
        payload = self.payload(
            test_id,
            annotations,
            session_faults=session_faults,
            content=content,
            max_tokens=max_tokens,
            cache_salt=cache_salt,
        )
        return asyncio.run(_post(self.port(label), payload))

    # What the logs say ---------------------------------------------------------------

    def legs(self, test_id: str) -> list[Leg]:
        """Every leg of `test_id`, in log order within each process."""
        legs = []
        for where, process in self.processes.items():
            if where.startswith("service/"):
                continue
            logs = process.read_logs()
            ended = _log_events(logs, "spec-decode leg ended", test_id)
            for event in _log_events(logs, "spec-decode leg started", test_id):
                leg = Leg(where, event["role"], event["request_id"])
                for index, end in enumerate(ended):
                    if (end["role"], end["request_id"]) == (leg.role, leg.request_id):
                        end = ended.pop(index)
                        leg.outcome = end["outcome"]
                        leg.attempts = end.get("attempts")
                        break
                legs.append(leg)
        return legs

    def _service_events(self, message: str, test_id: str) -> list[tuple[str, dict]]:
        """Each fake service's `message` events for `test_id`, with its draft decoder."""
        return [
            (where.split("/")[-1], event)
            for where, process in self.processes.items()
            if where.startswith("service/")
            for event in _log_events(process.read_logs(), message, test_id)
        ]

    def sessions(self, test_id: str) -> list[ServiceSession]:
        """Every session the fake services took for `test_id`."""
        ready = {
            (where, event["session"])
            for where, event in self._service_events(
                "spec-decode session ready", test_id
            )
        }
        ended = {
            (where, event["session"]): event["outcome"]
            for where, event in self._service_events(
                "spec-decode session ended", test_id
            )
        }
        return [
            ServiceSession(
                draft_decoder=where,
                session=session,
                ready=(where, session) in ready,
                outcome=ended.get((where, session)),
            )
            for where, session in ready | ended.keys()
        ]

    def opens(self, test_id: str) -> list[OpenLine]:
        """Every open line the fake services received for `test_id`, in order within each
        service, refused ones included."""
        return [
            OpenLine(where, event)
            for where, event in self._service_events(
                "spec-decode session open", test_id
            )
        ]

    def opens_with_seed(self, seed: int) -> list[OpenLine]:
        """The open lines without a plan that carried `seed`."""
        return [
            line for line in self.opens(UNPLANNED) if line.fields["seed"] == str(seed)
        ]

    def joined(self, test_id: str) -> list[dict[str, str]]:
        """What the target decoders logged as each session of `test_id` joined them: the
        descriptor, the sampling values, the seed and the token limit."""
        return [
            event
            for where, process in self.processes.items()
            if where.startswith("decoders/")
            for event in _log_events(
                process.read_logs(), "spec-decode session joined", test_id
            )
        ]

    def releases(self, test_id: str) -> int:
        """How many release requests of `test_id` the decoders took: decode legs that only
        freed staged KV."""
        return sum(
            len(_log_events(process.read_logs(), "spec-decode release", test_id))
            for where, process in self.processes.items()
            if where.startswith("decoders/")
        )

    def permits(self) -> dict[str, float]:
        """Each adapter's admitted session requests, by draft decoder."""
        return {
            draft_decoder: sum(
                _metric_values(port, "dynamo_backend_admission_engine_request_count")
            )
            for draft_decoder, port in self.adapter_ports.items()
        }

    def rejections(self) -> float:
        return sum(
            sum(_metric_values(port, "dynamo_backend_admission_rejection_total"))
            for port in self.adapter_ports.values()
        )

    def ended(
        self, test_id: str, names: Iterable[str] = (), timeout: float = 15
    ) -> list[Leg]:
        """Waits until `test_id` has a leg of each of `names`, every leg of it has ended,
        every session the services took for it, or for a request without a plan, has
        ended, and no adapter holds a permit; returns the legs. A leg the frontend sends
        after the others ended, such as the release request that frees staged KV, is only
        waited for when named."""
        wanted = set(names)
        deadline = time.monotonic() + timeout
        while True:
            legs = self.legs(test_id)
            missing = wanted - {leg.name for leg in legs}
            running = [leg for leg in legs if leg.outcome is None]
            open_sessions = [
                s
                for s in self.sessions(test_id) + self.sessions(UNPLANNED)
                if s.outcome is None
            ]
            permits = {k: v for k, v in self.permits().items() if v}
            if not missing and not running and not open_sessions and not permits:
                return legs
            if time.monotonic() > deadline:
                pytest.fail(
                    f"{test_id}: after {timeout}s, legs missing: {sorted(missing)}; legs "
                    f"running: {running}; sessions open: {open_sessions}; permits held: "
                    f"{permits}"
                )
            time.sleep(0.2)


def _frontend(
    request,
    namespace: str,
    port: int,
    router_mode: str = "kv",
    migration_limit: int = 0,
    session_timeout: float = SESSION_TIMEOUT,
    choose_draft_prefill: bool = False,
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
            "DYN_SPEC_DECODE_SESSION_TIMEOUT": str(session_timeout),
            "DYN_SPEC_DECODE_CHOOSE_DRAFT_PREFILL": str(choose_draft_prefill).lower(),
        },
        python=python,
    )


def _wait_for_log(frontend, text: str, timeout: float = 30) -> str:
    deadline = time.monotonic() + timeout
    while True:
        logs = frontend.read_logs()
        if text in logs:
            return logs
        if time.monotonic() > deadline:
            pytest.fail(f"the frontend never logged {text!r}")
        time.sleep(0.2)


async def _ready(ports: list[int]) -> None:
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=30)
    ) as session:
        for port in ports:
            await wait_for_model_ready(session, port, TARGET)


async def _is_ready(port: int) -> bool:
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.get(
            f"http://localhost:{port}/v1/models/{TARGET}/ready"
        ) as response:
            return response.status == 200


# --- Requests -------------------------------------------------------------------------


def _payload(
    test_id: str,
    annotations: tuple[str, ...] = (),
    *,
    seed: Optional[int] = None,
    stream: bool = False,
    max_tokens: Optional[int] = 10,
    content: Optional[str] = None,
    cache_salt: Optional[str] = None,
) -> dict[str, Any]:
    """A chat completion named `test_id`. Without a seed or `max_tokens` the frontend
    fills them in."""
    nvext: dict[str, Any] = {
        "annotations": [f"spec_decode_test_id:{test_id}", *annotations]
    }
    if cache_salt is not None:
        nvext["cache_salt"] = cache_salt
    payload: dict[str, Any] = {
        "model": TARGET,
        "messages": [{"role": "user", "content": content or TEST_PROMPT}],
        "stream": stream,
        "nvext": nvext,
    }
    if seed is not None:
        payload["seed"] = seed
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


async def _post(port: int, payload: dict[str, Any]) -> tuple[int, str]:
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=60)
    ) as session:
        async with session.post(
            f"http://localhost:{port}/v1/chat/completions", json=payload
        ) as response:
            return response.status, await response.text()


def _probe(port: int, path: str) -> tuple[int, str]:
    """The status and body of a probe on a system status server."""
    try:
        with urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
            return response.status, response.read().decode()
    except HTTPError as error:
        return error.code, error.read().decode()


def _check_served(deployment: Deployment, test_id: str, status: int, body: str) -> Leg:
    """The request was served: its prefill and decode completed, its session was released,
    and decode ran on a decoder paired with the session's draft decoder, with the
    session's descriptor. Returns the session's leg."""
    assert status == 200, f"{test_id}: {status} {body}"
    assert json.loads(body)["choices"][0]["message"]["content"], body
    legs = deployment.ended(test_id, SERVED)
    _check_legs(legs, SERVED)
    named = {leg.name: leg for leg in legs}
    assert named["decode"].draft_decoder == named["session"].draft_decoder, legs
    [session] = deployment.sessions(test_id)
    assert session.outcome == "released", session
    assert session.draft_decoder == named["session"].draft_decoder, session
    [joined] = deployment.joined(test_id)
    descriptor = json.loads(joined["descriptor"])
    assert descriptor == {"request_id": int(session.session)}, joined
    return named["session"]


def _check_legs(legs: list[Leg], expected: Mapping[str, Any]) -> None:
    """One leg per expected name, none other, each ending as expected: an outcome, or a
    set of outcomes."""
    named: dict[str, list[Leg]] = {}
    for leg in legs:
        named.setdefault(leg.name, []).append(leg)
    assert sorted(named) == sorted(expected), legs
    for name, outcome in expected.items():
        allowed = {outcome} if isinstance(outcome, str) else outcome
        assert len(named[name]) == 1, legs
        assert named[name][0].outcome in allowed, legs


def _check_sampling(line: OpenLine, joined: Mapping[str, str]) -> None:
    """For a request without sampling values: the open line and the target decoder carry
    the temperature, `top_p` and `top_k` of the target model's `generation_config.json`,
    which the frontend filled in. A value the file does not give stays open: the open line
    has the neutral default, and the target decoder no value."""
    with open(hf_hub_download(TARGET, "generation_config.json")) as file:
        config = json.load(file)
    for key, neutral in (("temperature", 1.0), ("top_p", 1.0), ("top_k", 0)):
        if key not in config:
            assert float(line.fields[key]) == neutral, (key, line)
            assert key not in joined, (key, joined)
            continue
        given = config[key]
        if key != "top_k":
            # Both legs carry floats as 32-bit floats.
            given = struct.unpack("f", struct.pack("f", given))[0]
        assert float(line.fields[key]) == given, (key, line)
        assert float(joined[key]) == given, (key, joined)


# --- B1, B2: sessions and pairing -----------------------------------------------------


@pytest.mark.parametrize(
    "frontends",
    routing_passes(["kv-off", "round-robin-off", "random-off"], 420, 600),
)
def test_decode_runs_on_a_decoder_paired_with_the_session(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """B1: the session and the target prefill run at once, decode runs on a paired
    decoder, and the session is released. Decode starts only once the draft decoder has
    prefilled the prompt, when that comes within the frontend's wait. B2: two draft
    decoders with two target decoders each; in KV, round-robin and random routing every
    decode lands on a decoder paired with its session's draft decoder."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-b1")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill()
        for draft_decoder in ("dd-0", "dd-1"):
            deployment.add_draft_decoder(draft_decoder)
            deployment.add_decoders(draft_decoder, num=2)
        deployment.wait_bound()

        used: Counter[str] = Counter()
        for label in frontends:
            # B1: a slow session and a slow prefill take about as long as one of them.
            delay_ms = 1500
            test_id = f"b1-{label}"
            started = time.monotonic()
            status, body = deployment.send(
                label,
                test_id,
                f"spec_decode_fault:target_prefill_delay={delay_ms}",
                session_faults={SLOW_READY: delay_ms},
            )
            elapsed = time.monotonic() - started
            _check_served(deployment, test_id, status, body)
            assert elapsed < 2 * delay_ms / 1000, f"{test_id}: not in parallel"

            # A slow "prefilled", within the frontend's wait: decode waits for it.
            delay_ms = 1000
            test_id = f"b1-prefilled-{label}"
            started = time.monotonic()
            status, body = deployment.send(
                label, test_id, session_faults={SLOW_PREFILLED: delay_ms}
            )
            elapsed = time.monotonic() - started
            _check_served(deployment, test_id, status, body)
            assert elapsed >= delay_ms / 1000, f"{test_id}: decode did not wait"

            # B2.
            for index in range(8):
                test_id = f"b2-{label}-{index}"
                content = f"{index} {label}: {TEST_PROMPT}"
                status, body = deployment.send(label, test_id, content=content)
                session = _check_served(deployment, test_id, status, body)
                used[session.draft_decoder] += 1
        assert set(used) == {"dd-0", "dd-1"}, used


# --- B3: full adapters ----------------------------------------------------------------


async def _hold(deployment: Deployment, label: str, test_id: str) -> None:
    """A streaming request through the frontend `label` whose decoder holds its first
    token for a minute."""
    payload = deployment.payload(
        test_id,
        ("spec_decode_fault:decoder_session_wait=60000",),
        stream=True,
        max_tokens=50,
    )
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"http://localhost:{deployment.port(label)}/v1/chat/completions",
            json=payload,
        ) as response:
            async for _ in response.content:
                pass


async def _wait_ready_session(deployment: Deployment, test_id: str) -> str:
    """Waits until a service reports the session of `test_id` ready; its draft decoder."""
    deadline = time.monotonic() + 15
    while True:
        ready = [s for s in deployment.sessions(test_id) if s.ready]
        if ready:
            return ready[0].draft_decoder
        assert time.monotonic() < deadline, f"{test_id}: no session ready"
        await asyncio.sleep(0.1)


def _b3_passes() -> list:
    """B3's frontends, and each pair of a frontend that fills the adapters and another
    that then meets their admission gate: each frontend fills once and meets the gate
    once, with Migration on and off, in KV routing in the fast pass and in each routing
    mode in the sweep."""

    def pairs(mode: str) -> list:
        return [(f"{mode}-on", f"{mode}-off"), (f"{mode}-off", f"{mode}-on")]

    return [
        pytest.param(
            frontend_options(["kv-on", "kv-off"]),
            pairs("kv"),
            id="fast",
            marks=[pytest.mark.pre_merge, pytest.mark.timeout(300)],
        ),
        pytest.param(
            frontend_options(SWEEP),
            [pair for mode in ROUTING_MODES for pair in pairs(mode)],
            id="sweep",
            marks=[pytest.mark.nightly, pytest.mark.timeout(600)],
        ),
    ]


@pytest.mark.parametrize("frontends,fills", _b3_passes())
def test_full_adapters_refuse(
    request, runtime_services_dynamic_ports, tmp_path, frontends, fills
):
    """B3: with an adapter at S sessions the next request goes to another adapter; with
    every adapter full, the frontend refuses with 529, and so does a full adapter's own
    admission gate for a frontend that did not fill it. Leaving frees every session."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-b3")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill()
        for draft_decoder in ("dd-0", "dd-1"):
            deployment.add_draft_decoder(draft_decoder)
            deployment.add_decoders(draft_decoder)
        deployment.wait_bound()
        for index, (filler, other) in enumerate(fills):
            if index:
                # The last pair's frontend `other` holds back the adapters whose gates
                # refused it, with no room for a session there until the lease ends; the
                # next pair may fill through it.
                time.sleep(OVERLOAD_LEASE)
            _fill_then_refuse(deployment, filler, other)


def _fill_then_refuse(deployment: Deployment, filler: str, other: str) -> None:
    """B3: the frontend `filler` fills every adapter; then it, and the frontend `other`,
    are refused."""

    async def fill_then_refuse() -> None:
        holders = []
        placed: Counter[str] = Counter()
        try:
            # One at a time: each goes to the adapter with the most room left.
            for index in range(2 * SESSIONS):
                test_id = f"b3-hold-{filler}-{index}"
                holders.append(
                    asyncio.ensure_future(_hold(deployment, filler, test_id))
                )
                placed[await _wait_ready_session(deployment, test_id)] += 1
            assert placed == {"dd-0": SESSIONS, "dd-1": SESSIONS}, placed

            # Every adapter is full for this frontend: refused before any leg, and
            # Migration's retries find them full too.
            test_id = f"b3-full-{filler}"
            payload = deployment.payload(test_id)
            status, body = await _post(deployment.port(filler), payload)
            assert status == 529, f"{test_id}: {status} {body}"
            assert deployment.legs(test_id) == []

            # Another frontend counts no sessions there: the adapter's gate refuses.
            # Migration retries on the adapter not yet tried, whose gate refuses too, and
            # then fails the request as overloaded.
            test_id = f"b3-gate-{other}"
            rejections = deployment.rejections()
            status, body = await _post(
                deployment.port(other), deployment.payload(test_id)
            )
            assert status == 529, f"{test_id}: {status} {body}"
            assert deployment.rejections() > rejections
            assert not [
                leg for leg in deployment.legs(test_id) if leg.name == "session"
            ]
        finally:
            for holder in holders:
                holder.cancel()
            await asyncio.gather(*holders, return_exceptions=True)

    asyncio.run(fill_then_refuse())
    for index in range(2 * SESSIONS):
        test_id = f"b3-hold-{filler}-{index}"
        legs = deployment.ended(test_id, SERVED)
        _check_legs(
            legs, {"target": "completed", "session": "released", "decode": STOPPED}
        )
    deployment.ended(f"b3-gate-{other}")
    # Room again.
    test_id = f"b3-after-{filler}"
    status, body = deployment.send(filler, test_id)
    _check_served(deployment, test_id, status, body)


# --- B4-B8: failures ------------------------------------------------------------------

# Requests that fail ask for enough tokens that decode is still running when it is stopped.
FAILING_MAX_TOKENS = 300
SLOW_PREFILL = "spec_decode_fault:target_prefill_delay=1000"


@dataclass
class Failure:
    # The mocker faults, as annotations.
    faults: tuple[str, ...]
    status: int
    # How the first attempt's legs end; a missing name is a leg that must not run.
    legs: Mapping[str, Any]
    # How the service ends the first attempt's session once ready; None when it is never
    # ready.
    session: Optional[str] = None
    # Whether the first attempt's decode leg only frees the staged KV.
    frees_staged_kv: bool = False
    # The fake services' faults, in the request's session plan. Each fires once, so a
    # retry is served.
    session_faults: Mapping[str, Any] = field(default_factory=dict)


FAILURES = {
    # B4: the session is refused while the target prefill runs, or after it finished.
    # Either way the prefill completes, and the decode leg frees the KV it staged. These
    # adapters do not retry "full".
    "b4-during-prefill": Failure(
        (SLOW_PREFILL,),
        529,
        {"session": "refused", "target": "completed", "decode": STOPPED},
        frees_staged_kv=True,
        session_faults={FULL: 1},
    ),
    "b4-after-prefill": Failure(
        (),
        529,
        {"session": "refused", "target": "completed", "decode": STOPPED},
        frees_staged_kv=True,
        session_faults={FULL: 1, SLOW_READY: 500},
    ),
    # B5: "ready" comes after the frontend's wait, during the prefill or after it. As B4.
    "b5-during-prefill": Failure(
        ("spec_decode_fault:target_prefill_delay=4000",),
        529,
        {"session": "cancelled", "target": "completed", "decode": STOPPED},
        frees_staged_kv=True,
        session_faults={SLOW_READY: 5000},
    ),
    "b5-after-prefill": Failure(
        (),
        529,
        {"session": "cancelled", "target": "completed", "decode": STOPPED},
        frees_staged_kv=True,
        session_faults={SLOW_READY: 5000},
    ),
    # B5, with "ready" in time but "prefilled" after the frontend's wait: the adapter
    # passes "ready" on only after "prefilled", so the frontend stops the session
    # request, and the adapter drops the session.
    "b5-prefilled": Failure(
        (),
        529,
        {"session": "cancelled", "target": "completed", "decode": STOPPED},
        session="dropped",
        frees_staged_kv=True,
        session_faults={SLOW_PREFILLED: 5000},
    ),
    # B6: the target prefill fails once the session is ready: the session is released.
    "b6": Failure(
        (
            "spec_decode_fault:target_prefill_fail",
            "spec_decode_fault:target_prefill_delay=300",
        ),
        503,
        {"session": "released", "target": "failed"},
        session="released",
    ),
    # B7: the session is lost while decode waits for the draft.
    "b7": Failure(
        ("spec_decode_fault:decoder_session_wait=3000",),
        503,
        {"session": "lost", "target": "completed", "decode": STOPPED},
        session="lost",
        session_faults={CLOSE_AFTER_PREFILLED: 300},
    ),
    # B8: the target decoder dies during decode: the session is released.
    "b8": Failure(
        ("spec_decode_fault:decoder_fail_after=2",),
        503,
        {"session": "released", "target": "completed", "decode": "failed"},
        session="released",
    ),
}


def _allowed(outcome: Any) -> set:
    return {outcome} if isinstance(outcome, str) else set(outcome)


def _check_retried(legs: list[Leg], first: Mapping[str, Any]) -> None:
    """The first attempt's legs end as `first` says, and the retry's are served. Legs run
    in several processes, so the attempts are told apart by how their legs end."""
    named: dict[str, list[Leg]] = {}
    for leg in legs:
        named.setdefault(leg.name, []).append(leg)
    assert sorted(named) == sorted(SERVED), legs
    for name, group in named.items():
        expected = [SERVED[name]] + ([first[name]] if name in first else [])
        assert len(group) == len(expected), legs
        outcomes = [leg.outcome for leg in group]
        assert any(
            all(outcome in _allowed(want) for outcome, want in zip(order, expected))
            for order in itertools.permutations(outcomes)
        ), legs


@pytest.mark.parametrize("frontends", routing_passes(["kv-off", "kv-on"], 420, 600))
def test_failures_with_and_without_migration(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """B4: the session is refused, during or after the target prefill: 529; the prefill
    completes, and the decode leg is sent stopped to free the staged KV. B5: the session is
    not ready in time, for want of "ready" or of "prefilled": as B4. B6: the target prefill
    fails: the session is released; 503. B7: the session is lost during decode: decode is
    stopped; 503. B8: the decoder dies during decode: the session is released; 503. With
    Migration, each is retried with a new session and served."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-b4")
        deployment.start_frontends(frontends)
        # Two of each, so that a retry has a worker its first attempt did not fail on.
        deployment.add_target_prefill(num=2)
        for draft_decoder in ("dd-0", "dd-1"):
            # No retry of "full", so that it reaches the frontend.
            deployment.add_draft_decoder(draft_decoder, open_retry_timeout=0)
            deployment.add_decoders(draft_decoder)
        deployment.wait_bound()

        for case, failure in FAILURES.items():
            first_sessions = [failure.session] if failure.session else []
            for label in frontends:
                test_id = f"{case}-{label}"
                status, body = deployment.send(
                    label,
                    test_id,
                    *failure.faults,
                    session_faults=failure.session_faults,
                    max_tokens=FAILING_MAX_TOKENS,
                )
                legs = deployment.ended(
                    test_id, SERVED if migrates(label) else failure.legs
                )
                ready = sorted(
                    s.outcome or "" for s in deployment.sessions(test_id) if s.ready
                )
                if not migrates(label):
                    assert status == failure.status, f"{test_id}: {status} {body}"
                    _check_legs(legs, failure.legs)
                    assert ready == first_sessions, f"{test_id}: {ready}"
                else:
                    assert status == 200, f"{test_id}: {status} {body}"
                    _check_retried(legs, failure.legs)
                    assert ready == sorted(["released", *first_sessions]), test_id
                assert deployment.releases(test_id) == int(
                    failure.frees_staged_kv
                ), test_id


# --- B9: the client leaves ------------------------------------------------------------


async def _leave(
    port: int, payload: dict[str, Any], test_id: str, *, chunks: int
) -> None:
    """Streams `payload`, the request `test_id`, and leaves: after `chunks` data chunks
    or, with `chunks=0`, after a second without any."""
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


# A long wait for "ready", so that only the client's leaving stops the session.
@pytest.mark.parametrize(
    "frontends", routing_passes(["kv-off"], 300, 420, session_timeout=60)
)
def test_the_client_leaving_stops_every_leg(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """B9: the client leaves before "ready", during the target prefill, or during the
    tokens: the session and decode stop, the session is released or dropped, and the
    permits come back. A target prefill still running completes, and a decode leg sent
    stopped frees the KV it staged. When the draft decoder never releases the session, the
    adapter drops it after its release limit, and its permit comes back then."""
    # Each case's mocker faults, session faults, chunks read before leaving, legs, and
    # how the service ends the session.
    cases: dict[
        str, tuple[tuple[str, ...], dict[str, Any], int, dict[str, Any], str]
    ] = {
        # Before "ready", after the prefill: the decode leg only frees the staged KV.
        "b9-ready": (
            (),
            {SLOW_READY: 30000},
            0,
            {"session": "cancelled", "target": "completed", "decode": STOPPED},
            "dropped",
        ),
        # During the prefill, with the session ready: the decode leg only frees the KV the
        # prefill staged.
        "b9-prefill": (
            ("spec_decode_fault:target_prefill_delay=3000",),
            {},
            0,
            {"session": "released", "target": "completed", "decode": STOPPED},
            "released",
        ),
        # During the tokens.
        "b9-tokens": (
            (),
            {},
            5,
            {"session": "released", "target": "completed", "decode": STOPPED},
            "released",
        ),
        # During the tokens, and the draft decoder never releases the session.
        "b9-unreleased": (
            (),
            {NEVER_RELEASE: True},
            5,
            {"session": "unreleased", "target": "completed", "decode": STOPPED},
            "unreleased",
        ),
    }
    with ExitStack() as stack:
        # Slow decode, so that it is still running when the client leaves.
        deployment = Deployment(request, stack, tmp_path, "spec-decode-b9")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill(speedup=1.0)
        # A short release limit, so that an unreleased session ends within the check.
        deployment.add_draft_decoder("dd-0", release_timeout=1.0)
        deployment.add_decoders("dd-0", speedup=1.0)
        deployment.wait_bound()

        for (
            case,
            (annotations, session_faults, chunks, expected, outcome),
        ), label in itertools.product(cases.items(), frontends):
            test_id = f"{case}-{label}"
            payload = deployment.payload(
                test_id,
                annotations,
                session_faults=session_faults,
                stream=True,
                max_tokens=2000,
            )
            asyncio.run(_leave(deployment.port(label), payload, test_id, chunks=chunks))
            # Far sooner than a leg the client's leaving stops would end by itself.
            _check_legs(deployment.ended(test_id, expected, timeout=5), expected)
            assert [s.outcome for s in deployment.sessions(test_id)] == [outcome]


# --- B10, B11, and the draft prefill server --------------------------------------------


@pytest.mark.parametrize("frontends", routing_passes(["kv-off"], 300, 360))
def test_a_target_needs_an_adapter_paired_with_a_live_decoder(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """B10: with no adapter paired with a live decoder the target is not ready, and a
    request gets 503, which Migration does not retry; an adapter paired with a live
    decoder makes it ready. A standby adapter, on a node rank other than 0, counts as
    none: it registers nothing and serves nothing, but answers its probes."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-b10")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill()
        deployment.add_decoders("dd-0")
        # A standby adapter for dd-0, and an adapter, but for a draft decoder no live
        # decoder is paired with.
        standby_port = deployment.add_standby_adapter("dd-0")
        deployment.add_draft_decoder("dd-1")
        for frontend in deployment.frontends.values():
            _wait_for_log(frontend, BOUND_LOG)
        time.sleep(2)
        for path in ("/health", "/live"):
            status, body = _probe(standby_port, path)
            assert status == 200, f"the standby's {path}: {status} {body}"
        for label in frontends:
            port = deployment.port(label)
            test_id = f"b10-unpaired-{label}"
            assert not asyncio.run(_is_ready(port)), label
            status, body = deployment.send(label, test_id)
            assert status == 503, f"{test_id}: {status} {body}"
            assert deployment.legs(test_id) == []

        deployment.add_draft_decoder("dd-0")
        asyncio.run(_ready([deployment.port(label) for label in frontends]))
        for label in frontends:
            test_id = f"b10-paired-{label}"
            status, body = deployment.send(label, test_id)
            session = _check_served(deployment, test_id, status, body)
            assert session.draft_decoder == "dd-0"
        assert "spec-decode leg" not in deployment.processes["standby/dd-0"].read_logs()


@pytest.mark.parametrize("frontends", routing_passes(["kv-off", "kv-on"], 300, 360))
def test_a_decoder_refuses_a_request_without_the_session_block(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """B11: a frontend that does not know the decoders' block, as an older one, sends
    ordinary disaggregated decode without the session block; the decoder refuses it with
    502, which Migration does not retry."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-b11")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill()
        # A block at a version this frontend does not know counts as no block.
        deployment.add_decoders("dd-0", block={"version": 2, "order": "session"})
        asyncio.run(_ready([deployment.port(label) for label in frontends]))
        for label in frontends:
            test_id = f"b11-{label}"
            status, body = deployment.send(label, test_id)
            assert status == 502, f"{test_id}: {status} {body}"
            expected = {"target": "completed", "decode": "refused"}
            _check_legs(deployment.ended(test_id, expected), expected)


@pytest.mark.pre_merge
@pytest.mark.timeout(300)
def test_the_chosen_draft_prefill_server_rides_in_the_session_request(
    request, runtime_services_dynamic_ports, tmp_path
):
    """With --spec-decode-choose-draft-prefill, a target needs a live draft prefill server
    to be ready, and each session request carries the address its registration wrapper
    published, which the adapter sends the draft decoder as `producer_url`."""
    address = "10.1.2.3:7000"
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-server")
        deployment.start_frontends({"off": {"choose_draft_prefill": True}})
        port = deployment.port("off")
        deployment.add_target_prefill()
        deployment.add_draft_decoder("dd-0")
        deployment.add_decoders("dd-0")
        _wait_for_log(deployment.frontends["off"], BOUND_LOG)
        time.sleep(2)
        assert not asyncio.run(_is_ready(port))

        deployment.add_draft_prefill_server(address)
        asyncio.run(_ready([port]))
        status, body = deployment.send("off", "server")
        _check_served(deployment, "server", status, body)
        [line] = deployment.opens("server")
        assert line.fields["producer_url"] == address, line


# --- The session protocol -------------------------------------------------------------


@pytest.mark.parametrize("frontends", routing_passes(["kv-off", "kv-on"], 300, 420))
def test_what_the_session_protocol_carries(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """Through the session protocol, against the fake services:
    - the client's seed and `max_tokens`, or the values the frontend fills in, reach both
      the draft decoder's open line and the target decoder, and so do the sampling values
      of the target's generation config, for a request without its own;
    - a stale "full", which the adapter's retry absorbs, is served with no Migration
      retry;
    - a request the draft decoder will never take gets 400 after one open, with no retry;
    - a salted request goes only to the adapter that keeps the caches of different salts
      apart, which sends the salt with its tag."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-protocol")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill()
        deployment.add_draft_decoder("dd-0", separate_cache_salts=True)
        deployment.add_draft_decoder("dd-1")
        for draft_decoder in ("dd-0", "dd-1"):
            deployment.add_decoders(draft_decoder)
        deployment.wait_bound()

        for label in frontends:
            # The client's own seed and token limit.
            test_id = f"own-{label}"
            status, body = deployment.send(label, test_id, max_tokens=7)
            _check_served(deployment, test_id, status, body)
            seed = str(deployment.seeds[test_id])
            [line] = deployment.opens(test_id)
            assert line.fields["seed"] == seed, line
            assert line.fields["max_output_tokens"] == "7", line
            [joined] = deployment.joined(test_id)
            assert (joined["seed"], joined["max_tokens"]) == (seed, "7"), joined
            _check_sampling(line, joined)

            # Neither: the frontend fills both in, the same on both legs: a seed of its
            # own, and the context length less the prompt. The request has no plan, so
            # its open line is found by the seed the decoder got. Decode runs to the
            # context length: leave once it has started.
            test_id = f"filled-{label}"
            payload = _payload(test_id, stream=True, max_tokens=None)
            asyncio.run(_leave(deployment.port(label), payload, test_id, chunks=2))
            expected = {"session": "released", "target": "completed", "decode": STOPPED}
            _check_legs(deployment.ended(test_id, expected), expected)
            [joined] = deployment.joined(test_id)
            [line] = deployment.opens_with_seed(int(joined["seed"]))
            prompt = len(json.loads(line.fields["token_ids"]))
            filled = str(max(1, DECODER_CONTEXT_LENGTH - prompt))
            assert joined["max_tokens"] == filled, (joined, prompt)
            assert line.fields["max_output_tokens"] == filled, line
            _check_sampling(line, joined)

            # A stale "full", as from a draft decoder that has not yet ended a session
            # the adapter let go: the adapter retries.
            test_id = f"stale-full-{label}"
            status, body = deployment.send(label, test_id, session_faults={FULL: 2})
            session = _check_served(deployment, test_id, status, body)
            assert session.attempts == "3", session
            assert len(deployment.opens(test_id)) == 3

            # A request the draft decoder will never take, refused during the prefill:
            # the prefill completes, and a release frees the KV it staged.
            test_id = f"invalid-{label}"
            status, body = deployment.send(
                label, test_id, SLOW_PREFILL, session_faults={INVALID: True}
            )
            assert status == 400, f"{test_id}: {status} {body}"
            expected = {"session": "invalid", "target": "completed", "decode": STOPPED}
            _check_legs(deployment.ended(test_id, expected), expected)
            assert deployment.releases(test_id) == 1, test_id
            assert len(deployment.opens(test_id)) == 1
            assert deployment.sessions(test_id) == []

            # Salted requests, whatever their prompts, go to dd-0 alone.
            for index in range(4):
                test_id = f"salted-{label}-{index}"
                content = f"{index} {label}: {TEST_PROMPT}"
                status, body = deployment.send(
                    label, test_id, content=content, cache_salt="tenant-a"
                )
                session = _check_served(deployment, test_id, status, body)
                assert session.draft_decoder == "dd-0", session
                [line] = deployment.opens(test_id)
                assert line.fields["cache_salt"] == "dynamo-cache-salt:tenant-a", line


# --- KV-transfer domains --------------------------------------------------------------

# Which draft decoder's target decoders each KV-transfer domain holds, besides a target
# prefill worker; zone-c holds a target prefill worker alone.
DOMAINS = {"zone-a": "dd-0", "zone-b": "dd-1", "zone-c": None}


@pytest.mark.parametrize(
    "frontends",
    routing_passes(["kv-off", "round-robin-off", "random-off"], 420, 600),
)
def test_the_target_prefill_runs_in_the_paired_decoders_domain(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """KV flows from the target prefill to the target decoder, so in KV, round-robin and
    random routing the prefill runs in the KV-transfer domain of the decoder paired with
    the session's draft decoder, never in a domain without one."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-domains")
        deployment.start_frontends(frontends)
        for zone, draft_decoder in DOMAINS.items():
            deployment.add_target_prefill(zone=zone)
            if draft_decoder:
                deployment.add_draft_decoder(draft_decoder)
                deployment.add_decoders(draft_decoder, zone=zone)
        deployment.wait_bound()

        zone_of = {dd: zone for zone, dd in DOMAINS.items() if dd}
        used: Counter[str] = Counter()
        for label in frontends:
            for index in range(8):
                test_id = f"domains-{label}-{index}"
                content = f"{index} {label}: {TEST_PROMPT}"
                status, body = deployment.send(label, test_id, content=content)
                session = _check_served(deployment, test_id, status, body)
                used[session.draft_decoder] += 1
                named = {leg.name: leg for leg in deployment.legs(test_id)}
                prefill_zone = named["target"].where.split("/")[-1]
                assert prefill_zone == zone_of[session.draft_decoder], (
                    test_id,
                    named,
                )
        assert set(used) == set(zone_of), used


# --- C2: older frontends --------------------------------------------------------------


async def _listing(port: int) -> tuple[list[str], int, str]:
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


@pytest.mark.nightly
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "variable",
    [DECODE_FIRST_FRONTEND_VENV, PLAIN_DISAGG_FRONTEND_VENV],
    ids=["decode-first-frontend", "plain-disagg-frontend"],
)
def test_an_older_frontend_is_refused_by_session_decoders(
    request, runtime_services_dynamic_ports, tmp_path, variable
):
    """C2: an older frontend does not know the session block. It runs ordinary
    disaggregation, and the target decoder refuses decode without the block with 502: no
    wrong output. The adapters' draft model is not listed, and no session is opened."""
    python = older_frontend_python(variable)
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-c2-b")
        deployment.start_frontends({"older": {"python": python}})
        deployment.add_target_prefill()
        deployment.add_draft_decoder("dd-0")
        deployment.add_decoders("dd-0")
        port = deployment.port("older")
        asyncio.run(_ready([port]))
        expected = {"target": "completed", "decode": "refused"}
        deadline = time.monotonic() + 30
        refused = 0
        for index in itertools.count():
            test_id = f"c2-b-{index}"
            status, body = deployment.send("older", test_id)
            legs = deployment.ended(test_id)
            logger.info(
                "C2 %s: status %s, legs %s, sessions %s, body %s",
                test_id,
                status,
                [f"{leg.name}@{leg.where}:{leg.outcome}" for leg in legs],
                deployment.sessions(test_id),
                body[:200],
            )
            assert deployment.sessions(test_id) == [], test_id
            if status == 503 and time.monotonic() < deadline:
                # The frontend's prefill routing is still activating.
                assert not [leg for leg in legs if leg.name == "decode"], legs
                time.sleep(0.5)
                continue
            assert status == 502, f"{test_id}: {status} {body}"
            _check_legs(deployment.ended(test_id, expected), expected)
            refused += 1
            if refused == 3:
                break
        listed, status, body = asyncio.run(_listing(port))
        logger.info(
            "C2 c2-b: listed %s; a request naming %s: %s %s",
            listed,
            DRAFT,
            status,
            body[:200],
        )
        assert TARGET in listed, listed
        assert DRAFT not in listed, listed
        assert status in (404, 503), f"c2-b-draft: {status} {body}"


# --- Cache salt -----------------------------------------------------------------------


@pytest.mark.parametrize("frontends", routing_passes(["kv-off"], 300, 360))
def test_a_salted_request_needs_an_adapter_that_keeps_salts_apart(
    request, runtime_services_dynamic_ports, tmp_path, frontends
):
    """A request with a cache salt goes only to adapters whose card block says
    `cache_salt: true`. These adapters' cards do not, so it gets 400, naming the reason,
    before any leg starts; a request without a salt is served."""
    with ExitStack() as stack:
        deployment = Deployment(request, stack, tmp_path, "spec-decode-salt")
        deployment.start_frontends(frontends)
        deployment.add_target_prefill()
        deployment.add_draft_decoder("dd-0")
        deployment.add_decoders("dd-0")
        deployment.wait_bound()
        for label in frontends:
            test_id = f"salt-{label}"
            status, body = deployment.send(label, test_id, cache_salt="tenant-a")
            assert status == 400, f"{test_id}: {status} {body}"
            assert "cache salt" in body, body
            assert deployment.legs(test_id) == [], test_id
            assert deployment.sessions(test_id) == [], test_id

            test_id = f"salt-none-{label}"
            status, body = deployment.send(label, test_id)
            _check_served(deployment, test_id, status, body)
