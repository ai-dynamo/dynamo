# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A long GIL hold must not stall the runtime threads of a process that bridges Python streams.

Every streamed item crosses the Rust/Python bridge. If the bridge takes the GIL on a Tokio
runtime thread, a thread that holds the GIL for seconds parks every runtime thread that is
streaming. With more streams in flight than runtime threads, routes that never touch Python
(`/v1/models`, `/health`, `/live`) stop answering too.

This process runs STREAMS streams in each direction of the bridge on WORKER_THREADS runtime
threads:

- Chat streams from an `HttpAsyncEngine`, whose Python generator Rust pulls item by item. The
  generator yields without waiting, so the runtime always has pulls in flight.
- Streams read with `client.generate()` from an endpoint that a child process serves, so
  their items keep arriving while this process's GIL is held.

Another thread then holds the GIL for HOLD_S seconds while a probe in a second child process
must keep getting `/v1/models` answered within PROBE_TIMEOUT_S.
"""

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from typing import AsyncGenerator, Dict

import pytest

from dynamo._core import backend
from dynamo.common.backend.engine import EngineConfig, LLMEngine
from dynamo.llm import HttpAsyncEngine, HttpService, ModelInput
from dynamo.llm.exceptions import InvalidArgument
from dynamo.runtime import DistributedRuntime
from tests.utils.constants import DefaultPort
from tests.utils.port_utils import reserved_ports

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.integration,
]

MODEL = "gil_test_model"
BACKEND_ENDPOINT = "gil_test.backend.generate"
WORKER_THREADS = 2
STREAMS = 32
HOLD_S = 2.5
PROBE_TIMEOUT_S = 1.0

# Serves the backend endpoint from a process with a GIL of its own.
BACKEND_SCRIPT = textwrap.dedent(
    """
    import asyncio, sys
    from dynamo.runtime import DistributedRuntime

    async def generate(request, context):
        while not context.is_stopped():
            yield {"text": "x"}
            await asyncio.sleep(0.01)

    async def main():
        runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp", event_plane="zmq")
        await runtime.endpoint(sys.argv[1]).serve_endpoint(generate)

    asyncio.run(main())
    """
)

# The HTTP client, also in a process with a GIL of its own. It opens the chat streams, prints
# READY once each has delivered a chunk, probes `/v1/models` until a line arrives on stdin,
# then prints the probes, the streams that failed and how many are still open.
PROBE_SCRIPT = textwrap.dedent(
    """
    import http.client, json, select, sys, threading, time
    port, model, streams, probe_timeout = (
        int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    body = json.dumps({"model": model, "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]})
    started = threading.Semaphore(0)
    failures = []

    def stream():
        delivered = False
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            c.request("POST", "/v1/chat/completions", body, {"content-type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                failures.append(f"status {r.status}: {r.read(200)!r}")
            for line in r:
                if line.startswith(b"data: "):
                    json.loads(line[6:])["choices"]
                    delivered = True
                    started.release()
                    break
            while r.read1(65536):
                pass
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
            failures.append(repr(e))
        if not delivered:
            started.release()

    threads = [threading.Thread(target=stream, daemon=True) for _ in range(streams)]
    for t in threads:
        t.start()
    for _ in threads:
        started.acquire()
    print("READY", flush=True)

    probes = []
    while not select.select([sys.stdin], [], [], 0.05)[0]:
        started_at, t0, error = time.time(), time.monotonic(), None
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=probe_timeout)
        try:
            c.request("GET", "/v1/models")
            status = c.getresponse().status
            if status != 200:
                error = f"status {status}"
        except (OSError, http.client.HTTPException) as e:
            error = repr(e)
        finally:
            c.close()
        probes.append([started_at, error, time.monotonic() - t0])
    print(json.dumps({"probes": probes, "failures": failures,
                      "open": sum(t.is_alive() for t in threads)}), flush=True)
    """
)


class Engine:
    """Yields chat completion chunks as fast as Rust pulls them."""

    async def generate(self, request: Dict, context) -> AsyncGenerator[Dict, None]:
        while not context.is_stopped():
            yield {
                "_dynamo_annotated": True,
                "data": {
                    "id": f"chatcmpl-{context.id()}",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": MODEL,
                    "choices": [
                        {"index": 0, "delta": {"content": "x"}, "finish_reason": None}
                    ],
                },
            }


async def _read(client, started: asyncio.Event) -> None:
    """Read one stream of the backend endpoint until cancelled."""
    async for _ in await client.generate({}):
        started.set()


def _hold_gil(seconds: float) -> None:
    """Hold the GIL without releasing it, like a long call into a C extension."""
    previous = sys.getswitchinterval()
    sys.setswitchinterval(seconds + 5)
    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            pass
    finally:
        sys.setswitchinterval(previous)


async def _cancel(task: asyncio.Future) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10.0)


async def _kill(child: asyncio.subprocess.Process) -> None:
    if child.returncode is None:
        child.kill()
    await child.wait()


@pytest.mark.asyncio
@pytest.mark.forked
@pytest.mark.timeout(90)
async def test_gil_hold_does_not_stall_http_routes(
    unused_tcp_port, tmp_path, monkeypatch
):
    monkeypatch.setenv("DYN_FILE_KV", str(tmp_path))
    monkeypatch.setenv("DYN_RUNTIME_NUM_WORKER_THREADS", str(WORKER_THREADS))
    loop = asyncio.get_running_loop()
    runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")
    backend = await asyncio.create_subprocess_exec(
        sys.executable, "-c", BACKEND_SCRIPT, BACKEND_ENDPOINT
    )
    readers: list[asyncio.Future] = []
    server = probe = None
    try:
        client = await runtime.endpoint(BACKEND_ENDPOINT).client()
        await asyncio.wait_for(client.wait_for_instances(), timeout=30)
        reading = [asyncio.Event() for _ in range(STREAMS)]
        readers = [asyncio.ensure_future(_read(client, event)) for event in reading]
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in reading)), timeout=30
        )

        service = HttpService(port=unused_tcp_port)
        engine = HttpAsyncEngine(Engine().generate, loop)
        service.add_chat_completions_model(MODEL, "abc123", engine)
        service.enable_endpoint("chat", True)
        server = asyncio.ensure_future(service.run(runtime))
        for _ in range(100):
            with contextlib.suppress(OSError):
                _, writer = await asyncio.open_connection("127.0.0.1", unused_tcp_port)
                writer.close()
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail("the HTTP server did not start accepting connections")

        probe = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            PROBE_SCRIPT,
            str(unused_tcp_port),
            MODEL,
            str(STREAMS),
            str(PROBE_TIMEOUT_S),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert probe.stdin is not None and probe.stdout is not None
        ready = await asyncio.wait_for(probe.stdout.readline(), timeout=30)
        assert ready.strip() == b"READY"

        hold_start = time.time()
        await asyncio.to_thread(_hold_gil, HOLD_S)
        hold_end = time.time()

        probe.stdin.write(b"done\n")
        await probe.stdin.drain()
        report = json.loads(await asyncio.wait_for(probe.stdout.readline(), timeout=30))
        during = [p for p in report["probes"] if hold_start <= p[0] <= hold_end]
        assert during, "no probe ran while the GIL was held"
        failed = [p for p in during if p[1] is not None]
        slowest = max(p[2] for p in during)
        assert not failed and slowest < PROBE_TIMEOUT_S, (
            f"/v1/models stalled while the GIL was held: {len(failed)}/{len(during)} "
            f"probes failed, slowest {slowest:.2f}s, first failure {failed[:1]}"
        )
        assert not report["failures"], f"chat streams failed: {report['failures'][:3]}"
        assert (
            report["open"] == STREAMS
        ), f"{report['open']} of {STREAMS} chat streams were still open after the hold"
        ended = [reader for reader in readers if reader.done()]
        assert not ended, f"{len(ended)} backend streams ended early: {ended[0]!r}"
        assert not server.done(), f"the HTTP server exited: {server!r}"
    finally:
        if probe is not None:
            await _kill(probe)
        if server is not None:
            service.shutdown()
            await _cancel(server)
        for reader in readers:
            await _cancel(reader)
        await _kill(backend)
        runtime.shutdown()


FAILING_STREAMS = 8
FAILING_ENDPOINT = "gil_fail_test.backend.generate"

# Sends FAILING_STREAMS requests from a process with a GIL of its own, probes the serving
# process's system `/live` until every stream ends, then prints the probes and the stream ends.
FAILING_CLIENT_SCRIPT = textwrap.dedent(
    """
    import asyncio, http.client, json, sys, threading, time
    from concurrent.futures import ThreadPoolExecutor
    from dynamo.llm.exceptions import InvalidArgument
    from dynamo.runtime import DistributedRuntime

    endpoint, port, streams, probe_timeout = (
        sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    probes, done = [], threading.Event()

    def probe():
        while not done.is_set():
            started_at, t0, error = time.time(), time.monotonic(), None
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=probe_timeout)
            try:
                # Any status will do: it is the route answering that counts, not readiness.
                c.request("GET", "/live")
                c.getresponse().read()
            except (OSError, http.client.HTTPException) as e:
                error = repr(e)
            finally:
                c.close()
            probes.append([started_at, error, time.monotonic() - t0])
            time.sleep(0.05)

    def management_request():
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            c.request("POST", endpoint, "{}", {"content-type": "application/json"})
            response = c.getresponse()
            return [response.status, response.read().decode()]
        finally:
            c.close()

    async def stream(client):
        if endpoint.startswith("/engine/"):
            return await asyncio.to_thread(management_request)
        try:
            async for _ in await client.generate({"token_ids": [1, 2, 3]}):
                pass
        except InvalidArgument as e:
            return [type(e).__name__, str(e)]
        return None

    async def main():
        runtime = client = None
        if endpoint.startswith("/engine/"):
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(max_workers=streams))
        else:
            runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp", event_plane="zmq")
            client = await runtime.endpoint(endpoint).client()
            await asyncio.wait_for(client.wait_for_instances(), timeout=30)
        prober = threading.Thread(target=probe, daemon=True)
        prober.start()
        try:
            ends = await asyncio.wait_for(
                asyncio.gather(*(stream(client) for _ in range(streams))), timeout=60)
        finally:
            done.set()
            prober.join()
        print(json.dumps({"probes": probes, "ends": ends}), flush=True)
        if runtime is not None:
            runtime.shutdown()

    asyncio.run(main())
    """
)


class RenderHold:
    """One test case's GIL hold: taken once, with its start and end times."""

    def __init__(self) -> None:
        self.once = threading.Lock()
        self.window: list[float] = []


class SlowToRenderError(InvalidArgument):
    """Holds the GIL for HOLD_S the first time any error sharing its hold is rendered
    off the event loop thread.

    Rendering is what classifying the exception does, so the hold happens while the
    other failing streams wait to be classified.
    """

    def __init__(self, message: str, hold: RenderHold) -> None:
        super().__init__(message)
        self.hold = hold

    def __str__(self) -> str:
        if threading.current_thread() is not threading.main_thread() and (
            self.hold.once.acquire(blocking=False)
        ):
            self.hold.window.append(time.time())
            _hold_gil(HOLD_S)
            self.hold.window.append(time.time())
        return super().__str__()


class FailingEngine(LLMEngine):
    """Waits until every request has arrived, then fails them all at once.

    Serves the token and raw paths through `generate` and the push path through `push`.
    """

    def __init__(self) -> None:
        self.arrived = 0
        self.all_arrived = asyncio.Event()
        self.hold = RenderHold()

    @classmethod
    async def from_args(cls, argv=None):
        raise NotImplementedError

    async def start(self, worker_id: int) -> EngineConfig:
        return EngineConfig(model="gil_fail_test_model")

    async def fail(self) -> None:
        self.arrived += 1
        if self.arrived == FAILING_STREAMS:
            self.all_arrived.set()
        await self.all_arrived.wait()
        raise SlowToRenderError("engine rejected the request", self.hold)

    async def generate(self, request, context):
        await self.fail()
        yield {}

    async def push(self, request, context, response_sender):
        await self.fail()
        yield  # an async generator, as push handlers are

    async def cleanup(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.forked
@pytest.mark.timeout(90)
@pytest.mark.parametrize("path", ["token", "raw", "push", "route", "http_handler"])
async def test_failing_streams_do_not_stall_runtime_workers(
    path, tmp_path, monkeypatch
):
    """Classifying a Python exception takes the GIL, so it must not park a runtime thread."""
    monkeypatch.setenv("DYN_FILE_KV", str(tmp_path))
    monkeypatch.setenv("DYN_RUNTIME_NUM_WORKER_THREADS", str(WORKER_THREADS))
    # The client must not bind this process's system port.
    client_env = dict(os.environ)
    client_env.pop("DYN_SYSTEM_PORT", None)
    loop = asyncio.get_running_loop()
    engine = FailingEngine()
    runtime = server = client = None
    with reserved_ports(1, DefaultPort.SYSTEM1.value) as (system_port,):
        monkeypatch.setenv("DYN_SYSTEM_PORT", str(system_port))
        try:
            client_endpoint = FAILING_ENDPOINT
            if path in ("route", "http_handler"):
                runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")

                async def failing_callback(request):
                    await engine.fail()
                    return {}

                if path == "route":
                    runtime.register_engine_route("gil_fail", failing_callback)
                else:
                    runtime.register_engine_http_handler("gil_fail", failing_callback)
                client_endpoint = "/engine/gil_fail"
            elif path == "push":
                runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")
                server = asyncio.ensure_future(
                    runtime.endpoint(FAILING_ENDPOINT).serve_endpoint(engine.push)
                )
            else:
                namespace, component, endpoint = FAILING_ENDPOINT.split(".")
                config = backend.WorkerConfig(
                    namespace,
                    component,
                    endpoint,
                    model_input=ModelInput.Text if path == "raw" else ModelInput.Tokens,
                    enable_local_indexer=False,
                    enable_kv_routing=False,
                    runtime=backend.RuntimeConfig("file", "tcp", "zmq"),
                )
                worker = backend.Worker(engine, config, loop, raw=path == "raw")
                server = asyncio.ensure_future(worker.run())

            client = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                FAILING_CLIENT_SCRIPT,
                client_endpoint,
                str(system_port),
                str(FAILING_STREAMS),
                str(PROBE_TIMEOUT_S),
                stdout=subprocess.PIPE,
                env=client_env,
            )
            assert client.stdout is not None
            line = await asyncio.wait_for(client.stdout.readline(), timeout=80)
            assert line, f"the client exited without a report: {await client.wait()}"
            report = json.loads(line)

            assert (
                len(engine.hold.window) == 2
            ), "no exception was rendered off the event loop"
            hold_start, hold_end = engine.hold.window
            during = [p for p in report["probes"] if hold_start <= p[0] <= hold_end]
            assert during, "no probe ran while the GIL was held"
            failed = [p for p in during if p[1] is not None]
            slowest = max(p[2] for p in during)
            assert not failed and slowest < PROBE_TIMEOUT_S, (
                f"/live stalled while the GIL was held: {len(failed)}/{len(during)} "
                f"probes failed, slowest {slowest:.2f}s, first failure {failed[:1]}"
            )
            if path in ("route", "http_handler"):
                assert len(report["ends"]) == FAILING_STREAMS
                for status, body in report["ends"]:
                    assert status == 500, body
                    if path == "route":
                        assert json.loads(body) == {
                            "error": "Handler error",
                            "message": "Python callback failed: SlowToRenderError: engine rejected the request",
                        }
                    else:
                        assert body == ""
            else:
                assert (
                    report["ends"]
                    == [["InvalidArgument", "engine rejected the request"]]
                    * FAILING_STREAMS
                ), report["ends"]
        finally:
            if client is not None:
                await _kill(client)
            if server is not None:
                await _cancel(server)
            if runtime is not None:
                runtime.shutdown()


DROPPED_STREAMS = 8
DROPPED_ENDPOINT = "gil_drop_test.backend.generate"
TOKENS_READ = 10
FINALIZE_TIMEOUT_S = 3.0

# Reads TOKENS_READ tokens from each of DROPPED_STREAMS streams, from a process with a GIL of
# its own, then drops them all and prints how many tokens each stream read.
DROPPING_CLIENT_SCRIPT = textwrap.dedent(
    """
    import asyncio, json, sys
    from dynamo.runtime import DistributedRuntime

    endpoint, streams, read = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    adapter = sys.argv[4]

    async def stream(client):
        n = 0
        try:
            async for _ in await client.generate({"token_ids": [1, 2, 3]}):
                n += 1
                if n == read:
                    break
        except ValueError as error:
            if adapter == "push":
                return str(error)
            raise
        return n

    async def main():
        runtime = DistributedRuntime(asyncio.get_running_loop(), "file", "tcp", event_plane="zmq")
        client = await runtime.endpoint(endpoint).client()
        await asyncio.wait_for(client.wait_for_instances(), timeout=30)
        reads = await asyncio.wait_for(
            asyncio.gather(*(stream(client) for _ in range(streams))), timeout=60)
        print(json.dumps(reads), flush=True)
        runtime.shutdown()

    asyncio.run(main())
    """
)


class EndlessEngine(LLMEngine):
    """Yields a token every 5 ms until its generator is closed, and counts the closes."""

    def __init__(self) -> None:
        self.finalized = 0

    @classmethod
    async def from_args(cls, argv=None):
        raise NotImplementedError

    async def start(self, worker_id: int) -> EngineConfig:
        return EngineConfig(model="gil_drop_test_model")

    async def generate(self, request, context):
        try:
            while True:
                await asyncio.sleep(0.005)
                yield {"token_ids": [1]}
        finally:
            self.finalized += 1

    async def push(self, request, context, response_sender):
        try:
            yield {"token_ids": [1]}
        finally:
            self.finalized += 1

    async def cleanup(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.forked
@pytest.mark.timeout(90)
@pytest.mark.parametrize("adapter", ["worker", "endpoint", "push"])
async def test_dropped_worker_streams_close_their_generators(
    adapter, tmp_path, monkeypatch
):
    """A dropped stream or rejected push yield closes its generator on an idle worker.

    The generator must be released under the GIL; released without it, pyo3 defers the release
    to the next time Rust takes the GIL, and the handler's `finally` waits for the next request.
    """
    monkeypatch.setenv("DYN_FILE_KV", str(tmp_path))
    monkeypatch.delenv("DYN_SYSTEM_PORT", raising=False)
    loop = asyncio.get_running_loop()
    engine = EndlessEngine()
    runtime = server = client = None
    try:
        if adapter in ("endpoint", "push"):
            runtime = DistributedRuntime(loop, "file", "tcp", event_plane="zmq")
            server = asyncio.ensure_future(
                runtime.endpoint(DROPPED_ENDPOINT).serve_endpoint(
                    engine.push if adapter == "push" else engine.generate
                )
            )
        else:
            namespace, component, endpoint = DROPPED_ENDPOINT.split(".")
            config = backend.WorkerConfig(
                namespace,
                component,
                endpoint,
                model_input=ModelInput.Tokens,
                enable_local_indexer=False,
                enable_kv_routing=False,
                runtime=backend.RuntimeConfig("file", "tcp", "zmq"),
            )
            server = asyncio.ensure_future(backend.Worker(engine, config, loop).run())
        client = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            DROPPING_CLIENT_SCRIPT,
            DROPPED_ENDPOINT,
            str(DROPPED_STREAMS),
            str(TOKENS_READ),
            adapter,
            stdout=subprocess.PIPE,
        )
        assert client.stdout is not None
        line = await asyncio.wait_for(client.stdout.readline(), timeout=80)
        assert line, f"the client exited without a report: {await client.wait()}"
        expected = (
            "Internal: critical error: push-mode handler yielded a response instead of "
            "pushing it to its response_sender"
            if adapter == "push"
            else TOKENS_READ
        )
        assert json.loads(line) == [expected] * DROPPED_STREAMS

        # Nothing else runs on the worker while the generators close.
        deadline = time.monotonic() + FINALIZE_TIMEOUT_S
        while engine.finalized < DROPPED_STREAMS and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert engine.finalized == DROPPED_STREAMS, (
            f"{engine.finalized} of {DROPPED_STREAMS} dropped streams closed their "
            f"generators within {FINALIZE_TIMEOUT_S}s"
        )
    finally:
        if client is not None:
            await _kill(client)
        if server is not None:
            await _cancel(server)
        if runtime is not None:
            runtime.shutdown()
