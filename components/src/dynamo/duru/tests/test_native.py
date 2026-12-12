# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the compiled bridge with engine-shaped objects, without an inference engine."""

import hashlib
import json
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamo._internal.duru import DuruWorker, measure, plan

pytestmark = [pytest.mark.pre_merge, pytest.mark.integration, pytest.mark.gpu_0]


def request(name, *, tokens=0):
    return SimpleNamespace(
        request_id=name,
        sampling_params=SimpleNamespace(extra_args={"duru_request_id": name}),
        resumable=False,
        status=SimpleNamespace(name="WAITING"),
        arrival_time=0.0,
        num_computed_tokens=0,
        num_prompt_tokens=8,
        num_output_tokens=tokens,
        num_stale_output_tokens=0,
        drop_stale_output=False,
        is_finished=lambda: False,
    )


class NativeQueue(list):
    def add_request(self, value):
        self.append(value)

    def pop_request(self):
        return self.pop(0)


@pytest.fixture
def worker_factory(tmp_path, monkeypatch):
    temporary = tempfile.TemporaryDirectory(prefix="duru-test-")
    ipc = Path(temporary.name)
    monkeypatch.setenv("DURU_IPC_DIR", str(ipc))
    monkeypatch.setenv("DURU_ACCOUNTING_TRANSPORT", "journal")
    monkeypatch.setenv("DURU_SCORES", str(tmp_path / "scores"))
    workers = []

    def create(scoring=False, waiting=(), holders=()):
        directory = tmp_path / f"worker-{len(workers)}"
        monkeypatch.setenv("DURU_WORK_DIR", str(directory))
        monkeypatch.setenv("DURU_ENABLE_SCORING", str(int(scoring)))
        scheduler = SimpleNamespace(
            num_spec_tokens=0,
            num_sampled_tokens_per_step=1,
            waiting=NativeQueue(waiting),
            kv_holding_waiting=NativeQueue(holders),
            requests={r.request_id: r for r in [*waiting, *holders]},
        )
        worker = DuruWorker(scheduler)
        workers.append(worker)
        return worker, scheduler, directory / "compact-work.jsonl"

    create.ipc = ipc
    yield create
    for worker in workers:
        worker.close()
    temporary.cleanup()


def test_output_reentry_rejections_and_terminal_ack(worker_factory):
    a, b = request("a"), request("b")
    worker, scheduler, ledger = worker_factory(waiting=[a, b])
    assert worker.schedule(scheduler, lambda throttle: throttle, (True,), {}) is True
    output = SimpleNamespace(
        scheduled_spec_decode_tokens={}, num_scheduled_tokens={"a": 8, "b": 8}
    )
    worker.after_schedule(scheduler, output, lambda _: None)

    def accept(*_):
        # These methods reenter the same native worker while its outer callback is active.
        worker.reject(["b"])
        a.num_output_tokens += 1
        b.num_output_tokens += 1
        a.is_finished = lambda: True
        worker.finish_requests(lambda: [b], (), {})
        time.sleep(0.12)  # clock tick must not overtake accepted work
        return "accepted"

    assert worker.accept_output(scheduler, output, None, accept) == "accepted"
    worker.close()
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    work = next(e for e in events if e["event"] == "accepted_output")
    assert [(s["client_request_id"], s["generated_tokens"]) for s in work["steps"]] == [
        ("a", 1)
    ]
    assert all(
        e["event"] != "watermark"
        for e in events
        if work["steps"][0]["scheduled_at"] < e["time"] < work["steps"][0]["end"]
    )
    assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["event"] == "stream_end"
    finished = [
        r["client_request_id"]
        for e in events
        if e["event"] == "worker_request_finished"
        for r in e["requests"]
    ]
    assert finished == ["b", "a"]


@pytest.mark.parametrize("stale,replaced", [(True, False), (False, True)])
def test_unaccepted_output_is_not_charged(worker_factory, stale, replaced):
    a = request("a")
    worker, scheduler, ledger = worker_factory(waiting=[a])
    output = SimpleNamespace(
        scheduled_spec_decode_tokens={}, num_scheduled_tokens={"a": 8}
    )
    worker.after_schedule(scheduler, output, lambda _: None)
    a.num_stale_output_tokens = int(stale)
    a.drop_stale_output = stale
    if replaced:
        scheduler.requests["a"] = request("a")
    worker.accept_output(scheduler, output, None, lambda *_: None)
    worker.close()
    assert (
        next(
            json.loads(line)["steps"]
            for line in ledger.read_text().splitlines()
            if json.loads(line)["event"] == "accepted_output"
        )
        == []
    )


def test_output_failure_stops_accounting(worker_factory):
    a = request("a")
    worker, scheduler, ledger = worker_factory(waiting=[a])
    output = SimpleNamespace(
        scheduled_spec_decode_tokens={}, num_scheduled_tokens={"a": 8}
    )
    worker.after_schedule(scheduler, output, lambda _: None)

    def failed(*_):
        raise ValueError("engine failed")

    with pytest.raises(ValueError, match="engine failed"):
        worker.accept_output(scheduler, output, None, failed)
    with pytest.raises(RuntimeError, match="callback failed"):
        worker.close()
    assert all(
        json.loads(line)["event"] != "stream_end"
        for line in ledger.read_text().splitlines()
    )


def test_queue_fifo_peek_reinsertion_and_bulk_removal(worker_factory):
    a, b, c = [request(n) for n in "abc"]
    worker, scheduler, _ = worker_factory(True, [a, b, c])
    queue = scheduler.waiting

    def schedule(throttle_prefills, *, marker):
        assert throttle_prefills is True
        assert marker == "forwarded"
        assert queue.peek_request() is a
        a.status.name = "RUNNING"
        assert queue.pop_request() is a
        queue.prepend_request(a)
        queue.remove_requests([a, a, c])
        queue.add_request(c)
        assert list(queue) == [b, c]
        assert queue.pop_request() is b
        assert queue.pop_request() is c
        assert not queue

    worker.schedule(scheduler, schedule, (True,), {"marker": "forwarded"})


def test_scores_are_pinned_and_unscored_requests_remain_schedulable(
    worker_factory, tmp_path
):
    a, b, c, holder = [request(n) for n in ["a", "b", "c", "holder"]]
    b.status.name = "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR"
    logical = tmp_path / "scores"
    address = worker_factory.ipc / (
        hashlib.sha256(str(logical).encode()).hexdigest()[:32] + ".sock"
    )
    snapshot = {
        "observation_time": time.monotonic(),
        "requests": {"a": {"score": 1.0}, "b": {"score": 2.0}},
    }
    stop = threading.Event()
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(address))
    listener.listen()
    listener.settimeout(0.05)

    def publish():
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            with connection:
                payload = json.dumps(snapshot).encode()
                connection.sendall(struct.pack("!I", len(payload)) + payload)

    thread = threading.Thread(target=publish)
    thread.start()
    try:
        worker, scheduler, _ = worker_factory(True, [a, b, c], [holder])
        deadline = time.monotonic() + 2
        while (
            worker.schedule(scheduler, lambda: scheduler.waiting.peek_request(), (), {})
            is not b
        ):
            assert time.monotonic() < deadline
            time.sleep(0.01)

        def schedule():
            assert list(scheduler.waiting) == [a, b, c]
            assert list(scheduler.kv_holding_waiting) == [holder]
            snapshot["requests"] = {"a": {"score": 9.0}, "b": {"score": 1.0}}
            time.sleep(0.06)
            assert scheduler.waiting.pop_request() is b
            assert scheduler.waiting.pop_request() is a
            # Unknown requests rank after scored requests but must not wait for
            # the next global accounting watermark when native capacity fits.
            assert scheduler.waiting.pop_request() is c
            probe = request("probe")
            probe.sampling_params.extra_args = {}
            scheduler.waiting.add_request(probe)
            scheduler.waiting.add_request(b)
            assert scheduler.waiting.pop_request() is probe
            assert scheduler.waiting.pop_request() is b
            scheduler.waiting.prepend_request(c)
            raise RuntimeError("native scheduling failed")

        with pytest.raises(RuntimeError, match="native scheduling failed"):
            worker.schedule(scheduler, schedule, (), {})
        assert list(scheduler.waiting) == [c]
        assert list(scheduler.kv_holding_waiting) == [holder]
    finally:
        stop.set()
        thread.join()
        listener.close()


def test_untagged_canary_runs_without_accounting(worker_factory):
    tagged, canary = request("tagged"), request("canary")
    canary.sampling_params.extra_args = None
    worker, scheduler, ledger = worker_factory(True, [canary, tagged])
    worker.validate_request(canary)
    assert worker.schedule(scheduler, scheduler.waiting.pop_request, (), {}) is canary
    output = SimpleNamespace(
        scheduled_spec_decode_tokens={}, num_scheduled_tokens={"canary": 8, "tagged": 8}
    )
    worker.after_schedule(scheduler, output, lambda _: None)

    def accept(*_):
        tagged.num_output_tokens = canary.num_output_tokens = 1
        return "ok"

    assert worker.accept_output(scheduler, output, None, accept) == "ok"
    assert worker.finish_requests(lambda: [canary, tagged], (), {}) == [canary, tagged]
    worker.close()
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [s["client_request_id"] for r in rows for s in r.get("steps", [])] == [
        "tagged"
    ]
    assert [s["client_request_id"] for r in rows for s in r.get("requests", [])] == [
        "tagged"
    ]


def test_broken_transport_preserves_callbacks_and_restores_native_queues(
    worker_factory, monkeypatch
):
    monkeypatch.setenv("DURU_ACCOUNTING_TRANSPORT", "memory")
    a, b, holding = request("a"), request("b"), request("holding")
    worker, scheduler, logical = worker_factory(True, [a, b], [holding])
    address = worker_factory.ipc / (
        hashlib.sha256(str(logical).encode()).hexdigest()[:32] + ".sock"
    )
    peer = socket.socket(socket.AF_UNIX)
    peer.settimeout(2)
    peer.connect(str(address))
    assert peer.recv(4)
    output = SimpleNamespace(
        scheduled_spec_decode_tokens={}, num_scheduled_tokens={"a": 8}
    )
    calls = []

    def scheduled(_):
        calls.append("scheduled")

    worker.after_schedule(scheduler, output, scheduled)

    def accept(*_):
        calls.append("output")
        peer.close()
        # Force the writer to observe the disconnect within the callback.
        worker.finish_requests(lambda: [b], (), {})
        with pytest.raises(RuntimeError):
            worker.flush()
        a.num_output_tokens += 1
        return "delivered"

    assert worker.accept_output(scheduler, output, None, accept) == "delivered"

    def native():
        assert isinstance(scheduler.waiting, NativeQueue)
        assert isinstance(scheduler.kv_holding_waiting, NativeQueue)
        return scheduler.waiting.pop_request()

    assert worker.schedule(scheduler, native, (), {}) is a
    assert worker.schedule(scheduler, native, (), {}) is b
    assert scheduler.kv_holding_waiting == [holding]
    worker.after_schedule(scheduler, output, scheduled)
    assert (
        worker.accept_output(
            scheduler, output, None, lambda *_: calls.append("native output")
        )
        is None
    )
    assert calls == ["scheduled", "output", "scheduled", "native output"]
    assert worker.finish_requests(lambda: [holding], (), {}) == [holding]
    with pytest.raises(ValueError, match="engine error"):
        worker.finish_requests(
            lambda: (_ for _ in ()).throw(ValueError("engine error")), (), {}
        )
    worker.close()


def test_calibration_generates_tables_and_resumes(tmp_path):
    options = dict(
        cap=128,
        alignment=8,
        max_prefill=2,
        prefix_points=2,
        decode_points=2,
        repeats=2,
        warmups=1,
        decode_tokens=12,
    )
    grid = json.loads(plan(json.dumps(options), tmp_path / "plan.json"))
    ledger = tmp_path / "work.jsonl"
    ledger.touch()

    class Adapter:
        vocab_size = 1024
        calls = 0
        sequence = 0
        pending = []
        cached = 0
        repetitions = {}

        def reset(self):
            self.cached = 0

        def submit(self, prompt, count, rid, salt):
            self.calls += 1
            d = int(salt.rsplit("D", 1)[1]) if "-D" in salt else 0
            cached = min(self.cached, d)
            self.pending = []
            point = (salt, len(prompt) - cached, count)
            repetition = self.repetitions.get(point, 0)
            self.repetitions[point] = repetition + 1
            interval = (0.1, 0.01, 0.03)[repetition % 3]
            for n in range(count):
                p = len(prompt) - cached if n == 0 else 1
                computed = cached if n == 0 else len(prompt) + n - 1
                self.pending.append(
                    dict(
                        client_request_id=rid,
                        scheduled_at=1.0 + n * interval / 2,
                        end=1.0 + n * interval / 2 + interval,
                        p=p,
                        d=computed,
                        k=p + computed,
                        phase="prefill" if n == 0 else "decode",
                        generated_tokens=1,
                        accepted=True,
                    )
                )
            self.cached = d
            return dict(output_tokens=count, cached_tokens=cached)

        def drain(self):
            self.sequence += 1
            with ledger.open("a") as output:
                output.write(
                    json.dumps(
                        dict(
                            sequence=self.sequence,
                            time=100.0,
                            event="accepted_output",
                            steps=self.pending,
                        )
                    )
                    + "\n"
                )

    adapter = Adapter()
    adapter.ledger = ledger
    identity = dict(
        plan=grid,
        contract=dict(timing_metric="engine_service_time_v1"),
        vocab_size=1024,
        decode_timing="nonoverlapping_step_intervals_v2",
        prompt_sampling="fastrand_v1",
    )
    directory = tmp_path / "measurement"
    result = json.loads(measure(directory, json.dumps(identity), adapter, False))
    assert result["prefill"]["P"] == grid["P"]
    assert all(
        abs(value - 20) < 1e-8 for row in result["prefill"]["wall_ms"] for value in row
    )
    assert all(abs(row["wall_ms"] - 10) < 1e-8 for row in result["decode"]["grid"])
    calls = adapter.calls
    assert (
        json.loads(
            measure(
                directory, json.dumps(identity, sort_keys=True, indent=2), adapter, True
            )
        )
        == result
    )
    assert adapter.calls == calls
    checkpoint = directory / "checkpoint.json"
    saved = json.loads(checkpoint.read_text())
    saved["points"][0]["wall_ms"] = -1
    checkpoint.write_text(json.dumps(saved))
    assert json.loads(measure(directory, json.dumps(identity), adapter, True)) == result
    assert adapter.calls > calls
    old_method = dict(identity)
    old_method["decode_timing"] = "accepted_step_intervals_v1"
    with pytest.raises(RuntimeError, match="decode timing method"):
        measure(directory, json.dumps(old_method), adapter, True)
    old_method.pop("prompt_sampling")
    with pytest.raises(RuntimeError, match="prompt sampler"):
        measure(directory, json.dumps(old_method), adapter, True)
    identity["contract"]["changed"] = True
    with pytest.raises(RuntimeError, match="Cannot resume"):
        measure(directory, json.dumps(identity), adapter, True)
