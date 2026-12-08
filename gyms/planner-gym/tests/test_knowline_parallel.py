# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import queue
import threading
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from script_imports import import_script

parallel = import_script("run_knowline")
assign_shards = parallel.assign_shards
node_options = parallel.node_options
detect_gpu_resource = parallel.gpu_resource
node_shape = parallel.node_shape

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.fixture(autouse=True)
def cluster_with_a_gpu_resource(monkeypatch):
    """The cluster of these tests schedules its GPUs as the resource `gpu`."""
    monkeypatch.setattr(parallel, "gpu_resource", lambda: "gpu")


class ParallelPlanTests(unittest.TestCase):
    def cases(self):
        return [
            {
                "case_id": f"{group}-{i:02}",
                "group": group,
                "duration_s": (i + 1) * 100,
                "bytes": i * 500,
            }
            for group in ("A-HT", "A-LC", "D-HT", "D-LC")
            for i in range(15)
        ]

    def test_sixty_cases_have_one_owner_and_two_balanced_node_queues(self):
        cases = self.cases()
        shards = assign_shards(cases)
        self.assertEqual(len(shards), 2)
        self.assertTrue(all(len(shard["case_ids"]) > 4 for shard in shards))
        owners = {
            case: shard["shard"] for shard in shards for case in shard["case_ids"]
        }
        self.assertNotEqual(owners["D-HT-14"], owners["D-LC-14"])
        assigned = [case for shard in shards for case in shard["case_ids"]]
        self.assertCountEqual(assigned, [job["case_id"] for job in cases])
        self.assertEqual(len(set(assigned)), 60)
        self.assertEqual(shards, assign_shards(list(reversed(cases))))

    def test_subset_has_no_unselected_case_or_duplicate(self):
        cases = self.cases()[:46]
        shards = assign_shards(cases)
        self.assertEqual(len(shards), 2)
        self.assertCountEqual(
            [case for shard in shards for case in shard["case_ids"]],
            [job["case_id"] for job in cases],
        )

    def test_duplicate_or_empty_selection_rejected(self):
        cases = self.cases()
        with self.assertRaises(ValueError):
            assign_shards([])
        cases[-1] = cases[0]
        with self.assertRaises(ValueError):
            assign_shards(cases)

    def test_one_case_per_node_has_two_independent_owners(self):
        cases = self.cases()[:2]
        shards = assign_shards(cases, lanes_per_node=1)
        self.assertEqual([shard["shard"] for shard in shards], [0, 1])
        self.assertTrue(all(len(shard["case_ids"]) == 1 for shard in shards))
        self.assertCountEqual(
            [shard["case_ids"][0] for shard in shards],
            [job["case_id"] for job in cases],
        )

    def test_invalid_lane_count_rejected(self):
        for lanes in (0, -1, True, 1.5):
            with self.subTest(lanes=lanes), self.assertRaises(ValueError):
                assign_shards(self.cases(), lanes_per_node=lanes)

    def test_lane_count_follows_the_node_and_not_a_fixed_limit(self):
        shards = assign_shards(self.cases(), lanes_per_node=6, nodes=3)
        self.assertEqual(len(shards), 3)
        self.assertEqual(sum(len(shard["case_ids"]) for shard in shards), 60)

    def test_invalid_node_count_rejected(self):
        for nodes in (0, -1, True, 1.5):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                assign_shards(self.cases(), nodes=nodes)

    def test_node_count_never_creates_empty_owners(self):
        self.assertEqual(len(assign_shards(self.cases()[:1], nodes=2)), 1)


def test_reference_node_keeps_the_guards_of_the_saved_results():
    assert node_shape(4) == {
        "gpus": 8,
        "cpu_cores": 64,
        "memory_gib": 1900,
        "memory_headroom_gib": 200,
        "run_memory_gib": 384,
        "isolated_run_memory_gib": 1400,
    }
    assert node_options(node_shape(4), "gpu") == [
        "--cpus-per-task=64",
        "--mem=1900G",
        "--gres=gpu:8",
    ]


def test_smaller_node_lowers_the_guards_to_what_it_holds():
    node = node_shape(2, cpu_cores=32, memory_gib=512)
    assert node["gpus"] == 4
    # An eighth of the node stays free; the lanes share the rest.
    assert node["memory_headroom_gib"] == 64
    assert node["run_memory_gib"] == 224
    assert node["isolated_run_memory_gib"] == 448
    assert 2 * node["run_memory_gib"] + node["memory_headroom_gib"] <= 512
    assert node_options(node, "gpu") == [
        "--cpus-per-task=32",
        "--mem=512G",
        "--gres=gpu:4",
    ]
    # A larger node does not raise the guards above the reference ones.
    assert node_shape(2, cpu_cores=128, memory_gib=4000)["run_memory_gib"] == 384


def test_gpu_request_names_the_resource_of_the_cluster():
    assert node_options(node_shape(4), "gpu:h100")[-1] == "--gres=gpu:h100:8"
    # A cluster whose exclusive nodes expose their GPUs without a resource.
    assert node_options(node_shape(4), "") == ["--cpus-per-task=64", "--mem=1900G"]


@pytest.mark.parametrize(
    "settings, resource",
    [
        ("AuthType = auth/munge\nGresTypes               = gpu\n", "gpu"),
        ("GresTypes               = mps,gpu\n", "gpu"),
        ("GresTypes               = (null)\n", ""),
    ],
)
def test_gpu_resource_is_read_from_the_clusters_slurm(monkeypatch, settings, resource):
    monkeypatch.delenv("KNOWLINE_GPU_RESOURCE", raising=False)
    monkeypatch.setattr(
        parallel.subprocess, "check_output", lambda command, **options: settings
    )
    assert detect_gpu_resource() == resource
    # The variable overrides what the cluster reports, also with no resource.
    monkeypatch.setenv("KNOWLINE_GPU_RESOURCE", "gpu:h100")
    assert detect_gpu_resource() == "gpu:h100"
    monkeypatch.setenv("KNOWLINE_GPU_RESOURCE", "")
    assert detect_gpu_resource() == ""


def _no_scontrol(command, **options):
    raise FileNotFoundError(command[0])


def _scontrol_fails(command, **options):
    raise parallel.subprocess.CalledProcessError(1, command)


@pytest.mark.parametrize(
    "scontrol",
    [_no_scontrol, _scontrol_fails, lambda command, **options: "AuthType = munge\n"],
    ids=["missing", "failing", "without resource types"],
)
def test_an_unreadable_cluster_needs_the_gpu_resource_named(monkeypatch, scontrol):
    monkeypatch.delenv("KNOWLINE_GPU_RESOURCE", raising=False)
    monkeypatch.setattr(parallel.subprocess, "check_output", scontrol)
    # No request would let Slurm choose a node with too few GPUs unnoticed.
    with pytest.raises(RuntimeError, match="Set KNOWLINE_GPU_RESOURCE"):
        detect_gpu_resource()
    monkeypatch.setenv("KNOWLINE_GPU_RESOURCE", "")
    assert detect_gpu_resource() == ""


@pytest.mark.parametrize(
    "shape, message",
    [
        ({"lanes": 0}, "lanes per node"),
        ({"lanes": True}, "lanes per node"),
        ({"lanes": 4, "cpu_cores": 7}, "4 lanes need 8 CPU cores"),
        ({"lanes": 4, "cpu_cores": 0}, "CPU cores per node"),
        ({"lanes": 4, "memory_gib": 1.5}, "GiB RAM per node"),
        ({"lanes": 4, "memory_gib": 32}, "under 8 GiB for each of 4 lanes"),
    ],
)
def test_node_shape_rejects_a_node_that_cannot_hold_its_lanes(shape, message):
    with pytest.raises(ValueError, match=message):
        node_shape(**shape)


@pytest.fixture
def lane_fixture(tmp_path, monkeypatch):
    core = parallel.core
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "TRACE_DIR", tmp_path / "traces")
    core.TRACE_DIR.mkdir()
    states = {}
    jobs = queue.Queue()
    for i in range(10):
        case = f"case-{i}"
        (tmp_path / "cases" / case).mkdir(parents=True)
        (core.TRACE_DIR / f"{case}.jsonl").write_bytes(b"x")
        states[case] = {"state": "pending", "attempts": []}
        jobs.put({"case_id": case, "bytes": 1})
    monkeypatch.setattr(core, "read_state", lambda case: dict(states[case]))
    monkeypatch.setattr(
        core, "save", lambda path, state: states.__setitem__(path.parent.name, state)
    )
    monkeypatch.setattr(core, "harvest", lambda directory, state: [])
    monkeypatch.setattr(
        parallel.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=1900 * 1024**3),
    )
    servers = {}
    server_history = []

    class Server:
        stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout=None):
            return 0

    def start(lane, cpus, allocation):
        assert cpus
        if lane in servers:
            assert servers[lane].stopped, "Stop the old server before replacement"
        servers[lane] = Server()
        server_history.append((lane, allocation, servers[lane]))
        return servers[lane], None  # No HTTP server or model is used by these tests.

    monkeypatch.setattr(core, "start_server", start)
    return SimpleNamespace(
        states=states,
        jobs=jobs,
        servers=servers,
        server_history=server_history,
        root=tmp_path,
    )


@pytest.mark.timeout(60)
def test_two_lanes_drain_queue_once_reuse_servers_and_skip_completed(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    fixture.states["case-0"]["state"] = "completed"
    barrier = threading.Barrier(2)
    seen_lanes = set()
    processed = []

    def run(job, lane, cpus, port, deadline, isolated, memory_gib):
        if lane not in seen_lanes:
            seen_lanes.add(lane)
            barrier.wait(timeout=5)
        processed.append(job["case_id"])
        fixture.states[job["case_id"]]["state"] = "completed"

    monkeypatch.setattr(parallel.core, "run_case", run)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                parallel.run_lane,
                lane,
                fixture.jobs,
                [lane],
                fixture.root,
                time.monotonic() + 600,
                False,
            )
            for lane in range(2)
        ]
        assert [future.result() for future in futures] == [[], []]
    assert Counter(processed) == Counter({f"case-{i}": 1 for i in range(1, 10)})
    assert len(fixture.servers) == 2
    assert len(fixture.server_history) == 2
    assert all(server.stopped for server in fixture.servers.values())
    assert all(state["state"] == "completed" for state in fixture.states.values())


def test_case_failure_does_not_discard_queued_work(lane_fixture, monkeypatch):
    fixture = lane_fixture

    def run(job, *args):
        case = job["case_id"]
        if case == "case-0":
            fixture.states[case]["state"] = "running"
            raise ValueError("test replay failure")
        fixture.states[case]["state"] = "completed"

    monkeypatch.setattr(parallel.core, "run_case", run)
    errors = parallel.run_lane(
        0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
    )
    assert [error["case_id"] for error in errors] == ["case-0"]
    assert fixture.states["case-0"]["state"] == "failed"
    assert all(
        fixture.states[f"case-{i}"]["state"] == "completed" for i in range(1, 10)
    )
    assert len(fixture.servers) == 1
    assert len(fixture.server_history) == 2


def transport_failure(state):
    state.update(
        state="failed",
        last_error={
            "type": "RuntimeError",
            "message": "Jev decision failed (TimeoutError); see decision log",
        },
    )


def test_timeout_restarts_server_then_resumes_same_case(lane_fixture, monkeypatch):
    fixture = lane_fixture
    fixture.states["case-9"]["state"] = "completed"
    processed = []
    servers = []

    def run(job, *args):
        case = job["case_id"]
        processed.append(case)
        servers.append(fixture.servers[0])
        state = fixture.states[case]
        if len(processed) == 1:
            state["saved_decisions"] = 3059
            transport_failure(state)
        else:
            if case == "case-0":
                assert state["saved_decisions"] == 3059
                assert state["state"] == "pending_server_retry"
            state["state"] = "completed"

    monkeypatch.setattr(parallel.core, "run_case", run)
    assert (
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
        )
        == []
    )
    assert processed == ["case-0", "case-0"] + [f"case-{i}" for i in range(1, 9)]
    assert servers[0] is not servers[1]
    assert all(server is servers[1] for server in servers[2:])
    assert len(fixture.server_history) == 2
    assert len({path for _, path, _ in fixture.server_history}) == 2
    assert all(server.stopped for _, _, server in fixture.server_history)


def test_repeated_timeout_is_bounded_and_next_case_gets_fresh_server(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    processed = []

    def run(job, *args):
        case = job["case_id"]
        processed.append(case)
        if case == "case-0":
            transport_failure(fixture.states[case])
        else:
            fixture.states[case]["state"] = "completed"

    monkeypatch.setattr(parallel.core, "run_case", run)
    errors = parallel.run_lane(
        0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
    )
    assert processed.count("case-0") == 3
    assert errors[0]["type"] == "ServerRetryLimit"
    assert fixture.states["case-0"]["state"] == "failed"
    assert fixture.states["case-0"]["server_failures"] == 3
    assert len(fixture.server_history) == 4
    assert all(
        fixture.states[f"case-{i}"]["state"] == "completed" for i in range(1, 10)
    )


def test_expired_allocation_preserves_pending_server_retry(lane_fixture, monkeypatch):
    fixture = lane_fixture
    clock = [1000]
    monkeypatch.setattr(parallel.time, "monotonic", lambda: clock[0])

    def run(job, *args):
        transport_failure(fixture.states[job["case_id"]])
        clock[0] = 1500

    monkeypatch.setattr(parallel.core, "run_case", run)
    assert parallel.run_lane(0, fixture.jobs, [0], fixture.root, 1600, False) == []
    assert fixture.states["case-0"]["state"] == "pending_server_retry"
    assert fixture.jobs.qsize() == 9
    assert all(server.stopped for _, _, server in fixture.server_history)


def test_replay_timeout_recycles_server_without_retrying_in_same_allocation(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    processed = []

    def run(job, *args):
        case = job["case_id"]
        processed.append(case)
        fixture.states[case]["state"] = (
            "pending_continuation" if case == "case-0" else "completed"
        )

    monkeypatch.setattr(parallel.core, "run_case", run)
    assert (
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
        )
        == []
    )
    assert processed.count("case-0") == 1
    assert len(fixture.server_history) == 2


def test_lane_passes_its_memory_guard_and_waits_for_its_headroom(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    guards = []

    def run(job, lane, cpus, port, deadline, isolated, memory_gib):
        guards.append(memory_gib)
        fixture.states[job["case_id"]]["state"] = "completed"

    monkeypatch.setattr(parallel.core, "run_case", run)
    deadline = time.monotonic() + 600
    assert (
        parallel.run_lane(0, fixture.jobs, [0], fixture.root, deadline, False, 224, 64)
        == []
    )
    assert guards == [224] * 10
    # The host of the fixture has 1900 GiB free: a larger headroom is not met.
    fixture.jobs.put({"case_id": "case-0", "bytes": 1})
    fixture.states["case-0"]["state"] = "pending"
    with pytest.raises(RuntimeError, match="memory headroom"):
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, deadline, False, 224, 2000
        )
    assert fixture.states["case-0"]["state"] == "pending"


def test_replay_needs_the_headroom_that_is_left_once_the_model_is_loaded(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    replays = []
    monkeypatch.setattr(
        parallel.core, "run_case", lambda job, *args: replays.append(job)
    )
    # 65 GiB are free until the model server takes two of them.
    monkeypatch.setattr(
        parallel.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=(63 if fixture.servers else 65) * 1024**3),
    )
    with pytest.raises(RuntimeError, match="memory headroom"):
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False, 224, 64
        )
    assert not replays
    assert fixture.states["case-0"]["state"] == "pending"
    assert len(fixture.server_history) == 1
    assert all(server.stopped for _, _, server in fixture.server_history)


def test_unexpected_error_ends_the_lane_without_failing_its_case(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture

    def run(job, *args):
        raise AttributeError("test programming error")

    monkeypatch.setattr(parallel.core, "run_case", run)
    with pytest.raises(AttributeError, match="programming error"):
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
        )
    assert fixture.states["case-0"]["state"] == "pending"
    assert fixture.jobs.qsize() == 9
    assert all(server.stopped for _, _, server in fixture.server_history)


def test_deadline_preserves_unstarted_queue(lane_fixture):
    fixture = lane_fixture
    assert (
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 100, False
        )
        == []
    )
    assert fixture.jobs.qsize() == 10
    assert not fixture.servers
    assert all(state["state"] == "pending" for state in fixture.states.values())


def test_server_failure_leaves_cases_pending(lane_fixture, monkeypatch):
    fixture = lane_fixture

    def fail(*args):
        raise RuntimeError("test model startup failure")

    monkeypatch.setattr(parallel.core, "start_server", fail)
    with pytest.raises(RuntimeError, match="startup failure"):
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
        )
    assert all(state["state"] == "pending" for state in fixture.states.values())


def test_missing_input_waits_for_continuation_without_blocking_other_cases(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    (parallel.core.TRACE_DIR / "case-0.jsonl").unlink()
    monkeypatch.setattr(
        parallel.core,
        "run_case",
        lambda job, *args: fixture.states[job["case_id"]].update(state="completed"),
    )
    assert (
        parallel.run_lane(
            0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
        )
        == []
    )
    assert fixture.states["case-0"]["state"] == "waiting_for_data"
    assert all(
        fixture.states[f"case-{i}"]["state"] == "completed" for i in range(1, 10)
    )


def test_rejected_audit_fails_its_case_without_stopping_recovery(tmp_path, monkeypatch):
    core = parallel.core
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "harvest", lambda directory, state: [])
    monkeypatch.setattr(parallel, "summarize_decisions", lambda path: {"errors": 0})
    cases = ("over-budget", "unreadable", "within-budget")
    for case in cases:
        attempt = tmp_path / "cases" / case / "attempt-001"
        attempt.mkdir(parents=True)
        result = {
            "status": "ok",
            "autoscaler": "KnowLine-31B",
            "runtime": {"gpu_budget": 8},
        }
        (attempt / "results.json").write_text(
            json.dumps({"summary": {"status": "ok"}, "results": [result]})
        )
        core.save(
            tmp_path / "cases" / case / "state.json",
            {"state": "running", "attempts": [{"directory": str(attempt)}]},
        )

    def audit(session, budget):
        if "over-budget" in str(session):
            raise ValueError("GPU budget exceeded at 5000 ms: 12 > 8")
        if "unreadable" in str(session):
            raise PermissionError(13, "Permission denied", "telemetry.jsonl")
        return {"peak_allocated_gpus": 8, "gpu_budget": budget, "telemetry_samples": 3}

    monkeypatch.setattr(parallel, "audit_budget", audit)
    for case in cases:
        parallel.recover_case(case)
    rejected = core.read_state("over-budget")
    assert rejected["state"] == "failed" and "budget_audit" not in rejected
    assert "12 > 8" in rejected["last_error"]["message"]
    assert not core.is_server_failure(rejected)
    unreadable = core.read_state("unreadable")
    assert unreadable["state"] == "failed" and "budget_audit" not in unreadable
    assert unreadable["last_error"]["type"] == "PermissionError"
    completed = core.read_state("within-budget")
    assert completed["state"] == "completed"
    # The audit is recorded with the result it is of.
    result = tmp_path / "cases/within-budget/attempt-001/results.json"
    assert completed["results_sha256"] == core.digest(result)
    # The rejection is saved: a later allocation has nothing left to recover.
    monkeypatch.setattr(parallel, "audit_budget", None)
    parallel.recover_case("over-budget")
    assert core.read_state("over-budget")["state"] == "failed"


@pytest.fixture
def round_cases(tmp_path, monkeypatch):
    """Three regular cases and two that must run alone, none with a staged trace."""
    core = parallel.core
    monkeypatch.setattr(core, "TRACE_DIR", tmp_path)
    states = {f"regular-{i}": "pending" for i in range(3)}
    states.update({f"alone-{i}": "pending_isolated" for i in range(2)})
    monkeypatch.setattr(
        core,
        "read_state",
        lambda case: (
            states[case] if isinstance(states[case], dict) else {"state": states[case]}
        ),
    )
    jobs = [{"case_id": case, "bytes": 1} for case in states]

    def stage(*cases):
        for case in cases:
            (tmp_path / f"{case}.jsonl").write_bytes(b"x")

    def select(lanes, cases=None):
        active = [job for job in jobs if cases is None or job["case_id"] in cases]
        chosen, isolated = parallel.select_round(active, lanes)
        return tuple(job["case_id"] for job in chosen), isolated

    return SimpleNamespace(stage=stage, select=select, states=states)


REGULAR = ("regular-0", "regular-1", "regular-2")


@pytest.mark.parametrize("lanes", [1, 4])
def test_staged_regular_cases_run_before_any_case_runs_alone(round_cases, lanes):
    round_cases.stage("regular-1", "alone-0")
    assert round_cases.select(lanes) == (REGULAR, lanes == 1)


@pytest.mark.parametrize("lanes", [1, 4])
def test_missing_inputs_do_not_block_a_staged_case_that_runs_alone(round_cases, lanes):
    round_cases.stage("alone-1")
    # The lane records the missing regular inputs, then runs the staged case.
    assert round_cases.select(lanes) == ((*REGULAR, "alone-1"), True)


def test_missing_inputs_everywhere_keep_the_regular_queue(round_cases):
    assert round_cases.select(4) == (REGULAR, False)


def test_one_case_runs_alone_per_allocation_and_a_staged_one_first(round_cases):
    alone = {"alone-0", "alone-1"}
    assert round_cases.select(4, alone) == (("alone-0",), True)
    round_cases.stage("alone-1")
    assert round_cases.select(4, alone) == (("alone-1",), True)
    round_cases.stage("alone-0")
    assert round_cases.select(4, alone) == (("alone-0",), True)


@pytest.mark.parametrize("state", ["pending_continuation", "waiting_for_data"])
def test_a_case_keeps_running_alone_after_a_timeout_or_a_missing_trace(
    round_cases, state
):
    # It ran alone, then timed out or found its trace away: no longer
    # `pending_isolated`, and still not a case for a shared node.
    round_cases.states["alone-0"] = {"state": state, "run_alone": True}
    round_cases.stage("alone-0")
    assert round_cases.select(4, {"alone-0"}) == (("alone-0",), True)
    round_cases.stage("regular-1")
    assert round_cases.select(4) == (REGULAR, False)
    assert round_cases.select(4, {"alone-0", "alone-1"}) == (("alone-0",), True)


def test_a_rejected_decision_log_fails_its_case_and_is_not_read_again(
    lane_fixture, monkeypatch
):
    fixture = lane_fixture
    reads = []

    def harvest(directory, state):
        reads.append(directory.name)
        if directory.name == "case-0":
            raise ValueError("decision 3 differs from the saved prefix")
        return []

    def run(job, *args):
        case = job["case_id"]
        fixture.states[case]["state"] = "running"
        # As run_case does after the replay: the attempt's log is merged.
        parallel.core.harvest(fixture.root / "cases" / case, fixture.states[case])
        fixture.states[case]["state"] = "completed"

    monkeypatch.setattr(parallel.core, "harvest", harvest)
    monkeypatch.setattr(parallel.core, "run_case", run)
    errors = parallel.run_lane(
        0, fixture.jobs, [0], fixture.root, time.monotonic() + 600, False
    )
    assert [error["case_id"] for error in errors] == ["case-0"]
    assert "differs from the saved prefix" in errors[0]["message"]
    assert fixture.states["case-0"]["state"] == "failed"
    assert all(
        fixture.states[f"case-{i}"]["state"] == "completed" for i in range(1, 10)
    )
    # A later allocation leaves the failed case alone and recovers the others.
    monkeypatch.setattr(parallel.core, "ROOT", fixture.root)
    reads.clear()
    for i in range(10):
        parallel.recover_case(f"case-{i}")
    assert reads == []


def test_recovery_fails_a_case_whose_stopped_attempt_logged_other_decisions(
    tmp_path, monkeypatch
):
    core = parallel.core
    monkeypatch.setattr(core, "ROOT", tmp_path)
    for case in ("conflict", "plain"):
        attempt = tmp_path / "cases" / case / "attempt-001"
        attempt.mkdir(parents=True)
        core.save(
            tmp_path / "cases" / case / "state.json",
            {"state": "running", "attempts": [{"directory": str(attempt)}]},
        )

    def harvest(directory, state):
        if directory.name == "conflict":
            raise ValueError("decision 3 differs from the saved prefix")
        return []

    monkeypatch.setattr(core, "harvest", harvest)
    for case in ("conflict", "plain"):
        parallel.recover_case(case)
    rejected = core.read_state("conflict")
    assert rejected["state"] == "failed"
    assert "differs from the saved prefix" in rejected["last_error"]["message"]
    assert not core.is_server_failure(rejected)
    assert core.read_state("plain")["state"] == "pending_continuation"
    # Saved as failed: the next allocation does not read the log again.
    monkeypatch.setattr(core, "harvest", None)
    parallel.recover_case("conflict")
    assert core.read_state("conflict")["state"] == "failed"


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """One two-lane shard inside a Slurm allocation, with lanes and Slurm replaced."""
    core = parallel.core
    monkeypatch.setattr(core, "ROOT", tmp_path / "campaign")
    monkeypatch.setattr(core, "TRACE_DIR", tmp_path / "traces")
    core.TRACE_DIR.mkdir()
    cases = [{"case_id": f"case-{i}", "bytes": 1} for i in range(3)]
    for job in cases:
        (core.TRACE_DIR / f"{job['case_id']}.jsonl").write_bytes(b"x")
    core.save(core.ROOT / "plan.json", {"cases": cases})
    plan = {
        "shards": [{"shard": 0, "case_ids": [job["case_id"] for job in cases]}],
        "max_rounds_per_shard": 16,
        "lanes_per_node": 2,
        "node": node_shape(2, cpu_cores=8, memory_gib=64),
        "gpu_resource": "gpu",
        "round_work_budget_s": 13200,
    }
    monkeypatch.setattr(parallel, "check_plan", lambda: plan)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.delenv("SLURM_JOB_ACCOUNT", raising=False)
    monkeypatch.delenv("SLURM_JOB_PARTITION", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        parallel.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=64 * 1024**3, available=64 * 1024**3),
    )
    monkeypatch.setattr(
        parallel.os, "sched_getaffinity", lambda pid: set(range(8)), raising=False
    )
    submitted = []

    def output(command, **options):
        if command[0] == "nvidia-smi":
            return "".join(f"{i}, gpu, 81559 MiB, 570\n" for i in range(4))
        submitted.append(command)
        return "4243\n"

    monkeypatch.setattr(parallel.subprocess, "check_output", output)
    cancelled = []
    monkeypatch.setattr(
        parallel.subprocess, "run", lambda command, **options: cancelled.append(command)
    )
    fixture = SimpleNamespace(
        root=core.ROOT, plan=plan, submitted=submitted, cancelled=cancelled, lanes=[]
    )

    def lane(number, jobs, cpus, allocation, deadline, isolated, *guards):
        fixture.lanes.append(number)
        return fixture.lane(number)

    fixture.lane = lambda number: []
    monkeypatch.setattr(parallel, "run_lane", lane)
    return fixture


def test_successor_requests_the_node_shape_of_the_plan(shard):
    parallel.run(0, 1)
    (command,) = shard.submitted
    assert command == [
        "sbatch",
        "--parsable",
        "--cpus-per-task=8",
        "--mem=64G",
        "--gres=gpu:4",
        "--dependency=afterany:4242",
        str(parallel.BATCH),
        "0",
        "2",
    ]
    assert sorted(shard.lanes) == [0, 1]
    # The cases are unfinished, so the successor stays queued.
    assert not shard.cancelled
    receipt = shard.root / "allocations/4242/successor.json"
    assert json.loads(receipt.read_text())["job_id"] == "4243"


def test_allocation_with_too_few_gpus_stops_before_it_queues_a_successor(
    shard, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    with pytest.raises(RuntimeError, match="Expected 4 allocated GPUs"):
        parallel.run(0, 1)
    assert not shard.submitted and not shard.lanes


def test_lane_failure_reaches_the_allocation_after_the_summary_is_saved(shard):
    failure = AttributeError("test programming error")

    def lane(number):
        if number == 0:
            raise failure
        return []

    shard.lane = lane
    with pytest.raises(ExceptionGroup) as raised:
        parallel.run(0, 1)
    assert raised.value.exceptions == (failure,)
    assert sorted(shard.lanes) == [0, 1]
    finished = json.loads((shard.root / "allocations/4242/finished.json").read_text())
    assert finished["errors"] == [
        {"type": "AttributeError", "message": "test programming error"}
    ]
