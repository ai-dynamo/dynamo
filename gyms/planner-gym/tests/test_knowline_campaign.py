# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks for continuation integrity and complete benchmark coverage."""

import copy
import hashlib
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from script_imports import import_script

campaign = import_script("knowline_campaign")

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@pytest.mark.parametrize(
    "kind, retry",
    [
        ("TimeoutError", True),
        ("ReadError", True),
        ("ValueError", False),
        ("HTTPStatusError", False),
    ],
)
def test_server_failure_classification(kind, retry):
    state = {
        "state": "failed",
        "last_error": {
            "type": "RuntimeError",
            "message": f"Jev decision failed ({kind}); see decision log",
        },
    }
    assert campaign.is_server_failure(state) == retry
    state["state"] = "completed"
    assert not campaign.is_server_failure(state)


@pytest.mark.parametrize("unlisted", [None, "", "NoDevFiles"])
def test_each_lane_owns_a_consecutive_gpu_pair(monkeypatch, unlisted):
    if unlisted is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", unlisted)
    assert campaign.allocated_gpus() is None
    assert [campaign.lane_gpus(lane) for lane in range(3)] == [[0, 1], [2, 3], [4, 5]]


@pytest.mark.parametrize(
    "allocation, pairs",
    [
        ("4,5,6,7", [[4, 5], [6, 7]]),
        ("GPU-a, GPU-b, GPU-c, GPU-d", [["GPU-a", "GPU-b"], ["GPU-c", "GPU-d"]]),
    ],
)
def test_lanes_take_their_gpus_from_the_allocation(monkeypatch, allocation, pairs):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    assert [campaign.lane_gpus(lane) for lane in range(2)] == pairs
    with pytest.raises(RuntimeError, match="the allocation lists 4"):
        campaign.lane_gpus(2)


@pytest.mark.parametrize(
    ("allocation", "visible", "rejected_lane"),
    [
        ("0,,2", [0], 0),
        ("0,1,,2,3", [0, 1], 1),
        (",2", [], 0),
        ("0,-1,2", [0], 0),
        ("-1,2", [], 0),
    ],
)
def test_lanes_reject_gpus_beyond_the_visible_prefix(
    monkeypatch, allocation, visible, rejected_lane
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    assert campaign.allocated_gpus() == visible
    if rejected_lane:
        assert campaign.lane_gpus(0) == [0, 1]
    with pytest.raises(RuntimeError, match=f"the allocation lists {len(visible)}"):
        campaign.lane_gpus(rejected_lane)


def model_snapshot(directory, listed=("knowline_server.py", "temperatures.json")):
    for name in ("knowline_server.py", "temperatures.json"):
        (directory / name).write_text(name)
    manifest = {
        "model": campaign.MODEL,
        "revision": campaign.REVISION,
        "serving_source_sha256": {
            name: campaign.digest(directory / name) for name in listed
        },
    }
    (directory / "model-manifest.json").write_text(json.dumps(manifest))
    return directory


def test_model_manifest_must_cover_every_serving_input(tmp_path):
    model = model_snapshot(tmp_path)
    campaign.verify_serving_inputs(model)
    (model / "temperatures.json").write_text("changed")
    with pytest.raises(ValueError, match="temperatures.json: serving source differs"):
        campaign.verify_serving_inputs(model)
    model_snapshot(tmp_path, listed=("knowline_server.py",))
    with pytest.raises(ValueError, match="does not cover temperatures.json"):
        campaign.verify_serving_inputs(model)


def test_failed_server_launch_closes_its_log(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "BASE", tmp_path)
    model = tmp_path / "models/KnowLine-31B-Gen1-8f052a8"
    model.mkdir(parents=True)
    model_snapshot(model)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    launches = []

    def launch(command, **options):
        launches.append(options)
        raise OSError("no taskset")

    monkeypatch.setattr(campaign.subprocess, "Popen", launch)
    with pytest.raises(OSError, match="no taskset"):
        campaign.start_server(1, [2, 3], tmp_path)
    (options,) = launches
    assert options["stdout"].closed
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == "6,7"


@pytest.mark.timeout(30)
@pytest.mark.parametrize("outcome", ["healthy", "exited", "interrupted"])
def test_only_a_healthy_server_outlives_its_startup(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(campaign, "BASE", tmp_path)
    model = tmp_path / "models/KnowLine-31B-Gen1-8f052a8"
    model.mkdir(parents=True)
    model_snapshot(model)
    process = Mock()
    process.poll.return_value = 1 if outcome == "exited" else None
    process.returncode = 1
    monkeypatch.setattr(
        campaign.subprocess, "Popen", lambda command, **options: process
    )
    stopped = []
    monkeypatch.setattr(campaign, "stop_server", stopped.append)

    class Opener:
        def open(self, url, timeout):
            if outcome == "interrupted":
                raise KeyboardInterrupt
            response = Mock(status=200)
            response.__enter__ = lambda self: response
            response.__exit__ = lambda self, *error: False
            return response

    monkeypatch.setattr(
        campaign.urllib.request, "build_opener", lambda *handlers: Opener()
    )
    if outcome == "healthy":
        assert campaign.start_server(0, [0, 1], tmp_path) == (process, 18080)
        assert stopped == []
    else:
        expected = RuntimeError if outcome == "exited" else KeyboardInterrupt
        with pytest.raises(expected):
            campaign.start_server(0, [0, 1], tmp_path)
        assert stopped == [process]


def test_hung_server_is_killed_and_reaped():
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("server", 30), 0]
    campaign.stop_server(process)
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_count == 2


def row(index, **fields):
    payload = {"model": campaign.MODEL, "state": {"tick": index}}
    return {
        "request": payload,
        "request_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest(),
        "model": campaign.MODEL,
        "provider": "self_hosted",
        "status": "ok",
        "answers": {"choice": index},
        "targets": {"decode": index},
        "wall_latency_s": 1.2,
        "response_source": "api",
        **fields,
    }


class ContinuationTests(unittest.TestCase):
    def test_preserves_original_decisions_and_inference_latency(self):
        first = row(0)
        replay = {**first, "wall_latency_s": 0.001, "response_source": "replay"}
        second = row(1)
        self.assertEqual(
            campaign.merge_prefix([first], [replay, second]), [first, second]
        )

    def test_shorter_interrupted_replay_does_not_discard_progress(self):
        rows = [row(0), row(1)]
        self.assertEqual(campaign.merge_prefix(rows, rows[:1]), rows)

    def test_rejects_changed_observation_answer_or_action(self):
        for key in ("request_sha256", "answers", "targets"):
            changed = copy.deepcopy(row(0))
            changed[key] = "different"
            with self.assertRaises(ValueError):
                campaign.merge_prefix([row(0)], [changed])

    def test_only_incomplete_tail_is_discarded(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "decisions.jsonl"
            path.write_text(json.dumps(row(0)) + "\n" + '{"incomplete":')
            self.assertEqual(campaign.valid_prefix(path), [row(0)])
            path.write_text(json.dumps(row(0)) + "\n" + '{"corrupt":\n')
            with self.assertRaises(json.JSONDecodeError):
                campaign.valid_prefix(path)

    def test_rejects_modified_payload_or_paid_provider(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "decisions.jsonl"
            for key, value in [
                ("provider", "typesafe"),
                ("request", {"changed": True}),
            ]:
                changed = {**row(0), key: value}
                path.write_text(json.dumps(changed) + "\n")
                with self.assertRaises(ValueError):
                    campaign.valid_prefix(path)

    def test_selected_cases_keep_explicit_historical_worker_limits(self):
        policy = yaml.safe_load(
            (campaign.GYM / "configs/60traces/comparison.yaml").read_text()
        )
        policy["resources"] = {"gpu_budget_multiplier": 1}
        policy["worker_limits"] = {"min_total": 2, "max_total": 16}
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(campaign, "ROOT", Path(temp) / "campaign"),
            patch.object(campaign, "TRACE_DIR", Path(temp) / "traces"),
        ):
            campaign.prepare(["D-HT-S04", "D-LC-S04"], policy=policy)
            plan = json.loads((campaign.ROOT / "plan.json").read_text())
            self.assertEqual(len(plan["cases"]), 2)
            for job in plan["cases"]:
                config = yaml.safe_load(Path(job["config"]).read_text())
                self.assertEqual(
                    config["backend"]["worker_limits"], policy["worker_limits"]
                )
                self.assertEqual(
                    config["backend"]["gpu_budget"],
                    16 if job["case_id"].startswith("D-HT") else 12,
                )
            self.assertEqual(policy["knowline"]["max_calls"], 1000000)

    def test_all_sixty_configs_preserve_benchmark_contract(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(campaign, "ROOT", Path(temp) / "campaign"),
            patch.object(campaign, "TRACE_DIR", Path(temp) / "traces"),
        ):
            campaign.prepare()
            plan = json.loads((campaign.ROOT / "plan.json").read_text())
            self.assertEqual(len(plan["cases"]), 60)
            self.assertEqual(len({c["case_id"] for c in plan["cases"]}), 60)
            self.assertEqual(sum(c["duration_s"] == 604800 for c in plan["cases"]), 4)
            for job in plan["cases"]:
                generated = yaml.safe_load(Path(job["config"]).read_text())
                original = yaml.safe_load(
                    (
                        campaign.GYM / "configs/60traces" / f"{job['case_id']}.yaml"
                    ).read_text()
                )
                self.assertEqual(
                    generated["backend"]["gpu_budget"],
                    original["backend"]["gpu_budget"] + 24,
                )
                self.assertIn(
                    "plus 3 × the largest per-worker GPU cost", generated["description"]
                )
            with self.assertRaises(RuntimeError):
                campaign.prepare()


def test_prepared_config_keeps_the_timeout_of_its_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "ROOT", tmp_path / "campaign")
    monkeypatch.setattr(campaign, "TRACE_DIR", tmp_path / "traces")
    policy = yaml.safe_load(
        (campaign.GYM / "configs/60traces/comparison.yaml").read_text()
    )
    assert policy["knowline"]["timeout_s"] == 180
    policy["knowline"]["timeout_s"] = 60
    campaign.prepare(["D-LC-S04"], policy=policy)
    (job,) = json.loads((campaign.ROOT / "plan.json").read_text())["cases"]
    adapter = yaml.safe_load(Path(job["config"]).read_text())["backend"]["autoscalers"]
    assert adapter[0]["config"]["timeout_s"] == 60


@pytest.fixture
def prepared_case(tmp_path, monkeypatch):
    """One prepared case; its replay only writes the decision log it is given."""
    monkeypatch.setattr(campaign, "ROOT", tmp_path / "campaign")
    monkeypatch.setattr(campaign, "TRACE_DIR", tmp_path / "traces")
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    directory = campaign.ROOT / "cases/case-0"
    directory.mkdir(parents=True)
    campaign.TRACE_DIR.mkdir()
    trace = campaign.TRACE_DIR / "case-0.jsonl"
    trace.write_bytes(b"x")
    config = directory / "base.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "execution": {},
                "backend": {
                    "gpu_budget": 8,
                    "autoscalers": [{"config": {"max_calls": 2}}],
                },
            }
        )
    )
    job = {
        "case_id": "case-0",
        "config": str(config),
        "config_sha256": campaign.digest(config),
        "bytes": 1,
        "trace_sha256": campaign.digest(trace),
    }
    fixture = SimpleNamespace(directory=directory, log=[], error=None, dispatched=0)

    def replay(command, **options):
        session = Path(command[command.index("--session-dir") + 1])
        log = session / "runs/run-0/jev-decisions.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text("".join(json.dumps(row) + "\n" for row in fixture.log))
        if fixture.dispatched:
            # The adapter names every call here before it sends it.
            (log.parent / "jev-decisions.jsonl.dispatched").write_text(
                "".join(
                    json.dumps({"api_calls_used": count}) + "\n"
                    for count in range(1, fixture.dispatched + 1)
                )
            )
        if fixture.error:
            # The match runner reports how the replay ended.
            result = {"status": "failed", "error": {"type": fixture.error}}
            (session.parent / "results.json").write_text(
                json.dumps({"results": [result]})
            )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(campaign.subprocess, "run", replay)

    def attempt(log=(), error=None, isolated=False, dispatched=0):
        """Run one attempt that logs these rows; return its directory and adapter."""
        fixture.log, fixture.error, fixture.dispatched = list(log), error, dispatched
        campaign.run_case(job, 0, [0], 18080, time.monotonic() + 1000, isolated)
        latest = Path(campaign.read_state("case-0")["attempts"][-1]["directory"])
        config = yaml.safe_load((latest / "config.yaml").read_text())
        return latest, config["backend"]["autoscalers"][0]["config"]

    fixture.attempt = attempt
    return fixture


def test_continuation_does_not_charge_forced_decisions_as_model_calls(prepared_case):
    forced = [
        row(i, api_calls_used=0, response_source="forced_bounds") for i in range(3)
    ]
    _, first = prepared_case.attempt(forced)
    assert "prior_calls" not in first and "replay_decisions" not in first
    directory, adapter = prepared_case.attempt()
    # Three saved decisions and no model call: the budget of two is untouched.
    assert adapter["prior_calls"] == 0
    assert adapter["replay_decisions"] == str(directory / "prior-decisions.jsonl")
    assert len((directory / "prior-decisions.jsonl").read_text().splitlines()) == 3


def test_continuation_charges_a_failed_call_without_replaying_it(prepared_case):
    failed = row(1, api_calls_used=2, status="error", error_type="ReadTimeout")
    prepared_case.attempt([row(0, api_calls_used=1), failed])
    directory, adapter = prepared_case.attempt()
    assert adapter["prior_calls"] == 2
    assert len((directory / "prior-decisions.jsonl").read_text().splitlines()) == 1
    assert campaign.read_state("case-0")["api_calls_used"] == 2


def test_continuation_charges_a_call_that_saved_no_decision(prepared_case):
    prepared_case.attempt([row(0, api_calls_used=1, status="interrupted")])
    _, adapter = prepared_case.attempt()
    assert adapter["prior_calls"] == 1
    assert "replay_decisions" not in adapter


def test_continuation_charges_a_call_that_was_sent_and_wrote_no_row(prepared_case):
    # The attempt was ended while the model answered its second call.
    prepared_case.attempt([row(0, api_calls_used=1)], dispatched=2)
    directory, adapter = prepared_case.attempt()
    assert adapter["prior_calls"] == 2
    assert len((directory / "prior-decisions.jsonl").read_text().splitlines()) == 1
    assert campaign.read_state("case-0")["api_calls_used"] == 2


def test_rows_without_a_call_count_are_charged_one_call_each(prepared_case):
    prepared_case.attempt([row(0), row(1)])
    _, adapter = prepared_case.attempt()
    assert adapter["prior_calls"] == 2


def test_a_case_that_exceeded_its_memory_guard_runs_alone_from_then_on(prepared_case):
    prepared_case.attempt(error="RunMemoryLimitError")
    state = campaign.read_state("case-0")
    assert state["state"] == "pending_isolated" and campaign.runs_alone(state)
    # Alone, it makes progress and runs out of time: it continues alone.
    prepared_case.attempt([row(0, api_calls_used=1)], "RunTimeoutError", True)
    state = campaign.read_state("case-0")
    assert state["state"] == "pending_continuation" and campaign.runs_alone(state)
    # Its trace is away for one allocation: it still comes back alone.
    trace = campaign.TRACE_DIR / "case-0.jsonl"
    trace.rename(trace.with_suffix(".away"))
    prepared_case.attempt(isolated=True)
    state = campaign.read_state("case-0")
    assert state["state"] == "waiting_for_data" and campaign.runs_alone(state)
    # A case that only ran out of time shares its node as before.
    assert not campaign.runs_alone({"state": "pending_continuation"})
    assert campaign.runs_alone({"state": "pending_isolated"})


def test_attempt_never_reuses_a_directory_left_by_an_interrupted_setup(prepared_case):
    (prepared_case.directory / "attempt-001").mkdir()
    directory, _ = prepared_case.attempt()
    assert directory.name == "attempt-002"
    assert not list((prepared_case.directory / "attempt-001").iterdir())
    directory, _ = prepared_case.attempt()
    assert directory.name == "attempt-003"
