# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the suite files and the runner. They need neither Dynamo nor AISimulate, except the check
of the engine version, which is skipped without AISimulate:

python3 -m unittest test_run_suite.py
"""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import make_agent_runs
import run_suite
import yaml

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "suites.yaml").read_text())
CHECKSUMS = run_suite.load_checksums(HERE / "inputs.sha256")
SUITES = {suite: run_suite.load_cells(CONFIG, suite) for suite in ("short", "comprehensive")}


def run(*args):
    command = [sys.executable, str(HERE / "run_suite.py"), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True)


class SuiteFiles(unittest.TestCase):
    def test_every_cell_builds_its_policy_and_engine(self):
        for suite, cells in SUITES.items():
            self.assertEqual(len({cell["id"] for cell in cells}), len(cells))
            for cell in cells:
                with self.subTest(suite=suite, cell=cell["id"]):
                    policy = run_suite.cell_promises(cell, CONFIG, Path("/inputs"))
                    parameters = policy["request_classifier"]["parameters"]
                    tiers = parameters["tiers"]
                    limited = tiers["agents"] if cell["case"] == "none" else tiers["silver"]
                    self.assertEqual(limited["max_wait_s"], cell["wait_s"])
                    self.assertEqual(parameters["advanced"]["admit_below"], 0.9)
                    engine = run_suite.cell_engine(cell, CONFIG, Path("/inputs"))
                    self.assertNotIn('"@', json.dumps(engine))
                    self.assertLessEqual(set(cell["needs"]), set(CONFIG["needs"]))

    def test_the_files_in_inputs_match_their_checksums(self):
        listed = {name for name in CHECKSUMS if not name.startswith("schedules/")}
        self.assertIn("engine-profile.json", listed)
        for name in listed:
            with self.subTest(name):
                data = (HERE / "inputs" / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), CHECKSUMS[name])

    @unittest.skipUnless(importlib.util.find_spec("aisim_core"), "needs AISimulate")
    def test_aisimulate_accepts_every_engine_version(self):
        from aisim_core.sdk.perf_database import resolve_query_version

        cells = [cell for cells in SUITES.values() for cell in cells]
        engines = [run_suite.cell_engine(cell, CONFIG, Path("/inputs")) for cell in cells]
        keys = ("hardware", "backend", "backend_version")
        with mock.patch.dict(os.environ):
            os.environ.pop("AIC_ALLOW_UNLISTED_VERSIONS", None)
            for labels in {tuple(engine[key] for key in keys) for engine in engines}:
                with self.subTest(labels=labels):
                    self.assertEqual(resolve_query_version(*labels), labels[-1])

    def test_the_short_suite_is_part_of_the_comprehensive_one(self):
        ids = {suite: {cell["id"] for cell in cells} for suite, cells in SUITES.items()}
        self.assertLessEqual(ids["short"], ids["comprehensive"])

    def test_no_cell_of_the_short_suite_waits_for_a_part_of_its_own(self):
        for scheduler in ("m1", *CONFIG["schedulers"]):
            for cell in run_suite.load_cells(CONFIG, "short", scheduler):
                with self.subTest(cell=cell["id"]):
                    self.assertEqual(run_suite.blockers(cell, CONFIG, CHECKSUMS), [])

    def test_policies_replace_values_that_exist(self):
        added = ("advanced", ".cycle_stops", ".min_seat_s")  # Have a default
        for name, entry in CONFIG["policies"].items():
            base = yaml.safe_load((HERE / entry["base"]).read_text())
            for path in entry["set"]:
                if any(word in path for word in added):
                    continue
                with self.subTest(policy=name, path=path):
                    node = base
                    for key in path.split("."):
                        node = node[int(key) if isinstance(node, list) else key]

    def test_expected_results_name_cells(self):
        ids = {cell["id"] for cell in SUITES["comprehensive"]}
        expected = json.loads((HERE / "expected.json").read_text())
        self.assertLessEqual(set(expected["cells"]), ids)


class OtherSchedulers(unittest.TestCase):
    """Each runs the same users on the same engine, and only its policy file and classes differ."""

    table = {
        "prefill_tokens": [0.0, 100.0, 200.0],
        "prefill_s": [0.0, 1.0, 3.0],
        "prefix_weight": 0.5,
        "decode_batch": [1.0, 2.0],
        "decode_context": [100.0, 200.0],
        "decode_s": [0.01, 0.02, 0.03, 0.04],
    }

    def cells(self, scheduler):
        return run_suite.load_cells(CONFIG, "comprehensive", scheduler)

    def test_they_run_the_rows_that_do_not_only_change_the_session_scheduler(self):
        ids = {cell["id"] for cell in self.cells("m1")}
        for scheduler in CONFIG["schedulers"]:
            cells = self.cells(scheduler)
            names = {cell["name"] for cell in cells}
            self.assertLessEqual({"a", "b", "c", "burst-silver-30", "a-4p4d"}, names)
            self.assertNotIn("b-wait600", names)
            shared = [cell for cell in cells if "m1" in cell.get("schedulers", ["m1"])]
            self.assertLess({cell["id"].removesuffix(f".{scheduler}") for cell in shared}, ids)

    def test_policy_classes_have_the_targets_of_the_cell(self):
        looser = next(cell for cell in self.cells("policy-classes") if cell["name"] == "a-8s-40ms")
        policy = run_suite.cell_policy(looser, CONFIG, Path("/inputs"), Path("/out"))
        targets = {
            entry["name"]: (entry.get("slo_ttft_ms"), entry["slo_itl_ms"])
            for entry in policy["policy_classes"]
        }
        self.assertEqual(targets, {"gold": (8000, 40), "silver": (8000, 40), "bronze": (None, 100)})

    def test_duru_runs_cases_a_and_b_with_our_weight_and_with_its_own(self):
        cells = {cell["name"]: cell for cell in self.cells("duru")}
        for case in ("a", "b"):
            ours, own = cells[case], cells[f"{case}-duru-defaults"]
            self.assertEqual(ours["inputs"], own["inputs"])
            weights = []
            for cell in (ours, own):
                with mock.patch.object(run_suite, "duru_calibration", return_value={}):
                    with tempfile.TemporaryDirectory() as folder:
                        (Path(folder) / cell["speed_table"]).write_text("{}")
                        policy = run_suite.cell_policy(cell, CONFIG, Path(folder), Path(folder))
                parameters = policy["request_classifier"]["parameters"]
                self.assertEqual(parameters["prefill_budget"], 65536)
                weights.append(parameters["thunderagent"].get("acting_token_weight"))
            self.assertEqual(weights, [0.5, None])
        for scheduler in ("m1", "policy-classes", "thunderagent"):
            self.assertNotIn("a-duru-defaults", [cell["name"] for cell in self.cells(scheduler)])

    def test_agents_have_one_class_and_the_other_schedulers_their_default_parameters(self):
        policies = {}
        for scheduler in ("policy-classes", "thunderagent", "duru"):
            cells = {cell["name"]: cell for cell in self.cells(scheduler)}
            cell = cells["small-and-large-agents"]
            with mock.patch.object(run_suite, "duru_calibration", return_value={}):
                with tempfile.TemporaryDirectory() as folder:
                    (Path(folder) / cell["speed_table"]).write_text("{}")
                    policy = run_suite.cell_policy(cell, CONFIG, Path(folder), Path(folder))
            self.assertEqual(len(policy["policy_classes"]), 1)
            policies[scheduler] = policy
        self.assertNotIn("parameters", policies["thunderagent"]["request_classifier"])
        self.assertEqual(policies["duru"]["request_classifier"]["parameters"]["thunderagent"], {})

    def test_every_cell_has_a_kv_pool_that_all_prefill_workers_share(self):
        for scheduler in ("m1", "policy-classes", "thunderagent", "duru"):
            for suite in ("short", "comprehensive"):
                for cell in run_suite.load_cells(CONFIG, suite, scheduler):
                    engine = run_suite.cell_engine(cell, CONFIG, Path("/inputs"))
                    self.assertEqual(engine["mode"], "disaggregated", cell["id"])
                    self.assertEqual(set(engine["workers"]), {"prefill", "decode"}, cell["id"])
                    pool = engine["workers"]["prefill"]["kv_cache"]["host_offload"]
                    self.assertEqual(pool["scope"], "cluster_shared", cell["id"])
                    self.assertGreater(pool["num_host_blocks"], 0, cell["id"])

    def test_the_only_tier_of_the_agents_with_a_pool_may_use_all_gpu_kv(self):
        for name in ("more-agents-than-cache", "small-and-large-agents"):
            cell = next(cell for cell in self.cells("m1") if cell["name"] == name)
            parameters = run_suite.cell_policy(cell, CONFIG, Path("/inputs"), Path("/out"))[
                "request_classifier"
            ]["parameters"]
            self.assertEqual(parameters["tier_order"], list(parameters["advanced"]["tiers"]))
            self.assertEqual(parameters["advanced"]["tiers"], {"agents": {"gate_share": 1}})
            self.assertEqual(parameters["advanced"]["admit_below"], 0.9)

    def test_duru_counts_both_workers_with_and_without_light_idle_agents(self):
        cells = {cell["name"]: cell for cell in self.cells("duru")}
        for name in ("more-agents-than-cache", "small-and-large-agents"):
            for suffix, weight in (("", None), ("-light-idle", 0.01)):
                cell = cells[f"{name}-two-workers{suffix}"]
                self.assertEqual(cell["schedule"], cells[name]["schedule"])
                with mock.patch.object(run_suite, "duru_calibration", return_value={}):
                    with tempfile.TemporaryDirectory() as folder:
                        (Path(folder) / cell["speed_table"]).write_text("{}")
                        policy = run_suite.cell_policy(cell, CONFIG, Path(folder), Path(folder))
                parameters = policy["request_classifier"]["parameters"]
                self.assertEqual(parameters["capacity_override"], 2)
                self.assertEqual(parameters["thunderagent"].get("acting_token_weight"), weight)

    def test_agents_with_a_pool_have_the_gpu_kv_and_pool_they_are_described_with(self):
        for name in ("more-agents-than-cache", "small-and-large-agents"):
            cell = next(cell for cell in self.cells("m1") if cell["name"] == name)
            workers = run_suite.cell_engine(cell, CONFIG, Path("/inputs"))["workers"]
            caches = [workers[role]["kv_cache"] for role in ("prefill", "decode")]
            tokens = sum(cache["capacity"]["blocks"] * cache["block_size"] for cache in caches)
            self.assertEqual(tokens, 12_800_000)
            self.assertEqual([worker["parallelism"]["replicas"] for worker in workers.values()], [1, 1])
            # 2.5 times the pool of the other cells.
            pool = caches[0]["host_offload"]["num_host_blocks"]
            other = CONFIG["engine"]["workers"]["prefill"]["kv_cache"]["host_offload"]["num_host_blocks"]
            self.assertAlmostEqual(pool / other, 2.5, places=5)
            parameters = run_suite.cell_promises(cell, CONFIG, Path("/i"))["request_classifier"]["parameters"]
            told = parameters["engine_and_cache"]["capacity_tokens"]
            self.assertAlmostEqual(told / (pool * 64), 1, places=3)

    def test_duru_gets_the_step_times_of_the_speed_table(self):
        tables = run_suite.duru_calibration(self.table)
        self.assertEqual(tables["prefill"]["P"], [100, 200])
        self.assertEqual(tables["prefill"]["D"], [0, 100, 200])
        # 100 new tokens cost 1 s, and 100 cached ones as much as 50 new ones.
        self.assertEqual(tables["prefill"]["wall_ms"][0], [1000, 2000, 3000])
        self.assertEqual(tables["decode"]["grid"], [{"K": 100, "wall_ms": 10}, {"K": 200, "wall_ms": 20}])

    def test_only_the_class_of_the_users_differs(self):
        cell = self.cells("policy-classes")[0]
        plan = [{"cls": "standard", "tier": "gold"}, {"cls": "best_effort", "tier": "bronze"}]
        with tempfile.TemporaryDirectory() as folder:
            inputs, out = Path(folder, "inputs"), Path(folder, "out")
            (inputs / cell["folder"]).mkdir(parents=True)
            out.mkdir()
            source = inputs / cell["folder"] / "schedule.json"
            source.write_text(json.dumps({"seed": 1, "plan": plan}))
            for scheduler, classes in (
                ("policy-classes", ["gold", "bronze"]),
                ("duru", ["all", "all"]),
            ):
                path = run_suite.cell_schedule({**cell, "scheduler": scheduler}, CONFIG, inputs, out)
                copied = json.loads(path.read_text())
                self.assertEqual([user.pop("cls") for user in copied["plan"]], classes)
                self.assertEqual(
                    copied, {"seed": 1, "plan": [{"tier": "gold"}, {"tier": "bronze"}]}
                )
            m1, out = {**cell, "scheduler": "m1"}, Path(folder, "out-m1")
            out.mkdir()
            path = run_suite.cell_schedule(m1, CONFIG, inputs, out)
            self.assertEqual(path.resolve(), source.resolve())


class Blockers(unittest.TestCase):
    cell = {"needs": ["thing"], "inputs": ["a.txt", "b.txt"]}

    def test_an_unmet_need_and_an_unknown_input_block_a_cell(self):
        config = {"needs": {"thing": {"available": False}}}
        reasons = run_suite.blockers(self.cell, config, {"a.txt": "0"})
        self.assertEqual(reasons, ["thing", "no input b.txt"])

    def test_nothing_blocks_a_cell_that_has_everything(self):
        config = {"needs": {"thing": {"available": True}}}
        self.assertEqual(run_suite.blockers(self.cell, config, {"a.txt": "0", "b.txt": "0"}), [])


class Checksums(unittest.TestCase):
    def test_finds_changed_and_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "good").write_text("good")
            (Path(folder) / "changed").write_text("changed")
            good = hashlib.sha256(b"good").hexdigest()
            checksums = {"good": good, "changed": good, "gone": good}
            cells = [{"inputs": ["good", "changed", "gone"]}]
            self.assertEqual(
                run_suite.check_inputs(cells, checksums, Path(folder)),
                ["checksum mismatch: changed", "missing: gone"],
            )
            good_cell = [{"inputs": ["good"]}]
            self.assertEqual(run_suite.check_inputs(good_cell, checksums, Path(folder)), [])


class Records(unittest.TestCase):
    requests = [{"request_id": "a", "ttft_ms": 1.5}, {"request_id": "b", "ttft_ms": None}]

    def metadata(self, requests):
        return {"seed": 1, "native_report": {"completed": 2, "per_request": requests}}

    def test_requests_are_written_as_lines_and_left_out_of_the_report(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            run_suite.write_records(out, {"m": 1}, self.metadata(self.requests))
            lines = (out / "requests.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line) for line in lines], self.requests)
            self.assertEqual(
                json.loads((out / "report.json").read_text()),
                {"metrics": {"m": 1}, "metadata": {"seed": 1, "native_report": {"completed": 2}}},
            )
            self.assertEqual(len(list(out.iterdir())), 2)

    def test_a_cell_without_request_records_is_not_finished(self):
        for requests in (None, []):
            with self.subTest(requests=requests), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(RuntimeError):
                    run_suite.write_records(Path(folder), {}, self.metadata(requests))
                self.assertFalse((Path(folder) / "report.json").exists())

    def test_logs_of_an_unfinished_try_are_kept_apart(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for text in ("first", "second"):
                logs = run_suite.scheduler_log_folder(out)
                self.assertEqual(logs, out / "scheduler")
                self.assertFalse(logs.exists())
                logs.mkdir()
                (logs / "scheduler.seat.jsonl").write_text(text)
            run_suite.scheduler_log_folder(out)
            kept = [out / f"scheduler.unfinished-{n}/scheduler.seat.jsonl" for n in (1, 2)]
            self.assertEqual([path.read_text() for path in kept], ["first", "second"])

    def test_a_cell_writes_its_records_and_names_the_log_folder(self):
        """With stand-ins for AISimulate and Dynamo, so this does not check their interfaces."""
        modules = {
            name: mock.MagicMock()
            for name in (
                "aisim",
                "aisim.compiler",
                "aisim.config",
                "aisim.config.cli",
                "aisim.config_adapter",
                "aisim.predict",
                "aisim.sweeper",
                "aisim.sweeper.replay",
                "dynamo",
                "dynamo.replay",
                "dynamo.replay.simulation",
            )
        }
        spec = modules["aisim.compiler"].prediction_to_replay_spec.return_value
        spec.backend_deployment.prefill_engine_args = {}
        spec.runtime_hooks = []
        seen = []

        def replay(*_args, **_kwargs):
            seen.append(os.environ[run_suite.SCHEDULER_LOG_DIR])
            return SimpleNamespace(metrics={}, metadata=self.metadata(self.requests))

        factory = modules["dynamo.replay.simulation"].DynamoReplayRunnerFactory
        factory.return_value.create.return_value.run.side_effect = replay
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ),
        ):
            inputs, out = Path(folder, "inputs"), Path(folder, "out")
            inputs.mkdir()
            out.mkdir()
            (inputs / "engine-profile.json").write_text("{}")
            run_suite.run_cell(SUITES["short"][0], CONFIG, inputs, out)
            self.assertEqual(seen, [str(out / "scheduler")])
            names = {path.name for path in out.iterdir()}
            self.assertEqual(
                names,
                {"policy.yaml", "promises.yaml", "requests.jsonl", "report.json", "schedule"},
            )


class Command(unittest.TestCase):
    def test_dry_run_prints_every_cell(self):
        for suite, cells in SUITES.items():
            result = run("--suite", suite, "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            for cell in cells:
                self.assertIn(cell["id"], result.stdout)

    def test_wrong_input_stops_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "engine-profile.json").write_text("{}")
            result = run("--suite", "short", "--dry-run", "--inputs", folder)
            self.assertEqual(result.returncode, 1)
            self.assertIn("checksum mismatch: engine-profile.json", result.stderr)

    def test_a_blocked_cell_is_not_run(self):
        cells = SUITES["comprehensive"]
        blocked = [cell["id"] for cell in cells if run_suite.blockers(cell, CONFIG, CHECKSUMS)]
        if not blocked:
            self.skipTest("no cell is blocked")
        with tempfile.TemporaryDirectory() as folder:
            args = ("--inputs", folder, "--out", folder)
            result = run("--suite", "comprehensive", "--cell", blocked[0], *args)
            self.assertEqual(result.returncode, 1)
            self.assertIn("Nothing to run", result.stderr)
            self.assertEqual(list(Path(folder).iterdir()), [])


class AgentRuns(unittest.TestCase):
    """make_agent_runs.py on a made-up trace of six agents with one to six requests."""

    def make(self, slots=2, count=4, gap_s=5):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        source = Path(folder.name, make_agent_runs.SOURCE)
        source.mkdir(parents=True)
        nodes = [
            [f"r{n}", "s", 100, 10, 0.0, [[n - 1, 1, 9000.0, 0]] if n else [], n, 1, []]
            for n in range(6)
        ]
        runs = [{"i": i, "play": i, "blocks": 1, "nodes": nodes[: i + 1]} for i in range(6)]
        rows = [{"templates": 7, "cold": 6}, *runs, {"i": 6, "play": 5, "blocks": 1, "nodes": []}]
        (source / "templates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (source / "schedule.json").write_text(json.dumps({"seed": 1, "plan": []}))
        hint = {"request_id": "r1", "next_request_ms": 9000}
        (source / "hints.jsonl").write_text(json.dumps(hint) + "\n\n")
        make_agent_runs.make(Path(folder.name), "x", 7, [(1, 2), (5, 6)], slots, count, gap_s)
        made = Path(folder.name, "schedules/x-s7")
        lines = (made / "templates.jsonl").read_text().splitlines()
        hints = json.loads((made / "hints.jsonl").read_text())
        return json.loads((made / "schedule.json").read_text()), [*map(json.loads, lines)], hints

    def test_every_run_is_dealt_once_and_half_are_of_each_size(self):
        schedule, (head, *runs), _ = self.make()
        items = [entry["tmpl"] for user in schedule["plan"] for entry in user["entries"]]
        self.assertEqual(sorted(items), [0, 1, 2, 3])
        self.assertEqual(sorted(len(run["nodes"]) <= 2 for run in runs), [False, False, True, True])
        self.assertEqual((head["templates"], [run["i"] for run in runs]), (4, [0, 1, 2, 3]))

    def test_long_gaps_are_cut_in_the_trace_and_in_the_hints(self):
        _, (_, *runs), hint = self.make()
        gaps = {need[2] for run in runs for node in run["nodes"] for need in node[5]}
        self.assertEqual((gaps, hint["next_request_ms"]), ({5000}, 5000))

    def test_runs_can_be_dealt_so_that_the_slots_have_the_same_work(self):
        runs = [{"nodes": [["r", "s", 100, output, 0.0, []]]} for output in (900, 100, 500, 400, 100)]
        lanes = make_agent_runs.evenly(runs, 2, make_agent_runs.random.Random(1))
        self.assertEqual(sorted(sorted(lane) for lane in lanes), [[0, 1], [2, 3, 4]])

    def test_hours_alone_follow_what_a_request_waits_for_also_later_in_the_list(self):
        nodes = [["b", "s", 1, 10, 0.0, [[1, 1, 1000.0, 0]]], ["a", "s", 1, 10, 0.0, []]]
        # 100 ms for each of the two, and 1 s of tools between them.
        self.assertAlmostEqual(make_agent_runs.hours_alone({"nodes": nodes}), 1200 / 3.6e6)

    def test_the_list_alone_is_the_same_list(self):
        together, alone = self.make()[1], self.make(slots=1)[1]
        self.assertEqual(together, alone)


if __name__ == "__main__":
    unittest.main()
