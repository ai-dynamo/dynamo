# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of agent_runs.py and `experience.py agents` on made-up records: python3 -m unittest"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICY = """
policy_classes: [{name: best_effort, slo_itl_ms: 100}]
default_policy_class: best_effort
request_classifier:
  parameters: {tier_order: [agents], tiers: {agents: {class: best_effort, when_full: share}}}
"""


def turn(slot, number, name, sent, first, last, prompt=100, reused=0):
    """One request of the slot's nth run. Times in seconds."""
    session = f"cp{slot:06}{number:06}:made-up:session:root"
    done = last is not None
    return {
        "uuid": f"{session}/{name}",
        "session_id": session,
        "arrival_time_ms": sent * 1e3,
        "first_token_ms": first and first * 1e3,
        "terminal_time_ms": last and last * 1e3,
        "terminal_status": "completed" if done else None,
        "input_length": prompt,
        "output_length": 10 if done else 0,
        "requested_output_length": 10,
        "first_admission_reused_input_tokens": reused,
        "itl_ms": 1,
        "metadata": {"client": {"headers": {"x-dynamo-meta-tier": "agents"}}},
    }


class Agents(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, lanes, sizes, requests, refusals=()):
        """lanes: the items of the list that each slot runs. sizes: the requests of each item."""
        out = self.folder / name
        (out / "schedule").mkdir(parents=True)
        plan = [{"tier": "agents", "entries": [{"tmpl": item} for item in lane]} for lane in lanes]
        (out / "schedule/schedule.json").write_text(json.dumps({"plan": plan}))
        rows = [{}, *({"nodes": [0] * size} for size in sizes)]
        for file, lines in (
            ("schedule/templates.jsonl", rows),
            ("requests.jsonl", requests),
            ("refusals.jsonl", refusals),
        ):
            (out / file).write_text("".join(json.dumps(line) + "\n" for line in lines))
        (out / "promises.yaml").write_text(POLICY)
        return out

    def figures(self, *args):
        out = self.folder / "figures.json"
        command = [sys.executable, HERE / "experience.py", "agents", *args, "--json", out]
        ran = subprocess.run([*map(str, command)], capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        return json.loads(out.read_text()), ran.stdout

    def two_slots(self):
        """Slot 0 runs items 0 and 2, slot 1 only item 1."""
        requests = [
            turn(0, 0, "a", 0, 40, 50),  # 40 s in the queue
            turn(0, 0, "b", 100, 110, 120, prompt=150, reused=60),  # 50 s of tools before it
            turn(0, 1, "a", 120, 130, 220),
            turn(1, 0, "a", 20, 30, 100),
            turn(1, 0, "b", 60, 70, 180, reused=100),  # A sub-agent at the same time
        ]
        return self.write("shared", [[0, 2], [1]], [2, 2, 1], requests)

    def alone(self):
        requests = [
            turn(0, 0, "a", 0, 1, 10),
            turn(0, 0, "b", 60, 61, 70, prompt=150, reused=100),
            turn(0, 1, "a", 70, 71, 100),
            turn(0, 1, "b", 80, 81, 110, reused=100),
            turn(0, 2, "a", 110, 111, 160),
        ]
        return self.write("alone", [[0, 1, 2]], [2, 2, 1], requests)

    def test_rates_over_the_whole_time_and_with_all_slots_full(self):
        found = self.figures(self.two_slots())[0]["shared"]
        self.assertEqual((found["runs"], found["runs_unfinished"]), (3, 0))
        self.assertAlmostEqual(found["turns_an_hour"], 5 * 3600 / 220)
        self.assertAlmostEqual(found["runs_an_hour"], 3 * 3600 / 220)
        self.assertAlmostEqual(found["hours_most"], 220 / 3600)  # 90 % of 5 turns is all 5
        # Slot 1 starts at 20 s and has nothing left at 180 s.
        self.assertAlmostEqual(found["full_hours"], 160 / 3600)
        self.assertAlmostEqual(found["full_turns_an_hour"], 4 * 3600 / 160)
        self.assertAlmostEqual(found["full_runs_an_hour"], 2 * 3600 / 160)
        # 100 tokens were sent before and 60 came from the cache.
        self.assertAlmostEqual(found["again_share"], 40 / 550)
        self.assertNotIn("slowdown", found)

    def test_slowdown_counts_the_queue_and_leaves_out_tools(self):
        figures, text = self.figures(self.two_slots(), "--alone", self.alone())
        found = figures["shared"]
        # Item 0: 50 + 20 s against 10 + 10. Item 1: 160 against 40. Item 2: 100 against 50.
        self.assertEqual(found["slowdown"], [3.5, 3.5, 4.0])
        self.assertEqual(found["slowdown_small"], [2.0, 2.0, 2.0])
        speeds = [1 / 3.5, 1 / 4, 1 / 2]
        self.assertAlmostEqual(found["evenness"], sum(speeds) ** 2 / 3 / sum(x * x for x in speeds))
        self.assertIn("| Slowdown against alone |", text)

    def test_a_refused_run_is_unfinished_and_its_refusals_count_as_time(self):
        late = turn(1, 0, "a", 90, 95, 100)
        refusals = [
            {"uuid": late["uuid"], "session": late["session_id"], "kind": kind, "t": at, "reason": why}
            for kind, at, why in (
                ("offer", 40, None), ("refused", 40, "no_capacity"), ("retry", 90, None),
            )
        ]  # fmt: skip
        never = turn(2, 0, "a", 0, None, None)
        refusals.append(
            {"uuid": never["uuid"], "session": never["session_id"], "kind": "refused", "t": 5, "reason": "x"}
        )
        shared = self.write(
            "refused", [[0], [1], [2]], [1, 1, 1], [turn(0, 0, "a", 0, 1, 10), late, never], refusals
        )
        alone = self.write(
            "one", [[0, 1, 2]], [1, 1, 1], [turn(0, n, "a", 20 * n, 20 * n + 1, 20 * n + 10) for n in range(3)]
        )
        found = self.figures(shared, "--alone", alone)[0]["refused"]
        self.assertEqual((found["runs_unfinished"], found["refusals"]), (1, 2))
        self.assertIsNone(found["hours_most"])  # It never got to 90 % of the list
        self.assertEqual(found["slowdown"], [6.0, 6.0, 10.0])  # The refused one waited to the end


if __name__ == "__main__":
    unittest.main()
