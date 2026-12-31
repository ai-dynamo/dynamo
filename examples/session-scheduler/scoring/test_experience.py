# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the per-user report: python3 -m unittest test_experience.py

They use the run in example/, with and without the session scheduler's logs. The logs may add the
reasons, and must not change a figure, or schedulers without such logs would not be comparable.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import experience

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "example"
SILVER = "cp00000{}000000:made-up:session:root"


def call(*args):
    command = [sys.executable, str(HERE / "experience.py"), *map(str, args)]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def measured(folder, minutes=None):
    loaded = experience.load(Path(folder), None, minutes)
    return loaded, experience.measure(loaded, experience.Pace())


class OneRun(unittest.TestCase):
    def test_waits_refusals_and_repeated_prompts(self):
        _, users = measured(EXAMPLE)
        gave_way = users[SILVER.format(1)]
        self.assertAlmostEqual(gave_way.waits[2], 305, delta=0.1)
        self.assertAlmostEqual(gave_way.later_wait, 305, delta=0.1)
        # Its third prompt repeats the 9,000 tokens of the second, and 1,000 came from the cache.
        self.assertEqual(gave_way.again_tokens, 8000)
        refused = users[SILVER.format(3)]
        self.assertEqual((refused.served, refused.never_served, refused.refusals), (0, 1, 4))
        waited = users[SILVER.format(4)]
        self.assertIsNone(waited.later_wait)
        self.assertAlmostEqual(waited.first_wait, 200.8, delta=0.1)

    def test_wait_until_the_first_answer_is_of_new_users_only(self):
        _, users = measured(EXAMPLE)
        refused = users[SILVER.format(3)]
        # Never answered: it waited from its first try, through its refusals, to the end of the run.
        self.assertAlmostEqual(refused.first_wait, refused.waits[2], delta=0.1)
        came = users[SILVER.format(1)].came
        loaded, later = measured(EXAMPLE, f"{came / 60 + 0.01}-1000")
        self.assertIsNone(later[SILVER.format(1)].first_wait)
        new = [user for user in later.values() if user.first_wait is not None]
        self.assertEqual(experience.by_tier(loaded, later)["all"]["new_users"], len(new))
        self.assertLess(len(new), len(later))

    def test_users_stuck_after_a_first_answer_are_counted(self):
        loaded, users = measured(EXAMPLE)
        with mock.patch.object(experience, "LONG_WAIT_S", 300):
            silver = experience.by_tier(loaded, users)["silver"]
        # One was served twice and then waited 305 s. The other was refused to the end.
        self.assertEqual(silver["users_waited_long"], 0.5)
        self.assertEqual((silver["users_never_served"], silver["users_refused_never_served"]), (1, 1))

    def test_the_scheduler_logs_change_no_figure(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("requests.jsonl", "refusals.jsonl", "schedule.json", "policy.yaml"):
                shutil.copy(EXAMPLE / name, folder)
            loaded, users = measured(folder)
            self.assertFalse(loaded.run.has_seat_log)
            self.assertEqual(users, measured(EXAMPLE)[1])

    def test_only_turns_of_the_window_count(self):
        _, users = measured(EXAMPLE, "0-1.1")
        self.assertEqual({name: user.turns for name, user in users.items()}, {
            "cp000000000000:made-up:session:root": 1,
            SILVER.format(1): 1,
        })


class Evenness(unittest.TestCase):
    def test_it_is_one_when_all_are_slowed_the_same(self):
        self.assertAlmostEqual(experience.evenness([3, 3, 3]), 1)
        self.assertAlmostEqual(experience.evenness([1, 1e9, 1e9, 1e9]), 0.25)
        self.assertIsNone(experience.evenness([]))


class Commands(unittest.TestCase):
    def test_a_run_compared_with_itself_is_the_same_for_everyone(self):
        report = call("compare", EXAMPLE, EXAMPLE)
        self.assertIn("| example | all | 6 | 0 / 6 / 0 | 0 / 6 / 0 | 0 | 0 |", report)

    def test_a_longer_wait_shows_as_worse(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name, "slower")
            shutil.copytree(EXAMPLE, folder)
            rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
            for row in rows:
                if row["request_id"] == "turn-1":
                    row["first_token_ms"] += 30_000
            (folder / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            report = call("compare", EXAMPLE, folder)
        self.assertIn("| slower | gold | 1 | 0 / 0 / 1 | 0 / 0 / 1 | 0 | 0 |", report)

    def test_the_timeline_of_one_user(self):
        text = call("user", EXAMPLE, "cp000001")
        for part in ("turn 1: sent", "lost its seat (cycle)", "first token after 305.0 s", "8,000 computed again"):
            self.assertIn(part, text)

    def test_the_run_report_writes_every_user(self):
        with tempfile.TemporaryDirectory() as out:
            call("run", EXAMPLE, "--out", out)
            rows = Path(out, "users-example.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 6)


if __name__ == "__main__":
    unittest.main()
