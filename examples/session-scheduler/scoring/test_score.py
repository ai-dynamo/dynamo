# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the scorer: python3 -m unittest test_score.py

One run is small enough to check by hand. The run in example/ is compared with its expected report,
as it is and rewritten the way a live client records it.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "example"
POLICY = """
policy_classes:
  - {name: chat, slo_ttft_ms: 2000, slo_itl_ms: 20}
  - {name: jobs, slo_itl_ms: 100}
default_policy_class: chat
request_classifier:
  type: session-scheduler
  parameters:
    tier_order: [paid, free]
    tiers:
      paid: {on_time: 0.5, when_full: cycle, max_wait_s: 60}
      free: {class: jobs, when_full: share, max_wait_s: 600}
"""


def request(uuid, session, tier, sent, first, parent=None, output=100, itl=10):
    headers = {"x-dynamo-meta-tier": tier, "x-dynamo-meta-policy-class": "chat" if tier == "paid" else "jobs"}
    if parent:
        headers["x-dynamo-parent-session-id"] = parent
    return {
        "request_id": uuid,
        "uuid": uuid,
        "session_id": session,
        "metadata": {"client": {"headers": headers}},
        "arrival_time_ms": sent * 1e3,
        "first_token_ms": first * 1e3,
        "terminal_time_ms": (first + 1) * 1e3,
        "itl_ms": itl,
        "input_length": 10,
        "output_length": output,
        "status": 200,
    }


# User a: on time, then a sub-agent's turn that is late. User b: refused at 100 s, tries again at
# 130 s, seated at 200 s, 10 s past its limit. User c: refused and never let in. User d: free tier.
REQUESTS = [
    request("a1", "a", "paid", 70, 71),
    request("a2", "a-helper", "paid", 80, 90, parent="a"),
    request("b1", "b", "paid", 100, 201),
    request("d1", "d", "free", 90, 300),
]
REFUSALS = [
    {"t": 100, "kind": "offer", "uuid": "b1", "class": "chat", "session": "b"},
    {"t": 100, "kind": "refused", "uuid": "b1", "class": "chat", "session": "b", "reason": "classify"},
    {"t": 130, "kind": "retry", "uuid": "b1", "class": "chat", "session": "b"},
    {"t": 110, "kind": "offer", "uuid": "c1", "class": "chat", "session": "c"},
    {"t": 110, "kind": "refused", "uuid": "c1", "class": "chat", "session": "c", "reason": "classify"},
    {"t": 600, "kind": "refused", "uuid": "c1", "class": "chat", "session": "c", "reason": "classify"},
]


def seat(at, session, tier, waited):
    row = {"t": at, "session": session, "family": session, "tier": tier, "event": "seat"}
    return {**row, "why": "admit", "waited_s": waited, "let_in_t": at}


SEATS = [seat(70, "a", "paid", 0), seat(90, "d", "free", 0), seat(200, "b", "paid", 70)]


def score(folder, *extra, seats=True):
    folder = Path(folder)
    (folder / "policy.yaml").write_text(POLICY)
    for name, rows in (("requests", REQUESTS), ("refusals", REFUSALS), ("scheduler.seat", SEATS)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    command = [sys.executable, str(HERE / "score.py"), "--policy", str(folder / "policy.yaml")]
    command += ["--requests", str(folder / "requests.jsonl"), "--refusals", str(folder / "refusals.jsonl")]
    command += ["--minutes", "1-10", "--out", str(folder / "out"), *extra]
    if seats:
        command += ["--scheduler-logs", str(folder)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads((folder / "out" / "score.json").read_text())


class Score(unittest.TestCase):
    def test_a_policy_without_tier_order_is_told_what_to_add(self):
        with tempfile.TemporaryDirectory() as folder:
            policy = Path(folder) / "old.yaml"
            policy.write_text(POLICY.replace("    tier_order: [paid, free]\n", ""))
            command = [sys.executable, str(HERE / "score.py"), "--policy", str(policy), "--requests", "none.jsonl"]
            run = subprocess.run([*command, "--out", folder], capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn(f"{policy} has no tier_order", run.stderr)
        self.assertIn("tier_order: [gold, silver, bronze]", run.stderr)
        self.assertNotIn("Traceback", run.stderr)

    def test_every_part_with_other_tier_names(self):
        with tempfile.TemporaryDirectory() as folder:
            result = score(folder, "--weights", "paid=3,free=1")
        self.assertEqual(list(result["tiers"]), ["paid", "free"])
        # User c never got a record, so nothing says which tier it is in.
        self.assertEqual(result["turns_without_tier"], 1)
        paid, free = result["tiers"]["paid"], result["tiers"]["free"]

        # Sent: a1 on time, a2 late, b1 late. Admitted: b1 counts from 200 s, so it is on time.
        self.assertAlmostEqual(paid["on_time"]["offered_turns"], 1 / 3)
        self.assertAlmostEqual(paid["on_time"]["admitted_turns"], 2 / 3)
        self.assertEqual(paid["on_time"]["users"], 2)
        self.assertEqual(paid["on_time"]["offered_users"], 0.5)
        self.assertEqual(paid["on_time"]["admitted_users"], 1.0)
        # No first-token target, so a long wait is still on time.
        self.assertEqual(free["on_time"]["offered_turns"], 1.0)

        promises = paid["promises"]
        self.assertEqual(promises["new_users"], 2)
        self.assertEqual(promises["refused_at_first"], 1)
        self.assertEqual(promises["accepted_into_line"], 2)
        self.assertEqual(promises["accepted_but_late"], 1)  # b waited 70 s in line, the limit is 60 s
        self.assertEqual(promises["whole_run"]["longest_in_line_s"], 70)
        self.assertEqual(promises["whole_run"]["seated_over_1_1x_limit"], 1)

        window = 540
        self.assertAlmostEqual(result["output"]["all_tokens_s"], 400 / window)
        self.assertAlmostEqual(result["output"]["weighted_all_tokens_s"], (3 * 300 + 100) / window)
        self.assertAlmostEqual(result["output"]["weighted_on_time_tokens_s"], (3 * 100 + 100) / window)
        self.assertEqual(result["users"]["waited_for_first_seat"]["worst"][0]["user"], "b")

    def test_an_id_of_two_tenants_is_two_users(self):
        """Tenant y's session has the id of tenant x's: a turn on time, then a long wait."""
        def of(tenant, *row, **more):
            turn = request(*row, **more)
            turn["metadata"]["client"]["headers"]["x-dynamo-meta-tenant"] = tenant
            return turn

        requests = [
            of("x", "x1", "s", "paid", 70, 71),
            of("x", "x2", "s-helper", "paid", 80, 81, parent="s"),
            of("y", "y1", "s", "free", 90, 300),
            of("y", "y2", "s-helper", "free", 95, 301, parent="s"),
        ]
        seats = [{**seat(70, "s", "paid", 0), "tenant": "x"}, {**seat(290, "s", "free", 200), "tenant": "y"}]
        with mock.patch.multiple(sys.modules[__name__], REQUESTS=requests, REFUSALS=[], SEATS=seats):
            with tempfile.TemporaryDirectory() as folder:
                result = score(folder)
        paid, free = result["tiers"]["paid"], result["tiers"]["free"]
        self.assertEqual((paid["on_time"]["users"], free["on_time"]["users"]), (1, 1))
        self.assertEqual(paid["promises"]["whole_run"]["longest_in_line_s"], 0)
        self.assertEqual(free["promises"]["whole_run"]["longest_in_line_s"], 200)

    def test_without_a_seat_log_admission_is_not_recorded(self):
        with tempfile.TemporaryDirectory() as folder:
            result = score(folder, seats=False)
        self.assertFalse(result["scheduler_logs"])
        paid = result["tiers"]["paid"]
        self.assertAlmostEqual(paid["on_time"]["offered_turns"], 1 / 3)
        self.assertIsNone(paid["on_time"]["admitted_turns"])
        self.assertIsNone(paid["on_time"]["admitted_users"])
        self.assertEqual(paid["promises"]["new_users"], 2)
        self.assertIsNone(paid["promises"]["never_let_in"])
        self.assertIsNone(paid["promises"]["whole_run"]["longest_in_line_x_limit"])
        self.assertIsNone(result["users"]["waited_for_first_seat"])
        self.assertIsNotNone(result["users"]["refused_many_times"])

    def test_minutes_without_turns_are_said(self):
        with tempfile.TemporaryDirectory() as folder:
            score(folder)
            self.assertNotIn("No turns were sent", (Path(folder) / "out" / "score.md").read_text())
            result = score(folder, "--minutes", "900-960")
            report = (Path(folder) / "out" / "score.md").read_text()
        self.assertEqual(result["minutes"], "900-900")
        self.assertIn("**No turns were sent in these minutes.** Choose minutes of the run with `--minutes`.", report)

    def test_a_failed_turn_is_late_without_a_first_token_target(self):
        failed = request("d2", "d", "free", 95, 96)
        failed.update(status=500, first_token_ms=None)
        REQUESTS.append(failed)
        self.addCleanup(REQUESTS.remove, failed)
        with tempfile.TemporaryDirectory() as folder:
            result = score(folder)
        self.assertEqual(result["tiers"]["free"]["on_time"]["offered_turns"], 0.5)


def score_example(requests, refusals, logs, out):
    command = [sys.executable, str(HERE / "score.py"), "--policy", str(EXAMPLE / "policy.yaml")]
    command += ["--requests", str(requests), "--refusals", str(refusals), "--scheduler-logs", str(logs)]
    command += ["--schedule", str(EXAMPLE / "schedule.json"), "--minutes", "1-8"]
    command += ["--weights", "gold=2,silver=1,bronze=0.5", "--out", str(out)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return (Path(out) / "score.md").read_text()


class Example(unittest.TestCase):
    maxDiff = None

    def test_the_expected_report(self):
        with tempfile.TemporaryDirectory() as out:
            report = score_example(
                EXAMPLE / "requests.jsonl", EXAMPLE / "refusals.jsonl", EXAMPLE / "scheduler", out
            )
        self.assertEqual(report, (EXAMPLE / "expected.md").read_text())

    def test_a_live_run_gets_the_same_report(self):
        """A live client writes no headers, no reuse and no reasons, and has its own clock."""
        ahead = 254.873
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            rewrite(EXAMPLE / "requests.jsonl", folder, drop=("metadata", "first_admission_reused_input_tokens"))
            rewrite(EXAMPLE / "refusals.jsonl", folder, drop=("reason",))
            for log in (EXAMPLE / "scheduler").iterdir():
                rewrite(log, folder, ahead=ahead)
            report = score_example(folder / "requests.jsonl", folder / "refusals.jsonl", folder, folder)
        expected = (EXAMPLE / "expected.md").read_text().splitlines()
        report = report.splitlines()
        self.assertIn(f"The scheduler's clock is {ahead} s ahead of the client's; corrected.", report)
        unlike = [line for line in expected if line not in report]
        reuse = "Came back and had to recompute more than half of its context"
        self.assertEqual([line for line in unlike if reuse not in line and "reused" not in line], [])


def rewrite(path, folder, drop=(), ahead=0.0):
    with (folder / path.name).open("w") as out:
        for line in path.read_text().splitlines():
            row = {key: value for key, value in json.loads(line).items() if key not in drop}
            for key in ("t", "let_in_t"):
                if ahead and key in row:
                    row[key] = round(row[key] + ahead, 3)
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    unittest.main()
