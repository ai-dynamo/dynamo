# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the schedule maker on made-up traces:

python3 -m unittest test_make_schedules.py
"""

import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import make_schedules as maker

CASE = (0.2, 0.5, 0.3)


def request(at, took, blocks, out=100, **more):
    return {"type": "n", "t": at, "api_time": took, "model": "m", "in": 64 * len(blocks) + 10,
            "out": out, "hash_ids": blocks, **more}  # fmt: skip


def subagent(at, name, requests, **more):
    return {"type": "subagent", "t": at, "agent_id": name, "requests": requests, **more}


def session(*requests, number=0):
    line = json.dumps({"id": f"trace-number-{number}", "requests": requests})
    made, hints = maker.read_session(number, line)
    # By their names in the trace, without the prefix
    nodes = {node[0].split(":request:")[1]: node for node in made["nodes"]}
    names = [*nodes]
    needs = {n: [[names[need[0]], *need[1:]] for need in node[5]] for n, node in nodes.items()}
    return made, nodes, needs, {hint["request_id"].split(":request:")[1]: hint for hint in hints}


def made_up_trace(number):
    """A main conversation of 60 to 90 turns with pauses, and a sub-agent every tenth turn."""
    rng, at, blocks, requests = random.Random(number), 0.0, [*range(100)], []
    for turn in range(rng.randrange(60, 90)):
        blocks = [*blocks, *range(1000 * (turn + 1), 1000 * (turn + 1) + rng.randrange(1, 20))]
        requests.append(request(at, 5.0, blocks, out=rng.randrange(20, 900)))
        if turn % 10 == 5:
            own = [*blocks[:50], *range(10**6 + 1000 * turn, 10**6 + 1000 * turn + 30)]
            inner = [request(at + 1, 2.0, own), request(at + 4, 2.0, [*own, 5 * 10**6 + turn])]
            requests.append(subagent(at + 1, f"a{turn}", inner))
        at += 5.0 + rng.choice([1.0, 8.0, 45.0, 90.0, 400.0])
    return json.dumps({"id": f"made-up-{number:04d}", "requests": requests})


class Traces(unittest.TestCase):
    def test_a_turn_waits_for_the_one_before_it_and_the_recorded_gap(self):
        made, nodes, needs, hints = session(request(5, 2, [1, 2]), request(10, 1, [1, 2, 3], 7))
        self.assertEqual(needs, {"outer:0": [], "outer:1": [["outer:0", maker.END, 3000.0, 0]]})
        self.assertEqual(made["play"], "trace-number")
        # The second prompt is the two whole blocks of the first, then its own: 3 and a part of a block.
        self.assertEqual(
            nodes["outer:0"][2:5] + nodes["outer:0"][6:], [138, 100, 0.0, -1, 0, [0, 1, 2]]
        )
        self.assertEqual(nodes["outer:1"][6:], [0, 2, [3, 4]])
        self.assertEqual(made["blocks"], 5)
        first = {"osl": 100, "next_request_ms": 3000, "next_new_tokens": 74}
        last = {"osl": 7, "next_request_ms": 300000, "next_new_tokens": 0}
        self.assertLessEqual(first.items(), hints["outer:0"].items())
        self.assertLessEqual(last.items(), hints["outer:1"].items())

    def test_a_subagent_starts_in_or_after_the_turn_that_spawns_it_and_a_later_turn_waits(self):
        during = subagent(1, "a", [request(1.5, 1, [7])])
        after = subagent(12, "b", [request(12, 2, [8]), request(15, 1, [8, 9])])
        turns = [
            request(0, 2, [1]),
            during,
            request(10, 1, [1, 2]),
            after,
            request(20, 1, [1, 2, 3]),
        ]
        _, nodes, needs, _ = session(*turns)
        spawn, join = maker.SPAWN, maker.JOIN
        self.assertEqual(needs["outer:1:inner:0"], [["outer:0", maker.START, 1500.0, spawn]])
        self.assertEqual(needs["outer:3:inner:0"], [["outer:2", maker.END, 0.0, spawn]])
        self.assertIn(["outer:1:inner:0", maker.END, 0.0, join], needs["outer:2"])
        self.assertEqual(needs["outer:4"][1:], [["outer:3:inner:1", maker.END, 0.0, join]])
        self.assertTrue(nodes["outer:3:inner:1"][1].endswith(":session:subagent:3:b"))

    def test_nothing_waits_for_a_subagent_that_ends_after_the_last_turn(self):
        late = subagent(1, "a", [request(1, 1, [7])], duration_ms=60000)
        _, _, needs, _ = session(request(0, 2, [1]), late, request(10, 1, [1, 2]))
        self.assertEqual([need[3] for need in needs["outer:2"]], [maker.NEXT_TURN])

    def test_a_subagent_that_no_turn_spawns_is_left_out(self):
        early = subagent(0, "a", [request(0, 1, [7])])
        _, nodes, _, _ = session(early, request(1, 2, [1]), request(10, 1, [1, 2]))
        self.assertEqual([*nodes], ["outer:1", "outer:2"])

    def test_requests_that_overlap_are_side_chains(self):
        turns = [request(0, 1, [1, 2]), request(5, 9, [1, 2, 3]), request(6, 9, [1, 2, 4])]
        _, nodes, needs, _ = session(*turns, request(20, 1, [1, 2, 3, 5]))
        sessions = {name: node[1].split(":session:")[1] for name, node in nodes.items()}
        main, side = "root", "root:worker:0"
        self.assertEqual([*sessions.values()], [main, main, side, main])
        self.assertIn(["outer:2", maker.END, 0.0, maker.IN_ORDER], needs["outer:3"])

    def test_a_compacted_context_stays_in_its_conversation(self):
        before, after = [*range(100)], [*range(10), *range(500, 520)]
        turns = [request(0, 1, before), request(5, 1, after), request(9, 1, [*after, 600])]
        _, nodes, _, _ = session(*turns)
        self.assertEqual({node[1].split(":session:")[1] for node in nodes.values()}, {"root"})

    def test_a_title_request_is_part_of_the_main_conversation(self):
        turns = [request(0, 1, [900], 20), request(1, 1, [1, 2]), request(5, 1, [1, 2, 3])]
        _, nodes, needs, _ = session(*turns)
        self.assertEqual(len({node[1] for node in nodes.values()}), 1)
        self.assertEqual(needs["outer:1"], [["outer:0", maker.END, 0.0, maker.NEXT_TURN]])

    def test_the_id_is_a_blake3_hash(self):
        # The start of the hash of nothing, from the official test vectors
        self.assertEqual(maker.blake3_id(""), "af1349b9f5f9a1a6")


class Schedules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        made = [maker.read_session(number, made_up_trace(number)) for number in range(12)]
        cls.sessions = [one for one, _ in made]
        cls.hints = [hint for _, some in made for hint in some]
        cls.base = cls.make()
        cls.long = maker.long_stays(cls.base, 30)
        cls.changed = {
            "base": cls.base,
            "burst": maker.add_burst(cls.make(hours=3.0), "silver", 60),
            "long": cls.long,
            "breaks": maker.add_breaks(cls.long),
            "leavers": maker.add_leavers(cls.base, ["gold", "silver"], 0.2),
            "gold": maker.add_leavers(cls.base, ["gold"], 0.0, 0.65),
            "hints": maker.wrong_hints(cls.base, 0.2),
        }

    @classmethod
    def make(cls, hours=2.0):
        return maker.make_users(cls.sessions, cls.hints, 40, CASE, hours, 10.0, 7)

    def test_every_schedule_is_complete(self):
        for name, schedule in self.changed.items():
            with self.subTest(name):
                doc = schedule.doc
                self.assertEqual(doc["users"], len(doc["plan"]))
                self.assertEqual(schedule.head["templates"], len(schedule.sessions))
                numbers = [one["i"] for one in schedule.sessions]
                self.assertEqual(numbers, [*range(len(numbers))])
                asked = {node[0] for one in schedule.sessions for node in one["nodes"]}
                self.assertEqual(asked, {hint["request_id"] for hint in schedule.hints})
                for user in doc["plan"]:
                    for entry in user["entries"]:
                        play = entry["play"]
                        if isinstance(play, int):  # The long stays name the trace instead
                            play = self.sessions[play]["play"]
                        self.assertEqual(play, schedule.sessions[entry["tmpl"]]["play"])

    def test_the_files_are_always_the_same(self):
        digests = {}
        with tempfile.TemporaryDirectory() as folder:
            for name, schedule in self.changed.items():
                schedule.write(Path(folder, name))
                files = [Path(folder, name, file).read_bytes() for file in maker.FILES]
                digests[name] = hashlib.sha256(b"".join(files)).hexdigest()[:12]
        self.assertEqual(digests, DIGESTS)

    def test_a_change_leaves_its_source_alone(self):
        self.assertEqual(self.base, self.make())

    def test_users_arrive_over_the_first_minutes_and_their_number_holds(self):
        def there(at):
            plan = self.base.doc["plan"]
            return sum(a <= at < b for user in plan for a, b in user["stays"])

        self.assertLess(there(300), there(600))
        # Bronze is counted. Of the others 28 are active, and some more are there but idle.
        bronze = [user for user in self.base.doc["plan"] if user["tier"] == "bronze"]
        for at in (900, 3600, 7100):
            self.assertEqual(sum(a <= at < b for u in bronze for a, b in u["stays"]), 12)
            self.assertGreaterEqual(there(at), 38)

    def test_a_user_who_leaves_sends_nothing_after_that(self):
        cut = [
            (entry, user)
            for user in self.base.doc["plan"]
            for entry in user["entries"]
            if entry["tmpl"] >= len(self.sessions)
        ]
        self.assertTrue(cut)
        for entry, _ in cut:
            self.assertIn("until_s", entry)
            whole = self.sessions[entry["play"]]
            part = self.base.sessions[entry["tmpl"]]
            self.assertLess(len(part["nodes"]), len(whole["nodes"]))

    def test_a_burst_comes_within_a_minute_and_moves_nobody_else(self):
        burst = self.changed["burst"].doc
        before = self.make(hours=3.0).doc["plan"]
        moved = [(a, b) for a, b in zip(before, burst["plan"]) if a != b]
        self.assertEqual(len(moved), burst["p1_scenario"]["n"])
        self.assertTrue(moved)
        for old, new in moved:
            [(was, now)] = [(a, b) for a, b in zip(old["stays"], new["stays"]) if a != b]
            self.assertTrue(3600 <= now[0] <= 3660 < was[0])
            self.assertEqual((was[1], new["tier"]), (now[1], "silver"))

    def test_long_users_have_one_session_with_short_pauses(self):
        silver = [u for u in self.long.doc["plan"] if u["tier"] == "silver" and u["entries"]]
        self.assertEqual(len(silver), 30)
        for user in silver:
            [entry] = user["entries"]
            played = self.long.sessions[entry["tmpl"]]
            stops, _ = maker.play_alone(played)
            self.assertGreaterEqual(len(stops), 20)
            self.assertLessEqual(
                max(need[2] for node in played["nodes"] for need in node[5]), 300000
            )

    def test_three_in_ten_long_users_take_a_break(self):
        before, after = self.long.doc["plan"], self.changed["breaks"].doc["plan"]
        away = [b["entries"][0]["tmpl"] for a, b in zip(before, after) if a != b]
        self.assertEqual(len(away), 9)
        for number in away:
            stops, _ = maker.play_alone(self.changed["breaks"].sessions[number])
            self.assertTrue(any(890 < pause < 3610 for _, pause in stops))

    def test_leavers_send_a_part_of_a_session_and_half_have_no_hints(self):
        leavers = self.changed["leavers"]
        gone = [u for u in leavers.doc["plan"] if u["entries"] and "holds" in u["entries"][-1]]
        self.assertTrue(gone)
        names = [leavers.sessions[u["entries"][-1]["tmpl"]]["nodes"][0][0] for u in gone]
        silent = sum(name.startswith("nohint:") for name in names)
        self.assertLessEqual(abs(silent - len(gone) / 2), 1)
        without = [h for h in leavers.hints if h["request_id"].startswith("nohint:")]
        self.assertEqual({tuple(hint) for hint in without}, {("request_id", "osl")})

    def test_most_silver_users_can_be_turned_into_gold_ones(self):
        def count(schedule, tier):
            return sum(user["tier"] == tier for user in schedule.doc["plan"])

        silver, left = count(self.base, "silver"), count(self.changed["gold"], "silver")
        self.assertEqual(left, silver - round(0.65 * silver))

    def test_wrong_hints_are_off_by_no_more_than_that(self):
        for right, wrong in zip(self.hints, self.changed["hints"].hints):
            for name in ("osl", "next_request_ms", "next_new_tokens"):
                self.assertLessEqual(abs(wrong[name] - right[name]), 0.2 * right[name] + 1)


class Command(unittest.TestCase):
    def test_it_makes_a_schedule_with_what_it_comes_from_and_skips_what_is_there(self):
        small = {name: (40, *rest) for name, (_, *rest) in maker.DRAWN.items()}
        lines = "\n".join(made_up_trace(number) for number in range(12))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(maker, "DRAWN", small):
            traces = Path(folder, "traces.jsonl")
            traces.write_text(lines + "\n")
            command = ["x", "--traces", folder, "--inputs", folder, "--jobs", "1"]
            command += ["b-1200-hints-20-s7", "b-1200-s7", "e-s59"]
            with (
                mock.patch.object(maker, "TRACES_SHA256", maker.sha256(traces)),
                mock.patch("sys.argv", command),
                mock.patch("builtins.print") as printed,
            ):
                self.assertEqual(maker.main(), 1)  # e-s59 has no recipe
                self.assertEqual(printed.call_args_list[-1].args, ("e-s59: no recipe",))
                made = Path(folder, "schedules/b-1200-hints-20-s7/hints.jsonl")
                self.assertEqual(json.loads(made.read_text().splitlines()[0]).keys(), HINT_KEYS)
                with mock.patch.object(maker, "read_sessions", side_effect=AssertionError):
                    maker.main()

    def test_a_suite_may_have_schedules_without_a_recipe(self):
        with tempfile.TemporaryDirectory() as folder:
            traces = Path(folder, "traces.jsonl")
            traces.write_text("")
            command = ["x", "--traces", folder, "--inputs", folder, "--suite", "comprehensive"]
            with (
                mock.patch.object(maker, "TRACES_SHA256", maker.sha256(traces)),
                mock.patch.object(maker.Maker, "write"),
                mock.patch.object(maker, "compare", return_value="same as inputs.sha256"),
                mock.patch("sys.argv", command),
                mock.patch("builtins.print") as printed,
            ):
                self.assertEqual(maker.main(), 0)
        self.assertIn(mock.call("e-s59: no recipe"), printed.call_args_list)

    def test_other_traces_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "traces.jsonl").write_text("{}\n")
            command = ["x", "--traces", folder, "--inputs", folder, "b-1200-s59"]
            with mock.patch("sys.argv", command), mock.patch("sys.stderr"):
                self.assertRaises(SystemExit, maker.main)

    def test_every_schedule_of_the_checksum_file_has_a_recipe(self):
        checksums = maker.run_suite.load_checksums(maker.run_suite.HERE / "inputs.sha256")
        names = {name.split("/")[1] for name in checksums if name.startswith("schedules/")}
        recipes = {*maker.DRAWN, *maker.CHANGED, *maker.make_agent_runs.SCHEDULES}
        self.assertLessEqual({maker.split_name(name)[0] for name in names}, recipes)


HINT_KEYS = {"request_id": 0, "osl": 0, "next_request_ms": 0, "next_new_tokens": 0}.keys()
# Of the three files of each schedule. The maker had made the schedules of inputs.sha256 when these were taken.
DIGESTS = {
    "base": "0628fbf90004",
    "burst": "cda4890ef322",
    "long": "dee9ddd8f870",
    "breaks": "f853845e8209",
    "leavers": "c860f985b355",
    "gold": "355de01d7514",
    "hints": "eff589c61cbd",
}

if __name__ == "__main__":
    unittest.main()
