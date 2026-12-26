# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for approve_trust_environment.py. Run: python3 -m unittest test_approve_trust_environment"""

import unittest
from unittest import mock

import approve_trust_environment as approve

SHA = "a" * 40


def run(run_id, sha=SHA, repo="ai-dynamo/dynamo", event="pull_request", prs=(7,)):
    return {"id": run_id, "head_sha": sha, "event": event,
            "head_repository": {"full_name": repo}, "pull_requests": [{"number": n} for n in prs]}


def pending(*names):
    return [{"environment": {"id": index + 1, "name": name}} for index, name in enumerate(names)]


class MatchingRuns(unittest.TestCase):
    def test_selects_same_commit_repository_and_pull_request(self):
        runs = [run(1), run(2, sha="b" * 40), run(3, repo="evil/dynamo"), run(4, event="push"), run(5, prs=(9,))]
        self.assertEqual([r["id"] for r in approve.matching_runs(runs, SHA, "ai-dynamo/dynamo", 7)], [1])

    def test_fork_run_without_pull_requests_matches_on_head_repository(self):
        runs = [run(1, repo="someone/dynamo", prs=()), run(2, repo="ai-dynamo/dynamo", prs=())]
        self.assertEqual([r["id"] for r in approve.matching_runs(runs, SHA, "someone/dynamo", 7)], [1])

    def test_same_commit_pushed_to_another_fork_is_not_matched(self):
        runs = [run(1, repo="attacker/dynamo", prs=())]
        self.assertEqual(approve.matching_runs(runs, SHA, "trusted-user/dynamo", 7), [])


class PlanReviews(unittest.TestCase):
    def test_untrusted_decision_approves_untrusted_and_rejects_trusted(self):
        plan = approve.plan_reviews(pending("trusted", "untrusted"), "untrusted")
        self.assertEqual(plan, [("approved", [2], ["untrusted"]), ("rejected", [1], ["trusted"])])

    def test_trusted_decision_approves_trusted_and_rejects_untrusted(self):
        plan = approve.plan_reviews(pending("trusted", "untrusted"), "trusted")
        self.assertEqual(plan, [("approved", [1], ["trusted"]), ("rejected", [2], ["untrusted"])])

    def test_any_other_decision_rejects_both(self):
        for decision in ("reject", "", "hold", "TRUSTED"):
            plan = approve.plan_reviews(pending("trusted", "untrusted"), decision)
            self.assertEqual(plan, [("rejected", [1, 2], ["trusted", "untrusted"])], decision)

    def test_other_environments_are_never_touched(self):
        self.assertEqual(approve.plan_reviews(pending("production", "deploy"), "trusted"), [])
        plan = approve.plan_reviews(pending("production", "untrusted"), "untrusted")
        self.assertEqual(plan, [("approved", [2], ["untrusted"])])


class ProcessRuns(unittest.TestCase):
    def test_posts_one_review_per_state(self):
        calls = []

        def fake_api(method, path, token, body=None):
            calls.append((method, path, body))
            if path.startswith("/repos/o/r/actions/runs?"):
                return {"workflow_runs": [run(10), run(11, repo="x/y")]}
            return pending("trusted", "untrusted")

        with mock.patch.object(approve, "api", fake_api):
            done = approve.process_runs("t", "o/r", SHA, "ai-dynamo/dynamo", 7, "untrusted", "why")
        posts = [c for c in calls if c[0] == "POST"]
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0][2], {"environment_ids": [2], "state": "approved", "comment": "why"})
        self.assertEqual(posts[1][2], {"environment_ids": [1], "state": "rejected", "comment": "why"})
        self.assertEqual({d[0] for d in done}, {10})


if __name__ == "__main__":
    unittest.main()
