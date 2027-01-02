#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Approve the matching trust environment for a pull request's workflow runs.

PR workflows have two gate jobs, one per environment (trusted, untrusted). This
script takes the trust decision (trusted, untrusted or reject) for a pull request and, for each pull_request
run of that head commit that is waiting on those environments, approves the
matching environment and rejects the other. A reject decision rejects both. Other
environments are left alone.

It runs from a pull_request_target workflow and never executes pull request
content. Every value from the event is validated before it is used.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ENVIRONMENTS = ("trusted", "untrusted")
API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
REPOSITORY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def api(method, path, token, body=None):
    request = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read()
    return json.loads(raw) if raw else None


def matching_runs(runs, head_sha, head_repository, pull_number):
    """Runs for this pull request's head commit. Fork pull requests list no
    pull_requests, so the head repository and commit identify the run."""
    selected = []
    for run in runs:
        if run.get("event") != "pull_request" or run.get("head_sha") != head_sha:
            continue
        if (run.get("head_repository") or {}).get("full_name") != head_repository:
            continue
        numbers = [pr.get("number") for pr in run.get("pull_requests") or []]
        if numbers and pull_number not in numbers:
            continue
        selected.append(run)
    return selected


def plan_reviews(pending, decision):
    """Return (state, [environment ids], environment names) tuples: approve the
    environment that matches the decision and reject the other. Any decision
    other than trusted or untrusted rejects both. Only the two trust
    environments are touched."""
    approve, reject = [], []
    for entry in pending:
        environment = entry.get("environment") or {}
        name = environment.get("name")
        if name not in ENVIRONMENTS:
            continue
        (approve if name == decision else reject).append(environment)
    plan = []
    if approve:
        plan.append(("approved", [e["id"] for e in approve], [e["name"] for e in approve]))
    if reject:
        plan.append(("rejected", [e["id"] for e in reject], [e["name"] for e in reject]))
    return plan


def process_runs(token, repository, head_sha, head_repository, pull_number, decision, comment):
    """Review every waiting run once. Returns a list of (run id, state, names)."""
    done = []
    listing = api("GET", f"/repos/{repository}/actions/runs?event=pull_request&status=waiting"
                  f"&head_sha={head_sha}&per_page=100", token)
    for run in matching_runs(listing.get("workflow_runs", []), head_sha, head_repository, pull_number):
        pending = api("GET", f"/repos/{repository}/actions/runs/{run['id']}/pending_deployments", token)
        for state, ids, names in plan_reviews(pending, decision):
            api("POST", f"/repos/{repository}/actions/runs/{run['id']}/pending_deployments", token,
                {"environment_ids": ids, "state": state, "comment": comment})
            done.append((run["id"], state, ", ".join(names)))
            print(f"run {run['id']}: {state} {', '.join(names)}", flush=True)
    return done


def main():
    token = os.environ["APPROVER_TOKEN"]
    repository = os.environ["REPOSITORY"]
    head_sha = os.environ["HEAD_SHA"]
    head_repository = os.environ["HEAD_REPOSITORY"]
    decision = os.environ["TRUST_DECISION"]
    author = os.environ.get("PR_AUTHOR", "")
    pull_number = int(os.environ["PR_NUMBER"])
    timeout = int(os.environ.get("APPROVAL_TIMEOUT_SECONDS", "300"))
    quiet = int(os.environ.get("APPROVAL_QUIET_SECONDS", "30"))

    if decision not in (*ENVIRONMENTS, "reject"):
        # Unknown values are treated as a rejection, never as an approval.
        print(f"::warning::unexpected trust decision {decision!r}; rejecting both environments")
        decision = "reject"
    if not SHA_PATTERN.match(head_sha):
        sys.exit("::error::head commit is not a full SHA")
    for name in (repository, head_repository):
        if not REPOSITORY_PATTERN.match(name):
            sys.exit("::error::repository name is invalid")

    comment = f"trust decision {decision} for {author} on PR #{pull_number}"[:200]
    # The PR workflow and this one start together, so the runs may not be waiting
    # yet. Keep looking until something was reviewed and then nothing new
    # appears for a while.
    deadline = time.monotonic() + timeout
    last_review = None
    reviewed = []
    while time.monotonic() < deadline:
        try:
            done = process_runs(token, repository, head_sha, head_repository, pull_number, decision, comment)
        except urllib.error.HTTPError as error:
            sys.exit(f"::error::GitHub API request failed: HTTP {error.code} {error.reason}")
        if done:
            reviewed += done
            last_review = time.monotonic()
        elif last_review is not None and time.monotonic() - last_review >= quiet:
            break
        time.sleep(10)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"Trust decision for {author} on PR #{pull_number}: **{decision}**\n\n"
                         "| Run | Review | Environment |\n| --- | --- | --- |\n")
            for run_id, state, names in reviewed:
                handle.write(f"| {run_id} | {state} | {names} |\n")
    if not reviewed:
        sys.exit("::error::no waiting runs were found for this pull request; nothing was approved")


if __name__ == "__main__":
    main()
