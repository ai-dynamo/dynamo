# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the PR issue-link check.

Two properties carry the check and neither is visible from reading one branch:

  - What becomes a candidate. PR text is untrusted, and a reference that
    cannot survive URL construction must never reach a lookup, because a
    failed lookup is reported as an outage and an outage passes the check.
  - When the check may fail open. Fail-open exists for upstream outages. A
    lookup budget is not an outage, so a pull request whose checked
    references all came back definitively not-an-issue must still fail.

Every test drives `main()` with the four API calls replaced, so
nothing here touches the network.
"""

from __future__ import annotations

import http.client
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest
import yaml

# Allow `import pr_issue_link` when pytest runs from the repo root.
sys.path.insert(0, str(Path(__file__).parent))

import pr_issue_link  # noqa: E402

REPO = "ai-dynamo/dynamo"

ENV_DEFAULTS = {
    "PR_TITLE": "",
    "PR_BODY": "",
    "PR_HEAD_REF": "",
    "PR_AUTHOR": "someone",
    "PR_AUTHOR_ASSOCIATION": "MEMBER",
    "PR_HEAD_REPO": REPO,
    "REPO": REPO,
    "GITHUB_TOKEN": "gh-token",
    "LINEAR_API_KEY": "linear-key",
}


class FakeApi:
    """Programmed stand-in for the four GitHub and Linear calls.

    Each map is keyed the way the check asks: `owner/repo#number` for GitHub
    issues, `owner/repo` for repository visibility, and the identifier for
    Linear. `deps` holds the GitHub keys that carry a `dep:` lifecycle label. Anything absent falls to the default, so a test states only the
    references it cares about. Every call is recorded, which is how the
    ordering tests assert what the lookup budget was spent on.
    """

    def __init__(
        self,
        github: dict[str, tuple[bool, bool]] | None = None,
        repos: dict[str, tuple[bool, bool]] | None = None,
        linear: dict[str, tuple[bool, bool]] | None = None,
        deps: set[str] | None = None,
        titles: dict[str, str] | None = None,
        default_github: tuple[bool, bool] = (False, True),
        default_linear: tuple[bool, bool] = (False, True),
        write_access: bool = False,
        projects: dict[str, tuple[bool, bool]] | None = None,
    ) -> None:
        self.github = github or {}
        self.deps = set(deps or ())
        self.titles = titles or {}
        self.repos = repos or {}
        self.linear = linear or {}
        self.default_github = default_github
        self.default_linear = default_linear
        self.write_access = write_access
        self.github_calls: list[str] = []
        self.repo_calls: list[str] = []
        self.linear_calls: list[str] = []
        self.linear_auth_headers: list[str] = []
        self.permission_calls: list[str] = []
        self.projects = projects or {}
        self.project_calls: list[str] = []
        self.project_auth_headers: list[str] = []

    def verify_github_issue(
        self, repo: str, number: str, token: str
    ) -> tuple[bool, bool, bool, str]:
        key = f"{repo}#{number}"
        self.github_calls.append(key)
        exists, api_ok = self.github.get(key, self.default_github)
        return exists, api_ok, key in self.deps, self.titles.get(key, "")

    def repo_visible(self, repo: str, token: str) -> tuple[bool, bool]:
        self.repo_calls.append(repo)
        return self.repos.get(repo, (True, True))

    def verify_linear_issue(
        self, identifier: str, auth_header: str
    ) -> tuple[bool, bool]:
        self.linear_calls.append(identifier)
        self.linear_auth_headers.append(auth_header)
        return self.linear.get(identifier, self.default_linear)

    def linear_issue_has_project(
        self, identifier: str, auth_header: str
    ) -> tuple[bool, bool]:
        self.project_calls.append(identifier)
        self.project_auth_headers.append(auth_header)
        return self.projects.get(identifier, (True, True))

    def has_repo_write_permission(self, repo: str, username: str, token: str) -> bool:
        self.permission_calls.append(f"{repo}:{username}")
        return self.write_access


def run(
    monkeypatch: pytest.MonkeyPatch, api: FakeApi | None = None, **env: str
) -> tuple[int, FakeApi]:
    """Run `main()` against a fake API and return its exit code."""
    api = api or FakeApi()
    monkeypatch.setattr(pr_issue_link, "verify_github_issue", api.verify_github_issue)
    monkeypatch.setattr(pr_issue_link, "repo_visible", api.repo_visible)
    monkeypatch.setattr(pr_issue_link, "verify_linear_issue", api.verify_linear_issue)
    monkeypatch.setattr(
        pr_issue_link, "linear_issue_has_project", api.linear_issue_has_project
    )
    monkeypatch.setattr(
        pr_issue_link, "has_repo_write_permission", api.has_repo_write_permission
    )
    # The runner sets GITHUB_STEP_SUMMARY; leaving it set would make these
    # tests append to the real job summary.
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("LINEAR_CLIENT_ID", raising=False)
    monkeypatch.delenv("LINEAR_CLIENT_SECRET", raising=False)
    for key, value in {**ENV_DEFAULTS, **env}.items():
        monkeypatch.setenv(key, value)
    return pr_issue_link.main(), api


# ------------------------------------------------------------------
# What becomes a candidate
# ------------------------------------------------------------------


def test_same_repo_issue_reference_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(github={f"{REPO}#123": (True, True)})
    code, api = run(monkeypatch, api, PR_BODY="Fixes #123")
    assert code == 0
    assert api.github_calls == [f"{REPO}#123"]


def test_cross_repo_reference_inside_the_org_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(github={"ai-dynamo/enhancements#12": (True, True)})
    code, api = run(monkeypatch, api, PR_BODY="Part of ai-dynamo/enhancements#12")
    assert code == 0
    assert api.github_calls == ["ai-dynamo/enhancements#12"]


def test_issue_url_form_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(github={"ai-dynamo/enhancements#12": (True, True)})
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="Closes https://github.com/ai-dynamo/enhancements/issues/12",
    )
    assert code == 0


def test_cross_repo_reference_outside_the_org_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, api = run(monkeypatch, PR_BODY="See other-org/thing#5")
    assert code == 1
    assert api.github_calls == []


def test_non_ascii_repository_segment_never_reaches_a_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A segment urllib cannot encode must not become a candidate.

    The lookup would raise UnicodeEncodeError, which `http_json` reports as
    status 0, which the check reads as an outage and passes on.
    """
    code, api = run(monkeypatch, PR_BODY="See ai-dynamo/日本語#1")
    assert code == 1
    assert api.github_calls == []


def test_overlong_repository_segment_never_reaches_a_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A segment past GitHub's 100-character limit must not become a candidate.

    The lookup would come back 414, which is neither 200 nor 404/410, so the
    check reads it as an outage and passes on.
    """
    code, api = run(monkeypatch, PR_BODY=f"See ai-dynamo/{'a' * 9000}#1")
    assert code == 1
    assert api.github_calls == []


def test_html_comment_reference_does_not_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, api = run(monkeypatch, PR_BODY="<!-- Closes #5 -->")
    assert code == 1
    assert api.github_calls == []


def test_linear_identifier_in_the_branch_name_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(linear={"DYN-1234": (True, True)})
    code, api = run(monkeypatch, api, PR_HEAD_REF="user/dyn-1234-short-description")
    assert code == 0
    assert api.linear_calls == ["DYN-1234"]


def test_uppercase_branch_identifier_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(linear={"DYN-1234": (True, True)})
    code, api = run(monkeypatch, api, PR_HEAD_REF="user/DYN-1234-short-description")
    assert code == 0
    assert api.linear_calls == ["DYN-1234"]


def test_lowercase_identifier_behind_a_magic_word_is_a_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(linear={"DYN-321": (True, True)})
    code, api = run(monkeypatch, api, PR_BODY="closes dyn-321")
    assert code == 0
    assert api.linear_calls == ["DYN-321"]


def test_bare_lowercase_token_in_prose_is_not_a_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cuda-13` has the shape of a lowercase identifier and must not spend a lookup."""
    code, api = run(monkeypatch, PR_BODY="Built against cuda-13 and dyn-321.")
    assert code == 1
    assert api.linear_calls == []


def test_issue_url_host_and_path_are_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(github={"ai-dynamo/dynamo#123": (True, True)})
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="See HTTPS://GITHUB.COM/ai-dynamo/dynamo/ISSUES/123",
    )
    assert code == 0
    assert api.github_calls == ["ai-dynamo/dynamo#123"]


def test_repository_case_variants_are_one_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(github={"ai-dynamo/enhancements#7": (True, True)})
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="Part of Ai-Dynamo/Enhancements#7 and ai-dynamo/enhancements#7",
    )
    assert code == 0
    assert api.github_calls == ["ai-dynamo/enhancements#7"]


def test_case_folding_does_not_admit_unicode_lookalikes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case-insensitive matching must stay ASCII.

    Unicode folding reads the long s (U+017F) and the Kelvin sign (U+212A)
    as `s` and `k`, which would let a segment urllib cannot encode back into
    the candidate set, where the failed lookup reads as an outage and passes.
    """
    code, api = run(
        monkeypatch,
        PR_BODY="See https://github.com/ai-dynamo/\u017fglang#1",
        PR_HEAD_REF="user/\u212ad-1234-thing",
    )
    assert code == 1
    assert api.github_calls == []
    assert api.linear_calls == []


def test_bot_author_skips_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    code, api = run(monkeypatch, PR_AUTHOR="dependabot[bot]")
    assert code == 0
    assert api.github_calls == []
    assert api.linear_calls == []


# ------------------------------------------------------------------
# When the check may fail open
# ------------------------------------------------------------------


def test_api_outage_on_the_only_reference_fails_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(default_github=(False, False))
    code, api = run(monkeypatch, api, PR_BODY="Fixes #5")
    assert code == 0


def test_definitive_missing_reference_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    code, api = run(monkeypatch, PR_BODY="Fixes #5")
    assert code == 1
    assert api.github_calls == [f"{REPO}#5"]


def test_overflow_with_definitive_answers_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crossing the lookup budget must not convert a fail into a pass.

    Eleven references that every checked lookup calls not-an-issue is a pull
    request with no linked issue, not an upstream outage.
    """
    body = " ".join(f"#{n}" for n in range(101, 112))
    code, api = run(monkeypatch, PR_BODY=body)
    assert code == 1
    assert len(api.github_calls) == pr_issue_link.MAX_CANDIDATES


def test_the_missing_failure_says_when_candidates_went_unchecked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bound holds, and the author is told the rest went unlooked-at.

    Eleven plain references with no proposal among them used to fail with a
    bare "missing", so an author whose work issue sat eleventh had no way to
    read why. The note names the count and the form that is checked first.
    """
    body = " ".join(f"#{n}" for n in range(101, 112))
    code, api = run(monkeypatch, PR_BODY=body)
    assert code == 1
    out = capsys.readouterr().out
    assert "### PR issue link: missing" in out
    assert "1 further reference went unchecked" in out
    assert "A closing form (`Closes #123`) is checked first." in out


def test_overflow_with_an_api_outage_still_fails_open(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(default_github=(False, False))
    body = " ".join(f"#{n}" for n in range(101, 112))
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 0
    assert "beyond the 10-lookup bound" in capsys.readouterr().out


def test_overflow_spends_the_budget_on_the_magic_word_reference_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intent ordering keeps the budget from burning on incidental references.

    `#999` sorts last by number, so without ordering an aggregation pull
    request's real reference is the one that never gets checked.
    """
    api = FakeApi(github={f"{REPO}#999": (True, True)})
    body = " ".join(f"#{n}" for n in range(101, 112)) + "\n\nCloses #999"
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 0
    assert api.github_calls == [f"{REPO}#999"]


def test_linear_overflow_with_definitive_answers_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = " ".join(f"AAA-{n}" for n in range(1, 12))
    code, api = run(monkeypatch, PR_BODY=body)
    assert code == 1
    assert len(api.linear_calls) == pr_issue_link.MAX_CANDIDATES


def test_linear_overflow_with_an_api_outage_still_fails_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(default_linear=(False, False))
    body = " ".join(f"AAA-{n}" for n in range(1, 12))
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 0


def test_linear_overflow_spends_the_budget_on_the_branch_identifier_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(linear={"DYN-4242": (True, True)})
    body = " ".join(f"AAA-{n}" for n in range(1, 12))
    code, api = run(monkeypatch, api, PR_BODY=body, PR_HEAD_REF="user/dyn-4242-thing")
    assert code == 0
    assert api.linear_calls == ["DYN-4242"]


# ------------------------------------------------------------------
# What the summary says about a verified reference
# ------------------------------------------------------------------


def test_a_verified_github_issue_is_named_with_its_title(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(
        github={f"{REPO}#123": (True, True)},
        titles={f"{REPO}#123": "Fix router timeout"},
    )
    code, api = run(monkeypatch, api, PR_BODY="Fixes #123")
    assert code == 0
    assert "- GitHub issue #123 - `Fix router timeout`" in capsys.readouterr().out


def test_a_verified_github_issue_without_a_title_stays_bare(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(github={f"{REPO}#123": (True, True)})
    code, api = run(monkeypatch, api, PR_BODY="Fixes #123")
    assert code == 0
    assert "- GitHub issue #123\n" in capsys.readouterr().out


def test_a_verified_linear_issue_stays_identifier_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Linear content is internal and the summary is public, so no title."""
    api = FakeApi(linear={"DYN-1234": (True, True)})
    code, api = run(monkeypatch, api, PR_BODY="Closes DYN-1234")
    assert code == 0
    assert "- Linear issue DYN-1234\n" in capsys.readouterr().out


def test_summary_title_is_an_inert_code_span() -> None:
    """Anyone can author an issue title, so it must not carry markup.

    A code span is the one GitHub Markdown construct inside which links,
    emphasis and HTML all render as literal text. A backtick in the title
    would close the span early, so it becomes a straight quote first.
    """
    assert pr_issue_link.summary_title("see [here](https://evil.example)\nnow") == (
        "`see [here](https://evil.example) now`"
    )
    assert pr_issue_link.summary_title("a <b>bold</b> & `code`") == (
        "`a <b>bold</b> & 'code'`"
    )
    long = pr_issue_link.summary_title("x" * 500)
    assert len(long) == pr_issue_link.MAX_TITLE_LEN + 2
    assert long.endswith("...`")
    assert pr_issue_link.summary_title("   ") == ""
    assert pr_issue_link.summary_title(None) == ""
    assert pr_issue_link.summary_title(["not", "a", "string"]) == ""


# ------------------------------------------------------------------
# Fork gating and reporting
# ------------------------------------------------------------------


def test_untrusted_fork_does_not_verify_linear_identifiers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, api = run(
        monkeypatch,
        PR_BODY="Closes DYN-1234",
        PR_HEAD_REPO="contributor/dynamo",
        PR_AUTHOR_ASSOCIATION="CONTRIBUTOR",
    )
    assert code == 1
    assert api.linear_calls == []
    assert api.permission_calls == [f"{REPO}:someone"]
    assert "cannot be" in capsys.readouterr().out


def test_repo_writer_on_a_fork_can_verify_linear_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(linear={"DYN-1234": (True, True)}, write_access=True)
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="Closes DYN-1234",
        PR_HEAD_REPO="contributor/dynamo",
        PR_AUTHOR_ASSOCIATION="CONTRIBUTOR",
    )
    assert code == 0
    assert api.permission_calls == [f"{REPO}:someone"]
    assert api.linear_calls == ["DYN-1234"]


@pytest.mark.parametrize(
    ("status", "permission", "expected"),
    [(200, "write", True), (200, "read", False), (0, "write", False)],
)
def test_repository_permission_check_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    permission: str,
    expected: bool,
) -> None:
    def fake_http_json(url: str, headers: dict[str, str]) -> tuple[int, dict]:
        assert (
            url
            == f"https://api.github.com/repos/{REPO}/collaborators/someone/permission"
        )
        assert headers["Authorization"] == "Bearer gh-token"
        return status, {"permission": permission}

    monkeypatch.setattr(pr_issue_link, "http_json", fake_http_json)
    assert (
        pr_issue_link.has_repo_write_permission(REPO, "someone", "gh-token") is expected
    )


def test_org_author_on_a_fork_still_verifies_linear_identifiers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(linear={"DYN-1234": (True, True)})
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="Closes DYN-1234",
        PR_HEAD_REPO="contributor/dynamo",
        PR_AUTHOR_ASSOCIATION="MEMBER",
    )
    assert code == 0
    assert api.linear_calls == ["DYN-1234"]


def test_invisible_cross_repo_reference_is_reported_not_passed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(repos={"ai-dynamo/private-thing": (False, True)})
    code, api = run(monkeypatch, api, PR_BODY="Part of ai-dynamo/private-thing#7")
    assert code == 1
    out = capsys.readouterr().out
    assert "ai-dynamo/private-thing#7" in out
    assert "cannot see" in out


def test_missing_link_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run(monkeypatch)
    assert code == 1
    assert "### PR issue link: missing" in capsys.readouterr().out


def test_summary_is_appended_to_the_step_summary_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = tmp_path / "summary.md"
    api = FakeApi(github={f"{REPO}#123": (True, True)})
    monkeypatch.setattr(pr_issue_link, "verify_github_issue", api.verify_github_issue)
    monkeypatch.setattr(pr_issue_link, "repo_visible", api.repo_visible)
    monkeypatch.setattr(pr_issue_link, "verify_linear_issue", api.verify_linear_issue)
    for key, value in {**ENV_DEFAULTS, "PR_BODY": "Fixes #123"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert pr_issue_link.main() == 0
    assert "GitHub issue #123" in summary.read_text()


# ------------------------------------------------------------------
# The paths that decline to verify
# ------------------------------------------------------------------


@pytest.mark.parametrize("count", [10, 11])
def test_invisible_cross_repo_references_fail_on_both_sides_of_the_bound(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """Declining to look is a decision, so the bound must not rescue it.

    An invented repository name answers 404 on both the issue and the
    repository, which lands the reference in `invisible_repo_refs`. Nothing has
    to exist for a body to carry eleven of them.
    """
    api = FakeApi(repos={f"ai-dynamo/absent-{n}": (False, True) for n in range(count)})
    body = " ".join(f"ai-dynamo/absent-{n}#7" for n in range(count))
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 1
    assert len(api.repo_calls) == min(count, pr_issue_link.MAX_CANDIDATES)


def test_invisible_cross_repo_overflow_with_a_repository_outage_fails_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The repository lookup failing is an outage, and outages still pass."""
    api = FakeApi(repos={f"ai-dynamo/absent-{n}": (False, False) for n in range(11)})
    body = " ".join(f"ai-dynamo/absent-{n}#7" for n in range(11))
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 0


@pytest.mark.parametrize("count", [10, 11])
def test_fork_linear_identifiers_fail_on_both_sides_of_the_bound(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """A fork's Linear identifiers are never looked up, so they never pass.

    The fork gate skips verification before any request, so without marking
    the candidate decided the bound turns these into a pass having made no API
    call at all.
    """
    body = " ".join(f"AAA-{n}" for n in range(1, count + 1))
    code, api = run(
        monkeypatch,
        PR_BODY=body,
        PR_HEAD_REPO="contributor/dynamo",
        PR_AUTHOR_ASSOCIATION="CONTRIBUTOR",
    )
    assert code == 1
    assert api.linear_calls == []


def test_fork_linear_overflow_does_not_mask_a_github_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fork PR with a real GitHub outage still fails open."""
    api = FakeApi(default_github=(False, False))
    body = " ".join(f"AAA-{n}" for n in range(1, 12)) + "\n\nFixes #5"
    code, api = run(
        monkeypatch,
        api,
        PR_BODY=body,
        PR_HEAD_REPO="contributor/dynamo",
        PR_AUTHOR_ASSOCIATION="CONTRIBUTOR",
    )
    assert code == 0


# ------------------------------------------------------------------
# Which pull requests the check runs on at all
# ------------------------------------------------------------------


def _workflow_triggers(workflow: str) -> set[str]:
    """Return the event names under `on:` in a workflow file."""
    data = yaml.safe_load(workflow)
    assert isinstance(data, dict), "the workflow is not a YAML mapping"
    triggers = data.get("on") if "on" in data else data.get(True)
    if isinstance(triggers, str):
        result = {triggers}
    elif isinstance(triggers, list):
        result = {str(event) for event in triggers}
    elif isinstance(triggers, dict):
        result = {str(event) for event in triggers}
    else:
        result = set()
    assert result, "the workflow has no `on:` triggers"
    return result


def _workflow_job_names(workflow: str) -> set[str]:
    """Return the explicit `name:` values of jobs in a workflow file."""
    data = yaml.safe_load(workflow)
    assert isinstance(data, dict), "the workflow is not a YAML mapping"
    return {
        str(job.get("name"))
        for job in (data.get("jobs") or {}).values()
        if isinstance(job, dict) and job.get("name") is not None
    }


def test_the_check_runs_only_against_main() -> None:
    """A branch cut for a release must not be subject to this check.

    It takes cherry-picks, and a cherry-pick cites the original pull request
    rather than an issue. The issue link belongs on that original change,
    which was already checked on its way into `main`. Nothing in the
    script enforces this: the base-branch filter on the trigger is the whole
    mechanism, and dropping it would put a red check on every cherry-pick.
    """
    workflow = (Path(__file__).parent / "pr-issue-link.yml").read_text()
    block = re.search(r"\n  pull_request_target:\n((?:    [^\n]*\n|\n)*)", workflow)
    assert block, "the workflow does not trigger on pull_request_target"
    assert "branches: [main]" in block.group(1)


def test_the_workflow_cancels_stale_runs_per_pr() -> None:
    """Rapid edits must cancel older in-flight runs for the same PR."""
    data = yaml.safe_load((Path(__file__).parent / "pr-issue-link.yml").read_text())
    concurrency = data.get("concurrency")
    assert isinstance(concurrency, dict)
    assert concurrency.get("cancel-in-progress") is True
    assert "github.event.pull_request.number" in str(concurrency.get("group", ""))


def test_the_workflow_triggers_only_on_pull_request_target() -> None:
    """Only `pr-issue-link.yml` may define `Require an issue link`, on `pull_request_target` only.

    Every trigger in the same workflow file creates a check run for every job
    in that file. A non-`pull_request_target` event (such as `create` or
    `pull_request`) evaluates `check-issue-link` as `skipped`, and GitHub
    treats `skipped` as passing for required status checks, which masks a
    prior failure on the same head commit. Any second workflow emitting the
    same check name would do the same.
    """
    workflows = Path(__file__).parent
    check_workflow = (workflows / "pr-issue-link.yml").read_text()
    assert _workflow_triggers(check_workflow) == {"pull_request_target"}

    tests_workflow = (workflows / "pr-issue-link-tests.yml").read_text()
    assert _workflow_triggers(tests_workflow) == {"pull_request"}

    files = sorted(workflows.glob("*.yml")) + sorted(workflows.glob("*.yaml"))
    definers = [
        path.name
        for path in files
        if "Require an issue link" in _workflow_job_names(path.read_text())
    ]
    assert definers == ["pr-issue-link.yml"]


# ------------------------------------------------------------------
# Proposal umbrellas
# ------------------------------------------------------------------

DEP = f"{REPO}#14897"


def test_a_proposal_alone_does_not_satisfy_the_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A DEP is a real issue, and on its own it is not a linked unit of work."""
    api = FakeApi(github={DEP: (True, True)}, deps={DEP})
    code, api = run(monkeypatch, api, PR_BODY="Part of #14897")
    assert code == 1
    out = capsys.readouterr().out
    assert "proposal only" in out
    assert "#14897" in out


def test_a_work_issue_alongside_a_proposal_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(github={DEP: (True, True), f"{REPO}#123": (True, True)}, deps={DEP})
    code, api = run(monkeypatch, api, PR_BODY="Closes #123\n\nPart of #14897")
    assert code == 0
    assert "proposal only" not in capsys.readouterr().out


def test_a_proposal_does_not_stop_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """The proposal is checked first, and the work issue behind it still passes.

    The work issue carries no keyword here, so it sorts behind the proposal
    and the loop has to continue past a decided candidate to reach it.
    """
    dep = f"{REPO}#5"
    api = FakeApi(github={dep: (True, True), f"{REPO}#900": (True, True)}, deps={dep})
    code, api = run(monkeypatch, api, PR_BODY="Part of #5, see also #900")
    assert code == 0
    assert api.github_calls == [dep, f"{REPO}#900"]


def test_proposals_past_the_bound_are_not_rescued_by_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proposal is a decided candidate, so the bound must not pass it."""
    keys = {f"{REPO}#{n}": (True, True) for n in range(101, 112)}
    api = FakeApi(github=keys, deps=set(keys))
    body = " ".join(f"#{n}" for n in range(101, 112))
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 1


def test_a_proposal_with_an_outage_fails_open_and_still_names_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(github={DEP: (True, True), f"{REPO}#7": (False, False)}, deps={DEP})
    code, api = run(monkeypatch, api, PR_BODY="Part of #14897 and Fixes #7")
    assert code == 0
    out = capsys.readouterr().out
    assert "#14897 is a Dynamo Enhancement Proposal" in out


def test_a_closing_reference_is_checked_before_a_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Closes` says unit of work; `Part of` says umbrella. Rank accordingly."""
    dep = f"{REPO}#5"
    api = FakeApi(github={dep: (True, True), f"{REPO}#900": (True, True)}, deps={dep})
    code, api = run(monkeypatch, api, PR_BODY="Part of #5 and Closes #900")
    assert code == 0
    assert api.github_calls == [f"{REPO}#900"]


def test_ten_proposals_do_not_hide_the_work_issue_behind_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decided candidate spends a lookup, so ten of them could bury the work.

    Without closing-first ordering the work issue falls outside the budget and
    a correctly linked pull request is reported as proposal only.
    """
    deps = {f"{REPO}#{n}": (True, True) for n in range(1, 11)}
    api = FakeApi(github={**deps, f"{REPO}#900": (True, True)}, deps=set(deps))
    body = " ".join(f"Part of #{n}" for n in range(1, 11)) + "\n\nCloses #900"
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 0
    assert api.github_calls == [f"{REPO}#900"]


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (11, "1 further reference went unchecked"),
        (13, "3 further references went unchecked"),
    ],
)
def test_the_failure_says_when_candidates_went_unchecked(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    count: int,
    expected: str,
) -> None:
    """Closing-form proposals exhaust the budget and the rest go unlooked-at.

    Both halves of the sentence are pinned. The subject agreed in number from
    the start and the pronoun did not, which is the shape of fault that came
    back once already because nothing held it.
    """
    keys = {f"{REPO}#{n}": (True, True) for n in range(101, 101 + count)}
    api = FakeApi(github=keys, deps=set(keys))
    body = " ".join(f"Closes #{n}" for n in range(101, 101 + count))
    code, api = run(monkeypatch, api, PR_BODY=body)
    assert code == 1
    out = capsys.readouterr().out
    assert expected in out
    assert "before reaching the rest." in out
    assert "are Dynamo Enhancement Proposals" in out


def test_linear_issue_with_no_project_warns_and_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(linear={"DYN-42": (True, True)}, projects={"DYN-42": (False, True)})
    code, _ = run(monkeypatch, api, PR_BODY="Closes DYN-42")

    out = capsys.readouterr().out
    assert code == 0
    assert "::warning title=Linear issue has no project::DYN-42" in out
    assert "does not block the merge" in out


def test_linear_issue_in_a_project_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(linear={"DYN-42": (True, True)})
    code, _ = run(monkeypatch, api, PR_BODY="Closes DYN-42")

    assert code == 0
    assert "::warning" not in capsys.readouterr().out


def test_project_lookup_outage_stays_silent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = FakeApi(linear={"DYN-42": (True, True)}, projects={"DYN-42": (False, False)})
    code, _ = run(monkeypatch, api, PR_BODY="Closes DYN-42")

    assert code == 0
    assert "::warning" not in capsys.readouterr().out


def test_github_issue_link_skips_the_project_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi(github={f"{REPO}#7": (True, True)})
    code, api = run(monkeypatch, api, PR_BODY="Fixes #7")

    assert code == 0
    assert api.project_calls == []


# ------------------------------------------------------------------
# Linear OAuth2 client credentials
# ------------------------------------------------------------------


def test_fetch_linear_token_exchanges_client_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[urllib.request.Request] = []

    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"access_token": "tok-123"}).encode()

    def fake_urlopen(req: urllib.request.Request, timeout: int = 20) -> FakeResponse:
        seen.append(req)
        assert timeout == 20
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert pr_issue_link.fetch_linear_token("cid", "csec") == "tok-123"
    assert len(seen) == 1
    req = seen[0]
    assert req.full_url == "https://api.linear.app/oauth/token"
    assert req.get_header("Content-type") == "application/x-www-form-urlencoded"
    assert isinstance(req.data, bytes)
    assert urllib.parse.parse_qs(req.data.decode()) == {
        "grant_type": ["client_credentials"],
        "client_id": ["cid"],
        "client_secret": ["csec"],
        "scope": ["read"],
    }


@pytest.mark.parametrize(
    "outcome",
    [
        urllib.error.URLError("offline"),
        http.client.IncompleteRead(b"partial"),
        urllib.error.HTTPError(
            "https://api.linear.app/oauth/token", 401, "Unauthorized", {}, io.BytesIO()
        ),
        b"not json",
        b'{"access_token": 123}',
        b"{}",
    ],
)
def test_fetch_linear_token_returns_empty_on_error(
    monkeypatch: pytest.MonkeyPatch, outcome: Exception | bytes
) -> None:
    class FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return self.payload

    def fake_urlopen(req: urllib.request.Request, timeout: int = 20) -> FakeResponse:
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert pr_issue_link.fetch_linear_token("cid", "csec") == ""


def test_resolve_linear_auth_prefers_oauth_and_falls_back_to_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pr_issue_link, "fetch_linear_token", lambda *_: "oauth-tok")
    assert (
        pr_issue_link.resolve_linear_auth("cid", "csec", "lin_api_key")
        == "Bearer oauth-tok"
    )

    # Failed OAuth exchange falls back to api_key when set, or "" when unset.
    monkeypatch.setattr(pr_issue_link, "fetch_linear_token", lambda *_: "")
    assert (
        pr_issue_link.resolve_linear_auth("cid", "csec", "lin_api_key") == "lin_api_key"
    )
    assert pr_issue_link.resolve_linear_auth("cid", "csec", "") == ""
    assert pr_issue_link.resolve_linear_auth("", "", "lin_api_key") == "lin_api_key"
    assert pr_issue_link.resolve_linear_auth("", "", "") == ""


def test_main_fetches_oauth_token_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    token_calls: list[tuple[str, str]] = []

    def fake_fetch(client_id: str, client_secret: str) -> str:
        token_calls.append((client_id, client_secret))
        return "oauth-tok"

    monkeypatch.setattr(pr_issue_link, "fetch_linear_token", fake_fetch)

    # GitHub issue already verified -> no OAuth token exchange.
    api = FakeApi(github={f"{REPO}#7": (True, True)})
    code, _ = run(
        monkeypatch,
        api,
        PR_BODY="Fixes #7, refs DYN-1",
        LINEAR_CLIENT_ID="cid",
        LINEAR_CLIENT_SECRET="csec",
    )
    assert code == 0
    assert token_calls == []

    # Untrusted fork PR -> no OAuth token exchange.
    api = FakeApi(write_access=False)
    code, _ = run(
        monkeypatch,
        api,
        PR_BODY="Closes DYN-1",
        PR_HEAD_REPO="someone/dynamo",
        PR_AUTHOR_ASSOCIATION="NONE",
        LINEAR_CLIENT_ID="cid",
        LINEAR_CLIENT_SECRET="csec",
    )
    assert code == 1
    assert token_calls == []

    # Trusted PR with multiple Linear candidates -> single OAuth exchange.
    api = FakeApi(linear={"DYN-1": (False, True), "DYN-2": (True, True)})
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="refs DYN-1 and DYN-2",
        LINEAR_CLIENT_ID="cid",
        LINEAR_CLIENT_SECRET="csec",
    )
    assert code == 0
    assert token_calls == [("cid", "csec")]
    assert api.linear_auth_headers == [
        "Bearer oauth-tok",
        "linear-key",
        "Bearer oauth-tok",
    ]


def test_main_falls_back_to_api_key_on_oauth_failure_and_private_team(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # (a) OAuth token exchange fails -> warns and falls back to LINEAR_API_KEY.
    monkeypatch.setattr(pr_issue_link, "fetch_linear_token", lambda *_: "")
    api = FakeApi(linear={"DYN-42": (True, True)})
    code, api = run(
        monkeypatch,
        api,
        PR_BODY="Closes DYN-42",
        LINEAR_CLIENT_ID="cid",
        LINEAR_CLIENT_SECRET="csec",
        LINEAR_API_KEY="lin_api_key",
    )
    assert code == 0
    assert "::warning::Linear OAuth2 token exchange failed;" in capsys.readouterr().out
    assert api.linear_auth_headers == ["lin_api_key"]
    assert api.project_auth_headers == ["lin_api_key"]

    # (b) OAuth succeeds, but private-team issue is not visible to OAuth app ->
    # retries with LINEAR_API_KEY and passes LINEAR_API_KEY to project_warning.
    monkeypatch.setattr(pr_issue_link, "fetch_linear_token", lambda *_: "oauth-tok")
    verify_calls: list[tuple[str, str]] = []
    project_calls: list[tuple[str, str]] = []

    def fake_verify(identifier: str, auth_header: str) -> tuple[bool, bool]:
        verify_calls.append((identifier, auth_header))
        if auth_header == "Bearer oauth-tok":
            return False, True
        return auth_header == "lin_api_key", True

    def fake_has_project(identifier: str, auth_header: str) -> tuple[bool, bool]:
        project_calls.append((identifier, auth_header))
        return True, True

    api = FakeApi()
    monkeypatch.setattr(pr_issue_link, "verify_github_issue", api.verify_github_issue)
    monkeypatch.setattr(pr_issue_link, "repo_visible", api.repo_visible)
    monkeypatch.setattr(pr_issue_link, "verify_linear_issue", fake_verify)
    monkeypatch.setattr(pr_issue_link, "linear_issue_has_project", fake_has_project)
    monkeypatch.setattr(
        pr_issue_link, "has_repo_write_permission", api.has_repo_write_permission
    )
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    for key, value in {
        **ENV_DEFAULTS,
        "PR_BODY": "Closes PRIV-9",
        "LINEAR_CLIENT_ID": "cid",
        "LINEAR_CLIENT_SECRET": "csec",
        "LINEAR_API_KEY": "lin_api_key",
    }.items():
        monkeypatch.setenv(key, value)

    assert pr_issue_link.main() == 0
    assert verify_calls == [
        ("PRIV-9", "Bearer oauth-tok"),
        ("PRIV-9", "lin_api_key"),
    ]
    assert project_calls == [("PRIV-9", "lin_api_key")]


def test_revoked_legacy_api_key_fallback_does_not_mask_oauth_not_found(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pr_issue_link, "fetch_linear_token", lambda *_: "oauth-tok")
    seen_auth: list[str] = []

    def fake_http_json(
        url: str, payload: dict | None = None, headers: dict | None = None
    ) -> tuple[int, dict]:
        assert url == "https://api.linear.app/graphql"
        auth = (headers or {}).get("Authorization", "")
        seen_auth.append(auth)
        if auth == "Bearer oauth-tok":
            return (
                200,
                {
                    "data": {"issue": None},
                    "errors": [{"extensions": {"code": "INPUT_ERROR"}}],
                },
            )
        assert auth == "lin_revoked_key"
        return 401, {"errors": [{"message": "Authentication required"}]}

    monkeypatch.setattr(pr_issue_link, "http_json", fake_http_json)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    for key, value in {
        **ENV_DEFAULTS,
        "PR_BODY": "Closes DYN-999999",
        "LINEAR_CLIENT_ID": "cid",
        "LINEAR_CLIENT_SECRET": "csec",
        "LINEAR_API_KEY": "lin_revoked_key",
    }.items():
        monkeypatch.setenv(key, value)

    assert pr_issue_link.main() == 1
    out = capsys.readouterr().out
    assert (
        "::warning::LINEAR_API_KEY fallback lookup failed; "
        "keeping OAuth not-found result."
    ) in out
    assert "### PR issue link: missing" in out
    assert "present but unverified" not in out
    assert seen_auth == ["Bearer oauth-tok", "lin_revoked_key"]
