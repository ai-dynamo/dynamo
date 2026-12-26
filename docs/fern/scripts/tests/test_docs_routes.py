# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for docs.yml version ordering, Compatibility visibility, and redirect routing."""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from docs_versions import (
    DocsVersionsError,
    ensure_compatibility_visibility,
    fix_compatibility_file,
    insert_release_version,
    redirect_collisions_for_nav,
    sort_versions_list,
    unversioned_redirect_collisions,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
]

FERN = Path(__file__).resolve().parents[2]
REPO_ROOT = FERN.parents[1]
DOCS_YML = FERN / "docs.yml"
INDEX_YML = FERN / "index.yml"


def _release(name: str, slug: bool = True) -> dict:
    entry = {"display-name": name, "path": f"./versions/{name}.yml"}
    if slug:
        entry["slug"] = name
    entry["availability"] = "stable"
    return entry


def _versions(*names: str, latest: str = "v1.8.0") -> list[dict]:
    return [
        {
            "display-name": f"Latest ({latest})",
            "path": f"./versions/{latest}.yml",
            "slug": "latest",
            "availability": "stable",
        },
        {
            "display-name": "dev",
            "path": "./versions/dev.yml",
            "slug": "dev",
            "availability": "beta",
        },
        *(_release(n) for n in names),
    ]


def _names(versions: list[dict]) -> list[str]:
    return [v["display-name"] for v in versions]


# ------------------------------------------------------------- sort_versions_list


def test_sort_repairs_maintenance_tag_above_newer_release() -> None:
    versions = _versions("v1.8.0", "v1.7.1", "v1.6.2", "v1.7.0", "v1.6.1")
    assert _names(sort_versions_list(versions)) == [
        "Latest (v1.8.0)",
        "dev",
        "v1.8.0",
        "v1.7.1",
        "v1.7.0",
        "v1.6.2",
        "v1.6.1",
    ]


def test_sort_compares_numerically_not_lexically() -> None:
    versions = _versions("v1.9.0", "v0.9.1", "v1.10.0", "v1.8.0")
    assert _names(sort_versions_list(versions))[2:] == [
        "v1.10.0",
        "v1.9.0",
        "v1.8.0",
        "v0.9.1",
    ]


def test_sort_preserves_entries_verbatim_including_absent_slugs() -> None:
    legacy = [
        _release(n, slug=False)
        for n in ("v0.7.0", "v0.9.1", "v0.8.1", "v0.7.1", "v0.9.0", "v0.8.0")
    ]
    versions = _versions("v1.0.0") + legacy
    original = copy.deepcopy(versions)
    result = sort_versions_list(versions)
    assert versions == original
    assert _names(result)[2:] == [
        "v1.0.0",
        "v0.9.1",
        "v0.9.0",
        "v0.8.1",
        "v0.8.0",
        "v0.7.1",
        "v0.7.0",
    ]
    for entry in result[3:]:
        assert "slug" not in entry
    assert len(result) == len(original)
    assert all(entry in original for entry in result)


@pytest.mark.parametrize(
    "versions",
    [
        _versions("v1.8.0")[1:],  # no Latest
        [_versions("v1.8.0")[0], *_versions("v1.8.0")[2:]],  # no dev
        _versions("v1.8.0") + [_versions("v1.8.0")[1]],  # two dev
        _versions("v1.8.0") + [_versions("v1.7.0")[0]],  # two Latest
        _versions("v1.8.0", "v1.8.0"),  # duplicate release
        _versions("v1.8.0", "v1.7.1.post1"),  # non-semver
        _versions("v1.8.0", "nightly"),  # non-semver
    ],
)
def test_sort_fails_closed(versions: list[dict]) -> None:
    with pytest.raises(DocsVersionsError):
        sort_versions_list(versions)


# --------------------------------------------------------- insert_release_version


def test_insert_newer_tag_goes_first_and_advances_latest() -> None:
    result = insert_release_version(_versions("v1.8.0", "v1.7.1"), "v9.9.9")
    assert _names(result) == ["Latest (v9.9.9)", "dev", "v9.9.9", "v1.8.0", "v1.7.1"]
    assert result[0]["path"] == "./versions/v9.9.9.yml"
    assert result[0]["slug"] == "latest"
    assert result[2] == _release("v9.9.9")


def test_insert_maintenance_tag_keeps_latest() -> None:
    versions = _versions("v1.8.0", "v1.7.1", "v1.7.0")
    result = insert_release_version(versions, "v1.7.2")
    assert _names(result) == [
        "Latest (v1.8.0)",
        "dev",
        "v1.8.0",
        "v1.7.2",
        "v1.7.1",
        "v1.7.0",
    ]
    assert result[0] == versions[0]


@pytest.mark.parametrize("tag", ["v1.8.0", "v1.7.1"])
def test_insert_existing_tag_is_idempotent(tag: str) -> None:
    versions = _versions("v1.8.0", "v1.7.1")
    once = insert_release_version(versions, tag)
    assert once == versions
    assert insert_release_version(once, tag) == once


def test_insert_existing_tag_still_repairs_order() -> None:
    result = insert_release_version(_versions("v1.8.0", "v1.6.2", "v1.7.0"), "v1.7.0")
    assert _names(result)[2:] == ["v1.8.0", "v1.7.0", "v1.6.2"]


def test_insert_rejects_non_semver_tag() -> None:
    with pytest.raises(DocsVersionsError):
        insert_release_version(_versions("v1.8.0"), "v1.8")


# ------------------------------------------------ ensure_compatibility_visibility

PRE_RESTRUCTURE = """\
navigation:
  - tab: kubernetes-guide
    layout:
      - section: Getting Started
        contents:
          - page: Quickstart
            path: ../pages-v1.7.1/kubernetes/getting-started/quickstart.mdx
          - link: Compatibility
            href: /dynamo/v1.7.1/reference/compatibility
            target: _blank
  - tab: reference
    layout:
      # Comment that must survive the edit.
      - page: Compatibility
        path: ../pages-dev/reference/general/compatibility.mdx
        hidden: true
      - section: Releases
        icon: tag
        contents:
          - page: Releases
            path: ../pages-dev/reference/general/releases.mdx
"""

POST_RESTRUCTURE = """\
navigation:
  - tab: deployment
    layout:
      - section: Kubernetes
        contents:
          - page: Compatibility
            icon: shield-halved
            path: ../pages-v9.9.9/reference/general/compatibility.mdx
  - tab: reference
    layout:
      - page: Compatibility
        path: ../pages-dev/reference/general/compatibility.mdx
        hidden: true
"""


def _reference_compat(doc: dict) -> dict:
    tab = next(t for t in doc["navigation"] if t["tab"] == "reference")
    return tab["layout"][0]


def test_pre_restructure_nav_unhides_reference_compatibility() -> None:
    doc = yaml.safe_load(PRE_RESTRUCTURE)
    assert ensure_compatibility_visibility(doc) is True
    assert _reference_compat(doc) == {
        "page": "Compatibility",
        "path": "../pages-dev/reference/general/compatibility.mdx",
        "icon": "shield-halved",
        "slug": "compatibility",
    }
    assert ensure_compatibility_visibility(doc) is False


def test_post_restructure_nav_keeps_reference_compatibility_hidden() -> None:
    doc = yaml.safe_load(POST_RESTRUCTURE)
    before = copy.deepcopy(doc)
    assert ensure_compatibility_visibility(doc) is False
    assert doc == before
    assert _reference_compat(doc)["hidden"] is True


def test_nav_without_reference_compatibility_is_untouched() -> None:
    doc = {"navigation": [{"tab": "docs", "layout": [{"page": "A", "path": "a.mdx"}]}]}
    assert ensure_compatibility_visibility(doc) is False


@pytest.mark.skipif(shutil.which("yq") is None, reason="yq not on PATH")
def test_fix_compatibility_file_is_a_minimal_in_place_edit(tmp_path: Path) -> None:
    nav = tmp_path / "v1.7.1.yml"
    nav.write_text(PRE_RESTRUCTURE, encoding="utf-8")
    assert fix_compatibility_file(nav) is True
    new_text = nav.read_text(encoding="utf-8")
    assert "# Comment that must survive the edit." in new_text
    expected = PRE_RESTRUCTURE.replace(
        "        hidden: true\n",
        "        icon: shield-halved\n        slug: compatibility\n",
    )
    assert new_text == expected
    assert fix_compatibility_file(nav) is False
    assert nav.read_text(encoding="utf-8") == expected
    post = tmp_path / "v9.9.9.yml"
    post.write_text(POST_RESTRUCTURE, encoding="utf-8")
    assert fix_compatibility_file(post) is False
    assert post.read_text(encoding="utf-8") == POST_RESTRUCTURE
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v1.7.1.yml", "v9.9.9.yml"]


# --------------------------------------------------------------------- redirects

REMOVED_SOURCES = ["/dynamo/digest", "/dynamo/digest/:slug*", "/dynamo/recipes/:slug*"]
RETARGETED = {
    "/dynamo/latest/blog": "/dynamo/latest/digest",
    "/dynamo/latest/blog/:slug*": "/dynamo/latest/digest/:slug*",
    "/dynamo/blog": "/dynamo/digest",
    "/dynamo/blog/:slug*": "/dynamo/digest/:slug*",
    "/dynamo/recipes": "/dynamo/recipes/browse",
    "/dynamo/connect": "/dynamo/community",
    "/dynamo/connect/:slug*": "/dynamo/community/:slug*",
}


@pytest.fixture(scope="module")
def redirects() -> list[dict]:
    return yaml.safe_load(DOCS_YML.read_text(encoding="utf-8"))["redirects"]


def test_colliding_latest_redirects_are_removed(redirects: list[dict]) -> None:
    sources = {r["source"] for r in redirects}
    for source in REMOVED_SOURCES:
        assert source not in sources


def test_retargeted_redirects_stay_on_latest(redirects: list[dict]) -> None:
    by_source: dict[str, list[str]] = {}
    for rule in redirects:
        by_source.setdefault(rule["source"], []).append(rule["destination"])
    for source, destination in RETARGETED.items():
        assert by_source.get(source) == [destination], source


def test_redirect_sources_are_unique(redirects: list[dict]) -> None:
    seen: set[str] = set()
    duplicates = []
    for rule in redirects:
        if rule["source"] in seen:
            duplicates.append(rule["source"])
        seen.add(rule["source"])
    assert duplicates == []


def test_collision_check_flags_dev_hijacking_rules() -> None:
    live = {
        "digest/agentic-inference",
        "recipes/ax-k2",
        "community",
        "kubernetes/quickstart",
    }
    redirects = [
        {"source": "/dynamo/digest/:slug*", "destination": "/dynamo/dev/digest/:slug*"},
        {
            "source": "/dynamo/recipes/:slug*",
            "destination": "/dynamo/dev/recipes/:slug*",
        },
        {"source": "/dynamo/community", "destination": "/dynamo/dev/community"},
        {"source": "/dynamo/recipes", "destination": "/dynamo/recipes/browse"},
        {"source": "/dynamo/blog/:slug*", "destination": "/dynamo/digest/:slug*"},
        {"source": "/dynamo/dev/digest/:slug*", "destination": "/dynamo/dev/x"},
        {"source": "/dynamo/v1.8.0/community", "destination": "/dynamo/v1.8.0/x"},
        {"source": "/dynamo/zh-CN/community", "destination": "/dynamo/zh-CN/x"},
    ]
    assert unversioned_redirect_collisions(redirects, live, locales=("zh-CN",)) == [
        "/dynamo/digest/:slug*",
        "/dynamo/recipes/:slug*",
        "/dynamo/community",
    ]


@pytest.mark.parametrize(
    "source", ["/dynamo/deployment/compatibility", "/dynamo/reference/compatibility"]
)
def test_collision_check_sees_every_route_of_a_reused_file(
    tmp_path: Path, source: str
) -> None:
    nav = {
        "navigation": [
            {
                "section": "Deployment",
                "contents": [{"page": "Compatibility", "path": "compat.mdx"}],
            },
            {
                "section": "Reference",
                "contents": [
                    {"page": "Compatibility", "path": "compat.mdx", "hidden": True}
                ],
            },
        ]
    }
    nav_yml = tmp_path / "index.yml"
    nav_yml.write_text(yaml.safe_dump(nav), encoding="utf-8")
    docs_yml = tmp_path / "docs.yml"
    docs_yml.write_text(
        yaml.safe_dump({"redirects": [{"source": source, "destination": "/dynamo/x"}]}),
        encoding="utf-8",
    )
    assert redirect_collisions_for_nav(docs_yml, nav_yml) == [source]


def test_collision_check_flags_root_wildcard() -> None:
    redirects = [
        {"source": "/dynamo/:slug*", "destination": "/dynamo/dev/:slug*"},
        {"source": "/dynamo/dev/:slug*", "destination": "/dynamo/dev/x"},
    ]
    assert unversioned_redirect_collisions(redirects, {"community"}) == [
        "/dynamo/:slug*"
    ]
    assert unversioned_redirect_collisions(redirects, set()) == []


@pytest.mark.parametrize("source", ["/dynamo", "/dynamo/"])
def test_collision_check_flags_root_redirect_over_root_page(source: str) -> None:
    redirects = [{"source": source, "destination": "/dynamo/dev/"}]
    assert unversioned_redirect_collisions(redirects, {"", "community"}) == [source]
    assert unversioned_redirect_collisions(redirects, {"community"}) == []


def test_no_unversioned_redirect_shadows_a_live_source_route() -> None:
    assert redirect_collisions_for_nav(DOCS_YML, INDEX_YML) == []


def _docs_website_ref() -> str | None:
    ref = os.environ.get("DOCS_WEBSITE_REF") or "origin/docs-website"
    probe = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "rev-parse",
            "--verify",
            "--quiet",
            f"{ref}^{{commit}}",
        ],
        capture_output=True,
        check=False,
        timeout=15,
    )
    if probe.returncode == 0:
        return ref
    if os.environ.get("DOCS_WEBSITE_REF"):
        pytest.fail(f"DOCS_WEBSITE_REF={ref} does not resolve")
    return None


def test_no_unversioned_redirect_shadows_a_published_latest_route(
    tmp_path: Path,
) -> None:
    ref = _docs_website_ref()
    if ref is None:
        pytest.skip("docs-website branch not available (set DOCS_WEBSITE_REF)")
    published = yaml.safe_load(_git_show(ref, "fern/docs.yml"))
    latest = published["versions"][0]
    assert latest["display-name"].startswith("Latest"), latest
    nav_path = "fern/" + latest["path"].removeprefix("./")
    nav_file = tmp_path / Path(nav_path).name
    nav_file.write_text(_git_show(ref, nav_path), encoding="utf-8")
    assert redirect_collisions_for_nav(DOCS_YML, nav_file) == []


def _git_show(ref: str, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{ref}:{path}"],
        capture_output=True,
        check=True,
        text=True,
        timeout=15,
    ).stdout
