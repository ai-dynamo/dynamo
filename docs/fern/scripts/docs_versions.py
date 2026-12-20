#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Release-managed version list and shared-Reference nav fixes for docs-website.

The fern-docs.yml sync and release-version jobs compose docs-website from the
source tree. Three of their steps need more than a yq one-liner, so they live
here as pure functions (unit-tested in tests/test_docs_routes.py) behind a
small CLI:

``sort-versions <docs.yml>``
    Keep ``Latest (vX.Y.Z)`` first and ``dev`` second, then order every
    release by descending semver. A release cut out of order (a v1.6.2
    maintenance tag after v1.7.0) otherwise lands above newer releases.

``insert-release <docs.yml> <tag>``
    Add a release entry, keep the list sorted, and advance ``Latest`` only
    when the tag is at least the current Latest. A maintenance tag on an
    older line must never downgrade the default version.

``check-redirects <docs.yml> <nav.yml>``
    Fail when an unversioned redirect shadows a live page of the given
    (default-version) nav, e.g. ``/dynamo/digest/:slug*`` sent to dev.

``fix-compatibility-visibility <version.yml>``
    The shared Reference nav carries a hidden Compatibility page because the
    current source exposes Compatibility under Deployment. Releases cut before
    that restructure link to /reference/compatibility instead, so their
    Reference copy must stay visible.

Edits are applied to the YAML text in place, so comments and layout survive,
and every write is re-parsed and compared with the intended document before
it is saved. Anything unexpected fails closed with a non-zero exit.
"""

from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path
from typing import Any

import yaml

SEMVER = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
LATEST = re.compile(r"^Latest \((v\d+\.\d+\.\d+)\)$")
DEV = "dev"
COMPAT_SUFFIX = "/compatibility.mdx"
COMPAT_ICON = "shield-halved"
COMPAT_SLUG = "compatibility"


class DocsVersionsError(ValueError):
    """Raised when a docs.yml or version nav does not have the expected shape."""


def parse_semver(name: str) -> tuple[int, int, int]:
    """Parse ``vMAJOR.MINOR.PATCH`` into a comparable tuple; fail closed otherwise."""
    match = SEMVER.match(name)
    if not match:
        raise DocsVersionsError(
            f"version display-name {name!r} is not vMAJOR.MINOR.PATCH"
        )
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _display_name(entry: Any) -> str:
    if not isinstance(entry, dict) or not isinstance(entry.get("display-name"), str):
        raise DocsVersionsError(
            f"version entry without a string display-name: {entry!r}"
        )
    return entry["display-name"]


def _split_versions(versions: list[dict]) -> tuple[dict, dict, list[dict]]:
    """Return (latest, dev, releases); fail closed on missing or repeated sentinels."""
    if not isinstance(versions, list):
        raise DocsVersionsError("versions must be a list")
    latest = [v for v in versions if _display_name(v).startswith("Latest")]
    dev = [v for v in versions if _display_name(v) == DEV]
    if len(latest) != 1:
        raise DocsVersionsError(
            f"expected exactly one 'Latest (vX.Y.Z)' entry, found {len(latest)}"
        )
    if not LATEST.match(_display_name(latest[0])):
        raise DocsVersionsError(f"malformed Latest entry: {_display_name(latest[0])!r}")
    if len(dev) != 1:
        raise DocsVersionsError(f"expected exactly one 'dev' entry, found {len(dev)}")
    releases = [v for v in versions if v is not latest[0] and v is not dev[0]]
    seen: set[str] = set()
    for entry in releases:
        name = _display_name(entry)
        parse_semver(name)
        if name in seen:
            raise DocsVersionsError(f"duplicate version entry {name!r}")
        seen.add(name)
    return latest[0], dev[0], releases


def sort_versions_list(versions: list[dict]) -> list[dict]:
    """Return Latest, dev, then releases by descending semver; entries are unchanged."""
    latest, dev, releases = _split_versions(versions)
    ordered = sorted(
        releases, key=lambda v: parse_semver(_display_name(v)), reverse=True
    )
    return [latest, dev, *ordered]


def insert_release_version(versions: list[dict], tag: str) -> list[dict]:
    """Add ``tag`` (if absent), sort, and advance Latest only when ``tag`` is not older."""
    tag_key = parse_semver(tag)
    result = copy.deepcopy(versions)
    latest, _, releases = _split_versions(result)
    if not any(_display_name(v) == tag for v in releases):
        result.append(
            {
                "display-name": tag,
                "path": f"./versions/{tag}.yml",
                "slug": tag,
                "availability": "stable",
            }
        )
    current = LATEST.match(_display_name(latest))
    assert current is not None  # _split_versions validated the shape
    if tag_key >= parse_semver(current.group(1)):
        latest["display-name"] = f"Latest ({tag})"
        latest["path"] = f"./versions/{tag}.yml"
    return sort_versions_list(result)


def _walk_dicts(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_dicts(item)


def _is_compat_page(node: dict) -> bool:
    path = node.get("path")
    return isinstance(path, str) and path.endswith(COMPAT_SUFFIX) and "href" not in node


def _reference_compat_entries(nav_doc: dict) -> list[dict]:
    entries: list[dict] = []
    for tab in nav_doc.get("navigation") or []:
        if isinstance(tab, dict) and tab.get("tab") == "reference":
            entries.extend(n for n in _walk_dicts(tab) if _is_compat_page(n))
    return entries


def _has_visible_compat_outside_reference(nav_doc: dict) -> bool:
    for tab in nav_doc.get("navigation") or []:
        if not isinstance(tab, dict) or tab.get("tab") == "reference":
            continue
        for node in _walk_dicts(tab):
            if _is_compat_page(node) and node.get("hidden") is not True:
                return True
    return False


def ensure_compatibility_visibility(nav_doc: dict) -> bool:
    """Show Reference > Compatibility unless another tab already shows the page.

    Returns True when ``nav_doc`` was changed. Only page entries (``path``)
    count as showing the page; a ``link:``/``href:`` entry points at the
    Reference route and depends on it being visible.
    """
    entries = _reference_compat_entries(nav_doc)
    if not entries:
        return False
    changed = False
    if _has_visible_compat_outside_reference(nav_doc):
        for entry in entries:
            if entry.get("hidden") is not True:
                entry["hidden"] = True
                changed = True
        return changed
    for entry in entries:
        if "hidden" in entry:
            del entry["hidden"]
            changed = True
        if entry.get("icon") != COMPAT_ICON:
            entry["icon"] = COMPAT_ICON
            changed = True
        if entry.get("slug") != COMPAT_SLUG:
            entry["slug"] = COMPAT_SLUG
            changed = True
    return changed


# A first URL segment that selects a version rather than a page on Latest.
_VERSION_SEGMENT = re.compile(r"^(dev|latest|v\d+\.\d+\.\d+|v-\d+-\d+-\d+)$")


def unversioned_redirect_collisions(
    redirects: list[dict],
    live_slugs: list[str] | set[str],
    site_root: str = "/dynamo",
    locales: tuple[str, ...] = (),
) -> list[str]:
    """Return redirect sources that shadow a live route of the default version.

    Fern applies ``redirects`` before serving pages, so an unversioned source
    such as ``/dynamo/digest/:slug*`` hijacks every Latest digest page.
    ``live_slugs`` are the default version's page slugs relative to the site
    root (``resolve_translation_links.build_slug_map`` values). Sources whose
    first segment is a version (``dev``, ``latest``, ``vX.Y.Z``) or a locale
    are out of scope. A literal source collides when it equals a page slug; a
    parameterized source collides when any page lives under its literal prefix.
    """
    live = {s.strip("/") for s in live_slugs if s and s.strip("/")}
    hits: list[str] = []
    for rule in redirects or []:
        source = rule.get("source") if isinstance(rule, dict) else None
        if not isinstance(source, str) or not source.startswith(site_root + "/"):
            continue
        rest = source[len(site_root) + 1 :].strip("/")
        if not rest:
            continue
        first = rest.split("/", 1)[0]
        if first in locales or _VERSION_SEGMENT.match(first):
            continue
        segments = rest.split("/")
        literal: list[str] = []
        for segment in segments:
            if segment.startswith(":") or "*" in segment:
                break
            literal.append(segment)
        prefix = "/".join(literal)
        if len(literal) == len(segments):
            collides = prefix in live
        else:
            collides = any(s == prefix or s.startswith(prefix + "/") for s in live)
        if collides:
            hits.append(source)
    return hits


def redirect_collisions_for_nav(docs_yml: Path, nav_yml: Path) -> list[str]:
    """``unversioned_redirect_collisions`` for a docs.yml against one version nav."""
    from resolve_translation_links import build_slug_map  # sibling script

    docs = yaml.safe_load(docs_yml.read_text(encoding="utf-8")) or {}
    locales = tuple(
        t["lang"]
        for t in docs.get("translations") or []
        if isinstance(t, dict) and t.get("lang") and not t.get("default")
    )
    slugs = build_slug_map(nav_yml).values()
    return unversioned_redirect_collisions(
        docs.get("redirects") or [], set(slugs), locales=locales
    )


# ---------------------------------------------------------------- text editing

_KEY_LINE = re.compile(
    r"^(?P<indent>\s*)(?P<dash>- )?(?P<key>[A-Za-z0-9_-]+):(?P<rest>.*)$"
)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_content(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _scalar(value: Any) -> str:
    text = yaml.safe_dump(value, default_flow_style=True, width=10**6).strip()
    if text.endswith("\n..."):
        text = text[: -len("\n...")]
    elif text.endswith("..."):
        text = text[: -len("...")].rstrip()
    return text


def _verify(text: str, expected: Any, label: str) -> None:
    if yaml.safe_load(text) != expected:
        raise DocsVersionsError(
            f"{label}: in-place edit did not produce the expected document"
        )


def replace_top_level_block(text: str, key: str, value: Any) -> str:
    """Replace the block of a top-level ``key:`` with ``value`` dumped as YAML."""
    lines = text.splitlines(keepends=True)
    starts = [
        i
        for i, line in enumerate(lines)
        if re.match(rf"^{re.escape(key)}:\s*(#.*)?$", line)
    ]
    if len(starts) != 1:
        raise DocsVersionsError(
            f"expected one block-style top-level '{key}:' key, found {len(starts)}"
        )
    start = starts[0]
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if _is_content(lines[i]) and _indent(lines[i]) == 0:
            end = i
            break
    while end > start + 1 and not _is_content(lines[end - 1]):
        end -= 1
    body = yaml.safe_dump(
        value,
        sort_keys=False,
        default_flow_style=False,
        width=10**6,
        allow_unicode=True,
    )
    body = "".join(
        "  " + line if line.strip() else line for line in body.splitlines(keepends=True)
    )
    if not body.endswith("\n"):
        body += "\n"
    return "".join(lines[: start + 1]) + body + "".join(lines[end:])


def _tab_block(lines: list[str], tab: str) -> tuple[int, int]:
    pattern = re.compile(rf"^(\s*)- tab:\s*{re.escape(tab)}\s*(#.*)?$")
    starts = [i for i, line in enumerate(lines) if pattern.match(line)]
    if len(starts) != 1:
        raise DocsVersionsError(
            f"expected one '- tab: {tab}' entry, found {len(starts)}"
        )
    start = starts[0]
    base = _indent(lines[start])
    for i in range(start + 1, len(lines)):
        if _is_content(lines[i]) and _indent(lines[i]) <= base:
            return start, i
    return start, len(lines)


def _item_bounds(lines: list[str], path_idx: int, lo: int) -> tuple[int, int, int]:
    """Return (item_start, item_end, key_indent) for the mapping holding ``path_idx``."""
    match = _KEY_LINE.match(lines[path_idx].rstrip("\n"))
    assert match is not None
    if match.group("dash"):
        start, dash = path_idx, len(match.group("indent"))
    else:
        key_indent = len(match.group("indent"))
        start = -1
        for i in range(path_idx - 1, lo - 1, -1):
            if not _is_content(lines[i]):
                continue
            m = _KEY_LINE.match(lines[i].rstrip("\n"))
            if m and m.group("dash") and len(m.group("indent")) == key_indent - 2:
                start = i
                break
            if _indent(lines[i]) < key_indent:
                break
        if start < 0:
            raise DocsVersionsError(
                f"cannot locate the list item for line {path_idx + 1}"
            )
        dash = key_indent - 2
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if _is_content(lines[i]) and _indent(lines[i]) <= dash:
            end = i
            break
    return start, end, dash + 2


def _apply_entry_edit(
    lines: list[str], path_idx: int, lo: int, before: dict, after: dict
) -> None:
    start, end, key_indent = _item_bounds(lines, path_idx, lo)
    key_lines: dict[str, int] = {}
    for i in range(start, end):
        m = _KEY_LINE.match(lines[i].rstrip("\n"))
        if not m or not _is_content(lines[i]):
            continue
        indent = len(m.group("indent")) + (2 if m.group("dash") else 0)
        if indent == key_indent and (i == start or not m.group("dash")):
            key_lines[m.group("key")] = i
    removals = [k for k in before if k not in after]
    updates = {k: v for k, v in after.items() if before.get(k, object()) != v}
    for key in removals:
        if key_lines.get(key) == start:
            raise DocsVersionsError(
                f"refusing to remove leading key {key!r} of a list item"
            )
    inserts: list[str] = []
    for key, value in updates.items():
        if key in key_lines:
            i = key_lines[key]
            m = _KEY_LINE.match(lines[i].rstrip("\n"))
            assert m is not None
            prefix = m.group("indent") + (m.group("dash") or "")
            lines[i] = f"{prefix}{key}: {_scalar(value)}\n"
        else:
            inserts.append(f"{' ' * key_indent}{key}: {_scalar(value)}\n")
    for i in sorted((key_lines[k] for k in removals), reverse=True):
        del lines[i]
        if i < path_idx:
            path_idx -= 1
    lines[path_idx + 1 : path_idx + 1] = inserts


def fix_compatibility_text(text: str) -> tuple[str, bool]:
    """Apply ``ensure_compatibility_visibility`` to version-nav YAML text in place."""
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise DocsVersionsError("version nav is not a mapping")
    desired = copy.deepcopy(doc)
    if not ensure_compatibility_visibility(desired):
        return text, False
    before_entries = _reference_compat_entries(doc)
    after_entries = _reference_compat_entries(desired)
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    lo, hi = _tab_block(lines, "reference")
    path_re = re.compile(
        r"^\s*(- )?path:\s*[\"']?\S*/compatibility\.mdx[\"']?\s*(#.*)?$"
    )
    path_lines = [i for i in range(lo, hi) if path_re.match(lines[i])]
    if len(path_lines) != len(before_entries):
        raise DocsVersionsError(
            f"found {len(path_lines)} Compatibility path lines but {len(before_entries)} parsed entries"
        )
    # Edit bottom-up so earlier line numbers stay valid.
    for idx, before, after in reversed(
        list(zip(path_lines, before_entries, after_entries))
    ):
        if before != after:
            _apply_entry_edit(lines, idx, lo, before, after)
    new_text = "".join(lines)
    _verify(new_text, desired, "fix-compatibility-visibility")
    return new_text, True


def _load_versions(text: str) -> tuple[dict, list[dict]]:
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict) or not isinstance(doc.get("versions"), list):
        raise DocsVersionsError("docs.yml has no top-level versions list")
    return doc, doc["versions"]


def _write_versions(path: Path, text: str, doc: dict, versions: list[dict]) -> bool:
    if versions == doc["versions"]:
        return False
    new_text = replace_top_level_block(text, "versions", versions)
    expected = dict(doc)
    expected["versions"] = versions
    _verify(new_text, expected, str(path))
    path.write_text(new_text, encoding="utf-8")
    return True


def _print_versions(versions: list[dict]) -> None:
    for entry in versions:
        print(f"  {entry['display-name']:<20} {entry.get('path', '')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_sort = sub.add_parser(
        "sort-versions", help="sort docs.yml versions by descending semver"
    )
    p_sort.add_argument("docs_yml", type=Path)
    p_insert = sub.add_parser(
        "insert-release", help="add a release tag to docs.yml versions"
    )
    p_insert.add_argument("docs_yml", type=Path)
    p_insert.add_argument("tag")
    p_fix = sub.add_parser(
        "fix-compatibility-visibility",
        help="show Reference Compatibility on pre-restructure navs",
    )
    p_fix.add_argument("version_yml", type=Path)
    p_check = sub.add_parser(
        "check-redirects", help="fail if an unversioned redirect shadows a live route"
    )
    p_check.add_argument("docs_yml", type=Path)
    p_check.add_argument("nav_yml", type=Path, help="default (Latest) version nav")
    args = parser.parse_args(argv)

    try:
        if args.command in ("sort-versions", "insert-release"):
            text = args.docs_yml.read_text(encoding="utf-8")
            doc, versions = _load_versions(text)
            if args.command == "sort-versions":
                new_versions = sort_versions_list(versions)
            else:
                new_versions = insert_release_version(versions, args.tag)
            changed = _write_versions(args.docs_yml, text, doc, new_versions)
            print(
                f"{args.command}: {args.docs_yml} {'updated' if changed else 'already in order'}"
            )
            _print_versions(new_versions)
        elif args.command == "check-redirects":
            hits = redirect_collisions_for_nav(args.docs_yml, args.nav_yml)
            for source in hits:
                print(
                    f"error: redirect source {source} shadows a live route in {args.nav_yml}",
                    file=sys.stderr,
                )
            print(f"check-redirects: {len(hits)} collision(s)")
            return 1 if hits else 0
        else:
            text = args.version_yml.read_text(encoding="utf-8")
            new_text, changed = fix_compatibility_text(text)
            if changed:
                args.version_yml.write_text(new_text, encoding="utf-8")
            print(
                f"fix-compatibility-visibility: {args.version_yml} {'updated' if changed else 'unchanged'}"
            )
    except (DocsVersionsError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
