#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""License-policy validator.

Reads one or more `*-deps.csv` files emitted by the per-ecosystem NOTICES
generators and validates each row against `licenses.toml`. Exits non-zero
on any violation, with a per-violation message to stderr.

Wired into the `licenses` Dockerfile stage so non-zero exit fails the
buildx invocation, which fails the workflow. Same enforcement on PR,
post-merge, RC, and release — no parallel CI infrastructure to maintain.

SPDX expression handling:
  "MIT"                              -> allowed iff MIT is allowed
  "MIT OR Apache-2.0"                -> allowed iff EITHER token is allowed
  "MIT AND Apache-2.0"               -> allowed iff BOTH tokens are allowed
  "Apache-2.0 WITH LLVM-exception"   -> allowed iff Apache-2.0 is allowed
                                        (the exception modifier is a clarifier,
                                        not a separate license)
  "(MIT OR Apache-2.0) AND BSD-3-Clause"
                                     -> grouped; both halves must be allowed
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

logger = logging.getLogger("compliance.policy.validate")


@dataclass(frozen=True)
class Policy:
    allow: frozenset[str]
    deny: frozenset[str]
    unknown_action: str  # "allow" | "deny" | "warn"
    copyleft_action: str  # "allow" | "deny" | "warn"
    exceptions: tuple[dict, ...]


_VALID_ACTIONS = frozenset({"allow", "deny", "warn"})


def load_policy(policy_path: Path) -> Policy:
    raw = tomllib.loads(policy_path.read_text(encoding="utf-8"))
    section = raw.get("licenses", {})
    unknown_action = section.get("unknown", "deny")
    copyleft_action = section.get("copyleft", "deny")
    # Fail closed on a typo'd action ("warning", "den", …): an unrecognized
    # value would otherwise fall through the action checks and silently allow.
    for field, value in (("unknown", unknown_action), ("copyleft", copyleft_action)):
        if value not in _VALID_ACTIONS:
            raise ValueError(
                f"invalid licenses.{field} action {value!r} in {policy_path}; "
                f"must be one of {sorted(_VALID_ACTIONS)}"
            )
    return Policy(
        allow=frozenset(section.get("allow", [])),
        deny=frozenset(section.get("deny", [])),
        unknown_action=unknown_action,
        copyleft_action=copyleft_action,
        exceptions=tuple(raw.get("exceptions", [])),
    )


# ---- SPDX expression mini-parser -------------------------------------------------
#
# Recursive-descent parser for the subset of SPDX license-expression syntax
# we see in real CycloneDX / pip-licenses output. Handles AND, OR, WITH, and
# parenthesized groups. Returns a tree (a nested tuple).

_TOKEN_RE = re.compile(r"\s*(?:(\()|(\))|(AND|OR|WITH)\b|([A-Za-z0-9.+\-_]+))")


def _tokenize(expr: str) -> list[tuple[str, str]]:
    pos = 0
    tokens: list[tuple[str, str]] = []
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            if expr[pos].isspace():
                pos += 1
                continue
            raise ValueError(f"unexpected character at offset {pos} in {expr!r}")
        if m.group(1):
            tokens.append(("LPAREN", "("))
        elif m.group(2):
            tokens.append(("RPAREN", ")"))
        elif m.group(3):
            tokens.append(("OP", m.group(3)))
        elif m.group(4):
            tokens.append(("LIC", m.group(4)))
        pos = m.end()
    return tokens


class _Parser:
    """Pratt-style parser for SPDX expressions.

    Grammar (precedence: OR < AND < WITH; left-associative):
        or_expr  := and_expr ('OR' and_expr)*
        and_expr := with_expr ('AND' with_expr)*
        with_expr := atom ('WITH' LICENSE)?
        atom := LICENSE | '(' or_expr ')'

    Tree shape:
        ('lic', name)
        ('with', name, exception_name)
        ('and', left, right)
        ('or', left, right)
    """

    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        if self.pos >= len(self.tokens):
            raise ValueError("unexpected end of SPDX expression")
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self):
        result = self._or()
        if self.pos != len(self.tokens):
            raise ValueError(
                f"trailing tokens after expression: {self.tokens[self.pos :]}"
            )
        return result

    def _or(self):
        left = self._and()
        while (tok := self._peek()) and tok == ("OP", "OR"):
            self._consume()
            right = self._and()
            left = ("or", left, right)
        return left

    def _and(self):
        left = self._with()
        while (tok := self._peek()) and tok == ("OP", "AND"):
            self._consume()
            right = self._with()
            left = ("and", left, right)
        return left

    def _with(self):
        atom = self._atom()
        if (tok := self._peek()) and tok == ("OP", "WITH"):
            if atom[0] != "lic":
                raise ValueError("WITH requires a single license identifier")
            self._consume()
            exc = self._consume()
            if exc[0] != "LIC":
                raise ValueError(f"expected exception identifier after WITH, got {exc}")
            return ("with", atom, exc[1])
        return atom

    def _atom(self):
        tok = self._consume()
        if tok[0] == "LIC":
            return ("lic", tok[1])
        if tok[0] == "LPAREN":
            inner = self._or()
            close = self._consume()
            if close != ("RPAREN", ")"):
                raise ValueError(f"expected ), got {close}")
            return inner
        raise ValueError(f"unexpected token {tok}")


def parse_spdx(expr: str):
    return _Parser(_tokenize(expr)).parse()


PREFERRED_LICENSES = (
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Zlib",
)


def _license_text(node) -> str:
    kind = node[0]
    if kind == "lic":
        return node[1]
    if kind == "with":
        return f"{_license_text(node[1])} WITH {node[2]}"
    operator = " AND " if kind == "and" else " OR "
    return operator.join(
        f"({_license_text(child)})"
        if kind == "and" and child[0] == "or"
        else _license_text(child)
        for child in node[1:]
    )


def _license_atoms(node) -> set[str]:
    if node[0] in {"lic", "with"}:
        return {_license_text(node)}
    return set().union(*(_license_atoms(child) for child in node[1:]))


def _within_preference(node, preferred: tuple[str, ...]) -> bool:
    if node[0] in {"lic", "with"}:
        return _license_text(node) in preferred
    decisions = [_within_preference(child, preferred) for child in node[1:]]
    return all(decisions) if node[0] == "and" else any(decisions)


def _choose_license_tree(node, preferred: tuple[str, ...]):
    kind = node[0]
    if kind == "lic":
        canonical = {name.casefold(): name for name in preferred}
        return (kind, canonical.get(node[1].casefold(), node[1]))
    if kind == "with":
        return (kind, _choose_license_tree(node[1], preferred), node[2])
    children = []
    for child in node[1:]:
        selected = _choose_license_tree(child, preferred)
        children.extend(selected[1:] if selected[0] == kind else [selected])
    children = list(dict.fromkeys(children))
    ranking = {name: index for index, name in enumerate(preferred)}

    def rank(child):
        return (
            tuple(
                sorted(
                    ranking.get(name, len(ranking)) for name in _license_atoms(child)
                )
            ),
            _license_text(child),
        )

    if kind == "or":
        eligible = [child for child in children if _within_preference(child, preferred)]
        if eligible:
            return min(eligible, key=rank)
    children.sort(key=rank)
    return children[0] if len(children) == 1 else (kind, *children)


def choose_license(
    expression: str, preferred: tuple[str, ...] = PREFERRED_LICENSES
) -> str:
    """Choose a complete preferred OR alternative, preserving required AND terms.

    Identical terms are deduplicated. OR groups without a complete preferred
    alternative remain explicit, so unapproved licenses are never silently
    elected. WITH modifiers are retained and need their own explicit approval.
    Unparseable input remains visible; policy validation still rejects it.
    """
    expression = expression.strip()
    if not expression:
        return "UNKNOWN"
    try:
        tree = parse_spdx(expression)
    except ValueError:
        return expression
    return _license_text(_choose_license_tree(tree, preferred))


def is_self_checkout(expression: str) -> bool:
    """Whether a complete license alternative uses only the six preferred IDs."""
    try:
        tree = parse_spdx(choose_license(expression))
    except ValueError:
        return False
    return _within_preference(tree, PREFERRED_LICENSES)


# ---- Evaluation against policy ---------------------------------------------------


def _node_is_allowed(node, allow_set: frozenset[str], deny_set: frozenset[str]) -> bool:
    """Return True iff the SPDX expression tree is satisfiable under the policy.

    AND nodes need both sides allowed. OR nodes pick the more-permissive branch.
    WITH nodes are allowed iff the base license is allowed (the exception
    modifier doesn't change the underlying obligation in our evaluation).

    Deny is a hard veto: a single denied token in an AND clause blocks the
    expression even if the others are fine.
    """
    kind = node[0]
    if kind == "lic":
        name = node[1]
        if name in deny_set:
            return False
        return name in allow_set
    if kind == "with":
        return _node_is_allowed(node[1], allow_set, deny_set)
    if kind == "and":
        return _node_is_allowed(node[1], allow_set, deny_set) and _node_is_allowed(
            node[2], allow_set, deny_set
        )
    if kind == "or":
        return _node_is_allowed(node[1], allow_set, deny_set) or _node_is_allowed(
            node[2], allow_set, deny_set
        )
    raise ValueError(f"unknown node kind: {node}")


def _exception_allow_set(
    policy: Policy, ecosystem: str, name: str, version: str
) -> frozenset[str]:
    """Return the set of SPDX IDs additionally allowed for this specific package.

    Match: ecosystem + name (required); version (optional — omit to match all).
    """
    extra: set[str] = set()
    for exc in policy.exceptions:
        if exc.get("type") != ecosystem:
            continue
        if exc.get("name") != name:
            continue
        exc_version = exc.get("version")
        if exc_version is not None and exc_version != version:
            continue
        extra.update(exc.get("allow", []))
    return frozenset(extra)


# ---- Per-row validation ----------------------------------------------------------


@dataclass(frozen=True)
class Violation:
    ecosystem: str
    name: str
    version: str
    spdx: str
    reason: str  # human-readable

    def __str__(self) -> str:
        return f"  [{self.ecosystem}] {self.name}@{self.version}: {self.reason} (SPDX: {self.spdx!r})"


def validate_row(
    policy: Policy, ecosystem: str, name: str, version: str, spdx: str
) -> Violation | None:
    if not spdx or spdx == "UNKNOWN":
        if policy.unknown_action == "deny":
            return Violation(
                ecosystem,
                name,
                version,
                spdx,
                "license is UNKNOWN and policy.licenses.unknown = 'deny'",
            )
        return None

    extra_allow = _exception_allow_set(policy, ecosystem, name, version)
    # Exceptions override BOTH the deny list and the not-in-allow case for
    # this specific (ecosystem, name): "denied unless explicitly excepted".
    # An auditor who has reviewed bash@5.2 and confirmed it's GPL-3.0-or-later
    # adds an exception with allow=["GPL-3.0-or-later"]; bash continues to
    # build. If bash's actual license changes (e.g., a new compound expression
    # introducing a license token not in the exception), the build breaks
    # and the auditor reviews the change.
    effective_allow = policy.allow | extra_allow
    effective_deny = policy.deny - extra_allow

    try:
        tree = parse_spdx(spdx)
    except ValueError as exc:
        return Violation(
            ecosystem,
            name,
            version,
            spdx,
            f"could not parse SPDX expression: {exc}",
        )

    if _node_is_allowed(tree, effective_allow, effective_deny):
        return None

    # Diagnose the failure: list every leaf and its allow/deny status.
    leaves = _collect_leaves(tree)
    denied = [n for n in leaves if n in effective_deny]
    not_allowed = [
        n for n in leaves if n not in effective_allow and n not in effective_deny
    ]
    if denied:
        reason = f"contains denied license(s): {sorted(set(denied))}"
    elif not_allowed:
        reason = (
            f"no allowed license in expression; not in allow list: "
            f"{sorted(set(not_allowed))}"
        )
    else:
        reason = "expression evaluates to denied (likely AND mixing allowed + denied)"
    return Violation(ecosystem, name, version, spdx, reason)


def _collect_leaves(node) -> list[str]:
    kind = node[0]
    if kind == "lic":
        return [node[1]]
    if kind == "with":
        return _collect_leaves(node[1])
    if kind in ("and", "or"):
        return _collect_leaves(node[1]) + _collect_leaves(node[2])
    return []


# ---- CLI ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="compliance.policy.validate",
        description="Validate per-ecosystem deps CSVs against licenses.toml",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path(__file__).resolve().parent / "licenses.toml",
        help="Path to licenses.toml (default: %(default)s)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Path to a *-deps.csv (repeatable for multiple ecosystems)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s [%(name)s]: %(message)s",
    )

    policy = load_policy(args.policy)
    logger.info(
        "Loaded policy from %s: %d allowed, %d denied, %d exceptions, "
        "unknown=%s copyleft=%s",
        args.policy,
        len(policy.allow),
        len(policy.deny),
        len(policy.exceptions),
        policy.unknown_action,
        policy.copyleft_action,
    )

    violations: list[Violation] = []
    rows_checked = 0
    for csv_path in args.input:
        if not csv_path.is_file():
            logger.error("Input CSV not found: %s", csv_path)
            return 2
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows_checked += 1
                v = validate_row(
                    policy,
                    row["ecosystem"],
                    row["name"],
                    row["version"],
                    row.get("spdx", "") or "UNKNOWN",
                )
                if v is not None:
                    violations.append(v)
        logger.debug("Checked %s", csv_path)

    if violations:
        print(
            f"License validation failed: {len(violations)} violation(s) "
            f"across {rows_checked} packages",
            file=sys.stderr,
        )
        for v in violations:
            print(str(v), file=sys.stderr)
        return 1

    print(
        f"License validation passed: {rows_checked} packages, no violations",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
