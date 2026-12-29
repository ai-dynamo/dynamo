#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the environment variable reference from ``lib/env-names``.

The registry in ``lib/env-names/src/lib.rs`` is the source of truth: one
``pub const`` per variable, grouped in modules, each with a doc comment.
This script renders those constants as one table per module so the docs
cannot silently drift from the names the code reads.

Usage (from any cwd; paths resolve relative to this file)::

    python3 gen_env_reference.py            # write / refresh the page
    python3 gen_env_reference.py --check    # exit 1 if the page is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent.parent
DEFAULT_SOURCE = REPO_ROOT / "lib" / "env-names" / "src" / "lib.rs"
# Deliberately outside reference/general/: that directory is shared
# across released doc versions, and this registry snapshot must stay
# frozen with the release it was generated from.
DEFAULT_OUTPUT = (
    SCRIPT_DIR.parent / "pages" / "reference" / "environment-variables.mdx"
)

# Registry entries that are not user-settable environment variables.
# Prefixes are building blocks for generated names, ``OUT_DIR`` is set by
# Cargo, and the ``testing`` module only configures test runs. Everything
# else in the registry is documented, so a new variable shows up here (and
# fails CI until regenerated) instead of needing a second hand-kept list.
EXCLUDED_MODULES = frozenset({"build", "testing"})
EXCLUDED_NAMES = frozenset({"DYN_COMPUTE_", "DYN_HISTOGRAM_"})

_MODULE_RE = re.compile(r"^\s*pub mod (\w+) \{$")
_CONST_RE = re.compile(r'pub const (\w+): &str =\s*"([^"]*)";', re.S)
_ALIAS_RE = re.compile(r"pub const (\w+): &str =\s*[\w:]+;")


@dataclass
class Variable:
    name: str
    description: str


@dataclass
class Module:
    path: tuple[str, ...]
    description: str
    variables: list[Variable] = field(default_factory=list)


def _join_doc(lines: list[str]) -> str:
    """Join doc-comment lines into one paragraph of table-safe text."""
    text = " ".join(line.strip() for line in lines if line.strip())
    text = re.sub(r"\[`([^`]+)`\]", r"`\1`", text)  # Rust intra-doc links
    # A literal pipe would split the table cell; braces would start an MDX
    # expression. Backtick code spans keep their contents verbatim.
    parts = text.split("`")
    for i in range(0, len(parts), 2):
        # MDX has no autolinks; a Markdown link keeps the same URL.
        parts[i] = re.sub(r"<(https?://[^>\s]+)>", r"[\1](\1)", parts[i])
        parts[i] = parts[i].replace("|", "\\|").replace("{", "\\{").replace("}", "\\}")
    return "`".join(parts)


def parse_registry(source: str) -> list[Module]:
    """Parse modules and their documented constants from the registry."""
    modules: list[Module] = []
    by_path: dict[tuple[str, ...], Module] = {}
    stack: list[str] = []
    pending_doc: list[str] = []
    pending_const: list[str] = []

    for line in source.splitlines():
        stripped = line.strip()
        if stripped == "#[cfg(test)]":
            break
        if pending_const:
            pending_const.append(stripped)
            if ";" not in stripped:
                continue
            declaration = " ".join(pending_const)
            pending_const = []
            _handle_const(by_path, stack, declaration, pending_doc)
            pending_doc = []
            continue
        if stripped.startswith("///"):
            pending_doc.append(stripped[3:].strip())
            continue
        if stripped.startswith("#["):
            continue  # attributes (e.g. #[deprecated]) keep the doc pending
        module_match = _MODULE_RE.match(line)
        if module_match:
            stack.append(module_match.group(1))
            path = tuple(stack)
            module = Module(path=path, description=_join_doc(pending_doc))
            modules.append(module)
            by_path[path] = module
            pending_doc = []
            continue
        if stripped.startswith("pub const "):
            if ";" in stripped:
                _handle_const(by_path, stack, stripped, pending_doc)
                pending_doc = []
            else:
                pending_const = [stripped]
            continue
        if stripped == "}":
            if stack:
                stack.pop()
            pending_doc = []
            continue
        if stripped and not stripped.startswith("//"):
            pending_doc = []

    return [m for m in modules if m.variables]


def _handle_const(
    by_path: dict[tuple[str, ...], Module],
    stack: list[str],
    declaration: str,
    doc: list[str],
) -> None:
    """Document a literal constant; skip aliases; reject anything else.

    An alias (``= OTHER_CONST;``) names an already-documented variable.
    Any other initializer (``concat!(...)`` and friends) defines a name
    this parser cannot read, so fail loudly instead of silently dropping
    a registry variable from the page.
    """
    match = _CONST_RE.search(declaration)
    if match is not None:
        _add_variable(by_path, stack, match.group(2), doc)
    elif _ALIAS_RE.search(declaration) is None:
        raise ValueError(f"unsupported registry constant: {declaration}")


def _add_variable(
    by_path: dict[tuple[str, ...], Module],
    stack: list[str],
    name: str,
    doc: list[str],
) -> None:
    if not stack or stack[0] in EXCLUDED_MODULES or name in EXCLUDED_NAMES:
        return
    if not doc:
        raise ValueError(f"{name} has no doc comment in the registry")
    by_path[tuple(stack)].variables.append(
        Variable(name=name, description=_join_doc(doc))
    )


_ACRONYMS = {
    "cuda": "CUDA",
    "etcd": "ETCD",
    "fpm": "FPM",
    "llm": "LLM",
    "nats": "NATS",
    "otlp": "OTLP",
    "quic": "QUIC",
    "tcp": "TCP",
    "tls": "TLS",
    "huggingface": "Hugging Face",
    "zmq": "ZMQ",
}


def _heading(path: tuple[str, ...]) -> str:
    return " / ".join(
        " ".join(_ACRONYMS.get(word, word.title()) for word in part.split("_"))
        for part in path
    )


def render(modules: list[Module]) -> str:
    lines = [
        "---",
        "# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        "title: All Environment Variables",
        "subtitle: Every environment variable in the Dynamo registry, generated from lib/env-names.",
        "---",
        "",
        "{/* GENERATED by docs/fern/scripts/gen_env_reference.py -- do not edit. */}",
        "",
        "This page lists every user-facing environment variable registered in",
        "[`lib/env-names/src/lib.rs`](https://github.com/ai-dynamo/dynamo/blob/main/lib/env-names/src/lib.rs),",
        "grouped by registry module. It is generated from that file, and CI fails",
        "when it is stale, so a variable added to the registry cannot ship",
        "undocumented. For guidance on the observability variables, see",
        "[Environment Variables](observability/environment-variables.mdx).",
        "",
        "Variables read directly from the environment outside the registry are not",
        "listed here.",
    ]
    for module in modules:
        lines += ["", f"## {_heading(module.path)}", ""]
        if module.description:
            lines += [module.description, ""]
        lines += ["| Variable | Description |", "| --- | --- |"]
        lines += [
            f"| `{variable.name}` | {variable.description} |"
            for variable in module.variables
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if regeneration would change the page; write nothing",
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    rendered = render(parse_registry(args.source.read_text(encoding="utf-8")))
    current = args.output.read_text(encoding="utf-8") if args.output.is_file() else None
    if rendered == current:
        print(f"{args.output.name}: unchanged")
        return 0
    if args.check:
        print(
            f"{args.output.name}: STALE -- run gen_env_reference.py",
            file=sys.stderr,
        )
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"{args.output.name}: wrote {len(rendered.encode('utf-8'))} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
