#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject paths into the `lib/` folders that the domain-folder reorganization removed.

`lib/` crates moved into `lib/frontend/`, `lib/router/`, `lib/global/` and
`lib/backends/`. A pull request opened before the move can still name
`lib/llm/...` and merge cleanly, because a path in a string, a doc or a workflow
step has no merge conflict. The path then points at nothing. This hook fails on a
changed file that names one of the removed folders.

Not checked:
  - a versioned permalink (`/blob/v1.2.1/lib/backend-common/...`), which names a
    path as it was in that release;
  - a line that carries `lib-path-ok`;
  - `docs/fern/docs.yml`, which holds those permalinks as redirects, this script,
    and the codeowners tests, which use the old names as fixture data.

Usage: check_removed_lib_dirs.py FILE...   (pre-commit passes the changed files)
       check_removed_lib_dirs.py --test
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Each removed folder, and where its crate lives now.
REMOVED = {
    "backend-common": "lib/backends/common",
    "discovery": "lib/frontend/discovery",
    "frontend-protocols": "lib/frontend/protocols",
    "generate-format": "lib/frontend/generate-format",
    "generate-format-catalog": "lib/frontend/generate-format-catalog",
    "global-common": "lib/global/common",
    "global-discovery-client": "lib/global/discovery-client",
    "global-discovery-service": "lib/global/discovery-service",
    "global-frontend": "lib/global/frontend",
    "global-router": "lib/global/router",
    "global-router-store-dynamodb": "lib/global/router-store-dynamodb",
    "global-view-broadcaster": "lib/global/view-broadcaster",
    "global-view-receiver": "lib/global/view-receiver",
    "kv-events": "lib/router/kv-events",
    "kv-hashing": "lib/router/kv-hashing",
    "kv-state-agent": "lib/router/kv-state-agent",
    "llm": "lib/frontend/llm",
    "pool-relay": "lib/global/pool-relay",
    "preprocessor": "lib/frontend/preprocessor",
    "router-host": "lib/router/host",
    "router-plugins": "lib/router/plugins",
    "state-sync": "lib/router/state-sync",
}

# Longest names first, so `global-router-store-dynamodb` is not read as `global-router`.
_NAMES = "|".join(sorted(map(re.escape, REMOVED), key=len, reverse=True))
PATTERN = re.compile(rf"(?<![\w-])lib/({_NAMES})(?![\w-])")
PERMALINK = re.compile(r"/(blob|tree)/v\d")
SKIPPED_FILES = {
    "docs/fern/docs.yml",
    ".github/codeowners/test_codeowners.py",
    "scripts/check_removed_lib_dirs.py",
}


def check_line(line: str) -> list[str]:
    """The removed folders a line names, or nothing for an exempt line."""
    if "lib-path-ok" in line or PERMALINK.search(line):
        return []
    return [m.group(1) for m in PATTERN.finditer(line)]


def check_file(path: str) -> list[str]:
    if path in SKIPPED_FILES or path.endswith(".lock"):
        return []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    problems = []
    for number, line in enumerate(text.splitlines(), 1):
        for name in check_line(line):
            problems.append(
                f"{path}:{number}: `lib/{name}` was removed; use `{REMOVED[name]}`"
            )
    return problems


def self_test() -> int:
    flagged = [
        "see lib/llm/src/lib.rs",
        'Path::new("lib/backend-common/src")',
        "path: lib/global-router-store-dynamodb/",
        "cd ../lib/router-host && cargo test",
    ]
    allowed = [
        "see lib/frontend/llm/src/lib.rs",
        "lib/global/router and lib/global/pool-relay",
        "lib/llm-future is not a folder we removed",
        "https://github.com/ai-dynamo/dynamo/blob/v1.2.1/lib/backend-common/src/worker.rs",
        "lib/llm/foo  # lib-path-ok",
        "lib/backends/common",
        "components/lib/other",
    ]
    failures = [f"missed: {s}" for s in flagged if not check_line(s)]
    failures += [f"false positive: {s}" for s in allowed if check_line(s)]
    # The longest name wins.
    names = check_line("lib/global-router-store-dynamodb/x")
    if names != ["global-router-store-dynamodb"]:
        failures.append(f"prefix match: {names}")
    for failure in failures:
        print(failure)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    if argv == ["--test"]:
        return self_test()
    problems = [p for path in argv for p in check_file(path)]
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
