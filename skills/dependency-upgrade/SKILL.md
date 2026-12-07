---
name: dependency-upgrade
description: Upgrades a first-party dependency (AIPerf, and later others) in ai-dynamo/dynamo to a new upstream release, following that dependency's instructions in deps/<name>.md, and opens a pull request tracked on a Linear issue. Use when asked to upgrade or bump a dependency listed in deps/, or when an automation reports a new upstream release.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - dynamo
    - dependencies
    - upgrade
    - automation
---

# Skill: Dependency Upgrade

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0
-->

Each supported dependency has a file in [`deps/`](deps/) that lists where it is
pinned, what to check, and what to leave alone. This file holds the rules that
apply to every dependency. When the two disagree, the dependency file wins.

| Dependency | File |
|------------|------|
| AIPerf | [`deps/aiperf.md`](deps/aiperf.md) |

## Steps

1. **Pick the version.** Use the latest stable release unless one was given.
   Skip pre-releases (`rc`, `a`, `b`, `dev`) unless asked. If `main` already
   pins that version, stop and say so.
2. **Check for existing work.** Search open pull requests for the dependency
   name. If one already moves it to this version, stop and link it.
3. **Read the release notes** for every release between the current pin and
   the target. List behaviour changes, new defaults, removed flags, and changed
   dependency ranges. These decide which optional steps in the dependency file
   apply.
4. **Read the last upgrade.** The dependency file names it. Change the same
   set of files. Any file outside that set needs a reason in the pull request
   description.
5. **Make the change** as the dependency file describes, branching from the
   latest `main`.
6. **Validate** with the commands in the dependency file. Run them; do not
   only describe them.
7. **Create the Linear issue** before opening the pull request, without
   waiting to be asked, as `dynamo-issue-first` describes: Operations team,
   assigned to the requester, titled `Upgrade <dependency> to <version> in
   dynamo`, in the "Managing product dependencies" project.
8. **Open the pull request** (see below).
9. **Report** to the requester: version change, pull request link, issue
   link, and anything that needs a human.
10. **Follow the pull request** until it merges: fix CI failures your change
    caused and answer review comments. Do not merge it.

## Pull request

- Title: `build(deps): upgrade <Dependency> to <version>`.
- Commits signed off (`git commit -s`).
- Description sections: Overview, Key Changes, Validation, Issues and Ongoing
  Work. The last one contains `closes: <ISSUE-ID>`.
- Key Changes has one line per file or group of files, and each line says what
  that file's diff does. Say so when a file only loses a comment or changes a
  doc string, rather than calling it a pin.
- Validation lists what ran and its result, and separately what did not run
  (for example container builds or GPU benchmarks).
- Before asking for review, and after every new commit, re-read the full diff
  and confirm the description still matches it.

## Do not

- Do not change anything under `recipes/` or `examples/`. Those pins are owned
  by their authors. Mention stale pins there in the pull request instead.
- Do not upgrade other dependencies beyond what the new release requires.
- Do not merge, approve, or comment `/ok to test` yourself.
- Do not drop a workaround (override, build step, version cap) unless the
  release notes or the new package metadata show it is no longer needed.

## Escalate

Stop and tell the requester, with what you found, when:

- the release removes or renames something Dynamo uses and the fix is not
  mechanical;
- validation fails and the cause is in the dependency, not in your change;
- the new release needs a Python, Rust, or CUDA version Dynamo does not
  support.
