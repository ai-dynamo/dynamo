---
name: dependency-upgrade
description: Upgrades a dependency in ai-dynamo/dynamo to a new upstream release by learning from earlier upgrades of the same dependency - their pull requests, review comments, and recorded decisions - and opens a pull request tracked on a Linear issue. Use when asked to upgrade or bump a dependency, or when an automation reports a new upstream release.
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

This skill does not list where a dependency is pinned or what to check. Work
that out from the repository and from earlier upgrades, and record what you
decide so the next upgrade starts from it.

## 1. Confirm the work is needed

- Use the version you were given, or the latest stable release. Skip
  pre-releases unless asked.
- Stop if `main` already uses that version, or an open pull request already
  upgrades to it. Say which.

## 2. Learn from earlier upgrades

Find the last two or three merged pull requests that upgraded this dependency.
Search pull request titles, and the history of the files that pin it
(`git log -S '<old version>'`). For each one, read:

- the diff: which files changed, and why;
- review comments and follow-up commits: what reviewers asked to add, remove,
  or leave alone;
- the linked Linear issue and its comments, especially comments starting with
  `Decision:`.

Also search the Linear issues for this dependency for `Decision:` comments that
were not linked to a pull request.

Write down what you learned before changing anything: the files earlier
upgrades changed, the files they deliberately left alone, and the decisions
that still apply. A recorded decision wins over your own judgement; if one no
longer fits, ask instead of overriding it.

## 3. Find every reference to the current version

Search the repository for the current version string and for the dependency's
name. Compare what you find with the file set from step 2:

- a reference earlier upgrades changed: update it;
- a reference earlier upgrades left alone: leave it, and mention it;
- a reference no earlier upgrade covered: decide, and say why in the pull
  request, or ask if it is not clear.

## 4. Read the release notes

Read the upstream release notes and package metadata for every release between
the current version and the target. Look for removed or renamed APIs, flags,
and outputs that Dynamo uses; new defaults; and changed requirements (language
version, dependency ranges). Workarounds from earlier upgrades (overrides, caps,
build steps) go only when the new release shows they are no longer needed.

## 5. Change and validate

- Branch from the latest `main` and sign off commits (`git commit -s`).
- Run the tests that cover the files you changed, including any test that
  checks this dependency's version, and pre-commit on the changed files.
- Report what ran, its result, and what did not run (for example container
  builds or GPU jobs).

## 6. Track and open the pull request

- Create the Linear issue first, as `dynamo-issue-first` describes, unless the
  requester gave one.
- Title: `build(deps): upgrade <Dependency> to <version>`.
- Description: Overview, Key Changes, Validation, Issues and Ongoing Work
  (with `closes: <ISSUE-ID>`). Key Changes has one line per file or group of
  files saying what its diff does. Name the earlier upgrade pull requests you
  followed.
- After every new commit, re-read the full diff and confirm the description
  still matches it.
- Follow the pull request until it merges: fix CI failures your change caused
  and answer review comments. Do not merge, approve, or comment `/ok to test`.

## 7. Record decisions

Whenever the requester or a reviewer settles a question - what to include or
leave out, how to handle a breaking change, whether a workaround stays - add a
comment on the Linear issue:

```text
Decision: <what was decided>, for <dependency>. Reason: <why>. Source: <link>.
```

Do this for answers to escalations, too. Step 2 reads these comments in
later upgrades.

## Ask before continuing when

- something Dynamo uses was removed or renamed and the fix is not mechanical;
- validation fails and the cause is in the dependency, not in your change;
- the release needs a language or toolchain version Dynamo does not support;
- earlier upgrades or recorded decisions disagree with each other.

Say what you found and what you need decided.
