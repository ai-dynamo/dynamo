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

This skill does not list where a dependency is pinned or what to check. Each
dependency has a notes file, [`references/<dependency>.md`](references/), that
upgrade sessions write and keep current: the files the last upgrade changed,
the files it left alone, and the decisions made so far. Start from it, check it
against the repository, and update it in every upgrade pull request.

## 1. Confirm the work is needed

- Use the version you were given, or the latest stable release. Skip
  pre-releases unless asked.
- Stop if `main` already uses that version, or an open pull request already
  upgrades to it. Say which.

## 2. Read the notes

Read `references/<dependency>.md`. Its decisions win over your own judgement;
if one no longer fits, ask instead of overriding it.

Go back to earlier pull requests only when the notes file does not exist, or
when step 3 finds the repository no longer matches it. Then read the last two
or three merged pull requests that upgraded this dependency (search titles, and
`git log -S '<old version>'`): their diffs, review comments, and follow-up
commits, for what reviewers asked to add, remove, or leave alone. Write what
you learn into the notes file.

## 3. Find every reference to the current version

Search the repository for the current version string and for the dependency's
name. Compare what you find with the notes:

- a reference the notes list as changed: update it;
- a reference the notes list as left alone: leave it, and mention it;
- a reference the notes do not cover, or a listed file that no longer has
  one: decide, and say why in the pull request, or ask if it is not clear.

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

## 7. Update the notes

In the same pull request, update `references/<dependency>.md` so the next
upgrade can start from it alone:

- **Files changed** and **Files left alone**: the set this upgrade ended with,
  each with a few words on what changes there or why it is left.
- **Decisions**: add one line whenever the requester or a reviewer settles a
  question - what to include or leave out, how to handle a breaking change,
  whether a workaround stays - including answers to escalations. Cite the pull
  request. Remove a decision only when a newer one replaces it.
- **Upgrades**: add this one with its pull request number.

The repository is public: write each decision as the rule and its reason, with
no names, internal links, or channel names. If a decision comes after the pull
request merges, open a small pull request that updates only the notes.

Follow the format of the existing notes files.

## Ask before continuing when

- something Dynamo uses was removed or renamed and the fix is not mechanical;
- validation fails and the cause is in the dependency, not in your change;
- the release needs a language or toolchain version Dynamo does not support;
- earlier upgrades or recorded decisions disagree with each other.

Say what you found and what you need decided.
