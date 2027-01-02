<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Devin Autoapprover policy

Consider only open, non-draft pull requests that target `main`.
Use `CODEOWNERS` from the target branch.
For each changed path, use the last matching rule.
For a rename, resolve both paths.
Approve only if `@ai-dynamo/dynamo-ops-codeowners` is the sole owner of every path.

Low-risk changes include wording fixes that preserve operational guidance and tests that keep existing coverage.
Small fixes to local developer tools can also qualify.
Review the complete diff and relevant callers for the current head commit.
If any changed file or relevant context is missing from the review, leave the pull request for human review.
Approve only if you find zero defects and have high confidence that the change is correct and low risk.
If correctness depends on behavior, require evidence such as a focused test or a reproducible example.

Require human review for unresolved defects or security findings, unclear ownership, or possible data loss.
Require human review for changes to CI workflows, runners, triggers, or required checks.
Apply the same rule if the change reduces test coverage or affects shared builds, releases, or deployments.
Require human review for changes to dependencies, security controls, or merge and review rules.
