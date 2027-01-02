<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CI workflow review

Review the proposed change to GitHub Actions workflows under `.github/workflows/` for CI
defects. Read the diff and enough of each changed workflow to see its triggers, job `needs`,
`if:` conditions, and `concurrency:` settings. When a changed job reads `changed-files`
outputs, read `.github/filters.yaml` to see which paths set them. Do not scan unchanged
workflows.

This checklist is an advisory pilot. Apply a concern only where the change makes it relevant.

## Required status

1. Check that a required status still fails when a job it depends on fails, is skipped when it
   should run, or is cancelled. Aggregator jobs such as `pre-merge-status-check` in
   `pre-merge.yml` run with `if: always()` and pass when every job in `needs` reports `success`
   or `skipped`. A new job left out of that `needs` list, or a job whose new `if:` skips it on
   changes it should test, cannot fail the required status.

2. A job that runs after an upstream job was skipped still runs when its condition is
   `!cancelled() && !failure()` or a bare `always()`, because `skipped` is neither a failure nor a
   cancellation. If the job uses upstream outputs, it then runs with empty inputs. Check that
   such jobs test `needs.<job>.result == 'success'` where they depend on the upstream result.
   Flag a change that removes an existing `result == 'success'` gate and keeps only
   `!cancelled() && !failure()`.

3. A `skipped` check run counts as passing for a required status check with the same name. Flag
   a new trigger or workflow that emits a skipped run sharing a required check's name, because
   it can report the check as passed before or instead of the real run.

## Job selection

4. Check that path filters and `if:` conditions select the jobs the change intends: the jobs for
   the paths it targets, and no GPU or other expensive jobs for unrelated paths. Report a filter
   or condition that runs no job for the intended paths, or that starts a GPU run the diff makes
   unnecessary.

5. Flag duplicate runs: a new trigger that starts the same jobs a second time for one event, such
   as `push` together with `pull_request` on the same branch, or a `create:` trigger beside an
   existing one. Flag a new workflow, or a newly expensive one, without a `concurrency:` group
   that cancels superseded runs. Flag a job whose work should stop on cancellation when its bare
   `always()` keeps it running after its run is cancelled. Exempt required-status aggregators and
   teardown jobs that must finish releasing test resources after cancellation.

## Reporting findings

6. Report only actionable defects that the change introduces, each tied to a changed line. Name
   the file and line, the event or job result that triggers the defect, its consequence for the
   required status or for runner use, and the narrow correction.

Do not report pre-existing issues in unchanged lines, style or naming preferences, or speculative
failures that the workflow cannot reach. All findings are advisory; they do not block the merge.
If no defect qualifies, state that no new findings were identified.
