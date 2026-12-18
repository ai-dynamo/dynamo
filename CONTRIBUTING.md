<!--
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Contributing to Dynamo

Thank you for your interest in contributing to Dynamo!

For the full contribution guide — including how to get started, build from source, submit PRs, and what to expect during review — see:

**[Contribution Guide](https://docs.nvidia.com/dynamo/getting-started/contribution-guide)** (docs site)

Or view the source: [`docs/contribution-guide.md`](docs/fern/pages/community/contributing/overview.md)

## Quick Links

- [Good first issues](https://github.com/ai-dynamo/dynamo/labels/good%20first%20issue)
- [Help wanted](https://github.com/ai-dynamo/dynamo/labels/help%20wanted)
- [Code ownership](.github/codeowners/README.md) -- who reviews my PR, fixing the `codeowners` check, earning area ownership
- [Open a bug report](https://github.com/ai-dynamo/dynamo/issues/new?template=bug_report.yml)
- [Propose a feature](https://github.com/ai-dynamo/dynamo/issues/new?template=feature_request.yml)
- [Design Proposals](https://github.com/ai-dynamo/dynamo/issues?q=is%3Aissue+label%3A%22dep%3Adraft%22%2C%22dep%3Aproposed%22%2C%22dep%3Aapproved%22%2C%22dep%3Aimplementing%22%2C%22dep%3Acompleted%22%2C%22dep%3Adeferred%22%2C%22dep%3Asuperseeded%22)
- [GitHub Discussions](https://github.com/ai-dynamo/dynamo/discussions)
- [Slack](https://ai-dynamo.org/slack)
- [Office Hours](https://www.youtube.com/playlist?list=PL5B692fm6--tgryKu94h2Zb7jTFM3Go4X)
- [Contributor Hub](https://ai-dynamo.org/contributing.html)
- Dynamo Community Engineering Sync (Tue 9:00 AM PT): [community and SIG calendar](https://ai-dynamo.org/) and [meeting recordings](https://www.youtube.com/@ai-dynamo-community)
- [ai-dynamo Community Drive / SIGs](https://drive.google.com/drive/folders/1uPTmlnieH__y1g-00hbzdXOH2qyI55_d)
- [Dynamo Day Recordings](https://nvevents.nvidia.com/dynamoday)

Dynamo requires all contributions to be signed off with the [Developer Certificate of Origin (DCO)](https://developercertificate.org/). This certifies that you have the right to submit your contribution under the project's [Apache 2.0 license](https://github.com/ai-dynamo/dynamo/blob/main/LICENSE).

For pull requests from forks that qualify for automatic trusted-CI approval, every commit must
have a cryptographic signature that GitHub reports as `Verified`. A DCO sign-off from
`git commit -s` does not sign a commit. Configure [GitHub-supported commit
signing](https://docs.github.com/en/authentication/managing-commit-signature-verification/signing-commits),
sign every commit in the PR, and confirm that GitHub marks each one as `Verified`. If any
commit is not verified, the automatic `/ok to test` comment is not posted.

Signing commits does not by itself qualify a fork pull request for automatic approval. When
automatic approval is unavailable, a maintainer can review the current head and comment
`/ok to test <sha>` to start CI.

By contributing, you agree that your contributions will be licensed under the [Apache 2.0 License](https://github.com/ai-dynamo/dynamo/blob/main/LICENSE).

## PR Issue Linking

Every PR targeting `main` must link an issue that tracks its work. In the PR description, use
`Closes #N` or `Fixes #N` if the PR completes the issue. For partial work, use `Part of #N`,
`Refs #N`, or `Relates to #N` to leave the issue open. If the work is part of a Dynamo
Enhancement Proposal (DEP), link the tracking issue as well. A DEP alone does not satisfy the
[PR Issue Link check](.github/workflows/pr-issue-link.yml).

## Cherry-Pick Requests

After your fix merges to `main`, open a [Cherry-Pick Request](https://github.com/ai-dynamo/dynamo/issues/new?template=cherry_pick_request.yml)
to request a backport to a release branch after code freeze. Link the merged PR, name the target release, and explain
what breaks without the fix. The maintainer who merged the fix opens the release PR.
Release branches are protected, so maintainers review every backport PR, including any changes needed only on the release branch.
