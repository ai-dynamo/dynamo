---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Contributing to Dynamo
sidebar-title: Overview
subtitle: Choose a contribution path and find the guide for your next step
---

NVIDIA Dynamo is an open-source distributed inference platform. Contributions can include code,
documentation, bug reports, design proposals, reviews, and community support.

## Choose a Contribution Path

| Goal | Start Here |
| --- | --- |
| Make your first code change | [Getting Started](getting-started.mdx) |
| Understand when to open an issue and how to submit a pull request | [Contribution Flow](contribution-flow.mdx) |
| Link a tracking issue to a PR against `main` | Use `Closes #N` for completed work or `Part of #N` for partial work. A DEP alone does not count. |
| Backport a fix after it merges to `main` | Open a [Cherry-Pick Request](https://github.com/ai-dynamo/dynamo/issues/new?template=cherry_pick_request.yml). |
| Prepare code, tests, and commit messages | [Code Quality](code-quality.md) |
| Sign commits or fix a DCO check | [DCO and Licensing](dco-and-licensing.md) |
| Improve the documentation | [Documentation Style Guide](documentation/documentation-style-guide.md) |
| Build or preview the documentation site | [Building and Publishing](documentation/building-and-publishing.md) |

For small fixes, use an existing work issue or open one before submitting the PR.
For new features, broad refactors, or architectural changes, start a
conversation with the maintainers before investing in implementation.

## Ways to Contribute

- [Report a bug](https://github.com/ai-dynamo/dynamo/issues/new?template=bug_report.yml) with
  reproduction steps, expected and actual behavior, and relevant environment details.
- [Propose a feature](https://github.com/ai-dynamo/dynamo/issues/new?template=feature_request.yml)
  before beginning implementation.
- Browse [good first issues](https://github.com/ai-dynamo/dynamo/labels/good-first-issue) and
  [help wanted issues](https://github.com/ai-dynamo/dynamo/labels/help-wanted).
- Improve explanations, examples, tutorials, and API documentation.
- Review pull requests or answer questions in the community channels.
- For changes to public APIs or architecture, start a
  [Dynamo Enhancement Proposal (DEP)](https://github.com/ai-dynamo/dynamo/issues/new?template=dep.yml).

## Contribution Guides

The contributor guides separate the end-to-end process from reference material:

- [Getting Started](getting-started.mdx) is a tutorial for setting up a fork, preparing
  a development environment, and creating a signed first commit.
- [Contribution Flow](contribution-flow.mdx) explains issue-first changes, pull request
  submission, continuous integration (CI), and review.
- [Code Quality](code-quality.md) collects code style, testing, pre-commit, and commit
  message conventions.
- [DCO and Licensing](dco-and-licensing.md) explains sign-off requirements and how to
  verify or repair commits.

## Join the Community

- [CNCF Slack (`#ai-dynamo`)](https://slack.cncf.io)
- [Discord](https://discord.gg/D92uqZRjCZ)
- [GitHub Discussions](https://github.com/ai-dynamo/dynamo/discussions)
- [Office Hours](https://www.youtube.com/playlist?list=PL5B692fm6--tgryKu94h2Zb7jTFM3Go4X)
- [Contributor Hub](https://ai-dynamo.org/contributing.html)
- [Community and SIG calendar](https://ai-dynamo.org/)
- [ai-dynamo Community Drive / SIGs](https://drive.google.com/drive/folders/1uPTmlnieH__y1g-00hbzdXOH2qyI55_d)
- [Dynamo Day Recordings](https://nvevents.nvidia.com/dynamoday)

## Community Standards

All participants must follow the
[Code of Conduct](https://github.com/ai-dynamo/dynamo/blob/main/CODE_OF_CONDUCT.md). By contributing,
you agree that your contribution is licensed under the
[Apache 2.0 License](https://github.com/ai-dynamo/dynamo/blob/main/LICENSE).

## Acknowledgements

Dynamo is informed by prior open-source work from vLLM, SGLang, DistServe, Mooncake, AIBrix, and BentoML.
