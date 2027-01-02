<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent instructions — docs content and placement

This directory holds every page on the Dynamo docs site. It covers **where a page goes**;
[`../AGENTS.md`](../AGENTS.md) covers **how a page is written** (SPDX, frontmatter, callouts, links),
and the [documentation style guide](community/contributing/documentation/documentation-style-guide.md)
is the full standard. Read all three before adding a page.

The site is tab-based. Placing a page in the wrong tab is the most common and most expensive mistake
here, because the fix is a move plus a redirect.

## Tabs

Nine tabs. The nav, not the directory tree, decides which tab a page appears in: files stay in
their directories, and a tab can list pages from several directories. Use this table to pick the
directory for a new page, then add it to the tab's section in `docs/fern/index.yml`.

| Tab (nav key) | Holds | Directories for new pages |
|---|---|---|
| Home (`home`) | The landing page. Do not add pages here. | `home/` |
| Deployment (`deployment`) | Installing Dynamo and deploying a model or feature. Two variants: **Kubernetes** and **Local**. | `kubernetes/` (Kubernetes variant), `cli/` (Local variant) |
| Recipes (`recipes`) | Model recipes, topic-first examples, feature benchmarks | `recipes/` |
| Use Cases (`use-cases`) | Workload-shaped guides (agents, multimodal, diffusion, RL) | `use-cases/` |
| Architecture (`architecture`) | How each part of Dynamo works, how to configure, verify, troubleshoot, and extend it, and design documents | `developer-guide/` (mostly `developer-guide/knowledge-base/`) |
| Operations (`operations`) | Running an existing deployment: observe, recover, tune, secure | `kubernetes/operations/`, `kubernetes/fault-tolerance/`, `cli/operations/`, `operations/` |
| Reference (`reference`) | Exact contracts: APIs, CRDs, flags, metrics, releases, compatibility | `reference/`, `enterprise/` |
| Blog (`blog`) | Dated posts under a year directory | `blog/` |
| Community & Contributing (`community`) | Contributing, governance, community process, agent skills | `community/`, `agent-skills/` |

Some existing pages are listed in a tab other than their directory suggests (for example the
Tool Calling pages under `use-cases/` appear in the Architecture tab, and some `reference/observability/`
pages appear in Operations). Leave them where they are; their URLs come from the nav.

## The Kubernetes / Local split

`kubernetes/` and `cli/` are **parallel guides for two different readers**, not a topic hierarchy.
They are the Kubernetes and Local variants of the Deployment tab.
They share most section names:

```text
kubernetes/  getting-started  installation  model-deployment  kv-aware-routing
             disaggregated-serving  kv-cache-offloading  operations
             fault-tolerance  auto-deployment        <- Kubernetes only

cli/         getting-started  installation  model-deployment  kv-aware-routing
             disaggregated-serving  kv-cache-offloading  operations
```

A feature page belongs to the surface its instructions target:

- Manifests, Helm, CRDs, operator behavior, or `kubectl` → `kubernetes/`.
- `dynamo` / `python3 -m dynamo.*` commands, local processes, env vars → `cli/`.
- Both, in substance → **two pages**, one per tab, each complete for its reader. Do not write one
  page that branches on deployment surface halfway through, and do not cross-link a CLI reader into
  the Kubernetes tab for a step they need.
- Neither — the contract itself, independent of how it is launched → `reference/`.

## Choosing a tab

Work down this list and stop at the first match:

1. Is it an exact contract (flag, field, endpoint, metric, CRD, version matrix)? → `reference/`
2. Is it a dated announcement or narrative post? → `blog/`
3. Is it about contributing to Dynamo itself? → `community/`
4. Is it a model recipe, a deployment example, or a benchmark? → `recipes/`. Follow
   [`recipes/_catalog/README.md`](recipes/_catalog/README.md) for model recipes and benchmarks, or
   [`recipes/examples/_catalog/README.md`](recipes/examples/_catalog/README.md) for source-file examples.
   Each is a triple (page + catalog entry + nav), never a lone file.
5. Is it organized around a workload rather than a deployment step? → `use-cases/`
6. Is it about one part of Dynamo (router, KV cache, NIXL, engines, planner, frontend, and so on):
   how it works, or how to configure, verify, troubleshoot, or extend it? → `developer-guide/`,
   listed in that part's section of the Architecture tab.
7. Does it run against a deployment that already exists (observe, recover, tune, secure)? →
   `kubernetes/operations/`, `kubernetes/fault-tolerance/`, or `cli/operations/`, listed in
   Operations.
8. Otherwise it installs Dynamo or deploys a model or feature → `kubernetes/` or `cli/` per the
   split above, listed in the matching Deployment variant.

Then place the file next to the **nearest existing page on the same topic** within that tab, and
reuse that sibling's subdirectory. Read `docs/fern/index.yml` for the live structure; the section
lists in this file are a snapshot and will drift.

Prefer extending an existing page over adding a new one. A new page has to earn a nav slot.

## Navigation

`docs/fern/index.yml` is the source of truth and the only place a page becomes reachable. A page not
in the nav is dead content.

- The file opens with a `tabs:` map (`display-name`, `icon`, and either `slug:` or `skip-slug: true`),
  then a `navigation:` list of `- tab: <key>` entries, each with a `layout:`.
- Under `layout:`, content is either a `- section:` with `contents:` (sections nest) or a bare
  `- page:`. Sections are marked by a banner comment:
  `# ==================== <Section> ====================`.
- `path:` is relative to `docs/fern/`, so it always starts with `pages/`.
- `- link:` points at a URL instead of a file. Do not use it to list another tab's page in a
  sidebar; reference that page in the text of the section's overview instead.
- A `- section:` with `path:` opens that page when the reader clicks the label, and the page is
  served at the section's URL. Every section with its own overview should use this. Do not combine
  `path:` with `skip-slug: true`: the page would land at the tab root.
- Page keys worth knowing: `slug:` overrides the label-derived slug, `hidden: true` keeps a page
  reachable by URL but off the sidebar, `collapsed: open-by-default` expands a section, `icon:` sets
  the sidebar glyph.

### URLs and redirects

A page's URL is built by joining the slug of each nav level that contributes one: tab, then section
(sections nest), then the page. Slugs come from the `- page:` / `- section:` **label**, not the file
path, unless an explicit `slug:` overrides it. A level carrying `skip-slug: true` contributes no
segment — but its children still do, so a page under a skip-slug tab lands under its *section* slug,
not at the site root. `pages/developer-guide/advanced-customizations/building-from-source.md` serves
at `/dynamo/dev/advanced-customizations/building-from-source`: the tab is skipped, the section is
not.

Two consequences:

- Renaming a `- page:` label changes the URL even when the file does not move.
- Moving a file between directories changes nothing unless the label, section, or tab changes.

Redirect only when the URL actually changes — a tab, section, label, or explicit `slug:` moved. A
file-only `git mv` that leaves all four alone needs no redirect, and adding one produces a
self-redirect or points at a slug that does not exist. When the URL does change, or when a page is
deleted, add a **dev-scoped** redirect to `redirects:` in `docs/fern/docs.yml` (`/dynamo/dev/<old>`
→ `/dynamo/dev/<new>`). Do not redirect the unversioned or `/dynamo/latest/` forms — those serve a
frozen release snapshot that `main` edits do not touch, and a redirect there breaks a working URL.

Deleting a page also orphans any redirect that already pointed at it. Before removing a page, grep
`docs/fern/docs.yml` for its URL as a `destination:` and retarget every hit.

## Assets and translations

- Images live in `docs/fern/assets/img/`, referenced by a relative path from the page
  (`../../../assets/img/<name>.svg`) with descriptive alt text. Blog posts use their own
  `blog/_assets/` tree instead.
- Chinese translations mirror the English page at
  `docs/fern/translations/zh-CN/pages/<same relative path>` — same file name, same SPDX header,
  Chinese frontmatter, no body `# H1`. Fern's native localization pairs them and falls back to
  English for untranslated pages. Translate prose only: code, flags, and product names
  (vLLM / SGLang / TensorRT-LLM) stay verbatim. A stale translation is worse than a missing one.

## Validate

```bash
python3 docs/fern/scripts/docs_lint.py --scan docs              # SPDX, frontmatter, links, nav coverage
fern check                                            # nav + frontmatter structure
fern docs broken-links                                # link resolution
python3 docs/fern/pages/recipes/_catalog/validate.py  # recipe or benchmark changes only
```

The first three mirror the pre-merge jobs — `Docs Lint`, `Fern Configuration Check`, and
`Fern Broken Links Check`. The catalog validator runs in the `Recipe Check` job for any `_catalog/`
change; run it locally first.
