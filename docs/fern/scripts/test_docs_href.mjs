// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import test from "node:test";
import {
  compareSemver,
  isVersionAtLeast,
  parseDocsContext,
  parseLatestVersionLabel,
  resolveDocsHref,
} from "../components/docsHref.ts";

// The components import each other without a file extension, as Fern expects.
registerHooks({
  resolve(specifier, context, next) {
    try {
      return next(specifier, context);
    } catch (err) {
      if (!specifier.startsWith(".")) throw err;
      return next(`${specifier}.ts`, context);
    }
  },
});

const { ARTICLES, filterArticlesForPathname } = await import("../components/blog.data.ts");
const { CURRENT_VERSION } = await import("../components/releases.data.ts");

const contexts = [
  ["/dynamo", "", null],
  ["/dynamo/", "", null],
  ["/dynamo/kubernetes/getting-started", "", null],
  ["/dynamo/reference/releases/v1-8-0", "", null],
  ["/dynamo/reference/releases/v1.8.0", "", null],
  ["/dynamo/v1-8-0", "", null],
  ["/dynamo/latest/home", "", "latest"],
  ["/dynamo/dev/kubernetes", "", "dev"],
  ["/dynamo/v1.8.0/reference/releases/v1-1-1", "", "v1.8.0"],
  ["/dynamo/v1.1.1/digest", "", "v1.1.1"],
  ["/dynamo/v-0-9-1/home", "", "v-0-9-1"],
  ["/dynamo/zh-CN/home", "zh-CN", null],
  ["/dynamo/zh-CN/latest", "zh-CN", "latest"],
  ["/dynamo/zh-CN/dev/home", "zh-CN", "dev"],
  ["/dynamo/zh-CN/v1.7.0/digest", "zh-CN", "v1.7.0"],
  ["/dynamo/zh-CN/v-0-7-0/", "zh-CN", "v-0-7-0"],
  ["/other/dynamo/dev", "", null],
];

test("only the initial site segments set the locale and version", () => {
  for (const [path, locale, version] of contexts) {
    assert.deepEqual(parseDocsContext(path), { locale, version }, path);
  }
});

test("neutral hrefs inherit the current context exactly once and keep suffix bytes", () => {
  for (const [path, locale, version] of contexts) {
    const base = ["/dynamo", locale, version].filter(Boolean).join("/");
    for (const suffix of [
      "", "/", "?dev#latest", "/kubernetes", "/reference/release-artifacts",
      "/reference/releases/deprecations#v180", "/reference/releases/v1-8-0",
      "/digest/flash-indexer?foo=1&foo=%2f+a#bar",
    ]) {
      const resolved = resolveDocsHref(path, `/dynamo${suffix}`);
      assert.equal(resolved, base + suffix, path);
      assert.equal(resolveDocsHref(path, resolved), resolved);
    }
  }
});

test("non-site links and explicit destinations stay unchanged", () => {
  for (const href of [
    "http://example.org/dynamo", "https://example.org", "//example.org/dynamo",
    "mailto:docs@example.org", "tel:123", "#top", "?foo=1", "relative", "/other",
    "/dynamo-tools", "/dynamo/dev/recipes/model-recipes", "/dynamo/latest?x=1",
    "/dynamo/zh-CN", "/dynamo/zh-CN/v1.8.0/home", "/dynamo/v1.1.1#top",
    "/dynamo/v-0-9-1/", "/dynamo/dev", "/dynamo/latest/home",
  ]) {
    assert.equal(resolveDocsHref("/dynamo/zh-CN/v1.7.0/digest", href), href);
  }
});

test("release comparison orders numeric tuples across slug formats", () => {
  assert.equal(compareSemver("v-0-9-1", "0.9.1"), 0);
  assert.equal(compareSemver("1.8.0", "v1.8.0"), 0);
  assert.ok(compareSemver("v1.10.0", "v1.9.0") > 0);
  assert.ok(compareSemver("v1.1.1", "v1.1.10") < 0);
  assert.ok(compareSemver("v-0-9-1", "v1.1.1") < 0);
});

test("only dev bypasses article minimums, Latest uses the supplied current release", () => {
  for (const path of ["/dynamo", "/dynamo/latest/digest", "/dynamo/zh-CN/digest"]) {
    assert.ok(isVersionAtLeast(path, "v1.8.0", "v1.8.0"));
    assert.ok(!isVersionAtLeast(path, "v1.9.0", "v1.8.0"));
    assert.ok(isVersionAtLeast(path, "v1.9.0", "v1.9.0"));
  }
  assert.ok(isVersionAtLeast("/dynamo/dev", "v1.9.0", "v1.8.0"));
  assert.ok(isVersionAtLeast("/dynamo/zh-CN/dev", "v2.0.0", "v1.8.0"));
});

test("pinned releases filter independently of Latest", () => {
  const versions = ["v-0-9-1", "v1.1.1", "v1.2.0", "v1.3.0", "v1.4.0", "v1.5.0", "v1.6.0", "v1.7.0", "v1.8.0", "v1.9.0"];
  for (const [i, active] of versions.entries()) {
    for (const [j, minimum] of versions.entries()) {
      assert.equal(isVersionAtLeast(`/dynamo/zh-CN/${active}/digest`, minimum, "v1.8.0"), i >= j,
        `${active} >= ${minimum}`);
    }
  }
});

const slugs = (articles) => articles.map((article) => article.href.replace("/dynamo/digest/", ""));

test("every article has a neutral digest href and a published minimum", () => {
  for (const article of ARTICLES) {
    assert.match(article.href, /^\/dynamo\/digest\/[a-z0-9-]+$/, article.title);
    assert.match(article.minVersion, /^\d+\.\d+\.\d+$/, article.title);
    assert.equal(resolveDocsHref("/dynamo/zh-CN/v1.7.0/digest", article.href),
      article.href.replace("/dynamo/", "/dynamo/zh-CN/v1.7.0/"));
  }
});

const publishedBy = (version) => ARTICLES.filter((article) => compareSemver(version, article.minVersion) >= 0).length;

test("pinned digests show only the articles that release published", () => {
  for (const version of ["v1.1.1", "v1.2.0", "v1.4.0", "v1.5.0", "v1.6.2", "v1.7.1", "v1.8.0"]) {
    for (const path of [`/dynamo/${version}/digest`, `/dynamo/zh-CN/${version}/digest`]) {
      assert.equal(filterArticlesForPathname(path, CURRENT_VERSION).length, publishedBy(version), path);
    }
  }
  const omitted = [
    ["v1.1.1", ["dynamo-snapshot-fast-startup", "dynosim-pareto-frontier"]],
    ["v1.4.0", ["agent-optimization-skills"]],
    ["v1.7.1", ["planner-retune"]],
  ];
  for (const [version, missing] of omitted) {
    const shown = slugs(filterArticlesForPathname(`/dynamo/${version}/digest`, "v1.8.0"));
    for (const slug of missing) assert.ok(!shown.includes(slug), `${version} shows ${slug}`);
  }
  assert.equal(filterArticlesForPathname("/dynamo/dev/digest", "v1.8.0").length, ARTICLES.length);
});

test("Latest follows the current release and only dev shows future articles", () => {
  for (const path of ["/dynamo/digest", "/dynamo/latest/digest"]) {
    assert.equal(filterArticlesForPathname(path, "v1.8.0").length, publishedBy("v1.8.0"), path);
  }
  const future = { ...ARTICLES[0], href: "/dynamo/digest/future-post", minVersion: "1.9.0" };
  const articles = [...ARTICLES, future];
  for (const path of ["/dynamo/digest", "/dynamo/latest/digest", "/dynamo/v1.8.0/digest"]) {
    assert.ok(!slugs(filterArticlesForPathname(path, "v1.8.0", articles)).includes("future-post"), path);
  }
  for (const path of ["/dynamo/dev/digest", "/dynamo/zh-CN/dev/digest"]) {
    assert.ok(slugs(filterArticlesForPathname(path, "v1.8.0", articles)).includes("future-post"), path);
    assert.equal(filterArticlesForPathname(path, "v1.8.0", articles).length, articles.length, path);
  }
});

test("the version switcher label yields the published Latest tag", () => {
  assert.equal(parseLatestVersionLabel("Latest (v1.8.0) Stable"), "v1.8.0");
  assert.equal(parseLatestVersionLabel("Latest (v1.10.2)"), "v1.10.2");
  assert.equal(parseLatestVersionLabel("  Latest(v2.0.0)\nStable"), "v2.0.0");
  for (const label of ["dev Beta", "v1.8.0", "Latest", "Latest (dev)", "Latest (1.8.0)", "NotLatest (v1.8.0)", ""]) {
    assert.equal(parseLatestVersionLabel(label), null, label);
  }
});

test("bare Latest follows the published tag when CURRENT_VERSION runs ahead", () => {
  const published = parseLatestVersionLabel("Latest (v1.7.1) Stable");
  for (const path of ["/dynamo/digest", "/dynamo/latest/digest"]) {
    const shown = slugs(filterArticlesForPathname(path, published));
    assert.equal(shown.length, publishedBy("v1.7.1"), path);
    assert.ok(shown.length < publishedBy("v1.8.0"), path);
    for (const article of ARTICLES.filter((a) => compareSemver("v1.7.1", a.minVersion) < 0)) {
      assert.ok(!shown.includes(slugs([article])[0]), `${path} shows ${article.href}`);
    }
  }
  assert.equal(filterArticlesForPathname("/dynamo/dev/digest", published).length, ARTICLES.length);
  assert.equal(filterArticlesForPathname("/dynamo/v1.8.0/digest", published).length, publishedBy("v1.8.0"));
});

const SCOPED = [
  "WelcomeHero.tsx", "ReleaseHeader.tsx", "BlogLanding.tsx", "blog.data.ts", "CommunityLanding.tsx",
  "TagLookup.tsx", "UpgradePanel.tsx", "RunsWhereWizard.tsx", "ReleaseTimeline.tsx",
];
const read = (name) => readFileSync(new URL(`../components/${name}`, import.meta.url), "utf8");

for (const name of SCOPED) {
  test(`${name} has no hardcoded dev links or raw site anchors`, () => {
    const source = read(name);
    assert.ok(!source.includes("/dynamo/dev/"), `${name} links to dev`);
    assert.doesNotMatch(source, /<a\b[^>]*href=["{`]*\/dynamo/, `${name} renders a raw site anchor`);
  });
}

test("BlogLanding is a client component and ReleaseHeader is not", () => {
  assert.match(read("BlogLanding.tsx"), /^"use client";$/m);
  assert.doesNotMatch(read("ReleaseHeader.tsx"), /^\s*"use client";/m);
});
