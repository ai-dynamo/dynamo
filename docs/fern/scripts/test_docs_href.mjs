// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import test from "node:test";
import { compareSemver, isVersionAtLeast, parseDocsContext, resolveDocsHref } from "../components/docsHref.ts";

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
  assert.equal(ARTICLES.length, 11);
  for (const article of ARTICLES) {
    assert.match(article.href, /^\/dynamo\/digest\/[a-z0-9-]+$/, article.title);
    assert.match(article.minVersion, /^\d+\.\d+\.\d+$/, article.title);
    assert.equal(resolveDocsHref("/dynamo/zh-CN/v1.7.0/digest", article.href),
      article.href.replace("/dynamo/", "/dynamo/zh-CN/v1.7.0/"));
  }
});

test("pinned digests show only the articles that release published", () => {
  const expected = [
    [4, ["/dynamo/v1.1.1/digest"]],
    [6, ["/dynamo/v1.2.0/digest", "/dynamo/v1.3.0/digest", "/dynamo/v1.4.0/digest", "/dynamo/v1.4.2/digest"]],
    [7, ["/dynamo/v1.5.0/digest", "/dynamo/v1.5.1/digest"]],
    [8, ["/dynamo/v1.6.0/digest", "/dynamo/v1.6.2/digest"]],
    [9, ["/dynamo/v1.7.0/digest", "/dynamo/v1.7.1/digest"]],
    [11, ["/dynamo/v1.8.0/digest", "/dynamo/zh-CN/v1.8.0/digest"]],
  ];
  for (const [count, paths] of expected) {
    for (const path of paths) {
      assert.equal(filterArticlesForPathname(path, CURRENT_VERSION).length, count, path);
    }
  }
  assert.deepEqual(slugs(filterArticlesForPathname("/dynamo/v1.1.1/digest", "v1.8.0")),
    ["tokenspeed-day-0", "agentic-harnesses", "agentic-inference", "flash-indexer"]);
});

test("Latest follows the current release and only dev shows future articles", () => {
  for (const path of ["/dynamo/digest", "/dynamo/latest/digest"]) {
    assert.equal(filterArticlesForPathname(path, "v1.8.0").length, 11, path);
  }
  const future = { ...ARTICLES[0], href: "/dynamo/digest/future-post", minVersion: "1.9.0" };
  const articles = [...ARTICLES, future];
  for (const path of ["/dynamo/digest", "/dynamo/latest/digest", "/dynamo/v1.8.0/digest"]) {
    assert.ok(!slugs(filterArticlesForPathname(path, "v1.8.0", articles)).includes("future-post"), path);
  }
  for (const path of ["/dynamo/dev/digest", "/dynamo/zh-CN/dev/digest"]) {
    assert.equal(filterArticlesForPathname(path, "v1.8.0", articles).length, 12, path);
  }
});

const SCOPED = [
  "WelcomeHero.tsx", "ReleaseHeader.tsx", "BlogLanding.tsx", "blog.data.ts", "CommunityLanding.tsx",
  "TagLookup.tsx", "UpgradePanel.tsx", "RunsWhereWizard.tsx", "ReleaseTimeline.tsx",
];
const read = (name) => readFileSync(new URL(`../components/${name}`, import.meta.url), "utf8");

for (const name of SCOPED) {
  test(`${name} has no hardcoded dev links`, () => {
    const source = read(name);
    assert.ok(!source.includes("/dynamo/dev/"), `${name} links to dev`);
    if (name !== "blog.data.ts") {
      assert.match(source, /import { VersionedLink(?:, useDocsPathname)? } from "\.\/VersionedLink"/);
      assert.doesNotMatch(source, /<a\b[^>]*href=["{`]*\/dynamo/, `${name} renders a raw site anchor`);
    }
  });
}

test("only BlogLanding becomes a client component and it reads the shared data", () => {
  for (const name of ["CommunityLanding.tsx", "TagLookup.tsx", "UpgradePanel.tsx", "RunsWhereWizard.tsx", "ReleaseTimeline.tsx"]) {
    assert.doesNotMatch(read(name), /^\s*"use client";/m, name);
  }
  const blog = read("BlogLanding.tsx");
  assert.match(blog, /^"use client";$/m);
  assert.match(blog, /import { ARTICLES, filterArticlesForPathname } from "\.\/blog\.data"/);
  assert.match(blog, /filterArticlesForPathname\(pathname \|\| "\/dynamo", CURRENT_VERSION, ARTICLES\)/);
  assert.equal(blog.match(/<VersionedLink[^>]*href=\{article\.href\}/g)?.length, 3);
  assert.ok(!blog.includes("const ARTICLES"));
});

for (const name of ["WelcomeHero", "ReleaseHeader"]) {
  test(`${name} uses neutral VersionedLink targets`, () => {
    const source = readFileSync(new URL(`../components/${name}.tsx`, import.meta.url), "utf8");
    assert.ok(!source.includes("/dynamo/dev/"), `${name} links to dev`);
    assert.match(source, /import { VersionedLink } from "\.\/VersionedLink"/);
    if (name === "WelcomeHero") {
      assert.match(source, /<VersionedLink[^>]*href="\/dynamo\/kubernetes"/);
    } else {
      assert.doesNotMatch(source, /^\s*"use client";/m);
      assert.match(source, /<VersionedLink[^>]*href="\/dynamo\/reference\/release-artifacts"/);
      assert.match(source, /<VersionedLink[^>]*href=\{tile\.href\}/);
      for (const page of ["deprecations", "known-issues"]) {
        assert.ok(source.includes(`/dynamo/reference/releases/${page}#\${versionAnchor}`));
      }
    }
  });
}
