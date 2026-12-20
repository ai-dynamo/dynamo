// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { compareSemver, isVersionAtLeast, parseDocsContext, resolveDocsHref } from "../components/docsHref.ts";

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
