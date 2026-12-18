// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { hasBackendCompatibility } from "../components/compatibility.ts";
import { CURRENT_VERSION, RELEASES } from "../components/releases.data.ts";

const releases = RELEASES.filter(hasBackendCompatibility);

test("saved preview versions retain their own backend pins", () => {
  const preview = releases.find((release) => release.version === "v1.1.0-dev.2");
  assert.equal(preview?.pins.trtllm, "1.3.0rc9");
  assert.ok(releases.some((release) => release.version === "v1.2.0-deepseek-v4-dev.2"));
});

test("frontend-only patches are not backend choices", () => {
  assert.ok(releases.some((release) => release.version === CURRENT_VERSION));
  assert.ok(!releases.some((release) => release.version === "v1.7.1.post1"));
});

test("a release needs an engine pin to be a backend choice", () => {
  assert.equal(hasBackendCompatibility({ version: "v0.0.1", kind: "patch" }), false);
});

test("the generated backend pins table lists the same releases as the selector", () => {
  const page = readFileSync(new URL("../pages/reference/general/compatibility.mdx", import.meta.url), "utf8");
  const table = page.split("\n\n").find((block) => block.startsWith("| Dynamo | Type | SGLang |"));
  assert.ok(table, "missing backend pins table");
  const versions = Array.from(table.matchAll(/^\| (v[^ ]+) \|/gm), ([, version]) => version);
  assert.deepEqual(versions, releases.map((release) => release.version));
});
