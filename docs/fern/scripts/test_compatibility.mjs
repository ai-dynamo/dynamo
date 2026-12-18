// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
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
