/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * GENERATED FILE - DO NOT EDIT.
 * Written by docs/fern/scripts/gen_nightly_selector.py and gitignored;
 * the Fern docs workflow rebuilds it on every publish.
 */

export interface NightlyBackendBuild {
  backend: "sglang" | "trtllm" | "vllm";
  backendVersion: string;
  /** Newest nightly wheel that shipped this backend version, null when unpublished. */
  dynamo: string | null;
  date: string;
  /** Immutable NGC nightly tag, YYYYMMDD-<short sha>. */
  tag: string;
  /** Tip of main: the rolling *-runtime-nightly:latest tag points here. */
  latest?: boolean;
}

export interface NightlyBuild {
  version: string;
  date: string;
  packages: string[];
  note?: string;
}

export const NIGHTLY_BACKEND_BUILDS: NightlyBackendBuild[] = [
  { backend: "sglang", backendVersion: "1.0.0", dynamo: "1.9.0.dev20261212", date: "Dec 11, 2026", tag: "20261211-e7ebd6f", latest: true },
  { backend: "sglang", backendVersion: "0.5.23", dynamo: "1.9.0.dev20261205", date: "Dec 5, 2026", tag: "20261205-b8e416b" },
  { backend: "sglang", backendVersion: "0.5.22", dynamo: "1.7.0.dev20261103", date: "Nov 3, 2026", tag: "20261103-e37f0b9" },
  { backend: "trtllm", backendVersion: "1.4.0rc5", dynamo: "1.9.0.dev20261212", date: "Dec 11, 2026", tag: "20261211-e7ebd6f", latest: true },
  { backend: "trtllm", backendVersion: "1.4.0rc4", dynamo: "1.8.0.dev20261203", date: "Dec 3, 2026", tag: "20261203-9d6fc17" },
  { backend: "trtllm", backendVersion: "1.4.0rc3", dynamo: "1.8.0.dev20261123", date: "Nov 23, 2026", tag: "20261123-d8a5fba" },
  { backend: "vllm", backendVersion: "0.35.0", dynamo: "1.9.0.dev20261212", date: "Dec 11, 2026", tag: "20261211-e7ebd6f", latest: true },
  { backend: "vllm", backendVersion: "0.34.0", dynamo: "1.9.0.dev20261210", date: "Dec 10, 2026", tag: "20261210-e77b5d7" },
  { backend: "vllm", backendVersion: "0.33.0", dynamo: "1.8.0.dev20261123", date: "Nov 23, 2026", tag: "20261123-d8a5fba" },
];

export const NIGHTLY_BUILDS: NightlyBuild[] = [
  { version: "1.9.0.dev20261212", date: "Dec 12, 2026", packages: ["ai-dynamo", "ai-dynamo-runtime"] },
  { version: "1.9.0.dev20261211", date: "Dec 11, 2026", packages: ["ai-dynamo", "ai-dynamo-runtime"] },
  { version: "1.9.0.dev20261210", date: "Dec 10, 2026", packages: ["ai-dynamo", "ai-dynamo-runtime"] },
];

export default NIGHTLY_BACKEND_BUILDS;
