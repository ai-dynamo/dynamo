// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Release } from "./releases.data";

export function hasBackendCompatibility({ frontendOnly, pins }: Release): boolean {
  return !frontendOnly && Boolean(pins?.sglang || pins?.trtllm || pins?.vllm);
}
