// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Release } from "./releases.data";

export function hasBackendCompatibility({ partial, kind, pins }: Release): boolean {
  // Partial previews ship backend images. Frontend-only patches inherit the
  // base release's pins but do not ship those images.
  if (!partial) return true;
  return (kind === "platform-preview" || kind === "model-build") &&
    Boolean(pins?.sglang || pins?.trtllm || pins?.vllm);
}
