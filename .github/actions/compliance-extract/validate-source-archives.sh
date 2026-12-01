#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

source_root=${1:?source export directory required}
IFS=',' read -r -a platforms <<< "${2:?platform list required}"
for platform in "${platforms[@]}"; do
    archive="${source_root}/${platform//\//_}/sources.zip"
    if [ "${#platforms[@]}" -eq 1 ] && [ -s "${source_root}/sources.zip" ]; then
        archive="${source_root}/sources.zip"
    fi
    if [ ! -s "$archive" ]; then
        echo "ERROR: Missing or empty source archive for ${platform}: ${archive}" >&2
        exit 1
    fi
    printf 'Verified source archive: %s\n' "$archive"
done
