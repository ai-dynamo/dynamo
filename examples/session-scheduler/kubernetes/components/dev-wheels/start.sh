#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Installs the Dynamo wheels as the runtime image does, then runs the container's own command.
# The requirements come from PyPI, so the pod needs access to it or to a mirror.
set -euo pipefail

wheels=/model-cache/dynamo-wheels
install() { uv pip install --system --break-system-packages --no-deps "$@"; }

install --requirement "$wheels/requirements.vllm.txt"
install "$wheels"/ai_dynamo_runtime-*.whl "$wheels"/ai_dynamo-*.whl
exec "$@"
