# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo sidecar for vLLM-Omni video generation (``/v1/videos``) on a stock
``vllm serve --omni``. Nothing here imports vLLM or torch, so the sidecar runs without a GPU.
"""
