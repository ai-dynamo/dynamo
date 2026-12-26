# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the vLLM omni handler tests.

The image loaders and the audio handler read the media URL policy from the
environment when they are built. With an ambient
``DYN_MM_ALLOW_REMOTE_URLS=0``, every ``http(s)://`` reference would be refused
before the mocked fetch or the address check the tests exercise. A test that
wants remote URLs disabled sets the variable itself with ``monkeypatch``.
"""

import pytest


@pytest.fixture(autouse=True)
def _default_remote_url_policy(monkeypatch):
    monkeypatch.delenv("DYN_MM_ALLOW_REMOTE_URLS", raising=False)
