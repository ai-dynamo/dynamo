# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression guard: the SGLang image ships no Python package without a self-checkout license.

The upstream SGLang runtime ships termplotlib (GPL-3.0-or-later), easydict
(LGPL-3.0-only) and portalocker 1.7.1 (PSF-2.0, through azure-identity 1.4.1 and
msal-extensions 0.2.2). sglang_runtime.Dockerfile removes the first two and moves
azure-identity to the line that no longer needs portalocker. This test keeps a
base-image bump or Dockerfile refactor from silently bringing any of them back.
"""

import importlib.metadata
import importlib.util

import pytest

pytestmark = [
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.pre_merge,
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
]

REMOVED = ("easydict", "termplotlib", "portalocker")


@pytest.mark.parametrize("name", REMOVED)
def test_package_not_installed(name):
    """The package must be neither importable nor installed anywhere on the path."""
    spec = importlib.util.find_spec(name)
    assert spec is None, (
        f"{name} is importable from {spec.origin}; the OSRB removal RUN in "
        "sglang_runtime.Dockerfile must remove it"
    )
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.distribution(name)


def _major_minor(version):
    return tuple(int(part) for part in version.split(".")[:2])


def test_azure_identity_does_not_need_portalocker():
    """azure-identity, when present, is on the line whose msal-extensions drops portalocker."""
    try:
        identity = importlib.metadata.version("azure-identity")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("azure-identity is not installed")
    extensions = importlib.metadata.version("msal-extensions")
    assert _major_minor(identity) >= (1, 25), f"azure-identity {identity} is too old"
    assert _major_minor(extensions) >= (
        1,
        3,
    ), f"msal-extensions {extensions} still requires portalocker"
