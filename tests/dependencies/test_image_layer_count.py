# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runtime image stays well under Docker's 125-layer limit.

Docker's classic image store refuses to pull an image with more than 125
layers ("failed to register layer: max depth exceeded"). The build job counts
the layers of the pushed runtime image for each platform
(.github/scripts/count_image_layers.py) and passes the counts to the test
image as DYNAMO_RUNTIME_IMAGE_LAYERS, for example "amd64=80,arm64=80". A
process inside a container cannot count its own image layers.

This is a test, not a build step, so that the image is still pushed and the
other tests still run when the count is too high.
"""

import os

import pytest

# Keep equal to MAX_IMAGE_LAYERS in .github/scripts/count_image_layers.py.
# Docker's hard limit is 125; the margin leaves room for derived images.
MAX_IMAGE_LAYERS = 110
_ENV = "DYNAMO_RUNTIME_IMAGE_LAYERS"

# No framework marker here: tests/conftest.py skips an item when any framework
# marker it carries names an absent module. Each image lane gets its own
# single-marker entry point at the bottom of this file.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
]


def _parse(raw: str) -> dict[str, int]:
    counts = {}
    for item in raw.split(","):
        arch, sep, n = item.strip().partition("=")
        if not sep or not arch or not n.isdigit():
            raise ValueError(f"{_ENV}={raw!r}: expected entries like amd64=80")
        counts[arch] = int(n)
    return counts


def _check_image() -> None:
    raw = os.environ.get(_ENV, "").strip()
    if not raw:
        # In CI an empty value means the count step failed; do not pass silently.
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail(
                f"{_ENV} is empty: the build job did not count the image "
                "layers. Read its 'Count image layers' step."
            )
        pytest.skip(f"{_ENV} is not set; only CI test images carry it")
    counts = _parse(raw)
    over = {arch: n for arch, n in counts.items() if n > MAX_IMAGE_LAYERS}
    assert not over, (
        f"runtime image layers {over} are over the limit of {MAX_IMAGE_LAYERS} "
        f"(all platforms: {raw}). Docker's classic image store cannot pull an "
        "image with more than 125 layers. Merge RUN, COPY and similar steps in "
        "the runtime Dockerfile."
    )


@pytest.mark.vllm
def test_vllm_image_layer_count() -> None:
    _check_image()


@pytest.mark.sglang
def test_sglang_image_layer_count() -> None:
    _check_image()


@pytest.mark.trtllm
def test_trtllm_image_layer_count() -> None:
    _check_image()


@pytest.mark.triton
def test_triton_image_layer_count() -> None:
    _check_image()


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("amd64=80,arm64=80", {"amd64": 80, "arm64": 80}),
        ("default=22", {"default": 22}),
    ],
)
def test_parse_layer_counts(raw: str, expected: dict[str, int]) -> None:
    assert _parse(raw) == expected


@pytest.mark.parametrize("raw", ["amd64", "amd64=", "=80", "amd64=x"])
def test_parse_rejects_bad_value(raw: str) -> None:
    with pytest.raises(ValueError):
        _parse(raw)
