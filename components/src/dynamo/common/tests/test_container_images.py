# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from dynamo.common.container_images import derive_backend_image, derive_planner_image

pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]

NIGHTLY = "nvcr.io/nvidia/ai-dynamo/dynamo-planner-nightly:20261130-9f1f082"
MIRROR = "registry.example.test/mirror/dynamo-planner-nightly:20261130-9f1f082-efa"


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        ("vllm", "nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261130-9f1f082"),
        ("sglang", "nvcr.io/nvidia/ai-dynamo/sglang-runtime-nightly:20261130-9f1f082"),
        (
            "trtllm",
            "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime-nightly:20261130-9f1f082",
        ),
    ],
)
def test_backend_image_keeps_the_nightly_repository(backend, expected):
    assert derive_backend_image(NIGHTLY, backend) == expected


def test_backend_image_keeps_the_nightly_repository_on_a_mirror():
    assert (
        derive_backend_image(MIRROR, "vllm")
        == "registry.example.test/mirror/vllm-runtime-nightly:20261130-9f1f082-efa"
    )


@pytest.mark.parametrize("image", [NIGHTLY, MIRROR])
def test_planner_image_of_a_nightly_planner_is_unchanged(image):
    assert derive_planner_image(image) == image


def test_nightly_runtime_derives_the_nightly_planner():
    runtime = "nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261130-9f1f082"
    assert (
        derive_planner_image(runtime)
        == "nvcr.io/nvidia/ai-dynamo/dynamo-planner-nightly:20261130-9f1f082"
    )


def test_stable_images_are_unchanged_by_the_nightly_rule():
    stable = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"
    assert (
        derive_backend_image(stable, "vllm")
        == "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0"
    )
    assert derive_planner_image(stable) == stable
