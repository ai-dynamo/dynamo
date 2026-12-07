# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import requests

from tests.serve.conftest import (
    HF_INPAINT_IMG_URL,
    MULTIMODAL_IMG_URL,
    get_multimodal_test_image_bytes,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.unit,
]


@pytest.fixture
def hf_test_image():
    return get_multimodal_test_image_bytes("red")


@pytest.mark.parametrize("url", [MULTIMODAL_IMG_URL, HF_INPAINT_IMG_URL])
def test_image_server_get_and_range(url, request, hf_test_image):
    request.node.add_marker("hf_test_image")
    request.getfixturevalue("image_server")

    image = (
        hf_test_image
        if url == HF_INPAINT_IMG_URL
        else get_multimodal_test_image_bytes()
    )
    full = requests.get(url, timeout=5)
    assert full.status_code == 200
    assert full.headers["Content-Type"] == "image/png"
    assert full.content == image

    partial = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=5)
    assert partial.status_code == 206
    assert partial.headers["Content-Range"] == f"bytes 0-7/{len(image)}"
    assert partial.headers["Accept-Ranges"] == "bytes"
    assert partial.content == image[:8]
