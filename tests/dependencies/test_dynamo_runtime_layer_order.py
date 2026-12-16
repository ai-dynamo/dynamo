# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.parallel,
]


TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / "container/templates/dynamo_runtime.Dockerfile"
)


def _check_layer_order() -> None:
    runtime = TEMPLATE.read_text(encoding="utf-8").split(
        "FROM dynamo_base AS runtime\n", 1
    )[1]
    apt = runtime.index("apt-get install")
    first_wheel_builder_input = re.search(r"\bfrom=wheel_builder\b", runtime)
    if first_wheel_builder_input is None or apt >= first_wheel_builder_input.start():
        raise AssertionError(
            "Runtime APT layer must be independent of the wheel builder outputs"
        )


def test_apt_layer_does_not_depend_on_wheel_builder_outputs() -> None:
    if not TEMPLATE.is_file():
        pytest.skip("runtime Dockerfile template is not staged in this image")
    _check_layer_order()


if __name__ == "__main__":
    _check_layer_order()
