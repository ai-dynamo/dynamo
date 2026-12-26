# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry runtime benchmark settings alongside vLLM's additional config."""

from typing import Any


class BenchmarkAdditionalConfig(dict[str, Any]):
    """Store benchmark settings outside the entries that vLLM hashes."""

    def __init__(
        self, additional_config: dict[str, Any], benchmark: dict[str, Any]
    ) -> None:
        super().__init__(additional_config)
        self.pop("benchmark", None)
        self.benchmark = benchmark


def get_benchmark_config(additional_config: dict[str, Any]) -> Any:
    if isinstance(additional_config, BenchmarkAdditionalConfig):
        return additional_config.benchmark
    return additional_config.get("benchmark")
