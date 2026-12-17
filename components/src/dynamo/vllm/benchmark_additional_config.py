# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM ``additional_config`` that keeps the benchmark settings out of the
compile cache key.

vLLM hashes ``additional_config`` into the torch.compile cache key. The
benchmark settings (mode, output path, sample counts, timeout) only drive the
scheduler, so hashing them gave every benchmark run, and each role, a cold
compile. vLLM hashes only ``compile_factors()`` of a config that provides it.
"""

from typing import Any

BENCHMARK_KEY = "benchmark"


class CompileNeutralAdditionalConfig(dict):
    """A dict whose compile factors leave out the benchmark settings."""

    def compile_factors(self) -> dict[str, Any]:
        return {k: v for k, v in self.items() if k != BENCHMARK_KEY}
