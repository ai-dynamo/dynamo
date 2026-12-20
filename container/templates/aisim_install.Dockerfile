{#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#}
# Resolve wheel dependencies while keeping the installed backend and GPU packages.
RUN {{ aisim_python }} - <<'PY'
import importlib.metadata as metadata
import re
from pathlib import Path

protected = {
    "vllm", "sglang", "tensorrt-llm", "numpy", "transformers", "tokenizers",
    "pydantic", "pydantic-core", "protobuf", "xgrammar", "llguidance",
}
prefixes = (
    "torch", "triton", "nvidia-", "cuda-", "tensorrt", "nixl", "nccl",
    "flashinfer", "flash-attn", "cupy",
)
names = set()
for dist in metadata.distributions():
    name = dist.metadata["Name"]
    if name:
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized in protected or normalized.startswith(prefixes):
            names.add(name)
Path("/tmp/aisim-constraints.txt").write_text(
    "".join(f"{name}=={metadata.version(name)}\n" for name in sorted(names))
)
PY
RUN {{ aisim_installer }} --constraint /tmp/aisim-constraints.txt \
        --find-links /opt/dynamo/wheelhouse \
        /opt/dynamo/wheelhouse/ai_dynamo*any.whl \
        /opt/dynamo/wheelhouse/aisim-*.whl && \
    rm /tmp/aisim-constraints.txt && \
    aisimulate --version && \
    {{ aisim_python }} -c 'import dynamo.replay.simulation, aisim_core.sdk.memory.kv_cache, aisim.replay.dashboard'
