{#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#}
# Resolve the wheel dependencies without changing the installed backend versions.
RUN {{ aisim_python }} - <<'PY'
import importlib.metadata as metadata
from pathlib import Path

names = sorted({dist.metadata["Name"] for dist in metadata.distributions() if dist.metadata["Name"]})
Path("/tmp/aisim-constraints.txt").write_text(
    "".join(f"{name}=={metadata.version(name)}\n" for name in names)
)
PY
RUN {{ aisim_installer }} --constraint /tmp/aisim-constraints.txt \
        --find-links /opt/dynamo/wheelhouse \
        /opt/dynamo/wheelhouse/ai_dynamo*any.whl \
        /opt/dynamo/wheelhouse/aisim-*.whl && \
    rm /tmp/aisim-constraints.txt && \
    aisimulate --version && \
    {{ aisim_python }} -c 'import dynamo.replay.simulation'
