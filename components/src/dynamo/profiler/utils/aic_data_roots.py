# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep AIConfigurator and AISimulate on their own data in one process.

Both packages find their bundled systems and model configs through the same two
environment variables. Each sets them to its own directories the first time it
prices a step, unless they are already set. Without this guard, whichever package
ran first would point the other at its data for the rest of the process: a rapid
search followed by an AISimulate query would price that query on AIConfigurator's
frozen tables, and raise no error.
"""

from __future__ import annotations

import contextlib
import os
from importlib import resources

_DATA_ROOTS = {
    "AICONFIGURATOR_SYSTEMS_PATH": "systems",
    "AICONFIGURATOR_MODEL_CONFIGS_PATH": "model_configs",
}


class aic_data_roots(contextlib.ContextDecorator):
    """Point the shared variables at AIConfigurator's data for one call, then restore them.

    Wrap every call into ``aiconfigurator`` that prices a step or reads a system.
    Use it as a context manager or as a decorator.
    """

    def __enter__(self) -> None:
        package = resources.files("aiconfigurator_core")
        self._saved = {name: os.environ.get(name) for name in _DATA_ROOTS}
        for name, directory in _DATA_ROOTS.items():
            os.environ[name] = str(package / directory)

    def __exit__(self, *exc_info: object) -> None:
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
