# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import campaign scripts in tests without changing ``sys.path`` for other tests."""

import importlib
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def import_script(name):
    """Import ``scripts/<name>.py`` and the scripts it imports at load time.

    The scripts directory is on ``sys.path`` only for the duration of the
    import. A test that reaches a script's deferred import adds the directory
    for that test with ``monkeypatch.syspath_prepend(str(SCRIPTS))``.
    """
    saved = list(sys.path)
    sys.path.insert(0, str(SCRIPTS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path[:] = saved
