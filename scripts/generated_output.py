# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decide whether a generated text output is current, and write it.

The repository's generators share these two steps; each keeps its own loop,
messages, and exit status. Both work on UTF-8 bytes. ``Path.read_text``
translates CRLF to LF, so comparing decoded text lets an output with CRLF line
endings pass as unchanged (and ``--check`` as fresh) without ever being
rewritten. Writing bytes keeps every output LF on every platform, as
``.gitattributes`` requires.

Callers outside this directory add it to ``sys.path`` before importing.
"""

from __future__ import annotations

from pathlib import Path


def is_current(path: Path, text: str, *, strict: bool = True) -> bool:
    """Return whether ``path`` holds exactly ``text`` encoded as UTF-8.

    What a missing output means is the caller's decision: this reads ``path``
    unconditionally, so ``FileNotFoundError`` and ``IsADirectoryError``
    propagate. With ``strict``, existing bytes that are not valid UTF-8 raise
    ``UnicodeDecodeError``; otherwise they are just stale.
    """
    data = path.read_bytes()
    if data == text.encode("utf-8"):
        return True
    if strict:
        data.decode("utf-8")
    return False


def write(path: Path, text: str, *, parents: bool = False) -> int:
    """Write ``text`` to ``path`` as UTF-8 bytes and return the byte count.

    ``parents`` creates missing parent directories first.
    """
    data = text.encode("utf-8")
    if parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data)
