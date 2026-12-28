# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep xgrammar compiler diagnostics out of public structured-output errors."""

import re
from collections.abc import Iterator

# Scan each token once, so repeated incomplete locations cannot rescan a line.
_LOCATION_TOKEN = re.compile(
    r"(?P<timestamp>\[\d{2}:\d{2}:\d{2}\] )|(?P<line>:\d+: )|(?P<space>\s)"
)
_ROOTED_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|[\\/])")

INVALID_STRUCTURED_OUTPUT_MESSAGE = "Invalid structured-output constraint"


def _compiler_location_spans(message: str) -> Iterator[tuple[int, int]]:
    start = None
    path_start = 0
    rooted = False
    for token in _LOCATION_TOKEN.finditer(message):
        if token.lastgroup == "timestamp":
            if start is None or not rooted:
                start = token.start()
                path_start = token.end()
                rooted = _ROOTED_PATH.match(message, path_start) is not None
        elif start is not None:
            if token.lastgroup == "line":
                if token.start() > path_start:
                    yield start, token.end()
                start = None
            elif token.lastgroup == "space" and (not rooted or token.group() in "\r\n"):
                start = None


def strip_xgrammar_compiler_locations(message: str) -> str:
    """Remove compiler locations without changing the remaining diagnostic."""
    parts = []
    end = 0
    for start, stop in _compiler_location_spans(message):
        parts.append(message[end:start])
        end = stop
    parts.append(message[end:])
    return "".join(parts)


def has_xgrammar_compiler_location(message: str) -> bool:
    """Whether ``message`` carries an xgrammar compiler log location.

    Check before truncating: a cut can split the location in half.
    """
    return next(_compiler_location_spans(message), None) is not None
