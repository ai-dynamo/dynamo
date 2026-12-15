# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep xgrammar compiler diagnostics out of public structured-output errors."""

import re

# xgrammar's C++ log prefix, e.g. "[04:03:41] /project/cpp/json_schema_converter.cc:4944: ".
XGRAMMAR_LOG_PREFIX = re.compile(
    r"\[\d{2}:\d{2}:\d{2}\] (?:[A-Za-z]:[\\/][^\r\n]*?|[\\/][^\r\n]*?|\S+):\d+: "
)

INVALID_STRUCTURED_OUTPUT_MESSAGE = "Invalid structured-output constraint"


def has_xgrammar_compiler_location(message: str) -> bool:
    """Whether ``message`` carries an xgrammar compiler log location.

    Check before truncating: a cut can split the location in half.
    """
    return XGRAMMAR_LOG_PREFIX.search(message) is not None
