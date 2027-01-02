# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify TRT-LLM request errors: grammar rejections, engine death and KV transfer."""

import re

from tensorrt_llm.executor.utils import RequestError

from dynamo.common.utils.structured_output_errors import (
    INVALID_STRUCTURED_OUTPUT_MESSAGE,
)
from dynamo.llm.exceptions import InvalidArgument

try:
    from tensorrt_llm.executor.utils import EngineDeadError
except ImportError:  # Older TRT-LLM releases do not define it.
    EngineDeadError = None

# Temporary workaround until TRT-LLM preserves a typed error or code across the
# executor boundary. The guided-decoding prefix alone also covers engine bugs.
# Recognize only xgrammar's unsupported schema type and unclosed character class.
_COMPILATION_REJECTION = re.compile(
    r"^Guided decoding error: (?:\[\d{2}:\d{2}:\d{2}\] )?(?:[^\n]*[/\\])?"
    r'(?:json_schema_converter\.cc:\d+: Unsupported type "[^"\n]*"'
    r"|regex_converter\.cc:\d+: Regex parsing error at position \d+: Unclosed '\[')$"
)


def guided_decoding_error_to_invalid_argument(error_msg: str) -> InvalidArgument | None:
    """Classify known compiler diagnostics; leave ambiguous failures as server errors.

    Call only before output begins. The public message is fixed because the
    diagnostic carries a compiler path and may end in a stack trace; the caller
    logs the full text.
    """
    if _COMPILATION_REJECTION.fullmatch(error_msg.partition("\n")[0]):
        return InvalidArgument(INVALID_STRUCTURED_OUTPUT_MESSAGE)
    return None


# TRT-LLM's executor sends this prefix to every pending request when its event
# loop dies; until RequestError carries a typed code, the prefix is the signal.
_EVENT_LOOP_FAILURE_PREFIX = "Event loop terminated with error:"


def reports_engine_death(error: BaseException) -> bool:
    """Whether the error means the whole engine failed, not just this request."""
    if EngineDeadError is not None and isinstance(error, EngineDeadError):
        return True
    return isinstance(error, RequestError) and str(error).startswith(
        _EVENT_LOOP_FAILURE_PREFIX
    )


# Match specific KV transfer diagnostics until the engine exposes a typed code.
_KV_TRANSFER_FAILURE_PREFIXES = (
    "Error in kv cache transfer for generation requests",
    "Disagg KV cache transfer error",
    "Request timed out (KV transfer)",
)


def reports_kv_transfer_failure(error: RequestError) -> bool:
    """Whether the engine failed this decode request because its KV transfer failed."""
    return str(error).startswith(_KV_TRANSFER_FAILURE_PREFIXES)
