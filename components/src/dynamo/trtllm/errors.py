# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify TRT-LLM request errors: grammar rejections, engine death and KV transfer."""

import re

from tensorrt_llm.executor.utils import RequestError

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

    Call only before output begins. Compiler locations may include an absolute
    path, and xgrammar may append a stack trace after the diagnostic line.
    """
    if _COMPILATION_REJECTION.fullmatch(error_msg.partition("\n")[0]):
        return InvalidArgument(error_msg)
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


# TRT-LLM's disaggregation coordinator (_fail_transfer_requests) fails a decode
# request with one of these messages when the KV cache from its prefill did not
# arrive. Multi-rank attention-DP workers fail it in handle_errors_synced with
# the second one. Until RequestError carries a typed code, the prefix is the signal.
_KV_TRANSFER_FAILURE_PREFIXES = (
    "Error in kv cache transfer for generation requests",
    "Disagg KV cache transfer error",
)


def reports_kv_transfer_failure(error: RequestError) -> bool:
    """Whether the engine failed this decode request because its KV transfer failed."""
    return str(error).startswith(_KV_TRANSFER_FAILURE_PREFIXES)
