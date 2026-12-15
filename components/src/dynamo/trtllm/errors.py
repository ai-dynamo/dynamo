# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify TRT-LLM request errors: grammar rejections and engine death."""

import re

from tensorrt_llm.executor.utils import RequestError

from dynamo.llm.exceptions import InvalidArgument

try:
    from tensorrt_llm.executor.utils import EngineDeadError
except ImportError:  # Older TRT-LLM releases do not define it.
    EngineDeadError = None

# Temporary workaround until TRT-LLM preserves a typed error or code across the
# executor boundary. The guided-decoding prefix alone also covers engine bugs.
# Recognize only verified xgrammar rejections of the request's input; internal
# check failures from the same files stay server errors.
_COMPILATION_REJECTION = re.compile(
    r"^Guided decoding error: (?:\[\d{2}:\d{2}:\d{2}\] )?"
    # A rooted source path may contain spaces; a relative one may not, so the
    # token-accept wrapper ("Request 7 failed to accept ...") never matches.
    r"(?:(?:[A-Za-z]:)?[/\\][^\n]*[/\\]|\S*[/\\])?"
    r"(?:json_schema_converter\.cc:\d+: (?="
    r'Unsupported type "[^"\n]*"$'
    # xgrammar does not decode ~ or % escapes, so it can report a valid
    # reference that uses them as missing.
    r"|Cannot find field [^\n]+ in #[^\n~%]*$"
    r"|\$ref must be a string$"
    r"|Invalid range: (?:minimum greater than maximum|empty range)$"
    r"|minLength -?\d+ is greater than maxLength -?\d+$"
    r"|min(?:Items|Properties) is greater than max(?:Items|Properties): -?\d+ > -?\d+$"
    r"|enum array must not be empty$"
    r"|properties must be an object$"
    r"|items must be a boolean or an object$"
    r"|required must be an array$)"
    r"|regex_converter\.cc:\d+: (?=Regex parsing error at position \d+: )"
    r"|grammar_parser\.cc:\d+: "
    r"(?=EBNF (?:lexer|parser) error at line \d+, column \d+: ))"
    r"(?P<diagnostic>[^\n]+)"
)


def guided_decoding_error_to_invalid_argument(
    error_msg: str, grammar_requested: bool
) -> InvalidArgument | None:
    """Classify known compiler diagnostics; leave ambiguous failures as server errors.

    Call only before output begins. The returned message keeps the diagnostic
    and drops xgrammar's timestamp, source location and any stack trace; the
    caller logs the full message. xgrammar also lexes and parses the EBNF it
    generates from JSON schemas and regexes, so an EBNF error is the client's
    only when the request supplied the grammar.
    """
    match = _COMPILATION_REJECTION.fullmatch(error_msg.partition("\n")[0])
    if match is None:
        return None
    diagnostic = match["diagnostic"]
    if diagnostic.startswith("EBNF ") and not grammar_requested:
        return None
    return InvalidArgument(f"Guided decoding error: {diagnostic}")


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
