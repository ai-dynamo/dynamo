# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify TRT-LLM request errors: grammar rejections and engine death."""

import json
import re
from typing import Any
from urllib.parse import unquote

from tensorrt_llm.executor.utils import RequestError

from dynamo.common.utils.guided_json import _decode_pointer_token
from dynamo.llm.exceptions import InvalidArgument

try:
    from tensorrt_llm.executor.utils import EngineDeadError
except ImportError:  # Older TRT-LLM releases do not define it.
    EngineDeadError = None

# Temporary workaround until TRT-LLM preserves a typed error or code across the
# executor boundary. The guided-decoding prefix alone also covers engine bugs.
# Recognize only xgrammar 0.2.8 rejections of the request's input: the schema
# parser's kInvalidSchema and kUnsatisfiableSchema errors, regex parse errors
# and EBNF syntax errors. Internal check failures from the same files stay
# server errors.
_COMPILATION_REJECTION = re.compile(
    r"^Guided decoding error: (?:\[\d{2}:\d{2}:\d{2}\] )?"
    # A rooted source path may contain spaces; a relative one may not, so the
    # token-accept wrapper ("Request 7 failed to accept ...") never matches.
    r"(?:(?:[A-Za-z]:)?[/\\][^\n]*[/\\]|\S*[/\\])?"
    r"(?:json_schema_converter\.cc:\d+: (?:"
    # xgrammar names the part it could not find, then the whole $ref.
    r"Cannot find field [^/\n]+ in (?P<missing_ref>#/[^\n]*)"
    r"|Schema 'false' cannot accept any value"
    r"|Schema should be an object or bool, but got [^\n]*"
    r"|Type should be a string"
    r"|type must be a string or an array of strings"
    r'|Unsupported type "[^"\n]*"'
    r"|\$ref must be a string"
    r"|(?:enum|anyOf|oneOf|allOf|prefixItems|required) must be an array"
    r"|enum array must not be empty"
    r"|(?:properties|patternProperties|propertyNames) must be an object"
    r"|propertyNames must be an object that validates string"
    r"|(?:items|unevaluatedItems) must be a boolean or an object"
    r"|prefixItems must be an array of objects or booleans"
    r"|prefixItems contains false"
    r"|Value must be a number"
    r"|Integer constraint must be a whole number"
    r"|multipleOf must be greater than 0"
    r"|range contains no multipleOf value"
    r"|exclusiveMinimum would cause integer overflow"
    r"|exclusiveMaximum would cause integer underflow"
    r"|Invalid range: (?:minimum greater than maximum|empty range)"
    r"|(?:maxLength|minItems|minContains|minProperties|maxProperties) must be an integer"
    r"|(?:maxItems|minProperties|maxProperties) must be a non-negative integer"
    r"|minLength must be an integer not exceeding \d+"
    r"|minItems and minContains must not exceed \d+"
    r"|minLength -?\d+ is greater than maxLength -?\d+"
    r"|min(?:Items|Properties) is greater than max(?:Items|Properties): -?\d+ > -?\d+"
    r"|maxItems is less than the number of prefixItems"
    r"(?:, but additional items are not allowed)?: -?\d+ < \d+"
    r"|minItems is greater than the number of prefixItems,"
    r" but additional items are not allowed: -?\d+ > \d+"
    r"|maxProperties is less than the number of required properties: -?\d+ < \d+"
    r"|minProperties is greater than the number of properties,"
    r" but additional properties aren't allowed: -?\d+ > \d+"
    r")"
    r"|regex_converter\.cc:\d+: Regex parsing error at position \d+: [^\n]+"
    r"|grammar_parser\.cc:\d+: "
    r"(?P<ebnf>EBNF (?:lexer|parser) error at line \d+, column \d+: [^\n]+))$"
)

# Matches the message vLLM returns for the same rejections. The diagnostic can
# echo request data, so it stays in the worker log.
INVALID_STRUCTURED_OUTPUT_MESSAGE = "Invalid structured-output constraint"


def _local_pointer_resolves(schema: Any, ref: str) -> bool:
    """Whether the JSON Pointer in ``ref`` ("#/...") names a value in ``schema``."""
    target = schema
    for encoded_token in unquote(ref[2:]).split("/"):
        token = _decode_pointer_token(encoded_token)
        if token is None:
            return False
        if isinstance(target, dict) and token in target:
            target = target[token]
        elif (
            isinstance(target, list) and token.isdecimal() and int(token) < len(target)
        ):
            target = target[int(token)]
        else:
            return False
    return True


def _submitted_schema(guided_decoding: dict[str, Any]) -> Any:
    schema = guided_decoding.get("json")
    if isinstance(schema, str):
        try:
            return json.loads(schema)
        except ValueError:
            return None
    return schema


def guided_decoding_error_to_invalid_argument(
    error_msg: str, guided_decoding: Any
) -> InvalidArgument | None:
    """Classify known compiler diagnostics; leave ambiguous failures as server errors.

    Call only before output begins with the request's ``guided_decoding``
    options. The caller logs the full message.
    """
    match = _COMPILATION_REJECTION.fullmatch(error_msg.partition("\n")[0])
    if match is None:
        return None
    if not isinstance(guided_decoding, dict):
        return None
    # xgrammar also lexes and parses the EBNF it generates from JSON schemas
    # and regexes, so an EBNF error is the client's only for a client grammar.
    if match["ebnf"] and guided_decoding.get("grammar") is None:
        return None
    # xgrammar does not decode ~ or % escapes or index arrays, so it reports
    # some valid references as missing. Confirm against the submitted schema.
    missing_ref = match["missing_ref"]
    if missing_ref is not None:
        schema = _submitted_schema(guided_decoding)
        if not isinstance(schema, dict) or _local_pointer_resolves(schema, missing_ref):
            return None
    return InvalidArgument(INVALID_STRUCTURED_OUTPUT_MESSAGE)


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
