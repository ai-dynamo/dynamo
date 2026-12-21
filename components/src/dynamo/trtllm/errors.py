# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify TRT-LLM request errors: grammar rejections and engine death."""

import json
import re
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import unquote

from tensorrt_llm.executor.utils import RequestError

from dynamo.common.utils.guided_json import _decode_pointer_token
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
# Recognize only xgrammar 0.2.8 diagnostics that mean the request's schema,
# regex or grammar is invalid or unsatisfiable. xgrammar reports some valid
# schemas it cannot handle (boolean subschemas, a minimum of 1.5, very large
# bounds) and unsupported regex features with similar messages; those stay
# server errors, as do internal check failures from the same files.
_COMPILATION_REJECTION = re.compile(
    r"^Guided decoding error: (?:\[\d{2}:\d{2}:\d{2}\] )?"
    # A rooted source path may contain spaces; a relative one may not, so the
    # token-accept wrapper ("Request 7 failed to accept ...") never matches.
    r"(?:(?:[A-Za-z]:)?[/\\][^\n]*[/\\]|\S*[/\\])?"
    r"(?:json_schema_converter\.cc:\d+: (?:"
    r"Cannot find field [^/]+ in (?P<missing_ref>#/[\s\S]*)"
    r"|(?P<schema_shape>Schema should be an object or bool, but got [^\n]*"
    r"|Type should be a string"
    r"|type must be a string or an array of strings"
    r'|Unsupported type "[^"\n]*"'
    r"|\$ref must be a string"
    r"|(?:enum|anyOf|oneOf|allOf|prefixItems|required) must be an array"
    r"|(?:properties|patternProperties) must be an object"
    r"|(?P<items_shape>items must be a boolean or an object)"
    r"|unevaluatedItems must be a boolean or an object"
    r"|Value must be a number)"
    r"|(?P<nonpositive_multiple>multipleOf must be greater than 0)"
    r"|(?P<integer_bound>"
    r"(?:maxLength|minItems|minContains|minProperties|maxProperties) must be an integer"
    r"|(?:maxItems|minProperties|maxProperties) must be a non-negative integer)"
    r"|(?P<unsatisfiable>enum array must not be empty"
    r"|range contains no multipleOf value"
    r"|Invalid range: (?:minimum greater than maximum|empty range)"
    r"|minLength -?\d+ is greater than maxLength -?\d+"
    r"|min(?:Items|Properties) is greater than max(?:Items|Properties): -?\d+ > -?\d+"
    r"|minItems is greater than the number of prefixItems,"
    r" but additional items are not allowed: -?\d+ > \d+"
    r"|maxProperties is less than the number of required properties: -?\d+ < \d+"
    r"|minProperties is greater than the number of properties,"
    r" but additional properties aren't allowed: -?\d+ > \d+)"
    r")"
    r"|regex_converter\.cc:\d+: Regex parsing error at position \d+: (?:"
    r"Unclosed '\['|Unmatched '\)'|The parenthesis is not closed\."
    r"|Group modifier is not finished\.)"
    r"|grammar_parser\.cc:\d+: "
    r"(?P<ebnf>EBNF (?:lexer|parser) error at line \d+, column \d+: "
    r'(?:Rule "[^"\n]+" is not defined|Expect " in string literal)))$'
)

_INTEGER_BOUNDS = frozenset(
    (
        "maxLength",
        "minLength",
        "minItems",
        "maxItems",
        "minContains",
        "minProperties",
        "maxProperties",
    )
)
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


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
            isinstance(target, list)
            and _ARRAY_INDEX.fullmatch(token)
            and len(token) <= len(str(len(target)))
            and int(token) < len(target)
        ):
            target = target[int(token)]
        else:
            return False
    return True


def _iter_objects(value: Any) -> Iterator[dict[str, Any]]:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            yield item
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def _submitted_schema(guided_decoding: dict[str, Any]) -> Any:
    schema = guided_decoding.get("json")
    if isinstance(schema, str):
        try:
            return json.loads(schema)
        except ValueError:
            return None
    return schema


def _exact_numeric_schema(schema: Any) -> dict[str, Any] | None:
    if isinstance(schema, str):
        try:
            schema = json.loads(schema, parse_float=Decimal)
        except (ValueError, InvalidOperation):
            return None
    return schema if isinstance(schema, dict) else None


def _numeric_range_is_empty(schema: Any) -> bool:
    schema = _exact_numeric_schema(schema)
    if schema is None:
        return False
    # Parsed floats may have already lost the client's original precision.
    if any(
        isinstance(schema.get(key), float)
        or (isinstance(schema.get(key), Decimal) and not schema[key].is_finite())
        for key in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum")
    ):
        return False
    if schema.get("type") == "integer" and all(
        type(schema[key]) is int
        for key in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum")
        if key in schema
    ):
        return any(
            schema[lower] + (lower == "exclusiveMinimum")
            > schema[upper] - (upper == "exclusiveMaximum")
            for lower in ("minimum", "exclusiveMinimum")
            for upper in ("maximum", "exclusiveMaximum")
            if lower in schema and upper in schema
        )
    return any(
        schema[lower] > schema[upper]
        or (
            schema[lower] == schema[upper]
            and (lower == "exclusiveMinimum" or upper == "exclusiveMaximum")
        )
        for lower in ("minimum", "exclusiveMinimum")
        for upper in ("maximum", "exclusiveMaximum")
        if type(schema.get(lower)) in (int, Decimal)
        and type(schema.get(upper)) in (int, Decimal)
    )


def guided_decoding_error_to_invalid_argument(
    error_msg: str, guided_decoding: Any
) -> InvalidArgument | None:
    """Classify known compiler diagnostics; leave ambiguous failures as server errors.

    Call only before output begins with the request's ``guided_decoding``
    options. The caller logs the full message.
    """
    if not isinstance(guided_decoding, dict):
        return None
    schema = _submitted_schema(guided_decoding)
    # Older or unknown dialects can assign different meanings to these keywords.
    if isinstance(schema, dict) and any(
        "$schema" in node
        and node["$schema"]
        not in (
            "https://json-schema.org/draft/2020-12/schema",
            "https://json-schema.org/draft/2020-12/schema#",
        )
        for node in _iter_objects(schema)
    ):
        return None
    diagnostic, stack_separator, _ = error_msg.rpartition("\nStack trace:\n")
    candidates = [error_msg, error_msg.removesuffix("\n")]
    if stack_separator:
        candidates.extend((diagnostic, diagnostic.removesuffix("\n")))
    matches = [
        match
        for candidate in candidates
        if (match := _COMPILATION_REJECTION.fullmatch(candidate)) is not None
    ]
    if not matches:
        return None
    match = matches[0]
    if match["missing_ref"] is not None:
        if not isinstance(schema, dict):
            return None
        refs = {
            node.get("$ref")
            for node in _iter_objects(schema)
            if isinstance(node.get("$ref"), str)
        }
        correlated = [item for item in matches if item["missing_ref"] in refs]
        if len({item["missing_ref"] for item in correlated}) != 1:
            return None
        match = correlated[0]
    if match["schema_shape"]:
        if not isinstance(schema, dict):
            return None
        nodes = list(_iter_objects(schema))
        # A nested resource can make xgrammar resolve a different schema node.
        if any("$id" in node for node in nodes[1:]):
            return None
        # xgrammar can select a different node for pointers it does not support.
        if any(
            isinstance(ref := node.get("$ref"), str)
            and ref.startswith("#/")
            and any(
                not token or "~" in token or "%" in token or token.isdecimal()
                for token in ref[2:].split("/")
            )
            for node in nodes
        ):
            return None
        if match["items_shape"] and any(
            isinstance(node.get("items"), list) for node in nodes
        ):
            return None
    # xgrammar also lexes and parses the EBNF it generates from JSON schemas
    # and regexes, so an EBNF error is the client's only for a client grammar.
    if match["ebnf"] and guided_decoding.get("grammar") is None:
        return None
    if match["nonpositive_multiple"]:
        exact_schema = _exact_numeric_schema(guided_decoding.get("json"))
        divisor = exact_schema.get("multipleOf") if exact_schema else None
        if (
            divisor is None
            or type(divisor) not in (int, Decimal)
            or (isinstance(divisor, Decimal) and not divisor.is_finite())
        ):
            return None
        return (
            InvalidArgument(INVALID_STRUCTURED_OUTPUT_MESSAGE) if divisor <= 0 else None
        )
    missing_ref, integer_bound = match["missing_ref"], match["integer_bound"]
    unsatisfiable = match["unsatisfiable"]
    if missing_ref is None and integer_bound is None and unsatisfiable is None:
        return InvalidArgument(INVALID_STRUCTURED_OUTPUT_MESSAGE)
    if not isinstance(schema, dict):
        return None
    nodes = list(_iter_objects(schema))
    # A rejected child or one alternative can still allow valid output.
    if unsatisfiable is not None and (
        len(nodes) != 1
        or (
            schema.get("enum") != []
            and schema.get("type")
            not in ("string", "integer", "number", "array", "object")
        )
    ):
        return None
    # Keep integer bounds exact; xgrammar's double conversion can collapse them.
    if unsatisfiable in (
        "Invalid range: empty range",
        "Invalid range: minimum greater than maximum",
    ) and not _numeric_range_is_empty(guided_decoding.get("json")):
        return None
    if unsatisfiable == "range contains no multipleOf value":
        exact_schema = _exact_numeric_schema(guided_decoding.get("json"))
        if exact_schema is None or exact_schema.get("type") != "integer":
            return None
        keys = (
            "minimum",
            "exclusiveMinimum",
            "maximum",
            "exclusiveMaximum",
            "multipleOf",
        )
        if any(
            type(exact_schema[key]) is not int for key in keys if key in exact_schema
        ):
            return None
        divisor = exact_schema.get("multipleOf", 1)
        lower_bounds = [
            exact_schema[key] + (key == "exclusiveMinimum")
            for key in ("minimum", "exclusiveMinimum")
            if key in exact_schema
        ]
        upper_bounds = [
            exact_schema[key] - (key == "exclusiveMaximum")
            for key in ("maximum", "exclusiveMaximum")
            if key in exact_schema
        ]
        if divisor <= 0 or not lower_bounds or not upper_bounds:
            return None
        first_multiple = -(-max(lower_bounds) // divisor) * divisor
        if first_multiple <= min(upper_bounds):
            return None
    # Strict mode can close objects and arrays that the schema leaves open.
    if unsatisfiable is not None and (
        (
            unsatisfiable.startswith("minProperties is greater than the number")
            and schema.get("additionalProperties") is not False
        )
        or (
            unsatisfiable.startswith("minItems is greater than the number")
            and schema.get("items") is not False
        )
    ):
        return None
    # minContains has no effect without contains, but xgrammar uses it as minItems.
    if (
        unsatisfiable is not None
        and unsatisfiable.startswith("minItems is greater than")
        and "minContains" in schema
        and "contains" not in schema
    ):
        return None
    # xgrammar resolves every $ref from the document root, without array
    # indexes or ~ and % escapes, so it reports some valid references as
    # missing. Confirm the target is absent; a nested $id changes the base.
    if missing_ref is not None and (
        not any(node.get("$ref") == missing_ref for node in nodes)
        or any("$id" in node for node in nodes[1:])
        or _local_pointer_resolves(schema, missing_ref)
    ):
        return None
    # Whole-number floats and int32 overflow are compiler limitations.
    if (integer_bound is not None or unsatisfiable is not None) and any(
        (isinstance(node.get(key), float) and node[key].is_integer())
        or (isinstance(node.get(key), int) and node[key] > 2**31 - 1)
        for node in nodes
        for key in _INTEGER_BOUNDS
    ):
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
