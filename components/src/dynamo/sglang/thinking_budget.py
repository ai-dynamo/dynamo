# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

from dynamo.llm.exceptions import InvalidArgument

_U32_MAX = 2**32 - 1


def _create_reasoning_parser(model_type: str) -> Any:
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    return ReasoningParser(model_type=model_type)


def extract_thinking_budget(request: Mapping[str, Any]) -> int | None:
    stop_conditions = request.get("stop_conditions")
    if (
        isinstance(stop_conditions, Mapping)
        and stop_conditions.get("max_thinking_tokens") is not None
    ):
        value = stop_conditions["max_thinking_tokens"]
    elif request.get("thinking_token_budget") is not None:
        value = request["thinking_token_budget"]
    else:
        nvext = request.get("nvext")
        value = nvext.get("max_thinking_tokens") if isinstance(nvext, Mapping) else None

    if value is None:
        return None
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
        or value > _U32_MAX
    ):
        raise InvalidArgument(
            "thinking_token_budget must be an integer between 0 and 4294967295"
        )
    return value


def thinking_budget_requested(request: Mapping[str, Any]) -> bool:
    return extract_thinking_budget(request) is not None


def _resolved_reasoning_parser(server_args: Any, engine: Any | None) -> str | None:
    reasoning_parser = getattr(server_args, "reasoning_parser", None)
    if reasoning_parser != "auto":
        return reasoning_parser

    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    config_value = getattr(tokenizer_manager, "config_value", None)
    if callable(config_value):
        resolved = config_value("reasoning_parser")
        return resolved if isinstance(resolved, str) and resolved != "auto" else None
    return None


def _validate_server_config(server_args: Any, engine: Any | None) -> None:
    if not getattr(server_args, "enable_strict_thinking", False):
        raise InvalidArgument(
            "thinking_token_budget requires SGLang --enable-strict-thinking"
        )

    reasoning_parser = _resolved_reasoning_parser(server_args, engine)
    if not reasoning_parser:
        raise InvalidArgument(
            "thinking_token_budget requires an SGLang --reasoning-parser"
        )

    if getattr(server_args, "skip_tokenizer_init", False):
        raise InvalidArgument(
            "thinking_token_budget is unavailable with --skip-tokenizer-init"
        )

    from sglang.srt.environ import envs

    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    tokenizer = getattr(tokenizer_manager, "tokenizer", None)
    if (
        _token_filter_is_active(reasoning_parser, tokenizer)
        or envs.SGLANG_MAX_THINK_TOKENS.get() >= 0
    ):
        return

    raise InvalidArgument(
        f"SGLang cannot enforce per-request thinking_token_budget with reasoning "
        f"parser {reasoning_parser!r} in this configuration because its reasoning "
        "token filter is inactive"
    )


@lru_cache(maxsize=None)
def _reasoning_filter_setup(
    reasoning_parser: str,
) -> bool | Callable[[Any], list[int]]:
    """Cache validation metadata, independently of a worker's tokenizer."""
    try:
        parser = _create_reasoning_parser(reasoning_parser)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(
            f"Unable to validate SGLang reasoning parser {reasoning_parser!r}: {exc}"
        ) from exc
    excluded_id_getter = getattr(parser.detector, "get_think_excluded_token_ids", None)
    if excluded_id_getter is not None:
        # Retain only this validation getter; the detector never parses output.
        return excluded_id_getter
    return bool(parser.detector.think_excluded_tokens)


def _token_filter_is_active(reasoning_parser: str, tokenizer: Any | None) -> bool:
    """Evaluate native exclusions against the current worker's tokenizer."""
    setup = _reasoning_filter_setup(reasoning_parser)
    if isinstance(setup, bool):
        return setup
    return tokenizer is not None and bool(setup(tokenizer))


def apply_thinking_budget(
    request: Mapping[str, Any],
    sampling_params: Mapping[str, Any],
    server_args: Any,
    *,
    engine: Any | None = None,
) -> dict[str, Any]:
    result = dict(sampling_params)
    budget = extract_thinking_budget(request)
    if budget is None:
        custom_params = result.get("custom_params")
        if (
            isinstance(custom_params, Mapping)
            and custom_params.get("thinking_budget") is not None
        ):
            raise InvalidArgument(
                "SGLang sampling_params.custom_params.thinking_budget requires a "
                "canonical stop_conditions.max_thinking_tokens value"
            )
        return result

    stop_conditions = request.get("stop_conditions")
    if not (
        isinstance(stop_conditions, Mapping)
        and stop_conditions.get("max_thinking_tokens") is not None
    ):
        raise InvalidArgument(
            "thinking_token_budget requires Dynamo frontend preprocessing and is "
            "unavailable with --use-sglang-tokenizer"
        )

    _validate_server_config(server_args, engine)

    if (
        _resolved_reasoning_parser(server_args, engine) == "gpt-oss"
        and result.get("json_schema") is not None
    ):
        raise InvalidArgument(
            "thinking_token_budget is unsupported for SGLang GPT-OSS with "
            "json_schema structured output because reasoning can produce malformed Harmony"
        )

    # Rust omits require_reasoning when false on preprocessed requests.
    require_reasoning = request.get("require_reasoning", False)
    if require_reasoning is False:
        custom_params = result.get("custom_params")
        if isinstance(custom_params, Mapping) and "thinking_budget" in custom_params:
            result["custom_params"] = {
                key: value
                for key, value in custom_params.items()
                if key != "thinking_budget"
            }
        return result

    if require_reasoning is not True:
        raise InvalidArgument(
            "thinking_token_budget requires reasoning to be enabled for the request"
        )

    # Disaggregated multimodal requests can forward backend sampling parameters.
    if result.get("custom_logit_processor") is not None:
        raise InvalidArgument(
            "thinking_token_budget cannot be combined with custom_logit_processor "
            "because SGLang applies custom processors after its reasoning-token mask"
        )

    custom_params = result.get("custom_params")
    if custom_params is None:
        custom_params = {}
    elif not isinstance(custom_params, Mapping):
        raise InvalidArgument(
            "SGLang sampling_params.custom_params must be an object when "
            "thinking_token_budget is set"
        )

    result["custom_params"] = {**custom_params, "thinking_budget": budget}
    return result
