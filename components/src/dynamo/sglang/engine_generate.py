# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opaque SGLang request handling for Dynamo native Generate API."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, get_type_hints
from uuid import uuid4

import msgspec
from pydantic import TypeAdapter
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.sampling.sampling_params import SamplingParams

from dynamo.common.http.url_validator import (
    UrlValidationPolicy,
    check_remote_url_allowed,
)

SGLANG_GENERATE_CAPABILITY = "sglang_generate"
DISAGG_PREFILL_CANCEL_ANYTIME_V1 = "disagg_prefill_cancel_anytime_v1"
_PAYLOAD_KEY = "sglang_tito"
_GENERATE_REQUEST_ADAPTER = TypeAdapter(GenerateReqInput)
_MEDIA_FIELDS = ("image_data", "audio_data", "video_data")


def _declared_sampling_param_types() -> dict[str, Any]:
    # SamplingParams is a msgspec.Struct with annotated fields; older engines
    # declare the fields only as __init__ parameters.
    types = get_type_hints(SamplingParams)
    if not types:
        types = get_type_hints(SamplingParams.__init__)
        types.pop("return", None)
    return types


_SAMPLING_PARAM_TYPES = _declared_sampling_param_types()


def new_sglang_request_id() -> str:
    """Return an unguessable fixed-width ID used only inside SGLang."""
    return uuid4().hex


def native_generate_payload(
    request: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Return the opaque native SGLang body carried by a canonical request."""
    extra_args = request.get("extra_args")
    if not isinstance(extra_args, dict):
        return None
    payload = extra_args.get(_PAYLOAD_KEY)
    return payload if isinstance(payload, dict) else None


def _media_urls(value: Any) -> Iterator[str]:
    """Yield the URLs in one SGLang media field.

    A field holds one item, a list, or a list per prompt. An item is a URL
    string or a dict that may carry a ``url``.
    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        url = value.get("url")
        if isinstance(url, str):
            yield url
    elif isinstance(value, list):
        for item in value:
            yield from _media_urls(item)


def _check_sampling_param_types(sampling_params: Any) -> None:
    """Raise ``ValueError`` for a sampling parameter of the wrong type.

    ``GenerateReqInput`` types ``sampling_params`` as ``Dict[str, Any]`` and
    ``SamplingParams`` does not check its arguments, so a wrongly typed value
    would otherwise reach the engine. Each value is checked against the type
    the installed SGLang declares. ``None`` means "use the default" and keys
    SGLang does not declare are left to SGLang.
    """
    if isinstance(sampling_params, list):
        batch = [(f"sampling_params[{i}]", p) for i, p in enumerate(sampling_params)]
    else:
        batch = [("sampling_params", sampling_params)]
    for label, params in batch:
        if not isinstance(params, dict):
            continue
        for name, value in params.items():
            declared = _SAMPLING_PARAM_TYPES.get(name)
            # SGLang converts stop_token_ids with int(); _validate_stop_token_ids checks them.
            if declared is None or value is None or name == "stop_token_ids":
                continue
            try:
                msgspec.convert(value, declared)
            except msgspec.ValidationError as error:
                raise ValueError(f"{label}.{name}: {error}") from error


def build_native_generate_request(
    native_payload: Mapping[str, Any],
    *,
    input_ids: list[int],
    request_id: str,
    priority: int | None,
    sampling_overrides: Mapping[str, Any] | None = None,
    bootstrap_host: str | None = None,
    bootstrap_port: int | None = None,
    bootstrap_room: int | None = None,
    external_trace_header: dict[str, str] | None = None,
    routed_dp_rank: int | None = None,
    prefill_dp_rank: int | None = None,
    lora_path: str | None = None,
    cache_salt: str | None = None,
    kv_hint: Mapping[str, Any] | None = None,
) -> GenerateReqInput:
    """Reconstruct the installed SGLang version native request.

    The Rust frontend preserves the public request opaquely under
    ``extra_args.sglang_tito``. Dynamo replaces only canonical input,
    routing state, and fields supplied by the selected worker. Media URLs are
    checked against ``DYN_MM_ALLOW_REMOTE_URLS`` and sampling parameter values
    against the types SGLang declares; SGLang owns all remaining validation.

    ``request_id`` is router-owned and always replaces a caller-supplied
    ``rid`` so cancellation cannot target another request.
    Native session requests pass their caller-visible node ID as the fallback
    because SGLang keys session continuations by the submitted top-level
    request ID.
    """
    payload = dict(native_payload)
    # SGLang downloads these URLs itself, so enforce
    # DYN_MM_ALLOW_REMOTE_URLS before the request reaches it.
    policy = UrlValidationPolicy.from_env()
    for name in _MEDIA_FIELDS:
        for url in _media_urls(payload.get(name)):
            check_remote_url_allowed(url, policy)
    # Peer selection is router-owned, never part of the caller's opaque body.
    payload.pop("kv_hints", None)
    if (
        isinstance(kv_hint, Mapping)
        and "kv_hints" in GenerateReqInput.__dataclass_fields__
    ):
        payload["kv_hints"] = dict(kv_hint)
    salt = cache_salt if cache_salt is not None else payload.get("cache_salt")
    if salt is None or salt == "":
        payload.pop("cache_salt", None)
    else:
        # The separately pinned XPU release (0.5.11) silently ignores unknown
        # dataclass fields. Remove this check when that pin supports cache_salt.
        if "cache_salt" not in GenerateReqInput.__dataclass_fields__:
            raise ValueError(
                "cache_salt is not supported by the installed SGLang engine"
            )
        payload["cache_salt"] = salt
    payload["input_ids"] = input_ids
    payload["rid"] = request_id
    payload["stream"] = True
    if priority is None:
        payload.pop("priority", None)
    else:
        payload["priority"] = priority

    if sampling_overrides:
        sampling_params = payload.get("sampling_params")
        if sampling_params is None:
            sampling_params = {}
        if not isinstance(sampling_params, dict):
            raise ValueError("sampling_params must be an object")
        payload["sampling_params"] = {
            **sampling_params,
            **sampling_overrides,
        }
    _check_sampling_param_types(payload.get("sampling_params"))

    for name, value in (
        ("bootstrap_host", bootstrap_host),
        ("bootstrap_port", bootstrap_port),
        ("bootstrap_room", bootstrap_room),
        ("external_trace_header", external_trace_header),
        ("routed_dp_rank", routed_dp_rank),
        ("lora_path", lora_path),
    ):
        if value is not None:
            payload[name] = value
    if (
        prefill_dp_rank is not None
        and "disagg_prefill_dp_rank" in GenerateReqInput.__dataclass_fields__
    ):
        payload["disagg_prefill_dp_rank"] = prefill_dp_rank

    return _GENERATE_REQUEST_ADAPTER.validate_python(payload)


async def native_generate_stream(
    engine: Any, request: GenerateReqInput
) -> AsyncIterator[dict[str, Any]]:
    """Dispatch exactly as SGLang native ``/generate`` handler does."""
    async for response in engine.tokenizer_manager.generate_request(request, None):
        # The router counts output from token_ids; clients get the opaque response.
        yield {
            "token_ids": response.get("output_ids") or [],
            "engine_data": {"sglang_response": response},
        }
