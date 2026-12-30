# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate vLLM request errors into Dynamo's HTTP error boundary."""

import logging
import re
import sys
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from vllm.exceptions import (
    EngineFaultedError,
    MaxQueuedTokensError,
    QueueOverflowError,
    RetryableRequestError,
    VLLMClientError,
    VLLMNotFoundError,
    VLLMUnprocessableEntityError,
    VLLMValidationError,
)
from vllm.v1.engine.exceptions import EngineGenerateError

from dynamo.common.constants import UUID_ONLY_VARIANT_KEY
from dynamo.common.utils.structured_output_errors import (
    INVALID_STRUCTURED_OUTPUT_MESSAGE,
    has_xgrammar_compiler_location,
    strip_xgrammar_compiler_locations,
)
from dynamo.llm.exceptions import (
    HttpError,
    InvalidArgument,
    WorkerOverloaded,
    WorkerUnavailable,
)

logger = logging.getLogger(__name__)

# Prefix of the ValueError vLLM's InputProcessingContext.call_hf_processor
# raises around any exception from the model's HF processor.
_HF_PROCESSOR_WRAPPER_PREFIX = "Failed to apply "

PROCESSOR_REJECTED_INPUT_MESSAGE = "The model's processor rejected the multimodal input"

ResponseT = TypeVar("ResponseT")


def _from_structured_output_validation(exc: VLLMValidationError) -> bool:
    # vLLM uses the same exception class for unrelated validation stages. Match
    # the loaded validator's code, without importing validation modules or
    # running grammar compilation twice.
    module = sys.modules.get("vllm.sampling_params")
    params_type = getattr(module, "SamplingParams", None)
    validator = getattr(params_type, "_validate_structured_outputs", None)
    code = getattr(validator, "__code__", None)
    traceback = exc.__traceback__
    while traceback is not None:
        if traceback.tb_frame.f_code is code:
            return True
        traceback = traceback.tb_next
    return False


def _structured_output_message(exc: VLLMValidationError) -> str | None:
    # Removing this known log format is defense in depth, never permission to
    # publish the remaining arbitrary diagnostic.
    diagnostic = strip_xgrammar_compiler_locations(str(exc)).strip()
    structured = _from_structured_output_validation(exc)
    if (
        structured
        and diagnostic == "structured_outputs.grammar cannot be an empty string"
    ):
        return "Invalid grammar: grammar must not be empty"
    if structured or diagnostic.startswith(
        "Failed to transform json schema into a grammar: "
    ):
        if diagnostic == "enum array must not be empty" or diagnostic.endswith(
            ": enum array must not be empty"
        ):
            return "Invalid JSON schema: enum array must not be empty"
    if structured or diagnostic.startswith("Grammar error: "):
        if (
            "Unsatisfiable schema: required property '" in diagnostic
            and diagnostic.endswith("' is unsatisfiable")
        ):
            return "Invalid JSON schema: a required property is unsatisfiable"
    if structured:
        return INVALID_STRUCTURED_OUTPUT_MESSAGE
    return None


# vLLM gives the first three 503, which Dynamo reads as the whole pool being
# down. Only this worker is busy or faulted, so the router can retry elsewhere.
# vLLM raises RetryableRequestError for a request it rejects on arrival because
# generation is paused. Without a mapping Dynamo reports it as backend.unknown.
# It maps to WorkerOverloaded, not WorkerUnavailable: a paused worker is
# healthy, and WorkerUnavailable would quarantine it after it resumes.
WORKER_SCOPED_ERRORS = (
    QueueOverflowError,
    MaxQueuedTokensError,
    EngineFaultedError,
    RetryableRequestError,
)


def worker_scoped_error(
    exc: QueueOverflowError
    | MaxQueuedTokensError
    | EngineFaultedError
    | RetryableRequestError,
) -> WorkerOverloaded | WorkerUnavailable:
    if isinstance(exc, RetryableRequestError):
        # Unlike the GracefulHTTPError classes, it has no `message` attribute.
        return WorkerOverloaded(str(exc))
    if isinstance(exc, EngineFaultedError):
        return WorkerUnavailable(exc.message)
    return WorkerOverloaded(exc.message)


async def _translate_vllm_client_errors(
    generator: AsyncIterator[ResponseT],
    request: dict[str, Any] | None = None,
    request_id: str = "",
) -> AsyncIterator[ResponseT]:
    """Keep request-side vLLM errors client-visible on worker endpoints."""
    try:
        async for chunk in generator:
            yield chunk
    except VLLMClientError as exc:
        raise vllm_client_error_to_http_error(exc) from exc
    except WORKER_SCOPED_ERRORS as exc:
        raise worker_scoped_error(exc) from exc
    except (ValueError, EngineGenerateError) as exc:
        if request is not None:
            if error := uuid_image_cache_miss_error(exc, request):
                raise error from exc
        if isinstance(exc, EngineGenerateError):
            client_error = processor_input_error(exc, request_id)
            if client_error is not None:
                raise client_error from exc
        raise


# vLLM 0.35 names every uncached item, e.g. "image at index 0, 2; video at
# index 0"; earlier versions name one modality and one index.
_CACHE_MISS = re.compile(r"Cache miss for (.+) but data is not provided\.")
_CACHE_MISS_ITEM = re.compile(r"([a-z_]+) at index ([0-9]{1,10}(?:, [0-9]{1,10})*)")
_IMAGE_MODALITIES = ("image", "vision_chunk")


def uuid_image_cache_miss_error(
    exc: ValueError | EngineGenerateError, request: dict[str, Any]
) -> InvalidArgument | None:
    # vLLM 0.33 wraps processor ValueErrors in EngineGenerateError. Keep this
    # adapter at the engine boundary until vLLM exposes a typed cache miss.
    cause = exc.__cause__ if isinstance(exc, EngineGenerateError) else exc
    if type(cause) is not ValueError:
        return None
    match = _CACHE_MISS.fullmatch(str(cause))
    if match is None:
        return None
    indices: list[int] = []
    for item in match[1].split("; "):
        item_match = _CACHE_MISS_ITEM.fullmatch(item)
        if item_match is None:
            return None
        if item_match[1] in _IMAGE_MODALITIES:
            indices.extend(int(index) for index in item_match[2].split(", "))
    if not indices:
        return None
    images = (request.get("multi_modal_data") or {}).get("image_url") or []
    uuids = (request.get("multi_modal_uuids") or {}).get("image_url") or []
    # Every image named must be an aligned UUID-only slot.
    for index in indices:
        if index >= len(images) or index >= len(uuids):
            return None
        image = images[index]
        if (
            not isinstance(image, dict)
            or len(image) != 1
            or not isinstance(uuids[index], str)
            or not uuids[index]
            or image.get(UUID_ONLY_VARIANT_KEY) != uuids[index]
        ):
            return None
    return InvalidArgument(
        "Cached image is unavailable on this worker. Resend the request with the "
        "image URL or inline image data and the same UUID; UUID-only reuse "
        "requires the image to be cached on every worker that processes the image."
    )


def vllm_client_error_to_http_error(
    exc: VLLMClientError,
) -> HttpError | InvalidArgument:
    """Preserve vLLM's status, keeping unknown worker diagnostics private."""
    if isinstance(exc, VLLMValidationError):
        if message := _structured_output_message(exc):
            return InvalidArgument(message)
    if isinstance(exc, VLLMUnprocessableEntityError):
        status_code = 422
    elif isinstance(exc, VLLMNotFoundError):
        status_code = 404
    else:
        status_code = 400
    return HttpError(status_code, str(exc))


def vllm_client_error_to_public_error(
    exc: VLLMClientError,
) -> HttpError | InvalidArgument:
    """Preserve public request reasons while withholding compiler diagnostics.

    Structured-output validation has its own authored messages. When provenance
    is unavailable, a known xgrammar log prefix still keeps compiler details
    private. Other 400 reasons retain the existing frontend/Omni public policy;
    404/422 retain private HttpError diagnostics and their original status.
    """
    error = vllm_client_error_to_http_error(exc)
    if isinstance(error, InvalidArgument):
        return error
    if error.code == 400:
        # HttpError caps its message and can cut a compiler location in half.
        if has_xgrammar_compiler_location(str(exc)):
            return InvalidArgument(INVALID_STRUCTURED_OUTPUT_MESSAGE)
        return InvalidArgument(error.message)
    return error


def _only_value_errors(exc: BaseException) -> bool:
    """Whether ``exc`` and every exception chained under it are ``ValueError``.

    Transformers' ``BatchFeature.convert_to_tensors`` re-raises any
    tensor-creation failure as ``ValueError``, including a CPU allocation
    failure (a ``RuntimeError`` from PyTorch) or ``MemoryError``, so a
    ``ValueError`` alone does not show that the input was at fault.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if not isinstance(current, ValueError):
            return False
        seen.add(id(current))
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            current = None
        else:
            current = current.__context__
    return True


def processor_input_error(
    exc: EngineGenerateError, request_id: str
) -> InvalidArgument | None:
    """Return a 400 when the model's HF processor rejected the request input.

    vLLM wraps the processor's exception in ``ValueError("Failed to apply ...")``
    and ``AsyncLLM.generate`` wraps that in ``EngineGenerateError``, a server
    error. Only a ``ValueError`` from the processor itself (an image with an
    aspect ratio or size the processor refuses) is treated as client input;
    a processor bug (``TypeError``, ``IndexError``, ...) or a ``ValueError``
    wrapping another failure, such as running out of memory, stays a server
    error.
    The wrapper text embeds the prompt and media, so the public message is
    fixed and the processor's reason is only logged.
    """
    wrapper = exc.__cause__
    if type(wrapper) is not ValueError or not str(wrapper).startswith(
        _HF_PROCESSOR_WRAPPER_PREFIX
    ):
        return None
    reason = wrapper.__cause__
    if reason is None or not _only_value_errors(reason):
        return None
    logger.warning(
        "Request %s: model processor rejected request input: %s", request_id, reason
    )
    return InvalidArgument(PROCESSOR_REJECTED_INPUT_MESSAGE)
