# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, List, Optional, Union

from tests.utils.client import send_request
from tests.utils.constants import DefaultPort
from tests.utils.engine_metrics import EngineMetrics
from tests.utils.payloads import (
    AnthropicMessagesPayload,
    AnthropicMessagesStreamPayload,
    BasePayload,
    CachedTokensChatPayload,
    ChatPayload,
    ChatPayloadWithLogprobs,
    ClassifyPayload,
    ClearKVBlocksPayload,
    CompletionPayload,
    CompletionPayloadWithLogprobs,
    DisaggregatedChatPayload,
    DisaggregatedKvRoutingPayload,
    ElasticEPScalePayload,
    EmbeddingPayload,
    EngineFailurePayload,
    GuidedDecodingChatPayload,
    HttpCancellationPayload,
    HttpErrorPayload,
    ImagesAccountingPayload,
    ImagesPayload,
    ImageTokenMetricsPayload,
    KvEventMetricsPayload,
    KvRoutingPayload,
    LMCacheMetricsPayload,
    LoraTestChatPayload,
    MetricsPayload,
    PoolingPayload,
    PublicErrorPayload,
    ReasoningChatPayload,
    ResponsesPayload,
    ResponsesPayloadWithLogprobs,
    ResponsesStreamPayload,
    ResponsesStreamPayloadWithLogprobs,
    RouterNvextChatPayload,
    SGLangGenerateCancellationPayload,
    SGLangGenerateRecoveryPayload,
    SGLangMetricsPayload,
    StopStringChatPayload,
    StreamingChatPayload,
    StreamingReasoningChatPayload,
    StreamingStructuredOutputPayload,
    StreamingToolCallingChatPayload,
    ToolCallingChatPayload,
    TRTLLMMetricsPayload,
    VLLMMetricsPayload,
)
from tests.utils.router_nvext import RouterNvextExpectation, router_nvext_extra_body

# Common default text prompt used across tests
TEXT_PROMPT = "Tell me a knock knock joke about AI."

# Longer prompt for prefix caching tests - needs to be > 64 tokens (typical block size)
# to ensure at least one full block gets cached
LONG_PROMPT_FOR_CACHING = """In the heart of Eldoria, an ancient land of boundless magic and mysterious creatures, \
lies the long-forgotten city of Aeloria. Once a beacon of knowledge and power, Aeloria was buried beneath the \
shifting sands of time, lost to the world for centuries. You are an intrepid explorer, known for your unparalleled \
curiosity and courage, who has stumbled upon an ancient map hinting at the city's location. The map suggests that \
Aeloria holds a secret so profound that it has the potential to reshape the very fabric of reality. Your journey \
will take you through treacherous deserts, enchanted forests, and across perilous mountain ranges. \
Your Task: Character Background: Develop a detailed background for your character. Describe their motivations \
for seeking out Aeloria, their skills and weaknesses, and any personal connections to the ancient city or its legends."""

# Deliberately distinct from other cache-test prompts and long enough to span
# multiple vLLM cache blocks.
CLEAR_KV_BLOCKS_PROMPT = """This is the vLLM block-clearing verification prompt, identified by the unique \
phrase cobalt-orchid-riverstone. Imagine a research station built beside a quiet polar observatory where engineers \
catalog unusual signals from distant stars. Describe how the team prepares its instruments, checks redundant clocks, \
records atmospheric conditions, and compares each observation with the previous night. Include the roles of the lead \
astronomer, systems engineer, data archivist, and safety coordinator. Explain why repeatable procedures matter when a \
faint signal could be caused by weather, hardware drift, software timing, or a genuine astronomical event. Then give a \
brief account of the team's morning review, including how they preserve raw measurements, annotate anomalies, and plan \
the next observation window. Keep the answer factual and concise while retaining the cobalt-orchid-riverstone marker."""


def chat_payload_default(
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 1000,
    temperature: float = 0.0,
    stream: bool = False,
    extra_body: Optional[Dict[str, Any]] = None,
    router_nvext_expectation: RouterNvextExpectation | None = None,
) -> ChatPayload:
    body = {
        "messages": [
            {
                "role": "user",
                "content": TEXT_PROMPT,
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if extra_body:
        body.update(extra_body)

    common_args = {
        "body": body,
        "repeat_count": repeat_count,
        "expected_log": expected_log or [],
        # Accept any of these keywords in the response (case-insensitive)
        "expected_response": expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
    }
    if router_nvext_expectation:
        return RouterNvextChatPayload(
            **common_args,
            router_nvext_expectation=router_nvext_expectation,
        )
    return ChatPayload(
        **common_args,
    )


def cached_tokens_chat_payload(
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 100,
    temperature: float = 0.0,
    min_cached_tokens: int = 64,
    extra_body: Optional[Dict[str, Any]] = None,
    router_nvext_expectation: RouterNvextExpectation | None = None,
) -> CachedTokensChatPayload:
    """Create a chat payload that validates cached tokens in usage field.

    This is useful for testing KV router cache-aware routing where repeated
    identical prompts should result in cached tokens being reported.

    Uses a longer prompt (~196 tokens) to ensure at least one full block (64 tokens)
    gets cached. vLLM only caches complete blocks, so short prompts won't trigger
    the cached_tokens field in the response.

    Args:
        repeat_count: Number of times to repeat the request (>1 needed to see caching)
        expected_response: List of expected strings in response
        expected_log: List of expected log patterns
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        min_cached_tokens: Minimum cached tokens expected after first request (default: 64, one block)

    Returns:
        CachedTokensChatPayload configured for testing prefix caching
    """
    body = {
        "messages": [
            {
                "role": "user",
                "content": LONG_PROMPT_FOR_CACHING,
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if extra_body:
        body.update(extra_body)

    return CachedTokensChatPayload(
        body=body,
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or ["Aeloria", "Eldoria", "explorer", "ancient", "character", "background"],
        min_cached_tokens=min_cached_tokens,
        router_nvext_expectation=router_nvext_expectation,
    )


def lora_chat_payload(
    lora_name: str,
    s3_uri: str,
    system_port: int = DefaultPort.SYSTEM1.value,
    repeat_count: int = 2,
    expected_response: Optional[list] = None,
    expected_log: Optional[list] = None,
    max_tokens: int = 100,
    temperature: float = 0.0,
) -> LoraTestChatPayload:
    """Create a LoRA-enabled chat payload for testing."""
    return LoraTestChatPayload(
        body={
            "model": lora_name,
            "messages": [
                {
                    "role": "user",
                    "content": "What is deep learning? Answer in one sentence.",
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        },
        lora_name=lora_name,
        s3_uri=s3_uri,
        system_port=system_port,
        repeat_count=repeat_count,
        expected_response=expected_response
        or ["learning", "neural", "network", "AI", "model"],
        expected_log=expected_log or [],
    )


def clear_kv_blocks_payload(
    max_tokens: int = 16,
    timeout: int = 60,
) -> ClearKVBlocksPayload:
    """Create an admin-then-infer payload for vLLM cache clearing."""
    return ClearKVBlocksPayload(
        body={
            "messages": [{"role": "user", "content": CLEAR_KV_BLOCKS_PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=timeout,
    )


def router_selection_chat_payload_default(
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 1000,
    temperature: float = 0.0,
    stream: bool = False,
) -> ChatPayload:
    return chat_payload_default(
        repeat_count=repeat_count,
        expected_response=expected_response,
        expected_log=expected_log,
        max_tokens=max_tokens,
        temperature=temperature,
        stream=stream,
        extra_body=router_nvext_extra_body(["worker_id"]),
        router_nvext_expectation=RouterNvextExpectation(worker_id=True),
    )


def router_cached_tokens_chat_payload(
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    max_tokens: int = 100,
    temperature: float = 0.0,
    min_cached_tokens: int = 64,
) -> CachedTokensChatPayload:
    return cached_tokens_chat_payload(
        repeat_count=repeat_count,
        expected_response=expected_response,
        max_tokens=max_tokens,
        temperature=temperature,
        min_cached_tokens=min_cached_tokens,
    )


def guided_decoding_chat_payload_default(
    repeat_count: int = 1,
    max_tokens: int = 32,
    temperature: float = 0.0,
) -> GuidedDecodingChatPayload:
    """Create a json_schema guided decoding chat payload."""
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    return GuidedDecodingChatPayload(
        body={
            "messages": [
                {"role": "user", "content": "What is 2+2? Return only JSON."},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer_schema", "schema": schema},
            },
        },
        repeat_count=repeat_count,
        expected_log=[],
        expected_response=[],
        required_keys=["answer"],
    )


def completion_payload_default(
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 1000,
    temperature: float = 0.0,
    stream: bool = False,
) -> CompletionPayload:
    return CompletionPayload(
        body={
            "prompt": TEXT_PROMPT,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        },
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        # Accept any of these keywords in the response (case-insensitive)
        expected_response=expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
    )


def multimodal_payload_default(
    image_url: str = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint.png",
    text: str = "Describe the image",
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 160,
    temperature: Optional[float] = None,
    stream: bool = False,
) -> ChatPayload:
    """Create a multimodal chat payload with image and text content.

    Args:
        image_url: URL of the image to include in the request
        text: Text prompt to accompany the image
        repeat_count: Number of times to repeat the request
        expected_response: List of strings expected in the response
        expected_log: List of regex patterns expected in logs
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (optional)
        stream: Whether to stream the response

    Returns:
        ChatPayload configured for multimodal requests
    """
    return chat_payload(
        content=[
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": image_url},
            },
        ],
        repeat_count=repeat_count,
        expected_response=expected_response or ["image"],
        expected_log=expected_log or [],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=stream,
    )


def public_error_payload(
    body: Dict[str, Any],
    *,
    expected_status_code: int,
    expected_error_code: int,
    expected_message: str,
    stream: bool = False,
    expected_pre_stream_status_code: int | None = None,
) -> PublicErrorPayload:
    """Check an observed error response using the same loaded CI deployment."""
    return PublicErrorPayload(
        body={**body, "stream": stream},
        endpoint="/v1/chat/completions",
        expected_status_code=expected_status_code,
        expected_error_code=expected_error_code,
        expected_message=expected_message,
        expected_pre_stream_status_code=expected_pre_stream_status_code,
        expected_response=[],
        expected_log=[],
        http_stream=stream,
    )


def media_error_payload(
    image_url: str,
    *,
    expected_status_code: int,
    expected_error_code: int,
    expected_message: str,
    stream: bool = False,
) -> PublicErrorPayload:
    """Exercise the real image loader and assert its recorded public error contract."""
    body = multimodal_payload_default(image_url=image_url, max_tokens=8).body
    return public_error_payload(
        body,
        expected_status_code=expected_status_code,
        expected_error_code=expected_error_code,
        expected_message=expected_message,
        stream=stream,
    )


def metric_payload_default(
    min_num_requests: int,
    repeat_count: int = 1,
    expected_log: Optional[List[str]] = None,
    backend: Optional[str] = None,
    port: int = DefaultPort.SYSTEM1.value,
    check_lifecycle_gauges: bool = False,
) -> MetricsPayload:
    """Create a metrics payload for the specified backend.

    Args:
        min_num_requests: Minimum number of requests expected in metrics
        repeat_count: Number of times to repeat the request
        expected_log: Expected log messages
        backend: Backend type ('vllm', 'sglang', 'trtllm', 'lmcache')
        port: Port to use for metrics endpoint
        check_lifecycle_gauges: Assert the unified-only lifecycle gauges
            (``cleanup_time_seconds``, ``drain_time_seconds``,
            ``kv_cache_hit_rate``) are registered. Default False because
            legacy entry points don't emit them.

    Returns:
        Backend-specific MetricsPayload subclass based on backend parameter
    """
    common_args: dict[str, Any] = {
        "body": {},
        "repeat_count": repeat_count,
        "expected_log": expected_log or [],
        "expected_response": [],
        "min_num_requests": min_num_requests,
        "port": port,
        "check_lifecycle_gauges": check_lifecycle_gauges,
    }

    # Return backend-specific payload class
    if backend == "vllm":
        return VLLMMetricsPayload(**common_args)
    elif backend == "sglang":
        return SGLangMetricsPayload(**common_args)
    elif backend == "trtllm":
        return TRTLLMMetricsPayload(**common_args)
    elif backend == "lmcache":
        return LMCacheMetricsPayload(**common_args)
    else:
        # Default to base MetricsPayload for unknown backends
        return MetricsPayload(**common_args)


def image_token_metrics_payload(
    min_num_requests: int = 1,
    expected_log: Optional[List[str]] = None,
) -> ImageTokenMetricsPayload:
    """Create a frontend image-token aggregate metrics check."""
    return ImageTokenMetricsPayload(
        body={},
        repeat_count=1,
        expected_log=expected_log or [],
        expected_response=[],
        min_num_requests=min_num_requests,
    )


def kv_events_metrics_payload(
    *,
    event_type: str = "stored",
    min_received: int = 1,
    min_accepted: int = 1,
    port: int = DefaultPort.SYSTEM1.value,
    system_ports: Optional[List[int]] = None,
    settle_seconds: float = 0.5,
) -> KvEventMetricsPayload:
    return KvEventMetricsPayload(
        body={},
        expected_response=[],
        expected_log=[],
        port=port,
        system_ports=system_ports or [],
        event_type=event_type,
        min_received=min_received,
        min_accepted=min_accepted,
        settle_seconds=settle_seconds,
    )


def chat_payload(
    content: Union[str, List[Dict[str, Any]]],
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 300,
    temperature: Optional[float] = None,
    stream: bool = False,
    logprobs: bool = False,
    top_logprobs: Optional[int] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    expected_num_choices: Optional[int] = None,
    max_attempts: int = 1,
    timeout: int = 60,
) -> ChatPayload:
    body: Dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "max_tokens": max_tokens,
        "stream": stream,
        "logprobs": logprobs,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if logprobs is not None:
        body["logprobs"] = logprobs
    if top_logprobs is not None:
        body["top_logprobs"] = top_logprobs

    if top_logprobs is not None:
        body["top_logprobs"] = top_logprobs

    if extra_body:
        body.update(extra_body)

    if logprobs:
        return ChatPayloadWithLogprobs(
            body=body,
            repeat_count=repeat_count,
            expected_log=expected_log or [],
            expected_response=expected_response or [],
            expected_num_choices=expected_num_choices,
            max_attempts=max_attempts,
            timeout=timeout,
        )
    else:
        return ChatPayload(
            body=body,
            repeat_count=repeat_count,
            expected_log=expected_log or [],
            expected_response=expected_response or [],
            expected_num_choices=expected_num_choices,
            max_attempts=max_attempts,
            timeout=timeout,
        )


def completion_payload(
    prompt: str,
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 150,
    temperature: float = 0.1,
    stream: bool = False,
    logprobs: Optional[int] = None,
) -> CompletionPayload:
    body: Dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if logprobs is not None:
        body["logprobs"] = logprobs
        return CompletionPayloadWithLogprobs(
            body=body,
            repeat_count=repeat_count,
            expected_log=expected_log or [],
            expected_response=expected_response or [],
        )
    else:
        return CompletionPayload(
            body=body,
            repeat_count=repeat_count,
            expected_log=expected_log or [],
            expected_response=expected_response or [],
        )


def embedding_payload_default(
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> EmbeddingPayload:
    body: Dict[str, Any] = {
        "input": ["The sky is blue.", "Machine learning is fascinating."],
    }
    if extra_body:
        body.update(extra_body)
    return EmbeddingPayload(
        body=body,
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or ["Generated 2 embeddings with dimension"],
    )


def embedding_payload(
    input_text: Union[str, List[str]],
    repeat_count: int = 3,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> EmbeddingPayload:
    # Normalize input to list for consistent processing
    if isinstance(input_text, str):
        input_list = [input_text]
        expected_count = 1
    else:
        input_list = input_text
        expected_count = len(input_text)

    body: Dict[str, Any] = {
        "input": input_list,
    }
    if extra_body:
        body.update(extra_body)

    return EmbeddingPayload(
        body=body,
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or [f"Generated {expected_count} embeddings with dimension"],
    )


PoolingInput = Union[str, List[str], List[int], List[List[int]]]


def _pooling_input_count(input_data: PoolingInput) -> int:
    if isinstance(input_data, str):
        return 1
    if input_data and isinstance(input_data[0], int):
        return 1
    return len(input_data)


def classify_payload(
    input_data: PoolingInput,
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    expected_prompt_tokens: Optional[int] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> ClassifyPayload:
    body: Dict[str, Any] = {"input": input_data}
    if extra_body:
        body.update(extra_body)
    expected_count = _pooling_input_count(input_data)

    return ClassifyPayload(
        body=body,
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response or [f"Classified {expected_count} inputs"],
        expected_prompt_tokens=expected_prompt_tokens,
    )


def pooling_payload(
    input_data: PoolingInput,
    task: Optional[str] = None,
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    expected_prompt_tokens: Optional[int] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> PoolingPayload:
    body: Dict[str, Any] = {"input": input_data}
    if task is not None:
        body["task"] = task
    if extra_body:
        body.update(extra_body)
    expected_count = _pooling_input_count(input_data)

    return PoolingPayload(
        body=body,
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response or [f"Pooled {expected_count} inputs"],
        expected_prompt_tokens=expected_prompt_tokens,
    )


# Build small request-based health checks for chat and completions
# these should only be used as a last resort. Generally want to use an actual health check


def make_chat_health_check(port: int, model: str):
    def _check_chat_endpoint(remaining_timeout: float = 30.0) -> bool:
        payload = chat_payload_default(
            repeat_count=1,
            expected_response=[],
            max_tokens=8,
            temperature=0.0,
            stream=False,
        ).with_model(model)
        payload.port = port
        # Let ManagedProcess log the actual health-check failure.
        resp = send_request(
            payload.url(),
            payload.body,
            timeout=min(max(1.0, remaining_timeout), 5.0),
            method=payload.method,
            log_level=10,
        )
        # raise_for_status() omits the response body.
        if not resp.ok:
            raise RuntimeError(
                f"chat health check got HTTP {resp.status_code} from {resp.url}: "
                f"{resp.text[:500]!r}"
            )
        # Validate structure only; expected_response is empty
        payload.response_handler(resp)
        return True

    return _check_chat_endpoint


def make_completions_health_check(port: int, model: str):
    def _check_completions_endpoint(remaining_timeout: float = 30.0) -> bool:
        payload = completion_payload_default(
            repeat_count=1,
            expected_response=[],
            max_tokens=8,
            temperature=0.0,
            stream=False,
        ).with_model(model)
        payload.port = port
        # See make_chat_health_check: no try/except, so ManagedProcess._check_func's
        # own exception logging can surface the real failure reason.
        resp = send_request(
            payload.url(),
            payload.body,
            timeout=min(max(1.0, remaining_timeout), 5.0),
            method=payload.method,
            log_level=10,
        )
        # See make_chat_health_check: surface the response body, since
        # raise_for_status() alone only reports the status line.
        if not resp.ok:
            raise RuntimeError(
                f"completions health check got HTTP {resp.status_code} from "
                f"{resp.url}: {resp.text[:500]!r}"
            )
        out = payload.response_handler(resp)
        if not out:
            raise ValueError(f"completions health check got empty response: {out!r}")
        return True

    return _check_completions_endpoint


def images_payload_default(
    repeat_count: int = 1,
    timeout: int = 60,
) -> ImagesPayload:
    """Default image-generation request for the raw-media (DiffusionEngine)
    path. The sample diffusion engine returns a fixed 1x1 PNG whose base64
    begins with the PNG signature ``iVBOR`` — the validation anchor."""
    return ImagesPayload(
        body={
            "prompt": "a red balloon over green hills",
            "n": 1,
            "response_format": "b64_json",
        },
        expected_response=["iVBOR"],
        expected_log=[],
        repeat_count=repeat_count,
        timeout=timeout,
    )


def images_accounting_payload(
    n: int = 2,
    num_inference_steps: int | None = None,
    repeat_count: int = 1,
    timeout: int = 60,
) -> ImagesAccountingPayload:
    """Image-generation request whose response must carry the accounting
    contract: ``n`` images in ``data``, null token ``usage``, and
    ``nvext.usage`` counting the images returned. With ``num_inference_steps``
    the request asks for that step count and the accounting must echo it."""
    body: dict[str, Any] = {
        "prompt": "a red balloon over green hills",
        "n": n,
        "response_format": "b64_json",
    }
    if num_inference_steps is not None:
        body["nvext"] = {"num_inference_steps": num_inference_steps}
    return ImagesAccountingPayload(
        body=body,
        expected_response=["iVBOR"],
        expected_log=[],
        repeat_count=repeat_count,
        timeout=timeout,
    )


def make_images_health_check(port: int, model: str):
    def _check_images_endpoint(remaining_timeout: float = 30.0) -> bool:
        payload = images_payload_default(repeat_count=1).with_model(model)
        payload.expected_response = []
        payload.port = port
        try:
            resp = send_request(
                payload.url(),
                payload.body,
                timeout=min(max(1.0, remaining_timeout), 5.0),
                method=payload.method,
                log_level=10,
            )
            out = payload.response_handler(resp)
            if not out:
                raise ValueError("")
            return True
        except Exception:
            return False

    return _check_images_endpoint


def chat_payload_with_logprobs(
    content: Union[str, List[Dict[str, Any]]] = TEXT_PROMPT,
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    max_tokens: int = 50,
    temperature: float = 0.0,
    top_logprobs: int = 3,
    extra_body: Optional[Dict[str, Any]] = None,
) -> ChatPayloadWithLogprobs:
    """
    Create a chat payload that requests and validates logprobs in the response.

    Args:
        content: Message content (text or structured content list)
        repeat_count: Number of times to repeat the request
        expected_response: List of strings expected in the response text
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_logprobs: Number of top logprobs to return per token
        extra_body: Additional request fields, such as chat_template_kwargs

    Returns:
        ChatPayloadWithLogprobs that validates logprobs in response
    """
    body: Dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }

    if extra_body:
        body.update(extra_body)
    return ChatPayloadWithLogprobs(
        body=body,
        repeat_count=repeat_count,
        expected_log=[],
        expected_response=(
            ["AI", "knock", "joke"] if expected_response is None else expected_response
        ),
    )


def streaming_chat_payload_with_logprobs(
    content: Union[str, List[Dict[str, Any]]] = TEXT_PROMPT,
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    max_tokens: int = 50,
    temperature: float = 0.0,
    top_logprobs: int = 3,
    prompt_logprobs: Optional[int] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> StreamingChatPayload:
    """Validate streamed logprobs, usage, and token associations."""
    body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    if extra_body:
        body.update(extra_body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    body.setdefault("return_tokens_as_token_ids", True)
    nvext = dict(body.get("nvext") or {})
    fields = [*nvext.get("extra_fields", []), "completion_token_ids"]
    nvext["extra_fields"] = fields
    body["nvext"] = nvext
    if prompt_logprobs is not None:
        body["prompt_logprobs"] = prompt_logprobs
        fields.extend(["prompt_token_ids", "prompt_logprobs"])
    nvext["extra_fields"] = list(dict.fromkeys(fields))
    return StreamingChatPayload(
        body=body,
        repeat_count=repeat_count,
        expected_log=[],
        expected_response=(
            ["AI", "knock", "joke"] if expected_response is None else expected_response
        ),
    )


def disaggregated_chat_payload() -> DisaggregatedChatPayload:
    return DisaggregatedChatPayload(
        body={
            "messages": [{"role": "user", "content": LONG_PROMPT_FOR_CACHING}],
            "max_tokens": 64,
            "n": 1,
            "temperature": 0,
            "stream": False,
            "nvext": {"extra_fields": ["worker_id"]},
        },
        expected_response=[],
        expected_log=[],
        expected_num_choices=1,
    )


def disaggregated_token_count_payload(
    *, logprobs: bool = False
) -> DisaggregatedChatPayload:
    return DisaggregatedChatPayload(
        body={
            "messages": [{"role": "user", "content": LONG_PROMPT_FOR_CACHING}],
            "max_tokens": 8,
            "n": 1,
            "temperature": 0,
            "stream": False,
            "ignore_eos": True,
            **({"logprobs": True, "top_logprobs": 0} if logprobs else {}),
            "chat_template_kwargs": {"enable_thinking": False},
            "nvext": {
                "extra_fields": [
                    "worker_id",
                    "completion_token_ids",
                    "prompt_token_ids",
                ]
            },
        },
        expected_response=[],
        expected_log=[],
        expected_num_choices=1,
        expected_finish_reason="length",
        expected_completion_tokens=8,
    )


def chat_logprobs_and_structured_output_payloads(
    *, prompt_logprobs: int | None = 2
) -> list[BasePayload]:
    logprobs = streaming_chat_payload_with_logprobs(
        content="Count from one to ten.",
        expected_response=[],
        max_tokens=8,
        top_logprobs=2,
        prompt_logprobs=prompt_logprobs,
        extra_body={
            "nvext": {"extra_fields": ["prompt_token_ids"]},
            "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    logprobs.expected_finish_reason = "length"
    logprobs.expected_completion_tokens = 8
    logprobs.min_token_chunks = 2
    unicode_logprobs = streaming_chat_payload_with_logprobs(
        content="Repeat these characters: café € 中文.",
        expected_response=[],
        max_tokens=8,
        top_logprobs=2,
        extra_body={
            "return_tokens_as_token_ids": False,
            "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    unicode_logprobs.expected_finish_reason = "length"
    unicode_logprobs.expected_completion_tokens = 8
    structured = GuidedDecodingChatPayload(
        body={
            "messages": [{"role": "user", "content": "Return a successful status."}],
            "max_tokens": 64,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean", "const": True}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            },
            "nvext": {"extra_fields": ["completion_token_ids", "prompt_token_ids"]},
        },
        expected_response=[],
        expected_log=[],
        expected_json={"ok": True},
        expected_finish_reason="stop",
        needs_token_ids=True,
    )
    return [chat_payload_default(), logprobs, unicode_logprobs, structured]


_DEPLOYMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "service": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": ["api", "worker"]},
                "replicas": {"type": "integer"},
            },
            "required": ["name", "replicas"],
            "additionalProperties": False,
        },
        "regions": {
            "type": "array",
            "items": {"type": "string", "enum": ["us", "eu", "ap"]},
            "minItems": 1,
            "maxItems": 3,
        },
        "healthy": {"type": "boolean"},
    },
    "required": ["service", "regions", "healthy"],
    "additionalProperties": False,
}


def _json_schema_format(name: str, schema: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}


def structured_output_payloads() -> list[BasePayload]:
    """A nested JSON Schema, buffered and streamed, and an invalid schema."""
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Describe a healthy deployment of the api service "
                "with three replicas in the us and eu regions.",
            }
        ],
        "max_tokens": 128,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": _json_schema_format("deployment", _DEPLOYMENT_SCHEMA),
    }
    nested = GuidedDecodingChatPayload(
        body=body,
        expected_response=[],
        expected_log=[],
        expected_finish_reason="stop",
        max_attempts=3,
    )
    streamed = StreamingStructuredOutputPayload(
        body={**body, "stream": True},
        expected_response=[],
        expected_log=[],
        expected_finish_reason="stop",
        max_attempts=3,
    )
    invalid = HttpErrorPayload(
        body={
            **body,
            "response_format": _json_schema_format(
                "invalid",
                {"type": "object", "properties": {"ok": {"type": "not-a-type"}}},
            ),
        },
        endpoint="/v1/chat/completions",
        expected_response=[],
        expected_log=[],
    )
    return [nested, streamed, invalid]


def reasoning_payloads() -> list[BasePayload]:
    """Thinking on: reasoning and answer split, buffered, streamed, and with a schema.

    Needs a reasoning model served with Dynamo's reasoning parser, and for the
    schema case the engine's parser too, so the grammar starts after the thinking.
    """
    question = "What is the capital of France?"
    sampling = {
        "max_tokens": 2048,
        "temperature": 0.6,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    plain = {
        **sampling,
        "messages": [{"role": "user", "content": f"{question} Answer in one word."}],
    }
    # "source" is not in the prompt, so only the grammar produces it. Keep it first:
    # last, the grammar forbids "}" after "capital" and allows endless whitespace.
    answer_schema = {
        "type": "object",
        "properties": {
            "source": {"type": "string", "enum": ["dynamo-sidecar-e2e"]},
            "capital": {"type": "string"},
        },
        "required": ["source", "capital"],
        "additionalProperties": False,
    }
    with_schema = {
        **sampling,
        "messages": [
            {
                "role": "user",
                "content": f'{question} Reply as JSON: {{"capital": <name>}}',
            }
        ],
        "response_format": _json_schema_format("capital", answer_schema),
    }
    # These check how Dynamo splits reasoning from the answer, not the answer itself.
    return [
        ReasoningChatPayload(
            body=plain, expected_response=[], expected_log=[], max_attempts=3
        ),
        StreamingReasoningChatPayload(
            body={**plain, "stream": True},
            expected_response=[],
            expected_log=[],
            max_attempts=3,
        ),
        ReasoningChatPayload(
            body=with_schema, expected_response=[], expected_log=[], max_attempts=3
        ),
    ]


def forced_tool_call_payloads() -> list[BasePayload]:
    # The question asks for values that the one-value enums forbid, and the named call
    # forces the tool the question does not need, so only the enforced grammar passes.
    def tool(name: str, **arguments: str) -> Dict[str, Any]:
        properties = {
            key: {"type": "string", "enum": [value]} for key, value in arguments.items()
        }
        parameters = {
            "type": "object",
            "properties": properties,
            "required": list(arguments),
            "additionalProperties": False,
        }
        return {
            "type": "function",
            "function": {"name": name, "parameters": parameters},
        }

    weather = {"city": "Paris", "unit": "celsius"}
    common = {
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo, in fahrenheit?"}
        ],
        "parallel_tool_calls": False,
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    named = ToolCallingChatPayload(
        body={
            **common,
            "tools": [tool("get_weather", **weather), tool("get_time", timezone="UTC")],
            "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        },
        expected_response=[],
        expected_log=[],
        expected_tool_name="get_time",
        expected_arguments={"timezone": "UTC"},
    )
    required = StreamingToolCallingChatPayload(
        body={
            **common,
            "tools": [tool("get_weather", **weather)],
            "tool_choice": "required",
            "stream": True,
        },
        expected_response=[],
        expected_log=[],
        expected_tool_name="get_weather",
        expected_arguments=weather,
        expected_finish_reason="tool_calls",
    )
    return [named, required]


def http_cancellation_payloads(
    metrics: EngineMetrics | None, *, max_tokens: int
) -> list[BasePayload]:
    body = {
        "messages": [{"role": "user", "content": "Count from one to a thousand."}],
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
    }
    return [
        HttpCancellationPayload(
            body=body,
            expected_response=[],
            expected_log=[],
            metrics=metrics,
        ),
        StreamingChatPayload(
            body={**body, "max_tokens": 4, "stream_options": {"include_usage": True}},
            expected_response=[],
            expected_log=[],
            expected_finish_reason="length",
            expected_completion_tokens=4,
        ),
    ]


def engine_failure_payload(
    workers: tuple[int, ...], *, max_tokens: int = 1024
) -> BasePayload:
    """Stream a chat request and kill the engine serving it; see EngineFailurePayload."""
    return EngineFailurePayload(
        body={
            "messages": [{"role": "user", "content": "Count from one to a thousand."}],
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        expected_response=[],
        expected_log=[],
        workers=workers,
    )


def stop_string_payloads(metrics: EngineMetrics | None) -> list[BasePayload]:
    """End on a stop string, once keeping it and once trimming it.

    With metrics, the trimming request also checks that the engine stops at
    the match. It cannot use ignore_eos, which drops stop strings; Qwen3's
    thinking for this prompt runs past max_tokens instead, so an engine that
    misses the cancel generates all of them.
    """
    body = {
        "messages": [{"role": "user", "content": "Can you write me a song?"}],
        "temperature": 0,
        "stop": ["song"],
    }
    return [
        StopStringChatPayload(
            body={**body, "max_tokens": 32, "include_stop_str_in_output": True},
            expected_response=["song"],
            expected_log=[],
        ),
        StopStringChatPayload(
            body={**body, "max_tokens": 256},
            expected_response=[],
            expected_log=[],
            metrics=metrics,
        ),
    ]


def sglang_generate_cancellation_payloads(
    metrics: EngineMetrics, *, max_tokens: int
) -> list[BasePayload]:
    body = {
        "input_ids": [11] * 128,
        "sampling_params": {
            "max_new_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0,
        },
        "stream": True,
        "return_logprob": True,
    }
    return [
        SGLangGenerateCancellationPayload(
            body=body, expected_response=[], expected_log=[], metrics=metrics
        ),
        SGLangGenerateRecoveryPayload(
            body={
                **body,
                "sampling_params": {**body["sampling_params"], "max_new_tokens": 4},
            },
            expected_response=[],
            expected_log=[],
            metrics=metrics,
        ),
    ]


_KV_ROUTING_SMOKE_BODY = {
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 1,
    "temperature": 0,
}


def kv_routing_payload(
    routed_workers: tuple[int, ...],
    *,
    block_size: int,
    dp_ranks: tuple[int, ...] = (0,),
) -> KvRoutingPayload:
    return KvRoutingPayload(
        body=dict(_KV_ROUTING_SMOKE_BODY),
        expected_response=[],
        expected_log=[],
        routed_workers=routed_workers,
        block_size=block_size,
        dp_ranks=dp_ranks,
    )


def disaggregated_kv_routing_payload(
    prefill_workers: tuple[int, ...],
    transfer_metrics: tuple[EngineMetrics, ...],
) -> DisaggregatedKvRoutingPayload:
    return DisaggregatedKvRoutingPayload(
        body=dict(_KV_ROUTING_SMOKE_BODY),
        expected_response=[],
        expected_log=[],
        routed_workers=prefill_workers,
        transfer_metrics=transfer_metrics,
    )


def completion_payload_with_logprobs(
    prompt: str = TEXT_PROMPT,
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    max_tokens: int = 50,
    temperature: float = 0.0,
    logprobs: int = 5,
) -> CompletionPayloadWithLogprobs:
    """
    Create a completion payload that requests and validates logprobs in the response.

    Args:
        prompt: Text prompt
        repeat_count: Number of times to repeat the request
        expected_response: List of strings expected in the response text
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        logprobs: Number of logprobs to return per token

    Returns:
        CompletionPayloadWithLogprobs that validates logprobs in response
    """
    body: Dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": logprobs,
    }

    return CompletionPayloadWithLogprobs(
        body=body,
        repeat_count=repeat_count,
        expected_log=[],
        expected_response=expected_response or ["AI", "knock", "joke"],
    )


def responses_payload_default(
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 200,
    temperature: float = 0.0,
) -> ResponsesPayload:
    """Create a default Responses API payload (non-streaming).

    For full compliance testing, use the OpenResponses bun CLI instead.
    """
    return ResponsesPayload(
        body={
            "input": TEXT_PROMPT,
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        },
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
    )


def responses_stream_payload_default(
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 200,
    temperature: float = 0.0,
) -> ResponsesStreamPayload:
    """Create a default Responses API streaming payload.

    For full compliance testing, use the OpenResponses bun CLI instead.
    """
    return ResponsesStreamPayload(
        body={
            "input": TEXT_PROMPT,
            "stream": True,
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        },
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
    )


def responses_payload_with_logprobs(
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    max_tokens: int = 50,
    temperature: float = 0.0,
    top_logprobs: int = 3,
    extra_body: Optional[Dict[str, Any]] = None,
) -> ResponsesPayloadWithLogprobs:
    """Create a non-streaming Responses payload that requests output logprobs."""
    body: Dict[str, Any] = {
        "input": TEXT_PROMPT,
        "max_output_tokens": max_tokens,
        "temperature": temperature,
        "include": ["message.output_text.logprobs"],
        "top_logprobs": top_logprobs,
    }
    if extra_body:
        body.update(extra_body)
    return ResponsesPayloadWithLogprobs(
        body=body,
        repeat_count=repeat_count,
        expected_log=[],
        expected_response=expected_response or ["AI", "knock", "joke"],
    )


def responses_stream_payload_with_logprobs(
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    max_tokens: int = 50,
    temperature: float = 0.0,
    top_logprobs: int = 3,
    extra_body: Optional[Dict[str, Any]] = None,
) -> ResponsesStreamPayloadWithLogprobs:
    """Create a streaming Responses payload that requests output logprobs."""
    body: Dict[str, Any] = {
        "input": TEXT_PROMPT,
        "stream": True,
        "max_output_tokens": max_tokens,
        "temperature": temperature,
        "include": ["message.output_text.logprobs"],
        "top_logprobs": top_logprobs,
    }
    if extra_body:
        body.update(extra_body)
    return ResponsesStreamPayloadWithLogprobs(
        body=body,
        repeat_count=repeat_count,
        expected_log=[],
        expected_response=expected_response or ["AI", "knock", "joke"],
    )


def anthropic_messages_payload_default(
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 200,
    temperature: float = 0.0,
) -> AnthropicMessagesPayload:
    """Create a default Anthropic Messages API payload (non-streaming)."""
    return AnthropicMessagesPayload(
        body={
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": TEXT_PROMPT,
                }
            ],
            "temperature": temperature,
        },
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
    )


def anthropic_messages_stream_payload_default(
    repeat_count: int = 1,
    expected_response: Optional[List[str]] = None,
    expected_log: Optional[List[str]] = None,
    max_tokens: int = 200,
    temperature: float = 0.0,
) -> AnthropicMessagesStreamPayload:
    """Create a default Anthropic Messages API streaming payload."""
    return AnthropicMessagesStreamPayload(
        body={
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": TEXT_PROMPT,
                }
            ],
            "stream": True,
            "temperature": temperature,
        },
        repeat_count=repeat_count,
        expected_log=expected_log or [],
        expected_response=expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
    )


def elastic_ep_scale_payload(
    new_data_parallel_size: int,
    content: str = TEXT_PROMPT,
    max_tokens: int = 64,
    expected_response: Optional[List[str]] = None,
    system_port: int = DefaultPort.SYSTEM1.value,
    timeout: int = 300,
) -> ElasticEPScalePayload:
    """Scale the live data-parallel size, then verify a chat still completes."""
    return ElasticEPScalePayload(
        body={
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        new_data_parallel_size=new_data_parallel_size,
        system_port=system_port,
        expected_response=expected_response
        or ["AI", "knock", "joke", "think", "artificial", "intelligence"],
        timeout=timeout,
    )
