# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

from dynamo.common.multimodal import TransferRequest
from dynamo.common.utils.token_ids import token_ids_to_list

TokenIdType = int


# ============================================================================
# Standard LLM Protocol Types
# ============================================================================
# derived from lib/frontend/protocols/src/worker/preprocessor.rs
class StopConditions(BaseModel):
    max_tokens: Optional[int] = None
    stop: Optional[List[str]] = None
    stop_token_ids: Optional[List[TokenIdType]] = None
    stop_token_ids_hidden: Optional[List[TokenIdType]] = None
    min_tokens: Optional[int] = None
    ignore_eos: Optional[bool] = None
    max_thinking_tokens: Annotated[
        int, Field(strict=True, ge=0, le=2**32 - 1)
    ] | None = None


class SamplingOptions(BaseModel):
    n: Optional[int] = None
    best_of: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    use_beam_search: Optional[bool] = None
    length_penalty: Optional[float] = None
    seed: Optional[int] = None
    watermarking: Optional[bool] = None
    # Keys arrive as int on the msgpack request plane and as str on JSON; lax mode coerces both.
    logit_bias: Optional[Dict[int, float]] = None


class PreprocessedRequest(BaseModel):
    token_ids: List[TokenIdType]
    stop_conditions: StopConditions
    sampling_options: SamplingOptions
    require_reasoning: bool = False
    eos_token_ids: List[TokenIdType] = Field(default_factory=list)
    mdc_sum: Optional[str] = None
    annotations: List[str] = Field(default_factory=list)

    @field_validator("token_ids", mode="before")
    @classmethod
    def _unpack_token_ids(cls, value: Any) -> Any:
        """Decode the request plane's packed token-id form before validation.

        With ``DYN_TOKEN_IDS_AS_BYTES`` the ingress serializes ``token_ids`` as a
        single packed little-endian int32 blob on the msgpack request plane, so
        the worker receives ``bytes`` rather than a sequence. Mirror the Rust
        reader (``deserialize_token_ids`` in
        ``lib/frontend/protocols/src/worker/preprocessor.rs``), which accepts
        both wire forms, so the ``List`` field validates either. Plain lists,
        ``bytes``/``bytearray``/``memoryview`` and array-likes are all handled by
        ``token_ids_to_list``.
        """
        return token_ids_to_list(value)


EmbeddingInput = Union[str, List[str], List[int], List[List[int]]]


class EmbeddingRequest(BaseModel):
    model: str
    input: EmbeddingInput
    user: Optional[str] = None
    dimensions: Optional[
        int
    ] = None  # only supported in text-embedding-3 and later models from OpenAI
    encoding_format: Literal["float", "base64"] = "float"


class RerankRequest(BaseModel):
    """SGLang-compatible text-only cross-encoder rerank request."""

    model: str
    query: str
    documents: List[str]
    top_n: Optional[int] = None
    return_documents: bool = True


class DisaggPreprocessedRequest(BaseModel):
    request: Union[PreprocessedRequest, ChatCompletionRequest]
    sampling_params: dict
    data_parallel_rank: Optional[int] = None


# ============================================================================
# Multimodal Protocol Types
# ============================================================================


class TextContent(BaseModel):
    type: Literal["text"]
    text: str


class ImageURLDetail(BaseModel):
    url: str


class ImageContent(BaseModel):
    type: Literal["image_url"]
    image_url: ImageURLDetail


class VideoURLDetail(BaseModel):
    url: str


class VideoContent(BaseModel):
    type: Literal["video_url"]
    video_url: VideoURLDetail


MessageContent = Union[TextContent, ImageContent, VideoContent]


class ChatMessage(BaseModel):
    role: Literal["user", "system", "assistant"]
    content: List[MessageContent]


class MultiModalRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stream: Optional[bool] = False


class MultiModalInput(BaseModel):
    image_url: Optional[str] = None
    video_url: Optional[str] = None


# One MultiModalGroup carries timestamps for a single video.
SingleVideoTimestamps = List[float]


class MultiModalGroup(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    multimodal_input: Optional[MultiModalInput] = Field(default_factory=MultiModalInput)
    image_grid_thw: Optional[List[Any]] = None
    video_grid_thw: Optional[List[Any]] = None
    second_per_grid_ts: Optional[float] = None
    video_timestamps: Optional[SingleVideoTimestamps] = None
    num_mm_tokens: Optional[int] = None


class SglangMultimodalRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    request: PreprocessedRequest
    multimodal_inputs: List[MultiModalGroup] = Field(default_factory=list)
    # Shared embedding transfer metadata for the entire multimodal request.
    embeddings_shape: Optional[
        Union[Tuple[int, int], Tuple[int, int, int], Tuple[int, int, int, int]]
    ] = None
    transfer_payload: Optional[TransferRequest] = None


class DisaggSglangMultimodalRequest(BaseModel):
    request: SglangMultimodalRequest
    sampling_params: dict
    data_parallel_rank: Optional[int] = None
