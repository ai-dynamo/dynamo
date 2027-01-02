# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PrefillHandler."""

from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping to avoid errors during collection with '-m gpu_0'. "
        "CUDA/GPU not available, but tensorrt_llm import and the test require GPU.",
        allow_module_level=True,
    )
from tensorrt_llm.llmapi import DisaggregatedParams

from dynamo._core import _raise_routed_http_error
from dynamo.llm.exceptions import DynamoException, InvalidArgument, RoutedEngineError
from dynamo.trtllm.request_handlers.handlers import PrefillHandler
from dynamo.trtllm.tests.request_handlers.utils import (
    create_mock_encoder_cache,
    run_generate_with_mock_fetch,
    setup_multimodal_config,
)
from dynamo.trtllm.tests.utils import create_mock_request_handler_config

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.gpu_0,
]

FETCH_PATCH_PATH = (
    "dynamo.trtllm.request_handlers.handlers.fetch_embeddings_from_encoder"
)


class TestPrefillHandlerInit:
    """Tests for PrefillHandler initialization."""

    def test_init_with_encoder_cache(self):
        """Test PrefillHandler can be initialized with encoder_cache."""
        config = create_mock_request_handler_config(disaggregation_mode="prefill")
        cache = create_mock_encoder_cache()

        handler = PrefillHandler(config, encoder_cache=cache)

        assert handler.engine == config.engine
        assert handler._encoder_cache == cache


class TestPrefillHandlerGenerate:
    """Tests for PrefillHandler.generate method."""

    @pytest.mark.asyncio
    async def test_embeddings_passed_to_generate_locally(self):
        """Cache path: List[Tensor] passed as embeddings."""
        config = create_mock_request_handler_config(disaggregation_mode="prefill")
        setup_multimodal_config(config, ["http://example.com/image.jpg"])
        handler = PrefillHandler(config, encoder_cache=create_mock_encoder_cache())

        expected_embeddings = [torch.randn(10, 256)]

        embeddings, ep_params = await run_generate_with_mock_fetch(
            handler, FETCH_PATCH_PATH, expected_embeddings
        )

        assert embeddings is expected_embeddings
        assert ep_params is None

    @pytest.mark.asyncio
    async def test_disaggregated_params_passed_to_generate_locally(self):
        """No-cache path: DisaggregatedParams passed as ep_params."""
        config = create_mock_request_handler_config(disaggregation_mode="prefill")
        setup_multimodal_config(config, ["http://example.com/image.jpg"])
        handler = PrefillHandler(config, encoder_cache=None)

        expected_params = DisaggregatedParams(request_type="context_only")

        embeddings, ep_params = await run_generate_with_mock_fetch(
            handler, FETCH_PATCH_PATH, expected_params
        )

        assert embeddings is None
        assert ep_params is expected_params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        ValueError("encoder failed"),
        TypeError("encoder failed"),
        InvalidArgument("invalid image"),
        413,
        415,
    ],
)
async def test_encoder_relay_preserves_client_errors_and_converts_stream_failures(
    failure,
):
    failures = []

    async def stream():
        try:
            if isinstance(failure, int):
                _raise_routed_http_error(
                    failure, "private media detail", routed_engine=False
                )
            raise failure
        except (DynamoException, ValueError, TypeError) as error:
            failures.append(error)
            raise
        yield

    client = MagicMock()
    client.round_robin = AsyncMock(return_value=stream())
    handler = PrefillHandler.__new__(PrefillHandler)
    handler.encode_client = client
    handler.connector = MagicMock()
    expected = (
        RoutedEngineError
        if isinstance(failure, int)
        else InvalidArgument
        if isinstance(failure, InvalidArgument)
        else RuntimeError
    )
    with pytest.raises(expected) as raised:
        await handler.remote_encode_with_nixl({}, context=None)
    if expected is RuntimeError:
        assert raised.value.__cause__ is failures[0]
    else:
        assert raised.value is failures[0]
