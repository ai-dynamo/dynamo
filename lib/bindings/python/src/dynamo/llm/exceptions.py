# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging

from dynamo._core import Cancelled as Cancelled
from dynamo._core import CannotConnect as CannotConnect
from dynamo._core import ConnectionTimeout as ConnectionTimeout
from dynamo._core import Disconnected as Disconnected
from dynamo._core import DynamoException as DynamoException
from dynamo._core import EngineShutdown as EngineShutdown
from dynamo._core import InvalidArgument as InvalidArgument
from dynamo._core import RoutedEngineError as RoutedEngineError
from dynamo._core import RouterQueueLimitExceeded as RouterQueueLimitExceeded
from dynamo._core import SelectionServiceError as SelectionServiceError
from dynamo._core import StreamIncomplete as StreamIncomplete
from dynamo._core import Unknown as Unknown
from dynamo._core import WorkerOverloaded as WorkerOverloaded
from dynamo._core import WorkerUnavailable as WorkerUnavailable

logger = logging.getLogger(__name__)

_MAX_MESSAGE_LENGTH = 8192


class RequestRejectedBeforeExecution(InvalidArgument):
    """The worker rejected these inputs before submitting any engine work."""

    _dynamo_rejected_before_execution = True


class HttpError(Exception):
    def __init__(self, code: int, message: str):
        # These ValueErrors are easier to trace to here than the TypeErrors that
        # would be raised otherwise.
        if not isinstance(code, int) or isinstance(code, bool):
            raise ValueError("HttpError status code must be an integer")

        if not isinstance(message, str):
            raise ValueError("HttpError message must be a string")

        if not (0 <= code < 600):
            raise ValueError("HTTP status code must be an integer between 0 and 599")

        if len(message) > _MAX_MESSAGE_LENGTH:
            logger.warning(
                f"HttpError message length {len(message)} exceeds max length {_MAX_MESSAGE_LENGTH}, truncating..."
            )
            message = message[: (_MAX_MESSAGE_LENGTH - 3)] + "..."

        self.code = code
        self.message = message

        super().__init__(f"HTTP {code}: {message}")
