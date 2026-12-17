# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared retry helpers for Kubernetes APIs reached through vCluster."""

import asyncio
import logging
import os
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

VCLUSTER_CONNECTION_RETRY_LIMIT = 12
VCLUSTER_CONNECTION_RETRY_DELAY_SECONDS = 5
SERVICE_ACCOUNT_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
TELEPORT_KUBECONFIG_PATH = "/teleport/kubeconfig.yaml"

_Result = TypeVar("_Result")
_RetryableErrors = tuple[type[Exception], ...]


def in_cluster_runner() -> bool:
    """Whether this runner runs in the cluster that hosts the vCluster.

    Such a runner has a ServiceAccount token and no Teleport kubeconfig, and
    reaches vCluster workloads by their in-cluster addresses. The same check
    selects in-cluster mode in .github/actions/connect-vcluster.
    """
    return (
        os.path.isfile(SERVICE_ACCOUNT_TOKEN_PATH)
        and os.path.getsize(SERVICE_ACCOUNT_TOKEN_PATH) > 0
        and not os.path.exists(TELEPORT_KUBECONFIG_PATH)
    )


def retry_vcluster_api(
    operation: str,
    request: Callable[[], _Result],
    retryable_errors: _RetryableErrors,
    logger: logging.Logger,
) -> _Result:
    """Retry a synchronous vCluster API operation while its tunnel recovers."""
    for attempt in range(VCLUSTER_CONNECTION_RETRY_LIMIT + 1):
        try:
            return request()
        except retryable_errors as error:
            if attempt == VCLUSTER_CONNECTION_RETRY_LIMIT:
                raise
            logger.warning(
                "vCluster API connection failed while %s; the port-forward "
                "watchdog may restore the tunnel, retrying in %ss (%s/%s): %s",
                operation,
                VCLUSTER_CONNECTION_RETRY_DELAY_SECONDS,
                attempt + 1,
                VCLUSTER_CONNECTION_RETRY_LIMIT,
                error,
            )
            time.sleep(VCLUSTER_CONNECTION_RETRY_DELAY_SECONDS)

    raise AssertionError("unreachable")


async def retry_vcluster_api_async(
    operation: str,
    request: Callable[[], Awaitable[_Result]],
    retryable_errors: _RetryableErrors,
    logger: logging.Logger,
) -> _Result:
    """Retry an asynchronous vCluster API operation while its tunnel recovers."""
    for attempt in range(VCLUSTER_CONNECTION_RETRY_LIMIT + 1):
        try:
            return await request()
        except retryable_errors as error:
            if attempt == VCLUSTER_CONNECTION_RETRY_LIMIT:
                raise
            logger.warning(
                "vCluster API connection failed while %s; the port-forward "
                "watchdog may restore the tunnel, retrying in %ss (%s/%s): %s",
                operation,
                VCLUSTER_CONNECTION_RETRY_DELAY_SECONDS,
                attempt + 1,
                VCLUSTER_CONNECTION_RETRY_LIMIT,
                error,
            )
            await asyncio.sleep(VCLUSTER_CONNECTION_RETRY_DELAY_SECONDS)

    raise AssertionError("unreachable")
