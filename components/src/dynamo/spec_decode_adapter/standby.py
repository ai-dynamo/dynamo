# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A standby rank of the adapter. A draft decoder that spans several nodes runs one adapter
per Pod, and only rank 0 serves; every other rank runs as a standby.

A standby registers nothing, opens no session and serves no endpoint. It answers the health
and liveness probes on ``DYN_SYSTEM_PORT`` through the system status server that Dynamo's
runtime starts when it is created, before and without any endpoint: with no endpoint, both
probes report the runtime's own health, which the standby sets to ready. It first sets
``DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS`` to ``[]``: the operator sets it on worker Pods to
make the probes wait for the ``generate`` endpoint, which a standby never serves. Its
runtime uses process-local discovery, a TCP request plane and a ZMQ event plane, so it
reaches no discovery store or message bus. It exits cleanly on SIGTERM or SIGINT.

Without ``DYN_SYSTEM_PORT``, there is no system status server, and the standby only waits
for its signal.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal

from dynamo._core import DistributedRuntime
from dynamo.runtime.logging import configure_dynamo_logging

logger = logging.getLogger(__name__)

#: The endpoints the probes wait for; a standby has none.
USE_ENDPOINT_HEALTH_STATUS_ENV = "DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS"
SYSTEM_PORT_ENV = "DYN_SYSTEM_PORT"


async def serve(node_rank: int) -> None:
    """Answer the probes until SIGTERM or SIGINT."""
    # Read when the runtime is created.
    os.environ[USE_ENDPOINT_HEALTH_STATUS_ENV] = "[]"
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    runtime = DistributedRuntime(loop, "mem", "tcp", event_plane="zmq")
    try:
        runtime.set_health_status(True)
        url = runtime.system_status_server_url()
        if url is None:
            logger.warning(
                "%s is not set: this standby answers no health probes", SYSTEM_PORT_ENV
            )
        logger.info(
            "spec-decode adapter standby node_rank=%d system_status_server=%s",
            node_rank,
            url or "-",
        )
        await stop.wait()
        logger.info("spec-decode adapter standby node_rank=%d stopping", node_rank)
    finally:
        runtime.shutdown()


def run_standby(node_rank: int) -> None:
    """Run a standby rank until SIGTERM or SIGINT."""
    configure_dynamo_logging()
    asyncio.run(serve(node_rank))
