# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-worker methods the launcher calls by name in every model worker.

``AsyncLLM.collective_rpc`` reaches the model workers through the engine-core
client, which encodes the RPC with msgpack and refuses a Python callable
unless ``VLLM_ALLOW_INSECURE_SERIALIZATION=1``; a method name always goes
through. vLLM adds the class named by ``--worker-extension-cls`` to every
model worker's bases, so a method defined here can be called as
``collective_rpc("<method name>")``.

Every model worker imports this module, so it must stay free of import-time
side effects.
"""

from __future__ import annotations

from vllm.distributed import kv_transfer


class DynamoWorkerExtension:
    """vLLM worker extension for the launcher's calls into every model worker."""

    def dynamo_kv_connector_ready(self) -> bool:
        """Whether this rank's KV offloading tiers finished their deferred setup.

        A connector without a deferred host tier counts as ready, and so does a
        tier with no ``is_ready()``: vLLM releases before ``async_init`` set
        tiers up before the engine starts.

        Returns:
            True once every tier of this rank's KV connector is set up.
        """
        if not kv_transfer.has_kv_transfer_group():
            return True
        connector = kv_transfer.get_kv_transfer_group()
        for child in getattr(connector, "_connectors", (connector,)):
            tier = getattr(getattr(child, "connector_worker", None), "worker", None)
            is_ready = getattr(tier, "is_ready", None)
            if is_ready is not None and not is_ready():
                return False
        return True
