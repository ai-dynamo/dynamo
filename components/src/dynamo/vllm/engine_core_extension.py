# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EngineCore utilities installed through vLLM's general plugin loader."""

from vllm.utils.network_utils import get_ip, get_tcp_uri, split_zmq_path
from vllm.v1.engine.core import EngineCore


def get_dynamo_kv_event_source(engine: EngineCore) -> tuple[int, str]:
    """Return the rank and resolved endpoint from the publisher's own process."""
    config = engine.scheduler.get_kv_event_publisher_config()
    if config is None or config.publisher != "zmq":
        raise RuntimeError("DP rank has no ZMQ KV event publisher")
    endpoint = config.endpoint
    scheme, host, port = split_zmq_path(endpoint)
    if scheme == "tcp" and host in ("*", "0.0.0.0", "::"):
        host = get_ip()
        if host in ("", "*", "0.0.0.0", "::"):
            raise RuntimeError("KV event publisher needs a reachable node IP")
        endpoint = get_tcp_uri(host, int(port))
    return engine.vllm_config.parallel_config.data_parallel_index, endpoint


def install_kv_event_source_utility() -> None:
    """Install in every EngineCore, including workers using vLLM's scheduler."""
    EngineCore.get_dynamo_kv_event_source = get_dynamo_kv_event_source
