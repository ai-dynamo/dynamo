# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The engine iteration metrics that the planner reads (FPM).

A ``ForwardPassMetrics`` message describes one engine iteration of one DP rank.
The planner gets a sample of the iterations: by default, workers publish when
the load changes and otherwise about twice a second. The planner decodes a
message, scales on it, and passes it to external plugins in the same encoding
(msgpack, keyed by field name).

The planner owns these types so that its core does not depend on Dynamo. They
are the consumer side of ``dynamo.common.forward_pass_metrics``, which the
Dynamo workers publish. ``tests/unit/test_forward_pass_metrics_contract.py``
keeps the two equal.
"""

from __future__ import annotations

import logging

import msgspec

logger = logging.getLogger(__name__)

FPM_VERSION: int = 1


class ScheduledRequestMetrics(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """The requests that ran in an iteration. A variance is 0.0 if the engine
    does not report it."""

    # Requests in prefill: new ones and further chunks of a chunked prefill.
    num_prefill_requests: int = 0
    # Prompt tokens computed in this iteration, without cached or earlier ones.
    sum_prefill_tokens: int = 0
    # Population variance of the full prompt lengths, not of the chunk sizes.
    var_prefill_length: float = 0.0
    # Prompt tokens read from the KV cache: prefix hits and earlier chunks.
    sum_prefill_kv_tokens: int = 0
    # Requests that generate output tokens.
    num_decode_requests: int = 0
    # Context tokens (prompt and output so far) of the decode requests.
    sum_decode_kv_tokens: int = 0
    # Population variance of those context lengths.
    var_decode_kv_tokens: float = 0.0


class QueuedRequestMetrics(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """The requests that waited. Token counts ignore the prefix cache, whose
    hits are unknown until a request is scheduled."""

    # Requests that wait for prefill.
    num_prefill_requests: int = 0
    # Their prompt tokens.
    sum_prefill_tokens: int = 0
    # Population variance of their prompt lengths.
    var_prefill_length: float = 0.0
    # Requests that wait for decode, such as preempted ones.
    num_decode_requests: int = 0
    # Their context tokens.
    sum_decode_kv_tokens: int = 0
    # Population variance of their context lengths.
    var_decode_kv_tokens: float = 0.0


class ForwardPassMetrics(
    msgspec.Struct,
    frozen=True,  # type: ignore[call-arg]
    gc=False,
):
    """One iteration of one DP rank, or a heartbeat.

    A heartbeat has ``wall_time`` 0 and no scheduled requests. Engines also
    send it during a long iteration, so it does not prove that the engine is
    idle.
    """

    # Schema version; ``decode`` rejects any other.
    version: int = FPM_VERSION
    # The worker, unique in the deployment.
    worker_id: str = ""
    dp_rank: int = 0
    # Rises with each message of a (worker_id, dp_rank); 0 if not set.
    counter_id: int = 0
    # Seconds that the iteration took, as the engine measures it (GPU time or
    # the time between two outputs); 0.0 for a heartbeat.
    wall_time: float = 0.0
    scheduled_requests: ScheduledRequestMetrics = ScheduledRequestMetrics()
    queued_requests: QueuedRequestMetrics = QueuedRequestMetrics()
    # The same for all ranks of one iteration, for a worker whose DP ranks step
    # together. It rises with each iteration. None for heartbeats, for ranks
    # that step on their own, and for engines that do not number iterations.
    iteration_id: int | None = None

    def is_idle(self) -> bool:
        """Whether no request is scheduled or queued."""
        return (
            self.scheduled_requests == ScheduledRequestMetrics()
            and self.queued_requests == QueuedRequestMetrics()
        )


_encoder = msgspec.msgpack.Encoder()
_decoder: msgspec.msgpack.Decoder[ForwardPassMetrics] = msgspec.msgpack.Decoder(
    ForwardPassMetrics
)


def encode(metrics: ForwardPassMetrics) -> bytes:
    return _encoder.encode(metrics)


def decode(data: bytes) -> ForwardPassMetrics | None:
    """The message, or ``None`` (with a warning) if it is malformed or has
    another schema version."""
    try:
        metrics = _decoder.decode(data)
    except Exception:
        logger.warning("Failed to decode ForwardPassMetrics message, skipping")
        return None
    if metrics.version != FPM_VERSION:
        logger.warning(
            "Unsupported ForwardPassMetrics version %d (expected %d), skipping",
            metrics.version,
            FPM_VERSION,
        )
        return None
    return metrics
