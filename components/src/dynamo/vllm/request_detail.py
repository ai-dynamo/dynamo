# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-request detail of forward pass metrics, from the state of vLLM's scheduler.

Published only with ``DYN_FPM_REQUEST_DETAIL`` set on the worker.
"""

from __future__ import annotations

from collections.abc import Iterable

import msgspec.structs
import vllm.envs as vllm_envs
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request, RequestStatus

from dynamo.common.forward_pass_metrics import KvLoad, PrefillProgress, RequestDetail

ENV_FPM_REQUEST_DETAIL = "DYN_FPM_REQUEST_DETAIL"

# vLLM adds "-" and 8 random characters to the request ID it is given
# (``InputProcessor.assign_request_id``).
_VLLM_ID_SUFFIX_LEN = 9


def _dynamo_request_id(request_id: str) -> str:
    if vllm_envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION:
        return request_id
    return request_id[:-_VLLM_ID_SUFFIX_LEN]


class RequestDetailTracker:
    """Follows KV loads from step to step and builds the detail of a pass."""

    def __init__(self) -> None:
        self._loading: dict[str, tuple[Request, KvLoad]] = {}
        # The latest state of each load that changed since the last pass.
        self._changed: dict[str, KvLoad] = {}

    def observe_loads(
        self, waiting: Iterable[Request], finished: set[str], now: float
    ) -> None:
        """Compare the KV loads in flight with the last step's.

        Call it for each step, also one that computes nothing: a load can start and
        finish while its engine has no other work.
        """
        loading = {
            request.request_id: request
            for request in waiting
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id not in finished
        }
        for request_id in self._loading.keys() - loading.keys():
            request, load = self._loading.pop(request_id)
            if RequestStatus.is_finished(request.status):
                # Aborted, so the load was cut short.
                self._changed.pop(request_id, None)
                continue
            self._changed[request_id] = msgspec.structs.replace(load, finish_time=now)
        for request_id in loading.keys() - self._loading.keys():
            request = loading[request_id]
            stats = request.prefill_stats
            load = KvLoad(
                request_id=_dynamo_request_id(request_id),
                # A preempted request loads again, without new statistics.
                num_tokens=(stats.num_external_cached_tokens if stats else 0)
                or request.num_computed_tokens,
                start_time=now,
            )
            self._loading[request_id] = (request, load)
            self._changed[request_id] = load

    def take(self, output: SchedulerOutput, now: float) -> RequestDetail:
        """The detail of the pass that computed ``output``, which ended at ``now``."""
        cached = output.scheduled_cached_reqs
        computed_before = [
            (request.req_id, request.num_computed_tokens)
            for request in output.scheduled_new_reqs
        ]
        computed_before += [
            (request_id, num_computed_tokens)
            for request_id, num_computed_tokens in zip(
                cached.req_ids, cached.num_computed_tokens
            )
            if cached.is_context_phase(request_id)
        ]
        kv_loads = list(self._changed.values())
        self._changed.clear()
        return RequestDetail(
            prefills=[
                PrefillProgress(
                    request_id=_dynamo_request_id(request_id),
                    num_tokens=output.num_scheduled_tokens.get(request_id, 0),
                    num_computed_tokens=num_computed_tokens,
                )
                for request_id, num_computed_tokens in computed_before
            ],
            kv_loads=kv_loads,
            end_time=now,
        )
