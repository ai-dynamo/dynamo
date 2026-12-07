# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connect vLLM scheduler callbacks to Duru's native worker implementation."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from dynamo._internal.duru import DuruWorker


class DuruScheduler(AsyncScheduler):
    """Native vLLM scheduling with Rust ranking and accepted-work publication."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.duru = DuruWorker(self)

    def add_request(self, request, *args, **kwargs):
        self.duru.validate_request(request)
        return super().add_request(request, *args, **kwargs)

    def schedule(self, *args, **kwargs):
        return self.duru.schedule(self, super().schedule, args, kwargs)

    def _update_after_schedule(self, scheduler_output):
        return self.duru.after_schedule(
            self, scheduler_output, super()._update_after_schedule
        )

    def update_from_output(self, scheduler_output, runner_output):
        return self.duru.accept_output(
            self, scheduler_output, runner_output, super().update_from_output
        )

    def _handle_failed_recving(self, failed_req_ids):
        rejected = super()._handle_failed_recving(failed_req_ids)
        self.duru.reject(rejected)
        return rejected

    def _handle_invalid_blocks(self, invalid_block_ids, num_scheduled_tokens):
        rejected = super()._handle_invalid_blocks(
            invalid_block_ids, num_scheduled_tokens
        )
        self.duru.reject(rejected)
        return rejected

    def finish_requests(self, *args, **kwargs):
        return self.duru.finish_requests(super().finish_requests, args, kwargs)

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            self.duru.close()
