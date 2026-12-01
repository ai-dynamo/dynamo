# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import mmap
import os
import secrets
import time
from dataclasses import dataclass
from itertools import chain


BOOKING_KEY = "dynamo_prefill_booking"
ATOMIC_SEQ_CST = 5
# Linux UAPI constants, also needed by Python builds with older libc headers.
F_ADD_SEALS = 1033
PREFILL_PAGE_SEALS = 0x01 | 0x02 | 0x04  # SEAL, SHRINK, GROW


@dataclass(frozen=True, slots=True)
class PendingChunk:
    request: object
    generation: int
    remaining: int


def attach_booking(params, request_id, routing):
    args = params.extra_args or {}
    booking = routing.get("progress_booking")
    if booking or BOOKING_KEY in args:
        args = dict(args)
        args.pop(BOOKING_KEY, None)
        if booking:
            args[BOOKING_KEY] = (request_id, *booking)
        params.extra_args = args or None


class ConfirmedPrefill:
    def __init__(self):
        self.pending = {}
        self.positions = {}
        self.page = None
        try:
            import fcntl

            store = getattr(ctypes.CDLL("libatomic.so.1"), "__atomic_store_8")
            store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
            store.restype = None
            fd = os.memfd_create(
                "dynamo-prefill", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
            )
            try:
                os.ftruncate(fd, 16)
                fcntl.fcntl(fd, F_ADD_SEALS, PREFILL_PAGE_SEALS)
                self.page = mmap.mmap(fd, 16)
            except (OSError, ValueError):
                os.close(fd)
                raise
        except (ImportError, OSError, AttributeError, ValueError):
            return
        self.fd = fd
        self.store = store
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.page))
        self.cookie = secrets.randbits(64)
        self.store(self.address + 8, self.cookie, ATOMIC_SEQ_CST)
        self.version = 0

    def invalidate(self):
        if self.page is not None:
            self.version += 1
            self.store(self.address, self.version, ATOMIC_SEQ_CST)

    def resume_snapshot(self):
        # schedule() may preempt. A completed pass without preemption preserves
        # the last confirmed position until the new output actually returns.
        if self.page is not None:
            self.version -= 1
            self.store(self.address, self.version, ATOMIC_SEQ_CST)

    def close(self):
        if self.page is not None:
            self.invalidate()
            self.page.close()
            self.page = None
            os.close(self.fd)

    def scheduled(self, output, requests):
        if self.page is None:
            return
        chunks = {}
        cached = output.scheduled_cached_reqs
        starts = ((r.req_id, r.num_computed_tokens) for r in output.scheduled_new_reqs)
        for rid, start in chain(
            starts, zip(cached.req_ids, cached.num_computed_tokens)
        ):
            req = requests.get(rid)
            if req is None or not self.booking(req):
                continue
            end = min(
                req.num_prompt_tokens, start + output.num_scheduled_tokens.get(rid, 0)
            )
            if start < end:
                chunks[rid] = PendingChunk(
                    req, req.num_preemptions, req.num_prompt_tokens - end
                )
        if chunks:
            self.pending[id(output)] = chunks

    @staticmethod
    def booking(req):
        args = getattr(getattr(req, "sampling_params", None), "extra_args", None)
        return args.get(BOOKING_KEY) if args else None

    def confirmed(self, output, result, requests, rank):
        chunks = self.pending.pop(id(output), {})
        if self.page is None:
            return None
        invalid = getattr(
            getattr(result, "kv_connector_output", None), "invalid_block_ids", None
        )
        if invalid:
            self.positions.clear()
            self.pending.clear()
            return None
        executed = getattr(result, "req_id_to_index", {}) or {}
        for rid, chunk in chunks.items():
            if (
                rid in executed
                and requests.get(rid) is chunk.request
                and chunk.request.num_preemptions == chunk.generation
            ):
                if chunk.remaining:
                    self.positions[rid] = chunk
                else:
                    self.positions.pop(rid, None)
        self.positions = {
            rid: chunk
            for rid, chunk in self.positions.items()
            if requests.get(rid) is chunk.request
            and chunk.generation == chunk.request.num_preemptions
        }
        if not self.positions:
            return None
        attempts = []
        remaining = 0
        for rid, req in requests.items():
            booking = self.booking(req)
            if not booking:
                return None
            attempts.append(booking)
            chunk = self.positions.get(rid)
            remaining += chunk.remaining if chunk else req.num_prompt_tokens
        return {
            "pid": os.getpid(),
            "fd": self.fd,
            "cookie": self.cookie,
            "version": self.version,
            "sampled_ns": time.monotonic_ns(),
            "dp_rank": rank,
            "attempts": attempts,
            "remaining": remaining,
        }
