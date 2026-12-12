# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KV-aware per-worker session admission and routing for multi-turn agentic RL.

Background & Motivation
-----------------------
In long-horizon agentic RL rollouts (e.g., 50+ turns per trajectory, 100K+
tokens per session), hundreds of multi-turn trajectories run concurrently on a
pool of inference replicas (SGLang / vLLM):

1. **Static concurrency breaks**: Setting a fixed limit too low leaves GPUs
   under-utilized; setting it too high overflows KV cache, causing request
   retraction, prefix cache thrashing, and throughput collapse.
2. **Naive per-worker KV routing breaks ("delayed-feedback siphoning")**:
   When a worker finishes several long trajectories, its KV usage temporarily
   drops. If the router floods it with many brand-new (Turn-1) sessions that
   look tiny right now, all of them grow together 10-20 minutes later and
   blow up that worker's KV cache.
3. **Global throttling and AIMD are suboptimal**: Throttling the whole cluster
   when one worker gets heavy wastes healthy peers, while classic AIMD
   backoffs over-shrink on transient chunked-prefill queues.
4. **Colocated RL sleep / wake-up**: Between rollout steps, engines sleep for
   policy training and wake up with empty KV caches while hundreds of in-flight
   trajectories re-prefill. Admission must freeze during both windows.

How This Module Solves It
-------------------------
- **Turn-1 vs Turn-2..N separation**: Only brand-new (Turn-1) sessions wait in
  the admission queue when workers are full. Already-admitted sessions
  (Turn 2..N) bypass the queue and always go straight to their pinned worker
  so prefix caches stay hot and running trajectories never stall.
- **Per-worker KV capacity estimation**: Periodically scrapes each worker's
  ``/metrics`` endpoint to estimate the cluster-wide average KV footprint per
  active session (``k_bar = sum(kv) / sum(active)``). Each worker's session cap
  is set directly from ``floor(kv_target / max(k_bar, k_local))``:
  - Workers with young/short sessions are capped using ``k_bar`` so they do
    not siphon excess Turn-1 sessions.
  - Workers with unusually long sessions shrink independently using their own
    ``k_local`` without slowing down healthy peers.
- **Colocate sleep / re-prefill freeze**: Detects sleep (0 running, ~0% KV) and
  wake-up re-prefill bursts, holding Turn-1 admission and freezing ``k_bar``
  until steady decoding resumes.
- **Dynamo SelectionService + Ray plugin**: Runs atop Dynamo's in-process Rust
  ``dynamo._core.SelectionService`` (session affinity, reservation tracking,
  optional prefix overlap) and exposes ``DynamoRLRayRouter`` for zero-intrusion
  plugin loading via ``router_config_path`` (e.g., in ``verl``).

Main Components
---------------
- Metrics helpers: :class:`WorkerKVMetrics`, :func:`parse_worker_kv_metrics`,
  :func:`_scrape_worker_metrics_sync` — fetch & parse SGLang/vLLM ``/metrics``.
- Config & state: :class:`KVAdmissionConfig`, :class:`_WorkerState`.
- Core controller: :class:`DynamoKVAdmissionController` — pure ``asyncio``
  controller handling admission/routing (``admit_or_route``), lifecycle
  updates (``release_turn``, ``release_session``), and background KV-based
  capacity updates (``observe_metrics``, ``_poll_loop``).
- Ray adapter: :class:`_DynamoRLRayRouterImpl` / :data:`DynamoRLRayRouter` —
  thin Ray actor wrapper implementing the rollout load-balancer interface.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import time
import urllib.request
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

# ---- Backend-agnostic Prometheus /metrics parsing (SGLang + vLLM) ----

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)

_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "kv_usage": ("sglang:token_usage", "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"),
    "mamba_usage": ("sglang:mamba_usage",),
    "num_running": ("sglang:num_running_reqs", "vllm:num_requests_running"),
    "num_queued": ("sglang:num_queue_reqs", "vllm:num_requests_waiting"),
    "num_retracted": ("sglang:num_retracted_reqs",),
    "cache_hit_rate": ("sglang:cache_hit_rate",),
    "gen_throughput": ("sglang:gen_throughput",),
}


@dataclass(frozen=True)
class WorkerKVMetrics:
    """Single-scrape telemetry from one rollout worker's ``/metrics`` endpoint."""

    address: str
    kv_usage: float = 0.0
    ema_kv: float = 0.0
    mamba_usage: float = 0.0
    num_running: float = 0.0
    num_queued: float = 0.0
    num_retracted: float = 0.0
    cache_hit_rate: float | None = None
    gen_throughput: float = 0.0
    ok: bool = True


def parse_worker_kv_metrics(text: str, address: str) -> WorkerKVMetrics:
    """Parse SGLang / vLLM Prometheus exposition text into :class:`WorkerKVMetrics`."""
    raw: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        try:
            val = float(val_s)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        raw[name] = raw.get(name, 0.0) + val

    def _pick(key: str, default: float | None = 0.0) -> float | None:
        for alias in _METRIC_ALIASES[key]:
            if alias in raw:
                return raw[alias]
        return default

    kv = max(0.0, min(1.0, float(_pick("kv_usage", 0.0) or 0.0)))
    mamba = max(0.0, min(1.0, float(_pick("mamba_usage", 0.0) or 0.0)))
    hit = _pick("cache_hit_rate", None)
    if hit is not None:
        hit = max(0.0, min(1.0, float(hit)))
    return WorkerKVMetrics(
        address=address,
        kv_usage=kv,
        mamba_usage=mamba,
        num_running=max(0.0, float(_pick("num_running", 0.0) or 0.0)),
        num_queued=max(0.0, float(_pick("num_queued", 0.0) or 0.0)),
        num_retracted=max(0.0, float(_pick("num_retracted", 0.0) or 0.0)),
        cache_hit_rate=hit,
        gen_throughput=max(0.0, float(_pick("gen_throughput", 0.0) or 0.0)),
        ok=True,
    )


def _scrape_worker_metrics_sync(address: str, timeout_s: float) -> WorkerKVMetrics:
    url = address if address.startswith(("http://", "https://")) else f"http://{address}"
    if not url.endswith("/metrics"):
        url = f"{url.rstrip('/')}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
        return parse_worker_kv_metrics(body, address)
    except Exception:
        return WorkerKVMetrics(address=address, ok=False)


# ---- Configuration ----


@dataclass
class KVAdmissionConfig:
    """Configuration for :class:`DynamoKVAdmissionController`."""

    # Dynamo SelectionService settings
    model_name: str = "default"
    block_size: int = 16
    total_kv_blocks: int = 500_000
    indexer_threads: int = 4
    use_selection_service: bool = True
    use_kv_events: bool = False
    enable_prompt_overlap: bool = False
    max_overlap_tokens: int = 4096
    overlap_tie_weight: float = 0.015
    session_affinity_ttl_secs: float = 18_000.0

    # Per-worker session capacity bounds
    max_sessions_per_worker: int = 128
    min_sessions_per_worker: int = 16
    initial_sessions_per_worker: int = 64
    cold_start_max_sessions_per_worker: int = 80
    cold_start_min_completions: int = 64

    # MPC KV-capacity setpoints and safety guards
    kv_target: float = 0.72
    hard_block_kv: float = 0.82
    emergency_kv: float = 0.88
    mamba_high_water: float = 0.80
    step_up: int = 2
    pace_completions_per_step_up: int = 1
    adjust_interval_s: float = 15.0
    lookahead_s: float = 20.0
    ema_alpha: float = 0.15
    kv_ema_alpha: float = 0.25
    rate_ema_alpha: float = 0.08
    k_bar_min_kv_mean: float = 0.25

    # Colocate sleep / wake-up re-prefill & sustained-queue guards
    re_prefill_queue_ratio: float = 0.10
    re_prefill_queue_min: int = 16
    re_prefill_max_kv: float = 0.62
    sustained_queue_ratio: float = 0.15
    sustained_queue_min: int = 8
    sustained_queue_polls: int = 2

    # Telemetry polling, logging & safety reaping
    poll_interval_s: float = 2.0
    http_timeout_s: float = 1.5
    log_interval_s: float = 30.0
    session_idle_ttl_secs: float = 18_000.0
    enable_polling: bool = True

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | None) -> KVAdmissionConfig:
        if not cfg:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in cfg.items() if k in known}
        return cls(**filtered)


@dataclass
class _WorkerState:
    worker_id: int
    address: str
    c_min: int
    c_max: int
    target: int
    active: int = 0
    inflight: int = 0
    admitted_since_poll: int = 0
    completed: int = 0
    completions_since_up: int = 0
    kv_usage: float = 0.0
    ema_kv: float = 0.0
    mamba_usage: float = 0.0
    num_running: float = 0.0
    num_queued: float = 0.0
    num_retracted: float = 0.0
    cache_hit_rate: float | None = None
    gen_throughput: float = 0.0
    prev_kv: float | None = None
    prev_ts: float | None = None
    ema_dkv_dt: float = 0.0
    consec_queued_polls: int = 0
    last_up_ts: float = 0.0


def _synthetic_session_tokens(session_id: str, block_size: int) -> list[int]:
    """Deterministic lightweight 1-block token sequence when prompt_ids are omitted."""
    h = hash(session_id) & 0x7FFF_FFFF
    base = 1000 + (h % 100_000)
    return [base + i for i in range(max(1, block_size))]


# ---- Core Controller (pure asyncio, 100% unit-testable without Ray) ----


class DynamoKVAdmissionController:
    """Real-KV-calibrated MPC session admission + Dynamo ``SelectionService`` router."""

    def __init__(
        self,
        worker_addresses: Sequence[str],
        config: KVAdmissionConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        selection_service: Any | None = None,
        metrics_fetcher: Callable[[Sequence[str]], Awaitable[list[WorkerKVMetrics]]] | None = None,
    ) -> None:
        self.config = config or KVAdmissionConfig()
        self._clock = clock
        self._metrics_fetcher = metrics_fetcher

        self._next_worker_id: int = 0
        self._workers: dict[str, _WorkerState] = {}
        self._wid_to_addr: dict[int, str] = {}
        for addr in sorted({str(a).strip() for a in worker_addresses if str(a).strip()}):
            self._register_worker_state(addr)

        self._active_sessions: dict[str, str] = {}
        self._session_last_seen: dict[str, float] = {}
        self._active_reservations: dict[str, deque[str]] = {}
        self._t1_waiters: deque[tuple[str, asyncio.Future[str]]] = deque()

        # Cluster-wide adaptive per-session KV estimator (frozen across sleep/re-prefill)
        self._kv_per_session: float = 0.0
        self._total_completed: int = 0
        self._engine_paused: bool = False
        self._in_reprefill: bool = False

        # Observability counters
        self._routed_t1: int = 0
        self._routed_tn: int = 0
        self._sel_svc_reservations: int = 0
        self._sel_svc_errors: int = 0
        self._last_log_ts: float = self._clock()

        # Optional Rust Dynamo SelectionService
        self._selection_service: Any | None = selection_service
        self._sel_svc_upserted: set[str] = set()
        self._init_lock: asyncio.Lock | None = None
        self._initialized: bool = False

        # Background polling
        self._poll_task: asyncio.Task[None] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._stopped: bool = False

    def _register_worker_state(self, address: str) -> _WorkerState:
        """Create and register tracking state for a new inference worker."""
        if address in self._workers:
            return self._workers[address]
        cfg = self.config
        wid = self._next_worker_id
        self._next_worker_id += 1
        c_max = max(1, int(cfg.max_sessions_per_worker))
        c_min = max(1, min(c_max, int(cfg.min_sessions_per_worker)))
        c_init = max(c_min, min(c_max, int(cfg.initial_sessions_per_worker)))
        st = _WorkerState(
            worker_id=wid,
            address=address,
            c_min=c_min,
            c_max=c_max,
            target=c_init,
        )
        self._workers[address] = st
        self._wid_to_addr[wid] = address
        return st

    def _maybe_create_selection_service(self) -> Any | None:
        """Lazily create the in-process Rust SelectionService if enabled and installed."""
        if self._selection_service is not None:
            return self._selection_service
        if not self.config.use_selection_service:
            return None
        try:
            if not self.config.use_kv_events:
                os.environ.setdefault("DYN_ROUTER_USE_KV_EVENTS", "false")
            os.environ.setdefault("DYN_LOG", "warn")
            os.environ.setdefault("RUST_LOG", "warn")
            from dynamo._core import SelectionService

            self._selection_service = SelectionService(
                indexer_threads=max(1, int(self.config.indexer_threads)),
                session_affinity_ttl_secs=max(1.0, float(self.config.session_affinity_ttl_secs)),
                session_affinity_mode="hard",
            )
            logger.info(
                "[dynamo-rl-router] initialized Rust dynamo._core.SelectionService "
                "(use_kv_events=%s, affinity_ttl=%.0fs, block_size=%d)",
                self.config.use_kv_events,
                self.config.session_affinity_ttl_secs,
                self.config.block_size,
            )
        except Exception as exc:
            logger.warning(
                "[dynamo-rl-router] dynamo._core.SelectionService unavailable (%s); "
                "continuing with pure Lookahead MPC controller",
                exc,
            )
            self._selection_service = None
        return self._selection_service

    async def _upsert_worker_to_selection_service(self, st: _WorkerState) -> None:
        """Register one worker endpoint into SelectionService (idempotent)."""
        svc = self._selection_service
        if svc is None or st.address in self._sel_svc_upserted:
            return
        try:
            payload: dict[str, Any] = {
                "worker_id": st.worker_id,
                "model_name": self.config.model_name,
                "endpoint": st.address,
                "block_size": self.config.block_size,
                "total_kv_blocks": self.config.total_kv_blocks,
            }
            await svc.upsert_worker(payload)
            self._sel_svc_upserted.add(st.address)
        except Exception as exc:
            self._sel_svc_errors += 1
            logger.warning(
                "[dynamo-rl-router] SelectionService.upsert_worker(%s) failed: %s",
                st.address,
                exc,
            )

    async def ensure_initialized(self) -> None:
        """Lazily initialize Dynamo SelectionService, workers, and background poller."""
        if self._initialized and not self._stopped:
            if self._selection_service is not None:
                for st in list(self._workers.values()):
                    if st.address not in self._sel_svc_upserted:
                        await self._upsert_worker_to_selection_service(st)
            return
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self._initialized and not self._stopped:
                return
            self._stopped = False
            self._maybe_create_selection_service()
            for st in list(self._workers.values()):
                await self._upsert_worker_to_selection_service(st)
            if self.config.enable_polling and self.config.poll_interval_s > 0:
                if self._poll_task is None or self._poll_task.done():
                    self._poll_task = asyncio.create_task(
                        self._poll_loop(), name="dynamo-rl-router-poller"
                    )
            self._initialized = True

    async def shutdown(self) -> None:
        """Stop background poller and cleanly shut down Dynamo SelectionService."""
        self._stopped = True
        task = self._poll_task
        self._poll_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        svc = self._selection_service
        if svc is not None and hasattr(svc, "shutdown_async"):
            try:
                await svc.shutdown_async()
            except Exception:
                pass

    async def add_workers(self, addresses: Sequence[str]) -> None:
        """Dynamically add inference workers and wake queued Turn-1 sessions."""
        for addr in addresses:
            addr_s = str(addr).strip()
            if not addr_s:
                continue
            st = self._register_worker_state(addr_s)
            if self._initialized:
                await self._upsert_worker_to_selection_service(st)
        self._wake_t1_waiters()

    async def remove_workers(self, addresses: Sequence[str]) -> None:
        """Remove inference workers and unbind sessions pinned to them."""
        for addr in addresses:
            st = self._workers.pop(addr, None)
            if st is None:
                continue
            self._wid_to_addr.pop(st.worker_id, None)
            self._sel_svc_upserted.discard(addr)
            if self._selection_service is not None:
                try:
                    await self._selection_service.delete_worker(st.worker_id)
                except Exception:
                    pass
            # Unbind sessions pointing to removed worker so retries can re-home cleanly.
            stale = [sid for sid, srv in self._active_sessions.items() if srv == addr]
            for sid in stale:
                self._active_sessions.pop(sid, None)
                self._session_last_seen.pop(sid, None)

    # ---- Lookahead KV & MPC Admission Logic ----

    @property
    def kv_per_session(self) -> float:
        return self._kv_per_session

    def _effective_kv(self, st: _WorkerState, live_kv: float | None = None) -> float:
        """Return lookahead KV usage: max(live KV, active * k_bar, live + recent admits)."""
        kv = st.kv_usage if live_kv is None else live_kv
        if self._kv_per_session > 0.0:
            lookahead = st.active * self._kv_per_session
            # Also reflect freshly admitted sessions since last /metrics poll.
            burst_floor = kv + st.admitted_since_poll * self._kv_per_session
            return max(kv, lookahead, burst_floor)
        return kv + (1.5 / max(1, st.c_max)) * st.admitted_since_poll

    def _is_sustained_queued(self, st: _WorkerState) -> bool:
        """Return True only when a worker stays heavily queued across multiple polls."""
        return st.consec_queued_polls >= max(1, int(self.config.sustained_queue_polls))

    def _is_worker_hard_blocked(self, st: _WorkerState) -> bool:
        """Return True if a worker must stop accepting new Turn-1 sessions for safety."""
        if self._engine_paused or self._in_reprefill:
            return True
        if st.active < st.c_min:
            return False
        eff_kv = self._effective_kv(st)
        return (
            st.kv_usage >= self.config.hard_block_kv
            or eff_kv >= self.config.hard_block_kv
            or st.mamba_usage >= self.config.mamba_high_water
            or st.num_retracted > 0
            or self._is_sustained_queued(st)
        )

    def _pick_admissible_worker(
        self,
        overlap_by_wid: Mapping[int, float] | None = None,
    ) -> _WorkerState | None:
        """Pick the lowest effective-KV worker with free capacity (optional prefix tie-break)."""
        eligible = [
            st
            for st in self._workers.values()
            if st.active < st.target and not self._is_worker_hard_blocked(st)
        ]
        if not eligible:
            return None

        ov_weight = max(0.0, float(self.config.overlap_tie_weight))

        def _score(st: _WorkerState) -> tuple[float, float, int, str]:
            eff_kv = self._effective_kv(st)
            ov_bonus = ov_weight * float(overlap_by_wid.get(st.worker_id, 0.0)) if overlap_by_wid else 0.0
            return (eff_kv - ov_bonus, st.kv_usage, st.active, st.address)

        return min(eligible, key=_score)

    def _wake_t1_waiters(self) -> None:
        """Admit queued Turn-1 sessions in FIFO order while eligible workers have capacity."""
        while self._t1_waiters:
            # Drop already-cancelled futures first.
            sid, fut = self._t1_waiters[0]
            if fut.done():
                self._t1_waiters.popleft()
                continue
            # If session was bound concurrently, resolve immediately.
            if sid in self._active_sessions and self._active_sessions[sid] in self._workers:
                self._t1_waiters.popleft()
                fut.set_result(self._active_sessions[sid])
                continue
            st = self._pick_admissible_worker()
            if st is None:
                break
            self._t1_waiters.popleft()
            st.active += 1
            st.admitted_since_poll += 1
            self._active_sessions[sid] = st.address
            self._session_last_seen[sid] = self._clock()
            fut.set_result(st.address)

    def _rollback_admission(self, session_id: str, server_id: str) -> None:
        """Undo a Turn-1 slot assignment if the waiting coroutine was cancelled."""
        if self._active_sessions.get(session_id) == server_id:
            self._active_sessions.pop(session_id, None)
            self._session_last_seen.pop(session_id, None)
            st = self._workers.get(server_id)
            if st is not None and st.active > 0:
                st.active -= 1
            self._wake_t1_waiters()

    async def _query_overlap_ratios(
        self, prompt_ids: Sequence[int] | None
    ) -> dict[int, float] | None:
        """Query Rust SelectionService RadixTree for per-worker prompt prefix overlap."""
        if (
            not self.config.enable_prompt_overlap
            or self._selection_service is None
            or not prompt_ids
        ):
            return None
        try:
            tokens = list(prompt_ids[: self.config.max_overlap_tokens])
            if len(tokens) < self.config.block_size:
                return None
            res = await self._selection_service.overlap_scores(
                {"model_name": self.config.model_name, "token_ids": tokens}
            )
            scores = res.get("scores", []) if isinstance(res, Mapping) else []
            denom = float(max(1, len(tokens)))
            return {
                int(item["worker_id"]): float(item.get("gpu", 0)) / denom
                for item in scores
                if isinstance(item, Mapping) and "worker_id" in item
            }
        except Exception:
            self._sel_svc_errors += 1
            return None

    async def _reserve_in_selection_service(
        self,
        *,
        session_id: str,
        st: _WorkerState,
        is_turn1: bool,
        prompt_ids: Sequence[int] | None,
    ) -> str | None:
        """Record a per-turn reservation and session affinity binding in SelectionService."""
        svc = self._selection_service
        if svc is None or st.address not in self._sel_svc_upserted:
            return None
        turn_id = f"{session_id}:{uuid4().hex[:12]}"
        if self.config.enable_prompt_overlap and prompt_ids:
            tokens = list(prompt_ids[: self.config.max_overlap_tokens])
        else:
            tokens = _synthetic_session_tokens(session_id, self.config.block_size)
        req: dict[str, Any] = {
            "model_name": self.config.model_name,
            "token_ids": tokens,
            "session_id": session_id,
            "selection_id": turn_id,
        }
        if is_turn1:
            req["pinned_worker"] = {"worker_id": st.worker_id, "dp_rank": 0}
        try:
            await svc.select_and_reserve(req)
            self._active_reservations.setdefault(session_id, deque()).append(turn_id)
            self._sel_svc_reservations += 1
            return turn_id
        except Exception as exc:
            self._sel_svc_errors += 1
            logger.debug(
                "[dynamo-rl-router] SelectionService.select_and_reserve(%s) failed: %s",
                session_id,
                exc,
            )
            return None

    async def admit_or_route(
        self,
        session_id: str,
        prompt_ids: Sequence[int] | None = None,
    ) -> str:
        """Route Turn 2..N immediately; admit Turn-1 via Lookahead MPC gate."""
        await self.ensure_initialized()
        if not self._workers:
            raise RuntimeError("No available servers in load balancer")

        now = self._clock()
        # Fast path: Turn 2..N (or partial-rollout resume) for an already-admitted session.
        bound_addr = self._active_sessions.get(session_id)
        if bound_addr is not None and bound_addr in self._workers:
            st = self._workers[bound_addr]
            st.inflight += 1
            self._session_last_seen[session_id] = now
            self._routed_tn += 1
            await self._reserve_in_selection_service(
                session_id=session_id, st=st, is_turn1=False, prompt_ids=prompt_ids
            )
            return bound_addr

        # Turn-1 path: check immediate admissibility if no queued Turn-1 ahead.
        chosen_addr: str | None = None
        if not self._t1_waiters:
            ov = await self._query_overlap_ratios(prompt_ids)
            # Re-check after optional await in case another coroutine queued or bound.
            bound_addr = self._active_sessions.get(session_id)
            if bound_addr is not None and bound_addr in self._workers:
                st = self._workers[bound_addr]
                st.inflight += 1
                self._session_last_seen[session_id] = self._clock()
                self._routed_tn += 1
                await self._reserve_in_selection_service(
                    session_id=session_id, st=st, is_turn1=False, prompt_ids=prompt_ids
                )
                return bound_addr
            if not self._t1_waiters:
                st = self._pick_admissible_worker(overlap_by_wid=ov)
                if st is not None:
                    st.active += 1
                    st.admitted_since_poll += 1
                    self._active_sessions[session_id] = st.address
                    self._session_last_seen[session_id] = self._clock()
                    chosen_addr = st.address

        if chosen_addr is None:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[str] = loop.create_future()
            self._t1_waiters.append((session_id, fut))
            try:
                chosen_addr = await fut
            except BaseException:
                if fut.done() and not fut.cancelled():
                    self._rollback_admission(session_id, fut.result())
                else:
                    fut.cancel()
                raise

        st = self._workers.get(chosen_addr)
        if st is None:
            self._active_sessions.pop(session_id, None)
            raise RuntimeError("No available servers in load balancer")
        st.inflight += 1
        self._routed_t1 += 1
        await self._reserve_in_selection_service(
            session_id=session_id, st=st, is_turn1=True, prompt_ids=prompt_ids
        )
        return chosen_addr

    def bind_session(self, session_id: str, server_id: str) -> bool:
        """Optional explicit pre-binding (backward compatibility with external limiters)."""
        st = self._workers.get(server_id)
        if st is None:
            return False
        prev = self._active_sessions.get(session_id)
        if prev == server_id:
            return True
        if prev is not None and prev in self._workers and self._workers[prev].active > 0:
            self._workers[prev].active -= 1
        st.active += 1
        self._active_sessions[session_id] = server_id
        self._session_last_seen[session_id] = self._clock()
        return True

    async def release_turn(self, server_id: str, session_id: str | None = None) -> None:
        """Release one in-flight turn (decrements inflight + frees Dynamo reservation)."""
        st = self._workers.get(server_id)
        if st is not None and st.inflight > 0:
            st.inflight -= 1
        if session_id is not None:
            self._session_last_seen[session_id] = self._clock()
            q = self._active_reservations.get(session_id)
            if q:
                turn_id = q.popleft()
                if not q:
                    self._active_reservations.pop(session_id, None)
                if self._selection_service is not None:
                    try:
                        await self._selection_service.free_reservation(turn_id)
                    except Exception:
                        pass

    def release_session(self, session_id: str) -> None:
        """Release a completed/aborted multi-turn session and wake queued Turn-1 sessions."""
        server_id = self._active_sessions.pop(session_id, None)
        self._session_last_seen.pop(session_id, None)
        # Clean up any leftover turn reservations asynchronously if present.
        leftover = self._active_reservations.pop(session_id, None)
        if leftover and self._selection_service is not None:
            try:
                loop = asyncio.get_running_loop()
                for tid in leftover:
                    loop.create_task(self._free_reservation_quiet(tid))
            except RuntimeError:
                pass
        if server_id is None:
            return
        st = self._workers.get(server_id)
        if st is not None:
            if st.active > 0:
                st.active -= 1
            st.completed += 1
            st.completions_since_up += 1
        self._total_completed += 1
        self._wake_t1_waiters()

    async def _free_reservation_quiet(self, turn_id: str) -> None:
        if self._selection_service is not None:
            try:
                await self._selection_service.free_reservation(turn_id)
            except Exception:
                pass

    # ---- Telemetry Observation & MPC Control Loop ----

    def observe_metrics(
        self,
        metrics: Sequence[WorkerKVMetrics],
        *,
        timestamp: float | None = None,
    ) -> dict[str, int]:
        """Ingest one round of per-worker /metrics snapshots and update MPC targets."""
        now = self._clock() if timestamp is None else timestamp
        cfg = self.config
        valid = [m for m in metrics if m.ok and m.address in self._workers]
        if not valid:
            return {a: st.target for a, st in self._workers.items()}

        # 1. Update live telemetry & detect colocate pause / wake-up re-prefill.
        tot_run = sum(m.num_running for m in valid)
        tot_q = sum(m.num_queued for m in valid)
        kv_mean = sum(m.kv_usage for m in valid) / len(valid)
        tot_active = sum(st.active for st in self._workers.values())

        paused = tot_run == 0.0 and tot_q == 0.0 and max(m.kv_usage for m in valid) < 0.02
        reprefill_thresh = max(
            float(cfg.re_prefill_queue_min), tot_active * cfg.re_prefill_queue_ratio
        )
        in_reprefill = (
            (not paused)
            and (tot_q >= reprefill_thresh)
            and (kv_mean < min(cfg.re_prefill_max_kv, cfg.kv_target))
        )

        self._engine_paused = paused
        self._in_reprefill = in_reprefill

        for m in valid:
            st = self._workers[m.address]
            if not paused and st.prev_kv is not None and st.prev_ts is not None:
                dt = now - st.prev_ts
                if dt > 0.1:
                    inst_rate = (m.kv_usage - st.prev_kv) / dt
                    st.ema_dkv_dt = (
                        cfg.rate_ema_alpha * inst_rate + (1.0 - cfg.rate_ema_alpha) * st.ema_dkv_dt
                    )
                st.ema_kv = cfg.kv_ema_alpha * m.kv_usage + (1.0 - cfg.kv_ema_alpha) * st.ema_kv
            elif paused:
                st.prev_kv = None
                st.prev_ts = None
                st.ema_dkv_dt = 0.0
                st.ema_kv = 0.0
            else:
                st.ema_kv = m.kv_usage
            st.kv_usage = m.kv_usage
            st.mamba_usage = m.mamba_usage
            st.num_running = m.num_running
            st.num_queued = m.num_queued
            st.num_retracted = m.num_retracted
            st.cache_hit_rate = m.cache_hit_rate
            st.gen_throughput = m.gen_throughput
            st.admitted_since_poll = 0
            if not paused:
                st.prev_kv = m.kv_usage
                st.prev_ts = now
                q_thresh = max(
                    float(cfg.sustained_queue_min), st.active * cfg.sustained_queue_ratio
                )
                if m.num_queued >= q_thresh and m.kv_usage >= cfg.kv_target - 0.12:
                    st.consec_queued_polls += 1
                else:
                    st.consec_queued_polls = 0
            else:
                st.consec_queued_polls = 0

        if paused or in_reprefill:
            self._maybe_log_status(now, "paused" if paused else "reprefill_hold")
            return {a: st.target for a, st in self._workers.items()}

        # 2. Calibrate cluster-wide EMA per-session KV share k_bar.
        tracked_kv = sum(self._workers[m.address].kv_usage for m in valid)
        tracked_active = sum(self._workers[m.address].active for m in valid)
        if tracked_active >= max(1, len(valid)) and kv_mean >= cfg.k_bar_min_kv_mean:
            inst_k = tracked_kv / tracked_active
            if self._kv_per_session <= 0.0:
                self._kv_per_session = inst_k
            else:
                self._kv_per_session = (
                    cfg.ema_alpha * inst_k + (1.0 - cfg.ema_alpha) * self._kv_per_session
                )

        # 3. Compute direct MPC per-worker session capacity target (no AIMD windup).
        cold_phase = self._total_completed < cfg.cold_start_min_completions
        eff_c_max = (
            min(cfg.max_sessions_per_worker, cfg.cold_start_max_sessions_per_worker)
            if cold_phase
            else cfg.max_sessions_per_worker
        )
        has_waiters = any(not fut.done() for _, fut in self._t1_waiters)
        any_changed = False

        for m in valid:
            st = self._workers[m.address]
            old_t = st.target
            smooth_kv = st.ema_kv if st.ema_kv > 0.0 else st.kv_usage
            kv_proj = min(1.0, smooth_kv + cfg.lookahead_s * max(0.0, st.ema_dkv_dt))
            if self._kv_per_session > 0.0:
                k_local = smooth_kv / max(1, st.active) if st.active > 0 else self._kv_per_session
                k_eff = max(self._kv_per_session, k_local)
                desired = int(math.floor(cfg.kv_target / max(1e-6, k_eff)))
            else:
                # Pre-calibration cold start: allow gentle ACK-clocked ramp while KV is low.
                if st.kv_usage < cfg.kv_target - 0.12 and st.completions_since_up >= cfg.pace_completions_per_step_up:
                    desired = st.target + cfg.step_up
                else:
                    desired = st.target

            # Emergency clamp on severe KV spike or retraction.
            if st.kv_usage >= cfg.emergency_kv or st.num_retracted > 0 or st.mamba_usage >= cfg.mamba_high_water:
                anchor = st.active if st.active > 0 else st.target
                desired = min(desired, max(st.c_min, int(math.floor(anchor * 0.85))))

            desired = max(st.c_min, min(eff_c_max, desired))

            if desired < st.target:
                # Direct clamp to MPC capacity (never ratchets below desired!).
                st.target = desired
                st.completions_since_up = 0
            elif desired > st.target:
                demand_ok = has_waiters or st.active >= max(1, st.target - cfg.step_up)
                kv_ok = (
                    st.kv_usage < cfg.kv_target
                    and kv_proj < cfg.kv_target + 0.02
                    and (self._kv_per_session <= 0.0 or st.active * self._kv_per_session < cfg.kv_target)
                )
                pace_ok = st.completions_since_up >= cfg.pace_completions_per_step_up
                interval_ok = (st.last_up_ts <= 0.0) or ((now - st.last_up_ts) >= cfg.adjust_interval_s)
                if (
                    demand_ok
                    and kv_ok
                    and pace_ok
                    and interval_ok
                    and not self._is_sustained_queued(st)
                    and st.num_retracted == 0
                ):
                    st.target = min(desired, st.target + max(1, int(cfg.step_up)))
                    st.completions_since_up = 0
                    st.last_up_ts = now

            if st.target != old_t:
                any_changed = True

        # 4. Reap stale sessions if caller omitted release_session().
        if cfg.session_idle_ttl_secs > 0:
            cutoff = now - cfg.session_idle_ttl_secs
            expired = [
                sid
                for sid, ts in self._session_last_seen.items()
                if ts < cutoff and sid in self._active_sessions
            ]
            for sid in expired:
                self.release_session(sid)

        self._wake_t1_waiters()
        self._maybe_log_status(now, "mpc_adjust" if any_changed else "mpc_steady", force=any_changed)
        return {a: st.target for a, st in self._workers.items()}

    async def _poll_once(self) -> None:
        """Concurrently scrape /metrics from all workers and run one observe_metrics tick."""
        addrs = list(self._workers.keys())
        if not addrs:
            return
        if self._metrics_fetcher is not None:
            metrics = await self._metrics_fetcher(addrs)
        else:
            loop = asyncio.get_running_loop()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=min(16, max(2, len(addrs))),
                    thread_name_prefix="dynamo-rl-metrics",
                )
            futs = [
                loop.run_in_executor(
                    self._executor, _scrape_worker_metrics_sync, a, self.config.http_timeout_s
                )
                for a in addrs
            ]
            metrics = list(await asyncio.gather(*futs))
        self.observe_metrics(metrics)

    async def _poll_loop(self) -> None:
        """Background loop polling worker /metrics every poll_interval_s seconds."""
        while not self._stopped:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[dynamo-rl-router] metrics poll error: %s", exc)
            await asyncio.sleep(max(0.2, float(self.config.poll_interval_s)))

    def _maybe_log_status(self, now: float, state: str, *, force: bool = False) -> None:
        """Emit a compact cluster-wide telemetry summary on target changes or log_interval_s."""
        if not force and (now - self._last_log_ts) < self.config.log_interval_s:
            return
        self._last_log_ts = now
        if not self._workers:
            return
        ws = list(self._workers.values())
        targets = [w.target for w in ws]
        actives = [w.active for w in ws]
        kvs = [w.kv_usage for w in ws]
        effs = [self._effective_kv(w) for w in ws]
        blocked = sum(1 for w in ws if self._is_worker_hard_blocked(w))
        queued_t1 = sum(1 for _, fut in self._t1_waiters if not fut.done())
        hits = [w.cache_hit_rate for w in ws if w.cache_hit_rate is not None]
        hit_s = f"{(sum(hits) / len(hits)):.3f}" if hits else "n/a"
        logger.info(
            "[dynamo-rl-router] state=%s workers=%d target=%d[%d..%d] active=%d[%d..%d] "
            "queued_t1=%d done=%d blocked=%d kv_mean=%.3f kv=[%.3f..%.3f] eff=[%.3f..%.3f] "
            "k=%.4f mamba_max=%.3f run=%.0f q=%.0f ret=%.0f hit=%s tps=%.0f "
            "sel_svc=%s routed(t1=%d,tn=%d,res=%d,err=%d)",
            state,
            len(ws),
            sum(targets),
            min(targets),
            max(targets),
            sum(actives),
            min(actives),
            max(actives),
            queued_t1,
            self._total_completed,
            blocked,
            sum(kvs) / len(kvs),
            min(kvs),
            max(kvs),
            min(effs),
            max(effs),
            self._kv_per_session,
            max(w.mamba_usage for w in ws),
            sum(w.num_running for w in ws),
            sum(w.num_queued for w in ws),
            sum(w.num_retracted for w in ws),
            hit_s,
            sum(w.gen_throughput for w in ws),
            "on" if self._selection_service is not None else "off",
            self._routed_t1,
            self._routed_tn,
            self._sel_svc_reservations,
            self._sel_svc_errors,
        )

    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of per-worker targets, active counts, and KV."""
        ws = list(self._workers.values())
        return {
            "workers": {
                w.address: {
                    "worker_id": w.worker_id,
                    "target": w.target,
                    "active": w.active,
                    "inflight": w.inflight,
                    "kv_usage": w.kv_usage,
                    "eff_kv": self._effective_kv(w),
                    "blocked": self._is_worker_hard_blocked(w),
                    "completed": w.completed,
                }
                for w in ws
            },
            "total_target": sum(w.target for w in ws),
            "total_active": sum(w.active for w in ws),
            "total_inflight": sum(w.inflight for w in ws),
            "queued_t1": sum(1 for _, fut in self._t1_waiters if not fut.done()),
            "completed": self._total_completed,
            "kv_per_session": self._kv_per_session,
            "selection_service_active": self._selection_service is not None,
            "routed_t1": self._routed_t1,
            "routed_tn": self._routed_tn,
        }


# ---- Ray Router Plugin Adapter (compatible with verl router_config_path) ----


class _DynamoRLRayRouterImpl:
    """Async Ray actor router wrapping :class:`DynamoKVAdmissionController`."""

    def __init__(
        self,
        servers: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> None:
        logging.basicConfig(
            level=getattr(logging, os.getenv("DYNAMO_RL_LOG_LEVEL", "INFO"), logging.INFO),
            format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        )
        logger.setLevel(getattr(logging, os.getenv("DYNAMO_RL_LOG_LEVEL", "INFO"), logging.INFO))
        self._servers: dict[str, Any] = dict(servers)
        self._cfg = KVAdmissionConfig.from_mapping(config)
        self._controller = DynamoKVAdmissionController(
            worker_addresses=list(servers.keys()),
            config=self._cfg,
        )

    async def require_acquire_fields(self) -> list[str]:
        return ["prompt_ids"] if self._cfg.enable_prompt_overlap else []

    async def require_release_fields(self) -> list[str]:
        return ["request_id"]

    async def acquire_server(
        self,
        request_id: str,
        prompt_ids: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> tuple[str, Any]:
        server_id = await self._controller.admit_or_route(
            session_id=request_id, prompt_ids=prompt_ids
        )
        handle = self._servers.get(server_id)
        if handle is None:
            raise RuntimeError("No available servers in load balancer")
        return server_id, handle

    async def release_server(self, server_id: str, request_id: str | None = None) -> None:
        await self._controller.release_turn(server_id=server_id, session_id=request_id)

    async def bind_session(self, request_id: str, server_id: str) -> bool:
        return self._controller.bind_session(request_id, server_id)

    async def release_session(self, request_id: str) -> None:
        self._controller.release_session(request_id)

    async def add_servers(self, servers: dict[str, Any]) -> None:
        self._servers.update(servers)
        await self._controller.add_workers(list(servers.keys()))

    async def remove_servers(self, server_ids: list[str]) -> None:
        for sid in server_ids:
            self._servers.pop(sid, None)
        await self._controller.remove_workers(server_ids)

    async def get_all_servers(self) -> list[str]:
        return list(self._servers.keys())

    async def get_inflight_count(self, server_id: str) -> int:
        st = self._controller._workers.get(server_id)
        return st.inflight if st is not None else 0

    async def get_total_inflight(self) -> int:
        return sum(w.inflight for w in self._controller._workers.values())

    async def clear_sticky_cache(self) -> dict[str, Any]:
        cleared = len(self._controller._active_sessions)
        for sid in list(self._controller._active_sessions.keys()):
            self._controller.release_session(sid)
        return {
            "cleared_entries": cleared,
            "server_loads": {a: w.inflight for a, w in self._controller._workers.items()},
        }

    async def get_status(self) -> dict[str, Any]:
        status = self._controller.get_status()
        status["active_servers"] = len(self._servers)
        status["registered_handles"] = list(self._servers.keys())
        return status

    async def shutdown(self) -> None:
        await self._controller.shutdown()


try:
    import ray as _ray

    DynamoRLRayRouter: Any = _ray.remote(max_concurrency=4096)(_DynamoRLRayRouterImpl)
except ImportError:  # pragma: no cover - allow pure-Python testing without Ray
    DynamoRLRayRouter = _DynamoRLRayRouterImpl


__all__ = [
    "DynamoKVAdmissionController",
    "DynamoRLRayRouter",
    "KVAdmissionConfig",
    "WorkerKVMetrics",
    "parse_worker_kv_metrics",
]
