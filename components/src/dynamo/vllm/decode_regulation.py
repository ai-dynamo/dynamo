# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-step decode regulation inside the vLLM scheduler.

Under agent load, interactive requests miss their deadline because every decode
step is slow (a large batch with long contexts), not because their first token
is late. The lever is which *running* requests decode in each step.

Policy, once per ``schedule()`` call, over running requests in the decode phase:

  interactive   never skipped. With DYN_DECODE_REGULATION_PRIORITY_MIN set:
                Dynamo request priority (nvext.agent_hints.priority) >= that
                value; every lower-priority request is regulated. Unset: a
                request without agent session id, or whose session id starts
                with DYN_DECODE_REGULATION_INTERACTIVE_PREFIX. Both are read
                from the vLLM request (``priority``, Dynamo's negated;
                ``session_id``), which every Dynamo handler path fills
  forced        regulated, left out of the last K - 1 steps (by this policy
                or by vLLM itself); decodes this step (progress bound)
  opportunistic the other regulated requests; first-fit while the predicted
                step time stays inside T0 + rho * (tau - T0), most-skipped
                first, then cheapest context

Nothing is skipped while no interactive request is decoding, or when the whole
batch already fits the tightest interactive target, so the policy is free
outside overload. The prefill chunk
expected in the same step is added to every prediction.

Mechanism: a skipped request keeps its KV and its place in
``self.running``; the skip sets ``request.next_decode_eligible_step`` to
``current_step + 2`` before the parent ``schedule()`` increments ``current_step``,
so the parent's running loop passes over it for exactly this step. Requests are
never removed from ``self.running`` (that breaks preemption victim choice and
the running-request cap).

This module has no vLLM import, so the policy and the skip mixin are unit-tested
against a fake scheduler; ``decode_regulation_scheduler.DecodeRegulationScheduler``
binds the mixin to Dynamo's ``InstrumentedScheduler``.

Environment (prefix DYN_DECODE_REGULATION_):
  MODE              off | observe | class_blind (default off; a boolean such
                    as true / false maps to class_blind / off). class_blind
                    regulates; observe makes the same decisions but never
                    skips: the summary, metrics and trace show what regulation
                    would do, and the trace calibrates COEFFS
                    (decode_regulation_fit.py)
  COEFFS            a,b,c of T(n, L) = a + b*n + c*L ms
  PREFILL_COEFFS    q,p: a step with P > 0 prefill tokens adds q + p*P ms
                    (default 0,0: prefill ignored)
  TAU_INTERACTIVE_MS  fixed per-token target when DEADLINE is unset
  RHO               share of the slack opportunistic decodes may use, 0 to 1
  K                 a request is forced to decode after K - 1 steps without
                    one
  MAX_OPP_CTX       coarse guard: opportunistic context per step (0 = off)
  PRIORITY_MIN      requests with Dynamo priority >= this are interactive
  INTERACTIVE_PREFIX  session-id prefix marking interactive sessions when
                    PRIORITY_MIN is unset
  FAILSAFE_STEPS    fail open (stock vLLM scheduling) after this many
                    consecutive decode-only steps with the step-time bias
                    pinned at its 0.5 / 2.0 clamp (0 = never)
  DEADLINE          ttft_ms,per_token_ms: interactive requests get a
                    deadline-aware target (residual budget):
                    margin x (arrival + ttft_ms + per_token_ms x max_tokens -
                    now) / (max_tokens - generated). The step target is the
                    tightest; a request past its deadline, or without
                    max_tokens, gets the fixed TAU_INTERACTIVE_MS. Unset: the
                    fixed TAU_INTERACTIVE_MS for every interactive request
  SLACK_MARGIN      the margin above, above 0 and at most 1 (default 0.9)
  TRACE             JSONL path for per-step records; data-parallel rank r > 0
                    writes <TRACE>.dp<r>
  LOG_S             seconds between summary log lines
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional

from prometheus_client import CollectorRegistry, Counter, Gauge

from dynamo.common.configuration.utils import parse_bool
from dynamo.prometheus_names import name_prefix

logger = logging.getLogger(__name__)

MODES = ("off", "observe", "class_blind")
# Written from the EngineCore process through PROMETHEUS_MULTIPROC_DIR and
# forwarded by the worker's /metrics like the embedding-cache connector's.
DECODE_REGULATION_METRIC_PREFIX = f"{name_prefix.COMPONENT}_decode_regulation"


@dataclass
class DecodeRegulationConfig:
    mode: str = "off"
    coeffs: tuple = (6.4013, 0.227066, 0.000016055)
    prefill_coeffs: tuple = (0.0, 0.0)
    tau_interactive_ms: float = 18.48
    rho: float = 0.8
    k: int = 4
    max_opp_ctx: int = 0
    interactive_prefix: str = "interactive-"
    priority_min: Optional[int] = None
    failsafe_steps: int = 200
    deadline: Optional[tuple] = None  # (ttft_ms, per_token_ms)
    slack_margin: float = 0.9
    trace_path: str = ""
    log_s: float = 10.0

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @classmethod
    def from_env(
        cls, env: Optional[Mapping[str, str]] = None
    ) -> "DecodeRegulationConfig":
        env = os.environ if env is None else env
        c = cls()
        mode = env.get("DYN_DECODE_REGULATION_MODE", "off").strip().lower() or "off"
        if mode not in MODES:
            try:
                mode = "class_blind" if parse_bool(mode) else "off"
            except argparse.ArgumentTypeError:
                raise ValueError(
                    f"DYN_DECODE_REGULATION_MODE={mode!r}: expected one of {MODES} "
                    "or a boolean"
                ) from None
        c.mode = mode
        if mode == "off":
            # Off must not depend on the other settings: a bad value cannot break a
            # worker that never opted in.
            return c
        if env.get("DYN_DECODE_REGULATION_COEFFS"):
            parts = [float(x) for x in env["DYN_DECODE_REGULATION_COEFFS"].split(",")]
            if len(parts) != 3:
                raise ValueError(
                    "DYN_DECODE_REGULATION_COEFFS needs three numbers a,b,c"
                )
            c.coeffs = tuple(parts)
        if env.get("DYN_DECODE_REGULATION_PREFILL_COEFFS"):
            parts = [
                float(x) for x in env["DYN_DECODE_REGULATION_PREFILL_COEFFS"].split(",")
            ]
            if len(parts) != 2:
                raise ValueError(
                    "DYN_DECODE_REGULATION_PREFILL_COEFFS needs two numbers q,p"
                )
            c.prefill_coeffs = tuple(parts)
        c.tau_interactive_ms = float(
            env.get("DYN_DECODE_REGULATION_TAU_INTERACTIVE_MS", c.tau_interactive_ms)
        )
        c.rho = float(env.get("DYN_DECODE_REGULATION_RHO", c.rho))
        if not 0.0 <= c.rho <= 1.0:
            raise ValueError("DYN_DECODE_REGULATION_RHO must be between 0 and 1")
        c.k = int(env.get("DYN_DECODE_REGULATION_K", c.k))
        if c.k < 1:
            raise ValueError("DYN_DECODE_REGULATION_K must be >= 1")
        c.max_opp_ctx = int(env.get("DYN_DECODE_REGULATION_MAX_OPP_CTX", c.max_opp_ctx))
        c.interactive_prefix = env.get(
            "DYN_DECODE_REGULATION_INTERACTIVE_PREFIX", c.interactive_prefix
        )
        if env.get("DYN_DECODE_REGULATION_PRIORITY_MIN", "").strip():
            c.priority_min = int(env["DYN_DECODE_REGULATION_PRIORITY_MIN"])
        c.failsafe_steps = int(
            env.get("DYN_DECODE_REGULATION_FAILSAFE_STEPS", c.failsafe_steps)
        )
        if env.get("DYN_DECODE_REGULATION_DEADLINE", "").strip():
            parts = [float(x) for x in env["DYN_DECODE_REGULATION_DEADLINE"].split(",")]
            if len(parts) != 2:
                raise ValueError(
                    "DYN_DECODE_REGULATION_DEADLINE needs two numbers ttft_ms,per_token_ms"
                )
            c.deadline = tuple(parts)
        c.slack_margin = float(
            env.get("DYN_DECODE_REGULATION_SLACK_MARGIN", c.slack_margin)
        )
        if not 0.0 < c.slack_margin <= 1.0:
            raise ValueError(
                "DYN_DECODE_REGULATION_SLACK_MARGIN must be above 0 and at most 1"
            )
        c.trace_path = env.get("DYN_DECODE_REGULATION_TRACE", "")
        c.log_s = float(env.get("DYN_DECODE_REGULATION_LOG_S", c.log_s))
        return c


# ---------------------------------------------------------------------------
# Identity: from the vLLM request
# ---------------------------------------------------------------------------


def interactive_from_request(req: Any, cfg: DecodeRegulationConfig) -> bool:
    """Whether a vLLM request is interactive (never skipped).

    Reads what every Dynamo handler path already passes to ``engine.generate``:
    ``priority`` (Dynamo's priority, negated, as vLLM schedules by it) and
    ``session_id`` (``agent_context.session_id``). With ``priority_min``, a
    request is interactive iff its Dynamo priority is at least ``priority_min``.
    Without it, a request is interactive unless it has a session id that does
    not start with ``interactive_prefix``."""
    if cfg.priority_min is not None:
        return -req.priority >= cfg.priority_min
    sid = req.session_id
    if not isinstance(sid, str) or not sid.strip():
        return True
    prefix = cfg.interactive_prefix
    return bool(prefix) and sid.strip().startswith(prefix)


# ---------------------------------------------------------------------------
# Policy (pure)
# ---------------------------------------------------------------------------


@dataclass
class Cand:
    """A running request in the decode phase, as the policy sees it."""

    req_id: str
    ctx: int
    interactive: bool = True
    decoded: int = 0
    skip_run: int = 0
    # Per-token time this request can still afford (ms): its remaining deadline
    # over its remaining tokens. None, or not positive (past its deadline): the
    # fixed class target applies.
    tau_ms: Optional[float] = None


@dataclass
class Decision:
    skip: set = field(default_factory=set)
    engaged: bool = False
    tau_ms: float = 0.0
    pred_all_ms: float = 0.0
    pred_kept_ms: float = 0.0
    n_forced: int = 0
    n_opp: int = 0
    n_managed: int = 0  # regulated (non-interactive) decode-phase requests
    n_interactive: int = 0  # decode-phase requests never skipped


class DecodeRegulationPolicy:
    """Chooses, each step, which decode-phase requests skip; keeps cross-step state."""

    def __init__(self, cfg: DecodeRegulationConfig) -> None:
        self.cfg = cfg
        self.bias = 1.0  # EWMA of actual / predicted on decode-only steps
        self._skip_run: dict = {}
        # The last decision, for note_unscheduled(): the regulated requests it
        # considered, those it skipped, and their skip runs before it.
        self._last_managed: set = set()
        self._last_skip: set = set()
        self._prev_run: dict = {}

    def predict_raw(self, n: int, ctx: int) -> float:
        """Step time from the coefficients alone, before the bias correction."""
        a, b, c = self.cfg.coeffs
        return max(0.0, a + b * n + c * ctx)

    def predict(self, n: int, ctx: int) -> float:
        return self.bias * self.predict_raw(n, ctx)

    def predict_prefill(self, tokens: int) -> float:
        """Extra step time for a prefill chunk of ``tokens`` scheduled with the decodes."""
        if tokens <= 0:
            return 0.0
        q, p = self.cfg.prefill_coeffs
        return self.bias * max(0.0, q + p * tokens)

    def observe(self, raw_ms: float, actual_ms: float, alpha: float = 0.05) -> None:
        """Move the bias toward actual / raw for a step predicted ``raw_ms`` by
        ``predict_raw`` (independent of the bias in force when it was made)."""
        if raw_ms <= 0 or actual_ms <= 0:
            return
        r = actual_ms / raw_ms
        self.bias = min(2.0, max(0.5, (1 - alpha) * self.bias + alpha * r))

    def decide(self, cands: Iterable[Cand], prefill_tokens: int = 0) -> Decision:
        cands = list(cands)
        live = {c.req_id for c in cands}
        self._skip_run = {r: v for r, v in self._skip_run.items() if r in live}
        for c in cands:
            c.skip_run = self._skip_run.get(c.req_id, 0)
        d = Decision()
        if not self.cfg.enabled or not cands:
            return self._commit(d, cands)

        managed = [c for c in cands if not c.interactive]
        d.n_managed = len(managed)
        d.n_interactive = len(cands) - len(managed)
        if not managed or not d.n_interactive:
            # nothing to regulate, or no interactive request to protect: every
            # skip would only slow the regulated requests down
            return self._commit(d, cands)
        # The tightest interactive target. A request without a residual budget, or
        # already past its deadline, keeps the fixed target: protecting a late
        # request harder cannot make it on time, and would only starve agents.
        fixed = self.cfg.tau_interactive_ms
        d.tau_ms = min(
            c.tau_ms if c.tau_ms is not None and c.tau_ms > 0 else fixed
            for c in cands
            if c.interactive
        )
        extra = self.predict_prefill(prefill_tokens)
        d.pred_all_ms = self.predict(len(cands), sum(c.ctx for c in cands)) + extra
        if d.pred_all_ms <= d.tau_ms:
            d.pred_kept_ms = d.pred_all_ms
            return self._commit(d, cands)

        d.engaged = True
        forced = {c.req_id for c in managed if c.skip_run >= self.cfg.k - 1}
        base_ids = {c.req_id for c in cands if c.interactive} | forced
        n = len(base_ids)
        ctx = sum(c.ctx for c in cands if c.req_id in base_ids)
        d.n_forced = len(forced)

        t0 = self.predict(n, ctx) + extra
        limit = t0 + self.cfg.rho * max(0.0, d.tau_ms - t0)
        opp_ctx = 0
        order = sorted(
            (c for c in managed if c.req_id not in base_ids),
            key=lambda c: (-c.skip_run, c.ctx, c.req_id),
        )
        # predict(n + 1, ctx + c.ctx) + extra <= limit, unrolled: this loop
        # runs once per regulated request per step
        a, b, cc = self.cfg.coeffs
        bias, max_opp = self.bias, self.cfg.max_opp_ctx
        for c in order:
            guard_ok = not max_opp or opp_ctx + c.ctx <= max_opp
            t = bias * max(0.0, a + b * (n + 1) + cc * (ctx + c.ctx)) + extra
            if guard_ok and t <= limit:
                n, ctx, opp_ctx = n + 1, ctx + c.ctx, opp_ctx + c.ctx
                d.n_opp += 1
            else:
                d.skip.add(c.req_id)
        d.pred_kept_ms = self.predict(n, ctx) + extra
        return self._commit(d, cands)

    def _commit(self, d: Decision, cands: list) -> Decision:
        self._prev_run = {c.req_id: c.skip_run for c in cands if not c.interactive}
        self._last_managed = set(self._prev_run)
        self._last_skip = set(d.skip)
        for c in cands:
            self._skip_run[c.req_id] = c.skip_run + 1 if c.req_id in d.skip else 0
        return d

    def idle(self, n_interactive: int, n_managed: int) -> Decision:
        """The decision for a step with nothing to protect or nothing to regulate,
        made without per-request state: nothing is skipped and skip runs restart."""
        self._skip_run.clear()
        self._last_managed, self._last_skip, self._prev_run = set(), set(), {}
        return Decision(n_managed=n_managed, n_interactive=n_interactive)

    def note_unscheduled(self, scheduled: Iterable[str]) -> None:
        """Count a regulated decode that vLLM itself left out of the step (token
        budget, preemption) toward the progress bound, as if it were skipped."""
        missing = self._last_managed - self._last_skip - set(scheduled)
        for rid in missing:
            if rid in self._skip_run:
                self._skip_run[rid] = self._prev_run.get(rid, 0) + 1

    def skip_run(self, req_id: str) -> int:
        return self._skip_run.get(req_id, 0)


# ---------------------------------------------------------------------------
# Scheduler mixin
# ---------------------------------------------------------------------------


@dataclass
class _Static:
    """What a request's ``Cand`` needs that does not change between steps."""

    interactive: bool = True
    max_tokens: int = 0  # 0: no deadline-aware target
    arrival_ms: float = 0.0


def _static_from_request(req: Any, cfg: DecodeRegulationConfig) -> _Static:
    if not interactive_from_request(req, cfg):
        return _Static(interactive=False)
    st = _Static()
    if cfg.deadline is not None:
        sp = req.sampling_params
        max_tokens = sp.max_tokens if sp is not None else None
        if max_tokens and req.arrival_time is not None:
            st.max_tokens, st.arrival_ms = int(max_tokens), req.arrival_time * 1e3
    return st


def _decoding(req: Any) -> bool:
    """Whether a running request is in the decode phase (prefill done)."""
    return not req.is_prefill_chunk and req.num_computed_tokens >= req.num_prompt_tokens


def _cand(
    req: Any, st: _Static, cfg: Optional[DecodeRegulationConfig], now_ms: float
) -> Optional[Cand]:
    if not _decoding(req):
        return None
    c = Cand(
        req.request_id,
        req.num_computed_tokens,
        st.interactive,
        req.num_output_tokens,
    )
    if st.max_tokens and cfg is not None and cfg.deadline is not None:
        ttft_ms, per_token_ms = cfg.deadline
        n = max(st.max_tokens, req.num_output_tokens + 1)
        due_ms = st.arrival_ms + ttft_ms + per_token_ms * n
        c.tau_ms = cfg.slack_margin * (due_ms - now_ms) / (n - req.num_output_tokens)
    return c


def cand_from_request(
    req: Any, cfg: DecodeRegulationConfig, now: Optional[float] = None
) -> Optional[Cand]:
    """A ``Cand`` for a running vLLM request in the decode phase, else None.

    With ``cfg.deadline`` set, an interactive request also gets ``tau_ms``: the
    per-token time it can still afford against its end-to-end deadline, taken
    at ``max_tokens`` (``now``: wall-clock seconds, as ``req.arrival_time``).
    It is not positive once the deadline has passed."""
    now_ms = (time.time() if now is None else now) * 1e3
    return _cand(req, _static_from_request(req, cfg), cfg, now_ms)


def request_fields(cfg: DecodeRegulationConfig) -> tuple:
    """The vLLM ``Request`` fields regulation reads or writes under ``cfg``."""
    fields = ("next_decode_eligible_step",)
    if cfg.priority_min is not None:
        return fields + ("priority",)
    return fields + ("session_id",)


def _request_sets(request_cls: Any, attr: str) -> str:
    """ "" if ``request_cls.__init__`` (or one it calls through ``super()``) sets
    ``self.<attr>``, else why not."""
    assign = re.compile(rf"self\.{attr}\b\s*(:[^=\n]*)?=(?!=)")
    for cls in request_cls.__mro__:
        if cls is object:
            break
        init = cls.__dict__.get("__init__")
        if init is None:
            continue
        src = inspect.getsource(init)
        if assign.search(src):
            return ""
        if "super().__init__" not in src and "super(" not in src:
            return (
                f"vLLM Request has no {attr} "
                f"({cls.__module__}.{cls.__qualname__}.__init__ "
                "does not call super().__init__)"
            )
    return f"vLLM Request has no {attr}"


def vllm_skip_unsupported(
    scheduler_cls: Any,
    request_cls: Any,
    fields: Iterable[str] = ("next_decode_eligible_step",),
) -> str:
    """Why vLLM's scheduler cannot carry regulation, or "" if it can.

    The skip relies on vLLM internals that are not a public API: ``Request`` sets
    ``next_decode_eligible_step``, and ``Scheduler.schedule()`` increments
    ``current_step`` before its running loop compares the two. Classification
    reads ``Request.priority`` or ``Request.session_id`` (``fields``, from
    ``request_fields``). A vLLM upgrade that changes any of these disables
    regulation (stock scheduling) instead of failing.

    ``request_cls`` may be a plugin's subclass of vLLM's ``Request`` (vLLM-Omni
    swaps in ``OmniRequest``): each field is checked on the class that sets it, and
    every subclass ``__init__`` above it must call ``super().__init__``."""
    try:
        sched_src = inspect.getsource(scheduler_cls.schedule)
        for attr in fields:
            missing = _request_sets(request_cls, attr)
            if missing:
                return missing
    except (OSError, TypeError, AttributeError) as e:
        return f"cannot read the vLLM scheduler source to verify the skip ({e})"
    inc = sched_src.find("self.current_step += 1")
    cmp = sched_src.find("self.current_step < request.next_decode_eligible_step")
    if inc < 0 or cmp < 0:
        return "vLLM Scheduler.schedule() no longer checks next_decode_eligible_step"
    if inc > cmp:
        return "vLLM Scheduler.schedule() increments current_step after the skip check"
    return ""


if TYPE_CHECKING:
    # The mixin is only used on top of a vLLM scheduler; type-check it as one
    # without importing vLLM here.
    _SchedulerHost = Any
else:
    _SchedulerHost = object


class DecodeRegulationMixin(_SchedulerHost):
    """Applies ``DecodeRegulationPolicy`` to a vLLM (Async)Scheduler; mix in before the scheduler.

    Expects the host to provide ``running``, ``waiting``, ``current_step``,
    ``max_num_scheduled_tokens``, ``schedule()`` and ``update_from_output()`` with
    vLLM semantics, and ``_bench_active`` as ``InstrumentedScheduler`` does."""

    def _reg_init(
        self,
        cfg: Optional[DecodeRegulationConfig] = None,
        *,
        unsupported: str = "",
        model_name: str = "",
        dp_rank: int = 0,
        metrics_registry: Any = None,
    ) -> None:
        self._reg_cfg = cfg or DecodeRegulationConfig.from_env()
        if unsupported and self._reg_cfg.enabled:
            logger.warning("decode_regulation disabled: %s", unsupported)
            self._reg_cfg.mode = "off"
        self._reg_metrics = (
            RegulationMetrics(model_name, dp_rank, metrics_registry)
            if self._reg_cfg.enabled
            else None
        )
        self._reg_policy = DecodeRegulationPolicy(self._reg_cfg)
        self._reg_pending: deque = (
            deque()
        )  # (output id, t_sched, raw_ms, pred_ms, decode_only, decision, n, ctx)
        self._reg_last_update = 0.0
        self._reg_trace = None
        if self._reg_cfg.enabled and self._reg_cfg.trace_path:
            # One file per data-parallel rank: concurrent appends from several
            # EngineCores would interleave and tear lines.
            path = self._reg_cfg.trace_path
            if dp_rank:
                path = f"{path}.dp{dp_rank}"
            try:
                self._reg_trace = open(path, "a")
            except OSError as e:
                logger.warning("decode_regulation trace disabled: %s", e)
        self._reg_stats = _Stats()
        self._reg_static: dict = {}  # request id -> _Static
        self._reg_pinned = 0  # consecutive decode-only steps with bias at a clamp
        self._reg_next_log = time.monotonic() + self._reg_cfg.log_s
        if self._reg_cfg.enabled:
            logger.info(
                "decode_regulation mode=%s coeffs=%s tau=%.2f ms rho=%.2f K=%d guard=%d "
                "deadline=%s margin=%.2f",
                self._reg_cfg.mode,
                self._reg_cfg.coeffs,
                self._reg_cfg.tau_interactive_ms,
                self._reg_cfg.rho,
                self._reg_cfg.k,
                self._reg_cfg.max_opp_ctx,
                self._reg_cfg.deadline,
                self._reg_cfg.slack_margin,
            )
            if self._reg_cfg.coeffs == DecodeRegulationConfig.coeffs:
                logger.warning(
                    "decode_regulation: DYN_DECODE_REGULATION_COEFFS unset, using the "
                    "MiniMax-M2.7 on H200 fit; refit for this GPU and model "
                    "(python3 -m dynamo.vllm.decode_regulation_fit)"
                )

    def _reg_apply(self) -> Optional[Decision]:
        if not self._reg_cfg.enabled or self._bench_active:
            return None
        t_start = time.perf_counter()
        cfg, static = self._reg_cfg, self._reg_static
        n_interactive = n_managed = 0
        for req in self.running:
            st = static.get(req.request_id)
            if st is None:
                st = static[req.request_id] = _static_from_request(req, cfg)
            if _decoding(req):
                if st.interactive:
                    n_interactive += 1
                else:
                    n_managed += 1
        if len(static) > 2 * len(self.running) + 64:
            live = {req.request_id for req in self.running}
            for rid in [r for r in static if r not in live]:
                del static[rid]
        by_id = {}
        if not n_interactive or not n_managed:
            # The common case under agent-only load: decide without per-request state.
            d = self._reg_policy.idle(n_interactive, n_managed)
        else:
            cands = []
            now_ms = time.time() * 1e3
            for req in self.running:
                c = _cand(req, static[req.request_id], cfg, now_ms)
                if c is not None:
                    cands.append(c)
                    by_id[c.req_id] = req
            d = self._reg_policy.decide(cands, self._reg_prefill_estimate())
        if d.skip and self._reg_cfg.mode != "observe":
            # schedule() increments current_step first, so this skips exactly one step.
            nxt = self.current_step + 2
            skipped = [by_id[rid] for rid in d.skip]
            if all(hasattr(req, "next_decode_eligible_step") for req in skipped):
                for req in skipped:
                    req.next_decode_eligible_step = max(
                        req.next_decode_eligible_step, nxt
                    )
            else:
                self._reg_disable("running requests have no next_decode_eligible_step")
        elapsed = time.perf_counter() - t_start
        self._reg_stats.on_overhead(elapsed)
        if self._reg_metrics is not None:
            self._reg_metrics.on_decision(d, elapsed)
        return d

    def _reg_prefill_estimate(self) -> int:
        """Prefill tokens the coming step will likely carry: running prefill chunks,
        then waiting prompts, capped at the step's token budget."""
        if not any(self._reg_cfg.prefill_coeffs):
            return 0
        budget = self.max_num_scheduled_tokens
        tokens = 0
        for req in self.running:
            if req.num_computed_tokens < req.num_prompt_tokens:
                tokens += req.num_prompt_tokens - req.num_computed_tokens
                if tokens >= budget:
                    return budget
        for req in self.waiting:
            tokens += req.num_prompt_tokens - req.num_computed_tokens
            if tokens >= budget:
                return budget
        return tokens

    def _reg_after_schedule(self, output: Any, d: Optional[Decision]) -> None:
        if d is None:
            return
        self._reg_policy.note_unscheduled(output.num_scheduled_tokens)
        if output.total_num_scheduled_tokens <= 0:
            return
        running = {r.request_id: r for r in self.running}
        n = ctx = 0
        decode_only = True
        for rid, k in output.num_scheduled_tokens.items():
            if k != 1:
                decode_only = False
                continue
            r = running.get(rid)
            if r is not None:
                n, ctx = n + 1, ctx + r.num_computed_tokens
        raw = self._reg_policy.predict_raw(n, ctx)
        pred = self._reg_policy.bias * raw
        self._reg_pending.append(
            (id(output), time.monotonic(), raw, pred, decode_only, d, n, ctx)
        )
        self._reg_stats.on_decision(d, self._reg_policy)

    def _reg_on_update(self, output: Any) -> None:
        if not self._reg_pending:
            return
        now = time.monotonic()
        if all(p[0] != id(output) for p in self._reg_pending):
            return  # an empty output (never recorded)
        while self._reg_pending[0][0] != id(output):
            self._reg_pending.popleft()
        _, t_sched, raw, pred, decode_only, d, n, ctx = self._reg_pending.popleft()
        actual = (now - max(t_sched, self._reg_last_update)) * 1e3
        self._reg_last_update = now
        if decode_only and n:
            self._reg_policy.observe(raw, actual)
            if self._reg_metrics is not None:
                self._reg_metrics.bias.set(self._reg_policy.bias)
            self._reg_stats.on_step(pred, actual)
            self._reg_failsafe()
        if self._reg_trace is not None:
            self._reg_write_trace(
                json.dumps(
                    {
                        "t": round(now, 4),
                        "n": n,
                        "ctx": ctx,
                        "decode_only": decode_only,
                        "engaged": d.engaged,
                        "skip": len(d.skip),
                        "forced": d.n_forced,
                        "opp": d.n_opp,
                        "tau": d.tau_ms,
                        "pred_all": round(d.pred_all_ms, 3),
                        "pred": round(pred, 3),
                        "actual": round(actual, 3),
                        "bias": round(self._reg_policy.bias, 4),
                    }
                )
                + "\n"
            )
        if now >= self._reg_next_log:
            self._reg_next_log = now + self._reg_cfg.log_s
            if self._reg_trace is not None:
                self._reg_write_trace(None)
            logger.info(
                "decode_regulation %s",
                self._reg_stats.summary_and_reset(self._reg_policy.bias),
            )

    def _reg_write_trace(self, line: Optional[str]) -> None:
        """Write a trace line (None: flush); a trace I/O error must not stop the engine."""
        trace = self._reg_trace
        if trace is None:
            return
        try:
            if line is None:
                trace.flush()
            else:
                trace.write(line)
        except OSError as e:
            logger.warning("decode_regulation trace disabled: %s", e)
            self._reg_trace = None

    def _reg_failsafe(self) -> None:
        """Fail open when the step-time model is persistently wrong.

        The bias corrects a model that is off by up to 2x either way; pinned at
        the clamp, predictions (and so skips) can no longer be trusted, e.g.
        coefficients fitted for another GPU or model. Skips stop and the
        scheduler behaves as stock vLLM until restart."""
        limit = self._reg_cfg.failsafe_steps
        # Observe mode never skips, and calibrating needs its trace even while the
        # coefficients are wrong.
        if limit <= 0 or self._reg_cfg.mode == "observe":
            return
        b = self._reg_policy.bias
        self._reg_pinned = self._reg_pinned + 1 if b <= 0.5 or b >= 2.0 else 0
        if self._reg_pinned >= limit:
            logger.warning(
                "decode_regulation disabled: step-time bias pinned at %.2f for %d steps; "
                "refit DYN_DECODE_REGULATION_COEFFS for this GPU and model (python3 -m dynamo.vllm.decode_regulation_fit)",
                b,
                self._reg_pinned,
            )
            self._reg_disable()

    def _reg_disable(self, reason: str = "") -> None:
        """Turn regulation off until restart; the scheduler behaves as stock vLLM."""
        if reason:
            logger.warning("decode_regulation disabled: %s", reason)
        self._reg_cfg.mode = "off"
        self._reg_stats.disabled = True
        if self._reg_metrics is not None:
            self._reg_metrics.enabled.set(0)

    def _reg_close(self) -> None:
        if self._reg_trace is not None:
            self._reg_trace.close()
            self._reg_trace = None

    # --- overrides -------------------------------------------------------

    def schedule(self, *args, **kwargs):
        d = self._reg_apply()
        output = super().schedule(*args, **kwargs)
        self._reg_after_schedule(output, d)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        if self._reg_cfg.enabled:
            self._reg_on_update(scheduler_output)
        return result

    def shutdown(self) -> None:
        self._reg_close()
        super().shutdown()


class RegulationMetrics:
    """Prometheus series for decode regulation, per (model, dp_rank).

    Counted in request-steps (one request in one scheduler step):
    ``skipped_total / regulated_total`` is the share of low-priority decode
    work deferred, ``engaged_steps_total / steps_total`` how often the worker
    ran overloaded. ``enabled`` drops to 0 when the fail-open guard trips."""

    def __init__(self, model_name: str, dp_rank: int, registry: Any) -> None:
        registry = registry if registry is not None else CollectorRegistry()
        names = ["model", "dp_rank"]  # dynamo_* hierarchy labels are injected
        values = {"model": model_name, "dp_rank": str(dp_rank)}
        p = DECODE_REGULATION_METRIC_PREFIX

        def counter(name: str, doc: str):
            return Counter(f"{p}_{name}", doc, names, registry=registry).labels(
                **values
            )

        def gauge(name: str, doc: str):
            return Gauge(
                f"{p}_{name}",
                doc,
                names,
                registry=registry,
                multiprocess_mode="mostrecent",
            ).labels(**values)

        self.steps = counter("steps_total", "Scheduler steps evaluated.")
        self.engaged = counter(
            "engaged_steps_total", "Steps where the batch broke the target."
        )
        self.interactive = counter(
            "interactive_total", "Decode request-steps never regulated."
        )
        self.regulated = counter(
            "regulated_total", "Decode request-steps eligible for regulation."
        )
        self.skipped = counter("skipped_total", "Decode request-steps skipped.")
        self.forced = counter(
            "forced_total", "Request-steps run by the progress bound (K)."
        )
        self.decision = counter(
            "decision_seconds_total", "Time spent choosing the step's decodes."
        )
        self.enabled = gauge("enabled", "1 while regulating, 0 after fail-open.")
        self.bias = gauge("step_time_bias", "Actual / predicted step time (EWMA).")
        self.enabled.set(1)
        self.bias.set(1.0)

    def on_decision(self, d: Decision, seconds: float) -> None:
        self.steps.inc()
        self.decision.inc(seconds)
        self.interactive.inc(d.n_interactive)
        self.regulated.inc(d.n_managed)
        if d.engaged:
            self.engaged.inc()
            self.skipped.inc(len(d.skip))
            self.forced.inc(d.n_forced)


class _Stats:
    """Counters between summary log lines (skipped requests are invisible to FPM)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.steps = self.engaged = self.skipped = self.forced = 0
        self.regulated = 0  # regulated request-steps seen while engaged
        self.seen_interactive = self.seen_regulated = 0  # request-steps, all steps
        self.max_skip_run = 0
        self.err: list[float] = []
        self.overhead_us: list[float] = []
        self.disabled = getattr(self, "disabled", False)

    def on_decision(self, d: Decision, policy: DecodeRegulationPolicy) -> None:
        self.steps += 1
        self.engaged += d.engaged
        self.seen_interactive += d.n_interactive
        self.seen_regulated += d.n_managed
        if d.engaged:
            self.regulated += d.n_managed
        self.skipped += len(d.skip)
        self.forced += d.n_forced
        for rid in d.skip:
            self.max_skip_run = max(self.max_skip_run, policy.skip_run(rid))

    def on_overhead(self, seconds: float) -> None:
        self.overhead_us.append(seconds * 1e6)

    def on_step(self, pred: float, actual: float) -> None:
        if actual <= 0:
            return
        self.err.append(abs(pred - actual) / actual)

    def summary_and_reset(self, bias: float) -> str:
        e = sorted(self.err)
        mape = f"{e[len(e) // 2]:.1%}" if e else "-"
        share = f"{self.skipped / self.regulated:.1%}" if self.regulated else "-"
        o = sorted(self.overhead_us)
        over = f"{o[len(o) // 2]:.0f}/{o[99 * len(o) // 100]:.0f}us" if o else "-"
        s = (
            f"steps={self.steps} interactive={self.seen_interactive} "
            f"regulated={self.seen_regulated} engaged={self.engaged} skipped={self.skipped} "
            f"skip_share={share} forced={self.forced} "
            f"max_skip_run={self.max_skip_run} pred_err_p50={mape} bias={bias:.3f} "
            f"decide_p50/p99={over}" + (" DISABLED" if self.disabled else "")
        )
        self.reset()
        return s
