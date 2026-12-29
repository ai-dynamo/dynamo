# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply the retune router parameters to every frontend router.

``RouterActuator.reconcile`` runs one round: list the DGD's frontend pods,
``GET /router_policy`` on each pod's admin listener (the frontend serves the
router policy API on no other port; the operator publishes its port), keep the routers of the DGD's dynamo
namespace, latch each router's initial configuration, check it against the
parsed startup maps (P14), write what the target needs and report whether
every router has converged.

Wire format (``lib/frontend/llm/src/frontend_input/router_policy.rs``)::

    GET   /router_policy -> {"routers": [{router_id, model, namespace,
                              component, endpoint, worker_type,
                              configuration: {revision, parameters} | null}]}
    PATCH /router_policy  {router_id, expected_revision, parameters: {...}}
                          {router_id, expected_revision, reset: true}
                          -> one router object as above

A PATCH replaces only the keys it names; ``reset: true`` restores every
parameter to the router's startup values. Both bump the router's revision
(``lib/router/worker-selection/src/runtime.rs``), and GET never
returns the startup values, so the actuator latches them itself: the
configuration of a router seen at revision 0, or returned by a reset, is that
router's initial.

Modes (``ActuationTarget.mode``):

- ``apply``: PATCH explicit values for every one of the three two-tier
  thresholds that differs from ``desired_by_wt[worker_type]``. A router whose initial is
  unknown (revision > 0, never latched) is reset once first to learn it; a
  router whose initial differs from the startup map (P14) is never written,
  so planner-parsed values cannot leak into keys the sweep did not search.
  A router is PATCHed only once the ``initials`` passed in (the persisted
  ones) hold its initial: a router latched in this round is held, reported
  in ``new_initials`` and not converged, so a process stopped before the
  state write never leaves a router off an initial nobody recorded.
- ``rollback``: reset only routers whose configuration differs from their
  latched initial. Never by revision: a reset itself bumps the revision.
- ``observe``: no writes; latch initials and check parity only.

``ActuationTarget.learn_unknown=False`` (advisory) never resets a router to
learn its initial: such a router is left alone, and rollback does not wait
for it.

Targeted pods: Ready frontends (plus NotReady ones with ``include_not_ready``)
that have an IP, are not terminating and are not in phase Succeeded/Failed
(an evicted pod can keep its IP but serves nothing).

Convergence: at least ``max(1, expected_frontends)`` Ready frontends, every
Ready frontend answered GET and has a router with a runtime configuration
for every worker type of the planner mode, and every router seen has its 8
parameters equal to the target (``apply``: the desired map;
``rollback``/``observe``: the router's latched initial). A NotReady pod
that answers GET is checked like the others; one that does not answer is
ignored (a restarted frontend comes back at revision 0, its initial). No
routers at all is not converged.

Rollback with checkpointed initials instead requires every still-live owned
router to match its initial, regardless of its namespace or worker type. Only
process retirement proves a missing owned router is gone; replacement routers
cannot establish rollback convergence.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import aiohttp

from dynamo.planner.retune.live.contracts import (
    POD_LABEL_COMPONENT_TYPE,
    POD_LABEL_DGD_NAME,
    POLICY_PARAMETER_KEYS,
    ActuationReport,
    ActuationTarget,
    DgdRef,
    PodInfo,
    PodInstance,
    PolicyCallResult,
    RetuneKube,
    RetuneMetricsSink,
    RouterInfo,
    RouterPolicyClient,
)

logger = logging.getLogger(__name__)

ROUTER_POLICY_PATH = "/router_policy"
# Consecutive rounds of GET 404 on a frontend after which its admin API is
# reported disabled (P12).
ADMIN_API_DISABLED_ROUNDS = 3
# Largest error text kept from a failed call.
_MAX_ERROR_CHARS = 512
# Relative/absolute tolerance of parameter comparisons. Values round-trip
# exactly through serde_json and Python floats; the tolerance only absorbs
# formatting noise from hand-written targets.
_REL_TOL = 1e-9
_ABS_TOL = 1e-12
# Statuses after which the pod is re-read once and the write retried.
_RETRY_AFTER_REGET = frozenset({404, 409, 503})
# The frontend bounds each router's control call by CONTROL_TIMEOUT
# (lib/frontend/llm/src/frontend_input/router_policy.rs): GET then answers 200 without
# the routers that timed out, and PATCH answers 503. The client's total
# timeout must exceed it, or the client gives up first and turns those
# answers into status 0 (a whole pod lost for one stuck router).
ROUTER_CONTROL_TIMEOUT_S = 5.0
DEFAULT_CLIENT_TIMEOUT_S = ROUTER_CONTROL_TIMEOUT_S + 3.0
# Pod phases after which no container runs again.
_FINISHED_POD_PHASES = frozenset({"Succeeded", "Failed"})
# ----------------------------------------------------------------- client


class AiohttpRouterPolicyClient:
    """``RouterPolicyClient`` over a dedicated ``aiohttp.ClientSession``.

    The session is created on first use inside the running event loop and
    closed by ``close()``. Every call returns a ``PolicyCallResult`` and never
    raises for HTTP, network or decoding failures: ``status`` is the HTTP
    status, or 0 when no well-formed response arrived (connection error,
    timeout, a pod without an IP or without an admin listener, or a body
    that is not the documented JSON).
    ``timeout_s`` bounds each call and must stay above the server's
    ``ROUTER_CONTROL_TIMEOUT_S``.
    """

    def __init__(
        self,
        timeout_s: float = DEFAULT_CLIENT_TIMEOUT_S,
        scheme: str = "http",
        *,
        admin_port: Optional[int],
        max_connections: int = 32,
    ) -> None:
        if not (math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError("timeout_s must be positive and finite")
        if scheme not in ("http", "https"):
            raise ValueError(f"scheme must be 'http' or 'https', got {scheme!r}")
        self._timeout = aiohttp.ClientTimeout(total=float(timeout_s))
        self._scheme = scheme
        self._max_connections = int(max_connections)
        self._admin_port = admin_port
        self._session: Optional[aiohttp.ClientSession] = None

    def url(self, pod: PodInfo) -> Optional[str]:
        """The pod's ``/router_policy`` URL on its admin listener, or None
        without a pod IP or an admin listener."""

        if not pod.ip or self._admin_port is None:
            return None
        host = f"[{pod.ip}]" if ":" in pod.ip else pod.ip
        return f"{self._scheme}://{host}:{self._admin_port}{ROUTER_POLICY_PATH}"

    async def get(self, pod: PodInfo) -> PolicyCallResult:
        return await self._call(pod, "GET", None, _parse_list)

    async def patch(
        self,
        pod: PodInfo,
        router_id: str,
        expected_revision: int,
        parameters: Mapping[str, float],
    ) -> PolicyCallResult:
        if not parameters:
            # The server rejects an empty patch with 400; do not send one.
            return PolicyCallResult(status=0, error="empty parameters")
        body = {
            "router_id": router_id,
            "expected_revision": int(expected_revision),
            "parameters": {key: float(value) for key, value in parameters.items()},
        }
        return await self._call(pod, "PATCH", body, _parse_single)

    async def reset(
        self, pod: PodInfo, router_id: str, expected_revision: int
    ) -> PolicyCallResult:
        body = {
            "router_id": router_id,
            "expected_revision": int(expected_revision),
            "reset": True,
        }
        return await self._call(pod, "PATCH", body, _parse_single)

    async def close(self) -> None:
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()

    async def _call(
        self,
        pod: PodInfo,
        method: str,
        body: Optional[dict[str, Any]],
        parse: Any,
    ) -> PolicyCallResult:
        url = self.url(pod)
        if url is None:
            if not pod.ip:
                return PolicyCallResult(status=0, error=f"pod {pod.name} has no IP")
            return PolicyCallResult(
                status=0,
                error=(f"pod {pod.name} has no operator-published Retune admin port"),
            )
        try:
            session = self._ensure_session()
            async with session.request(method, url, json=body) as response:
                raw = await response.read()
                status = response.status
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            return PolicyCallResult(
                status=0, error=_truncate(f"{method} {url}: {exc!r}")
            )
        if status != 200:
            return PolicyCallResult(status=status, error=_error_text(raw))
        try:
            return parse(json.loads(raw))
        except (ValueError, TypeError, KeyError) as exc:
            return PolicyCallResult(
                status=0, error=_truncate(f"malformed {method} response: {exc}")
            )

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                connector=aiohttp.TCPConnector(limit=self._max_connections),
                trust_env=False,
            )
        return self._session


def _parse_router(item: Mapping[str, Any]) -> RouterInfo:
    configuration = item.get("configuration")
    parameters: Optional[dict[str, float]] = None
    revision = 0
    if configuration is not None:
        revision = int(configuration["revision"])
        parameters = {
            str(key): float(value)
            for key, value in dict(configuration["parameters"]).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    model = item.get("model")
    return RouterInfo(
        router_id=str(item["router_id"]),
        namespace=str(item["namespace"]),
        worker_type=str(item["worker_type"]),
        revision=revision,
        configuration=parameters,
        model=None if model is None else str(model),
    )


def _parse_list(payload: Any) -> PolicyCallResult:
    routers = payload["routers"]
    if not isinstance(routers, list):
        raise TypeError("routers is not a list")
    return PolicyCallResult(
        status=200, routers=tuple(_parse_router(item) for item in routers)
    )


def _parse_single(payload: Any) -> PolicyCallResult:
    return PolicyCallResult(status=200, router=_parse_router(payload))


def _error_text(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except ValueError:
        return _truncate(text)
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        return _truncate(payload["error"])
    return _truncate(text)


def _truncate(text: str) -> str:
    return text if len(text) <= _MAX_ERROR_CHARS else text[:_MAX_ERROR_CHARS] + "..."


# --------------------------------------------------------------- actuator


@dataclass
class _Round:
    """Mutable bookkeeping of one ``reconcile`` call."""

    target: ActuationTarget
    initials: Mapping[str, Mapping[str, float]]
    router_hosts: Optional[Mapping[str, Sequence[PodInstance]]] = None
    errors: dict[str, int] = field(default_factory=dict)

    def error(self, kind: str) -> None:
        self.errors[kind] = self.errors.get(kind, 0) + 1


@dataclass
class _PodOutcome:
    pod: PodInfo
    ok: bool  # the last GET of this pod succeeded
    get_status: Optional[int] = None
    routers: tuple[RouterInfo, ...] = ()  # in-scope routers, final state


class RouterActuator:
    """Converges the frontends' router policies to an ``ActuationTarget``.

    ``startup_maps`` is the parsed startup ``policy_parameters(wt)`` per
    worker type of the planner mode (``aggregated``, or ``prefill`` and
    ``decode``); its keys are the worker types the actuator manages. The
    actuator keeps a local cache of the initials it latched, so a write in
    the same round, or a state write that has not landed yet, never makes a
    router look like it has an unknown initial. ``reconcile`` never raises
    (except ``asyncio.CancelledError``).
    """

    def __init__(
        self,
        kube: RetuneKube,
        client: RouterPolicyClient,
        dgd: DgdRef,
        startup_maps: dict[str, dict[str, float]],
        metrics: RetuneMetricsSink,
        max_concurrency: int = 8,
        *,
        list_timeout_s: float = 10.0,
        admin_disabled_rounds: int = ADMIN_API_DISABLED_ROUNDS,
        frontend_component_name: Optional[str] = None,
        trace_claim_name: Optional[str] = None,
        trace_mount_path: Optional[str] = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if admin_disabled_rounds < 1:
            raise ValueError("admin_disabled_rounds must be >= 1")
        if (trace_claim_name is None) != (trace_mount_path is None):
            raise ValueError(
                "trace_claim_name and trace_mount_path must be supplied together"
            )
        self._kube = kube
        self._client = client
        self._dgd = dgd
        self._metrics = metrics
        self._max_concurrency = int(max_concurrency)
        self._list_timeout_s = float(list_timeout_s)
        self._admin_disabled_rounds = int(admin_disabled_rounds)
        self._frontend_component_name = frontend_component_name
        self._trace_claim_name = trace_claim_name
        self._trace_mount_path = trace_mount_path
        # router_id -> initial configuration latched by this process.
        self._latched: dict[str, dict[str, float]] = {}
        # router_id -> the pod instances it may run on: the one it was last
        # seen on, or for an initial not seen by this process, every
        # frontend listed when it was first missing.
        self._router_hosts: dict[str, frozenset[PodInstance]] = {}
        # router_id -> signature of a write the router rejected with 422;
        # the same write is not retried until the target changes.
        self._rejected: dict[str, str] = {}
        # pod uid -> consecutive rounds without a reachable /router_policy: the
        # GET returned 404. Missing status is not proof that a running
        # frontend disabled its admin listener or restored its routers.
        self._admin_missing_rounds: dict[str, int] = {}
        self._last_pods: Optional[tuple[PodInfo, ...]] = None
        self._startup_maps: dict[str, dict[str, float]] = {}
        self.set_startup_maps(startup_maps)

    # ------------------------------------------------------------------ API

    @property
    def label_selector(self) -> str:
        selector = (
            f"{POD_LABEL_DGD_NAME}={self._dgd.name},"
            f"{POD_LABEL_COMPONENT_TYPE}=frontend"
        )
        if self._frontend_component_name is not None:
            selector += f",nvidia.com/dynamo-component={self._frontend_component_name}"
        return selector

    @property
    def worker_types(self) -> tuple[str, ...]:
        return tuple(self._startup_maps)

    @property
    def last_pods(self) -> Optional[tuple[PodInfo, ...]]:
        """Frontend pods of the last round's listing; None if it failed."""

        return self._last_pods

    def set_startup_maps(self, startup_maps: Mapping[str, Mapping[str, float]]) -> None:
        """Replace the parsed startup maps (after a frontend spec change)."""

        if not startup_maps:
            raise ValueError("startup_maps must name at least one worker type")
        self._startup_maps = {
            worker_type: {key: float(value) for key, value in parameters.items()}
            for worker_type, parameters in startup_maps.items()
        }
        self._rejected.clear()

    async def close(self) -> None:
        """Close the policy client when it has a ``close`` coroutine (the
        ``RouterPolicyClient`` protocol does not require one)."""

        close = getattr(self._client, "close", None)
        if close is not None:
            await close()

    async def reconcile(
        self,
        target: ActuationTarget,
        *,
        initials: Mapping[str, Mapping[str, float]],
        expected_frontends: int,
        router_hosts: Optional[Mapping[str, Sequence[PodInstance]]] = None,
    ) -> ActuationReport:
        """Run one round; see the module docstring. Never raises."""

        try:
            for router_id, hosts in (router_hosts or {}).items():
                self._router_hosts.setdefault(router_id, frozenset(hosts))
            report = await self._reconcile(
                target, initials, expected_frontends, router_hosts
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # never raise: the supervisor retries next round
            logger.exception("retune router actuator round failed")
            report = ActuationReport(
                converged=False,
                seen_router_ids=frozenset(initials) | frozenset(self._latched),
                errors={"internal": 1},
                trace_storage_ready=self._trace_storage_ready(()),
            )
        self._metrics.router_converged(report.converged)
        return report

    # ------------------------------------------------------------- the round

    async def _reconcile(
        self,
        target: ActuationTarget,
        initials: Mapping[str, Mapping[str, float]],
        expected_frontends: int,
        router_hosts: Optional[Mapping[str, Sequence[PodInstance]]] = None,
    ) -> ActuationReport:
        state = _Round(target=target, initials=initials, router_hosts=router_hosts)
        target_error = self._target_error(target)
        if target_error is not None:
            logger.error("retune router actuator: invalid target: %s", target_error)
            state.error("invalid_target")
            # Latch and check parity without writing; never report converged.
            state.target = ActuationTarget(mode="observe")

        try:
            pods = await asyncio.to_thread(
                self._kube.list_pods,
                self.label_selector,
                timeout_s=self._list_timeout_s,
            )
        except Exception as exc:  # KubeError or a client bug: retry next round
            logger.warning(
                "retune router actuator: listing frontend pods failed: %s", exc
            )
            self._last_pods = None
            state.error("list_pods")
            return ActuationReport(
                converged=False,
                seen_router_ids=frozenset(initials) | frozenset(self._latched),
                errors=dict(state.errors),
                trace_storage_ready=self._trace_storage_ready(()),
            )
        self._last_pods = tuple(pods)

        live = [pod for pod in pods if _serving(pod)]
        ready = [pod for pod in live if pod.ready and pod.ip]
        targeted = [
            pod
            for pod in live
            if pod.ip and (pod.ready or state.target.include_not_ready)
        ]

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def run(pod: PodInfo) -> _PodOutcome:
            async with semaphore:
                return await self._process_pod(pod, state)

        outcomes = list(await asyncio.gather(*(run(pod) for pod in targeted)))

        self._track_admin_api(live, outcomes)
        seen = self._seen_router_ids(state, pods, outcomes)
        if target.mode == "rollback" and (initials or not target.learn_unknown):
            # Historical ownership survives namespace/type changes. A new
            # router cannot prove that an older owned process was restored.
            restored = {
                router.router_id
                for outcome in outcomes
                if outcome.ok
                for router in outcome.routers
                if _same_configuration(
                    router.configuration, initials.get(router.router_id)
                )
            }
            converged = (
                target_error is None and set(initials).intersection(seen) <= restored
            )
        else:
            converged = target_error is None and self._converged(
                state, ready, outcomes, max(1, int(expected_frontends))
            )
        # A published component selector scopes rollback to the old binding.
        # An empty successful listing proves those processes no longer exist;
        # an unknown port or an unsuccessful HTTP call does not.
        if (
            target_error is None
            and target.mode == "rollback"
            and self._frontend_component_name is not None
            and not pods
        ):
            converged = True
        routers_present = self._routers_present(
            ready, outcomes, max(1, int(expected_frontends))
        )
        parity_ok, mismatches = self._parity(state, outcomes)
        self._prune(seen)
        new_initials = {
            router_id: dict(configuration)
            for router_id, configuration in self._latched.items()
            if router_id in seen
            and not _same_configuration(initials.get(router_id), configuration)
        }
        admin_api_disabled = any(
            count >= self._admin_disabled_rounds
            for count in self._admin_missing_rounds.values()
        )
        if mismatches:
            logger.warning(
                "retune router actuator: P14 parity mismatch: %s", "; ".join(mismatches)
            )
        return ActuationReport(
            converged=converged,
            new_initials=new_initials,
            seen_router_ids=frozenset(seen),
            parity_ok=parity_ok,
            parity_mismatches=tuple(mismatches),
            admin_api_disabled=admin_api_disabled,
            errors=dict(state.errors),
            routers_present=routers_present,
            router_hosts={
                key: tuple(
                    sorted(
                        value,
                        key=lambda host: (host[0], -1 if host[1] is None else host[1]),
                    )
                )
                for key, value in self._router_hosts.items()
            },
            trace_storage_ready=self._trace_storage_ready(
                () if target_error is not None else pods
            ),
        )

    def _trace_storage_ready(self, pods: Sequence[PodInfo]) -> Optional[bool]:
        mount_path = self._trace_mount_path
        if mount_path is None:
            return None

        # Terminating and NotReady processes may still finish traced requests.
        potential = [pod for pod in pods if pod.phase not in _FINISHED_POD_PHASES]
        return bool(potential) and all(
            pod.pvc_mounts.get(mount_path) == self._trace_claim_name
            for pod in potential
        )

    def _routers_present(
        self,
        ready: Sequence[PodInfo],
        outcomes: Sequence[_PodOutcome],
        required_ready: int,
    ) -> bool:
        """P12: enough Ready frontends, each GET answered with a configured
        router for every worker type of the planner mode."""

        if len(ready) < required_ready:
            return False
        ready_names = {pod.name for pod in ready}
        answered = 0
        for outcome in outcomes:
            if outcome.pod.name not in ready_names:
                continue
            if not outcome.ok:
                return False
            covered = {
                router.worker_type
                for router in outcome.routers
                if router.configuration is not None
            }
            if covered != set(self._startup_maps):
                return False
            answered += 1
        return answered >= required_ready

    def _target_error(self, target: ActuationTarget) -> Optional[str]:
        if target.mode not in ("apply", "rollback", "observe"):
            return f"unknown mode {target.mode!r}"
        if target.mode != "apply":
            return None
        desired = target.desired_by_wt
        if desired is None:
            return "apply needs desired_by_wt"
        for worker_type in self._startup_maps:
            parameters = desired.get(worker_type)
            if parameters is None:
                return f"desired_by_wt has no {worker_type!r} map"
            for key in POLICY_PARAMETER_KEYS:
                value = parameters.get(key)
                if not _valid_parameter(value):
                    return f"desired_by_wt[{worker_type!r}][{key!r}] is {value!r}"
        return None

    # ------------------------------------------------------------- per pod

    async def _process_pod(self, pod: PodInfo, state: _Round) -> _PodOutcome:
        result = await self._client.get(pod)
        if result.status != 200:
            state.error(f"get:{_code(result.status)}")
            logger.debug(
                "retune router actuator: GET %s -> %s %s",
                pod.name,
                result.status,
                result.error,
            )
            return _PodOutcome(pod=pod, ok=False, get_status=result.status)
        routers = self._in_scope(pod, result.routers, state)
        retried = False
        while True:
            final: list[RouterInfo] = []
            retry = False
            for router in routers:
                current, needs_reget = await self._drive(pod, router, state)
                final.append(current)
                retry = retry or needs_reget
            if not retry or retried:
                return _PodOutcome(
                    pod=pod,
                    ok=True,
                    get_status=200,
                    routers=tuple(final),
                )
            # 409, 503 or PATCH 404: re-read the pod once and retry.
            retried = True
            result = await self._client.get(pod)
            if result.status != 200:
                state.error(f"get:{_code(result.status)}")
                return _PodOutcome(pod=pod, ok=False, get_status=result.status)
            routers = self._in_scope(pod, result.routers, state)

    def _in_scope(
        self, pod: PodInfo, routers: Sequence[RouterInfo], state: _Round
    ) -> list[RouterInfo]:
        """Current semantic scope plus checkpointed router IDs during rollback."""

        scoped = []
        for router in routers:
            historical = (
                state.target.mode == "rollback" and router.router_id in state.initials
            )
            if not historical and (
                router.namespace != self._dgd.dynamo_namespace
                or router.worker_type not in self._startup_maps
            ):
                continue
            self._router_hosts[router.router_id] = frozenset({_instance(pod)})
            if router.configuration is None:
                scoped.append(router)
                continue
            if router.revision == 0 and self._initial(router.router_id, state) is None:
                self._latch(router.router_id, router.configuration)
            scoped.append(router)
        return scoped

    def _initial(self, router_id: str, state: _Round) -> Optional[dict[str, float]]:
        latched = self._latched.get(router_id)
        if latched is not None:
            return latched
        persisted = state.initials.get(router_id)
        return None if persisted is None else dict(persisted)

    def _latch(self, router_id: str, configuration: Mapping[str, float]) -> None:
        self._latched[router_id] = {
            key: float(value) for key, value in configuration.items()
        }

    async def _drive(
        self, pod: PodInfo, router: RouterInfo, state: _Round
    ) -> tuple[RouterInfo, bool]:
        """Write what ``router`` needs; return its final state and whether
        the pod should be re-read and the router retried."""

        current = router
        # At most a learning reset followed by one PATCH.
        for _ in range(2):
            action = self._plan(current, state)
            if action is None:
                return current, False
            kind, parameters = action
            signature = self._signature(kind, current.worker_type, state)
            if self._rejected.get(current.router_id) == signature:
                return current, False
            if kind == "reset":
                result = await self._client.reset(
                    pod, current.router_id, current.revision
                )
            else:
                result = await self._client.patch(
                    pod, current.router_id, current.revision, parameters
                )
            if result.status != 200 or result.router is None:
                code = _code(result.status)
                state.error(f"{kind}:{code}")
                self._metrics.patch_error(code)
                logger.warning(
                    "retune router actuator: %s %s router %s rev %d -> %s %s",
                    kind,
                    pod.name,
                    current.router_id,
                    current.revision,
                    result.status,
                    result.error,
                )
                if result.status == 422:
                    self._rejected[current.router_id] = signature
                return current, result.status in _RETRY_AFTER_REGET
            self._rejected.pop(current.router_id, None)
            current = result.router
            if kind == "reset" and current.configuration is not None:
                # A reset restores every parameter to the router's startup
                # values: that response is the router's initial.
                self._latch(current.router_id, current.configuration)
        return current, False

    def _plan(
        self, router: RouterInfo, state: _Round
    ) -> Optional[tuple[str, dict[str, float]]]:
        """``("reset", {})``, ``("patch", diff)`` or None for one router."""

        mode = state.target.mode
        configuration = router.configuration
        if mode == "observe" or configuration is None:
            return None
        initial = self._initial(router.router_id, state)
        if initial is None and not state.target.learn_unknown:
            # Never latched, and learning by reset is off (advisory): the
            # planner never wrote it, so it is not the planner's to touch.
            return None
        if mode == "rollback":
            if initial is None or not _same_configuration(configuration, initial):
                return ("reset", {})
            return None
        # apply
        if initial is None:
            # Revision > 0 and never latched: learn the initial first.
            return ("reset", {})
        if not _same_configuration(state.initials.get(router.router_id), initial):
            # Latched but not persisted yet: hold until the state records it.
            return None
        if state.router_hosts is not None and set(
            state.router_hosts.get(router.router_id, ())
        ) != self._router_hosts.get(router.router_id, frozenset()):
            # Persist the process identity with the initial before any policy
            # can outlive the admin listener or this Planner process.
            return None
        if not _same_map(initial, self._startup_maps[router.worker_type]):
            # P14 failed for this router; writing explicit values would put
            # planner-parsed values into keys the sweep never searched.
            return None
        desired = state.target.desired_by_wt[router.worker_type]  # type: ignore[index]
        diff = {
            key: float(desired[key])
            for key in POLICY_PARAMETER_KEYS
            if not _close(configuration.get(key), desired[key])
        }
        return ("patch", diff) if diff else None

    @staticmethod
    def _signature(kind: str, worker_type: str, state: _Round) -> str:
        """Identity of a write for the 422 memory: mode, kind and target."""

        desired = (state.target.desired_by_wt or {}).get(worker_type)
        return json.dumps(
            [state.target.mode, kind, desired], sort_keys=True, default=float
        )

    # ------------------------------------------------------------ verdicts

    def _left_alone(self, router: RouterInfo, state: _Round) -> bool:
        """A rollback without learning skips routers with no known initial."""

        return (
            state.target.mode == "rollback"
            and not state.target.learn_unknown
            and self._initial(router.router_id, state) is None
        )

    def _target_map(
        self, router: RouterInfo, state: _Round
    ) -> Optional[Mapping[str, float]]:
        if state.target.mode == "apply":
            return state.target.desired_by_wt[router.worker_type]  # type: ignore[index]
        return self._initial(router.router_id, state)

    def _converged(
        self,
        state: _Round,
        ready: Sequence[PodInfo],
        outcomes: Sequence[_PodOutcome],
        required_ready: int,
    ) -> bool:
        if len(ready) < required_ready:
            return False
        configured = 0
        for outcome in outcomes:
            if not outcome.ok:
                if outcome.pod.ready:
                    return False
                # An unreachable NotReady pod (crash loop, still starting) is
                # ignored: it comes back at revision 0, i.e. at its initial.
                continue
            covered: set[str] = set()
            for router in outcome.routers:
                if router.configuration is None:
                    continue
                covered.add(router.worker_type)
                configured += 1
                if self._left_alone(router, state):
                    continue
                expected = self._target_map(router, state)
                same = (
                    _same_map if state.target.mode == "apply" else _same_configuration
                )
                if expected is None or not same(router.configuration, expected):
                    return False
            if outcome.pod.ready and covered != set(self._startup_maps):
                return False
        return configured > 0

    def _parity(
        self, state: _Round, outcomes: Sequence[_PodOutcome]
    ) -> tuple[Optional[bool], list[str]]:
        mismatches: list[str] = []
        known = 0
        unknown = 0
        for outcome in outcomes:
            for router in outcome.routers:
                if (
                    router.namespace != self._dgd.dynamo_namespace
                    or router.worker_type not in self._startup_maps
                ):
                    continue
                if router.configuration is None:
                    continue
                initial = self._initial(router.router_id, state)
                if initial is None:
                    unknown += 1
                    continue
                known += 1
                startup = self._startup_maps[router.worker_type]
                differing = [
                    f"{key} initial={initial.get(key)} startup={startup.get(key)}"
                    for key in POLICY_PARAMETER_KEYS
                    if not _close(initial.get(key), startup.get(key))
                ]
                if differing:
                    mismatches.append(
                        f"{outcome.pod.name}/{router.router_id}/{router.worker_type}: "
                        + ", ".join(differing)
                    )
        if mismatches:
            return False, mismatches
        if known == 0 or unknown:
            return None, mismatches
        return True, mismatches

    def _seen_router_ids(
        self,
        state: _Round,
        pods: Sequence[PodInfo],
        outcomes: Sequence[_PodOutcome],
    ) -> set[str]:
        """Routers observed this round plus known ones not provably gone.

        A GET answers without the routers whose control call timed out or
        failed (``router_policy.rs``), so a router missing from its pod's
        answer may still be there. A known router is gone only once every
        pod it may run on is gone: no longer listed or finished
        (Succeeded/Failed). A restart count can lag the GET that observed a
        router, so a different count does not prove that router retired.
        """

        observed = {
            router.router_id for outcome in outcomes for router in outcome.routers
        }
        present = frozenset(
            _instance(pod) for pod in pods if pod.phase not in _FINISHED_POD_PHASES
        )
        seen = set(observed)
        for router_id in set(state.initials) | set(self._latched):
            if router_id in observed:
                continue
            # A persisted initial this process has not seen on any pod: its
            # router runs on a frontend listed now (a pod never comes back),
            # or on none.
            hosts = self._router_hosts.setdefault(router_id, present)
            if any(uid == other_uid for uid, _ in hosts for other_uid, _ in present):
                seen.add(router_id)
        return seen

    def _prune(self, seen: set[str]) -> None:
        for cache in (self._latched, self._router_hosts, self._rejected):
            for router_id in [key for key in cache if key not in seen]:
                del cache[router_id]

    def _track_admin_api(
        self, live: Sequence[PodInfo], outcomes: Sequence[_PodOutcome]
    ) -> None:
        # A terminating or finished pod gets no further outcome to clear its
        # count, so it is dropped here even while it is still listed.
        live_uids = {pod.uid for pod in live}
        for uid in [uid for uid in self._admin_missing_rounds if uid not in live_uids]:
            del self._admin_missing_rounds[uid]
        for outcome in outcomes:
            uid = outcome.pod.uid
            if outcome.get_status == 404:
                self._admin_missing_rounds[uid] = (
                    self._admin_missing_rounds.get(uid, 0) + 1
                )
            elif outcome.get_status is not None:
                self._admin_missing_rounds.pop(uid, None)


# ---------------------------------------------------------------- helpers


def _instance(pod: PodInfo) -> PodInstance:
    """One run of a pod's frontend: its uid and container restart count."""

    return (pod.uid, pod.restarts)


def _serving(pod: PodInfo) -> bool:
    """Not terminating and not finished: its frontend may still answer."""

    return not pod.terminating and pod.phase not in _FINISHED_POD_PHASES


def _valid_parameter(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value >= 0


def _code(status: int) -> str:
    return str(status) if status else "network"


def _close(left: Optional[float], right: Optional[float]) -> bool:
    if left is None or right is None:
        return False
    return math.isclose(float(left), float(right), rel_tol=_REL_TOL, abs_tol=_ABS_TOL)


def _same_map(
    left: Optional[Mapping[str, float]], right: Optional[Mapping[str, float]]
) -> bool:
    """Equal on the three two-tier thresholds (a missing key is never equal)."""

    if left is None or right is None:
        return False
    return all(_close(left.get(key), right.get(key)) for key in POLICY_PARAMETER_KEYS)


def _same_configuration(
    left: Optional[Mapping[str, float]], right: Optional[Mapping[str, float]]
) -> bool:
    """The same parameter names with equal values, whatever policy reports them.

    A router is at its initial when every parameter it reports is, so a router
    whose policy has other parameters than the thresholds is not reset forever.
    """

    if left is None or right is None:
        return False
    return left.keys() == right.keys() and all(
        _close(left[key], right[key]) for key in left
    )
