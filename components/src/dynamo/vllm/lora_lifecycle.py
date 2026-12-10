# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cancellation-safe helpers for vLLM LoRA lifecycle mutations."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from vllm.lora.request import LoRARequest

from dynamo.common.lora.manager import LoRAInfo
from dynamo.common.rl import env_bool

logger = logging.getLogger(__name__)
_ADMIN_LORA_RPC_TIMEOUT_S = 60.0


class AdminLoRAMutationTimeout(TimeoutError):
    def __init__(self, pending: asyncio.Future[Any]):
        super().__init__("Timed out waiting for LoRA mutation acknowledgement")
        self.pending = pending


def _observe_late_mutation(task: asyncio.Future[Any]) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("Late LoRA mutation failed (%s)", type(error).__name__)


async def run_lora_mutation(
    operation: Awaitable[Any], *, timeout_s: float | None = None
) -> tuple[bool, Any | None, BaseException | None]:
    """Finish a state mutation even when its caller is cancelled."""
    task = asyncio.ensure_future(operation)
    loop = asyncio.get_running_loop()
    deadline = None if timeout_s is None else loop.time() + timeout_s
    cancellation_requested = False
    while not task.done():
        remaining = None if deadline is None else deadline - loop.time()
        if remaining is not None and remaining <= 0:
            task.add_done_callback(_observe_late_mutation)
            return cancellation_requested, None, AdminLoRAMutationTimeout(task)
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            cancellation_requested = True
    try:
        result = task.result()
    except (Exception, asyncio.CancelledError) as exc:  # mutation trust boundary
        return cancellation_requested, None, exc
    return cancellation_requested, result, None


async def run_lora_engine_mutation(
    pause_lock: asyncio.Lock, operation: Awaitable[Any]
) -> tuple[bool, Any | None, BaseException | None]:
    """Keep engine mutation synchronized with pause through cancellation."""

    async def mutate():
        async with pause_lock:
            return await operation

    return await run_lora_mutation(mutate())


async def run_admin_lora_engine_mutation(
    pause_lock: asyncio.Lock,
    operation: Callable[[], Awaitable[Any]],
    *,
    finish_on_cancel: bool = False,
) -> tuple[bool, Any | None, BaseException | None]:
    """Acquire pause before submission; bound the shielded wait for an engine RPC."""

    async def mutate():
        if finish_on_cancel:
            # Rollback must survive cancellation while acquiring pause as well.
            async with asyncio.timeout(_ADMIN_LORA_RPC_TIMEOUT_S):
                await pause_lock.acquire()
        else:
            await pause_lock.acquire()
        try:
            cancelled, value, error = await run_lora_mutation(
                operation(), timeout_s=_ADMIN_LORA_RPC_TIMEOUT_S
            )
            if isinstance(error, AdminLoRAMutationTimeout):
                # Cancel the local wait, not the already-submitted engine RPC.
                error.pending.cancel()
            return cancelled, value, error
        finally:
            pause_lock.release()

    if finish_on_cancel:
        cancelled, result, error = await run_lora_mutation(mutate())
        if result is None or error is not None:
            return cancelled, None, error
        inner_cancelled, value, inner_error = result
        return cancelled or inner_cancelled, value, inner_error

    try:
        return await mutate()
    except asyncio.CancelledError:
        # The caller cancelled before the operation was sent.
        return True, None, None


async def run_admin_lora_discovery_mutation(
    pending: dict[str, asyncio.Future[Any]],
    lora_name: str,
    operation: Callable[[], Awaitable[Any]],
) -> tuple[bool, Any | None, BaseException | None]:
    """Fence discovery compensation behind the acknowledgement of a prior write."""
    previous = pending.get(lora_name)
    if previous is not None:
        if not previous.done():
            return False, None, TimeoutError("Previous LoRA discovery write is pending")
        del pending[lora_name]
    cancelled, value, error = await run_lora_mutation(
        operation(), timeout_s=_ADMIN_LORA_RPC_TIMEOUT_S
    )
    if isinstance(error, AdminLoRAMutationTimeout):
        pending[lora_name] = error.pending

        def clear_completed(task: asyncio.Future[Any]) -> None:
            if pending.get(lora_name) is task:
                del pending[lora_name]

        error.pending.add_done_callback(clear_completed)
    return cancelled, value, error


class AdminLoRALifecycleOwner(Protocol):
    """Handler operations used by one administrative LoRA load transaction."""

    _lora_state: Any
    _engine_loaded_loras: set[str]
    _lora_capacity: int | None
    _pause_lock: asyncio.Lock
    _paused: bool
    engine_client: Any

    async def _reconcile_uncertain_lora_discovery(
        self, lora_name: str, old_info: LoRAInfo | None
    ) -> tuple[bool, BaseException | None]:
        ...

    async def _reserve_admin_lora_slot(
        self, lora_name: str, lora_capacity: int | None
    ) -> int | None:
        ...

    async def _resolve_lora_source_path(self, lora_uri: str) -> tuple[bool, str]:
        ...

    async def _rollback_admin_lora_engine(
        self,
        lora_name: str,
        old_info: LoRAInfo | None,
        *,
        old_engine_loaded: bool,
        remove_lora_id: int | None,
    ) -> tuple[bool, BaseException | None]:
        ...

    async def _register_lora_discovery(self, lora_name: str, lora_id: int) -> None:
        ...

    async def _unregister_lora_discovery(self, lora_name: str) -> None:
        ...

    def _preload_lora_into_engine(self) -> bool:
        ...

    def _is_lora_not_loaded_error(self, error: Exception) -> bool:
        ...

    def _quarantine_admin_lora(self, lora_name: str, lora_id: int) -> None:
        ...

    async def _mutate_admin_discovery(
        self, lora_name: str, operation: Callable[[], Awaitable[Any]]
    ) -> tuple[bool, Any | None, BaseException | None]:
        ...


@dataclass(frozen=True)
class AdminLoRALoadResult:
    """Semantic result rendered by the handler's streaming admin endpoint."""

    status: str
    message: str
    lora_name: str | None = None
    lora_id: int | None = None
    hot_swap: bool | None = None


class AdminLoRALoadTransaction:
    """Own one cancellation-safe administrative LoRA load or hot swap."""

    def __init__(
        self,
        owner: AdminLoRALifecycleOwner,
        lora_name: str,
        lora_uri: str,
    ) -> None:
        self.owner = owner
        self.lora_name = lora_name
        self.lora_uri = lora_uri
        self.old_info: LoRAInfo | None = None
        self.lora_id = -1
        self.is_hot_swap = False
        self.old_engine_loaded = False
        self.preload_into_engine = False
        self.capacity_reserved = False
        self.committed_lora_info = False

    def _result(
        self,
        status: str,
        message: str,
        *,
        include_name: bool = True,
        include_id: bool = False,
        hot_swap: bool | None = None,
    ) -> AdminLoRALoadResult:
        if (
            status == "error"
            and self.is_hot_swap
            and self.lora_name not in self.owner._lora_state.loaded_loras
        ):
            message += "; adapter is no longer loaded on this worker, reload it"
        return AdminLoRALoadResult(
            status=status,
            message=message,
            lora_name=self.lora_name if include_name else None,
            lora_id=self.lora_id if include_id else None,
            hot_swap=hot_swap,
        )

    async def run(
        self, resolved_source: tuple[bool, str] | None = None
    ) -> AdminLoRALoadResult:
        try:
            self.old_info = self.owner._lora_state.loaded_loras.get(self.lora_name)
            if self.old_info is not None:
                self.lora_id = self.old_info.id
            if self.owner._lora_state.is_runtime_managed(self.lora_name):
                return self._result(
                    "error",
                    "Request-time LoRA adapters cannot be replaced through the admin endpoint",
                    include_name=False,
                )

            self.is_hot_swap = self.old_info is not None and env_bool(
                "DYN_LORA_HOTSWAP_ENABLED"
            )
            self.old_engine_loaded = self.lora_name in self.owner._engine_loaded_loras

            result = await self._reconcile_discovery()
            if result is not None:
                return result
            if self.lora_name in self.owner._lora_state.admin_quarantined_loras:
                return self._result(
                    "error",
                    f"LoRA '{self.lora_name}' is quarantined; restart the worker to reload it",
                )
            if self.old_info is not None and not self.is_hot_swap:
                logger.info(
                    "LoRA adapter already loaded: %s with ID %s",
                    self.lora_name,
                    self.old_info.id,
                )
                return self._result(
                    "success",
                    f"LoRA adapter '{self.lora_name}' already loaded",
                    include_id=True,
                    hot_swap=False,
                )

            result = await self._reserve_capacity()
            if result is not None:
                return result
            result, lora_path = await self._resolve_source_path(resolved_source)
            if result is not None:
                return result

            result = await self._remove_old_adapter()
            if result is not None:
                return result
            self.preload_into_engine = (
                self.owner._preload_lora_into_engine() or self.is_hot_swap
            )
            result = await self._add_candidate(lora_path)
            if result is not None:
                return result

            self._commit_candidate(lora_path)
            result = await self._reset_prefix_cache(lora_path)
            if result is not None:
                return result
            result = await self._publish_discovery()
            if result is not None:
                return result

            return self._result(
                "success",
                f"LoRA adapter '{self.lora_name}' "
                f"{'hot-swapped' if self.is_hot_swap else 'loaded'} successfully",
                include_id=True,
                hot_swap=self.is_hot_swap,
            )
        except Exception as error:  # noqa: BLE001 - admin endpoint error boundary
            if self.capacity_reserved:
                self.owner._lora_state.loaded_loras.pop(self.lora_name, None)
            logger.exception("Failed to load LoRA adapter: %s", error)
            return self._result("error", str(error), include_name=False)
        finally:
            try:
                if await self._withdraw_untracked_adapter():
                    raise asyncio.CancelledError
            finally:
                self._release_reservation()

    async def _withdraw_untracked_adapter(self) -> bool:
        if (
            not self.is_hot_swap
            or self.lora_name in self.owner._lora_state.loaded_loras
        ):
            return False
        uncertain = self.owner._lora_state.discovery_uncertain_loras
        uncertain.add(self.lora_name)
        cancelled, _result, error = await self._mutate_discovery(
            lambda: self.owner._unregister_lora_discovery(self.lora_name)
        )
        if error is None:
            uncertain.discard(self.lora_name)
        else:
            logger.error("Failed to withdraw quarantined LoRA %s", self.lora_name)
        return cancelled

    async def _mutate_discovery(
        self, operation: Callable[[], Awaitable[Any]]
    ) -> tuple[bool, Any | None, BaseException | None]:
        return await self.owner._mutate_admin_discovery(self.lora_name, operation)

    async def _reconcile_discovery(self) -> AdminLoRALoadResult | None:
        cancelled, error = await self.owner._reconcile_uncertain_lora_discovery(
            self.lora_name, self.old_info
        )
        if error is not None:
            if cancelled:
                raise asyncio.CancelledError
            return self._result(
                "error",
                f"Discovery state for LoRA '{self.lora_name}' "
                f"could not be reconciled: {error}",
            )
        if cancelled:
            raise asyncio.CancelledError
        return None

    async def _reserve_capacity(self) -> AdminLoRALoadResult | None:
        if self.old_info is not None:
            return None
        lora_capacity = self.owner._lora_capacity
        reserved_id = await self.owner._reserve_admin_lora_slot(
            self.lora_name, lora_capacity
        )
        if reserved_id is None:
            quarantined = len(self.owner._lora_state.uncertain_engine_lora_ids)
            detail = (
                f" ({quarantined} slot(s) quarantined after failed engine rollback; "
                "restart the worker to reclaim)"
                if quarantined
                else ""
            )
            return self._result(
                "error",
                "LoRA capacity exceeded: "
                f"at most {lora_capacity} adapter(s) may be loaded{detail}",
            )
        self.lora_id = reserved_id
        self.capacity_reserved = True
        return None

    async def _resolve_source_path(
        self,
        resolved_source: tuple[bool, str] | None,
    ) -> tuple[AdminLoRALoadResult | None, str]:
        if resolved_source is None:
            logger.info("Downloading LoRA adapter: %s", self.lora_name)
            resolved_source = await self.owner._resolve_lora_source_path(self.lora_uri)
        path_ok, path_or_error = resolved_source
        if not path_ok:
            if self.capacity_reserved:
                self.owner._lora_state.loaded_loras.pop(self.lora_name, None)
            return (
                self._result("error", path_or_error, include_name=False),
                "",
            )
        logger.debug("LoRA downloaded to: %s", path_or_error)
        return None, path_or_error

    async def _remove_old_adapter(self) -> AdminLoRALoadResult | None:
        if not (
            self.is_hot_swap and self.old_info is not None and self.old_engine_loaded
        ):
            return None

        async with self.owner._pause_lock:
            if self.owner._paused and self.owner._lora_state.active_requests.get(
                self.lora_name, 0
            ):
                return self._result(
                    "error",
                    f"Cannot hot-swap LoRA '{self.lora_name}' while generation "
                    "is paused with active requests; resume generation or "
                    "abort the requests first",
                )
        await self.owner._lora_state.wait_until_idle(self.lora_name)
        remove_cancelled, removed, remove_error = await run_admin_lora_engine_mutation(
            self.owner._pause_lock,
            lambda: self.owner.engine_client.remove_lora(self.lora_id),
        )
        if isinstance(remove_error, TimeoutError):
            self.owner._quarantine_admin_lora(self.lora_name, self.lora_id)
            if remove_cancelled:
                raise asyncio.CancelledError
            return self._result("error", str(remove_error))
        if remove_cancelled and removed is None and remove_error is None:
            raise asyncio.CancelledError
        if remove_error is not None and not (
            isinstance(remove_error, Exception)
            and self.owner._is_lora_not_loaded_error(remove_error)
        ):
            (
                rollback_cancelled,
                rollback_error,
            ) = await self.owner._rollback_admin_lora_engine(
                self.lora_name,
                self.old_info,
                old_engine_loaded=True,
                remove_lora_id=self.old_info.id,
            )
            if rollback_error is not None:
                logger.error(
                    "Failed to restore LoRA %s after remove error: %s",
                    self.lora_name,
                    rollback_error,
                )
            logger.error(
                "Failed to remove existing LoRA '%s' before hot-swap: %s",
                self.lora_name,
                remove_error,
            )
            if remove_cancelled or rollback_cancelled:
                raise asyncio.CancelledError
            return self._result(
                "error",
                f"Failed to remove existing LoRA '{self.lora_name}' "
                f"before hot-swap: {remove_error}",
            )

        self.owner._engine_loaded_loras.discard(self.lora_name)
        if remove_cancelled:
            (
                rollback_cancelled,
                rollback_error,
            ) = await self.owner._rollback_admin_lora_engine(
                self.lora_name,
                self.old_info,
                old_engine_loaded=True,
                remove_lora_id=None,
            )
            if rollback_error is not None:
                logger.error(
                    "Failed to restore LoRA %s after cancellation: %s",
                    self.lora_name,
                    rollback_error,
                )
            if remove_cancelled or rollback_cancelled:
                raise asyncio.CancelledError
        return None

    async def _add_candidate(self, lora_path: str) -> AdminLoRALoadResult | None:
        if not self.preload_into_engine:
            return None
        add_cancelled, added, add_error = await run_admin_lora_engine_mutation(
            self.owner._pause_lock,
            lambda: self.owner.engine_client.add_lora(
                LoRARequest(
                    lora_name=self.lora_name,
                    lora_int_id=self.lora_id,
                    lora_path=lora_path,
                )
            ),
        )
        if not (add_cancelled or add_error is not None or added is not True):
            self.owner._engine_loaded_loras.add(self.lora_name)
            return None
        if isinstance(add_error, TimeoutError):
            self.owner._quarantine_admin_lora(self.lora_name, self.lora_id)
            if add_cancelled:
                raise asyncio.CancelledError
            return self._result("error", str(add_error))

        (
            rollback_cancelled,
            rollback_error,
        ) = await self.owner._rollback_admin_lora_engine(
            self.lora_name,
            self.old_info,
            old_engine_loaded=bool(self.is_hot_swap and self.old_engine_loaded),
            remove_lora_id=(
                self.lora_id if added is True or add_error is not None else None
            ),
        )
        if rollback_error is not None:
            logger.error(
                "Rollback failed for LoRA %s: %s", self.lora_name, rollback_error
            )
        if add_cancelled or rollback_cancelled:
            raise asyncio.CancelledError
        failure = add_error or RuntimeError("vLLM rejected the LoRA adapter")
        return self._result(
            "error",
            f"Failed to add LoRA '{self.lora_name}': {failure}",
        )

    def _commit_candidate(self, lora_path: str) -> None:
        self.owner._lora_state.admin_reserved_ids.pop(self.lora_name, None)
        self.owner._lora_state.loaded_loras[self.lora_name] = LoRAInfo(
            id=self.lora_id, path=lora_path
        )
        self.committed_lora_info = True
        logger.info(
            "Successfully %s LoRA adapter: %s with ID %s",
            "hot-swapped" if self.is_hot_swap else "loaded",
            self.lora_name,
            self.lora_id,
        )

    async def _reset_prefix_cache(self, lora_path: str) -> AdminLoRALoadResult | None:
        old_info = self.old_info
        # vLLM includes the checkpoint path in the prefix-cache key.
        if not self.is_hot_swap or old_info is None or lora_path != old_info.path:
            return None
        reset_cancelled, reset, reset_error = await run_admin_lora_engine_mutation(
            self.owner._pause_lock, self.owner.engine_client.reset_prefix_cache
        )
        if isinstance(reset_error, TimeoutError):
            self.owner._quarantine_admin_lora(self.lora_name, self.lora_id)
            if reset_cancelled:
                raise asyncio.CancelledError
            return self._result("error", str(reset_error))
        if reset_error is None and reset is True:
            if reset_cancelled:
                raise asyncio.CancelledError
            return None

        (
            rollback_cancelled,
            rollback_error,
        ) = await self.owner._rollback_admin_lora_engine(
            self.lora_name,
            old_info,
            old_engine_loaded=self.old_engine_loaded,
            remove_lora_id=(self.lora_id if self.preload_into_engine else None),
        )
        if rollback_error is None:
            rolled_back = (
                "engine+tracking" if self.old_engine_loaded else "tracking only"
            )
        else:
            rolled_back = "quarantined"
            logger.error(
                "LoRA '%s' hot-swap engine rollback failed: %s",
                self.lora_name,
                rollback_error,
            )
        if reset_cancelled or rollback_cancelled:
            raise asyncio.CancelledError
        failure = reset_error or RuntimeError(
            "KV blocks may still be in use by other requests; pause generation "
            "with mode=abort or drain the worker, then retry"
            if reset is False
            else "vLLM rejected the prefix cache reset"
        )
        logger.error(
            "LoRA '%s' hot-swap rolled back (%s): prefix cache reset failed: %s",
            self.lora_name,
            rolled_back,
            failure,
        )
        return self._result(
            "error",
            f"LoRA '{self.lora_name}' hot-swap aborted; prefix cache reset failed: {failure}",
            include_id=True,
        )

    async def _publish_discovery(self) -> AdminLoRALoadResult | None:
        if self.is_hot_swap:
            return None
        (
            registration_cancelled,
            _registered,
            registration_error,
        ) = await self._mutate_discovery(
            lambda: self.owner._register_lora_discovery(self.lora_name, self.lora_id)
        )
        if registration_error is None:
            self.owner._lora_state.discovery_uncertain_loras.discard(self.lora_name)
            logger.info(
                "Successfully published LoRA '%s' ModelDeploymentCard", self.lora_name
            )
            if registration_cancelled:
                raise asyncio.CancelledError
            return None

        logger.error(
            "Failed to publish LoRA %s ModelDeploymentCard: %s",
            self.lora_name,
            registration_error,
        )
        (
            unregister_cancelled,
            _unregistered,
            unregister_error,
        ) = await self._mutate_discovery(
            lambda: self.owner._unregister_lora_discovery(self.lora_name)
        )
        if unregister_error is not None:
            self.owner._lora_state.discovery_uncertain_loras.add(self.lora_name)
            logger.error(
                "Failed to reconcile discovery for LoRA %s: %s",
                self.lora_name,
                unregister_error,
            )
            if registration_cancelled or unregister_cancelled:
                raise asyncio.CancelledError
            return self._result(
                "error",
                f"Failed to register LoRA '{self.lora_name}' and "
                "could not confirm discovery cleanup",
            )

        self.owner._lora_state.discovery_uncertain_loras.discard(self.lora_name)
        (
            rollback_cancelled,
            rollback_error,
        ) = await self.owner._rollback_admin_lora_engine(
            self.lora_name,
            None,
            old_engine_loaded=False,
            remove_lora_id=(self.lora_id if self.preload_into_engine else None),
        )
        if rollback_error is not None:
            logger.error(
                "Failed to rollback LoRA %s: %s", self.lora_name, rollback_error
            )
        if registration_cancelled or unregister_cancelled or rollback_cancelled:
            raise asyncio.CancelledError
        return self._result(
            "error",
            f"Failed to register LoRA '{self.lora_name}' in "
            f"discovery registry: {registration_error}",
        )

    def _release_reservation(self) -> None:
        self.owner._lora_state.admin_reserved_ids.pop(self.lora_name, None)
        if self.capacity_reserved and not self.committed_lora_info:
            existing = self.owner._lora_state.loaded_loras.get(self.lora_name)
            if existing is not None and existing.id == -1:
                self.owner._lora_state.loaded_loras.pop(self.lora_name, None)
