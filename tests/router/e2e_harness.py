# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import time
from contextlib import ExitStack
from typing import Any, Callable, ContextManager

from tests.router.common import (
    _test_kv_event_publisher_disabled_diagnostic,
    _test_router_basic,
    _test_router_cache_salt_isolation,
    _test_router_decisions,
    _test_router_decisions_disagg,
    _test_router_indexers_sync,
    _test_router_lora_isolation,
)
from tests.router.helper import generate_random_suffix, managed_runtime
from tests.router.router_process import FrontendRouterProcess
from tests.utils.constants import DynamoPortRange
from tests.utils.output_paths import resolve_test_output_path
from tests.utils.port_utils import allocate_ports, deallocate_ports

logger = logging.getLogger(__name__)

TEST_PROMPT = (
    "In a quiet meadow tucked between rolling hills, a plump gray rabbit nibbled on "
    "clover beneath the shade of a gnarled oak tree. Its ears twitched at the faint "
    "rustle of leaves, but it remained calm, confident in the safety of its burrow "
    "just a few hops away. The late afternoon sun warmed its fur, and tiny dust "
    "motes danced in the golden light as bees hummed lazily nearby. Though the "
    "rabbit lived a simple life, every day was an adventure of scents, shadows, and "
    "snacks-an endless search for the tastiest patch of greens and the softest spot "
    "to nap."
)


def allocate_frontend_ports(request, count: int) -> list[int]:
    ports = allocate_ports(count, DynamoPortRange.FRONTEND.value)
    request.addfinalizer(lambda: deallocate_ports(ports))
    return ports


def build_test_payload(model_name: str) -> dict[str, Any]:
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "stream": True,
        "max_tokens": 10,
    }


class ManagedEngineProcessMixin:
    process_name = "worker"
    cleanup_name = "worker resources"
    init_delay_seconds = 5
    init_delay_reason = "initialize before starting next worker"
    cleanup_delay_seconds = 2

    def __enter__(self):
        logger.info(
            "[%s] Starting %d worker processes sequentially...",
            self.__class__.__name__,
            len(self.worker_processes),
        )

        with ExitStack() as stack:
            for i, process in enumerate(self.worker_processes):
                logger.info(
                    "[%s] Starting %s %d...",
                    self.__class__.__name__,
                    self.process_name,
                    i,
                )
                # Register cleanup before startup so partially started workers and
                # every previously started worker are closed on any later failure.
                stack.push(process)
                process._logger = logging.getLogger(process.__class__.__name__)
                process._command_name = process.command[0]
                process.log_dir = resolve_test_output_path(process.log_dir)
                os.makedirs(process.log_dir, exist_ok=True)
                log_name = f"{process._command_name}.log.txt"
                process._log_path = os.path.join(process.log_dir, log_name)

                if process.data_dir:
                    process._remove_directory(process.data_dir)

                process._terminate_all_matching_process_names()
                logger.info(
                    "[%s] Launching process %d (pid will be assigned)...",
                    self.__class__.__name__,
                    i,
                )
                process._start_process()
                logger.info(
                    "[%s] Worker %d launched with PID: %s",
                    self.__class__.__name__,
                    i,
                    process.proc.pid if process.proc else "unknown",
                )
                time.sleep(process.delayed_start)

                if i < len(self.worker_processes) - 1:
                    logger.info(
                        "[%s] Waiting %ss for worker %d to %s...",
                        self.__class__.__name__,
                        self.init_delay_seconds,
                        i,
                        self.init_delay_reason,
                    )
                    time.sleep(self.init_delay_seconds)

            logger.info(
                "[%s] All %d workers launched with sequential initialization.",
                self.__class__.__name__,
                len(self.worker_processes),
            )
            logger.info(
                "[%s] Waiting for health checks to complete...",
                self.__class__.__name__,
            )

            for i, process in enumerate(self.worker_processes):
                logger.info(
                    "[%s] Checking health for worker %d...",
                    self.__class__.__name__,
                    i,
                )
                elapsed = process._check_ports(process.timeout)
                process._check_urls(process.timeout - elapsed)
                process._check_funcs(process.timeout - elapsed)
                logger.info(
                    "[%s] Worker %d health checks passed", self.__class__.__name__, i
                )
            self._process_exit_stack = stack.pop_all()

        logger.info(
            "[%s] All workers started successfully and passed health checks!",
            self.__class__.__name__,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            stack = getattr(self, "_process_exit_stack", None)
            if stack is not None:
                return stack.__exit__(exc_type, exc_val, exc_tb)
            return None
        finally:
            self._process_exit_stack = None
            logger.info("Waiting for %s to fully clean up...", self.cleanup_name)
            time.sleep(self.cleanup_delay_seconds)


def _create_engine_process(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    default_process_kwargs: dict[str, Any],
    engine_process_kwargs: dict[str, Any] | None,
):
    process_kwargs = (
        default_process_kwargs
        if engine_process_kwargs is None
        else engine_process_kwargs
    )
    return engine_process_cls(
        request,
        request_plane=request_plane,
        **{engine_args_name: engine_args},
        **process_kwargs,
    )


def run_basic_router_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    num_workers: int,
    single_gpu: bool,
    request,
    request_plane: str,
    block_size: int,
    model_name: str,
    frontend_timeout: int = 180,
    engine_process_kwargs: dict[str, Any] | None = None,
    test_payload: dict[str, Any] | None = None,
    num_requests: int = 10,
    router_mode: str = "kv",
    min_initial_workers: int | None = None,
):
    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs={
            "num_workers": num_workers,
            "single_gpu": single_gpu,
        },
        engine_process_kwargs=engine_process_kwargs,
    )
    with process as engine_workers:
        frontend_port = allocate_frontend_ports(request, 1)[0]
        _test_router_basic(
            engine_workers=engine_workers,
            block_size=block_size,
            request=request,
            frontend_port=frontend_port,
            test_payload=test_payload or build_test_payload(model_name),
            num_requests=num_requests,
            frontend_timeout=frontend_timeout,
            store_backend="etcd",
            request_plane=request_plane,
            router_mode=router_mode,
            min_initial_workers=min_initial_workers,
        )


def run_kv_event_publisher_disabled_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    block_size: int,
    model_name: str,
    expected_rank_count: int,
    engine_process_kwargs: dict[str, Any],
    test_payload: dict[str, Any] | None = None,
):
    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs={},
        engine_process_kwargs=engine_process_kwargs,
    )
    frontend_port = allocate_frontend_ports(request, 1)[0]
    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        process.namespace,
        request_plane=request_plane,
        router_mode="kv",
        min_initial_workers=1,
        extra_env={"DYN_LOGGING_JSONL": "1", "DYN_LOG": "info"},
    ) as frontend:
        with process as engine_workers:
            _test_kv_event_publisher_disabled_diagnostic(
                frontend=frontend,
                engine_workers=engine_workers,
                diagnostic_workers=engine_workers,
                frontend_port=frontend_port,
                test_payload=test_payload or build_test_payload(model_name),
                model_name=model_name,
                expected_worker_role="aggregated",
                expected_requirement="cache_aware_routing",
                expected_rank_count=expected_rank_count,
                request_plane=request_plane,
            )


def run_disagg_kv_event_publisher_disabled_test(
    *,
    request,
    request_plane: str,
    block_size: int,
    model_name: str,
    expected_prefill_rank_count: int,
    worker_context_factory: Callable[[str], ContextManager[tuple[Any, Any]]],
    test_payload: dict[str, Any] | None = None,
):
    shared_namespace = f"test-namespace-{generate_random_suffix()}"
    frontend_port = allocate_frontend_ports(request, 1)[0]

    with FrontendRouterProcess(
        request,
        block_size,
        frontend_port,
        shared_namespace,
        request_plane=request_plane,
        router_mode="kv",
        min_initial_workers=1,
        extra_env={"DYN_LOGGING_JSONL": "1", "DYN_LOG": "info"},
    ) as frontend:
        with worker_context_factory(shared_namespace) as (
            prefill_workers,
            decode_workers,
        ):
            _test_kv_event_publisher_disabled_diagnostic(
                frontend=frontend,
                engine_workers=[prefill_workers, decode_workers],
                diagnostic_workers=prefill_workers,
                frontend_port=frontend_port,
                test_payload=test_payload or build_test_payload(model_name),
                model_name=model_name,
                expected_worker_role="prefill",
                expected_requirement="cache_aware_routing",
                expected_rank_count=expected_prefill_rank_count,
                unexpected_worker_roles=("decode",),
                request_plane=request_plane,
            )


def run_router_decisions_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    model_name: str,
    block_size: int,
    component_name: str,
    num_workers: int,
    single_gpu: bool,
    test_dp_rank: bool,
    extra_process_kwargs: dict[str, Any] | None = None,
    initial_wait: float = 0.25,
    engine_process_kwargs: dict[str, Any] | None = None,
    test_kwargs: dict[str, Any] | None = None,
):
    default_process_kwargs = {
        "num_workers": num_workers,
        "single_gpu": single_gpu,
        **(extra_process_kwargs or {}),
    }
    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs=default_process_kwargs,
        engine_process_kwargs=engine_process_kwargs,
    )
    with (
        process as engine_workers,
        managed_runtime(request_plane=request_plane) as runtime,
    ):
        endpoint = runtime.endpoint(
            f"{engine_workers.namespace}.{component_name}.generate"
        )
        scenario_kwargs = dict(test_kwargs or {})
        for argument, attribute in (
            ("standalone_indexer_url", "standalone_indexer_url"),
            ("standalone_selector_url", "standalone_selector_url"),
        ):
            value = getattr(engine_workers, attribute, None)
            if value is not None:
                scenario_kwargs.setdefault(argument, value)
        _test_router_decisions(
            engine_workers,
            endpoint,
            model_name,
            request,
            test_dp_rank=test_dp_rank,
            block_size=block_size,
            initial_wait=initial_wait,
            **scenario_kwargs,
        )


def run_router_e2e_contract_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    model_name: str,
    block_size: int,
    component_name: str,
    num_workers: int,
    single_gpu: bool,
    test_payload: dict[str, Any] | None = None,
    include_cache_salt_isolation: bool = False,
):
    """Check routing decisions on cold workers before running other scenarios."""
    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs={
            "num_workers": num_workers,
            "single_gpu": single_gpu,
        },
        engine_process_kwargs=None,
    )
    with process as engine_workers:
        endpoint_name = f"{engine_workers.namespace}.{component_name}.generate"
        with managed_runtime(request_plane=request_plane) as runtime:
            _test_router_decisions(
                engine_workers,
                runtime.endpoint(endpoint_name),
                model_name,
                request,
                block_size=block_size,
            )

        if include_cache_salt_isolation:
            with managed_runtime(request_plane=request_plane) as runtime:
                _test_router_cache_salt_isolation(
                    engine_workers,
                    runtime.endpoint(endpoint_name),
                    model_name,
                    block_size,
                )

        frontend_port = allocate_frontend_ports(request, 1)[0]
        _test_router_basic(
            engine_workers=engine_workers,
            block_size=block_size,
            request=request,
            frontend_port=frontend_port,
            test_payload=test_payload or build_test_payload(model_name),
            num_requests=10,
            frontend_timeout=180,
            request_plane=request_plane,
        )


def run_cache_salt_isolation_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    model_name: str,
    block_size: int,
    component_name: str,
):
    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs={"num_workers": 2, "single_gpu": True},
        engine_process_kwargs=None,
    )
    with (
        process as engine_workers,
        managed_runtime(request_plane=request_plane) as runtime,
    ):
        endpoint = runtime.endpoint(
            f"{engine_workers.namespace}.{component_name}.generate"
        )
        _test_router_cache_salt_isolation(
            engine_workers,
            endpoint,
            model_name,
            block_size,
        )


def run_lora_isolation_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    model_name: str,
    block_size: int,
    component_name: str,
    lora_name: str,
    lora_uri: str,
):
    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs={"num_workers": 2, "single_gpu": True},
        engine_process_kwargs=None,
    )
    with (
        process as engine_workers,
        managed_runtime(request_plane=request_plane) as runtime,
    ):
        endpoint = runtime.endpoint(
            f"{engine_workers.namespace}.{component_name}.generate"
        )
        _test_router_lora_isolation(
            engine_workers,
            endpoint,
            model_name,
            block_size,
            lora_name,
            lora_uri,
        )


def run_disagg_router_decisions_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    request_plane: str,
    model_name: str,
    block_size: int,
    num_prefill_workers: int,
    num_decode_workers: int,
    prefill_process_kwargs: dict[str, Any] | None = None,
    decode_process_kwargs: dict[str, Any] | None = None,
    worker_context_factory: Callable[[str], ContextManager[tuple[Any, Any]]]
    | None = None,
    test_payload: dict[str, Any] | None = None,
    test_kwargs: dict[str, Any] | None = None,
    post_check: Callable[[Any, Any], None] | None = None,
):
    """Run the disagg router decisions test against prefill and decode workers.

    ``post_check(prefill_workers, decode_workers)``, if set, runs after the
    routing assertions while the workers are still up (e.g. to scrape their
    /metrics).
    """
    shared_namespace = f"test-namespace-{generate_random_suffix()}"
    frontend_port = allocate_frontend_ports(request, 1)[0]

    prefill_kwargs = {
        "namespace": shared_namespace,
        **(prefill_process_kwargs or {}),
    }
    decode_kwargs = {
        "namespace": shared_namespace,
        **(decode_process_kwargs or {}),
    }

    def run_test(prefill_workers, decode_workers):
        _test_router_decisions_disagg(
            prefill_workers=prefill_workers,
            decode_workers=decode_workers,
            block_size=block_size,
            request=request,
            frontend_port=frontend_port,
            test_payload=test_payload or build_test_payload(model_name),
            request_plane=request_plane,
            **(test_kwargs or {}),
        )
        if post_check is not None:
            post_check(prefill_workers, decode_workers)

    if worker_context_factory is not None:
        with worker_context_factory(shared_namespace) as workers:
            run_test(*workers)
        return

    with engine_process_cls(
        request,
        num_workers=num_prefill_workers,
        request_plane=request_plane,
        **{engine_args_name: engine_args},
        **prefill_kwargs,
    ) as prefill_workers:
        with engine_process_cls(
            request,
            num_workers=num_decode_workers,
            request_plane=request_plane,
            **{engine_args_name: engine_args},
            **decode_kwargs,
        ) as decode_workers:
            run_test(prefill_workers, decode_workers)


def run_indexers_sync_test(
    *,
    engine_process_cls,
    engine_args_name: str,
    engine_args: dict[str, Any],
    request,
    runtime_services_dynamic_ports,
    store_backend: str,
    request_plane: str,
    event_plane: str,
    block_size: int,
    model_name: str,
    num_workers: int,
    extra_process_kwargs: dict[str, Any] | None = None,
    engine_process_kwargs: dict[str, Any] | None = None,
):
    nats_process, _etcd_process = runtime_services_dynamic_ports
    process_kwargs = extra_process_kwargs or {}
    test_nats_interruption = request_plane == "tcp" and event_plane == "nats"

    process = _create_engine_process(
        engine_process_cls=engine_process_cls,
        engine_args_name=engine_args_name,
        engine_args=engine_args,
        request=request,
        request_plane=request_plane,
        default_process_kwargs={
            "num_workers": num_workers,
            "single_gpu": True,
            "store_backend": store_backend,
            **process_kwargs,
        },
        engine_process_kwargs=engine_process_kwargs,
    )
    with process as engine_workers:
        _test_router_indexers_sync(
            engine_workers=engine_workers,
            block_size=block_size,
            model_name=model_name,
            num_workers=num_workers,
            store_backend=store_backend,
            request_plane=request_plane,
            event_plane=event_plane,
            test_nats_interruption=test_nats_interruption,
            nats_server=nats_process if test_nats_interruption else None,
            standalone_indexer_url=getattr(
                engine_workers, "standalone_indexer_url", None
            ),
            standalone_indexer_b_url=getattr(
                engine_workers, "standalone_indexer_b_url", None
            ),
            test_zmq_replay=bool(
                getattr(engine_workers, "standalone_indexer_url", None)
            ),
        )
