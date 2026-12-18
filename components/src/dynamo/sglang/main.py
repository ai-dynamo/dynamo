# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import os
import sys

import uvloop
from sglang.srt.plugins import load_plugins

from dynamo.common.config_dump import dump_config
from dynamo.common.constants import DisaggregationMode
from dynamo.common.snapshot.lifecycle import elect_and_wake
from dynamo.common.snapshot.restore_context import (
    parse_snapshot_restore_runtime_config,
    refresh_snapshot_restore_config,
)
from dynamo.common.utils.runtime import create_runtime
from dynamo.runtime.logging import (
    configure_dynamo_logging,
    get_bool_env_var,
    sglang_logging_config_is_broken,
)
from dynamo.sglang._compat import override_server_args, resolved_server_args
from dynamo.sglang.args import Config, parse_args
from dynamo.sglang.gateway import (
    build_gateway_engine,
    effective_gateway_workers,
    gateway_worker_count,
    is_gateway_child,
    reserve_system_port_for_children,
    validate_gateway_mode,
)
from dynamo.sglang.init_diffusion import (
    init_image_diffusion,
    init_llm_diffusion,
    init_video_diffusion,
)
from dynamo.sglang.init_embedding import init_embedding
from dynamo.sglang.init_llm import init_decode, init_prefill
from dynamo.sglang.init_multimodal import (
    init_multimodal_encode_worker,
    init_multimodal_prefill_worker,
    init_multimodal_worker,
)
from dynamo.sglang.init_rerank import init_rerank
from dynamo.sglang.nixl_telemetry import install_scheduler_process_wrapper
from dynamo.sglang.shutdown import install_graceful_shutdown
from dynamo.sglang.snapshot import prepare_snapshot_engine

configure_dynamo_logging()
logger = logging.getLogger(__name__)


def keep_dynamo_root_logging() -> None:
    """Workaround for an SGLang 1.0.0 bug: keep Dynamo's root logging.

    SGLang 1.0.0 calls ``logging.config.dictConfig`` without importing
    ``logging.config``, so Dynamo cannot hand it a logging config file (see
    ``dynamo.runtime.logging.sglang_logging_config_is_broken``). The engine's
    main-process ``configure_logger`` then falls back to
    ``logging.basicConfig(force=True)``, which replaces the worker's Dynamo
    root handler and level. Restore them after that call. Engine subprocesses
    import their own ``configure_logger`` and keep SGLang's default format.

    Fixed upstream by sgl-project/sglang#50803. Delete this, together with
    ``sglang_logging_config_is_broken``, when Dynamo pins a release with it.
    """
    # DYN_SKIP_SGLANG_LOG_FORMATTING leaves logging to SGLang's --log-level.
    if (
        get_bool_env_var("DYN_SKIP_SGLANG_LOG_FORMATTING")
        or not sglang_logging_config_is_broken()
    ):
        return
    from sglang.srt.entrypoints import engine

    sglang_configure_logger = engine.configure_logger

    def configure_logger(server_args, prefix: str = "") -> None:
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        sglang_configure_logger(server_args, prefix)
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)

    engine.configure_logger = configure_logger


def _resolve_server_args_for_fpm(config: Config) -> None:
    server_args = config.server_args
    if not server_args.enable_forward_pass_metrics:
        return

    # Only the image and video worker stubs lack resolve_once().
    if hasattr(server_args, "resolve_once"):
        load_plugins()
        server_args.resolve_once()

    config.validate_dcp_attention_backend(server_args)
    effective = resolved_server_args(server_args)
    cp_size = getattr(effective, "attn_cp_size", None) or 1
    if not effective.enable_forward_pass_metrics or cp_size <= 1:
        return

    # Remove when supported SGLang versions include the CP-rank gate in sglang#29879.
    reason = (
        "the installed SGLang starts a forward-pass metrics publisher on "
        "every attention context-parallel rank, and those ranks race to bind "
        "the same socket (effective attention CP size > 1)"
    )
    if config.auto_fpm_source is None:
        raise ValueError(
            f"--enable-forward-pass-metrics is not supported here: {reason}. "
            "Remove --enable-forward-pass-metrics or run without attention "
            "context parallelism."
        )
    override_server_args(
        server_args, "dynamo.fpm_attention_cp", enable_forward_pass_metrics=False
    )
    logger.warning(
        "Disabled forward_pass_metrics requested by %s: %s. The Planner will "
        "not receive forward-pass metrics from this worker.",
        config.auto_fpm_source,
        reason,
    )


async def worker(argv: list[str] | None = None):
    if is_gateway_child():
        load_plugins()
    if argv is None:
        argv = sys.argv[1:]
    config = await parse_args(argv)
    dump_config(config.dynamo_args.dump_config_to, config)

    # Must run before any sgl.Engine is constructed: it changes how the engine
    # launches its scheduler processes, each of which needs its own exporter port
    # and, under pure data parallelism, the publisher's KV metrics address.
    install_scheduler_process_wrapper()
    # SGLang 1.0.0 bug workaround, fixed upstream by sgl-project/sglang#50803.
    keep_dynamo_root_logging()

    gms_loader = None
    if (
        config.server_args.load_format == "gms"
        and os.environ.get("DYN_GMS_USE_V1") != "true"
    ):
        from gpu_memory_service.integrations.sglang import setup_gms

        # Enable memory saver before sizing, but select the loader after URI inference.
        gms_loader = setup_gms(config.server_args)

    _resolve_server_args_for_fpm(config)
    if gms_loader is not None:
        override_server_args(config.server_args, "dynamo.gms", load_format=gms_loader)

    gateway_count = effective_gateway_workers(config.server_args, config.dynamo_args)
    validate_gateway_mode(config.server_args, config.dynamo_args, gateway_count)
    if gateway_worker_count(config.server_args, config.dynamo_args) > 1:
        reserve_system_port_for_children()

    # Snapshot mode: engine must be created before runtime so CRIU captures no
    # NATS/etcd connections.
    snapshot_controller = await prepare_snapshot_engine(config)

    dynamo_args = config.dynamo_args
    snapshot_engine = None
    attached_engine = None
    if snapshot_controller is None and is_gateway_child():
        # Spawned by gateway.serve_via_gateway_children: share the parent's engine
        # through a TokenizerWorker instead of launching schedulers.
        attached_engine = build_gateway_engine()
    if snapshot_controller is not None:
        snapshot_engine = snapshot_controller.engine
        dynamo_args = await refresh_snapshot_restore_config(
            dynamo_args,
            lambda: parse_snapshot_restore_runtime_config(argv),
        )

    shutdown_event = asyncio.Event()
    terminal_event = asyncio.Event()
    shutdown_endpoints: list = []
    runtime, loop = create_runtime(
        discovery_backend=dynamo_args.discovery_backend,
        request_plane=dynamo_args.request_plane,
        event_plane=dynamo_args.event_plane,
        response_plane=dynamo_args.response_plane,
    )
    # Manual drain checks the plane; record the one the runtime resolved.
    dynamo_args.response_plane = runtime.response_plane

    # Keep the flock alive for process lifetime. Linux releases it on exit.
    if snapshot_controller is not None:
        _failover_lock = await elect_and_wake(
            snapshot_controller.pause_controller, runtime
        )

    run_deferred_handlers = install_graceful_shutdown(
        loop, runtime, shutdown_endpoints, shutdown_event, terminal_event=terminal_event
    )
    logger.info(
        "Signal handlers set up for graceful shutdown "
        "(discovery unregister + grace period, with chaining)"
    )

    if config.dynamo_args.image_diffusion_worker:
        await init_image_diffusion(
            runtime, config, shutdown_endpoints, run_deferred_handlers
        )
    elif config.dynamo_args.video_generation_worker:
        await init_video_diffusion(
            runtime, config, shutdown_endpoints, run_deferred_handlers
        )
    elif config.dynamo_args.rerank_worker:
        await init_rerank(
            runtime, config, shutdown_event, shutdown_endpoints, run_deferred_handlers
        )
    elif config.dynamo_args.embedding_worker:
        await init_embedding(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
        )
    elif config.dynamo_args.multimodal_encode_worker:
        await init_multimodal_encode_worker(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
        )
    elif config.dynamo_args.multimodal_worker:
        if config.serving_mode != DisaggregationMode.PREFILL:
            await init_multimodal_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                run_deferred_handlers,
            )
        else:
            await init_multimodal_prefill_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                run_deferred_handlers,
            )
    elif config.dynamo_args.diffusion_worker:
        await init_llm_diffusion(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
        )
    elif config.serving_mode != DisaggregationMode.PREFILL:
        await init_decode(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
            snapshot_engine=snapshot_engine,
            attached_engine=attached_engine,
            terminal_event=terminal_event,
        )
    else:
        await init_prefill(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
            snapshot_engine=snapshot_engine,
            attached_engine=attached_engine,
            terminal_event=terminal_event,
        )


def main():
    uvloop.run(worker())


if __name__ == "__main__":
    main()
