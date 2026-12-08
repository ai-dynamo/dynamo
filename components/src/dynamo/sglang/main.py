# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import os
import sys

import uvloop

from dynamo.common.config_dump import dump_config
from dynamo.common.constants import DisaggregationMode
from dynamo.common.snapshot.lifecycle import elect_and_wake
from dynamo.common.snapshot.restore_context import (
    parse_snapshot_restore_runtime_config,
    refresh_snapshot_restore_config,
)
from dynamo.common.utils.runtime import create_runtime
from dynamo.common.utils.worker_shutdown import WorkerShutdown
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.sglang._compat import keep_dynamo_root_logging, override_server_args
from dynamo.sglang.args import parse_args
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
from dynamo.sglang.shutdown import defer_engine_signals
from dynamo.sglang.snapshot import prepare_snapshot_engine

configure_dynamo_logging()
logger = logging.getLogger(__name__)


async def worker(argv: list[str] | None = None):
    if argv is None:
        argv = sys.argv[1:]
    config = await parse_args(argv)
    dump_config(config.dynamo_args.dump_config_to, config)

    # Must run before any sgl.Engine is constructed: it changes how the engine
    # launches its scheduler processes, each of which needs its own exporter port
    # and, under pure data parallelism, the publisher's KV metrics address.
    install_scheduler_process_wrapper()
    # SGLang 1.0.0 logging workaround: keeps Dynamo's root logger after SGLang
    # resets it. Remove once Dynamo pins an SGLang release that includes
    # sgl-project/sglang#50803 (see keep_dynamo_root_logging).
    keep_dynamo_root_logging()

    if (
        config.server_args.load_format == "gms"
        and os.environ.get("DYN_GMS_USE_V1") != "true"
    ):
        from gpu_memory_service.integrations.sglang import setup_gms

        override_server_args(
            config.server_args,
            "dynamo.gms",
            load_format=setup_gms(config.server_args),
        )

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

    shutdown = WorkerShutdown(
        runtime,
        shutdown_endpoints,
        shutdown_event,
        prefill=config.serving_mode == DisaggregationMode.PREFILL,
    )

    async def serve():
        if config.dynamo_args.image_diffusion_worker:
            await init_image_diffusion(
                runtime, config, shutdown_endpoints, shutdown=shutdown
            )
        elif config.dynamo_args.video_generation_worker:
            await init_video_diffusion(
                runtime, config, shutdown_endpoints, shutdown=shutdown
            )
        elif config.dynamo_args.rerank_worker:
            await init_rerank(
                runtime, config, shutdown_event, shutdown_endpoints, shutdown=shutdown
            )
        elif config.dynamo_args.embedding_worker:
            await init_embedding(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                shutdown=shutdown,
            )
        elif config.dynamo_args.multimodal_encode_worker:
            await init_multimodal_encode_worker(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                shutdown=shutdown,
            )
        elif config.dynamo_args.multimodal_worker:
            if config.serving_mode != DisaggregationMode.PREFILL:
                await init_multimodal_worker(
                    runtime,
                    config,
                    shutdown_event,
                    shutdown_endpoints,
                    shutdown=shutdown,
                )
            else:
                await init_multimodal_prefill_worker(
                    runtime,
                    config,
                    shutdown_event,
                    shutdown_endpoints,
                    shutdown=shutdown,
                )
        elif config.dynamo_args.diffusion_worker:
            await init_llm_diffusion(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                shutdown=shutdown,
            )
        elif config.serving_mode != DisaggregationMode.PREFILL:
            await init_decode(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                shutdown=shutdown,
                snapshot_engine=snapshot_engine,
                attached_engine=attached_engine,
                terminal_event=shutdown.requested_event,
            )
        else:
            await init_prefill(
                runtime,
                config,
                shutdown_event,
                shutdown_endpoints,
                shutdown=shutdown,
                snapshot_engine=snapshot_engine,
                attached_engine=attached_engine,
                terminal_event=shutdown.requested_event,
            )

    with defer_engine_signals(loop, shutdown) as deferred:
        shutdown.post_shutdown = deferred
        await shutdown.run(serve(), install_signals=False)


def main():
    uvloop.run(worker())


if __name__ == "__main__":
    main()
