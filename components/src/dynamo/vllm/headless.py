# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Headless multi-node worker mode for the vLLM backend.

Used by the vLLM entry point (``dynamo.vllm.main``). Secondary nodes in a
multi-node TP/PP (or ``mp`` data-parallel) deployment run vLLM workers only — no engine
core, no scheduler, no Dynamo endpoints — bypassing DistributedRuntime
entirely (no NATS/etcd).

``--headless`` is the multi-node mechanism for ``--data-parallel-backend mp``
(vLLM asserts ``nnodes > 1`` only with the ``mp`` backend). It is distinct
from — and mutually exclusive with — elastic-EP scaling, which requires the
Ray DP backend (``--data-parallel-backend ray``) with ``nnodes == 1``; there
the head node's engine schedules DP-worker Ray actors across the Ray cluster,
so secondary nodes run neither this headless mode nor the backend at all.
"""

from __future__ import annotations

import argparse
import os

from dynamo.vllm.nixl_telemetry import allow_nixl_telemetry_capture

from .args import Config


def build_headless_namespace(config: Config) -> argparse.Namespace:
    """Build an argparse Namespace from engine_args for vLLM's run_headless().

    run_headless() expects the raw CLI namespace. We reconstruct it from
    the already-parsed AsyncEngineArgs so parse_args() doesn't need to
    leak transport details.
    """
    ns = argparse.Namespace(**vars(config.engine_args))
    # run_headless() also reads these `vllm serve` command-line-only options,
    # which AsyncEngineArgs does not carry: 0 means no API server, and None is
    # the `vllm serve` default for the handshake address.
    if not hasattr(ns, "api_server_count"):
        ns.api_server_count = 0
    if not hasattr(ns, "headless_client_handshake_address"):
        ns.headless_client_handshake_address = None
    return ns


def run_dynamo_headless(config: Config) -> None:
    """Run in headless mode for multi-node TP/PP.

    Secondary nodes spawn vLLM workers only — no engine core, no scheduler,
    no Dynamo endpoints. Bypasses DistributedRuntime entirely (no NATS/etcd).
    """
    # Before run_headless spawns workers: a false NIXL_TELEMETRY_ENABLE
    # vetoes capture on every TP rank, and this path skips setup_vllm_engine.
    allow_nixl_telemetry_capture()

    # Propagate worker_cls for custom load formats so headless workers use
    # the same model loader settings as the leader node.
    if config.engine_args.load_format == "gms":
        config.engine_args.worker_cls = (
            "gpu_memory_service.integrations.vllm.worker.GMSWorker"
        )

        if config.gms_shadow_mode:
            from gpu_memory_service.integrations.vllm.utils import (
                configure_gms_lock_mode,
                configure_mx_ports,
            )

            os.environ["DYN_GMS_SCRATCH_KV_ENABLED"] = "1"
            configure_gms_lock_mode(config.engine_args)
            configure_mx_ports(config.engine_args)

    # ModelExpress uses vLLM's plugin path with --load-format=modelexpress.
    # Dynamo does not set a custom worker class here.

    # Keep the upstream CLI import local so tests that only exercise
    # build_headless_namespace() do not pull in vLLM's full CLI import graph.
    from vllm.entrypoints.cli.serve import run_headless

    args = build_headless_namespace(config)
    run_headless(args)
