# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import logging
from time import monotonic
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Coroutine,
    List,
    Optional,
    Tuple,
)
from urllib.parse import urlparse

import sglang as sgl
import zmq
import zmq.asyncio
from sglang.srt.disaggregation.kv_events import ZmqEventPublisher
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto, get_zmq_socket

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry

from dynamo.common.utils.prometheus import (
    LLMBackendMetrics,
    get_extra_metric_prefixes,
    register_engine_metrics_callback,
)
from dynamo.llm import KvEventPublisher, WorkerMetricsPublisher
from dynamo.runtime import Endpoint
from dynamo.sglang._compat import override_server_args, sglang_has_wide_mm_pad_values
from dynamo.sglang._disagg import SGLANG_WORKER_GROUP_ID_KEY, get_sglang_worker_group_id
from dynamo.sglang.args import Config
from dynamo.sglang.capacity import (
    kv_event_block_size,
    kv_metrics_block_values,
    local_dp_rank_bounds,
    publishes_kv_events,
    relays_fpm_under_leader_id,
)
from dynamo.sglang.gateway import (
    effective_gateway_workers,
    forward_pass_metrics_worker_id,
    metrics_fanout_endpoint,
    owns_engine_metrics,
)
from dynamo.sglang.nixl_telemetry import scheduler_metrics_ipc_name
from dynamo.sglang.state_agent import inventory_sources


def get_local_dp_rank_range(server_args) -> range:
    """Return the global DP ranks hosted by this local worker."""
    start_dp_rank, end_dp_rank = local_dp_rank_bounds(server_args)
    return range(start_dp_rank, end_dp_rank)


def set_forward_pass_metrics_worker_id(
    server_args, generate_endpoint: Endpoint
) -> None:
    """Inject the endpoint instance identity and IPC path into SGLang before engine init."""
    if not getattr(server_args, "enable_forward_pass_metrics", False):
        return

    import tempfile

    ipc_path = tempfile.NamedTemporaryFile(delete=False).name
    override_server_args(
        server_args,
        "dynamo.forward_pass_metrics",
        forward_pass_metrics_worker_id=str(generate_endpoint.connection_id()),
        forward_pass_metrics_ipc_name=f"ipc://{ipc_path}",
    )


async def _resolve_multinode_leader_worker_ids(
    generate_endpoint: Endpoint,
    server_args,
    expected: int = 1,
) -> list[int]:
    """Return the routable leader worker ids for SGLang non-leader nodes.

    In gateway mode the leader node registers ``expected`` endpoint instances for
    the same engine (one per gateway child); remote-rank KV events must be
    attributed to every one of them or the router only sees them on one."""
    node_rank = getattr(server_args, "node_rank", 0) or 0
    nnodes = getattr(server_args, "nnodes", 1) or 1
    if node_rank <= 0 or nnodes <= 1:
        return []

    worker_group_id = get_sglang_worker_group_id(server_args)
    client = await generate_endpoint.client()
    if worker_group_id is not None:
        timeout_s = getattr(server_args, "dist_timeout", None)
        timeout_s = None if timeout_s is None else float(timeout_s)
        logging.info(
            "Waiting for the SGLang leader of worker group %s", worker_group_id
        )
        try:
            if expected > 1:
                worker_ids = await client.wait_for_instances_by_runtime_data(
                    SGLANG_WORKER_GROUP_ID_KEY,
                    worker_group_id,
                    expected,
                    timeout_s=timeout_s,
                )
            else:
                worker_ids = [
                    await client.wait_for_instance_by_runtime_data(
                        SGLANG_WORKER_GROUP_ID_KEY,
                        worker_group_id,
                        timeout_s=timeout_s,
                    )
                ]
        except Exception as e:
            raise RuntimeError(
                "Failed to resolve SGLang leader worker_id for a non-leader "
                f"node using {SGLANG_WORKER_GROUP_ID_KEY}="
                f"{worker_group_id!r}"
            ) from e

        logging.info(
            "Using SGLang leader worker_ids=%s for non-leader publishing "
            "via worker_group_id=%s",
            worker_ids,
            worker_group_id,
        )
        return [int(w) for w in worker_ids]

    if expected > 1:
        raise RuntimeError(
            "gateway mode on a multi-node engine needs dist_init_addr so the "
            "non-leader nodes can find every gateway instance of their engine"
        )
    instances = await client.wait_for_instances()
    if len(instances) == 1:
        worker_id = int(instances[0])
        logging.info(
            "Using SGLang leader worker_id=%s for non-leader publishing",
            worker_id,
        )
        return [worker_id]

    logging.warning(
        "Expected exactly one SGLang leader endpoint instance for a non-leader "
        "node, got %d; skipping non-leader publishing",
        len(instances),
    )
    return []


def format_zmq_endpoint(endpoint_template: str, ip_address: str) -> str:
    """Format ZMQ endpoint by replacing wildcard with IP address.

    Properly handles IPv6 addresses using SGLang's NetworkAddress utility.

    Args:
        endpoint_template: ZMQ endpoint template with wildcard (e.g., "tcp://*:5557")
        ip_address: IP address to use (can be IPv4 or IPv6)

    Returns:
        Formatted ZMQ endpoint string

    Example:
        >>> format_zmq_endpoint("tcp://*:5557", "192.168.1.1")
        'tcp://192.168.1.1:5557'
        >>> format_zmq_endpoint("tcp://*:5557", "2a02:6b8:c46:2b4:0:74c1:75b0:0")
        'tcp://[2a02:6b8:c46:2b4:0:74c1:75b0:0]:5557'
    """
    parsed = urlparse(endpoint_template)
    if parsed.scheme != "tcp" or parsed.port is None:
        raise ValueError(
            f"Expected tcp://host:port endpoint, got {endpoint_template!r}"
        )
    return NetworkAddress(ip_address, parsed.port).to_tcp()


_WILDCARD_HOSTS = {"*", "0.0.0.0", "::"}


def kv_event_connect_ip(endpoint: str) -> str:
    """Return the address the local subscriber uses to reach SGLang's KV event publisher.

    SGLang binds a wildcard endpoint without ZMQ_IPV6, so it listens on IPv4 only.
    Loopback reaches that listener on every host, including IPv6-only hosts where the
    host's own address is IPv6.
    """
    if urlparse(endpoint).hostname in _WILDCARD_HOSTS:
        return "127.0.0.1"
    return get_local_ip_auto()


# Note: We use SGLang's ZmqEventPublisher.offset_endpoint_port() directly
# to ensure perfect alignment between publisher (SGLang) and subscriber (dynamo).
# This is the same pattern used by dynamo+vLLM.


def _open_metrics_sockets(
    ctx: zmq.asyncio.Context,
    metrics_ipc_name: str,
    fanout_endpoint: Optional[str],
    owner: bool,
) -> tuple[zmq.asyncio.Socket, Optional[zmq.asyncio.Socket]]:
    """The schedulers push KvMetrics to one PULL socket. Its owner (the single
    worker, or gateway child 0) re-publishes every message on ``fanout_endpoint``
    so sibling gateways can report the same usage for their own identities."""
    # SGLang's get_zmq_socket only configures PUSH/PULL/DEALER/REQ/REP/PAIR and
    # raises for PUB/SUB, so the fan-out pair is created directly.
    if owner:
        sock = get_zmq_socket(ctx, zmq.PULL, metrics_ipc_name, True)
        fanout = None
        if fanout_endpoint is not None:
            fanout = ctx.socket(zmq.PUB)
            fanout.bind(fanout_endpoint)
        return sock, fanout
    if fanout_endpoint is None:
        raise ValueError("a sibling gateway needs the metrics fan-out endpoint")
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.connect(fanout_endpoint)
    return sock, None


class DynamoSglangPublisher:
    """
    Handles SGLang kv events and metrics reception and publishing.
    """

    def __init__(
        self,
        engine: sgl.Engine,
        config: Config,
        generate_endpoint: Endpoint,
        component_gauges: LLMBackendMetrics,
        metrics_labels: Optional[List[Tuple[str, str]]] = None,
        kv_worker_id: Optional[int] = None,
    ) -> None:
        """Initialize the SGLang publisher for metrics and KV events.

        Args:
            engine: The SGLang engine instance.
            config: SGLang configuration including server args.
            generate_endpoint: The Dynamo endpoint for generation requests.
            metrics_labels: Optional list of label key-value pairs for metrics.
            component_gauges: LLM backend metrics instance (created via LLMBackendMetrics()).
            kv_worker_id: Optional worker identity for KV event attribution.
        """
        self.engine = engine
        self.server_args = config.server_args
        self.dynamo_args = config.dynamo_args
        self.generate_endpoint = generate_endpoint
        self.kv_worker_id = kv_worker_id
        self.metrics_publisher = WorkerMetricsPublisher()
        self.component_gauges = component_gauges
        # Endpoint creation is deferred to async context in setup_sgl_metrics

        # Set default values (can be overridden later if needed)
        self.dp_rank = 0

        self._running = True
        self.kv_publishers: List[KvEventPublisher] = []
        self.kv_publisher: Optional[KvEventPublisher] = None
        self.fpm_relays: list = []

        # ZMQ setup for receiving scheduler metrics (leader node only)
        # Non-leader nodes don't receive scheduler metrics via this socket - they only
        # need KV event publishing which is set up separately in init_kv_event_publish()
        node_rank = getattr(self.server_args, "node_rank", 0) or 0
        self._ctx: zmq.asyncio.Context | None = None
        self._sock: zmq.asyncio.Socket | None = None
        self._fanout: zmq.asyncio.Socket | None = None
        # Engine-level gauges (total blocks, cache usage) describe one engine; only
        # the process that consumes the schedulers' metrics publishes them, so a
        # scrape across gateway children does not count the engine N times.
        self._publishes_engine_gauges = owns_engine_metrics()
        if node_rank == 0:
            self._ctx = zmq.asyncio.Context()
            self._sock, self._fanout = _open_metrics_sockets(
                self._ctx,
                scheduler_metrics_ipc_name(self.server_args, self.engine.port_args),
                metrics_fanout_endpoint(),
                self._publishes_engine_gauges,
            )
        else:
            self._ctx = None
            self._sock = None
            logging.info(
                f"Non-leader node (node_rank={node_rank}): skipping scheduler metrics "
                "ZMQ socket setup. KV event publishing will still be configured."
            )

    async def run(self) -> None:
        """Continuously receive scheduler metrics from ZMQ socket and publish them.

        On non-leader nodes (node_rank >= 1), this is a no-op since they don't have
        a scheduler metrics socket. They only publish KV events via init_kv_event_publish().
        """
        if self._sock is None:
            # Non-leader node: no scheduler metrics to receive
            # Just wait until stopped (KV events are handled by separate publishers)
            while self._running:
                await asyncio.sleep(1)
            return

        while self._running:
            try:
                # Receive KvMetrics object from SGLang scheduler via ZMQ
                # KvMetrics class: sglang/srt/observability/scheduler_metrics_mixin.py
                kv_metrics = await self._sock.recv_pyobj()
                if self._fanout is not None:
                    await self._fanout.send_pyobj(kv_metrics)
                dp_rank = (
                    kv_metrics.data_parallel_rank
                    if kv_metrics.data_parallel_rank is not None
                    else self.dp_rank
                )
                # These token counts are per DCP rank; the physical page size
                # therefore converts them to widened logical-block counts.
                active_decode_blocks, total_blocks = kv_metrics_block_values(
                    kv_metrics, self.server_args.page_size
                )
                self.metrics_publisher.publish(
                    dp_rank, kv_used_blocks=active_decode_blocks
                )
                if self._publishes_engine_gauges:
                    dp_rank_str = str(dp_rank)
                    self.component_gauges.set_total_blocks(dp_rank_str, total_blocks)
                    self.component_gauges.set_gpu_cache_usage(
                        dp_rank_str, kv_metrics.gpu_cache_usage_perc
                    )
            except Exception:
                if self._running:
                    logging.exception(
                        "Failed to receive or publish SGLang scheduler metrics"
                    )

    def cleanup(self) -> None:
        """Clean up ZMQ resources."""
        self._running = False

        # Close ZMQ socket and context
        for sock in (self._sock, self._fanout):
            if sock is None:
                continue
            try:
                sock.close(linger=0)
            except Exception as e:
                logging.warning(f"Failed to close ZMQ socket: {e}")

        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception as e:
                logging.warning(f"Failed to terminate ZMQ context: {e}")

        # Shutdown kv publishers
        for publisher in self.kv_publishers:
            try:
                publisher.shutdown()
            except Exception as e:
                logging.warning(f"Failed to shutdown kv publisher: {e}")

        # Shutdown FPM relays
        for relay in self.fpm_relays:
            try:
                relay.shutdown()
            except Exception as e:
                logging.warning(f"Failed to shutdown FPM relay: {e}")

        logging.info("DynamoSglangPublisher cleanup complete")

    def init_engine_metrics_publish(self) -> None:
        """Publish initial dummy metrics to bootstrap the metrics endpoint."""
        logging.info("Sending dummy metrics to initialize")
        self.metrics_publisher.publish(self.dp_rank, kv_used_blocks=0)
        if self._publishes_engine_gauges:
            dp_rank_str = str(self.dp_rank)
            self.component_gauges.set_total_blocks(dp_rank_str, 0)
            self.component_gauges.set_gpu_cache_usage(dp_rank_str, 0.0)

    def init_kv_event_publish(self) -> List[KvEventPublisher]:
        """Initialize KV event publisher(s) if configured.

        Creates one subscriber per local KV-cache rank. Pure DP schedulers use
        their DP replica rank while DP-attention schedulers use their attention
        DP rank. Both publish to a unique port derived from the base endpoint.
        In multi-node DP-attention setups, each node's dynamo.sglang instance
        subscribes only to the ranks running on that node.

        Multi-node handling:
        - Each node runs dynamo.sglang alongside its local SGLang DP ranks
        - Each dynamo.sglang subscribes only to LOCAL DP ranks (same node)
        - SGLang binds locally (wildcard), Dynamo connects locally
        - NATS handles cross-node event distribution

        Returns:
            List of KvEventPublisher instances if KV event publishing is enabled,
            empty list otherwise.
        """
        if inventory_sources(self.engine):
            # The versioned state agent consumes the mixed framework/KVCR
            # stream. The legacy normalizer rejects independently owned events.
            return []
        if self.dynamo_args.use_kv_events and not publishes_kv_events(self.server_args):
            logging.info(
                "Non-leader node (node_rank=%s) shares the leader's single KV "
                "rank slice; skipping KV event publishing so the router sees "
                "exactly one source per (worker_id, dp_rank).",
                getattr(self.server_args, "node_rank", 0) or 0,
            )
        elif self.dynamo_args.use_kv_events:
            kv_events = json.loads(self.server_args.kv_events_config)
            base_ep = kv_events.get("endpoint")
            if not base_ep:
                raise ValueError(
                    "sglang kv_events_config is set but missing 'endpoint'"
                )
            connect_ip = kv_event_connect_ip(base_ep)
            # Event tokens carry SGLang's own multimodal pad values on builds
            # with sgl-project/sglang#43043; the normalizer excludes them.
            # Accepted caller hashes also produce wide values on non-Kimi models.
            engine_owned_mm_identity = sglang_has_wide_mm_pad_values()

            # Determine DP attention configuration
            dp_ranks = get_local_dp_rank_range(self.server_args)
            if len(dp_ranks) > 1:
                logging.info(
                    "Subscribing to local DP ranks [%d, %d)",
                    dp_ranks.start,
                    dp_ranks.stop,
                )

            for dp_rank in dp_ranks:
                # Use SGLang's offset_endpoint_port to ensure alignment with publishers
                # This is the same function SGLang schedulers use to determine their bind ports
                zmq_ep = ZmqEventPublisher.offset_endpoint_port(base_ep, dp_rank)
                if not zmq_ep:
                    logging.warning(
                        f"Skipping ZMQ subscriber for dp_rank={dp_rank}: "
                        f"offset_endpoint_port returned None for base_ep={base_ep}"
                    )
                    continue

                zmq_ep = format_zmq_endpoint(zmq_ep, connect_ip)

                logging.info(
                    f"Setting up ZMQ kv event subscriber for dp_rank={dp_rank} "
                    f"(connecting to {zmq_ep})"
                )
                publisher = KvEventPublisher(
                    endpoint=self.generate_endpoint,
                    worker_id=self.kv_worker_id,
                    kv_block_size=kv_event_block_size(self.server_args),
                    zmq_endpoint=zmq_ep,
                    zmq_topic="",
                    enable_local_indexer=self.dynamo_args.enable_local_indexer,
                    dp_rank=dp_rank,
                    kv_state_endpoint=self.dynamo_args.kv_state_endpoint,
                    engine_owned_mm_identity=engine_owned_mm_identity,
                    idempotent_stores=True,
                )
                self.kv_publishers.append(publisher)

        # Maintain backward compatibility: set kv_publisher to first publisher if any
        self.kv_publisher = self.kv_publishers[0] if self.kv_publishers else None

        return self.kv_publishers

    def init_fpm_relay(self, worker_id: Optional[str] = None) -> list:
        """Set up forward pass metrics relays for the event plane.

        Connects to the IPC endpoint published by SGLang's _FpmPublisherThread
        (exposed as server_args.forward_pass_metrics_ipc_name after engine init)
        and re-publishes to the Dynamo event plane.

        Args:
            worker_id: Identity re-stamped on every frame. A non-leader node
                passes the leader's (see ``relays_fpm_under_leader_id``).

        Returns:
            List of FpmEventRelay instances, or empty list if not enabled.
        """
        ipc_name = getattr(self.server_args, "forward_pass_metrics_ipc_name", None)
        if ipc_name is None:
            return []
        if not owns_engine_metrics():
            # Gateway child 0 relays the shared schedulers' FPM for the engine.
            return []
        if worker_id is None:
            worker_id = forward_pass_metrics_worker_id(self.generate_endpoint)

        try:
            from dynamo.llm import FpmEventRelay
        except ImportError:
            logging.warning(
                "FpmEventRelay not available (Rust bindings not built with FPM support). "
                "Forward pass metrics will not be relayed to the event plane."
            )
            return []

        # FPM uses per-scheduler IPC endpoints suffixed by dp_rank.
        # Unlike KV events (per-request, routed), every scheduler emits FPM
        # independently — subscribe to all local DP ranks.
        dp_ranks = range(*local_dp_rank_bounds(self.server_args))

        relays = []
        for dp_rank in dp_ranks:
            zmq_ep = f"{ipc_name}.{dp_rank}"
            relay = FpmEventRelay(
                endpoint=self.generate_endpoint,
                zmq_endpoint=zmq_ep,
                worker_id=worker_id,
            )
            relays.append(relay)
            logging.info(f"FPM relay for dp_rank={dp_rank} subscribing to {zmq_ep}")
        self.fpm_relays = relays
        return self.fpm_relays


def setup_prometheus_registry(
    engine: sgl.Engine, generate_endpoint: Endpoint, config: Config
) -> "CollectorRegistry":
    """Set up Prometheus registry for SGLang metrics collection.

    SGLang uses multiprocess architecture where metrics are stored in shared memory.
    MultiProcessCollector aggregates metrics from all worker processes. The Prometheus
    registry collects sglang:* metrics which are exposed via the metrics server endpoint
    (set DYN_SYSTEM_PORT to a positive value to enable, e.g., DYN_SYSTEM_PORT=8081).

    IMPORTANT: This function requires PROMETHEUS_MULTIPROC_DIR to be set, which only
    happens when SGLang is started with --enable-metrics. Callers must guard this call
    with an enable_metrics check.

    IMPORTANT: prometheus_client must be imported AFTER sgl.Engine() has called
    set_prometheus_multiproc_dir(). Importing at module level causes prometheus_client
    to initialize in single-process mode before PROMETHEUS_MULTIPROC_DIR is set,
    which breaks TokenizerMetricsCollector metrics (TTFT, ITL, e2e latency, etc.).

    Args:
        engine: The SGLang engine instance.
        generate_endpoint: The Dynamo endpoint for generation requests.
        config: SGLang configuration including dynamo_args with namespace/component/endpoint.

    Returns:
        Configured CollectorRegistry with multiprocess support.
    """
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)

    # Register callback for SGLang metrics (sglang:* prefixed, plus any extra
    # prefixes from DYN_EXTRA_METRIC_PREFIXES)
    # Auto-label injection: hierarchy labels are added automatically
    register_engine_metrics_callback(
        endpoint=generate_endpoint,
        registry=registry,
        metric_prefix_filters=["sglang:", *get_extra_metric_prefixes()],
        namespace_name=config.dynamo_args.namespace,
        component_name=config.dynamo_args.component,
        endpoint_name=config.dynamo_args.endpoint,
        model_name=engine.server_args.served_model_name,
    )

    return registry


async def setup_sgl_metrics(
    engine: sgl.Engine,
    config: Config,
    generate_endpoint: Endpoint,
    kv_worker_id: Optional[int] = None,
) -> tuple[Optional[DynamoSglangPublisher], asyncio.Task, list[tuple[str, str]]]:
    """Create publisher, initialize metrics, and start the metrics publishing loop.

    For chat/decode workers (the default), this registers SGLang's
    multiprocess ``sglang:*`` metrics, the Dynamo ``LLMBackendMetrics``
    chat-shaped gauges (KV total_blocks, gpu_cache_usage, model_load_time),
    and starts a ``DynamoSglangPublisher`` that pulls scheduler metrics
    over ZMQ and (optionally) forwards KV events / FPM stats.

    For **embedding and rerank workers**,
    the chat-shaped pipeline is **skipped entirely**: pooling engines
    have no KV cache, no prefill/decode phase, and no scheduler metrics
    worth collecting, so every metric in that pipeline would emit zeros
    forever. The function returns ``(None, <noop task>, metrics_labels)``
    so callers can keep the same ``await setup_sgl_metrics(...)`` shape
    and ``metrics_task.cancel()`` cleanup. Embedding-shaped metrics are
    registered separately by ``init_embedding.py`` via
    ``init_embedding_metrics``.

    Args:
        engine: The SGLang engine instance.
        config: SGLang configuration including server args.
        generate_endpoint: The Dynamo endpoint for generation requests.
        kv_worker_id: Optional worker identity for KV event attribution.

    Returns:
        Tuple of (publisher instance or None, asyncio task, metrics labels).
    """
    metrics_labels = [("model", engine.server_args.served_model_name)]

    if getattr(config.dynamo_args, "embedding_worker", False) or getattr(
        config.dynamo_args, "rerank_worker", False
    ):
        logging.info(
            "Pooling worker: skipping chat-shaped Prometheus + KV-event "
            "wiring (no KV cache, no prefill/decode, no scheduler metrics). "
            "Embedding-shaped metrics are registered separately."
        )

        # Hold a never-completing task so callers can ``cancel()`` + ``await``
        # it uniformly in their finally blocks, matching the chat-worker shape.
        async def _idle() -> None:
            await asyncio.Event().wait()

        task = asyncio.create_task(_idle())
        return None, task, metrics_labels

    # Register SGLang multiprocess metrics only when --enable-metrics was passed.
    # SGLang only calls set_prometheus_multiproc_dir() when enable_metrics=True,
    # so MultiProcessCollector will crash without it.
    if engine.server_args.enable_metrics:
        setup_prometheus_registry(engine, generate_endpoint, config)

    # Always register the Dynamo component metrics callback (total_blocks,
    # gpu_cache_usage, model_load_time). These use a dedicated registry that
    # doesn't need MultiProcessCollector or PROMETHEUS_MULTIPROC_DIR.
    # Import CollectorRegistry lazily to avoid importing prometheus_client
    # before set_prometheus_multiproc_dir() has been called.
    from prometheus_client import CollectorRegistry

    dynamo_component_registry = CollectorRegistry()
    register_engine_metrics_callback(
        endpoint=generate_endpoint,
        registry=dynamo_component_registry,
    )

    # Create all Dynamo component gauges using the dedicated registry
    component_gauges = LLMBackendMetrics(
        registry=dynamo_component_registry,
        model_name=engine.server_args.served_model_name,
        component_name=config.dynamo_args.component,
    )

    publisher = DynamoSglangPublisher(
        engine,
        config,
        generate_endpoint,
        component_gauges=component_gauges,
        metrics_labels=metrics_labels,
        kv_worker_id=kv_worker_id,
    )
    # Create endpoint in async context (must await before publishing)
    await publisher.metrics_publisher.create_endpoint(generate_endpoint)
    logging.debug("SGLang metrics publisher endpoint created")

    publisher.init_engine_metrics_publish()
    node_rank = getattr(config.server_args, "node_rank", 0) or 0
    # Every gateway child republishes KV events under its own worker id so the
    # router can match prefixes on any instance of the engine; scheduler metrics
    # and forward-pass metrics are consumed once, by the process that owns them.
    if node_rank <= 0 and config.dynamo_args.use_kv_events:
        publisher.init_kv_event_publish()
    # An attention-DP non-leader starts its relays in handle_non_leader_node,
    # under the leader's id.
    if not relays_fpm_under_leader_id(config.server_args):
        publisher.init_fpm_relay()

    task = asyncio.create_task(publisher.run())
    logging.info("SGLang metrics loop started")
    return publisher, task, metrics_labels


# Teardown is never abandoned, so a metrics task that ignores cancel() can hang
# shutdown. Warn on this interval so it is visible rather than silent.
_TEARDOWN_WARN_INTERVAL_S = 30.0


async def cancel_metrics_task(metrics_task: asyncio.Task) -> None:
    """Cancel the metrics task and wait for it to finish unwinding.

    ``await metrics_task`` cannot tell the task's own cancellation from the
    caller's. ``asyncio.wait`` never raises on behalf of the task it waits on,
    so any ``CancelledError`` escaping here is the caller's.
    """
    metrics_task.cancel()
    await asyncio.wait([metrics_task])
    if metrics_task.cancelled():
        logging.info("Metrics task successfully cancelled")
        return
    exc = metrics_task.exception()
    if exc is not None:
        raise exc


async def run_to_completion(coro: Coroutine[Any, Any, None]) -> bool:
    """Run ``coro`` to completion even if the calling task is cancelled.

    Returns ``True`` when cancellation targeted the caller while it waited or
    the inner task itself finished cancelled. Never raises ``CancelledError``;
    the caller decides whether and when to re-raise.
    """
    task = asyncio.ensure_future(coro)
    outer_cancelled = False
    t0 = monotonic()
    next_warn_at = _TEARDOWN_WARN_INTERVAL_S
    while not task.done():
        try:
            await asyncio.wait([task], timeout=_TEARDOWN_WARN_INTERVAL_S)
        except asyncio.CancelledError:
            # No Task.uncancel(); it is 3.11+ and requires-python is >=3.10.
            # Revisit if a caller above starts using TaskGroup or asyncio.timeout.
            outer_cancelled = True
        # Elapsed time, checked unconditionally: repeated cancellation
        # would otherwise keep resetting asyncio.wait's timer before it fires.
        elapsed = monotonic() - t0
        if not task.done() and elapsed >= next_warn_at:
            logging.warning("Worker teardown still running after %.0fs", elapsed)
            next_warn_at += _TEARDOWN_WARN_INTERVAL_S
    if task.cancelled():
        logging.error("Worker teardown was itself cancelled; cleanup is incomplete")
        return True
    exc = task.exception()
    if exc is not None:
        raise exc
    return outer_cancelled


async def finish_worker_teardown(
    metrics_task: asyncio.Task,
    cleanup: Callable[[], None],
    run_deferred_handlers: Callable[[], Awaitable[None]] | None = None,
    *,
    body_failed: bool = False,
) -> None:
    """Run worker teardown to completion, then honour any cancellation.

    When ``body_failed`` is true, caller cancellation and metrics-task failure
    do not replace the propagating body error. Cleanup and deferred-handler
    failures still propagate.
    """

    async def _teardown() -> None:
        metrics_exc: Exception | None = None
        try:
            await cancel_metrics_task(metrics_task)
        except Exception as exc:
            logging.exception("Metrics task failed during teardown; continuing")
            metrics_exc = exc
        cleanup()
        if run_deferred_handlers is not None:
            logging.info("Running deferred handlers")
            await run_deferred_handlers()
        # Surfaced only once cleanup is done, and never over a body failure.
        if metrics_exc is not None and not body_failed:
            raise metrics_exc

    outer_cancelled = await run_to_completion(_teardown())
    if outer_cancelled:
        if body_failed:
            logging.warning(
                "Worker cancelled during teardown; an earlier exception is "
                "already propagating"
            )
        else:
            raise asyncio.CancelledError


async def handle_non_leader_node(
    runtime,
    engine: sgl.Engine,
    publisher: DynamoSglangPublisher,
    metrics_task: asyncio.Task,
) -> None:
    """
    Handle non-leader node (node_rank >= 1) in multi-node deployments.

    Non-leader nodes run scheduler processes but don't handle requests directly.
    They still need:
    - KV event and forward pass metrics publishing for local DP-attention
      ranks, under the leader's worker id
    - Metrics collection from local schedulers
    - Prometheus metrics exposure

    Native SGLang starts the non-zero-rank dummy health server only after
    scheduler initialization reports ready. Dynamo disables that dummy server via
    ``SGLANG_BLOCK_NONZERO_RANK_CHILDREN=0`` so the Engine constructor can
    return; reaching this function means that same scheduler-ready barrier has
    already passed. Mark the Dynamo system health ready here to preserve the
    native rank-local readiness contract.
    """
    logging.info(
        "Non-leader node detected (node_rank=%s). "
        "Running rank-local readiness and metrics.",
        engine.server_args.node_rank,
    )

    runtime.set_health_status(True)
    try:
        relays_kv_events = publisher.dynamo_args.use_kv_events and publishes_kv_events(
            publisher.server_args
        )
        relays_fpm = (
            relays_fpm_under_leader_id(publisher.server_args)
            and getattr(publisher.server_args, "forward_pass_metrics_ipc_name", None)
            is not None
        )
        if relays_kv_events or relays_fpm:
            try:
                leader_worker_ids = await _resolve_multinode_leader_worker_ids(
                    publisher.generate_endpoint,
                    publisher.server_args,
                    effective_gateway_workers(
                        publisher.server_args, publisher.dynamo_args
                    ),
                )
            except Exception:
                if relays_kv_events:
                    raise
                # Missing metrics must not stop the node's schedulers.
                logging.exception(
                    "Forward pass metrics of this non-leader node are not relayed"
                )
                leader_worker_ids = []
            if relays_kv_events:
                for kv_worker_id in leader_worker_ids:
                    publisher.kv_worker_id = kv_worker_id
                    publisher.init_kv_event_publish()
            if relays_fpm and leader_worker_ids:
                # One leader identity: gateway mode rejects forward pass
                # metrics on a multi-node engine.
                publisher.init_fpm_relay(worker_id=str(leader_worker_ids[0]))

        await asyncio.Event().wait()
    finally:
        try:
            await finish_worker_teardown(
                metrics_task, publisher.cleanup, body_failed=True
            )
        finally:
            runtime.set_health_status(False)
