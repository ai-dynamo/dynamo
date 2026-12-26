# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import functools
import gc
import json
import logging
import os
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from dynamo.vllm.omni.args import OmniConfig

import uvloop
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.utils import HFValidationError
from prometheus_client import REGISTRY, CollectorRegistry, multiprocess
from vllm.config import VllmConfig
from vllm.distributed.kv_events import ZmqEventPublisher
from vllm.reasoning import ReasoningParserManager
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.repo_utils import any_pattern_in_repo_files
from vllm.usage.usage_lib import UsageContext
from vllm.utils.gc_utils import freeze_gc_heap
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.metrics.prometheus import setup_multiprocess_prometheus

from dynamo.common.config_dump import dump_config
from dynamo.common.configuration.groups.router_args import build_router_config
from dynamo.common.model_fetch import fetch_model, needs_local_model_path
from dynamo.common.snapshot.lifecycle import elect_and_wake
from dynamo.common.snapshot.restore_context import (
    parse_snapshot_restore_runtime_config,
    refresh_snapshot_restore_config,
)
from dynamo.common.utils.env import env_bool
from dynamo.common.utils.graceful_shutdown import install_signal_handlers
from dynamo.common.utils.prometheus import (
    EMBEDDING_CACHE_METRIC_PREFIX,
    LLMBackendMetrics,
    get_extra_metric_prefixes,
    register_engine_metrics_callback,
)
from dynamo.common.utils.runtime import create_runtime
from dynamo.common.utils.structural_tag import (
    TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY as TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
)
from dynamo.common.utils.structural_tag import (
    publish_vllm_structural_tag_backend,
    publish_vllm_structural_tag_reasoning_policy,
)
from dynamo.common.utils.topology import (
    TopologyConfig,
    apply_topology_config,
    read_topology_config,
)
from dynamo.llm import (
    KvEventPublisher,
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import Endpoint
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.vllm.kv_connector_protocols import MULTI_CONNECTOR_WRAPPERS
from dynamo.vllm.kv_hints import kvcr_host_capacity_blocks, publish_kv_hint_capabilities
from dynamo.vllm.nixl_telemetry import allow_nixl_telemetry_capture
from dynamo.vllm.worker_factory import WorkerFactory

from . import envs
from .args import Config, configure_rl_logprobs_mode, parse_args_with_model_fetch
from .backend_args import _configured_artifact_router_profile
from .cache_info import (
    DYNAMO_RECURRENT_KV_LAYOUT_KEY,
    get_configured_kv_event_block_size,
    recurrent_kv_layout,
)
from .capacity import (
    get_metrics_model_name,
    get_spec_decode_runtime_data,
    per_rank_kv_blocks,
    publish_vllm_max_logprobs,
    publish_vllm_token_budget,
)
from .constants import MX_LOAD_FORMATS
from .decision_execution import (
    publish_vllm_decision_capability,
    qualify_vllm_decision_runtime,
)
from .dp_topology import get_dp_range_for_worker
from .embedding_worker_processes import (
    EmbeddingEngineCleanupResource,
    create_shared_embedding_engine_client,
    is_embedding_process_child,
    start_embedding_parent_watchdog,
)
from .engine_generate import (
    publish_engine_generate_capability,
    publish_json_multimodal_capability,
)
from .graph_archive import ArchiveExists, archive_start
from .handlers import apply_data_parallel_runtime_config
from .headless import run_dynamo_headless
from .instrumented_scheduler import ENV_FPM_BENCHMARK_OUTPUT_PATH, ENV_FPM_WORKER_ID
from .kv_connector_protocols import (
    disable_hybrid_kv_cache_manager_for_incompatible_pd_connector,
)
from .multimodal_utils.cache_config import configure_multimodal_embedding_cache
from .multimodal_utils.media_config import create_frontend_media_config
from .multimodal_utils.models.nemotron_video_routing import (
    publish_vllm_nemotron_video_processor_contract,
)
from .multimodal_utils.models.qwen_video_routing import (
    publish_vllm_qwen_video_processor_contract,
)
from .publisher import DYNAMO_COMPONENT_REGISTRY, StatLoggerFactory
from .snapshot import apply_restore_served_model_name, prepare_snapshot_engine
from .state_agent import (
    StateAgentLifecycle,
    drop_state_agent_section,
    start_attachment_owner,
    state_agent_settings,
)

configure_dynamo_logging()
logger = logging.getLogger(__name__)
shutdown_endpoints: list = []
SPEC_DECODE_RUNTIME_KEY = "spec_decode"
LLGUIDANCE_LARK_GRAMMAR_RUNTIME_KEY = "llguidance_lark_grammar"


async def close_configured_artifact_runtime() -> None:
    from dynamo.artifacts.runtime import close_configured_artifact_runtime as close

    await close()


async def initialize_configured_artifact_runtime() -> None:
    from dynamo.artifacts.runtime import (
        initialize_configured_artifact_runtime as initialize,
    )

    await initialize()


async def _close_worker_resources(
    state_agent_lifecycle: StateAgentLifecycle,
) -> None:
    await state_agent_lifecycle.close()


def uses_modelexpress_load_format(config: Config) -> bool:
    return getattr(config.engine_args, "load_format", None) in MX_LOAD_FORMATS


def should_prefetch_model(config: Config) -> bool:
    if os.path.exists(config.model):
        return False
    return not uses_modelexpress_load_format(config)


def configure_muse_structural_tag_reasoning(
    config: Config, vllm_config: VllmConfig
) -> None:
    """Activate Muse's native grammar before the model chooses a recipient.

    Muse's engine reasoner leaves reasoning only after a tool channel opens.
    Deferring a required/named grammar until then cannot force a call. The
    Dynamo ATEM grammar includes the reasoning channel, so it owns that boundary.
    Unguided requests are unaffected by this structured-output setting.
    """
    spark = ("muse_spark_open", "muse_spark")
    # Match the frontend's effective parser selection for reasoning-only Spark.
    if config.dyn_tool_call_parser in spark or (
        config.dyn_tool_call_parser is None and config.dyn_reasoning_parser in spark
    ):
        vllm_config.structured_outputs_config.enable_in_reasoning = True


def pin_guidance_for_tekken_checkpoints(vllm_config: VllmConfig) -> None:
    """Send every structured-output request of a Tekken checkpoint to llguidance.

    dynamo.frontend constrains Mistral tool calls and replies with a lark grammar
    that only llguidance accepts. Under `auto`, vLLM sends that grammar to
    `guidance` but a regex to `xgrammar`, and an engine keeps the backend of its
    first structured-output request, so the other kind is rejected. llguidance
    serves every constraint kind for Tekken tokenizers. An explicit backend is
    left as configured.
    """
    structured_outputs_config = vllm_config.structured_outputs_config
    if structured_outputs_config.backend != "auto":
        return
    model_config = vllm_config.model_config
    if not any_pattern_in_repo_files(
        model_name_or_path=str(model_config.tokenizer),
        allow_patterns=["tekken.json"],
        revision=model_config.tokenizer_revision,
    ):
        return
    structured_outputs_config.backend = "guidance"
    logger.info(
        "Using the guidance structured-output backend for this Tekken checkpoint, "
        "so Mistral grammars and other constraints share one backend"
    )


def publish_vllm_llguidance_lark_grammar(
    runtime_config: ModelRuntimeConfig, vllm_config: VllmConfig
) -> None:
    """Tell the frontend whether every lark `guided_decoding.grammar` reaches llguidance.

    Only an explicit `guidance` backend guarantees that: `auto` picks a backend
    per request, and the engine rejects a request whose backend differs from the
    first one. `pin_guidance_for_tekken_checkpoints` selects `guidance` for the
    Tekken checkpoints whose grammars need it.
    """
    backend = vllm_config.structured_outputs_config.backend
    runtime_config.set_engine_specific(
        LLGUIDANCE_LARK_GRAMMAR_RUNTIME_KEY,
        json.dumps(backend == "guidance"),
    )


# `--dyn-reasoning-parser` names whose vLLM reasoner of the same name was
# validated end to end as the structured-output gate (response_format and
# required/named tool_choice, thinking on and off). The same name does not
# guarantee a compatible gate (e.g. vLLM's Muse reasoner only reports the end
# of reasoning once a tool channel opens), so extend this only after the same
# validation.
ENGINE_REASONING_PARSERS_FOR_STRUCTURED_OUTPUTS = frozenset({"deepseek_v41"})


def configure_engine_reasoning_parser_for_structured_outputs(
    config: Config, vllm_config: VllmConfig
) -> None:
    """Let vLLM's structured outputs wait for the end of reasoning.

    With ``--dyn-reasoning-parser`` the reasoning block is parsed in the Dynamo
    frontend, but vLLM's grammar backend only knows where reasoning ends through
    ``structured_outputs_config.reasoning_parser``. Left empty, a
    ``response_format`` / forced-tool grammar is applied from the first generated
    token: the model is made to write the JSON inside the reasoning block, the
    frontend returns it as ``reasoning_content`` and ``content`` is null.

    This also makes ``publish_vllm_structural_tag_reasoning_policy`` publish that
    the tool tag excludes reasoning, as the engine now owns the boundary.
    """
    name = config.dyn_reasoning_parser
    if not name:
        return
    structured_outputs_config = vllm_config.structured_outputs_config
    if (
        structured_outputs_config.reasoning_parser
        or structured_outputs_config.enable_in_reasoning
    ):
        return
    structural_tag = config.structural_tag
    if structural_tag and structural_tag.get("reasoning_boundary") == "structural_tag":
        return
    if name not in ENGINE_REASONING_PARSERS_FOR_STRUCTURED_OUTPUTS:
        return
    tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
    if tokenizer is None:
        return
    try:
        ReasoningParserManager.get_reasoning_parser(name)(tokenizer=tokenizer)
    except (ValueError, RuntimeError) as e:
        logger.warning(
            "Not setting the engine reasoning parser %s for structured outputs: "
            "it cannot be built for this tokenizer (%s)",
            name,
            e,
        )
        return
    structured_outputs_config.reasoning_parser = name
    logger.info(
        "Structured outputs start after reasoning: engine reasoning_parser=%s "
        "(from --dyn-reasoning-parser)",
        name,
    )


def should_register_model_ignore_weights(config: Config) -> bool:
    return uses_modelexpress_load_format(config)


def _register_model_source_path(config: Config, vllm_config: VllmConfig) -> str:
    """Pick the path passed to `register_model` for MDC construction.

    When `--model` is an object-storage URI (`s3://...`, `gs://...`, `az://...`),
    vLLM's `maybe_pull_model_tokenizer_for_runai` (vllm/config/model.py) pulls
    metadata files to a local temp dir and rewrites `vllm_config.model_config`:

      - `.model_weights = <original URI>`  (used by runai-streamer / mx plugin)
      - `.model = <local temp dir>`        (contains config.json, tokenizer, …)

    Dynamo's `register_model` would otherwise try to resolve the raw URI via
    `hub.rs` → ModelExpress, which has no S3 provider and 404s. Returning the
    local dir lets `register_model` take its `fs::exists` shortcut.

    Temporary vLLM-only workaround until `hub.rs` learns object-storage routing.
    Otherwise preserve the original source so NGC identity is independent of
    each worker's local cache directory.
    """
    if getattr(vllm_config.model_config, "model_weights", ""):
        return vllm_config.model_config.model
    return config.model


async def worker(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    config = await parse_args_with_model_fetch(argv)
    if config.artifact_router_profile is not None:
        _configured_artifact_router_profile(config.artifact_router_profile)

    embedding_process_child = is_embedding_process_child()
    if config.embedding_worker_processes > 1 and os.environ.get(
        "DYN_SNAPSHOT_CONTROL_DIR"
    ):
        raise ValueError(
            "--embedding-worker-processes greater than 1 is incompatible with "
            "checkpoint mode (DYN_SNAPSHOT_CONTROL_DIR is set)."
        )
    if embedding_process_child:
        start_embedding_parent_watchdog()
    else:
        # Internal endpoint children have identical configuration. Only the
        # owning process writes the requested dump path.
        dump_config(config.dump_config_to, config)

    # Name the model. Use either the full path (vllm and sglang do the same),
    # or the HF name (e.g. "Qwen/Qwen3-0.6B"), depending on cmd line params.
    if not config.served_model_name:
        config.served_model_name = config.engine_args.served_model_name = config.model

    configure_rl_logprobs_mode(config)

    # Download the model if necessary using Dynamo's generic model fetch path.
    # We want it on disk before we start vllm to avoid downloading from HuggingFace.
    # When vLLM uses the ModelExpress plugin, the plugin owns acquisition through
    # P2P, ModelStreamer, GDS, or vLLM's native fallback.
    #
    # For HF names we don't set `config.engine_args.model` to the local path
    # fetch_model returns, because vllm will send that name to its Ray
    # pipeline-parallel workers, which may not have the local path.
    # vllm will attempt to download the model again, but find it in the HF cache.
    # NGC metadata was resolved before constructing engine_args; fetch weights
    # after validation even with ModelExpress so its native fallback can load them.
    if needs_local_model_path(config.model):
        config.engine_args.model = await fetch_model(config.model)
    elif not embedding_process_child and should_prefetch_model(config):
        await fetch_model(config.model)

    # Keep the archive options on the factory shared by capture and serving.
    # GMS selects its weight lock inside setup_vllm_engine, before we choose
    # whether to save or load.
    setup_engine = functools.partial(
        setup_vllm_engine,
        archive_dir=config.cuda_graph_archive,
        archive_save=config.cuda_graph_archive_save,
    )

    # Capture Jobs never register a worker or start a serving runtime.
    if config.cuda_graph_archive_save:
        try:
            engine, _, _, cleanup, _ = setup_engine(config)
        except ArchiveExists:
            logger.info("CUDA graph archive already complete")
            return
        try:
            engine.shutdown()
        finally:
            if cleanup is not None:
                cleanup.cleanup()
        return

    # Snapshot mode: load engine before runtime creation so there are no
    # runtime connections when CRIU captures GPU state.
    snapshot_controller = await prepare_snapshot_engine(
        config,
        setup_engine,
    )

    snapshot_engine = None
    if snapshot_controller is not None:
        snapshot_engine = snapshot_controller.engine
        config = await refresh_snapshot_restore_config(
            config,
            lambda: parse_snapshot_restore_runtime_config(argv),
        )
        config.gms_shadow_mode = env_bool("DYN_VLLM_GMS_SHADOW_MODE")
        apply_restore_served_model_name(config)

    # HEADLESS MODE: bypass DistributedRuntime entirely.
    # Workers run vLLM only (no NATS, etcd, or dynamo endpoints).
    if config.headless:
        run_dynamo_headless(config)
        return

    if os.environ.get("DYNAMO_ARTIFACT_CONFIG"):
        await initialize_configured_artifact_runtime()

    shutdown_event = asyncio.Event()
    state_agent_lifecycle = StateAgentLifecycle()

    async def close_worker_resources() -> None:
        await _close_worker_resources(state_agent_lifecycle)

    runtime, loop = create_runtime(
        discovery_backend=config.discovery_backend,
        request_plane=config.request_plane,
        event_plane=config.event_plane,
        response_plane=config.response_plane,
    )

    if snapshot_controller is not None:
        # The flock lives on the open fd, not on any Python reference; the
        # kernel releases it when the process exits.
        await elect_and_wake(snapshot_controller.pause_controller, runtime)

    # [gluo FIXME] should be after init() below? 'shutdown_endpoints' are populated
    # there
    install_signal_handlers(
        loop,
        runtime,
        shutdown_endpoints,
        shutdown_event,
        pre_shutdown_callback=close_worker_resources,
    )

    # Use WorkerFactory to appropriate initialize worker based on config flags
    try:
        factory = WorkerFactory(
            setup_vllm_engine_fn=setup_engine,
            setup_kv_event_publisher_fn=setup_kv_event_publisher,
            setup_kv_state_attachment_owner_fn=setup_kv_state_attachment_owner,
            register_vllm_model_fn=register_vllm_model,
            setup_fpm_relay_fn=setup_fpm_relay,
            setup_metrics_collection_fn=setup_metrics_collection,
            state_agent_lifecycle=state_agent_lifecycle,
        )
        await factory.create(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            snapshot_engine=snapshot_engine,
        )
    finally:
        try:
            await close_worker_resources()
        finally:
            # Accepted generations can finalize after the pre-shutdown hook.
            if os.environ.get("DYNAMO_ARTIFACT_CONFIG"):
                await close_configured_artifact_runtime()

    logger.debug("Worker function completed, exiting...")


def setup_metrics_collection(
    config: "Config | OmniConfig", generate_endpoint: Endpoint, logger: logging.Logger
) -> None:
    """Set up metrics collection for vLLM and LMCache metrics.

    In multiprocess mode (PROMETHEUS_MULTIPROC_DIR set), metrics are stored:
      1. In-memory: Metric objects in global REGISTRY
      2. On-disk: Metric values in .db files (PROMETHEUS_MULTIPROC_DIR)

    MultiProcessCollector reads from .db files but adding it to REGISTRY can fail
    with "Duplicated timeseries" if PROMETHEUS_MULTIPROC_DIR was set before process
    started (K8s deployments) because metrics are already in REGISTRY.

    Solution: Try adding MultiProcessCollector to REGISTRY. If that fails, use
    separate registry for multiprocess collection and register callbacks to both
    registries to ensure all metrics (vllm, lmcache, dynamo_component) are collected.

    Auto-label injection:
        Hierarchy labels (dynamo_namespace, dynamo_component, dynamo_endpoint) are automatically
        injected into engine metrics to align Python metrics with Rust auto-labels.
        Additional labels can be provided via inject_labels parameter.
    """
    metrics_model_name = get_metrics_model_name(config)

    # The DynamoMultimodalEmbeddingCacheConnector (scheduler side, EngineCore
    # process) publishes its cache metrics through the multiprocess .db files.
    # Forward that family only when the connector is configured — the
    # encode-routing path exposes the same metric names in-process via
    # register_embedding_cache_metrics instead.
    engine_metric_prefixes = ["vllm:", "lmcache:"]
    ec_config = getattr(config.engine_args, "ec_transfer_config", None)
    if (
        getattr(ec_config, "ec_connector", None)
        == "DynamoMultimodalEmbeddingCacheConnector"
    ):
        engine_metric_prefixes.append(EMBEDDING_CACHE_METRIC_PREFIX)
    engine_metric_prefixes.extend(get_extra_metric_prefixes())

    if config.engine_args.disable_log_stats is False:
        # Register the dedicated dynamo_component registry callback
        # IMPORTANT: We do NOT use MultiProcessCollector for DYNAMO_COMPONENT_REGISTRY
        # because our gauges use in-memory values which work fine for single-process
        # and multi-process (each process has its own gauge with dp_rank label).
        # Using MultiProcessCollector would read from .db files which causes stale
        # values to accumulate across test runs.
        register_engine_metrics_callback(
            endpoint=generate_endpoint,
            registry=DYNAMO_COMPONENT_REGISTRY,
        )

        multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        # After CRIU restore to another node, env still has the snapshot pod's path
        # but that directory exists only on that node; create it here if missing.
        if multiproc_dir and not os.path.isdir(multiproc_dir):
            try:
                os.makedirs(multiproc_dir, exist_ok=True)
            except OSError:
                pass
        if multiproc_dir and os.path.isdir(multiproc_dir):
            try:
                # MultiProcessCollector reads metrics from .db files in PROMETHEUS_MULTIPROC_DIR
                # Adding it to REGISTRY allows collecting both in-memory and .db file metrics
                multiprocess.MultiProcessCollector(REGISTRY)
                logger.debug("Added MultiProcessCollector to global REGISTRY")
                register_engine_metrics_callback(
                    endpoint=generate_endpoint,
                    registry=REGISTRY,
                    metric_prefix_filters=engine_metric_prefixes,
                    namespace_name=config.namespace,
                    component_name=config.component,
                    endpoint_name=config.endpoint,
                    model_name=metrics_model_name,
                )
            except ValueError as e:
                # Conflict: metrics already in REGISTRY, MultiProcessCollector tries to add same metrics from .db files
                # Solution: Use separate registry that ONLY reads from .db files (no in-memory conflicts)
                logger.debug(
                    f"Could not add MultiProcessCollector to REGISTRY ({e}), using separate registry"
                )
                multiproc_registry = CollectorRegistry()
                multiprocess.MultiProcessCollector(multiproc_registry)

                # Register both registries to collect all metrics
                # Global REGISTRY has in-memory metrics (vllm)
                register_engine_metrics_callback(
                    endpoint=generate_endpoint,
                    registry=REGISTRY,
                    metric_prefix_filters=["vllm:"],
                    namespace_name=config.namespace,
                    component_name=config.component,
                    endpoint_name=config.endpoint,
                    model_name=metrics_model_name,
                )
                # Multiproc registry has .db file metrics (lmcache, possibly vllm duplicates)
                register_engine_metrics_callback(
                    endpoint=generate_endpoint,
                    registry=multiproc_registry,
                    metric_prefix_filters=engine_metric_prefixes,
                    namespace_name=config.namespace,
                    component_name=config.component,
                    endpoint_name=config.endpoint,
                    model_name=metrics_model_name,
                )
        else:
            if multiproc_dir:
                logger.warning(
                    f"PROMETHEUS_MULTIPROC_DIR={multiproc_dir} is not a valid directory, "
                    "falling back to single-process metrics"
                )
            # No multiprocess mode
            register_engine_metrics_callback(
                endpoint=generate_endpoint,
                registry=REGISTRY,
                metric_prefix_filters=engine_metric_prefixes,
                namespace_name=config.namespace,
                component_name=config.component,
                endpoint_name=config.endpoint,
                model_name=metrics_model_name,
            )


def _resolve_image_token_id(config: Config, vllm_config: VllmConfig) -> Optional[int]:
    """Routing-side image-placeholder token id for the served model.

    Resolved via the SAME Rust logic the frontend uses
    (`dynamo._core.resolve_routing_image_token_id` ->
    `mm_routing::image::resolve_routing_tokens`), returning the image placeholder id
    so the KV-event normalizer keys on the identical token the frontend
    substitutes `pad_value` over — no per-family drift between the two.

    Returns None when the bindings lack the `mm-routing` feature or the model
    family has no Rust image counter — in both cases the frontend also skips MM
    routing, so a worker-side no-op is consistent (events pass through).
    """
    try:
        from dynamo._core import resolve_routing_image_token_id
    except ImportError:
        return None

    # `model_config.model` is the user-supplied `--model` argument verbatim, so
    # for HF ids ("Qwen/Qwen3.5-0.8B") it points nowhere on disk. Resolve via
    # huggingface_hub's public cache lookup with vLLM's revision so we pick
    # the same snapshot vLLM is using; fall through to the raw path for
    # local-path users (where the lookup raises HFValidationError).
    model_dir = None
    try:
        revision = vllm_config.model_config.revision
        cfg = try_to_load_from_cache(
            repo_id=config.model, filename="config.json", revision=revision
        )
        if cfg and isinstance(cfg, str):
            model_dir = os.path.dirname(cfg)
    except (HFValidationError, OSError) as exc:
        logger.debug(
            "HF cache lookup for %s failed (%s); falling back to raw model arg",
            config.model,
            exc,
        )
    if model_dir is None:
        logger.debug(
            "Resolved model_dir via raw arg fallback: %s",
            vllm_config.model_config.model,
        )
        model_dir = vllm_config.model_config.model
    return resolve_routing_image_token_id(config.model, model_dir)


def _resolve_video_token_id(vllm_config: VllmConfig) -> Optional[int]:
    hf_config = vllm_config.model_config.hf_config
    for field in ("video_token_id", "video_token_index"):
        token_id = getattr(hf_config, field, None)
        if token_id is not None:
            return int(token_id)
    return None


def _publishes_kv_events(config: Config) -> bool:
    if not config.engine_args.enable_prefix_caching:
        return False

    if config.engine_args.kv_events_config is None:
        return False

    # Check if kv_cache_events are explicitly disabled
    if not config.engine_args.kv_events_config.enable_kv_cache_events:
        logger.info(
            "KV event publishing skipped: enable_kv_cache_events=False in kv_events_config"
        )
        return False

    return True


def _warn_if_offloaded_kv_is_invisible_to_router(vllm_config: VllmConfig) -> None:
    """Warn when an OffloadingConnector publishes CPU KV events the router cannot index.

    Without ``self_describing_kv_events``, vLLM publishes placeholder CPU events
    with no token payload, so KV routing sees only GPU-resident blocks.
    ``--kv-offloading-backend native`` builds such a connector config.
    """
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return
    connectors = [
        (kv_cfg.kv_connector, kv_cfg.kv_connector_extra_config or {}),
    ]
    if kv_cfg.kv_connector in MULTI_CONNECTOR_WRAPPERS:
        connectors.extend(
            (entry.get("kv_connector"), entry.get("kv_connector_extra_config") or {})
            for entry in (kv_cfg.kv_connector_extra_config or {}).get("connectors", [])
            if isinstance(entry, dict)
        )
    if any(
        name == "OffloadingConnector"
        and extra.get("self_describing_kv_events") is not True
        for name, extra in connectors
    ):
        logger.warning(
            "OffloadingConnector is publishing CPU KV events without "
            '"self_describing_kv_events": true, so the KV router cannot see '
            "CPU-offloaded blocks and routes on GPU-resident KV only. Set it in "
            "kv_connector_extra_config of --kv-transfer-config "
            "(--kv-offloading-backend native does not set it)."
        )


def publish_recurrent_kv_layout(
    runtime_config: ModelRuntimeConfig, vllm_config: VllmConfig
) -> None:
    """Advertise the recurrent layout the KV event publisher was set up with.

    Only ``setup_kv_event_publisher`` records one, so a worker that sets up no
    KV event publisher is not advertised as hybrid.
    """
    layout = (vllm_config.additional_config or {}).get(DYNAMO_RECURRENT_KV_LAYOUT_KEY)
    if isinstance(layout, dict):
        runtime_config.set_engine_specific(
            "kv_cache_group_layout_v1", json.dumps(layout)
        )


def setup_kv_event_publisher(
    config: Config,
    generate_endpoint: Endpoint,
    vllm_config: VllmConfig,
) -> Optional[list[KvEventPublisher]]:
    """
    list[KvEventPublisher] | None
    Set up KV event publishers for prefix caching if enabled.
    Creates one publisher per dp_rank since each dp_rank publishes to a different port.
    Args:
        config: Worker configuration
        generate_endpoint: Endpoint for worker ID
        vllm_config: vLLM configuration

    Returns:
        List of KvEventPublisher instances (one per dp_rank) if prefix caching is enabled, None otherwise.
    """
    recurrent_layout = recurrent_kv_layout(
        vllm_config, enabled=env_bool("DYN_VLLM_RECURRENT_KV_EVENTS")
    )
    if not _publishes_kv_events(config):
        if recurrent_layout is not None:
            raise ValueError(
                "DYN_VLLM_RECURRENT_KV_EVENTS requires KV cache events: pass "
                "--kv-events-config with enable_kv_cache_events=true"
            )
        return None
    _warn_if_offloaded_kv_is_invisible_to_router(vllm_config)

    # Get DP rank range managed by this worker to create publishers for corresponding dp_ranks,
    # all served workers should cover all ranks.
    dp_start, dp_size = get_dp_range_for_worker(vllm_config)
    kv_publishers = []
    kv_event_block_size = get_configured_kv_event_block_size(vllm_config)
    # Placeholder token ids the frontend substitutes pad_value over. Pass them
    # to the KV publisher so the router-side normalizer rewrites image and
    # video runs in vLLM BlockStored events to the same canonical scheme.
    # Missing ids leave their modality unchanged.
    image_token_id = _resolve_image_token_id(config, vllm_config)
    video_token_id = _resolve_video_token_id(vllm_config)

    for dp_rank in range(dp_start, dp_start + dp_size):
        # Each dp_rank publishes to a different port
        zmq_endpoint = ZmqEventPublisher.offset_endpoint_port(
            config.engine_args.kv_events_config.endpoint,
            data_parallel_rank=dp_rank,
        ).replace("*", "127.0.0.1")
        logger.info(
            f"KV event publisher for dp_rank={dp_rank} subscribing to vLLM at {zmq_endpoint}"
        )

        kv_publisher = KvEventPublisher(
            endpoint=generate_endpoint,
            kv_block_size=kv_event_block_size,
            zmq_endpoint=zmq_endpoint,
            zmq_topic="",
            enable_local_indexer=config.enable_local_indexer,
            dp_rank=dp_rank,
            image_token_id=image_token_id,
            kv_state_endpoint=config.kv_state_endpoint,
            video_token_id=video_token_id,
            recurrent_groups=(
                recurrent_layout.recurrent_groups
                if recurrent_layout is not None
                else None
            ),
            # Events whose lookahead differs from the registered one are
            # dropped, because the router cannot match them.
            hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        )
        kv_publishers.append(kv_publisher)

        logger.info(
            f"Worker reading KV events for dp_rank={dp_rank} from {zmq_endpoint}"
        )

    if recurrent_layout is not None and kv_publishers:
        # Registration advertises the layout from here, so only a worker whose
        # KV event publishers were all constructed is advertised as hybrid. A
        # publisher that fails later leaves the worker advertised with no
        # events: it then gets no checkpoint credit, the safe side.
        metadata = recurrent_layout.runtime_metadata()
        vllm_config.additional_config[DYNAMO_RECURRENT_KV_LAYOUT_KEY] = metadata

    return kv_publishers if kv_publishers else None


@functools.cache
def _worker_topology_config() -> TopologyConfig:
    """Read this worker's topology once.

    The KV state-agent attachment and every model registration then publish the
    same island, and a later read cannot wait on or exit for a changed file.
    """
    return read_topology_config()


async def setup_kv_state_attachment_owner(
    config: Config,
    generate_endpoint: Endpoint,
    vllm_config: VllmConfig,
):
    owner = await start_attachment_owner(
        config,
        generate_endpoint,
        vllm_config,
        _resolve_image_token_id(config, vllm_config),
        topology_domains=_worker_topology_config().topology_domains,
    )
    if owner is not None:
        _warn_if_offloaded_kv_is_invisible_to_router(vllm_config)
    return owner


def setup_fpm_relay(
    config: Config,
    generate_endpoint: Endpoint,
    vllm_config: VllmConfig,
) -> Optional[list]:
    """
    Set up forward pass metrics relays for the event plane.

    Subscribe to the worker's EngineCore ZMQ sockets. Numbered passes can
    be sampled across the ranks before publication to the event plane.

    Returns:
        List of FpmEventRelay instances, or None if FPM is not enabled.
    """
    if not (envs.is_set("DYN_FORWARDPASS_METRIC_PORT") or config.fpm_trace):
        return None

    try:
        from dynamo.llm import FpmEventRelay
    except ImportError:
        logger.warning(
            "FpmEventRelay not available (Rust bindings not built with FPM support). "
            "Forward pass metrics will not be relayed to the event plane."
        )
        return None

    dp_start, dp_size = get_dp_range_for_worker(vllm_config)
    base_port = envs.DYN_FORWARDPASS_METRIC_PORT
    sockets = [
        f"tcp://127.0.0.1:{base_port + rank}"
        for rank in range(dp_start, dp_start + dp_size)
    ]
    if not sockets:
        return None
    return [FpmEventRelay.for_ranks(generate_endpoint, dp_start, sockets)]


def setup_vllm_engine(
    config: Config,
    stat_logger: Optional[StatLoggerFactory] = None,
    fpm_worker_id: Optional[str] = None,
    *,
    archive_dir: str | None = None,
    archive_save: bool = False,
) -> tuple[AsyncLLM, VllmConfig, Any, Any, Optional[LLMBackendMetrics]]:
    # vLLM v0.11.0 bug: vllm/v1.metrics/prometheus.py:79 passes TemporaryDirectory object
    # instead of .name string, causing false error on exit. Set PROMETHEUS_MULTIPROC_DIR
    # ourselves to avoid this and handle cleanup properly.
    prometheus_temp_dir = None
    existing_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if existing_dir and not os.path.isdir(existing_dir):
        logger.warning(
            f"PROMETHEUS_MULTIPROC_DIR={existing_dir} does not exist, recreating"
        )
        os.makedirs(existing_dir, exist_ok=True)
    if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
        prometheus_temp_dir = tempfile.TemporaryDirectory(prefix="vllm_prometheus_")
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = prometheus_temp_dir.name
        logger.debug(
            f"Created PROMETHEUS_MULTIPROC_DIR at: {os.environ['PROMETHEUS_MULTIPROC_DIR']}"
        )

    setup_multiprocess_prometheus()  # call vLLM's library's function to setup multiprocess prometheus
    logger.debug(
        f"Prometheus multiproc dir set to: {os.environ.get('PROMETHEUS_MULTIPROC_DIR')}"
    )

    # Construct Prometheus gauges AFTER setup_multiprocess_prometheus() so Gauge objects
    # see the correct ValueClass (multiprocess vs in-memory).
    #
    # Embedding workers (pooling engines) have no KV cache, no scheduler
    # gauges, and no model_load_time hook -- registering the chat-shaped
    # LLMBackendMetrics on them publishes zeros forever. Skip the
    # construction entirely on that path so /metrics stays clean.
    embedding_worker = stat_logger is not None and stat_logger.embedding_worker
    component_gauges: Optional[LLMBackendMetrics] = None
    if not embedding_worker:
        component_gauges = LLMBackendMetrics(
            registry=DYNAMO_COMPONENT_REGISTRY,
            model_name=config.served_model_name or "",
            component_name=config.component or "",
        )

        # If a StatLoggerFactory was provided, give it the gauges so the loggers
        # it creates can publish Prometheus metrics.
        if stat_logger is not None:
            stat_logger.component_gauges = component_gauges

    os.environ["VLLM_NO_USAGE_STATS"] = "1"  # Avoid internal HTTP requests
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    # Before EngineCore spawns: a false NIXL_TELEMETRY_ENABLE vetoes capture.
    allow_nixl_telemetry_capture()

    engine_args = config.engine_args

    if engine_args.enable_lora:
        if "VLLM_ALLOW_RUNTIME_LORA_UPDATING" not in os.environ:
            os.environ["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        if "VLLM_LORA_MODULES_LOADING_TIMEOUT" not in os.environ:
            os.environ["VLLM_LORA_MODULES_LOADING_TIMEOUT"] = "600"

    if engine_args.load_format == "gms":
        engine_args.worker_cls = "gpu_memory_service.integrations.vllm.worker.GMSWorker"

        if config.gms_shadow_mode:
            from gpu_memory_service.integrations.vllm.utils import (
                configure_gms_lock_mode,
                configure_mx_ports,
            )

            os.environ["DYN_GMS_SCRATCH_KV_ENABLED"] = "1"
            logger.info(
                "[GMS] Failover enabled: will use scratch KV for initialization until engine is primary"
            )
            # ENGINE_ID=0 writes weights, all others import (RO).
            # Prevents deadlock during TP>1 failover.
            configure_gms_lock_mode(engine_args)
            configure_mx_ports(engine_args)

    # Must happen before create_engine_config() so vLLM sees ec_transfer_config.
    configure_multimodal_embedding_cache(
        engine_args,
        route_to_encoder=config.route_to_encoder,
        capacity_gb=config.multimodal_embedding_cache_capacity_gb,
        namespace=config.namespace,
        component=config.component,
        model_name=get_metrics_model_name(config),
    )

    # Plan after GMS chooses its lock and before vLLM resolves compilation.
    engine_client = None
    try:
        with archive_start(
            engine_args,
            archive_dir,
            save=archive_save,
            shadow=config.gms_shadow_mode,
        ):
            (
                engine_client,
                vllm_config,
                default_sampling_params,
                embedding_process_group,
                load_time,
            ) = _start_configured_engine(config, stat_logger, fpm_worker_id)
    except BaseException:
        # Publication can fail after a capture Job starts its engine.
        if engine_client is not None:
            engine_client.shutdown()
        raise

    # Record model load time. ``component_gauges`` is None on the
    # embedding-worker path -- pooling engines have no chat-shaped gauges
    # registered, so model_load_time has no collector to publish to.
    # Skip rather than fabricating a zero-valued sample.
    if component_gauges is not None:
        component_gauges.set_model_load_time(load_time)

    logger.info(f"worker for {config.served_model_name} has been initialized")

    embedding_cleanup_resource: EmbeddingEngineCleanupResource | None = None
    if embedding_process_group is not None:
        embedding_cleanup_resource = EmbeddingEngineCleanupResource(
            embedding_process_group,
            prometheus_temp_dir,
        )
    engine_cleanup_resource = (
        embedding_cleanup_resource
        if embedding_cleanup_resource is not None
        else prometheus_temp_dir
    )

    # The shared embedding EngineCore is already running at this point, so make
    # startup failure transactional and do not leave child endpoints behind.
    try:
        runtime_values = get_engine_cache_info(engine_client)
    except BaseException:
        if embedding_cleanup_resource is not None:
            try:
                engine_client.shutdown()
            except Exception:
                logger.exception(
                    "Failed to shut down parent embedding client after startup error"
                )
            try:
                embedding_cleanup_resource.cleanup()
            except Exception:
                logger.exception(
                    "Failed to clean up shared embedding EngineCore after startup error"
                )
        raise
    vllm_config.cache_config.block_size = runtime_values["block_size"]

    return (
        engine_client,
        vllm_config,
        default_sampling_params,
        engine_cleanup_resource,
        component_gauges,
    )


def _start_configured_engine(
    config: Config,
    stat_logger: Optional[StatLoggerFactory],
    fpm_worker_id: Optional[str],
) -> tuple[AsyncLLM, VllmConfig, Any, Any, float]:
    engine_args = config.engine_args
    # Taken from build_async_engine_client_from_engine_args()
    usage_context = UsageContext.OPENAI_API_SERVER
    vllm_config = engine_args.create_engine_config(usage_context=usage_context)
    drop_state_agent_section(vllm_config)
    configure_muse_structural_tag_reasoning(config, vllm_config)
    pin_guidance_for_tekken_checkpoints(vllm_config)
    configure_engine_reasoning_parser_for_structured_outputs(config, vllm_config)
    disable_hybrid_kv_cache_manager_for_incompatible_pd_connector(vllm_config)
    default_sampling_params = vllm_config.model_config.get_diff_sampling_param()

    # Pass runtime-only worker identity to InstrumentedScheduler via the
    # environment so it does not perturb vLLM's config hash.
    if fpm_worker_id is not None:
        os.environ[ENV_FPM_WORKER_ID] = fpm_worker_id

    # Pass benchmark config to InstrumentedScheduler via additional_config.
    if hasattr(config, "_benchmark_additional_config"):
        # Dense DP ranks are independent vLLM engines and cannot synchronize a
        # multi-rank self-benchmark. Reject before AsyncLLM starts those engines.
        if (
            vllm_config.parallel_config.data_parallel_size > 1
            and not vllm_config.model_config.is_moe
        ):
            raise ValueError(
                "--benchmark-mode cannot be combined with --data-parallel-size "
                f"{vllm_config.parallel_config.data_parallel_size} on a dense "
                "(non-MoE) model. The attention-DP self-benchmark requires an MoE "
                "model because vLLM runs dense data-parallel ranks as independent "
                "engines. Use --data-parallel-size 1 or benchmark an MoE model."
            )
        bench = config._benchmark_additional_config
        if fpm_worker_id and bench["output_path"] == "/tmp/benchmark_results.json":
            short_id = fpm_worker_id[-8:]
            os.environ[
                ENV_FPM_BENCHMARK_OUTPUT_PATH
            ] = f"/tmp/benchmark_results_{short_id}.json"
        vllm_config.additional_config["benchmark"] = bench
        logger.info("Benchmark config injected into additional_config")

    factory = []
    if stat_logger:
        factory.append(stat_logger)

    qualify_vllm_decision_runtime(vllm_config, config)

    # Time engine initialization
    start_time = time.time()
    embedding_process_group = None
    if config.embedding_worker and config.embedding_worker_processes > 1:
        (
            engine_client,
            vllm_config,
            embedding_process_group,
        ) = create_shared_embedding_engine_client(
            vllm_config=vllm_config,
            process_count=config.embedding_worker_processes,
            usage_context=usage_context,
            stat_loggers=factory,
            enable_log_requests=engine_args.enable_log_requests,
            disable_log_stats=engine_args.disable_log_stats,
        )
    else:
        engine_client = AsyncLLM.from_vllm_config(
            vllm_config=vllm_config,
            usage_context=usage_context,
            stat_loggers=factory,
            enable_log_requests=engine_args.enable_log_requests,
            disable_log_stats=engine_args.disable_log_stats,
        )
    return (
        engine_client,
        vllm_config,
        default_sampling_params,
        embedding_process_group,
        time.time() - start_time,
    )


_gc_frozen_after_init = False


def maybe_freeze_gc_after_init(enabled: bool) -> None:
    """Freeze this process's GC heap once, before the model is registered.

    vLLM calls ``freeze_gc_heap()`` in EngineCore, each GPU worker and its own
    API server. Dynamo replaces the API server with this process, which holds
    the engine client, tokenizer and config (~1M tracked objects), so without
    a freeze every gen2 collection re-walks them on the request loop. Runs at
    most once per process: the collect blocks, and the frontend only routes
    here after ``register_model`` returns.
    """
    global _gc_frozen_after_init
    if not enabled or _gc_frozen_after_init:
        return
    start = time.perf_counter()
    freeze_gc_heap()
    _gc_frozen_after_init = True
    logger.info(
        "Froze %d GC-tracked objects in the worker process after init (%.0f ms)",
        gc.get_freeze_count(),
        (time.perf_counter() - start) * 1000,
    )


async def register_vllm_model(
    model_input: ModelInput,
    model_type: ModelType,
    generate_endpoint: Endpoint,
    config: Config,
    engine_client: AsyncLLM,
    vllm_config: VllmConfig,
    worker_type: WorkerType,
    needs: list[list[WorkerType]] | None = None,
) -> None:
    """
    Helper function to register a vLLM model with runtime configuration.

    Args:
        model_input: Input type for the model (e.g., ModelInput.Tokens)
        model_type: OpenAI surface this card exposes (e.g., ModelType.Chat).
            Prefill workers have no OpenAI surface — their role is carried by
            `worker_type=WorkerType.Prefill` — but pass the legacy
            `ModelType.Prefill` marker bit (not a surface) so an old frontend
            still detects them during the cross-version rollout.
        generate_endpoint: Endpoint to register
        config: Configuration object
        engine_client: vLLM engine client
        vllm_config: vLLM configuration
        worker_type: The disaggregation role this worker plays
            (Prefill / Decode / Encode / Aggregated). Required by the
            frontend's model-serving-readiness check.
        needs: Peer worker types required to serve traffic, in DNF form
            (list of alternative AND-sets).
    """
    runtime_config = ModelRuntimeConfig()
    publish_recurrent_kv_layout(runtime_config, vllm_config)
    max_gpu_lora_count = _base_model_lora_capacity(config, model_type)
    if max_gpu_lora_count is not None:
        # Lazy engine reload requires a locally registered adapter path.
        runtime_config.set_engine_specific("lora_requires_registration", "true")
    publish_json_multimodal_capability(
        runtime_config, model_input, worker_type, config.enable_multimodal
    )
    publish_vllm_structural_tag_reasoning_policy(runtime_config, vllm_config)
    publish_vllm_llguidance_lark_grammar(runtime_config, vllm_config)
    publish_vllm_structural_tag_backend(runtime_config, vllm_config)
    publish_vllm_qwen_video_processor_contract(runtime_config, vllm_config)
    publish_vllm_nemotron_video_processor_contract(runtime_config, vllm_config)
    dp_range = get_dp_range_for_worker(vllm_config)
    state_agent_enabled = state_agent_settings(config) is not None
    apply_data_parallel_runtime_config(runtime_config, dp_range)
    publish_kv_hint_capabilities(
        runtime_config,
        config.engine_args,
        worker_type,
        dp_range,
        publish_source_endpoints=not state_agent_enabled,
    )
    runtime_config.context_length = vllm_config.model_config.max_model_len
    tower_connector_lora_enabled = bool(
        vllm_config.lora_config
        and getattr(vllm_config.lora_config, "enable_tower_connector_lora", False)
    )
    native_generate_supported = publish_engine_generate_capability(
        runtime_config,
        model_input,
        model_type,
        worker_type,
        tower_connector_lora_enabled,
    )
    if native_generate_supported:
        logging.info("Published vLLM engine-native generate capability")
    publish_vllm_decision_capability(
        runtime_config,
        model_input,
        worker_type,
        config,
        native_generate_supported=native_generate_supported,
        needs=needs,
    )
    if model_type != ModelType.Embedding:
        publish_vllm_token_budget(
            runtime_config, vllm_config.model_config.max_model_len
        )
        publish_vllm_max_logprobs(runtime_config, vllm_config.model_config)

    # Get runtime configuration from vLLM engine
    logging.info(
        f"Getting engine runtime configuration metadata from vLLM engine for {model_type}..."
    )
    runtime_values = get_engine_cache_info(engine_client)
    num_gpu_blocks = runtime_values["num_gpu_blocks"]
    # Get data_parallel_size from vllm_config (defaults to 1)
    if num_gpu_blocks is None:
        # TODO(upstream-vllm): remove this workaround once vLLM propagates
        # num_gpu_blocks from Ray DP workers back to the main-process vllm_config.
        # With Ray-based data-parallel backend, num_gpu_blocks is computed inside
        # Ray worker processes and is never written back to the main-process
        # vllm_config.  Use 0 as a sentinel so the Rust runtime can still register
        # the model; KV-cache capacity metrics will be unavailable in this mode.
        logging.warning(
            "num_gpu_blocks is None (expected when using --data-parallel-backend ray). "
            "Setting total_kv_blocks=0 for model registration."
        )
        num_gpu_blocks = 0
    runtime_config.total_kv_blocks = per_rank_kv_blocks(num_gpu_blocks, dp_range[1])
    runtime_config.cache_owner_capacity_blocks = kvcr_host_capacity_blocks(
        config.engine_args,
        runtime_values["block_size"],
        runtime_values["kv_event_block_size"],
    )
    runtime_config.max_num_seqs = runtime_values["max_num_seqs"]
    runtime_config.max_num_batched_tokens = runtime_values["max_num_batched_tokens"]
    runtime_config.enable_local_indexer = config.enable_local_indexer
    runtime_config.kv_event_publishing_enabled = config.use_kv_events
    runtime_config.kv_state_endpoint = config.kv_state_endpoint
    if state_agent_enabled:
        runtime_config.kv_event_source_mode = "state_agent_v2"

    # Add tool/reasoning parsers for decode/aggregated workers. Prefill
    # workers have no OpenAI surface and don't run a parser — key off
    # `worker_type` to skip them.
    if worker_type != WorkerType.Prefill:
        runtime_config.tool_call_parser = config.dyn_tool_call_parser
        runtime_config.reasoning_parser = config.dyn_reasoning_parser
        if config.dyn_default_thinking_mode is not None:
            runtime_config.set_engine_specific(
                "default_thinking_mode",
                json.dumps(config.dyn_default_thinking_mode),
            )
    runtime_config.exclude_tools_when_tool_choice_none = (
        config.exclude_tools_when_tool_choice_none
    )
    runtime_config.set_structural_tag(config.structural_tag)

    # Propagate stream_interval so the frontend can respect --stream-interval.
    # set_engine_specific requires a JSON-encoded string (the Rust binding
    # parses it with serde_json::from_str); str(int) happens to be valid JSON.
    stream_interval = getattr(config.engine_args, "stream_interval", None)
    if stream_interval is not None:
        runtime_config.set_engine_specific("stream_interval", str(stream_interval))

    spec_decode = get_spec_decode_runtime_data(config, vllm_config)
    if spec_decode is not None:
        runtime_config.set_engine_specific(
            SPEC_DECODE_RUNTIME_KEY, json.dumps(spec_decode)
        )
        logging.info("Published vLLM spec decode runtime metadata: %s", spec_decode)

    runtime_config.hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens

    # Set topology and KV transfer policy for topology-aware routing
    apply_topology_config(runtime_config, _worker_topology_config())

    # Configure frontend media decoding and transfer via NIXL RDMA.
    media_decoder, media_fetcher = create_frontend_media_config(
        config.frontend_decoding
    )

    maybe_freeze_gc_after_init(config.freeze_gc_after_init)

    await register_model(
        model_input,
        model_type,
        generate_endpoint,
        _register_model_source_path(config, vllm_config),
        config.served_model_name,
        kv_cache_block_size=runtime_values["kv_event_block_size"],
        runtime_config=runtime_config,
        custom_template_path=config.custom_jinja_template,
        media_decoder=media_decoder,
        media_fetcher=media_fetcher,
        worker_type=worker_type,
        needs=needs,
        # Advertise this worker set's own routing strategy when --router-mode is
        # set; None inherits the frontend's global config. Combined with
        # worker_type, this is what lets a disaggregated deployment route to its
        # prefill and decode tiers differently.
        router_config=build_router_config(config.router_advertisement),
        ignore_weights=should_register_model_ignore_weights(config),
        model_aliases=config.served_model_aliases or None,
        # Advertise LoRA capacity on the BASE card so the frontend can place the first
        # adapter onto an idle worker. Decode, aggregated, and prefill workers all serve
        # lifecycle registration; embeddings and classify still do not.
        max_gpu_lora_count=max_gpu_lora_count,
    )


def _base_model_lora_capacity(config: Config, model_type: ModelType) -> int | None:
    if not getattr(config.engine_args, "enable_lora", False):
        return None
    # Pooling-family workers (embedding, classify|pooling) do not serve the
    # LoRA load endpoints, so they must not advertise adapter capacity. Use
    # capability checks, not identity: the classify worker registers the
    # combined ModelType.Classify | ModelType.Pooling bits.
    if (
        model_type.supports_embedding()
        or model_type.supports_classify()
        or model_type.supports_pooling()
    ):
        return None
    return config.engine_args.max_loras


def get_engine_cache_info(engine: AsyncLLM) -> dict[str, Any]:
    """Return vLLM cache and scheduler limits used for model registration."""

    try:
        # Get values directly from vllm_config instead of collective_rpc
        kv_event_block_size = get_configured_kv_event_block_size(engine.vllm_config)
        cache_values = {
            "num_gpu_blocks": engine.vllm_config.cache_config.num_gpu_blocks,
            "block_size": engine.vllm_config.cache_config.block_size,
            "kv_event_block_size": kv_event_block_size,
        }

        scheduler_config = engine.vllm_config.scheduler_config
        batched_tokens = scheduler_config.max_num_batched_tokens
        # Older vLLM versions may not expose a separate scheduling limit.
        scheduled_tokens = getattr(scheduler_config, "max_num_scheduled_tokens", None)
        scheduler_values = {
            "max_num_seqs": scheduler_config.max_num_seqs,
            "max_num_batched_tokens": (
                batched_tokens
                if scheduled_tokens is None
                else min(batched_tokens, scheduled_tokens)
            ),
        }

        logging.debug(f"Cache config values: {cache_values}")
        logging.debug(f"Scheduler config values: {scheduler_values}")
        return {
            "num_gpu_blocks": cache_values["num_gpu_blocks"],
            "block_size": cache_values["block_size"],
            "kv_event_block_size": cache_values["kv_event_block_size"],
            "max_num_seqs": scheduler_values["max_num_seqs"],
            "max_num_batched_tokens": scheduler_values["max_num_batched_tokens"],
        }
    except Exception as e:
        logging.error(f"Failed to get configuration values from vLLM config: {e}")
        raise


def main() -> None:
    uvloop.run(worker())


if __name__ == "__main__":
    main()
