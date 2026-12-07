#  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

# Usage: `python -m dynamo.frontend [args]`
#
# Start a frontend node. This runs:
# - OpenAI HTTP server.
# - Auto-discovery: Watches etcd for engine/worker registration (via `register_model`).
# - Pre-processor: Prompt templating and tokenization.
# - Router, defaulting to round-robin. Use --router-mode to switch
#   (round-robin, random, kv, direct, least-loaded, device-aware-weighted).
#
# Pass `--interactive` or `-i` for text chat instead of HTTP server.
#
# For TLS:
# - python -m dynamo.frontend --http-port 8443 --tls-cert-path cert.pem --tls-key-path key.pem
#

import argparse
import asyncio
import importlib.metadata
import logging
import os
import signal
import sys
from argparse import Namespace
from typing import TYPE_CHECKING, Any, Callable, Optional

import uvloop

from dynamo._core import get_reasoning_parser_names, get_tool_parser_names
from dynamo.common.config_dump import dump_config
from dynamo.common.configuration.groups.router_args import build_router_config
from dynamo.common.configuration.utils import add_argument
from dynamo.llm import (
    AisPerfConfig,
    EngineType,
    EntrypointArgs,
    FrontendRoute,
    make_engine,
    run_input,
)
from dynamo.runtime import DistributedRuntime
from dynamo.runtime.logging import configure_dynamo_logging

from .cpu_affinity import warn_if_frontend_cpu_affinity_spans_numa_nodes
from .frontend_args import BUILTIN_CHAT_PROCESSORS, FrontendArgGroup, FrontendConfig

if TYPE_CHECKING:
    from .vllm_processor import EngineFactory

configure_dynamo_logging()
logger = logging.getLogger(__name__)

MIN_INITIAL_WORKERS_ENV = "DYN_ROUTER_MIN_INITIAL_WORKERS"
SESSION_AFFINITY_MAX_ENTRIES_ENV = "DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES"
FRONTEND_ROUTE_ENTRYPOINT_GROUP = "dynamo.frontend.routes"
CHAT_PROCESSOR_ENTRYPOINT_GROUP = "dynamo.frontend.chat_processors"

# The frontend's TCP listener can exhaust the default soft RLIMIT_NOFILE (1024 on
# most distros) under high concurrency (see the accept() loop in
# lib/runtime/src/pipeline/network/tcp/server.rs), causing accept() to fail with
# EMFILE. At startup we raise the soft limit toward FRONTEND_FD_LIMIT_TARGET,
# overridable per-deployment via DYN_FRONTEND_FD_LIMIT_TARGET. A non-positive or
# non-integer value disables the raise, so operators can opt out.
FRONTEND_FD_LIMIT_ENV = "DYN_FRONTEND_FD_LIMIT_TARGET"
FRONTEND_FD_LIMIT_TARGET = 8192


def _raise_fd_limit(target: Optional[int] = None) -> None:
    """Best-effort: raise the process's soft RLIMIT_NOFILE toward `target`
    (default: the DYN_FRONTEND_FD_LIMIT_TARGET env var, else FRONTEND_FD_LIMIT_TARGET),
    bounded by the hard limit. A target <= 0 (or a non-integer env value) disables
    it; also a no-op if already sufficient, if the Unix-only `resource` module is
    unavailable (e.g. Windows), or if the raise is denied."""
    if target is None:
        raw = os.getenv(FRONTEND_FD_LIMIT_ENV, str(FRONTEND_FD_LIMIT_TARGET))
        try:
            target = int(raw)
        except ValueError:
            target = 0
    if target <= 0:
        return
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft == resource.RLIM_INFINITY:
            return  # already unlimited; a finite target would only reduce it
        new_soft = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            logger.info(
                f"Raised RLIMIT_NOFILE soft limit {soft} -> {new_soft} (hard={hard})"
            )
    except Exception:
        # Best-effort hardening; ignore failures (Windows lacks `resource`, or
        # setrlimit may be denied in a restricted environment).
        # logger.debug("Could not raise RLIMIT_NOFILE; continuing")
        pass


def setup_engine_factory(
    config: FrontendConfig,
    vllm_flags: Namespace,
) -> "EngineFactory":
    """
    When using vllm pre and post processor, create the EngineFactory that
    creates the engines that run requests.
    """
    from .vllm_processor import EngineFactory

    return EngineFactory(config, vllm_flags)


def setup_sglang_engine_factory(
    config: FrontendConfig,
    sglang_flags: Optional[Namespace] = None,
):
    """
    When using sglang pre and post processor, create the SglangEngineFactory
    that creates the engines that run requests.
    """
    from .sglang_processor import SglangEngineFactory

    chat_template = getattr(sglang_flags, "chat_template", None)

    return SglangEngineFactory(
        config,
        debug_perf=config.debug_perf,
        tool_call_parser_name=config.tool_call_parser,
        reasoning_parser_name=config.reasoning_parser,
        chat_template=chat_template,
    )


def _entry_points(group: str) -> list[importlib.metadata.EntryPoint]:
    """Return the entry points registered under ``group``."""
    # `EntryPoints.select` is the supported API on the Python >= 3.10 floor.
    return list(importlib.metadata.entry_points().select(group=group))


def _normalize_frontend_routes(
    extension_name: str, provided: Any
) -> list[FrontendRoute]:
    """Coerce a provider's return value into a list of ``FrontendRoute``.

    Accepts a single ``FrontendRoute`` or any iterable of them, and raises
    ``TypeError`` if the provider returns anything else.
    """
    if provided is None:
        return []
    if isinstance(provided, FrontendRoute):
        return [provided]
    try:
        routes = list(provided)
    except TypeError as exc:
        raise TypeError(
            f"Frontend route extension '{extension_name}' must return a FrontendRoute "
            "or an iterable of FrontendRoute objects"
        ) from exc
    for route in routes:
        if not isinstance(route, FrontendRoute):
            raise TypeError(
                f"Frontend route extension '{extension_name}' returned unsupported route "
                f"object {route!r}; expected dynamo.llm.FrontendRoute"
            )
    return routes


def _resolve_provider(name: str, entry_points: list, *, group: str, kind: str) -> Any:
    """Resolve a ``--frontend-route-extension`` or ``--dyn-chat-processor`` value.

    A registered entry-point name (in ``group``) takes precedence. If the value
    is not a registered name and is unambiguously a ``module:function`` path
    (contains ``:``), it is imported directly. Gating the fallback on ``:`` keeps
    a mistyped name from silently turning into an import attempt, and still
    surfaces the ``Available: ...`` list otherwise. ``kind`` names the flag's
    subject in error messages.
    """
    matches = [ep for ep in entry_points if ep.name == name]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous {kind} '{name}' in entry point group '{group}'")
    if matches:
        return matches[0].load()

    if ":" in name:
        module_path, _, attr = name.partition(":")
        try:
            obj: Any = importlib.import_module(module_path)
        except ImportError as exc:
            raise ValueError(
                f"Could not import module '{module_path}' for {kind} '{name}': {exc}"
            ) from exc
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
        except AttributeError as exc:
            raise ValueError(
                f"Module '{module_path}' has no attribute '{attr}' for {kind} '{name}'"
            ) from exc
        return obj

    available = ", ".join(sorted(ep.name for ep in entry_points)) or "<none>"
    raise ValueError(
        f"Unknown {kind} '{name}' in entry point group '{group}'. "
        f"Available: {available}. Pass a registered name or a 'module:function' path."
    )


def load_frontend_route_extensions(extension_names: list[str]) -> list[FrontendRoute]:
    """Load trusted frontend route extensions.

    Each value is either a name registered under the ``dynamo.frontend.routes``
    entry-point group (preferred) or a direct ``module:function`` path.
    """

    if not extension_names:
        return []

    # Deduplicate names (repeated --frontend-route-extension, or a flag that
    # overlaps DYN_FRONTEND_ROUTE_EXTENSIONS) so a provider is loaded and its
    # routes appended only once, preserving first-seen order.
    unique_names = list(dict.fromkeys(extension_names))

    entry_points = _entry_points(FRONTEND_ROUTE_ENTRYPOINT_GROUP)
    routes: list[FrontendRoute] = []
    for extension_name in unique_names:
        provider = _resolve_provider(
            extension_name,
            entry_points,
            group=FRONTEND_ROUTE_ENTRYPOINT_GROUP,
            kind="frontend route extension",
        )
        if not callable(provider):
            raise TypeError(
                f"Frontend route extension '{extension_name}' must resolve to a callable"
            )
        routes.extend(_normalize_frontend_routes(extension_name, provider()))

    return routes


def setup_custom_chat_engine_factory(
    config: FrontendConfig, provider: Callable[..., Any]
) -> Callable[..., Any]:
    """Build the chat engine factory of a custom ``--dyn-chat-processor``.

    ``provider`` is the callable ``parse_args`` resolved. It is called once,
    inside the event loop, as ``provider(config, options)``, where ``options``
    is the ``--dyn-chat-processor-config`` object. It returns the async
    ``chat_engine_factory(instance_id, mdc, routed_engine)`` the frontend calls
    for each worker set.
    """
    factory = provider(config, config.chat_processor_config or {})
    if not callable(factory):
        raise TypeError(
            f"Chat processor '{config.chat_processor}' must return a callable "
            "chat engine factory"
        )
    return factory


def _fold_vllm_default_chat_template_kwargs(
    config: FrontendConfig, vllm_flags: Namespace
) -> None:
    # vLLM's parser also takes the underscore and dotted spellings. Its value always comes
    # from the command line, so it wins over DYN_DEFAULT_CHAT_TEMPLATE_KWARGS.
    vllm_defaults = getattr(vllm_flags, "default_chat_template_kwargs", None) or {}
    if vllm_defaults:
        config.default_chat_template_kwargs = {
            **(config.default_chat_template_kwargs or {}),
            **vllm_defaults,
        }
        config.validate_default_chat_template_kwargs()


def parse_args() -> (
    tuple[
        FrontendConfig,
        Optional[Namespace],
        Optional[Namespace],
        Optional[Callable[..., Any]],
    ]
):
    """Parse command-line arguments for the Dynamo frontend.

    Returns:
        Tuple of (FrontendConfig, vllm_flags, processor_flags, chat_processor_provider).
        The last is the resolved provider of a custom ``--dyn-chat-processor``.
    """

    parser = argparse.ArgumentParser(
        description="Dynamo Frontend: HTTP+Pre-processor+Router",
        formatter_class=argparse.RawTextHelpFormatter,  # To preserve multi-line help formatting
    )

    FrontendArgGroup().add_arguments(parser)

    args, unknown = parser.parse_known_args()

    config = FrontendConfig.from_cli_args(args)
    config.validate()

    # Resolve a custom processor before any other argument is rejected, so a
    # mistyped name is reported as such and not as that processor's unknown flags.
    chat_processor_provider = None
    if config.chat_processor not in BUILTIN_CHAT_PROCESSORS:
        try:
            chat_processor_provider = _resolve_provider(
                config.chat_processor,
                _entry_points(CHAT_PROCESSOR_ENTRYPOINT_GROUP),
                group=CHAT_PROCESSOR_ENTRYPOINT_GROUP,
                kind="chat processor",
            )
        except ValueError as exc:
            parser.error(str(exc))

    if config.chat_processor != "dynamo" and (
        config.interactive or config.kserve_grpc_server
    ):
        mode_flag = "--interactive" if config.interactive else "--kserve-grpc-server"
        parser.error(
            f"--dyn-chat-processor {config.chat_processor} is only supported by the "
            f"HTTP frontend, so it cannot be combined with {mode_flag}"
        )

    vllm_flags = None
    processor_flags = None

    # parse extra vllm flags using vllm native parser.
    if config.chat_processor == "vllm":
        try:
            from vllm.utils.argparse_utils import FlexibleArgumentParser
        except ModuleNotFoundError:
            logger.exception("Flag '--chat-processor vllm' requires vllm be installed.")
            sys.exit(1)

        # On a host with no GPU and a CUDA-built wheel, vllm.platforms
        # auto-detection picks UnspecifiedPlatform and the
        # AsyncEngineArgs.add_cli_args call below crashes inside
        # DeviceConfig.__post_init__. Frontend uses vLLM for parsers
        # only and never constructs an engine, so coerce CpuPlatform and
        # skip its engine config checks, which reject x86 hosts without
        # Triton. Must run before importing vllm.engine.arg_utils, which
        # binds current_platform at module scope.
        import vllm.platforms

        if vllm.platforms.current_platform.device_type == "":
            from vllm.platforms.cpu import CpuPlatform

            class _FrontendCpuPlatform(CpuPlatform):
                @classmethod
                def check_and_update_config(cls, vllm_config) -> None:
                    pass

            vllm.platforms.current_platform = _FrontendCpuPlatform()

        try:
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.entrypoints.common.cli_args import FrontendArgs
        except ModuleNotFoundError:
            logger.exception("Flag '--chat-processor vllm' requires vllm be installed.")
            sys.exit(1)

        vllm_parser = FlexibleArgumentParser(add_help=False)
        vllm_parser = FrontendArgs.add_cli_args(vllm_parser)
        vllm_parser = AsyncEngineArgs.add_cli_args(vllm_parser)
        # the result is returned as Namespace object rather than AsyncEngineArgs object to avoid import error for non-vllm users.
        vllm_flags = vllm_parser.parse_args(unknown)
        _fold_vllm_default_chat_template_kwargs(config, vllm_flags)
    elif config.chat_processor in ("dynamo", "sglang"):
        processor_parser = argparse.ArgumentParser(add_help=False)
        add_argument(
            processor_parser,
            flag_name="--tool-call-parser",
            env_var="DYN_TOOL_CALL_PARSER",
            default=None,
            help="Tool call parser name.",
        )
        add_argument(
            processor_parser,
            flag_name="--reasoning-parser",
            env_var="DYN_REASONING_PARSER",
            default=None,
            help="Reasoning parser name.",
        )
        if config.chat_processor == "sglang":
            processor_parser.add_argument("--chat-template", default=None)
        processor_flags, remaining = processor_parser.parse_known_args(unknown)
        if remaining:
            logger.error(f"Unknown arguments specified: {remaining}")
            sys.exit(1)

        config.tool_call_parser = processor_flags.tool_call_parser or None
        config.reasoning_parser = processor_flags.reasoning_parser or None
        if config.chat_processor == "dynamo":
            if (
                config.tool_call_parser
                and config.tool_call_parser not in get_tool_parser_names()
            ):
                processor_parser.error(
                    f"Unknown tool-call parser {config.tool_call_parser!r} for the "
                    "Dynamo chat processor (--tool-call-parser or DYN_TOOL_CALL_PARSER)"
                )
            if (
                config.reasoning_parser
                and config.reasoning_parser not in get_reasoning_parser_names()
            ):
                processor_parser.error(
                    f"Unknown reasoning parser {config.reasoning_parser!r} for the "
                    "Dynamo chat processor (--reasoning-parser or DYN_REASONING_PARSER)"
                )
    else:
        if unknown:
            logger.error(f"Unknown arguments specified: {unknown}")
            sys.exit(1)
    return config, vllm_flags, processor_flags, chat_processor_provider


def _export_transport_tls_env(config: FrontendConfig) -> None:
    """Propagate transport TLS/mTLS CLI flags to the env vars the Rust runtime
    reads. Must run before ``DistributedRuntime`` is constructed: it connects to
    NATS eagerly, so NATS settings applied afterwards are ignored. The TCP
    request/response planes dial lazily, so they only need the vars set before
    the first connection, but exporting everything up front keeps it consistent.
    """
    if config.tcp_tls_cert_path:
        os.environ["DYN_TCP_TLS_CERT_PATH"] = config.tcp_tls_cert_path
    if config.tcp_tls_key_path:
        os.environ["DYN_TCP_TLS_KEY_PATH"] = config.tcp_tls_key_path
    if config.tcp_tls_ca_cert_path:
        os.environ["DYN_TCP_TLS_CA_CERT_PATH"] = config.tcp_tls_ca_cert_path
    if config.tcp_tls_client_cert_path:
        os.environ["DYN_TCP_TLS_CLIENT_CERT_PATH"] = config.tcp_tls_client_cert_path
    if config.tcp_tls_client_key_path:
        os.environ["DYN_TCP_TLS_CLIENT_KEY_PATH"] = config.tcp_tls_client_key_path
    if config.tcp_tls_client_ca_cert_path:
        os.environ[
            "DYN_TCP_TLS_CLIENT_CA_CERT_PATH"
        ] = config.tcp_tls_client_ca_cert_path
    if config.nats_tls_ca_cert_path:
        os.environ["NATS_TLS_CA_CERT_PATH"] = config.nats_tls_ca_cert_path
    if config.nats_tls_insecure:
        os.environ["NATS_TLS_INSECURE"] = "1"
    else:
        # Clear any inherited NATS_TLS_INSECURE so --no-nats-tls-insecure can
        # override it before the Rust runtime reads the env var.
        os.environ.pop("NATS_TLS_INSECURE", None)
    if config.nats_tls_client_cert_path:
        os.environ["NATS_TLS_CLIENT_CERT_PATH"] = config.nats_tls_client_cert_path
    if config.nats_tls_client_key_path:
        os.environ["NATS_TLS_CLIENT_KEY_PATH"] = config.nats_tls_client_key_path


async def async_main():
    """Main async entry point for the Dynamo frontend.

    Initializes the distributed runtime, configures routing, and starts
    the HTTP server or interactive mode based on command-line arguments.
    """
    # The system status server port is a worker concern.
    #
    # Serve tests set DYN_SYSTEM_PORT for the worker, but aggregated launch scripts
    # start `dynamo.frontend` first. If the frontend inherits DYN_SYSTEM_PORT, it can
    # bind that port before the worker, causing port conflicts and/or scraping the
    # wrong metrics endpoint.
    os.environ.pop("DYN_SYSTEM_PORT", None)
    config, vllm_flags, processor_flags, chat_processor_provider = parse_args()
    dump_config(config.dump_config_to, config)
    max_seq_info = (
        f", max_seq_len: {config.migration_max_seq_len}"
        if config.migration_max_seq_len is not None
        else ""
    )
    logger.info(
        f"Request migration {'enabled' if config.migration_limit > 0 else 'disabled'} "
        f"(limit: {config.migration_limit}{max_seq_info})"
    )
    # Warn if DYN_SYSTEM_PORT is set (frontend doesn't use system metrics server)
    if os.environ.get("DYN_SYSTEM_PORT"):
        logger.warning(
            "=" * 80 + "\n"
            "WARNING: DYN_SYSTEM_PORT is set but NOT used by the frontend!\n"
            "The frontend does not expose a system metrics server.\n"
            "Only backend workers should set DYN_SYSTEM_PORT.\n"
            "Use --http-port to configure the frontend HTTP API port.\n" + "=" * 80
        )

    loop = asyncio.get_running_loop()
    # Export transport TLS/mTLS settings BEFORE constructing DistributedRuntime:
    # it connects to NATS eagerly, so NATS (m)TLS env vars must already be set or
    # the CLI flags are silently ignored (unlike the lazily-dialed TCP planes).
    _export_transport_tls_env(config)
    warn_if_frontend_cpu_affinity_spans_numa_nodes(logger)
    runtime = DistributedRuntime(
        loop,
        config.discovery_backend,
        config.request_plane,
        event_plane=config.event_plane,
        response_plane=config.response_plane,
    )

    # Held so the task is not garbage-collected mid-await, and so `async_main`
    # can join it below. `create_task` alone returns a handle the event loop
    # only weakly references: dropping it let the loop close while the teardown
    # was still awaiting, which silently cancelled the very drain this awaits
    # for.
    shutdown_task: list[asyncio.Task] = []

    def signal_handler():
        if not shutdown_task:
            shutdown_task.append(asyncio.create_task(graceful_shutdown(runtime)))

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)

    try:
        os.environ[MIN_INITIAL_WORKERS_ENV] = str(config.min_initial_workers)
        os.environ[SESSION_AFFINITY_MAX_ENTRIES_ENV] = str(
            config.session_affinity_max_entries
        )
        # Shared with the backends so a worker's advertised config is built from the
        # same flags and semantics. FrontendConfig.validate resolved the router mode,
        # so this never returns None.
        router_config = build_router_config(config)

        metrics_prefix = (
            config.metrics_prefix
            if config.metrics_prefix is not None and config.metrics_prefix.strip()
            else None
        )
        kwargs: dict[str, Any] = {
            "http_host": config.http_host,
            "http_port": config.http_port,
            "batch_gateway_url": config.batch_gateway_url,
            "kv_cache_block_size": config.kv_cache_block_size,
            "router_config": router_config,
            "migration_limit": config.migration_limit,
            "metrics_prefix": metrics_prefix,
            "enable_systemone_api": config.enable_systemone_api,
            "strip_anthropic_preamble": config.strip_anthropic_preamble,
            "reject_media": config.reject_media,
            "reject_media_status_code": config.reject_media_status_code,
            "enable_streaming_tool_dispatch": config.enable_streaming_tool_dispatch,
            "enable_streaming_reasoning_dispatch": config.enable_streaming_reasoning_dispatch,
            "reasoning_field_name": config.reasoning_field_name,
            "tokenizer_backend": config.tokenizer_backend,
            "tokenizer_fallback": config.tokenizer_fallback,
            "default_chat_template_kwargs": config.default_chat_template_kwargs,
        }
        if config.migration_max_seq_len is not None:
            kwargs["migration_max_seq_len"] = config.migration_max_seq_len

        if config.model_name:
            kwargs["model_name"] = config.model_name
        if config.model_path:
            kwargs["model_path"] = config.model_path
        if config.tls_cert_path:
            kwargs["tls_cert_path"] = config.tls_cert_path
        if config.tls_key_path:
            kwargs["tls_key_path"] = config.tls_key_path
        if config.tls_client_ca_cert_path:
            kwargs["tls_client_ca_cert_path"] = config.tls_client_ca_cert_path
        if config.namespace:
            kwargs["namespace"] = config.namespace
        if config.namespace_prefix:
            kwargs["namespace_prefix"] = config.namespace_prefix
        if config.kserve_grpc_server and config.grpc_metrics_port:
            kwargs["http_metrics_port"] = config.grpc_metrics_port

        if config.chat_processor == "vllm":
            assert (
                vllm_flags is not None
            ), "vllm_flags is required when chat processor is vllm"
            chat_engine_factory = setup_engine_factory(
                config, vllm_flags
            ).chat_engine_factory
            kwargs["chat_engine_factory"] = chat_engine_factory
        elif config.chat_processor == "sglang":
            chat_engine_factory = setup_sglang_engine_factory(
                config, processor_flags
            ).chat_engine_factory
            kwargs["chat_engine_factory"] = chat_engine_factory
        elif config.chat_processor == "dynamo":
            if processor_flags is None:
                raise RuntimeError("Dynamo chat processor flags were not parsed")
            kwargs["native_tool_call_parser"] = config.tool_call_parser
            kwargs["native_reasoning_parser"] = config.reasoning_parser
        elif chat_processor_provider is not None:
            kwargs["chat_engine_factory"] = setup_custom_chat_engine_factory(
                config, chat_processor_provider
            )

        if config.router_prefill_load_model == "ais":
            kwargs["ais_perf_config"] = AisPerfConfig(**config.ais_perf_kwargs())

        if config.direct:
            kwargs["direct_backend"] = config.direct_backend
            kwargs["engine_urls"] = config.engine_urls

        e = EntrypointArgs(EngineType.Dynamic, **kwargs)
        engine = await make_engine(runtime, e)
        frontend_route_extensions = load_frontend_route_extensions(
            config.frontend_route_extensions
        )
        if config.interactive:
            await run_input(runtime, "text", engine)
        elif config.kserve_grpc_server:
            await run_input(runtime, "grpc", engine)
        else:
            await run_input(runtime, "http", engine, frontend_route_extensions)
    except asyncio.exceptions.CancelledError:
        # Phase 1 cancels the serving task as soon as the signal lands, so this
        # is the normal shutdown path, not an error.
        if not shutdown_task:
            raise
    finally:
        serving_error = sys.exc_info()[1]
        # Join the teardown before returning. `run_input` is cancelled the
        # instant Phase 1 fires, so without this the loop closes first and the
        # drain is cancelled partway through.
        if shutdown_task:
            cancelled = False
            while not shutdown_task[0].done():
                try:
                    await asyncio.wait(shutdown_task)
                except asyncio.CancelledError:
                    cancelled = True
            try:
                shutdown_task[0].result()
            except asyncio.exceptions.CancelledError:
                if serving_error is None:
                    raise
            except Exception:
                if serving_error is None and not cancelled:
                    raise
                logger.exception("Frontend shutdown failed; preserving serving error")
            if cancelled and serving_error is None:
                raise asyncio.CancelledError


async def graceful_shutdown(runtime: DistributedRuntime) -> None:
    """Handle graceful shutdown of the distributed runtime.

    Awaits the teardown rather than only starting it: ``shutdown()`` merely
    spawns the three-phase sequence, so returning here lets the interpreter
    exit before in-flight requests drain and before the transports are torn
    down.

    Args:
        runtime: The DistributedRuntime instance to shut down.
    """
    await runtime.shutdown_and_wait()


def main() -> None:
    """Entry point for the Dynamo frontend CLI."""
    _raise_fd_limit()
    uvloop.run(async_main())


if __name__ == "__main__":
    main()
