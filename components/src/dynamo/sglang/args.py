# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import contextlib
import json
import logging
import os
import socket
import sys
import tempfile
import warnings
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import yaml
from sglang.srt.server_args import ServerArgs

from dynamo.common.config_dump import register_encoder
from dynamo.common.configuration.groups import DynamoRuntimeConfig
from dynamo.common.configuration.groups.router_args import (
    WorkerRouterConfig,
    parse_worker_router_config,
    register_worker_router_help,
)
from dynamo.common.configuration.groups.runtime_args import DynamoRuntimeArgGroup
from dynamo.common.configuration.utils import split_served_model_names
from dynamo.common.constants import DisaggregationMode
from dynamo.common.model_fetch import fetch_model, needs_local_model_path
from dynamo.common.snapshot.lifecycle import (
    configure_snapshot_capture_env,
    is_snapshot_enabled,
)
from dynamo.common.utils.runtime import parse_endpoint
from dynamo.runtime.logging import configure_dynamo_logging
from dynamo.sglang._compat import (
    ConfigArgumentMerger,
    add_sglang_cli_compat,
    get_sglang_model_config,
    kv_events_config_with_dynamo_format,
    resolved_server_args,
    sglang_default_mla_attention_backend,
    sglang_dsa_supports_decode_context_parallel,
    sglang_uses_mla_backend,
)
from dynamo.sglang.backend_args import DynamoSGLangArgGroup, DynamoSGLangConfig
from dynamo.sglang.capacity import sglang_dp_layout
from dynamo.sglang.elastic_ep_preflight import check_elastic_ep_backend
from dynamo.sglang.gateway import effective_gateway_workers

configure_dynamo_logging()
PREFILL_DECODE_DISAGGREGATION_MODE = "pd"

# Non-MLA attention backends that read the DCP parallel state in their forward
# path. `aiter` is here because SGLang itself allows dcp_size > 1 on ROCm.
DCP_CAPABLE_ATTENTION_BACKENDS = frozenset({"triton", "aiter"})

# MLA backends whose decode returns no log-sum-exp, which SGLang's DCP decode needs.
# Drop entries once the SGLang pin has #35384/#37735, or #33325 adds fa3 DCP decode.
# DSA/NSA are rejected only when the engine lacks DSA DCP support.
MLA_DCP_UNSUPPORTED_DECODE_BACKENDS = frozenset(
    {"fa3", "fa4", "flashmla", "dsa", "nsa"}
)

# Sparse-attention MLA backends that require the engine's DSA DCP implementation.
MLA_SPARSE_ATTENTION_BACKENDS = frozenset({"dsa", "nsa"})

ATTENTION_BACKEND_CLI_FIELDS = (
    "attention_backend",
    "prefill_attention_backend",
    "decode_attention_backend",
)


class DynamoConfig(DynamoRuntimeConfig, DynamoSGLangConfig):
    """Combined configuration container for SGLang server and Dynamo args."""

    component: str
    diffusion_worker: bool = False
    # Preserve NGC identity for registration while SGLang loads the local path.
    model_source_uri: Optional[str] = None
    # Whether this worker publishes KV events. Distinct from the router-side
    # `use_kv_events` on `router_advertisement`, which means the router
    # subscribes to them -- the reason the two live on separate objects.
    use_kv_events: bool = False
    # Routing this worker set advertises in its model card; None inherits the
    # frontend's configuration.
    router_advertisement: Optional[WorkerRouterConfig] = None

    def validate(self) -> None:
        DynamoRuntimeConfig.validate(self)
        DynamoSGLangConfig.validate(self)


class Config:
    """Combined configuration container for SGLang server and Dynamo args."""

    def __init__(
        self,
        server_args: ServerArgs,
        dynamo_args: DynamoConfig,
        *,
        attention_backend_from_cli: bool = False,
    ) -> None:
        self.server_args = server_args
        self.dynamo_args = dynamo_args
        # Whether the launch named an attention backend itself. Only the CLI
        # knows this; the resolved configuration reports the same field whether
        # SGLang chose the value or the user did.
        self.attention_backend_from_cli = attention_backend_from_cli
        self.serving_mode = self._set_serving_strategy()
        if getattr(dynamo_args, "freeze_gc_after_init", False) and (
            self.serving_mode == DisaggregationMode.PREFILL
            or any(
                getattr(dynamo_args, role, False)
                for role in (
                    "embedding_worker",
                    "rerank_worker",
                    "image_diffusion_worker",
                    "video_generation_worker",
                    "multimodal_encode_worker",
                    "multimodal_worker",
                    "diffusion_worker",
                )
            )
        ):
            raise ValueError(
                "--freeze-gc-after-init is supported only for LLM decode or aggregated workers"
            )

    def _set_serving_strategy(self):
        if self.server_args.disaggregation_mode == "null":
            return DisaggregationMode.AGGREGATED
        elif self.server_args.disaggregation_mode == "prefill":
            return DisaggregationMode.PREFILL
        elif self.server_args.disaggregation_mode == "decode":
            return DisaggregationMode.DECODE
        else:
            return DisaggregationMode.AGGREGATED

    def validate_engine_server_args(self, server_args: Any) -> None:
        """Re-run the launch checks a built engine's configuration can answer.

        Call this on ``engine.server_args`` before the engine takes a request
        of any kind, including a warmup one.
        """
        _validate_ergo_worker_tokenizer(server_args)
        _validate_ergo_worker_parsers(server_args)
        _validate_dcp_attention_backend(
            server_args, backend_from_cli=self.attention_backend_from_cli
        )

    def use_resolved_server_args(self, server_args: Any) -> Any:
        """Switch post-runtime Dynamo code to SGLang's resolved configuration."""
        self.validate_engine_server_args(server_args)
        self.server_args = resolved_server_args(server_args)
        return self.server_args


def _validate_ergo_worker_tokenizer(server_args: Any) -> None:
    """Keep Ergo's grammar and implicit stop-token support on every worker."""
    if not getattr(server_args, "skip_tokenizer_init", False):
        return

    hf_config = get_sglang_model_config(server_args).hf_config
    if getattr(hf_config, "model_type", None) == "ergo" or (
        "ErgoForCausalLM" in (getattr(hf_config, "architectures", None) or [])
    ):
        raise ValueError(
            "--skip-tokenizer-init is not supported for Ergo workers. Keep the "
            "SGLang worker tokenizer initialized for tool grammars, strict thinking, "
            "and the interaction-close stop token, including when the Dynamo "
            "frontend sends prompt token IDs. This applies to aggregated, prefill, "
            "and decode workers."
        )


def _validate_ergo_worker_parsers(server_args: Any) -> None:
    """Retain the native token grammar's reasoning terminator for Ergo."""
    # The native Ergo runtime resolves omitted parsers to ergo. Inspect that
    # resolved view so an explicit auto selection is handled by SGLang too.
    resolved = resolved_server_args(server_args)
    incompatible = {
        flag: parser
        for flag in ("reasoning_parser", "tool_call_parser")
        if (parser := getattr(resolved, flag, None)) not in (None, "ergo")
    }
    if not incompatible:
        return
    hf_config = get_sglang_model_config(server_args).hf_config
    if getattr(hf_config, "model_type", None) == "ergo" or (
        "ErgoForCausalLM" in (getattr(hf_config, "architectures", None) or [])
    ):
        flags = ", ".join(
            f"--{flag.replace('_', '-')} {parser}"
            for flag, parser in incompatible.items()
        )
        raise ValueError(
            f"Ergo requires the native ergo reasoning and tool parsers; got {flags}. "
            "Leave both flags unset for SGLang's model defaults or select ergo. "
            "The native reasoning parser gates tool grammars on the CONTROL close ID."
        )


def _diffusion_generator_kwargs(server_args: Any) -> dict[str, Any]:
    """Translate Dynamo's SGLang config into DiffGenerator arguments."""
    tp_size = getattr(server_args, "tp_size", 1)
    dp_size = getattr(server_args, "dp_size", 1)
    kwargs = {
        "model_path": server_args.model_path,
        "num_gpus": tp_size * dp_size,
        "tp_size": tp_size,
        "dp_size": dp_size,
        "dist_timeout": getattr(server_args, "dist_timeout", None),
    }

    # The text-engine CLI names this --nccl-port; DiffGenerator v0.5.15+
    # names the same torch.distributed rendezvous setting ``master_port``.
    # Omit it when unset so SGLang retains its own default/settling behavior.
    if (master_port := getattr(server_args, "nccl_port", None)) is not None:
        kwargs["master_port"] = master_port

    return kwargs


CUDA_COREDUMP_WAIT_ENV = "SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS"
MAX_NEW_TOKENS_LIMIT_ENV = "SGLANG_MAX_NEW_TOKENS_LIMIT"


def _default_cuda_coredump_wait(server_args: Any) -> None:
    """Skip SGLang's pre-crash coredump wait when no coredump can be triggered.

    On SIGQUIT (e.g. a dead detokenizer) SGLang's TokenizerManager tries a CUDA
    user-triggered coredump and then sleeps this many seconds (default 60) even
    when the trigger was a no-op, delaying worker exit and pod restart. Leave an
    explicit value, CUDA_ENABLE_USER_TRIGGERED_COREDUMP=1, or --crash-dump-folder
    (which makes SGLang enable user-triggered coredumps) untouched.
    """
    if CUDA_COREDUMP_WAIT_ENV in os.environ:
        return
    if os.environ.get("CUDA_ENABLE_USER_TRIGGERED_COREDUMP") == "1":
        return
    if getattr(server_args, "crash_dump_folder", None):
        return
    os.environ[CUDA_COREDUMP_WAIT_ENV] = "0"
    logging.info(
        "CUDA user-triggered coredumps are disabled; setting %s=0",
        CUDA_COREDUMP_WAIT_ENV,
    )


def _export_output_token_limit(limit: Optional[int]) -> None:
    """Let SGLang's scheduler bound omitted budgets after tokenization."""
    if limit is None:
        return
    try:
        existing = int(os.environ.get(MAX_NEW_TOKENS_LIMIT_ENV, ""))
    except ValueError:
        existing = 0
    if existing > 0:
        limit = min(limit, existing)
    os.environ[MAX_NEW_TOKENS_LIMIT_ENV] = str(limit)


def _unsupported_fpm_trace_role(dynamo_config: DynamoConfig) -> Optional[str]:
    """Return the worker role when the selected path does not create an FPM relay."""
    if is_snapshot_enabled():
        return "snapshot"
    if dynamo_config.rerank_worker:
        return "rerank"
    if dynamo_config.embedding_worker:
        return "embedding"
    if (
        dynamo_config.multimodal_encode_worker
        or dynamo_config.multimodal_worker
        or dynamo_config.dedicated_mm_encoder
    ):
        return "dedicated multimodal"
    if dynamo_config.image_diffusion_worker:
        return "image diffusion"
    if dynamo_config.video_generation_worker:
        return "video generation"
    return None


def _forward_pass_metrics_source(dynamo_config: DynamoConfig) -> Optional[str]:
    """Resolve the FPM opt-in source while preserving the legacy port switch."""
    if os.environ.get("DYN_FORWARDPASS_METRIC_PORT"):
        return "DYN_FORWARDPASS_METRIC_PORT"
    if not dynamo_config.fpm_trace:
        return None

    unsupported_role = _unsupported_fpm_trace_role(dynamo_config)
    if unsupported_role is None:
        return "--fpm-trace/DYN_FPM_TRACE"

    logging.warning(
        "--fpm-trace/DYN_FPM_TRACE is enabled, but SGLang %s workers do not create a Dynamo "
        "FPM relay. Trace-based FPM activation is disabled for this worker.",
        unsupported_role,
    )
    return None


def use_modelexpress_remote_instance(args: Any) -> bool:
    return (
        getattr(args, "load_format", None) == "remote_instance"
        and getattr(args, "remote_instance_weight_loader_backend", None)
        == "modelexpress"
    )


def is_object_storage_path(model_path: str) -> bool:
    return model_path.startswith(("s3://", "gs://", "az://"))


def should_fetch_model(args: Any, model_path: str) -> bool:
    """Prefetch NGC and native-loader models, leaving HF P2P to ModelExpress."""
    if os.path.exists(model_path):
        return False
    if is_object_storage_path(model_path):
        return False
    # SGLang resolves config/tokenizer files before invoking its weight loader.
    # NGC therefore needs a local directory even with the ModelExpress plugin;
    # fetch weights too so the plugin's native fallback can read that directory.
    if needs_local_model_path(model_path):
        return True
    return not use_modelexpress_remote_instance(args)


# Register SGLang-specific encoders with the shared system
@register_encoder(Config)
def _preprocess_for_encode_config(
    config: Config,
) -> Dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
    """Convert Config object to dictionary for encoding."""
    return {
        "server_args": config.server_args,
        "dynamo_args": config.dynamo_args,
        "serving_mode": (
            config.serving_mode.value if config.serving_mode is not None else "None"
        ),
    }


def _validate_parser_flags(
    sglang_val: Optional[str], dynamo_val: Optional[str], name: str
) -> None:
    """Validate that --{name} (SGLang) and --dyn-{name} (Dynamo) are not both set."""
    if sglang_val and dynamo_val:
        logging.error(f"Cannot use both --{name} and --dyn-{name}.")
        sys.exit(1)


def _attention_backend_from_cli(parsed_args: Namespace) -> bool:
    """Return whether the launch named an attention backend on the command line.

    The phase-specific flags take priority over --attention-backend, so any one
    of the three means the backend in force was chosen by the user.
    """
    return any(
        getattr(parsed_args, field, None) for field in ATTENTION_BACKEND_CLI_FIELDS
    )


def _validate_dcp_attention_backend(
    server_args: Any, *, backend_from_cli: bool
) -> None:
    """Reject --dcp-size > 1 on an attention backend that never reads it.

    SGLang sizes the KV cache pool the DCP way: DCP ranks replicate the KV
    heads instead of splitting them, and partition the context dimension. Only
    some attention backends honor that in their forward path; the rest still do
    a plain tensor-parallel head split, so the two disagree on the KV row width
    and the scheduler dies on the first real request. Fail here instead, before
    the worker registers and starts taking traffic.

    Call this twice: once on the arguments the CLI produced, which catches a
    backend the user named, and once on the engine's own configuration, which
    is the only place a backend SGLang chose for itself can be read. SGLang
    SGLang keeps ``ServerArgs`` at what the caller asked for and resolves in a
    separate pass, so at CLI time an automatic backend is still ``None``.
    """
    # Diffusion/video argument stubs and older SGLang releases omit dcp_size.
    dcp_size = int(getattr(server_args, "dcp_size", 1) or 1)
    if dcp_size <= 1:
        return

    if sglang_uses_mla_backend(server_args):
        _validate_mla_dcp_decode_backend(
            server_args, dcp_size=dcp_size, backend_from_cli=backend_from_cli
        )
        return

    # Read the effective backend, not the flag the user typed: fa3 is the
    # automatic choice for an MHA model on Hopper with no --attention-backend.
    resolved = resolved_server_args(server_args)
    base_backend = getattr(resolved, "attention_backend", None)
    phase_backends = {
        "prefill": getattr(resolved, "prefill_attention_backend", None) or base_backend,
        "decode": getattr(resolved, "decode_attention_backend", None) or base_backend,
    }

    unsupported = sorted(
        (phase, backend)
        for phase, backend in phase_backends.items()
        # A backend SGLang has not decided yet is unknown, not unsupported. At
        # CLI time that is every automatic backend; the engine's configuration
        # carries the decision, and this runs again there.
        if backend is not None and backend not in DCP_CAPABLE_ATTENTION_BACKENDS
    )
    if not unsupported:
        return

    named = ", ".join(
        f"{phase} attention backend '{backend}'" for phase, backend in unsupported
    )
    automatic = (
        ""
        if backend_from_cli
        else " SGLang selected it automatically because no attention backend was passed."
    )
    raise ValueError(
        f"--dcp-size {dcp_size} is not supported with the {named}.{automatic} "
        "Decode context parallel replicates the KV heads across DCP ranks when "
        "it sizes the KV cache pool, but this backend still splits them across "
        "tensor-parallel ranks, so the worker crashes on its first request. "
        "Use --dcp-size 1, or an attention backend that implements decode "
        "context parallel (--attention-backend triton), or an MLA model with "
        "one of SGLang's MLA attention backends."
    )


def _validate_mla_dcp_decode_backend(
    server_args: Any, *, dcp_size: int, backend_from_cli: bool
) -> None:
    """Reject MLA decode context parallel on a backend with no DCP decode path.

    MLA KV pools have no per-rank KV head split to disagree about, but the DCP
    decode branch needs the backend to return ``(output, lse)`` so it can merge
    the ranks' partial results. A backend that returns only the output makes
    the worker crash at decode CUDA graph capture with ``too many values to
    unpack``, deep inside engine startup.
    """
    resolved = resolved_server_args(server_args)
    # Prefill workers never run the DCP decode branch.
    if getattr(resolved, "disaggregation_mode", None) == "prefill":
        return

    backend = getattr(resolved, "decode_attention_backend", None) or getattr(
        resolved, "attention_backend", None
    )
    automatic = backend is None
    if automatic:
        # SGLang has not chosen yet; predict its choice (fa3 for MLA on Hopper)
        # so the worker fails here, before sgl.Engine captures CUDA graphs.
        # The prediction covers SGLang's dsa override for DSA models and defers
        # Kimi-K3 to engine resolution. Other model overrides are not predicted.
        backend = sglang_default_mla_attention_backend(server_args)
    if backend not in MLA_DCP_UNSUPPORTED_DECODE_BACKENDS:
        return
    if backend in MLA_SPARSE_ATTENTION_BACKENDS:
        # Unresolved kernel choices are checked again on the engine's config.
        support = sglang_dsa_supports_decode_context_parallel(server_args)
        if support is not False:
            return
        raise ValueError(
            f"--dcp-size {dcp_size} is not supported with the decode attention "
            f"backend '{backend}' and the selected DSA kernels "
            f"(prefill={getattr(resolved, 'dsa_prefill_backend', None)!r}, "
            f"decode={getattr(resolved, 'dsa_decode_backend', None)!r}) "
            "on this SGLang build and GPU. Use --dcp-size 1. Otherwise, select "
            "matching DCP-capable DSA kernels supported by the engine and GPU."
        )

    selected = (
        " SGLang selects it automatically for this model and GPU because no "
        "attention backend was passed."
        if automatic or not backend_from_cli
        else ""
    )
    remedy = (
        "Use --attention-backend flashinfer (or trtllm_mla / cutedsl_mla "
        "on Blackwell), or --dcp-size 1."
    )
    raise ValueError(
        f"--dcp-size {dcp_size} is not supported with the decode attention "
        f"backend '{backend}' for this MLA model.{selected} This backend does "
        "not return the log-sum-exp that decode context parallel needs to merge "
        "results across DCP ranks, so the worker would crash during decode CUDA "
        f"graph capture. {remedy}"
    )


def _has_cli_flag(args: list[str], flag: str) -> bool:
    """Return True when a CLI flag is present in '--flag val' or '--flag=val' form."""
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in args)


def _get_last_cli_flag_value(args: list[str], flag: str) -> Optional[str]:
    """Return the last CLI flag value from '--flag val' or '--flag=val' form."""
    prefix = f"{flag}="
    value = None
    for idx, arg in enumerate(args):
        if arg.startswith(prefix):
            value = arg[len(prefix) :]
        if arg == flag:
            if idx + 1 >= len(args):
                continue
            value = args[idx + 1]
    return value


def _remove_cli_flag_and_value(args: list[str], flag: str) -> list[str]:
    """Remove a flag from CLI args, supporting '--flag val' and '--flag=val' forms."""
    updated: list[str] = []
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg == flag:
            skip_next = True
            continue
        if arg.startswith(f"{flag}="):
            continue
        updated.append(arg)
    return updated


def _set_cli_flag_value(args: list[str], flag: str, value: str) -> list[str]:
    """Set a flag value once, preserving argparse's last-value-wins behavior."""
    updated = _remove_cli_flag_and_value(args, flag)
    updated.extend([flag, value])
    return updated


def _normalize_multimodal_disaggregation_args(
    unknown: list[str], dynamo_config: "DynamoConfig"
) -> list[str]:
    """Map Dynamo's canonical multimodal args to SGLang's current flags."""
    disaggregation_mode = _get_last_cli_flag_value(unknown, "--disaggregation-mode")
    if disaggregation_mode is None:
        if dynamo_config.dedicated_mm_encoder and not dynamo_config.multimodal_worker:
            raise ValueError(
                "--dedicated-mm-encoder requires --disaggregation-mode=pd, "
                "--disaggregation-mode=prefill, or --disaggregation-mode=decode."
            )
        return unknown

    requested_disaggregation_mode = disaggregation_mode
    if disaggregation_mode in {
        DisaggregationMode.AGGREGATED.value,
        PREFILL_DECODE_DISAGGREGATION_MODE,
    }:
        unknown = _set_cli_flag_value(unknown, "--disaggregation-mode", "null")
        disaggregation_mode = "null"

    if disaggregation_mode == DisaggregationMode.ENCODE.value:
        if dynamo_config.dedicated_mm_encoder:
            raise ValueError(
                "--dedicated-mm-encoder is for PD/P/D workers that consume or "
                "forward embeddings from a separate encode worker. Do not "
                "combine it with --disaggregation-mode=encode."
            )
        if not dynamo_config.enable_multimodal:
            logging.warning(
                "--disaggregation-mode=encode is only valid for SGLang "
                "multimodal EPD; treating it as --enable-multimodal "
                "--disaggregation-mode=encode for this release."
            )
            dynamo_config.enable_multimodal = True
        dynamo_config.multimodal_encode_worker = True
        return _remove_cli_flag_and_value(unknown, "--disaggregation-mode")

    internal_multimodal_role = (
        requested_disaggregation_mode == PREFILL_DECODE_DISAGGREGATION_MODE
        or disaggregation_mode in {"prefill", "decode"}
    )
    if dynamo_config.dedicated_mm_encoder and not internal_multimodal_role:
        raise ValueError(
            "--dedicated-mm-encoder only applies to --disaggregation-mode=pd, "
            "--disaggregation-mode=prefill, or --disaggregation-mode=decode."
        )

    if (
        dynamo_config.enable_multimodal
        and dynamo_config.dedicated_mm_encoder
        and not dynamo_config.multimodal_encode_worker
        and not dynamo_config.multimodal_worker
        and internal_multimodal_role
    ):
        dynamo_config.multimodal_worker = True

    return unknown


def _load_disagg_config_section(config_path: str, config_key: str) -> dict[str, Any]:
    """
    Load a disaggregated config section from YAML.

    The selected section must exist and be a dictionary.
    """
    logging.info(f"Loading disagg config section '{config_key}' from {config_path}")

    path = Path(config_path)
    if not path.exists():
        raise ValueError(f"Disagg config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    if not isinstance(config_data, dict):
        raise ValueError(
            f"Disagg config file must contain a dictionary, got {type(config_data).__name__}"
        )

    available_keys = list(config_data.keys())
    if config_key not in config_data:
        raise ValueError(
            f"Disagg config key '{config_key}' not found in {config_path}. "
            f"Available keys: {available_keys}"
        )

    section_data = config_data[config_key]
    if not isinstance(section_data, dict):
        raise ValueError(
            f"Disagg config section '{config_key}' must be a dictionary, got {type(section_data).__name__}"
        )

    return section_data


def _dump_disagg_config_section(disagg_config: dict[str, Any]) -> str:
    """Dump the disaggregation configuration section to a YAML file."""
    temp_fd, temp_path = tempfile.mkstemp(suffix=".yaml", prefix="dynamo_config_")

    try:
        with os.fdopen(temp_fd, "w") as f:
            yaml.dump(disagg_config, f)
        logging.info("Successfully wrote config section to temp file")
    except Exception:
        os.unlink(temp_path)
        raise

    return temp_path


async def parse_args(args: list[str]) -> Config:
    """Parse CLI arguments and return combined configuration.
    Download the model if necessary.

    Args:
        args: Command-line argument strings.
    Returns:
        Config object with server_args and dynamo_args.

    Raises:
        SystemExit: If arguments are invalid or incompatible.
    """
    runtime_argspec = DynamoRuntimeArgGroup()
    dynamo_sglang_argspec = DynamoSGLangArgGroup()

    parser = argparse.ArgumentParser(
        description="Dynamo SGLang worker configuration",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    runtime_argspec.add_arguments(parser)
    dynamo_sglang_argspec.add_arguments(parser)

    sglang_only_parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(sglang_only_parser)
    add_sglang_cli_compat(sglang_only_parser)

    # Add "gms" to --load-format choices so it passes argparse validation.
    # The actual loader class is set in main.py when load_format == "gms".
    for action in sglang_only_parser._actions:
        if getattr(action, "dest", None) == "load_format" and action.choices:
            action.choices = list(action.choices) + ["gms"]
            break

    # trick to add sglang flags to a specific group without breaking the Dynamo groups.
    sg = parser.add_argument_group(
        "SGLang Engine Options. Please refer to SGLang documentation for more details."
    )
    for action in sglang_only_parser._actions:
        if not action.option_strings:
            continue
        sg._group_actions.append(action)

    # Router advertisement flags are parsed into their own config object rather
    # than flattened onto DynamoConfig: the router's --router-kv-events lands on
    # `use_kv_events`, which DynamoConfig already uses for "this worker
    # publishes KV events". Registered here for --help only; parsed below.
    register_worker_router_help(parser)

    dynamo_args, unknown = parser.parse_known_args(args)

    dynamo_config = DynamoConfig.from_cli_args(dynamo_args)
    # Consume the router flags before the SGLang parser sees the remainder.
    dynamo_config.router_advertisement, unknown = parse_worker_router_config(unknown)
    dynamo_config.validate()

    # Dealing with SGLang native configs
    temp_config_file = None
    if dynamo_config.disagg_config and dynamo_config.disagg_config_key:
        section_data = _load_disagg_config_section(
            dynamo_config.disagg_config, dynamo_config.disagg_config_key
        )

        temp_config_file = _dump_disagg_config_section(section_data)

        # Remove any existing --config (both '--config val' and '--config=val' forms)
        unknown = _remove_cli_flag_and_value(unknown, "--config")
        unknown.append("--config")
        unknown.append(temp_config_file)

    try:
        if "--config" in unknown:
            config_merger = ConfigArgumentMerger(parser=sglang_only_parser)
            unknown = config_merger.merge_config_with_args(unknown)

        unknown = _normalize_multimodal_disaggregation_args(unknown, dynamo_config)
        dynamo_config.validate_multimodal_topology()

        parsed_args = sglang_only_parser.parse_args(unknown)
    finally:
        if temp_config_file and os.path.exists(temp_config_file):
            try:
                os.unlink(temp_config_file)
            except OSError as e:
                logging.warning(
                    "Failed to clean up temp config file %s: %s",
                    temp_config_file,
                    e,
                )

    bootstrap_port = _reserve_disaggregation_bootstrap_port()

    # Auto-set bootstrap port if not provided
    if not any(arg.startswith("--disaggregation-bootstrap-port") for arg in unknown):
        args_dict = vars(parsed_args)
        args_dict["disaggregation_bootstrap_port"] = bootstrap_port
        parsed_args = Namespace(**args_dict)

    # Read off the parsed flags rather than ServerArgs: ServerArgs.from_cli_args
    # downloads the model, and the diffusion and video paths build a stub that
    # carries neither flag, so both would leave this unchecked. parsed_args
    # comes from ServerArgs.add_cli_args, which declares both options across
    # the supported SGLang releases.
    check_elastic_ep_backend(
        parsed_args.elastic_ep_backend,
        sglang_dp_layout(parsed_args)[1],
    )

    # Dynamo argument processing
    # If an endpoint is provided, validate and use it
    # otherwise fall back to default endpoints
    namespace = dynamo_config.namespace

    # Dynamo's parser consumes --enable-multimodal; forward it to SGLang.
    if dynamo_config.enable_multimodal:
        parsed_args.enable_multimodal = True

    # Both dedicated pooling modes use SGLang's embedding engine.
    if dynamo_config.embedding_worker or dynamo_config.rerank_worker:
        parsed_args.is_embedding = True
    if dynamo_config.rerank_worker and (
        parsed_args.disaggregation_mode != "null"
        or getattr(parsed_args, "dllm_algorithm", None)
    ):
        raise ValueError("--rerank-worker requires aggregated cross-encoder serving")
    if dynamo_config.rerank_worker:
        # Cross-encoders attend bidirectionally: SGLang's XLM-Roberta forward fails
        # with a cached prefix or chunked prefill, so run each sequence in one pass.
        if not parsed_args.disable_radix_cache:
            logging.info("Disabling radix cache for --rerank-worker")
        parsed_args.disable_radix_cache = True
        if parsed_args.chunked_prefill_size != -1:
            logging.info("Disabling chunked prefill for --rerank-worker")
        parsed_args.chunked_prefill_size = -1

    # Enable encoder_only mode for multimodal encode workers to load only vision encoder
    # This significantly reduces memory usage by avoiding loading the full LLM weights
    if dynamo_config.multimodal_encode_worker:
        parsed_args.encoder_only = True

    endpoint = dynamo_config.endpoint
    if endpoint is None:
        if dynamo_config.rerank_worker:
            endpoint = f"dyn://{namespace}.rerank.generate"
        elif dynamo_config.embedding_worker:
            endpoint = f"dyn://{namespace}.backend.generate"
        elif dynamo_config.image_diffusion_worker:
            endpoint = f"dyn://{namespace}.backend.generate"
        elif dynamo_config.video_generation_worker:
            endpoint = f"dyn://{namespace}.backend.generate"
        elif (
            hasattr(parsed_args, "disaggregation_mode")
            and parsed_args.disaggregation_mode == "prefill"
        ):
            endpoint = f"dyn://{namespace}.prefill.generate"
        elif dynamo_config.multimodal_encode_worker:
            endpoint = f"dyn://{namespace}.encode.generate"
        elif (
            dynamo_config.multimodal_worker
            and parsed_args.disaggregation_mode == "prefill"
        ):
            endpoint = f"dyn://{namespace}.prefill.generate"
        else:
            endpoint = f"dyn://{namespace}.backend.generate"

    # Always parse the endpoint (whether auto-generated or user-provided)
    parsed_namespace, parsed_component_name, parsed_endpoint_name = parse_endpoint(
        endpoint
    )

    # Native and Dynamo tool parsers both construct tool calls, so they remain
    # mutually exclusive. Reasoning parsers intentionally may be paired: the
    # native parser gates guided decoding while Dynamo constructs the response.
    _validate_parser_flags(
        parsed_args.tool_call_parser,
        dynamo_config.dyn_tool_call_parser,
        "tool-call-parser",
    )

    if dynamo_config.custom_jinja_template and dynamo_config.use_sglang_tokenizer:
        logging.error(
            "Cannot use --custom-jinja-template and --use-sglang-tokenizer together. "
            "--custom-jinja-template requires Dynamo's preprocessor to apply the template, "
            "while --use-sglang-tokenizer bypasses Dynamo's preprocessor entirely."
            "If you want to use the SGLang tokenizer with a custom chat template, "
            "please use the --chat-template argument from SGLang."
        )
        sys.exit(1)

    # Replaces any environment variables or home dir (~) to get absolute path
    expanded_template_path = None
    if dynamo_config.custom_jinja_template:
        expanded_template_path = os.path.expandvars(
            os.path.expanduser(dynamo_config.custom_jinja_template)
        )
        # Validate custom Jinja template file exists
        if not os.path.isfile(expanded_template_path):
            raise FileNotFoundError(
                f"Custom Jinja template file not found: {expanded_template_path}"
            )

    model_path = parsed_args.model_path

    # --served-model-name may pack several names (whitespace-/comma-separated);
    # the first is the primary, the rest are aliases. Split BEFORE the
    # model_path fallback so a model path containing whitespace doesn't produce
    # spurious aliases.
    served_names = split_served_model_names(parsed_args.served_model_name)
    if served_names:
        parsed_args.served_model_name = served_names[0]
        dynamo_config.served_model_aliases = served_names[1:]
        if served_names[1:]:
            logging.info(
                "Multi-name registration: primary=%r, aliases=%s",
                served_names[0],
                served_names[1:],
            )

    if needs_local_model_path(model_path) and (
        not served_names or ":" in served_names[0]
    ):
        raise ValueError(
            "NGC models require a served model name without ':' in SGLang. "
            "Pass --served-model-name my-model."
        )

    # Name the model — falls back to model_path only if neither
    # --served-model-name nor an env var supplied one.
    if not parsed_args.served_model_name:
        parsed_args.served_model_name = model_path
    # Download the model if necessary using modelexpress.
    # For HF names we don't set `parsed_args.model_path` to the local path
    # fetch_model returns, because sglang will send this to its pipeline-parallel
    # workers, which may not have the local path.
    # sglang will attempt to download the model again, but find it in the HF cache.
    # sglang cannot resolve `ngc://` names, so those use the local path instead;
    # every worker needs that path (ideally via a shared folder).
    if should_fetch_model(parsed_args, model_path):
        local_path = await fetch_model(model_path)
        if needs_local_model_path(model_path):
            dynamo_config.model_source_uri = model_path
            parsed_args.model_path = model_path = local_path

    snapshot_enabled = is_snapshot_enabled()
    if snapshot_enabled:
        configure_snapshot_capture_env()
        # SGLang reads these raw fields before late resolution, so snapshot mode
        # must set them before ServerArgs creation.
        parsed_args.enable_memory_saver = True
        parsed_args.enable_forward_pass_metrics = False

    # TODO: sglang downloads the model in `from_cli_args`, which means we had to
    # fetch_model (download the model) here, in `parse_args`. `parse_args` should not
    # contain code to download a model, it should only parse the args.

    # For diffusion/video workers, create a minimal dummy ServerArgs since diffusion
    # doesn't use transformer models or sglang Engine - it uses DiffGenerator directly
    image_diffusion_worker = dynamo_config.image_diffusion_worker
    video_generation_worker = dynamo_config.video_generation_worker

    # ServerArgs is read-only after resolution, so apply Dynamo defaults first.
    # DYN_GMS_USE_V1 is operator-injected (env-only, like DYN_SNAPSHOT_CONTROL_DIR).
    if os.environ.get("DYN_GMS_USE_V1") == "true":
        if getattr(parsed_args, "load_format", None) == "gms":
            raise ValueError(
                "DYN_GMS_USE_V1=true cannot be combined with --load-format gms"
            )
        parsed_args.enable_memory_saver = True

    fpm_source = _forward_pass_metrics_source(dynamo_config)
    if (
        not snapshot_enabled
        and fpm_source
        and not getattr(parsed_args, "enable_forward_pass_metrics", False)
    ):
        parsed_args.enable_forward_pass_metrics = True
        logging.info("Enabled forward_pass_metrics from %s", fpm_source)

    if (
        parsed_args.dllm_algorithm
        and getattr(parsed_args, "max_running_requests", None) is None
    ):
        parsed_args.max_running_requests = 8
        logging.info("Defaulting max_running_requests to 8 for diffusion worker")

    if image_diffusion_worker or video_generation_worker:
        worker_type = (
            "image diffusion" if image_diffusion_worker else "video generation"
        )
        logging.info(
            f"{worker_type.title()} worker detected with model: {model_path}, creating minimal ServerArgs stub"
        )
        # Create a minimal ServerArgs-like object that bypasses model config loading
        # Diffusion/video workers don't actually use ServerArgs - they use DiffGenerator
        import types

        server_args = types.SimpleNamespace()
        # Copy over any attrs that might be needed, but avoid triggering __post_init__
        server_args.model_path = model_path
        server_args.served_model_name = parsed_args.served_model_name
        server_args.enable_metrics = getattr(parsed_args, "enable_metrics", False)
        server_args.log_level = getattr(parsed_args, "log_level", "info")
        server_args.kv_events_config = getattr(parsed_args, "kv_events_config", None)
        server_args.tp_size = getattr(parsed_args, "tp_size", 1)
        server_args.dp_size = getattr(parsed_args, "dp_size", 1)
        # DiffGenerator calls this ``master_port``. Preserve SGLang's existing
        # --nccl-port CLI value on the lightweight diffusion config so the init
        # path can map a test-allocated port into torch.distributed.
        server_args.nccl_port = getattr(parsed_args, "nccl_port", None)
        # _diffusion_generator_kwargs forwards dist_timeout to DiffGenerator;
        # without this copy the stub never carries it and --dist-timeout is
        # silently dropped for diffusion workers.
        server_args.dist_timeout = getattr(parsed_args, "dist_timeout", None)
        server_args.speculative_algorithm = None
        server_args.disaggregation_mode = None
        server_args.dllm_algorithm = False
        server_args.load_format = None
        server_args.enable_trace = getattr(parsed_args, "enable_trace", False)
        server_args.enable_forward_pass_metrics = getattr(
            parsed_args, "enable_forward_pass_metrics", False
        )
        logging.info(
            f"Created stub ServerArgs for {worker_type}: model_path={server_args.model_path}"
        )
    else:
        # Dynamo expects disjoint output_ids; ServerArgs is read-only after resolution.
        parsed_args.incremental_streaming_output = True
        # SGLang's PortArgs.init_new reads the raw tokenizer_worker_num; setting
        # only the resolved value leaves the leader without a tokenizer IPC socket.
        gateway_count = effective_gateway_workers(parsed_args, dynamo_config)
        if gateway_count > 1 and parsed_args.tokenizer_worker_num != gateway_count:
            parsed_args.tokenizer_worker_num = gateway_count
        parsed_args.kv_events_config = kv_events_config_with_dynamo_format(
            parsed_args.kv_events_config
        )
        server_args = ServerArgs.from_cli_args(parsed_args)
        _default_cuda_coredump_wait(server_args)

    if getattr(server_args, "schedule_low_priority_values_first", False):
        raise ValueError(
            "--schedule-low-priority-values-first is not supported in Dynamo's "
            "SGLang integration. Dynamo normalizes request priority so higher "
            "values are always higher priority at the API layer."
        )

    if getattr(server_args, "default_chat_template_kwargs", None):
        raise ValueError(
            "--default-chat-template-kwargs has no effect on a Dynamo worker, because "
            "the Dynamo frontend renders the chat template. Set "
            "--default-chat-template-kwargs on the frontend (python -m dynamo.frontend)."
        )

    backend_from_cli = _attention_backend_from_cli(parsed_args)
    _validate_ergo_worker_tokenizer(server_args)
    _validate_ergo_worker_parsers(server_args)
    _validate_dcp_attention_backend(server_args, backend_from_cli=backend_from_cli)

    if dynamo_config.use_sglang_tokenizer:
        warnings.warn(
            "--use-sglang-tokenizer is deprecated and will be removed in a future "
            "release. Use '--dyn-chat-processor sglang' on the frontend instead, "
            "which provides the same SGLang-native pre/post processing with KV "
            "router support.",
            FutureWarning,
            stacklevel=2,
        )
        logging.info("Using SGLang's built in tokenizer")
    else:
        logging.info("Using dynamo's built in tokenizer")

    # Derive use_kv_events from server_args.kv_events_config
    # Check that kv_events_config exists AND publisher is not "null" ("zmq" or any future publishers)
    use_kv_events = False
    if server_args.kv_events_config:
        try:
            kv_cfg = json.loads(server_args.kv_events_config)
            use_kv_events = kv_cfg.get("publisher", "null") != "null"
        except json.JSONDecodeError:
            logging.warning(
                f"Failed to parse kv_events_config: {server_args.kv_events_config}"
            )
    logging.info(
        f"Derived use_kv_events={use_kv_events} from kv_events_config={server_args.kv_events_config}"
    )

    # Auto-detect diffusion worker mode if dllm_algorithm
    diffusion_worker = server_args.dllm_algorithm is not None

    dynamo_config.namespace = parsed_namespace
    dynamo_config.component = parsed_component_name
    dynamo_config.endpoint = parsed_endpoint_name
    dynamo_config.custom_jinja_template = expanded_template_path
    dynamo_config.diffusion_worker = diffusion_worker
    dynamo_config.use_kv_events = use_kv_events

    logging.debug(f"Dynamo configs: {dynamo_config}")
    _export_output_token_limit(dynamo_config.max_output_tokens)

    return Config(
        server_args, dynamo_config, attention_backend_from_cli=backend_from_cli
    )


@contextlib.contextmanager
def reserve_free_port(host: str = "localhost") -> Generator[int, None, None]:
    """Find and reserve a free port until context exits.

    Args:
        host: Host address to bind to.

    Yields:
        Available port number.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, 0))
        _, port = sock.getsockname()
        yield port
    finally:
        sock.close()


def _reserve_disaggregation_bootstrap_port() -> int:
    """Reserve a unique port for disaggregation bootstrap.

    Returns:
        Available port number.
    """
    with reserve_free_port() as port:
        return port
