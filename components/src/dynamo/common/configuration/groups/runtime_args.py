# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo runtime configuration ArgGroup."""

import argparse
import logging
import os
from importlib.metadata import version as distribution_version
from typing import List, Literal, Optional

import msgspec
from packaging.version import Version

from dynamo._core import get_reasoning_parser_names, get_tool_parser_names
from dynamo.common.configuration.arg_group import ArgGroup
from dynamo.common.configuration.config_base import ConfigBase
from dynamo.common.configuration.utils import (
    add_argument,
    add_negatable_bool_argument,
    env_or_default,
)
from dynamo.common.utils.namespace import get_worker_namespace
from dynamo.common.utils.output_modalities import OutputModality

logger = logging.getLogger(__name__)
# Canonical variable the backend admission gate reads for its full-request
# limit; it outranks the legacy DYN_ENGINE_REQUEST_LIMIT alias.
_ENGINE_REQUEST_LIMIT_ENV = "DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT"
_FPM_TRACE_VALUES = {"1", "0", "true", "false", "on", "off", "yes", "no"}

# Parser selectors that still work but are scheduled for removal, mapped to the
# name to configure instead. `muse` predates Muse Spark Open and selects only
# Muse Glimmer; the frontend emits the matching warning at model registration.
_DEPRECATED_PARSER_ALIASES: dict[str, str] = {"muse": "muse_glimmer"}
_fpm_trace_invalid_warning_emitted = False


class StructuralTagConfig(msgspec.Struct, forbid_unknown_fields=True):
    scope: Literal["auto", "always"] = "always"
    schema: Literal["auto", "strict"] = "auto"
    allow_tool_calls_with_structured_output: bool = False
    exclude_special_tokens: Optional[bool] = None
    reasoning_boundary: Literal["auto", "structural_tag", "backend"] = "auto"
    tool_arguments_any_order: bool = False


_STRUCTURAL_TAG_CONFIG_DECODER = msgspec.json.Decoder(type=StructuralTagConfig)


def _parse_structural_tag(value: str) -> StructuralTagConfig | bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return StructuralTagConfig()
    if normalized in {"false", "0", "no", "off"}:
        return False
    try:
        return _STRUCTURAL_TAG_CONFIG_DECODER.decode(value)
    except msgspec.DecodeError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


class DynamoRuntimeConfig(ConfigBase):
    """Configuration for Dynamo runtime (common across all backends)."""

    namespace: str
    endpoint: Optional[str] = None
    # Exact endpoint that owns this worker's KV event and recovery state. None
    # maps KV state to the serving endpoint and does not change request routing.
    kv_state_endpoint: Optional[str] = None
    discovery_backend: str
    request_plane: str
    response_plane: Optional[str] = None
    event_plane: Optional[str] = None
    fpm_trace: bool = False
    connector: list[str]
    enable_local_indexer: bool = True

    dyn_tool_call_parser: Optional[str] = None
    dyn_reasoning_parser: Optional[str] = None
    dyn_default_thinking_mode: Optional[str] = None
    exclude_tools_when_tool_choice_none: bool = True
    dyn_enable_structural_tag: Optional[bool] = None
    dyn_structural_tag_scope: Optional[Literal["auto", "always"]] = None
    dyn_structural_tag_schema: Optional[Literal["auto", "strict"]] = None
    dyn_structural_tag: Optional[StructuralTagConfig | bool] = None
    structural_tag: Optional[dict[str, object]] = None
    custom_jinja_template: Optional[str] = None
    endpoint_types: str
    dump_config_to: Optional[str] = None
    multimodal_embedding_cache_capacity_gb: float
    multimodal_embedding_cache_publisher: bool = False
    output_modalities: List[str]
    media_output_fs_url: str = "file:///tmp/dynamo_media"
    media_output_http_url: Optional[str] = None
    # Raw `--health-check-payload` value (JSON object string or `@/path/to/file.json`).
    # Honored only by the unified backend's `Worker`, where it overrides the engine's
    # default `health_check_payload()` for the runtime canary.
    health_check_payload: Optional[str] = None
    # Explicit --engine-request-limit for the backend admission gate, per DP
    # rank. None leaves the gate on its environment settings, unlimited by
    # default; validate() exports a set value, which the gate reads from the
    # process environment when it is created (see
    # lib/backends/common/src/admission_gate.rs).
    engine_request_limit: Optional[int] = None
    max_output_tokens: Optional[int] = None
    tcp_tls_cert_path: Optional[str] = None
    tcp_tls_key_path: Optional[str] = None
    tcp_tls_ca_cert_path: Optional[str] = None
    tcp_tls_insecure: bool = False
    tcp_tls_server_name: Optional[str] = None
    tcp_tls_handshake_timeout_secs: Optional[int] = None
    tcp_tls_client_cert_path: Optional[str] = None
    tcp_tls_client_key_path: Optional[str] = None
    tcp_tls_client_ca_cert_path: Optional[str] = None
    nats_tls_ca_cert_path: Optional[str] = None
    nats_tls_insecure: bool = False
    nats_tls_client_cert_path: Optional[str] = None
    nats_tls_client_key_path: Optional[str] = None

    def validate(self) -> None:
        self.namespace = get_worker_namespace(self.namespace)
        self.structural_tag = resolve_structural_tag_config(self)
        for flag, value in (
            ("--dyn-tool-call-parser", self.dyn_tool_call_parser),
            ("--dyn-reasoning-parser", self.dyn_reasoning_parser),
        ):
            replacement = _DEPRECATED_PARSER_ALIASES.get(value or "")
            if replacement is not None:
                logger.warning(
                    "%s=%s is a deprecated alias of %s and will be removed in a "
                    "future release; configure %s instead. Muse Spark Open is a "
                    "different parser: muse_spark_open.",
                    flag,
                    value,
                    replacement,
                    replacement,
                )

        # The Rust FPM sink reads this setting from the process environment.
        # Canonicalize the resolved CLI/env value before the runtime or backend
        # child processes are created so --fpm-trace and --no-fpm-trace apply to
        # both the Python instrumentation and the Rust persistence layer.
        if self.fpm_trace or "DYN_FPM_TRACE" in os.environ:
            raw_fpm_trace = os.environ.get("DYN_FPM_TRACE")
            if (
                raw_fpm_trace is not None
                and raw_fpm_trace.strip().lower() not in _FPM_TRACE_VALUES
                and not self.fpm_trace
                and "DYN_FORWARDPASS_METRIC_PORT" not in os.environ
            ):
                global _fpm_trace_invalid_warning_emitted
                if not _fpm_trace_invalid_warning_emitted:
                    _fpm_trace_invalid_warning_emitted = True
                    logger.warning(
                        "Invalid DYN_FPM_TRACE value %r; expected one of 1/0, "
                        "true/false, on/off, or yes/no. FPM tracing is disabled "
                        "for this worker.",
                        raw_fpm_trace,
                    )
            os.environ["DYN_FPM_TRACE"] = "1" if self.fpm_trace else "0"

        self._validate_output_modalities()

        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("--max-output-tokens must be a positive integer")

        # Fail at startup on an invalid DYN_MM_* value, not on every request.
        # Imported here: dynamo.common.http imports this configuration package.
        from dynamo.common.http.url_validator import UrlValidationPolicy

        UrlValidationPolicy.from_env()

        if self.engine_request_limit is not None:
            if self.engine_request_limit <= 0:
                raise ValueError(
                    f"--engine-request-limit must be a positive integer, got {self.engine_request_limit}"
                )
            # An explicit flag outranks both environment names, so it replaces
            # the canonical one, which the gate reads ahead of the legacy alias.
            os.environ[_ENGINE_REQUEST_LIMIT_ENV] = str(self.engine_request_limit)

        if self.response_plane is not None:
            os.environ["DYN_RESPONSE_PLANE"] = self.response_plane

        # Propagate TCP TLS CLI flags to env vars so the Rust runtime picks them up.
        if self.tcp_tls_cert_path:
            os.environ["DYN_TCP_TLS_CERT_PATH"] = self.tcp_tls_cert_path
        if self.tcp_tls_key_path:
            os.environ["DYN_TCP_TLS_KEY_PATH"] = self.tcp_tls_key_path
        if self.tcp_tls_ca_cert_path:
            os.environ["DYN_TCP_TLS_CA_CERT_PATH"] = self.tcp_tls_ca_cert_path
        if self.tcp_tls_insecure:
            os.environ["DYN_TCP_TLS_INSECURE"] = "1"
        else:
            os.environ.pop("DYN_TCP_TLS_INSECURE", None)
        if self.tcp_tls_server_name:
            os.environ["DYN_TCP_TLS_SERVER_NAME"] = self.tcp_tls_server_name
        if self.tcp_tls_handshake_timeout_secs is not None:
            if self.tcp_tls_handshake_timeout_secs <= 0:
                raise ValueError(
                    f"--tcp-tls-handshake-timeout must be a positive integer, got {self.tcp_tls_handshake_timeout_secs}"
                )
            os.environ["DYN_TCP_TLS_HANDSHAKE_TIMEOUT_SECS"] = str(
                self.tcp_tls_handshake_timeout_secs
            )
        # TCP mTLS: client identity presented to the server, and the CA the
        # server uses to verify client certificates.
        if self.tcp_tls_client_cert_path:
            os.environ["DYN_TCP_TLS_CLIENT_CERT_PATH"] = self.tcp_tls_client_cert_path
        if self.tcp_tls_client_key_path:
            os.environ["DYN_TCP_TLS_CLIENT_KEY_PATH"] = self.tcp_tls_client_key_path
        if self.tcp_tls_client_ca_cert_path:
            os.environ[
                "DYN_TCP_TLS_CLIENT_CA_CERT_PATH"
            ] = self.tcp_tls_client_ca_cert_path

        # Propagate NATS TLS CLI flags.
        if self.nats_tls_ca_cert_path:
            os.environ["NATS_TLS_CA_CERT_PATH"] = self.nats_tls_ca_cert_path
        if self.nats_tls_insecure:
            os.environ["NATS_TLS_INSECURE"] = "1"
        else:
            os.environ.pop("NATS_TLS_INSECURE", None)
        # NATS mTLS: client identity presented to the NATS server.
        if self.nats_tls_client_cert_path:
            os.environ["NATS_TLS_CLIENT_CERT_PATH"] = self.nats_tls_client_cert_path
        if self.nats_tls_client_key_path:
            os.environ["NATS_TLS_CLIENT_KEY_PATH"] = self.nats_tls_client_key_path

    def _validate_output_modalities(self) -> None:
        """Validate --output-modalities values."""
        if not self.output_modalities:
            return
        valid = OutputModality.valid_names()
        normalized = [m.lower() for m in self.output_modalities]
        invalid = [m for m in normalized if m not in valid]
        if invalid:
            raise ValueError(
                f"Invalid output modality: {', '.join(invalid)}. "
                f"Valid options are: {', '.join(sorted(valid))}"
            )


# For simplicity, we do not prepend "dyn-" unless it's absolutely necessary. These are
# exemplary exceptions:
# - To avoid name conflicts with different backends, prefix "dyn-" for dynamo specific
#   args.
class DynamoRuntimeArgGroup(ArgGroup):
    """Dynamo runtime configuration parameters (common to all backends)."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add Dynamo runtime arguments to parser."""
        g = parser.add_argument_group("Dynamo Runtime Options")

        add_argument(
            g,
            flag_name="--namespace",
            env_var="DYN_NAMESPACE",
            default="dynamo",
            help="Dynamo namespace. If DYN_NAMESPACE_WORKER_SUFFIX is set, "
            "'-{suffix}' is appended to support multiple worker pools",
        )
        add_argument(
            g,
            flag_name="--endpoint",
            env_var="DYN_ENDPOINT",
            default=None,
            help="Dynamo endpoint string in 'dyn://namespace.component.endpoint' format. Example: dyn://dynamo.backend.generate.",
        )
        add_argument(
            g,
            flag_name="--kv-state-endpoint",
            env_var="DYN_KV_STATE_ENDPOINT",
            default=None,
            help="Endpoint identity that owns this worker's KV event and recovery state. Defaults to the serving endpoint.",
        )
        add_argument(
            g,
            flag_name="--discovery-backend",
            env_var="DYN_DISCOVERY_BACKEND",
            default="etcd",
            help="Discovery backend: kubernetes (K8s API), etcd (distributed KV), file (local filesystem), mem (in-memory). Etcd uses the ETCD_* env vars (e.g. ETCD_ENDPOINTS) for connection details. File uses root dir from env var DYN_FILE_KV or defaults to $TMPDIR/dynamo_store_kv.",
            choices=["kubernetes", "etcd", "file", "mem"],
        )
        add_argument(
            g,
            flag_name="--request-plane",
            env_var="DYN_REQUEST_PLANE",
            default="tcp",
            help="Determines how requests are distributed from routers to workers. 'tcp' is fastest.",
            choices=["tcp", "nats"],
        )
        add_argument(
            g,
            flag_name="--response-plane",
            env_var="DYN_RESPONSE_PLANE",
            default=None,
            help=(
                "Select the response transport. Frontend and workers must match. "
                "When unset, the runtime uses velo. velo has no TLS, so it falls "
                "back to tcp while any DYN_TCP_TLS_*_PATH setting is present or "
                "DYN_TCP_TLS_INSECURE is true."
            ),
            choices=["tcp", "quic", "velo"],
        )
        add_argument(
            g,
            flag_name="--event-plane",
            env_var="DYN_EVENT_PLANE",
            default=None,
            help="Determines how events are published. If unset, defaults to 'zmq' for "
            "all discovery backends. Set to 'nats' to use a NATS-based event plane.",
            choices=["nats", "zmq"],
        )
        add_negatable_bool_argument(
            g,
            flag_name="--fpm-trace",
            env_var="DYN_FPM_TRACE",
            default=False,
            help="Persist backend forward-pass metrics to rotating gzip JSONL trace files. Also enables the backend FPM instrumentation required to produce those records.",
        )
        add_argument(
            g,
            flag_name="--connector",
            env_var="DYN_CONNECTOR",
            default=[],
            help="[Deprecated for vLLM] Use --kv-transfer-config instead. TensorRT-LLM supports only none; KVBM integration has been removed.",
            nargs="*",
        )

        # Optional: tool/reasoning parsers (choices from dynamo._core when available)
        add_argument(
            g,
            flag_name="--dyn-tool-call-parser",
            env_var="DYN_TOOL_CALL_PARSER",
            default=None,
            help="Tool call parser name for the model.",
            choices=get_tool_parser_names(),
        )
        add_argument(
            g,
            flag_name="--dyn-reasoning-parser",
            env_var="DYN_REASONING_PARSER",
            default=None,
            help="Reasoning parser name for the model. If not specified, no reasoning parsing is performed.",
            choices=get_reasoning_parser_names(),
        )
        add_argument(
            g,
            flag_name="--dyn-default-thinking-mode",
            env_var="DYN_DEFAULT_THINKING_MODE",
            default=None,
            choices=["enabled", "disabled"],
            help="Deployment-level default thinking mode for chat templates. "
            "Client request thinking, reasoning_effort, chat_template_args, or "
            "chat_template_kwargs values override this default.",
        )
        # NOTE: This flag also exists in FrontendArgGroup (frontend_args.py).
        # Both definitions are needed: this one controls the Rust-native chat
        # template path (oai.rs), while the frontend copy controls the Python
        # processors (vllm_processor / sglang_processor) which parse arguments
        # independently via FrontendConfig.
        add_negatable_bool_argument(
            g,
            flag_name="--exclude-tools-when-tool-choice-none",
            env_var="DYN_EXCLUDE_TOOLS_WHEN_TOOL_CHOICE_NONE",
            default=True,
            help="Exclude tool definitions from the chat template when tool_choice='none'. "
            "Prevents models from generating raw XML tool calls in the content field.",
        )
        g.add_argument(
            "--dyn-enable-structural-tag",
            action=argparse.BooleanOptionalAction,
            default=env_or_default("DYN_ENABLE_STRUCTURAL_TAG", None, value_type=bool),
            help=argparse.SUPPRESS,
        )
        g.add_argument(
            "--dyn-structural-tag-scope",
            default=env_or_default("DYN_STRUCTURAL_TAG_SCOPE", None, value_type=str),
            choices=["auto", "always"],
            help=argparse.SUPPRESS,
        )
        g.add_argument(
            "--dyn-structural-tag-schema",
            default=env_or_default("DYN_STRUCTURAL_TAG_SCHEMA", None, value_type=str),
            choices=["auto", "strict"],
            help=argparse.SUPPRESS,
        )
        add_argument(
            g,
            flag_name="--dyn-structural-tag",
            env_var="DYN_STRUCTURAL_TAG",
            default=None,
            arg_type=_parse_structural_tag,
            nargs="?",
            const="true",
            help="Configure default-on structural tag guided decoding with a JSON object, "
            "or pass false to disable optional guidance. Rust retains native tags for "
            "Kimi K2 required/named and Kimi K3 named choices; Python vLLM and SGLang "
            "respect the opt-out. Schema auto enforces strict omitted or true; schema "
            "strict enforces every tool, overriding strict=false. Unsupported schema "
            "constructs can cause backend grammar compilation errors.",
        )
        add_argument(
            g,
            flag_name="--custom-jinja-template",
            env_var="DYN_CUSTOM_JINJA_TEMPLATE",
            default=None,
            help="Path to a custom Jinja template file to override the model's default chat template. This template will take precedence over any template found in the model repository.",
        )

        add_argument(
            g,
            flag_name="--endpoint-types",
            env_var="DYN_ENDPOINT_TYPES",
            default="chat,completions",
            obsolete_flag="--dyn-endpoint-types",
            help="Comma-separated list of endpoint types to enable. Options: "
            "'chat', 'completions', or 'none'. Use 'completions' for models "
            "without chat templates. Use 'none' for topology-only workers "
            "fronted by another Dynamo service. vLLM also accepts 'realtime' "
            "for /v1/realtime, served with the other types by one engine.",
        )

        add_argument(
            g,
            flag_name="--dump-config-to",
            env_var="DYN_DUMP_CONFIG_TO",
            default=None,
            help="Dump resolved configuration to the specified file path.",
        )

        add_argument(
            g,
            flag_name="--multimodal-embedding-cache-capacity-gb",
            env_var="DYN_MULTIMODAL_EMBEDDING_CACHE_CAPACITY_GB",
            default=0,
            arg_type=float,
            help="Capacity of the multimodal embedding cache in GB. 0 = disabled.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--multimodal-embedding-cache-publisher",
            env_var="DYN_MULTIMODAL_EMBEDDING_CACHE_PUBLISHER",
            default=False,
            help="Enable the multimodal embedding cache publisher. Useful when using KV-aware routing. "
            "Not needed for round-robin routing or single-GPU / aggregated deployments.",
        )

        add_argument(
            g,
            flag_name="--output-modalities",
            env_var="DYN_OUTPUT_MODALITIES",
            default=["text"],
            help="Output modalities for omni/diffusion mode (e.g., --output-modalities text image audio video).",
            nargs="*",
        )

        # Media storage (generated images and videos)
        add_argument(
            g,
            flag_name="--media-output-fs-url",
            env_var="DYN_MEDIA_OUTPUT_FS_URL",
            default="file:///tmp/dynamo_media",
            help="Filesystem URL for storing generated images and videos (e.g. file:///tmp/dynamo_media, s3://bucket/path).",
        )
        add_argument(
            g,
            flag_name="--media-output-http-url",
            env_var="DYN_MEDIA_OUTPUT_HTTP_URL",
            default=None,
            help="Base URL for rewriting media file paths in responses (e.g. http://localhost:8000/media). If unset, returns raw filesystem paths.",
        )

        add_argument(
            g,
            flag_name="--health-check-payload",
            env_var="DYN_HEALTH_CHECK_PAYLOAD",
            default=None,
            help="Override the runtime health-check canary payload. Accepts a JSON "
            'object (e.g. \'{"token_ids": [1], "stop_conditions": {"max_tokens": 1}}\') '
            "or '@/path/to/payload.json'. Takes precedence over the engine's "
            "default health_check_payload(). Unified backend only.",
        )

        # Backend admission full-request limit. Registered without an
        # environment default: the gate itself resolves the canonical variable,
        # then the legacy alias, and is otherwise unlimited, so only an explicit
        # flag is set here, and validate() exports it ahead of both variables.
        g.add_argument(
            "--engine-request-limit",
            dest="engine_request_limit",
            type=int,
            default=None,
            help="Maximum concurrent engine requests admitted by the backend "
            "admission gate per DP rank, each held from admission until the "
            "request finishes. Setting it enables backend admission control. "
            "Takes precedence over both environment variables.\n"
            f"env var: {_ENGINE_REQUEST_LIMIT_ENV} (legacy alias: "
            "DYN_ENGINE_REQUEST_LIMIT) | default: unlimited; backend admission "
            "control stays disabled unless an engine limit is set",
        )

        add_argument(
            g,
            flag_name="--max-output-tokens",
            env_var="DYN_OUTPUT_TOKEN_LIMIT",
            default=None,
            arg_type=int,
            help="Worker-side output token ceiling for vLLM, SGLang, and "
            "TensorRT-LLM. Smaller client budgets are honored; larger budgets "
            "are clamped. Disabled by default.",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-cert-path",
            env_var="DYN_TCP_TLS_CERT_PATH",
            default=None,
            help="Path to PEM certificate for the TCP server.",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-key-path",
            env_var="DYN_TCP_TLS_KEY_PATH",
            default=None,
            help="Path to PEM private key for the TCP server certificate.",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-ca-cert-path",
            env_var="DYN_TCP_TLS_CA_CERT_PATH",
            default=None,
            help="Path to PEM CA certificate used by this node to verify the TCP peer's certificate.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--tcp-tls-insecure",
            env_var="DYN_TCP_TLS_INSECURE",
            default=False,
            help="Disable TCP TLS certificate verification. For local development only.",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-server-name",
            env_var="DYN_TCP_TLS_SERVER_NAME",
            default=None,
            help="Override TLS SNI server name for TCP connections (useful when connecting by IP).",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-handshake-timeout",
            env_var="DYN_TCP_TLS_HANDSHAKE_TIMEOUT_SECS",
            default=None,
            arg_type=int,
            dest="tcp_tls_handshake_timeout_secs",
            help="TLS handshake timeout in seconds (default: 3).",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-client-cert-path",
            env_var="DYN_TCP_TLS_CLIENT_CERT_PATH",
            default=None,
            help="Path to PEM client certificate presented to the TCP server for mTLS.",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-client-key-path",
            env_var="DYN_TCP_TLS_CLIENT_KEY_PATH",
            default=None,
            help="Path to PEM private key for the TCP client certificate (mTLS).",
        )

        add_argument(
            g,
            flag_name="--tcp-tls-client-ca-cert-path",
            env_var="DYN_TCP_TLS_CLIENT_CA_CERT_PATH",
            default=None,
            help="Path to PEM CA certificate the TCP server uses to verify client "
            "certificates. When set, clients must present a trusted certificate (mTLS enforced).",
        )

        add_argument(
            g,
            flag_name="--nats-tls-ca-cert-path",
            env_var="NATS_TLS_CA_CERT_PATH",
            default=None,
            help="Path to PEM CA certificate for verifying the NATS server.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--nats-tls-insecure",
            env_var="NATS_TLS_INSECURE",
            default=False,
            help="Disable NATS TLS certificate verification. For local development only.",
        )

        add_argument(
            g,
            flag_name="--nats-tls-client-cert-path",
            env_var="NATS_TLS_CLIENT_CERT_PATH",
            default=None,
            help="Path to PEM client certificate presented to the NATS server for mTLS.",
        )

        add_argument(
            g,
            flag_name="--nats-tls-client-key-path",
            env_var="NATS_TLS_CLIENT_KEY_PATH",
            default=None,
            help="Path to PEM private key for the NATS client certificate (mTLS).",
        )


def _validate_xgrammar_any_order_support() -> None:
    xgrammar_version = Version(distribution_version("xgrammar"))
    if xgrammar_version < Version("0.2.3"):
        raise ValueError(
            "tool_arguments_any_order requires XGrammar >= 0.2.3; "
            f"found {xgrammar_version}"
        )


def resolve_structural_tag_config(
    runtime_config: DynamoRuntimeConfig,
) -> Optional[dict[str, object]]:
    """Normalize the public setting and hidden legacy flags."""

    structural_tag_setting = runtime_config.dyn_structural_tag
    if structural_tag_setting is True:
        structural_tag_setting = StructuralTagConfig()
    legacy_enable = runtime_config.dyn_enable_structural_tag
    legacy_scope = runtime_config.dyn_structural_tag_scope
    legacy_schema = runtime_config.dyn_structural_tag_schema

    legacy_options = []
    if legacy_enable is not None:
        legacy_options.append(
            "--dyn-enable-structural-tag"
            if legacy_enable
            else "--no-dyn-enable-structural-tag"
        )
    if legacy_scope is not None:
        legacy_options.append("--dyn-structural-tag-scope")
    if legacy_schema is not None:
        legacy_options.append("--dyn-structural-tag-schema")
    if legacy_options:
        logger.warning(
            "%s deprecated; use --dyn-structural-tag instead",
            ", ".join(legacy_options),
        )

    if structural_tag_setting is not None:
        enabled = structural_tag_setting is not False
        conflicting_options = []
        if legacy_enable is not None and legacy_enable != enabled:
            conflicting_options.append(
                "--dyn-enable-structural-tag"
                if legacy_enable
                else "--no-dyn-enable-structural-tag"
            )
        if legacy_scope is not None:
            conflicting_options.append("--dyn-structural-tag-scope")
        if legacy_schema is not None:
            conflicting_options.append("--dyn-structural-tag-schema")
        if conflicting_options:
            raise ValueError(
                "--dyn-structural-tag cannot be combined with legacy option(s): "
                + ", ".join(conflicting_options)
            )
        if not enabled:
            return None
        if (
            isinstance(structural_tag_setting, StructuralTagConfig)
            and structural_tag_setting.tool_arguments_any_order
        ):
            _validate_xgrammar_any_order_support()
        return msgspec.to_builtins(structural_tag_setting)

    if legacy_enable is False:
        return None

    return msgspec.to_builtins(
        StructuralTagConfig(
            scope=legacy_scope if legacy_scope is not None else "always",
            schema=legacy_schema if legacy_schema is not None else "auto",
        )
    )
