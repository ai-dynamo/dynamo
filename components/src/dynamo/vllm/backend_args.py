# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo vLLM wrapper configuration ArgGroup."""

import argparse
import json
import logging
import math
import os
import warnings
from typing import List, Optional, Union

from dynamo.common.configuration.arg_group import ArgGroup
from dynamo.common.configuration.config_base import ConfigBase
from dynamo.common.configuration.groups.frontend_decoding_args import (
    add_frontend_decoding_arg,
)
from dynamo.common.configuration.utils import (
    Deprecated,
    add_argument,
    add_negatable_bool_argument,
    parse_bool,
)
from dynamo.common.utils.nixl_telemetry import (
    PROMETHEUS_EXPORTER,
    PROMETHEUS_MP_EXPORTER,
    nixl_prometheus_base_port,
)

from . import __version__
from .benchmark_points import (
    BENCHMARK_MODES,
    FPM_POWER_MIN_WINDOW_S,
    BenchmarkMode,
    BenchmarkPoints,
    load_benchmark_points_file,
)
from .constants import DisaggregationMode, EmbeddingTransferMode

logger = logging.getLogger(__name__)
PREFILL_DECODE_DISAGGREGATION_MODE = "pd"
MAX_PORT = 65535


def _configured_artifact_router_profile(
    configured: str | None,
) -> tuple[tuple[int, int, int], ...]:
    if configured is None:
        return ()
    from dynamo.artifacts.vllm.capture import _validated_router_profile

    try:
        return _validated_router_profile(json.loads(configured))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid --artifact-router-profile / DYNAMO_ARTIFACT_ROUTER_PROFILE: {exc}"
        ) from exc


def _configured_fixed_port(env_name: str, *, default: int | None = None) -> int | None:
    """Return a configured fixed TCP port, ignoring disabled/invalid values."""
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    try:
        port = int(raw)
    except ValueError:
        return None
    return port if 0 < port <= MAX_PORT else None


def _is_intra_pod_failover_engine() -> bool:
    """Recognize the operator's cloned intra-pod engine containers."""
    engine_id = os.environ.get("ENGINE_ID")
    if engine_id is None or "FAILOVER_LOCK_PATH" not in os.environ:
        return False
    return os.environ.get("CONTAINER_NAME") == f"engine-{engine_id}"


def _warn_deprecated(message: str) -> None:
    logger.warning(message)
    warnings.warn(message, DeprecationWarning, stacklevel=3)


# Env vars of the removed multimodal role flags. The flags fail at argparse,
# but a leftover env var would otherwise be silently ignored and start the
# worker in the wrong role — reject it with the migration path instead.
_REMOVED_MULTIMODAL_ENV_VARS = {
    "DYN_VLLM_MULTIMODAL_ENCODE_WORKER": "--disaggregation-mode=encode",
    "DYN_VLLM_MULTIMODAL_WORKER": (
        "--disaggregation-mode=agg or --disaggregation-mode=prefill"
    ),
    "DYN_VLLM_MULTIMODAL_DECODE_WORKER": "--disaggregation-mode=decode",
}


def _reject_removed_multimodal_env_vars() -> None:
    for env_var, replacement in _REMOVED_MULTIMODAL_ENV_VARS.items():
        if os.environ.get(env_var, "").strip().lower() in ("true", "1", "yes", "on"):
            raise ValueError(
                f"{env_var} is no longer supported; use --enable-multimodal with "
                f"{replacement} (env: DYN_VLLM_ENABLE_MULTIMODAL, "
                "DYN_VLLM_DISAGGREGATION_MODE)."
            )


class _StoreExplicitBenchmarkOption(argparse.Action):
    """Store a value and remember that its new sampling option was explicit."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_explicit", True)


class DynamoVllmArgGroup(ArgGroup):
    """vLLM-specific Dynamo wrapper configuration (not native vLLM engine args)."""

    name = "dynamo-vllm"

    def add_arguments(self, parser) -> None:
        """Add Dynamo vLLM arguments to parser."""

        parser.add_argument(
            "--version", action="version", version=f"Dynamo Backend VLLM {__version__}"
        )
        g = parser.add_argument_group("Dynamo vLLM Options")

        add_argument(
            g,
            flag_name="--disaggregation-mode",
            env_var="DYN_VLLM_DISAGGREGATION_MODE",
            default=None,
            help="Worker disaggregation mode: 'agg' (default, aggregated), "
            "'pd' (combined prefill+decode worker), 'prefill' "
            "(prefill-only worker), 'decode' (decode-only worker), "
            "or 'encode' (multimodal encode worker).",
            choices=[PREFILL_DECODE_DISAGGREGATION_MODE]
            + [m.value for m in DisaggregationMode],
        )

        add_argument(
            g,
            flag_name="--artifact-router-profile",
            env_var="DYNAMO_ARTIFACT_ROUTER_PROFILE",
            default=None,
            help="JSON array of [router_id, expert_count, top_k] entries for generation-artifact route capture.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--systemone-serial",
            env_var="DYN_VLLM_SYSTEMONE_SERIAL",
            default=False,
            env_value_type=parse_bool,
            help=(
                "Opt in to decision scoring on a qualified serialized worker. "
                "Requires --max-num-seqs=1 and --logprobs-mode=raw_logprobs; "
                "does not change engine scheduling settings."
            ),
        )

        add_negatable_bool_argument(
            g,
            flag_name="--use-vllm-tokenizer",
            env_var="DYN_VLLM_USE_TOKENIZER",
            default=False,
            help=(
                "Use vLLM's tokenizer for pre- and post-processing. This "
                "bypasses Dynamo's preprocessor and only /v1/chat/completions "
                "will be available through the Dynamo frontend. Dedicated embedding "
                "workers currently ignore this option and use vLLM tokenization "
                "by default; set --embedding-frontend-tokenization to enable "
                "Dynamo frontend tokenization for text embeddings."
            ),
        )

        # Multimodal
        add_negatable_bool_argument(
            g,
            flag_name="--route-to-encoder",
            env_var="DYN_VLLM_ROUTE_TO_ENCODER",
            default=False,
            help="Enable routing to separate encoder workers for multimodal processing.",
        )
        add_negatable_bool_argument(
            g,
            flag_name="--enable-multimodal",
            env_var="DYN_VLLM_ENABLE_MULTIMODAL",
            default=False,
            help="Enable multimodal processing. If not set, none of the multimodal components can be used.",
        )
        # Select defaults used by RL-style token-in/token-out deployments.
        add_negatable_bool_argument(
            g,
            flag_name="--enable-rl",
            env_var="DYN_ENABLE_RL",
            default=False,
            help=(
                "Enable RL training support. Mirrors --enable-rl on the SGLang "
                "backend and selects RL-friendly vLLM defaults for TITO and "
                "per-token logprob parity."
            ),
        )
        add_argument(
            g,
            flag_name="--mm-prompt-template",
            env_var="DYN_VLLM_MM_PROMPT_TEMPLATE",
            default="USER: <image>\n<prompt> ASSISTANT:",
            help=(
                "Different multi-modal models expect the prompt to contain different special media prompts. "
                "The processor will use this argument to construct the final prompt. "
                "User prompt will replace '<prompt>' in the provided template. "
                "For example, if the user prompt is 'please describe the image' and the prompt template is "
                "'USER: <image> <prompt> ASSISTANT:', the resulting prompt is "
                "'USER: <image> please describe the image ASSISTANT:'."
            ),
        )

        add_frontend_decoding_arg(g, env_prefix="VLLM")

        add_argument(
            g,
            flag_name="--custom-encoder-class",
            env_var="DYN_CUSTOM_ENCODER_CLASS",
            default=None,
            help=(
                "Dotted module.ClassName path to a VisionEncoderBackend subclass. "
                "When set, the aggregated worker wraps it in the in-process "
                "AsyncVisionEncoder and runs encoder.encode(image_urls) for each "
                "multimodal request, bypassing vLLM's built-in multimodal "
                "processing. --model is passed verbatim to the backend's build(). "
                "Example: 'my_package.encoders.MyEncoder'."
            ),
        )

        add_argument(
            g,
            flag_name="--embedding-transfer-mode",
            env_var="DYN_VLLM_EMBEDDING_TRANSFER_MODE",
            default=EmbeddingTransferMode.NIXL_WRITE.value,
            help="Worker embedding transfer mode: 'local' (default, local file system), "
            "'nixl-write' (NIXL transfer with WRITE), or 'nixl-read' (NIXL transfer with READ).",
            choices=[m.value for m in EmbeddingTransferMode],
        )

        add_negatable_bool_argument(
            g,
            flag_name="--embedding-worker",
            env_var="DYN_VLLM_EMBEDDING_WORKER",
            default=False,
            help="Run as a text-embedding worker. Engine must be started with "
            "vLLM's --runner pooling. Skips KV-events, KV router registration, "
            "and InstrumentedScheduler injection (none apply to pooling models).",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--embedding-frontend-tokenization",
            env_var="DYN_VLLM_EMBEDDING_FRONTEND_TOKENIZATION",
            default=False,
            env_value_type=parse_bool,
            help=(
                "Use Dynamo frontend tokenization for raw-text inputs to a "
                "dedicated embedding worker. The default preserves existing "
                "behavior: vLLM tokenizes embedding text. Requires "
                "--embedding-worker and cannot be combined with "
                "--use-vllm-tokenizer. This temporary compatibility gate is "
                "planned for removal in the next release, when pooling workers "
                "use --use-vllm-tokenizer consistently."
            ),
        )

        add_argument(
            g,
            flag_name="--embedding-worker-processes",
            env_var="DYN_VLLM_EMBEDDING_WORKER_PROCESSES",
            default=1,
            arg_type=int,
            help="Number of Dynamo embedding endpoint processes sharing one "
            "vLLM EngineCore. Only valid with --embedding-worker. The parent "
            "process counts as one worker (default: 1). Choose roughly the "
            "minimum of CPU cores available to the worker and expected peak "
            "request concurrency; values above the CPU count are unlikely to "
            "help. More than one process is useful only when requests overlap, "
            "because a single in-flight request occupies one process. The "
            "processes share a single EngineCore, so adding processes adds "
            "request-handling and tokenization capacity, not GPU throughput. "
            "Each process binds DYN_SYSTEM_PORT + its index, so a pool of N "
            "reserves DYN_SYSTEM_PORT through DYN_SYSTEM_PORT + N - 1. "
            "A fixed DYN_TCP_RPC_PORT and intra-pod failover are not currently "
            "supported with more than one process.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--transcription-worker",
            env_var="DYN_VLLM_TRANSCRIPTION_WORKER",
            default=False,
            help="Run as an aggregated speech-to-text worker using vLLM's native "
            "OpenAI transcription serving layer.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--realtime",
            env_var="DYN_VLLM_REALTIME",
            default=False,
            deprecated=Deprecated("--endpoint-types realtime", remove_in="v1.9"),
            help="Serve a ModelType.Realtime bidirectional endpoint through "
            "the OpenAI /v1/realtime protocol. Standard vLLM currently "
            "supports text-only realtime and transcription sessions. "
            "Aggregated workers only.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--classify-worker",
            env_var="DYN_VLLM_CLASSIFY_WORKER",
            default=False,
            help="Run as a sequence-classification worker, exposing /v1/classify and "
            "/v1/pooling endpoints. Engine must be started with vLLM's --runner pooling. "
            "Skips KV events, KV router registration, and InstrumentedScheduler injection.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--rerank-worker",
            env_var="DYN_VLLM_RERANK_WORKER",
            default=False,
            help="Run as a rerank worker, exposing /v1/rerank through vLLM's scoring "
            "path. Engine must be started with vLLM's --runner pooling. Pass the "
            "model's score template with --custom-jinja-template (required for "
            "decoder-only rerankers such as Qwen3-Reranker).",
        )

        # Headless mode for multi-node TP/PP
        add_negatable_bool_argument(
            g,
            flag_name="--headless",
            env_var="DYN_VLLM_HEADLESS",
            default=False,
            help="Run in headless mode for multi-node TP/PP. "
            "Secondary nodes run vLLM workers only, no dynamo endpoints. "
            "See vLLM multi-node data parallel documentation for more details.",
        )

        add_negatable_bool_argument(
            g,
            flag_name="--freeze-gc-after-init",
            env_var="DYN_VLLM_FREEZE_GC_AFTER_INIT",
            default=False,
            help=(
                "Collect and freeze tracked objects in the Dynamo worker process once "
                "the engine is initialized, before the model is registered, so later "
                "full (gen2) collections stop re-walking the static heap. vLLM already "
                "does this in its EngineCore, GPU workers and API server; this covers "
                "the Dynamo process that replaces the API server. Opt in only after "
                "validating memory usage for the workload."
            ),
        )

        # ModelExpress P2P
        add_argument(
            g,
            flag_name="--model-express-url",
            env_var="MODEL_EXPRESS_URL",
            default=None,
            help="DEPRECATED: accepted for compatibility with older ModelExpress "
            "manifests. The vLLM ModelExpress plugin reads its own configuration.",
        )

        # GMS (GPU Memory Service) shadow mode
        add_negatable_bool_argument(
            g,
            flag_name="--gms-shadow-mode",
            env_var="DYN_VLLM_GMS_SHADOW_MODE",
            default=False,
            help=(
                "Enable GMS shadow/standby mode. Shadow engines skip KV cache "
                "allocation at startup, automatically pause after initialization, "
                "and resume on demand when the active engine dies. "
                "Requires --load-format=gms."
            ),
        )

        # Benchmark / self-profiling
        add_argument(
            g,
            flag_name="--benchmark-mode",
            env_var="DYN_BENCHMARK_MODE",
            default=None,
            choices=BENCHMARK_MODES,
            help=(
                "Run self-benchmark on startup before accepting requests. "
                "Sweeps iteration-total prefill tokens/KV reads/batch size and/or "
                "decode total-KV/batch-size points. CUDA graph axes include every "
                "{capture size, capture size + 1} boundary and continue "
                "geometrically to the engine limit. KV-read axes use complete "
                "power-of-two block ladders plus their exact feasible maxima, "
                "then apply the configured per-axis sample limits."
            ),
        )
        add_argument(
            g,
            flag_name="--benchmark-points-file",
            env_var="DYN_BENCHMARK_POINTS_FILE",
            default=None,
            help=(
                "JSON file containing explicit pure prefill/decode benchmark points "
                "applied uniformly to every data-parallel rank. The file completely "
                "replaces generated grid sampling for the phases selected by "
                "--benchmark-mode; generated-grid sampling options, including legacy "
                "granularity options, are ignored. It is read and normalized once "
                "before vLLM workers start, then the same contents are forwarded to "
                "every rank."
            ),
        )
        add_argument(
            g,
            flag_name="--prefill-max-new-token-samples",
            env_var="DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES",
            default=64,
            arg_type=int,
            action=_StoreExplicitBenchmarkOption,
            help=(
                "Maximum number of iteration-total prefill new-token samples. "
                "If the CUDA-graph-aware axis has more points, points are selected "
                "uniformly across the sorted axis while always retaining its "
                "minimum and maximum (default: 64; must be at least 2)."
            ),
        )
        add_argument(
            g,
            flag_name="--prefill-max-kv-read-token-samples",
            env_var="DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES",
            default=16,
            arg_type=int,
            action=_StoreExplicitBenchmarkOption,
            help=(
                "Maximum number of iteration-total prefill KV-read-token samples "
                "for each (new tokens, batch size) pair. If the block-aligned "
                "KV ladder has more points, points are selected uniformly while "
                "always retaining zero and the feasible maximum "
                "(default: 16; must be at least 2)."
            ),
        )
        add_argument(
            g,
            flag_name="--decode-max-kv-read-token-samples",
            env_var="DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES",
            default=128,
            arg_type=int,
            action=_StoreExplicitBenchmarkOption,
            help=(
                "Maximum number of iteration-total decode KV-read-token samples "
                "for each batch size. If the KV ladder has more points, points "
                "are selected uniformly while always retaining its minimum and "
                "feasible maximum (default: 128; must be at least 2)."
            ),
        )
        add_argument(
            g,
            flag_name="--decode-max-batch-size-samples",
            env_var="DYN_DECODE_MAX_BATCH_SIZE_SAMPLES",
            default=128,
            arg_type=int,
            action=_StoreExplicitBenchmarkOption,
            help=(
                "Maximum number of decode batch-size samples. If the "
                "CUDA-graph-aware axis has more points, points are selected "
                "uniformly while always retaining the minimum and feasible "
                "maximum (default: 128; must be at least 2)."
            ),
        )
        add_argument(
            g,
            flag_name="--prefix-max-batch-size-samples",
            env_var="DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES",
            default=3,
            arg_type=int,
            action=_StoreExplicitBenchmarkOption,
            help=(
                "Maximum number of prefill request-batch-size samples for each "
                "new-token point. Keeps the first N values from the sorted "
                "power-of-two-plus-legal-maximum axis, so the default 3 selects "
                "[1, 2, 4] when all three are legal (default: 3; must be positive)."
            ),
        )
        explicit_sampling_envs = {
            "prefill_max_new_token_samples_explicit": (
                "DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES"
            ),
            "prefill_max_kv_read_token_samples_explicit": (
                "DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES"
            ),
            "decode_max_kv_read_token_samples_explicit": (
                "DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES"
            ),
            "decode_max_batch_size_samples_explicit": (
                "DYN_DECODE_MAX_BATCH_SIZE_SAMPLES"
            ),
            "prefix_max_batch_size_samples_explicit": (
                "DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES"
            ),
        }
        g.set_defaults(
            **{
                marker: True
                for marker, env_var in explicit_sampling_envs.items()
                if env_var in os.environ
            }
        )
        legacy_sampling_flags = (
            (
                "--benchmark-prefill-granularity",
                "DYN_BENCHMARK_PREFILL_GRANULARITY",
                "--prefill-max-new-token-samples",
            ),
            (
                "--benchmark-prefill-kv-read-granularity",
                "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
                "--prefill-max-kv-read-token-samples",
            ),
            (
                "--benchmark-prefill-batch-granularity",
                "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
                "--prefix-max-batch-size-samples",
            ),
            (
                "--benchmark-decode-length-granularity",
                "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
                "--decode-max-kv-read-token-samples",
            ),
            (
                "--benchmark-decode-batch-granularity",
                "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
                "--decode-max-batch-size-samples",
            ),
        )
        for legacy_flag, legacy_env, replacement in legacy_sampling_flags:
            add_argument(
                g,
                flag_name=legacy_flag,
                env_var=legacy_env,
                default=None,
                arg_type=int,
                help=(
                    f"Deprecated compatibility option; use {replacement}. "
                    "Legacy values are translated to the new sampling limit."
                ),
            )
        add_negatable_bool_argument(
            g,
            flag_name="--benchmark-randomize-kda-state",
            env_var="DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
            default=False,
            help=(
                "Initialize private KDA/Mamba decode benchmark states with bounded "
                "random values. Requires decode or agg benchmark mode and the standard "
                "vLLM GPU worker. These are synthetic states, not real context history."
            ),
        )
        add_negatable_bool_argument(
            g,
            flag_name="--benchmark-hybrid-live-state",
            env_var="DYN_BENCHMARK_HYBRID_LIVE_STATE",
            default=False,
            help=(
                "Hybrid (KDA/Mamba) models: let the real-KV decode warm-up run with "
                "recurrent-state groups forked from the parked chain's live state block "
                "instead of skipping the warm-up. Attention KV is the chain's real prefix; "
                "the recurrent state is a valid but deeper-context state (shallow points "
                "read a few percent fast). Applies only to layouts that do not qualify "
                "for native exact-context warm-up, which takes precedence. Mutually "
                "exclusive with --benchmark-randomize-kda-state."
            ),
        )
        add_argument(
            g,
            flag_name="--benchmark-warmup-iterations",
            env_var="DYN_BENCHMARK_WARMUP_ITERATIONS",
            default=5,
            arg_type=int,
            help="Warmup iterations before benchmark (default: 5).",
        )
        add_argument(
            g,
            flag_name="--benchmark-output-path",
            env_var="DYN_BENCHMARK_OUTPUT_PATH",
            default="/tmp/benchmark_results.json",
            help=(
                "Path to write benchmark results JSON "
                "(default: /tmp/benchmark_results.json)."
            ),
        )
        add_negatable_bool_argument(
            g,
            flag_name="--benchmark-collect-imbalanced",
            env_var="DYN_BENCHMARK_COLLECT_IMBALANCED",
            default=False,
            help=(
                "Also measure batches whose requests differ in length. Those "
                "points come from an explicit --benchmark-points-file carrying "
                "per-request rows, and are skipped unless this is set. Off by "
                "default -- they exist to calibrate an intra-batch work-delta "
                "correction and cost several forward passes per coordinate."
            ),
        )
        add_argument(
            g,
            flag_name="--benchmark-timeout",
            env_var="DYN_BENCHMARK_TIMEOUT",
            default=900,
            arg_type=int,
            help=(
                "Soft limit in seconds for self-benchmarking (default: 900). "
                "After the limit, the current measured iteration finishes, "
                "partial results are returned, and engine startup continues. "
                "A bounded cleanup grace still fails closed if no result is written."
            ),
        )
        add_argument(
            g,
            flag_name="--benchmark-max-batch-size",
            env_var="DYN_BENCHMARK_MAX_BATCH_SIZE",
            default=None,
            arg_type=int,
            help=(
                "Cap the decode benchmark batch-size axis without changing the "
                "engine's own limits. Points above the cap are never generated "
                "(not measured, not skipped). Decoupled from --max-num-seqs: keep "
                "the engine at its deployment concurrency while sweeping only the "
                "batch range the performance model needs; setting --max-num-seqs "
                "to at least twice this cap keeps every swept rung warmable."
            ),
        )
        add_argument(
            g,
            flag_name="--benchmark-power-window-s",
            env_var="DYN_BENCHMARK_POWER_WINDOW_S",
            default=0.0,
            arg_type=float,
            help=(
                "Minimum power window per benchmark point, in seconds (default: "
                "0, disabled). After a point's latency sample, the point repeats "
                "in synchronized iterations until this much time has elapsed, and "
                "the NVML energy counter of every GPU of the rank is read at the "
                "window's edges. The latency sample is collected as without the "
                "window. Every measured point then takes at least this long, so "
                "scale --benchmark-timeout with it: at 2 s, the default 900 s "
                "fits about 450 points. "
                f"Must be 0 or at least {FPM_POWER_MIN_WINDOW_S}."
            ),
        )


# @dataclass()
class DynamoVllmConfig(ConfigBase):
    """Configuration for Dynamo vLLM wrapper (vLLM-specific only). All fields optional."""

    disaggregation_mode: Union[
        None, str, DisaggregationMode
    ]  # None when not provided; resolved to enum in validate()
    artifact_router_profile: Optional[str] = None
    systemone_serial: bool = False
    use_vllm_tokenizer: bool

    # Multimodal
    route_to_encoder: bool
    enable_multimodal: bool
    # Enables RL-style token-in/token-out defaults.
    enable_rl: bool = False
    mm_prompt_template: str
    frontend_decoding: bool
    embedding_transfer_mode: Union[
        str, EmbeddingTransferMode
    ]  # resolved to enum in validate()
    embedding_worker: bool = False
    embedding_frontend_tokenization: bool = False
    embedding_worker_processes: int = 1
    transcription_worker: bool = False
    realtime: bool = False
    classify_worker: bool = False
    rerank_worker: bool = False

    # CustomEncoder (image-only embeddings; worker assembles mixed prompt)
    custom_encoder_class: Optional[str] = None

    # Headless mode for multi-node TP/PP
    headless: bool = False

    freeze_gc_after_init: bool = False

    # ModelExpress P2P
    model_express_url: Optional[str] = None

    # GMS shadow mode
    gms_shadow_mode: bool = False

    # Extra served names beyond the primary, parsed from --served-model-name.
    # None (not []) since ConfigBase copies class defaults by reference.
    served_model_aliases: Optional[List[str]] = None

    # Benchmark / self-profiling
    benchmark_mode: Optional[BenchmarkMode] = None
    benchmark_points_file: Optional[str] = None
    benchmark_randomize_kda_state: bool = False
    benchmark_hybrid_live_state: bool = False
    benchmark_warmup_iterations: int = 5
    benchmark_output_path: str = "/tmp/benchmark_results.json"
    benchmark_timeout: int = 900
    benchmark_max_batch_size: Optional[int] = None
    benchmark_power_window_s: float = 0.0
    prefill_max_new_token_samples: int = 64
    prefill_max_kv_read_token_samples: int = 16
    decode_max_kv_read_token_samples: int = 128
    decode_max_batch_size_samples: int = 128
    prefix_max_batch_size_samples: int = 3
    prefill_max_new_token_samples_explicit: bool = False
    prefill_max_kv_read_token_samples_explicit: bool = False
    decode_max_kv_read_token_samples_explicit: bool = False
    decode_max_batch_size_samples_explicit: bool = False
    prefix_max_batch_size_samples_explicit: bool = False
    # Whether to measure the manifest's imbalanced prefill points (those
    # carrying explicit rows or a partition). Off by default: an imbalanced
    # point costs a forward pass but only pays off for work-delta calibration,
    # and a manifest written for that purpose is still useful without them --
    # its uniform points are an ordinary sweep. Leaving them out therefore
    # means "collect less", never "collect something different".
    benchmark_collect_imbalanced: bool = False
    # None -> probe the model config for a sparse-attention index budget.
    # None -> a sibling of --benchmark-output-path.
    benchmark_prefill_granularity: Optional[int] = None
    benchmark_prefill_kv_read_granularity: Optional[int] = None
    benchmark_prefill_batch_granularity: Optional[int] = None
    benchmark_decode_length_granularity: Optional[int] = None
    benchmark_decode_batch_granularity: Optional[int] = None
    _benchmark_points: Optional[BenchmarkPoints] = None

    def validate(self) -> None:
        """Validate vLLM wrapper configuration."""
        _configured_artifact_router_profile(self.artifact_router_profile)
        _reject_removed_multimodal_env_vars()
        self._resolve_disaggregation_mode()
        self._validate_systemone_serial()
        self._resolve_embedding_transfer_mode()
        self._validate_embedding_frontend_tokenization()
        self._validate_embedding_worker_exclusivity()
        self._validate_embedding_worker_processes()
        self._validate_transcription_worker_exclusivity()
        self._validate_realtime_worker_exclusivity()
        self._validate_classify_worker_exclusivity()
        self._validate_rerank_worker_exclusivity()
        self._validate_custom_encoder()
        self._validate_freeze_gc_after_init()
        self._load_explicit_benchmark_points()
        self._resolve_legacy_benchmark_sampling()
        self._validate_benchmark_sampling()

    def _validate_systemone_serial(self) -> None:
        if not self.systemone_serial:
            return
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            raise ValueError("--systemone-serial requires --disaggregation-mode=agg")
        incompatible = (
            "use_vllm_tokenizer",
            "enable_rl",
            "enable_multimodal",
            "route_to_encoder",
            "custom_encoder_class",
            "embedding_worker",
            "transcription_worker",
            "classify_worker",
            "rerank_worker",
            "realtime",
            "headless",
            "benchmark_mode",
        )
        for name in incompatible:
            if getattr(self, name):
                raise ValueError(
                    f"--systemone-serial is incompatible with --{name.replace('_', '-')}"
                )

    def _load_explicit_benchmark_points(self) -> None:
        self._benchmark_points = None
        if self.benchmark_points_file is None:
            return
        if self.benchmark_mode is None:
            raise ValueError("--benchmark-points-file requires --benchmark-mode")

        self._benchmark_points = load_benchmark_points_file(self.benchmark_points_file)

    def _resolve_legacy_benchmark_sampling(self) -> None:
        if self.benchmark_mode is None or self._benchmark_points is not None:
            return

        mappings = (
            (
                "benchmark_prefill_granularity",
                "prefill_max_new_token_samples",
                64,
                True,
            ),
            (
                "benchmark_prefill_kv_read_granularity",
                "prefill_max_kv_read_token_samples",
                16,
                True,
            ),
            (
                "benchmark_prefill_batch_granularity",
                "prefix_max_batch_size_samples",
                3,
                False,
            ),
            (
                "benchmark_decode_length_granularity",
                "decode_max_kv_read_token_samples",
                128,
                True,
            ),
            (
                "benchmark_decode_batch_granularity",
                "decode_max_batch_size_samples",
                128,
                True,
            ),
        )
        for (
            legacy_name,
            replacement_name,
            replacement_default,
            needs_endpoints,
        ) in mappings:
            legacy_value = getattr(self, legacy_name)
            if legacy_value is None:
                continue
            if not 1 <= legacy_value <= 1024:
                raise ValueError(
                    f"--{legacy_name.replace('_', '-')} must be between 1 and 1024"
                )
            replacement_value = getattr(self, replacement_name)
            replacement_explicit = getattr(self, f"{replacement_name}_explicit", False)
            if replacement_explicit or replacement_value != replacement_default:
                raise ValueError(
                    f"cannot combine --{legacy_name.replace('_', '-')} with "
                    f"--{replacement_name.replace('_', '-')}"
                )
            mapped_value = max(2, legacy_value) if needs_endpoints else legacy_value
            detail = (
                " Legacy value 1 maps to 2 so both axis endpoints are retained."
                if needs_endpoints and legacy_value == 1
                else ""
            )
            _warn_deprecated(
                f"--{legacy_name.replace('_', '-')} is deprecated; use "
                f"--{replacement_name.replace('_', '-')} instead.{detail}"
            )
            setattr(self, replacement_name, mapped_value)

    def _validate_benchmark_sampling(self) -> None:
        if self.benchmark_hybrid_live_state and self.benchmark_randomize_kda_state:
            raise ValueError(
                "--benchmark-hybrid-live-state and --benchmark-randomize-kda-state "
                "are mutually exclusive"
            )
        if self.benchmark_hybrid_live_state and self.benchmark_mode not in (
            "decode",
            "agg",
        ):
            raise ValueError(
                "--benchmark-hybrid-live-state requires --benchmark-mode decode or agg"
            )
        if self.benchmark_randomize_kda_state and self.benchmark_mode not in (
            "decode",
            "agg",
        ):
            raise ValueError(
                "--benchmark-randomize-kda-state requires --benchmark-mode decode or agg"
            )
        if self.benchmark_mode is None:
            return
        if self._benchmark_points is None:
            uniform_limits = (
                "prefill_max_new_token_samples",
                "prefill_max_kv_read_token_samples",
                "decode_max_kv_read_token_samples",
                "decode_max_batch_size_samples",
            )
            for name in uniform_limits:
                if getattr(self, name) < 2:
                    raise ValueError(f"--{name.replace('_', '-')} must be at least 2")
            if self.prefix_max_batch_size_samples < 1:
                raise ValueError("--prefix-max-batch-size-samples must be positive")
        if self.benchmark_warmup_iterations < 0:
            raise ValueError("--benchmark-warmup-iterations must be non-negative")
        if self.benchmark_timeout <= 0:
            raise ValueError("--benchmark-timeout must be positive")
        power_window_s = self.benchmark_power_window_s
        if power_window_s != 0 and not (
            math.isfinite(power_window_s) and power_window_s >= FPM_POWER_MIN_WINDOW_S
        ):
            # A shorter window could never be reported as a measurement.
            raise ValueError(
                "--benchmark-power-window-s must be 0 (disabled) or at least "
                f"{FPM_POWER_MIN_WINDOW_S}"
            )
        # Fail at startup rather than at manifest-writing time: a repeat count
        # of zero produces a manifest with no prefill rows, and the run that
        # reads it back looks like one that simply had nothing to measure.

    def _resolve_embedding_transfer_mode(self) -> None:
        """Resolve embedding_transfer_mode from string to enum."""
        if isinstance(self.embedding_transfer_mode, str):
            self.embedding_transfer_mode = EmbeddingTransferMode(
                self.embedding_transfer_mode
            )

    def _resolve_disaggregation_mode(self) -> None:
        """Resolve disaggregation_mode from its CLI value."""
        if isinstance(self.disaggregation_mode, str):
            if self.disaggregation_mode == PREFILL_DECODE_DISAGGREGATION_MODE:
                self.disaggregation_mode = DisaggregationMode.AGGREGATED
            else:
                self.disaggregation_mode = DisaggregationMode(self.disaggregation_mode)

        if self.disaggregation_mode is None:
            self.disaggregation_mode = DisaggregationMode.AGGREGATED

    def _validate_custom_encoder(self) -> None:
        """Validate the aggregated CustomEncoder configuration.

        The encoder runs in-process in a single aggregated worker on the
        token-in/token-out path and produces decoder-adapted image artifacts, so
        it is a multimodal, aggregated-only, token-mode component. Enforce those
        here (fail fast) instead of silently bypassing
        the multimodal gate at request time, no-op'ing in a decode worker that
        never reaches the custom-encoder branch, or loading the encoder in
        --use-vllm-tokenizer text mode where it is never invoked.
        """
        if not self.custom_encoder_class:
            return
        if not self.enable_multimodal:
            raise ValueError(
                "--custom-encoder-class requires --enable-multimodal "
                "(the custom encoder is a multimodal component)."
            )
        if self.use_vllm_tokenizer:
            raise ValueError(
                "--custom-encoder-class is incompatible with --use-vllm-tokenizer: "
                "the custom encoder is wired into the token-in/token-out path, "
                "which --use-vllm-tokenizer bypasses (text mode), so the encoder "
                "would load but never run."
            )
        if self.frontend_decoding:
            raise ValueError(
                "--custom-encoder-class is incompatible with --frontend-decoding: "
                "the custom encoder consumes image URLs, but frontend decoding "
                "pre-decodes images to tensors the encoder cannot accept."
            )
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            mode = (
                self.disaggregation_mode.value
                if isinstance(self.disaggregation_mode, DisaggregationMode)
                else self.disaggregation_mode
            )
            raise ValueError(
                f"--custom-encoder-class is only supported with "
                f"--disaggregation-mode=agg (got {mode}). The custom encoder "
                "runs in-process in a single aggregated worker."
            )

    def _validate_embedding_worker_exclusivity(self) -> None:
        """Embedding worker is aggregated-only and exclusive of multimodal roles."""
        if not self.embedding_worker:
            return
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            raise ValueError(
                "--embedding-worker is only valid with --disaggregation-mode=agg "
                f"(got {self.disaggregation_mode.value if isinstance(self.disaggregation_mode, DisaggregationMode) else self.disaggregation_mode}). "
                "Pooling models do not have prefill/decode phases."
            )
        if self.enable_multimodal:
            raise ValueError(
                "--embedding-worker cannot be combined with multimodal flags."
            )
        if self.benchmark_mode is not None:
            raise ValueError(
                "--embedding-worker cannot be combined with --benchmark-mode. "
                "Benchmark mode injects InstrumentedScheduler, which is a "
                "generation scheduler and not compatible with pooling engines. "
                "Embedding workers do not run generation, so prefill/decode "
                "benchmark sweeps are not meaningful."
            )

    def _validate_embedding_frontend_tokenization(self) -> None:
        """Validate the temporary embedding tokenization compatibility gate."""
        if not self.embedding_frontend_tokenization:
            return
        if not self.embedding_worker:
            raise ValueError(
                "--embedding-frontend-tokenization requires --embedding-worker."
            )
        if self.use_vllm_tokenizer:
            raise ValueError(
                "--embedding-frontend-tokenization cannot be combined with "
                "--use-vllm-tokenizer."
            )

    def _validate_embedding_worker_processes(self) -> None:
        """Validate the embedding-only shared-EngineCore process count."""
        if self.embedding_worker_processes < 1:
            raise ValueError("--embedding-worker-processes must be at least 1.")
        if self.embedding_worker_processes == 1:
            return
        if not self.embedding_worker:
            raise ValueError(
                "--embedding-worker-processes greater than 1 requires "
                "--embedding-worker."
            )
        if self.headless:
            raise ValueError(
                "--embedding-worker-processes greater than 1 cannot be combined "
                "with --headless. Shared-EngineCore processes serve Dynamo "
                "embedding endpoints and therefore require the runtime."
            )
        if _is_intra_pod_failover_engine():
            raise ValueError(
                "--embedding-worker-processes greater than 1 cannot currently be "
                "combined with intra-pod failover. The operator assigns adjacent "
                "DYN_SYSTEM_PORT values to engine containers, so their embedding "
                "process port ranges would overlap."
            )

        request_plane = getattr(self, "request_plane", "tcp")
        tcp_rpc_port = _configured_fixed_port("DYN_TCP_RPC_PORT")
        if request_plane == "tcp" and tcp_rpc_port is not None:
            raise ValueError(
                "DYN_TCP_RPC_PORT cannot be fixed when "
                "--embedding-worker-processes is greater than 1 because every "
                "endpoint process needs a unique TCP RPC listener. Unset "
                "DYN_TCP_RPC_PORT to use OS-assigned ports."
            )

        # Children inherit the parent's argv, but their DYN_SYSTEM_PORT is
        # already shifted to base+index. The parent alone owns the full range.
        from .embedding_worker_processes import is_embedding_process_child

        if is_embedding_process_child():
            return

        system_range = self._validate_system_port_range()
        self._validate_port_reservation_collisions(system_range)

    def _validate_system_port_range(self) -> tuple[int, int] | None:
        """Reject a system-port range that would not fit."""
        raw = os.environ.get("DYN_SYSTEM_PORT")
        if raw is None or not raw.strip():
            return None
        try:
            base = int(raw)
        except ValueError:
            return None
        if base <= 0:
            return None

        highest = base + self.embedding_worker_processes - 1
        if highest > MAX_PORT:
            raise ValueError(
                f"DYN_SYSTEM_PORT={base} with --embedding-worker-processes "
                f"{self.embedding_worker_processes} needs ports {base}-{highest}, "
                f"which exceeds the maximum port {MAX_PORT}. Lower DYN_SYSTEM_PORT or "
                "reduce the process count."
            )
        return base, highest

    def _validate_port_reservation_collisions(
        self, system_range: tuple[int, int] | None
    ) -> None:
        """Reject overlaps between listeners active in this worker container."""
        reservations: list[tuple[str, int, int]] = []
        if system_range is not None:
            reservations.append(("DYN_SYSTEM_PORT", *system_range))

        if "DYN_FORWARDPASS_METRIC_PORT" in os.environ:
            fpm_port = _configured_fixed_port("DYN_FORWARDPASS_METRIC_PORT")
            if fpm_port is not None:
                reservations.append(("DYN_FORWARDPASS_METRIC_PORT", fpm_port, fpm_port))

        # vLLM's general plugins run while the engine arguments are built, so
        # dynamo_nixl_telemetry may already have switched prometheus to
        # prometheus_mp, which binds the same port.
        nixl_port = nixl_prometheus_base_port(
            exporters=(PROMETHEUS_EXPORTER, PROMETHEUS_MP_EXPORTER)
        )
        if nixl_port is not None:
            reservations.append(
                ("NIXL_TELEMETRY_PROMETHEUS_PORT", nixl_port, nixl_port)
            )

        for index, (left_name, left_start, left_end) in enumerate(reservations):
            for right_name, right_start, right_end in reservations[index + 1 :]:
                if max(left_start, right_start) > min(left_end, right_end):
                    continue
                left_ports = (
                    str(left_start)
                    if left_start == left_end
                    else f"{left_start}-{left_end}"
                )
                right_ports = (
                    str(right_start)
                    if right_start == right_end
                    else f"{right_start}-{right_end}"
                )
                raise ValueError(
                    "embedding worker port reservations overlap: "
                    f"{left_name} reserves {left_ports}, while {right_name} "
                    f"reserves {right_ports}. Configure non-overlapping ports."
                )

    def _validate_freeze_gc_after_init(self) -> None:
        """The freeze runs in register_vllm_model, so reject roles that never call it."""
        if not self.freeze_gc_after_init:
            return
        if self.headless:
            raise ValueError(
                "--freeze-gc-after-init cannot be combined with --headless: headless "
                "nodes register no Dynamo endpoint, so the freeze would never run."
            )
        if self.disaggregation_mode == DisaggregationMode.ENCODE:
            raise ValueError(
                "--freeze-gc-after-init is not supported with "
                "--disaggregation-mode=encode."
            )

    def _validate_realtime_worker_exclusivity(self) -> None:
        """Realtime serving uses a dedicated aggregated bidirectional worker."""
        if not self.realtime:
            return
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            mode = (
                self.disaggregation_mode.value
                if isinstance(self.disaggregation_mode, DisaggregationMode)
                else self.disaggregation_mode
            )
            raise ValueError(
                f"--endpoint-types realtime is only valid with --disaggregation-mode=agg (got {mode})."
            )
        if self.embedding_worker:
            raise ValueError(
                "--endpoint-types realtime cannot be combined with --embedding-worker."
            )
        if self.classify_worker:
            raise ValueError(
                "--endpoint-types realtime cannot be combined with --classify-worker."
            )
        if self.rerank_worker:
            raise ValueError(
                "--endpoint-types realtime cannot be combined with --rerank-worker."
            )
        for enabled, option in (
            (bool(self.custom_encoder_class), "--custom-encoder-class"),
            (self.gms_shadow_mode, "--gms-shadow-mode"),
            (self.enable_rl, "--enable-rl"),
            (self.headless, "--headless"),
        ):
            if enabled:
                raise ValueError(
                    f"--endpoint-types realtime cannot be combined with {option}."
                )
        if self.enable_multimodal:
            raise ValueError(
                "--endpoint-types realtime cannot be combined with multimodal worker flags."
            )
        if self.benchmark_mode is not None:
            raise ValueError(
                "--endpoint-types realtime cannot be combined with --benchmark-mode."
            )
        if getattr(getattr(self, "engine_args", None), "enable_lora", False):
            raise ValueError(
                "--endpoint-types realtime cannot be combined with --enable-lora."
            )

    def _validate_transcription_worker_exclusivity(self) -> None:
        """Transcription serving uses a dedicated aggregated ASR worker."""
        if not self.transcription_worker:
            return
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            mode = (
                self.disaggregation_mode.value
                if isinstance(self.disaggregation_mode, DisaggregationMode)
                else self.disaggregation_mode
            )
            raise ValueError(
                "--transcription-worker is only valid with "
                f"--disaggregation-mode=agg (got {mode})."
            )
        for enabled, option in (
            (self.embedding_worker, "--embedding-worker"),
            (self.classify_worker, "--classify-worker"),
            (self.rerank_worker, "--rerank-worker"),
            (self.realtime, "--endpoint-types realtime"),
            (bool(self.custom_encoder_class), "--custom-encoder-class"),
            (self.gms_shadow_mode, "--gms-shadow-mode"),
            (self.enable_rl, "--enable-rl"),
            (self.headless, "--headless"),
        ):
            if enabled:
                raise ValueError(
                    f"--transcription-worker cannot be combined with {option}."
                )
        if self.enable_multimodal:
            raise ValueError(
                "--transcription-worker cannot be combined with multimodal worker flags."
            )
        if self.benchmark_mode is not None:
            raise ValueError(
                "--transcription-worker cannot be combined with --benchmark-mode."
            )
        if getattr(getattr(self, "engine_args", None), "enable_lora", False):
            raise ValueError(
                "--transcription-worker cannot be combined with --enable-lora."
            )

    def _validate_classify_worker_exclusivity(self) -> None:
        """Classify worker is aggregated-only and exclusive of multimodal /
        embedding roles. Mirrors the embedding-worker constraints — both are
        pooling roles with no prefill/decode phases."""
        if not self.classify_worker:
            return
        if self.embedding_worker:
            raise ValueError(
                "--classify-worker and --embedding-worker are mutually exclusive; "
                "a worker registers exactly one pooling model type."
            )
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            raise ValueError(
                "--classify-worker is only valid with --disaggregation-mode=agg "
                f"(got {self.disaggregation_mode.value if isinstance(self.disaggregation_mode, DisaggregationMode) else self.disaggregation_mode}). "
                "Pooling models do not have prefill/decode phases."
            )
        if self.enable_multimodal:
            raise ValueError(
                "--classify-worker cannot be combined with multimodal flags."
            )
        if self.benchmark_mode is not None:
            raise ValueError(
                "--classify-worker cannot be combined with --benchmark-mode. "
                "Benchmark mode injects InstrumentedScheduler, which is a "
                "generation scheduler and not compatible with pooling engines."
            )
        if self.headless:
            raise ValueError(
                "--classify-worker cannot be combined with --headless. "
                "Headless mode returns before WorkerFactory.create(), so the "
                "classify/pooling endpoint would never be registered."
            )
        if getattr(getattr(self, "engine_args", None), "enable_lora", False):
            raise ValueError(
                "--classify-worker cannot be combined with --enable-lora. "
                "The pooling-family handler does not forward lora_request to "
                "engine_client.encode(), so an adapter-targeted request would "
                "silently run against the base model."
            )

    def _validate_rerank_worker_exclusivity(self) -> None:
        """Rerank worker is a pooling role with the same constraints as the
        classify worker, and registers its own model type."""
        if not self.rerank_worker:
            return
        if self.embedding_worker or self.classify_worker:
            raise ValueError(
                "--rerank-worker cannot be combined with --embedding-worker or "
                "--classify-worker; a worker registers exactly one pooling role."
            )
        if self.disaggregation_mode != DisaggregationMode.AGGREGATED:
            raise ValueError(
                "--rerank-worker is only valid with --disaggregation-mode=agg "
                f"(got {self.disaggregation_mode.value if isinstance(self.disaggregation_mode, DisaggregationMode) else self.disaggregation_mode}). "
                "Pooling models do not have prefill/decode phases."
            )
        if self.enable_multimodal:
            raise ValueError(
                "--rerank-worker cannot be combined with multimodal flags."
            )
        if self.benchmark_mode is not None:
            raise ValueError(
                "--rerank-worker cannot be combined with --benchmark-mode. "
                "Benchmark mode injects InstrumentedScheduler, which is a "
                "generation scheduler and not compatible with pooling engines."
            )
        if self.headless:
            raise ValueError(
                "--rerank-worker cannot be combined with --headless. "
                "Headless mode returns before WorkerFactory.create(), so the "
                "rerank endpoint would never be registered."
            )
        engine_args = getattr(self, "engine_args", None)
        if engine_args is not None and engine_args.enable_lora:
            raise ValueError(
                "--rerank-worker cannot be combined with --enable-lora. "
                "The rerank handler does not resolve LoRA adapters, so an "
                "adapter-targeted request would silently run against the base model."
            )
