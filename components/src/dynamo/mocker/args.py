#  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

import argparse
import json
import logging
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from dynamo.common.ais_perf_model import (
    AIS_OLD_INPUTS_REMOVE_IN,
    AIS_PERF_MODEL_ENV,
    env_value,
)
from dynamo.common.configuration.groups.ais_perf_args import parse_ais_perf_config
from dynamo.common.configuration.groups.router_args import (
    WorkerRouterConfig,
    add_worker_router_arguments,
)
from dynamo.common.configuration.utils import ArgEnv, Deprecated, join_names
from dynamo.common.utils.namespace import get_worker_namespace
from dynamo.mocker.config import normalize_mocker_config, old_ais_perf_inputs

from . import __version__

DYN_NAMESPACE = get_worker_namespace()
DEFAULT_ENDPOINT = f"dyn://{DYN_NAMESPACE}.backend.generate"
DEFAULT_PREFILL_ENDPOINT = f"dyn://{DYN_NAMESPACE}.prefill.generate"

logger = logging.getLogger(__name__)


class ProfileDataResult:
    """Result of processing --planner-profile-data argument. Cleans up tmpdir on deletion.

    ``npz_path`` is the lookup-table file, ``ais_perf_model`` the AIS perf model
    file written for a profiler results directory; at most one is set.
    """

    def __init__(
        self,
        npz_path: Path | None,
        tmpdir: tempfile.TemporaryDirectory | None,
        ais_perf_model: Path | None = None,
    ):
        self.npz_path = npz_path
        self.ais_perf_model = ais_perf_model
        self._tmpdir = tmpdir

    def __del__(self):
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
                logger.debug("Cleaned up profile data temporary directory")
            except Exception:
                pass  # Best effort cleanup


def resolve_planner_profile_data(
    planner_profile_data: Path | None,
    *,
    model: str | None = None,
    backend: str = "vllm",
    nextn: int = 0,
) -> ProfileDataResult:
    """
    Resolve --planner-profile-data to a timing source.

    Accepts either:
    1. A mocker-format NPZ file with lookup tables (returned as-is)
    2. A profiler-style results directory. An AIS perf model is tuned with
       its measured points and written to a temporary directory.

    Args:
        planner_profile_data: Path from --planner-profile-data argument.
        model: Model name recorded in the AIS perf model of a directory; the
            name of the directory when ``None``.
        backend: Engine backend recorded in that AIS perf model.
        nextn: Speculative decoding depth recorded in that AIS perf model.

    Returns:
        ProfileDataResult with npz_path or ais_perf_model, and the tmpdir for cleanup.

    Raises:
        FileNotFoundError: If path doesn't contain valid profile data in any supported format.
        ValueError: If the points of a directory do not allow a fit.
    """
    if planner_profile_data is None:
        return ProfileDataResult(npz_path=None, tmpdir=None)

    from .utils.planner_profiler_perf_data_converter import (
        is_mocker_format_npz,
        is_profile_results_dir,
        write_ais_perf_model,
    )

    if is_mocker_format_npz(planner_profile_data):
        logger.info(f"Using mocker-format NPZ file: {planner_profile_data}")
        return ProfileDataResult(npz_path=planner_profile_data, tmpdir=None)

    if is_profile_results_dir(planner_profile_data):
        logger.info(
            "Detected profiler-style results directory at %s, tuning an AIS perf "
            "model with it...",
            planner_profile_data,
        )
        tmpdir = tempfile.TemporaryDirectory(prefix="mocker_perf_data_")
        try:
            ais_perf_model = write_ais_perf_model(
                planner_profile_data,
                Path(tmpdir.name) / "ais_perf_model",
                model=model or planner_profile_data.resolve().name,
                backend=backend,
                nextn=nextn,
            )
        except Exception:
            tmpdir.cleanup()
            raise
        return ProfileDataResult(
            npz_path=None, tmpdir=tmpdir, ais_perf_model=ais_perf_model
        )

    raise FileNotFoundError(
        f"Path '{planner_profile_data}' is neither a mocker-format NPZ file nor a valid profiler results directory.\n"
        f"Expected either:\n"
        f"  - A .npz file with keys: prefill_isl, prefill_ttft_ms, decode_active_kv_tokens, decode_context_length, decode_itl\n"
        f"  - A directory containing selected_prefill_interpolation/raw_data.npz and selected_decode_interpolation/raw_data.npz\n"
        f"  - A directory containing prefill_raw_data.json and decode_raw_data.json"
    )


def use_planner_profile_data(args: argparse.Namespace) -> ProfileDataResult:
    """Resolve ``--planner-profile-data`` and make it the timing input of ``args``.

    A lookup-table file stays in ``args.planner_profile_data``. A profiler
    results directory becomes the AIS perf model value of ``args``, tuned for
    ``--model-path``, ``--engine-type`` and ``--ais-nextn``; together with an
    old AIS input it is a ``ValueError``. With ``--extra-engine-args`` the
    profile data is not used for timing, as before.

    The result owns the temporary directory of that AIS perf model: keep it
    until the workers have stopped.
    """
    result = resolve_planner_profile_data(
        args.planner_profile_data,
        model=args.model_path,
        backend=args.engine_type,
        nextn=args.ais_nextn or 0,
    )
    args.planner_profile_data = result.npz_path
    if result.ais_perf_model is not None and args.extra_engine_args is None:
        if old_ais_perf_inputs(args):
            raise ValueError("choose one timing provider: AIS or planner_profile_data")
        args.ais_perf_model_value = str(result.ais_perf_model)
        args.ais_perf_model_source = "--planner-profile-data"
    return result


def validate_worker_type_args(args: argparse.Namespace) -> None:
    """
    Resolve disaggregation mode from --disaggregation-mode or legacy boolean flags.
    Raises ValueError if validation fails.
    """
    import warnings

    explicit_mode = args.disaggregation_mode is not None
    has_legacy = args.is_prefill_worker or args.is_decode_worker

    if has_legacy and explicit_mode:
        raise ValueError(
            "Cannot combine --is-prefill-worker/--is-decode-worker with "
            "--disaggregation-mode. Use only --disaggregation-mode."
        )

    if has_legacy:
        if args.is_prefill_worker and args.is_decode_worker:
            raise ValueError(
                "Cannot specify both --is-prefill-worker and --is-decode-worker. "
                "A worker must be either prefill, decode, or aggregated (neither flag set)."
            )
        if args.is_prefill_worker:
            warnings.warn(
                "--is-prefill-worker is deprecated, use --disaggregation-mode=prefill",
                DeprecationWarning,
                stacklevel=2,
            )
            args.disaggregation_mode = "prefill"
        elif args.is_decode_worker:
            warnings.warn(
                "--is-decode-worker is deprecated, use --disaggregation-mode=decode",
                DeprecationWarning,
                stacklevel=2,
            )
            args.disaggregation_mode = "decode"

    # Apply default if neither new flag nor legacy flags were provided
    if args.disaggregation_mode is None:
        args.disaggregation_mode = "agg"

    # Sync booleans from disaggregation_mode
    args.is_prefill_worker = args.disaggregation_mode == "prefill"
    args.is_decode_worker = args.disaggregation_mode == "decode"


def parse_json_object(value: str) -> dict:
    """Parse a command-line JSON object, such as a ``disagg_spec_decode`` block."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def parse_bootstrap_ports(ports_str: str | None) -> list[int]:
    """Parse comma-separated bootstrap ports string into list of integers."""
    if not ports_str:
        return []
    return [int(p.strip()) for p in ports_str.split(",")]


class _AisPerfModelOccurrence(argparse.Action):
    """Record every use of ``--ais-perf-model`` as ``(option string, value)``.

    The value is ``None`` when none was given.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        occurrences = getattr(namespace, self.dest, None) or []
        setattr(namespace, self.dest, [*occurrences, (option_string, values)])


def set_ais_perf_model_attributes(
    parser: argparse.ArgumentParser, args: argparse.Namespace, env: str | None
) -> None:
    """Replace the recorded uses of ``--ais-perf-model`` by three attributes.

    ``env`` is ``DYN_AIS_PERF_MODEL`` of the mocker ``args`` was parsed for;
    ``None`` or empty is unset. Sets ``ais_perf_model_without_value``,
    ``ais_perf_model_value`` (the value typed last, else ``env``) and
    ``ais_perf_model_source`` (the name of what gave the value). A
    combination with no single meaning is an error of ``parser``.
    """
    env = env or None
    occurrences = args.ais_perf_model_occurrences or []
    del args.ais_perf_model_occurrences
    bare = [flag for flag, value in occurrences if value is None]
    valued = [(flag, value) for flag, value in occurrences if value is not None]
    if any(flag == "--aic-perf-model" for flag, _ in valued):
        parser.error("--aic-perf-model takes no value; write --ais-perf-model VALUE")
    if bare and valued:
        parser.error(
            "--ais-perf-model is given with and without a value; write it once, "
            "with the value"
        )
    if bare and env is not None:
        parser.error(
            f"--ais-perf-model without a value cannot be combined with {AIS_PERF_MODEL_ENV}"
        )
    args.ais_perf_model_without_value = bool(bare)
    if valued:
        # As for every other option with a value, the last one typed is used.
        args.ais_perf_model_value = valued[-1][1]
        args.ais_perf_model_source = "--ais-perf-model"
    else:
        args.ais_perf_model_value = env
        args.ais_perf_model_source = None if env is None else AIS_PERF_MODEL_ENV


def _old_ais_help(flag: str, text: str) -> str:
    """Return the help of an old AIS input: the deprecation sentence, then ``text``."""
    deprecated = Deprecated(
        "--ais-perf-model VALUE", remove_in=AIS_OLD_INPUTS_REMOVE_IN
    )
    return deprecated.message(flag) + " " + text


def _add_mocker_arguments(parser: argparse.ArgumentParser, env: ArgEnv | None) -> None:
    """Register every mocker argument but ``--version`` on ``parser``.

    When ``env`` is ``None`` the env defaults come from ``os.environ``.
    """
    environ = os.environ if env is None else env.environ
    engine_defaults = normalize_mocker_config()["engine"]

    # Basic configuration
    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to model directory or HuggingFace model ID for tokenizer",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=None,
        help=f"Dynamo endpoint string (default: {DEFAULT_ENDPOINT} for aggregated/decode, {DEFAULT_PREFILL_ENDPOINT} for prefill)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Model name for API responses (default: derived from model-path)",
    )

    # Engine CLI options (lowered to the AISimulate configuration)
    parser.add_argument(
        "--num-gpu-blocks-override",
        type=int,
        dest="num_gpu_blocks",
        default=None,
        help="Explicit usable GPU-block capacity per data-parallel rank for the mock "
        "KV cache. When unset, AIS-backed mocker estimates the value; non-AIS "
        "mocker uses 16384.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Token block size for KV cache blocks. When unset, the default "
        "depends on engine: vLLM 64, SGLang 1, TRTLLM 32.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum sequence length, including prompt and generated tokens. "
        "When omitted, no model-length limit is enforced.",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=engine_defaults["max_num_seqs"],
        help="Maximum number of sequences per iteration (default: 256)",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=engine_defaults["max_num_batched_tokens"],
        help="Maximum number of batched tokens per iteration (default: 8192)",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action="store_true",
        dest="enable_prefix_caching",
        default=engine_defaults["enable_prefix_caching"],
        help="Enable automatic prefix caching (default: True)",
    )
    parser.add_argument(
        "--no-enable-prefix-caching",
        action="store_false",
        dest="enable_prefix_caching",
        default=None,
        help="Disable automatic prefix caching",
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        dest="enable_chunked_prefill",
        default=engine_defaults["enable_chunked_prefill"],
        help="Enable chunked prefill (default: True)",
    )
    parser.add_argument(
        "--no-enable-chunked-prefill",
        action="store_false",
        dest="enable_chunked_prefill",
        default=None,
        help="Disable chunked prefill",
    )
    parser.add_argument(
        "--preemption-mode",
        type=str,
        default=engine_defaults["preemption_mode"],
        help="Preemption mode for decode eviction under memory pressure. "
        "'lifo' (default) evicts the newest request (matches vLLM v1), "
        "'fifo' evicts the oldest request.",
    )
    parser.add_argument(
        "--speedup-ratio",
        type=float,
        default=engine_defaults["speedup_ratio"],
        help="Speedup ratio for mock execution (default: 1.0). Use 0 for infinite speedup (no simulation delays).",
    )
    parser.add_argument(
        "--decode-speedup-ratio",
        type=float,
        default=engine_defaults["decode_speedup_ratio"],
        help="Additional speedup multiplier applied only to decode steps (default: 1.0). "
        "Models speculative decoding (e.g. Eagle) where decode throughput improves "
        "without affecting prefill latency. Effective decode speedup is speedup_ratio * decode_speedup_ratio.",
    )
    parser.add_argument(
        "--data-parallel-size",
        type=int,
        dest="dp_size",
        default=None,
        help="Number of data parallel replicas (default: 1)",
    )
    parser.add_argument(
        "--startup-time",
        type=float,
        default=None,
        help="Simulated engine startup time in seconds (default: None)",
    )
    parser.add_argument(
        "--planner-profile-data",
        type=Path,
        default=None,
        help="Path to a mocker-format .npz file with timing lookup tables, or to a "
        "profiler results directory containing selected_prefill_interpolation/ and "
        "selected_decode_interpolation/ subdirectories, which tunes an AIS perf model "
        "(default: None, uses hardcoded polynomials)",
    )
    parser.add_argument(
        "--ais-perf-model",
        "--aic-perf-model",
        dest="ais_perf_model_occurrences",
        action=_AisPerfModelOccurrence,
        nargs="?",
        default=None,
        metavar="VALUE",
        help="Use AISimulate's perf model for latency prediction. VALUE is a "
        "JSON/YAML file or inline JSON: one perf model config, or a list of "
        f"configs with one worker_type each (env: {AIS_PERF_MODEL_ENV}). The config of "
        "this worker's type is used. Requires aisim installed. Without "
        "VALUE (deprecated) the perf model is built from --model-path, "
        "--engine-type and the flat --ais-* flags.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="GPU memory fraction for AIS KV capacity estimation with vLLM "
        "(default: 0.9).",
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=None,
        help="Static memory fraction for AIS KV capacity estimation with SGLang "
        "(default: 0.88).",
    )
    parser.add_argument(
        "--free-gpu-memory-fraction",
        type=float,
        default=None,
        help="Fraction of free GPU memory (after model load) for the KV cache, "
        "for AIS KV capacity estimation with TRT-LLM (default: 0.9).",
    )
    parser.add_argument(
        "--ais-system",
        "--aic-system",
        dest="ais_system",
        type=str,
        default=None,
        help=_old_ais_help(
            "--ais-system",
            "AIS system name (e.g., 'h200_sxm'). Used with --ais-perf-model without a value.",
        ),
    )
    parser.add_argument(
        "--ais-backend",
        "--aic-backend",
        dest="ais_backend",
        type=str,
        default=None,
        help=_old_ais_help(
            "--ais-backend",
            "AIS backend name used for perf database lookups. When unset, "
            "falls back to --engine-type. Set this to decouple the AIS perf model "
            "from the simulated engine type (e.g. simulate with vllm while using "
            "trtllm AIS data).",
        ),
    )
    parser.add_argument(
        "--ais-backend-version",
        "--aic-backend-version",
        dest="ais_backend_version",
        type=str,
        default=None,
        help=_old_ais_help(
            "--ais-backend-version",
            "AIS performance-database version: 'current', 'previous', or 'next' "
            "when available, or a version assigned to one of those slots. "
            "Defaults to the release database's 'current' slot.",
        ),
    )
    parser.add_argument(
        "--ais-tp-size",
        "--aic-tp-size",
        dest="ais_tp_size",
        type=int,
        default=None,
        help=_old_ais_help(
            "--ais-tp-size",
            "Tensor parallel size for AIS latency prediction (default: 1). "
            "Only affects AIS performance model lookups, not mocker scheduling.",
        ),
    )
    parser.add_argument(
        "--ais-moe-tp-size",
        "--aic-moe-tp-size",
        dest="ais_moe_tp_size",
        type=int,
        default=None,
        help=_old_ais_help(
            "--ais-moe-tp-size",
            "MoE tensor-parallel size for AIS latency prediction. "
            "Required for MoE models. Constraint: ais_tp_size * ais_attention_dp_size == ais_moe_tp_size * ais_moe_ep_size.",
        ),
    )
    parser.add_argument(
        "--ais-moe-ep-size",
        "--aic-moe-ep-size",
        dest="ais_moe_ep_size",
        type=int,
        default=None,
        help=_old_ais_help(
            "--ais-moe-ep-size",
            "MoE expert-parallel size for AIS latency prediction. "
            "Required for MoE models. Constraint: ais_tp_size * ais_attention_dp_size == ais_moe_tp_size * ais_moe_ep_size.",
        ),
    )
    parser.add_argument(
        "--ais-attention-dp-size",
        "--aic-attention-dp-size",
        dest="ais_attention_dp_size",
        type=int,
        default=None,
        help=_old_ais_help(
            "--ais-attention-dp-size",
            "Attention data-parallel size for AIS latency prediction (default: 1). "
            "Corresponds to the 'dp' dimension in AIS CLI output.",
        ),
    )
    parser.add_argument(
        "--ais-nextn",
        "--aic-nextn",
        dest="ais_nextn",
        type=int,
        default=None,
        help="[EXPERIMENTAL] Number of MTP draft tokens to sample (1-5).",
    )
    parser.add_argument(
        "--ais-nextn-accept-rates",
        "--aic-nextn-accept-rates",
        dest="ais_nextn_accept_rates",
        type=str,
        default=None,
        help=(
            "[EXPERIMENTAL] Comma-separated conditional MTP acceptance rates. "
            "Entry i is P(draft i accepted | all earlier drafts were accepted)."
        ),
    )
    parser.add_argument(
        "--ais-mtp-seed",
        "--aic-mtp-seed",
        dest="ais_mtp_seed",
        type=int,
        default=engine_defaults["aic_mtp_seed"],
        help="[EXPERIMENTAL] Base RNG seed for mocker MTP burst sampling.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of mocker workers to launch in the same process (default: 1). "
        "All workers share the same tokio runtime and thread pool.",
    )
    parser.add_argument(
        "--ais-perf-config",
        type=parse_ais_perf_config,
        default=None,
        help=_old_ais_help(
            "--ais-perf-config",
            "Complete ForwardPassPerfModelConfig as JSON or a JSON/YAML file.",
        ),
    )

    # Reasoning token output
    parser.add_argument(
        "--reasoning",
        type=str,
        default=None,
        help="Enable reasoning token output. JSON object with fields: "
        "start_thinking_token_id (u32), end_thinking_token_id (u32), thinking_ratio (0.0-1.0). "
        'Example: \'{"start_thinking_token_id": 123, "end_thinking_token_id": 456, "thinking_ratio": 0.6}\'',
    )
    parser.add_argument(
        "--response-replay-trace-path",
        type=str,
        default=None,
        help=(
            "Optional Mooncake JSONL trace containing output_token_ids for "
            "output_replay_id annotation lookup."
        ),
    )

    # Engine type selection
    parser.add_argument(
        "--engine-type",
        type=str,
        default=engine_defaults["backend"],
        help="Engine simulation type: 'vllm' (default), 'sglang', or 'trtllm'.",
    )

    # SGLang-specific configuration
    parser.add_argument(
        "--sglang-schedule-policy",
        type=str,
        default=None,
        choices=["fifo", "lpm"],
        help="SGLang scheduling policy: 'fifo' (default) or 'lpm' (longest prefix match).",
    )
    parser.add_argument(
        "--sglang-max-prefill-tokens",
        type=int,
        default=None,
        help="SGLang maximum prefill tokens budget per batch (default: 16384).",
    )
    parser.add_argument(
        "--sglang-chunked-prefill-size",
        type=int,
        default=None,
        help="SGLang chunked prefill size — max tokens per chunk (default: 8192).",
    )
    parser.add_argument(
        "--sglang-clip-max-new-tokens",
        type=int,
        default=None,
        help="SGLang clip max new tokens for admission budget (default: 4096).",
    )
    parser.add_argument(
        "--sglang-schedule-conservativeness",
        type=float,
        default=None,
        help="SGLang schedule conservativeness factor 0.0-1.0 (default: 1.0).",
    )
    parser.add_argument(
        "--sglang-generate",
        action="store_true",
        default=False,
        help="Serve native streaming SGLang /generate requests (default: disabled).",
    )
    parser.add_argument(
        "--systemone-serial",
        action="store_true",
        help="Enable the serial SystemOne profile: native SGLang, aggregated, DP1, "
        "with scheduler max_num_seqs=1 (default: disabled).",
    )

    # TensorRT-LLM-specific configuration
    parser.add_argument(
        "--trtllm-capacity-scheduler-policy",
        type=str,
        default=None,
        help="TRT-LLM capacity scheduler policy. v1 supports only "
        "'guaranteed_no_evict' (default).",
    )

    # Legacy support - allow direct JSON file specification
    parser.add_argument(
        "--extra-engine-args",
        type=Path,
        help="Path to JSON file with mocker configuration. "
        "If provided, overrides individual CLI arguments.",
    )

    # Worker type configuration
    parser.add_argument(
        "--disaggregation-mode",
        type=str,
        default=None,
        choices=["agg", "prefill", "decode"],
        help="Worker disaggregation mode: 'agg' (default, aggregated), "
        "'prefill' (prefill-only worker), or 'decode' (decode-only worker).",
    )
    parser.add_argument(
        "--decode-first",
        action="store_true",
        default=False,
        help="Decode-first disaggregation: a decode worker registers decode_first and "
        "admits each request with its first output; a prefill worker refuses a request "
        "without that admission.",
    )

    # Disaggregated speculative decoding: card keys and the pairing taint.
    parser.add_argument(
        "--model-role",
        type=str,
        default=None,
        choices=["target", "draft"],
        help="Speculative-decoding role published on the card: 'target' on a target "
        "model's decoders, 'draft' on draft-model workers (default: none).",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=None,
        help="The draft model's name, published on a target model's decoders "
        "(default: none).",
    )
    parser.add_argument(
        "--disagg-spec-decode",
        type=parse_json_object,
        default=None,
        help="The versioned speculative-decoding block published on the card, as a JSON "
        'object such as {"version": 1, "order": "decode_first"} (default: none).',
    )
    parser.add_argument(
        "--spec-decode-draft-decoder",
        type=str,
        default=None,
        help="The draft decoder this worker is paired with, published as the "
        "dynamo.spec_decode/draft_decoder=<id> taint (default: none).",
    )
    # Disaggregated speculative decoding: test behaviors.
    parser.add_argument(
        "--spec-decode-accept",
        type=str,
        default="offered",
        choices=["offered", "target", "draft", "none"],
        help="Which offered models a decode-first target decoder accepts: every offered "
        "model, the target, the draft, or none (default: offered).",
    )
    parser.add_argument(
        "--spec-decode-plain-prefill",
        action="store_true",
        default=False,
        help="A --decode-first prefill worker runs a request without a decode admission as "
        "a plain prefill instead of refusing it (mixed-version tests).",
    )
    parser.add_argument(
        "--spec-decode-session-wait-ms",
        type=int,
        default=0,
        help="How long a session target decoder waits before its first token, standing "
        "in for its wait for the draft's state, in milliseconds (default: 0).",
    )
    parser.add_argument(
        "--spec-decode-fault-dir",
        type=str,
        default=None,
        help="Directory where request-injected spec_decode_fault annotations record that "
        "they fired, so each fires once per spec_decode_test_id across workers "
        "(default: a fault fires on every request naming it).",
    )
    parser.add_argument(
        "--is-prefill-worker",
        action="store_true",
        default=False,
        help="DEPRECATED: use --disaggregation-mode=prefill. "
        "Register as Prefill model type instead of Chat+Completions (default: False)",
    )
    parser.add_argument(
        "--is-decode-worker",
        action="store_true",
        default=False,
        help="DEPRECATED: use --disaggregation-mode=decode. "
        "Mark this as a decode worker which does not publish KV events (default: False)",
    )
    parser.add_argument(
        "--zmq-kv-events-ports",
        type=str,
        default=None,
        help="Comma-separated list of ZMQ PUB base ports for KV event publishing "
        "in vLLM native wire format. One port per worker (must match --num-workers). "
        "Each worker's DP ranks bind on base_port + dp_rank. A KvEventPublisher relay "
        "subscribes and forwards events to NATS. (default: None, disabled)",
    )
    parser.add_argument(
        "--zmq-replay-ports",
        type=str,
        default=None,
        help="Comma-separated list of ZMQ ROUTER base ports for KV event replay. "
        "One port per worker (must match --num-workers). "
        "Each worker's DP ranks bind on base_port + dp_rank. "
        "Used alongside --zmq-kv-events-ports for gap recovery. (default: None, disabled)",
    )
    parser.add_argument(
        "--bootstrap-ports",
        type=str,
        default=None,
        help="Comma-separated list of bootstrap ports for disaggregated serving rendezvous. "
        "One port per worker (must match --num-workers). "
        "Prefill workers listen on these ports; decode workers connect to them. "
        "If not specified, bootstrap rendezvous is disabled.",
    )

    # KV cache transfer latency simulation
    parser.add_argument(
        "--kv-transfer-bandwidth",
        type=float,
        default=engine_defaults["kv_transfer_bandwidth"],
        help="KV cache transfer bandwidth in GB/s for disaggregated serving latency simulation. "
        "When unset, uses the AISimulate engine default. Set to 0 to disable KV transfer delay. "
        "For intra-node NVLink, typical value is ~450.",
    )
    parser.add_argument(
        "--kv-transfer-timing-mode",
        default=engine_defaults["kv_transfer_timing_mode"],
        help="Physical KV footprint used for coordinated disaggregated transfer timing.",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        type=str,
        default="auto",
        choices=[
            "auto",
            "bfloat16",
            "fp8",
            "fp8_ds_mla",
            "fp8_e4m3",
            "fp8_e5m2",
            "fp8_inc",
        ],
        help="Data type for KV cache, used to compute kv_bytes_per_token. "
        "'auto' uses the model's dtype (default).",
    )
    parser.add_argument(
        "--kv-bytes-per-token",
        type=int,
        default=None,
        help="KV cache bytes per token. If not specified, auto-computed from model config "
        "using: num_layers * 2 * num_kv_heads * head_dim * dtype_bytes.",
    )
    parser.add_argument(
        "--num-host-blocks",
        type=int,
        default=None,
        help="Enable native vLLM G2 (host) KV offload with this per-DP-rank host cache "
        "capacity in blocks. Host blocks are sized by --kv-bytes-per-token. Requires "
        "prefix caching.",
    )
    for direction in ("d2h", "h2d"):
        parser.add_argument(
            f"--host-offload-{direction}-bandwidth-gbps",
            type=float,
            default=None,
            help=f"Per-DP-rank native G2 {direction.upper()} bandwidth in decimal GB/s "
            "(AISimulate default when unset; 0 is unlimited). Requires --num-host-blocks.",
        )
    parser.add_argument(
        "--stagger-delay",
        type=float,
        default=0.0,
        help=(
            "Delay in seconds between launching each worker. "
            "Set to 0 to disable staggering (default). "
            "Use -1 for auto mode (0.1s for 33-128 workers, 0.2s for >128 workers, 0 otherwise)."
        ),
    )
    parser.add_argument(
        "--discovery-backend",
        type=str,
        choices=["kubernetes", "etcd", "file", "mem"],
        default=environ.get("DYN_DISCOVERY_BACKEND", "etcd"),
        help="Discovery backend: kubernetes (K8s API), etcd (distributed KV), file (local filesystem), mem (in-memory). Etcd uses the ETCD_* env vars (e.g. ETCD_ENDPOINTS) for connection details. File uses root dir from env var DYN_FILE_KV or defaults to $TMPDIR/dynamo_store_kv.",
    )
    parser.add_argument(
        "--request-plane",
        type=str,
        choices=["nats", "tcp"],
        default=environ.get("DYN_REQUEST_PLANE", "tcp"),
        help="Determines how requests are distributed from routers to workers. 'tcp' is fastest [nats|tcp]",
    )
    parser.add_argument(
        "--response-plane",
        type=str,
        choices=["tcp", "quic", "velo"],
        default=environ.get("DYN_RESPONSE_PLANE"),
        help="Select the response transport. Frontend and workers must match.",
    )
    parser.add_argument(
        "--event-plane",
        type=str,
        choices=["nats", "zmq"],
        default=environ.get("DYN_EVENT_PLANE"),
        help="Determines how events are published [nats|zmq]. If unset, "
        "auto-detected from --discovery-backend (zmq for file/mem, nats "
        "for etcd/kubernetes).",
    )

    # Same flags the frontend and engine backends expose, so a mocker can stand
    # in for a real worker set when exercising per-role routing.
    add_worker_router_arguments(parser, env=env)


def build_mocker_parser(
    env: Mapping[str, str],
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """The argument parser of a mocker that runs with ``env``.

    Env defaults come from ``env`` only, never ``os.environ``. Registers what
    ``parse_args`` registers, without ``--help`` and ``--version``. Parsing
    ``--ais-perf-config`` reads its file; to read no local file, give a
    ``parser`` that keeps values as typed. Nothing ``parse_args`` does after
    parsing is done here: call ``set_ais_perf_model_attributes`` on the parsed
    namespace before ``old_ais_perf_inputs`` reads it.
    """
    if parser is None:
        parser = argparse.ArgumentParser(add_help=False)
    _add_mocker_arguments(parser, ArgEnv(environ=dict(env)))
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the Dynamo mocker engine.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Mocker engine for testing Dynamo LLM infrastructure with vLLM-style CLI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"Dynamo Mocker {__version__}"
    )
    _add_mocker_arguments(parser, None)

    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    spellings: dict[str, str] = {}
    for token in argv:
        flag = token.split("=", 1)[0]
        if flag.startswith(("--ais-", "--aic-")):
            canonical = flag.replace("--aic-", "--ais-", 1)
            if canonical in spellings and spellings[canonical] != flag:
                parser.error(
                    f"{canonical} and its legacy --aic spelling cannot be combined"
                )
            spellings[canonical] = flag
    args = parser.parse_args(argv)
    set_ais_perf_model_attributes(parser, args, env_value(AIS_PERF_MODEL_ENV))
    old_ais_perf = old_ais_perf_inputs(args)
    if args.ais_perf_model_value is not None and old_ais_perf:
        parser.error(
            f"{args.ais_perf_model_source} cannot be combined with "
            f"{join_names(old_ais_perf)}"
        )
    if (
        args.ais_perf_model_value is not None
        and args.planner_profile_data is not None
        # With an engine args file the profile data is not read.
        and args.extra_engine_args is None
    ):
        parser.error(
            f"{args.ais_perf_model_source} cannot be combined with "
            "--planner-profile-data"
        )
    # Collect them into their own config object, matching the backends.
    args.router_advertisement = WorkerRouterConfig.from_cli_args(args)

    validate_worker_type_args(args)
    if args.systemone_serial:
        explicit_max_num_seqs = any(
            token.startswith("--")
            and token != "--"
            and "--max-num-seqs".startswith(token.split("=", 1)[0])
            for token in argv
        )
        if explicit_max_num_seqs and args.max_num_seqs != 1:
            parser.error("--systemone-serial requires --max-num-seqs=1")
        args.max_num_seqs = 1

    # Validate num_workers
    if args.num_workers < 1:
        raise ValueError(f"--num-workers must be at least 1, got {args.num_workers}")

    # Parse and validate bootstrap_ports
    args.bootstrap_ports_list = parse_bootstrap_ports(args.bootstrap_ports)
    if args.bootstrap_ports_list:
        if len(args.bootstrap_ports_list) != args.num_workers:
            raise ValueError(
                f"--bootstrap-ports must have exactly --num-workers ({args.num_workers}) ports, "
                f"got {len(args.bootstrap_ports_list)}: {args.bootstrap_ports_list}"
            )

    # Parse and validate zmq_kv_events_ports (same comma-separated format as bootstrap_ports)
    args.zmq_kv_events_ports_list = parse_bootstrap_ports(args.zmq_kv_events_ports)
    if args.zmq_kv_events_ports_list:
        if len(args.zmq_kv_events_ports_list) != args.num_workers:
            raise ValueError(
                f"--zmq-kv-events-ports must have exactly --num-workers ({args.num_workers}) ports, "
                f"got {len(args.zmq_kv_events_ports_list)}: {args.zmq_kv_events_ports_list}"
            )

    # Parse and validate zmq_replay_ports
    args.zmq_replay_ports_list = parse_bootstrap_ports(args.zmq_replay_ports)
    if args.zmq_replay_ports_list:
        if not args.zmq_kv_events_ports_list:
            raise ValueError("--zmq-replay-ports requires --zmq-kv-events-ports")
        if len(args.zmq_replay_ports_list) != args.num_workers:
            raise ValueError(
                f"--zmq-replay-ports must have exactly --num-workers ({args.num_workers}) ports, "
                f"got {len(args.zmq_replay_ports_list)}: {args.zmq_replay_ports_list}"
            )

    # Set endpoint default based on worker type if not explicitly provided
    if args.endpoint is None:
        if args.is_prefill_worker:
            args.endpoint = DEFAULT_PREFILL_ENDPOINT
            logger.debug(f"Using default prefill endpoint: {args.endpoint}")
        else:
            args.endpoint = DEFAULT_ENDPOINT
            logger.debug(f"Using default endpoint: {args.endpoint}")
    # Last, so that an error above is reported without a warning before it.
    if old_ais_perf:
        Deprecated("--ais-perf-model VALUE", remove_in=AIS_OLD_INPUTS_REMOVE_IN).warn(
            old_ais_perf, stacklevel=2
        )
    return args
