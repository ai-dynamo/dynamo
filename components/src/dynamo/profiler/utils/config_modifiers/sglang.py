# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import re
from typing import Tuple
from uuid import uuid4

from dynamo.planner.config.defaults import SubComponentType
from dynamo.profiler.utils.config import (
    Component,
    Config,
    append_argument,
    break_arguments,
    find_main_container,
    get_component_by_name,
    get_component_name_by_type,
    get_main_container,
    get_worker_component_from_config,
    remove_all_argument_occurrences,
    remove_valued_arguments,
    set_argument_value,
    set_unique_argument_value,
    setup_worker_component_resources,
    update_image,
    validate_and_get_worker_args,
)
from dynamo.profiler.utils.config_modifiers.protocol import BaseConfigModifier
from dynamo.profiler.utils.defaults import DYNAMO_RUN_DEFAULT_PORT, EngineType
from dynamo.profiler.utils.dgd_template import load_dgd_template

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S"
)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


def _arg_value_any(args: list[str], keys: tuple[str, ...]) -> str | None:
    for idx in range(len(args) - 1, -1, -1):
        arg = args[idx]
        for key in keys:
            if arg.startswith(f"{key}="):
                return arg.split("=", 1)[1]
            if arg == key:
                return args[idx + 1] if idx + 1 < len(args) else None
    return None


def _arg_value(args: list[str], key: str) -> str | None:
    return _arg_value_any(args, (key,))


def _int_arg_value(args: list[str], keys: tuple[str, ...], default: int) -> int:
    try:
        return int(_arg_value_any(args, keys) or "")
    except ValueError:
        return default


def _has_arg(args: list[str], key: str) -> bool:
    return any(arg == key or arg.startswith(f"{key}=") for arg in args)


_LEGACY_DP_ARGS = ("--data-parallel-size", "--dp-size", "--dp")
# SGLang 1.0.0 removed --enable-dp-attention; attention DP is sized directly.
_ATTN_DP_ARGS = ("--attention-data-parallel-size", "--attn-dp-size")


# SGLang 0.5.21 removed these aliases, which argparse now rejects as ambiguous;
# generator templates still emit them, so map each to the -decode form it meant.
_LEGACY_CUDA_GRAPH_ARGS = {
    "--cuda-graph-bs": "--cuda-graph-bs-decode",
    "--cuda-graph-max-bs": "--cuda-graph-max-bs-decode",
}


# SGLang 1.0.0 removed --disable-cuda-graph in favor of per-phase flags.
_SPLIT_DISABLE_CUDA_GRAPH_ARGS = (
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
)


def _uses_sglang_1_cli(image: str | None) -> bool:
    # Published Dynamo 1.8 images are the first to ship SGLang 1.0.
    # Custom images follow the current main runtime.
    if not (image or "").startswith("nvcr.io/nvidia/ai-dynamo/sglang-runtime"):
        return True
    image_name = (image or "").partition("@")[0].rsplit("/", 1)[-1]
    tag = image_name.rpartition(":")[2]
    version = re.match(r"^v?(\d+)\.(\d+)\.(\d+)(?:$|[-.])", tag)
    return version is None or tuple(map(int, version.groups())) >= (1, 8, 0)


def _rename_legacy_cuda_graph_args(
    args: list[str], *, sglang_1_cli: bool = True
) -> list[str]:
    parsed_args = break_arguments(args)
    renamed: list[str] = []
    for arg in parsed_args:
        if arg == "--disable-cuda-graph" and sglang_1_cli:
            logger.info(
                "Replacing removed SGLang arg --disable-cuda-graph with %s",
                " ".join(_SPLIT_DISABLE_CUDA_GRAPH_ARGS),
            )
            renamed.extend(
                flag
                for flag in _SPLIT_DISABLE_CUDA_GRAPH_ARGS
                if flag not in parsed_args and flag not in renamed
            )
            continue
        name, sep, value = arg.partition("=")
        new_name = _LEGACY_CUDA_GRAPH_ARGS.get(name)
        if new_name is not None:
            logger.info("Renaming removed SGLang arg %s to %s", name, new_name)
            arg = f"{new_name}{sep}{value}"
        renamed.append(arg)
    return renamed


def _positive_dp_size(args: list[str], keys: tuple[str, ...]) -> int:
    size = 1
    for idx, arg in enumerate(args):
        for key in keys:
            if arg != key and not arg.startswith(f"{key}="):
                continue
            value = (
                arg.partition("=")[2]
                if "=" in arg
                else args[idx + 1]
                if idx + 1 < len(args)
                else ""
            )
            try:
                size = int(value)
            except ValueError as exc:
                raise ValueError(
                    "SGLang data parallel size must have an integer value, "
                    f"got {value!r}"
                ) from exc
            if size <= 0:
                raise ValueError(
                    "SGLang data parallel size must be greater than zero, "
                    f"got {size}"
                )
    return size


def _translate_legacy_dp_attention_args(
    args: list[str], *, sglang_1_cli: bool = True
) -> list[str]:
    if "--enable-dp-attention" not in args:
        return args
    dp_size = _positive_dp_size(args, _LEGACY_DP_ARGS)
    attn_dp_size = _positive_dp_size(args, _ATTN_DP_ARGS)
    if not sglang_1_cli:
        return args
    translated = [arg for arg in args if arg != "--enable-dp-attention"]
    # SGLang migrates the legacy width only when attention DP is at its default.
    # With an explicit width above one, legacy DP still counts replicas.
    if attn_dp_size == 1:
        for key in (*_LEGACY_DP_ARGS, *_ATTN_DP_ARGS):
            translated = remove_all_argument_occurrences(translated, key)
        logger.info(
            "Translating removed SGLang arg --enable-dp-attention to "
            "--attn-dp-size %s",
            dp_size,
        )
        translated = append_argument(translated, ["--attn-dp-size", str(dp_size)])
    return translated


def _ensure_safe_prefill_cuda_graph_bs(args: list[str]) -> list[str]:
    args = list(args)
    parsed_args = break_arguments(args)
    if _has_arg(parsed_args, "--cuda-graph-bs-decode") or any(
        _has_arg(parsed_args, key)
        for key in ("--disable-cuda-graph", "--disable-decode-cuda-graph")
    ):
        return args

    max_running_requests = _arg_value(parsed_args, "--max-running-requests")
    try:
        max_running_requests_int = int(max_running_requests or "")
    except ValueError:
        return args

    if max_running_requests_int == 1:
        dp_keys = (
            _ATTN_DP_ARGS
            if any(_has_arg(parsed_args, key) for key in _ATTN_DP_ARGS)
            else _LEGACY_DP_ARGS
        )
        if (
            _has_arg(parsed_args, "--enable-dp-attention")
            and _positive_dp_size(parsed_args, _ATTN_DP_ARGS) == 1
        ):
            dp_keys = _LEGACY_DP_ARGS
        dp_size = _int_arg_value(parsed_args, dp_keys, default=1)
        safe_bs = max(1, dp_size)
        args = append_argument(args, ["--cuda-graph-bs-decode", str(safe_bs)])
    return args


def _normalize_prefill_dp_limits(args: list[str]) -> list[str]:
    """Keep SGLang's per-rank request limit positive under DP attention."""
    args = _ensure_safe_prefill_cuda_graph_bs(args)
    parsed_args = break_arguments(args)
    if _has_arg(parsed_args, "--enable-dp-attention"):
        dp_keys = (
            _LEGACY_DP_ARGS
            if _positive_dp_size(parsed_args, _ATTN_DP_ARGS) == 1
            else _ATTN_DP_ARGS
        )
    elif any(_has_arg(parsed_args, key) for key in _ATTN_DP_ARGS):
        dp_keys = _ATTN_DP_ARGS
    else:
        return args

    dp_size_value = _arg_value_any(parsed_args, dp_keys)
    if dp_size_value is None:
        if any(_has_arg(parsed_args, key) for key in dp_keys):
            raise ValueError("SGLang data parallel size must have an integer value")
        dp_size = 1
    else:
        try:
            dp_size = int(dp_size_value)
        except ValueError as exc:
            raise ValueError(
                "SGLang data parallel size must be an integer, "
                f"got {dp_size_value!r}"
            ) from exc
        if dp_size <= 0:
            raise ValueError(
                f"SGLang data parallel size must be greater than zero, got {dp_size}"
            )

    max_running_requests = _arg_value(parsed_args, "--max-running-requests")
    if max_running_requests is None:
        if _has_arg(parsed_args, "--max-running-requests"):
            raise ValueError("SGLang --max-running-requests must have an integer value")
        return args

    try:
        max_running_requests_int = int(max_running_requests)
    except ValueError as exc:
        raise ValueError(
            "SGLang --max-running-requests must be an integer, "
            f"got {max_running_requests!r}"
        ) from exc
    if max_running_requests_int <= 0:
        raise ValueError(
            "SGLang --max-running-requests must be greater than zero, "
            f"got {max_running_requests_int}"
        )

    if max_running_requests_int >= dp_size:
        return args

    logger.warning(
        "Clamping SGLang prefill --max-running-requests from %d to attention "
        "DP size %d so every DP rank can admit a request.",
        max_running_requests_int,
        dp_size,
    )
    return set_unique_argument_value(
        parsed_args, "--max-running-requests", str(dp_size)
    )


# Disagg blueprint defaults that AIC engine tuning may omit. SGLang binds the
# prefill bootstrap server to --host, whose default (127.0.0.1) decode workers
# in other pods cannot reach. Without a fixed bootstrap port, dynamo.sglang
# reserves a free one per process, and SGLang before 0.5.12 does not sync rank
# 0's port to the other ranks of a multinode prefill worker.
_DISAGG_DEFAULT_ARGS = (
    ("--disaggregation-transfer-backend", "nixl"),
    ("--disaggregation-bootstrap-port", "12345"),
    ("--host", "0.0.0.0"),
)


class SGLangConfigModifier(BaseConfigModifier):
    BACKEND = "sglang"

    @classmethod
    def load_default_config(cls, mode: str = "disagg") -> dict:
        return load_dgd_template(cls.BACKEND, mode)

    @classmethod
    def update_image(cls, config, image: str) -> dict:
        """Update container image for all DGD components."""
        return update_image(config, image)

    @classmethod
    def _finalize_disagg_cli_args(
        cls, args: list[str], role: SubComponentType
    ) -> list[str]:
        # SGLang treats a missing --disaggregation-mode as aggregated serving.
        finalized = set_unique_argument_value(
            break_arguments(args), "--disaggregation-mode", role.value
        )
        for key, value in _DISAGG_DEFAULT_ARGS:
            if not _has_arg(finalized, key):
                finalized = append_argument(finalized, [key, value])
        return finalized

    @classmethod
    def _apply_worker_config(
        cls,
        component: Component,
        cli_args: list[str],
        replicas: int,
        gpus: int,
        num_gpus_per_node: int | None = None,
    ) -> None:
        sglang_1_cli = _uses_sglang_1_cli(get_main_container(component).image)
        args = _translate_legacy_dp_attention_args(
            _rename_legacy_cuda_graph_args(cli_args, sglang_1_cli=sglang_1_cli),
            sglang_1_cli=sglang_1_cli,
        )
        if component.component_type == "prefill":
            args = _normalize_prefill_dp_limits(args)
        super()._apply_worker_config(
            component,
            args,
            replicas,
            gpus,
            num_gpus_per_node=num_gpus_per_node,
        )

    @classmethod
    def convert_config(
        cls,
        config: dict,
        target: EngineType,
        is_moe_model: bool = False,
    ) -> dict:
        cfg = Config.model_validate(config)

        # set metadata name
        cfg.metadata.name = f"sglang-agg-{uuid4().hex[:8]}"

        cfg.spec.components = [
            component
            for component in cfg.spec.components
            if component.component_type != "planner"
        ]

        if target == EngineType.PREFILL:
            prefill_component_name = get_component_name_by_type(
                cfg, "sglang", SubComponentType.PREFILL
            )
            decode_component_name = get_component_name_by_type(
                cfg, "sglang", SubComponentType.DECODE
            )

            prefill_component = get_component_by_name(cfg, prefill_component_name)
            if prefill_component is None:
                raise ValueError(
                    f"Missing prefill component {prefill_component_name!r}"
                )
            if prefill_component_name != decode_component_name:
                cfg.spec.components = [
                    component
                    for component in cfg.spec.components
                    if component.name != decode_component_name
                ]
            prefill_component.name = decode_component_name
            prefill_component.component_type = "decode"

            worker_service = get_worker_component_from_config(
                cfg,
                backend="sglang",
                sub_component_type=SubComponentType.DECODE,
            )
            args = validate_and_get_worker_args(worker_service, backend="sglang")
            args = break_arguments(args)

            # remove disagg flags
            args = remove_valued_arguments(args, "--disaggregation-mode")
            args = remove_valued_arguments(args, "--disaggregation-transfer-backend")
            args = remove_valued_arguments(args, "--disaggregation-bootstrap-port")

            # disable prefix caching
            if "--disable-radix-cache" not in args:
                args = append_argument(args, "--disable-radix-cache")

            get_main_container(worker_service).args = args

        elif target == EngineType.DECODE:
            prefill_component_name = get_component_name_by_type(
                cfg, "sglang", SubComponentType.PREFILL
            )
            decode_component_name = get_component_name_by_type(
                cfg, "sglang", SubComponentType.DECODE
            )

            if prefill_component_name != decode_component_name:
                cfg.spec.components = [
                    component
                    for component in cfg.spec.components
                    if component.name != prefill_component_name
                ]
            decode_component = get_component_by_name(cfg, decode_component_name)
            if decode_component is None:
                raise ValueError(f"Missing decode component {decode_component_name!r}")
            decode_component.component_type = "decode"

            worker_service = get_worker_component_from_config(
                cfg,
                backend="sglang",
                sub_component_type=SubComponentType.DECODE,
            )
            args = validate_and_get_worker_args(worker_service, backend="sglang")
            args = break_arguments(args)

            # remove disagg flags
            args = remove_valued_arguments(args, "--disaggregation-mode")
            args = remove_valued_arguments(args, "--disaggregation-transfer-backend")
            args = remove_valued_arguments(args, "--disaggregation-bootstrap-port")

            # enable prefix caching
            if "--disable-radix-cache" in args:
                args.remove("--disable-radix-cache")

            if is_moe_model:
                # need to use round_robin dp attention routing for MoE models to ensure kv reuse can skip prefill
                if "--load-balance-method" in args:
                    idx = args.index("--load-balance-method")
                    args[idx + 1] = "round_robin"
                else:
                    args = append_argument(
                        args, ["--load-balance-method", "round_robin"]
                    )

            get_main_container(worker_service).args = args

        # set num workers to 1
        # Use the inferred decode service name
        final_decode_component_name = get_component_name_by_type(
            cfg, "sglang", SubComponentType.DECODE
        )
        decode_component = get_component_by_name(cfg, final_decode_component_name)
        if decode_component is None:
            raise ValueError(
                f"Missing decode component {final_decode_component_name!r}"
            )
        decode_component.replicas = 1

        return cfg.model_dump()

    @classmethod
    def set_config_tp_size(
        cls,
        config: dict,
        tp_size: int,
        component_type: SubComponentType = SubComponentType.DECODE,
        *,
        num_gpus_per_node: int | None = None,
    ) -> dict:
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(
            cfg, backend="sglang", sub_component_type=component_type
        )

        # Set up resources
        setup_worker_component_resources(worker_service, tp_size, num_gpus_per_node)

        # Get and validate args
        args = validate_and_get_worker_args(worker_service, backend="sglang")

        # Set --tp argument
        args = set_argument_value(args, "--tp", str(tp_size))
        args = remove_valued_arguments(args, "--tp-size")
        args = remove_valued_arguments(args, "--tensor-parallel-size")

        # Remove --ep if present
        args = remove_valued_arguments(args, "--ep")
        args = remove_valued_arguments(args, "--ep-size")
        args = remove_valued_arguments(args, "--expert-parallel-size")

        # remove --dp if present
        args = remove_valued_arguments(args, "--dp")
        args = remove_valued_arguments(args, "--dp-size")
        args = remove_valued_arguments(args, "--data-parallel-size")

        # Pure TP has no attention DP.
        for flag in _ATTN_DP_ARGS:
            args = remove_all_argument_occurrences(args, flag)
        args = [arg for arg in args if arg != "--enable-dp-attention"]

        get_main_container(worker_service).args = args
        return cfg.model_dump()

    @classmethod
    def set_config_tep_size(
        cls,
        config: dict,
        tep_size: int,
        num_gpus_per_node: int,
        component_type: SubComponentType = SubComponentType.DECODE,
    ) -> dict:
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(
            cfg, backend="sglang", sub_component_type=component_type
        )

        # Set up resources with multinode configuration
        setup_worker_component_resources(worker_service, tep_size, num_gpus_per_node)

        # Get and validate args
        args = validate_and_get_worker_args(worker_service, backend="sglang")

        # 1. Set --tp=tep_size, if not present add it
        args = set_argument_value(args, "--tp", str(tep_size))
        args = remove_valued_arguments(args, "--tp-size")
        args = remove_valued_arguments(args, "--tensor-parallel-size")

        # 2. Set --ep=tep_size, if not present add it
        args = set_argument_value(args, "--ep", str(tep_size))
        args = remove_valued_arguments(args, "--ep-size")
        args = remove_valued_arguments(args, "--expert-parallel-size")

        # 3. Remove --dp if present
        args = remove_valued_arguments(args, "--dp")
        args = remove_valued_arguments(args, "--dp-size")
        args = remove_valued_arguments(args, "--data-parallel-size")

        # 4. Remove attention DP if present
        for flag in _ATTN_DP_ARGS:
            args = remove_all_argument_occurrences(args, flag)
        args = [arg for arg in args if arg != "--enable-dp-attention"]

        get_main_container(worker_service).args = args
        return cfg.model_dump()

    @classmethod
    def set_config_dep_size(
        cls,
        config: dict,
        dep_size: int,
        num_gpus_per_node: int,
        component_type: SubComponentType = SubComponentType.DECODE,
    ) -> dict:
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(
            cfg, backend="sglang", sub_component_type=component_type
        )

        # Set up resources with multinode configuration
        setup_worker_component_resources(worker_service, dep_size, num_gpus_per_node)

        # Get and validate args
        args = validate_and_get_worker_args(worker_service, backend="sglang")

        # 1. Set --tp=dep_size
        args = set_argument_value(args, "--tp", str(dep_size))
        args = remove_valued_arguments(args, "--tp-size")
        args = remove_valued_arguments(args, "--tensor-parallel-size")

        # 2. Set --attn-dp-size=dep_size (one attention DP rank per GPU).
        # SGLang 1.0.0 removed --enable-dp-attention, and --dp now counts
        # replicas, so drop both.
        args = set_argument_value(args, "--attn-dp-size", str(dep_size))
        args = remove_valued_arguments(args, "--attention-data-parallel-size")
        for flag in _LEGACY_DP_ARGS:
            args = remove_valued_arguments(args, flag)
        if "--enable-dp-attention" in args:
            args.remove("--enable-dp-attention")

        # 4. Set --ep=dep_size (expert parallelism size)
        args = set_argument_value(args, "--ep", str(dep_size))
        args = remove_valued_arguments(args, "--ep-size")
        args = remove_valued_arguments(args, "--expert-parallel-size")

        get_main_container(worker_service).args = args
        return cfg.model_dump()

    @classmethod
    def get_model_name(cls, config: dict) -> Tuple[str, str]:
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(cfg, backend="sglang")
        args = validate_and_get_worker_args(worker_service, backend="sglang")
        args = break_arguments(args)
        return cls._get_model_name_and_path_from_args(args)

    @classmethod
    def get_port(cls, config: dict) -> int:
        cfg = Config.model_validate(config)
        frontend_component = get_component_by_name(cfg, "Frontend")
        if frontend_component is None:
            logger.warning(
                "Frontend component not found, using default port: %s",
                DYNAMO_RUN_DEFAULT_PORT,
            )
            return DYNAMO_RUN_DEFAULT_PORT

        main_container = find_main_container(frontend_component)
        if main_container is None:
            logger.warning(
                "Frontend main container not found, using default port: %s",
                DYNAMO_RUN_DEFAULT_PORT,
            )
            return DYNAMO_RUN_DEFAULT_PORT

        args = main_container.args
        if not args:
            logger.warning(
                "No args found in Frontend configuration, using default port: %s",
                DYNAMO_RUN_DEFAULT_PORT,
            )
            return DYNAMO_RUN_DEFAULT_PORT

        args = break_arguments(args)
        try:
            return int(_arg_value(args, "--http-port") or "")
        except ValueError:
            logger.warning(
                "Port not found in configuration args, using default port: %s",
                DYNAMO_RUN_DEFAULT_PORT,
            )
            return DYNAMO_RUN_DEFAULT_PORT

    @classmethod
    def get_kv_cache_size_from_dynamo_log(
        cls, dynamo_log_fn: str, attention_dp_size: int = 1
    ) -> int:
        try:
            with open(dynamo_log_fn, "r") as f:
                for line in f:
                    if "KV Cache is allocated" in line and "#tokens:" in line:
                        # Extract the number after "#tokens:"
                        match = re.search(r"#tokens:\s*(\d+)", line)
                        if match:
                            return int(match.group(1)) * attention_dp_size
        except Exception as e:
            logger.warning(f"Failed to parse KV cache size from log file. Error: {e}")
        return 0

    @classmethod
    def set_prefill_config(
        cls,
        config: dict,
        max_batch_size: int,
        max_num_tokens: int,
        component_type: SubComponentType = SubComponentType.DECODE,
    ) -> dict:
        """
        Configure prefill-related limits for aggregated prefill runs.
        - Batch size is applied as server concurrency.
        - Max tokens is applied as a total token cap to avoid chunked prefill.
        """
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(
            cfg, backend="sglang", sub_component_type=component_type
        )
        args = validate_and_get_worker_args(worker_service, backend="sglang")
        args = break_arguments(args)

        # Set max concurrency to control effective batch size
        args = set_argument_value(args, "--max-running-requests", str(max_batch_size))
        args = _normalize_prefill_dp_limits(args)

        # Cap total tokens processed in a batch to avoid chunked prefill
        args = set_argument_value(args, "--chunked-prefill-size", str(max_num_tokens))

        args = append_argument(args, "--enable-dp-lm-head")

        get_main_container(worker_service).args = args
        return cfg.model_dump()

    @classmethod
    def set_config_kv_cache(
        cls,
        config: dict,
        block_size: int,
        memory_fraction: float | None,
        prefix_caching: bool,
        num_gpu_blocks: int | None = None,
        component_type: SubComponentType = SubComponentType.DECODE,
    ) -> dict:
        """Apply KV-cache block size, memory budget, and prefix-caching policy.

        SGLang naming/polarity differs from vLLM, confirmed against the real
        base template (--page-size) and real deploy examples/launch scripts
        (--mem-fraction-static, present at examples/backends/sglang/deploy and
        launch/_test_agg.sh). Prefix caching (SGLang: radix cache) defaults ON
        and is a single-flag toggle, not a paired enable/disable flag like
        vLLM -- presence of --disable-radix-cache means OFF, its absence means
        the (default) ON state. Do not copy vLLM's flag names or polarity here.
        """
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(
            cfg, backend="sglang", sub_component_type=component_type
        )
        args = validate_and_get_worker_args(worker_service, backend="sglang")
        args = break_arguments(args)

        if memory_fraction is None:
            raise ValueError(
                "SGLang direct rendering does not support fixed KV-cache blocks"
            )
        args = set_argument_value(args, "--page-size", str(block_size))
        args = set_argument_value(args, "--mem-fraction-static", str(memory_fraction))

        if "--disable-radix-cache" in args:
            args.remove("--disable-radix-cache")
        if not prefix_caching:
            args = append_argument(args, "--disable-radix-cache")

        get_main_container(worker_service).args = args
        return cfg.model_dump()

    @classmethod
    def set_config_model(
        cls,
        config: dict,
        model_name: str,
        component_type: SubComponentType = SubComponentType.DECODE,
    ) -> dict:
        """Apply the evaluated Candidate's model to the worker's CLI args.

        See VllmV1ConfigModifier.set_config_model for why this call exists:
        without it, the base template's placeholder model name survives
        untouched into the materialized DGD.
        """
        cfg = Config.model_validate(config)
        worker_service = get_worker_component_from_config(
            cfg, backend="sglang", sub_component_type=component_type
        )
        args = validate_and_get_worker_args(worker_service, backend="sglang")
        args = break_arguments(args)

        args = set_argument_value(args, cls.WORKER_MODEL_PATH_ARG, model_name)
        args = set_argument_value(args, cls.WORKER_SERVED_MODEL_NAME_ARG, model_name)

        get_main_container(worker_service).args = args
        return cfg.model_dump()
