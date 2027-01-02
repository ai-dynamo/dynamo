# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""E2E coverage for native-gRPC sidecar launch scripts."""

import asyncio
import importlib.util
import json
import os
import pathlib
import time
from dataclasses import dataclass, field, replace
from functools import partial

import pytest
from huggingface_hub import snapshot_download

from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS
from dynamo.llm import FpmEventSubscriber
from dynamo.runtime import DistributedRuntime
from tests.router.helper import generate_random_suffix
from tests.serve.common import WORKSPACE_DIR, run_serve_deployment
from tests.serve.lora_utils import MinioLoraConfig
from tests.utils.constants import DynamoPortRange
from tests.utils.engine_metrics import (
    EngineMetrics,
    SGLangMetricsChecker,
    VllmMetricsChecker,
)
from tests.utils.engine_process import EngineConfig
from tests.utils.gpu_args import map_cuda_visible_devices
from tests.utils.multimodal import (
    make_encoder_image_payloads,
    make_sidecar_audio_payload,
    make_sidecar_image_identity_payload,
    make_sidecar_image_payload,
    make_sidecar_video_payload,
)
from tests.utils.output_paths import resolve_test_output_path
from tests.utils.payload_builder import (
    chat_logprobs_and_structured_output_payloads,
    disaggregated_kv_routing_payload,
    disaggregated_token_count_payload,
    engine_failure_payload,
    forced_tool_call_payloads,
    http_cancellation_payloads,
    kv_routing_payload,
    lora_chat_payload,
    reasoning_payloads,
    sglang_generate_cancellation_payloads,
    stop_string_payloads,
    structured_output_payloads,
)
from tests.utils.payloads import (
    EncoderImagePayload,
    KvTransferPayload,
    OmittedMaxTokensChatPayload,
)
from tests.utils.port_utils import allocate_contiguous_ports, deallocate_ports

vllm_sidecar_dir = os.environ.get("VLLM_SIDECAR_DIR") or os.path.join(
    WORKSPACE_DIR, "lib/sidecar/vllm"
)
sglang_sidecar_dir = os.environ.get("SGLANG_SIDECAR_DIR") or os.path.join(
    WORKSPACE_DIR, "lib/sidecar/sglang"
)
trtllm_sidecar_dir = os.environ.get("TRTLLM_SIDECAR_DIR") or os.path.join(
    WORKSPACE_DIR, "lib/sidecar/trtllm"
)


def _sglang_reports_node_listeners() -> bool:
    """Does the installed SGLang report `DeploymentInfo.node_listeners`?

    The SGLang sidecar needs that table to serve DP>1 (sgl-project/sglang#46637).
    Like `_trtllm_serves_openengine`, this reads the package without importing
    it, so the DP>1 case runs once the pinned image has the field.
    """
    spec = importlib.util.find_spec("sglang")
    locations = getattr(spec, "submodule_search_locations", None) if spec else None
    for root in locations or ():
        api_types = pathlib.Path(root) / "api" / "v1" / "api_types.py"
        if api_types.is_file() and "node_listeners" in api_types.read_text():
            return True
    return False


def _trtllm_serves_openengine(module: str = "servicer") -> bool:
    """Does the installed TensorRT-LLM provide the requested OpenEngine handler?

    `lib/sidecar/trtllm` speaks OpenEngine, which the servicer provides from
    release 1.3.0rc27 onward. `container/context.yaml` pins that release, so
    this passes in the stock container and the case runs; it guards the
    off-container and downgraded-image paths, where
    `trtllm-serve --grpc-protocol openengine` does not exist and the launcher
    cannot come up at all.

    Probing for the servicer module beats comparing version strings: it is the
    thing the sidecar actually needs, and it tracks the pinned image by itself.
    `find_spec` on the parent does not import TensorRT-LLM, so this stays cheap
    and works on a host without a GPU.
    """
    spec = importlib.util.find_spec("tensorrt_llm")
    locations = getattr(spec, "submodule_search_locations", None) if spec else None
    if not locations:
        return False
    return any(
        (pathlib.Path(root) / "grpc" / "openengine" / f"{module}.py").is_file()
        for root in locations
    )


TRTLLM_OPENENGINE_SKIP_REASON = (
    "the installed TensorRT-LLM has no OpenEngine servicer; the sidecar needs "
    "release 1.3.0rc27 or newer, which container/context.yaml pins. Seeing this "
    "skip in CI means the pin moved backwards."
)


MINIO_LORA = MinioLoraConfig()

CANCELLATION_MAX_TOKENS = 2048
CANCELLATION_CONTEXT_LEN = 4096
# Disaggregated configs run two engines on one GPU with a 2048-token context.
DISAGGREGATED_CANCELLATION_MAX_TOKENS = 1024


def _aggregated_payloads(metrics: EngineMetrics):
    return [
        *chat_logprobs_and_structured_output_payloads(),
        *structured_output_payloads(),
        *forced_tool_call_payloads(),
        *http_cancellation_payloads(metrics, max_tokens=CANCELLATION_MAX_TOKENS),
    ]


def _disaggregated_payloads(
    *,
    prefill_metrics: EngineMetrics,
    decode_metrics: EngineMetrics,
    transfer_metrics: EngineMetrics,
):
    transfer = disaggregated_token_count_payload()
    return [
        disaggregated_token_count_payload(),
        KvTransferPayload(
            body=transfer.body,
            expected_response=[],
            expected_log=[],
            expected_finish_reason=transfer.expected_finish_reason,
            expected_completion_tokens=transfer.expected_completion_tokens,
            prefill_metrics=prefill_metrics,
            decode_metrics=decode_metrics,
            transfer_metrics=transfer_metrics,
        ),
        # Cancel mid-decode: decode stops early and the deployment recovers.
        *http_cancellation_payloads(
            decode_metrics, max_tokens=DISAGGREGATED_CANCELLATION_MAX_TOKENS
        ),
    ]


KV_ROUTING_BLOCK_SIZE = 64
KV_ROUTING_ENV = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONHASHSEED": "0",
    "DYN_COMPONENT": "backend",
    "DYN_ENDPOINT": "generate",
    "DYN_ROUTER_USE_KV_EVENTS": "true",
    "DYN_ROUTER_MODE": "kv",
    "DYN_ROUTER_TEMPERATURE": "0",
    "DYN_ROUTER_MIN_INITIAL_WORKERS": "2",
    "DYN_REQUEST_PLANE": "tcp",
    "MAX_MODEL_LEN": "2048",
    "VLLM_BLOCK_SIZE": str(KV_ROUTING_BLOCK_SIZE),
    "SGLANG_PAGE_SIZE": str(KV_ROUTING_BLOCK_SIZE),
}
# Two-worker configs end by killing one engine mid-stream: the frontend must
# migrate the request and the launcher must keep the other worker running.
MIGRATION_ENV = {
    **KV_ROUTING_ENV,
    "DYN_MIGRATION_LIMIT": "3",
    "DYN_LAUNCH_WAIT_ALL": "1",
}
# Several TensorRT-LLM engines in one deployment; see trtllm_disaggregated.
TRTLLM_MULTI_ENGINE_ENV = {
    "TLLM_ALLOW_N_GREEDY_DECODING": "1",
    "PYTHONUNBUFFERED": "1",
    "PRTE_ALLOW_RUN_AS_ROOT": "1",
    "PRTE_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
}
SGLANG_KV_ROUTING_ARGS = [
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--cuda-graph-backend-prefill",
    "disabled",
]


def _engine_metrics(
    checker: type[EngineMetrics], count: int
) -> tuple[EngineMetrics, ...]:
    return tuple(
        checker(port_env=f"DYN_ENGINE_HTTP_PORT{index}")
        for index in range(1, count + 1)
    )


@dataclass
class SidecarConfig(EngineConfig):
    """Engine config plus the GPU and port variables its launch script reads."""

    # Variable name -> logical GPU indices, mapped through CUDA_VISIBLE_DEVICES.
    gpu_env: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # Variable name -> (block size, range); set to the first port of a reserved block.
    port_env: dict[str, tuple[int, DynamoPortRange]] = field(default_factory=dict)
    # Upload the test LoRA adapter to MinIO before launch.
    needs_minio_lora: bool = False
    engine_args: dict | None = None
    chat_template: str | None = None
    payload_fixture: str | None = None
    # Components whose FPM is checked after the test payloads run.
    fpm_components: tuple[str, ...] = ()


def _on_first_gpu(*names: str) -> dict[str, tuple[int, ...]]:
    return {name: (0,) for name in names}


# Sequential stage only: no profiled_vram_gib mark yet, since actual peak VRAM
# has not been profiled for the sidecar launch path. Add one once measured, to
# admit these into the parallel stage alongside the equivalent dynamo.{backend}
# scenarios in tests/serve/test_{vllm,sglang,trtllm}.py.
_TRTLLM_VISION_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
_TRTLLM_VISION_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
_TRTLLM_AUDIO_MODEL = "openai/whisper-tiny"
_TRTLLM_AUDIO_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"


sidecar_configs = {
    "vllm_aggregated": SidecarConfig(
        name="vllm_aggregated",
        directory=vllm_sidecar_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.vllm,
            pytest.mark.gpu_1,
            # Let the 600s health check report failure before pytest times out.
            pytest.mark.timeout(780),
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        env={
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            "MAX_MODEL_LEN": str(CANCELLATION_CONTEXT_LEN),
            "VLLM_DATA_PARALLEL_SIZE": "1",
            "DYN_TOOL_CALL_PARSER": "hermes",
            # vLLM's parser starts the grammar after the reasoning.
            "DYN_REASONING_PARSER": "qwen3",
            "VLLM_REASONING_PARSER": "qwen3",
        },
        request_payloads=[
            *_aggregated_payloads(
                VllmMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            ),
            *reasoning_payloads(),
            # The frontend matches stop strings; vLLM never receives them.
            *stop_string_payloads(
                VllmMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            ),
        ],
    ),
    "vllm_aggregated_lora": SidecarConfig(
        name="vllm_aggregated_lora",
        directory=vllm_sidecar_dir,
        script_name="agg_lora.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.vllm,
            pytest.mark.gpu_1,
            pytest.mark.model(MINIO_LORA.lora_repo),
            pytest.mark.timeout(780),
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        needs_minio_lora=True,
        env={
            **MINIO_LORA.get_env_vars(),
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
        },
        request_payloads=[
            lora_chat_payload(
                lora_name=MINIO_LORA.lora_name, s3_uri=MINIO_LORA.get_s3_uri()
            ),
        ],
    ),
    "sglang_aggregated": SidecarConfig(
        name="sglang_aggregated",
        directory=sglang_sidecar_dir,
        script_name="agg.sh",
        script_args=[
            "--enable-metrics",
            "--decode-log-interval",
            "1",
            "--reasoning-parser",
            "qwen3",
        ],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.gpu_1,
            pytest.mark.timeout(780),
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        env={
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_SGLANG_ENABLE_GENERATE": "1",
            "MAX_MODEL_LEN": str(CANCELLATION_CONTEXT_LEN),
            "DYN_TOOL_CALL_PARSER": "hermes",
            "DYN_REASONING_PARSER": "qwen3",
        },
        request_payloads=[
            *_aggregated_payloads(
                SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            ),
            *reasoning_payloads(),
            *sglang_generate_cancellation_payloads(
                SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
                max_tokens=CANCELLATION_MAX_TOKENS,
            ),
            OmittedMaxTokensChatPayload(
                body={
                    "messages": [{"role": "user", "content": "Tell me about rivers."}],
                    "ignore_eos": True,
                },
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "trtllm_aggregated": SidecarConfig(
        name="trtllm_aggregated",
        directory=trtllm_sidecar_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.trtllm,
            pytest.mark.gpu_1,
            pytest.mark.requested_trtllm_kv_tokens(4096),
            pytest.mark.timeout(780),
            pytest.mark.post_merge,
            pytest.mark.skipif(
                not _trtllm_serves_openengine(),
                reason=TRTLLM_OPENENGINE_SKIP_REASON,
            ),
        ],
        model="Qwen/Qwen3-0.6B",
        env={
            # TRT-LLM blocks greedy n>1 by default; matches the guard already
            # enabled for the equivalent dynamo.trtllm scenario in test_trtllm.py.
            "TLLM_ALLOW_N_GREEDY_DECODING": "1",
            "PYTHONUNBUFFERED": "1",
        },
        # The Dynamo TensorRT-LLM sidecar does not support prompt logprobs yet.
        request_payloads=[
            *chat_logprobs_and_structured_output_payloads(prompt_logprobs=None),
            # Public disconnect/recovery only: no native scheduler observations.
            # TODO: assert engine-side cleanup once TensorRT-LLM serves metrics
            # alongside its gRPC server.
            *http_cancellation_payloads(None, max_tokens=CANCELLATION_MAX_TOKENS),
        ],
    ),
    "trtllm_disaggregated": SidecarConfig(
        name="trtllm_disaggregated",
        directory=trtllm_sidecar_dir,
        script_name="disagg.sh",
        gpu_env=_on_first_gpu("TRTLLM_PREFILL_GPU", "TRTLLM_DECODE_GPU"),
        marks=[
            pytest.mark.core,
            pytest.mark.trtllm,
            # Both engines share one GPU: the handoff is what this covers, and
            # a co-resident pair keeps it on the existing 1-GPU sidecar runner.
            # `requested_trtllm_kv_tokens` caps each engine's KV pool so the
            # second one has memory left to load. The KV cache still moves over
            # the launcher's NIXL default; note that NIXL's shared-memory
            # transport needs more than a 64 MiB `/dev/shm` to bring up a
            # second agent, as `deploy/disagg.yaml` also calls out.
            pytest.mark.gpu_1,
            pytest.mark.requested_trtllm_kv_tokens(2048),
            # Two engines load serially before either sidecar can register, so
            # this needs longer than the single-engine configs above. Raise the
            # readiness budget with it: `pytest.mark.timeout` is only the outer
            # kill timer, while EngineConfig.timeout is what the harness gives
            # the health checks (engine_process.py passes it as their deadline).
            # Leaving that at its 600s default would let the health check fail
            # at the single-engine budget and then idle until the kill timer.
            pytest.mark.timeout(1200),
            pytest.mark.post_merge,
            pytest.mark.skipif(
                not _trtllm_serves_openengine(),
                reason=TRTLLM_OPENENGINE_SKIP_REASON,
            ),
        ],
        model="Qwen/Qwen3-0.6B",
        timeout=1000,
        health_check_workers=True,
        health_check_worker_count=2,
        env={
            "TLLM_ALLOW_N_GREEDY_DECODING": "1",
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            # The TensorRT-LLM release image runs as uid 0 and PRTE refuses
            # to run as root unless told twice; without these the engines'
            # worker spawn fails with `MPI_ERR_UNKNOWN` and neither binds its
            # gRPC port. Same pair, same reason, as `deploy/disagg.yaml`.
            "PRTE_ALLOW_RUN_AS_ROOT": "1",
            "PRTE_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        },
        request_payloads=[
            disaggregated_token_count_payload(logprobs=True),
            # Public disconnect/recovery only: no native scheduler observations.
            # TODO: assert engine-side cleanup once TensorRT-LLM serves metrics
            # alongside its gRPC server.
            *http_cancellation_payloads(
                None, max_tokens=DISAGGREGATED_CANCELLATION_MAX_TOKENS
            ),
        ],
    ),
    **{
        f"trtllm_image_{topology}": SidecarConfig(
            name=f"trtllm_image_{topology}",
            directory=trtllm_sidecar_dir,
            script_name=f"disagg_multimodal_{topology}.sh",
            timeout=1200,
            marks=[
                pytest.mark.trtllm,
                pytest.mark.gpu_1,
                pytest.mark.nightly,
                pytest.mark.multimodal,
                pytest.mark.skipif(
                    not _trtllm_serves_openengine("encoding"),
                    reason="the selected TRT-LLM runtime has no native OpenEngine "
                    "Encoder service; EPD needs the upstream encoder changes",
                ),
                pytest.mark.model(
                    _TRTLLM_VISION_MODEL, revision=_TRTLLM_VISION_REVISION
                ),
                pytest.mark.requested_trtllm_kv_tokens(2048),
                pytest.mark.timeout(2400),
            ],
            model=_TRTLLM_VISION_MODEL,
            gpu_env=_on_first_gpu("ENCODER_GPU", "PD_GPU", "PREFILL_GPU", "DECODE_GPU"),
            health_check_workers=True,
            health_check_worker_count=3 if topology == "e_p_d" else 2,
            env={
                **TRTLLM_MULTI_ENGINE_ENV,
                "MODEL_REVISION": _TRTLLM_VISION_REVISION,
                "EPD_MODE": topology,
                "DYN_DISCOVERY_BACKEND": "file",
                "TRTLLM_CONTEXT_LENGTH": "2048",
                "DYN_REQUEST_PLANE": "tcp",
                "DYN_EVENT_PLANE": "zmq",
            },
            request_payloads=make_encoder_image_payloads(split=topology == "e_p_d"),
        )
        for topology in ("e_pd", "e_p_d")
    },
    **{
        f"vllm_image_{topology}": SidecarConfig(
            name=f"vllm_image_{topology}",
            directory=vllm_sidecar_dir,
            script_name=f"disagg_multimodal_{topology}.sh",
            model="Qwen/Qwen2-VL-2B-Instruct",
            gpu_env=_on_first_gpu(
                "VLLM_ENCODER_GPU", "VLLM_PD_GPU", "VLLM_PREFILL_GPU", "VLLM_DECODE_GPU"
            ),
            port_env={
                "DYN_FORWARDPASS_METRIC_PORT": (
                    2 if topology == "epd" else 1,
                    DynamoPortRange.FPM,
                )
            },
            fpm_components=("prefill", "backend")
            if topology == "epd"
            else ("backend",),
            marks=[
                pytest.mark.vllm,
                pytest.mark.multimodal,
                pytest.mark.gpu_1,
                pytest.mark.nightly,
                pytest.mark.timeout(1800),
                pytest.mark.requested_vllm_kv_cache_bytes(1119388000),
            ],
            timeout=1200,
            health_check_workers=True,
            health_check_worker_count=3 if topology == "epd" else 2,
            env={
                "PYTHONUNBUFFERED": "1",
                "DYN_COMPONENT": "backend",
                "DYN_ENDPOINT": "generate",
                "DYN_REQUEST_PLANE": "tcp",
                "DYN_FPM_PUBLISH_MODE": "on_change",
                "DYN_FPM_MIN_PUBLISH_INTERVAL_MS": "10",
                "DYN_FPM_MAX_PUBLISH_INTERVAL_MS": "500",
                "MAX_MODEL_LEN": "2048",
            },
            request_payloads=make_encoder_image_payloads(split=topology == "epd"),
        )
        for topology in ("e_pd", "epd")
    },
    # Migration coverage only; KV-routing payloads run for vLLM and SGLang.
    "trtllm_kv_router": SidecarConfig(
        name="trtllm_kv_router",
        directory=trtllm_sidecar_dir,
        script_name="agg_kv_router.sh",
        gpu_env=_on_first_gpu("TRTLLM_WORKER1_GPU", "TRTLLM_WORKER2_GPU"),
        marks=[
            pytest.mark.core,
            pytest.mark.trtllm,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.requested_trtllm_kv_tokens(2048),
            pytest.mark.timeout(1200),
            pytest.mark.post_merge,
            pytest.mark.skipif(
                not _trtllm_serves_openengine(),
                reason=TRTLLM_OPENENGINE_SKIP_REASON,
            ),
        ],
        model="Qwen/Qwen3-0.6B",
        timeout=1000,
        health_check_workers=True,
        health_check_worker_count=2,
        env={**MIGRATION_ENV, **TRTLLM_MULTI_ENGINE_ENV},
        request_payloads=[engine_failure_payload((1, 2))],
    ),
    # Migration coverage only; KV-routing payloads run for vLLM and SGLang.
    "trtllm_disaggregated_kv_router": SidecarConfig(
        name="trtllm_disaggregated_kv_router",
        directory=trtllm_sidecar_dir,
        script_name="disagg_kv_router.sh",
        gpu_env=_on_first_gpu(*(f"TRTLLM_WORKER{n}_GPU" for n in range(1, 5))),
        marks=[
            pytest.mark.core,
            pytest.mark.trtllm,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.requested_trtllm_kv_tokens(2048),
            # Four engines load serially before the last sidecar registers.
            pytest.mark.timeout(1800),
            pytest.mark.post_merge,
            pytest.mark.skipif(
                not _trtllm_serves_openengine(),
                reason=TRTLLM_OPENENGINE_SKIP_REASON,
            ),
        ],
        model="Qwen/Qwen3-0.6B",
        timeout=1600,
        health_check_workers=True,
        health_check_worker_count=4,
        env={**MIGRATION_ENV, **TRTLLM_MULTI_ENGINE_ENV},
        # disagg_kv_router.sh launches prefill as workers 1-2 and decode as workers 3-4.
        request_payloads=[engine_failure_payload((3, 4))],
    ),
    "vllm_disaggregated": SidecarConfig(
        name="vllm_disaggregated",
        directory=vllm_sidecar_dir,
        script_name="disagg.sh",
        gpu_env=_on_first_gpu("VLLM_PREFILL_GPU", "VLLM_DECODE_GPU"),
        # disagg.sh gives decode the first FPM port and prefill the second.
        port_env={"DYN_FORWARDPASS_METRIC_PORT": (2, DynamoPortRange.FPM)},
        fpm_components=("prefill", "backend"),
        marks=[
            pytest.mark.core,
            pytest.mark.vllm,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_vllm_kv_cache_bytes(1119388000),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=2,
        env={
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            "MAX_MODEL_LEN": "2048",
            "DYN_COMPONENT": "backend",
            "DYN_ENDPOINT": "generate",
            "DYN_FPM_PUBLISH_MODE": "on_change",
            "DYN_FPM_MIN_PUBLISH_INTERVAL_MS": "10",
            "DYN_FPM_MAX_PUBLISH_INTERVAL_MS": "500",
        },
        # disagg.sh launches decode as worker 1 and prefill as worker 2.
        request_payloads=_disaggregated_payloads(
            prefill_metrics=VllmMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT2"),
            decode_metrics=VllmMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            transfer_metrics=VllmMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
        ),
    ),
    "sglang_disaggregated": SidecarConfig(
        name="sglang_disaggregated",
        directory=sglang_sidecar_dir,
        script_name="disagg.sh",
        gpu_env=_on_first_gpu("SGLANG_PREFILL_GPU", "SGLANG_DECODE_GPU"),
        script_args=[
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--enable-metrics",
            "--decode-log-interval",
            "1",
        ],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=2,
        env={
            "PYTHONUNBUFFERED": "1",
            "DYN_REQUEST_PLANE": "tcp",
            "MAX_MODEL_LEN": "2048",
        },
        request_payloads=_disaggregated_payloads(
            prefill_metrics=SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
            decode_metrics=SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT2"),
            transfer_metrics=SGLangMetricsChecker(port_env="DYN_ENGINE_HTTP_PORT1"),
        ),
    ),
    "vllm_kv_router": SidecarConfig(
        name="vllm_kv_router",
        directory=vllm_sidecar_dir,
        script_name="agg_kv_router.sh",
        gpu_env=_on_first_gpu("VLLM_WORKER1_GPU", "VLLM_WORKER2_GPU"),
        marks=[
            pytest.mark.core,
            pytest.mark.vllm,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_vllm_kv_cache_bytes(1119388000),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=2,
        env=MIGRATION_ENV,
        request_payloads=[
            kv_routing_payload((1, 2), block_size=KV_ROUTING_BLOCK_SIZE),
            engine_failure_payload((1, 2)),
        ],
    ),
    "sglang_kv_router": SidecarConfig(
        name="sglang_kv_router",
        directory=sglang_sidecar_dir,
        script_name="agg_kv_router.sh",
        gpu_env=_on_first_gpu("SGLANG_WORKER1_GPU", "SGLANG_WORKER2_GPU"),
        script_args=[*SGLANG_KV_ROUTING_ARGS],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=2,
        env=MIGRATION_ENV,
        request_payloads=[
            kv_routing_payload((1, 2), block_size=KV_ROUTING_BLOCK_SIZE),
            engine_failure_payload((1, 2)),
        ],
    ),
    "vllm_disaggregated_kv_router": SidecarConfig(
        name="vllm_disaggregated_kv_router",
        directory=vllm_sidecar_dir,
        script_name="disagg_kv_router.sh",
        gpu_env=_on_first_gpu(
            "VLLM_PREFILL1_GPU",
            "VLLM_PREFILL2_GPU",
            "VLLM_DECODE1_GPU",
            "VLLM_DECODE2_GPU",
        ),
        marks=[
            pytest.mark.core,
            pytest.mark.vllm,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_vllm_kv_cache_bytes(1119388000),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=4,
        env=MIGRATION_ENV,
        # disagg_kv_router.sh launches decode as workers 1-2 and prefill as workers 3-4.
        request_payloads=[
            disaggregated_kv_routing_payload(
                (3, 4), _engine_metrics(VllmMetricsChecker, 4)
            ),
            engine_failure_payload((1, 2)),
        ],
    ),
    "sglang_disaggregated_kv_router": SidecarConfig(
        name="sglang_disaggregated_kv_router",
        directory=sglang_sidecar_dir,
        script_name="disagg_kv_router.sh",
        gpu_env=_on_first_gpu(
            "SGLANG_PREFILL1_GPU",
            "SGLANG_PREFILL2_GPU",
            "SGLANG_DECODE1_GPU",
            "SGLANG_DECODE2_GPU",
        ),
        script_args=[*SGLANG_KV_ROUTING_ARGS, "--enable-metrics"],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
        ],
        model="Qwen/Qwen3-0.6B",
        health_check_workers=True,
        health_check_worker_count=4,
        env=MIGRATION_ENV,
        # disagg_kv_router.sh launches prefill as workers 1-2 and decode as workers 3-4.
        request_payloads=[
            disaggregated_kv_routing_payload(
                (1, 2), _engine_metrics(SGLangMetricsChecker, 4)
            ),
            engine_failure_payload((3, 4)),
        ],
    ),
    "vllm_dep_kv_router": SidecarConfig(
        name="vllm_dep_kv_router",
        directory=vllm_sidecar_dir,
        script_name="dep_kv_router.sh",
        gpu_env={"CUDA_VISIBLE_DEVICES": (0, 1)},
        script_args=["--attention-backend", "TRITON_MLA"],
        marks=[
            pytest.mark.core,
            pytest.mark.vllm,
            pytest.mark.router,
            pytest.mark.gpu_2,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_vllm_kv_cache_bytes(1119388000),
        ],
        model="silence09/DeepSeek-R1-Small-2layers",
        health_check_workers=True,
        health_check_worker_count=1,
        env={**KV_ROUTING_ENV, "DYN_ROUTER_MIN_INITIAL_WORKERS": "1"},
        request_payloads=[
            kv_routing_payload((1,), block_size=KV_ROUTING_BLOCK_SIZE, dp_ranks=(0, 1))
        ],
    ),
    "sglang_dep_kv_router": SidecarConfig(
        name="sglang_dep_kv_router",
        directory=sglang_sidecar_dir,
        script_name="dep_kv_router.sh",
        gpu_env={"CUDA_VISIBLE_DEVICES": (0, 1)},
        # DP attention also uses the ports after its distributed-init port.
        port_env={
            "DYN_DIST_INIT_PORT1": (9, DynamoPortRange.SERVE),
            "DYN_NCCL_PORT1": (1, DynamoPortRange.NCCL),
        },
        script_args=[
            *SGLANG_KV_ROUTING_ARGS,
            "--attention-backend",
            "triton",
            "--moe-runner-backend",
            "triton",
            "--moe-a2a-backend",
            "none",
        ],
        marks=[
            pytest.mark.core,
            pytest.mark.sglang,
            pytest.mark.router,
            pytest.mark.gpu_2,
            pytest.mark.post_merge,
            pytest.mark.timeout(1200),
            pytest.mark.requested_sglang_kv_tokens(2048),
            pytest.mark.skipif(
                not _sglang_reports_node_listeners(),
                reason="the installed SGLang does not report "
                "DeploymentInfo.node_listeners, which the sidecar needs for DP>1",
            ),
        ],
        model="silence09/DeepSeek-R1-Small-2layers",
        health_check_workers=True,
        health_check_worker_count=1,
        env={
            **KV_ROUTING_ENV,
            "DYN_ROUTER_MIN_INITIAL_WORKERS": "1",
            # Remove after pinning https://github.com/sgl-project/sglang/pull/35347 and DEP passes on SM86 without it.
            "SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK": "1",
        },
        request_payloads=[
            kv_routing_payload((1,), block_size=KV_ROUTING_BLOCK_SIZE, dp_ranks=(0, 1))
        ],
    ),
    "trtllm_image_video": SidecarConfig(
        name="trtllm_image_video",
        directory=trtllm_sidecar_dir,
        script_name="agg.sh",
        model=_TRTLLM_VISION_MODEL,
        marks=[
            pytest.mark.trtllm,
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.nightly,
            pytest.mark.timeout(1200),
            pytest.mark.model(_TRTLLM_VISION_MODEL, revision=_TRTLLM_VISION_REVISION),
            pytest.mark.requested_trtllm_kv_tokens(2048),
        ],
        timeout=1000,
        health_check_workers=True,
        health_check_worker_count=1,
        engine_args={
            "max_batch_size": 1,
            "max_num_tokens": 2048,
            "kv_cache_config": {"max_tokens": 2048, "free_gpu_memory_fraction": 0.15},
        },
        env={
            **TRTLLM_MULTI_ENGINE_ENV,
            "TRTLLM_CONTEXT_LENGTH": "2048",
            "DYN_DISCOVERY_BACKEND": "file",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "zmq",
            "DYN_TEST_ONLY_PIP_INSTALL": VALIDATED_SPECS["opencv-python-headless"],
        },
        request_payloads=[make_sidecar_image_payload(), make_sidecar_video_payload()],
    ),
    "trtllm_image_routing": SidecarConfig(
        name="trtllm_image_routing",
        directory=trtllm_sidecar_dir,
        script_name="agg.sh",
        model=_TRTLLM_VISION_MODEL,
        marks=[
            pytest.mark.trtllm,
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.nightly,
            pytest.mark.timeout(1200),
            pytest.mark.model(_TRTLLM_VISION_MODEL, revision=_TRTLLM_VISION_REVISION),
            pytest.mark.requested_trtllm_kv_tokens(2048),
        ],
        timeout=1000,
        health_check_workers=True,
        health_check_worker_count=1,
        engine_args={
            "max_batch_size": 1,
            "max_num_tokens": 2048,
            # Native BF16 paged-context kernels do not support 64-token pages on SM100/103.
            "attn_backend": "FLASHINFER",
            "kv_cache_config": {
                "max_tokens": 2048,
                "free_gpu_memory_fraction": 0.15,
                "tokens_per_block": KV_ROUTING_BLOCK_SIZE,
                "use_kv_cache_manager_v2": True,
                "enable_block_reuse": True,
                "kv_cache_event_hash_algo": "v1_block_key",
                "kv_events_config": {
                    "enable_kv_cache_events": True,
                    "publisher": "zmq",
                    "endpoint": "tcp://127.0.0.1:{kv_event_port}",
                },
            },
        },
        env={
            **TRTLLM_MULTI_ENGINE_ENV,
            "TRTLLM_CONTEXT_LENGTH": "2048",
            "DYN_DISCOVERY_BACKEND": "file",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "zmq",
            "DYN_ROUTER_MODE": "kv",
            "DYN_ROUTER_USE_KV_EVENTS": "true",
            "DYN_ROUTER_MIN_INITIAL_WORKERS": "1",
            "DYN_ROUTER_TEMPERATURE": "0",
            "TRTLLM_MEDIA_ALLOW_PRIVATE_URLS": "1",
            "DYN_MM_ALLOW_INTERNAL": "1",
        },
        payload_fixture="trtllm_image_routing_payload",
        request_payloads=[],
    ),
    "trtllm_audio": SidecarConfig(
        name="trtllm_audio",
        directory=trtllm_sidecar_dir,
        script_name="agg.sh",
        model=_TRTLLM_AUDIO_MODEL,
        marks=[
            pytest.mark.trtllm,
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.nightly,
            pytest.mark.timeout(1200),
            pytest.mark.model(_TRTLLM_AUDIO_MODEL, revision=_TRTLLM_AUDIO_REVISION),
        ],
        timeout=1000,
        health_check_workers=True,
        health_check_worker_count=1,
        chat_template="<|startoftranscript|><|en|><|transcribe|><|notimestamps|>",
        env={
            **TRTLLM_MULTI_ENGINE_ENV,
            "AGG_ENGINE_ARGS": str(
                pathlib.Path(trtllm_sidecar_dir, "launch/whisper.yaml")
            ),
            "TRTLLM_CONTEXT_LENGTH": "1500",
            "DYN_DISCOVERY_BACKEND": "file",
            "DYN_REQUEST_PLANE": "tcp",
            "DYN_EVENT_PLANE": "zmq",
            "DYN_MIGRATION_LIMIT": "0",
            "TRTLLM_DISABLE_GUIDED_DECODING": "1",
        },
        request_payloads=[make_sidecar_audio_payload()],
    ),
}


sidecar_test_params = []
for name, config in sidecar_configs.items():
    marks = list(config.marks)
    if not any(mark.name == "model" for mark in marks):
        marks.append(pytest.mark.model(config.model))
    sidecar_test_params.append(
        pytest.param(
            name,
            config.env.get("DYN_DISCOVERY_BACKEND", "etcd"),
            config.env.get("DYN_REQUEST_PLANE", "nats"),
            config.env.get("DYN_EVENT_PLANE"),
            marks=marks,
        )
    )


def check_fpm_identity(
    components: tuple[str, ...], event_plane: str | None, timeout: float = 30
) -> None:
    """Every discovered worker of `components` has a fresh FPM sample, and no
    sample carries a worker ID that discovery does not know, such as the
    empty ID of an engine that cannot learn its worker's ID."""
    loop = asyncio.new_event_loop()
    runtime = DistributedRuntime(
        loop, os.environ["DYN_DISCOVERY_BACKEND"], "tcp", event_plane=event_plane
    )
    namespace = os.environ["DYN_NAMESPACE"]
    subscribers = {
        component: FpmEventSubscriber(
            runtime.endpoint(f"{namespace}.{component}.generate")
        )
        for component in components
    }
    try:
        for subscriber in subscribers.values():
            subscriber.start_tracking()
        deadline = time.monotonic() + timeout
        while True:
            health = {
                component: subscriber.get_recent_stats_with_health()
                for component, subscriber in subscribers.items()
            }
            if all(
                h.snapshot and not h.unjoined_worker_ids and h.missing_rank_count == 0
                for h in health.values()
            ):
                break
            assert time.monotonic() < deadline, {
                component: {
                    "fresh": sorted(h.snapshot),
                    "unjoined": h.unjoined_worker_ids,
                    "missing_ranks": h.missing_rank_count,
                }
                for component, h in health.items()
            }
            time.sleep(0.5)
    finally:
        for subscriber in subscribers.values():
            subscriber.shutdown()
        runtime.shutdown()
        loop.close()


@pytest.fixture
def trtllm_image_routing_payload(httpserver):
    payload = make_sidecar_image_identity_payload(httpserver)
    payload.cache_block_size = KV_ROUTING_BLOCK_SIZE
    return payload


@pytest.fixture
def sidecar_config_test(request, monkeypatch, discovery_backend):
    original = sidecar_configs[request.param]
    config = replace(original, env=dict(original.env))
    model_mark = request.node.get_closest_marker("model")
    if revision := model_mark.kwargs.get("revision"):
        request.getfixturevalue("predownload_models")
        config.model = snapshot_download(
            config.model, revision=revision, local_files_only=True
        )
    if config.engine_args is not None or config.chat_template is not None:
        tmp_path = request.getfixturevalue("tmp_path")
        if config.engine_args is not None:
            ports = request.getfixturevalue("dynamo_dynamic_ports")
            engine_args = tmp_path / "engine.json"
            engine_args.write_text(
                json.dumps(config.engine_args).replace(
                    "{kv_event_port}", str(ports.kv_event_ports[0])
                )
            )
            config.env["AGG_ENGINE_ARGS"] = str(engine_args)
        if config.chat_template is not None:
            template = tmp_path / "chat.jinja"
            template.write_text(config.chat_template)
            config.env["DYN_CUSTOM_JINJA_TEMPLATE"] = str(template)
    if config.payload_fixture:
        config.request_payloads = [request.getfixturevalue(config.payload_fixture)]
    if isinstance(config.request_payloads[0], EncoderImagePayload):
        tmp_path = request.getfixturevalue("tmp_path")
        common_options = {
            "max_batch_size": 1,
            "max_num_tokens": 2048,
            "multimodal_config": {"encoder_cache_max_bytes": 0},
        }
        encoder_options = tmp_path / "native-encoder.json"
        encoder_options.write_text(json.dumps(common_options))
        options = tmp_path / "native-epd.json"
        options.write_text(
            json.dumps(
                {
                    **common_options,
                    "kv_cache_config": {
                        "max_tokens": 2048,
                        "free_gpu_memory_fraction": 0.10,
                        "enable_block_reuse": False,
                    },
                }
            )
        )
        config = replace(
            config,
            env={
                **config.env,
                "EPD_ENCODER_ARGS": str(encoder_options),
                "EPD_ENGINE_ARGS": str(options),
            },
        )
    monkeypatch.setenv("MODEL", config.model)
    monkeypatch.setenv("DYN_DISCOVERY_BACKEND", discovery_backend)
    monkeypatch.setenv("DYN_NAMESPACE", f"sidecar-{generate_random_suffix()}")
    monkeypatch.delenv("DYN_NAMESPACE_WORKER_SUFFIX", raising=False)
    monkeypatch.delenv("DYN_ROUTER_PREDICTED_TTL_SECS", raising=False)
    monkeypatch.delenv("DYN_ROUTER_SESSION_AFFINITY_TTL_SECS", raising=False)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    for name, indices in config.gpu_env.items():
        devices = map_cuda_visible_devices(indices, visible).split(",")
        assert (
            len(set(devices)) == len(indices) and "-1" not in devices
        ), f"{name} requires {len(indices)} distinct visible GPU(s)"
        monkeypatch.setenv(name, ",".join(devices))
    for name, (block_size, port_range) in config.port_env.items():
        ports = allocate_contiguous_ports(1, block_size, port_range.value)
        request.addfinalizer(lambda ports=ports: deallocate_ports(ports))
        monkeypatch.setenv(name, str(ports[0]))
    if config.needs_minio_lora:
        request.getfixturevalue("minio_lora_service")
    return config


@pytest.mark.parametrize(
    ("sidecar_config_test", "discovery_backend", "request_plane", "event_plane"),
    sidecar_test_params,
    indirect=True,
)
@pytest.mark.sidecar
@pytest.mark.e2e
@pytest.mark.engine_ports
@pytest.mark.parametrize("num_system_ports", [4], indirect=True)
def test_serve_deployment(
    sidecar_config_test,
    event_plane,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    num_system_ports,
    predownload_models,
    tmp_path,
    monkeypatch,
):
    """Launch a sidecar deployment and run its configured request payloads."""
    assert (
        num_system_ports >= 2
    ), "serve tests require at least SYSTEM_PORT1 + SYSTEM_PORT2"
    config = sidecar_config_test
    if isinstance(config.request_payloads[0], EncoderImagePayload):
        payloads = [
            replace(payload, baseline_path=tmp_path / f"{payload.color}-baseline.json")
            for payload in config.request_payloads
        ]
        model_path = config.model
        baseline = replace(
            config,
            name=config.name + "_baseline",
            script_name="agg.sh",
            model=model_path,
            health_check_worker_count=1,
            env={**config.env, "AGG_ENGINE_ARGS": config.env["EPD_ENGINE_ARGS"]},
            request_payloads=[
                replace(payload, is_baseline=True) for payload in payloads
            ],
        )
        with monkeypatch.context() as baseline_env:
            baseline_env.setenv("MODEL", model_path)
            baseline_env.setenv("DYN_NAMESPACE", f"baseline-{generate_random_suffix()}")
            baseline_env.setenv(
                "DYN_TEST_OUTPUT_PATH",
                str(pathlib.Path(resolve_test_output_path(".")) / "baseline"),
            )
            for name in (
                "TRTLLM_OPENENGINE_ENCODER_TRANSFER",
                "TRTLLM_OPENENGINE_ENCODER_MODEL_REVISION",
                "TRTLLM_OPENENGINE_ENCODER_ENDPOINT",
            ):
                baseline_env.delenv(name, raising=False)
            run_serve_deployment(baseline, request, ports=dynamo_dynamic_ports)
        config = replace(config, request_payloads=payloads)
    post_validation = None
    if config.fpm_components:
        post_validation = partial(
            check_fpm_identity, config.fpm_components, event_plane
        )
    run_serve_deployment(
        config, request, ports=dynamo_dynamic_ports, post_validation=post_validation
    )
