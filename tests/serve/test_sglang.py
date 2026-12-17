# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import logging
import os
from dataclasses import dataclass, field

import pytest

from dynamo.common.multimodal.nvdec_decoder import nvdec_available
from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS
from tests.serve.common import (
    SERVE_TEST_DIR,
    WORKSPACE_DIR,
    params_with_model_mark,
    run_serve_deployment,
)
from tests.serve.conftest import (
    MULTIMODAL_MEDIA_DIR,
    MULTIMODAL_VIDEO_EXPECTED,
    MULTIMODAL_VIDEO_H264_FILE_URI,
    MULTIMODAL_VIDEO_H264_URL,
    MULTIMODAL_VIDEO_H265_URL,
    MULTIMODAL_VIDEO_URL,
)
from tests.serve.lora_utils import DEFAULT_LORA_REPO, MinioLoraConfig
from tests.serve.multimodal_profiles.sglang import (
    SGLANG_MULTIMODAL_PROFILES,
    SGLANG_TOPOLOGY_SCRIPTS,
    SGLangMmRoutingPayload,
)
from tests.utils.constants import DefaultPort, DynamoPortRange
from tests.utils.engine_process import EngineConfig
from tests.utils.multimodal import make_image_payload_b64, make_multimodal_configs
from tests.utils.payload_builder import (
    anthropic_messages_payload_default,
    anthropic_messages_stream_payload_default,
    chat_payload,
    chat_payload_default,
    chat_payload_with_logprobs,
    completion_payload_default,
    completion_payload_with_logprobs,
    embedding_payload,
    embedding_payload_default,
    guided_decoding_chat_payload_default,
    image_token_metrics_payload,
    kv_events_metrics_payload,
    lora_chat_payload,
    metric_payload_default,
    responses_payload_default,
    responses_stream_payload_default,
    router_selection_chat_payload_default,
)
from tests.utils.payloads import (
    ChatPayload,
    HttpErrorPayload,
    ImageGenerationPayload,
    ResponsesPayload,
    ResponsesStreamPayload,
    SGLangDisaggRouterMetricsPayload,
    SGLangSpecDecodeMetricsPayload,
    VideoGenerationPayload,
)
from tests.utils.port_utils import (
    allocate_contiguous_ports,
    deallocate_ports,
    reserved_ports,
)

logger = logging.getLogger(__name__)

_NCCL_PORT_CONFIGS = (
    "aggregated",
    "aggregated_logprobs",
    "completions_only",
    "video_agg_qwen",
    "diffusion_llada",
    "multimodal_agg_fd_qwen",
    "multimodal_agg_qwen",
    "anthropic_messages",
    "embedding_agg",
    "aggregated_spec_decoding",
)

pytest_plugins = ("tests.utils.otel_plugin",)


def _disable_responses_reasoning(
    payload: ResponsesPayload | ResponsesStreamPayload,
) -> ResponsesPayload | ResponsesStreamPayload:
    # Keep the streaming and non-streaming smoke tests consistent by preventing
    # reasoning from consuming the entire output token budget.
    payload.body["reasoning"] = {"effort": "none"}
    return payload


@dataclass
class SGLangConfig(EngineConfig):
    """Configuration for SGLang test scenarios"""

    stragglers: list[str] = field(default_factory=lambda: ["SGLANG:EngineCore"])


sglang_dir = os.environ.get("SGLANG_DIR") or os.path.join(
    WORKSPACE_DIR, "examples/backends/sglang"
)
# Video clips are served by the image_server fixture from the in-repo media
# fixtures. This used to point at a third-party host, which made the SGLang
# video tests depend on that host being reachable: a read timeout fetching the
# clip failed the run with no relation to the code under test.
VIDEO_TEST_URI = MULTIMODAL_VIDEO_URL

# Evaluated once at collection, like the vLLM profile's guard: NVDEC needs
# the container's driver "video" capability, which CI runners do not grant.
_NVDEC_UNAVAILABLE = not nvdec_available()

# Generated multimodal configs from profile definitions (mirrors test_vllm.py).
# Each profile expands into one config per MmCase per topology with the
# appropriate marks (gpu_*, timeout, pre/post_merge, requested_sglang_kv_tokens).
_mm_configs: dict[str, SGLangConfig] = {}
for _profile in SGLANG_MULTIMODAL_PROFILES:
    _mm_configs.update(
        make_multimodal_configs(
            _profile, SGLangConfig, sglang_dir, SGLANG_TOPOLOGY_SCRIPTS
        )
    )

# SGLang test configurations
# NOTE: pytest.mark.gpu_1 tests take ~167s (2m 47s) total to run sequentially (with models pre-cached)
# TODO: Now that these tests use dynamic ports and each config has a profiled_vram_gib marker,
# optimize the runtime by bin-packing multiple engine deployments in parallel on the same GPU.
# A future collector/launcher can sum profiled_vram_gib values to decide how many tests fit
# concurrently without exceeding available VRAM.
sglang_configs = {
    **_mm_configs,
    "aggregated": SGLangConfig(
        # Uses backend agg.sh (with metrics enabled) for testing standard
        # aggregated deployment with metrics collection
        name="aggregated",
        directory=sglang_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(
                3.7
            ),  # actual peak at recommended token count
            pytest.mark.requested_sglang_kv_tokens(
                2048
            ),  # >= prompt(~16) + max_tokens(1000) + scheduler reserve;
            # SGLang 0.5.11 silently hangs (no scheduler activity, no error)
            # when prompt+max_tokens nears max_total_tokens. Bisected hang
            # threshold ~1040 for these payloads; 2048 leaves headroom.
            pytest.mark.timeout(360),  # 3x ~119s (sglang gpu_1 log)
            pytest.mark.pre_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(),
            chat_payload(
                "Name one color in a short sentence.",
                repeat_count=1,
                expected_response=[],
                max_tokens=16,
                extra_body={"n": 2},
                expected_num_choices=2,
            ),
            completion_payload_default(),
            _disable_responses_reasoning(responses_payload_default()),
            _disable_responses_reasoning(responses_stream_payload_default()),
            guided_decoding_chat_payload_default(),
            metric_payload_default(min_num_requests=6, backend="sglang"),
        ],
    ),
    # Top-k logprobs on chat and completions with no opt-in env var; mirrors
    # the vLLM and TensorRT-LLM aggregated_logprobs configs.
    "aggregated_logprobs": SGLangConfig(
        name="aggregated_logprobs",
        directory=sglang_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(
                3.9
            ),  # actual peak at recommended token count
            pytest.mark.requested_sglang_kv_tokens(
                512
            ),  # 2x safety over min=256; payloads are ~16-token prompts + 30 max_tokens
            pytest.mark.timeout(360),  # ~7x observed ~51s; CI machines are slower
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_with_logprobs(
                repeat_count=2,
                expected_response=["AI", "knock", "joke"],
                max_tokens=30,
                temperature=0.0,
                top_logprobs=3,
            ),
            completion_payload_with_logprobs(
                repeat_count=2,
                expected_response=["AI", "knock", "joke"],
                max_tokens=30,
                temperature=0.0,
                logprobs=5,
            ),
        ],
    ),
    # Speculative decoding: Qwen3-8B main model with an EAGLE3 draft model
    # (see launch/agg_spec_decoding.sh). Both repos are ungated.
    # Nightly-only: the 8B base plus EAGLE3 draft model is intentionally outside pre-merge CI.
    "aggregated_spec_decoding": SGLangConfig(
        name="aggregated_spec_decoding",
        directory=sglang_dir,
        script_name="agg_spec_decoding.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            # Also predownload the EAGLE3 draft: CI workers run HF_HUB_OFFLINE=True
            # and only the base cfg.model is auto-registered, so the draft repo
            # can't be resolved offline without this.
            pytest.mark.model("Tengyunw/qwen3_8b_eagle3"),
            # Measured peak ~20.6 GiB on H200 (8B weights + EAGLE3 draft +
            # capped KV + CUDA graphs).
            pytest.mark.profiled_vram_gib(21.0),
            pytest.mark.requested_sglang_kv_tokens(4096),
            pytest.mark.timeout(300),  # ~3x ~65s (H200, models pre-cached)
            pytest.mark.nightly,
        ],
        model="Qwen/Qwen3-8B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            # 3 x up to 1000 tokens: enough decode steps for a stable tokens/verify ratio.
            chat_payload_default(),
            chat_payload(
                "What is the capital of France? Answer in one word.",
                repeat_count=1,
                expected_response=["Paris"],
                temperature=0.0,
                max_tokens=16,
                extra_body={"chat_template_args": {"enable_thinking": False}},
            ),
            SGLangSpecDecodeMetricsPayload(
                body={},
                repeat_count=1,
                expected_log=[],
                expected_response=[],
                min_num_requests=4,
            ),
        ],
    ),
    "disaggregated": SGLangConfig(
        name="disaggregated",
        directory=sglang_dir,
        script_name="disagg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_2,
            pytest.mark.pre_merge,
        ],  # TODO(gpu_2): profile max_vram, timeout, add markers (separate PR)
        model="Qwen/Qwen3-0.6B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(),
            completion_payload_default(),
        ],
    ),
    "disaggregated_dp_attention": SGLangConfig(
        # Prefill and decode each run two DP-attention ranks over the same
        # two-GPU pair. PR #13464 excludes h100 tests from non-H100 multi-GPU
        # lanes; leaving this unprofiled routes it through sequential H100 CI.
        name="disaggregated_dp_attention",
        directory=sglang_dir,
        script_name="disagg_dp_attn.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_2,
            pytest.mark.h100,
            pytest.mark.requested_sglang_kv_tokens(2048),
            pytest.mark.timeout(600),
            pytest.mark.nightly,
        ],
        model="silence09/DeepSeek-R1-Small-2layers",
        script_args=["--model", "silence09/DeepSeek-R1-Small-2layers"],
        timeout=480,
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            ChatPayload(
                body={
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is a mixture-of-experts model?",
                        }
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                },
                repeat_count=2,
                expected_response=[],
                expected_log=[],
            )
        ],
    ),
    "disaggregated_router": SGLangConfig(
        # Disaggregated serving + KV-aware routing (2 prefill + 2 decode);
        # frontend --router-mode kv drives the internal prefill router.
        name="disaggregated_router",
        directory=sglang_dir,
        script_name="disagg_router.sh",
        marks=[
            pytest.mark.router,
            pytest.mark.gpu_4,
            pytest.mark.timeout(470),  # parity with sglang disaggregated configs
            pytest.mark.nightly,  # heavy e2e launch scenario; runs on nightly multi-gpu lane
        ],
        model="Qwen/Qwen3-0.6B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(),
            completion_payload_default(),
            # The router distributes these requests across both prefill
            # workers, so validate the aggregate instead of requiring one
            # worker to observe all six requests.
            SGLangDisaggRouterMetricsPayload(
                body={},
                expected_response=[],
                expected_log=[],
                min_num_requests=6,
                port=DefaultPort.SYSTEM1.value,
                system_ports=[
                    DefaultPort.SYSTEM1.value,
                    DefaultPort.SYSTEM2.value,
                ],
            ),
        ],
    ),
    "disaggregated_same_gpu": SGLangConfig(
        # Uses disagg_same_gpu.sh for single-GPU disaggregated testing
        # Validates metrics from both prefill (DefaultPort.SYSTEM1) and decode
        # (DefaultPort.SYSTEM2) workers
        name="disaggregated_same_gpu",
        directory=sglang_dir,
        script_name="disagg_same_gpu.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(
                14.0
            ),  # actual nvidia-smi peak with kv-tokens
            pytest.mark.requested_sglang_kv_tokens(
                37472
            ),  # KV cache cap (2x safety over min=18736)
            # Local repro took ~289s wall time with worker readiness reaching
            # "ready" at ~176s on a warm-cache RTX 6000 Ada.
            pytest.mark.timeout(470),  # 3x ~155s (sglang gpu_1 log)
            pytest.mark.pre_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        delayed_start=10,
        health_check_workers=True,
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(),
            completion_payload_default(),
            HttpErrorPayload(
                body={
                    "messages": [{"role": "user", "content": "Name one color."}],
                    "n": 2,
                    "max_tokens": 1,
                },
                expected_response=["supports only n=1"],
                expected_log=[],
                endpoint="/v1/chat/completions",
                timeout=10,
            ),
            # Disagg workers expose fewer sglang:* metrics (~14 vs ~25 for aggregated)
            # because each only runs half the scheduler pipeline.
            metric_payload_default(
                min_num_requests=6,
                backend="sglang_disagg",
                port=DefaultPort.SYSTEM1.value,
            ),
            metric_payload_default(
                min_num_requests=6,
                backend="sglang_disagg",
                port=DefaultPort.SYSTEM2.value,
            ),
        ],
    ),
    "disaggregated_same_gpu_chat_processor": SGLangConfig(
        # Same as disaggregated_same_gpu but routes chat through the Python
        # sglang_processor (DYN_CHAT_PROCESSOR=sglang) instead of the default
        # Rust pre/post processor.
        name="disaggregated_same_gpu_chat_processor",
        directory=sglang_dir,
        script_name="disagg_same_gpu.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(13.0),
            pytest.mark.requested_sglang_kv_tokens(37472),
            pytest.mark.timeout(470),  # 3x ~156s (sglang gpu_1 log)
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        delayed_start=10,
        health_check_workers=True,
        env={"DYN_CHAT_PROCESSOR": "sglang"},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(),
            completion_payload_default(),
        ],
    ),
    "disaggregated_same_gpu_chat_processor_kv_router": SGLangConfig(
        # sglang Python chat processor + KV router.
        name="disaggregated_same_gpu_chat_processor_kv_router",
        directory=sglang_dir,
        script_name="disagg_same_gpu.sh",
        marks=[
            pytest.mark.router,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(13.0),
            pytest.mark.requested_sglang_kv_tokens(37472),
            pytest.mark.timeout(470),  # 3x ~151s (sglang gpu_1 log)
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-0.6B",
        delayed_start=10,
        health_check_workers=True,
        env={
            "DYN_CHAT_PROCESSOR": "sglang",
            "DYN_ROUTER_MODE": "kv",
            # Deterministic hash for KV event IDs.
            "PYTHONHASHSEED": "0",
        },
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(),
            completion_payload_default(),
        ],
    ),
    "kv_events": SGLangConfig(
        name="kv_events",
        directory=sglang_dir,
        script_name="agg_router.sh",
        marks=[
            pytest.mark.router,
            pytest.mark.gpu_2,
            pytest.mark.pre_merge,
        ],  # TODO(gpu_2): profile max_vram, timeout, add markers (separate PR)
        model="Qwen/Qwen3-0.6B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            router_selection_chat_payload_default(),
            kv_events_metrics_payload(system_ports=[DefaultPort.SYSTEM2.value]),
        ],
    ),
    "template_verification": SGLangConfig(
        # Tests custom jinja template preprocessing by verifying the template
        # marker 'CUSTOM_TEMPLATE_ACTIVE|' is applied to user messages.
        # The backend (launch/template_verifier.*) checks for this marker
        # and returns "Successfully Applied Chat Template" if found.
        # Uses SERVE_TEST_DIR (not sglang_dir) because template_verifier.sh/.py
        # are test-specific mock scripts in tests/serve/launch/
        name="template_verification",
        directory=SERVE_TEST_DIR,  # special directory for test-specific scripts
        script_name="template_verifier.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(0.0),  # no GPU model load
            pytest.mark.timeout(120),  # profiled 12s on RTX 6000 Ada
            pytest.mark.pre_merge,
            pytest.mark.nightly,
        ],
        model="Qwen/Qwen3-0.6B",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload_default(
                expected_response=["Successfully Applied Chat Template"]
            )
        ],
    ),
    # NOTE: Pack all workers on 1 GPU for lower CI resource requirements.
    # KV size is set by requested_sglang_kv_tokens; no fraction overrides.
    "multimodal_e_pd_qwen": SGLangConfig(
        # E/P/D architecture: Encode, Prefill, Decode workers all on GPU 0
        name="multimodal_e_pd_qwen",
        directory=sglang_dir,
        script_name="multimodal_epd.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            # Bisected with tests/utils/profile_pytest.py: min=1104, 2x=2208.
            # Keep this unprofiled for now so the GPU-parallel stage leaves it
            # in the sequential stage; parallel E/P/D runs can trip UCX mm
            # transport init on larger single-GPU runners.
            # pytest.mark.profiled_vram_gib(11.1),
            pytest.mark.requested_sglang_kv_tokens(2208),
            pytest.mark.timeout(206),  # profiled 34s on RTX 6000 Ada
            pytest.mark.pre_merge,
        ],
        model="Qwen/Qwen3-VL-2B-Instruct",
        script_args=["--model", "Qwen/Qwen3-VL-2B-Instruct", "--single-gpu"],
        timeout=360,
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload(
                [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
                        },
                    },
                ],
                repeat_count=1,
                # NOTE: The response text may mention 'bus', 'train', 'streetcar', etc.
                # so we need something consistently found in the response, or a different
                # approach to validation for this test to be stable.
                expected_response=["image"],
                temperature=0.0,
                max_tokens=100,
            )
        ],
    ),
    "multimodal_e_pd_fd_qwen": SGLangConfig(
        # The frontend decodes an inline image, transfers RGB pixels to the
        # dedicated encode worker, and the encode worker passes PIL input to
        # SGLang's MMEncoder before handing embeddings to the PD worker.
        name="multimodal_e_pd_fd_qwen",
        directory=sglang_dir,
        script_name="multimodal_epd.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(9.3),  # actual nvidia-smi peak
            pytest.mark.requested_sglang_kv_tokens(4096),
            pytest.mark.timeout(180),  # 3x ~57s (local E/PD run)
            # NIXL stubs outside the container can lack Decoded media transport.
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3-VL-2B-Instruct",
        script_args=[
            "--model",
            "Qwen/Qwen3-VL-2B-Instruct",
            "--single-gpu",
            "--frontend-decoding",
            "--multimodal-embedding-cache-capacity-gb",
            "1",
        ],
        timeout=360,
        env={
            "DYN_SGL_EMBEDDING_TRANSFER_MODE": "local",
        },
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[make_image_payload_b64(["green"], repeat_count=2)],
    ),
    "multimodal_disagg_qwen": SGLangConfig(
        # E/P/D architecture: Encode, Prefill, Decode workers all on GPU 0
        name="multimodal_disagg_qwen",
        directory=sglang_dir,
        script_name="multimodal_disagg.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(16.1),  # actual profiled peak
            pytest.mark.requested_sglang_kv_tokens(
                1024
            ),  # KV cache cap (2x safety over min=512)
            pytest.mark.timeout(280),  # 3x ~92s (sglang gpu_1 log)
            pytest.mark.pre_merge,
        ],
        model="Qwen/Qwen3-VL-2B-Instruct",
        script_args=["--model", "Qwen/Qwen3-VL-2B-Instruct", "--single-gpu"],
        timeout=360,
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload(
                [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
                        },
                    },
                ],
                repeat_count=1,
                expected_response=["image", "bus", "train", "streetcar"],
                temperature=0.0,
                max_tokens=100,
            )
        ],
    ),
    "multimodal_agg_fd_qwen": SGLangConfig(
        # Aggregated multimodal with --frontend-decoding: the Rust frontend
        # decodes the image and ships pre-decoded pixels via NIXL RDMA;
        # the SGLang worker consumes Decoded items through ImageLoader and
        # hands PIL Images to sgl.Engine.async_generate(image_data=...).
        # Mirrors the vLLM FD pattern at
        # tests/serve/multimodal_profiles/vllm.py (Qwen3.5-0.8B "b64_frontend_decoding").
        name="multimodal_agg_fd_qwen",
        directory=sglang_dir,
        script_name="agg_vision.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(6.5),  # 5.9 GiB peak with the mamba cap
            # 4096 covers the b64 PNG image-token expansion (~2198 tokens
            # for our 1999x1125 LFS test asset under Qwen3.5-0.8B's vision
            # processor) + 100-token max response + headroom.
            # TODO: bisect via tests/utils/profile_pytest.py for a tighter bound.
            pytest.mark.requested_sglang_kv_tokens(4096),
            pytest.mark.timeout(320),  # 3x ~104s (sglang gpu_1 log)
            # post_merge: NIXL stubs outside docker can lack the Decoded
            # transport path. Same gating as vLLM's FD case
            # (tests/serve/multimodal_profiles/vllm.py:67-70).
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen3.5-0.8B",
        script_args=[
            "--model-path",
            "Qwen/Qwen3.5-0.8B",
            # Hybrid Mamba/full-attention VL: SGLang's MambaRadixCache v1
            # asserts page_size == 1. The launch script defaults to 16.
            "--page-size",
            "1",
            "--frontend-decoding",
        ],
        delayed_start=0,
        timeout=360,
        env={
            "DYN_MM_ENABLE_LIBJPEG": "1",
            "DYNAMO_REQUIRE_LIBJPEG_TURBO_TEST": "1",
        },
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            # Inline-base64 PNG: exercises strip_inline_data_urls in the
            # Rust frontend + NIXL RDMA transfer of decoded pixels — the
            # path that distinguishes FD from the plain URL path.
            make_image_payload_b64(["green"]),
            chat_payload(
                [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
                        },
                    },
                ],
                repeat_count=1,
                expected_response=["image", "bus", "train", "streetcar"],
                temperature=0.0,
                max_tokens=100,
            ),
            image_token_metrics_payload(),
        ],
    ),
    "multimodal_agg_qwen": SGLangConfig(
        # Tests single-process aggregated multimodal inference using DecodeWorkerHandler
        # with in-process vision encoding (no separate encode worker)
        name="multimodal_agg_qwen",
        directory=sglang_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.skip(
                reason="Nightly CI failure: https://linear.app/nvidia/issue/DYN-2602"
            ),
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(
                19.1
            ),  # actual peak at recommended token count
            pytest.mark.requested_sglang_kv_tokens(
                768
            ),  # KV cache cap (2x safety over min=384)
            pytest.mark.timeout(182),  # profiled 30s on RTX 6000 Ada
            pytest.mark.pre_merge,
            pytest.mark.nightly,
        ],
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        script_args=[
            "--model-path",
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "--chat-template",
            "qwen2-vl",
        ],
        delayed_start=0,
        timeout=360,
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload(
                [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "http://images.cocodataset.org/test2017/000000155781.jpg"
                        },
                    },
                ],
                repeat_count=1,
                expected_response=["image"],
                temperature=0.0,
                max_tokens=100,
            )
        ],
    ),
    "video_agg_qwen": SGLangConfig(
        # Tests aggregated video inference using DecodeWorkerHandler
        # with in-process vision encoding (no separate encode worker).
        # Reuses agg_vision.sh because image and video share the same aggregated
        # multimodal SGLang request path.
        #
        # VRAM is bounded via requested_sglang_kv_tokens (deterministic, parallel-safe)
        # rather than --mem-fraction-static (fraction of GPU, not portable across GPU
        # sizes and breaks the VRAM-aware scheduler).
        name="video_agg_qwen",
        directory=sglang_dir,
        script_name="agg_vision.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            # Installs decord below, which the shipped image omits: this proves
            # the routing works given a decoder, not that the codec decodes in a
            # shipped image.
            pytest.mark.installs_extra_dependencies,
            # Bisected with tests/utils/profile_pytest.py: minimum = 4368
            # tokens, 2x safety = 8736. Peak 20.5 GiB at 8736 tokens. Without
            # the cap, sglang's default 65% fraction allocates ~278k tokens
            # and peaks at ~35 GiB (won't fit L4).
            pytest.mark.profiled_vram_gib(20.5),
            pytest.mark.requested_sglang_kv_tokens(8736),
            pytest.mark.timeout(390),  # 3x ~127s (sglang gpu_1 log)
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen2-VL-7B-Instruct",
        script_args=[
            "--model-path",
            "Qwen/Qwen2-VL-7B-Instruct",
        ],
        timeout=360,
        # SGLang's video path decodes with decord; the shipped image omits it as
        # a media-codec carrier, so install it for this test only.
        # See common._install_test_only_packages.
        env={"DYN_TEST_ONLY_PIP_INSTALL": VALIDATED_SPECS["decord2"]},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload(
                [
                    {"type": "text", "text": "Describe the video in detail"},
                    {
                        "type": "video_url",
                        "video_url": {"url": VIDEO_TEST_URI},
                    },
                ],
                repeat_count=1,
                expected_response=MULTIMODAL_VIDEO_EXPECTED,
                temperature=0.0,
                max_tokens=100,
            )
        ],
    ),
    "video_agg_fd_qwen": SGLangConfig(
        name="video_agg_fd_qwen",
        directory=sglang_dir,
        script_name="agg_multimodal_router.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(18.7),
            pytest.mark.requested_sglang_kv_tokens(8736),
            pytest.mark.timeout(500),
            pytest.mark.pre_merge,
        ],
        model="Qwen/Qwen3-VL-2B-Instruct",
        script_args=[
            "--model",
            "Qwen/Qwen3-VL-2B-Instruct",
            "--num-workers",
            "2",
            "--single-gpu",
        ],
        env={
            "DYN_MM_ALLOW_INTERNAL": "1",
            # Decode all 10 frames in the fixture so the routing sequence is
            # materially larger than the shared text prefix.
            "DYN_MM_VIDEO_NUM_FRAMES": "10",
        },
        timeout=450,
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            SGLangMmRoutingPayload(
                body={
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Describe the video in detail",
                                },
                                {
                                    "type": "video_url",
                                    "video_url": {"url": MULTIMODAL_VIDEO_URL},
                                },
                            ],
                        }
                    ],
                    "max_tokens": 100,
                    "temperature": 0.0,
                    "stream": False,
                },
                repeat_count=3,
                expected_response=MULTIMODAL_VIDEO_EXPECTED,
                min_cached_tokens=128,
                require_rust_processor_init=True,
                min_routing_total_blocks=10,
                # Require exact media overlap only on scalar-ID builds.
                min_avg_kv_hit_rate=0.9,
            )
        ],
    ),
    "video_e_pd_qwen_nvdec": SGLangConfig(
        # H.264/H.265 video input decoded on the GPU by NVDEC, which is the only
        # video decoder in the shipped image -- so unlike the cases above this
        # installs nothing and exercises what a deployment actually gets. It is
        # the only end-to-end cover for the video_metadata shim in
        # encode_worker_handler, which SGLang's pre-decoded-frame path needs.
        #
        # Must be the E/PD topology: NVDEC is wired into the encode worker, and
        # the aggregated path hands the URL to SGLang, which resolves and decodes
        # it internally with no interception point.
        #
        # Must also be a qwen2-family model. Qwen3-VL is in
        # _NVDEC_UNSAFE_MODEL_TYPES (its preprocessing cannot take pre-decoded
        # frames), so NVDEC is deliberately skipped for it and the request would
        # fall back to the URL path, which has no decoder here.
        name="video_e_pd_qwen_nvdec",
        directory=sglang_dir,
        script_name="multimodal_epd.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            # CI runners lack the driver "video" capability libnvcuvid needs, so
            # this skips there and is exercised on GPU hardware instead.
            pytest.mark.skipif(
                _NVDEC_UNAVAILABLE,
                reason=(
                    "NVDEC/PyNvVideoCodec unavailable; needs the driver "
                    "'video' capability (NVIDIA_DRIVER_CAPABILITIES)"
                ),
            ),
            pytest.mark.timeout(420),
            pytest.mark.post_merge,
        ],
        model="Qwen/Qwen2.5-VL-3B-Instruct",
        # Deliberately does NOT set --multimodal-embedding-cache-capacity-gb, so
        # the embedding cache stays at its default of 0 (disabled) and this
        # exercises the branch a stock deployment actually takes. An earlier
        # revision set 0.1 here, which routed the request through the cached
        # encode path -- the only path that performed the NVDEC conversion --
        # and so passed while default deployments failed outright. The cached
        # path keeps its coverage in the encode-worker unit tests.
        script_args=[
            "--model",
            "Qwen/Qwen2.5-VL-3B-Instruct",
            "--chat-template",
            "qwen2-vl",
            "--single-gpu",
        ],
        timeout=420,
        env={
            "DYN_ENCODE_GPU_MEM": "0.1",
            "DYN_WORKER_GPU_MEM": "0.4",
            "DYN_SGL_EMBEDDING_TRANSFER_MODE": "local",
            # The clips come from the image_server over plain http on localhost,
            # which the URL policy rejects by default. Without this the encode
            # worker refuses the URL before NVDEC sees it and falls back to the
            # URL path, which has no decoder in this image.
            "DYN_MM_ALLOW_INTERNAL": "1",
            # Permits the file:// payload below. The local branch reads through
            # read_local_media_bytes instead of fetching, then joins the same
            # NVDEC routing, so without a file:// case that read, its policy
            # gate, and its hand-off to the decoder are never exercised.
            "DYN_MM_LOCAL_PATH": MULTIMODAL_MEDIA_DIR,
        },
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload(
                [
                    {"type": "text", "text": "Describe the video in detail"},
                    {"type": "video_url", "video_url": {"url": url}},
                ],
                repeat_count=1,
                expected_response=MULTIMODAL_VIDEO_EXPECTED,
                temperature=0.0,
                max_tokens=100,
            )
            # The same clip over http and as a local file. All three are the
            # identical triangle footage, so a difference in the answer points at
            # the transport rather than at the model or the encoding.
            for url in (
                MULTIMODAL_VIDEO_H264_URL,
                MULTIMODAL_VIDEO_H265_URL,
                MULTIMODAL_VIDEO_H264_FILE_URI,
            )
        ],
    ),
    "video_e_pd_qwen": SGLangConfig(
        # Tests E/PD video inference path using a separate encode worker
        # and a multimodal PD worker on a single GPU for CI coverage.
        name="video_e_pd_qwen",
        directory=sglang_dir,
        script_name="multimodal_epd.sh",
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            # See video_agg_qwen: installs decord, so likewise a
            # installs_extra_dependencies case.
            pytest.mark.installs_extra_dependencies,
            # No profiled_vram_gib: multimodal_epd.sh uses explicit
            # --mem-fraction-static via DYN_ENCODE_GPU_MEM / DYN_WORKER_GPU_MEM.
            pytest.mark.timeout(360),
            pytest.mark.pre_merge,
        ],
        model="Qwen/Qwen3-VL-2B-Instruct",
        script_args=[
            "--model",
            "Qwen/Qwen3-VL-2B-Instruct",
            "--chat-template",
            "qwen2-vl",
            "--single-gpu",
            "--multimodal-embedding-cache-capacity-gb",
            "0.1",
        ],
        timeout=360,
        env={
            "DYN_ENCODE_GPU_MEM": "0.1",
            "DYN_WORKER_GPU_MEM": "0.4",
            "DYN_SGL_EMBEDDING_TRANSFER_MODE": "nixl-read",
            # The clips come from the image_server over plain http on localhost,
            # which the URL policy rejects by default. This model is gated out of
            # NVDEC (see _NVDEC_UNSAFE_MODEL_TYPES), and that disabled path now
            # applies the policy just like the NVDEC path already did -- so this
            # opt-in is required here for the same reason as in the nvdec config
            # above, not because the two tests differ.
            "DYN_MM_ALLOW_INTERNAL": "1",
            # SGLang's video path decodes with decord; the shipped image omits it
            # as a media-codec carrier, so install it for this test only.
            "DYN_TEST_ONLY_PIP_INSTALL": VALIDATED_SPECS["decord2"],
        },
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            chat_payload(
                [
                    {"type": "text", "text": "Describe the video in detail"},
                    {
                        "type": "video_url",
                        "video_url": {"url": VIDEO_TEST_URI},
                    },
                ],
                repeat_count=1,
                expected_response=MULTIMODAL_VIDEO_EXPECTED,
                temperature=0.0,
                max_tokens=100,
            ),
            chat_payload(
                [
                    {"type": "text", "text": "Describe the video in detail"},
                    {
                        "type": "video_url",
                        "video_url": {"url": VIDEO_TEST_URI},
                    },
                ],
                repeat_count=1,
                expected_response=MULTIMODAL_VIDEO_EXPECTED,
                expected_log=[
                    "Embedding cache hit for VIDEO URL index 0",
                    "Initialized NIXL agent",
                ],
                temperature=0.0,
                max_tokens=100,
            ),
        ],
    ),
    "embedding_agg": SGLangConfig(
        name="embedding_agg",
        directory=sglang_dir,
        script_name="agg_embed.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            # Qwen3-Embedding-0.6B runs the same assertions as the 4B variant
            # (batch, Matryoshka-128, base64). Profiled locally.
            pytest.mark.profiled_vram_gib(3.0),  # actual nvidia-smi peak
            pytest.mark.requested_sglang_kv_tokens(
                128
            ),  # KV cache cap (peak is flat vs token count for embeddings)
            # Generous timeout: CI model download dominates startup on a cold runner.
            pytest.mark.timeout(300),
            pytest.mark.pre_merge,
            pytest.mark.nightly,
        ],
        model="Qwen/Qwen3-Embedding-0.6B",
        # agg_embed.sh defaults to the 4B model; model= alone only drives
        # predownload, so set the served model here too.
        script_args=["--model-path", "Qwen/Qwen3-Embedding-0.6B"],
        delayed_start=0,
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            # Test default payload with multiple inputs
            embedding_payload_default(
                repeat_count=2,
                expected_response=["Generated 2 embeddings with dimension"],
            ),
            # Test single string input
            embedding_payload(
                input_text="Hello, world!",
                repeat_count=1,
                expected_response=["Generated 1 embeddings with dimension"],
            ),
            # Test multiple string inputs
            embedding_payload(
                input_text=[
                    "The quick brown fox jumps over the lazy dog.",
                    "Machine learning is transforming technology.",
                    "Natural language processing enables computers to understand text.",
                ],
                repeat_count=1,
                expected_response=["Generated 3 embeddings with dimension"],
            ),
            # Test `dimensions` truncation (Matryoshka). Qwen3-Embedding-0.6B
            # has a hidden dim (1024) well above 128, so the truncated vector
            # should be exactly 128 floats long.
            embedding_payload(
                input_text="Hello, world!",
                repeat_count=1,
                expected_response=["Generated 1 embeddings with dimension 128"],
                extra_body={"dimensions": 128},
            ),
            # Test ``encoding_format=base64`` end-to-end. The Python
            # handler base64-encodes the f32 byte buffer; the Rust
            # frontend deserializes it as a string; the validator decodes
            # it back and asserts the f32 count matches ``dimensions``.
            embedding_payload(
                input_text="Hello, world!",
                repeat_count=1,
                expected_response=["Generated 1 embeddings with dimension 128"],
                extra_body={"dimensions": 128, "encoding_format": "base64"},
            ),
        ],
    ),
    "completions_only": SGLangConfig(
        name="completions_only",
        directory=sglang_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            # Verifies dynamo+backend can serve a model that ships NO chat
            # template, via the completions endpoint. The model is NOT
            # incidental: it must be a base model without a chat template.
            # TinyLlama-1.1B (intermediate base checkpoint) is a small Llama-
            # family base without a chat template (replaces deepseek-llm-7b-base,
            # 7B) -- keeps the coverage, cuts VRAM. TinyLlama-1.1B-Chat is
            # already used in the router e2e suite.
            # Profiled locally on an RTX 6000 Ada at the 2048-token KV cap below.
            pytest.mark.profiled_vram_gib(3.9),  # actual nvidia-smi peak
            pytest.mark.requested_sglang_kv_tokens(
                2048
            ),  # >= prompt(~16) + max_tokens(1000) + scheduler reserve;
            # SGLang 0.5.11 silently hangs when prompt+max_tokens nears
            # max_total_tokens (bisected ~1040 for these payloads). Matches
            # the "aggregated" config above.
            pytest.mark.timeout(300),  # 1.1B loads quickly; CI margin
            pytest.mark.post_merge,
        ],
        model="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        script_args=[
            "--model-path",
            "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
            "--dyn-endpoint-types",
            "completions",
        ],
        request_payloads=[
            completion_payload_default(),
        ],
    ),
    # ── Diffusion pre_merge smoke tests ─────────────────────────────────
    "diffusion_t2i_z_image_turbo": SGLangConfig(
        name="diffusion_t2i_z_image_turbo",
        directory=sglang_dir,
        script_name="image_diffusion.sh",
        script_args=["--model-path", "Tongyi-MAI/Z-Image-Turbo"],
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(19.3),
            pytest.mark.requested_sglang_vram_gib(19.3),
            pytest.mark.timeout(240),
            pytest.mark.nightly,
        ],
        model="Tongyi-MAI/Z-Image-Turbo",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            ImageGenerationPayload(
                body={
                    "prompt": "A red apple on a white table",
                    "size": "512x512",
                    "response_format": "url",
                    "nvext": {"num_inference_steps": 4},
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "diffusion_t2v_wan_1_3b": SGLangConfig(
        name="diffusion_t2v_wan_1_3b",
        directory=sglang_dir,
        script_name="text-to-video-diffusion.sh",
        script_args=[
            "--wan-size",
            "1b",
            "--num-inference-steps",
            "3",
            "--num-frames",
            "9",
            "--height",
            "256",
            "--width",
            "256",
        ],
        marks=[
            pytest.mark.multimodal,
            pytest.mark.gpu_1,
            pytest.mark.profiled_vram_gib(17.6),
            pytest.mark.requested_sglang_vram_gib(17.6),
            # 420s is ~3x the measured 127s H100 runtime and covers deployment
            # readiness, request execution, and teardown.
            pytest.mark.timeout(420),
            pytest.mark.nightly,
        ],
        model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            VideoGenerationPayload(
                body={
                    "prompt": "A dog running on a beach",
                    "size": "256x256",
                    "response_format": "url",
                    "nvext": {
                        "num_inference_steps": 3,
                        "num_frames": 9,
                    },
                },
                repeat_count=1,
                expected_response=[],
                expected_log=[],
            ),
        ],
    ),
    "diffusion_llada": SGLangConfig(
        # LLaDA2.0 diffusion LM: text via iterative refinement (not autoregressive),
        # served over /v1/chat/completions, so it uses a chat payload.
        name="diffusion_llada",
        directory=sglang_dir,
        script_name="diffusion_llada.sh",
        # 0.4 OOMs the scheduler. SGLang counts whole-device free
        # memory, so co-tenants shrink the KV pool; profiled_vram_gib bounds them.
        script_args=["--mem-fraction-static", "0.7"],
        marks=[
            # Text diffusion LM (not image/video), so component marker is core.
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.h100,
            # Peak measured on an idle A100 80 GB up to the first forward pass.
            pytest.mark.profiled_vram_gib(56.5),
            pytest.mark.requested_sglang_vram_gib(56.5),
            # 32-token H100 smoke runs ~135s; ~4.4x headroom for cold pulls.
            pytest.mark.timeout(600),
            pytest.mark.nightly,
        ],
        model="inclusionAI/LLaDA2.0-mini-preview",
        env={},
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            # Non-deterministic diffusion output: accept any non-empty response.
            chat_payload(
                "What is the capital of France? Answer in one word.",
                repeat_count=1,
                expected_response=[],
                # Small: diffusion decode cost scales with tokens.
                max_tokens=32,
                temperature=0.0,
            ),
        ],
    ),
    "anthropic_messages": SGLangConfig(
        name="anthropic_messages",
        directory=sglang_dir,
        script_name="agg.sh",
        marks=[
            pytest.mark.core,
            pytest.mark.gpu_1,
            pytest.mark.post_merge,
            pytest.mark.timeout(240),
            pytest.mark.skip(reason="DYN-2261"),
            # TODO: profile once DYN-2261 is fixed (uses agg.sh, profiler works)
        ],
        model="Qwen/Qwen3-0.6B",
        frontend_port=DefaultPort.FRONTEND.value,
        request_payloads=[
            anthropic_messages_payload_default(),
            anthropic_messages_stream_payload_default(),
        ],
    ),
}


@pytest.fixture(params=params_with_model_mark(sglang_configs))
def sglang_config_test(request):
    """Fixture that provides different SGLang test configurations"""
    return sglang_configs[request.param]


@pytest.fixture
def sglang_config_with_cuda_assignment(sglang_config_test):
    """Keep single-GPU multimodal router tests on one device when run alone."""
    config = sglang_config_test
    if (
        config.script_name == "agg_multimodal_router.sh"
        and "CUDA_VISIBLE_DEVICES" not in os.environ
        and "CUDA_VISIBLE_DEVICES" not in config.env
    ):
        return dataclasses.replace(
            config, env={**config.env, "CUDA_VISIBLE_DEVICES": "0"}
        )
    return config


@pytest.fixture
def sglang_config_with_dist_ports(sglang_config_with_cuda_assignment):
    """Give each DP-attention process a disjoint SGLang port block."""
    sglang_config_test = sglang_config_with_cuda_assignment
    if sglang_config_test.name != "disaggregated_dp_attention":
        yield sglang_config_test
        return

    # SGLang PortArgs consumes the supplied distributed-init port and the next
    # six ports, so reserve two independently contiguous seven-port blocks.
    ports = allocate_contiguous_ports(
        count=2,
        block_size=7,
        start_port=DynamoPortRange.SERVE.value,
    )
    try:
        yield dataclasses.replace(
            sglang_config_test,
            env={
                **sglang_config_test.env,
                "SGLANG_PREFILL_DIST_INIT_ADDR": f"127.0.0.1:{ports[0]}",
                "SGLANG_DECODE_DIST_INIT_ADDR": f"127.0.0.1:{ports[7]}",
            },
        )
    finally:
        deallocate_ports(ports)


@pytest.fixture
def sglang_config_with_nccl_port(sglang_config_with_dist_ports):
    """Reserve the worker's rendezvous port until teardown."""
    config = sglang_config_with_dist_ports
    if config.name not in _NCCL_PORT_CONFIGS:
        yield config
        return

    with reserved_ports(1, DynamoPortRange.NCCL.value) as ports:
        yield dataclasses.replace(
            config,
            script_args=[*(config.script_args or []), "--nccl-port", str(ports[0])],
        )


@pytest.mark.e2e
@pytest.mark.sglang
# Allocate 4 system ports: disaggregated_router runs 4 workers, while the
# two-GPU DP-attention config uses ports 1/2 for metrics and 3/4 for NCCL.
@pytest.mark.parametrize("num_system_ports", [4], indirect=True)
def test_sglang_deployment(
    sglang_config_with_nccl_port,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    num_system_ports,
    predownload_models,
    image_server,
):
    """Test SGLang deployment scenarios using common helpers"""
    assert (
        num_system_ports >= 2
    ), "serve tests require at least SYSTEM_PORT1 + SYSTEM_PORT2"
    config = dataclasses.replace(
        sglang_config_with_nccl_port,
        frontend_port=dynamo_dynamic_ports.frontend_port,
    )
    run_serve_deployment(config, request, ports=dynamo_dynamic_ports)


# ── LoRA Tests ──────────────────────────────────────────────────────────────

lora_dir = os.path.join(sglang_dir, "launch/lora")


@pytest.mark.sglang
@pytest.mark.core
@pytest.mark.e2e
@pytest.mark.gpu_1
@pytest.mark.model("Qwen/Qwen3-0.6B")
@pytest.mark.model(DEFAULT_LORA_REPO)
@pytest.mark.profiled_vram_gib(4.7)
@pytest.mark.requested_sglang_kv_tokens(2848)
@pytest.mark.timeout(240)  # 3x ~79s (sglang gpu_1 log)
@pytest.mark.pre_merge
def test_sglang_lora_aggregated(
    request,
    runtime_services_dynamic_ports,
    predownload_models,
    minio_lora_service,
    dynamo_dynamic_ports,
):
    """
    Test LoRA inference with aggregated SGLang deployment.

    This test:
    1. Uses MinIO fixture to provide S3-compatible storage with uploaded LoRA
    2. Starts SGLang with LoRA support enabled
    3. Loads the LoRA adapter via system API
    4. Runs inference with the LoRA model
    """
    minio_config: MinioLoraConfig = minio_lora_service

    lora_payload = lora_chat_payload(
        lora_name=minio_config.lora_name,
        s3_uri=minio_config.get_s3_uri(),
        system_port=DefaultPort.SYSTEM1.value,
        repeat_count=2,
    )

    config = SGLangConfig(
        name="test_sglang_lora_aggregated",
        directory=sglang_dir,
        script_name="lora/agg_lora.sh",
        marks=[],
        model="Qwen/Qwen3-0.6B",
        timeout=158,
        env=minio_config.get_env_vars(),
        request_payloads=[lora_payload],
    )

    config = dataclasses.replace(
        config, frontend_port=dynamo_dynamic_ports.frontend_port
    )
    run_serve_deployment(
        config,
        request,
        ports=dynamo_dynamic_ports,
        extra_env=minio_config.get_env_vars(),
    )
