# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo TRT-LLM backend configuration ArgGroup."""

import argparse
from typing import Optional

# trtllm >= 1.3.0rc21 removed BuildConfig; its fields moved to BaseLlmArgs
# Remove this try-except once we bump trtllm version to >= 1.3.0rc21
try:
    from tensorrt_llm.llmapi import BuildConfig
except ImportError:
    from tensorrt_llm.llmapi.llm_args import BaseLlmArgs as BuildConfig

from dynamo.common.configuration.arg_group import ArgGroup
from dynamo.common.configuration.config_base import ConfigBase
from dynamo.common.configuration.groups.frontend_decoding_args import (
    add_frontend_decoding_arg,
)
from dynamo.common.configuration.utils import add_argument, add_negatable_bool_argument

from . import __version__
from .constants import DisaggregationMode, Modality

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CANONICAL_AGGREGATED_MODE = "agg"
PREFILL_DECODE_DISAGGREGATION_MODE = "pd"


class DynamoTrtllmArgGroup(ArgGroup):
    """TensorRT-LLM-specific Dynamo wrapper configuration."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--version",
            action="version",
            version=f"Dynamo Backend TRTLLM {__version__}",
        )
        g = parser.add_argument_group("Dynamo TRT-LLM Options")

        add_argument(
            g,
            flag_name="--model",
            env_var="DYN_TRTLLM_MODEL",
            default=DEFAULT_MODEL,
            obsolete_flag="--model-path",
            help=("Path to disk model or HuggingFace model identifier to load. "),
        )
        add_argument(
            g,
            flag_name="--served-model-name",
            env_var="DYN_TRTLLM_SERVED_MODEL_NAME",
            default=None,
            help="Name to serve the model under. Defaults to deriving it from model path.",
        )
        add_argument(
            g,
            flag_name="--tensor-parallel-size",
            env_var="DYN_TRTLLM_TENSOR_PARALLEL_SIZE",
            default=1,
            arg_type=int,
            help="Tensor parallelism size.",
        )
        add_argument(
            g,
            flag_name="--pipeline-parallel-size",
            env_var="DYN_TRTLLM_PIPELINE_PARALLEL_SIZE",
            default=1,
            arg_type=int,
            help="Pipeline parallelism size.",
        )
        add_argument(
            g,
            flag_name="--expert-parallel-size",
            env_var="DYN_TRTLLM_EXPERT_PARALLEL_SIZE",
            default=None,
            arg_type=int,
            help="Expert parallelism size.",
        )
        add_negatable_bool_argument(
            g,
            flag_name="--enable-attention-dp",
            env_var="DYN_TRTLLM_ENABLE_ATTENTION_DP",
            default=False,
            help="Enable attention data parallelism. When enabled, attention_dp_size equals tensor_parallel_size.",
        )
        add_negatable_bool_argument(
            g,
            flag_name="--conversation-affinity",
            env_var="DYN_ENGINE_CONV_AFFINITY",
            default=False,
            help="Force TensorRT-LLM conversation-affinity ADP routing regardless of engine "
            "config detection. Initial DP-rank placement is controlled by "
            "--conversation-affinity-dp-rank-source.",
        )
        add_argument(
            g,
            flag_name="--conversation-affinity-dp-rank-source",
            env_var="DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE",
            default="engine",
            choices=["engine", "dynamo"],
            help="Select initial attention-DP placement while conversation affinity is enabled. "
            "'engine' lets TensorRT-LLM load-balance the first request; 'dynamo' forwards the "
            "Dynamo router's selected rank and requires a TensorRT-LLM build containing "
            "NVIDIA/TensorRT-LLM#16815 or equivalent.",
        )
        add_argument(
            g,
            flag_name="--kv-block-size",
            env_var="DYN_TRTLLM_KV_BLOCK_SIZE",
            default=32,
            arg_type=int,
            help="Size of a KV cache block.",
        )
        add_argument(
            g,
            flag_name="--gpus-per-node",
            env_var="DYN_TRTLLM_GPUS_PER_NODE",
            default=None,
            arg_type=int,
            help="Number of GPUs per node. If not provided, inferred from the environment.",
        )
        add_argument(
            g,
            flag_name="--max-batch-size",
            env_var="DYN_TRTLLM_MAX_BATCH_SIZE",
            default=BuildConfig.model_fields["max_batch_size"].default,
            arg_type=int,
            help="Maximum number of requests that the engine can schedule.",
        )
        add_argument(
            g,
            flag_name="--max-num-tokens",
            env_var="DYN_TRTLLM_MAX_NUM_TOKENS",
            default=BuildConfig.model_fields["max_num_tokens"].default,
            arg_type=int,
            help="Maximum number of batched input tokens after padding is removed in each batch.",
        )
        add_argument(
            g,
            flag_name="--max-seq-len",
            env_var="DYN_TRTLLM_MAX_SEQ_LEN",
            default=BuildConfig.model_fields["max_seq_len"].default,
            arg_type=int,
            help="Maximum total length of one request, including prompt and outputs. If unspecified, the value is deduced from the model config.",
        )
        add_argument(
            g,
            flag_name="--max-beam-width",
            env_var="DYN_TRTLLM_MAX_BEAM_WIDTH",
            default=BuildConfig.model_fields["max_beam_width"].default,
            arg_type=int,
            help="Maximum number of beams for beam search decoding.",
        )
        add_argument(
            g,
            flag_name="--free-gpu-memory-fraction",
            env_var="DYN_TRTLLM_FREE_GPU_MEMORY_FRACTION",
            default=0.9,
            arg_type=float,
            help="Free GPU memory fraction reserved for KV Cache,  after model weights and buffers are allocated.",
        )
        add_argument(
            g,
            flag_name="--extra-engine-args",
            env_var="DYN_TRTLLM_EXTRA_ENGINE_ARGS",
            default="",
            help="Path to a YAML file containing additional keyword arguments to pass to the TRTLLM engine.",
        )
        add_argument(
            g,
            flag_name="--override-engine-args",
            env_var="DYN_TRTLLM_OVERRIDE_ENGINE_ARGS",
            default="",
            help="JSON object string to override specific engine arguments from the flags and the YAML file. "
            'Example: \'{"tensor_parallel_size": 2, "kv_cache_config": {"enable_block_reuse": false}}\'',
        )
        add_negatable_bool_argument(
            g,
            flag_name="--publish-kv-events",
            env_var="DYN_TRTLLM_PUBLISH_KV_EVENTS",
            default=False,
            help=(
                "Publish KV cache events to the KV router. This does not enable "
                "TensorRT-LLM iteration statistics: use --publish-metrics for "
                "Prometheus metrics, and --fpm-trace or DYN_FORWARDPASS_METRIC_PORT "
                "for the Planner's forward-pass metrics."
            ),
            dest="publish_kv_events",
        )
        add_negatable_bool_argument(
            g,
            flag_name="--publish-metrics",
            env_var="DYN_TRTLLM_PUBLISH_METRICS",
            default=False,
            help=(
                "Expose TensorRT-LLM iteration metrics on this worker's "
                "Prometheus endpoint, and publish the Planner's forward-pass "
                "metrics, which read the same iteration statistics. This does "
                "not publish KV cache events; use --publish-kv-events for that. "
                "Per-request metrics need --publish-per-request-metrics as well."
            ),
            dest="publish_metrics",
        )
        add_negatable_bool_argument(
            g,
            flag_name="--publish-per-request-metrics",
            env_var="DYN_TRTLLM_PUBLISH_PER_REQUEST_METRICS",
            default=False,
            help=(
                "With --publish-metrics, also collect TensorRT-LLM per-request "
                "performance metrics (SamplingParams.return_perf_metrics) and "
                "publish the per-request latency, token and KV-transfer metrics "
                "built from them. Collecting them costs serving throughput, "
                "most with long prompts."
            ),
            dest="publish_per_request_metrics",
        )
        add_argument(
            g,
            flag_name="--load-format",
            env_var="DYN_TRTLLM_LOAD_FORMAT",
            default="auto",
            help="Model weight loading format passed to TensorRT-LLM (e.g. 'auto', 'gms').",
        )
        add_argument(
            g,
            flag_name="--model-loader-extra-config",
            env_var="DYN_TRTLLM_MODEL_LOADER_EXTRA_CONFIG",
            default="",
            help=(
                "JSON object passed as extra config to the model loader "
                "(e.g. '{\"gms_read_only\": true}')."
            ),
        )
        add_argument(
            g,
            flag_name="--disaggregation-mode",
            env_var="DYN_TRTLLM_DISAGGREGATION_MODE",
            default=CANONICAL_AGGREGATED_MODE,
            choices=[
                CANONICAL_AGGREGATED_MODE,
                PREFILL_DECODE_DISAGGREGATION_MODE,
                *[
                    mode.value
                    for mode in DisaggregationMode
                    if mode != DisaggregationMode.AGGREGATED
                ],
            ],
            help=(
                "Worker disaggregation mode. Use 'agg' for aggregated serving, "
                "'pd' for a combined prefill+decode worker, 'prefill', "
                "'decode', or 'encode'."
            ),
        )
        add_negatable_bool_argument(
            g,
            flag_name="--enable-multimodal",
            env_var="DYN_TRTLLM_ENABLE_MULTIMODAL",
            default=False,
            help="Enable multimodal LLM request processing.",
        )
        add_argument(
            g,
            flag_name="--modality",
            env_var="DYN_TRTLLM_MODALITY",
            default=Modality.TEXT.value,
            choices=[m.value for m in Modality],
            help=(
                "Modality to use for the model. For multimodal LLM serving, "
                "prefer --enable-multimodal; diffusion modalities remain here."
            ),
        )
        add_argument(
            g,
            flag_name="--encode-endpoint",
            env_var="DYN_TRTLLM_ENCODE_ENDPOINT",
            default="",
            help="Endpoint (in 'dyn://namespace.component.endpoint' format) for the encode worker.",
        )
        add_argument(
            g,
            flag_name="--allowed-local-media-path",
            env_var="DYN_TRTLLM_ALLOWED_LOCAL_MEDIA_PATH",
            default="",
            help="Path to a directory that is allowed to be accessed by the model.",
        )
        add_argument(
            g,
            flag_name="--max-file-size-mb",
            env_var="DYN_TRTLLM_MAX_FILE_SIZE_MB",
            default=50,
            arg_type=int,
            help="Maximum size of downloadable embedding files/Image URLs.",
        )
        add_frontend_decoding_arg(g, env_prefix="TRTLLM")

        # --- Guided Decoding ---
        add_argument(
            g,
            flag_name="--guided-decoding-backend",
            env_var="DYN_TRTLLM_GUIDED_DECODING_BACKEND",
            default=None,
            choices=["xgrammar", "llguidance"],
            help="Backend to use for guided decoding (structured output). "
            "Options: xgrammar, llguidance.",
        )

        # --- Diffusion Options ---
        self._add_diffusion_arguments(parser)
        self._add_diffusion_request_arguments(parser)

    def _add_diffusion_arguments(self, parser: argparse.ArgumentParser) -> None:
        diffusion_group = parser.add_argument_group(
            "Diffusion Options [Experimental]",
            "Generic options for diffusion pipeline",
        )
        add_argument(
            diffusion_group,
            flag_name="--quant-algo",
            env_var="DYN_TRTLLM_QUANT_ALGO",
            default=None,
            choices=[
                "FP8",
                "FP8_BLOCK_SCALES",
                "NVFP4",
                "W4A16_AWQ",
                "W4A8_AWQ",
                "W8A8_SQ_PER_CHANNEL",
            ],
            help="Quantization algorithm for diffusion models. BF16 weights are quantized on-the-fly during loading.",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--quant-dynamic",
            env_var="DYN_TRTLLM_QUANT_DYNAMIC",
            default=True,
            help="Enable dynamic weight quantization (quantize BF16 weights on-the-fly during loading).",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--enable-teacache",
            env_var="DYN_TRTLLM_ENABLE_TEACACHE",
            default=False,
            help="Enable TeaCache optimization for faster generation.",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--teacache-use-ret-steps",
            env_var="DYN_TRTLLM_TEACACHE_USE_RET_STEPS",
            default=True,
            help="Use retention steps for TeaCache.",
        )
        add_argument(
            diffusion_group,
            flag_name="--teacache-thresh",
            env_var="DYN_TRTLLM_TEACACHE_THRESH",
            default=0.2,
            arg_type=float,
            help="TeaCache threshold.",
        )
        add_argument(
            diffusion_group,
            flag_name="--torch-dtype",
            env_var="DYN_TRTLLM_TORCH_DTYPE",
            default="bfloat16",
            choices=["bfloat16", "float16", "float32"],
            help="Torch dtype for model loading. bfloat16 recommended for Ampere+ GPUs.",
        )
        add_argument(
            diffusion_group,
            flag_name="--revision",
            env_var="DYN_TRTLLM_REVISION",
            default=None,
            help="HuggingFace Hub revision (branch, tag, or commit SHA) for model download.",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--disable-torch-compile",
            env_var="DYN_TRTLLM_DISABLE_TORCH_COMPILE",
            default=False,
            help="Disable torch.compile optimization.",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--enable-fullgraph",
            env_var="DYN_TRTLLM_ENABLE_FULLGRAPH",
            default=False,
            help="Enable torch.compile fullgraph mode (stricter but potentially faster).",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--enable-cuda-graph",
            env_var="DYN_TRTLLM_ENABLE_CUDA_GRAPH",
            default=False,
            help="Enable CUDA graph capture for transformer forward passes. Mutually exclusive with torch.compile.",
        )
        add_argument(
            diffusion_group,
            flag_name="--attn-backend",
            env_var="DYN_TRTLLM_ATTN_BACKEND",
            default="VANILLA",
            choices=["VANILLA", "TRTLLM"],
            help="Attention backend for diffusion models. VANILLA = PyTorch SDPA, TRTLLM = TensorRT-LLM kernels.",
        )
        add_argument(
            diffusion_group,
            flag_name="--dit-ulysses-size",
            env_var="DYN_TRTLLM_DIT_ULYSSES_SIZE",
            default=1,
            arg_type=int,
            help="Ulysses parallel size for DiT.",
        )
        add_argument(
            diffusion_group,
            flag_name="--dit-ring-size",
            env_var="DYN_TRTLLM_DIT_RING_SIZE",
            default=1,
            arg_type=int,
            help="Ring parallel size for DiT.",
        )
        add_argument(
            diffusion_group,
            flag_name="--dit-cfg-size",
            env_var="DYN_TRTLLM_DIT_CFG_SIZE",
            default=1,
            arg_type=int,
            help="CFG parallel size for DiT.",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--enable-layerwise-nvtx-marker",
            env_var="DYN_TRTLLM_ENABLE_LAYERWISE_NVTX_MARKER",
            default=False,
            help="Enable per-layer NVTX markers for profiling with Nsight Systems.",
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--skip-warmup",
            env_var="DYN_TRTLLM_SKIP_WARMUP",
            default=False,
            help="Skip warmup inference during initialization.",
        )
        add_argument(
            diffusion_group,
            flag_name="--visual-gen-args",
            env_var="DYN_TRTLLM_VISUAL_GEN_ARGS",
            default=None,
            help=(
                "video_diffusion only: YAML file of VisualGen settings, in the format of "
                "trtllm-serve's --visual_gen_args. VisualGen is then configured from this "
                "file, and requests take trtllm-serve's request fields, defaults and "
                "checks. The other diffusion engine and request default flags are ignored."
            ),
        )
        add_argument(
            diffusion_group,
            flag_name="--trtllm-url",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_URL",
            default=None,
            help=(
                "video_diffusion only: run as a video sidecar. The worker loads no model: it "
                "sends each request to the trtllm-serve at this URL (its /v1/videos API) and "
                "registers the model once that trtllm-serve answers /health."
            ),
        )
        add_argument(
            diffusion_group,
            flag_name="--trtllm-media-dir",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_MEDIA_DIR",
            default=None,
            help=(
                "Video sidecar: trtllm-serve's media store (its TRTLLM_MEDIA_STORAGE_PATH), as "
                "this host sees it. The sidecar then reads clips from it instead of over HTTP, "
                "and hands them over by path for response_format url."
            ),
        )
        add_argument(
            diffusion_group,
            flag_name="--sidecar-poll-ms",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_POLL_MS",
            default=5,
            arg_type=int,
            help="Video sidecar: interval between status reads of a job while trtllm-serve "
            "encodes its clip, in milliseconds.",
        )
        add_argument(
            diffusion_group,
            flag_name="--sidecar-slow-poll-ms",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_SLOW_POLL_MS",
            default=50,
            arg_type=int,
            help="Video sidecar: interval between status reads of a job before its encode "
            "starts, in milliseconds.",
        )
        add_argument(
            diffusion_group,
            flag_name="--sidecar-status-wait-ms",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_STATUS_WAIT_MS",
            default=0,
            arg_type=int,
            help=(
                "Video sidecar: ask trtllm-serve to hold each status read until the job ends, "
                "for up to this many milliseconds (GET /v1/videos/{id}?wait_ms=N). 0 polls. A "
                "trtllm-serve that does not hold status reads is polled."
            ),
        )
        add_negatable_bool_argument(
            diffusion_group,
            flag_name="--sidecar-watch",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_WATCH",
            default=False,
            help=(
                "Video sidecar (Linux): end the wait for a job when its clip gets its final "
                "name in --trtllm-media-dir, seen with inotify. Needs a trtllm-serve that gives "
                "a clip its final name only when it is complete (TensorRT-LLM 1.4.0rc8 and later)."
            ),
        )
        add_argument(
            diffusion_group,
            flag_name="--sidecar-ready-timeout-s",
            env_var="DYN_TRTLLM_VIDEO_SIDECAR_READY_TIMEOUT_S",
            default=3600.0,
            arg_type=float,
            help="Video sidecar: how long to wait for trtllm-serve to answer /health before "
            "the worker gives up, in seconds.",
        )

    def _add_diffusion_request_arguments(self, parser: argparse.ArgumentParser) -> None:
        # Check TRT-LLM's public VisualGenParams for the list of fields. Note that
        # we only add the fields that can be set in request, otherwise we use
        # TRT-LLM's default values by not setting them at all.
        diffusion_request_group = parser.add_argument_group(
            "Diffusion Request Options [Experimental]",
            "Options to set default values for video/image generation requests",
        )
        add_argument(
            diffusion_request_group,
            flag_name="--default-height",
            env_var="DYN_TRTLLM_DEFAULT_HEIGHT",
            default=480,
            arg_type=int,
            help="Default video/image height in pixels.",
        )
        add_argument(
            diffusion_request_group,
            flag_name="--default-width",
            env_var="DYN_TRTLLM_DEFAULT_WIDTH",
            default=832,
            arg_type=int,
            help="Default video/image width in pixels.",
        )
        add_argument(
            diffusion_request_group,
            flag_name="--default-num-inference-steps",
            env_var="DYN_TRTLLM_DEFAULT_NUM_INFERENCE_STEPS",
            default=50,
            arg_type=int,
            help="Default number of inference steps.",
        )
        add_argument(
            diffusion_request_group,
            flag_name="--default-guidance-scale",
            env_var="DYN_TRTLLM_DEFAULT_GUIDANCE_SCALE",
            default=5.0,
            arg_type=float,
            help="Default CFG guidance scale.",
        )
        # Video specific args
        add_argument(
            diffusion_request_group,
            flag_name="--default-num-frames",
            env_var="DYN_TRTLLM_DEFAULT_NUM_FRAMES",
            default=81,
            arg_type=int,
            help="Default number of frames for video generation.",
        )
        # Image specific args
        add_argument(
            diffusion_request_group,
            flag_name="--default-num-images-per-prompt",
            env_var="DYN_TRTLLM_DEFAULT_NUM_IMAGES_PER_PROMPT",
            default=1,
            arg_type=int,
            help="Default number of images per prompt for image generation.",
        )


class DynamoTrtllmConfig(ConfigBase):
    """Configuration for Dynamo TRT-LLM backend-specific options."""

    model: str
    served_model_name: Optional[str] = None

    tensor_parallel_size: int
    pipeline_parallel_size: int
    expert_parallel_size: Optional[int]
    enable_attention_dp: bool
    conversation_affinity: bool
    conversation_affinity_dp_rank_source: str
    kv_block_size: int
    gpus_per_node: Optional[int] = None
    max_batch_size: int
    max_num_tokens: int
    max_seq_len: int
    max_beam_width: int
    free_gpu_memory_fraction: float
    extra_engine_args: str
    override_engine_args: str
    publish_kv_events: bool
    publish_metrics: bool
    publish_per_request_metrics: bool
    load_format: str
    model_loader_extra_config: str
    guided_decoding_backend: Optional[str] = None

    disaggregation_mode: DisaggregationMode
    enable_multimodal: bool
    modality: Modality
    encode_endpoint: str
    allowed_local_media_path: str
    max_file_size_mb: int
    frontend_decoding: bool

    default_height: int
    default_width: int
    default_num_frames: int
    default_num_images_per_prompt: int
    default_num_inference_steps: int
    default_guidance_scale: float
    torch_dtype: str
    revision: Optional[str] = None
    enable_teacache: bool
    teacache_use_ret_steps: bool
    teacache_thresh: float
    attn_backend: str
    quant_algo: Optional[str]
    quant_dynamic: bool
    disable_torch_compile: bool
    enable_fullgraph: bool
    enable_cuda_graph: bool
    enable_layerwise_nvtx_marker: bool
    skip_warmup: bool
    visual_gen_args: Optional[str] = None
    trtllm_url: Optional[str] = None
    trtllm_media_dir: Optional[str] = None
    sidecar_poll_ms: int = 5
    sidecar_slow_poll_ms: int = 50
    sidecar_status_wait_ms: int = 0
    sidecar_watch: bool = False
    sidecar_ready_timeout_s: float = 3600.0
    dit_ulysses_size: int
    dit_ring_size: int
    dit_cfg_size: int

    def validate(self) -> None:
        if isinstance(self.disaggregation_mode, str):
            if self.disaggregation_mode == DisaggregationMode.AGGREGATED.value:
                raise ValueError(
                    "--disaggregation-mode=prefill_and_decode is no longer supported; "
                    "use --disaggregation-mode=agg for aggregated serving or "
                    "--disaggregation-mode=pd for a combined prefill+decode worker."
                )
            if self.disaggregation_mode in {
                CANONICAL_AGGREGATED_MODE,
                PREFILL_DECODE_DISAGGREGATION_MODE,
            }:
                self.disaggregation_mode = DisaggregationMode.AGGREGATED
            else:
                self.disaggregation_mode = DisaggregationMode(self.disaggregation_mode)
        if isinstance(self.modality, str):
            self.modality = Modality(self.modality)
        if self.enable_multimodal:
            if Modality.is_diffusion(self.modality):
                raise ValueError(
                    "--enable-multimodal cannot be combined with "
                    f"--modality {self.modality.value}. Use --modality only for "
                    "diffusion models."
                )
            self.modality = Modality.MULTIMODAL
        elif self.modality == Modality.MULTIMODAL:
            self.enable_multimodal = True
        if not self.served_model_name:
            self.served_model_name = None
        if self.publish_per_request_metrics and not self.publish_metrics:
            raise ValueError(
                "--publish-per-request-metrics requires --publish-metrics, which "
                "exposes the Prometheus endpoint they are published on."
            )
        if not self.visual_gen_args:
            self.visual_gen_args = None
        elif self.modality != Modality.VIDEO_DIFFUSION:
            raise ValueError(
                "--visual-gen-args requires --modality video_diffusion: only the "
                "video worker takes trtllm-serve's request path."
            )
        self.trtllm_url = self.trtllm_url or None
        self.trtllm_media_dir = self.trtllm_media_dir or None
        if self.trtllm_url:
            if self.modality != Modality.VIDEO_DIFFUSION:
                raise ValueError(
                    "--trtllm-url requires --modality video_diffusion: only video "
                    "generation has a sidecar for trtllm-serve's HTTP API."
                )
            if self.visual_gen_args:
                raise ValueError(
                    "--visual-gen-args configures VisualGen in this worker; with "
                    "--trtllm-url, trtllm-serve takes its own --visual_gen_args."
                )
            if self.sidecar_watch and not self.trtllm_media_dir:
                raise ValueError("--sidecar-watch needs --trtllm-media-dir.")
            if min(self.sidecar_poll_ms, self.sidecar_slow_poll_ms) < 1:
                raise ValueError(
                    "--sidecar-poll-ms and --sidecar-slow-poll-ms must be at least 1."
                )
            if self.sidecar_status_wait_ms < 0:
                raise ValueError("--sidecar-status-wait-ms must not be negative.")
