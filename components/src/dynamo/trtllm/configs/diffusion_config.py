# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for diffusion model workers.

This module defines the DiffusionConfig dataclass used for configuring
video and image diffusion workers.

Fields map to TensorRT-LLM's VisualGenArgs sub-configs:
- TorchCompileConfig: torch_compile, fullgraph
- CudaGraphConfig: CUDA graph capture
- AttentionConfig: attention backend (VANILLA, TRTLLM)
- ParallelConfig: CFG/Ulysses/ring parallelism dimensions
- TeaCacheConfig: caching optimization
- QuantConfig: quantization algorithm and dynamic flags
"""

import dataclasses
from dataclasses import dataclass
from typing import Any, Optional

from dynamo.common.utils.namespace import get_worker_namespace

DYN_NAMESPACE = get_worker_namespace()

# Default model paths
DEFAULT_VIDEO_MODEL_PATH = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


@dataclass
class DiffusionConfig:
    """Configuration for diffusion model workers (video/image generation).

    This configuration is used by DiffusionEngine and diffusion handlers.
    It can be populated from command-line arguments in backend_args.py.
    """

    # Dynamo runtime config
    namespace: str = DYN_NAMESPACE
    component: str = "diffusion"
    endpoint: str = "generate"
    discovery_backend: str = "etcd"
    request_plane: str = "tcp"
    event_plane: Optional[str] = None

    # Model config
    model_path: str = DEFAULT_VIDEO_MODEL_PATH
    served_model_name: Optional[str] = None
    # torch_dtype for model loading. Options: "bfloat16", "float16", "float32"
    # bfloat16 is recommended for Ampere+ GPUs (A100, H100, etc.)
    # float16 can be used on older GPUs (V100, etc.)
    torch_dtype: str = "bfloat16"
    # HuggingFace Hub revision (branch, tag, or commit SHA) for model download.
    revision: Optional[str] = None

    # Media storage
    media_output_fs_url: str = "file:///tmp/dynamo_media"
    media_output_http_url: Optional[str] = None

    # Default generation parameters
    default_height: int = 480
    default_width: int = 832
    # Maximum allowed dimensions to prevent OOM. Can be increased if GPU has sufficient VRAM.
    max_height: int = 4096
    max_width: int = 4096
    default_num_frames: int = 81
    default_num_images_per_prompt: int = 1
    default_fps: int = 24  # Used for both frame count calculation and video encoding
    default_seconds: int = 4  # Default video duration when only fps is specified
    default_num_inference_steps: int = 50
    default_guidance_scale: float = 5.0

    # ── Pipeline optimization config (maps to PipelineConfig) ──
    disable_torch_compile: bool = False
    # Enable torch.compile fullgraph mode (stricter but potentially faster)
    enable_fullgraph: bool = False
    # CUDA graph capture for transformer forward passes
    # (mutually exclusive with torch.compile — torch.compile takes priority)
    enable_cuda_graph: bool = False
    # Enable per-layer NVTX markers for profiling
    enable_layerwise_nvtx_marker: bool = False
    # Skip warmup inference during initialization (default: run warmup)
    skip_warmup: bool = False

    # ── Attention config (maps to AttentionConfig) ──
    # Attention backend: "VANILLA" (PyTorch SDPA) or "TRTLLM"
    attn_backend: str = "VANILLA"

    # ── Quantization config (maps to VisualGenArgs.quant_config) ──
    # Quantization algorithm. Options:
    #   None (no quantization), "FP8", "FP8_BLOCK_SCALES", "NVFP4",
    #   "W4A16_AWQ", "W4A8_AWQ", "W8A8_SQ_PER_CHANNEL"
    quant_algo: Optional[str] = None
    # Enable dynamic weight quantization (quantize BF16 weights on-the-fly during loading)
    quant_dynamic: bool = True

    # ── TeaCache optimization config (maps to TeaCacheConfig) ──
    enable_teacache: bool = False
    teacache_use_ret_steps: bool = True
    teacache_thresh: float = 0.2

    # ── Parallelism config (maps to ParallelConfig) ──
    dit_ulysses_size: int = 1
    dit_ring_size: int = 1
    dit_cfg_size: int = 1

    # trtllm-serve's --visual_gen_args file. When set, VisualGen is configured
    # from it and video requests take trtllm-serve's request path.
    visual_gen_args: Optional[str] = None

    # Video sidecar: the trtllm-serve that runs VisualGen, and how it is followed.
    trtllm_url: Optional[str] = None
    trtllm_media_dir: Optional[str] = None
    sidecar_poll_ms: int = 5
    sidecar_slow_poll_ms: int = 50
    sidecar_status_wait_ms: int = 0
    sidecar_watch: bool = False
    sidecar_ready_timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        # The image request model bounds `n` to 1..10 (OpenAI's documented
        # range). The default used when a request omits `n` obeys the same rule.
        if not 1 <= self.default_num_images_per_prompt <= 10:
            raise ValueError(
                "default_num_images_per_prompt must be in [1, 10], got "
                f"{self.default_num_images_per_prompt}"
            )

    @classmethod
    def from_config(cls, config: Any) -> "DiffusionConfig":
        """Build a DiffusionConfig from a worker Config, mapping matching field names automatically.

        Special cases:
          - model_path  ← config.model  (field name differs)
          - max_height, max_width, default_fps, default_seconds use DiffusionConfig defaults
            (they are not exposed as CLI args in Config)
        """
        field_names = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: getattr(config, k) for k in field_names if hasattr(config, k)}
        kwargs["model_path"] = config.model
        return cls(**kwargs)

    def __str__(self) -> str:
        return (
            f"DiffusionConfig("
            f"namespace={self.namespace}, "
            f"component={self.component}, "
            f"endpoint={self.endpoint}, "
            f"model_path={self.model_path}, "
            f"served_model_name={self.served_model_name}, "
            f"media_output_fs_url={self.media_output_fs_url}, "
            f"default_height={self.default_height}, "
            f"default_width={self.default_width}, "
            f"default_num_frames={self.default_num_frames}, "
            f"default_num_images_per_prompt={self.default_num_images_per_prompt}, "
            f"default_num_inference_steps={self.default_num_inference_steps}, "
            f"enable_teacache={self.enable_teacache}, "
            f"attn_backend={self.attn_backend}, "
            f"quant_algo={self.quant_algo}, "
            f"enable_cuda_graph={self.enable_cuda_graph}, "
            f"skip_warmup={self.skip_warmup}, "
            f"dit_cfg_size={self.dit_cfg_size}, "
            f"dit_ulysses_size={self.dit_ulysses_size}, "
            f"dit_ring_size={self.dit_ring_size}, "
            f"visual_gen_args={self.visual_gen_args}, "
            f"trtllm_url={self.trtllm_url})"
        )
