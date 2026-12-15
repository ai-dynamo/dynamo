# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import importlib
import json
from pathlib import Path


def glm5next_image_skip_reason() -> str | None:
    module_name = "vllm.models.glm5next.common.multimodal"
    try:
        processor = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and (
            module_name == exc.name or module_name.startswith(f"{exc.name}.")
        ):
            return "the vLLM GLM-5-Next processor is not installed"
        raise
    if hasattr(processor, "Glm5NextProfilingProcessor"):
        return "GLM-5-Next images on the in-process vLLM worker need #20338"
    return None


def check_glm5next_image_support(
    model: str, *, revision: str | None = None, token: bool | str | None = None
) -> None:
    if model.startswith("ngc://"):
        model_fetch = importlib.import_module("dynamo.common.model_fetch")
        model = asyncio.run(model_fetch.fetch_model(model, ignore_weights=True))
    if Path(model).is_dir():
        config_path = Path(model) / "config.json"
    elif model.casefold() == "zai-org/glm-5.3-flash" and revision is None:
        config_path = None
    else:
        config_path = Path(
            importlib.import_module("huggingface_hub").hf_hub_download(
                repo_id=model, filename="config.json", revision=revision, token=token
            )
        )
    if config_path is not None:
        config = json.loads(config_path.read_text())
        if config.get("model_type") != "glm5_next" and (
            "Glm5NextForConditionalGeneration"
            not in (config.get("architectures") or [])
        ):
            return
    reason = glm5next_image_skip_reason()
    if reason:
        raise SystemExit(
            "GLM-5.3-Flash images are not supported by the in-process Dynamo "
            f"vLLM worker with this build: {reason}. Use a build with Python "
            "image processing or a different multimodal model."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--hf-token", nargs="?", const=True)
    args, _ = parser.parse_known_args()
    check_glm5next_image_support(
        args.model, revision=args.revision, token=args.hf_token
    )
