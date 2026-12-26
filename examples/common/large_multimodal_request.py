# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = ["Pillow"]
# ///
"""Send a ~74 MiB chat request to a local Qwen3-VL frontend.

Run with uv run examples/common/large_multimodal_request.py.
Use --images 1 for a smaller control request.
"""

import argparse
import base64
import io
import json
import urllib.error
import urllib.request

from PIL import Image

COLORS = ("red", "blue", "green", "yellow", "purple", "orange")


def image_part(color: str) -> dict:
    # Avoid PNG compression so the inline images exercise the transport limits.
    data = io.BytesIO()
    with Image.new("RGB", (1792, 1792), color) as image:
        image.save(data, format="PNG", compress_level=0)
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
    parser.add_argument("--images", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()

    content = [image_part(color) for color in COLORS[: args.images]]
    content.append({"type": "text", "text": "List the image colors in order."})
    body = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1024,
        }
    ).encode()
    print(
        f"{args.images} images, {len(body)} bytes ({len(body) / 2**20:.2f} MiB)",
        flush=True,
    )
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"HTTP {error.code}: {error.read(1024).decode(errors='replace')}"
        ) from error
    print(result["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
