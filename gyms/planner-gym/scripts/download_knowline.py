#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download the pinned KnowLine weights and the model author's serving code."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL = "PelaAI/KnowLine-31B-Gen1"
REVISION = "7d21f7832d0db289f533cd0c22b2cc604cd925d5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=args.directory,
        max_workers=4,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.model",
            "*.py",
            "*.sh",
            "*.jinja",
            "*.txt",
            "LICENSE*",
        ],
    )
    # The server's code and the temperatures it is started with decide its
    # answers; knowline_campaign.py refuses a snapshot that differs from these.
    serving_inputs = [
        *args.directory.glob("*.py"),
        args.directory / "temperatures.json",
    ]
    record = {
        "model": MODEL,
        "revision": REVISION,
        "serving_source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in serving_inputs
        },
    }
    (args.directory / "model-manifest.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
