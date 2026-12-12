# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the targeted compliance patch preserves the approved PR4 runtime."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

SGLANG_REVISION = "48177212585eeaabca4db7e434c00a9c8a7ae604"
SITE = Path("/opt/sglang/lib/python3.12/site-packages")
CORE = str(SITE / "dynamo/_core.abi3.so")
TML = str(SITE / "tml_renderers/_tml_renderers.abi3.so")
GOLDEN = {
    "amd64": {
        CORE: "4e00e6d904628110c137e0b39a6395fbdb87ac65887f19796149be6cf9830d27",
        TML: "713c04ff380bc279eccf9b3fab114bcbee6ddad2841ea76577d0997f443870a8",
    },
    "arm64": {
        CORE: "06efe4b708845cf07fa287e72859d36c2a76d99ceb8b7396bd64b3c4aca3dc9d",
        TML: "56c303b0bcca9db5973b992152150c6f8f9927ac0cb0997e6d482fedaa066d60",
    },
}
PINS = {
    "ai-dynamo-runtime": "1.8.0.dev20261117",
    "tml-renderers": "0.4.2",
    "aisimulate": "0.13.0.dev202610290000000087",
    "sglang-kernel": "0.4.11",
    "sgl-deep-gemm": "0.2.9",
    "torch": "2.14.1+cu130",
    "jax": "0.4.38",
    "jaxlib": "0.4.38",
}
PROTECTED_NATIVE = (
    "ai-dynamo-runtime",
    "tml-renderers",
    "aisimulate",
    "sglang-kernel",
    "sgl-deep-gemm",
)
REMOVED = {"termplotlib", "sglang-router", "easydict", "pulp"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_identity(state: dict) -> None:
    require(state["python"] == [3, 12], "the approved runtime requires Python 3.12")
    require(
        state["prefix"] == "/opt/sglang",
        "verification must use the SGLang Python environment",
    )
    require(state["sglang"] == SGLANG_REVISION, "SGLang revision changed")
    require(state["arch"] in GOLDEN, "unsupported runtime architecture")
    for name, version in PINS.items():
        require(state["packages"].get(name) == version, f"{name} must remain {version}")
    for path, digest in GOLDEN[state["arch"]].items():
        require(
            state["native"].get(path) == digest,
            f"approved native payload changed: {path}",
        )
    if state["arch"] == "arm64":
        require("curand.h" in state["curand"], "ARM CUDA toolkit lost curand.h")


def snapshot() -> dict:
    packages = {}
    for distribution in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower()
        require(
            name not in packages or packages[name] == distribution.version,
            f"conflicting installed versions of {name}",
        )
        packages[name] = distribution.version
    native = {}
    for name in PROTECTED_NATIVE:
        distribution = metadata.distribution(name)
        for item in distribution.files or ():
            if ".so" in item.name or item.suffix in {".a", ".cubin"}:
                path = Path(distribution.locate_file(item))
                if path.is_file():
                    native[str(path)] = sha256(path)
    native.update({path: sha256(Path(path)) for path in (CORE, TML)})
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(
        platform.machine(), platform.machine()
    )
    curand = {}
    if arch == "arm64":
        for path in Path("/opt/cuda134-home/include").glob("curand*.h"):
            require(
                path.is_symlink(), f"ARM curand header is no longer a symlink: {path}"
            )
            curand[path.name] = {
                "target": str(path.resolve(strict=True)),
                "sha256": sha256(path),
            }
    state = {
        "python": list(sys.version_info[:2]),
        "prefix": sys.prefix,
        "arch": arch,
        "packages": packages,
        "native": native,
        "curand": curand,
        "sglang": Path("/opt/inkling-2-mini/sglang/REVISION").read_text().strip(),
    }
    validate_identity(state)
    return state


def validate_changes(before: dict, after: dict) -> None:
    validate_identity(before)
    validate_identity(after)
    expected = {
        name: version
        for name, version in before["packages"].items()
        if name not in REMOVED
    }
    require(
        after["packages"] == expected,
        "unexpected Python package changes beyond requested removals",
    )
    for key in ("arch", "native", "curand"):
        require(before[key] == after[key], f"protected {key} payload changed")


class AVCodec(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("long_name", ctypes.c_char_p),
        ("type", ctypes.c_int),
        ("id", ctypes.c_int),
    ]


class AVParser(ctypes.Structure):
    _fields_ = [("codec_ids", ctypes.c_int * 7)]


def ffmpeg_surfaces() -> dict[str, set[str]]:
    library = ctypes.CDLL("/usr/local/lib/libavcodec_dynamo.so.63")
    for function in ("av_codec_iterate", "av_parser_iterate"):
        getattr(library, function).argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        getattr(library, function).restype = ctypes.c_void_p
    for function in ("av_codec_is_decoder", "av_codec_is_encoder"):
        getattr(library, function).argtypes = [ctypes.c_void_p]
        getattr(library, function).restype = ctypes.c_int
    library.avcodec_get_name.argtypes = [ctypes.c_int]
    library.avcodec_get_name.restype = ctypes.c_char_p
    surfaces = {"encoders": set(), "decoders": set(), "parsers": set()}
    cursor = ctypes.c_void_p()
    while pointer := library.av_codec_iterate(ctypes.byref(cursor)):
        name = ctypes.cast(pointer, ctypes.POINTER(AVCodec)).contents.name.decode()
        for kind in ("encoder", "decoder"):
            if getattr(library, f"av_codec_is_{kind}")(pointer):
                surfaces[kind + "s"].add(name)
    cursor = ctypes.c_void_p()
    while pointer := library.av_parser_iterate(ctypes.byref(cursor)):
        for codec_id in ctypes.cast(
            pointer, ctypes.POINTER(AVParser)
        ).contents.codec_ids:
            if codec_id:
                surfaces["parsers"].add(library.avcodec_get_name(codec_id).decode())
    return surfaces


def validate_ffmpeg_surfaces(surfaces: dict[str, set[str]]) -> None:
    expected = {
        "encoders": {"libvpx-vp9", "ppm", "rawvideo"},
        "decoders": {"vp8", "vp9", "rawvideo"},
        # MP4 muxing selects AC-3/E-AC-3 metadata parsing, not decoders.
        "parsers": {"ac3", "eac3", "vp8", "vp9"},
    }
    for kind, names in expected.items():
        require(
            surfaces[kind] == names,
            f"unexpected FFmpeg {kind}: {sorted(surfaces[kind])}",
        )


def check_ffmpeg() -> None:
    executable = "/usr/local/bin/ffmpeg"
    version = subprocess.check_output([executable, "-version"], text=True, timeout=30)
    require(version.startswith("ffmpeg version 9.0.2 "), "FFmpeg is not 9.0.2")
    configuration = subprocess.check_output(
        [executable, "-hide_banner", "-buildconf"], text=True, timeout=30
    )
    require(
        "--enable-gpl" not in configuration and "--enable-nonfree" not in configuration,
        "GPL/nonfree FFmpeg configuration",
    )
    validate_ffmpeg_surfaces(ffmpeg_surfaces())
    subprocess.run(
        ["/usr/local/bin/ffprobe", "-version"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    pixels = bytes(16 * 16 * 3) + bytes([255]) * (16 * 16 * 3)
    encoded = subprocess.run(
        [executable]
        + (
            "-v error -f rawvideo -pixel_format rgb24 -video_size 16x16 "
            "-framerate 1 -i pipe:0 -frames:v 2 -c:v libvpx-vp9 -f webm pipe:1"
        ).split(),
        input=pixels,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout
    decoded = subprocess.run(
        [executable]
        + "-v error -i pipe:0 -frames:v 2 -pix_fmt rgb24 -f rawvideo pipe:1".split(),
        input=encoded,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout
    require(
        len(decoded) == len(pixels) and min(decoded) < max(decoded),
        "VP9 roundtrip failed",
    )


def check(before: dict) -> None:
    validate_changes(before, snapshot())
    for name in ("termplotlib", "sglang_router", "easydict", "pulp"):
        require(
            importlib.util.find_spec(name) is None, f"removed import remains: {name}"
        )
    check_ffmpeg()
    code = """import io
import aisimulate, blake3, sglang, sglang.srt.multimodal.cache.digest, soundfile, torch, torchaudio
from PIL import Image
from tml_renderers import chat, tokenizers, v0
import dynamo._core
def require(condition):
    if not condition:
        raise RuntimeError('approved runtime smoke check failed')
require(sglang.__version__ == '0.5.24.dev0+g48177212')
image = Image.new('RGB', (8, 8), (50, 100, 150)); stream = io.BytesIO()
image.save(stream, format='PNG'); stream.seek(0)
require(Image.open(stream).getpixel((0, 0)) == (50, 100, 150))
for fmt in ('WAV', 'FLAC'):
    stream = io.BytesIO(); soundfile.write(stream, [0.0, 0.25] * 80, 16000, format=fmt)
    stream.seek(0); samples, rate = soundfile.read(stream)
    require(len(samples) == 160 and rate == 16000)
require(torchaudio.functional.resample(torch.zeros(1, 160), 16000, 8000).shape == (1, 80))
renderer = v0.Renderer(tokenizers.H200kBaseChatTokenizer())
spans, _ = renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts([{'role': 'user', 'content': 'Hello'}]))
require(spans)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "LD_BIND_NOW": "1"},
        check=True,
        timeout=120,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "check"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "snapshot":
        args.path.write_text(json.dumps(snapshot(), sort_keys=True, indent=2) + "\n")
    else:
        check(json.loads(args.path.read_text()))
    print(f"Inkling 2 Mini runtime {args.command} verified")


if __name__ == "__main__":
    main()
