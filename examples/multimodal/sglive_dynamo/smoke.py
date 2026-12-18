# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the three SGLive endpoints without starting a browser or executing actions."""

import argparse
import base64
import io
import json
import os
from pathlib import Path

import httpx
from PIL import Image, ImageDraw


def screenshot() -> str:
    image = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((240, 150, 400, 210), fill="blue")
    draw.text((320, 180), "Settings", fill="white", anchor="mm", font_size=24)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def transcribe(client: httpx.Client, audio: Path) -> str:
    base = os.getenv("ASR_BASE_URL", "http://127.0.0.1:8102/v1")
    with audio.open("rb") as wav:
        reply = client.post(
            f"{base}/audio/transcriptions",
            files={"file": ("utterance.wav", wav, "audio/wav")},
            data={"model": os.getenv("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")},
        )
    text = reply.raise_for_status().json()["text"].strip()
    if not text:
        raise ValueError("ASR returned an empty transcript")
    return text


def intent(client: httpx.Client, text: str) -> str:
    base = os.getenv("EXECUTOR_BASE_URL", "http://127.0.0.1:8103/v1")
    reply = client.post(
        f"{base}/chat/completions",
        json={
            "model": os.getenv("EXECUTOR_MODEL", "Qwen/Qwen3-0.6B"),
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "max_tokens": 128,
            "messages": [
                {
                    "role": "system",
                    "content": "Call look for screen tasks. Otherwise answer briefly.",
                },
                {"role": "user", "content": text},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "look",
                        "description": "Examine the current screen.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "tool_choice": "auto",
        },
    )
    message = reply.raise_for_status().json()["choices"][0]["message"]
    if calls := message.get("tool_calls"):
        return calls[0]["function"]["name"]
    if content := (message.get("content") or "").strip():
        return content
    raise ValueError("Intent model returned neither a tool call nor text")


def describe_screen(client: httpx.Client) -> str:
    base = os.getenv("VISION_BASE_URL", "http://127.0.0.1:8104/v1")
    content = [
        {"type": "image_url", "image_url": {"url": screenshot()}},
        {"type": "text", "text": "What is the label and color of the button?"},
    ]
    body = {
        "model": os.getenv("VISION_MODEL", "Qwen/Qwen3-VL-2B-Instruct"),
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": content}],
        "stream": True,
    }
    parts = []
    with client.stream("POST", f"{base}/chat/completions", json=body) as reply:
        reply.raise_for_status()
        for line in reply.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError(f"Vision stream failed: {event['error']}")
            for choice in event["choices"]:
                parts.append(choice["delta"].get("content") or "")
        else:
            raise ValueError("Vision stream ended before [DONE]")
    text = "".join(parts).strip()
    if not text:
        raise ValueError("Vision model returned no text")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Short speech recording in WAV format")
    args = parser.parse_args()
    with httpx.Client(timeout=60, trust_env=False) as client:
        text = transcribe(client, args.audio)
        print("ASR:", text)
        print("Intent:", intent(client, text))
        # Always exercise the image path, even for an utterance routed to chat.
        print("Screen:", describe_screen(client))


if __name__ == "__main__":
    main()
