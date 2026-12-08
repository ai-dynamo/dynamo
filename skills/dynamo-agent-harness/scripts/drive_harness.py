#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = ["agent-client-protocol==0.12.0"]
# ///
"""Drive a persistent coding-agent harness through a Dynamo endpoint over ACP."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from acp import PROTOCOL_VERSION, spawn_agent_process, text_block

COMMANDS = {
    "claude": ("npx", "-y", "@agentclientprotocol/claude-agent-acp@0.66.0"),
    "codex": ("npx", "-y", "@agentclientprotocol/codex-acp@1.1.14"),
    "opencode": ("opencode", "acp", "--pure"),
}

MODES = {
    ("claude", "verify"): "plan",
    ("claude", "act"): "default",
    ("codex", "verify"): "read-only",
    ("codex", "act"): "read-only",
    ("opencode", "verify"): "plan",
    ("opencode", "act"): "plan",
}
AUTO_APPROVE_ACT_MODES = {
    "claude": "bypassPermissions",
    "codex": "agent",
    "opencode": "build",
}

PASSTHROUGH_ENV_VARS = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "CLAUDE_CONFIG_DIR",
    "CODEX_HOME",
    "OPENCODE_CONFIG_DIR",
    "NODE_EXTRA_CA_CERTS",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "NPM_CONFIG_CACHE",
    "NPM_CONFIG_REGISTRY",
    "NPM_CONFIG_USERCONFIG",
)


@dataclass(frozen=True)
class HarnessConfig:
    api_key: str
    command: tuple[str, ...]
    environment: dict[str, str]
    gateway_url: str | None
    mode: str
    model: str
    session_model: str


class HarnessClient:
    """Collect text responses and enforce the requested capability boundary."""

    def __init__(self, capability: str, auto_approve: bool = False):
        self.capability = capability
        self.auto_approve = auto_approve
        self.parts: list[str] = []

    async def request_permission(
        self,
        session_id: str,
        tool_call: Any,
        options: list[Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        del session_id, tool_call, kwargs
        if self.capability == "act":
            if not self.auto_approve:
                sys.stderr.write(
                    "[drive_harness] permission request rejected (fail-closed): "
                    "pass --auto-approve with --capability act to allow autonomous "
                    "one-time tool approvals.\n"
                )
                sys.stderr.flush()
                return {"outcome": {"outcome": "cancelled"}}
            for option in options:
                if option.kind == "allow_once":
                    return {
                        "outcome": {
                            "outcome": "selected",
                            "optionId": option.option_id,
                        }
                    }
        return {"outcome": {"outcome": "cancelled"}}

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        del session_id, kwargs
        if update.session_update != "agent_message_chunk":
            return
        if update.content.type == "text":
            self.parts.append(update.content.text)

    def start_turn(self) -> None:
        self.parts = []

    def response(self) -> str:
        return "".join(self.parts).strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=sorted(COMMANDS), required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--add-dir", action="append", default=[], type=Path)
    parser.add_argument("--capability", choices=("verify", "act"), default="verify")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        default=False,
        help=(
            "Explicitly opt in to auto-approving allow_once tool permission requests "
            "when --capability act is set (fail-closed by default)."
        ),
    )
    parser.add_argument("--api-key-env", default="DYNAMO_API_KEY")
    args = parser.parse_args(argv)
    if args.auto_approve and args.capability != "act":
        parser.error("--auto-approve requires --capability act")
    return args


def normalize_base_url(value: str) -> tuple[str, str]:
    root = value.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    parsed = urlsplit(root)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("--base-url must be an absolute HTTP(S) URL")
    return root, f"{root}/v1"


def _redact_url_for_log(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    return f"{parsed.scheme}://{netloc}{parsed.path}"


def validate_paths(cwd: Path, additional: list[Path]) -> tuple[Path, list[Path]]:
    resolved_cwd = cwd.resolve()
    if not resolved_cwd.is_dir():
        raise ValueError(f"--cwd is not a directory: {resolved_cwd}")
    resolved_additional = [path.resolve() for path in additional]
    missing = next((path for path in resolved_additional if not path.is_dir()), None)
    if missing is not None:
        raise ValueError(f"--add-dir is not a directory: {missing}")
    return resolved_cwd, resolved_additional


def build_config(args: argparse.Namespace) -> HarnessConfig:
    if not args.model.strip():
        raise ValueError("--model must not be empty")
    root_url, openai_url = normalize_base_url(args.base_url)
    environment = {}
    for name in PASSTHROUGH_ENV_VARS:
        value = os.environ.get(name)
        if value is not None:
            environment[name] = value
    api_key = os.environ.get(args.api_key_env) or "dummy"
    gateway_url = None
    session_model = args.model

    if args.harness == "claude":
        gateway_url = root_url
        environment["ANTHROPIC_SMALL_FAST_MODEL"] = (
            os.environ.get("ANTHROPIC_SMALL_FAST_MODEL") or args.model
        )
        # Disabling the attribution header preserves KV cache hits on Dynamo.
        environment["CLAUDE_CODE_ATTRIBUTION_HEADER"] = (
            os.environ.get("CLAUDE_CODE_ATTRIBUTION_HEADER") or "0"
        )
        gateway_hint_headers = os.environ.get("CLAUDE_CODE_GATEWAY_HINT_HEADERS")
        if gateway_hint_headers:
            environment["CLAUDE_CODE_GATEWAY_HINT_HEADERS"] = gateway_hint_headers
    elif args.harness == "codex":
        gateway_url = openai_url
        codex_config_raw = os.environ.get("CODEX_CONFIG", "{}")
        codex_config = json.loads(codex_config_raw)
        if not isinstance(codex_config, dict):
            raise ValueError("CODEX_CONFIG must contain a JSON object")
        codex_config.update(
            model=args.model,
            model_reasoning_effort="medium",
        )
        environment["CODEX_CONFIG"] = json.dumps(codex_config)
        environment["NO_BROWSER"] = "1"
    else:
        provider = "dynamo-acp"
        session_model = f"{provider}/{args.model}"
        environment["OPENCODE_CONFIG_CONTENT"] = json.dumps(
            {
                "model": session_model,
                "enabled_providers": [provider],
                "provider": {
                    provider: {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Dynamo",
                        "options": {
                            "baseURL": openai_url,
                            "apiKey": api_key,
                        },
                        "models": {
                            args.model: {
                                "name": args.model,
                            }
                        },
                    }
                },
            }
        )

    auto_approve = bool(getattr(args, "auto_approve", False))
    mode = MODES[(args.harness, args.capability)]
    if args.capability == "act" and auto_approve:
        mode = AUTO_APPROVE_ACT_MODES[args.harness]

    return HarnessConfig(
        api_key=api_key,
        command=COMMANDS[args.harness],
        environment=environment,
        gateway_url=gateway_url,
        mode=mode,
        model=args.model,
        session_model=session_model,
    )


async def relay_stderr(process: Any) -> None:
    if process.stderr is None:
        return
    while line := await process.stderr.readline():
        sys.stderr.write(line.decode(errors="replace"))
        sys.stderr.flush()


async def configure_mode(conn: Any, session: Any, mode: str) -> None:
    available_modes = {
        entry.id for entry in (session.modes.available_modes if session.modes else [])
    }
    if mode in available_modes:
        await conn.set_session_mode(session_id=session.session_id, mode_id=mode)
        return

    mode_option = next(
        (option for option in (session.config_options or []) if option.id == "mode"),
        None,
    )
    mode_values = {
        option.value for option in (mode_option.options if mode_option else [])
    }
    if mode not in mode_values:
        raise RuntimeError(
            f"ACP agent does not expose mode {mode!r}; available: "
            f"{sorted(available_modes | mode_values)}"
        )
    await conn.set_config_option(
        session_id=session.session_id,
        config_id="mode",
        value=mode,
    )


def validate_model(harness: str, session: Any, expected: str) -> None:
    # Claude accepts custom gateway models through claudeCode.options but reports
    # its ACP model config as "default". The request trace is authoritative.
    if harness == "claude":
        return
    model_option = next(
        (option for option in (session.config_options or []) if option.id == "model"),
        None,
    )
    if model_option is not None and model_option.current_value != expected:
        raise RuntimeError(
            f"ACP agent selected {model_option.current_value!r}, expected {expected!r}"
        )


async def prompt(conn: Any, client: HarnessClient, session_id: str, text: str) -> None:
    client.start_turn()
    result = await conn.prompt(session_id=session_id, prompt=[text_block(text)])
    response = client.response()
    if not response:
        emit(
            {
                "type": "error",
                "session_id": session_id,
                "ok": False,
                "error": "agent returned no text response",
            }
        )
        return
    output: dict[str, Any] = {
        "type": "response",
        "session_id": session_id,
        "ok": True,
        "response": response,
        "stop_reason": result.stop_reason,
    }
    if result.usage is not None:
        output["usage"] = result.usage.model_dump(by_alias=True, exclude_none=True)
    emit(output)


def emit(value: Any) -> None:
    print(json.dumps(value, separators=(",", ":")), flush=True)


async def run(args: argparse.Namespace) -> None:
    cwd, additional = validate_paths(args.cwd, args.add_dir)
    root_url, _ = normalize_base_url(args.base_url)
    auto_approve = bool(getattr(args, "auto_approve", False))
    config = build_config(args)
    if shutil.which(config.command[0]) is None:
        raise FileNotFoundError(f"executable not found: {config.command[0]}")

    sys.stderr.write(
        f"[drive_harness] starting harness={args.harness} "
        f"base_url={_redact_url_for_log(root_url)} "
        f"api_key_env={args.api_key_env} cwd={cwd} "
        f"capability={args.capability} auto_approve={auto_approve}\n"
    )
    sys.stderr.flush()

    client = HarnessClient(args.capability, auto_approve=auto_approve)
    async with spawn_agent_process(
        client,
        *config.command,
        cwd=str(cwd),
        env=config.environment,
    ) as (conn, process):
        stderr_task = asyncio.create_task(relay_stderr(process))
        try:
            capabilities = (
                {"auth": {"_meta": {"gateway": True}}} if config.gateway_url else None
            )
            initialized = await conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=capabilities,
            )
            if config.gateway_url:
                headers = (
                    {"x-api-key": config.api_key}
                    if args.harness == "claude"
                    else {"Authorization": f"Bearer {config.api_key}"}
                )
                gateway = {
                    "baseUrl": config.gateway_url,
                    "headers": headers,
                }
                if args.harness == "codex":
                    gateway["providerName"] = "Dynamo"
                await conn.authenticate(
                    method_id="gateway",
                    gateway=gateway,
                )

            session_metadata = (
                {"claudeCode": {"options": {"model": config.model}}}
                if args.harness == "claude"
                else {}
            )
            session = await conn.new_session(
                cwd=str(cwd),
                additional_directories=[str(path) for path in additional],
                mcp_servers=[],
                **session_metadata,
            )
            await configure_mode(conn, session, config.mode)
            validate_model(args.harness, session, config.session_model)
            agent_name = (
                initialized.agent_info.name
                if initialized.agent_info is not None
                else args.harness
            )
            session_id = str(session.session_id)
            emit(
                {
                    "type": "ready",
                    "harness": args.harness,
                    "agent": agent_name,
                    "session_id": session_id,
                    "mode": config.mode,
                    "model": config.model,
                }
            )

            while line := await asyncio.to_thread(sys.stdin.readline):
                try:
                    request = json.loads(line)
                    if not isinstance(request, dict):
                        raise ValueError("expected one JSON object per line")
                    if request.get("close") is True:
                        break
                    prompt_text = request.get("prompt")
                    if not isinstance(prompt_text, str) or not prompt_text.strip():
                        raise ValueError('expected {"prompt":"..."} or {"close":true}')
                except (json.JSONDecodeError, ValueError) as error:
                    emit({"type": "error", "ok": False, "error": str(error)})
                    continue
                await prompt(conn, client, session_id, prompt_text)
        finally:
            stderr_task.cancel()


def main() -> int:
    args = parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        sys.stderr.write("[drive_harness] interrupted\n")
        sys.stderr.flush()
        return 130
    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError,
        json.JSONDecodeError,
    ) as error:
        sys.stderr.write(f"[drive_harness] {type(error).__name__}: {error}\n")
        sys.stderr.flush()
        return 1
    except Exception as error:
        sys.stderr.write(
            f"[drive_harness] unexpected {type(error).__name__}: {error}\n"
        )
        sys.stderr.flush()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
