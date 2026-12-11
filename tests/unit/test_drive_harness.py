# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

try:
    import pytest

    pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]
except ImportError:
    pytest = None

if importlib.util.find_spec("acp") is None:
    acp = ModuleType("acp")
    acp.PROTOCOL_VERSION = 1
    acp.spawn_agent_process = None
    acp.text_block = lambda text: text
    sys.modules["acp"] = acp

_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "skills/dynamo-agent-harness/scripts/drive_harness.py"
)
if not _MODULE_PATH.is_file():
    if pytest is not None:
        pytest.skip(
            f"skill script not present in container: {_MODULE_PATH}",
            allow_module_level=True,
        )
    raise unittest.SkipTest(f"skill script not present in container: {_MODULE_PATH}")
_SPEC = importlib.util.spec_from_file_location("drive_harness", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
drive_harness = importlib.util.module_from_spec(_SPEC)
sys.modules["drive_harness"] = drive_harness
_SPEC.loader.exec_module(drive_harness)


class EmptyClient:
    def start_turn(self):
        pass

    def response(self):
        return ""


class EmptyConnection:
    async def prompt(self, **kwargs):
        return None


class PromptTest(unittest.IsolatedAsyncioTestCase):
    async def test_empty_response_emits_error_without_raising(self):
        with patch.object(drive_harness, "emit") as emit:
            await drive_harness.prompt(
                EmptyConnection(), EmptyClient(), "session-1", "hello"
            )

        emit.assert_called_once_with(
            {
                "type": "error",
                "session_id": "session-1",
                "ok": False,
                "error": "agent returned no text response",
            }
        )


class BuildConfigTest(unittest.TestCase):
    def test_codex_forwards_only_allowed_environment(self) -> None:
        args = argparse.Namespace(
            harness="codex",
            base_url="http://localhost:8000",
            model="test-model",
            capability="verify",
            auto_approve=False,
            api_key_env="CUSTOM_DYNAMO_KEY",
        )
        host_env = {
            "PATH": "/test/bin",
            "CUSTOM_DYNAMO_KEY": "test-key",
            "CODEX_CONFIG": '{"approval_policy": "never"}',
            "CODEX_HOME": "/test/codex-home",
            "NPM_CONFIG_REGISTRY": "https://registry.test/",
            "NPM_CONFIG_USERCONFIG": "/test/npmrc",
            "UNRELATED_SECRET": "do-not-leak",
        }
        with patch.dict(drive_harness.os.environ, host_env, clear=True):
            config = drive_harness.build_config(args)

        self.assertEqual(config.environment["PATH"], "/test/bin")
        self.assertEqual(config.environment["CODEX_HOME"], "/test/codex-home")
        self.assertEqual(
            config.environment["NPM_CONFIG_REGISTRY"], "https://registry.test/"
        )
        self.assertEqual(config.environment["NPM_CONFIG_USERCONFIG"], "/test/npmrc")
        self.assertEqual(config.api_key, "test-key")
        self.assertNotIn("test-key", config.environment.values())
        self.assertNotIn("CUSTOM_DYNAMO_KEY", config.environment)
        self.assertNotIn("UNRELATED_SECRET", config.environment)
        self.assertEqual(config.environment["NO_BROWSER"], "1")
        self.assertEqual(
            json.loads(config.environment["CODEX_CONFIG"]),
            {
                "approval_policy": "never",
                "model": "test-model",
                "model_reasoning_effort": "medium",
            },
        )
        self.assertEqual(config.gateway_url, "http://localhost:8000/v1")
        self.assertEqual(config.mode, "read-only")
        self.assertEqual(config.session_model, "test-model")

    def test_opencode_config_uses_configured_gateway(self) -> None:
        args = argparse.Namespace(
            harness="opencode",
            base_url="http://localhost:8000/v1/",
            model="test-model",
            capability="act",
            auto_approve=True,
            api_key_env="CUSTOM_DYNAMO_KEY",
        )
        host_env = {"CUSTOM_DYNAMO_KEY": "test-key"}
        with patch.dict(drive_harness.os.environ, host_env, clear=True):
            config = drive_harness.build_config(args)

        self.assertEqual(config.command, ("opencode", "acp", "--pure"))
        self.assertEqual(config.api_key, "test-key")
        self.assertNotIn("CUSTOM_DYNAMO_KEY", config.environment)
        self.assertIsNone(config.gateway_url)
        self.assertEqual(config.mode, "build")
        self.assertEqual(config.session_model, "dynamo-acp/test-model")
        opencode_config = json.loads(config.environment["OPENCODE_CONFIG_CONTENT"])
        self.assertEqual(opencode_config["model"], config.session_model)
        self.assertEqual(opencode_config["enabled_providers"], ["dynamo-acp"])
        self.assertEqual(
            opencode_config["provider"]["dynamo-acp"]["options"],
            {"baseURL": "http://localhost:8000/v1", "apiKey": "test-key"},
        )

    def test_claude_sets_kv_cache_defaults_without_leaking_key(self) -> None:
        args = argparse.Namespace(
            harness="claude",
            base_url="http://localhost:8000/v1",
            model="test-model",
            capability="verify",
            auto_approve=False,
            api_key_env="CUSTOM_DYNAMO_KEY",
        )
        host_env = {
            "PATH": "/test/bin",
            "CUSTOM_DYNAMO_KEY": "test-key",
            "UNRELATED_SECRET": "do-not-leak",
        }
        with patch.dict(drive_harness.os.environ, host_env, clear=True):
            config = drive_harness.build_config(args)

        self.assertEqual(config.gateway_url, "http://localhost:8000")
        self.assertEqual(config.environment["ANTHROPIC_SMALL_FAST_MODEL"], "test-model")
        self.assertEqual(config.environment["CLAUDE_CODE_ATTRIBUTION_HEADER"], "0")
        self.assertEqual(config.api_key, "test-key")
        self.assertNotIn("test-key", config.environment.values())
        self.assertNotIn("CUSTOM_DYNAMO_KEY", config.environment)
        self.assertNotIn("UNRELATED_SECRET", config.environment)
        self.assertNotIn("CLAUDE_CODE_GATEWAY_HINT_HEADERS", config.environment)
        self.assertEqual(config.mode, "plan")

    def test_claude_forwards_config_and_gateway_hint_headers(self) -> None:
        args = argparse.Namespace(
            harness="claude",
            base_url="http://localhost:8000",
            model="test-model",
            capability="verify",
            auto_approve=False,
            api_key_env="DYNAMO_API_KEY",
        )
        host_env = {
            "CLAUDE_CONFIG_DIR": "/test/claude-config",
            "CLAUDE_CODE_GATEWAY_HINT_HEADERS": '{"x-hint": "1"}',
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "",
        }
        with patch.dict(drive_harness.os.environ, host_env, clear=True):
            config = drive_harness.build_config(args)

        self.assertEqual(config.environment["CLAUDE_CONFIG_DIR"], "/test/claude-config")
        self.assertEqual(
            config.environment["CLAUDE_CODE_GATEWAY_HINT_HEADERS"], '{"x-hint": "1"}'
        )
        self.assertEqual(config.environment["CLAUDE_CODE_ATTRIBUTION_HEADER"], "0")

    def test_claude_preserves_explicit_model_settings(self) -> None:
        args = argparse.Namespace(
            harness="claude",
            base_url="http://localhost:8000",
            model="test-model",
            capability="act",
            auto_approve=False,
            api_key_env="DYNAMO_API_KEY",
        )
        host_env = {
            "ANTHROPIC_SMALL_FAST_MODEL": "small-model",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "1",
        }
        with patch.dict(drive_harness.os.environ, host_env, clear=True):
            config = drive_harness.build_config(args)

        self.assertEqual(
            config.environment["ANTHROPIC_SMALL_FAST_MODEL"], "small-model"
        )
        self.assertEqual(config.environment["CLAUDE_CODE_ATTRIBUTION_HEADER"], "1")

    def test_missing_or_empty_api_key_falls_back_to_dummy(self) -> None:
        args = argparse.Namespace(
            harness="codex",
            base_url="http://localhost:8000",
            model="test-model",
            capability="verify",
            auto_approve=False,
            api_key_env="CUSTOM_DYNAMO_KEY",
        )
        for host_env in ({}, {"CUSTOM_DYNAMO_KEY": ""}):
            with self.subTest(host_env=host_env):
                with patch.dict(drive_harness.os.environ, host_env, clear=True):
                    config = drive_harness.build_config(args)

                self.assertEqual(config.api_key, "dummy")
                self.assertNotIn("CUSTOM_DYNAMO_KEY", config.environment)

    def test_forwards_proxy_tls_and_state_variables_only(self) -> None:
        args = argparse.Namespace(
            harness="opencode",
            base_url="http://localhost:8000",
            model="test-model",
            capability="verify",
            auto_approve=False,
            api_key_env="DYNAMO_API_KEY",
        )
        host_env = {
            "ALL_PROXY": "socks5://proxy.test:1080",
            "all_proxy": "socks5://proxy.test:1081",
            "SSL_CERT_DIR": "/test/certs",
            "XDG_STATE_HOME": "/test/state",
            "OPENCODE_CONFIG_DIR": "/test/opencode",
            "NPM_CONFIG_REGISTRY": "https://registry.test/",
            "UNRELATED_SECRET": "do-not-leak",
        }
        with patch.dict(drive_harness.os.environ, host_env, clear=True):
            config = drive_harness.build_config(args)

        self.assertEqual(config.environment["ALL_PROXY"], "socks5://proxy.test:1080")
        self.assertEqual(config.environment["all_proxy"], "socks5://proxy.test:1081")
        self.assertEqual(config.environment["SSL_CERT_DIR"], "/test/certs")
        self.assertEqual(config.environment["XDG_STATE_HOME"], "/test/state")
        self.assertEqual(config.environment["OPENCODE_CONFIG_DIR"], "/test/opencode")
        self.assertEqual(
            config.environment["NPM_CONFIG_REGISTRY"], "https://registry.test/"
        )
        self.assertNotIn("UNRELATED_SECRET", config.environment)

    def test_all_harnesses_act_mode_fail_closed_without_auto_approve(self) -> None:
        expected = {
            "claude": ("plan", "bypassPermissions"),
            "codex": ("read-only", "agent"),
            "opencode": ("plan", "build"),
        }
        for harness, (fail_closed_mode, approved_mode) in expected.items():
            with self.subTest(harness=harness):
                args = argparse.Namespace(
                    harness=harness,
                    base_url="http://localhost:8000",
                    model="test-model",
                    capability="act",
                    auto_approve=False,
                    api_key_env="DYNAMO_API_KEY",
                )
                with patch.dict(drive_harness.os.environ, {}, clear=True):
                    config_default = drive_harness.build_config(args)
                self.assertEqual(config_default.mode, fail_closed_mode)

                args_approved = argparse.Namespace(
                    harness=harness,
                    base_url="http://localhost:8000",
                    model="test-model",
                    capability="act",
                    auto_approve=True,
                    api_key_env="DYNAMO_API_KEY",
                )
                with patch.dict(drive_harness.os.environ, {}, clear=True):
                    config_approved = drive_harness.build_config(args_approved)
                self.assertEqual(config_approved.mode, approved_mode)


class PermissionApprovalTest(unittest.IsolatedAsyncioTestCase):
    async def test_verify_mode_cancels_permission_request(self) -> None:
        client = drive_harness.HarnessClient("verify")
        options = [SimpleNamespace(kind="allow_once", option_id="opt-1")]
        result = await client.request_permission("session-1", None, options)
        self.assertEqual(result, {"outcome": {"outcome": "cancelled"}})

    async def test_act_mode_fails_closed_without_auto_approve(self) -> None:
        client = drive_harness.HarnessClient("act")
        options = [SimpleNamespace(kind="allow_once", option_id="opt-1")]
        stderr = io.StringIO()
        with patch.object(drive_harness.sys, "stderr", stderr):
            result = await client.request_permission("session-1", None, options)
        self.assertEqual(result, {"outcome": {"outcome": "cancelled"}})
        self.assertIn("--auto-approve", stderr.getvalue())

    async def test_act_mode_approves_allow_once_with_auto_approve(self) -> None:
        client = drive_harness.HarnessClient("act", auto_approve=True)
        options = [SimpleNamespace(kind="allow_once", option_id="opt-1")]
        result = await client.request_permission("session-1", None, options)
        self.assertEqual(
            result,
            {"outcome": {"outcome": "selected", "optionId": "opt-1"}},
        )


class CliAndExitCodeTest(unittest.TestCase):
    def test_auto_approve_rejected_with_verify_capability(self) -> None:
        argv = [
            "--harness",
            "codex",
            "--base-url",
            "http://127.0.0.1:8000",
            "--model",
            "test-model",
            "--cwd",
            ".",
            "--capability",
            "verify",
            "--auto-approve",
        ]
        stderr = io.StringIO()
        with patch.object(drive_harness.sys, "stderr", stderr):
            with self.assertRaises(SystemExit) as ctx:
                drive_harness.parse_args(argv)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--auto-approve requires --capability act", stderr.getvalue())

    def test_redact_url_for_log_strips_userinfo(self) -> None:
        redacted = drive_harness._redact_url_for_log(
            "https://user:secret@example.com:8000/prefix"
        )
        self.assertEqual(redacted, "https://example.com:8000/prefix")
        self.assertNotIn("user", redacted)
        self.assertNotIn("secret", redacted)
        self.assertEqual(
            drive_harness._redact_url_for_log("http://[::1]:8000"),
            "http://[::1]:8000",
        )

    def test_keyboard_interrupt_returns_130(self) -> None:
        dummy_args = argparse.Namespace()
        stderr = io.StringIO()

        def _interrupt(coro):
            coro.close()
            raise KeyboardInterrupt

        with (
            patch.object(drive_harness, "parse_args", return_value=dummy_args),
            patch.object(drive_harness.asyncio, "run", side_effect=_interrupt),
            patch.object(drive_harness.sys, "stderr", stderr),
        ):
            rc = drive_harness.main()
        self.assertEqual(rc, 130)
        self.assertIn("interrupted", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
