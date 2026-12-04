# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib
import importlib.util
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

if importlib.util.find_spec("acp") is None:
    acp = ModuleType("acp")
    acp.PROTOCOL_VERSION = 1
    acp.spawn_agent_process = None
    acp.text_block = lambda text: text
    sys.modules["acp"] = acp

drive_harness = importlib.import_module("drive_harness")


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
            api_key_env="CUSTOM_DYNAMO_KEY",
        )
        host_env = {
            "PATH": "/test/bin",
            "CUSTOM_DYNAMO_KEY": "test-key",
            "CODEX_CONFIG": '{"approval_policy": "never"}',
            "UNRELATED_SECRET": "do-not-leak",
        }
        with patch.object(drive_harness, "os", SimpleNamespace(environ=host_env)):
            config = drive_harness.build_config(args)

        self.assertEqual(config.environment["PATH"], "/test/bin")
        self.assertEqual(config.environment["CUSTOM_DYNAMO_KEY"], "test-key")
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
            api_key_env="CUSTOM_DYNAMO_KEY",
        )
        host_env = {"CUSTOM_DYNAMO_KEY": "test-key"}
        with patch.object(drive_harness, "os", SimpleNamespace(environ=host_env)):
            config = drive_harness.build_config(args)

        self.assertEqual(config.command, ("opencode", "acp", "--pure"))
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


if __name__ == "__main__":
    unittest.main()
