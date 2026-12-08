# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pytest

    pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]
except ImportError:
    pytest = None

_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "skills/dynamo-router-starter/scripts/check_router_health.py"
)
if not _MODULE_PATH.is_file():
    if pytest is not None:
        pytest.skip(
            f"skill script not present in container: {_MODULE_PATH}",
            allow_module_level=True,
        )
    raise unittest.SkipTest(f"skill script not present in container: {_MODULE_PATH}")
_SPEC = importlib.util.spec_from_file_location("check_router_health", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
check_router_health = importlib.util.module_from_spec(_SPEC)
sys.modules["check_router_health"] = check_router_health
_SPEC.loader.exec_module(check_router_health)


class LoopbackUrlTest(unittest.TestCase):
    def test_loopback_hosts_are_recognized(self) -> None:
        for url in (
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://127.0.0.2:8000",
            "http://[::1]:8000",
            "https://LOCALHOST:8443",
        ):
            with self.subTest(url=url):
                is_loopback, error = check_router_health.is_loopback_url(url)
                self.assertTrue(is_loopback)
                self.assertIsNone(error)

    def test_remote_hosts_are_not_loopback(self) -> None:
        for url in (
            "https://example.com",
            "http://10.0.0.1:8000",
            "http://[2001:db8::1]:8000",
        ):
            with self.subTest(url=url):
                is_loopback, error = check_router_health.is_loopback_url(url)
                self.assertFalse(is_loopback)
                self.assertIsNone(error)

    def test_invalid_or_unsupported_urls_return_error(self) -> None:
        for url in (
            "ftp://127.0.0.1:8000",
            "127.0.0.1:8000",
            "http://",
            "http://[::1",
            "http://127.0.0.1:80a",
            "",
        ):
            with self.subTest(url=url):
                is_loopback, error = check_router_health.is_loopback_url(url)
                self.assertFalse(is_loopback)
                self.assertIsNotNone(error)


class MainExitCodeTest(unittest.TestCase):
    def test_remote_url_without_allow_remote_exits_2(self) -> None:
        stdout = io.StringIO()
        with patch.object(check_router_health.sys, "stdout", stdout):
            rc = check_router_health.main(["--base-url", "https://example.com"])
        self.assertEqual(rc, check_router_health.EXIT_POLICY_ERROR)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["ok"])
        self.assertIn("--allow-remote", payload["error"])

    def test_invalid_url_exits_2(self) -> None:
        stdout = io.StringIO()
        with patch.object(check_router_health.sys, "stdout", stdout):
            rc = check_router_health.main(["--base-url", "ftp://127.0.0.1:8000"])
        self.assertEqual(rc, check_router_health.EXIT_POLICY_ERROR)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["ok"])
        self.assertIn("unsupported or incomplete URL", payload["error"])

    def test_models_and_chat_200_exits_0(self) -> None:
        stdout = io.StringIO()
        responses = [
            (200, {"data": [{"id": "Qwen/Qwen3-32B-FP8"}]}),
            (200, {"choices": [{"message": {"content": "hello"}}]}),
        ]
        with (
            patch.object(check_router_health, "request_json", side_effect=responses),
            patch.object(check_router_health.sys, "stdout", stdout),
        ):
            rc = check_router_health.main(
                ["--base-url", "http://127.0.0.1:8000", "--retries", "1"]
            )
        self.assertEqual(rc, check_router_health.EXIT_OK)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["checks"]), 2)

    def test_models_failure_exits_1(self) -> None:
        stdout = io.StringIO()
        with (
            patch.object(
                check_router_health,
                "request_json",
                return_value=(503, {"error": "unavailable"}),
            ),
            patch.object(check_router_health.sys, "stdout", stdout),
        ):
            rc = check_router_health.main(
                ["--base-url", "http://127.0.0.1:8000", "--retries", "1"]
            )
        self.assertEqual(rc, check_router_health.EXIT_CHECK_FAILED)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["ok"])

    def test_chat_failure_exits_1(self) -> None:
        stdout = io.StringIO()
        responses = [
            (200, {"data": [{"id": "Qwen/Qwen3-32B-FP8"}]}),
            (500, {"error": "internal error"}),
        ]
        with (
            patch.object(check_router_health, "request_json", side_effect=responses),
            patch.object(check_router_health.sys, "stdout", stdout),
        ):
            rc = check_router_health.main(
                ["--base-url", "http://127.0.0.1:8000", "--retries", "1"]
            )
        self.assertEqual(rc, check_router_health.EXIT_CHECK_FAILED)
        payload = json.loads(stdout.getvalue())
        self.assertFalse(payload["ok"])


if __name__ == "__main__":
    unittest.main()
