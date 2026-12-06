# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE_DIR))

from validate_chat_stream import AdmissionCheckError, probe_candidate  # noqa: E402


def sse_event(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


class CandidateHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        assert request["stream"] is True
        assert request["model"] == "candidate-test"

        if self.path == "/http-error":
            body = b"candidate unavailable"
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        if self.path == "/truncated":
            self.wfile.write(
                sse_event(
                    {"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]}
                )
            )
            self.wfile.flush()
            self.close_connection = True
            return

        self.wfile.write(
            sse_event(
                {
                    "choices": [
                        {
                            "delta": {"role": "assistant", "content": None},
                            "finish_reason": None,
                        }
                    ]
                }
            )
        )
        self.wfile.write(
            sse_event(
                {"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]}
            )
        )
        self.wfile.write(
            sse_event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class ProbeCandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), CandidateHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def probe(self, path: str, expected: str = "ok"):
        return probe_candidate(
            f"{self.base_url}{path}",
            model="candidate-test",
            expected=expected,
            timeout=2,
        )

    def test_complete_stream_passes(self):
        result = self.probe("/complete")
        self.assertEqual(result.content, "ok")
        self.assertEqual(result.finish_reason, "stop")

    def test_content_complete_but_early_eof_fails(self):
        with self.assertRaisesRegex(AdmissionCheckError, "ended before \\[DONE\\]"):
            self.probe("/truncated")

    def test_wrong_answer_fails(self):
        with self.assertRaisesRegex(
            AdmissionCheckError, "did not match expected answer"
        ):
            self.probe("/complete", expected="different")

    def test_non_200_response_fails(self):
        with self.assertRaisesRegex(AdmissionCheckError, "HTTP 500"):
            self.probe("/http-error")


if __name__ == "__main__":
    unittest.main()
