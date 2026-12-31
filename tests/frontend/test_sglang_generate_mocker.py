# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end coverage for native SGLang streaming `/generate` through the mocker."""

from __future__ import annotations

import json
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Generator

import pytest

from tests.frontend.conftest import MockerWorkerProcess, wait_for_http_completions_ready
from tests.utils.client import send_request
from tests.utils.constants import QWEN
from tests.utils.http_checks import check_health_ready
from tests.utils.managed_process import DynamoFrontendProcess
from tests.utils.port_utils import ServicePorts
from tests.utils.router_nvext import require_router_worker_id, router_nvext_extra_body
from tests.utils.sglang_generate import assert_native_stream, stream_generate

TEST_MODEL = QWEN
INPUT_IDS = [11, 12, 13]
OUTPUT_IDS = [101, 202, 303]
REQUEST_ID = "native-replay"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu_0,
    pytest.mark.parallel,
]


def write_replay_trace(path: Path, request_id: str, token_ids: list[int]) -> Path:
    path.write_text(
        json.dumps(
            {
                "request_id": request_id,
                "output_length": len(token_ids),
                "output_token_ids": token_ids,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="function")
def sglang_generate_mocker(
    request: pytest.FixtureRequest,
    runtime_services_dynamic_ports: object,
    dynamo_dynamic_ports: ServicePorts,
    predownload_tokenizers: object,
    tmp_path: Path,
) -> Generator[int, None, None]:
    _ = runtime_services_dynamic_ports, predownload_tokenizers
    frontend_port = dynamo_dynamic_ports.frontend_port
    system_port = dynamo_dynamic_ports.system_ports[0]
    replay_trace = write_replay_trace(
        tmp_path / "sglang-response-replay.jsonl", REQUEST_ID, OUTPUT_IDS
    )

    with DynamoFrontendProcess(
        request,
        frontend_port=frontend_port,
        extra_env={"DYN_SGLANG_ENABLE_GENERATE": "1"},
        terminate_all_matching_process_names=False,
    ):
        with MockerWorkerProcess(
            request,
            TEST_MODEL,
            frontend_port,
            system_port,
            extra_args=[
                "--engine-type",
                "sglang",
                "--sglang-generate",
                "--response-replay-trace-path",
                str(replay_trace),
            ],
        ):
            wait_for_http_completions_ready(
                frontend_port=frontend_port,
                model=TEST_MODEL,
            )
            yield frontend_port


@pytest.mark.pre_merge
@pytest.mark.core
@pytest.mark.sglang
@pytest.mark.model(TEST_MODEL)
@pytest.mark.timeout(120)
def test_native_generate_replays_incremental_ids_and_keeps_openai_canonical(
    sglang_generate_mocker: int,
) -> None:
    frontend_port = sglang_generate_mocker
    events = stream_generate(
        frontend_port=frontend_port,
        body={
            "rid": REQUEST_ID,
            "input_ids": INPUT_IDS,
            "sampling_params": {
                "max_new_tokens": len(OUTPUT_IDS),
                "ignore_eos": True,
                "n": 1,
            },
            "return_logprob": True,
            "top_logprobs_num": 2,
            "logprob_start_len": 1,
        },
        timeout=60,
    )

    # The mocker owes callers the same stream contract as a real SGLang worker.
    replayed = assert_native_stream(events, prompt_tokens=len(INPUT_IDS))
    assert replayed == OUTPUT_IDS

    completion_tokens = 0
    for event in events:
        meta_info = event["meta_info"]
        completion_tokens += len(event["output_ids"])
        assert meta_info["id"] == REQUEST_ID, event
        assert meta_info["completion_tokens"] == completion_tokens, event
        top_logprobs = meta_info["output_top_logprobs"]
        assert len(top_logprobs) == len(event["output_ids"]), event
        assert all(len(candidates) == 2 for candidates in top_logprobs), event

    terminal = [event for event in events if event["meta_info"]["finish_reason"]]
    assert terminal == [events[-1]]
    assert events[-1]["output_ids"] == [OUTPUT_IDS[-1]]
    terminal_meta = events[-1]["meta_info"]
    assert terminal_meta["finish_reason"] == {"type": "length"}
    assert terminal_meta["input_token_logprobs"][0] == [None, INPUT_IDS[1], None]
    assert terminal_meta["input_top_logprobs"][0] is None

    # OpenAI requests carry no sglang_tito payload, so they skip the adapter.
    completion = send_request(
        f"http://localhost:{frontend_port}/v1/completions",
        {"model": TEST_MODEL, "prompt": "ping", "max_tokens": 2},
        timeout=60,
    )
    assert completion.status_code == 200, completion.text
    completion_body = completion.json()
    assert completion_body.get("object") == "text_completion"
    assert completion_body.get("choices")
    assert "sglang_response" not in completion.text


@pytest.mark.pre_merge
@pytest.mark.router
@pytest.mark.timeout(120)
@pytest.mark.parametrize("num_system_ports", [4], indirect=True)
def test_native_generate_keeps_the_selected_workerset_during_prefill_routing(
    request: pytest.FixtureRequest,
    dynamo_dynamic_ports: ServicePorts,
    tmp_path: Path,
) -> None:
    ports = dynamo_dynamic_ports
    model = "sglang-rollout"
    model_path = (
        Path(__file__).resolve().parents[2]
        / "lib/frontend/llm/tests/data/sample-models/TinyLlama_v1.1"
    )
    base_url = f"http://localhost:{ports.frontend_port}"
    transport_args = [
        "--discovery-backend",
        "file",
        "--request-plane",
        "tcp",
        "--event-plane",
        "zmq",
    ]
    runtime_env = {
        "DYN_FILE_KV": str(tmp_path / "discovery"),
        "DYN_EVENT_PLANE_HOST": "127.0.0.1",
        "DYN_HTTP_RPC_HOST": "127.0.0.1",
        "DYN_TCP_RPC_HOST": "127.0.0.1",
    }
    request_id = "native-rollout"
    native_ids = [101, 202, 303]
    ordinary_ids = [404, 505, 606]

    def start_pair(
        stack: ExitStack, namespace: str, slot: int, *, native: bool
    ) -> None:
        trace = write_replay_trace(
            tmp_path / f"{namespace}.jsonl",
            request_id,
            native_ids if native else ordinary_ids,
        )
        for index, role in enumerate(("prefill", "decode"), start=slot):
            component = "prefill" if role == "prefill" else "backend"
            args = [
                *transport_args,
                "--model-name",
                model,
                "--endpoint",
                f"dyn://{namespace}.{component}.generate",
                "--engine-type",
                "sglang",
                "--disaggregation-mode",
                role,
                "--block-size",
                "64",
                "--enable-prefix-caching",
            ]
            if native:
                args.append("--sglang-generate")
            if role == "prefill":
                args.extend(
                    ["--bootstrap-ports", str(ports.nixl_side_channel_ports[index])]
                )
            else:
                args.extend(["--response-replay-trace-path", str(trace)])
            worker = MockerWorkerProcess(
                request,
                str(model_path),
                ports.frontend_port,
                ports.system_ports[index],
                worker_id=f"{namespace}-{role}",
                extra_args=args,
                extra_env=runtime_env,
            )
            if role == "prefill":
                # A prefill-only namespace does not expose a serving model yet.
                worker.health_check_urls = [
                    (
                        f"http://localhost:{ports.system_ports[index]}/health",
                        check_health_ready,
                    )
                ]
            else:
                worker.health_check_urls.append(
                    (
                        f"{base_url}/v1/models/{model}/ready",
                        lambda response: response.json()["namespaces"]
                        .get(namespace, {})
                        .get("ready", False),
                    )
                )
            stack.enter_context(worker)

    def complete(prompt: list[int], *, timeout: float = 10) -> tuple[int, int]:
        response = send_request(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": 1,
                **router_nvext_extra_body(["worker_id"]),
            },
            timeout=timeout,
        )
        assert response.status_code == 200, response.text
        workers = require_router_worker_id(response.json())
        prefill = workers["prefill_worker_id"]
        decode = workers["decode_worker_id"]
        assert isinstance(prefill, int) and isinstance(decode, int), workers
        return prefill, decode

    with (
        DynamoFrontendProcess(
            request,
            frontend_port=ports.frontend_port,
            router_mode="kv",
            extra_args=[
                *transport_args,
                "--http-host",
                "127.0.0.1",
                "--namespace-prefix",
                "sglang-rollout-",
                "--router-kv-events",
                "--router-track-prefill-tokens",
                "--router-temperature",
                "0",
            ],
            extra_env={
                **runtime_env,
                "DYN_NAMESPACE_PREFIX_STRICT": "0",
                "DYN_SGLANG_ENABLE_GENERATE": "1",
                "DYN_ROUTER_KV_AWARE_WORKERSET_SELECTION": "1",
            },
        ),
        ExitStack() as workers,
    ):
        start_pair(workers, "sglang-rollout-ordinary", 0, native=False)
        wait_for_http_completions_ready(frontend_port=ports.frontend_port, model=model)
        # Fill two complete KV blocks per prompt before a second pair can accept requests.
        prompts = [list(range(start, start + 129)) for start in range(1000, 2440, 160)]
        ordinary_pair = complete(prompts[0])
        for prompt in prompts[1:]:
            assert complete(prompt) == ordinary_pair

        start_pair(workers, "sglang-rollout-native", 2, native=True)
        native = stream_generate(
            frontend_port=ports.frontend_port,
            body={
                "rid": request_id,
                "input_ids": prompts[0],
                "sampling_params": {"max_new_tokens": len(native_ids)},
                "return_logprob": True,
            },
            timeout=10,
        )
        assert assert_native_stream(native, prompt_tokens=len(prompts[0])) == native_ids

        # A comparison that exceeds 50 ms falls back to the initially selected pair.
        # Use a fresh warm prefix on each retry so a fallback cannot warm both pairs.
        deadline = time.monotonic() + 10
        observed = []
        for prompt in prompts[1:]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            observed.append(complete(prompt, timeout=remaining))
            if observed[-1] == ordinary_pair:
                break
        assert (
            ordinary_pair in observed
        ), f"Expected {ordinary_pair}, observed {observed}"
