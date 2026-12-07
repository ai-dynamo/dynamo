# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differential request-budget tests against each backend's native server."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import pytest
import requests
import yaml

from tests.serve.common import WORKSPACE_DIR, managed_serve_deployment
from tests.utils.constants import DynamoPortRange
from tests.utils.engine_process import EngineConfig
from tests.utils.managed_process import ManagedProcess
from tests.utils.output_paths import resolve_test_output_path
from tests.utils.payloads import check_models_api
from tests.utils.port_utils import allocate_port, deallocate_port, reserved_ports

MODEL = "Qwen/Qwen3-0.6B"
CONTEXT_LIMIT = 128
SGLANG_KV_TOKENS = 2048
VLLM_KV_CACHE_BYTES = 559_693_824


@dataclass(frozen=True)
class BackendParitySpec:
    framework: str
    mode: str
    reject_prompt_overflow: bool
    reject_total_overflow: bool
    prompt_reject_after_headers: bool = False

    @property
    def name(self) -> str:
        return f"{self.framework}-{self.mode}"


@dataclass(frozen=True)
class RequestCase:
    name: str
    prompt: str
    max_tokens: int | None
    stream: bool


@dataclass(frozen=True)
class RequestOutcome:
    status_code: int
    body: dict | None
    stream_finished: bool
    usage: TokenUsage | None
    stream_error: dict | None
    finish_reason: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


PARITY_SPECS = (
    pytest.param(
        BackendParitySpec(
            "vllm",
            "default",
            reject_prompt_overflow=True,
            reject_total_overflow=False,
        ),
        id="vllm-default",
        marks=[
            pytest.mark.vllm,
            pytest.mark.profiled_vram_gib(8.0),
            pytest.mark.requested_vllm_kv_cache_bytes(VLLM_KV_CACHE_BYTES),
        ],
    ),
    pytest.param(
        BackendParitySpec(
            "sglang",
            "default",
            reject_prompt_overflow=True,
            reject_total_overflow=True,
        ),
        id="sglang-default",
        marks=[
            pytest.mark.sglang,
            pytest.mark.profiled_vram_gib(8.0),
            pytest.mark.requested_sglang_kv_tokens(SGLANG_KV_TOKENS),
        ],
    ),
    pytest.param(
        BackendParitySpec(
            "sglang",
            "auto-truncate",
            reject_prompt_overflow=False,
            reject_total_overflow=False,
        ),
        id="sglang-auto-truncate",
        marks=[
            pytest.mark.sglang,
            pytest.mark.profiled_vram_gib(8.0),
            pytest.mark.requested_sglang_kv_tokens(SGLANG_KV_TOKENS),
        ],
    ),
    pytest.param(
        BackendParitySpec(
            "trtllm",
            "default",
            reject_prompt_overflow=True,
            reject_total_overflow=False,
            prompt_reject_after_headers=True,
        ),
        id="trtllm-default",
        marks=[
            pytest.mark.trtllm,
            pytest.mark.profiled_vram_gib(8.5),
            pytest.mark.requested_trtllm_kv_tokens(512),
        ],
    ),
)

REQUEST_CASES = (
    RequestCase("within-budget", "Hello", 1, False),
    # The prompt consumes at least one token, so requesting CONTEXT_LIMIT output
    # tokens necessarily exceeds the combined budget.
    RequestCase("output-overflow", "Hello", CONTEXT_LIMIT, True),
    # For Qwen3, each repeated " hello" contributes a token. The 2x margin
    # keeps this unambiguously above the configured prompt budget.
    RequestCase("prompt-overflow", " hello" * (CONTEXT_LIMIT * 2), 1, True),
)


@pytest.fixture
def native_server_port():
    port = allocate_port(DynamoPortRange.FRONTEND.value)
    try:
        yield port
    finally:
        deallocate_port(port)


@pytest.fixture
def sglang_nccl_ports(spec):
    """Rendezvous ports for the native SGLang server and the Dynamo SGLang worker.

    Without --nccl-port, SGLang probes and closes a random port in 22000-29999 and
    binds it seconds later, so a test running in parallel can take it first.
    """
    count = 2 if spec.framework == "sglang" else 0
    with reserved_ports(count, DynamoPortRange.NCCL.value) as ports:
        yield ports or [None, None]


def _write_trtllm_options(tmp_path: Path) -> Path:
    path = tmp_path / "trtllm-token-budget.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "tensor_parallel_size": 1,
                "max_batch_size": 2,
                "max_num_tokens": CONTEXT_LIMIT,
                "max_seq_len": CONTEXT_LIMIT,
                "trust_remote_code": True,
                "backend": "pytorch",
                "enable_chunked_prefill": True,
                "kv_cache_config": {"free_gpu_memory_fraction": 0.2},
                "cuda_graph_config": None,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _native_command(
    spec: BackendParitySpec, port: int, tmp_path: Path, nccl_port: int | None = None
) -> list[str]:
    """Build the native server command with the test's context and KV limits."""
    if spec.framework == "vllm":
        return [
            "vllm",
            "serve",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            str(CONTEXT_LIMIT),
            "--max-num-seqs",
            "2",
            # Cap KV by bytes, like the Dynamo worker; fraction-based profiling
            # exits 1 when co-tenants allocate or free GPU memory during startup.
            "--kv-cache-memory-bytes",
            os.environ.get(
                "_PROFILE_OVERRIDE_VLLM_KV_CACHE_BYTES", str(VLLM_KV_CACHE_BYTES)
            ),
            "--gpu-memory-utilization",
            "0.01",
            "--enforce-eager",
        ]

    if spec.framework == "sglang":
        command = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            MODEL,
            "--served-model-name",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--context-length",
            str(CONTEXT_LIMIT),
            # Cap KV by tokens, like the Dynamo worker; a low --mem-fraction-static
            # alone exits -9 when co-tenants allocate GPU memory during startup.
            "--max-total-tokens",
            os.environ.get(
                "_PROFILE_OVERRIDE_SGLANG_MAX_TOTAL_TOKENS", str(SGLANG_KV_TOKENS)
            ),
            "--mem-fraction-static",
            "0.9",
            "--max-running-requests",
            "2",
            "--skip-server-warmup",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--cuda-graph-backend-prefill",
            "disabled",
            "--trust-remote-code",
        ]
        if spec.mode == "auto-truncate":
            command.append("--allow-auto-truncate")
        if nccl_port is not None:
            command.extend(["--nccl-port", str(nccl_port)])
        return command

    if spec.framework == "trtllm":
        return [
            "trtllm-serve",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--config",
            str(_write_trtllm_options(tmp_path)),
        ]

    raise AssertionError(f"Unsupported framework: {spec.framework}")


def _dynamo_config(
    spec: BackendParitySpec,
    tmp_path: Path,
    output_limit: int | None = None,
    nccl_port: int | None = None,
) -> EngineConfig:
    backend_dir = os.path.join(WORKSPACE_DIR, "examples", "backends", spec.framework)
    script_args: list[str] = []
    env: dict[str, str] = {}
    delayed_start = 0

    if spec.framework == "vllm":
        env = {
            "MAX_MODEL_LEN": str(CONTEXT_LIMIT),
            "MAX_CONCURRENT_SEQS": "2",
        }
    elif spec.framework == "sglang":
        script_args = [
            "--context-length",
            str(CONTEXT_LIMIT),
            "--skip-server-warmup",
        ]
        if spec.mode == "auto-truncate":
            script_args.append("--allow-auto-truncate")
        if nccl_port is not None:
            script_args.extend(["--nccl-port", str(nccl_port)])
    elif spec.framework == "trtllm":
        delayed_start = 5
        env = {
            "MODEL_PATH": MODEL,
            "SERVED_MODEL_NAME": MODEL,
            "AGG_ENGINE_ARGS": str(_write_trtllm_options(tmp_path)),
        }
    else:
        raise AssertionError(f"Unsupported framework: {spec.framework}")

    if output_limit is not None:
        env["DYN_OUTPUT_TOKEN_LIMIT"] = str(output_limit)

    return EngineConfig(
        name=f"dynamo-{spec.name}",
        directory=backend_dir,
        script_name="agg.sh",
        script_args=script_args,
        marks=[],
        request_payloads=[],
        model=MODEL,
        timeout=600,
        delayed_start=delayed_start,
        env=env,
    )


def _native_process(
    spec: BackendParitySpec,
    port: int,
    tmp_path: Path,
    request,
    nccl_port: int | None = None,
) -> ManagedProcess:
    return ManagedProcess(
        command=_native_command(spec, port, tmp_path, nccl_port),
        env=os.environ.copy(),
        health_check_urls=[(f"http://127.0.0.1:{port}/v1/models", check_models_api)],
        timeout=600,
        working_dir=WORKSPACE_DIR,
        display_output=True,
        terminate_all_matching_process_names=False,
        log_dir=f"{request.node.name}-native",
        display_name=f"{spec.name}-native",
    )


def _send_case(port: int, case: RequestCase) -> RequestOutcome:
    payload = {
        "model": MODEL,
        "prompt": case.prompt,
        "temperature": 0.0,
        "stream": case.stream,
    }
    if case.max_tokens is not None:
        payload["max_tokens"] = case.max_tokens
    if case.stream:
        payload["stream_options"] = {"include_usage": True}
    if case.name == "output-overflow":
        # Force generation to the effective length limit so a successful
        # response proves the backend clamped max_tokens rather than stopping
        # early at EOS.
        payload["ignore_eos"] = True

    response = requests.post(
        f"http://127.0.0.1:{port}/v1/completions",
        json=payload,
        timeout=180,
        stream=case.stream,
    )

    try:
        if not case.stream or response.status_code != 200:
            try:
                body = response.json()
            except requests.exceptions.JSONDecodeError:
                body = None
            return RequestOutcome(
                response.status_code,
                body,
                False,
                _parse_usage(body),
                None,
                (body.get("choices") or [{}])[0].get("finish_reason") if body else None,
            )

        stream_finished = False
        saw_data = False
        usage = None
        stream_error = None
        finish_reason = None
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            saw_data = True
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                stream_finished = True
                continue
            event = json.loads(data)
            if event.get("error"):
                stream_error = event["error"]
                continue
            usage = _parse_usage(event) or usage
            for choice in event.get("choices", []):
                finish_reason = choice.get("finish_reason") or finish_reason

        assert saw_data, "Successful streaming response did not contain SSE data"
        return RequestOutcome(
            response.status_code,
            None,
            stream_finished,
            usage,
            stream_error,
            finish_reason,
        )
    finally:
        response.close()


def _parse_usage(body: dict | None) -> TokenUsage | None:
    if not body or not body.get("usage"):
        return None
    usage = body["usage"]
    return TokenUsage(
        prompt_tokens=int(usage["prompt_tokens"]),
        completion_tokens=int(usage["completion_tokens"]),
        total_tokens=int(usage["total_tokens"]),
    )


def _is_rejected(spec: BackendParitySpec, case: RequestCase) -> bool:
    if case.name == "output-overflow":
        return spec.reject_total_overflow
    if case.name == "prompt-overflow":
        return spec.reject_prompt_overflow
    return False


def _expected_status(
    spec: BackendParitySpec,
    case: RequestCase,
    *,
    dynamo: bool,
) -> int:
    if case.name == "within-budget":
        return 200
    if (
        not dynamo
        and case.name == "prompt-overflow"
        and spec.prompt_reject_after_headers
    ):
        return 200
    return 400 if _is_rejected(spec, case) else 200


def _assert_outcome_semantics(
    spec: BackendParitySpec,
    case: RequestCase,
    outcome: RequestOutcome,
    *,
    dynamo: bool,
) -> None:
    if _is_rejected(spec, case):
        if outcome.status_code == 400:
            assert outcome.stream_error is None
            assert outcome.body is not None, "400 response was not JSON"
            error = (
                outcome.body.get("error")
                or outcome.body.get("message")
                or outcome.body.get("detail")
            )
        else:
            # TRT-LLM currently discovers prompt overflow after committing
            # streaming headers. Dynamo deliberately moves that same rejection
            # to request time using the engine-published Reject policy.
            assert not dynamo
            assert spec.prompt_reject_after_headers
            assert outcome.stream_finished
            error = outcome.stream_error
        assert error, f"Rejected response lacked an error message: {outcome}"
        return

    assert outcome.status_code == 200
    assert outcome.stream_error is None, (
        f"Accepted response contained an inline stream error: "
        f"{outcome.stream_error}"
    )

    if case.stream:
        assert (
            outcome.stream_finished
        ), "Successful stream did not terminate with [DONE]"
    else:
        assert outcome.body is not None
        assert outcome.body.get(
            "choices"
        ), f"Completion response lacked choices: {outcome.body}"

    assert outcome.usage is not None, "Successful response did not report token usage"
    usage = outcome.usage
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert usage.total_tokens <= CONTEXT_LIMIT

    if case.name == "output-overflow":
        assert 0 < usage.completion_tokens < case.max_tokens, (
            "Output-overflow request was accepted but max_tokens was not "
            f"observably clamped: {usage}"
        )
    elif case.name == "prompt-overflow":
        assert usage.prompt_tokens < CONTEXT_LIMIT, (
            "Prompt-overflow request was accepted but the prompt was not "
            f"observably truncated: {usage}"
        )


# This guards the externally visible request contract. It is deliberately
# pre-merge even though it starts two servers: backend upgrades must not merge
# with stale Dynamo token-budget metadata.
@pytest.mark.pre_merge
@pytest.mark.gpu_1
@pytest.mark.e2e
@pytest.mark.core
@pytest.mark.token_budget_parity
@pytest.mark.model(MODEL)
@pytest.mark.timeout(900)
@pytest.mark.parametrize("spec", PARITY_SPECS)
def test_native_and_dynamo_token_budget_parity(
    spec,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    native_server_port,
    sglang_nccl_ports,
    predownload_models,
    tmp_path,
):
    """Pin native overflow semantics and require Dynamo to match them."""
    native_nccl_port, dynamo_nccl_port = sglang_nccl_ports
    dynamo_config = _dynamo_config(spec, tmp_path, nccl_port=dynamo_nccl_port)

    with _native_process(
        spec, native_server_port, tmp_path, request, nccl_port=native_nccl_port
    ):
        with managed_serve_deployment(
            dynamo_config, request, ports=dynamo_dynamic_ports
        ):
            native = {
                case.name: _send_case(native_server_port, case)
                for case in REQUEST_CASES
            }
            dynamo = {
                case.name: _send_case(dynamo_dynamic_ports.frontend_port, case)
                for case in REQUEST_CASES
            }

    for case in REQUEST_CASES:
        expected_native = _expected_status(spec, case, dynamo=False)
        expected_dynamo = _expected_status(spec, case, dynamo=True)
        native_outcome = native[case.name]
        dynamo_outcome = dynamo[case.name]

        assert native_outcome.status_code == expected_native, (
            f"{spec.name} native behavior changed for {case.name}: "
            f"expected HTTP {expected_native}, got {native_outcome.status_code}"
        )
        assert dynamo_outcome.status_code == expected_dynamo, (
            f"Dynamo behavior changed for {spec.name} {case.name}: "
            f"expected HTTP {expected_dynamo}, got {dynamo_outcome.status_code}"
        )
        _assert_outcome_semantics(spec, case, native_outcome, dynamo=False)
        _assert_outcome_semantics(spec, case, dynamo_outcome, dynamo=True)
        if not _is_rejected(spec, case):
            assert dynamo_outcome.usage == native_outcome.usage, (
                f"Dynamo token accounting diverged from native {spec.name} for "
                f"{case.name}: native={native_outcome.usage}, "
                f"Dynamo={dynamo_outcome.usage}"
            )


@contextmanager
def _timed_ceiling_deployment(config, request, ports, nccl_port_mode):
    # TODO: remove this comparison after CI supplies the requested timing evidence.
    timings = {"sglang_version": version("sglang"), "nccl_port_mode": nccl_port_mode}
    started_at = monotonic()
    requests_finished_at = None
    process = None
    try:
        with managed_serve_deployment(config, request, ports=ports) as process:
            ready_at = monotonic()
            timings["startup_seconds"] = ready_at - started_at
            try:
                yield
            finally:
                requests_finished_at = monotonic()
                timings["request_seconds"] = requests_finished_at - ready_at
    finally:
        finished_at = monotonic()
        timings["total_seconds"] = finished_at - started_at
        if requests_finished_at is not None:
            timings["teardown_seconds"] = finished_at - requests_finished_at
        request.node.user_properties.append(
            ("sglang_ceiling_timings", json.dumps(timings))
        )
        if process is not None:
            logs = process.read_logs()
        else:
            log_path = (
                Path(resolve_test_output_path(request.node.name)) / "bash.log.txt"
            )
            logs = log_path.read_text(errors="replace") if log_path.exists() else ""
        request.node.user_properties.append(("sglang_ceiling_worker_logs", logs))


# TODO: restore PARITY_SPECS after CI exports the requested timing evidence.
# The serial GPU stage uploads JUnit properties; the parallel stage does not.
CEILING_TIMING_SPECS = tuple(
    pytest.param(
        *param.values,
        id=param.id,
        marks=[
            mark
            for mark in param.marks
            if not (
                param.id == "sglang-auto-truncate" and mark.name == "profiled_vram_gib"
            )
        ],
    )
    for param in PARITY_SPECS
)


@pytest.mark.pre_merge
@pytest.mark.gpu_1
@pytest.mark.e2e
@pytest.mark.core
@pytest.mark.token_budget_parity
@pytest.mark.model(MODEL)
@pytest.mark.timeout(900)
@pytest.mark.parametrize("spec", CEILING_TIMING_SPECS)
@pytest.mark.parametrize("ceiling_source", ["worker", "generation-config"])
@pytest.mark.parametrize("nccl_port_mode", ["pinned", "unpinned"])
def test_worker_output_ceiling(
    spec,
    ceiling_source,
    nccl_port_mode,
    request,
    runtime_services_dynamic_ports,
    dynamo_dynamic_ports,
    sglang_nccl_ports,
    predownload_models,
    tmp_path,
):
    """Prove termination at a small configured ceiling, with EOS disabled."""
    if ceiling_source == "generation-config" and spec.framework != "vllm":
        pytest.skip("Explicit generation-config ceiling is a vLLM server control")
    compare_timings = spec.framework == "sglang" and spec.mode == "auto-truncate"
    if nccl_port_mode == "unpinned" and not compare_timings:
        pytest.skip(
            "The temporary unpinned comparison is only for SGLang auto-truncate"
        )
    _, dynamo_nccl_port = sglang_nccl_ports
    config = _dynamo_config(
        spec,
        tmp_path,
        output_limit=32 if ceiling_source == "worker" else None,
        nccl_port=dynamo_nccl_port if nccl_port_mode == "pinned" else None,
    )
    if ceiling_source == "generation-config":
        config.script_args.extend(
            ["--override-generation-config", '{"max_new_tokens":32}']
        )
    # vLLM legacy Completions keeps its 16-token default below a worker ceiling.
    omitted = 16 if spec.framework == "vllm" and ceiling_source == "worker" else 32
    deployment = (
        _timed_ceiling_deployment(config, request, dynamo_dynamic_ports, nccl_port_mode)
        if compare_timings
        else managed_serve_deployment(config, request, ports=dynamo_dynamic_ports)
    )
    with deployment:
        for stream in (False, True):
            for requested in (None, 8, 32, 64):
                outcome = _send_case(
                    dynamo_dynamic_ports.frontend_port,
                    RequestCase("output-overflow", "Hello", requested, stream),
                )
                assert outcome.status_code == 200
                assert outcome.stream_error is None
                assert outcome.usage is not None
                assert outcome.usage.completion_tokens == (
                    omitted if requested is None else min(requested, 32)
                )
                assert outcome.finish_reason == "length"
                if stream:
                    assert outcome.stream_finished
        response = requests.post(
            f"http://127.0.0.1:{dynamo_dynamic_ports.frontend_port}/v1/completions",
            json={
                "model": MODEL,
                "prompt": "Hello",
                "max_tokens": 64,
                "min_tokens": 33,
            },
            timeout=180,
        )
        try:
            assert response.status_code == 400
        finally:
            response.close()
