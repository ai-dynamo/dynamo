# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify the Lightning data path, then replay the agentic trace in AIPerf."""

import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from importlib.metadata import version
from pathlib import Path

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
FRONTEND = "http://vllm-disagg-gb300-dspark-bf16-frontend:8000"
TRACE_SHA256 = "f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0"


def metrics(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        return response.read().decode().splitlines()


def counter(rows, name, *labels, required=False):
    values = [
        float(line.split()[-1])
        for line in rows
        if line.startswith(name + "{") and all(label in line for label in labels)
    ]
    if required and not values:
        raise RuntimeError(f"Missing error metric {name}")
    return sum(values)


def snapshot(prefill, decode, *, measured=False):
    front = metrics(FRONTEND)
    p = metrics(f"http://{prefill}:9090")
    d = metrics(f"http://{decode}:9090")
    return {
        "published": counter(
            p,
            "dynamo_component_kv_publisher_zmq_events_total",
            'stage="accepted"',
            'event_type="stored"',
        ),
        "applied": counter(
            front,
            "dynamo_component_kv_cache_events_applied",
            'status="ok"',
            'event_type="stored"',
        ),
        "prefix_hits": counter(p, "vllm:prefix_cache_hits_total"),
        "transfers": counter(d, "vllm:nixl_bytes_transferred_count"),
        "transfer_bytes": counter(d, "vllm:nixl_bytes_transferred_sum"),
        "seventh_accepted": counter(
            d, "vllm:spec_decode_num_accepted_tokens_per_pos_total", 'position="6"'
        ),
        "drafts": counter(d, "vllm:spec_decode_num_drafts_total"),
        "mismatches": counter(
            front,
            "dynamo_component_router_kv_event_source_mismatch_workers",
            required=measured,
        ),
        "failed": sum(
            counter(rows, "vllm:nixl_num_failed_transfers_total", required=measured)
            for rows in (p, d)
        ),
        "expired": sum(
            counter(rows, "vllm:nixl_num_kv_expired_reqs_total", required=measured)
            for rows in (p, d)
        ),
    }


def check_activity(workers, before, expected_transfers, *, measured=False):
    positive = ["published", "applied", "prefix_hits", "transfer_bytes", "drafts"]
    if measured:
        positive.append("seventh_accepted")
    # Event application and metrics collection are asynchronous.
    for _ in range(20):
        time.sleep(3)
        after = snapshot(*workers, measured=measured)
        delta = {key: value - before[key] for key, value in after.items()}
        if (
            before["mismatches"]
            or after["mismatches"]
            or delta["failed"]
            or delta["expired"]
        ):
            raise RuntimeError(f"KV event or transfer error: {after}")
        if delta["transfers"] == expected_transfers and all(
            delta[k] > 0 for k in positive
        ):
            print("Activity:", delta)
            return delta
    raise RuntimeError(f"Incomplete KV or speculation evidence: {delta}")


def smoke(workers):
    before = snapshot(*workers)
    prefix = str(uuid.uuid4()) + " The river flows through a quiet valley." * 780
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prefix + "\nWrite the word violet."}],
        "temperature": 0,
        "max_tokens": 64,
        "stream": False,
    }
    request = urllib.request.Request(
        FRONTEND + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for _ in range(3):
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
        message = result["choices"][0]["message"]
        if not any(
            message.get(k) for k in ("content", "reasoning", "reasoning_content")
        ):
            raise RuntimeError("Empty chat response")
        print(result["usage"])
        time.sleep(2)
    activity = check_activity(workers, before, expected_transfers=3)
    return before["transfers"] + activity["transfers"]


def profile(trace, directory, concurrency, count):
    subprocess.run(
        [
            "aiperf",
            "profile",
            "--model",
            MODEL,
            "--url",
            FRONTEND,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--input-file",
            str(trace),
            "--custom-dataset-type",
            "mooncake_trace",
            "--concurrency",
            str(concurrency),
            "--request-count",
            str(count),
            "--no-allow-dataset-wrap",
            "--export-http-trace",
            "--use-server-token-count",
            "--extra-inputs",
            "ignore_eos:true",
            "--tokenizer-trust-remote-code",
            "--random-seed",
            "42",
            "--request-timeout-seconds",
            "1200",
            "--workers-max",
            "96",
            "--output-artifact-dir",
            str(directory),
            "--ui",
            "simple",
        ],
        check=True,
    )
    report = json.loads((directory / "profile_export_aiperf.json").read_text())
    valid = report["request_count"]["avg"]
    errors = report.get("error_request_count", {}).get("avg", 0)
    context = report.get("context_overflow_count", {}).get("avg", 0)
    print(f"{directory.name}: valid={valid} context={context} other={errors - context}")
    if (
        report["was_cancelled"]
        or not valid
        or valid + errors != count
        or errors != context
    ):
        raise RuntimeError(f"Invalid replay in {directory}")
    return report


def benchmark():
    # The standalone smoke test runs in the frontend image without AIPerf.
    from aiperf.transports.http_defaults import AioHttpDefaults

    if (
        version("aiperf") != "0.12.0"
        or AioHttpDefaults.get_default_kwargs()["limit"] != 1024
    ):
        raise RuntimeError("Expected AIPerf 0.12.0 with a 1,024-connection pool")
    inputs = Path("/input")
    workers = (inputs / "workers").read_text().split()
    concurrency = int((inputs / "concurrency").read_text())
    data = gzip.decompress((inputs / "trace.gz").read_bytes())
    if (
        hashlib.sha256(data).hexdigest() != TRACE_SHA256
        or len(data.splitlines()) != 3541
    ):
        raise ValueError("Expected the Git LFS agentic trace with 3,541 requests")
    root = Path(tempfile.mkdtemp(dir="/artifacts", prefix=f"c{concurrency}-"))
    print(f"Results: {root}")
    trace = Path("/tmp/agentic.jsonl")
    trace.write_bytes(data)
    transfers = smoke(workers)
    for burst in (1, 2):
        warmup = profile(trace, root / f"warmup-{burst}", concurrency, concurrency)
        transfers += warmup["request_count"]["avg"]
    # Do not charge a delayed warm-up transfer to the measured replay.
    for _ in range(20):
        before = snapshot(*workers, measured=True)
        if before["transfers"] == transfers:
            break
        time.sleep(3)
    else:
        raise RuntimeError("Warm-up transfers did not match successful requests")
    report = profile(trace, root / "main", concurrency, 3541)
    valid = report["request_count"]["avg"]
    context = report.get("context_overflow_count", {}).get("avg", 0)
    effective = report["effective_concurrency"]["p50"]
    if (valid, context) != (3411, 130) or effective < 0.98 * concurrency:
        raise RuntimeError(
            f"Unmatched trace or load: {valid=}, {context=}, {effective=}"
        )
    activity = check_activity(workers, before, expected_transfers=valid, measured=True)
    ttft = report["time_to_first_token"]["p50"]
    speed = report["output_token_throughput_per_user"]["p50"]
    total = report["output_token_throughput"]["avg"]
    passed = ttft < 5000 and speed >= 50
    summary = {
        "concurrency": concurrency,
        "effective_concurrency_p50": effective,
        "valid": valid,
        "context_rejections": context,
        "other_errors": report["error_request_count"]["avg"] - context,
        "ttft_p50_ms": ttft,
        "gen_tps_per_user_p50": speed,
        "output_tps": total,
        "output_tps_per_gpu": total / 2,
        "output_tps_over_concurrency": total / concurrency,
        "activity": activity,
        "passed": passed,
    }
    print(json.dumps(summary, indent=2))
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not passed:
        raise SystemExit("Replay missed a latency or generation target")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        smoke(sys.argv[1:])
    else:
        benchmark()
