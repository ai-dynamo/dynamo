# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIPerf multi-region cohort compiler and local / AWS-SSM synchronized runner."""

from __future__ import annotations

import base64
import concurrent.futures
import gzip
import json
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from global_router_gym.infra import ResolvedEnvironment
from global_router_gym.metrics import (
    GlobalFrontendMetricsSnapshot,
    parse_prometheus_text,
)
from global_router_gym.schema import (
    AiperfCustomSource,
    AiperfPublicSource,
    AiperfSyntheticSource,
    ExecutionTarget,
    FixedModelBinding,
    FromTraceModelBinding,
    GammaArrival,
    MixtureModelBinding,
    PoissonArrival,
    ScenarioSpec,
    SinusoidalArrival,
    TrafficStreamSpec,
)
from global_router_gym.scorecard import RequestRecord
from global_router_gym.trace_bridge import resolve_model_for_request


@dataclass
class CohortPlan:
    """One regional load-generator unit compiled from a (TrafficStreamSpec, client_region)."""

    cohort_id: str
    stream_id: str
    tenant_id: str
    credential_id: str | None
    client_region: str
    region_weight_fraction: float
    endpoint_url: str
    metrics_url: str | None
    session_header: str
    stream: TrafficStreamSpec
    aiperf_command: list[str] = field(default_factory=list)


def _primary_model_name(stream: TrafficStreamSpec) -> str:
    if isinstance(stream.model, FixedModelBinding):
        return stream.model.fixed
    if isinstance(stream.model, FromTraceModelBinding):
        return stream.model.from_trace.default
    if isinstance(stream.model, MixtureModelBinding):
        return max(stream.model.mixture, key=lambda e: e.weight).model
    return "unknown"


def build_aiperf_command(
    stream: TrafficStreamSpec,
    *,
    endpoint_url: str,
    credential_id: str | None,
    region_weight_fraction: float,
    output_dir: Path,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Compile a stream cohort into a native `aiperf profile` CLI command."""
    chat_url = endpoint_url.rstrip("/") + "/v1/chat/completions"
    cmd = [
        "aiperf",
        "profile",
        "--model",
        _primary_model_name(stream),
        "--url",
        chat_url,
        "--endpoint-type",
        "chat",
        "--artifact-dir",
        str(output_dir),
    ]

    if credential_id:
        cmd.extend(["--header", f"Authorization: Bearer {credential_id}"])

    src = stream.source
    if isinstance(src, AiperfPublicSource):
        cmd.extend(["--public-dataset", src.dataset])
        for k, v in sorted(src.filters.items()):
            cmd.extend(["--dataset-filter", f"{k}={v}"])
    elif isinstance(src, AiperfCustomSource):
        cmd.extend(
            [
                "--input-file",
                src.path,
                "--custom-dataset-type",
                src.custom_dataset_type,
            ]
        )
    elif isinstance(src, AiperfSyntheticSource):
        cmd.extend(
            [
                "--synthetic-input-tokens-mean",
                str(src.prompt_tokens_mean),
                "--output-tokens-mean",
                str(src.output_tokens_mean),
                "--num-sessions",
                str(max(1, int(round(src.num_sessions * region_weight_fraction)))),
                "--random-seed",
                str(src.seed),
            ]
        )
        if src.prompt_tokens_stddev > 0:
            cmd.extend(
                [
                    "--synthetic-input-tokens-stddev",
                    str(int(round(src.prompt_tokens_stddev))),
                ]
            )
        if src.output_tokens_stddev > 0:
            cmd.extend(
                [
                    "--output-tokens-stddev",
                    str(int(round(src.output_tokens_stddev))),
                ]
            )

    exec_spec = stream.execution
    if exec_spec.mode == "fixed_schedule":
        cmd.append("--fixed-schedule")
    elif exec_spec.mode == "fixed_concurrency" and exec_spec.max_concurrency:
        cmd.extend(
            [
                "--concurrency",
                str(
                    max(
                        1,
                        int(round(exec_spec.max_concurrency * region_weight_fraction)),
                    )
                ),
            ]
        )
    elif exec_spec.session_arrival is not None:
        arr = exec_spec.session_arrival
        if isinstance(arr, (PoissonArrival, GammaArrival)):
            scaled_rate = max(0.05, arr.rate_per_sec * region_weight_fraction)
            cmd.extend(["--request-rate", f"{scaled_rate:.3f}"])
            if isinstance(arr, GammaArrival):
                cmd.extend(["--request-rate-mode", "gamma"])
        elif isinstance(arr, SinusoidalArrival):
            scaled_rate = max(0.05, arr.base_rate_per_sec * region_weight_fraction)
            cmd.extend(["--request-rate", f"{scaled_rate:.3f}"])

    if extra_args:
        cmd.extend(extra_args)
    return cmd


def compile_cohort_plans(
    spec: ScenarioSpec,
    env: ResolvedEnvironment,
    target: ExecutionTarget,
    artifact_root: Path,
) -> list[CohortPlan]:
    """Expand ScenarioSpec streams across client_regions into runnable CohortPlans."""
    tenants = {t.id: t for t in spec.tenants}
    extra_args = target.live.aiperf.extra_args if target.live else []
    plans: list[CohortPlan] = []

    for stream in spec.traffic.streams:
        tenant = tenants[stream.tenant]
        total_weight = sum(stream.client_regions.values())
        for region, weight in stream.client_regions.items():
            frac = weight / total_weight
            cohort_id = f"{stream.id}__{region}"
            url = env.resolve_endpoint_url(spec, stream.endpoint, region)
            metrics_url = env.metrics_urls.get(region) or (url.rstrip("/") + "/metrics")
            cmd = build_aiperf_command(
                stream,
                endpoint_url=url,
                credential_id=tenant.credential_id,
                region_weight_fraction=frac,
                output_dir=artifact_root / cohort_id,
                extra_args=extra_args,
            )
            plans.append(
                CohortPlan(
                    cohort_id=cohort_id,
                    stream_id=stream.id,
                    tenant_id=tenant.id,
                    credential_id=tenant.credential_id,
                    client_region=region,
                    region_weight_fraction=frac,
                    endpoint_url=url,
                    metrics_url=metrics_url,
                    session_header=stream.session_header,
                    stream=stream,
                    aiperf_command=cmd,
                )
            )
    return plans


def _build_worker_job_payload(
    plans: list[CohortPlan],
    *,
    duration_ms: float,
    start_at_epoch: float,
    timeout_sec: float,
    max_sessions_per_cohort: int | None = None,
) -> dict[str, Any]:
    """Build a self-contained JSON job specification for closed-loop SSE execution."""
    cohorts_payload: list[dict[str, Any]] = []
    for plan in plans:
        stream = plan.stream
        src = stream.source
        if isinstance(src, AiperfSyntheticSource):
            num_sessions = max(
                1, int(round(src.num_sessions * plan.region_weight_fraction))
            )
            turns = src.turns_per_session
            prompt_tokens = src.prompt_tokens_mean
            prompt_tokens_stddev = src.prompt_tokens_stddev
            output_tokens = src.output_tokens_mean
            output_tokens_stddev = src.output_tokens_stddev
            shared_prefix_ratio = src.shared_prefix_ratio
            tool_wait_ms = src.tool_wait_ms_mean
            seed = src.seed
        else:
            num_sessions = max(
                1,
                int(
                    round(
                        (stream.execution.num_sessions or 10)
                        * plan.region_weight_fraction
                    )
                ),
            )
            turns = 4
            prompt_tokens = 256
            prompt_tokens_stddev = 0.0
            output_tokens = 32
            output_tokens_stddev = 0.0
            shared_prefix_ratio = 0.7
            tool_wait_ms = 100.0
            seed = 42

        if max_sessions_per_cohort is not None:
            num_sessions = min(num_sessions, max_sessions_per_cohort)

        # Resolve per-session models deterministically upfront so remote worker has zero dependencies
        rng = random.Random(seed)
        session_models: dict[str, str] = {}
        sessions: list[dict[str, Any]] = []
        arr = stream.execution.session_arrival
        if isinstance(arr, (PoissonArrival, GammaArrival)):
            rate = max(0.1, arr.rate_per_sec * plan.region_weight_fraction)
        elif isinstance(arr, SinusoidalArrival):
            rate = max(0.1, arr.base_rate_per_sec * plan.region_weight_fraction)
        else:
            rate = 1.0

        t_offset_ms = 0.0
        for s_idx in range(num_sessions):
            sid = f"{plan.cohort_id}-s{s_idx:04d}"
            if s_idx > 0:
                t_offset_ms += rng.expovariate(rate) * 1000.0
            if t_offset_ms > duration_ms:
                break
            turn_models = [
                resolve_model_for_request(
                    stream.model,
                    rng,
                    session_model_cache=session_models,
                    session_id=sid,
                )
                for _ in range(turns)
            ]
            if prompt_tokens_stddev > 0:
                sampled_isl = int(round(rng.gauss(prompt_tokens, prompt_tokens_stddev)))
                lo = max(16, int(round(prompt_tokens * 0.25)))
                hi = max(lo + 16, int(round(prompt_tokens * 3.0)))
                req_isl = max(lo, min(hi, sampled_isl))
            else:
                req_isl = prompt_tokens
            if output_tokens_stddev > 0:
                sampled_osl = int(round(rng.gauss(output_tokens, output_tokens_stddev)))
                req_osl = max(1, min(1024, sampled_osl))
            else:
                req_osl = max(1, output_tokens)
            sessions.append(
                {
                    "session_id": sid,
                    "session_idx": s_idx,
                    "start_offset_ms": round(t_offset_ms, 2),
                    "turn_models": turn_models,
                    "max_tokens": min(1024, max(1, req_osl)),
                    "prompt_tokens": max(16, req_isl),
                    "shared_prefix_ratio": shared_prefix_ratio,
                    "tool_wait_ms": tool_wait_ms,
                }
            )

        cohorts_payload.append(
            {
                "cohort_id": plan.cohort_id,
                "stream_id": plan.stream_id,
                "tenant_id": plan.tenant_id,
                "credential_id": plan.credential_id,
                "client_region": plan.client_region,
                "endpoint_url": plan.endpoint_url,
                "metrics_url": plan.metrics_url,
                "session_header": plan.session_header,
                "sessions": sessions,
            }
        )

    return {
        "start_at_epoch": start_at_epoch,
        "duration_ms": duration_ms,
        "timeout_sec": timeout_sec,
        "cohorts": cohorts_payload,
    }


# Self-contained stdlib-only Python 3 worker script for closed-loop SSE execution
# (runs identically locally or over AWS SSM on regional bastions).
_REMOTE_SSE_WORKER_SCRIPT = r"""
import concurrent.futures
import json
import random
import sys
import time
import urllib.error
import urllib.request

_VOCAB = (
    "invoice", "shipment", "refund", "account", "billing", "latency", "upgrade",
    "renewal", "security", "network", "support", "warranty", "schedule", "delivery",
    "payment", "policy", "access", "portal", "service", "cluster", "region",
    "gateway", "balance", "credit", "ticket", "status", "alert", "review",
    "confirm", "update", "report", "metric", "order", "routing", "queue", "batch",
)

def build_prompt(sess, turn_idx):
    target_tokens = int(sess.get("prompt_tokens") or max(16, int(sess.get("prompt_chars", 128)) // 4))
    shared_ratio = float(sess.get("shared_prefix_ratio", 0.0))
    # Reserve ~28 tokens for chat template + instruction framing; ~1 token per space-delimited word.
    body_words = max(8, target_tokens - 28)
    shared_words = int(body_words * max(0.0, min(1.0, shared_ratio)))
    unique_words = body_words - shared_words
    seed_val = int(sess.get("session_idx", 0)) * 1009 + turn_idx * 97 + 13
    rng = random.Random(seed_val)
    parts = []
    if shared_words > 0:
        srng = random.Random(int(sess.get("session_idx", 0)) * 31 + 7)
        parts.append(" ".join(srng.choice(_VOCAB) for _ in range(shared_words)))
    if unique_words > 0:
        parts.append(" ".join(rng.choice(_VOCAB) for _ in range(unique_words)))
    body = " ".join(parts)
    if turn_idx == 0 and shared_ratio == 0.0:
        return f"Classify request {sess['session_id']}: {body}. Return label:"
    return f"[session={sess['session_id']}] {body} turn={turn_idx}: respond briefly."

def scrape(url, timeout):
    if not url:
        return ""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        # Keep only dynamo_global_frontend_* non-bucket series so remote SSM payloads stay compact.
        lines = [
            ln for ln in text.splitlines()
            if ln.startswith("dynamo_global_frontend_") and "_bucket" not in ln
        ]
        return "\n".join(lines)
    except Exception:
        return ""

def send_turn(base_url, model, session_id, session_header, credential_id, prompt_text, max_tokens, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if session_header != "none" and session_id:
        headers["x-dynamo-session-id"] = session_id
    if credential_id:
        headers["Authorization"] = "Bearer " + credential_id

    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.monotonic()
    first_tok_t = None
    last_tok_t = None
    chunk_times = []
    out_tokens = 0
    usage_prompt = None
    usage_completion = None
    status = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except Exception:
                    continue
                usage = evt.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        usage_prompt = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        usage_completion = int(usage["completion_tokens"])
                choices = evt.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    has_content = bool(delta.get("content") or delta.get("reasoning_content"))
                    if has_content or choices[0].get("finish_reason") is None:
                        now = time.monotonic()
                        if first_tok_t is None:
                            first_tok_t = now
                        else:
                            chunk_times.append((now - last_tok_t) * 1000.0)
                        last_tok_t = now
                        if has_content:
                            out_tokens += 1
        t_end = time.monotonic()
        effective_out = usage_completion if usage_completion is not None else out_tokens
        ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else (t_end - t0) * 1000.0
        itl_ms = (sum(chunk_times) / len(chunk_times)) if chunk_times else None
        return {
            "ok": status == 200 and effective_out > 0,
            "status_code": status,
            "ttft_ms": round(ttft_ms, 3),
            "itl_ms": round(itl_ms, 3) if itl_ms is not None else None,
            "e2e_ms": round((t_end - t0) * 1000.0, 3),
            "input_tokens": usage_prompt,
            "output_tokens": effective_out,
            "error": None if (status == 200 and effective_out > 0) else f"status={status} out={effective_out}",
        }
    except Exception as exc:
        t_end = time.monotonic()
        code = getattr(exc, "code", None)
        return {
            "ok": False,
            "status_code": code,
            "ttft_ms": None,
            "itl_ms": None,
            "e2e_ms": round((t_end - t0) * 1000.0, 3),
            "input_tokens": None,
            "output_tokens": 0,
            "error": str(exc),
        }

def run_session(cohort, sess, run_start_mono, deadline_mono, timeout):
    target_mono = run_start_mono + sess["start_offset_ms"] / 1000.0
    wait_s = target_mono - time.monotonic()
    if wait_s > 0:
        time.sleep(wait_s)
    records = []
    for idx, model in enumerate(sess["turn_models"]):
        if time.monotonic() > deadline_mono:
            break
        prompt = build_prompt(sess, idx)
        res = send_turn(
            cohort["endpoint_url"],
            model,
            sess["session_id"],
            cohort["session_header"],
            cohort["credential_id"],
            prompt,
            sess["max_tokens"],
            timeout,
        )
        if res.get("input_tokens") is None:
            res["input_tokens"] = int(sess.get("prompt_tokens") or max(1, len(prompt) // 4))
        res.update({
            "stream_id": cohort["stream_id"],
            "tenant_id": cohort["tenant_id"],
            "client_region": cohort["client_region"],
            "model": model,
            "session_id": sess["session_id"],
        })
        records.append(res)
        if not res["ok"]:
            break
        if idx + 1 < len(sess["turn_models"]) and sess["tool_wait_ms"] > 0:
            time.sleep(min(sess["tool_wait_ms"] / 1000.0, max(0.0, deadline_mono - time.monotonic())))
    return records

def main():
    job = json.loads(sys.stdin.read())
    metrics_urls = sorted({c["metrics_url"] for c in job["cohorts"] if c.get("metrics_url")})
    before_metrics = {u: scrape(u, 10.0) for u in metrics_urls}

    now_epoch = time.time()
    if job["start_at_epoch"] > now_epoch:
        time.sleep(job["start_at_epoch"] - now_epoch)

    run_start_mono = time.monotonic()
    deadline_mono = run_start_mono + job["duration_ms"] / 1000.0
    all_records = []
    tasks = []
    total_sessions = sum(len(c["sessions"]) for c in job["cohorts"])
    workers = min(256, max(32, total_sessions))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for cohort in job["cohorts"]:
            for sess in cohort["sessions"]:
                tasks.append(pool.submit(run_session, cohort, sess, run_start_mono, deadline_mono, job["timeout_sec"]))
        for fut in concurrent.futures.as_completed(tasks):
            all_records.extend(fut.result())

    after_metrics = {u: scrape(u, 10.0) for u in metrics_urls}
    print(json.dumps({
        "records": all_records,
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
    }))

if __name__ == "__main__":
    main()
"""


@dataclass
class DriverRunOutput:
    records: list[RequestRecord]
    before_metrics: GlobalFrontendMetricsSnapshot
    after_metrics: GlobalFrontendMetricsSnapshot
    before_metrics_by_region: dict[str, GlobalFrontendMetricsSnapshot] = field(
        default_factory=dict
    )
    after_metrics_by_region: dict[str, GlobalFrontendMetricsSnapshot] = field(
        default_factory=dict
    )
    raw_outputs: dict[str, Any] = field(default_factory=dict)


def _merge_snapshots(raw_map: dict[str, str]) -> GlobalFrontendMetricsSnapshot:
    samples = []
    for text in raw_map.values():
        if text:
            samples.extend(parse_prometheus_text(text).samples)
    return GlobalFrontendMetricsSnapshot(samples=samples)


def _records_from_dicts(items: list[dict[str, Any]]) -> list[RequestRecord]:
    return [
        RequestRecord(
            stream_id=item["stream_id"],
            tenant_id=item["tenant_id"],
            client_region=item["client_region"],
            model=item["model"],
            session_id=item.get("session_id"),
            ok=bool(item["ok"]),
            status_code=item.get("status_code"),
            ttft_ms=item.get("ttft_ms"),
            itl_ms=item.get("itl_ms"),
            e2e_ms=item.get("e2e_ms"),
            input_tokens=int(item.get("input_tokens", 0)),
            output_tokens=int(item.get("output_tokens", 0)),
            error=item.get("error"),
        )
        for item in items
    ]


def run_cohorts_local(
    plans: list[CohortPlan],
    *,
    duration_ms: float,
    start_barrier_sec: float,
    timeout_sec: float,
    use_builtin_http_fallback: bool = False,
    max_sessions_per_cohort: int | None = None,
) -> DriverRunOutput:
    """Execute compiled cohorts locally via `aiperf` (if installed) or built-in SSE worker."""
    aiperf_bin = shutil.which("aiperf")
    if aiperf_bin and not use_builtin_http_fallback:
        # Execute native aiperf profile per cohort in parallel after barrier
        start_at = time.time() + start_barrier_sec
        return _run_native_aiperf_local(
            plans, start_at=start_at, timeout_sec=timeout_sec
        )

    start_at = time.time() + start_barrier_sec
    payload = _build_worker_job_payload(
        plans,
        duration_ms=duration_ms,
        start_at_epoch=start_at,
        timeout_sec=timeout_sec,
        max_sessions_per_cohort=max_sessions_per_cohort,
    )
    proc = subprocess.run(
        ["python3", "-c", _REMOTE_SSE_WORKER_SCRIPT],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    before_map = parsed.get("before_metrics", {})
    after_map = parsed.get("after_metrics", {})
    url_to_regions: dict[str, set[str]] = {}
    for p in plans:
        if p.metrics_url:
            url_to_regions.setdefault(p.metrics_url, set()).add(p.client_region)
    before_by_region: dict[str, GlobalFrontendMetricsSnapshot] = {}
    after_by_region: dict[str, GlobalFrontendMetricsSnapshot] = {}
    for url, regions in url_to_regions.items():
        for reg in regions:
            if url in before_map:
                before_by_region[reg] = _merge_snapshots({url: before_map[url]})
            if url in after_map:
                after_by_region[reg] = _merge_snapshots({url: after_map[url]})
    return DriverRunOutput(
        records=_records_from_dicts(parsed["records"]),
        before_metrics=_merge_snapshots(before_map),
        after_metrics=_merge_snapshots(after_map),
        before_metrics_by_region=before_by_region,
        after_metrics_by_region=after_by_region,
        raw_outputs={
            "driver": "builtin_sse_local",
            "plans": [p.aiperf_command for p in plans],
        },
    )


def _run_native_aiperf_local(
    plans: list[CohortPlan],
    *,
    start_at: float,
    timeout_sec: float,
) -> DriverRunOutput:
    """Launch native `aiperf profile` commands synchronized at `start_at`."""
    before_raw: dict[str, str] = {}
    for p in plans:
        if p.metrics_url and p.metrics_url not in before_raw:
            try:
                with urllib.request.urlopen(p.metrics_url, timeout=10.0) as resp:
                    before_raw[p.metrics_url] = resp.read().decode(
                        "utf-8", errors="replace"
                    )
            except (OSError, urllib.error.URLError):
                before_raw[p.metrics_url] = ""

    wait_s = start_at - time.time()
    if wait_s > 0:
        time.sleep(wait_s)

    def _exec_one(
        plan: CohortPlan,
    ) -> tuple[CohortPlan, subprocess.CompletedProcess[str]]:
        proc = subprocess.run(
            plan.aiperf_command,
            capture_output=True,
            text=True,
            timeout=max(timeout_sec * 4, 300.0),
        )
        return plan, proc

    records: list[RequestRecord] = []
    raw_cmds: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(plans))) as pool:
        for plan, proc in pool.map(_exec_one, plans):
            raw_cmds[plan.cohort_id] = {
                "command": plan.aiperf_command,
                "returncode": proc.returncode,
            }
            # Parse AIPerf export JSON if present in artifact_dir
            art_idx = plan.aiperf_command.index("--artifact-dir") + 1
            art_dir = Path(plan.aiperf_command[art_idx])
            profile_json = art_dir / "profile_export_aiperf.json"
            if profile_json.is_file():
                data = json.loads(profile_json.read_text(encoding="utf-8"))
                req_count = int(data.get("request_count", {}).get("avg", 0) or 0)
                ttft = data.get("time_to_first_token", {}).get("avg")
                itl = data.get("inter_token_latency", {}).get("avg")
                e2e = data.get("request_latency", {}).get("avg")
                for i in range(max(1, req_count)):
                    records.append(
                        RequestRecord(
                            stream_id=plan.stream_id,
                            tenant_id=plan.tenant_id,
                            client_region=plan.client_region,
                            model=_primary_model_name(plan.stream),
                            session_id=f"{plan.cohort_id}-{i}",
                            ok=proc.returncode == 0,
                            ttft_ms=ttft,
                            itl_ms=itl,
                            e2e_ms=e2e,
                        )
                    )

    after_raw: dict[str, str] = {}
    for url in before_raw:
        try:
            with urllib.request.urlopen(url, timeout=10.0) as resp:
                after_raw[url] = resp.read().decode("utf-8", errors="replace")
        except (OSError, urllib.error.URLError):
            after_raw[url] = ""

    return DriverRunOutput(
        records=records,
        before_metrics=_merge_snapshots(before_raw),
        after_metrics=_merge_snapshots(after_raw),
        raw_outputs={"driver": "aiperf_local", "cohorts": raw_cmds},
    )


def run_cohorts_aws_ssm(
    plans: list[CohortPlan],
    env: ResolvedEnvironment,
    *,
    duration_ms: float,
    start_barrier_sec: float,
    timeout_sec: float,
    max_sessions_per_cohort: int | None = None,
) -> DriverRunOutput:
    """Dispatch regional cohorts onto AWS bastions in each region via SSM with synchronized start."""
    plans_by_region: dict[str, list[CohortPlan]] = {}
    for plan in plans:
        plans_by_region.setdefault(plan.client_region, []).append(plan)

    missing = [r for r in plans_by_region if r not in env.bastion_instances]
    if missing:
        raise RuntimeError(
            f"aws_ssm coordinator requires bastion instances for regions {missing}; "
            f"discovered={env.bastion_instances}"
        )

    start_at = time.time() + start_barrier_sec
    script_gz_b64 = base64.b64encode(
        gzip.compress(_REMOTE_SSE_WORKER_SCRIPT.encode("utf-8"))
    ).decode("ascii")

    def _ssm_run_sync(region: str, instance_id: str, command: str) -> str:
        resp = subprocess.run(
            [
                "aws",
                "ssm",
                "send-command",
                "--region",
                region,
                "--instance-ids",
                instance_id,
                "--document-name",
                "AWS-RunShellScript",
                "--parameters",
                json.dumps({"commands": [command]}),
                "--output",
                "json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cid = json.loads(resp.stdout)["Command"]["CommandId"]
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            inv = subprocess.run(
                [
                    "aws",
                    "ssm",
                    "get-command-invocation",
                    "--region",
                    region,
                    "--command-id",
                    cid,
                    "--instance-id",
                    instance_id,
                    "--output",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            if inv.returncode == 0:
                d = json.loads(inv.stdout)
                st = d.get("Status")
                if st == "Success":
                    return d.get("StandardOutputContent", "")
                if st not in ("Pending", "InProgress", "Delayed"):
                    raise RuntimeError(
                        f"SSM helper {cid} failed: {st}: {d.get('StandardErrorContent', '')}"
                    )
            time.sleep(1.0)
        raise TimeoutError(f"SSM helper {cid} timed out")

    dispatched: list[tuple[str, str, str]] = []  # (region, instance_id, command_id)
    for region, region_plans in plans_by_region.items():
        instance_id = env.bastion_instances[region]
        payload = _build_worker_job_payload(
            region_plans,
            duration_ms=duration_ms,
            start_at_epoch=start_at,
            timeout_sec=timeout_sec,
            max_sessions_per_cohort=max_sessions_per_cohort,
        )
        job_gz_b64 = base64.b64encode(
            gzip.compress(json.dumps(payload).encode("utf-8"))
        ).decode("ascii")
        shell_cmd = (
            f"python3 -c 'import base64,gzip,subprocess,sys; "
            f's=gzip.decompress(base64.b64decode("{script_gz_b64}")).decode(); '
            f'j=gzip.decompress(base64.b64decode("{job_gz_b64}")); '
            f'p=subprocess.run(["python3","-c",s],input=j,capture_output=True); '
            f'open("/tmp/gr_gym_out.json","wb").write(p.stdout); '
            f"sys.stderr.buffer.write(p.stderr); "
            f'b=base64.b64encode(gzip.compress(p.stdout)).decode("ascii") if p.returncode == 0 else ""; '
            f'open("/tmp/gr_gym_out.b64","w").write(b) if p.returncode == 0 else None; '
            f'sys.stdout.write(("GZIP_B64:" + b) if len(b) <= 20000 else ("GZIP_FILE:/tmp/gr_gym_out.b64:" + str(len(b)))) if p.returncode == 0 else None; '
            f"sys.exit(p.returncode)'"
        )
        send_resp = subprocess.run(
            [
                "aws",
                "ssm",
                "send-command",
                "--region",
                region,
                "--instance-ids",
                instance_id,
                "--document-name",
                "AWS-RunShellScript",
                "--parameters",
                json.dumps({"commands": [shell_cmd]}),
                "--output",
                "json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cmd_id = json.loads(send_resp.stdout)["Command"]["CommandId"]
        dispatched.append((region, instance_id, cmd_id))

    # Poll all regional SSM commands to completion
    all_records: list[RequestRecord] = []
    before_raw: dict[str, str] = {}
    after_raw: dict[str, str] = {}
    before_by_region: dict[str, GlobalFrontendMetricsSnapshot] = {}
    after_by_region: dict[str, GlobalFrontendMetricsSnapshot] = {}
    ssm_meta: dict[str, Any] = {}

    poll_deadline = (
        time.monotonic()
        + (duration_ms / 1000.0)
        + start_barrier_sec
        + timeout_sec
        + 120.0
    )
    pending = list(dispatched)
    while pending and time.monotonic() < poll_deadline:
        still_pending = []
        for region, instance_id, cmd_id in pending:
            inv = subprocess.run(
                [
                    "aws",
                    "ssm",
                    "get-command-invocation",
                    "--region",
                    region,
                    "--command-id",
                    cmd_id,
                    "--instance-id",
                    instance_id,
                    "--output",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            if inv.returncode != 0:
                still_pending.append((region, instance_id, cmd_id))
                continue
            data = json.loads(inv.stdout)
            status = data.get("Status")
            if status in ("Pending", "InProgress", "Delayed"):
                still_pending.append((region, instance_id, cmd_id))
                continue
            ssm_meta[region] = {
                "instance_id": instance_id,
                "command_id": cmd_id,
                "status": status,
                "stderr": data.get("StandardErrorContent", "")[-500:],
            }
            if status != "Success":
                raise RuntimeError(
                    f"SSM command {cmd_id} in {region} failed with status={status}: "
                    f"{data.get('StandardErrorContent', '')}"
                )
            stdout = data.get("StandardOutputContent", "").strip()
            if stdout.startswith("GZIP_B64:"):
                raw_json = gzip.decompress(
                    base64.b64decode(stdout[len("GZIP_B64:") :])
                ).decode("utf-8")
                parsed = json.loads(raw_json)
            elif stdout.startswith("GZIP_FILE:"):
                _, remote_path, total_len_str = stdout.split(":", 2)
                total_len = int(total_len_str)
                chunks: list[str] = []
                step = 18000
                for offset in range(0, total_len, step):
                    chunk = _ssm_run_sync(
                        region,
                        instance_id,
                        f'python3 -c "s=open({remote_path!r}).read(); print(s[{offset}:{offset + step}], end=str())"',
                    )
                    chunks.append(chunk)
                raw_json = gzip.decompress(base64.b64decode("".join(chunks))).decode(
                    "utf-8"
                )
                parsed = json.loads(raw_json)
            else:
                parsed = json.loads(stdout)
            all_records.extend(_records_from_dicts(parsed["records"]))
            reg_before = parsed.get("before_metrics", {})
            reg_after = parsed.get("after_metrics", {})
            before_by_region[region] = _merge_snapshots(reg_before)
            after_by_region[region] = _merge_snapshots(reg_after)
            for url, text in reg_before.items():
                before_raw[f"{region}:{url}"] = text
            for url, text in reg_after.items():
                after_raw[f"{region}:{url}"] = text
        pending = still_pending
        if pending:
            time.sleep(2.0)

    if pending:
        raise TimeoutError(f"Timed out waiting for SSM cohort commands: {pending}")

    return DriverRunOutput(
        records=all_records,
        before_metrics=_merge_snapshots(before_raw),
        after_metrics=_merge_snapshots(after_raw),
        before_metrics_by_region=before_by_region,
        after_metrics_by_region=after_by_region,
        raw_outputs={
            "driver": "aws_ssm_regional",
            "ssm": ssm_meta,
            "aiperf_plans": {p.cohort_id: p.aiperf_command for p in plans},
        },
    )
