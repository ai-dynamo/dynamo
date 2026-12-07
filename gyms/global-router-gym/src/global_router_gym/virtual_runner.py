# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Virtual-clock multi-DGD fleet runner backed by production `dynamo-global-router`."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from global_router_gym.loaders import dump_eval_report
from global_router_gym.schema import (
    AffinityStoreOutageEvent,
    AiperfCustomSource,
    AiperfSyntheticSource,
    EvalReport,
    EventExecutionRecord,
    ExecutionTarget,
    GammaArrival,
    LinkDegradeEvent,
    PoissonArrival,
    PoolOutageEvent,
    PoolRestoreEvent,
    PoolScaleEvent,
    PoolSpec,
    RelayDropEvent,
    RunProvenance,
    ScenarioSpec,
    SinusoidalArrival,
    TrafficStreamSpec,
)
from global_router_gym.scorecard import RequestRecord, build_eval_report
from global_router_gym.trace_bridge import resolve_model_for_request
from global_router_gym.validation import validate_scenario_for_target

# Approximate per-worker prefill/decode tokens/sec by GPU class for virtual-clock replay.
_GPU_THROUGHPUT_PROFILES: dict[str, tuple[float, float]] = {
    "gb200": (45_000.0, 260.0),
    "b200": (38_000.0, 220.0),
    "h200": (26_000.0, 175.0),
    "h100": (20_000.0, 150.0),
    "a100": (12_000.0, 100.0),
    "l40s": (10_000.0, 90.0),
    "cpu": (16_000.0, 160.0),
}


def _pool_throughput(pool: PoolSpec) -> tuple[float, float]:
    hw = (pool.engine.hardware or "h100_sxm").lower()
    base_prefill, base_decode = (18_000.0, 140.0)
    for prefix, prof in _GPU_THROUGHPUT_PROFILES.items():
        if prefix in hw:
            base_prefill, base_decode = prof
            break
    workers = max(1, pool.engine.replicas)
    speedup = max(0.1, pool.engine.speedup_ratio)
    return base_prefill * workers * speedup, base_decode * speedup


def _find_sim_binary() -> Path:
    """Locate or build the Rust `global-router-sim` binary."""
    env_bin = os.environ.get("GLOBAL_ROUTER_SIM_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

    gym_root = Path(__file__).resolve().parents[2]
    sim_dir = gym_root / "sim-engine"
    for profile in ("release", "debug"):
        cand = sim_dir / "target" / profile / "global-router-sim"
        if cand.is_file():
            return cand

    which_bin = shutil.which("global-router-sim")
    if which_bin:
        return Path(which_bin)

    manifest = sim_dir / "Cargo.toml"
    if manifest.is_file():
        cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
        subprocess.run(
            [cargo, "build", "--release", "--manifest-path", str(manifest)],
            check=True,
        )
        built = sim_dir / "target" / "release" / "global-router-sim"
        if built.is_file():
            return built

    raise FileNotFoundError(
        "Could not locate or build `global-router-sim`. "
        "Build it with `cargo build --release --manifest-path gyms/global-router-gym/sim-engine/Cargo.toml`."
    )


def _session_prefix_hashes(
    session_id: str, turn_idx: int, input_tokens: int, block_size: int
) -> list[int]:
    """Generate deterministic growing prefix block hashes so repeat turns hit KV prefix cache."""
    num_blocks = max(1, math.ceil(input_tokens / max(1, block_size)))
    hashes: list[int] = []
    # Shared session prefix grows across turns: blocks 0..(base) stay identical across turns!
    for blk in range(num_blocks):
        key = (
            f"{session_id}:blk:{blk}"
            if blk < max(1, num_blocks - 2)
            else f"{session_id}:t{turn_idx}:blk:{blk}"
        )
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        hashes.append(int.from_bytes(digest, "little"))
    return hashes


def _generate_stream_sessions(
    stream: TrafficStreamSpec,
    *,
    credential_id: str | None,
    duration_ms: float,
    block_size: int,
    max_sessions_per_cohort: int | None = None,
    start_offset_ms: float = 0.0,
    rate_multiplier: float = 1.0,
    id_prefix: str = "",
) -> list[dict[str, Any]]:
    """Compile a TrafficStreamSpec into deterministic closed-loop SimSessions."""
    src = stream.source
    total_weight = sum(stream.client_regions.values())
    sessions: list[dict[str, Any]] = []

    for region_idx, (region, weight) in enumerate(
        sorted(stream.client_regions.items())
    ):
        frac = weight / total_weight
        if isinstance(src, AiperfSyntheticSource):
            seed = src.seed + region_idx * 997 + (17 if id_prefix else 0)
            num_sessions = max(1, int(round(src.num_sessions * frac * rate_multiplier)))
            turns_count = src.turns_per_session
            prompt_mean = src.prompt_tokens_mean
            output_mean = src.output_tokens_mean
            tool_wait_mean = src.tool_wait_ms_mean
        elif isinstance(src, AiperfCustomSource) and Path(src.path).is_file():
            # Load session turns directly from an agentic_mooncake / custom JSONL file
            sessions.extend(
                _load_sessions_from_jsonl(
                    Path(src.path),
                    stream=stream,
                    credential_id=credential_id,
                    region=region,
                    block_size=block_size,
                    max_sessions=max_sessions_per_cohort,
                )
            )
            continue
        else:
            seed = 42 + region_idx * 997
            num_sessions = max(
                1,
                int(
                    round(
                        (stream.execution.num_sessions or 20) * frac * rate_multiplier
                    )
                ),
            )
            turns_count = 4
            prompt_mean = 512
            output_mean = 64
            tool_wait_mean = 150.0

        if max_sessions_per_cohort is not None:
            num_sessions = min(num_sessions, max_sessions_per_cohort)

        rng = random.Random(seed)
        session_model_cache: dict[str, str] = {}
        arr = stream.execution.session_arrival
        if isinstance(arr, (PoissonArrival, GammaArrival)):
            base_rate = max(0.05, arr.rate_per_sec * frac * rate_multiplier)
        elif isinstance(arr, SinusoidalArrival):
            base_rate = max(0.05, arr.base_rate_per_sec * frac * rate_multiplier)
        else:
            base_rate = max(0.2, (num_sessions / max(1.0, duration_ms / 1000.0)))

        t_ms = start_offset_ms
        for s_idx in range(num_sessions):
            if s_idx > 0:
                if isinstance(arr, GammaArrival):
                    mean_gap = 1000.0 / base_rate
                    shape = max(0.2, 1.0 / max(0.05, arr.cv * arr.cv))
                    t_ms += rng.gammavariate(shape, mean_gap / shape)
                elif isinstance(arr, SinusoidalArrival):
                    phase = (
                        2.0 * math.pi * (t_ms / max(1.0, arr.period_ms)) + arr.phase_rad
                    )
                    inst_rate = max(
                        0.05,
                        (
                            arr.base_rate_per_sec
                            + arr.amplitude_per_sec * math.sin(phase)
                        )
                        * frac
                        * rate_multiplier,
                    )
                    t_ms += rng.expovariate(inst_rate) * 1000.0
                else:
                    t_ms += rng.expovariate(base_rate) * 1000.0
            if t_ms > duration_ms:
                break

            sid = f"{id_prefix}{stream.id}__{region}__s{s_idx:04d}"
            turns: list[dict[str, Any]] = []
            running_prompt = prompt_mean
            for turn_idx in range(turns_count):
                model = resolve_model_for_request(
                    stream.model,
                    rng,
                    session_model_cache=session_model_cache,
                    session_id=sid,
                )
                in_toks = max(16, int(running_prompt))
                out_toks = max(8, int(rng.uniform(0.7, 1.3) * output_mean))
                wait_ms = max(0.0, rng.uniform(0.6, 1.4) * tool_wait_mean)
                turns.append(
                    {
                        "model": model,
                        "input_tokens": in_toks,
                        "output_tokens": out_toks,
                        "prefix_hashes": _session_prefix_hashes(
                            sid, turn_idx, in_toks, block_size
                        ),
                        "tool_wait_ms": round(wait_ms, 2),
                    }
                )
                # Multi-turn agentic context growth
                running_prompt = min(prompt_mean * 3, running_prompt + out_toks + 64)

            sessions.append(
                {
                    "session_id": sid,
                    "stream_id": stream.id,
                    "tenant_id": stream.tenant,
                    "credential_id": credential_id,
                    "client_region": region,
                    "start_ms": round(t_ms, 2),
                    "use_session_header": stream.session_header != "none",
                    "turns": turns,
                }
            )
    return sessions


def _load_sessions_from_jsonl(
    path: Path,
    *,
    stream: TrafficStreamSpec,
    credential_id: str | None,
    region: str,
    block_size: int,
    max_sessions: int | None,
) -> list[dict[str, Any]]:
    rng = random.Random(42)
    cache: dict[str, str] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    starts: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "block_size" in row and "input_length" not in row:
                continue
            sid = str(row.get("session_id") or f"trace-s{idx}")
            in_toks = int(row.get("input_length", 256))
            out_toks = int(row.get("output_length", 32))
            model = resolve_model_for_request(
                stream.model,
                rng,
                trace_model=row.get("model"),
                session_model_cache=cache,
                session_id=sid,
            )
            hashes = row.get("hash_ids") or _session_prefix_hashes(
                sid, len(grouped.get(sid, [])), in_toks, block_size
            )
            ts = float(row.get("timestamp", idx * 50.0))
            starts.setdefault(sid, ts)
            grouped.setdefault(sid, []).append(
                {
                    "model": model,
                    "input_tokens": in_toks,
                    "output_tokens": out_toks,
                    "prefix_hashes": [int(h) for h in hashes],
                    "tool_wait_ms": float(row.get("delay", 100.0)),
                }
            )
            if max_sessions is not None and len(grouped) >= max_sessions:
                break

    return [
        {
            "session_id": sid,
            "stream_id": stream.id,
            "tenant_id": stream.tenant,
            "credential_id": credential_id,
            "client_region": region,
            "start_ms": starts[sid],
            "use_session_header": stream.session_header != "none",
            "turns": turns,
        }
        for sid, turns in grouped.items()
    ]


def compile_sim_config(
    spec: ScenarioSpec,
    target: ExecutionTarget,
    *,
    max_sessions_per_cohort: int | None = None,
    duration_override_ms: float | None = None,
) -> dict[str, Any]:
    """Compile a ScenarioSpec + virtual_replay ExecutionTarget into Rust `SimConfig` JSON."""
    assert target.virtual_replay is not None
    vr = target.virtual_replay
    duration_ms = (
        duration_override_ms if duration_override_ms is not None else spec.duration_ms
    )
    block_size = 64
    tenants = {t.id: t for t in spec.tenants}

    pools_payload = []
    for pool in spec.fleet.pools:
        prefill_tps, decode_tps = _pool_throughput(pool)
        max_conc = pool.max_concurrency or (
            pool.engine.max_sequences * pool.engine.replicas
        )
        kv_blocks = pool.engine.kv_cache.num_gpu_blocks or 16_384
        pools_payload.append(
            {
                "id": pool.id,
                "region": pool.region,
                "model": pool.model,
                "workers": pool.engine.replicas,
                "max_concurrency": max_conc,
                "kv_cache_blocks": kv_blocks,
                "block_size": pool.engine.kv_cache.block_size,
                "prefill_tok_per_s": prefill_tps,
                "decode_tok_per_s": decode_tps,
                "relay_report_window_ms": pool.relay.report_window_ms,
            }
        )

    links_payload = [
        {
            "from_region": link.from_region,
            "to_region": link.to_region,
            "rtt_ms": link.rtt_ms,
            "jitter_ms": link.jitter_ms,
            "bandwidth_gbps": link.bandwidth_gbps or 10.0,
            "per_conn_mbps": link.per_conn_mbps,
            "loss_rate": 0.0,
            "egress_cost_per_gb": link.egress_cost_per_gb,
        }
        for link in spec.topology.network.links
    ]

    sessions_payload: list[dict[str, Any]] = []
    for stream in spec.traffic.streams:
        tenant = tenants[stream.tenant]
        sessions_payload.extend(
            _generate_stream_sessions(
                stream,
                credential_id=tenant.credential_id,
                duration_ms=duration_ms,
                block_size=block_size,
                max_sessions_per_cohort=max_sessions_per_cohort,
            )
        )

    events_payload: list[dict[str, Any]] = []
    for ev in spec.events:
        if isinstance(ev, PoolOutageEvent):
            events_payload.append(
                {
                    "at_ms": ev.at_ms,
                    "duration_ms": ev.duration_ms,
                    "type": "pool_outage",
                    "pool_id": ev.pool,
                }
            )
        elif isinstance(ev, PoolRestoreEvent):
            events_payload.append(
                {
                    "at_ms": ev.at_ms,
                    "duration_ms": None,
                    "type": "pool_restore",
                    "pool_id": ev.pool,
                }
            )
        elif isinstance(ev, PoolScaleEvent):
            events_payload.append(
                {
                    "at_ms": ev.at_ms,
                    "duration_ms": None,
                    "type": "pool_scale",
                    "pool_id": ev.pool,
                    "replicas": ev.replicas,
                }
            )
        elif isinstance(ev, LinkDegradeEvent):
            events_payload.append(
                {
                    "at_ms": ev.at_ms,
                    "duration_ms": ev.duration_ms,
                    "type": "link_degrade",
                    "from_region": ev.from_region,
                    "to_region": ev.to_region,
                    "override_rtt_ms": ev.rtt_ms,
                    "override_bandwidth_gbps": ev.bandwidth_gbps,
                }
            )
        elif isinstance(ev, RelayDropEvent):
            events_payload.append(
                {
                    "at_ms": ev.at_ms,
                    "duration_ms": ev.duration_ms,
                    "type": "relay_drop",
                    "pool_id": ev.pool,
                }
            )
        elif isinstance(ev, AffinityStoreOutageEvent):
            events_payload.append(
                {
                    "at_ms": ev.at_ms,
                    "duration_ms": ev.duration_ms,
                    "type": "affinity_store_outage",
                    "region": ev.region,
                }
            )

    policy = spec.global_router.policy
    store = policy.affinity_store
    max_replicas = max(
        (ing.replicas for ing in spec.global_router.ingresses), default=1
    )
    cache_ttl_sec = (
        max(1, math.ceil(store.cache_ttl_ms / 1000.0))
        if store.cache_ttl_ms > 0
        else None
    )

    return {
        "duration_ms": duration_ms,
        "seed": vr.seed,
        "regions": list(spec.topology.regions),
        "links": links_payload,
        "default_rtt_ms": spec.topology.network.defaults.same_region_cross_zone.rtt_ms,
        "default_bandwidth_gbps": spec.topology.network.defaults.same_region_cross_zone.bandwidth_gbps
        or 25.0,
        "pools": pools_payload,
        "ingress_replicas_per_region": max_replicas,
        "routing": {
            "policy": policy.type,
            "headroom_factor": policy.headroom_factor,
            "idle_ttl_sec": policy.session_idle_secs,
            "cache_ttl_sec": cache_ttl_sec,
            "cache_capacity": store.cache_entries,
            "breaker_failures": store.breaker.failures,
            "breaker_cooldown_ms": store.breaker.cooldown_ms,
            "timeout_ms": store.timeout_ms,
            "affinity_store": {
                "kind": store.type,
                "read_latency_ms": store.read_latency_ms,
                "write_latency_ms": store.write_latency_ms,
                "mrec_replication_lag_ms": store.replication_lag_ms,
            },
        },
        "sessions": sessions_payload,
        "events": events_payload,
    }


def run_virtual_scenario(
    spec: ScenarioSpec,
    target: ExecutionTarget,
    *,
    output_dir: str | Path = "runs/latest",
    max_sessions_per_cohort: int | None = None,
    duration_override_ms: float | None = None,
) -> EvalReport:
    """Validate and run a ScenarioSpec in deterministic virtual_replay mode."""
    if target.mode != "virtual_replay":
        raise ValueError(
            f"run_virtual_scenario requires virtual_replay mode, got {target.mode!r}"
        )

    validate_scenario_for_target(spec, target, raise_on_error=True)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    sim_config = compile_sim_config(
        spec,
        target,
        max_sessions_per_cohort=max_sessions_per_cohort,
        duration_override_ms=duration_override_ms,
    )
    sim_bin = _find_sim_binary()
    proc = subprocess.run(
        [str(sim_bin)],
        input=json.dumps(sim_config),
        capture_output=True,
        text=True,
        check=True,
    )
    sim_out = json.loads(proc.stdout)

    records = [
        RequestRecord(
            stream_id=r["stream_id"],
            tenant_id=r["tenant_id"],
            client_region=r["client_region"],
            model=r["model"],
            session_id=r.get("session_id"),
            ok=bool(r["ok"]),
            status_code=r.get("status_code"),
            pool_id=r.get("pool_id"),
            pool_region=r.get("pool_region"),
            ttft_ms=r.get("ttft_ms"),
            itl_ms=r.get("itl_ms"),
            e2e_ms=r.get("e2e_ms"),
            input_tokens=int(r.get("input_tokens", 0)),
            output_tokens=int(r.get("output_tokens", 0)),
            egress_bytes=int(r.get("egress_bytes", 0)),
            error=r.get("error"),
        )
        for r in sim_out["records"]
    ]

    events = [
        EventExecutionRecord(
            at_ms=float(ev["at_ms"]),
            type=ev["type"],
            status=ev["status"],
            reason=ev.get("reason"),
        )
        for ev in sim_out.get("events", [])
    ]

    finished_utc = datetime.now(timezone.utc).isoformat()
    elapsed_sec = time.monotonic() - t0
    provenance = RunProvenance(
        scenario_name=spec.name,
        execution_mode="virtual_replay",
        infrastructure_provider="rust_dynamo_global_router",
        started_at_utc=started_utc,
        finished_at_utc=finished_utc,
        duration_sec=round(elapsed_sec, 4),
        latency_accounting_notes=[
            "Deterministic virtual-clock replay driven by production dynamo-global-router::virtual_clock.",
            "Includes topology.network RTT, jitter, shared link bandwidth queueing, MREC lag, Relay window lag, and per-pool KV prefix-cache prefill/decode modeling.",
        ],
    )

    report = build_eval_report(
        spec,
        provenance,
        records,
        events=events,
        raw_metrics={
            "router_stats_by_region": sim_out.get("router_stats_by_region", {}),
            "pool_peaks": sim_out.get("pool_peaks", {}),
            "total_egress_gb": sim_out.get("total_egress_gb", 0.0),
            "estimated_egress_cost_usd": sim_out.get("estimated_egress_cost_usd", 0.0),
            "simulated_wall_ms": sim_out.get("simulated_wall_ms", 0.0),
        },
    )
    # Populate peak_in_flight per pool from simulator telemetry
    for pid, peak in sim_out.get("pool_peaks", {}).items():
        if pid in report.per_pool:
            report.per_pool[pid].peak_in_flight = int(peak)

    dump_eval_report(report, out_path / "report.json")
    return report
