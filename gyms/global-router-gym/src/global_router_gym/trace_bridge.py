# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trace bridge: convert AIPerf/custom traces & synthetic configs to Agentic Mooncake JSONL.

AISim's Rust loadgen consumes Agentic Mooncake JSONL natively (header + rows with
session_id, request_id, play_id, model, input_length, output_length, hash_ids,
and tool_wait_ms). Rather than inventing a new trace format, this module bridges
AIPerf-native sources into Agentic Mooncake JSONL for virtual replay and shared
closed-loop live execution.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from global_router_gym.schema import (
    AiperfSyntheticSource,
    FixedModelBinding,
    FromTraceModelBinding,
    MixtureModelBinding,
    ModelBinding,
    TrafficStreamSpec,
)

AGENTIC_MOONCAKE_SCHEMA = "agentic_mooncake"
AGENTIC_MOONCAKE_VERSION = 1


def resolve_model_for_request(
    binding: ModelBinding,
    rng: random.Random,
    *,
    source_model: str | None = None,
    session_model_cache: dict[str, str] | None = None,
    session_id: str | None = None,
) -> str:
    """Resolve the target model name for a turn or session."""
    if isinstance(binding, FixedModelBinding):
        return binding.fixed

    if isinstance(binding, FromTraceModelBinding):
        if source_model and source_model in binding.from_trace.map:
            return binding.from_trace.map[source_model]
        return binding.from_trace.default

    if isinstance(binding, MixtureModelBinding):
        if (
            binding.scope == "per_session"
            and session_id is not None
            and session_model_cache is not None
            and session_id in session_model_cache
        ):
            return session_model_cache[session_id]
        models = [entry.model for entry in binding.mixture]
        weights = [entry.weight for entry in binding.mixture]
        chosen = rng.choices(models, weights=weights, k=1)[0]
        if (
            binding.scope == "per_session"
            and session_id is not None
            and session_model_cache is not None
        ):
            session_model_cache[session_id] = chosen
        return chosen

    raise TypeError(f"Unsupported model binding: {type(binding)!r}")


def synthesize_agentic_mooncake_rows(
    stream: TrafficStreamSpec,
    *,
    block_size: int = 64,
    max_sessions: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate deterministic Agentic Mooncake header + rows from a synthetic stream."""
    if not isinstance(stream.source, AiperfSyntheticSource):
        raise ValueError(
            f"synthesize_agentic_mooncake_rows requires aiperf_synthetic source, got {stream.source.kind!r}"
        )
    src = stream.source
    rng = random.Random(src.seed)
    num_sessions = (
        min(src.num_sessions, max_sessions) if max_sessions else src.num_sessions
    )
    session_models: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    region_names = list(stream.client_regions.keys())
    region_weights = list(stream.client_regions.values())

    next_unique_block = 10_000
    shared_prefix_blocks = max(
        1, int((src.prompt_tokens_mean * src.shared_prefix_ratio) // block_size)
    )
    # Pool of shared system/repo prefix blocks per stream
    system_blocks = list(range(1, 1 + max(1, shared_prefix_blocks // 2)))

    for s_idx in range(num_sessions):
        session_id = f"{stream.id}-sess-{s_idx:05d}"
        client_region = rng.choices(region_names, weights=region_weights, k=1)[0]
        session_prefix = list(system_blocks)
        for _ in range(max(1, shared_prefix_blocks - len(session_prefix))):
            session_prefix.append(next_unique_block)
            next_unique_block += 1

        accumulated = list(session_prefix)
        for turn_idx in range(src.turns_per_session):
            model = resolve_model_for_request(
                stream.model,
                rng,
                session_model_cache=session_models,
                session_id=session_id,
            )
            delta_tokens = max(
                block_size,
                int(
                    rng.gauss(
                        src.prompt_tokens_mean / max(1, src.turns_per_session),
                        block_size,
                    )
                ),
            )
            delta_blocks = max(1, math.ceil(delta_tokens / block_size))
            for _ in range(delta_blocks):
                accumulated.append(next_unique_block)
                next_unique_block += 1

            input_length = len(accumulated) * block_size
            output_length = max(
                8,
                int(
                    rng.gauss(
                        src.output_tokens_mean, max(4.0, src.output_tokens_mean * 0.25)
                    )
                ),
            )
            tool_wait_ms = (
                0.0
                if turn_idx == 0
                else max(0.0, rng.expovariate(1.0 / max(1.0, src.tool_wait_ms_mean)))
            )
            req_id = f"{session_id}-t{turn_idx:02d}"
            parent_req = f"{session_id}-t{turn_idx - 1:02d}" if turn_idx > 0 else None
            rows.append(
                {
                    "request_id": req_id,
                    "play_id": stream.id,
                    "session_id": session_id,
                    "tenant_id": stream.tenant,
                    "client_region": client_region,
                    "model": model,
                    "turn_index": turn_idx,
                    "depends_on": [parent_req] if parent_req else [],
                    "tool_wait_ms": round(tool_wait_ms, 2),
                    "input_length": input_length,
                    "output_length": output_length,
                    "hash_ids": list(accumulated),
                }
            )

    digest = hashlib.sha256(
        json.dumps(
            {"stream": stream.id, "seed": src.seed, "sessions": num_sessions},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    header = {
        "schema": AGENTIC_MOONCAKE_SCHEMA,
        "version": AGENTIC_MOONCAKE_VERSION,
        "block_size": block_size,
        "hash_id_scope": "local",
        "source": {"format": f"aiperf_synthetic:{src.generator}", "digest": digest},
    }
    return header, rows


def bridge_jsonl_trace_to_agentic_mooncake(
    input_path: str | Path,
    output_path: str | Path,
    *,
    stream: TrafficStreamSpec,
    block_size: int = 64,
    seed: int = 42,
) -> Path:
    """Convert a Mooncake / Bailian / TraceLab-like JSONL trace into Agentic Mooncake JSONL."""
    src_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    session_models: dict[str, str] = {}
    region_names = list(stream.client_regions.keys())
    region_weights = list(stream.client_regions.values())
    session_regions: dict[str, str] = {}
    last_req_by_session: dict[str, str] = {}

    hasher = hashlib.sha256()
    rows: list[dict[str, Any]] = []

    with src_path.open("r", encoding="utf-8") as f:
        for line_idx, raw in enumerate(f):
            line = raw.strip()
            if not line:
                continue
            hasher.update(line.encode("utf-8"))
            record = json.loads(line)
            # Skip an existing agentic_mooncake header line if present
            if line_idx == 0 and record.get("schema") == AGENTIC_MOONCAKE_SCHEMA:
                continue

            session_id = str(
                record.get("session_id")
                or record.get("conversation_id")
                or f"{stream.id}-s{line_idx}"
            )
            if session_id not in session_regions:
                session_regions[session_id] = rng.choices(
                    region_names, weights=region_weights, k=1
                )[0]
            source_model = record.get("model") or record.get("source_model")
            model = resolve_model_for_request(
                stream.model,
                rng,
                source_model=str(source_model) if source_model else None,
                session_model_cache=session_models,
                session_id=session_id,
            )
            req_id = str(record.get("request_id") or f"{session_id}-r{line_idx}")
            prev = last_req_by_session.get(session_id)
            last_req_by_session[session_id] = req_id

            input_len = int(
                record.get("input_length") or record.get("prompt_tokens") or block_size
            )
            output_len = int(
                record.get("output_length") or record.get("completion_tokens") or 32
            )
            hash_ids = record.get("hash_ids") or record.get("block_ids")
            if hash_ids is None:
                # Synthesize deterministic block IDs preserving session prefix length
                num_blocks = max(1, math.ceil(input_len / block_size))
                base = abs(hash(session_id)) % 1_000_000
                hash_ids = [base + b for b in range(num_blocks)]

            rows.append(
                {
                    "request_id": req_id,
                    "play_id": stream.id,
                    "session_id": session_id,
                    "tenant_id": stream.tenant,
                    "client_region": session_regions[session_id],
                    "model": model,
                    "timestamp": record.get("timestamp"),
                    "depends_on": [prev] if prev else [],
                    "tool_wait_ms": float(
                        record.get("tool_wait_ms") or record.get("delay_ms") or 0.0
                    ),
                    "input_length": input_len,
                    "output_length": output_len,
                    "hash_ids": list(hash_ids),
                }
            )

    header = {
        "schema": AGENTIC_MOONCAKE_SCHEMA,
        "version": AGENTIC_MOONCAKE_VERSION,
        "block_size": block_size,
        "hash_id_scope": "local",
        "source": {
            "format": f"bridge:{src_path.name}",
            "digest": hasher.hexdigest()[:16],
        },
    }
    write_agentic_mooncake(out_path, header, rows)
    return out_path


def write_agentic_mooncake(
    path: str | Path, header: dict[str, Any], rows: list[dict[str, Any]]
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return out
