# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed command-line configuration for router mocker tests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MockerConfig:
    speedup_ratio: float | None = None
    block_size: int | None = None
    num_gpu_blocks: int | None = None
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    enable_prefix_caching: bool | None = None
    enable_chunked_prefill: bool | None = None
    preemption_mode: str | None = None
    dp_size: int | None = None
    planner_profile_data: str | Path | None = None
    # An AIS perf model value: a config or a file path. True is the old switch
    # without a value, which takes the ais_* fields below.
    ais_perf_model: bool | str | Path | Mapping[str, Any] = False
    ais_system: str | None = None
    ais_backend_version: str | None = None
    ais_tp_size: int | None = None
    bootstrap_ports: str | None = None
    zmq_kv_events_ports: str | None = None
    zmq_replay_ports: str | None = None
    response_replay_trace_path: str | Path | None = None
    router_mode: str | None = None
    router_session_affinity_ttl_secs: int | None = None
    decode_first: bool = False
    # The served model name; the model path stays the test model, for its tokenizer.
    model_name: str | None = None
    # Disaggregated speculative decoding card keys and the Topology B pairing taint.
    model_role: str | None = None
    draft_model: str | None = None
    disagg_spec_decode: Mapping[str, Any] | None = None
    spec_decode_draft_decoder: str | None = None
    # Test behaviors: a Topology A decoder's answer to the offer, the plain-prefill mode, a
    # Topology B decoder's wait before its first token, and where request-injected faults
    # record that they fired.
    spec_decode_accept: str | None = None
    spec_decode_plain_prefill: bool = False
    spec_decode_session_wait_ms: int | None = None
    spec_decode_fault_dir: str | Path | None = None

    def __post_init__(self) -> None:
        if self.dp_size is not None and self.dp_size <= 0:
            raise ValueError(f"dp_size must be positive, got {self.dp_size}")

    @classmethod
    def from_value(cls, value: MockerConfig | Mapping[str, Any] | None) -> MockerConfig:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value

        field_names = {field.name for field in fields(cls)}
        unknown = sorted(set(value) - field_names)
        if unknown:
            raise ValueError(f"Unknown mocker config field(s): {', '.join(unknown)}")
        return cls(**value)

    def to_cli_args(self) -> list[str]:
        args: list[str] = []
        scalar_flags = (
            ("--speedup-ratio", self.speedup_ratio),
            ("--block-size", self.block_size),
            ("--num-gpu-blocks-override", self.num_gpu_blocks),
            ("--max-model-len", self.max_model_len),
            ("--max-num-seqs", self.max_num_seqs),
            ("--max-num-batched-tokens", self.max_num_batched_tokens),
            ("--preemption-mode", self.preemption_mode),
            ("--data-parallel-size", self.dp_size),
            ("--planner-profile-data", self.planner_profile_data),
            ("--ais-system", self.ais_system),
            ("--ais-backend-version", self.ais_backend_version),
            ("--ais-tp-size", self.ais_tp_size),
            ("--bootstrap-ports", self.bootstrap_ports),
            ("--zmq-kv-events-ports", self.zmq_kv_events_ports),
            ("--zmq-replay-ports", self.zmq_replay_ports),
            ("--response-replay-trace-path", self.response_replay_trace_path),
            ("--router-mode", self.router_mode),
            (
                "--router-session-affinity-ttl-secs",
                self.router_session_affinity_ttl_secs,
            ),
            ("--model-name", self.model_name),
            ("--model-role", self.model_role),
            ("--draft-model", self.draft_model),
            ("--spec-decode-draft-decoder", self.spec_decode_draft_decoder),
            ("--spec-decode-accept", self.spec_decode_accept),
            ("--spec-decode-session-wait-ms", self.spec_decode_session_wait_ms),
            ("--spec-decode-fault-dir", self.spec_decode_fault_dir),
        )
        for flag, value in scalar_flags:
            if value is not None:
                args.extend([flag, str(value)])

        boolean_flags = (
            (
                self.enable_prefix_caching,
                "--enable-prefix-caching",
                "--no-enable-prefix-caching",
            ),
            (
                self.enable_chunked_prefill,
                "--enable-chunked-prefill",
                "--no-enable-chunked-prefill",
            ),
        )
        for enabled, positive_flag, negative_flag in boolean_flags:
            if enabled is not None:
                args.append(positive_flag if enabled else negative_flag)

        if self.decode_first:
            args.append("--decode-first")
        if self.spec_decode_plain_prefill:
            args.append("--spec-decode-plain-prefill")
        if self.disagg_spec_decode is not None:
            args.extend(
                ["--disagg-spec-decode", json.dumps(dict(self.disagg_spec_decode))]
            )
        if self.ais_perf_model is True:
            args.append("--ais-perf-model")
        elif isinstance(self.ais_perf_model, Mapping):
            args.extend(["--ais-perf-model", json.dumps(dict(self.ais_perf_model))])
        elif self.ais_perf_model:
            args.extend(["--ais-perf-model", str(self.ais_perf_model)])
        return args
