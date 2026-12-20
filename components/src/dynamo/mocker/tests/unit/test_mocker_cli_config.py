# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dynamo.mocker import config as CONFIG
from dynamo.mocker.args import parse_args
from dynamo.mocker.config import normalize_mocker_config
from dynamo.mocker.utils import kv_cache

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.unit,
]


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_canonical_cli_config_reaches_runtime_and_replay(backend):
    from dynamo._core import run_mocker_synthetic_trace_replay

    config = CONFIG.build_mocker_engine_args(
        parse_args(
            ["--engine-type", backend, "--max-model-len", "8", "--num-gpu-blocks", "64"]
        )
    )
    config["engine"]["timing_model"] = {
        "type": "fixed",
        "prefill_ms": 1.0,
        "decode_ms": 1.0,
    }
    restored = normalize_mocker_config(json.dumps(config))
    assert restored == config
    _, runtime = CONFIG.build_runtime_config(restored)
    assert runtime.context_length == 8
    assert runtime.total_kv_blocks == 64
    # SGLang keeps one token of the context for itself and admits a prompt
    # only when five more stay free, so its accepted prompt is shorter.
    accepted_isl = 1 if backend == "sglang" else 3
    for isl, output, status in [(accepted_isl, 5, "completed"), (8, 0, "rejected")]:
        result = run_mocker_synthetic_trace_replay(
            isl,
            10,
            1,
            extra_engine_args=restored,
            replay_concurrency=1,
            capture_per_request=True,
        )
        assert result.per_request[0]["output_length"] == output
        assert result.per_request[0]["terminal_status"] == status


def test_runtime_overrides_do_not_change_shared_engine_input(monkeypatch):
    monkeypatch.setenv("DYN_HTTP_RPC_HOST", "127.0.0.1")
    base = CONFIG.build_mocker_engine_args(
        parse_args(["--disaggregation-mode", "prefill"])
    )
    worker = CONFIG.apply_worker_engine_args_overrides(
        base, bootstrap_port=9001, kv_bytes_per_token=128, ais_mtp_seed=9
    )
    assert base["dynamo"]["bootstrap_port"] is None
    assert worker["engine"]["aic_mtp_seed"] == 9
    _, runtime = CONFIG.build_runtime_config(worker)
    assert runtime.bootstrap_port == 9001
    assert runtime.bootstrap_host == "127.0.0.1"


@pytest.mark.parametrize(
    "flags, error",
    [
        (["--sglang-page-size", "32"], "unrecognized arguments"),
        (["--sglang-schedule-policy", "fcfs"], "invalid choice: 'fcfs'"),
    ],
)
def test_removed_sglang_cli_aliases_are_rejected(flags, error, capsys):
    with pytest.raises(SystemExit, match="2"):
        parse_args(["--engine-type", "sglang", *flags])
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("policy", ["fifo", "lpm"])
def test_sglang_block_size_and_schedule_policy_reach_engine_config(policy):
    engine = CONFIG.build_mocker_engine_args(
        parse_args(
            [
                "--engine-type",
                "sglang",
                "--block-size",
                "32",
                "--sglang-schedule-policy",
                policy,
            ]
        )
    )["engine"]
    assert engine["block_size"] == 32
    assert engine["sglang"]["schedule_policy"] == policy


def test_profile_is_an_explicit_timing_provider(tmp_path):
    from dynamo._core import run_mocker_synthetic_trace_replay

    path = tmp_path / "profile.npz"
    np.savez(
        path,
        prefill_isl=np.array([1.0, 100.0]),
        prefill_ttft_ms=np.array([100.0, 100.0]),
        decode_active_kv_tokens=np.array([1.0, 100.0]),
        decode_context_length=np.array([1.0, 100.0]),
        decode_itl=np.array([[200.0, 200.0], [200.0, 200.0]]),
    )
    profile = {
        "type": "external",
        "provider": "dynamo_profile",
        "config": {"path": str(path)},
    }
    config = normalize_mocker_config({"engine": {"timing_model": profile}})
    result = run_mocker_synthetic_trace_replay(
        4, 2, 1, extra_engine_args=config, arrival_interval_ms=10
    )
    assert result.summary["mean_ttft_ms"] == 100
    assert result.summary["mean_tpot_ms"] == 200
    config["engine"]["timing_model"] = {
        "type": "fixed",
        "prefill_ms": 2.0,
        "decode_ms": 3.0,
    }
    result = run_mocker_synthetic_trace_replay(
        4, 2, 1, extra_engine_args=config, arrival_interval_ms=10
    )
    assert result.summary["mean_ttft_ms"] == 2
    assert result.summary["mean_tpot_ms"] == 3
    with pytest.raises(ValueError, match="planner_profile_data"):
        normalize_mocker_config({"dynamo": {"planner_profile_data": str(path)}})


@pytest.mark.parametrize(
    "bad",
    [
        {"engine_type": "sglang"},
        {"engine": {"num_gpu_blocks": "bad"}},
        {"engine": {"max_model_len": 0}},
        {"gpu_memory_utilization": 1.1},
        {"gpu_memory_utilization": float("nan")},
    ],
)
def test_canonical_validation_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        normalize_mocker_config(bad)


def test_sglang_generate_capability_is_opt_in():
    assert parse_args([]).sglang_generate is False
    assert parse_args(["--sglang-generate"]).sglang_generate is True


def test_spec_decode_flags_default_to_unset_and_parse_the_block():
    args = parse_args([])
    assert args.model_role is None
    assert args.draft_model is None
    assert args.disagg_spec_decode is None
    assert args.spec_decode_draft_decoder is None

    args = parse_args(
        [
            "--model-role",
            "target",
            "--draft-model",
            "org/draft",
            "--disagg-spec-decode",
            '{"version": 1, "order": "session"}',
            "--spec-decode-draft-decoder",
            "dd-0",
        ]
    )
    assert args.model_role == "target"
    assert args.draft_model == "org/draft"
    assert args.disagg_spec_decode == {"version": 1, "order": "session"}
    assert args.spec_decode_draft_decoder == "dd-0"


def test_topology_a_behaviors_reach_the_runtime_options(tmp_path):
    def runtime(flags):
        return CONFIG.build_mocker_engine_args(parse_args(flags))["dynamo"]

    # Without the flags, the options are the engine's defaults: none applies.
    defaults = runtime([]).get("spec_decode", {})
    assert defaults.get("accept", "offered") == "offered"
    assert not any(
        defaults.get(key)
        for key in (
            "draft_model",
            "draft_prefill",
            "drop_token_ids",
            "plain_prefill",
            "fault_dir",
        )
    )
    decoder = runtime(
        [
            "--disaggregation-mode",
            "decode",
            "--decode-first",
            "--draft-model",
            "org/draft",
            "--spec-decode-accept",
            "target",
            "--spec-decode-fault-dir",
            str(tmp_path),
        ]
    )
    assert decoder["spec_decode"]["accept"] == "target"
    assert decoder["spec_decode"]["draft_model"] == "org/draft"
    assert decoder["spec_decode"]["fault_dir"] == str(tmp_path)

    draft_prefill = runtime(
        [
            "--disaggregation-mode",
            "prefill",
            "--decode-first",
            "--model-role",
            "draft",
            "--disagg-spec-decode",
            '{"version": 1, "prompt": {"drop_token_ids": [151655]}}',
            "--spec-decode-plain-prefill",
        ]
    )["spec_decode"]
    assert draft_prefill["draft_prefill"] is True
    assert draft_prefill["drop_token_ids"] == [151655]
    assert draft_prefill["plain_prefill"] is True


def test_a_session_target_decoder_reaches_the_runtime_options():
    def options(mode, version=1, *extra):
        flags = [
            "--disaggregation-mode",
            mode,
            "--model-role",
            "target",
            "--draft-model",
            "org/draft",
            "--disagg-spec-decode",
            json.dumps({"version": version, "order": "session"}),
            *extra,
        ]
        return CONFIG.build_mocker_engine_args(parse_args(flags))["dynamo"].get(
            "spec_decode", {}
        )

    tag = ("--spec-decode-draft-decoder", "dd-0")
    decoder = options("decode", 1, *tag)
    assert decoder["session_decoder"] == "dd-0"
    assert decoder.get("session_wait_ms", 0) == 0
    wait = ("--spec-decode-session-wait-ms", "250")
    assert options("decode", 1, *tag, *wait)["session_wait_ms"] == 250
    # A block at a version the frontend does not know still makes a session decoder:
    # it stands in for one behind an older frontend.
    assert options("decode", 2, *tag)["session_decoder"] == "dd-0"
    # Only the target's decode workers are session decoders, and each needs its tag.
    assert options("prefill", 1, *tag).get("session_decoder") is None
    with pytest.raises(ValueError, match="--spec-decode-draft-decoder"):
        options("decode", 1)


def test_a_session_target_decoder_registers_that_it_takes_a_release():
    def registered(mode, block):
        flags = [
            "--disaggregation-mode",
            mode,
            "--model-role",
            "target",
            "--draft-model",
            "org/draft",
            "--disagg-spec-decode",
            json.dumps(block),
            "--spec-decode-draft-decoder",
            "dd-0",
        ]
        return CONFIG.registered_spec_decode_block(parse_args(flags))

    session = {"version": 1, "order": "session"}
    assert registered("decode", session) == {**session, "release_only": True}
    # Any other worker registers its block as given.
    assert registered("prefill", session) == session
    decode_first = {"version": 1, "order": "decode_first"}
    assert registered("decode", decode_first) == decode_first
    unknown = {"version": 2, "order": "session"}
    assert registered("decode", unknown) == unknown
    assert CONFIG.registered_spec_decode_block(parse_args([])) is None


@pytest.mark.parametrize(
    "flags",
    [
        ["--spec-decode-accept", "both"],
        ["--disagg-spec-decode", "[1]"],
        ["--disagg-spec-decode", "{version: 1}"],
        ["--model-role", "verifier"],
    ],
)
def test_spec_decode_flags_reject_bad_values(flags):
    with pytest.raises(SystemExit):
        parse_args(flags)


def test_get_kv_cache_dtype_bytes_supports_int8():
    # AIC KVCacheQuantMode allows int8; the byte map must size it at 1 byte
    # instead of silently falling back to 2, or KV-transfer latency is
    # overstated.
    from types import SimpleNamespace

    from dynamo.mocker.utils.kv_cache import get_kv_cache_dtype_bytes

    cfg = SimpleNamespace(dtype="bfloat16")
    assert get_kv_cache_dtype_bytes(cfg, "int8") == 1
    assert get_kv_cache_dtype_bytes(cfg, "fp8") == 1
    assert get_kv_cache_dtype_bytes(cfg, "auto") == 2


def test_compute_kv_bytes_reads_local_config_json_without_transformers(
    monkeypatch, tmp_path
):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "num_key_value_heads": 4,
                "num_attention_heads": 8,
                "hidden_size": 64,
                "torch_dtype": "bfloat16",
            }
        )
    )
    monkeypatch.setitem(sys.modules, "transformers", None)

    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) == 256


def test_compute_kv_bytes_unwraps_multimodal_text_config_json(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "some_vlm",
                "vision_config": {"hidden_size": 1},
                "text_config": {
                    "num_hidden_layers": 2,
                    "num_key_value_heads": 4,
                    "num_attention_heads": 8,
                    "hidden_size": 64,
                    "dtype": "bfloat16",
                },
            }
        )
    )

    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) == 256


def test_compute_kv_bytes_uses_transformers_text_config_for_hub_ids(monkeypatch):
    """A bare hub ID still resolves through transformers, unwrapping wrappers."""
    text_config = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=4,
        num_attention_heads=8,
        hidden_size=64,
        dtype="bfloat16",
    )
    config = SimpleNamespace(get_text_config=lambda: text_config)

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(model_path, **kwargs):
            assert model_path == "org/model"
            return config

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoConfig=FakeAutoConfig)
    )

    assert kv_cache.compute_kv_bytes_per_token("org/model") == 256


def test_compute_kv_bytes_unwraps_nested_thinker_text_config(monkeypatch, tmp_path):
    # Qwen2.5-Omni keeps the serving LLM under thinker_config.text_config.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_5_omni",
                "thinker_config": {
                    "model_type": "qwen2_5_omni_thinker",
                    "audio_config": {"d_model": 1},
                    "vision_config": {"hidden_size": 1},
                    "text_config": _KV_TEXT_CONFIG,
                },
                "talker_config": {"hidden_size": 1, "num_hidden_layers": 1},
            }
        )
    )
    monkeypatch.setitem(sys.modules, "transformers", None)

    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) == 256


def test_compute_kv_bytes_falls_back_to_transformers_for_gpt2_style_config(
    monkeypatch, tmp_path
):
    # GPT-2 stores n_layer/n_head/n_embd; only transformers' attribute_map maps
    # them, so the raw config.json must not be trusted for this layout.
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "n_layer": 2, "n_head": 8, "n_embd": 64})
    )
    seen = []

    def from_pretrained(model_path, **kwargs):
        seen.append(model_path)
        return SimpleNamespace(
            num_hidden_layers=2, num_attention_heads=8, hidden_size=64
        )

    monkeypatch.setitem(
        sys.modules, "transformers", _fake_transformers(from_pretrained)
    )

    # No num_key_value_heads: defaults to num_attention_heads; no dtype: float16.
    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) == 2 * 2 * 8 * 8 * 2
    assert seen == [str(tmp_path)]


def test_compute_kv_bytes_returns_none_for_unreadable_or_incomplete_config(
    monkeypatch, tmp_path
):
    def from_pretrained(model_path, **kwargs):
        return SimpleNamespace(model_type="unknown")  # no size fields

    monkeypatch.setitem(
        sys.modules, "transformers", _fake_transformers(from_pretrained)
    )

    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) is None  # no config

    (tmp_path / "config.json").write_text("{not json")
    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) is None

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "unknown"}))
    assert kv_cache.compute_kv_bytes_per_token(str(tmp_path)) is None


def test_compute_kv_bytes_propagates_unexpected_errors(monkeypatch):
    def from_pretrained(model_path, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setitem(
        sys.modules, "transformers", _fake_transformers(from_pretrained)
    )

    with pytest.raises(RuntimeError, match="boom"):
        kv_cache.compute_kv_bytes_per_token("org/model")


def test_response_plane_defaults_to_unset_and_accepts_quic(monkeypatch):
    monkeypatch.delenv("DYN_RESPONSE_PLANE", raising=False)

    assert parse_args([]).response_plane is None
    assert parse_args(["--response-plane", "quic"]).response_plane == "quic"
    assert parse_args(["--response-plane", "velo"]).response_plane == "velo"
    monkeypatch.setenv("DYN_RESPONSE_PLANE", "quic")
    assert parse_args([]).response_plane == "quic"

    with pytest.raises(SystemExit):
        parse_args(["--response-plane", "invalid"])


_KV_TEXT_CONFIG = {
    "num_hidden_layers": 2,
    "num_key_value_heads": 4,
    "num_attention_heads": 8,
    "hidden_size": 64,
    "torch_dtype": "bfloat16",
}


def _fake_transformers(from_pretrained):
    return SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=from_pretrained))


def test_mocker_cli_maps_native_host_offload_flags():
    args = parse_args(
        [
            "--kv-bytes-per-token",
            "1024",
            "--num-host-blocks",
            "128",
            "--host-offload-d2h-bandwidth-gbps",
            "12.5",
            "--host-offload-h2d-bandwidth-gbps",
            "0",
        ]
    )

    engine_args = CONFIG.build_mocker_engine_args(args)["engine"]

    # The CLI resolves shared transfer/cache geometry before upstream validation.
    assert engine_args["kv_transfer_bytes_per_token"] == 1024
    assert engine_args["kv_cache_bytes_per_token"] == 1024
    assert engine_args["native_host_offload"]["num_host_blocks"] == 128
    assert engine_args["native_host_offload"]["d2h_bandwidth_gbps"] == 12.5
    assert engine_args["native_host_offload"]["h2d_bandwidth_gbps"] == 0.0


@pytest.mark.asyncio
async def test_native_host_offload_resolves_model_geometry_before_validation(
    monkeypatch,
):
    # The CLI module sets this process default on import; keep it test-scoped.
    monkeypatch.setenv("DYN_COMPUTE_THREADS", "0")
    mocker_main = importlib.import_module("dynamo.mocker.main")
    args = parse_args(["--model-path", "test-model", "--num-host-blocks", "16"])
    captured = []

    async def prefetch_model(_model):
        return "/test-model"

    async def launch_workers(_args, config):
        captured.append(config)

    monkeypatch.setattr(mocker_main, "parse_args", lambda: args)
    monkeypatch.setattr(mocker_main, "prefetch_model", prefetch_model)
    monkeypatch.setattr(mocker_main, "compute_kv_bytes_per_token", lambda *_: 2048)
    monkeypatch.setattr(mocker_main, "launch_workers", launch_workers)
    await mocker_main.worker()

    assert len(captured) == 1
    engine = captured[0]["engine"]
    assert engine["kv_cache_bytes_per_token"] == 2048
    assert engine["kv_transfer_bytes_per_token"] == 2048
    assert engine["native_host_offload"]["num_host_blocks"] == 16
