# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for vLLM backend arguments.

[gluo NOTE] currently the test cover is being added as part of multimodal related test coverage,
need to add more tests to cover different code paths of DynamoVllmConfig.
"""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from dynamo.vllm.args import parse_args
from dynamo.vllm.backend_args import (
    DisaggregationMode,
    DynamoVllmArgGroup,
    DynamoVllmConfig,
    _reject_removed_multimodal_env_vars,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.multimodal,
]


def create_config() -> DynamoVllmConfig:
    """
    Create a config with default values. This is needed as the config
    is instantiated by the argparse parser with dynamically generated fields,
    so we need to create a config with default values manually if not using
    from_cli_args() method.

    Multimodal is disabled and disaggregation mode is unset.
    Returns:
        DynamoVllmConfig: A config with default values.
    """
    config = DynamoVllmConfig()
    config.disaggregation_mode = None
    config.enable_multimodal = False
    config.embedding_worker = False
    config.embedding_frontend_tokenization = False
    config.embedding_worker_processes = 1
    config.transcription_worker = False
    config.realtime = False
    config.classify_worker = False
    config.custom_encoder_class = None
    config.gms_shadow_mode = False
    config.enable_rl = False
    config.headless = False
    config.benchmark_mode = None
    config.use_vllm_tokenizer = False
    config.frontend_decoding = False
    # parse_args attaches this before validate() runs, so mirror that shape
    # here to keep the LoRA exclusivity rules on their real code path. The
    # rules still tolerate its absence, matching a config built by hand.
    config.engine_args = SimpleNamespace(enable_lora=False)
    return config


def test_artifact_router_profile_accepts_cli_and_environment(monkeypatch):
    monkeypatch.setenv("DYNAMO_ARTIFACT_ROUTER_PROFILE", "[[3, 8, 2]]")
    parser = argparse.ArgumentParser()
    DynamoVllmArgGroup().add_arguments(parser)
    assert parser.parse_args([]).artifact_router_profile == "[[3, 8, 2]]"
    assert (
        parser.parse_args(
            ["--artifact-router-profile", "[[9, 16, 2]]"]
        ).artifact_router_profile
        == "[[9, 16, 2]]"
    )


@pytest.mark.asyncio
async def test_invalid_artifact_router_profile_fails_before_metadata_fetch(monkeypatch):
    from dynamo.vllm import args

    config = SimpleNamespace(model="ngc://example/model", artifact_router_profile="bad")
    engine_args = SimpleNamespace(model="ngc://example/model", served_model_name=None)
    fetch = AsyncMock(return_value="/tmp/model")
    monkeypatch.setattr(
        args, "_parse_cli_args", Mock(return_value=(config, engine_args))
    )
    monkeypatch.setattr(args, "needs_local_model_path", Mock(return_value=True))
    monkeypatch.setattr(args, "fetch_model", fetch)
    monkeypatch.setattr(args, "_build_config", Mock())

    with pytest.raises(ValueError, match="invalid --artifact-router-profile"):
        await args.parse_args_with_model_fetch([])

    fetch.assert_not_awaited()


def write_benchmark_points(tmp_path):
    path = tmp_path / "points.json"
    points = {
        "schema_version": 1,
        "prefill": [
            {
                "total_prefill_tokens": 8,
                "total_kv_read_tokens": 0,
                "batch_size": 1,
            }
        ],
        "decode": [{"total_kv_read_tokens": 32, "batch_size": 2}],
    }
    path.write_text(json.dumps(points), encoding="utf-8")
    return path, points


class TestExplicitBenchmarkPoints:
    def test_file_is_loaded_before_workers_start(self, tmp_path):
        path, points = write_benchmark_points(tmp_path)
        config = create_config()
        config.benchmark_mode = "agg"
        config.benchmark_points_file = str(path)

        config._load_explicit_benchmark_points()

        assert config._benchmark_points is not None
        # exclude_none: the v3 optional fields (partition, rows) are absent
        # from a v1 file and must not appear in what it round-trips to.
        assert (
            config._benchmark_points.model_dump(mode="json", exclude_none=True)
            == points
        )

    def test_file_requires_benchmark_mode(self, tmp_path):
        path, _ = write_benchmark_points(tmp_path)
        config = create_config()
        config.benchmark_points_file = str(path)

        with pytest.raises(ValueError, match="requires --benchmark-mode"):
            config._load_explicit_benchmark_points()

    def test_file_overrides_grid_controls(self, tmp_path):
        path, points = write_benchmark_points(tmp_path)
        config = create_config()
        config.benchmark_mode = "agg"
        config.benchmark_points_file = str(path)
        config.prefill_max_new_token_samples = 1
        config.prefill_max_new_token_samples_explicit = True
        config.benchmark_decode_length_granularity = 0

        config._load_explicit_benchmark_points()
        config._resolve_legacy_benchmark_sampling()
        config._validate_benchmark_sampling()

        assert config._benchmark_points is not None
        # exclude_none: the v3 optional fields (partition, rows) are absent
        # from a v1 file and must not appear in what it round-trips to.
        assert (
            config._benchmark_points.model_dump(mode="json", exclude_none=True)
            == points
        )


@pytest.mark.parametrize(
    "flag",
    [
        "--multimodal-encode-worker",
        "--multimodal-worker",
        "--multimodal-decode-worker",
    ],
)
def test_removed_multimodal_role_flags_are_not_registered(flag):
    parser = argparse.ArgumentParser()
    DynamoVllmArgGroup().add_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([flag])


@pytest.mark.parametrize(
    "env_var",
    [
        "DYN_VLLM_MULTIMODAL_ENCODE_WORKER",
        "DYN_VLLM_MULTIMODAL_WORKER",
        "DYN_VLLM_MULTIMODAL_DECODE_WORKER",
    ],
)
def test_removed_multimodal_env_vars_are_rejected(env_var, monkeypatch):
    # The removed role flags fail at argparse, but a leftover env var would be
    # silently ignored and start the worker in the wrong role — validate()
    # rejects it with the migration path instead.
    monkeypatch.setenv(env_var, "1")
    config = create_config()

    with pytest.raises(ValueError, match="no longer supported"):
        config.validate()


def test_removed_multimodal_env_var_falsy_value_is_ignored(monkeypatch):
    # A falsy value was a no-op with the old flags too; keep it harmless.
    monkeypatch.setenv("DYN_VLLM_MULTIMODAL_WORKER", "false")

    _reject_removed_multimodal_env_vars()


class TestResolveDisaggregationMode:
    def test_pd_alias_resolves_to_aggregated(self):
        config = create_config()
        config.disaggregation_mode = "pd"

        config._resolve_disaggregation_mode()

        assert config.disaggregation_mode == DisaggregationMode.AGGREGATED


class TestEmbeddingWorkerExclusivity:
    """--embedding-worker rejects combinations that don't make sense for a
    pooling engine (non-aggregated disagg, multimodal, benchmark-mode).
    """

    def test_baseline_aggregated_is_accepted(self):
        config = create_config()
        config.embedding_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        # Must not raise.
        config._validate_embedding_worker_exclusivity()

    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
            DisaggregationMode.ENCODE,
        ],
    )
    def test_non_aggregated_disagg_rejected(self, mode):
        config = create_config()
        config.embedding_worker = True
        config.disaggregation_mode = mode
        with pytest.raises(ValueError, match="disaggregation-mode=agg"):
            config._validate_embedding_worker_exclusivity()

    def test_multimodal_combination_rejected(self):
        config = create_config()
        config.embedding_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.enable_multimodal = True
        with pytest.raises(ValueError, match="multimodal"):
            config._validate_embedding_worker_exclusivity()

    def test_benchmark_mode_rejected(self):
        # The bug surfaced by review: --embedding-worker + --benchmark-mode
        # silently injected InstrumentedScheduler (a generation scheduler) on
        # the pooling engine. Validation must reject the combination upfront.
        config = create_config()
        config.embedding_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.benchmark_mode = "agg"
        with pytest.raises(ValueError, match="benchmark-mode"):
            config._validate_embedding_worker_exclusivity()

    def test_no_op_when_embedding_worker_disabled(self):
        # Validator must not punish callers that have benchmark_mode set
        # but are not running an embedding worker.
        config = create_config()
        config.embedding_worker = False
        config.benchmark_mode = "agg"
        config._validate_embedding_worker_exclusivity()


class TestEmbeddingFrontendTokenization:
    @pytest.mark.parametrize(
        ("embedding_worker", "use_vllm_tokenizer", "error"),
        [
            (True, False, None),
            (False, False, "requires --embedding-worker"),
            (True, True, "cannot be combined with --use-vllm-tokenizer"),
        ],
    )
    def test_validation(self, embedding_worker, use_vllm_tokenizer, error):
        config = create_config()
        config.embedding_frontend_tokenization = True
        config.embedding_worker = embedding_worker
        config.use_vllm_tokenizer = use_vllm_tokenizer

        if error is None:
            config._validate_embedding_frontend_tokenization()
        else:
            with pytest.raises(ValueError, match=error):
                config._validate_embedding_frontend_tokenization()

    @pytest.mark.parametrize(
        ("args", "env_value", "expected"),
        [
            ([], None, False),
            (["--embedding-frontend-tokenization"], None, True),
            ([], "true", True),
            (["--no-embedding-frontend-tokenization"], "true", False),
        ],
    )
    def test_argument_and_environment_parsing(
        self, monkeypatch, args, env_value, expected
    ):
        if env_value is None:
            monkeypatch.delenv(
                "DYN_VLLM_EMBEDDING_FRONTEND_TOKENIZATION", raising=False
            )
        else:
            monkeypatch.setenv("DYN_VLLM_EMBEDDING_FRONTEND_TOKENIZATION", env_value)
        parser = argparse.ArgumentParser()
        DynamoVllmArgGroup().add_arguments(parser)

        parsed = parser.parse_args(args)

        assert parsed.embedding_frontend_tokenization is expected

    def test_environment_rejects_invalid_value(self, monkeypatch):
        monkeypatch.setenv("DYN_VLLM_EMBEDDING_FRONTEND_TOKENIZATION", "not-a-boolean")
        parser = argparse.ArgumentParser()

        with pytest.raises(argparse.ArgumentTypeError, match="expected one of"):
            DynamoVllmArgGroup().add_arguments(parser)


class TestTranscriptionWorkerExclusivity:
    def test_baseline_aggregated_is_accepted(self):
        config = create_config()
        config.transcription_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config._validate_transcription_worker_exclusivity()

    def test_non_aggregated_mode_is_rejected(self):
        config = create_config()
        config.transcription_worker = True
        config.disaggregation_mode = DisaggregationMode.DECODE
        with pytest.raises(ValueError, match="disaggregation-mode=agg"):
            config._validate_transcription_worker_exclusivity()

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("embedding_worker", True),
            ("classify_worker", True),
            ("realtime", True),
            ("headless", True),
        ],
    )
    def test_standalone_role_combinations_are_rejected(self, option, value):
        config = create_config()
        config.transcription_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        setattr(config, option, value)
        with pytest.raises(ValueError, match=option.replace("_", "-")):
            config._validate_transcription_worker_exclusivity()


class TestRealtimeWorkerExclusivity:
    def test_baseline_aggregated_is_accepted(self):
        config = create_config()
        config.realtime = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config._validate_realtime_worker_exclusivity()

    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
            DisaggregationMode.ENCODE,
        ],
    )
    def test_non_aggregated_disagg_rejected(self, mode):
        config = create_config()
        config.realtime = True
        config.disaggregation_mode = mode
        with pytest.raises(ValueError, match="disaggregation-mode=agg"):
            config._validate_realtime_worker_exclusivity()

    def test_embedding_combination_rejected(self):
        config = create_config()
        config.realtime = True
        config.embedding_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="embedding-worker"):
            config._validate_realtime_worker_exclusivity()

    def test_classify_combination_rejected(self):
        config = create_config()
        config.realtime = True
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="classify-worker"):
            config._validate_realtime_worker_exclusivity()

    def test_rerank_combination_rejected(self):
        config = create_config()
        config.realtime = True
        config.rerank_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="rerank-worker"):
            config._validate_realtime_worker_exclusivity()

    def test_multimodal_combination_rejected(self):
        config = create_config()
        config.realtime = True
        config.enable_multimodal = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="multimodal"):
            config._validate_realtime_worker_exclusivity()

    def test_benchmark_mode_rejected(self):
        config = create_config()
        config.realtime = True
        config.benchmark_mode = "agg"
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="benchmark-mode"):
            config._validate_realtime_worker_exclusivity()

    def test_lora_rejected(self):
        config = create_config()
        config.realtime = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.engine_args = SimpleNamespace(enable_lora=True)
        with pytest.raises(ValueError, match="enable-lora"):
            config._validate_realtime_worker_exclusivity()

    @pytest.mark.parametrize(
        "attribute, value, option",
        [
            ("custom_encoder_class", "my_pkg.MyEncoder", "custom-encoder-class"),
            ("gms_shadow_mode", True, "gms-shadow-mode"),
            ("enable_rl", True, "enable-rl"),
            ("headless", True, "headless"),
        ],
    )
    def test_unsupported_worker_options_rejected(self, attribute, value, option):
        config = create_config()
        config.realtime = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        setattr(config, attribute, value)

        with pytest.raises(ValueError, match=option):
            config._validate_realtime_worker_exclusivity()

    def test_absent_engine_args_reads_as_lora_disabled(self):
        """Only parse_args attaches engine_args, so a config assembled in code
        never has one. Treat that as LoRA disabled rather than failing on the
        missing attribute."""
        config = create_config()
        del config.engine_args
        config.realtime = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED

        config._validate_realtime_worker_exclusivity()


class TestClassifyWorkerExclusivity:
    """--classify-worker mirrors the embedding-worker constraints (both are
    pooling roles) and is additionally exclusive with --embedding-worker.
    """

    def test_baseline_aggregated_is_accepted(self):
        config = create_config()
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        # Must not raise.
        config._validate_classify_worker_exclusivity()

    def test_embedding_worker_combination_rejected(self):
        config = create_config()
        config.classify_worker = True
        config.embedding_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="mutually exclusive"):
            config._validate_classify_worker_exclusivity()

    def test_absent_engine_args_reads_as_lora_disabled(self):
        """Kept alongside the --realtime case: the two rules read engine_args
        independently, so each needs its own missing-attribute check."""
        config = create_config()
        del config.engine_args
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED

        config._validate_classify_worker_exclusivity()

    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
            DisaggregationMode.ENCODE,
        ],
    )
    def test_non_aggregated_disagg_rejected(self, mode):
        config = create_config()
        config.classify_worker = True
        config.disaggregation_mode = mode
        with pytest.raises(ValueError, match="disaggregation-mode=agg"):
            config._validate_classify_worker_exclusivity()

    def test_multimodal_combination_rejected(self):
        config = create_config()
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.enable_multimodal = True
        with pytest.raises(ValueError, match="multimodal"):
            config._validate_classify_worker_exclusivity()

    def test_benchmark_mode_rejected(self):
        config = create_config()
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.benchmark_mode = "agg"
        with pytest.raises(ValueError, match="benchmark-mode"):
            config._validate_classify_worker_exclusivity()

    def test_headless_combination_rejected(self):
        """Headless returns from main.worker() before WorkerFactory.create(),
        so the classify/pooling endpoint would never register — the process
        would come up healthy and serve nothing."""
        config = create_config()
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.headless = True
        with pytest.raises(ValueError, match="headless"):
            config._validate_classify_worker_exclusivity()

    def test_enable_lora_combination_rejected(self):
        """The pooling-family handler never forwards lora_request to
        engine_client.encode(), so an adapter-targeted request would silently
        run against the base model."""
        config = create_config()
        config.classify_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.engine_args = SimpleNamespace(enable_lora=True)
        with pytest.raises(ValueError, match="enable-lora"):
            config._validate_classify_worker_exclusivity()

    def test_no_op_when_classify_worker_disabled(self):
        config = create_config()
        config.classify_worker = False
        config.benchmark_mode = "agg"
        config.headless = True
        config._validate_classify_worker_exclusivity()


class TestRerankWorkerExclusivity:
    """--rerank-worker is a pooling role with the classify-worker constraints,
    and is exclusive with the other pooling roles."""

    def test_baseline_aggregated_is_accepted(self):
        config = create_config()
        config.rerank_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config._validate_rerank_worker_exclusivity()

    @pytest.mark.parametrize("role", ["embedding_worker", "classify_worker"])
    def test_other_pooling_role_rejected(self, role):
        config = create_config()
        config.rerank_worker = True
        setattr(config, role, True)
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="one pooling role"):
            config._validate_rerank_worker_exclusivity()

    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
            DisaggregationMode.ENCODE,
        ],
    )
    def test_non_aggregated_disagg_rejected(self, mode):
        config = create_config()
        config.rerank_worker = True
        config.disaggregation_mode = mode
        with pytest.raises(ValueError, match="disaggregation-mode=agg"):
            config._validate_rerank_worker_exclusivity()

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("enable_multimodal", True, "multimodal"),
            ("benchmark_mode", "agg", "benchmark-mode"),
            ("headless", True, "headless"),
            ("gms_shadow_mode", True, "gms-shadow-mode"),
            ("engine_args", SimpleNamespace(enable_lora=True), "enable-lora"),
        ],
    )
    def test_incompatible_option_rejected(self, field, value, match):
        config = create_config()
        config.rerank_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        setattr(config, field, value)
        with pytest.raises(ValueError, match=match):
            config._validate_rerank_worker_exclusivity()

    def test_transcription_worker_rejected(self):
        config = create_config()
        config.transcription_worker = True
        config.rerank_worker = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        with pytest.raises(ValueError, match="--rerank-worker"):
            config._validate_transcription_worker_exclusivity()

    def test_no_op_when_rerank_worker_disabled(self):
        config = create_config()
        config.rerank_worker = False
        config.benchmark_mode = "agg"
        config.headless = True
        config._validate_rerank_worker_exclusivity()


@pytest.mark.usefixtures("vllm_cpu_platform_when_no_accelerator")
class TestParseArgsLoraExclusivity:
    """The --enable-lora exclusivity rules must fire on the real CLI path.

    The tests above call the validators directly with engine_args already set,
    so they pass even when parse_args never supplies engine_args before
    validate() runs. These drive the whole command line instead, which is the
    only place that ordering is observable.
    """

    @staticmethod
    def _parse(extra_argv):
        return parse_args(["--model", "Qwen/Qwen3-0.6B", *extra_argv])

    def test_realtime_with_enable_lora_is_rejected(self):
        with pytest.raises(ValueError, match="enable-lora"):
            self._parse(["--endpoint-types", "realtime", "--enable-lora"])

    def test_classify_worker_with_enable_lora_is_rejected(self):
        """Kept separate from the --realtime case: the classify rule may be
        removed once LoRA is supported on pooling-family workers, and the
        --realtime rule is independent of that."""
        with pytest.raises(ValueError, match="enable-lora"):
            self._parse(["--classify-worker", "--enable-lora"])

    @pytest.mark.usefixtures("clear_dyn_vllm_env")
    def test_rerank_worker_with_systemone_serial_is_rejected(self):
        with pytest.raises(ValueError, match="--rerank-worker"):
            self._parse(["--rerank-worker", "--systemone-serial"])

    @pytest.mark.usefixtures("clear_dyn_vllm_env")
    def test_rerank_worker_with_enable_lora_is_rejected(self):
        with pytest.raises(ValueError, match="enable-lora"):
            self._parse(["--rerank-worker", "--enable-lora"])

    def test_enable_lora_alone_is_accepted(self):
        config = self._parse(["--enable-lora"])
        assert config.engine_args.enable_lora is True

    def test_realtime_alone_is_accepted(self):
        config = self._parse(["--endpoint-types", "realtime"])
        assert config.realtime is True
        assert not config.engine_args.enable_lora


@pytest.mark.usefixtures("vllm_cpu_platform_when_no_accelerator")
@pytest.mark.parametrize(
    "flag",
    [
        ["--default-chat-template-kwargs", '{"enable_thinking": false}'],
        ['--default_chat_template_kwargs={"enable_thinking": false}'],
        ["--default-chat-template-kwargs.enable_thinking", "false"],
    ],
)
def test_default_chat_template_kwargs_points_to_the_frontend(flag):
    with pytest.raises(ValueError, match="python -m dynamo.frontend"):
        parse_args(["--model", "Qwen/Qwen3-0.6B", *flag])


class TestValidateCustomEncoder:
    """--custom-encoder-class is an in-process, aggregated-only multimodal
    component, so validation must require --enable-multimodal and reject any
    non-aggregated disaggregation mode (where the custom-encoder branch is
    never reached) up front.
    """

    def test_requires_enable_multimodal(self):
        # Without the gate the custom encoder processes images while multimodal
        # is disabled, bypassing the normal multimodal enable check.
        config = create_config()
        config.custom_encoder_class = "my_pkg.MyEncoder"
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.enable_multimodal = False
        with pytest.raises(ValueError, match="enable-multimodal"):
            config._validate_custom_encoder()

    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
            DisaggregationMode.ENCODE,
        ],
    )
    def test_non_aggregated_mode_rejected(self, mode):
        config = create_config()
        config.custom_encoder_class = "my_pkg.MyEncoder"
        config.enable_multimodal = True
        config.disaggregation_mode = mode
        with pytest.raises(ValueError, match="agg"):
            config._validate_custom_encoder()

    def test_use_vllm_tokenizer_rejected(self):
        # --use-vllm-tokenizer routes to text mode, which never invokes the
        # custom encoder, so the encoder would load but sit unused. Reject it.
        config = create_config()
        config.custom_encoder_class = "my_pkg.MyEncoder"
        config.enable_multimodal = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.use_vllm_tokenizer = True
        with pytest.raises(ValueError, match="use-vllm-tokenizer"):
            config._validate_custom_encoder()

    def test_frontend_decoding_rejected(self):
        # --frontend-decoding pre-decodes images to tensors; the custom encoder
        # consumes URLs, so the decoded inputs would fail extraction. Reject it.
        config = create_config()
        config.custom_encoder_class = "my_pkg.MyEncoder"
        config.enable_multimodal = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.frontend_decoding = True
        with pytest.raises(ValueError, match="frontend-decoding"):
            config._validate_custom_encoder()

    def test_accepted_when_agg_and_multimodal(self):
        config = create_config()
        config.custom_encoder_class = "my_pkg.MyEncoder"
        config.enable_multimodal = True
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        # Must not raise.
        config._validate_custom_encoder()

    def test_no_op_when_unset(self):
        # No custom encoder → validator must not touch unrelated configs.
        config = create_config()
        config.custom_encoder_class = None
        config.enable_multimodal = False
        config._validate_custom_encoder()


class TestEmbeddingWorkerProcesses:
    @pytest.fixture(autouse=True)
    def clear_port_and_failover_env(self, monkeypatch):
        """Keep validation tests independent of the launcher environment."""
        for env_name in (
            "DYN_SYSTEM_PORT",
            "DYN_TCP_RPC_PORT",
            "DYN_FORWARDPASS_METRIC_PORT",
            "NIXL_TELEMETRY_ENABLE",
            "NIXL_TELEMETRY_EXPORTER",
            "NIXL_TELEMETRY_PROMETHEUS_PORT",
            "DYN_VLLM_EMBEDDING_PROCESS_ROLE",
            "ENGINE_ID",
            "CONTAINER_NAME",
            "FAILOVER_LOCK_PATH",
        ):
            monkeypatch.delenv(env_name, raising=False)

    def test_default_single_process_is_accepted(self):
        config = create_config()
        config._validate_embedding_worker_processes()

    def test_multiple_processes_require_embedding_worker(self):
        config = create_config()
        config.embedding_worker_processes = 4
        with pytest.raises(ValueError, match="requires --embedding-worker"):
            config._validate_embedding_worker_processes()

    def test_multiple_embedding_processes_are_accepted(self):
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 8
        config._validate_embedding_worker_processes()

    @pytest.mark.parametrize("count", [0, -1])
    def test_process_count_must_be_positive(self, count):
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = count
        with pytest.raises(ValueError, match="at least 1"):
            config._validate_embedding_worker_processes()

    def test_headless_is_rejected(self):
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        config.headless = True
        with pytest.raises(ValueError, match="--headless"):
            config._validate_embedding_worker_processes()

    def test_system_port_range_that_overflows_is_rejected(self, monkeypatch):
        monkeypatch.setenv("DYN_SYSTEM_PORT", "65534")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        with pytest.raises(ValueError, match="exceeds the maximum port 65535"):
            config._validate_embedding_worker_processes()

    def test_system_port_range_that_fits_is_accepted(self, monkeypatch):
        monkeypatch.setenv("DYN_SYSTEM_PORT", "19401")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        config._validate_embedding_worker_processes()

    def test_system_port_range_collision_with_fpm_is_rejected(self, monkeypatch):
        monkeypatch.setenv("DYN_SYSTEM_PORT", "20379")
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "20380")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3

        with pytest.raises(
            ValueError,
            match=(
                "DYN_SYSTEM_PORT reserves 20379-20381, while "
                "DYN_FORWARDPASS_METRIC_PORT reserves 20380"
            ),
        ):
            config._validate_embedding_worker_processes()

    def test_system_port_range_adjacent_to_fpm_is_accepted(self, monkeypatch):
        monkeypatch.setenv("DYN_SYSTEM_PORT", "20377")
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "20380")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3
        config._validate_embedding_worker_processes()

    def test_disabled_nixl_prometheus_port_is_not_reserved(self, monkeypatch):
        monkeypatch.setenv("DYN_SYSTEM_PORT", "19089")
        monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "n")
        monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus")
        monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", "19090")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3
        config._validate_embedding_worker_processes()

    def test_active_non_system_listeners_cannot_overlap(self, monkeypatch):
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "19090")
        monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "y")
        monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus")
        monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", "19090")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3

        with pytest.raises(
            ValueError,
            match=(
                "DYN_FORWARDPASS_METRIC_PORT reserves 19090, while "
                "NIXL_TELEMETRY_PROMETHEUS_PORT reserves 19090"
            ),
        ):
            config._validate_embedding_worker_processes()

    # prometheus_mp: dynamo_nixl_telemetry switches to it while vLLM builds the
    # engine arguments, before this validation runs.
    @pytest.mark.parametrize("exporter", ["prometheus", "prometheus_mp"])
    @pytest.mark.parametrize(
        ("system_port", "nixl_port", "reserved_port"),
        [("19089", "19090", "19090"), ("9090", None, "9090")],
    )
    def test_nixl_port_collision_is_rejected(
        self, monkeypatch, system_port, nixl_port, reserved_port, exporter
    ):
        monkeypatch.setenv("DYN_SYSTEM_PORT", system_port)
        monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "y")
        monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", exporter)
        if nixl_port is not None:
            monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", nixl_port)
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3

        with pytest.raises(
            ValueError,
            match=f"NIXL_TELEMETRY_PROMETHEUS_PORT reserves {reserved_port}",
        ):
            config._validate_embedding_worker_processes()

    def test_invalid_nixl_configuration_is_rejected(self, monkeypatch):
        monkeypatch.setenv("NIXL_TELEMETRY_ENABLE", "y")
        monkeypatch.setenv("NIXL_TELEMETRY_EXPORTER", "prometheus")
        monkeypatch.setenv("NIXL_TELEMETRY_PROMETHEUS_PORT", "not-a-port")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3

        with pytest.raises(ValueError, match="NIXL_TELEMETRY_PROMETHEUS_PORT"):
            config._validate_embedding_worker_processes()

    def test_fixed_tcp_rpc_port_is_rejected(self, monkeypatch):
        monkeypatch.setenv("DYN_TCP_RPC_PORT", "25000")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        config.request_plane = "tcp"

        with pytest.raises(ValueError, match="DYN_TCP_RPC_PORT cannot be fixed"):
            config._validate_embedding_worker_processes()

    def test_fixed_tcp_rpc_port_is_ignored_for_nats(self, monkeypatch):
        monkeypatch.setenv("DYN_TCP_RPC_PORT", "25000")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        config.request_plane = "nats"
        config._validate_embedding_worker_processes()

    def test_intra_pod_failover_is_rejected(self, monkeypatch):
        monkeypatch.setenv("ENGINE_ID", "1")
        monkeypatch.setenv("CONTAINER_NAME", "engine-1")
        monkeypatch.setenv("FAILOVER_LOCK_PATH", "/shared/failover.lock")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4

        with pytest.raises(ValueError, match="intra-pod failover"):
            config._validate_embedding_worker_processes()

    def test_inter_pod_failover_marker_is_not_rejected(self, monkeypatch):
        monkeypatch.setenv("ENGINE_ID", "1")
        monkeypatch.setenv("CONTAINER_NAME", "main")
        monkeypatch.setenv("FAILOVER_LOCK_PATH", "/shared/failover.lock")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        config._validate_embedding_worker_processes()

    @pytest.mark.parametrize("raw", ["-1", "0", "", "not-a-port"])
    def test_disabled_or_unparseable_system_port_skips_range_check(
        self, monkeypatch, raw
    ):
        """No range is reserved unless the parent asked for a real port."""
        monkeypatch.setenv("DYN_SYSTEM_PORT", raw)
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4096
        config._validate_embedding_worker_processes()

    def test_child_skips_phantom_system_port_overflow(self, monkeypatch):
        """A child near the top of the port space must not validate base+i..base+i+N-1.

        Parent DYN_SYSTEM_PORT=65533 with N=3 claims 65533-65535 and is legal.
        After _child_environment, child index 1 sees 65534 and would otherwise
        check 65534-65536, which exceeds MAX_PORT.
        """
        monkeypatch.setenv("DYN_VLLM_EMBEDDING_PROCESS_ROLE", "child")
        monkeypatch.setenv("DYN_SYSTEM_PORT", "65534")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3
        config._validate_embedding_worker_processes()

    def test_child_skips_phantom_adjacent_fpm_collision(self, monkeypatch):
        """A child must not treat ports past the parent's range as reserved.

        Parent base=20377 with N=3 claims 20377-20379; FPM at 20380 is adjacent
        and legal. Child index 1 sees 20378 and would otherwise check 20378-20380.
        """
        monkeypatch.setenv("DYN_VLLM_EMBEDDING_PROCESS_ROLE", "child")
        monkeypatch.setenv("DYN_SYSTEM_PORT", "20378")
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "20380")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 3
        config._validate_embedding_worker_processes()

    def test_child_still_rejects_headless(self, monkeypatch):
        """Skipping the phantom range check must not skip the other N>1 guards."""
        monkeypatch.setenv("DYN_VLLM_EMBEDDING_PROCESS_ROLE", "child")
        config = create_config()
        config.embedding_worker = True
        config.embedding_worker_processes = 4
        config.headless = True
        with pytest.raises(ValueError, match="--headless"):
            config._validate_embedding_worker_processes()


class TestFreezeGcAfterInit:
    """--freeze-gc-after-init is opt-in and rejected where it cannot run."""

    def test_is_opt_in(self, monkeypatch):
        monkeypatch.delenv("DYN_VLLM_FREEZE_GC_AFTER_INIT", raising=False)
        parser = argparse.ArgumentParser()
        DynamoVllmArgGroup().add_arguments(parser)

        assert parser.parse_args([]).freeze_gc_after_init is False
        assert parser.parse_args(["--freeze-gc-after-init"]).freeze_gc_after_init
        assert DynamoVllmConfig.freeze_gc_after_init is False

    def test_env_enables(self, monkeypatch):
        monkeypatch.setenv("DYN_VLLM_FREEZE_GC_AFTER_INIT", "true")
        parser = argparse.ArgumentParser()
        DynamoVllmArgGroup().add_arguments(parser)

        assert parser.parse_args([]).freeze_gc_after_init is True

    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.AGGREGATED,
            DisaggregationMode.DECODE,
            DisaggregationMode.PREFILL,
        ],
    )
    def test_registering_roles_accepted(self, mode):
        config = create_config()
        config.freeze_gc_after_init = True
        config.disaggregation_mode = mode
        config._validate_freeze_gc_after_init()

    def test_encode_rejected(self):
        config = create_config()
        config.freeze_gc_after_init = True
        config.disaggregation_mode = DisaggregationMode.ENCODE
        with pytest.raises(ValueError, match="--freeze-gc-after-init"):
            config._validate_freeze_gc_after_init()

    def test_headless_rejected(self):
        config = create_config()
        config.freeze_gc_after_init = True
        config.headless = True
        with pytest.raises(ValueError, match="--headless"):
            config._validate_freeze_gc_after_init()

    def test_disabled_skips_checks(self):
        config = create_config()
        config.headless = True
        config.disaggregation_mode = DisaggregationMode.ENCODE
        config._validate_freeze_gc_after_init()
