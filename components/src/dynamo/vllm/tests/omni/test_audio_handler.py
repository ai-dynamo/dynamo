# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AudioGenerationHandler."""

import asyncio
import base64
import http.server
import socket
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

try:
    import soundfile as sf

    import dynamo.common.http as dynamo_http
    from dynamo.common.http import (
        AiohttpClient,
        HttpClient,
        HttpConfigurationError,
        HttpConnectionError,
    )
    from dynamo.common.http.url_validator import UrlValidationError, UrlValidationPolicy
    from dynamo.common.multimodal import media_source
    from dynamo.common.protocols import MEDIA_PASSTHROUGH_KEY
    from dynamo.common.protocols.audio_protocol import (
        AudioNvExt,
        NvCreateAudioSpeechRequest,
    )
    from dynamo.common.utils.output_modalities import RequestType
    from dynamo.vllm.omni import audex as audex_module
    from dynamo.vllm.omni import audio_handler as audio_handler_module
    from dynamo.vllm.omni.audio_handler import AudioGenerationHandler
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

try:
    import vllm_omni.model_executor.models.audex.prompt  # noqa: F401
    import vllm_omni.model_executor.models.audex.tta  # noqa: F401

    _AUDEX_AVAILABLE = True
except ImportError:
    _AUDEX_AVAILABLE = False

# The Audex tests exercise vLLM-Omni's model-owned prompt and RVQ builders,
# which only ship in Audex-capable builds. Skip rather than fail on a build
# without them, matching the optional-dependency guard above.
requires_audex = pytest.mark.skipif(
    not _AUDEX_AVAILABLE,
    reason="vLLM-Omni build has no Audex support (model_executor.models.audex)",
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _make_audio_handler(engine_client=None, **config_overrides):
    """Create an AudioGenerationHandler with mocked dependencies."""
    config = MagicMock()
    config.model = "test-tts-model"
    config.served_model_name = None
    config.tts_max_instructions_length = 500
    config.tts_max_new_tokens_min = 1
    config.tts_max_new_tokens_max = 4096
    config.tts_ref_audio_timeout = 15
    config.tts_ref_audio_max_bytes = 50 * 1024 * 1024
    for k, v in config_overrides.items():
        setattr(config, k, v)

    if engine_client is None:
        engine_client = MagicMock()
        engine_client.model_config.hf_config = MagicMock(spec=[])

    handler = AudioGenerationHandler(
        config=config,
        engine_client=engine_client,
        media_output_fs=None,
        media_output_http_url=None,
    )
    return handler


class TestValidateTtsRequest:
    """Tests for _validate_tts_request."""

    @pytest.mark.asyncio
    async def test_empty_input_rejected(self):
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(input="   ")
        with pytest.raises(ValueError, match="Input text cannot be empty"):
            await handler.build_engine_inputs(req)

    def test_invalid_task_type_rejected_by_handler(self):
        """The handler owns the task vocabulary, not the shared protocol."""
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(input="hello", task_type="Banana")
        with pytest.raises(ValueError, match="Invalid task_type"):
            handler._validate_tts_request(req)

    def test_valid_task_types_accepted(self):
        handler = _make_audio_handler()
        for task in ("CustomVoice", "VoiceDesign", "Base"):
            req = NvCreateAudioSpeechRequest(input="hello", task_type=task)
            if task == "VoiceDesign":
                req.instructions = "cheerful"
            elif task == "Base":
                req.ref_audio = "data:audio/wav;base64,AAAA"
            handler._validate_tts_request(req)

    def test_voice_design_requires_instructions(self):
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(input="hello", task_type="VoiceDesign")
        with pytest.raises(ValueError, match="instructions"):
            handler._validate_tts_request(req)

    def test_base_requires_ref_audio(self):
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(input="hello", task_type="Base")
        with pytest.raises(ValueError, match="ref_audio"):
            handler._validate_tts_request(req)

    def test_ref_text_only_for_base(self):
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(
            input="hello", task_type="CustomVoice", ref_text="foo"
        )
        with pytest.raises(ValueError, match="only valid for Base"):
            handler._validate_tts_request(req)

    def test_instructions_length_enforced(self):
        handler = _make_audio_handler(tts_max_instructions_length=10)
        req = NvCreateAudioSpeechRequest(input="hello", instructions="x" * 11)
        with pytest.raises(ValueError, match="Instructions too long"):
            handler._validate_tts_request(req)

    def test_max_new_tokens_range(self):
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(input="hello", max_new_tokens=0)
        with pytest.raises(ValueError, match="at least"):
            handler._validate_tts_request(req)

        req = NvCreateAudioSpeechRequest(input="hello", max_new_tokens=99999)
        with pytest.raises(ValueError, match="cannot exceed"):
            handler._validate_tts_request(req)

    def test_invalid_voice_rejected_when_speakers_loaded(self):
        handler = _make_audio_handler()
        handler._tts_supported_speakers = {"vivian", "ryan"}
        req = NvCreateAudioSpeechRequest(input="hello", voice="nonexistent")
        with pytest.raises(ValueError, match="Invalid voice"):
            handler._validate_tts_request(req)

    def test_valid_voice_accepted(self):
        handler = _make_audio_handler()
        handler._tts_supported_speakers = {"vivian", "ryan"}
        req = NvCreateAudioSpeechRequest(input="hello", voice="Vivian")
        handler._validate_tts_request(req)  # Should not raise

    def test_invalid_language_rejected_when_languages_loaded(self):
        handler = _make_audio_handler()
        handler._tts_supported_languages = {"english", "chinese"}
        req = NvCreateAudioSpeechRequest(input="hello", language="Klingon")
        with pytest.raises(ValueError, match="Invalid language"):
            handler._validate_tts_request(req)

    def test_auto_language_always_accepted(self):
        handler = _make_audio_handler()
        handler._tts_supported_languages = {"english"}
        req = NvCreateAudioSpeechRequest(input="hello", language="Auto")
        handler._validate_tts_request(req)  # Should not raise


class TestCheckpointVariant:
    @staticmethod
    def _handler(tts_model_type=None, model=None):
        handler = _make_audio_handler()
        handler.engine_client.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(tts_model_type=tts_model_type), model=model
        )
        return handler

    @staticmethod
    def _request(task):
        req = NvCreateAudioSpeechRequest(input="hello", task_type=task)
        if task == "VoiceDesign":
            req.instructions = "cheerful"
        elif task == "Base":
            req.ref_audio = "data:audio/wav;base64,AAAA"
        return req

    @pytest.mark.parametrize(
        "configured, variant",
        [
            ("custom_voice", "CustomVoice"),
            ("VoiceDesign", "VoiceDesign"),
            ("base", "Base"),
        ],
    )
    def test_the_checkpoint_task_is_accepted(self, configured, variant):
        handler = self._handler(tts_model_type=configured)
        handler._validate_tts_request(self._request(variant))

    def test_another_task_is_refused(self):
        handler = self._handler(tts_model_type="custom_voice")
        with pytest.raises(ValueError, match="does not support"):
            handler._validate_tts_request(self._request("Base"))

    def test_reference_inputs_imply_base_without_task_type(self):
        handler = self._handler(tts_model_type="base")
        req = NvCreateAudioSpeechRequest(
            input="hello", ref_audio="data:audio/wav;base64,AAAA"
        )
        handler._validate_tts_request(req)
        assert handler._tts_task_type(req) == "Base"

    def test_reference_inputs_without_task_type_are_refused_by_other_checkpoints(
        self,
    ):
        handler = self._handler(tts_model_type="custom_voice")
        req = NvCreateAudioSpeechRequest(input="hello", ref_text="hi")
        with pytest.raises(ValueError, match="does not support"):
            handler._validate_tts_request(req)

    @pytest.mark.parametrize(
        "model, task",
        [
            ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "Base"),
            (
                "/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/abc123",
                "CustomVoice",
            ),
            ("/models/qwen3_tts.voice-design", "CustomVoice"),
        ],
    )
    def test_model_path_is_used_without_metadata(self, model, task):
        handler = self._handler(model=model)
        with pytest.raises(ValueError, match="does not support"):
            handler._validate_tts_request(self._request(task))

    @pytest.mark.parametrize(
        "model, restricted",
        [("/models/Qwen3-TTS-12Hz-0.6B-CustomVoice", True), (None, False)],
    )
    def test_missing_hf_config_falls_back_to_the_model_path(self, model, restricted):
        handler = self._handler()
        handler.engine_client.model_config = SimpleNamespace(model=model)
        req = self._request("Base")
        if restricted:
            with pytest.raises(ValueError, match="does not support"):
                handler._validate_tts_request(req)
        else:
            handler._validate_tts_request(req)

    @pytest.mark.parametrize("model", ["/data/database", "/models/base/export"])
    def test_unknown_variant_is_not_restricted(self, model):
        handler = self._handler(tts_model_type="other", model=model)
        handler._validate_tts_request(self._request("CustomVoice"))

    def test_metadata_wins_over_the_model_path(self):
        handler = self._handler(tts_model_type="base", model="/m/x-CustomVoice")
        handler._validate_tts_request(self._request("Base"))

    @pytest.mark.asyncio
    async def test_mismatch_is_refused_before_ref_audio_is_fetched(self):
        handler = self._handler(tts_model_type="custom_voice")
        handler._resolve_ref_audio = fetch = MagicMock()
        with pytest.raises(ValueError, match="does not support"):
            await handler._engine_inputs_tts(self._request("Base"), stream_audio=False)
        fetch.assert_not_called()


class TestIsTtsModel:
    """Tests for _is_tts_model detection."""

    def test_qwen3_tts_detected(self):
        handler = _make_audio_handler()
        stage = MagicMock()
        stage.model_stage = "qwen3_tts"
        handler.engine_client.stage_list = [stage]
        assert handler._is_tts_model() is True

    def test_non_tts_model(self):
        handler = _make_audio_handler()
        stage = MagicMock()
        stage.model_stage = "diffusion"
        handler.engine_client.stage_list = [stage]
        assert handler._is_tts_model() is False

    def test_no_stage_list(self):
        handler = _make_audio_handler()
        handler.engine_client.stage_list = None
        assert handler._is_tts_model() is False


def test_tts_prompt_len_uses_prompt_embeds_builder(monkeypatch):
    estimator = MagicMock(return_value=37)
    monkeypatch.setattr(
        audio_handler_module,
        "Qwen3TTSPromptEmbedsBuilder",
        SimpleNamespace(estimate_prompt_len_from_additional_information=estimator),
    )

    handler = _make_audio_handler()
    tokenizer = MagicMock(return_value={"input_ids": [1, 2]})
    handler._tts_tokenizer = tokenizer
    codec_language_id = {"english": 1}
    spk_is_dialect = {"vivian": "english"}
    handler.engine_client.model_config.hf_config = SimpleNamespace(
        talker_config=SimpleNamespace(
            codec_language_id=codec_language_id,
            spk_is_dialect=spk_is_dialect,
        )
    )
    tts_params = {"task_type": ["CustomVoice"], "input": "hello"}

    assert handler._estimate_tts_prompt_len(tts_params) == 37

    kwargs = estimator.call_args.kwargs
    assert kwargs["additional_information"] is tts_params
    assert kwargs["task_type"] == "CustomVoice"
    assert kwargs["codec_language_id"] is codec_language_id
    assert kwargs["spk_is_dialect"] is spk_is_dialect
    assert kwargs["tokenize_prompt"]("hello") == [1, 2]
    tokenizer.assert_called_once_with("hello", padding=False)


def test_tts_prompt_len_falls_back_when_builder_is_unavailable(monkeypatch):
    monkeypatch.setattr(audio_handler_module, "Qwen3TTSPromptEmbedsBuilder", None)

    assert _make_audio_handler()._estimate_tts_prompt_len({}) == 2048


def test_audex_request_fails_cleanly_without_audex_support(monkeypatch):
    """A build without the Audex modules must report a request error.

    RuntimeError is one of the types the handler turns into an error response,
    so the request fails instead of the exception escaping the generator.
    """
    monkeypatch.setattr(audex_module, "audex_prompt", None)

    with pytest.raises(RuntimeError, match="no Audex support"):
        audex_module.AudexRequestAdapter._prompt_builders(audex_module.MODEL_TYPE_TTS)


def test_tts_prompt_len_propagates_estimator_errors(monkeypatch):
    estimator = MagicMock(side_effect=RuntimeError("estimator failed"))
    monkeypatch.setattr(
        audio_handler_module,
        "Qwen3TTSPromptEmbedsBuilder",
        SimpleNamespace(estimate_prompt_len_from_additional_information=estimator),
    )
    handler = _make_audio_handler()
    handler._tts_tokenizer = MagicMock(return_value={"input_ids": [1, 2]})

    with pytest.raises(RuntimeError, match="estimator failed"):
        handler._estimate_tts_prompt_len({})


@pytest.mark.asyncio
@pytest.mark.skipif(
    audio_handler_module.Qwen3TTSPromptEmbedsBuilder is None,
    reason="vLLM-Omni build has no Qwen3-TTS prompt estimator",
)
@pytest.mark.parametrize("has_codec_config", [True, False])
async def test_base_ref_audio_sets_ref_code_length(tmp_path, has_codec_config):
    """Base cloning runs vLLM-Omni's real estimator, which needs the ref code length."""
    if has_codec_config:
        (tmp_path / "speech_tokenizer").mkdir()
        (tmp_path / "speech_tokenizer" / "config.json").write_text(
            '{"output_sample_rate": 24000, "encode_downsample_rate": 1920}'
        )
    stage = MagicMock()
    stage.model_stage = "qwen3_tts"
    engine_client = MagicMock()
    engine_client.stage_list = [stage]
    engine_client.model_config.model = str(tmp_path)
    engine_client.model_config.revision = None
    engine_client.model_config.hf_config = SimpleNamespace(tts_model_type="base")
    # The handler reads the codec frame rate when it is built.
    handler = _make_audio_handler(engine_client=engine_client)
    handler._tts_tokenizer = MagicMock(return_value={"input_ids": list(range(8))})

    async def build(samples, extra_args=None, rate=24000):
        wav = TestResolveRefAudio._wav_bytes(samples=samples, rate=rate)
        req = NvCreateAudioSpeechRequest(
            input="A new sentence rendered from the reference voice.",
            task_type="Base",
            ref_audio=TestResolveRefAudio._data_uri(wav),
            ref_text="This recording supplies a reference voice.",
            language="English",
            extra_args=extra_args,
        )
        return (await handler.build_engine_inputs(req)).prompt

    client_override = {MEDIA_PASSTHROUGH_KEY: {"ref_code_length": 1}}
    for samples in (0, 768, 23999):
        with pytest.raises(ValueError, match="at least 1 second"):
            await build(samples, client_override)

    for samples, rate in ((1000, 1000), (1023, 1000), (1024, 999), (384000, 384000)):
        with pytest.raises(ValueError, match="sample rate or sample count"):
            await build(samples, client_override, rate=rate)

    if not has_codec_config:
        # An unknown frame rate is still a client error, never a made-up length.
        with pytest.raises(ValueError, match="requires either .voice_clone_prompt"):
            await build(103680, client_override)
        return

    # 12.5 Hz codec: 4.32 s is ceil(4.32 * 12.5) = 54 frames; the client's 1 loses.
    long_prompt = await build(103680, client_override)
    short_prompt = await build(24000)
    assert long_prompt["additional_information"]["ref_code_length"] == [54]
    assert short_prompt["additional_information"]["ref_code_length"] == [13]
    assert (
        len(long_prompt["prompt_token_ids"]) - len(short_prompt["prompt_token_ids"])
        == 41
    )
    for samples, rate in ((1024, 1000), (200000, 200000)):
        prompt = await build(samples, rate=rate)
        assert prompt["additional_information"]["ref_code_length"] == [13]


class TestEngineInputsFromAudio:
    """Tests for build_engine_inputs."""

    @pytest.mark.asyncio
    async def test_generic_path_for_non_tts(self):
        """Non-TTS model gets plain text prompt."""
        handler = _make_audio_handler()
        stage = MagicMock()
        stage.model_stage = "diffusion"
        handler.engine_client.stage_list = [stage]

        req = NvCreateAudioSpeechRequest(input="Hello world")
        inputs = await handler.build_engine_inputs(req)
        assert inputs.request_type == RequestType.AUDIO_GENERATION
        assert inputs.prompt["prompt"] == "Hello world"
        assert inputs.sampling_params_list is None
        assert inputs.stream_audio is True

    @pytest.mark.asyncio
    async def test_empty_input_rejected(self):
        handler = _make_audio_handler()
        req = NvCreateAudioSpeechRequest(input="  ")
        with pytest.raises(ValueError, match="empty"):
            await handler.build_engine_inputs(req)

    @pytest.mark.asyncio
    async def test_speed_propagated(self):
        """Speed from request is stored in EngineInputs."""
        handler = _make_audio_handler()
        handler.engine_client.stage_list = None  # non-TTS path
        req = NvCreateAudioSpeechRequest(input="hello", speed=2.0)
        inputs = await handler.build_engine_inputs(req)
        assert inputs.speed == 2.0
        assert inputs.stream_audio is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_args",
        [
            {"response_format": "mp3"},
            {"response_format": "WAV"},
            {"response_format": ""},
            {"response_format": "pcm", "data_source": "url"},
        ],
    )
    async def test_non_streaming_eligibility(self, request_args):
        handler = _make_audio_handler()
        handler.engine_client.stage_list = None

        inputs = await handler.build_engine_inputs(
            NvCreateAudioSpeechRequest(input="hello", **request_args)
        )

        assert inputs.stream_audio is False


def _make_audex_handler(*stages, **config_overrides):
    """Audio handler whose engine reports the given Audex ``model_stage`` names."""
    handler = _make_audio_handler(**config_overrides)
    handler.engine_client.stage_list = [
        SimpleNamespace(model_stage=stage) for stage in stages
    ]
    handler.engine_client.stage_configs = []
    handler.engine_client.default_sampling_params_list = [
        SimpleNamespace(max_tokens=2048, temperature=0.1, extra_args=None),
        SimpleNamespace(max_tokens=8192, temperature=0.0, extra_args=None),
    ]
    return handler


class TestAudexModelDetection:
    """Tests for AudexRequestAdapter.model_type."""

    def test_tts_pipeline_detected(self):
        """thinker + code2wav is the speech pipeline."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        assert handler.audex.model_type() == "audex"

    def test_tta_pipeline_detected(self):
        """tta_thinker + xcodec is the text-to-audio pipeline."""
        handler = _make_audex_handler("audex_tta_thinker", "audex_xcodec")
        assert handler.audex.model_type() == "audex_tta"

    def test_s2s_pipeline_detected(self):
        """audex_omni is speech-capable only alongside the code2wav decoder."""
        handler = _make_audex_handler("audex_omni", "audex_code2wav")
        assert handler.audex.model_type() == "audex"

    def test_thinker_only_pipeline_is_not_speech(self):
        """The thinker-only deployment is text-final: no speech path."""
        handler = _make_audex_handler("audex_omni")
        assert handler.audex.model_type() is None

    def test_non_audex_pipeline(self):
        """A non-Audex stage name must not take the Audex path."""
        handler = _make_audex_handler("qwen3_tts")
        assert handler.audex.model_type() is None

    @pytest.mark.parametrize("is_typed", [False, True])
    def test_stage_configs_shapes(self, is_typed):
        handler = _make_audio_handler()
        handler.engine_client.stage_list = []
        handler.engine_client.stage_configs = [
            (
                SimpleNamespace(model_stage="audex_thinker")
                if is_typed
                else SimpleNamespace(engine_args={"model_stage": "audex_thinker"})
            ),
            {"engine_args": {"model_stage": "audex_code2wav"}},
        ]
        assert handler.audex.model_type() == "audex"

    def test_prepare_rejects_an_unknown_model_type(self):
        """An unrecognized task must fail, not fall through to the TTS branch.

        Every branch in the adapter reads "not TTA" as TTS, so a bad value would
        otherwise be served with the wrong prompt and codec space -- audible
        garbage rather than an error.
        """
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="Hello world")

        with pytest.raises(ValueError, match="unknown Audex model type"):
            handler.audex.prepare(req, "r1", "audex_tts")


@requires_audex
class TestAudexEngineInputs:
    """Tests for the Audex prompt/param contract."""

    @pytest.mark.asyncio
    async def test_tts_prompt_primes_codec_generation(self):
        """The ChatML prompt must prime <speechgen_start>, not pass raw text.

        A plain text prompt makes the thinker emit a text continuation with
        zero codec tokens, which fails the request downstream.
        """
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="Hello world")
        inputs = await handler.build_engine_inputs(req, request_id="r1")

        prompt = inputs.prompt["prompt"]
        assert prompt != "Hello world"
        assert prompt.endswith("<think></think><speechgen_start>")
        assert "Hello world" in prompt
        assert "<|text to speech|>" in prompt
        assert inputs.request_type == RequestType.AUDIO_GENERATION

    @pytest.mark.asyncio
    async def test_tts_unguided_by_default(self):
        """No cfg_scale means no CFG plumbing (the official TTS baseline)."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello")
        inputs = await handler.build_engine_inputs(req, request_id="r1")

        stage0 = inputs.sampling_params_list[0]
        assert "cfg_scale" not in stage0.extra_args
        assert "cfg_pair_id" not in stage0.extra_args
        assert stage0.temperature == 0.1

    @pytest.mark.asyncio
    async def test_guided_request_fails_without_engine_sampling_defaults(self):
        """The defaults are the only channel for the CFG contract.

        Attaching nothing would answer with unguided audio — a different-sounding
        result rather than a reported failure.
        """
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        handler.engine_client.default_sampling_params_list = []
        req = NvCreateAudioSpeechRequest(input="hello", nvext=AudioNvExt(cfg_scale=1.5))

        with pytest.raises(RuntimeError, match="no default_sampling_params_list"):
            await handler.build_engine_inputs(req, request_id="r1")

    @pytest.mark.asyncio
    async def test_unguided_request_needs_no_engine_sampling_defaults(self):
        """Nothing to override, so the engine keeps its own defaults."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        handler.engine_client.default_sampling_params_list = []
        req = NvCreateAudioSpeechRequest(input="hello")

        inputs = await handler.build_engine_inputs(req, request_id="r1")
        assert inputs.sampling_params_list is None

    @pytest.mark.asyncio
    async def test_tts_cfg_scale_one_stays_unguided(self):
        """cfg_scale=1.0 is a no-op scale, so it must not start a CFG pair."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello", nvext=AudioNvExt(cfg_scale=1.0))
        inputs = await handler.build_engine_inputs(req, request_id="r1")
        assert "cfg_scale" not in inputs.sampling_params_list[0].extra_args

    @pytest.mark.asyncio
    async def test_tts_cfg_attaches_pair_contract(self, monkeypatch):
        """Guided requests carry the pair id and a length-matched null prompt."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        monkeypatch.setattr(handler.audex, "tokenizer", lambda model_type: MagicMock())
        import vllm_omni.model_executor.models.audex.prompt as audex_prompt

        monkeypatch.setattr(audex_prompt, "build_null_prompt", lambda cond, tok: "NULL")

        req = NvCreateAudioSpeechRequest(input="hello", nvext=AudioNvExt(cfg_scale=1.5))
        inputs = await handler.build_engine_inputs(req, request_id="r1")

        stage0 = inputs.sampling_params_list[0]
        assert stage0.extra_args["cfg_scale"] == 1.5
        assert stage0.extra_args["cfg_role"] == "cond"
        assert stage0.extra_args["cfg_pair_id"] == "r1"
        assert stage0.extra_args["cfg_null_prompt"] == "NULL"
        # Guidance sharpens the distribution, so temperature drops.
        assert stage0.temperature == 0.05

    @pytest.mark.asyncio
    async def test_guided_request_fails_without_request_id(self):
        """A guided request needs a pair id; decoding unguided would answer it
        with different-sounding audio instead of reporting the broken contract.
        """
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello", nvext=AudioNvExt(cfg_scale=1.5))
        with pytest.raises(RuntimeError, match="needs a request id"):
            await handler.build_engine_inputs(req)

    @pytest.mark.asyncio
    async def test_shared_engine_defaults_not_mutated(self):
        """Per-request CFG state must not leak into the engine's shared defaults."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        shared = handler.engine_client.default_sampling_params_list

        req = NvCreateAudioSpeechRequest(input="hello", max_new_tokens=64)
        inputs = await handler.build_engine_inputs(req, request_id="r1")

        assert inputs.sampling_params_list[0].max_tokens == 64
        assert shared[0].max_tokens == 2048
        assert shared[0].extra_args is None

    @pytest.mark.asyncio
    async def test_tta_prompt_and_rvq_contract(self, monkeypatch):
        """TTA primes <audiogen_start> and always attaches the RVQ phase mask."""
        handler = _make_audex_handler("audex_tta_thinker", "audex_xcodec")
        monkeypatch.setattr(handler.audex, "tokenizer", lambda model_type: MagicMock())
        import vllm_omni.model_executor.models.audex.prompt as audex_prompt
        import vllm_omni.model_executor.models.audex.tta as audex_tta

        monkeypatch.setattr(
            audex_tta, "build_tta_phase_token_ids", lambda tok: ([[1], [2]], 10, 11)
        )
        monkeypatch.setattr(
            audex_prompt, "build_tta_null_prompt", lambda cond, tok: "NULL"
        )

        req = NvCreateAudioSpeechRequest(input="a dog barking")
        inputs = await handler.build_engine_inputs(req, request_id="r1")

        assert inputs.prompt["prompt"].endswith("<think></think><audiogen_start>")
        assert "<|text to audio|>" in inputs.prompt["prompt"]

        extra = inputs.sampling_params_list[0].extra_args
        assert extra["tta_rvq"]["start_tid"] == 10
        assert extra["tta_rvq"]["start_in_prompt"] is True
        # TTA guidance is effectively mandatory; the official default is 3.0.
        assert extra["cfg_scale"] == 3.0
        assert extra["cfg_pair_id"] == "r1"


class TestAudexValidation:
    """Audex rejects parameters it cannot honor instead of ignoring them."""

    @requires_audex
    @pytest.mark.asyncio
    @pytest.mark.parametrize("voice", [None, "", "default", "DEFAULT"])
    async def test_default_voice_accepted(self, voice):
        """An omitted or ``default`` voice names the one built-in voice."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello", voice=voice)
        inputs = await handler.build_engine_inputs(req, request_id="r1")
        assert inputs.prompt["prompt"].endswith("<speechgen_start>")

    @pytest.mark.asyncio
    async def test_named_voice_rejected(self):
        """Audex has one built-in voice; a named voice must not be silently ignored."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello", voice="vivian")
        with pytest.raises(ValueError, match="single built-in voice"):
            await handler.build_engine_inputs(req, request_id="r1")

    @pytest.mark.asyncio
    async def test_tta_voice_rejected(self):
        """Text-to-audio has no voices at all, not even ``default``."""
        handler = _make_audex_handler("audex_tta_thinker", "audex_xcodec")
        req = NvCreateAudioSpeechRequest(input="rain", voice="vivian")
        with pytest.raises(ValueError, match="no voices"):
            await handler.build_engine_inputs(req, request_id="r1")

    @pytest.mark.asyncio
    async def test_ref_audio_rejected(self):
        """Audex cannot clone a reference voice, so ref_audio is an error."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(
            input="hello", ref_audio="data:audio/wav;base64,AAAA"
        )
        with pytest.raises(ValueError, match="reference audio"):
            await handler.build_engine_inputs(req, request_id="r1")

    @pytest.mark.asyncio
    async def test_cfg_scale_out_of_range_rejected(self):
        """cfg_scale outside the supported range fails fast."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(
            input="hello", nvext=AudioNvExt(cfg_scale=50.0)
        )
        with pytest.raises(ValueError, match="cfg_scale"):
            await handler.build_engine_inputs(req, request_id="r1")

    @pytest.mark.asyncio
    async def test_max_new_tokens_out_of_range_rejected(self):
        """max_new_tokens above the codec cap fails fast."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello", max_new_tokens=99999)
        with pytest.raises(ValueError, match="max_new_tokens"):
            await handler.build_engine_inputs(req, request_id="r1")

    @pytest.mark.asyncio
    async def test_empty_input_rejected(self):
        """Whitespace-only input is rejected before the prompt is built."""
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="   ")
        with pytest.raises(ValueError, match="empty"):
            await handler.build_engine_inputs(req, request_id="r1")

    @requires_audex
    @pytest.mark.asyncio
    async def test_audex_never_streams_chunks(self):
        """Audex takes the aggregate path even when the request could stream.

        Per-payload chunk streaming has not been validated for this pipeline, so
        the response carries one complete waveform for a default PCM/WAV request.
        """
        handler = _make_audex_handler("audex_thinker", "audex_code2wav")
        req = NvCreateAudioSpeechRequest(input="hello")
        inputs = await handler.build_engine_inputs(req, request_id="r1")
        assert inputs.stream_audio is False


class TestResolveRefAudio:
    """ref_audio is client-supplied, so every failure must be a clean rejection."""

    @staticmethod
    def _wav_bytes(samples=1600, rate=16000, channels=1):
        import io

        import numpy as np
        import soundfile as sf

        buf = io.BytesIO()
        # Random content so the base64 payload really contains '+' and '/'.
        rng = np.random.default_rng(0)
        shape = (samples,) if channels == 1 else (samples, channels)
        sf.write(buf, rng.standard_normal(shape).astype("float32"), rate, format="WAV")
        return buf.getvalue()

    @staticmethod
    def _data_uri(payload: bytes) -> str:
        import base64

        return "data:audio/wav;base64," + base64.b64encode(payload).decode()

    def test_decodes_a_valid_data_uri(self):
        handler = _make_audio_handler()
        wav = self._wav_bytes()
        data, rate = asyncio.run(handler._resolve_ref_audio(self._data_uri(wav)))
        assert len(data) == 1600 and rate == 16000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("samples", [1600, 40000], ids=["short", "long"])
    async def test_data_uri_decode_thread_and_limits(self, samples, monkeypatch):
        wav = self._wav_bytes(samples=samples)
        uri = self._data_uri(wav)
        handler = _make_audio_handler(tts_ref_audio_max_bytes=len(wav))
        seen = []
        real_decode = audio_handler_module.decode_data_uri

        def record_decode(url):
            seen.append(threading.current_thread().name)
            return real_decode(url)

        monkeypatch.setattr(audio_handler_module, "decode_data_uri", record_decode)
        data, rate = await handler._resolve_ref_audio(uri)
        assert len(data) == samples and rate == 16000
        if len(uri) <= media_source._INLINE_DATA_URL_CHARS:
            assert seen == [threading.current_thread().name]
        else:
            assert len(seen) == 1 and seen[0].startswith("mm-data-url")

        with pytest.raises(
            ValueError, match="Invalid data: ref_audio.*Malformed base64"
        ):
            await handler._resolve_ref_audio(uri + "!")
        oversized = "data:audio/wav;base64," + base64.b64encode(wav + b"x").decode()
        with pytest.raises(ValueError, match="ref_audio data URI too large"):
            await handler._resolve_ref_audio(oversized)

    def test_downmixes_multichannel_audio_to_mono(self):
        import io

        import numpy as np
        import soundfile as sf

        handler = _make_audio_handler()
        wav = self._wav_bytes(channels=2)
        data, _ = asyncio.run(handler._resolve_ref_audio(self._data_uri(wav)))
        stereo, _ = sf.read(io.BytesIO(wav), dtype="float32")
        # A NumPy array nested in the prompt reaches the engine as a descriptor.
        assert type(data) is list and type(data[0]) is float
        np.testing.assert_allclose(data, stereo.mean(axis=1), rtol=1e-6)

    def test_accepts_a_clip_exactly_at_the_duration_limit(self):
        handler = _make_audio_handler()
        wav = self._wav_bytes(samples=30 * 8000, rate=8000)
        data, _ = asyncio.run(handler._resolve_ref_audio(self._data_uri(wav)))
        assert len(data) == 30 * 8000

    @pytest.mark.parametrize(
        "samples, rate",
        [(30 * 8000 + 1, 8000), (30 * 48000 + 1, 384000)],
        ids=["duration", "sample_count"],
    )
    def test_rejects_a_clip_over_the_decoded_limits(self, samples, rate):
        # The encoded size is fine; the decoded waveform is what costs memory.
        handler = _make_audio_handler()
        wav = self._wav_bytes(samples=samples, rate=rate)
        with pytest.raises(ValueError, match="too long"):
            asyncio.run(handler._resolve_ref_audio(self._data_uri(wav)))

    def test_decodes_a_percent_encoded_payload(self):
        # A data URI that travelled through a URL has '+' and '/' escaped.
        # Permissive base64 silently dropped the '%' and produced wrong bytes.
        import base64
        import urllib.parse

        handler = _make_audio_handler()
        wav = self._wav_bytes()
        encoded = base64.b64encode(wav).decode()
        assert "+" in encoded or "/" in encoded
        quoted = urllib.parse.quote(encoded, safe="=")
        data, rate = asyncio.run(
            handler._resolve_ref_audio(f"data:audio/wav;base64,{quoted}")
        )
        assert len(data) == 1600 and rate == 16000

    @pytest.mark.parametrize(
        "uri, expected",
        [
            ("data:audio/wav", "missing ',' separator"),
            ("data:audio/wav,RIFFraw", "expected base64 payload"),
            ("data:audio/wav;base64,!!not-base64!!", "Malformed base64"),
        ],
    )
    def test_rejects_malformed_data_uris(self, uri, expected):
        handler = _make_audio_handler()
        with pytest.raises(ValueError, match=expected):
            asyncio.run(handler._resolve_ref_audio(uri))

    @pytest.mark.parametrize("payload", [b"", b"abcd"])
    def test_rejects_valid_base64_that_is_not_audio(self, payload):
        # Reaches soundfile, which raises LibsndfileError (a RuntimeError);
        # unguarded that surfaces as a 500 rather than a bad-request error.
        handler = _make_audio_handler()
        with pytest.raises(ValueError, match="not readable audio"):
            asyncio.run(handler._resolve_ref_audio(self._data_uri(payload)))

    @pytest.mark.parametrize("code", [2, 17], ids=["system", "allocation"])
    def test_preserves_soundfile_host_errors(self, code, monkeypatch):
        handler = _make_audio_handler()
        uri = self._data_uri(self._wav_bytes())
        error = sf.LibsndfileError(code)
        monkeypatch.setattr(sf, "SoundFile", MagicMock(side_effect=error))

        with pytest.raises(sf.LibsndfileError) as excinfo:
            asyncio.run(handler._resolve_ref_audio(uri))
        assert excinfo.value is error

    def test_rejects_an_oversized_data_uri_before_decoding(self):
        handler = _make_audio_handler(tts_ref_audio_max_bytes=16)
        with pytest.raises(ValueError, match="too large"):
            asyncio.run(handler._resolve_ref_audio(self._data_uri(self._wav_bytes())))

    def test_accepts_a_payload_exactly_at_the_limit(self):
        # The encoded guard must not consume any of the decoded budget: base64
        # expansion and the URI header are not audio bytes.
        wav = self._wav_bytes()
        handler = _make_audio_handler(tts_ref_audio_max_bytes=len(wav))
        data, _ = asyncio.run(handler._resolve_ref_audio(self._data_uri(wav)))
        assert len(data) == 1600

    def test_percent_encoding_does_not_consume_the_decoded_budget(self):
        # Percent escapes cost 3 URI characters per base64 character, so a
        # naive length estimate rejects a payload whose decoded size fits.
        import base64
        import urllib.parse

        wav = self._wav_bytes()
        quoted = urllib.parse.quote(base64.b64encode(wav).decode(), safe="=")
        assert len(quoted) > len(wav) * 4 // 3  # really is inflated
        handler = _make_audio_handler(tts_ref_audio_max_bytes=len(wav))
        data, _ = asyncio.run(
            handler._resolve_ref_audio(f"data:audio/wav;base64,{quoted}")
        )
        assert len(data) == 1600

    def test_rejects_an_unsupported_scheme(self):
        handler = _make_audio_handler()
        with pytest.raises(ValueError, match="must be a URL"):
            asyncio.run(handler._resolve_ref_audio("ftp://example.com/a.wav"))


# ---------------------------------------------------------------------------
# ref_audio URLs: the shared HTTP client and its URL policy
# ---------------------------------------------------------------------------

_EGRESS_ENV = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "DYN_MM_ALLOW_INTERNAL",
    "DYN_MM_TRUST_EGRESS_PROXY",
    "DYN_HTTP_TIMEOUT",
)


@pytest.fixture
def clean_egress_env(monkeypatch):
    """No ambient proxy, internal-access opt-in, or timeout override."""
    for name in _EGRESS_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest_asyncio.fixture
async def shared_client(monkeypatch, clean_egress_env):
    """A fresh real client in place of the process-wide one."""
    client = AiohttpClient()
    monkeypatch.setattr(dynamo_http, "_default", client)
    yield client
    await client.close()


@pytest.fixture
def ref_audio_server():
    """Serve a WAV file on loopback and record each requested path.

    ``status`` sets the answer. ``stall`` holds the response until the test
    ends.
    """
    state = SimpleNamespace(
        status=200, body=TestResolveRefAudio._wav_bytes(), hits=[], url="", stall=False
    )
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            state.hits.append(self.path)
            if state.stall:
                done.wait(10)
                return
            self.send_response(state.status)
            self.send_header("Content-Length", str(len(state.body)))
            self.end_headers()
            try:
                self.wfile.write(state.body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client stopped reading at its size cap

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        done.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def fake_dns(monkeypatch):
    """Answer each host in ``script`` from its list, one address per lookup.

    The last address repeats. ``lookups`` records ``(host, thread id)``. Other
    names, IP literals included, go to the real ``getaddrinfo``.
    """
    real_getaddrinfo = socket.getaddrinfo
    state = SimpleNamespace(script={}, lookups=[])

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in state.script:
            return real_getaddrinfo(host, port, family, type, proto, flags)
        answers = state.script[name]
        seen = sum(1 for looked_up, _ in state.lookups if looked_up == name)
        state.lookups.append((name, threading.get_ident()))
        ip = answers[min(seen, len(answers) - 1)]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return state


class _ScriptedClient(HttpClient):
    """The real policy checks and redirect loop of HttpClient, over a scripted
    network: ``responses`` maps a URL to ``(body, redirect_to)``."""

    def __init__(self, responses):
        super().__init__()
        self.responses = responses
        self.calls = []

    async def _fetch_simple(
        self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
    ):
        raise AssertionError("a ref_audio fetch must carry a policy")

    async def _fetch_body_or_redirect(
        self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
    ):
        self.calls.append((url, timeout, max_bytes))
        return self.responses[url]

    async def close(self):
        return None


class TestResolveRefAudioUrl:
    """A ref_audio URL is fetched by the shared HTTP client under the URL policy."""

    @pytest.mark.asyncio
    async def test_loads_from_an_internal_host_the_deployment_allows(
        self, monkeypatch, ref_audio_server, shared_client
    ):
        """Control for the server and the client that the tests below use."""
        monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
        handler = _make_audio_handler()

        data, rate = await handler._resolve_ref_audio(f"{ref_audio_server.url}/ref.wav")

        assert len(data) == 1600 and rate == 16000
        assert ref_audio_server.hits == ["/ref.wav"]

    @pytest.mark.asyncio
    async def test_a_host_that_resolves_to_loopback_at_connect_is_refused(
        self, ref_audio_server, shared_client, fake_dns
    ):
        """The check sees a public address, and the connection a loopback one."""
        fake_dns.script["ref.test"] = ["8.8.8.8", "127.0.0.1"]
        handler = _make_audio_handler()
        handler._url_policy = UrlValidationPolicy(allow_http=True)
        port = ref_audio_server.url.rsplit(":", 1)[1]

        with pytest.raises(HttpConnectionError, match="resolves only to blocked IPs"):
            await handler._resolve_ref_audio(f"http://ref.test:{port}/ref.wav")

        assert [host for host, _ in fake_dns.lookups] == ["ref.test", "ref.test"]
        assert ref_audio_server.hits == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url",
        [
            "https://100.64.0.1/ref.wav",
            "https://100.127.255.254/ref.wav",
            "https://cgnat.test/ref.wav",
        ],
        ids=["first", "last", "hostname"],
    )
    async def test_a_shared_address_space_url_is_refused(
        self, url, shared_client, fake_dns
    ):
        """100.64.0.0/10 is not global, but ipaddress calls it neither private
        nor reserved."""
        fake_dns.script["cgnat.test"] = ["100.64.0.1"]
        handler = _make_audio_handler()

        with pytest.raises(UrlValidationError, match="blocked"):
            await handler._resolve_ref_audio(url)

    @pytest.mark.asyncio
    async def test_the_lookup_runs_off_the_event_loop(self, shared_client, fake_dns):
        """A lookup on the event loop stalls every request of the worker."""
        fake_dns.script["ref.test"] = ["127.0.0.1"]
        handler = _make_audio_handler()

        with pytest.raises(ValueError, match="blocked"):
            await handler._resolve_ref_audio("https://ref.test/ref.wav")

        loop_thread = threading.get_ident()
        assert fake_dns.lookups
        assert all(thread != loop_thread for _, thread in fake_dns.lookups)

    @pytest.mark.asyncio
    async def test_http_needs_the_internal_access_setting(
        self, shared_client, fake_dns
    ):
        """http:// follows the shared policy, as image URLs do."""
        handler = _make_audio_handler()

        with pytest.raises(UrlValidationError, match="http:// URLs are not allowed"):
            await handler._resolve_ref_audio("http://ref.test/ref.wav")
        assert fake_dns.lookups == []

    @pytest.mark.asyncio
    async def test_an_error_status_is_a_client_error(
        self, monkeypatch, ref_audio_server, shared_client
    ):
        """The client gets a ValueError as a 400 with this text. It would get an
        HttpStatusError with the status of the host."""
        monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
        ref_audio_server.status = 404
        handler = _make_audio_handler()

        with pytest.raises(ValueError, match="Failed to download ref_audio: HTTP 404"):
            await handler._resolve_ref_audio(f"{ref_audio_server.url}/ref.wav")

    @pytest.mark.asyncio
    async def test_a_timeout_stays_a_timeout_error(
        self, monkeypatch, ref_audio_server, shared_client
    ):
        """The client gets a builtin TimeoutError as a 504. HttpTimeoutError is
        not one, and it would get a 500."""
        monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
        ref_audio_server.stall = True
        handler = _make_audio_handler(tts_ref_audio_timeout=1)

        with pytest.raises(TimeoutError, match="Timed out downloading ref_audio"):
            await handler._resolve_ref_audio(f"{ref_audio_server.url}/ref.wav")

    @pytest.mark.asyncio
    async def test_a_file_at_the_size_cap_loads(
        self, monkeypatch, ref_audio_server, shared_client
    ):
        monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
        handler = _make_audio_handler(
            tts_ref_audio_max_bytes=len(ref_audio_server.body)
        )

        data, _ = await handler._resolve_ref_audio(f"{ref_audio_server.url}/ref.wav")

        assert len(data) == 1600

    @pytest.mark.asyncio
    async def test_a_file_over_the_size_cap_is_refused(
        self, monkeypatch, ref_audio_server, shared_client
    ):
        monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
        cap = len(ref_audio_server.body) - 1
        handler = _make_audio_handler(tts_ref_audio_max_bytes=cap)

        with pytest.raises(UrlValidationError, match=f"{cap} byte download limit"):
            await handler._resolve_ref_audio(f"{ref_audio_server.url}/ref.wav")

    @pytest.mark.asyncio
    async def test_an_untrusted_egress_proxy_is_a_server_error(
        self, monkeypatch, shared_client
    ):
        """The proxy, not the check, would resolve the host, so the fetch fails
        closed. As a ValueError, the client would get this as a 400."""
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:3128")
        handler = _make_audio_handler()

        with pytest.raises(HttpConfigurationError, match="DYN_MM_TRUST_EGRESS_PROXY"):
            await handler._resolve_ref_audio("https://8.8.8.8/ref.wav")

    @pytest.mark.asyncio
    async def test_a_redirect_to_a_public_address_is_followed(
        self, monkeypatch, clean_egress_env
    ):
        first, final = "https://8.8.8.8/ref.wav", "https://9.9.9.9/ref.wav"
        wav = TestResolveRefAudio._wav_bytes()
        client = _ScriptedClient({first: (None, final), final: (wav, None)})
        monkeypatch.setattr(dynamo_http, "_default", client)
        handler = _make_audio_handler()

        data, _ = await handler._resolve_ref_audio(first)

        assert len(data) == 1600
        # Each hop gets the configured timeout and size cap.
        cap = 50 * 1024 * 1024
        assert client.calls == [(first, 15, cap), (final, 15, cap)]

    @pytest.mark.asyncio
    async def test_a_redirect_to_a_blocked_address_is_refused(
        self, monkeypatch, clean_egress_env
    ):
        first, blocked = "https://8.8.8.8/ref.wav", "https://169.254.169.254/ref.wav"
        wav = TestResolveRefAudio._wav_bytes()
        client = _ScriptedClient({first: (None, blocked), blocked: (wav, None)})
        monkeypatch.setattr(dynamo_http, "_default", client)
        handler = _make_audio_handler()

        with pytest.raises(UrlValidationError, match="blocked range"):
            await handler._resolve_ref_audio(first)
        assert [call[0] for call in client.calls] == [first]
