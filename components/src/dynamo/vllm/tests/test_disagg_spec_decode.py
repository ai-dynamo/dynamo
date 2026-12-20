# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated speculative decoding on an in-process vLLM worker: its flags and the rules
of ``dynamo.vllm.disagg_spec_decode``. These run without vLLM; the handlers' use of the rules
is in ``test_vllm_disagg_spec_decode.py``."""

import argparse
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from dynamo.common.constants import DisaggregationMode
from dynamo.health_check import HEALTH_CHECK_KEY
from dynamo.llm.exceptions import BackendProtocol, InvalidArgument
from dynamo.vllm import disagg_spec_decode as sd
from dynamo.vllm.backend_args import DynamoVllmArgGroup

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

SESSION_BLOCK = {"version": 1, "order": "session"}
SESSION_DECODER = {
    "disaggregation_mode": DisaggregationMode.DECODE,
    "model_role": "target",
    "draft_model": "draft-model",
    "disagg_spec_decode": SESSION_BLOCK,
    "spec_decode_draft_decoder": "dd-0",
    "spec_decode_descriptor_key": "session_descriptor",
}
DRAFT_PREFILL = {
    "disaggregation_mode": DisaggregationMode.PREFILL,
    "model_role": "draft",
    "disagg_spec_decode": {"version": 1},
}
FLAGS = [
    "--model-role",
    "--draft-model",
    "--disagg-spec-decode",
    "--spec-decode-draft-decoder",
    "--spec-decode-descriptor-key",
]


def _parse(argv):
    parser = argparse.ArgumentParser()
    DynamoVllmArgGroup().add_arguments(parser)
    return parser.parse_args(argv)


def _config(**fields):
    config = {
        "disaggregation_mode": DisaggregationMode.AGGREGATED,
        "model_role": None,
        "draft_model": None,
        "disagg_spec_decode": None,
        "spec_decode_draft_decoder": None,
        "spec_decode_descriptor_key": None,
    }
    config.update(fields)
    return SimpleNamespace(**config)


def _request(block=None, **fields):
    request = {"token_ids": [1, 2, 3], **fields}
    if block is not None:
        request["extra_args"] = {sd.BLOCK_KEY: block}
    return request


def descriptor():
    """A session descriptor with a value of every JSON kind, and an integer a double cannot
    hold."""
    return {
        "session_id": "s-1",
        "slot": 7,
        "epoch": 2**53 + 1,
        "weight": 0.25,
        "ready": False,
        "lease": None,
        "endpoint": {"host": "10.0.0.7", "port": 5600},
    }


def _session(draft_decoder="dd-0"):
    """A session's block, as the frontend forwards the adapter's "ready" block; without
    ``draft_decoder`` when ``draft_decoder`` is ``None``."""
    block = {"version": 1, "descriptor": descriptor()}
    if draft_decoder is not None:
        block["draft_decoder"] = draft_decoder
    return block


#: The block of a release request.
RELEASE = {"version": 1, "release_only": True}


def _handoff():
    """A prefill's handoff: its KV connector's ``kv_transfer_params``."""
    return {"remote_block_ids": [0]}


def _staged():
    return {"disaggregated_params": {"kv_transfer_params": _handoff()}}


def _admitted():
    return {"disaggregated_params": {"push_to": "decoder-0"}}


class _Context:
    """A request context that the test stops."""

    def __init__(self, stopped=False):
        self._stopped = asyncio.Event()
        if stopped:
            self._stopped.set()

    def id(self):
        return "req-1"

    def is_stopped(self):
        return self._stopped.is_set()

    def is_killed(self):
        return False

    def stop_generating(self):
        self._stopped.set()

    def async_killed_or_stopped(self):
        return asyncio.ensure_future(self._stopped.wait())


def _rules(**fields):
    rules = sd.SpecDecodeRules.for_config(_config(**fields))
    assert rules is not None
    return rules


# ── Flags ──────────────────────────────────────────────────────────────


def test_the_flags_are_unset_by_default_but_the_descriptor_key():
    args = _parse([])
    assert args.model_role is None
    assert args.draft_model is None
    assert args.disagg_spec_decode is None
    assert args.spec_decode_draft_decoder is None
    assert args.spec_decode_descriptor_key == "disagg_spec_decode"


def test_the_flags_take_the_mocker_names():
    args = _parse(
        [
            "--model-role",
            "target",
            "--draft-model",
            "draft-model",
            "--disagg-spec-decode",
            '{"version": 1, "order": "session"}',
            "--spec-decode-draft-decoder",
            "dd-0",
            "--spec-decode-descriptor-key",
            "session_descriptor",
        ]
    )
    assert args.model_role == "target"
    assert args.draft_model == "draft-model"
    assert args.disagg_spec_decode == SESSION_BLOCK
    assert args.spec_decode_draft_decoder == "dd-0"
    assert args.spec_decode_descriptor_key == "session_descriptor"


def test_the_flags_read_their_environment_variables(monkeypatch):
    monkeypatch.setenv("DYN_VLLM_MODEL_ROLE", "draft")
    monkeypatch.setenv("DYN_VLLM_DRAFT_MODEL", "draft-model")
    monkeypatch.setenv("DYN_VLLM_DISAGG_SPEC_DECODE", '{"version": 1}')
    monkeypatch.setenv("DYN_VLLM_SPEC_DECODE_DRAFT_DECODER", "dd-1")
    monkeypatch.setenv("DYN_VLLM_SPEC_DECODE_DESCRIPTOR_KEY", "key")
    args = _parse([])
    assert args.model_role == "draft"
    assert args.draft_model == "draft-model"
    assert args.disagg_spec_decode == {"version": 1}
    assert args.spec_decode_draft_decoder == "dd-1"
    assert args.spec_decode_descriptor_key == "key"


@pytest.mark.parametrize(
    "argv",
    [
        ["--model-role", "verifier"],
        ["--disagg-spec-decode", "[1]"],
        ["--disagg-spec-decode", "{version: 1}"],
    ],
)
def test_the_flags_refuse_bad_values(argv):
    with pytest.raises(SystemExit):
        _parse(argv)


def test_every_flag_is_documented_with_its_environment_variable():
    parser = argparse.ArgumentParser()
    DynamoVllmArgGroup().add_arguments(parser)
    help_text = parser.format_help()
    for flag in FLAGS:
        assert flag in help_text
        env = "DYN_VLLM_" + flag.removeprefix("--").replace("-", "_").upper()
        assert env in help_text


# ── Startup checks ─────────────────────────────────────────────────────


@pytest.mark.parametrize("key", ["session_descriptor", "kv_transfer_params"])
def test_a_session_target_decoder_starts_with_every_flag(key):
    # The key names a key inside kv_transfer_params, so vLLM's own extra_args names are
    # free to use too.
    sd.validate(_config(**{**SESSION_DECODER, "spec_decode_descriptor_key": key}))


def test_a_session_target_decoder_needs_its_pairing():
    with pytest.raises(ValueError, match="--spec-decode-draft-decoder"):
        sd.validate(_config(**{**SESSION_DECODER, "spec_decode_draft_decoder": None}))


def test_a_session_target_decoder_without_a_descriptor_key_takes_the_default():
    config = _config(**{**SESSION_DECODER, "spec_decode_descriptor_key": None})
    sd.validate(config)
    assert sd.SpecDecodeRules.for_config(config).descriptor_key == "disagg_spec_decode"


def test_the_descriptor_key_must_not_be_empty():
    with pytest.raises(
        ValueError, match="--spec-decode-descriptor-key must not be empty"
    ):
        sd.validate(_config(**{**SESSION_DECODER, "spec_decode_descriptor_key": ""}))


def test_a_role_from_the_environment_is_checked_too():
    # argparse checks choices only on the command line.
    with pytest.raises(ValueError, match="--model-role"):
        sd.validate(_config(model_role="verifier"))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        DRAFT_PREFILL,
        # A target decoder in the other order, or at a block version this worker does not
        # know, is no session decoder.
        {
            **SESSION_DECODER,
            "disagg_spec_decode": {"version": 1, "order": "decode_first"},
        },
        {**SESSION_DECODER, "disagg_spec_decode": {"version": 2, "order": "session"}},
        {**SESSION_DECODER, "disaggregation_mode": DisaggregationMode.PREFILL},
    ],
    ids=["plain", "draft-prefill", "decode-first", "unknown-version", "prefill"],
)
def test_other_workers_need_no_pairing_or_descriptor_key(fields):
    sd.validate(
        _config(
            **{
                **fields,
                "spec_decode_draft_decoder": None,
                "spec_decode_descriptor_key": None,
            }
        )
    )


# ── Registration ───────────────────────────────────────────────────────


def test_registration_publishes_the_card_fields_and_the_pairing():
    # A session target decoder says that it takes a release request.
    assert sd.registration_kwargs(_config(**SESSION_DECODER)) == {
        "model_role": "target",
        "draft_model": "draft-model",
        "disagg_spec_decode": {**SESSION_BLOCK, "release_only": True},
        "spec_decode_draft_decoder": "dd-0",
    }
    assert SESSION_BLOCK == {"version": 1, "order": "session"}, "the flag's value"


@pytest.mark.parametrize(
    "fields",
    [
        DRAFT_PREFILL,
        {
            **SESSION_DECODER,
            "disagg_spec_decode": {"version": 1, "order": "decode_first"},
        },
        {**SESSION_DECODER, "disagg_spec_decode": {"version": 2, "order": "session"}},
        {**SESSION_DECODER, "disaggregation_mode": DisaggregationMode.PREFILL},
    ],
    ids=["draft-prefill", "decode-first", "unknown-version", "prefill"],
)
def test_other_workers_register_their_block_as_given(fields):
    config = _config(**fields)
    registered = sd.registration_kwargs(config)["disagg_spec_decode"]
    assert registered == config.disagg_spec_decode


def test_a_plain_worker_registers_none_of_them():
    expected = dict.fromkeys(
        ["model_role", "draft_model", "disagg_spec_decode", "spec_decode_draft_decoder"]
    )
    assert sd.registration_kwargs(_config()) == expected
    # A test double without the fields registers none either.
    assert sd.registration_kwargs(Mock()) == expected


# ── Which rules a worker follows ───────────────────────────────────────


@pytest.mark.parametrize(
    "mode", [DisaggregationMode.AGGREGATED, DisaggregationMode.DECODE]
)
def test_a_plain_worker_follows_no_rule(mode):
    assert sd.SpecDecodeRules.for_config(_config(disaggregation_mode=mode)) is None
    assert sd.SpecDecodeRules.for_config(MagicMock(disaggregation_mode=mode)) is None


def test_every_prefill_worker_checks_the_block():
    target_prefill = _config(disaggregation_mode=DisaggregationMode.PREFILL)
    assert sd.SpecDecodeRules.for_config(target_prefill) == sd.SpecDecodeRules()
    assert _rules(**DRAFT_PREFILL) == sd.SpecDecodeRules(draft_prefill=True)


def test_a_session_target_decoder_knows_its_pairing_and_descriptor_key():
    assert _rules(**SESSION_DECODER) == sd.SpecDecodeRules(
        session_decoder=True,
        draft_decoder="dd-0",
        descriptor_key="session_descriptor",
    )


# ── Requests ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        {"version": 2},
        {"version": "1"},
        {"version": 1.0},
        {"version": -1},
        {"version": True},
        {"order": "session"},
        [1],
        "version 1",
    ],
)
@pytest.mark.parametrize("worker", ["target-prefill", "draft-prefill", "session"])
async def test_a_block_other_than_a_version_one_object_is_a_protocol_error(
    block, worker
):
    rules = {
        "target-prefill": sd.SpecDecodeRules(),
        "draft-prefill": _rules(**DRAFT_PREFILL),
        "session": _rules(**SESSION_DECODER),
    }[worker]
    request = _request(block, decode_admission=_admitted(), prefill_result=_staged())
    with pytest.raises(BackendProtocol, match="bad speculative-decoding block"):
        await rules.admit(request, _Context(stopped=True))


@pytest.mark.asyncio
async def test_a_health_check_probe_skips_every_rule():
    probe = _request({"version": 9}, **{HEALTH_CHECK_KEY: True})
    for rules in (_rules(**DRAFT_PREFILL), _rules(**SESSION_DECODER)):
        await rules.admit(probe, _Context())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "admission",
    [None, "decoder-0", {"disaggregated_params": ["decoder-0"]}, {}],
    ids=["none", "string", "list-params", "no-params"],
)
async def test_a_draft_prefill_refuses_a_request_without_an_admission(admission):
    request = _request({"version": 1, "model": "draft-model"})
    if admission is not None:
        request["decode_admission"] = admission
    with pytest.raises(InvalidArgument, match=sd.NO_ADMISSION):
        await _rules(**DRAFT_PREFILL).admit(request, _Context())


@pytest.mark.asyncio
async def test_a_draft_prefill_takes_an_admitted_request():
    request = _request(
        {"version": 1, "model": "draft-model"}, decode_admission=_admitted()
    )
    await _rules(**DRAFT_PREFILL).admit(request, _Context())


@pytest.mark.asyncio
@pytest.mark.parametrize("block", [None, {"version": 1, "model": "target-model"}])
async def test_a_target_prefill_runs_a_request_without_an_admission(block):
    await sd.SpecDecodeRules().admit(_request(block), _Context())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        {"version": 1, "descriptor": 7, "release_only": True},
        {"version": 1, "descriptor": 7, "session": {"draft_prefill": None}},
        {"version": 1, "offer": {"models": ["draft-model"]}, "model": "draft-model"},
        {"version": 1, "accept": {"models": ["draft-model"]}, "release_only": True},
        {"version": 1, "draft_decoder": "dd-0"},
        {"version": 1, "release_only": False},
        {"version": 1, "release_only": "true"},
        {"version": 1, "release_only": 1},
    ],
    ids=[
        "descriptor-and-release",
        "descriptor-and-session",
        "offer-and-model",
        "accept-and-release",
        "draft-decoder-alone",
        "release-false",
        "release-text",
        "release-number",
    ],
)
@pytest.mark.parametrize("worker", ["target-prefill", "draft-prefill", "session"])
async def test_a_block_with_more_than_one_role_or_a_stray_key_is_a_protocol_error(
    block, worker
):
    rules = {
        "target-prefill": sd.SpecDecodeRules(),
        "draft-prefill": _rules(**DRAFT_PREFILL),
        "session": _rules(**SESSION_DECODER),
    }[worker]
    request = _request(block, decode_admission=_admitted(), prefill_result=_staged())
    with pytest.raises(BackendProtocol, match="bad speculative-decoding block"):
        await rules.admit(request, _Context())


@pytest.mark.asyncio
async def test_a_session_decoder_takes_a_session_on_its_own_draft_decoder():
    request = _request(_session(), prefill_result=_staged())
    await _rules(**SESSION_DECODER).admit(request, _Context())


@pytest.mark.asyncio
async def test_a_session_decoder_takes_a_session_that_names_no_draft_decoder():
    # The pairing taint routed it.
    request = _request(_session(draft_decoder=None), prefill_result=_staged())
    await _rules(**SESSION_DECODER).admit(request, _Context())


@pytest.mark.asyncio
async def test_a_session_decoder_refuses_a_session_on_another_draft_decoder():
    request = _request(_session(draft_decoder="dd-1"), prefill_result=_staged())
    with pytest.raises(BackendProtocol, match="draft decoder 'dd-1'"):
        await _rules(**SESSION_DECODER).admit(request, _Context())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session",
    [
        {"version": 1, "descriptor": None, "draft_decoder": "dd-0"},
        {"version": 1, "descriptor": {"slot": 7}, "draft_decoder": ""},
        {"version": 1, "descriptor": {"slot": 7}, "draft_decoder": 0},
        {"version": 1, "descriptor": {"slot": 7}, "draft_decoder": None},
    ],
    ids=["null-descriptor", "empty-draft-decoder", "number", "null-draft-decoder"],
)
async def test_a_session_decoder_refuses_a_malformed_session(session):
    request = _request(session, prefill_result=_staged())
    with pytest.raises(BackendProtocol, match="malformed session block"):
        await _rules(**SESSION_DECODER).admit(request, _Context(stopped=True))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        None,
        {"version": 1},
        # The block's shape before the descriptor moved to its top level.
        {"version": 1, "session": {"descriptor": {"slot": 7}, "draft_decoder": "dd-0"}},
    ],
    ids=["no-block", "no-role", "nested-session"],
)
@pytest.mark.parametrize("staged", [False, True], ids=["no-kv", "staged-kv"])
@pytest.mark.parametrize("stopped", [False, True], ids=["running", "stopped"])
async def test_a_session_decoder_refuses_a_request_without_a_session_or_a_release(
    block, staged, stopped
):
    # A release has its own block: a stopped request with staged KV and no block is
    # refused too.
    fields = {"prefill_result": _staged()} if staged else {}
    with pytest.raises(BackendProtocol, match="needs the session block"):
        await _rules(**SESSION_DECODER).admit(
            _request(block, **fields), _Context(stopped=stopped)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True], ids=["running", "stopped"])
async def test_a_session_decoder_takes_a_release_only_with_the_prefills_handoff(
    stopped,
):
    rules = _rules(**SESSION_DECODER)
    await rules.admit(
        _request(RELEASE, prefill_result=_staged()), _Context(stopped=stopped)
    )
    with pytest.raises(BackendProtocol, match="needs the target prefill's handoff"):
        await rules.admit(_request(RELEASE), _Context(stopped=stopped))


# ── The descriptor ─────────────────────────────────────────────────────


def _handed_off(handoff, **extra_args):
    """Sampling parameters as the decode handler leaves them once it has set the prefill's
    ``handoff``."""
    return SimpleNamespace(
        extra_args={**extra_args, "kv_transfer_params": dict(handoff)}
    )


@pytest.mark.parametrize(
    "client_args", [{}, {"temperature_hint": 1}], ids=["alone", "client-args"]
)
def test_the_descriptor_reaches_vllm_as_json_text_in_kv_transfer_params(client_args):
    handoff = _handoff()
    sampling = _handed_off(handoff, **client_args)
    _rules(**SESSION_DECODER).pass_descriptor(_request(_session()), sampling, handoff)

    params = dict(sampling.extra_args.pop("kv_transfer_params"))
    text = params.pop("session_descriptor")
    assert isinstance(text, str)
    # Parsing it gives back the descriptor exactly: the same values, of the same types.
    assert json.dumps(json.loads(text), sort_keys=True) == json.dumps(
        descriptor(), sort_keys=True
    )
    # Compact: the descriptor's strings hold no spaces.
    assert " " not in text
    assert params == handoff
    assert sampling.extra_args == client_args


def test_a_session_without_a_prefill_handoff_is_refused():
    sampling = SimpleNamespace(extra_args=None)
    with pytest.raises(BackendProtocol, match="needs a prefill handoff"):
        _rules(**SESSION_DECODER).pass_descriptor(_request(_session()), sampling, None)
    assert sampling.extra_args is None


@pytest.mark.parametrize("block", [_session(), RELEASE], ids=["session", "release"])
def test_a_handoff_that_already_has_the_key_is_refused(block):
    handoff = {**_handoff(), "session_descriptor": "the connector's"}
    sampling = _handed_off(handoff)
    with pytest.raises(BackendProtocol, match="descriptor key 'session_descriptor'"):
        _rules(**SESSION_DECODER).pass_descriptor(_request(block), sampling, handoff)
    # The connector's value is not replaced.
    assert sampling.extra_args == {"kv_transfer_params": handoff}


def test_a_release_reaches_vllm_as_release_only_text_in_kv_transfer_params():
    handoff = _handoff()
    sampling = _handed_off(handoff)
    _rules(**SESSION_DECODER).pass_descriptor(_request(RELEASE), sampling, handoff)
    assert sampling.extra_args == {
        "kv_transfer_params": {**handoff, "session_descriptor": '{"release_only":true}'}
    }

    sampling = SimpleNamespace(extra_args=None)
    with pytest.raises(BackendProtocol, match="needs a prefill handoff"):
        _rules(**SESSION_DECODER).pass_descriptor(_request(RELEASE), sampling, None)
    assert sampling.extra_args is None


def test_the_descriptor_key_defaults_to_disagg_spec_decode():
    rules = _rules(**{**SESSION_DECODER, "spec_decode_descriptor_key": None})
    for block, text in [
        (_session(), json.dumps(descriptor(), separators=(",", ":"))),
        (RELEASE, '{"release_only":true}'),
    ]:
        handoff = _handoff()
        sampling = _handed_off(handoff)
        rules.pass_descriptor(_request(block), sampling, handoff)
        assert sampling.extra_args == {
            "kv_transfer_params": {**handoff, "disagg_spec_decode": text}
        }


def test_a_probe_gets_no_descriptor():
    rules = _rules(**SESSION_DECODER)
    # A probe's session is not read, so a probe without a handoff is not refused either.
    for block in (None, _session(), RELEASE):
        sampling = SimpleNamespace(extra_args=None)
        rules.pass_descriptor(
            _request(block, **{HEALTH_CHECK_KEY: True}), sampling, None
        )
        assert sampling.extra_args is None


def test_other_workers_pass_no_descriptor():
    handoff = _handoff()
    for rules in (sd.SpecDecodeRules(), _rules(**DRAFT_PREFILL)):
        sampling = _handed_off(handoff)
        extra_args = sampling.extra_args
        rules.pass_descriptor(_request(_session()), sampling, handoff)
        assert sampling.extra_args is extra_args
        # Nor do they need a handoff.
        rules.pass_descriptor(
            _request(_session()), SimpleNamespace(extra_args=None), None
        )
