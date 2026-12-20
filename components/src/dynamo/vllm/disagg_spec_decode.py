# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated speculative decoding on an in-process vLLM worker.

``--model-role``, ``--draft-model`` and the ``--disagg-spec-decode`` block go on the worker's
card. ``--spec-decode-draft-decoder`` pairs a Topology B target decoder with one draft
decoder, through the taint it registers. Health-check probes skip the rules below.

- A request whose ``extra_args.disagg_spec_decode`` block is not a version-1 object, has
  more than one role, has ``draft_decoder`` without ``descriptor``, or has a
  ``release_only`` other than ``true``, fails with ``backend.protocol``, on every prefill
  worker and on every worker that set a role or a block. A target model's prefill worker
  sets neither.
- A draft model's prefill worker refuses a request without a decode admission. A target
  model's prefill worker runs one as a plain prefill. An admission whose parameters are not
  a JSON object counts as none, as the prefill handler reads one.
- A Topology B target decoder passes each session's descriptor to vLLM in the
  ``kv_transfer_params`` that hold the target prefill's handoff, in
  ``SamplingParams.extra_args``: under the key ``--spec-decode-descriptor-key`` names
  (``disagg_spec_decode`` by default), as the descriptor's JSON text, which the engine
  plugin parses. A release request (``release_only: true``), which the frontend sends
  stopped so that this decoder frees the KV staged for a failed session, passes the text
  ``{"release_only":true}`` there instead. A sidecar worker passes both in the same place
  and form. A client's ``vllm_xargs`` cannot set ``kv_transfer_params``. The decoder
  refuses with ``backend.protocol`` a session or release request without the handoff, one
  whose handoff already has the key (that value is the KV connector's), a session block
  that names another draft decoder, and a request with neither block. A block that names
  no draft decoder is taken: the pairing taint routed it. The decoder registers its block
  with ``release_only: true``, so the frontend sends it releases.

Sidecar workers follow the same rules (``lib/backends/common/src/spec_decode.rs``). The names
mirror ``dynamo_model_card::spec_decode``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from dynamo.common.backend.health_check import is_probe
from dynamo.common.configuration.utils import add_argument
from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import BackendProtocol, InvalidArgument

logger = logging.getLogger(__name__)

BLOCK_KEY = "disagg_spec_decode"
_VERSION_KEY = "version"
_VERSION = 1
_ORDER_KEY = "order"
_ORDER_SESSION = "session"
_OFFER_KEY = "offer"
_ACCEPT_KEY = "accept"
_MODEL_KEY = "model"
_SESSION_KEY = "session"
_DESCRIPTOR_KEY = "descriptor"
_DRAFT_DECODER_KEY = "draft_decoder"
_RELEASE_ONLY_KEY = "release_only"
#: The keys that give a request's block its role; a block has at most one.
_ROLE_KEYS = (
    _OFFER_KEY,
    _ACCEPT_KEY,
    _MODEL_KEY,
    _SESSION_KEY,
    _DESCRIPTOR_KEY,
    _RELEASE_ONLY_KEY,
)
#: The default ``kv_transfer_params`` key of a session's descriptor.
DEFAULT_DESCRIPTOR_KEY = "disagg_spec_decode"
ROLES = ("target", "draft")

#: The ``SamplingParams.extra_args`` key of vLLM's KV transfer parameters, which carry a
#: session's descriptor.
_KV_TRANSFER_PARAMS = "kv_transfer_params"

#: The draft prefill's refusal, in the mocker's words.
NO_ADMISSION = "a decode-first prefill needs a decode admission"
_NO_SESSION = "a session target decoder needs the session block"
_NO_HANDOFF = "a session decode request needs a prefill handoff to carry its descriptor"
_NO_RELEASE_HANDOFF = "a release request needs the target prefill's handoff"
#: What a release request passes to vLLM under the descriptor key.
_RELEASE_DESCRIPTOR = {_RELEASE_ONLY_KEY: True}


def parse_json_object(value: str) -> dict:
    """Parse a command-line JSON object, such as a ``disagg_spec_decode`` block."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def add_arguments(group: Any) -> None:
    """Add the flags to a vLLM worker's argument group."""
    add_argument(
        group,
        flag_name="--model-role",
        env_var="DYN_VLLM_MODEL_ROLE",
        default=None,
        choices=list(ROLES),
        help="Disaggregated speculative decoding: the role published on the card, "
        "'target' on a target model's decoders, 'draft' on a draft model's prefill "
        "workers.",
    )
    add_argument(
        group,
        flag_name="--draft-model",
        env_var="DYN_VLLM_DRAFT_MODEL",
        default=None,
        help="Disaggregated speculative decoding: the draft model's name, published on "
        "a target model's decoders.",
    )
    add_argument(
        group,
        flag_name="--disagg-spec-decode",
        env_var="DYN_VLLM_DISAGG_SPEC_DECODE",
        default=None,
        arg_type=parse_json_object,
        help="Disaggregated speculative decoding: the versioned block published on the "
        'card, as a JSON object such as {"version": 1, "order": "session"}.',
    )
    add_argument(
        group,
        flag_name="--spec-decode-draft-decoder",
        env_var="DYN_VLLM_SPEC_DECODE_DRAFT_DECODER",
        default=None,
        help="Disaggregated speculative decoding: the draft decoder this worker is "
        "paired with, published as the dynamo.spec_decode/draft_decoder=<id> taint. "
        "Required on a session target decoder.",
    )
    add_argument(
        group,
        flag_name="--spec-decode-descriptor-key",
        env_var="DYN_VLLM_SPEC_DECODE_DESCRIPTOR_KEY",
        default=DEFAULT_DESCRIPTOR_KEY,
        help="Disaggregated speculative decoding: the kv_transfer_params key under which a "
        "session target decoder passes each request's session descriptor to vLLM, as the "
        "descriptor's JSON text, for the engine plugin to parse; a release request passes "
        '{"release_only":true} there. A request whose prefill handoff already has the key '
        "is refused. Must not be empty.",
    )


def validate(config: Any) -> None:
    """Refuse, at startup, flags a worker cannot serve with. Runs once the disaggregation
    mode is resolved; registration checks the card fields themselves."""
    if config.model_role is not None and config.model_role not in ROLES:
        raise ValueError(
            f"--model-role must be 'target' or 'draft', not {config.model_role!r}"
        )
    key = config.spec_decode_descriptor_key
    if key == "":
        raise ValueError("--spec-decode-descriptor-key must not be empty")
    if not _is_session_decoder(
        config.model_role, config.disagg_spec_decode, config.disaggregation_mode
    ):
        return
    if not config.spec_decode_draft_decoder:
        raise ValueError("a session target decoder needs --spec-decode-draft-decoder")


def registration_kwargs(config: Any) -> dict[str, Any]:
    """The ``register_model`` arguments that publish the card fields and the pairing
    taint. A Topology B target decoder adds ``release_only: true`` to its block: it takes a
    release request."""
    role = _text(getattr(config, "model_role", None))
    block = getattr(config, "disagg_spec_decode", None)
    block = block if isinstance(block, dict) else None
    mode = getattr(config, "disaggregation_mode", None)
    if block is not None and _is_session_decoder(role, block, mode):
        block = {**block, _RELEASE_ONLY_KEY: True}
    return {
        "model_role": role,
        "draft_model": _text(getattr(config, "draft_model", None)),
        "disagg_spec_decode": block,
        "spec_decode_draft_decoder": _text(
            getattr(config, "spec_decode_draft_decoder", None)
        ),
    }


@dataclass(frozen=True)
class _Session:
    descriptor: Any
    #: ``None`` when the block names no draft decoder.
    draft_decoder: Optional[str]


#: A release request's block, as :func:`_target_decode_of` reads it.
_RELEASE = "release"


@dataclass(frozen=True)
class SpecDecodeRules:
    """The rules of a prefill worker, or of a worker that set a speculative-decoding role or
    block."""

    #: A draft model's prefill worker.
    draft_prefill: bool = False
    #: A Topology B target decoder.
    session_decoder: bool = False
    #: The draft decoder a Topology B target decoder is paired with.
    draft_decoder: Optional[str] = None
    #: The ``kv_transfer_params`` key under which a Topology B target decoder passes each
    #: session's descriptor, or a release's, as its JSON text.
    descriptor_key: Optional[str] = None

    @classmethod
    def for_config(cls, config: Any) -> Optional["SpecDecodeRules"]:
        """The rules of a worker started with ``config``; ``None`` for a worker other than a
        prefill worker that set no role and no block."""
        kwargs = registration_kwargs(config)
        role, block = kwargs["model_role"], kwargs["disagg_spec_decode"]
        mode = getattr(config, "disaggregation_mode", None)
        if role == "draft" and mode == DisaggregationMode.PREFILL:
            return cls(draft_prefill=True)
        if _is_session_decoder(role, block, mode):
            return cls(
                session_decoder=True,
                draft_decoder=kwargs["spec_decode_draft_decoder"],
                descriptor_key=_text(
                    getattr(config, "spec_decode_descriptor_key", None)
                )
                or DEFAULT_DESCRIPTOR_KEY,
            )
        if role is None and block is None and mode != DisaggregationMode.PREFILL:
            return None
        return cls()

    async def admit(self, request: Mapping[str, Any], context: Any) -> None:
        """Return if ``request`` may reach the engine; raise its refusal otherwise. A
        coroutine, as the handlers await it."""
        if is_probe(request):
            return
        block = _block_of(request)
        if self.draft_prefill and not _has_admission(request):
            raise InvalidArgument(NO_ADMISSION)
        if not self.session_decoder:
            return
        decode = _target_decode_of(block)
        if decode is None:
            raise BackendProtocol(_NO_SESSION)
        if decode == _RELEASE:
            if not isinstance(request.get("prefill_result"), Mapping):
                raise BackendProtocol(_NO_RELEASE_HANDOFF)
            return
        named = decode.draft_decoder
        if named is not None and named != self.draft_decoder:
            raise BackendProtocol(
                f"the session runs on draft decoder {named!r}; this decoder is paired "
                f"with {self.draft_decoder!r}"
            )

    def pass_descriptor(
        self,
        request: Mapping[str, Any],
        sampling_params: Any,
        handoff: Optional[Mapping[str, Any]],
    ) -> None:
        """On a Topology B target decoder, add the session's descriptor to the
        ``kv_transfer_params`` in ``sampling_params.extra_args``: under the descriptor key,
        as the descriptor's compact JSON text; for a release request, the text
        ``{"release_only":true}``. The handler calls this after it sets the prefill's
        ``handoff`` there, which replaces that whole object. A health-check probe gets
        nothing.

        Raises ``BackendProtocol`` for a session or release without a handoff, and for a
        handoff that already has the key: the KV connector's value stays its own."""
        key = self.descriptor_key
        if key is None or is_probe(request):
            return
        decode = _target_decode_of(_block_of(request))
        if decode is None:
            return
        descriptor = _RELEASE_DESCRIPTOR if decode == _RELEASE else decode.descriptor
        if handoff is None:
            raise BackendProtocol(_NO_HANDOFF)
        if key in handoff:
            raise BackendProtocol(
                f"the prefill handoff already has the descriptor key {key!r}; the "
                "descriptor needs a key the KV connector does not use"
            )
        extra_args = dict(sampling_params.extra_args)
        kv_transfer_params = dict(extra_args[_KV_TRANSFER_PARAMS])
        kv_transfer_params[key] = json.dumps(descriptor, separators=(",", ":"))
        extra_args[_KV_TRANSFER_PARAMS] = kv_transfer_params
        sampling_params.extra_args = extra_args


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _is_version_one(value: Any) -> bool:
    return type(value) is int and value == _VERSION


def _is_session_decoder(role: Any, block: Any, mode: Any) -> bool:
    return (
        mode == DisaggregationMode.DECODE
        and role == "target"
        and isinstance(block, dict)
        and _is_version_one(block.get(_VERSION_KEY))
        and block.get(_ORDER_KEY) == _ORDER_SESSION
    )


def _has_admission(request: Mapping[str, Any]) -> bool:
    """Whether ``request`` carries a well-formed decode admission, as the prefill handler
    reads one."""
    admission = request.get("decode_admission")
    return isinstance(admission, Mapping) and isinstance(
        admission.get("disaggregated_params"), Mapping
    )


def _block_of(request: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The request's version-1 block; ``None`` without one. Raises ``BackendProtocol`` for a
    block that is not a version-1 object, has more than one role, has ``draft_decoder``
    without ``descriptor``, or has a ``release_only`` other than ``true``."""
    extra_args = request.get("extra_args")
    if not isinstance(extra_args, Mapping) or BLOCK_KEY not in extra_args:
        return None
    block = extra_args[BLOCK_KEY]
    if not isinstance(block, Mapping):
        raise BackendProtocol(
            "bad speculative-decoding block: the block must be a JSON object"
        )
    version = block.get(_VERSION_KEY)
    if not _is_version_one(version):
        if type(version) is int and version >= 0:
            raise BackendProtocol(
                f"bad speculative-decoding block: unsupported block version {version}"
            )
        raise BackendProtocol(
            "bad speculative-decoding block: the block needs an unsigned integer "
            f"`{_VERSION_KEY}`"
        )
    roles = [f"`{key}`" for key in _ROLE_KEYS if key in block]
    if len(roles) > 1:
        raise BackendProtocol(
            "bad speculative-decoding block: a block has one role, not "
            + " and ".join(roles)
        )
    if _DRAFT_DECODER_KEY in block and _DESCRIPTOR_KEY not in block:
        raise BackendProtocol(
            f"bad speculative-decoding block: `{_DRAFT_DECODER_KEY}` is allowed only "
            f"beside `{_DESCRIPTOR_KEY}`"
        )
    if _RELEASE_ONLY_KEY in block and block[_RELEASE_ONLY_KEY] is not True:
        raise BackendProtocol(
            f"bad speculative-decoding block: `{_RELEASE_ONLY_KEY}` must be `true`"
        )
    return block


def _target_decode_of(block: Optional[Mapping[str, Any]]) -> Any:
    """What a version-1 block asks of a Topology B target decoder: a :class:`_Session`,
    :data:`_RELEASE`, or ``None`` for a block with neither a descriptor nor
    ``release_only``."""
    if block is None:
        return None
    if _RELEASE_ONLY_KEY in block:
        return _RELEASE
    if _DESCRIPTOR_KEY not in block:
        return None
    descriptor = block[_DESCRIPTOR_KEY]
    if descriptor is None:
        raise BackendProtocol(
            f"malformed session block: `{_DESCRIPTOR_KEY}` must not be null"
        )
    draft_decoder = block.get(_DRAFT_DECODER_KEY)
    if _DRAFT_DECODER_KEY in block and (
        not isinstance(draft_decoder, str) or not draft_decoder
    ):
        raise BackendProtocol(
            f"malformed session block: `{_DRAFT_DECODER_KEY}` must name a draft decoder"
        )
    return _Session(descriptor=descriptor, draft_decoder=draft_decoder)
