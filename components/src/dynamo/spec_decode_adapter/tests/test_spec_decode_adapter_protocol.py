# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The session request block, the ready frame, the card block, and the fake services' fault
channel."""

import json
import os
import time

import pytest

from dynamo.spec_decode_adapter.faults import (
    CLOSE_AFTER_PREFILLED,
    FULL,
    FULL_MS,
    INVALID,
    NEVER_RELEASE,
    SLOW_READY,
    RequestFaults,
    UnknownFault,
    plan_path,
    read_plan,
    write_plan,
)
from dynamo.spec_decode_adapter.protocol import (
    CACHE_SALT_KEY,
    RELEASE_TIMEOUT_KEY,
    BlockError,
    annotation_value,
    cache_salt_of,
    card_block,
    draft_prefill_of,
    ready_params,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


def _block(session):
    return {"disagg_spec_decode": {"version": 1, "session": session}}


def test_a_session_request_names_its_draft_prefill_server():
    assert draft_prefill_of(_block({"draft_prefill": None})) is None
    assert draft_prefill_of(_block({})) is None
    server = {"host": "10.0.0.1", "port": 7000}
    assert draft_prefill_of(_block({"draft_prefill": server})) == server
    # Other request fields ride beside the block.
    extra_args = {**_block({"draft_prefill": "s1"}), "nvext": {"x": 1}}
    assert draft_prefill_of(extra_args) == "s1"


@pytest.mark.parametrize(
    "extra_args",
    [
        None,
        {},
        {"disagg_spec_decode": "session"},
        {"disagg_spec_decode": {"session": {}}},
        {"disagg_spec_decode": {"version": 2, "session": {}}},
        {"disagg_spec_decode": {"version": 1}},
        {"disagg_spec_decode": {"version": 1, "session": None}},
        {"disagg_spec_decode": {"version": 1, "offer": {"models": ["m"]}}},
    ],
)
def test_a_request_without_a_version_1_session_block_is_refused(extra_args):
    with pytest.raises(BlockError):
        draft_prefill_of(extra_args)


def test_the_ready_frame_carries_the_descriptor_and_the_draft_decoder():
    assert ready_params({"request_id": 7}, "dd-0") == {
        "disagg_spec_decode": {
            "version": 1,
            "descriptor": {"request_id": 7},
            "draft_decoder": "dd-0",
        }
    }


def test_the_card_block_publishes_the_release_limit_and_the_salt_capability():
    assert CACHE_SALT_KEY == "cache_salt"
    assert RELEASE_TIMEOUT_KEY == "release_timeout_secs"
    assert card_block(release_timeout=660.0, cache_salt=False) == {
        "version": 1,
        "release_timeout_secs": 660,
    }
    # A whole number of seconds is an integer on the wire; another stays a float.
    assert json.dumps(card_block(release_timeout=660.0, cache_salt=False)) == (
        '{"version": 1, "release_timeout_secs": 660}'
    )
    assert card_block(release_timeout=2.5, cache_salt=True) == {
        "version": 1,
        "release_timeout_secs": 2.5,
        "cache_salt": True,
    }


@pytest.mark.parametrize(
    "request_fields, salt",
    [
        ({}, None),
        ({"routing": None}, None),
        ({"routing": {}}, None),
        ({"routing": {"cache_salt": None}}, None),
        ({"routing": {"cache_salt": ""}}, None),
        ({"routing": {"cache_salt": "tenant-a", "priority": 1}}, "tenant-a"),
    ],
)
def test_a_session_request_carries_its_cache_salt_in_routing(request_fields, salt):
    assert cache_salt_of(request_fields) == salt


def test_a_cache_salt_that_is_not_a_string_breaks_the_format():
    with pytest.raises(BlockError, match="cache_salt"):
        cache_salt_of({"routing": {"cache_salt": 7}})


def test_annotations_are_read_by_name():
    annotations = ["spec_decode_test_id:t1", "spec_decode_test_id:t2", "other:x:y"]
    assert annotation_value(annotations, "spec_decode_test_id") == "t1"
    assert annotation_value(annotations, "other") == "x:y"
    assert annotation_value(annotations, "missing") is None


def test_a_plan_names_the_request_and_its_faults(tmp_path):
    path = write_plan(
        tmp_path, 7, {SLOW_READY: 250, INVALID: True, FULL: True}, test_id="t1"
    )
    assert path == plan_path(tmp_path, 7)
    assert json.loads(path.read_text()) == {
        "test_id": "t1",
        "faults": {"slow_ready": 250, "invalid": 0, "full": 1},
    }
    assert read_plan(tmp_path, 7) == (
        "t1",
        {"slow_ready": 250, "invalid": 0, "full": 1},
    )
    faults = RequestFaults.of(tmp_path, 7)
    assert faults.test_id == "t1"
    assert SLOW_READY in faults
    assert faults.seconds(SLOW_READY) == 0.25
    assert NEVER_RELEASE not in faults
    assert faults.seconds(NEVER_RELEASE) == 0
    # No staging file is left behind.
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_without_a_plan_or_a_fault_directory_no_fault_fires(tmp_path):
    write_plan(tmp_path, 7, {INVALID: True}, test_id="t1")
    assert read_plan(tmp_path, 8) == (None, {})
    assert INVALID not in RequestFaults.of(tmp_path, 8)
    assert RequestFaults.of(tmp_path, 8).test_id is None
    assert read_plan(None, 7) == (None, {})
    assert INVALID not in RequestFaults.of(None, 7)
    # A seed that is not an integer has no plan.
    assert read_plan(tmp_path, "7") == (None, {})


def test_a_fault_fires_once_per_seed_when_it_is_asked_for(tmp_path):
    write_plan(tmp_path, 7, {INVALID: True, CLOSE_AFTER_PREFILLED: 300})
    write_plan(tmp_path, 8, {INVALID: True})
    first = RequestFaults.of(tmp_path, 7)
    assert INVALID in first
    # The answer holds for this open line.
    assert INVALID in first
    # Another open line with the seed: fired already. Another seed: its own plan.
    assert INVALID not in RequestFaults.of(tmp_path, 7)
    assert INVALID in RequestFaults.of(tmp_path, 8)
    # A fault fires on the first open line that asks for it, not on the first open line.
    assert CLOSE_AFTER_PREFILLED in RequestFaults.of(tmp_path, 7)
    assert CLOSE_AFTER_PREFILLED not in RequestFaults.of(tmp_path, 7)


def test_full_fires_on_the_first_n_opens(tmp_path):
    write_plan(tmp_path, 7, {FULL: 2})
    assert [FULL in RequestFaults.of(tmp_path, 7) for _ in range(4)] == [
        True,
        True,
        False,
        False,
    ]


def test_full_ms_fires_on_each_open_in_its_window(tmp_path):
    write_plan(tmp_path, 7, {FULL_MS: 60_000})
    write_plan(tmp_path, 8, {FULL_MS: 1000})
    assert FULL_MS in RequestFaults.of(tmp_path, 7)
    assert FULL_MS in RequestFaults.of(tmp_path, 7)
    assert FULL_MS in RequestFaults.of(tmp_path, 8)
    # The window starts at the first open; move it back past its end.
    marker = tmp_path / "session-fired-8-full_ms"
    past = time.time() - 2
    os.utime(marker, (past, past))
    assert FULL_MS not in RequestFaults.of(tmp_path, 8)


@pytest.mark.parametrize(
    "faults",
    [
        {"refuse": True},
        {SLOW_READY: "soon"},
        {SLOW_READY: -1},
        {SLOW_READY: 1.5},
        {SLOW_READY: False},
    ],
)
def test_an_unknown_fault_or_value_fails_loudly(tmp_path, faults):
    with pytest.raises(UnknownFault):
        write_plan(tmp_path, 7, faults)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"test_id": 7, "faults": {}}',
        '{"test_id": "t1", "faults": []}',
        '{"test_id": "t1", "faults": {"refuse": true}}',
    ],
)
def test_a_plan_that_breaks_the_format_fails_loudly(tmp_path, text):
    plan_path(tmp_path, 7).write_text(text)
    with pytest.raises(UnknownFault):
        RequestFaults.of(tmp_path, 7)
