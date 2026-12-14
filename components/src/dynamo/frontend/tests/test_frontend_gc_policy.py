#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0
"""Frontend garbage-collector policy (DYN_FRONTEND_GC_*)."""

import gc
import logging

import pytest

from dynamo.frontend import gc_policy
from dynamo.frontend.gc_policy import (
    FrontendGcPolicy,
    gc_settings,
    install_frontend_gc_policy,
    note_chat_request,
    uninstall_frontend_gc_policy,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.core,
]


@pytest.fixture(autouse=True)
def _restore_gc():
    threshold = gc.get_threshold()
    callbacks = list(gc.callbacks)
    yield
    uninstall_frontend_gc_policy()
    gc.unfreeze()
    gc.set_threshold(*threshold)
    gc.callbacks[:] = callbacks


def test_no_knob_changes_nothing():
    threshold = gc.get_threshold()
    # Some interpreters (and earlier imports) start with objects already frozen.
    frozen_before = gc.get_freeze_count()
    assert install_frontend_gc_policy({}) is None
    note_chat_request()
    assert gc.get_threshold() == threshold
    assert gc.get_freeze_count() == frozen_before


def test_threshold_takes_effect():
    policy = install_frontend_gc_policy({"DYN_FRONTEND_GC_THRESHOLD": "50000,20,100"})
    assert policy is not None
    assert gc.get_threshold() == (50000, 20, 100)
    uninstall_frontend_gc_policy()
    assert gc.get_threshold() != (50000, 20, 100)


def test_freeze_after_n_chat_requests():
    install_frontend_gc_policy({"DYN_FRONTEND_GC_FREEZE_AFTER": "3"})
    frozen_before = gc.get_freeze_count()
    keep = [[i] for i in range(1000)]  # a heap that survives the collection
    note_chat_request()
    note_chat_request()
    assert gc.get_freeze_count() == frozen_before
    note_chat_request()
    frozen = gc.get_freeze_count()
    assert frozen - frozen_before > len(keep)
    assert gc_policy._policy.frozen == frozen
    more = [[i] for i in range(1000)]  # would be frozen by a second freeze
    note_chat_request()  # once only
    assert gc.get_freeze_count() == frozen
    assert len(more) == 1000


def test_pause_log(caplog):
    policy = FrontendGcPolicy(log_ms=0.0001).install()
    try:
        with caplog.at_level(logging.WARNING, logger=gc_policy.__name__):
            gc.collect()
        assert "Frontend GC pause: gen=2" in caplog.text
        assert policy.stats[2][0] >= 1
        assert policy.summary().startswith("Frontend GC: gen0=")
    finally:
        policy.uninstall()
    assert policy._callback not in gc.callbacks


def test_settings_parse_and_reject():
    assert gc_settings({}) == (None, 0, 0.0)
    assert gc_settings(
        {
            "DYN_FRONTEND_GC_THRESHOLD": "7000",
            "DYN_FRONTEND_GC_FREEZE_AFTER": "16",
            "DYN_FRONTEND_GC_LOG_MS": "50",
        }
    ) == ((7000,), 16, 50.0)
    for name, value in (
        ("DYN_FRONTEND_GC_THRESHOLD", "1,2,3,4"),
        ("DYN_FRONTEND_GC_THRESHOLD", "a"),
        ("DYN_FRONTEND_GC_THRESHOLD", "-1"),
        ("DYN_FRONTEND_GC_FREEZE_AFTER", "-2"),
        ("DYN_FRONTEND_GC_LOG_MS", "x"),
    ):
        with pytest.raises(ValueError, match=name):
            gc_settings({name: value})
