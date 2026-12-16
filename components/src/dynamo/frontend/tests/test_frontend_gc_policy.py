#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0
"""Frontend garbage-collector policy (DYN_FRONTEND_GC_*)."""

import gc
import json
import logging
import os
import subprocess
import sys
import textwrap

import pytest

from dynamo.frontend import gc_policy
from dynamo.frontend.gc_policy import (
    FrontendGcPolicy,
    gc_settings,
    install_frontend_gc_policy,
    note_chat_request,
    uninstall_frontend_gc_policy,
    warn_if_chat_requests_uncounted,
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


def _run_fresh(body):
    """Run ``body`` in a fresh interpreter with this ``gc_policy`` module
    loaded as ``gp``, and return the JSON it prints. A freeze is process-wide:
    undoing it in the test process would also thaw objects frozen before the
    test. A fork of the test process would copy its heap and threads. Both
    therefore run in a small interpreter of their own."""
    prelude = (
        "import gc, importlib.util, json, os, sys\n"
        "spec = importlib.util.spec_from_file_location('gp', sys.argv[1])\n"
        "gp = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(gp)\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            prelude + textwrap.dedent(body),
            gc_policy.__file__,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(result.stdout)


def test_freeze_after_n_chat_requests():
    # Whether objects the script holds are still in a collected generation
    # shows each freeze; the frozen count does not, as another thread may free
    # frozen objects between two readings.
    seen = _run_fresh(
        """
        def unfrozen(obj):
            return any(o is obj for o in gc.get_objects())

        gp.install_frontend_gc_policy({"DYN_FRONTEND_GC_FREEZE_AFTER": "3"})
        keep = [[i] for i in range(1000)]  # a heap that survives the collection
        gp.note_chat_request()
        gp.note_chat_request()
        seen = {"after_2": unfrozen(keep)}
        gp.note_chat_request()
        seen["after_3"] = unfrozen(keep)
        seen["recorded"] = gp._policy.frozen is not None
        more = [[i] for i in range(1000)]  # would be frozen by a second freeze
        gp.note_chat_request()
        seen["new_after_4"] = unfrozen(more)
        print(json.dumps(seen))
        """
    )
    assert seen == {
        "after_2": True,
        "after_3": False,
        "recorded": True,
        "new_after_4": True,
    }


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_drops_the_policy():
    # A forked preprocess worker collects with the thresholds the process had
    # before the policy, without the pause-log callback, and counts no
    # requests; the parent keeps the policy. Installing and uninstalling
    # repeatedly registers one fork hook, not one per install.
    seen = _run_fresh(
        """
        hooks = []
        register = os.register_at_fork
        os.register_at_fork = lambda **kw: (hooks.append(kw), register(**kw))[1]
        before = list(gc.get_threshold())
        env = {
            "DYN_FRONTEND_GC_THRESHOLD": "50000,20,100",
            "DYN_FRONTEND_GC_FREEZE_AFTER": "1",
            "DYN_FRONTEND_GC_LOG_MS": "50",
        }
        for _ in range(3):
            gp.install_frontend_gc_policy(env)
            gp.uninstall_frontend_gc_policy()
        policy = gp.install_frontend_gc_policy(env)
        keep = [[i] for i in range(100)]
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            gp.note_chat_request()  # would freeze with the policy still live
            child = {
                "threshold": list(gc.get_threshold()),
                "callback": policy._callback in gc.callbacks,
                "policy": gp._policy is not None,
                "unfrozen": any(o is keep for o in gc.get_objects()),
            }
            os.write(write_fd, json.dumps(child).encode())
            os._exit(0)
        os.close(write_fd)
        with os.fdopen(read_fd) as reader:
            child = json.loads(reader.read())
        os.waitpid(pid, 0)
        parent = {
            "threshold": list(gc.get_threshold()),
            "callback": policy._callback in gc.callbacks,
            "policy": gp._policy is not None,
        }
        print(
            json.dumps(
                {"before": before, "child": child, "parent": parent, "hooks": len(hooks)}
            )
        )
        """
    )
    assert seen["hooks"] == 1
    assert seen["child"] == {
        "threshold": seen["before"],
        "callback": False,
        "policy": False,
        "unfrozen": True,
    }
    assert seen["parent"] == {
        "threshold": [50000, 20, 100],
        "callback": True,
        "policy": True,
    }


def test_freeze_after_warns_when_nothing_counts_requests(caplog):
    with caplog.at_level(logging.WARNING, logger=gc_policy.__name__):
        warn_if_chat_requests_uncounted("custom:provider", native=False)
        assert caplog.text == ""  # no policy installed: nothing to warn about
        install_frontend_gc_policy({"DYN_FRONTEND_GC_FREEZE_AFTER": "3"})
        warn_if_chat_requests_uncounted("dynamo", native=True)
        warn_if_chat_requests_uncounted("custom:provider", native=False)
    native, custom = [r.getMessage() for r in caplog.records]
    assert "'dynamo' handles requests without Python" in native
    assert "'custom:provider' freezes the heap only if it calls" in custom
    assert "note_chat_request()" in custom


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
        ("DYN_FRONTEND_GC_LOG_MS", "nan"),
        ("DYN_FRONTEND_GC_LOG_MS", "inf"),
    ):
        with pytest.raises(ValueError, match=name):
            gc_settings({name: value})
