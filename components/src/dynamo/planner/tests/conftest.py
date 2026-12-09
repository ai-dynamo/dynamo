# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Local conftest.py for planner tests to disable automatic test logging.
This overrides the autouse logger fixture from the parent conftest.py.
It also holds the stand-in for the native AIS engine model.
"""

import pytest


@pytest.fixture(autouse=True)
def logger(request):
    """Dummy logger fixture that does nothing - overrides the parent one."""
    yield


@pytest.fixture
def fake_engine_factory(monkeypatch):
    """Make the perf model adapter build ``next_model`` and no native engine model."""

    class FakeEngineFactory:
        next_model = None
        last_kwargs = None

        @classmethod
        def best_available(cls, **kwargs):
            assert cls.next_model is not None
            cls.last_kwargs = kwargs
            return cls.next_model

    # The class is named as text: this conftest is also loaded where
    # AISimulate is missing, and the adapter module imports it.
    monkeypatch.setattr(
        "dynamo.planner.core.perf_model.ais_adapter.AISCoreEnginePerfModel",
        FakeEngineFactory,
    )
    return FakeEngineFactory


@pytest.fixture
def no_op_latency_data(monkeypatch, tmp_path):
    """Make the AISimulate op-latency data unobtainable: an empty cache that
    may not download. Persistent HTTP 429 responses end in the same
    ``MissingDataError``."""
    from aisim_core.sdk import perf_database

    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    for name in (
        "AICONFIGURATOR_SYSTEMS_PATH",
        "AISIM_DATASET",
        "AISIM_DATA_LOCAL",
        "AISIM_OP_LATENCY_DATASET",
        "AISIM_OP_LATENCY_LOCAL",
    ):
        monkeypatch.delenv(name, raising=False)
    # AISimulate keeps the first default root it resolves for the whole
    # process, so a root an earlier test loaded would hide this empty cache.
    previous = perf_database.explicit_systems_paths()
    perf_database.restore_systems_paths(None)
    yield
    perf_database.restore_systems_paths(previous)
