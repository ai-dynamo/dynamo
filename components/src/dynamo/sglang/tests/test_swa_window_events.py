# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from dynamo.sglang.swa_window_events import (
    SWA_KV_EVENTS_ENV,
    SWA_WINDOW_EVENTS_OPTION,
    SWA_WINDOW_GROUP_IDX,
    check_swa_window_worker,
    kv_events_config_with_swa_window_events,
    swa_window_events_enabled,
    swa_window_layout,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.router,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

ZMQ = json.dumps({"publisher": "zmq", "endpoint": "tcp://*:5557"})


@pytest.mark.parametrize(
    ("value", "enabled"),
    [(None, False), ("", False), ("0", False), ("1", True), ("true", True)],
)
def test_opt_in_is_read_from_the_environment(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv(SWA_KV_EVENTS_ENV, raising=False)
    else:
        monkeypatch.setenv(SWA_KV_EVENTS_ENV, value)
    assert swa_window_events_enabled() is enabled


def test_opt_out_leaves_the_config_alone():
    assert (
        kv_events_config_with_swa_window_events(ZMQ, enabled=False, supported=False)
        == ZMQ
    )
    assert (
        kv_events_config_with_swa_window_events(None, enabled=False, supported=True)
        is None
    )


def test_opt_in_asks_for_window_events_in_the_dynamo_format():
    config = json.loads(
        kv_events_config_with_swa_window_events(ZMQ, enabled=True, supported=True)
    )
    assert config[SWA_WINDOW_EVENTS_OPTION] is True
    assert config["format"] == "dynamo"
    assert config["endpoint"] == "tcp://*:5557"


@pytest.mark.parametrize(
    "kv_events_config",
    [None, "", "not json", json.dumps({"publisher": "null"}), json.dumps([1])],
)
def test_opt_in_without_kv_events_fails(kv_events_config):
    with pytest.raises(ValueError, match="requires KV events"):
        kv_events_config_with_swa_window_events(
            kv_events_config, enabled=True, supported=True
        )


def test_opt_in_rejects_another_event_format():
    config = json.dumps({"publisher": "zmq", "format": "default"})
    with pytest.raises(ValueError, match='"dynamo" KV event format'):
        kv_events_config_with_swa_window_events(config, enabled=True, supported=True)


def test_opt_in_fails_on_an_sglang_without_window_events():
    with pytest.raises(ValueError, match="cannot publish sliding-window events"):
        kv_events_config_with_swa_window_events(ZMQ, enabled=True, supported=False)


def test_worker_check_accepts_an_aggregated_worker_with_prefix_caching():
    for mode in (None, "null"):
        check_swa_window_worker(
            disable_radix_cache=False,
            enable_local_indexer=True,
            disaggregation_mode=mode,
        )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"disable_radix_cache": True, "enable_local_indexer": True},
            "prefix caching",
        ),
        (
            {"disable_radix_cache": False, "enable_local_indexer": False},
            "local indexer",
        ),
    ],
)
def test_worker_check_rejects_missing_prerequisites(settings, message):
    with pytest.raises(ValueError, match=message):
        check_swa_window_worker(disaggregation_mode=None, **settings)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_worker_check_rejects_disaggregated_serving(mode):
    with pytest.raises(ValueError, match="disaggregated"):
        check_swa_window_worker(
            disable_radix_cache=False,
            enable_local_indexer=True,
            disaggregation_mode=mode,
        )


def test_layout_declares_the_window_group():
    assert swa_window_layout() == {"recurrent_groups": [SWA_WINDOW_GROUP_IDX]}
