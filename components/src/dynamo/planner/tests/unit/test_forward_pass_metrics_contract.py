# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The planner's FPM types must equal those that the Dynamo workers publish.

``dynamo.planner.forward_pass_metrics`` is a copy, so that the planner core does
not depend on Dynamo. The two must have the same fields, not just decode each
other: the planner encodes the metrics again for external plugins, and a field
that only the workers know would be lost there without an error.
"""

import msgspec
import pytest

from dynamo.common import forward_pass_metrics as worker
from dynamo.planner import forward_pass_metrics as planner

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

SCHEDULED = {
    "num_prefill_requests": 5,
    "sum_prefill_tokens": 1024,
    "var_prefill_length": 33.5,
    "sum_prefill_kv_tokens": 512,
    "num_decode_requests": 32,
    "sum_decode_kv_tokens": 8192,
    "var_decode_kv_tokens": 100.25,
}
QUEUED = {
    "num_prefill_requests": 3,
    "sum_prefill_tokens": 768,
    "var_prefill_length": 25.5,
    "num_decode_requests": 1,
    "sum_decode_kv_tokens": 128,
    "var_decode_kv_tokens": 0.5,
}


def _message(module, **changes):
    """A message in which every field but the version differs from its default."""
    fields = {
        "version": module.FPM_VERSION,
        "worker_id": "worker-42",
        "dp_rank": 3,
        "counter_id": 99,
        "wall_time": 0.042,
        "scheduled_requests": module.ScheduledRequestMetrics(**SCHEDULED),
        "queued_requests": module.QueuedRequestMetrics(**QUEUED),
        "iteration_id": 7,
    }
    return module.ForwardPassMetrics(**{**fields, **changes})


def _schema(module):
    """Every struct of a message by name, without the docstrings."""
    _, structs = msgspec.json.schema_components([module.ForwardPassMetrics])
    for struct in structs.values():
        struct.pop("description", None)
    return structs


def test_the_fields_are_the_same():
    assert _schema(planner) == _schema(worker)


def test_the_version_is_the_same():
    assert planner.FPM_VERSION == worker.FPM_VERSION


def test_a_worker_message_survives_the_planner_unchanged():
    message = _message(worker)
    data = worker.encode(message)

    decoded = planner.decode(data)

    assert decoded == _message(planner)
    assert planner.encode(decoded) == data
    # What an external plugin does with the forwarded message.
    assert worker.decode(planner.encode(decoded)) == message


@pytest.mark.parametrize("module", [planner, worker])
def test_decode_ignores_the_fields_of_a_newer_publisher(module):
    fields = msgspec.to_builtins(_message(module))
    for struct in (fields, fields["scheduled_requests"], fields["queued_requests"]):
        struct["added_later"] = 1

    assert module.decode(msgspec.msgpack.encode(fields)) == _message(module)


@pytest.mark.parametrize("module", [planner, worker])
def test_decode_rejects_what_it_cannot_read(module):
    other_version = _message(module, version=module.FPM_VERSION + 1)

    assert module.decode(b"invalid") is None
    assert module.decode(module.encode(other_version)) is None


@pytest.mark.parametrize("module", [planner, worker])
def test_only_a_message_without_requests_is_idle(module):
    assert module.ForwardPassMetrics(worker_id="w", wall_time=1.0).is_idle()
    for busy in ("scheduled_requests", "queued_requests"):
        message = module.ForwardPassMetrics(**{busy: getattr(_message(module), busy)})
        assert not message.is_idle()
