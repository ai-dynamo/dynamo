# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark bootstrap and replica-target emission for each native planner mode.

Covers ``_bootstrap_regression`` (pre-deployment FPM fetch and install) and
``_apply_effects`` (replica-target emission).
"""

import logging
import socket
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from dynamo.planner.config.defaults import SubComponentType
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.adapters import (
    AggPlanner,
    DecodePlanner,
    DisaggPlanner,
    PrefillPlanner,
)
from dynamo.planner.core.types import PlannerEffects, ScalingDecision
from dynamo.planner.environment.state import DeploymentState
from dynamo.planner.monitoring.perf_metrics import PreDeploymentMetricsUnavailableError
from dynamo.planner.monitoring.worker_info import WorkerInfo

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

PREFILL = SubComponentType.PREFILL
DECODE = SubComponentType.DECODE
GAUGES = {
    PREFILL: "predicted_num_prefill_replicas",
    DECODE: "predicted_num_decode_replicas",
}
FIELDS = {PREFILL: "num_prefill", DECODE: "num_decode"}
WORKER_NAMES = {PREFILL: "prefill-worker", DECODE: "decode-worker"}

MODES = [
    pytest.param(PrefillPlanner, "prefill", (PREFILL,), id="prefill"),
    pytest.param(DecodePlanner, "decode", (DECODE,), id="decode"),
    pytest.param(AggPlanner, "agg", (DECODE,), id="agg"),
    pytest.param(DisaggPlanner, "disagg", (PREFILL, DECODE), id="disagg"),
]
SINGLE_ROLE_MODES = [
    pytest.param(PrefillPlanner, "prefill", PREFILL, DECODE, id="prefill"),
    pytest.param(DecodePlanner, "decode", DECODE, PREFILL, id="decode"),
    pytest.param(AggPlanner, "agg", DECODE, PREFILL, id="agg"),
]


@pytest.fixture
def prometheus_port():
    """Choose a nonzero port for metrics while the HTTP server is mocked."""
    # start_http_server is patched, so the port is never bound; it only has to
    # be nonzero to enable gauge publication.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _make_planner(cls, mode, *, roles_with_info, port, advisory=False):
    """Create a planner with mocked metrics and the specified worker information."""
    state = DeploymentState()
    if PREFILL in roles_with_info:
        state.prefill.info = WorkerInfo(k8s_name=WORKER_NAMES[PREFILL])
    if DECODE in roles_with_info:
        state.decode.info = WorkerInfo(k8s_name=WORKER_NAMES[DECODE])
    environment = MagicMock()
    environment.deployment_state.return_value = state
    environment.apply_scaling = AsyncMock()

    config = PlannerConfig(
        mode=mode,
        advisory=advisory,
        namespace="test-namespace",
        metric_reporting_prometheus_port=port,
        live_dashboard_port=0,
        report_interval_hours=None,
    )
    with (
        patch(
            "dynamo.planner.core.base.PlannerPrometheusMetrics",
            return_value=MagicMock(),
        ),
        patch("dynamo.planner.core.base.start_http_server"),
    ):
        planner = cls(None, config, environment)
    return planner, environment


def _gauge(planner, role):
    """Return the mock that records updates to the selected role's gauge."""
    return getattr(planner.prometheus_metrics, GAUGES[role]).set


def _applied(environment):
    """Targets of every apply_scaling call as (role, name, replicas) tuples."""
    return [
        [
            (t.sub_component_type, t.component_name, t.desired_replicas)
            for t in c.args[0]
        ]
        for c in environment.apply_scaling.await_args_list
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("desired", [3, 0])
@pytest.mark.parametrize("cls,mode,roles", MODES)
async def test_own_roles_publish_gauge_and_submit_one_batch(
    cls, mode, roles, desired, prometheus_port
):
    """Check that each owned role publishes its target in one ordered batch."""
    # 0 is a real target: it must be published and submitted like any other.
    planner, environment = _make_planner(
        cls, mode, roles_with_info=roles, port=prometheus_port
    )
    decision = ScalingDecision(**{FIELDS[r]: desired for r in roles})

    await planner._apply_effects(PlannerEffects(scale_to=decision))

    for role in roles:
        _gauge(planner, role).assert_called_once_with(desired)
    assert _applied(environment) == [
        [(role, WORKER_NAMES[role], desired) for role in roles]
    ]
    for call_ in environment.apply_scaling.await_args_list:
        assert call_.kwargs == {"blocking": False}


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,mode,roles", MODES)
async def test_absent_targets_publish_and_submit_nothing(
    cls, mode, roles, prometheus_port
):
    """Check that missing targets leave gauges and scaling unchanged."""
    planner, environment = _make_planner(
        cls, mode, roles_with_info=roles, port=prometheus_port
    )

    await planner._apply_effects(PlannerEffects(scale_to=ScalingDecision()))
    await planner._apply_effects(PlannerEffects(scale_to=None))

    for role in (PREFILL, DECODE):
        _gauge(planner, role).assert_not_called()
    environment.apply_scaling.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,mode,own,other", SINGLE_ROLE_MODES)
async def test_single_role_modes_ignore_other_role(
    cls, mode, own, other, prometheus_port
):
    """Check that a mode never publishes or resolves the role it does not own."""
    # The other role has no worker info; resolving it would raise.
    planner, environment = _make_planner(
        cls, mode, roles_with_info=(own,), port=prometheus_port
    )

    await planner._apply_effects(
        PlannerEffects(scale_to=ScalingDecision(**{FIELDS[other]: 5}))
    )
    _gauge(planner, other).assert_not_called()
    environment.apply_scaling.assert_not_called()

    await planner._apply_effects(
        PlannerEffects(scale_to=ScalingDecision(**{FIELDS[own]: 2, FIELDS[other]: 5}))
    )
    _gauge(planner, own).assert_called_once_with(2)
    _gauge(planner, other).assert_not_called()
    assert _applied(environment) == [[(own, WORKER_NAMES[own], 2)]]


@pytest.mark.asyncio
async def test_advisory_publishes_gauges_without_scaling(prometheus_port):
    """Check that advisory mode publishes targets without applying scaling."""
    roles = (PREFILL, DECODE)
    planner, environment = _make_planner(
        DisaggPlanner,
        "disagg",
        roles_with_info=roles,
        port=prometheus_port,
        advisory=True,
    )
    decision = ScalingDecision(**{FIELDS[r]: 4 for r in roles})

    await planner._apply_effects(PlannerEffects(scale_to=decision))

    for role in roles:
        _gauge(planner, role).assert_called_once_with(4)
    environment.apply_scaling.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [PREFILL, DECODE])
async def test_disagg_with_one_role_set_submits_only_that_role(role, prometheus_port):
    """Check that a disaggregated target needs only its own worker information."""
    planner, environment = _make_planner(
        DisaggPlanner, "disagg", roles_with_info=(role,), port=prometheus_port
    )

    await planner._apply_effects(
        PlannerEffects(scale_to=ScalingDecision(**{FIELDS[role]: 1}))
    )

    other = DECODE if role == PREFILL else PREFILL
    _gauge(planner, role).assert_called_once_with(1)
    _gauge(planner, other).assert_not_called()
    assert _applied(environment) == [[(role, WORKER_NAMES[role], 1)]]


@pytest.mark.asyncio
@pytest.mark.parametrize("roles_with_info", [(), (PREFILL,)])
async def test_disagg_publishes_both_gauges_before_resolving_workers(
    roles_with_info, prometheus_port
):
    """Check that both gauges update even when required worker information is missing."""
    planner, environment = _make_planner(
        DisaggPlanner, "disagg", roles_with_info=roles_with_info, port=prometheus_port
    )

    with pytest.raises(RuntimeError, match="Missing worker info"):
        await planner._apply_effects(
            PlannerEffects(scale_to=ScalingDecision(num_prefill=2, num_decode=3))
        )

    _gauge(planner, PREFILL).assert_called_once_with(2)
    _gauge(planner, DECODE).assert_called_once_with(3)
    environment.apply_scaling.assert_not_called()


@pytest.mark.asyncio
async def test_prometheus_port_zero_skips_gauges_but_still_scales():
    """Check that disabling metrics leaves scaling targets unchanged."""
    roles = (PREFILL, DECODE)
    planner, environment = _make_planner(
        DisaggPlanner, "disagg", roles_with_info=roles, port=0
    )
    decision = ScalingDecision(**{FIELDS[r]: 2 for r in roles})

    await planner._apply_effects(PlannerEffects(scale_to=decision))

    for role in (PREFILL, DECODE):
        _gauge(planner, role).assert_not_called()
    assert _applied(environment) == [[(role, WORKER_NAMES[role], 2) for role in roles]]


FETCH = "dynamo.planner.core.adapters.fetch_pre_deployment_metrics"
INSTALL_KWARGS = {
    "prefill": ("prefill_fpms",),
    "decode": ("decode_fpms",),
    "agg": ("agg_fpms",),
    "disagg": ("prefill_fpms", "decode_fpms"),
}
# Role whose benchmark fills each installer kwarg; agg uses the decode worker.
KWARG_ROLE = {"prefill_fpms": PREFILL, "decode_fpms": DECODE, "agg_fpms": DECODE}
WARNING_LABELS = {
    "prefill": ["prefill"],
    "decode": ["decode"],
    "agg": ["agg"],
    "disagg": ["prefill", "decode"],
}
RUNTIME_NAMESPACE = "test-runtime-namespace"


def _make_bootstrap_planner(cls, mode, *, roles_with_info):
    """Create a planner whose benchmark installer is mocked."""
    planner, environment = _make_planner(
        cls, mode, roles_with_info=roles_with_info, port=0
    )
    environment.runtime_namespace.return_value = RUNTIME_NAMESPACE
    planner._install_benchmark_fpms = AsyncMock()
    return planner


def _fetch_call(planner, role):
    """Expected fetch_pre_deployment_metrics call for one role."""
    return call(
        runtime=planner.runtime,
        namespace=RUNTIME_NAMESPACE,
        worker_info=WorkerInfo(k8s_name=WORKER_NAMES[role]),
        profile_results_dir=planner.config.profile_results_dir,
        component_type=role,
        aic_spec=planner.config.aic_interpolation,
    )


def _missing_data_warnings(caplog):
    return [
        r.args[0]
        for r in caplog.records
        if r.levelno == logging.WARNING
        and r.getMessage().startswith("No pre-deployment data for")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,mode,roles", MODES)
async def test_bootstrap_fetches_owned_roles_and_installs_once(cls, mode, roles):
    """Check each mode fetches its roles in order and installs their FPMs once."""
    planner = _make_bootstrap_planner(cls, mode, roles_with_info=roles)
    fpms = {role: [MagicMock(name=f"{role.value}-fpm")] for role in roles}

    with patch(
        FETCH, new=AsyncMock(side_effect=lambda **kw: fpms[kw["component_type"]])
    ) as fetch:
        await planner._bootstrap_regression()

    assert fetch.await_args_list == [_fetch_call(planner, role) for role in roles]
    planner._install_benchmark_fpms.assert_awaited_once_with(
        **{kw: fpms[KWARG_ROLE[kw]] for kw in INSTALL_KWARGS[mode]}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,mode,roles", MODES)
async def test_bootstrap_installs_none_and_warns_when_no_data(cls, mode, roles, caplog):
    """Check missing benchmark data still installs once, with None, and warns."""
    planner = _make_bootstrap_planner(cls, mode, roles_with_info=roles)

    with (
        caplog.at_level(logging.WARNING, logger="dynamo.planner.core.adapters"),
        patch(
            FETCH, new=AsyncMock(side_effect=PreDeploymentMetricsUnavailableError("x"))
        ) as fetch,
    ):
        await planner._bootstrap_regression()

    assert fetch.await_args_list == [_fetch_call(planner, role) for role in roles]
    planner._install_benchmark_fpms.assert_awaited_once_with(
        **{kw: None for kw in INSTALL_KWARGS[mode]}
    )
    assert _missing_data_warnings(caplog) == WARNING_LABELS[mode]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [PREFILL, DECODE])
async def test_disagg_bootstrap_isolates_missing_role(missing, caplog):
    """Check one disagg role's missing data does not drop the other role's FPMs."""
    roles = (PREFILL, DECODE)
    planner = _make_bootstrap_planner(DisaggPlanner, "disagg", roles_with_info=roles)
    present = DECODE if missing == PREFILL else PREFILL
    present_fpms = [MagicMock(name="fpm")]

    def fetch_side_effect(**kw):
        if kw["component_type"] == missing:
            raise PreDeploymentMetricsUnavailableError("x")
        return present_fpms

    with (
        caplog.at_level(logging.WARNING, logger="dynamo.planner.core.adapters"),
        patch(FETCH, new=AsyncMock(side_effect=fetch_side_effect)) as fetch,
    ):
        await planner._bootstrap_regression()

    assert fetch.await_args_list == [_fetch_call(planner, role) for role in roles]
    planner._install_benchmark_fpms.assert_awaited_once_with(
        **{f"{missing.value}_fpms": None, f"{present.value}_fpms": present_fpms}
    )
    assert _missing_data_warnings(caplog) == [missing.value]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cls,mode,roles_with_info,fetched_roles",
    [
        pytest.param(PrefillPlanner, "prefill", (), (), id="prefill"),
        pytest.param(DecodePlanner, "decode", (), (), id="decode"),
        pytest.param(AggPlanner, "agg", (), (), id="agg"),
        pytest.param(DisaggPlanner, "disagg", (DECODE,), (), id="disagg-no-prefill"),
        # Prefill is fetched first; decode resolution then fails.
        pytest.param(
            DisaggPlanner, "disagg", (PREFILL,), (PREFILL,), id="disagg-no-decode"
        ),
    ],
)
async def test_bootstrap_missing_worker_info_propagates(
    cls, mode, roles_with_info, fetched_roles
):
    """Check missing worker info is not treated as missing benchmark data."""
    planner = _make_bootstrap_planner(cls, mode, roles_with_info=roles_with_info)

    with patch(FETCH, new=AsyncMock(return_value=[])) as fetch:
        with pytest.raises(RuntimeError, match="Missing worker info"):
            await planner._bootstrap_regression()

    assert fetch.await_args_list == [
        _fetch_call(planner, role) for role in fetched_roles
    ]
    planner._install_benchmark_fpms.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,mode,roles", MODES)
async def test_bootstrap_other_fetch_errors_propagate(cls, mode, roles):
    """Check only PreDeploymentMetricsUnavailableError is swallowed."""
    planner = _make_bootstrap_planner(cls, mode, roles_with_info=roles)

    with patch(FETCH, new=AsyncMock(side_effect=ValueError("bad benchmark"))) as fetch:
        with pytest.raises(ValueError, match="bad benchmark"):
            await planner._bootstrap_regression()

    assert fetch.await_args_list == [_fetch_call(planner, roles[0])]
    planner._install_benchmark_fpms.assert_not_called()
