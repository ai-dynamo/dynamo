# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two forms of the Planner's ``ais_perf_model`` value.

The old form is a mapping with ``roles`` and ``dataset_profiles``. The new
form is one perf model config or a list of configs with one ``worker_type``
each.
"""

import hashlib
import json
import re
import shutil
import sys
from dataclasses import fields
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from aisim_core.data import ensure
from aisim_core.sdk import ForwardPassPerfModelConfig
from pydantic import ValidationError

from dynamo._internal.ais import (
    create_perf_model,
    estimate_canonical_num_gpu_blocks,
    resolve_config_systems_paths,
)
from dynamo.common import ais_perf_model
from dynamo.common.configuration.groups.ais_perf_args import parse_ais_perf_config
from dynamo.llm import AisPerfConfig
from dynamo.planner import __main__ as planner_main
from dynamo.planner.config import planner_config
from dynamo.planner.config.planner_config import (
    AISPerfModelSpec,
    PlannerConfig,
    ais_perf_model_old_form_names,
)
from dynamo.planner.core.perf_model import ais_adapter
from dynamo.planner.core.perf_model.ais_adapter import PlannerEnginePerfModel
from dynamo.planner.tests.unit.test_ais_perf_adapter import (
    _caps,
    _FakeEngineModel,
    _install_fake_engine,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

_CONTENT = {"model": "test-model", "system": "test-system", "backend": "vllm"}
_DATASET_PROFILE = {"root": "/not-mounted-yet/dataset", "manifest": "profile.json"}
# The Planner mode that scales only workers of one type.
_MODE_OF = {"prefill": "prefill", "decode": "decode", "aggregated": "agg"}
_NEW_FORM = (
    "ais_perf_model with one perf model config or a list of configs "
    "(one per worker_type)"
)


def _planner(ais_perf_model, mode="decode", **fields):
    return PlannerConfig(
        mode=mode, optimization_target="sla", ais_perf_model=ais_perf_model, **fields
    )


def _load_failure(ais_perf_model):
    """Return the errors loading a config with this value raises."""
    with pytest.raises(ValidationError) as caught:
        _planner(ais_perf_model)
    return caught.value.errors()


def _load_error(ais_perf_model):
    """Return the one exception reading this value raises when a config is loaded."""
    (error,) = _load_failure(ais_perf_model)
    assert (error["loc"], error["type"]) == (("ais_perf_model",), "value_error")
    return error["ctx"]["error"]


def _mode_check_error(ais_perf_model, mode="decode"):
    """Return the one exception the check that knows the mode raises at load."""
    with pytest.raises(ValidationError) as caught:
        _planner(ais_perf_model, mode=mode)
    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == ((), "value_error")
    return error["ctx"]["error"]


def _roles_form_error(content):
    """Return the exception the old ``roles`` form raises at load for this config."""
    with pytest.raises(ValidationError) as caught:
        _planner({"roles": {"decode": content}})
    (error,) = caught.value.errors()
    assert error["loc"] == ("ais_perf_model", "roles")
    return error["ctx"]["error"]


@pytest.fixture
def adapter(fake_engine_factory):
    """Build the Planner's perf model adapter for a config.

    The tests read only the config the adapter builds, so the engine model is
    a stand-in. With ``limits=False`` the adapter is built without reading
    the perf model, as when the workers have not reported their limits yet.
    """
    _install_fake_engine(
        fake_engine_factory, _FakeEngineModel(diagnostics={"readiness": "ready"})
    )

    def build(config, worker_type="decode", limits=True):
        return PlannerEnginePerfModel(
            worker_type=worker_type,
            config=config,
            capabilities=_caps() if limits else None,
        )

    return build


def test_list_is_stored_as_written():
    written = [
        {
            **_CONTENT,
            "worker_type": "prefill",
            "estimator_config": {"correction": {"enabled": False}},
        },
        {"worker_type": "decode", "from": "decode.yaml"},
    ]

    config = _planner(written, mode="disagg")

    assert config.ais_perf_model == written
    assert config.ais_perf_model is not written
    # pydantic builds the list and its entries anew; only the copy in
    # read_ais_perf_model_form reaches the values inside an entry.
    assert (
        config.ais_perf_model[0]["estimator_config"]
        is not written[0]["estimator_config"]
    )


def test_new_form_mode_check():
    # The written entry is wrong too: the missing entry is reported first.
    error = _mode_check_error(
        [{**_CONTENT, "worker_type": "prefill", "tp": 0}], mode="disagg"
    )

    assert type(error) is ValueError
    assert "needs an entry for worker type 'decode'; it has: prefill" in str(error)


def test_validation_opens_no_file():
    written = {"from": "/missing/template.yaml"}

    assert _planner(written).ais_perf_model == written


@pytest.mark.parametrize("target", ["throughput", "sla"])
@pytest.mark.parametrize(
    "systems_paths",
    [
        pytest.param({}, id="unset"),
        {"systems_paths": ["default"]},
        # Any existing directory is a valid explicit root for config load.
        pytest.param(
            {"systems_paths": ["default", str(Path(__file__).parent)]},
            id="default-and-explicit",
        ),
    ],
)
@pytest.mark.parametrize(
    "form",
    [
        pytest.param(lambda content: content, id="one-config"),
        pytest.param(
            lambda content: [{**content, "worker_type": "decode"}], id="list-entry"
        ),
        pytest.param(lambda content: {"roles": {"decode": content}}, id="roles"),
    ],
)
def test_load_needs_no_op_latency_data(no_op_latency_data, target, systems_paths, form):
    content = {**_CONTENT, **systems_paths}

    config = PlannerConfig(
        mode="decode", optimization_target=target, ais_perf_model=form(content)
    )

    assert config.optimization_target == target


@pytest.mark.parametrize("systems_paths", [[], ["default"], ["default", "."]])
def test_shared_local_interpolation_needs_no_op_latency_data(
    no_op_latency_data, tmp_path, systems_paths
):
    parquet_path = tmp_path / "fpms.parquet"
    pq.write_table(pa.table({"latency": [2.0]}), parquet_path)
    written = {
        **_CONTENT,
        "worker_type": "decode",
        "estimation_mode": "fpm_interpolation",
        "systems_paths": systems_paths,
        "estimator_config": {
            "fpm_interpolation": {"fpm_parquet_path": str(parquet_path)}
        },
    }
    request = ForwardPassPerfModelConfig(**written)

    normalized = ais_perf_model.normalized_config(written)
    assert json.loads(json.dumps(normalized)) == normalized
    assert AisPerfConfig(config=written).to_dict() == normalized
    bound = AisPerfConfig(config=request)
    assert bound.to_dict() == normalized
    assert AisPerfConfig(config=bound).to_dict() == normalized
    assert parse_ais_perf_config(request) == normalized
    assert normalized["estimation_mode"] == "fpm_interpolation"
    assert normalized["estimator_config"] == written["estimator_config"]
    assert normalized["systems_paths"] == (
        [str(Path.cwd()) if entry == "." else entry for entry in systems_paths]
    )
    assert list(request.systems_paths) == systems_paths


def _local_interpolation_config(tmp_path):
    import aisim_core
    from aisim_core.sdk import config as sdk_config
    from aisim_core.sdk import models
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS

    root = tmp_path / "systems"
    root.mkdir()
    shutil.copy(
        Path(aisim_core.__file__).parent / "systems" / "h200_sxm.yaml",
        root / "h200_sxm.yaml",
    )
    model_name = "Qwen/Qwen3-0.6B"
    model = models.get_model(
        model_name, sdk_config.ModelConfig(forward_model="fpm"), "vllm"
    )
    identity = dict(
        zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True)
    )
    for name in ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp"):
        identity[name] = int(identity[name])
    for name in ("enable_wideep", "enable_eplb"):
        identity[name] = identity[name] == "True"
    parquet_path = tmp_path / "fpm_forward_perf.parquet"
    rows = [
        {
            **identity,
            "cell_id": f"local-{phase}",
            "model_path": model_name,
            "system": "h200_sxm",
            "backend": "vllm",
            "backend_version": "0.24.0",
            "weight_quantization": identity["gemm_quant_mode"],
            "workload_kind": phase,
            "batch_size": 1,
            "total_prefill_tokens": 512 if phase == "prefill" else 0,
            "total_kv_read_tokens": 0 if phase == "prefill" else 512,
            "partition_policy": "balanced_v1",
            "latency_ms": 2.0,
        }
        for phase in ("prefill", "decode")
    ]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    parquet_path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "schema_name": "aic_fpm_forward_perf",
                "schema_version": 6,
                "coordinate_system": "iteration_totals_balanced_v1",
                "measurement_policy": "dynamo_native_single_sample_v1",
                "row_count": len(rows),
                "parquet_sha256": hashlib.sha256(parquet_path.read_bytes()).hexdigest(),
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.24.0",
            }
        )
    )
    return root, {
        "model": model_name,
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "0.24.0",
        "worker_type": "aggregated",
        "database_mode": "SILICON",
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "deny",
        "estimator_config": {
            "fpm_interpolation": {"fpm_parquet_path": str(parquet_path)}
        },
    }


@pytest.mark.parametrize("default_position", [0, 1, 2])
@pytest.mark.parametrize("estimation_mode", ["auto", "fpm_interpolation"])
def test_mixed_roots_predict_from_local_interpolation_without_default_data(
    no_op_latency_data, tmp_path, default_position, estimation_mode
):
    root, written = _local_interpolation_config(tmp_path)
    written["estimation_mode"] = estimation_mode
    other_root = tmp_path / "other-systems"
    shutil.copytree(root, other_root)
    roots = [str(root), str(other_root)]
    roots.insert(default_position, "default")
    written["systems_paths"] = roots

    assert resolve_config_systems_paths(written)["systems_paths"] == [
        str(root),
        str(other_root),
    ]
    estimator = create_perf_model(written)
    try:
        assert estimator.diagnostics()["readiness"] == "ready"
        assert estimator.diagnostics()["provenance"]["selected_systems_root"] == str(
            root
        )
        assert (
            estimator.estimate_forward_pass_time_ms(
                {
                    "scheduled_requests": {
                        "num_decode_requests": 1,
                        "sum_decode_kv_tokens": 512,
                    }
                }
            )
            == 2.0
        )
    finally:
        estimator.close()
    assert written["systems_paths"] == roots


def test_explicit_default_predicts_with_ready_root_despite_environment_override(
    no_op_latency_data, tmp_path, monkeypatch
):
    from aisim_core.data import default_systems

    root, written = _local_interpolation_config(tmp_path)
    environment_root = tmp_path / "empty-environment-root"
    environment_root.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment_root))
    monkeypatch.setattr(default_systems, "default_systems_path", lambda: str(root))
    monkeypatch.setattr(
        default_systems, "resolved_default_systems_path", lambda: str(root)
    )
    written["systems_paths"] = ["default"]

    assert resolve_config_systems_paths(written)["systems_paths"] == [str(root)]
    estimator = create_perf_model(written)
    try:
        assert estimator.diagnostics()["readiness"] == "ready"
        assert estimator.diagnostics()["provenance"]["selected_systems_root"] == str(
            root
        )
        assert (
            estimator.estimate_forward_pass_time_ms(
                {
                    "scheduled_requests": {
                        "num_decode_requests": 1,
                        "sum_decode_kv_tokens": 512,
                    }
                }
            )
            == 2.0
        )
    finally:
        estimator.close()


@pytest.mark.parametrize(
    ("pin_env", "pin_value"),
    [
        ("AISIM_DATA_LOCAL", "missing"),
        (
            "AISIM_DATASET",
            "ai-dynamo/aisim-data@03b404cad4ff213c7474aaa78838c178cf1bbe4a",
        ),
        ("AISIM_OP_LATENCY_LOCAL", "missing"),
        (
            "AISIM_OP_LATENCY_DATASET",
            "ai-dynamo/aisim-data@03b404cad4ff213c7474aaa78838c178cf1bbe4a",
        ),
    ],
)
def test_explicit_dataset_pin_propagates_missing_default_error(
    no_op_latency_data, tmp_path, monkeypatch, pin_env, pin_value
):
    root, written = _local_interpolation_config(tmp_path)
    written["systems_paths"] = ["default", str(root)]

    assert resolve_config_systems_paths(written)["systems_paths"] == [str(root)]
    estimator = create_perf_model(written)
    try:
        assert estimator.diagnostics()["readiness"] == "ready"
    finally:
        estimator.close()

    if pin_value == "missing":
        missing_dir = (
            "missing-op-latency"
            if pin_env == "AISIM_OP_LATENCY_LOCAL"
            else "missing-dataset"
        )
        value = str(tmp_path / missing_dir)
    else:
        value = pin_value
    monkeypatch.setenv(pin_env, value)

    with pytest.raises(ensure.MissingDataError):
        resolve_config_systems_paths(written)
    with pytest.raises(ensure.MissingDataError):
        create_perf_model(written)
    with pytest.raises(ensure.MissingDataError):
        estimate_canonical_num_gpu_blocks(written)

    local_only = {**written, "systems_paths": [str(root)]}
    if pin_env in {"AISIM_DATASET", "AISIM_DATA_LOCAL"}:
        with pytest.raises(ensure.MissingDataError):
            resolve_config_systems_paths(local_only)
    else:
        assert resolve_config_systems_paths(local_only) == local_only


def test_explicit_op_latency_pin_refuses_mixed_root_fallback_and_reports_recovery(
    no_op_latency_data, tmp_path, monkeypatch, caplog
):
    root, written = _local_interpolation_config(tmp_path)
    written["systems_paths"] = ["default", str(root)]

    control = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=_planner(written, mode="agg"),
        capabilities=_caps(),
    )
    try:
        assert control._engine_model is not None
    finally:
        if control._engine_model is not None:
            control._engine_model._model.close()

    missing = str(tmp_path / "missing-op-latency")
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", missing)
    with caplog.at_level("ERROR"):
        model = PlannerEnginePerfModel(
            worker_type="aggregated",
            config=_planner(written, mode="agg"),
            capabilities=_caps(),
        )

    assert model._engine_model is None
    assert (
        f"AISIM_OP_LATENCY_LOCAL={missing} pins the default op-latency root"
        in caplog.text
    )
    assert "omit 'default' from systems_paths" in caplog.text

    fallback_cfg = {**written, "fallback_policy": "allow"}
    fallback_model = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=_planner(fallback_cfg, mode="agg"),
        capabilities=_caps(),
    )
    try:
        assert fallback_model._engine_model is not None
        assert fallback_model._engine_diagnostics()["source"] == "fallback_regression"
    finally:
        if fallback_model._engine_model is not None:
            fallback_model._engine_model._model.close()


@pytest.mark.parametrize("worker_type", ["prefill", "decode", "aggregated"])
def test_adapter_config_equals_old_form(adapter, worker_type):
    content = {
        "model": "Qwen/Qwen3-0.6B",
        "system": "h200_sxm",
        "backend": "vllm",
        "backend_version": "0.24.0",
        "tp": 2,
        "attention_dp": 1,
        "estimator_config": {"correction": {"enabled": False}},
    }
    mode = _MODE_OF[worker_type]

    def built(ais_perf_model):
        config = _planner(ais_perf_model, mode=mode)
        return adapter(config, worker_type)._build_ais_config()

    old_form = built({"roles": {worker_type: content}})

    assert old_form["estimator_config"]["correction"]["enabled"] is False
    assert built([{"worker_type": worker_type, **content}]) == old_form
    assert built(dict(content)) == old_form


def test_adapter_resolves_once(adapter, tmp_path):
    template = tmp_path / "template.yaml"
    controls = {"correction": {"sampling": {"max_observations": 256}}}
    template.write_text(
        yaml.safe_dump({**_CONTENT, "attention_dp": 2, "estimator_config": controls})
    )
    model = adapter(_planner({"from": str(template)}))

    def read():
        return (
            model._build_ais_config(),
            model._attention_dp_size(),
            model._observation_history_limit(),
        )

    first = read()
    assert first[1:] == (2, 256)

    # A file that changes after the first use is not read again.
    template.write_text(yaml.safe_dump({**_CONTENT, "attention_dp": 4}))

    assert read() == first


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param({"tp": 0}, id="tp-zero"),
        # A directory that does not exist.
        pytest.param({"systems_paths": ["/missing/systems"]}, id="systems-path"),
    ],
)
@pytest.mark.parametrize("as_list", [False, True], ids=["one-config", "list-entry"])
def test_config_without_from_is_checked_when_loaded_like_roles(wrong, as_list):
    content = {**_CONTENT, **wrong}
    expected = _roles_form_error(content)
    value = [{**content, "worker_type": "decode"}] if as_list else content

    error = _mode_check_error(value)

    assert type(error) is ValueError
    assert str(error) == f"ais_perf_model entry for decode: {expected}"


def test_missing_state_snapshot_is_a_load_error():
    content = {
        **_CONTENT,
        "estimation_mode": "fpm_regression",
        "fallback_policy": "deny",
        "estimator_config": {"state_snapshot": {"path": "/missing/snapshot"}},
    }

    error = _mode_check_error(content)

    assert type(error) is ValueError
    assert isinstance(error.__cause__, FileNotFoundError)
    assert str(error) == f"ais_perf_model entry for decode: {error.__cause__}"


def test_missing_learned_checkpoint_is_a_load_error():
    content = {
        **_CONTENT,
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"checkpoint_path": "/missing/checkpoint"}},
    }

    error = _mode_check_error(content)

    assert type(error) is ValueError
    # AISimulate reports perf data it cannot find as a RuntimeError.
    assert isinstance(error.__cause__, RuntimeError)
    assert str(error) == f"ais_perf_model entry for decode: {error.__cause__}"


@pytest.mark.parametrize(
    "mode,value,checked",
    [
        pytest.param("disagg", dict(_CONTENT), ["prefill", "decode"], id="one-config"),
        pytest.param(
            "decode",
            [
                {**_CONTENT, "worker_type": "prefill", "tp": 0},
                {**_CONTENT, "worker_type": "decode"},
                {**_CONTENT, "worker_type": "aggregated", "backend": "nope"},
            ],
            ["decode"],
            id="only-the-entry-of-the-mode",
        ),
        pytest.param(
            "disagg",
            [
                {"worker_type": "prefill", "from": "/missing/template.yaml", "tp": 0},
                {**_CONTENT, "worker_type": "decode"},
            ],
            ["decode"],
            id="not-an-entry-with-from",
        ),
    ],
)
def test_load_checks_the_configs_of_the_mode_without_from(
    monkeypatch, mode, value, checked
):
    calls = []

    def record(worker_type, config):
        calls.append((worker_type, dict(config)))
        return real(worker_type, config)

    real = planner_config.ais_perf_model_role_config
    monkeypatch.setattr(planner_config, "ais_perf_model_role_config", record)

    assert _planner(value, mode=mode).ais_perf_model == value

    assert [worker_type for worker_type, _ in calls] == checked
    for worker_type, config in calls:
        assert config == {**_CONTENT, "worker_type": worker_type}


def test_first_wrong_config_of_the_mode_is_reported():
    value = [
        {**_CONTENT, "worker_type": "prefill", "tp": 0},
        {**_CONTENT, "worker_type": "decode", "backend": "nope"},
    ]

    error = _mode_check_error(value, mode="disagg")

    # Named by the worker type of the entry, not by the mode.
    assert str(error) == f"ais_perf_model entry for prefill: {error.__cause__}"


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param({"tp": 0}, id="wrong-value"),
        pytest.param({"tp_size": 2}, id="unknown-key"),
    ],
)
def test_template_is_checked_at_first_use_like_roles(adapter, tmp_path, wrong):
    content = {**_CONTENT, **wrong}
    expected = _roles_form_error(content)
    template = tmp_path / "template.yaml"
    template.write_text(yaml.safe_dump(content))
    # Loading the config does not open the template.
    model = adapter(_planner({"from": str(template)}), limits=False)

    # A failure is not remembered: the second call checks the template again.
    for _ in range(2):
        with pytest.raises(ValueError) as when_first_used:
            model._configured_role()
        assert type(when_first_used.value) is ValueError
        assert str(when_first_used.value) == str(expected)


# The decode deployment the profiler selected, as it writes it for the Planner.
_DEPLOYMENT = {**_CONTENT, "worker_type": "decode", "tp": 2, "attention_dp": 1}

# Default for _template_planner: carry a copy of _DEPLOYMENT. None carries none.
_SELECTED = object()


def _template_planner(tmp_path, content, deployment=_SELECTED):
    """Return a decode Planner config that takes its perf model from a template."""
    if deployment is _SELECTED:
        deployment = dict(_DEPLOYMENT)
    template = tmp_path / "template.yaml"
    template.write_text(yaml.safe_dump(content))
    return _planner(
        {"from": str(template)},
        ais_perf_model_deployment=None
        if deployment is None
        else {"decode": deployment},
    )


@pytest.mark.parametrize(
    "source,deployment,conflict",
    [
        pytest.param(
            {"model": "other-model"},
            {},
            "model='other-model' from its source conflicts with selected "
            "deployment model='test-model'",
            id="model",
        ),
        pytest.param(
            {"backend": "sglang"},
            {},
            "backend='sglang' from its source conflicts with selected "
            "deployment backend='vllm'",
            id="backend",
        ),
        pytest.param(
            {"tp": 4},
            {},
            "tp=4 from its source conflicts with selected deployment tp=2",
            id="tp",
        ),
        # The template writes no pp; it is compared as 1.
        pytest.param(
            {},
            {"pp": 2},
            "pp=1 from its source conflicts with selected deployment pp=2",
            id="key-the-source-leaves-out",
        ),
    ],
)
def test_source_that_disagrees_with_deployment_is_refused(
    adapter, tmp_path, source, deployment, conflict
):
    config = _template_planner(
        tmp_path, {**_CONTENT, "tp": 2, **source}, {**_DEPLOYMENT, **deployment}
    )
    model = adapter(config, limits=False)

    # A failure is not remembered: the second call reads the source again.
    for _ in range(2):
        with pytest.raises(ValueError) as when_first_used:
            model._configured_role()
        assert str(when_first_used.value) == (
            f"ais_perf_model entry for decode: {conflict}"
        )


def test_dataset_profile_that_disagrees_with_deployment_is_refused(
    adapter, monkeypatch
):
    monkeypatch.setattr(
        ais_adapter, "prepare_execution_profile", lambda *_: {**_CONTENT, "tp": 4}
    )
    config = _planner(
        {"dataset_profiles": {"decode": _DATASET_PROFILE}},
        ais_perf_model_deployment={"decode": _DEPLOYMENT},
    )
    model = adapter(config, limits=False)

    with pytest.raises(ValueError) as when_first_used:
        model._configured_role()
    assert str(when_first_used.value) == (
        "ais_perf_model.dataset_profiles.decode: tp=4 from its source conflicts "
        "with selected deployment tp=2"
    )


def test_matching_source_builds_the_config_it_builds_without_a_deployment(
    adapter, tmp_path
):
    content = {**_CONTENT, "tp": 2}

    compared = adapter(_template_planner(tmp_path, content))._build_ais_config()
    uncompared = adapter(
        _template_planner(tmp_path, content, deployment=None)
    )._build_ais_config()

    assert compared == uncompared


def test_deployment_holds_only_identity_fields():
    with pytest.raises(ValidationError, match="not identity fields: kv_block_size"):
        _planner(
            {"from": "/missing/template.yaml"},
            ais_perf_model_deployment={"decode": {**_DEPLOYMENT, "kv_block_size": 16}},
        )


def test_mixed_forms_are_rejected():
    error = _load_error({"roles": {"decode": _CONTENT}, "model": "m"})

    assert str(error) == (
        "ais_perf_model mixes the old form (roles, dataset_profiles) with other "
        "keys (model); write one form"
    )

    # Every other key is named, in sorted order.
    mixed = {"roles": {"decode": _CONTENT}, "zzz": 1, "model": "m", "from": "x.yaml"}
    assert "other keys (from, model, zzz); write one form" in str(_load_error(mixed))


@pytest.mark.parametrize(
    "value,error",
    [
        pytest.param(
            {"rolez": {"decode": _CONTENT}},
            (("ais_perf_model", "rolez"), "extra_forbidden"),
            id="misspelled-old-key",
        ),
        pytest.param(
            {"roles": {"decode": _CONTENT}, "dataset_profile": {}},
            (("ais_perf_model", "dataset_profile"), "extra_forbidden"),
            id="misspelled-old-key-next-to-old-key",
        ),
        pytest.param(3, (("ais_perf_model",), "model_type"), id="number"),
    ],
)
def test_values_outside_both_forms_keep_old_errors(value, error):
    errors = _load_failure(value)

    assert [(found["loc"], found["type"]) for found in errors] == [error]


@pytest.mark.parametrize(
    "value,text",
    [
        pytest.param(
            {**_CONTENT, "tp_size": 2},
            "ais_perf_model: unknown keys: tp_size",
            id="one-key",
        ),
        pytest.param(
            {**_CONTENT, "zzz": 1, "aaa": 2},
            "ais_perf_model: unknown keys: aaa, zzz",
            id="two-keys",
        ),
        pytest.param(
            {"from": "/missing/template.yaml", "tpp": 8},
            "ais_perf_model: unknown keys: tpp",
            id="next-to-from",
        ),
        pytest.param(
            [
                {**_CONTENT, "worker_type": "prefill"},
                {**_CONTENT, "worker_type": "decode", "roles": {"decode": _CONTENT}},
            ],
            "ais_perf_model: entry 2: unknown keys: roles",
            id="list-entry-with-roles",
        ),
    ],
)
def test_unknown_keys_are_rejected_when_loaded(value, text):
    error = _load_error(value)

    assert type(error) is ValueError
    assert str(error) == text


def test_key_without_value_is_not_checked():
    # The loader drops a key written without a value, so its name is not checked.
    value = {**_CONTENT, "tp_size": None}

    assert _planner(value).ais_perf_model == value


def test_loader_error_comes_before_unknown_keys():
    error = _load_error([{**_CONTENT, "worker_type": "prefill", "zzz": 1}, 3])

    # The loader's own error class: the key names were not looked at.
    assert type(error) is not ValueError


def test_every_config_key_is_accepted():
    names = [field.name for field in fields(ForwardPassPerfModelConfig)]
    written = {
        **dict.fromkeys(names, 1),
        **_CONTENT,
        "worker_type": "decode",
        "systems_paths": ["default"],
        "from": "/missing/template.yaml",
    }

    assert _planner(written).ais_perf_model == written


def test_string_is_rejected():
    error = _load_error("perf_model.yaml")

    assert type(error) is ValueError
    assert str(error) == (
        "ais_perf_model must be a perf model config (a mapping) or a list of "
        "configs, not a string; a file path is not read here"
    )


def test_keys_are_not_checked_without_the_key_set(monkeypatch):
    # Without the estimator runtime the key set is empty.
    monkeypatch.setattr(planner_config, "_ais_perf_model_config_keys", set)
    # With `from`, so that the content is not checked either.
    value = {"from": "/missing/template.yaml", "tp_size": 2}

    assert _planner(value).ais_perf_model == value


def test_instance_value_is_old_form():
    spec = AISPerfModelSpec(roles={"decode": _CONTENT})

    assert _planner(spec).ais_perf_model == spec


def test_old_form_names():
    roles = {"prefill": _CONTENT}
    dataset_profiles = {"decode": _DATASET_PROFILE}

    assert ais_perf_model_old_form_names(AISPerfModelSpec(roles=roles)) == [
        "ais_perf_model.roles"
    ]
    assert ais_perf_model_old_form_names(
        AISPerfModelSpec(dataset_profiles=dataset_profiles)
    ) == ["ais_perf_model.dataset_profiles"]
    assert ais_perf_model_old_form_names(
        AISPerfModelSpec(roles=roles, dataset_profiles=dataset_profiles)
    ) == ["ais_perf_model.roles", "ais_perf_model.dataset_profiles"]
    assert ais_perf_model_old_form_names(AISPerfModelSpec()) == ["ais_perf_model.roles"]
    assert ais_perf_model_old_form_names(dict(_CONTENT)) == []
    assert ais_perf_model_old_form_names([{**_CONTENT, "worker_type": "decode"}]) == []
    assert ais_perf_model_old_form_names(None) == []


def _set_config_argument(monkeypatch, ais_perf_model):
    config = {
        "mode": "disagg",
        "optimization_target": "sla",
        "ais_perf_model": ais_perf_model,
    }
    monkeypatch.setattr(sys, "argv", ["planner", "--config", json.dumps(config)])


@pytest.mark.parametrize(
    "value,text",
    [
        pytest.param(
            {"roles": {"prefill": _CONTENT, "decode": _CONTENT}},
            f"ais_perf_model.roles is deprecated and will be removed in v1.9; "
            f"use {_NEW_FORM}.",
            id="roles",
        ),
        pytest.param(
            {
                "roles": {"prefill": _CONTENT},
                "dataset_profiles": {"decode": _DATASET_PROFILE},
            },
            f"ais_perf_model.roles and ais_perf_model.dataset_profiles are "
            f"deprecated and will be removed in v1.9; use {_NEW_FORM}.",
            id="roles-and-dataset-profiles",
        ),
    ],
)
def test_planner_entry_point_warns_for_old_form(monkeypatch, value, text):
    _set_config_argument(monkeypatch, value)

    with pytest.warns(FutureWarning, match=re.escape(text)) as caught:
        config = planner_main._parse_config()

    assert [str(warning.message) for warning in caught] == [text]
    assert isinstance(config.ais_perf_model, AISPerfModelSpec)
