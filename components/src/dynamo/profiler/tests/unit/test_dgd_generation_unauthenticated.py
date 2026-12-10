# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

try:
    from dynamo.profiler.utils import dgd_materialization
    from dynamo.profiler.utils.dgd_generation import (
        apply_unauthenticated_mode,
        assemble_final_config,
        finalize_unauthenticated_output,
    )
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )
    from dynamo.profiler.utils.dgd_template import load_dgd_template
    from dynamo.profiler.utils.dgdr_v1beta1_types import (
        DynamoGraphDeploymentRequestSpec,
    )
except ImportError as e:
    pytest.skip(f"Missing dependency: {e}", allow_module_level=True)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]

_BACKENDS = ["vllm", "sglang", "trtllm"]


def _dgdr(omit_secret_refs: bool | None) -> DynamoGraphDeploymentRequestSpec:
    if omit_secret_refs is None:
        return DynamoGraphDeploymentRequestSpec()
    return DynamoGraphDeploymentRequestSpec(
        overrides={"omitHuggingFaceTokenSecretRefs": omit_secret_refs}
    )


def _secret_refs(config: dict, component_name: str, container_name: str) -> list[str]:
    component = next(
        component
        for component in config["spec"]["components"]
        if component["name"] == component_name
    )
    container = next(
        container
        for container in component["podTemplate"]["spec"]["containers"]
        if container["name"] == container_name
    )
    return [
        entry["secretRef"]["name"]
        for entry in container.get("envFrom", [])
        if "secretRef" in entry
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("omit_secret_refs", [None, False])
def test_authenticated_requests_keep_required_secret_reference(
    backend: str, mode: str, omit_secret_refs: bool | None
) -> None:
    config = load_dgd_template(backend, mode)
    dgdr = _dgdr(omit_secret_refs)

    apply_unauthenticated_mode(dgdr, config)

    frontend = next(
        component
        for component in config["spec"]["components"]
        if component["type"] == "frontend"
    )
    secret_ref_names = [
        entry.get("secretRef", {}).get("name")
        for container in frontend["podTemplate"]["spec"]["containers"]
        for entry in container.get("envFrom", [])
    ]
    assert "hf-token-secret" in secret_ref_names
    for container in frontend["podTemplate"]["spec"]["containers"]:
        for entry in container.get("envFrom", []):
            if entry.get("secretRef", {}).get("name") == "hf-token-secret":
                assert "optional" not in entry["secretRef"]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_unauthenticated_removes_secret_reference_from_all_containers(
    backend: str, mode: str
) -> None:
    config = load_dgd_template(backend, mode)
    dgdr = _dgdr(omit_secret_refs=True)

    apply_unauthenticated_mode(dgdr, config)

    for component in config["spec"]["components"]:
        containers = (
            component.get("podTemplate", {}).get("spec", {}).get("containers", [])
        )
        for container in containers:
            secret_refs = [
                entry["secretRef"]["name"]
                for entry in container.get("envFrom", [])
                if "secretRef" in entry
            ]
            assert "hf-token-secret" not in secret_refs, (
                f"{component['name']}/{container['name']} still references "
                "hf-token-secret"
            )


def test_unauthenticated_preserves_other_env_from_entries() -> None:
    config = load_dgd_template("vllm", "agg")
    frontend_container = next(
        component
        for component in config["spec"]["components"]
        if component["type"] == "frontend"
    )["podTemplate"]["spec"]["containers"][0]
    frontend_container["envFrom"].append(
        {"configMapRef": {"name": "extra-env", "optional": True}}
    )

    apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    env_from = frontend_container["envFrom"]
    assert {"configMapRef": {"name": "extra-env", "optional": True}} in env_from
    assert all(
        entry.get("secretRef", {}).get("name") != "hf-token-secret"
        for entry in env_from
    )


def test_unauthenticated_strips_mocker_template() -> None:
    config = load_dgd_template("mocker", "disagg")

    apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    for component in config["spec"]["components"]:
        containers = (
            component.get("podTemplate", {}).get("spec", {}).get("containers", [])
        )
        for container in containers:
            assert "hf-token-secret" not in _secret_refs(
                config, component["name"], container["name"]
            )


class _Ops:
    output_dir = "/tmp"


def test_assemble_final_config_applies_unauthenticated_mode() -> None:
    config = load_dgd_template("vllm", "agg")
    dgdr = _dgdr(omit_secret_refs=True)

    assembled = assemble_final_config(
        dgdr,
        _Ops(),
        config,
        resolved_backend="vllm",
    )

    frontend = next(
        component
        for component in assembled["spec"]["components"]
        if component["type"] == "frontend"
    )
    for container in frontend["podTemplate"]["spec"]["containers"]:
        assert "hf-token-secret" not in _secret_refs(
            assembled, frontend["name"], container["name"]
        )


def _frontend(config: dict) -> dict:
    return next(
        component
        for component in config["spec"]["components"]
        if component["type"] == "frontend"
    )


def test_unauthenticated_strips_init_containers() -> None:
    config = load_dgd_template("vllm", "agg")
    pod_spec = _frontend(config)["podTemplate"]["spec"]
    pod_spec["initContainers"] = [
        {
            "name": "model-init",
            "envFrom": [
                {"secretRef": {"name": "hf-token-secret"}},
                {"configMapRef": {"name": "keep-me"}},
            ],
        }
    ]

    apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    init_container = pod_spec["initContainers"][0]
    assert init_container["envFrom"] == [{"configMapRef": {"name": "keep-me"}}]


def test_unauthenticated_strips_env_secret_key_ref() -> None:
    config = load_dgd_template("vllm", "agg")
    container = _frontend(config)["podTemplate"]["spec"]["containers"][0]
    container["env"] = [
        {
            "name": "HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {"name": "hf-token-secret", "key": "HF_TOKEN"}
            },
        },
        {"name": "KEEP_ME", "value": "1"},
    ]

    apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    assert container["env"] == [{"name": "KEEP_ME", "value": "1"}]


def test_finalize_strips_override_reintroduced_reference(monkeypatch) -> None:
    config = load_dgd_template("vllm", "agg")
    dgdr = _dgdr(omit_secret_refs=True)

    def _override_readds_reference(materialized, _override):
        container = _frontend(materialized)["podTemplate"]["spec"]["containers"][0]
        container.setdefault("envFrom", []).append(
            {"secretRef": {"name": "hf-token-secret"}}
        )
        container.setdefault("env", []).append(
            {
                "name": "HF_TOKEN",
                "valueFrom": {
                    "secretKeyRef": {"name": "hf-token-secret", "key": "HF_TOKEN"}
                },
            }
        )
        return materialized

    monkeypatch.setattr(
        dgd_materialization, "apply_dgd_overrides", _override_readds_reference
    )

    final = materialize_dgd(
        config,
        purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
        override={"spec": {}},
    )
    final = finalize_unauthenticated_output(dgdr, final)

    frontend = _frontend(final)
    container = frontend["podTemplate"]["spec"]["containers"][0]
    assert "hf-token-secret" not in _secret_refs(
        final, frontend["name"], container["name"]
    )
    assert all(
        entry.get("valueFrom", {}).get("secretKeyRef", {}).get("name")
        != "hf-token-secret"
        for entry in container.get("env", [])
    )


def test_finalize_leaves_authenticated_output_untouched() -> None:
    config = load_dgd_template("vllm", "agg")

    final = finalize_unauthenticated_output(_dgdr(None), config)

    frontend = _frontend(final)
    container = frontend["podTemplate"]["spec"]["containers"][0]
    assert "hf-token-secret" in _secret_refs(final, frontend["name"], container["name"])


def test_finalize_handles_multi_document_and_empty_output() -> None:
    config = load_dgd_template("vllm", "agg")
    config_map = {"apiVersion": "v1", "kind": "ConfigMap"}

    final = finalize_unauthenticated_output(
        _dgdr(omit_secret_refs=True), [config_map, config]
    )

    assert final[0] == config_map
    frontend = _frontend(final[1])
    container = frontend["podTemplate"]["spec"]["containers"][0]
    assert "hf-token-secret" not in _secret_refs(
        final[1], frontend["name"], container["name"]
    )
    assert finalize_unauthenticated_output(_dgdr(omit_secret_refs=True), None) is None
    assert finalize_unauthenticated_output(_dgdr(omit_secret_refs=True), []) == []


def _frontend_index(config: dict) -> int:
    return next(
        index
        for index, component in enumerate(config["spec"]["components"])
        if component.get("type") == "frontend"
    )


def test_unauthenticated_strips_graph_level_env() -> None:
    config = load_dgd_template("vllm", "agg")
    config["spec"]["env"] = [
        {
            "name": "HF_TOKEN",
            "valueFrom": {
                "secretKeyRef": {"name": "hf-token-secret", "key": "HF_TOKEN"}
            },
        },
        {"name": "KEEP_ME", "value": "1"},
    ]

    apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    assert config["spec"]["env"] == [{"name": "KEEP_ME", "value": "1"}]


def test_unauthenticated_strips_role_pod_templates() -> None:
    config = load_dgd_template("vllm", "agg")
    frontend = _frontend(config)
    frontend["roles"] = [
        {
            "name": "worker",
            "podTemplate": {
                "spec": {
                    "containers": [
                        {
                            "name": "main",
                            "envFrom": [
                                {"secretRef": {"name": "hf-token-secret"}},
                                {"configMapRef": {"name": "keep-me"}},
                            ],
                        }
                    ]
                }
            },
        }
    ]

    apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    role_env_from = frontend["roles"][0]["podTemplate"]["spec"]["containers"][0][
        "envFrom"
    ]
    assert role_env_from == [{"configMapRef": {"name": "keep-me"}}]


def test_unauthenticated_rejects_secret_volume_with_field_path() -> None:
    config = load_dgd_template("vllm", "agg")
    frontend = _frontend(config)
    frontend["podTemplate"]["spec"]["volumes"] = [
        {"name": "credentials", "secret": {"secretName": "hf-token-secret"}},
    ]
    index = _frontend_index(config)

    with pytest.raises(ValueError) as excinfo:
        apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    assert f"spec.components[{index}].podTemplate.spec.volumes[0].secret" in str(
        excinfo.value
    )


def test_unauthenticated_rejects_projected_secret_volume_with_field_path() -> None:
    config = load_dgd_template("vllm", "agg")
    frontend = _frontend(config)
    frontend["podTemplate"]["spec"]["volumes"] = [
        {
            "name": "credentials",
            "projected": {
                "sources": [
                    {"secret": {"name": "hf-token-secret"}},
                    {"configMap": {"name": "keep-config"}},
                ]
            },
        },
    ]
    index = _frontend_index(config)

    with pytest.raises(ValueError) as excinfo:
        apply_unauthenticated_mode(_dgdr(omit_secret_refs=True), config)

    assert (
        f"spec.components[{index}].podTemplate.spec.volumes[0]"
        ".projected.sources[0].secret" in str(excinfo.value)
    )


def test_authenticated_requests_keep_secret_volumes() -> None:
    config = load_dgd_template("vllm", "agg")
    frontend = _frontend(config)
    frontend["podTemplate"]["spec"]["volumes"] = [
        {"name": "credentials", "secret": {"secretName": "hf-token-secret"}},
    ]

    apply_unauthenticated_mode(_dgdr(None), config)

    assert frontend["podTemplate"]["spec"]["volumes"][0]["secret"] == {
        "secretName": "hf-token-secret"
    }
