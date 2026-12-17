# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.planner,
]

try:
    from dynamo.profiler.utils.config import update_image
    from dynamo.profiler.utils.dgd_generation import (
        add_planner_to_config,
        apply_runtime_version_override,
        assemble_final_config,
    )
    from dynamo.profiler.utils.dgdr_v1beta1_types import (
        DynamoGraphDeploymentRequestSpec,
        HardwareSpec,
        SLASpec,
        WorkloadSpec,
    )
    from dynamo.profiler.utils.profile_common import (
        ProfilerOperationalConfig,
        derive_backend_image,
        derive_planner_image,
    )
except ImportError as e:
    pytest.skip(f"Skip (missing dependency): {e}", allow_module_level=True)


def _make_dgdr(
    image: str, runtime_version_override: str | None = None
) -> DynamoGraphDeploymentRequestSpec:
    return DynamoGraphDeploymentRequestSpec(
        model="Qwen/Qwen3-32B",
        backend="trtllm",
        image=image,
        runtimeVersionOverride=runtime_version_override,
        hardware=HardwareSpec(gpuSku="h200_sxm", totalGpus=8, numGpusPerNode=8),
        workload=WorkloadSpec(isl=4000, osl=1000),
        sla=SLASpec(ttft=2000.0, itl=50.0),
    )


def _base_dgd_config(image: str) -> dict:
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "test-dgd"},
        "spec": {
            "components": [
                {
                    "name": "Frontend",
                    "type": "frontend",
                    "replicas": 1,
                    "podTemplate": {
                        "spec": {
                            "containers": [
                                {"name": "main", "image": image, "args": ["serve"]}
                            ]
                        }
                    },
                }
            ]
        },
    }


def _component_map(config: dict) -> dict[str, dict]:
    return {component["name"]: component for component in config["spec"]["components"]}


def _main_container(component: dict) -> dict:
    return component["podTemplate"]["spec"]["containers"][0]


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.2.3",
            "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3",
        ),
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.2.3@sha256:deadbeef",
            "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3",
        ),
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3@sha256:deadbeef",
            "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3@sha256:deadbeef",
        ),
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-frontend",
            "nvcr.io/nvidia/ai-dynamo/dynamo-planner",
        ),
        (
            "dynamo-frontend",
            "dynamo-planner",
        ),
        (
            "localhost:5000/dynamo-frontend",
            "localhost:5000/dynamo-planner",
        ),
        (
            "localhost:5000/dynamo-frontend:1.2.3@sha256:deadbeef",
            "localhost:5000/dynamo-planner:1.2.3",
        ),
    ],
)
def test_derive_planner_image_uses_the_shared_release_tag(
    image: str, expected: str
) -> None:
    assert derive_planner_image(image) == expected


@pytest.mark.parametrize(
    ("image", "backend", "expected"),
    [
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.2.3",
            "vllm",
            "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.2.3",
        ),
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.2.3@sha256:deadbeef",
            "trtllm",
            "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.2.3",
        ),
        (
            "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.2.3@sha256:deadbeef",
            "sglang",
            "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.2.3@sha256:deadbeef",
        ),
        (
            "nvcr.io/nvidia/ai-dynamo/dynamo-frontend",
            "vllm",
            "nvcr.io/nvidia/ai-dynamo/vllm-runtime",
        ),
        (
            "dynamo-frontend",
            "vllm",
            "vllm-runtime",
        ),
        (
            "localhost:5000/dynamo-frontend",
            "vllm",
            "localhost:5000/vllm-runtime",
        ),
        (
            "localhost:5000/dynamo-frontend:1.2.3@sha256:deadbeef",
            "vllm",
            "localhost:5000/vllm-runtime:1.2.3",
        ),
    ],
)
def test_derive_backend_image_uses_the_shared_release_tag(
    image: str, backend: str, expected: str
) -> None:
    assert derive_backend_image(image, backend) == expected


@pytest.mark.parametrize(
    "target",
    ["planner", "backend"],
)
@pytest.mark.parametrize(
    "image",
    [
        "nvcr.io/nvidia/ai-dynamo/dynamo-frontend@sha256:deadbeef",
        "localhost:5000/dynamo-frontend@sha256:deadbeef",
        "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:",
        "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:@sha256:deadbeef",
    ],
)
def test_sibling_image_derivation_rejects_digest_only_and_empty_tag_references(
    target: str, image: str
) -> None:
    with pytest.raises(ValueError, match="shared release tag"):
        if target == "planner":
            derive_planner_image(image)
        else:
            derive_backend_image(image, "vllm")


def test_add_planner_to_config_uses_planner_image_and_entrypoint():
    image = "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.2.3"
    dgdr = _make_dgdr(image)
    config = _base_dgd_config(image)

    add_planner_to_config(dgdr, config)

    planner = _component_map(config)["Planner"]
    container = _main_container(planner)
    assert container["image"] == "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3"
    assert container["command"] == ["python3", "-m", "dynamo.planner"]
    assert "scalingAdapter" not in planner


def test_injected_planner_reads_the_optional_hf_token_secret():
    """AISim in the planner can download data from Hugging Face."""
    image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3"
    dgdr = _make_dgdr(image)
    config = _base_dgd_config(image)
    add_planner_to_config(dgdr, config)

    result = assemble_final_config(dgdr, ProfilerOperationalConfig(), config)

    planner = _main_container(_component_map(result)["Planner"])
    assert planner["envFrom"] == [
        {"secretRef": {"name": "hf-token-secret", "optional": True}}
    ]


def test_assemble_final_config_applies_runtime_version_override():
    image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:custom"
    dgdr = _make_dgdr(image, runtime_version_override="1.2.3")
    config = _base_dgd_config(image)

    result = assemble_final_config(dgdr, ProfilerOperationalConfig(), config)

    assert _component_map(result)["Frontend"]["runtimeVersionOverride"] == "1.2.3"


def test_runtime_version_override_applies_to_injected_planner():
    image = "nvcr.io/nvidia/ai-dynamo/dynamo-planner:custom"
    dgdr = _make_dgdr(image, runtime_version_override="1.2.3")
    config = _base_dgd_config(image)
    add_planner_to_config(dgdr, config)

    apply_runtime_version_override(dgdr, config)

    assert {
        component["name"]: component["runtimeVersionOverride"]
        for component in config["spec"]["components"]
    } == {"Frontend": "1.2.3", "Planner": "1.2.3"}


def test_update_image_does_not_overwrite_planner_component_image():
    profiler_image = "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.2.3"
    worker_image = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.2.3"
    dgdr = _make_dgdr(profiler_image)
    config = _base_dgd_config(profiler_image)

    add_planner_to_config(dgdr, config)

    updated = update_image(config, worker_image)

    components = _component_map(updated)
    assert _main_container(components["Frontend"])["image"] == worker_image
    assert (
        _main_container(components["Planner"])["image"]
        == "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.2.3"
    )


def test_update_image_skips_component_without_main_container():
    config = _base_dgd_config("example/frontend:old")
    config["spec"]["components"].append(
        {
            "name": "PartialWorker",
            "type": "worker",
            "podTemplate": {"spec": {"containers": []}},
        }
    )

    updated = update_image(config, "example/worker:new")

    components = _component_map(updated)
    assert _main_container(components["Frontend"])["image"] == "example/worker:new"
    assert components["PartialWorker"]["podTemplate"]["spec"]["containers"] == []
