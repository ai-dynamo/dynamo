# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporary CI evidence for the DGDR guide's offline mocker cache settings."""

import os
import socket
import subprocess

import pytest
import requests

from dynamo.llm import fetch_model
from tests.frontend.conftest import MockerWorkerProcess
from tests.utils.managed_process import DynamoFrontendProcess
from tests.utils.port_utils import allocate_port, deallocate_port

# TODO: remove this file after PR #20914 validates the requested startup check.
pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.parallel,
    pytest.mark.timeout(300),
]

# The review asks for this model. Only metadata is downloaded; no weights or GPU.
MODEL = "Qwen/Qwen3-8B"


@pytest.mark.asyncio
async def test_mocker_starts_with_seeded_hf_home(
    request, tmp_path, monkeypatch, runtime_services_dynamic_ports, dynamo_dynamic_ports
):
    hf_home = tmp_path / "huggingface"
    seed_env = os.environ.copy()
    seed_env.pop("HF_HUB_CACHE", None)
    seed_env.update(HF_HOME=str(hf_home), HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    subprocess.run(
        [
            "hf",
            "download",
            MODEL,
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        env=seed_env,
        check=True,
        timeout=120,
    )
    model_cache = hf_home / "hub" / "models--Qwen--Qwen3-8B"
    revision = (model_cache / "refs" / "main").read_text().strip()
    snapshot = model_cache / "snapshots" / revision
    assert (snapshot / "config.json").is_file()
    assert (snapshot / "tokenizer.json").is_file()

    blocked_port = allocate_port(dynamo_dynamic_ports.system_ports[0])
    request.addfinalizer(lambda: deallocate_port(blocked_port))
    blocked_endpoint = f"http://127.0.0.1:{blocked_port}"
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    for key, value in {
        "HF_HOME": str(hf_home),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "AISIM_DATA_OFFLINE": "1",
        "HF_ENDPOINT": blocked_endpoint,
        "HTTP_PROXY": blocked_endpoint,
        "HTTPS_PROXY": blocked_endpoint,
        "ALL_PROXY": blocked_endpoint,
        "NO_PROXY": f"127.0.0.1,localhost,{socket.gethostbyname(socket.gethostname())}",
    }.items():
        monkeypatch.setenv(key, value)

    assert str(await fetch_model(MODEL, ignore_weights=True)) == str(snapshot)
    ports = dynamo_dynamic_ports
    with (
        DynamoFrontendProcess(
            request,
            frontend_port=ports.frontend_port,
            terminate_all_matching_process_names=False,
        ),
        MockerWorkerProcess(request, MODEL, ports.frontend_port, ports.system_ports[0]),
    ):
        response = requests.post(
            f"http://127.0.0.1:{ports.frontend_port}/v1/completions",
            json={"model": MODEL, "prompt": "Hello", "max_tokens": 2},
            timeout=30,
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"]
