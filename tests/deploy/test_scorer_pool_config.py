# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [
    pytest.mark.sglang,
    pytest.mark.framework_agnostic,
    pytest.mark.core,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

RENDERER = (
    Path(__file__).resolve().parents[2]
    / "examples/backends/sglang/deploy/render_scorer_pool.py"
)
IPV4_OWNER = "489c8830ffcaf9b267f8e8036966e212"
IPV6_OWNER = "b728347217963954a1120776cfb2f56d"


def render(tmp_path, entries, model="my-model"):
    path = tmp_path / "scorers.yaml"
    path.write_text(yaml.safe_dump({"scorers": entries}))
    return subprocess.run(
        [sys.executable, str(RENDERER), "--model", model, str(path)],
        capture_output=True,
        text=True,
    )


def test_worker_and_frontend_get_matching_owners(tmp_path):
    model = "team's/model-$(printf expanded)"
    entries = [
        {"score_http": "10.0.0.7:8001", "feature_endpoint": "tcp://10.0.0.7:5557"},
        {
            "score_http": "[fd00:0:0:0:0:0:0:9]:8001",
            "feature_endpoint": "tcp://10.0.0.9:6000",
        },
    ]
    result = render(tmp_path, entries, model)
    assert result.returncode == 0, result.stderr
    fragment = tmp_path / "pool.env"
    fragment.write_text(result.stdout)
    shell = subprocess.run(
        [
            "sh",
            "-ec",
            '. "$1"; printenv DYN_SGLANG_SCORER_POOLS DYN_MONITOR_SCORES_ENDPOINTS; '
            'printf "%s\n" "$SGLANG_SCORER_OWNERS"',
            "sh",
            str(fragment),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pools, origins, features = map(json.loads, shell.stdout.splitlines())
    assert set(pools) == {model}
    assert sorted(pools[model]) == sorted([IPV4_OWNER, IPV6_OWNER])
    assert origins == {
        IPV4_OWNER: "http://10.0.0.7:8001",
        IPV6_OWNER: "http://[fd00::9]:8001",
    }
    assert features == {
        "10.0.0.7:8001": "tcp://10.0.0.7:5557",
        "[fd00::9]:8001": "tcp://10.0.0.9:6000",
    }


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [("[fd00::9]:8001", "ipc:///a"), ("[fd00:0:0:0:0:0:0:9]:8001", "ipc:///b")],
        [("10.0.0.7:8001", "ipc:///a"), ("10.0.0.8:8001", "ipc:///a")],
        [("0.0.0.0:8001", "ipc:///a")],
        [("scorer-a:8001", "ipc:///a")],
        [("10.0.0.7:65536", "ipc:///a")],
        [("10.0.0.7:8001", "http://scorer-a:5557")],
    ],
    ids=[
        "empty",
        "duplicate-http",
        "duplicate-features",
        "wildcard",
        "hostname",
        "port",
        "feature-scheme",
    ],
)
def test_invalid_pool_emits_no_config(tmp_path, pairs):
    result = render(
        tmp_path,
        [{"score_http": http, "feature_endpoint": feature} for http, feature in pairs],
    )
    assert result.returncode != 0
    assert result.stderr
    assert not result.stdout
