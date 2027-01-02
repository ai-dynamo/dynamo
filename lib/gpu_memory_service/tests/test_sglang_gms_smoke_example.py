# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only startup-order test for examples/sglang_gms_smoke.py."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
]

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sglang_gms_smoke.py"


def _fake_module(monkeypatch, name, **attrs):
    module = ModuleType(name)
    for attr, value in attrs.items():
        setattr(module, attr, value)
    monkeypatch.setitem(sys.modules, name, module)


def test_loader_is_declared_after_resolution(monkeypatch):
    events = []

    def declare(server_args, source, **fields):
        events.append(("declare", source))
        server_args.fields.update(fields)

    class ServerArgs:
        def __init__(self, **fields):
            self.fields = dict(fields)

        def resolve_once(self):
            assert self.fields["enable_memory_saver"]
            events.append("resolve")
            # SGLang infers this loader for an object storage model URI.
            declare(self, "sglang.model_path", load_format="runai_streamer")

    def setup_gms(server_args):
        events.append("setup_gms")
        server_args.fields["enable_memory_saver"] = True
        return "GMSModelLoader"

    def engine(server_args):
        events.append(("engine", server_args.fields["load_format"]))
        raise RuntimeError("stop at engine")

    _fake_module(monkeypatch, "sglang", Engine=engine)
    _fake_module(
        monkeypatch,
        "sglang.srt.plugins",
        load_plugins=lambda: events.append("plugins"),
    )
    _fake_module(monkeypatch, "sglang.srt.server_args", ServerArgs=ServerArgs)
    _fake_module(
        monkeypatch, "sglang.srt.arg_groups.overrides", declare_resolution=declare
    )
    _fake_module(
        monkeypatch, "gpu_memory_service.integrations.sglang", setup_gms=setup_gms
    )

    spec = importlib.util.spec_from_file_location("sglang_gms_smoke", EXAMPLE)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    with pytest.raises(RuntimeError, match="stop at engine"):
        smoke.main(["--model-path", "s3://bucket/model", "--read-only"])

    assert events == [
        ("declare", "gms.smoke"),
        "setup_gms",
        "plugins",
        "resolve",
        ("declare", "sglang.model_path"),
        ("declare", "gms.smoke.loader"),
        ("engine", "GMSModelLoader"),
    ]
