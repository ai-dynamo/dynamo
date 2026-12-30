# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check a Dynamo Slime trainer image without GPUs.

Run it inside the image:

    python3 /opt/dynamo/rl/slime/check_trainer_image.py --expect-ray 2.59.0 --expect-nccl 2.30.7

With the repository's examples/rl/slime directory mounted, --repo-dir also
checks that the image's adapter files match the example sources:

    python3 /opt/dynamo/rl/slime/check_trainer_image.py --repo-dir /src

It prints one JSON report and exits with status 1 if a check fails. It does
not initialize CUDA, so it runs on a CPU-only host or image builder. The
image's Dockerfile runs it at build time.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable

# The adapter files that the image installs next to this script.
ADAPTER_FILES = (
    "dynamo_generate.py",
    "dynamo_weight_sync.py",
    "launch-slime.sh",
    "rayjob-entrypoint.sh",
)
SCRIPTS = ("launch-slime.sh", "rayjob-entrypoint.sh")
# The example passes these to --custom-generate-function-path and
# --custom-update-weight-post-write-path.
FLAG_FUNCTIONS = (
    "dynamo_generate.generate_streaming",
    "dynamo_weight_sync.make_weights_readable",
)
# Files under SLIME_HOME that the example RayJob and prepare Job use.
SLIME_FILES = (
    "train.py",
    "tools/convert_hf_to_torch_dist.py",
    "scripts/models/qwen3-0.6B.sh",
)
# Reported for diagnosis only. Missing distributions are left out.
REPORTED_DISTRIBUTIONS = (
    "ray",
    "torch",
    "nvidia-nccl-cu13",
    "safetensors",
    "sglang",
    "transformers",
    "megatron-core",
    "slime",
)

# Resolves each flag value the way Slime's load_function does: import the
# module part, then look up the attribute.
_RESOLVE_FLAGS = """
import importlib, json, sys
found = {}
for path in sys.argv[1:]:
    module_name, _, attr = path.rpartition(".")
    module = importlib.import_module(module_name)
    if not callable(getattr(module, attr)):
        raise TypeError(path + " is not callable")
    found[path] = module.__file__
print(json.dumps(found))
"""


def _run(command: list[str], timeout: int = 120, **kwargs) -> str:
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, **kwargs
    )
    if result.returncode != 0:
        output = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{command[0]} exited with {result.returncode}: {output}")
    return result.stdout.strip()


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def check_files(adapter_dir: Path) -> str:
    missing = [name for name in ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing from {adapter_dir}: {', '.join(missing)}")
    for name in SCRIPTS:
        _run(["bash", "-n", str(adapter_dir / name)])
    return str(adapter_dir)


def check_modes(adapter_dir: Path, parents: Iterable[Path]) -> str:
    """Check that processes other than root can use the adapter.

    The image build runs this script as root, which file modes do not stop. A
    process that runs as another user, or as root without CAP_DAC_OVERRIDE,
    needs to search every directory in parents, list and search adapter_dir,
    read the Python files, and read and run the scripts.
    """
    required = {parent: 0o001 for parent in parents}
    required[adapter_dir] = 0o005
    for name in ADAPTER_FILES:
        required[adapter_dir / name] = 0o005 if name in SCRIPTS else 0o004
    wrong = []
    for path, bits in required.items():
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & bits != bits:
            wrong.append(f"{path} ({mode:04o})")
    if wrong:
        raise PermissionError(f"other users cannot use {', '.join(wrong)}")
    return f"other users can use the {len(required)} paths"


def check_flag_functions(adapter_dir: Path) -> dict[str, str]:
    """Resolve the hook flags in a fresh interpreter without PYTHONPATH.

    A Ray job runtime environment can replace PYTHONPATH, so the adapter must
    import through the .pth file in the interpreter's site-packages.
    """
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    output = _run(
        [sys.executable, "-c", _RESOLVE_FLAGS, *FLAG_FUNCTIONS], env=env, cwd="/"
    )
    found = json.loads(output)
    elsewhere = {
        flag: path
        for flag, path in found.items()
        if Path(path).resolve().parent != adapter_dir.resolve()
    }
    if elsewhere:
        raise RuntimeError(f"resolved outside {adapter_dir}: {elsewhere}")
    return found


def check_slime_layout() -> str:
    slime_home = os.environ.get("SLIME_HOME")
    if not slime_home:
        raise RuntimeError("SLIME_HOME is not set")
    missing = [name for name in SLIME_FILES if not (Path(slime_home) / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing from {slime_home}: {', '.join(missing)}")
    # dynamo_generate imports Slime's streaming generator on its first call.
    # Look for the file instead of importing it, so the check stays GPU-free.
    spec = importlib.util.find_spec("slime")
    locations = list(spec.submodule_search_locations or []) if spec else []
    if not any(
        (Path(location) / "rollout" / "sglang_streaming_rollout.py").is_file()
        for location in locations
    ):
        raise FileNotFoundError(
            "slime.rollout.sglang_streaming_rollout is missing; "
            "Slime needs THUDM/slime#2272"
        )
    for entry in filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)):
        if not Path(entry).is_dir():
            raise FileNotFoundError(f"PYTHONPATH entry {entry} is not a directory")
    return slime_home


def check_weight_hook(adapter_dir: Path) -> str:
    # torch is imported only by the checks that need it: the repository's unit
    # tests load this module where torch is not installed.
    import torch
    from safetensors.torch import save_file

    hook = _load_module(adapter_dir / "dynamo_weight_sync.py").make_weights_readable
    with tempfile.TemporaryDirectory() as tmp:
        version_dir = Path(tmp) / "weight_v000001"
        nested = version_dir / "nested"
        nested.mkdir(parents=True)
        # Write the shard the way Slime does, through safetensors.
        shard = version_dir / "model-00001-of-00001.safetensors"
        save_file({"weight": torch.zeros(2)}, str(shard))
        written = stat.S_IMODE(shard.stat().st_mode)
        nested.chmod(0o700)
        version_dir.chmod(0o700)
        hook(argparse.Namespace(), str(version_dir), [])
        modes = {
            path.name: stat.S_IMODE(path.stat().st_mode)
            for path in (version_dir, nested, shard)
        }
    expected = {version_dir.name: 0o755, nested.name: 0o755, shard.name: 0o644}
    if modes != expected:
        found = {name: f"{mode:04o}" for name, mode in modes.items()}
        raise RuntimeError(f"the hook left these modes: {found}")
    return f"safetensors wrote the shard with mode {written:04o}; the hook made it 0644"


def check_tools() -> str:
    # rayjob-entrypoint.sh polls with curl and expands arrays that can be empty
    # under `set -u`, which needs bash 4.4 or newer.
    curl = shutil.which("curl")
    if curl is None:
        raise FileNotFoundError("curl is not on PATH")
    bash = _run(["bash", "-c", 'echo "${BASH_VERSINFO[0]}.${BASH_VERSINFO[1]}"'])
    if _version_tuple(bash) < (4, 4):
        raise RuntimeError(f"bash {bash} is older than 4.4")
    return f"curl {curl}, bash {bash}"


def check_kuberay() -> str:
    """Check what KubeRay needs from a Ray container image.

    KubeRay runs the container command with /bin/bash and starts Ray with the
    ray CLI from PATH. Job submission and the Ray health checks use the Ray
    dashboard, which needs the ray[default] extra, and KubeRay probes Ray
    versions before 2.53 with wget. Ray keeps its session files in /tmp/ray.
    """
    if not os.access("/bin/bash", os.X_OK):
        raise FileNotFoundError("/bin/bash is missing")
    ray = shutil.which("ray")
    if ray is None:
        raise FileNotFoundError("the ray CLI is not on PATH")
    try:
        importlib.import_module("ray.dashboard.optional_deps")
    except ImportError as error:
        raise RuntimeError(f"the Ray dashboard needs ray[default]: {error}") from error
    ray_version = importlib.metadata.version("ray")
    if _version_tuple(ray_version) < (2, 53) and shutil.which("wget") is None:
        raise FileNotFoundError(f"KubeRay probes Ray {ray_version} with wget")
    tmp_mode = stat.S_IMODE(os.stat("/tmp").st_mode)
    if tmp_mode & 0o003 != 0o003:
        raise PermissionError(f"/tmp has mode {tmp_mode:04o}; Ray writes /tmp/ray")
    return f"/bin/bash, ray CLI {ray}, ray[default], /tmp {tmp_mode:04o}"


def nccl_version_string(code: int) -> str:
    """Decode an ncclGetVersion() result, for example 23007 as 2.30.7."""
    major, rest = divmod(code, 10000) if code >= 10000 else divmod(code, 1000)
    return f"{major}.{rest // 100}.{rest % 100}"


def mapped_library(prefix: str, maps: str = "/proc/self/maps") -> str | None:
    """Return the path of the first mapped library whose name starts with prefix."""
    with open(maps) as lines:
        for line in lines:
            # address perms offset device inode path
            fields = line.split(maxsplit=5)
            if len(fields) == 6:
                path = fields[5].strip()
                if os.path.basename(path).startswith(prefix):
                    return path
    return None


def loaded_nccl() -> tuple[str, str]:
    """Return the path and version of the NCCL library that torch loads.

    torch.cuda.nccl.version() reports the NCCL version torch was compiled
    against, not the library it loads, so ask the loaded library instead.
    """
    # Imported for its side effect of loading libnccl, and only here, as in
    # check_weight_hook.
    importlib.import_module("torch")
    path = mapped_library("libnccl.so")
    if path is None:
        # torch has not mapped NCCL yet. Load it by name, which resolves through
        # LD_LIBRARY_PATH the same way the trainer processes do.
        ctypes.CDLL("libnccl.so.2")
        path = mapped_library("libnccl.so")
    if path is None:
        raise RuntimeError("no libnccl.so is loaded")
    code = ctypes.c_int()
    if ctypes.CDLL(path).ncclGetVersion(ctypes.byref(code)) != 0:
        raise RuntimeError(f"ncclGetVersion failed for {path}")
    return path, nccl_version_string(code.value)


def check_drift(adapter_dir: Path, repo_dir: Path) -> str:
    pairs = {name: (adapter_dir / name, repo_dir / name) for name in ADAPTER_FILES}
    this_file = Path(__file__).resolve()
    pairs[this_file.name] = (this_file, repo_dir / "container" / this_file.name)
    changed = [
        name
        for name, (installed, source) in pairs.items()
        if _sha256(installed) != _sha256(source)
    ]
    if changed:
        raise RuntimeError(f"differ from {repo_dir}: {', '.join(changed)}")
    return f"{len(pairs)} files match {repo_dir}"


def collect_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in REPORTED_DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="directory with the installed adapter files (default: this script's)",
    )
    parser.add_argument("--expect-ray", help="fail unless Ray has this version")
    parser.add_argument(
        "--expect-nccl", help="fail unless the loaded NCCL library has this version"
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        help="examples/rl/slime checkout to compare the adapter files against",
    )
    options = parser.parse_args()
    adapter_dir = options.adapter_dir.resolve()
    versions = collect_versions()

    def expect_ray() -> str:
        found = versions.get("ray", "not installed")
        if found != options.expect_ray:
            raise RuntimeError(f"found Ray {found}, expected {options.expect_ray}")
        return found

    def expect_nccl() -> str:
        path, found = loaded_nccl()
        versions["nccl.loaded"] = f"{found} ({path})"
        if found != options.expect_nccl:
            raise RuntimeError(f"found NCCL {found}, expected {options.expect_nccl}")
        return found

    checks: list[tuple[str, Callable[[], object]]] = [
        ("files", lambda: check_files(adapter_dir)),
        ("modes", lambda: check_modes(adapter_dir, adapter_dir.parents)),
        ("flag_functions", lambda: check_flag_functions(adapter_dir)),
        ("slime_layout", check_slime_layout),
        ("weight_hook", lambda: check_weight_hook(adapter_dir)),
        ("tools", check_tools),
        ("kuberay", check_kuberay),
    ]
    if options.expect_ray:
        checks.append(("ray_version", expect_ray))
    if options.expect_nccl:
        checks.append(("nccl_version", expect_nccl))
    if options.repo_dir:
        checks.append(("drift", lambda: check_drift(adapter_dir, options.repo_dir)))

    results = []
    for name, check in checks:
        try:
            results.append({"check": name, "ok": True, "detail": check()})
        except Exception as error:
            # Record the failure and keep going, so that one run reports every
            # failed check. Any failure still makes the script exit with 1.
            detail = f"{type(error).__name__}: {error}"
            results.append({"check": name, "ok": False, "detail": detail})

    ok = all(result["ok"] for result in results)
    print(json.dumps({"ok": ok, "versions": versions, "checks": results}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
