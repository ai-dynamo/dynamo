# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remove inherited Ergo development/desktop packages from the shipped runtime.

The normal license gate remains authoritative. This list removes the packages
rejected by that gate, rather than granting them license exceptions. APT checks
the actual prepared image on each architecture before changing anything.
"""

import argparse
import ctypes
import ctypes.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

# Includes the inherited Nsight CLI and container-side GDR kernel-module source;
# the host supplies its driver. Keep the GDR userspace library and JIT toolchain.
REMOVE_PACKAGES = frozenset(
    """
    at-spi2-common autoconf automake autopoint autotools-dev bear bsdextrautils
    check cloc dbus-user-session dconf-gsettings-backend dconf-service debhelper
    debugedit dh-autoreconf dh-strip-nondeterminism dkms dwz fakeroot gdb
    gdrdrv-dkms gettext gettext-base googletest groff-base gtk-update-icon-cache
    hicolor-icon-theme htop humanity-icon-theme intltool-debian kmod
    libatk-bridge2.0-0t64 libatk1.0-0t64 libatspi2.0-0t64 libavahi-client3
    libavahi-common-data libavahi-common3 libbabeltrace1 libc-ares-dev libcolord2
    libdconf1 libdebhelper-perl libdebuginfod-common libdebuginfod1t64 libdw-dev
    libear libegl1 libelf-dev libevdev2 libfakeroot
    libfile-stripnondeterminism-perl libgd3 libgrpc++-dev libgrpc-dev libgtest-dev
    libgtk-3-0t64 libgtk-3-common libgudev-1.0-0 libheif-plugin-aomdec libheif1
    libinput-bin libinput10 libjsoncpp-dev liblzma-dev libnl-genl-3-200 libnotify4
    libpipeline1 libpython3-dev libqt5core5t64 libqt5dbus5t64 libqt5gui5t64
    libqt5network5t64 libqt5printsupport5t64 libqt5widgets5t64
    libsource-highlight-common libsource-highlight4t64 libsystemd-dev
    libtirpc-common libtirpc3t64 libtool libuchardet0 libunwind-dev libutempter0
    libwxbase3.2-1t64 libwxgtk3.2-1t64 libxcb-icccm4 libxcb-image0 libxcb-keysyms1
    libxcb-render-util0 libxcb-util1 libxcb-xinerama0 libxcb-xinput0 libxcb-xkb1
    libxcomposite1 libxdamage1 libxinerama1 libxkbcommon-x11-0 libxpm4 libxtst6
    lsof m4 man-db nsight-systems-cli nsight-systems-cli-2026.4.1 pahole patchutils
    po-debconf protobuf-compiler-grpc silversearcher-ag tree ubuntu-mono uuid-dev
    wdiff zsh zsh-common
    """.split()
)

# Audited reverse dependencies of the removed desktop/build-only packages.
# Do not autoremove other packages, including manually installed JIT inputs.
DEPENDENT_PACKAGES = frozenset(
    """
    adwaita-icon-theme devscripts gdrcopy gnuplot gnuplot-qt libcups2t64 libczmq-dev
    libgoogle-glog-dev libqt5svg5 libwacom9 pybind11-dev tmux
    """.split()
)
PROTECTED_NAMES = frozenset(
    """
    build-essential make cmake ninja-build pkg-config linux-libc-dev libc6-dev
    libgdrapi libibverbs1 libibverbs-dev ibverbs-providers librdmacm1 librdmacm1t64
    librdmacm-dev libibumad3 rdma-core libnuma1 libnuma-dev libnl-3-200
    libnl-route-3-200 libnl-3-dev libnl-route-3-dev
    libdw1 libdw1t64 libelf1 libelf1t64
    """.split()
)
PROTECTED_PATTERN = re.compile(
    r"^(cuda-|nvidia-|libnvidia-|libfabric|aws-ofi-|efa-|libefa|libcublas|libcuda|libcudnn|libcufft|libcufile|"
    r"libcupti|libcurand|libcusolver|libcusparse|libnccl|libnvjitlink|libnvrtc|"
    r"libgcc|libstdc\+\+|libpython3\.\d+|"
    r"(?:gcc|g\+\+|cpp)(?:-\d+)?$|python3(?:\.\d+)?(?:-minimal|-dev|-venv)?$)"
)


def installed_packages() -> dict[str, tuple[str, bool]]:
    output = subprocess.check_output(
        [
            "dpkg-query",
            "-W",
            "-f=${binary:Package}\t${Version}\t${db:Status-Status}\t${Essential}\n",
        ],
        text=True,
    )
    return {
        name: (version, essential == "yes")
        for name, version, status, essential in (
            line.split("\t") for line in output.splitlines()
        )
        if status == "installed"
    }


def protected_packages(packages: dict[str, tuple[str, bool]]) -> dict[str, str]:
    return {
        name: version
        for name, (version, essential) in packages.items()
        if essential
        or name.split(":")[0] in PROTECTED_NAMES
        or PROTECTED_PATTERN.match(name.split(":")[0])
    }


def validate_plan(
    output: str, targets: set[str], protected: dict[str, str]
) -> set[str]:
    """Reject unexpected dependency changes before APT is allowed to purge."""
    if re.search(r"^(Inst|Conf) ", output, re.MULTILINE):
        raise ValueError("Ergo cleanup must not install or upgrade packages")
    removed = set(re.findall(r"^(?:Remv|Purg) ([^ :]+)", output, re.MULTILINE))
    blocked = removed & {name.split(":")[0] for name in protected}
    if blocked:
        raise ValueError(
            f"Ergo cleanup would remove protected packages: {sorted(blocked)}"
        )
    unexpected = removed - REMOVE_PACKAGES - DEPENDENT_PACKAGES
    if unexpected or targets - removed:
        raise ValueError(
            f"Unreviewed APT cleanup: extra={sorted(unexpected)}, "
            f"missing={sorted(targets - removed)}"
        )
    return removed


def verify_runtime() -> None:
    """Check CPU imports, JIT headers/tools and RDMA/GDR userspace without a GPU."""
    for command in ("c++", "nvcc", "ninja", "cmake"):
        if shutil.which(command) is None:
            raise ValueError(f"Ergo cleanup lost JIT tool: {command}")
        subprocess.run(
            [command, "--version"], check=True, capture_output=True, timeout=30
        )
    python_include = Path(sysconfig.get_path("include"))
    if not (python_include / "Python.h").is_file():
        raise ValueError(f"Active Python headers missing: {python_include}")
    # Import Torch in a fresh CPU-only process; do not import GPU-initializing
    # engine modules or change the image's persistent CUDA/loader environment.
    includes = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json; from torch.utils.cpp_extension import include_paths; "
                "print(json.dumps(include_paths()))",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            text=True,
            timeout=120,
        )
    )
    if not any((Path(root) / "pybind11/pybind11.h").is_file() for root in includes):
        raise ValueError("Torch's JIT pybind11 headers are missing")
    with tempfile.TemporaryDirectory(prefix="ergo-jit-headers-") as directory:
        source = Path(directory) / "headers.cc"
        source.write_text("#include <Python.h>\n#include <pybind11/pybind11.h>\n")
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-fsyntax-only",
                *(f"-I{root}" for root in [str(python_include), *includes]),
                str(source),
            ],
            check=True,
            timeout=60,
        )
    for library in ("gdrapi", "ibverbs", "rdmacm", "numa", "dw", "elf"):
        path = ctypes.util.find_library(library)
        if path is None:
            raise ValueError(f"Ergo cleanup lost runtime library: {library}")
        ctypes.CDLL(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="apply the checked APT plan"
    )
    args = parser.parse_args()
    before = installed_packages()
    targets = {name.split(":")[0] for name in before} & REMOVE_PACKAGES
    protected = protected_packages(before)
    if targets:
        command = ["apt-get", "--no-auto-remove", "purge", *sorted(targets)]
        plan = subprocess.check_output(
            [command[0], "--simulate", *command[1:]],
            env={**os.environ, "LC_ALL": "C"},
            text=True,
        )
        removed = validate_plan(plan, targets, protected)
        print(
            json.dumps({"targets": sorted(targets), "removals": sorted(removed)}),
            flush=True,
        )
        if not args.apply:
            return
        subprocess.run([command[0], "-y", *command[1:]], check=True)
        subprocess.run(["ldconfig"], check=True)
    after = installed_packages()
    remaining = {name.split(":")[0] for name in after} & REMOVE_PACKAGES
    if remaining or protected_packages(after) != protected:
        raise ValueError(
            f"Ergo package cleanup changed protected inputs or left {sorted(remaining)}"
        )
    verify_runtime()
    print("Ergo runtime package cleanup passed; JIT and RDMA/GDR userspace retained")


if __name__ == "__main__":
    main()
