#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
export LC_ALL=C

# Follow the Kimi release cleanup: remove inherited packaging/debug/desktop
# tools, retaining the compiler, Python headers, CUDA and RDMA/GDR userspace.
# Explicit removals avoid autoremove treating runtime JIT inputs as orphans.
packages=(
    at-spi2-common autoconf automake autopoint autotools-dev bear bsdextrautils
    check cloc dbus-user-session dconf-gsettings-backend dconf-service debhelper
    debugedit dh-autoreconf dh-strip-nondeterminism dkms dwz fakeroot gdb
    gdrdrv-dkms gettext gettext-base git-lfs googletest groff-base gtk-update-icon-cache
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
)
mapfile -t purge < <(
    dpkg-query -W -f='${binary:Package}\t${db:Status-Status}\n' \
        "${packages[@]}" 2>/dev/null \
        | awk '$2 == "installed" {print $1}' || true
)
if [[ ${#purge[@]} -eq 0 ]]; then
    exit 0
fi

# Check the actual architecture's dependency plan before removing anything.
plan="$(apt-get --no-auto-remove --simulate purge "${purge[@]}")"
printf '%s\n' "$plan"
while read -r action package _; do
    if [[ "$action" == Inst || "$action" == Conf ]]; then
        echo "Refusing package installation or upgrade during SGLang cleanup" >&2
        exit 1
    fi
    [[ "$action" == Purg || "$action" == Remv ]] || continue
    case "${package%%:*}" in
        build-essential|gcc*|g++*|cpp*|make|cmake|ninja-build|pkg-config|\
        linux-libc-dev|libc6*|libgcc*|libstdc++*|libgomp*|python3|python3-minimal|\
        python3-dev|python3-venv|python3.[0-9]*|libpython3.[0-9]*|cuda-*|\
        nvidia-*|libnvidia-*|libcublas*|libcuda*|libcudnn*|libcufft*|libcufile*|\
        libcupti*|libcurand*|libcusolver*|libcusparse*|libnccl*|libnv*|\
        libibverbs*|ibverbs-providers|librdmacm*|libnuma*|libgdrapi*|rdma-core|\
        libibumad*|libnl-3-*|libnl-route-3-*|libfabric*|aws-ofi-*|efa-*|libefa*|\
        libdw[0-9]*|libelf[0-9]*)
            echo "Refusing to remove SGLang runtime dependency: $package" >&2
            exit 1
            ;;
    esac
done <<< "$plan"

DEBIAN_FRONTEND=noninteractive apt-get --no-auto-remove purge -y "${purge[@]}"
ldconfig
for tool in cc gcc g++ make cmake nvcc; do
    command -v "$tool" > /dev/null
done
python3 -c 'import pathlib, sysconfig; assert (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file(), "Missing Python headers required by runtime JIT"'
