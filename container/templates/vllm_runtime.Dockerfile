{#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#}
# === BEGIN templates/vllm_runtime.Dockerfile ===
##################################
########## Runtime Image #########
##################################

{% if platform == "multi" %}
FROM --platform=linux/amd64 ${RUNTIME_IMAGE}:${RUNTIME_IMAGE_TAG} AS vllm_runtime_amd64
FROM --platform=linux/arm64 ${RUNTIME_IMAGE}:${RUNTIME_IMAGE_TAG} AS vllm_runtime_arm64
FROM vllm_runtime_${TARGETARCH} AS pre_runtime
{% else %}
FROM ${RUNTIME_IMAGE}:${RUNTIME_IMAGE_TAG} AS pre_runtime
{% endif %}
{% if variant == "enterprise" %}
# The NIM base image ends as its non-root `nim` user.
USER root
# The NIM base removes some packages but keeps their conffiles (dpkg state rc).
# Purge them so compliance does not attribute packages that no longer ship.
RUN dpkg -l | awk '/^rc/ {print $2}' | xargs -r dpkg --purge
# Dynamo resets the NIM entrypoint and never starts the NIM nginx proxy.
RUN rm -rf /opt/nim/.local/nginx
{% endif %}

{% set has_transformers_pin = context.vllm[device_key].transformers_version is defined -%}
ARG PYTHON_VERSION
ARG ENABLE_GPU_MEMORY_SERVICE
ARG VLLM_OMNI_REF
{% if has_transformers_pin -%}
ARG TRANSFORMERS_VERSION
ARG TOKENIZERS_VERSION
{% endif -%}
{% if device == "cuda" %}
ARG CUDA_MAJOR
{% else %}
ARG NIXL_REF
{% endif %}
ARG MODELEXPRESS_VERSION

WORKDIR /workspace

ENV DYNAMO_HOME=/opt/dynamo
ENV HOME=/home/dynamo
{% if device != "cuda" %}
ENV PATH=/usr/local/ucx/bin:/usr/local/bin/etcd:${PATH}
{% else %}
ENV PATH=/usr/local/bin/etcd:${PATH}
{% endif %}

{% if device != "cuda" %}
ARG SITE_PACKAGES=/usr/local/lib/python${PYTHON_VERSION}/dist-packages
{% if device == "xpu" %}
ENV TORCH_LIB_DIR=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/torch/lib
ENV NIXL_PREFIX=/opt/intel/intel_nixl
ENV NIXL_LIB_DIR=${NIXL_PREFIX}/lib/x86_64-linux-gnu
# vLLM 0.27.1's XPU image installs the oneAPI runtime and SYCL headers in
# /opt/venv through the intel-sycl-rt wheel. Do not set ONEAPI_ROOT to the
# removed /opt/intel/oneapi tree: Triton gives that variable priority over its
# wheel-metadata fallback and would search a nonexistent compiler include path.
{% elif device == "cpu" %}
ENV TORCH_LIB_DIR=${SITE_PACKAGES}/torch/lib
ENV NIXL_PREFIX=/opt/nvidia/nvda_nixl
ENV NIXL_LIB_DIR=${NIXL_PREFIX}/lib/x86_64-linux-gnu
{% elif device == "rocm" %}
ENV TORCH_LIB_DIR=${SITE_PACKAGES}/torch/lib
ENV NIXL_PREFIX=/opt/amd/amd_nixl
ENV NIXL_LIB_DIR=${NIXL_PREFIX}/lib/x86_64-linux-gnu
{% endif %}
ENV NIXL_PLUGIN_DIR=${NIXL_LIB_DIR}/plugins
ENV LD_LIBRARY_PATH=${NIXL_LIB_DIR}:${NIXL_PLUGIN_DIR}:/usr/local/ucx/lib:/usr/local/ucx/lib/ucx:${TORCH_LIB_DIR}:${LD_LIBRARY_PATH:-}
{# The ROCm vllm-openai-rocm base uses the system interpreter; it has no
   /opt/venv. XPU/CPU bases carry a venv there. #}
{% if device != "rocm" %}
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
{% endif %}
{% else %}
# Register the upstream nixl-cu${CUDA_MAJOR} wheel's libraries with the loader
# and expose them at a stable prefix, so non-Python consumers (Rust nixl-sys)
# use the same NIXL copy that Python imports.
ENV NIXL_PREFIX=/opt/dynamo/nixl \
    NIXL_LIB_DIR=/opt/dynamo/nixl \
    NIXL_PLUGIN_DIR=/opt/dynamo/nixl/plugins
RUN --mount=type=bind,source=./container/deps/register_nixl_libs.py,target=/tmp/register_nixl_libs.py,readonly \
    python3 /tmp/register_nixl_libs.py --cuda-major "${CUDA_MAJOR}" --link "${NIXL_PREFIX}"
ENV LD_LIBRARY_PATH=${NIXL_LIB_DIR}:${NIXL_PLUGIN_DIR}:${LD_LIBRARY_PATH:-}
{% endif %}

# Install NATS and ETCD
COPY --from=dynamo_base /usr/bin/nats-server /usr/bin/nats-server
COPY --from=dynamo_base /usr/local/bin/etcd/ /usr/local/bin/etcd/
COPY --from=dynamo_base /opt/uv/bin/uv /opt/uv/bin/uvx /opt/uv/bin/
ENV PATH=/opt/uv/bin:${PATH}

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    {% include "templates/verify_ca_certificates.Dockerfile" %}

ENV GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/etc/ssl/certs/ca-certificates.crt

{% if device == "cuda" %}
# Bring base-image OS packages up to the current patch releases published in
# the distro archives. --only-upgrade skips anything not already installed, so
# no new packages are added; versions are left unpinned so a cache-busted
# rebuild picks up the newest patch level (BuildKit reuses this layer otherwise).
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --only-upgrade \
        apt \
        apt-utils \
        dbus \
        dbus-bin \
        dbus-daemon \
        dbus-session-bus-common \
        dbus-system-bus-common \
        dirmngr \
        gnupg \
        gnupg-utils \
        gnupg2 \
        gpg \
        gpg-agent \
        gpgconf \
        gpgsm \
        gpgv \
        keyboxd \
        libapt-pkg6.0t64 \
        libbrotli1 \
        libc-bin \
        libc-dev-bin \
        libc6 \
        libc6-dev \
        libdbus-1-3 \
        libglib2.0-0t64 \
        libgnutls30t64 \
        libperl5.38t64 \
        libssl3t64 \
        locales \
        openssh-client \
        openssh-server \
        openssh-sftp-server \
        openssl \
        perl \
        perl-base \
        perl-modules-5.38 \
        zlib1g \
        zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*
{% endif %}

# Create dynamo user with group 0 for OpenShift compatibility.
{%- if variant == "enterprise" %}
# The base image already occupies UID 1000 with its own service account, so take
# the entry over by renaming it rather than deleting it. `userdel -r` would
# remove a home directory the base image's runtime may still need, and a plain
# `userdel` would strand every file that account owns at an unallocated UID.
# Renaming keeps those files owned by the same UID, which is now `dynamo`. `-d`
# without `-m` repoints HOME without moving the old directory, so the base
# image's own assets stay in place.
#
# The occupant is resolved via getent rather than hardcoded by name: the account
# name has changed across base image releases, and a stale literal would
# silently skip the rename and fail the assertion below.
RUN occupant="$(getent passwd 1000 | cut -d: -f1 || true)" \
    && if [ -z "${occupant}" ]; then \
        useradd -u 1000 -m -s /bin/bash -g 0 dynamo; \
    elif [ "${occupant}" != "dynamo" ]; then \
        usermod -l dynamo -d /home/dynamo -s /bin/bash -g 0 "${occupant}"; \
    fi \
    && [ "$(id -u dynamo)" -eq 1000 ] \
{%- else %}
# Pin -u 1000 explicitly: the vllm/vllm-openai >=0.22 image ships a `vllm` user at
# UID 2000, so after freeing 1000 (ubuntu) useradd would otherwise auto-assign the
# next-highest UID (2001) and fail the `id -u dynamo` == 1000 assertion below.
RUN userdel -r ubuntu > /dev/null 2>&1 || true \
    && useradd -u 1000 -m -s /bin/bash -g 0 dynamo \
    && [ `id -u dynamo` -eq 1000 ] \
{%- endif %}
    && mkdir -p /home/dynamo/.cache/vllm /opt/dynamo \
    && ln -sf /usr/bin/python3 /usr/local/bin/python \
    && chown dynamo:0 /home/dynamo /home/dynamo/.cache /home/dynamo/.cache/vllm /opt/dynamo /workspace \
    # Arbitrary OpenShift UIDs need to create the vLLM and Triton caches under $HOME.
    && chmod g+rwx /home/dynamo /home/dynamo/.cache /home/dynamo/.cache/vllm \
    && mkdir -p /etc/profile.d \
    && echo 'umask 002' > /etc/profile.d/00-umask.sh

# FlashInfer creates package-local cubin symlinks at runtime. Grant group 0
# write access so arbitrary OpenShift UIDs can initialize the cubin cache.
RUN SITE_PACKAGES="$(python3 -c 'import site; print(site.getsitepackages()[0])')" && \
    CUBINS_DIR="$SITE_PACKAGES/flashinfer_cubin/cubins" && \
    if [ -d "$CUBINS_DIR" ]; then \
        find "$CUBINS_DIR" -type d -exec chmod g+rwx {} + ; \
    fi

{% if device != "cuda" %}
# Copy UCX and NIXL from nixl_builder for CPU/XPU/ROCm devices
# (CUDA devices use NIXL from upstream vLLM wheels)
COPY --from=nixl_builder /usr/local/ucx /usr/local/ucx
COPY --chown=dynamo:0 --from=nixl_builder ${NIXL_PREFIX} ${NIXL_PREFIX}
{% if device == "xpu" %}
# XPU NIXL uses lib/x86_64-linux-gnu; copy to NIXL_LIB_DIR to ensure lib dir is populated
COPY --chown=dynamo:0 --from=nixl_builder /opt/intel/intel_nixl/lib/x86_64-linux-gnu/. ${NIXL_LIB_DIR}/
{% elif device == "rocm" %}
# ROCm NIXL uses lib/x86_64-linux-gnu; copy to NIXL_LIB_DIR to ensure lib dir is populated
COPY --chown=dynamo:0 --from=nixl_builder /opt/amd/amd_nixl/lib/x86_64-linux-gnu/. ${NIXL_LIB_DIR}/
{% endif %}
# Copy NIXL Python wheels
COPY --chown=dynamo:0 --from=nixl_builder /opt/dynamo/dist/nixl/ /opt/dynamo/wheelhouse/nixl/
{% if device != "rocm" %}
COPY --chown=dynamo:0 --from=nixl_builder /workspace/nixl/build/src/bindings/python/nixl-meta/nixl-*.whl /opt/dynamo/wheelhouse/nixl/
{% endif %}

# Install RDMA libraries required for UCX to find RDMA devices
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libibverbs1 \
        rdma-core \
        ibverbs-utils \
        libibumad3 \
        libnuma1 \
        librdmacm1 \
        ibverbs-providers && \
    rm -rf /var/lib/apt/lists/*
{% endif %}

{% if device == "xpu" %}
ADD --checksum=sha256:f60e802b6f41350393e34b24793db888a8be514054769bd17e7a6e9c0c058b87 \
    https://github.com/intel/xpumanager/releases/download/v1.3.6/xpu-smi_1.3.6_20260206.143628.1004f6cb.u24.04_amd64.deb \
    /tmp/xpu-smi.deb

# Install xpu-smi in the runtime stage so dev/local-dev inherit it, without
# explicitly changing the Intel compute runtime stack.
RUN apt-get update && \
    if command -v xpu-smi >/dev/null 2>&1; then \
        echo "xpu-smi already present in base image, skipping install"; \
    else \
        if apt-cache show intel-gsc >/dev/null 2>&1; then \
            apt-get install -y --no-install-recommends /tmp/xpu-smi.deb; \
        else \
            echo "WARNING: intel-gsc is not available from configured apt sources; skipping xpu-smi install"; \
        fi; \
    fi && \
    rm -f /tmp/xpu-smi.deb && \
    apt-get clean && rm -rf /var/lib/apt/lists/*
{% endif %}

{% if target not in ("dev", "local-dev") %}
# Launch-script examples use jq for readable curl output like the upstream omni
# image. SoX is intentionally NOT installed: vLLM-Omni replaced its sox audio path
# with a pure-numpy peak_normalize() (vllm_omni/utils/audio.py), pysox isn't
# installed, and nothing shells out to the sox binary — so `sox`/`libsox-fmt-all`
# were dead weight that only dragged in a GPL-2.0+ codec cluster (sox, libsox*,
# libao*, libmad0, libid3tag0, libltdl7) we'd then be redistributing. SoX is
# inherently GPL (no LGPL replacement), so the compliant fix is to not ship it.
# (sglang_runtime.Dockerfile is the reference codec-compliance pattern.)
# libjemalloc2 lets CPython and C code opt into jemalloc via
# LD_PRELOAD; it is not preloaded by default.
RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        jq \
        libturbojpeg \
        libjemalloc2; \
    ldconfig; \
    ldconfig -p | grep -q 'libturbojpeg.so.0'; \
    rm -rf /var/lib/apt/lists/*
{% endif %}

# Copy attribution files and wheels
COPY --chmod=664 --chown=dynamo:0 LICENSE /workspace/
COPY --chmod=775 --chown=dynamo:0 --from=wheel_builder /opt/dynamo/dist/*.whl /opt/dynamo/wheelhouse/

{% set pip_target = "--system" if device in ("cuda", "rocm") else "--python /opt/venv/bin/python" %}
{% set python_executable = "python3" if device in ("cuda", "rocm") else "/opt/venv/bin/python" %}
{% if device != "cuda" %}
{% if device == "rocm" %}
{# ROCm uses the system interpreter (no /opt/venv), so expose vllm-rs on the
   system PATH. The allowlist shim is a venv-only Omni workaround. #}
{% set vllm_rs_link = "/usr/local/bin/vllm-rs" %}
{% set vllm_rs_allowlist = "0" %}
{% set vllm_rs_plugins = "" %}
{% else %}
{% set vllm_rs_link = "${VIRTUAL_ENV}/bin/vllm-rs" %}
{# vLLM <0.31 rejects the extra output fields added by Omni. #}
{% set vllm_rs_allowlist = "1" if target not in ("dev", "local-dev") else "0" %}
{% set vllm_rs_plugins = "modelexpress,dynamo_nixl_telemetry" if context.vllm.enable_modelexpress == "true" else "dynamo_nixl_telemetry" %}
{% endif %}
{% endif %}

{% if has_transformers_pin -%}
# Align Transformers and tokenizers before freezing Omni's protected dependencies.
RUN --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    export UV_CACHE_DIR=/root/.cache/uv && \
    uv pip install {{ pip_target }} --no-deps \
        "transformers==${TRANSFORMERS_VERSION}" "tokenizers==${TOKENIZERS_VERSION}"

{% endif -%}
{% if device not in ("cuda", "rocm") %}
# NIXL meta package always tries to find a cuda-backend
# https://github.com/ai-dynamo/nixl/blob/v1.1.0/src/bindings/python/nixl-meta/nixl/__init__.py
#
# We therefore install nixl-cu* packages, and use LD_LIBRARY_PATH settings to point to our installation of nixl
# v1.1.0 nixl-cu13 has in-built RPATH point to conflicting built-in libs with symbols unsupported in non-cuda builds.
# we therefore avoid installing nixl-cu13
# ROCm is excluded: the nixl_builder emits a real nixl_rocm module, and
# co-installing the PyPI nixl-cu12 alongside it puts two NIXL pybind11
# extensions in one interpreter.

RUN --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    set -eu; \
    export UV_CACHE_DIR=/root/.cache/uv; \
    NIXL_VERSION="${NIXL_REF#v}"; \
    uv pip install \
        {{ pip_target }} --force-reinstall --no-deps \
        "nixl==${NIXL_VERSION}" \
        "nixl-cu12==${NIXL_VERSION}"
{% endif %}

# Install device-specific NIXL wheels for non-CUDA devices.
# These are custom-built in nixl_builder and required for dev builds to link against NIXL libraries.
{% if device != "cuda" %}
RUN --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    export UV_CACHE_DIR=/root/.cache/uv && \
{% if device == "rocm" %}
{# On rocm install ONLY the built bindings wheel. The wheelhouse also holds the
   `nixl` meta wheel, whose loader hunts for a CUDA backend and raises
   "No NIXL CUDA backend found"; depending on resolver ordering it can also land
   on top of the real nixl_rocm package and break it. #}
    uv pip install {{ pip_target }} --no-deps --reinstall /opt/dynamo/wheelhouse/nixl/nixl_rocm-*.whl
{% else %}
    uv pip install {{ pip_target }} --no-deps /opt/dynamo/wheelhouse/nixl/nixl*.whl
{% endif %}
{% endif %}
{% if device == "rocm" %}
{# vLLM 0.35 selects the `nixl_rocm` package on ROCm (see
   vllm/distributed/nixl_utils._get_nixl_package_name). Assert the built wheel
   is importable and that the CUDA meta package was not co-installed; two NIXL
   pybind11 extensions in one interpreter abort with "nixl_thread_sync_t is
   already registered". #}
RUN python3 -c "import importlib.util, sys; \
spec = importlib.util.find_spec('nixl_rocm'); \
sys.exit('nixl_rocm not importable -- check -Dwheel_variant=rocm in nixl_builder') if spec is None else None" && \
    python3 -c "import importlib.util, sys; \
sys.exit('nixl_cu12 must not be co-installed with nixl_rocm: two NIXL pybind11 \
extensions in one interpreter abort with \'nixl_thread_sync_t is already registered\'') \
if importlib.util.find_spec('nixl_cu12') is not None else None" && \
    python3 -c "from nixl_rocm._api import nixl_agent; from nixl_rocm._bindings import nixlXferTelemetry; \
print('nixl_rocm import OK')"
{% endif %}

{% if target not in ("dev", "local-dev") %}
# Keep the upstream Python solve intact: install only Dynamo-owned wheels and
# suppress transitive dependency resolution unless a later validation proves a
# missing package must be added explicitly.

# Install Dynamo runtime wheels and the optional GMS wheel.
# Use --no-deps to prevent dependency conflicts with the upstream solve.
RUN --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    export UV_CACHE_DIR=/root/.cache/uv && \
    uv pip install {{ pip_target }} --no-deps /opt/dynamo/wheelhouse/ai_dynamo_runtime*.whl && \
    uv pip install {{ pip_target }} --no-deps /opt/dynamo/wheelhouse/ai_dynamo*any.whl && \
    if [ "${ENABLE_GPU_MEMORY_SERVICE}" = "true" ]; then \
        GMS_WHEEL=$(ls /opt/dynamo/wheelhouse/gpu_memory_service*.whl 2>/dev/null | head -1); \
        if [ -n "$GMS_WHEEL" ]; then uv pip install {{ pip_target }} --no-deps "$GMS_WHEEL"; fi; \
    fi

{% if device != "rocm" and context.vllm[device_key].get("vllm_omni_ref", context.vllm.vllm_omni_ref) -%}
# Launch-script examples use jq for readable curl output like the upstream omni
# image. SoX is intentionally NOT installed: vLLM-Omni replaced its sox audio path
# with a pure-numpy peak_normalize() (vllm_omni/utils/audio.py), pysox isn't
# installed, and nothing shells out to the sox binary — so `sox`/`libsox-fmt-all`
# were dead weight that only dragged in a GPL-2.0+ codec cluster (sox, libsox*,
# libao*, libmad0, libid3tag0, libltdl7) we'd then be redistributing. SoX is
# inherently GPL (no LGPL replacement), so the compliant fix is to not ship it.
# (sglang_runtime.Dockerfile is the reference codec-compliance pattern.)
# libjemalloc2 lets CPython and C code opt into jemalloc via
# LD_PRELOAD; it is not preloaded by default.
RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        jq \
        libturbojpeg \
        libjemalloc2; \
    ldconfig; \
    ldconfig -p | grep -q 'libturbojpeg.so.0'; \
    rm -rf /var/lib/apt/lists/*

# Layer the released vLLM-Omni package matching the pinned upstream ref while
# constraining packages already solved in the upstream vLLM image.
{# Skipped on rocm: vllm_omni_ref is not set for the ROCm device; the pinned
   build monkeypatches vllm.v1.request.Request for an older vLLM's positional
   construction, while the ROCm runtime image ships vLLM 0.35. Layering it
   would break every worker. #}
RUN --mount=type=bind,source=./container/deps/vllm/protected_packages.txt,target=/tmp/vllm_omni_protected_packages.txt \
    --mount=type=bind,source=./container/deps/vllm/protected_overrides.txt,target=/tmp/vllm_omni_protected_overrides.txt \
    --mount=type=bind,source=./container/deps/vllm/install_vllm_omni.sh,target=/tmp/install_vllm_omni.sh \
    --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    set -eux; \
    export UV_CACHE_DIR=/root/.cache/uv; \
    export VLLM_OMNI_TARGET_DEVICE={{ device }}; \
    bash /tmp/install_vllm_omni.sh
{% endif -%}

{% if device == "xpu" %}
# Remove conflicting standard triton package for XPU and reinstall triton-xpu
# This must be done after vLLM-Omni installation to ensure no dependencies re-install triton
# Reinstalling triton-xpu ensures the triton namespace is properly configured
RUN uv pip uninstall triton && \
    uv pip install --force-reinstall --no-deps triton-xpu

# Resolve the same include directories Triton's XPU driver will use for its
# first-request JIT, and fail the image build if the SYCL development headers
# are not discoverable there.
RUN /opt/venv/bin/python <<'PY'
from pathlib import Path

from triton.backends.intel.driver import COMPILATION_HELPER

roots = COMPILATION_HELPER.include_dir
if not any((Path(root) / "sycl/sycl.hpp").is_file() for root in roots):
    raise RuntimeError(f"SYCL headers not found in Triton include paths: {roots}")
PY
{% endif %}

{% if context.vllm.enable_modelexpress == "true" %}
# Install only the ModelExpress client package. --no-deps preserves the upstream
# vLLM runtime dependency stack. google-crc32c is imported eagerly by the MX
# vLLM plugin (>=0.5.0) and is not in the XPU base image, so install it
# alongside; the plugin-load guard later in this stage fails the build on any
# remaining --no-deps gap.
RUN --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    set -eux; \
    export UV_CACHE_DIR=/root/.cache/uv; \
    uv pip install {{ pip_target }} --no-deps \
        "modelexpress==${MODELEXPRESS_VERSION}"; \
    uv pip install {{ pip_target }} "google-crc32c>=1.5.0"
{% endif %}

{% endif %}

{% if device == "cuda" and variant != "enterprise" %}{# The enterprise base ships no distro FFmpeg stack to purge. #}
# The upstream vllm/vllm-openai base image ships a GPL/GPL-3.0 ffmpeg built
# against libx264/libx265/libmp3lame. Purge ONLY the explicitly-named ffmpeg +
# codec packages and replace them with the LGPL-only in-tree ffmpeg built in
# wheel_builder (--disable-gpl --disable-nonfree; H.264 via NVENC, VP9 via
# libvpx). PyAV, torchaudio, torchvision, soundfile and Pillow all bundle their
# own libraries and do not link the system ffmpeg/codecs, so removing them is
# safe. dpkg-query keeps the match robust across base-image/arch version
# suffixes (e.g. libavcodec58 vs 60).
#
# This grep, together with `dependents` below, is the COMPLETE, auditable set
# of what leaves the image: there is deliberately NO apt-get autoremove, so the
# removal never sweeps up unrelated auto-installed packages. That matters
# because the base image marks both the gcc/g++/make toolchain
# (torch.inductor/Triton JIT shell out to it at runtime) and the CUDA math libs
# (libcublas/libcusolver/libcusparse — the torch wheels here ship no bundled
# cublas and load the system copies) as auto-installed. A bare
# `autoremove --purge` sweeps all of those as "orphaned", which broke runtime
# JIT (missing C compiler) in the 1.3.0 rc image. Any LGPL/BSD media libs left
# orphaned (libva, libvdpau, ...) are license-clean dead weight, not a
# compliance issue. librist, and the mbedTLS and cJSON libraries that only
# librist uses, are named because nothing else links them.
#
# apt-get purge does remove each installed package that depends on a purged
# one. In the current base, those are the seven packages in `dependents`. A
# simulated purge runs first, and the build fails unless it removes every
# matched package and nothing outside the match and `dependents`. A new
# dependent in a later base then stops the build instead of leaving the image
# unnoticed.
RUN set -eux; \
    purge=$(dpkg-query -W -f='${Package}\n' 2>/dev/null \
        | grep -E '^(ffmpeg|libav[a-z]|libsw[a-z]|libpostproc|libx264|libx265|libmp3lame|libaom|libdav1d|libvpx|libtheora|libvorbis|libopus|libsoxr|libcaca|libcdio|libzvbi|libgme|libvidstab|libdc1394|libraw1394|libiec61883|libtwolame|libshine|libsrt[0-9]|libudfread|libsvtav1|libbs2b|librubberband|libchromaprint|libcodec2|libgsm|libass[0-9]|libbluray|libxvidcore|libflite|librist[0-9]|libmbedcrypto|libmbedtls|libmbedx509|libcjson)' \
        || true); \
    dependents="libjack-jackd2-0 libopenmpt0t64 libpocketsphinx3 libpulse0 libsdl2-2.0-0 libsndfile1 libsphinxbase3t64"; \
    if [ -n "$purge" ]; then \
        removed=$(apt-get -s purge $purge | awk '/^(Remv|Purg) /{sub(/:.*/, "", $2); print $2}'); \
        [ -n "$removed" ] || { echo "ERROR: a simulated purge of the matched packages removes nothing" >&2; exit 1; }; \
        kept=$(printf '%s\n' $purge | grep -vxF "$removed" || true); \
        extra=$(printf '%s\n' $removed | grep -vxF "$(printf '%s\n' $purge $dependents)" || true); \
        [ -z "$kept$extra" ] || { echo "ERROR: the purge would keep: ${kept:-none}; and also remove: ${extra:-none}" >&2; exit 1; }; \
        DEBIAN_FRONTEND=noninteractive apt-get purge -y $purge; \
    fi; \
    rm -rf /var/lib/apt/lists/*

# Regression guard for the codec purge above: torch.inductor/Triton JIT shell
# out to a host C/C++ compiler at runtime, so a missing toolchain only surfaces
# on the first compile in production. Reproduce that compile path at build time
# (CPU-only) so a missing compiler aborts the build instead of shipping.
RUN --mount=type=bind,source=./container/deps/vllm/validate_torch_compile_smoke.py,target=/tmp/validate_torch_compile_smoke.py,readonly \
    python3 /tmp/validate_torch_compile_smoke.py
{% endif %}

# Copy the LGPL ffmpeg from wheel_builder: versioned shared libs (libav*.so*,
# libsw*.so*) + libvpx + the LGPL CLI binary that imageio/diffusers target via
# IMAGEIO_FFMPEG_EXE, plus the LGPL ffprobe that `vllm-rs` video decode needs (the
# codec purge removed the distro one). This remains ungated by enable_media_ffmpeg so the
# media-enabled runtime wheel and the omni video-export path always have their
# required shared libraries and CLI available.
RUN --mount=type=bind,from=wheel_builder,source=/usr/local/,target=/tmp/usr/local/ \
    mkdir -p /usr/local/lib/pkgconfig && \
    cp -rnL /tmp/usr/local/include/libav* /tmp/usr/local/include/libsw* /usr/local/include/ && \
    cp -nL /tmp/usr/local/lib/libav*.so* /tmp/usr/local/lib/libsw*.so* /usr/local/lib/ && \
    cp -nL /tmp/usr/local/lib/lib*vpx*.so* /usr/local/lib/ 2>/dev/null || true && \
    cp -nL /tmp/usr/local/lib/pkgconfig/libav*.pc /tmp/usr/local/lib/pkgconfig/libsw*.pc /usr/local/lib/pkgconfig/ && \
    cp -nL /tmp/usr/local/bin/ffmpeg /usr/local/bin/ffmpeg && \
    cp -nL /tmp/usr/local/bin/ffprobe /usr/local/bin/ffprobe && \
    cp -r /tmp/usr/local/src/ffmpeg /usr/local/src/ && \
    ldconfig
ENV IMAGEIO_FFMPEG_EXE=/usr/local/bin/ffmpeg

# Positive codec guard: the shipped ffmpeg MUST expose the VP9 encoder and MUST
# NOT expose any H.264/H.265/AAC/NVENC encoder. A missing/broken copy (no VP9)
# or a codec regression fails the build here rather than at runtime — closing the
# gap where an image with no working encoder passed every PR gate.
{% include "templates/ffmpeg_encoder_guard.Dockerfile" %}
RUN set -eu; \
    ff="${IMAGEIO_FFMPEG_EXE:-ffmpeg}"; \
    # vllm-rs decodes video with `ffprobe` plus `ffmpeg -f image2pipe -vcodec ppm`.
    "$ff" -hide_banner -muxers 2>/dev/null | grep -qE '^ *E +image2pipe ' \
      || { echo "ERROR: shipped ffmpeg ($ff) has no image2pipe muxer" >&2; exit 1; }; \
    "$ff" -hide_banner -encoders 2>/dev/null | grep -qE '^ *V[^ ]* +ppm ' \
      || { echo "ERROR: shipped ffmpeg ($ff) has no ppm encoder" >&2; exit 1; }; \
    /usr/local/bin/ffprobe -hide_banner -version >/dev/null \
      || { echo "ERROR: shipped ffprobe is missing or cannot start" >&2; exit 1; }

{% if device == "cuda" and variant != "enterprise" %}{# The enterprise base's own PyNvVideoCodec is kept as shipped. #}
# Delete the base image's PyNvVideoCodec before the install below replaces it.
# The vllm-openai base ships an older release (2.2.4 in v0.35.0) whose bundled
# FFmpeg libraries and source tarball must not survive the upgrade.
#
# Uninstall first, then rm. The wheel's RECORD is the only complete list of what
# it wrote -- it reaches top-level `samples/` and `benchmarks/` trees and an
# FFmpeg source tarball outside site-packages -- so deleting the dist-info first
# would orphan those. The rm covers what does not depend on the installer
# honouring its own metadata; `pynvvideocodec*` takes the dist-info and the stray
# `pynvvideocodec.` directory beside it.
#
# find_spec, not an import: PyNvVideoCodec's __init__ dlopens libnvidia-encode,
# which no builder has, so an import raises whether or not the wheel is there.
#
# Fails if the base stops shipping it, rather than quietly removing nothing.
RUN set -eu; \
    purelib="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    data="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["data"])')"; \
    before="$(python3 -c 'import importlib.metadata as m; print(m.version("pynvvideocodec"))' 2>/dev/null || echo none)"; \
    echo "PyNvVideoCodec in base image: ${before}"; \
    if [ "${before}" = "none" ]; then \
        echo "ERROR: the vllm-openai base no longer ships PyNvVideoCodec, so this" >&2; \
        echo "       removal has nothing to act on -- delete this RUN and keep the" >&2; \
        echo "       requirements install below, which is then the only copy." >&2; \
        exit 1; \
    fi; \
    python3 -m pip uninstall --yes pynvvideocodec; \
    rm -rf "${purelib}/PyNvVideoCodec" "${purelib}"/pynvvideocodec* "${data}/external/ffmpeg"; \
    if python3 -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("PyNvVideoCodec") else 1)'; then \
        echo "ERROR: PyNvVideoCodec is still importable after the removal above; the" >&2; \
        echo "       base ships it somewhere these paths do not reach." >&2; \
        exit 1; \
    fi; \
    leftover="$(find "${data}/external" -name 'ffmpeg-*.tar.*' 2>/dev/null || true)"; \
    if [ -n "${leftover}" ]; then \
        echo "ERROR: a bundled FFmpeg source tarball survived the removal:" >&2; \
        echo "${leftover}" >&2; \
        exit 1; \
    fi
{% endif %}

# Replace the upstream vllm/vllm-openai image's imageio-ffmpeg (which ships a
# GPL-encumbered prebuilt ffmpeg binary in <site-packages>/imageio_ffmpeg/binaries/)
# with a source install that leaves no binary on disk. On cuda, IMAGEIO_FFMPEG_EXE
# (set above) points imageio at the LGPL CLI copied from wheel_builder. The
# --no-binary directive lives in the requirements file itself.
# The vllm-openai base sets UV_CACHE_DIR=/opt/uv/cache and used to bake a uv
# cache there (v0.27.1 carried archived wheel copies, including mooncake, that
# duplicated installed packages and kept stale versions on disk after floors
# refreshed them). Recent upstream bases mount a cache over that path in
# every uv RUN and ships only the empty directory, so the rm below is a no-op
# today. It stays as a guard against a base that bakes the cache again: the
# cache would sit in an inherited layer, so removing it here does not shrink
# the pulled image, it only drops it from the final filesystem view, which is
# what the compliance scanners see.
{% if device == "cuda" and variant == "enterprise" %}{# Install the list without PyNvVideoCodec; the base's copy must remain. #}
RUN --mount=type=bind,source=./container/deps/requirements.vllm.txt,target=/tmp/requirements.vllm.txt \
    --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    export UV_CACHE_DIR=/root/.cache/uv && \
    [ "$CUDA_MAJOR" = "13" ] || { echo "ERROR: requirements.vllm.txt hardcodes the mooncake-transfer-engine-cuda13 distribution; got CUDA_MAJOR=$CUDA_MAJOR" >&2; exit 1; } && \
    grep -v -e '^PyNvVideoCodec' /tmp/requirements.vllm.txt > /tmp/requirements.vllm.enterprise.txt && \
    uv pip install {{ pip_target }} --reinstall-package imageio-ffmpeg \
        --no-deps --requirement /tmp/requirements.vllm.enterprise.txt && \
    rm -f /tmp/requirements.vllm.enterprise.txt && \
    rm -rf /opt/uv/cache && \
    python3 -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('PyNvVideoCodec') else 'ERROR: the base image no longer ships PyNvVideoCodec')"
{%- elif device == "cuda" %}
RUN --mount=type=bind,source=./container/deps/requirements.vllm.txt,target=/tmp/requirements.vllm.txt \
    --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    export UV_CACHE_DIR=/root/.cache/uv && \
    [ "$CUDA_MAJOR" = "13" ] || { echo "ERROR: requirements.vllm.txt hardcodes the mooncake-transfer-engine-cuda13 distribution; got CUDA_MAJOR=$CUDA_MAJOR" >&2; exit 1; } && \
    uv pip install {{ pip_target }} \
        --reinstall-package imageio-ffmpeg --reinstall-package PyNvVideoCodec \
        --no-deps --requirement /tmp/requirements.vllm.txt && \
    rm -rf /opt/uv/cache

# Assert what the removal and install left. The pin is repeated from the
# requirements file on purpose; a test asserts the two agree.
RUN --mount=type=bind,source=./container/compliance,target=/tmp/compliance/compliance \
    PYTHONPATH=/tmp/compliance python3 -m compliance.check_pynvvideocodec --pinned 3.0.0
{% else %}
# PyNvVideoCodec decodes on NVDEC through libnvcuvid, so it is inert on a
# non-NVIDIA device. Drop it from the shared requirements rather than ship an
# unusable NVIDIA codec wheel in, for example, the Intel XPU image. The pattern
# is anchored to the line start so it cannot match inside another requirement,
# and the presence check fails the build if the package arrives by another route
# -- a filter that silently stopped matching would otherwise look like success.
# It asks importlib for the distribution instead of importing it: `import
# PyNvVideoCodec` dlopens libnvcuvid.so.1, which no driverless XPU or CPU
# builder has, so an import-based check would raise whether or not the wheel is
# installed and could never fail the build.
#
# mooncake goes the same way, for two reasons. The floor names the CUDA 13
# distribution, and the XPU and CPU bases carry no mooncake at all, so under
# --no-deps it would arrive here without msgpack, which vLLM does not pull in.
# lmcache is filtered too: its floor refreshes the CUDA base's bundled copy,
# and installing it --no-deps on a base without it would ship it unresolved.
# The pydantic pin corrects the CUDA base only; other bases keep their own copy.
# The check asserts the distribution is absent rather than the `mooncake` module,
# so it tests the filter without assuming what a future base may ship. It is
# written as a positive test with no `!` and no stderr redirect: a broken
# interpreter then fails the build instead of passing it vacuously.
#
# Whole-RUN branches, rather than a conditional inside one RUN: a `{% raw %}{% if %}{% endraw %}` in the
# middle of a `\`-continued command emits a blank line that ends the command
# early, and a `#` comment there is joined onto the previous line, commenting
# out the rest. Both break the build in ways the template does not show.
RUN --mount=type=bind,source=./container/deps/requirements.vllm.txt,target=/tmp/requirements.vllm.txt \
    --mount=type=cache,id=uv-root-{{ context.dynamo.uv_version }},target=/root/.cache/uv,sharing=locked \
    export UV_CACHE_DIR=/root/.cache/uv && \
    grep -v -e '^PyNvVideoCodec' -e '^mooncake-transfer-engine-cuda13' -e '^lmcache' -e '^pydantic' \
        /tmp/requirements.vllm.txt > /tmp/requirements.vllm.nonvidia.txt && \
    uv pip install {{ pip_target }} --reinstall-package imageio-ffmpeg --no-deps \
        --requirement /tmp/requirements.vllm.nonvidia.txt && \
    rm -f /tmp/requirements.vllm.nonvidia.txt && \
    {{ python_executable }} -c "import importlib.util,sys; sys.exit(1 if importlib.util.find_spec('PyNvVideoCodec') else 0)" && \
    {{ python_executable }} -c "import importlib.metadata as m, re, sys; names={re.sub(r'[-_.]+', '-', n).lower() for d in m.distributions() if (n := (d.metadata or {}).get('Name'))}; sys.exit(1 if 'mooncake-transfer-engine-cuda13' in names else 0)" && \
    rm -rf /opt/uv/cache
{% endif %}

# Remove the vLLM source tree shipped in the base image to avoid pytest
# collection conflicts (duplicate conftest plugin registration) and stale
# tool scripts referencing files not present in Dynamo's build context.
RUN rm -rf /workspace/vllm

{% if device == "cuda" %}
# Transitional: this exists only until no upstream brings these in.
# The permanent statement of what may ship is
# tests/dependencies/test_no_software_video_codecs.py -- when this purge
# becomes redundant, delete it and keep those assertions.
# Remove the codec-bearing video-DECODE wheels from system Python, whether the
# base image shipped them or the installs above pulled them in (vLLM-Omni brings
# PyAV and full OpenCV). Each bundles its own full ffmpeg carrying software
# H.264/H.265/AAC; PyAV and decord additionally ship GPL libx264/libx265. Dynamo's
# vLLM component keeps OpenCV for mistral_common's cv2.resize: when no other cv2
# remains (a base may ship a codec-free one in a venv ahead of system Python), it
# is rebuilt at the removed version with video backends disabled.
# (PyNvVideoCodec is KEPT for NVDEC hardware decode -- see the note below.) The in-tree
# LGPL ffmpeg + imageio-ffmpeg installed above are intentionally KEPT for the
# omni video-encode path, which uses the royalty-free VP9 (libvpx_vp9) encoder —
# no H.264 is built. Direct rm makes the removal robust regardless of how the
# base image's pip is configured; the guards fail the build if any of them survive.
RUN --mount=type=bind,source=./container/deps/constraints.opencv-build.txt,target=/tmp/constraints.opencv-build.txt,readonly \
    set -eux; \
    SYS_PYTHON=/usr/bin/python3; \
    OPENCV_VERSION="$("${SYS_PYTHON}" -m pip show opencv-python-headless 2>/dev/null | awk '/^Version:/{print $2}')"; \
    if [ -z "${OPENCV_VERSION}" ]; then \
        OPENCV_VERSION="$("${SYS_PYTHON}" -m pip show opencv-python 2>/dev/null | awk '/^Version:/{print $2}')"; \
    fi; \
    "${SYS_PYTHON}" -m pip uninstall --yes \
        av decord decord2 opencv-python opencv-python-headless torchcodec \
        || true; \
    SITE_PACKAGES="$("${SYS_PYTHON}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    rm -rf \
        "${SITE_PACKAGES}"/av "${SITE_PACKAGES}"/av-*.dist-info "${SITE_PACKAGES}"/av.libs \
        "${SITE_PACKAGES}"/cv2 "${SITE_PACKAGES}"/opencv_python*.dist-info "${SITE_PACKAGES}"/opencv_python*.libs \
        "${SITE_PACKAGES}"/decord "${SITE_PACKAGES}"/decord-*.dist-info "${SITE_PACKAGES}"/decord.libs \
        "${SITE_PACKAGES}"/decord2 "${SITE_PACKAGES}"/decord2-*.dist-info "${SITE_PACKAGES}"/decord2.libs \
        "${SITE_PACKAGES}"/torchcodec "${SITE_PACKAGES}"/torchcodec-*.dist-info "${SITE_PACKAGES}"/torchcodec.libs \
        /root/.cache/pip; \
    # The uninstall above is `|| true`, so a package that survived (rename, new
    # bundling) must fail here. decord2 imports as `decord`.
    "${SYS_PYTHON}" -c "import importlib.util as u, sys; left=[m for m in ('cv2', 'av', 'decord', 'torchcodec') if u.find_spec(m)]; sys.exit('ERROR: still in system Python: ' + ', '.join(left) if left else 0)"; \
    if ! python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('cv2') else 1)"; then \
        test -n "${OPENCV_VERSION}" || { echo "ERROR: no cv2 remains and no opencv-python-headless or opencv-python version metadata was found to rebuild it" >&2; exit 1; }; \
        ENABLE_HEADLESS=1 ENABLE_CONTRIB=0 MAKEFLAGS="-j$(nproc)" \
        CMAKE_ARGS="-DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DVIDEOIO_ENABLE_PLUGINS=OFF -DWITH_1394=OFF -DWITH_V4L=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DENABLE_CCACHE=OFF" \
        "${SYS_PYTHON}" -m pip install \
            --build-constraint /tmp/constraints.opencv-build.txt \
            --no-binary opencv-python-headless "opencv-python-headless==${OPENCV_VERSION}"; \
        rm -rf /root/.cache/pip; \
    fi; \
    python3 -c "import cv2; cv2.resize"; \
    python3 -c "import os, sys; libs=[os.path.join(p, n) for p in sys.path if p and os.path.isdir(p) for n in os.listdir(p) if n.startswith('opencv_python') and n.endswith('.libs')]; sys.exit('ERROR: cv2 ships vendored libraries: ' + ', '.join(libs) if libs else 0)"; \
    python3 -c "import cv2,re,sys; enabled=[name for name,value in re.findall(r'^\s*(FFMPEG|GSTREAMER):\s*(\S+)', cv2.getBuildInformation(), re.M|re.I) if value.upper()=='YES']; sys.exit('ERROR: cv2 was built with video backends: '+', '.join(enabled) if enabled else 0)"

# PyNvVideoCodec is KEPT (removed from the purge above) but REPLACED with 3.0.0 by
# the removal and requirements install above. 3.0.0 bundles only libavutil.so.61
# + libavformat.so.63 (FFmpeg 9.1, container demux, no software codec). It
# provides the built-in H.264/H.265 video-input path (NVDEC hardware decode via
# libnvcuvid; common/multimodal/nvdec_decoder.py) and requires the driver
# "video" capability at runtime or it cannot import; set it in the image and
# ensure the K8s pod/runtimeClass does not drop it.
#
# vLLM 0.35.0 declares `PyNvVideoCodec>=2.2.4`, which 3.0.0 meets. vLLM's own
# consumer is vllm/multimodal/video_decoders/pynvvideocodec.py, and everything it
# calls -- SimpleDecoder, OutputColorType, CreateDemuxer, GetDecoderCaps,
# get_batch_frames_by_index, get_stream_metadata, get_scanned_stream_metadata,
# reconfigure_decoder -- exists in 3.0.0. It also calls SimpleDecoder.stop(),
# which neither 2.2.4 nor 3.0.0 defines, under suppress(Exception). Re-check that
# list when the base image moves.
ENV NVIDIA_DRIVER_CAPABILITIES=video,compute,utility
{% endif %}

{% if target not in ("dev", "local-dev") and context.vllm.enable_modelexpress == "true" %}
# Regression guard for the --no-deps ModelExpress install above: resolve and
# invoke the vllm.general_plugins entry points exactly as vLLM does at every
# startup, so a missing transitive dependency fails the build here instead of
# at pod startup. Runs after every package/library install in this stage
# (including the XPU apt step and the cuda codec purge above) so the check is
# order-independent and sees the final image state.
RUN python3 -c "from importlib.metadata import entry_points; \
eps = [ep for ep in entry_points(group='vllm.general_plugins') if ep.name == 'modelexpress']; \
assert eps, 'modelexpress vllm.general_plugins entry point not found'; \
[ep.load()() for ep in eps]"
{% endif %}

{% if has_transformers_pin -%}
# Check that later package layers preserve the Omni-compatible versions.
RUN {{ python_executable }} - "${TRANSFORMERS_VERSION}" "${TOKENIZERS_VERSION}" <<'PY'
import importlib.metadata as md
import sys

for package, expected in zip(("transformers", "tokenizers"), sys.argv[1:]):
    actual = md.version(package)
    if actual != expected:
        raise RuntimeError(f"expected {package} {expected}, found {actual}")
PY

{% endif -%}
{% if device == "cuda" %}
# Omni's soxr dependency is only needed for unsupported Breeze voice cloning.
RUN python3 -m pip uninstall --yes soxr

RUN vllm-rs --help >/dev/null
{% else %}
# Use the packaged binary to match the installed vLLM version.
RUN set -eu; \
    pkg="$({{ python_executable }} -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"; \
    if [ -f "${pkg}/vllm-rs" ] && [ -x "${pkg}/vllm-rs" ]; then \
        if [ "{{ vllm_rs_allowlist }}" = "1" ]; then \
            printf '%s\n' \
                '#!/bin/sh' \
                '# Keep Omni from changing the EngineCore output schema.' \
                'VLLM_PLUGINS="${VLLM_PLUGINS-{{ vllm_rs_plugins }}}"' \
                'export VLLM_PLUGINS' \
                "exec \"${pkg}/vllm-rs\" \"\$@\"" \
                > {{ vllm_rs_link }}; \
            chmod 755 {{ vllm_rs_link }}; \
        else \
            ln -sf "${pkg}/vllm-rs" {{ vllm_rs_link }}; \
        fi; \
        vllm-rs --help >/dev/null; \
    else \
        echo "WARNING: installed vllm package (${pkg}) ships no executable vllm-rs; not putting it onto PATH" >&2; \
    fi
{% endif %}

USER dynamo

# Copy the workspace surface needed by the current vLLM pre-merge test image.
# Keep optional framework trees like planner out of /workspace so the upstream
# runtime does not look like a fully-expanded generic image.
COPY --chmod=775 --chown=dynamo:0 tests /workspace/tests
COPY --chmod=775 --chown=dynamo:0 examples /workspace/examples
COPY --chmod=775 --chown=dynamo:0 dev /workspace/dev
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/common /workspace/components/src/dynamo/common
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/frontend /workspace/components/src/dynamo/frontend
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/artifacts /workspace/components/src/dynamo/artifacts
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/vllm /workspace/components/src/dynamo/vllm
COPY --chown=dynamo:0 lib /workspace/lib

# Setup launch banner in common directory accessible to all users
USER root
RUN --mount=type=bind,source=./container/launch_message/runtime.txt,target=/opt/dynamo/launch_message.txt \
    sed '/^#\s/d' /opt/dynamo/launch_message.txt > /opt/dynamo/.launch_screen && \
    chmod 755 /opt/dynamo/.launch_screen && \
    echo 'cat /opt/dynamo/.launch_screen' >> /etc/bash.bashrc

USER dynamo

ARG DYNAMO_COMMIT_SHA
ENV DYNAMO_COMMIT_SHA=${DYNAMO_COMMIT_SHA}

# Reset the upstream "vllm serve" entrypoint so the derived runtime behaves
# like other Dynamo images and can execute arbitrary commands directly.
ENTRYPOINT []


{# Compliance is skipped for dev/local-dev: those images are not shipped (release
   ships runtime/frontend/operator/planner/snapshot-agent), compliance-extract
   already skips them, and their pre_runtime carries no dynamo venv to scan.
   cpu likewise: unshipped, and no baseline_sbom to subtract. #}
{% if target not in ("dev", "local-dev") and device not in ("cpu", "rocm") %}
{% include "templates/compliance.Dockerfile" %}
{% endif %}


FROM pre_runtime AS runtime
{% if target not in ("dev", "local-dev") %}
# Verify artifact capture and delivery imports in the shipped runtime, not only the test image.
RUN python3 -c 'import dynamo.artifacts.vllm.capture; import dynamo.artifacts.runtime'
{% endif %}
{% if target not in ("dev", "local-dev") and device not in ("cpu", "rocm") %}
COPY --from=licenses /legal /legal
{% endif %}
