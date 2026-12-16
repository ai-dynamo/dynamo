{#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#}
# === BEGIN templates/sglang_runtime.Dockerfile ===
##################################
########## Runtime Image #########
##################################

FROM ${RUNTIME_IMAGE}:${RUNTIME_IMAGE_TAG} AS pre_runtime
{% if variant == "enterprise" %}
# The NIM base image ends as its non-root `nim` user.
USER root
# Dynamo resets the NIM entrypoint and never starts the NIM nginx proxy.
RUN rm -rf /opt/nim/.local/nginx
{% endif %}

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    {% include "templates/verify_ca_certificates.Dockerfile" %}

ENV GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/etc/ssl/certs/ca-certificates.crt

ARG MODELEXPRESS_VERSION
{% if device == "cuda" %}
ARG CUDA_MAJOR
{% endif %}

WORKDIR /workspace

# Install NATS and ETCD
COPY --from=dynamo_base /usr/bin/nats-server /usr/bin/nats-server
COPY --from=dynamo_base /usr/local/bin/etcd/ /usr/local/bin/etcd/

ENV PATH=/usr/local/bin/etcd:$PATH

{% if device == "cuda" %}
# Install the TurboJPEG runtime used by frontend JPEG decoding and bring
# base-image OS packages up to the current patch releases. --only-upgrade skips
# anything not already installed while keeping both operations in one layer.
# libjemalloc2 lets CPython and C code opt into jemalloc via
# LD_PRELOAD; it is not preloaded by default.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libturbojpeg \
        libjemalloc2 && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --only-upgrade \
        apt \
        apt-utils \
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
        libglib2.0-0t64 \
        libgnutls30t64 \
        libperl5.38t64 \
        libssl3t64 \
        openssh-client \
        openssh-server \
        openssh-sftp-server \
        openssl \
        perl \
        perl-base \
        perl-modules-5.38 \
        zlib1g \
        zlib1g-dev && \
    rm -rf /var/lib/apt/lists/* && \
    ldconfig && \
    ldconfig -p | grep -q 'libturbojpeg.so.0'
{% else %}
# Install the TurboJPEG runtime used by frontend JPEG decoding.
# libjemalloc2 lets CPython and C code opt into jemalloc via
# LD_PRELOAD; it is not preloaded by default.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libturbojpeg \
        libjemalloc2 && \
    rm -rf /var/lib/apt/lists/* && \
    ldconfig && \
    ldconfig -p | grep -q 'libturbojpeg.so.0'
{% endif %}

# Create dynamo user with group 0 for OpenShift compatibility
{%- if variant == "enterprise" %}
# The NIM base already occupies UID 1000 with its own service account. Rename it
# instead of deleting it so the files it owns keep a valid owner; `-d` without
# `-m` repoints HOME and leaves the NIM home in place. The occupant is resolved
# by UID because its name has changed across base releases.
RUN occupant="$(getent passwd 1000 | cut -d: -f1 || true)" \
    && if [ -z "${occupant}" ]; then \
        useradd -u 1000 -m -s /bin/bash -g 0 dynamo; \
    elif [ "${occupant}" != "dynamo" ]; then \
        usermod -l dynamo -d /home/dynamo -s /bin/bash -g 0 "${occupant}"; \
    fi \
    && [ "$(id -u dynamo)" -eq 1000 ] \
{%- else %}
RUN userdel -r ubuntu > /dev/null 2>&1 || true \
    && useradd -m -s /bin/bash -g 0 dynamo \
    && [ `id -u dynamo` -eq 1000 ] \
{%- endif %}
    && mkdir -p /home/dynamo/.cache /opt/dynamo \
    # Non-recursive chown - only the directories themselves, not contents
    && chown dynamo:0 /home/dynamo /home/dynamo/.cache /opt/dynamo /workspace \
    # No chmod needed: umask 002 handles new files, COPY --chmod handles copied content
    # Set umask globally for all subsequent RUN commands (must be done as root before USER dynamo)
    # NOTE: Setting ENV UMASK=002 does NOT work - umask is a shell builtin, not an environment variable
    && mkdir -p /etc/profile.d && echo 'umask 002' > /etc/profile.d/00-umask.sh

RUN SITE_PACKAGES="$(python3 -c 'import site; print(site.getsitepackages()[0])')" && \
    CUBINS_DIR="$SITE_PACKAGES/flashinfer_cubin/cubins" && \
    if [ -d "$CUBINS_DIR" ]; then \
        find "$CUBINS_DIR" -type d -exec chmod g+rwx {} + ; \
    fi

{% if device in ("xpu", "rocm") %}
{# XPU/ROCm runtime: NIXL + UCX are needed for P2P transport on non-CUDA GPUs.
   CUDA sglang runtime uses the NIXL wheel from upstream lmsysorg/sglang. #}
{% if device == "xpu" -%}
ENV NIXL_PREFIX=/opt/intel/intel_nixl
{% else -%}
ENV NIXL_PREFIX=/opt/amd/amd_nixl
{% endif -%}
ENV NIXL_LIB_DIR=$NIXL_PREFIX/lib/x86_64-linux-gnu
ENV NIXL_PLUGIN_DIR=$NIXL_LIB_DIR/plugins

# Copy UCX and NIXL from nixl_builder
COPY --from=nixl_builder /usr/local/ucx /usr/local/ucx
COPY --chown=dynamo:0 --from=nixl_builder $NIXL_PREFIX $NIXL_PREFIX
{% if device == "xpu" -%}
COPY --chown=dynamo:0 --from=nixl_builder /opt/intel/intel_nixl/lib/x86_64-linux-gnu/. ${NIXL_LIB_DIR}/
{%- else -%}
COPY --chown=dynamo:0 --from=nixl_builder /opt/amd/amd_nixl/lib/x86_64-linux-gnu/. ${NIXL_LIB_DIR}/
{%- endif %}

COPY --chown=dynamo:0 --from=nixl_builder /opt/dynamo/dist/nixl/ /opt/dynamo/wheelhouse/nixl/
COPY --chown=dynamo:0 --from=nixl_builder /workspace/nixl/build/src/bindings/python/nixl-meta/nixl-*.whl /opt/dynamo/wheelhouse/nixl/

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

ENV PATH=/usr/local/ucx/bin:$PATH

ENV LD_LIBRARY_PATH=\
$NIXL_LIB_DIR:\
$NIXL_PLUGIN_DIR:\
/usr/local/ucx/lib:\
/usr/local/ucx/lib/ucx:\
${LD_LIBRARY_PATH:-}
{% endif %}

{% if target not in ("dev", "local-dev") %}
# Runtime target installs only the prebuilt Dynamo wheels. SGLang and its NIXL
# packages come from the upstream lmsysorg/sglang runtime image; --no-deps keeps
# pip from replacing that stack. Dev/local-dev build from source later in the
# shared dev stage after the workspace is bind-mounted.
COPY --chmod=775 --chown=dynamo:0 --from=wheel_builder /opt/dynamo/dist/*.whl /opt/dynamo/wheelhouse/

{% if device == "xpu" %}
RUN pip install --no-deps \
        /opt/dynamo/wheelhouse/ai_dynamo_runtime*.whl \
        /opt/dynamo/wheelhouse/ai_dynamo*any.whl \
        /opt/dynamo/wheelhouse/aisim-*.whl \
        /opt/dynamo/wheelhouse/nixl/nixl*.whl \
        "distro==1.9.0"
{% else %}
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    pip install --break-system-packages --no-deps \
        /opt/dynamo/wheelhouse/ai_dynamo_runtime*.whl \
        /opt/dynamo/wheelhouse/ai_dynamo*any.whl \
        /opt/dynamo/wheelhouse/aisim-*.whl

{% if device == "rocm" -%}
# ROCm builds NIXL from source in nixl_builder (the upstream lmsysorg/sglang
# ROCm image ships no NIXL), so install that wheel here for the disaggregated
# KV transport. LD_LIBRARY_PATH above points at the matching native libs.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    pip install --break-system-packages --no-deps \
        /opt/dynamo/wheelhouse/nixl/nixl_rocm-*.whl

{# On ROCm the framework reaches for `rixl`, not `nixl`. RIXL is not the
   implementation: this is a name-only namespace re-exporting the upstream
   nixl_rocm built in nixl_builder. Mirrors the vllm_runtime block. Asserting
   the re-export keeps a silently-broken KV path from shipping. -#}
RUN SITE_PACKAGES="$(python3 -c 'import site; print(site.getsitepackages()[0])')" && \
    mkdir -p "${SITE_PACKAGES}/rixl" && \
    printf 'from nixl_rocm import *  # noqa: F401,F403\n' > "${SITE_PACKAGES}/rixl/__init__.py" && \
    printf 'from nixl_rocm._api import *  # noqa: F401,F403\n' > "${SITE_PACKAGES}/rixl/_api.py" && \
    printf 'from nixl_rocm._bindings import *  # noqa: F401,F403\n' > "${SITE_PACKAGES}/rixl/_bindings.py" && \
    python3 -c "import importlib.util, sys; \
sys.exit('nixl_rocm not importable -- check -Dwheel_variant=rocm in nixl_builder') \
if importlib.util.find_spec('nixl_rocm') is None else None" && \
    python3 -c "import importlib.util, sys; \
sys.exit('nixl_cu12 must not be co-installed with nixl_rocm: two NIXL pybind11 \
extensions in one interpreter abort with \'nixl_thread_sync_t is already registered\'') \
if importlib.util.find_spec('nixl_cu12') is not None else None" && \
    python3 -c "from rixl._api import nixl_agent; from nixl_rocm._api import nixl_agent as direct; \
assert nixl_agent is direct, 'rixl shim does not resolve to nixl_rocm'; \
print('rixl -> nixl_rocm re-export OK')"

{% endif -%}
# Install accelerate for diffusion/video worker pipelines (diffusers requires it
# for enable_model_cpu_offload but the upstream SGLang runtime image omits it)
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    pip install --break-system-packages --no-deps "accelerate==1.13.0"

# Install distro: openai>=1.x's _base_client imports it unconditionally, and
# SGLang server_args eagerly imports sglang.srt.entrypoints.openai.protocol
# which pulls in openai.types.responses → triggers openai pkg init → import distro.
# The upstream lmsysorg/sglang runtime installs openai with --no-deps so distro is
# missing; without this any dynamo.sglang worker fails to import at startup.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    pip install --break-system-packages --no-deps "distro==1.9.0"

# Install gpu_memory_service wheel if enabled (all targets)
ARG ENABLE_GPU_MEMORY_SERVICE
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    if [ "${ENABLE_GPU_MEMORY_SERVICE}" = "true" ]; then \
        export PIP_CACHE_DIR=/root/.cache/pip && \
        GMS_WHEEL=$(ls /opt/dynamo/wheelhouse/gpu_memory_service*.whl 2>/dev/null | head -1); \
        if [ -n "$GMS_WHEEL" ]; then pip install --no-cache-dir --break-system-packages "$GMS_WHEEL"; fi; \
    fi

{% if context.sglang.enable_modelexpress == "true" %}
# Install only the ModelExpress client package. --no-deps preserves the upstream
# SGLang runtime dependency stack. google-crc32c is imported eagerly by the MX
# sglang loader (>=0.5.0) and is not in the SGLang base image, so install it
# alongside; the import check below fails the build on any future --no-deps gap.
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    set -eux; \
    export PIP_CACHE_DIR=/root/.cache/pip; \
    pip install --break-system-packages --no-deps \
        "modelexpress==${MODELEXPRESS_VERSION}"; \
    pip install --break-system-packages "google-crc32c>=1.5.0"; \
    python3 -c "import modelexpress.engines.sglang"
{% endif %}
{% endif %}
{% endif %}

# Install nvtx pinned in container/deps/requirements.common.txt so DYN_NVTX=1
# profiling works in all targets (runtime, dev, local-dev) — see
# components/src/dynamo/common/utils/nvtx_utils.py. --no-deps preserves the
# upstream lmsysorg/sglang Python stack.
RUN --mount=type=bind,source=./container/deps/requirements.common.txt,target=/tmp/requirements.common.txt \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    pip install --break-system-packages --no-deps $(grep -E '^nvtx==' /tmp/requirements.common.txt)

{% if device == "xpu" %}
# The upstream SGLang XPU base installs uv to /root/.local/bin, outside any Python
# distribution, so requirements.sglang.txt cannot refresh it. Replace every uv on
# PATH with the pinned release.
{%- else %}
# The upstream SGLang base copies a uv binary into /usr/local/bin, outside any
# Python distribution, so requirements.sglang.txt cannot refresh it. Replace it
# with the release carrying the current fix line where the base ships one.
{%- endif %}
# Nothing on the runtime path runs uv.
RUN --mount=type=bind,from=ghcr.io/astral-sh/uv:{{ context.dynamo.uv_version }},source=/,target=/tmp/uv-image \
{%- if device == "xpu" %}
    for u in $(which -a uv uvx); do \
        install -m 0755 "/tmp/uv-image/$(basename "$u")" "$u"; \
    done && \
{%- else %}
    if [ -e /usr/local/bin/uv ]; then \
        install -m 0755 /tmp/uv-image/uv /tmp/uv-image/uvx /usr/local/bin/; \
    fi && \
{%- endif %}
    for u in $(which -a uv uvx); do \
        "$u" --version | grep -q '^uvx\{0,1\} {{ context.dynamo.uv_version | replace(".", "\\.") }} ' || { echo "unexpected uv at $u" >&2; exit 1; }; \
    done

# Install SGLang-specific runtime dependencies without changing the upstream
# dependency solution. imageio-ffmpeg is installed from source (no bundled
# binary) for the VP9 video-encode path; see requirements.sglang.txt.
{% if device == "cuda" %}
RUN --mount=type=bind,source=./container/deps/requirements.sglang.txt,target=/tmp/requirements.sglang.txt \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    [ "$CUDA_MAJOR" = "13" ] || { echo "ERROR: requirements.sglang.txt hardcodes the mooncake-transfer-engine-cuda13 distribution; got CUDA_MAJOR=$CUDA_MAJOR" >&2; exit 1; } && \
    pip install --break-system-packages --force-reinstall --no-deps \
        --requirement /tmp/requirements.sglang.txt

# Assert what the install left. The pin is repeated from the requirements file
# on purpose; a test asserts the two agree.
RUN --mount=type=bind,source=./container/compliance,target=/tmp/compliance/compliance \
    PYTHONPATH=/tmp/compliance python3 -m compliance.check_pynvvideocodec --pinned 3.0.0
{% else %}
# mooncake and PyNvVideoCodec are CUDA-only. The mooncake floor names the CUDA 13
# distribution, and PyNvVideoCodec decodes on NVDEC through libnvcuvid, so both
# are inert on the XPU image and neither is present in its base. The diffusers pin
# is stripped too: the published XPU base installs its own diffusion extra, and
# this pin is tested on CUDA only. The patterns are
# anchored to the line start so they cannot match inside another requirement, and
# the checks fail the build if either package arrives by another route -- a filter
# that silently stopped matching would otherwise look like success. Both checks
# are positive tests with no `!` and no stderr redirect, so a broken interpreter
# fails the build instead of passing it vacuously.
#
# Whole-RUN branches, rather than a conditional inside one RUN: a `{% raw %}{% if %}{% endraw %}` in the
# middle of a `\`-continued command emits a blank line that ends the command
# early. Matches the equivalent branch in vllm_runtime.Dockerfile.
RUN --mount=type=bind,source=./container/deps/requirements.sglang.txt,target=/tmp/requirements.sglang.txt \
    --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    export PIP_CACHE_DIR=/root/.cache/pip && \
    grep -v -e '^PyNvVideoCodec' -e '^mooncake-transfer-engine-cuda13' -e '^diffusers' \
        /tmp/requirements.sglang.txt > /tmp/requirements.sglang.nonvidia.txt && \
    pip install --break-system-packages --force-reinstall --no-deps \
        --requirement /tmp/requirements.sglang.nonvidia.txt && \
    rm -f /tmp/requirements.sglang.nonvidia.txt && \
    python3 -c "import importlib.util,sys; sys.exit(1 if importlib.util.find_spec('PyNvVideoCodec') else 0)" && \
    python3 -c "import importlib.metadata as m, re, sys; names={re.sub(r'[-_.]+', '-', n).lower() for d in m.distributions() if (n := (d.metadata or {}).get('Name'))}; sys.exit(1 if 'mooncake-transfer-engine-cuda13' in names else 0)"
{% endif %}

# Remove the codec-bearing video-DECODE components from the upstream SGLang image
# (PyAV, decord, OpenCV, torchcodec + any base ffmpeg/libav*), then copy the
# VP9-only in-tree ffmpeg from wheel_builder below for the video-generation
# encode path. H.264/H.265/AAC encoders must never appear (guarded at the end).
#
# Inkling image preprocessing uses Pillow. Its audio feature extractor imports
# soundfile and uses torchaudio only for resampling, so those paths remain
# available for formats supported by libsndfile (for example WAV and FLAC).
# AAC-backed M4A stays removed; video encode is VP9 only.
# Transitional: this exists only until the base image stops shipping these.
# The permanent statement of what may ship is
# tests/dependencies/test_no_software_video_codecs.py -- when this purge
# becomes redundant, delete it and keep those assertions.
#
# CUDA only. On XPU the codec-bearing wheels from the SGLang install are not
# purged yet; both devices get the in-tree VP9 ffmpeg below. Matches the
# equivalent purge in vllm_runtime.Dockerfile.
{% if device == "cuda" and variant != "enterprise" %}{# The enterprise base's own PyAV and LGPL FFmpeg libraries are kept as shipped. #}
RUN set -eux; \
    # The upstream runtime image installs Ubuntu's full GPL/LGPL ffmpeg
    # dependency closure. Remove the packages (and their dpkg metadata) before
    # copying Dynamo's separately built VP9-only ffmpeg below. File deletion
    # alone is insufficient because the compliance generator inventories dpkg.
    purge="$(dpkg-query -W -f='${Package}\n' \
        ffmpeg \
        libwayland-server0 \
        2>/dev/null || true)"; \
    if [ -n "$purge" ]; then \
        apt-get purge -y --auto-remove $purge; \
    fi; \
    rm -rf /var/lib/apt/lists/*; \
    python3 -m pip uninstall --yes \
        av \
        decord \
        decord2 \
        opencv-python \
        opencv-python-headless \
        torchcodec; \
    SITE_PACKAGES="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    rm -rf \
        "${SITE_PACKAGES}"/av \
        "${SITE_PACKAGES}"/av-*.dist-info \
        "${SITE_PACKAGES}"/av.libs \
        "${SITE_PACKAGES}"/cv2 \
        "${SITE_PACKAGES}"/decord \
        "${SITE_PACKAGES}"/decord-*.dist-info \
        "${SITE_PACKAGES}"/decord.libs \
        "${SITE_PACKAGES}"/decord2 \
        "${SITE_PACKAGES}"/decord2-*.dist-info \
        "${SITE_PACKAGES}"/decord2.libs \
        "${SITE_PACKAGES}"/opencv_python*.dist-info \
        "${SITE_PACKAGES}"/opencv_python*.libs \
        "${SITE_PACKAGES}"/torchcodec \
        "${SITE_PACKAGES}"/torchcodec-*.dist-info \
        /usr/local/bin/ffmpeg \
        /usr/local/bin/ffprobe \
        /usr/local/include/libav* \
        /usr/local/include/libsw* \
        /usr/local/lib/libav* \
        /usr/local/lib/libpostproc* \
        /usr/local/lib/libsw* \
        /usr/local/lib/pkgconfig/libav*.pc \
        /usr/local/lib/pkgconfig/libpostproc*.pc \
        /usr/local/lib/pkgconfig/libsw*.pc \
        /usr/local/src/ffmpeg \
        /root/.cache/pip; \
    find /usr /opt /workspace /sgl-workspace -xdev \
        \( -type f -o -type l \) \
        \( -name 'libx264*.so*' -o -name 'libx265*.so*' \
        -o -name 'libopenh264*.so*' -o -name 'libfdk-aac*.so*' \
        -o -name 'libfaac*.so*' -o -name 'libvo-aacenc*.so*' \
        -o -name 'libaacplus*.so*' \) -delete; \
    ldconfig
{% endif %}
{% if device == "cuda" and variant == "enterprise" %}
# The base's torchcodec imports but cannot load libtorchcodec, because its FFmpeg
# libraries carry a -nimlgpl suffix. Dynamo treats an importable torchcodec as a
# working software decoder and skips NVDEC, so remove it as the purge above does.
# pip skips distributions outside the NIM venv, so delete from the module's own
# site-packages.
RUN set -eux; \
    for mod in torchcodec decord decord2; do \
        site="$(python3 -c "import importlib.util,os; s=importlib.util.find_spec('${mod}'); print(os.path.dirname(s.submodule_search_locations[0]) if s else '')")"; \
        [ -n "${site}" ] || continue; \
        rm -rf "${site}/${mod}" "${site}/${mod}.libs" "${site}/${mod}"-*.dist-info; \
    done; \
    python3 -c "import importlib.util,sys; sys.exit(1 if any(importlib.util.find_spec(m) for m in ('torchcodec','decord','decord2')) else 0)"
{% endif %}

# Drop the Nsight efa_metrics plugin the CUDA floor carries: a Go NIC sampler
# nothing in the serving path loads. On this image it arrives under Nsight
# Compute rather than Nsight Systems, and both roots move with every base bump,
# so the paths are globbed and the removal is asserted rather than pinned. This
# stage has no overlay rebase -- `runtime` is FROM pre_runtime -- so one
# deletion here ships.
RUN rm -rf \
        /usr/local/cuda-*/NsightSystems-cli-*/target-linux-*/plugins/efa_metrics \
        /opt/nvidia/nsight-systems-cli/*/target-linux-*/plugins/efa_metrics \
        /opt/nvidia/nsight-compute/*/host/target-linux-*/plugins/efa_metrics && \
    [ -z "$(find /usr/local /opt -xdev -type d -name efa_metrics 2>/dev/null)" ]

{% if device in ("cuda", "xpu", "rocm") %}
# Copy the in-tree VP9 ffmpeg from wheel_builder: versioned shared libs
# (libav*.so*, libsw*.so*) + libvpx + the in-tree CLI binary that imageio targets
# via IMAGEIO_FFMPEG_EXE. On CUDA the upstream ffmpeg was purged above; the XPU
# base ships none. Either way this is the only ffmpeg CLI in the image; the
# video-generation handler (DiffGenerator) encodes libvpx-vp9 with it, and the
# media-ffmpeg runtime wheel links its libav* for frontend video decoding. Same
# pattern as vllm_runtime.Dockerfile.
RUN --mount=type=bind,from=wheel_builder,source=/usr/local/,target=/tmp/usr/local/ \
    mkdir -p /usr/local/lib/pkgconfig && \
    cp -rnL /tmp/usr/local/include/libav* /tmp/usr/local/include/libsw* /usr/local/include/ && \
    cp -nL /tmp/usr/local/lib/libav*.so* /tmp/usr/local/lib/libsw*.so* /usr/local/lib/ && \
    cp -nL /tmp/usr/local/lib/lib*vpx*.so* /usr/local/lib/ 2>/dev/null || true && \
    cp -nL /tmp/usr/local/lib/pkgconfig/libav*.pc /tmp/usr/local/lib/pkgconfig/libsw*.pc /usr/local/lib/pkgconfig/ && \
    cp -nL /tmp/usr/local/bin/ffmpeg /usr/local/bin/ffmpeg && \
    cp -r /tmp/usr/local/src/ffmpeg /usr/local/src/ && \
    ldconfig
ENV IMAGEIO_FFMPEG_EXE=/usr/local/bin/ffmpeg

# Positive codec guard: the shipped ffmpeg MUST expose the VP9 encoder and MUST
# NOT expose any H.264/H.265/AAC/NVENC encoder. A missing/broken copy (no VP9)
# or a codec regression fails the build here rather than at runtime — closing the
# gap where SGLang shipping no encoder passed every PR gate.
{% include "templates/ffmpeg_encoder_guard.Dockerfile" %}

# Frontend video decoding is part of the shipped SGLang CUDA and XPU contract.
# Fail the image build if the runtime wheel was accidentally compiled without it.
{% if target not in ("dev", "local-dev") %}
RUN python3 -c 'from dynamo.llm import MediaDecoder; assert hasattr(MediaDecoder(), "enable_video")'
{% endif %}
{% else %}
ENV IMAGEIO_FFMPEG_EXE=
{% endif %}

{% if device not in ("xpu", "rocm") %}
# Add generic UCX aliases beside NIXL's private libraries so native consumers
# use the same implementation without breaking UCX's $ORIGIN-based core and
# module lookup. The wheel's auditwheel dependency directory is deliberately
# placed first for every process; it contains only hash-mangled dependencies
# plus the two generic UCX aliases. No existing wheel file or ELF metadata is
# modified. Then register NIXL's C API directory with the loader and expose it
# at /opt/dynamo/nixl. Both paths are passed explicitly because the ENV on the
# next line has to name the same two directories.
RUN --mount=type=bind,source=./container/deps/sglang/install_nixl_ucx_compat.sh,target=/tmp/install_nixl_ucx_compat.sh,readonly \
    --mount=type=bind,source=./container/deps/sglang/discover_nixl_ucx_layout.py,target=/tmp/discover_nixl_ucx_layout.py,readonly \
    --mount=type=bind,source=./container/deps/register_nixl_libs.py,target=/tmp/register_nixl_libs.py,readonly \
    bash /tmp/install_nixl_ucx_compat.sh /opt/dynamo/nixl-ucx-compat && \
    python3 /tmp/register_nixl_libs.py --link /opt/dynamo/nixl
ENV LD_LIBRARY_PATH=/opt/dynamo/nixl-ucx-compat:/opt/dynamo/nixl${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
{% endif %}

# Copy tests, deploy and components for CI with correct ownership
COPY --chmod=775 --chown=dynamo:0 tests /workspace/tests
COPY --chmod=775 --chown=dynamo:0 examples /workspace/examples
COPY --chmod=775 --chown=dynamo:0 deploy /workspace/deploy
COPY --chmod=775 --chown=dynamo:0 dev /workspace/dev
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/common /workspace/components/src/dynamo/common
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/frontend /workspace/components/src/dynamo/frontend
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/sglang /workspace/components/src/dynamo/sglang
COPY --chmod=775 --chown=dynamo:0 components/src/dynamo/mocker /workspace/components/src/dynamo/mocker
COPY --chmod=775 --chown=dynamo:0 recipes/ /workspace/recipes/
# The vllm and trtllm images already copy lib/; sglang did not, so its tests had
# no lib/frontend/llm/tests/data/media fixtures and any test needing a local media clip
# could only skip. ~32 MB, negligible here and it keeps the three consistent.
COPY --chown=dynamo:0 lib /workspace/lib
COPY --chmod=664 --chown=dynamo:0 LICENSE /workspace/

# Enable forceful shutdown of inflight requests
ENV SGLANG_FORCE_SHUTDOWN=1

# Setup launch banner in common directory accessible to all users
RUN --mount=type=bind,source=./container/launch_message/runtime.txt,target=/opt/dynamo/launch_message.txt \
    sed '/^#\s/d' /opt/dynamo/launch_message.txt > /opt/dynamo/.launch_screen

{# oneAPI and /opt/venv come through Docker ENV (SETVARS_COMPLETED=1), which every
   process inherits -- do not move this into a bashrc, which only interactive
   shells read. #}
RUN chmod 755 /opt/dynamo/.launch_screen && \
    echo 'cat /opt/dynamo/.launch_screen' >> /etc/bash.bashrc && \
{%- if device == "xpu" %}
    ln -sf /workspace /sgl-workspace/dynamo
{%- elif device == "rocm" %}
{#- No nsys on ROCm; mkdir -p because the ROCm sglang base may not ship /sgl-workspace. #}
    mkdir -p /sgl-workspace && \
    ln -sf /workspace /sgl-workspace/dynamo
{%- else %}
    ln -s /workspace /sgl-workspace/dynamo && \
    NSYS_BIN=$(find /opt/nvidia/nsight-compute -maxdepth 6 -type f -name nsys -executable 2>/dev/null | head -n1) && \
    if [ -n "$NSYS_BIN" ]; then ln -sf "$NSYS_BIN" /usr/local/bin/nsys; \
    else echo "WARNING: no bundled nsys found under /opt/nvidia/nsight-compute"; fi
{% endif %}

{%- if device != "xpu" %}
# Precompile Python bytecode into the image while still root. CI runs tests as
# the non-root `dynamo` user, which cannot write .pyc back to site-packages, and
# the test harness forks a fresh process per test. Without baked .pyc, every test
# process recompiles torch/transformers/sglang from source on first import (~+3.5s
# each), which previously added ~8-10 min to the sglang CI job. This was implicitly
# provided by the now-removed vendored-patch step that ran `import sglang` at build.
RUN SITE_PACKAGES="$(python3 -c 'import site; print(site.getsitepackages()[0])')" && \
    python3 -m compileall -q -j0 "$SITE_PACKAGES" && \
    (python3 -m compileall -q -j0 /sgl-workspace/sglang/python || true)
{%- endif %}

# Belt-and-suspenders guard at the end of the populated runtime stage: fail the
# build if an H.264/H.265/AAC codec *implementation* library appears. The VP9
# ffmpeg (ffmpeg + libav*/libsw* + libvpx) copied above is intentionally
# shipped for the video-encode path, so it is NOT flagged here — the in-tree
# build is VP9-only by construction (wheel_builder's post-build codec-surface
# guard) and the media-codec scan below re-permits it only under /usr/local while
# still catching any stray third-party libav*/ffmpeg. This adds the extra
# non-FFmpeg AAC/H.264 implementation names the scan's deny_globs don't list.
#
# CUDA only, for the same reason as the purge above: this asserts that the purge
# worked, and on XPU there is no purge to assert. Left ungated it would fail that
# build on the base image's own libraries -- which is precisely what happened to
# the first version of this change, where gating the purge alone turned a working
# XPU build into a failing one.
{% if device == "cuda" %}
RUN set -eux; \
    remaining="$(find /usr /opt /workspace /sgl-workspace -xdev \
        \( -type f -o -type l \) \
        \( -name 'libx264*.so*' -o -name 'libx265*.so*' \
        -o -name 'libopenh264*.so*' -o -name 'libfdk-aac*.so*' \
        -o -name 'libfaac*.so*' -o -name 'libvo-aacenc*.so*' \
        -o -name 'libaacplus*.so*' \) -print)"; \
    if [ -n "${remaining}" ]; then \
        echo "ERROR: H.264/H.265/AAC codec libraries remain in the SGLang image:" >&2; \
        echo "${remaining}" >&2; \
        exit 1; \
    fi; \
    python3 -c 'import soundfile, torchaudio; from PIL import Image'
{% endif %}

USER dynamo
ARG DYNAMO_COMMIT_SHA
ENV DYNAMO_COMMIT_SHA=${DYNAMO_COMMIT_SHA}

{% if device == "xpu" %}
CMD ["bash"]
{% elif device == "rocm" %}
{# The ROCm sglang base ships no nvidia_entrypoint.sh. -#}
CMD ["bash", "-c", "source /etc/bash.bashrc && exec bash"]
{% else %}
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]
CMD []
{% endif %}


{# Compliance is skipped for dev/local-dev: those images are not shipped (release
   ships runtime/frontend/operator/planner/snapshot-agent), compliance-extract
   already skips them, and their pre_runtime carries no dynamo venv to scan.
   Also skipped for rocm: the third-party accelerator runtime image is not part
   of an NVIDIA release and its vendored packages are not covered by this
   policy's overrides. Only the compliance stage is skipped; the final runtime
   stage below is still emitted. #}
{% if target not in ("dev", "local-dev") and device != "rocm" %}
{% include "templates/compliance.Dockerfile" %}
{% endif %}


#######################################
########## Final runtime image ########
#######################################

FROM pre_runtime AS runtime
{%- if device == "cuda" %}
# NVDEC (PyNvVideoCodec, added in requirements.sglang.txt) needs the driver
# "video" capability at runtime so libnvcuvid is exposed; without it
# PyNvVideoCodec cannot import. Ensure the K8s pod/runtimeClass does not drop it.
ENV NVIDIA_DRIVER_CAPABILITIES=video,compute,utility
{% endif %}
{% if target not in ("dev", "local-dev") and device != "rocm" %}
COPY --from=licenses /legal /legal
{% endif %}
{% if device not in ("xpu", "rocm") %}
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]
CMD []
{% endif %}
