# syntax=docker/dockerfile:1.7
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Dynamo SGLang runtime + public SGLang (sgl-project/sglang, Inkling-2-Mini support, PR #51926) for the inkling-2-mini
# model (Inkling 2 mini, looped checkpoint). SGLang implements the model natively (inkling2, NVFP4 routed experts
# through DeepGEMM MegaMoE).
# The engine overlay stays Python-only; a separate stage replaces the restricted FFmpeg runtime.
#
# Build (SGLang comes from the public commit pinned by SGLANG_REF below, hash-checked):
#   docker buildx build -f container/inkling-2-mini-rt/Dockerfile --platform linux/amd64,linux/arm64 \
#     -t <registry>/sglang-inkling-2-mini-rt:<tag> .
# A new SGLang revision: change ARG SGLANG_REF and the `ADD --checksum` in the sglang_src stage (the sha256 of
# https://github.com/sgl-project/sglang/archive/<commit>.tar.gz), then SGLANG_REF / SGLANG_REVISION in
# finalize_compliance.py and verify_runtime.py, and the version string in verify_runtime.py. Re-check pyproject pins.
# Drop the overlay entirely once a public SGLang release contains PR #51926.
#
# Stack: torch 2.14.1 (nightly) + sglang-kernel 0.4.11 + sgl-deep-gemm 0.2.9 + tml-renderers 0.4.2
# (the pins in SGLang's python/pyproject.toml at SGLANG_REF). The routed NVFP4 kernel requires expert
# parallelism: run workers with --tp N --ep-size N, N >= 2.
ARG BASE_IMAGE=nvcr.io/nvidia/ai-dynamo/sglang-runtime-nightly@sha256:73f34a17d6ae7b9fd04d2a372e1e533ee375d5c6c054ada6bd0c34a10bf7bb8c
# AUDIT_IMAGE_REFERENCE is only meaningful for the independent_audit_artifact target; the default keeps other targets buildable.
ARG AUDIT_IMAGE_REFERENCE=scratch
# Public SGLang at the merge commit of PR #51926 (Inkling-2-Mini support), first on main to carry it; no release does yet.
ARG SGLANG_REF=48177212585eeaabca4db7e434c00a9c8a7ae604

# The source is platform independent, hence the fixed --platform (no emulation for the arm64 build).
FROM --platform=linux/amd64 ${BASE_IMAGE} AS sglang_src
USER root
ARG SGLANG_REF
ADD --checksum=sha256:7454a2cdbb5126536748a462b86436fed5d9e162b937624d7849541a61a40d33 \
    https://github.com/sgl-project/sglang/archive/${SGLANG_REF}.tar.gz /tmp/sglang.tar.gz
# Only the Python package and the license enter the image. The tree is pinned by the checksum above, so REVISION is the pin.
RUN set -eux; \
    mkdir -p /sglang-src; \
    tar -xzf /tmp/sglang.tar.gz -C /sglang-src --strip-components=1 \
        "sglang-${SGLANG_REF}/python" "sglang-${SGLANG_REF}/LICENSE"; \
    printf '%s\n' "${SGLANG_REF}" > /sglang-src/REVISION

FROM ghcr.io/anchore/syft@sha256:86fde6445b483d902fe011dd9f68c4987dd94e07da1e9edc004e3c2422650de6 AS syft_tools

FROM ${BASE_IMAGE} AS ffmpeg_builder
USER root
ARG MAX_JOBS=8
ADD --checksum=sha256:8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e \
    https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz /tmp/ffmpeg-9.0.2.tar.xz
ADD --checksum=sha256:901747254d80a7937c933d03bd7c5d41e8e6c883e0665fadcb172542167c7977 \
    https://github.com/webmproject/libvpx/archive/refs/tags/v1.14.1.tar.gz /tmp/libvpx-1.14.1.tar.gz
# Reuse the runtime VPX library with its matching public headers.
RUN set -eu; \
    apt-get update && apt-get install -y --no-install-recommends pkg-config; \
    mkdir -p /tmp/vpx /tmp/vpx-pc; \
    tar -xf /tmp/libvpx-1.14.1.tar.gz --strip-components=1 -C /tmp/vpx; \
    printf '%s\n' 'Name: vpx' 'Description: libvpx' 'Version: 1.14.1' \
        'Libs: -L/usr/local/lib -lvpx -lm' 'Cflags: -I/tmp/vpx' > /tmp/vpx-pc/vpx.pc; \
    tar -xf /tmp/ffmpeg-9.0.2.tar.xz -C /tmp; \
    cd /tmp/ffmpeg-9.0.2; \
    PKG_CONFIG_PATH=/tmp/vpx-pc ./configure \
        --prefix=/usr/local --build-suffix=_dynamo \
        --disable-gpl --disable-nonfree --disable-doc --disable-static \
        --disable-autodetect --disable-x86asm --disable-network \
        --disable-bsfs --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb \
        --disable-devices --disable-libdrm --enable-shared --enable-libvpx \
        --disable-encoders --enable-encoder=libvpx_vp9,ppm,rawvideo \
        --disable-decoders --enable-decoder=vp8,vp9,rawvideo \
        --disable-muxers --enable-muxer=mov,mp4,matroska,webm,image2pipe,rawvideo \
        --disable-demuxers --enable-demuxer=mov,matroska,rawvideo \
        --disable-parsers --enable-parser=vp8,vp9 \
        --disable-protocols --enable-protocol=file,pipe,fd; \
    make -j"$MAX_JOBS"; \
    make install DESTDIR=/ffmpeg-root; \
    for name in avcodec avdevice avfilter avformat avutil swresample swscale; do \
        ln -s "lib${name}_dynamo.pc" "/ffmpeg-root/usr/local/lib/pkgconfig/lib${name}.pc"; \
    done; \
    mkdir -p /ffmpeg-root/usr/local/src/ffmpeg; \
    cp /tmp/ffmpeg-9.0.2.tar.xz /ffmpeg-root/usr/local/src/ffmpeg/; \
    cp COPYING.LGPLv2.1 config.h config_components.h ffbuild/config.mak \
        /ffmpeg-root/usr/local/src/ffmpeg/; \
    cp /tmp/vpx/LICENSE /ffmpeg-root/usr/local/src/ffmpeg/LICENSE.libvpx

FROM ${BASE_IMAGE} AS runtime

# The base runs as `dynamo`; the overlay and the toolkit install need root. Restored at the end.
USER root

ARG BASE_IMAGE
ARG SGLANG_REF
ARG SGLANG_KERNEL_VERSION=0.4.11
ARG SGL_DEEP_GEMM_VERSION=0.2.9
ARG TML_RENDERERS_VERSION=0.4.2

LABEL org.opencontainers.image.title="sglang-inkling-2-mini-rt" \
      org.opencontainers.image.revision="${SGLANG_REF}" \
      com.nvidia.inkling-2-mini.sglang-revision="${SGLANG_REF}" \
      com.nvidia.inkling-2-mini.base-image="${BASE_IMAGE}"

# Dependencies SGLang pins and the nightly does not ship. blake3 is new in SGLang since the nightly's 0.5.23 and is imported by
# the OpenAI server path (multimodal cache digest). The rest of SGLang's newer pins (flashinfer 0.7.4, ...) are deliberately NOT
# installed: this overlay keeps the nightly's torch/flashinfer stack, as the validated build did. Revisit if a launch fails on one.
ARG BLAKE3_VERSION=1.0.12
RUN pip install --quiet sglang-kernel==${SGLANG_KERNEL_VERSION} sgl-deep-gemm==${SGL_DEEP_GEMM_VERSION} \
        tml-renderers==${TML_RENDERERS_VERSION} blake3==${BLAKE3_VERSION}

COPY --from=sglang_src --chmod=a+rX,u+w /sglang-src/python /opt/inkling-2-mini/sglang/python
COPY --from=sglang_src --chmod=a+rX /sglang-src/REVISION /sglang-src/LICENSE /opt/inkling-2-mini/sglang/
COPY --chmod=a+rX container/inkling-2-mini-rt/patches /tmp/inkling-2-mini-patches

RUN set -eux; \
    # The SGLang tree is not pip-installed, so it has no generated _version.py.
    SHORT=$(printf '%s' "${SGLANG_REF}" | cut -c1-8); \
    printf '__version__ = "0.5.24.dev0+g%s"\n__version_tuple__ = (0, 5, 24, "dev0", "g%s")\n' "${SHORT}" "${SHORT}" \
        > /opt/inkling-2-mini/sglang/python/sglang/_version.py; \
    # Dynamo frontend: with a JSON response_format the Inkling parser is dropped but special tokens stay visible, so
    # <|content_model_end_sampling|> leaks into the content (invalid JSON). Re-resolve skip_special_tokens.
    D=/opt/sglang/lib/python3.12/site-packages; \
    patch -p1 -d "$D" -i /tmp/inkling-2-mini-patches/dynamo-guided-json-skip-special-tokens.diff; \
    # SGLang: the image placeholder is a -101 sentinel from the SGLang renderer, which cannot cross Dynamo's u32 token
    # transport. The Dynamo frontend renders the checkpoint's chat template, which emits <|unused_200054|> for an image part; accept it.
    # Not in upstream SGLang yet; drop this patch once it is.
    patch -p1 -d /opt/inkling-2-mini/sglang/python -i /tmp/inkling-2-mini-patches/sglang-inkling2-image-placeholder.diff; \
    # The nightly's Dynamo passes data_parallel_rank= to Engine.async_generate; the SGLang engine renamed it routed_dp_rank, so every
    # request fails with a TypeError (HTTP 400). Dynamo main filters the kwargs by signature; this is the equivalent rename for the
    # older Dynamo in the nightly. Drop it once the Dynamo runtime is built from current source on an engine-only base.
    patch -p1 -d "$D" -i /tmp/inkling-2-mini-patches/dynamo-sglang-routed-dp-rank.diff; \
    # Dynamo frontend: with a JSON response_format it drops the reasoning parser, but the engine holds the grammar until
    # thinking ends, so the reasoning lands in the content ahead of the JSON. Keep the parser for the inkling reasoning parser.
    patch -p1 -d "$D" -i /tmp/inkling-2-mini-patches/dynamo-inkling-guided-json-reasoning.diff; \
    python3 -m compileall -q -j0 /opt/inkling-2-mini/sglang/python/sglang; \
    rm -rf /tmp/inkling-2-mini-patches

# Vera Rubin (arm64, sm_107): the image's CUDA 13.0 ptxas/nvcc do not know sm_107a, which Triton and the JIT kernels
# target. Assemble a consistent CUDA 13.4 toolkit under /opt/cuda134-home. arm64 only; B200 (amd64) keeps the image
# toolchain. Mixing a 13.4 nvcc with 13.0 headers does not work, hence the merged include tree. VR recipes set at run time:
#   CUDA_HOME=/opt/cuda134-home  TRITON_PTXAS_BLACKWELL_PATH=/opt/cuda134/nvcc/nvidia/cu13/bin/ptxas
ARG TARGETARCH
RUN set -eux; \
    if [ "${TARGETARCH}" = "arm64" ]; then \
        pip install --quiet --no-deps --target /opt/cuda134/nvcc nvidia-cuda-nvcc==13.4.92; \
        pip install --quiet --no-deps --target /opt/cuda134/nvvm nvidia-nvvm==13.4.92; \
        pip install --quiet --no-deps --target /opt/cuda134/dev nvidia-cuda-crt==13.4.92 nvidia-cuda-runtime==13.4.92 nvidia-cuda-cccl==13.3.5.0.6; \
        H=/opt/cuda134-home; W=/opt/cuda134/nvcc/nvidia/cu13; V=/opt/cuda134/nvvm/nvidia/cu13; D=/opt/cuda134/dev/nvidia/cu13; \
        mkdir -p $H/bin $H/include $H/lib64; \
        for f in $W/bin/*; do ln -s $f $H/bin/$(basename $f); done; \
        ln -s $V/nvvm/bin/cicc $H/bin/cicc; ln -s $V/nvvm $H/nvvm; \
        for T in $D/include $W/include; do [ -d $T ] || continue; for f in $T/*; do b=$(basename $f); [ -e $H/include/$b ] || ln -s $f $H/include/$b; done; done; \
        # The JIT kernels the engine builds at run time (FlashInfer top-k/top-p/min-p sampling) include curand.h, which none of the 13.4 wheels above
        # ships; take it from the torch cu13 wheel. Without it a request that sets top_p/top_k/min_p kills the worker on Vera Rubin.
        for f in /opt/sglang/lib/python3.12/site-packages/nvidia/cu13/include/curand*.h; do b=$(basename $f); [ -e $H/include/$b ] || ln -s $f $H/include/$b; done; \
        for f in /usr/local/cuda-13.0/lib64/*; do ln -s $f $H/lib64/$(basename $f) 2>/dev/null || true; done; \
        ln -s /usr/local/cuda-13.0/targets $H/targets 2>/dev/null || true; \
    fi

# The pinned SGLang tree shadows the image's sglang; the frontend and the workers need the same tree.
ENV PYTHONPATH=/opt/inkling-2-mini/sglang/python

RUN --mount=type=bind,source=container/inkling-2-mini-rt,target=/patch \
    /opt/sglang/bin/python3 /patch/verify_runtime.py snapshot /tmp/inkling-2-mini-before.json

RUN set -eu; \
    uv pip uninstall --python /opt/sglang/bin/python3 easydict sglang-router termplotlib pulp; \
    rm -f /usr/local/bin/ffmpeg /usr/local/bin/ffprobe; \
    for name in avcodec avdevice avfilter avformat avutil swresample swscale; do \
        rm -f /usr/local/lib/lib${name}_dynamo.so* \
            /usr/local/lib/pkgconfig/lib${name}_dynamo.pc \
            /usr/local/lib/pkgconfig/lib${name}.pc; \
        rm -rf /usr/local/include/lib${name}; \
    done; \
    rm -rf /usr/local/src/ffmpeg

COPY --from=ffmpeg_builder /ffmpeg-root/ /
RUN --mount=type=bind,source=container/inkling-2-mini-rt,target=/patch \
    ldconfig && \
    /opt/sglang/bin/python3 /patch/verify_runtime.py check /tmp/inkling-2-mini-before.json && \
    rm /tmp/inkling-2-mini-before.json

RUN --mount=type=bind,from=syft_tools,source=/syft,target=/audit-tools/syft \
    mkdir -p /tmp/inkling-2-mini-shipped && \
    SYFT_GOLANG_SEARCH_REMOTE_LICENSES=true SYFT_LICENSE_CONTENT=all \
    XDG_CACHE_HOME=/tmp/inkling-2-mini-shipped/cache /audit-tools/syft scan dir:/ \
        --select-catalogers installed \
        --exclude './audit-tools/**' --exclude './tmp/inkling-2-mini-shipped/**' \
        --exclude './proc/**' --exclude './sys/**' --exclude './dev/**' \
        --output syft-json=/tmp/inkling-2-mini-shipped/full.syft.json

RUN --mount=type=bind,source=container/compliance,target=/opt/compliance \
    --mount=type=bind,source=container/inkling-2-mini-rt,target=/patch \
    --mount=type=cache,id=inkling-2-mini-license-registry,target=/tmp/compliance-registry,sharing=locked \
    /opt/sglang/bin/python3 /patch/finalize_compliance.py \
        --compliance-root /opt/compliance --arch "${TARGETARCH}" --sglang-ref "${SGLANG_REF}" \
        --patches-dir /patch/patches \
        --shipped-sbom /tmp/inkling-2-mini-shipped/full.syft.json && \
    rm -rf /tmp/inkling-2-mini-shipped

USER dynamo

FROM scratch AS compliance_artifact
COPY --from=runtime /legal/ /

FROM ${AUDIT_IMAGE_REFERENCE} AS audit_runtime
USER root
ARG TARGETARCH
ARG AUDIT_IMAGE_REFERENCE
RUN --mount=type=bind,from=syft_tools,source=/syft,target=/audit-tools/syft \
    test -n "${AUDIT_IMAGE_REFERENCE}" && test "${AUDIT_IMAGE_REFERENCE}" != scratch && \
    mkdir -p /audit-output && \
    XDG_CACHE_HOME=/audit-output/cache /audit-tools/syft scan dir:/ \
        --exclude './audit-tools/**' --exclude './audit-output/**' \
        --exclude './proc/**' --exclude './sys/**' --exclude './dev/**' \
        --source-name "${AUDIT_IMAGE_REFERENCE}" \
        --output cyclonedx-json=/audit-output/full.cdx.json \
        --output syft-json=/audit-output/full.syft.json
RUN --mount=type=bind,source=container/compliance,target=/opt/compliance \
    PYTHONPATH=/opt /opt/sglang/bin/python3 -m compliance.audit_image_sbom \
        --syft-sbom /audit-output/full.cdx.json \
        --our-csv /legal/osrb-deps.csv \
        --base-sbom "/legal/baseline/cuda@0230b7f2-${TARGETARCH}.cdx.json" \
        --image "${AUDIT_IMAGE_REFERENCE}" \
        --report /audit-output/unattributed-components.txt && \
    printf 'Coverage status: UNRESOLVED\nImage: %s\nIndependent completeness findings require review; report-only success is not clearance.\n' \
        "${AUDIT_IMAGE_REFERENCE}" > /audit-output/COVERAGE-STATUS.txt

FROM scratch AS independent_audit_artifact
COPY --from=audit_runtime /audit-output/ /

FROM runtime AS final
