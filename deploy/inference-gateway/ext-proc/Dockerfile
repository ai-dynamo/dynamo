# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Dynamo EPP Dockerfile
# 2-stage build: Rust binary → Ubuntu runtime
#
# Pure Rust binary with no CGO bridge. Single compile step.
#
# Build via Makefile (recommended):
#   make image-load
#
# Build manually:
#   docker buildx build \
#     --build-context dynamo=../../.. \
#     -t dynamo/dynamo-epp:dev .

ARG RUST_IMAGE=rust:1.96.1
ARG BASE_IMAGE=ubuntu:24.04

# =============================================================================
# Stage 1: Build Rust EPP binary
# =============================================================================
FROM ${RUST_IMAGE} AS builder

ARG TARGETARCH

# sccache configuration (matches other Dynamo image builds)
ARG USE_SCCACHE
ARG SCCACHE_BUCKET=""
ARG SCCACHE_REGION=""

# protobuf-compiler provides protoc; libprotobuf-dev provides the well-known
# .proto files (google/protobuf/struct.proto etc.) that our vendored Envoy
# protos import. libclang-dev is needed by bindgen (nixl-sys transitive dep).
# libzmq3-dev + pkg-config are needed by the `zmq` crate the in-process
# selection service uses for KV-event and replica-sync sockets.
# python3 runs container/compliance/cargo_sbom.py in the build RUN below.
# cmake builds the static SentencePiece dependency used by dynamo-tokenizers.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    protobuf-compiler \
    libprotobuf-dev \
    libclang-dev \
    libzmq3-dev \
    pkg-config \
    python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /dynamo

# Install sccache using the shared helper
COPY --from=dynamo container/use-sccache.sh /tmp/use-sccache.sh
RUN if [ "$USE_SCCACHE" = "true" ]; then \
        /tmp/use-sccache.sh install; \
    fi

ENV SCCACHE_BUCKET=${USE_SCCACHE:+${SCCACHE_BUCKET}} \
    SCCACHE_REGION=${USE_SCCACHE:+${SCCACHE_REGION}}

# Copy Cargo workspace manifests, lockfile, and README. Done before the
# crate sources so a `Cargo.lock` change can re-fetch the registry without
# invalidating the source layer below (paired with the registry cache mount).
COPY --from=dynamo .cargo/ .cargo/
COPY --from=dynamo Cargo.toml Cargo.lock README.md ./

# Copy all local workspace member crates. The build below only compiles the
# crates dynamo-ext-proc transitively depends on; AISimulate resolves from
# crates.io.
COPY --from=dynamo lib/ lib/
COPY --from=dynamo examples/router/custom-policy-example/ examples/router/custom-policy-example/

# Copy the ext-proc crate itself
COPY --from=dynamo deploy/inference-gateway/ext-proc/ deploy/inference-gateway/ext-proc/
COPY --from=dynamo deploy/inference-gateway/sidecar/ deploy/inference-gateway/sidecar/

# Compliance: emits the CycloneDX SBOM for /epp in the build step below.
COPY --from=dynamo container/compliance/cargo_sbom.py /tmp/cargo_sbom.py

# Build the binary
RUN --mount=type=cache,target=/usr/local/cargo/registry,id=cargo-registry-${TARGETARCH} \
    --mount=type=cache,target=/usr/local/cargo/git,id=cargo-git-${TARGETARCH} \
    --mount=type=secret,id=aws-web-identity-token,target=/run/secrets/aws-token \
    --mount=type=secret,id=aws-role-arn,env=AWS_ROLE_ARN \
    export AWS_WEB_IDENTITY_TOKEN_FILE=/run/secrets/aws-token && \
    export SCCACHE_S3_KEY_PREFIX="${SCCACHE_S3_KEY_PREFIX:-rust-epp-${TARGETARCH}}" && \
    if [ "$USE_SCCACHE" = "true" ]; then \
        eval $(/tmp/use-sccache.sh setup-env); \
    fi && \
    cargo build --release -p dynamo-ext-proc && \
    cp target/release/dynamo-ext-proc /epp && \
    case "$TARGETARCH" in \
        arm64) RUST_TARGET=aarch64-unknown-linux-gnu ;; \
        *)     RUST_TARGET=x86_64-unknown-linux-gnu ;; \
    esac && \
    python3 /tmp/cargo_sbom.py \
        --package dynamo-ext-proc \
        --target "$RUST_TARGET" \
        --output /sbom-rust-epp.cdx.json && \
    mkdir -p /rust-licenses && \
    find "${CARGO_HOME:-/usr/local/cargo}/registry/src" -mindepth 2 -maxdepth 2 -type d 2>/dev/null \
    | while IFS= read -r crate; do \
        dest="/rust-licenses/$(basename "$crate")"; \
        for lf in "$crate"/LICENSE* "$crate"/LICENCE* "$crate"/COPYING* "$crate"/NOTICE* "$crate"/UNLICENSE*; do \
            [ -e "$lf" ] || continue; \
            mkdir -p "$dest" && cp "$lf" "$dest/" 2>/dev/null || true; \
        done; \
    done; \
    echo "epp rust license harvest: $(find /rust-licenses -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l) crates with license files" && \
    if [ "$USE_SCCACHE" = "true" ]; then /tmp/use-sccache.sh show-stats "dynamo-ext-proc" || true; fi

# =============================================================================
# Stage 2: Runtime
# =============================================================================
FROM ${BASE_IMAGE}

# libzmq5 is the runtime library for the embedded selector's ZMQ KV-event
# subscriber (harmless if the binary was built HTTP-only).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    libzmq5 \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' ca-certificates)" ge 20260816ubuntu0.24.04.1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /

COPY --from=builder /epp /epp

# Compliance: the SBOM for /epp's crate closure, plus the crates' real LICENSE
# texts, travel in the SAME image as the binary they describe. The frontend
# image copies /epp out of here (container/templates/frontend.Dockerfile) and
# its licenses stage copies these two alongside, so attribution cannot silently
# drift from the binary actually shipped -- a stale layer missing the SBOM fails
# that COPY instead of quietly emitting NOTICES that omit /epp's crates.
COPY --from=builder /sbom-rust-epp.cdx.json /sbom-rust-epp.cdx.json
COPY --from=builder /rust-licenses /rust-licenses

RUN useradd -r -u 65532 -g nogroup nonroot
USER 65532:65534

ENTRYPOINT ["/epp"]
