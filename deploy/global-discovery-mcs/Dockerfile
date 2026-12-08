# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Image of the Multi-Cluster Services registry: mcs-registry (the
# entrypoint), mcs-controller and mcs-admin, with the CRDs the controller
# needs in /opt/global-discovery-mcs/crds and the third-party notices in
# /legal. Build it from this directory with the compliance build context:
#
#   docker build --build-context compliance=../../container/compliance .
#
# make docker-build passes it, as does build-deploy-component in CI.

ARG DOCKER_PROXY
ARG BASE_IMAGE="library/golang"
ARG BASE_IMAGE_TAG="1.27.4"
FROM ${DOCKER_PROXY}${BASE_IMAGE}:${BASE_IMAGE_TAG} AS base

# Docker buildx automatically provides these
ARG TARGETOS=linux
ARG TARGETARCH

WORKDIR /workspace

# Copy go mod and sum files first for better layer caching
COPY go.mod go.sum ./
RUN go mod download

COPY . .

FROM base AS linter

# Install golangci-lint using go install (builds with the current Go version)
RUN go install github.com/golangci/golangci-lint/v2/cmd/golangci-lint@v2.15.0

# Run linting, integration tests included
RUN golangci-lint run --build-tags integration --timeout=10m

# Test stage: unit tests, the envtest suite and the coverage gate
FROM base AS tester

RUN apt-get update && apt-get install -y --no-install-recommends make && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN make test

FROM base AS builder

# Build metadata linked into the binaries, the same -X flags as LDFLAGS in
# the Makefile. make docker-build and post-merge-ci.yml set them; a plain
# docker build keeps the defaults of internal/version.
ARG VERSION=dev
ARG GIT_HASH=unknown
ARG MODULE=github.com/ai-dynamo/dynamo/deploy/global-discovery-mcs

RUN for cmd in mcs-registry mcs-controller mcs-admin; do \
        CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} \
            go build -trimpath \
                -ldflags="-s -w -X ${MODULE}/internal/version.Version=${VERSION} -X ${MODULE}/internal/version.GitHash=${GIT_HASH}" \
                -o /out/${cmd} ./cmd/${cmd} || exit 1; \
    done

# One CycloneDX SBOM per binary, for the licenses stage below: the three
# mains have different dependency sets (the AWS SDK in mcs-registry and
# mcs-admin, controller-runtime in mcs-controller), and the generator merges
# and dedupes them. cyclonedx-gomod resolves the main module's version via
# git, which the build context does not carry, hence the throwaway commit.
RUN --mount=type=cache,target=/go/pkg/mod,sharing=shared \
    --mount=type=cache,target=/root/.cache/go-build,sharing=shared \
    GOBIN=/usr/local/bin go install github.com/CycloneDX/cyclonedx-gomod/cmd/cyclonedx-gomod@v1.7.0 && \
    git init -q && \
    git -c user.email=build@dynamo -c user.name=build add -A && \
    git -c user.email=build@dynamo -c user.name=build commit -q -m sbom && \
    mkdir -p /sboms && \
    for cmd in mcs-registry mcs-controller mcs-admin; do \
        cyclonedx-gomod app -licenses -json -main ./cmd/${cmd} -output /sboms/${cmd}.cdx.json . || exit 1; \
    done

# The LICENSE and NOTICE files of every module in the cache, in its escaped
# <module>@<version>/ layout, so the notices carry the upstream text instead
# of the SPDX fallback. Non-fatal.
RUN --mount=type=cache,target=/go/pkg/mod,sharing=shared \
    mkdir -p /sbom-go-licenses && cd /go/pkg/mod && \
    find . -path ./cache -prune -o -type f \
        \( -iname 'LICENSE*' -o -iname 'LICENCE*' -o -iname 'COPYING*' \
           -o -iname 'NOTICE*' -o -iname 'UNLICENSE*' \) -print | \
    while IFS= read -r lf; do \
        rel="${lf#./}"; dest="/sbom-go-licenses/$(dirname "$rel")"; \
        mkdir -p "$dest" && cp "$lf" "$dest/" 2>/dev/null || true; \
    done; \
    echo "go license harvest: $(find /sbom-go-licenses -type f 2>/dev/null | wc -l) files"; true

# Third-party module sources for the sources stages; only when
# ENABLE_SOURCE_ARCHIVAL is set (archive_sources of build-deploy-component).
ARG ENABLE_SOURCE_ARCHIVAL=false
RUN --mount=type=cache,target=/go/pkg/mod,sharing=shared \
    if [ "$ENABLE_SOURCE_ARCHIVAL" = "true" ]; then \
        go mod vendor -o /tmp/go-vendor ; \
    else \
        mkdir -p /tmp/go-vendor ; \
    fi

# The runtime image is distroless, so the notices are rendered here: the Go
# NOTICES, the OSRB CSV and the CycloneDX file go to /legal and are checked
# against the license policy. The compliance build context is
# container/compliance. Base-image components are subtracted with the
# per-arch baseline SBOM that build-deploy-component passes as a stem.
FROM ${DOCKER_PROXY}library/python:3.12-slim AS licenses

WORKDIR /
RUN mkdir -p /legal
COPY --from=compliance . /opt/compliance
ENV PYTHONPATH=/opt
COPY --from=builder /sboms /tmp/sboms
COPY --from=builder /sbom-go-licenses /tmp/go-licenses

ARG BASELINE_SBOM_FILE=""
# The Dynamo version, from pyproject.toml; picks the NGC source archive version.
ARG DYNAMO_VERSION=""
ARG TARGETARCH
RUN python3 -m compliance.generators \
    --ecosystem go \
    --go-sbom /tmp/sboms/mcs-registry.cdx.json \
    --go-sbom /tmp/sboms/mcs-controller.cdx.json \
    --go-sbom /tmp/sboms/mcs-admin.cdx.json \
    --go-licenses-dir /tmp/go-licenses \
    --output-dir /legal \
    --policy /opt/compliance/policy/licenses.toml \
    ${BASELINE_SBOM_FILE:+--subtract-sbom /opt/compliance/base_sboms/${BASELINE_SBOM_FILE}-${TARGETARCH}.cdx.json} \
    ${DYNAMO_VERSION:+--source-version ${DYNAMO_VERSION}} \
    -v
RUN python3 -m compliance.policy.validate \
        --policy /opt/compliance/policy/licenses.toml \
        --input /legal/osrb-deps.csv

# The /legal tree alone, for CI to extract.
FROM scratch AS compliance_artifact
COPY --from=licenses /legal/ /

# Third-party Go module sources for the OSRB submission, archived next to the
# image and never copied into it. Empty unless ENABLE_SOURCE_ARCHIVAL is set.
FROM ${DOCKER_PROXY}library/python:3.12-slim AS sources_collect
WORKDIR /
RUN mkdir -p /sources /opt/compliance /opt/go-vendor
COPY --from=compliance . /opt/compliance
ENV PYTHONPATH=/opt
COPY --from=builder /tmp/go-vendor/ /opt/go-vendor/

ARG ENABLE_SOURCE_ARCHIVAL=false
RUN if [ "$ENABLE_SOURCE_ARCHIVAL" = "true" ]; then \
        python3 -m compliance.collect_sources \
            --ecosystem go \
            --output-zip /sources.zip \
            --sources-root /sources \
            --go-vendor-dir /opt/go-vendor \
            -v ; \
    else \
        python3 -c "import zipfile; zipfile.ZipFile('/sources.zip','w').close()" ; \
    fi

FROM scratch AS sources_archive
COPY --from=sources_collect /sources.zip /sources.zip

FROM nvcr.io/nvidia/distroless/go:v4.2.1
WORKDIR /
COPY --from=builder /out/mcs-registry /out/mcs-controller /out/mcs-admin /
COPY config/crd/bases /opt/global-discovery-mcs/crds/
COPY --from=licenses /legal /legal
USER 65532:65532

ENTRYPOINT ["/mcs-registry"]
