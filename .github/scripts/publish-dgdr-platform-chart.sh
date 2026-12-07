#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
umask 077
: "${REGISTRY:?}" "${ACR_USER:?}" "${ACR_PASSWORD:?}" "${SOURCE_SHA:?}" "${PLATFORM_CHART:?}"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version="0.0.0-ci.${SOURCE_SHA}"
oci_repo="oci://${REGISTRY}/ai-dynamo/ci-charts"
registry_config="$work/registry.json"
chart="deploy/helm/charts/platform"

helm repo add bitnami https://charts.bitnami.com/bitnami
helm dependency build "$chart"
helm package "$chart" --version "$version" --destination "$work"
printf '%s\n' "$ACR_PASSWORD" | helm registry login "$REGISTRY" \
  --username "$ACR_USER" --password-stdin --registry-config "$registry_config"
helm push "$work/dynamo-platform-$version.tgz" "$oci_repo" --registry-config "$registry_config"
mkdir "$work/pulled"
helm pull "$oci_repo/dynamo-platform" --version "$version" --destination "$work/pulled" \
  --registry-config "$registry_config"
cmp "$work/dynamo-platform-$version.tgz" "$work/pulled/dynamo-platform-$version.tgz"
mv "$work/pulled/dynamo-platform-$version.tgz" "$PLATFORM_CHART"
