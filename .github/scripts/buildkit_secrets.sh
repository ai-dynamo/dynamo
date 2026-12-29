# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# BuildKit --secret selection shared by the CI image builds and compliance
# exports. Source this file. Each add_* function appends to the bash array
# named by its first argument. Callers decide whether to forward IRSA at all
# and supply their own warning text.

# True when the runner has IRSA credentials: a web identity token file that
# exists and a role ARN.
irsa_credentials_available() {
  [ -n "${AWS_WEB_IDENTITY_TOKEN_FILE:-}" ] \
    && [ -f "${AWS_WEB_IDENTITY_TOKEN_FILE}" ] \
    && [ -n "${AWS_ROLE_ARN:-}" ]
}

# add_irsa_secret_args <array-name> <warning-text>
# Appends the IRSA token and role secrets, or prints <warning-text> as a
# workflow warning when the credentials are not available.
add_irsa_secret_args() {
  local -n _buildkit_irsa_args="$1"
  if irsa_credentials_available; then
    _buildkit_irsa_args+=(--secret "id=aws-web-identity-token,src=${AWS_WEB_IDENTITY_TOKEN_FILE}")
    _buildkit_irsa_args+=(--secret "id=aws-role-arn,env=AWS_ROLE_ARN")
  else
    echo "::warning::$2"
  fi
}

# add_pypi_secret_args <array-name>
# Appends the PyPI proxy secrets when the index URLs and the netrc file are
# all present; otherwise appends nothing.
add_pypi_secret_args() {
  local -n _buildkit_pypi_args="$1"
  if [ -n "${PIP_INDEX_URL:-}" ] \
    && [ -n "${UV_DEFAULT_INDEX:-}" ] \
    && [ -n "${NETRC:-}" ] \
    && [ -f "${NETRC}" ]; then
    _buildkit_pypi_args+=(--secret "id=pip-index-url,env=PIP_INDEX_URL")
    _buildkit_pypi_args+=(--secret "id=uv-default-index,env=UV_DEFAULT_INDEX")
    _buildkit_pypi_args+=(--secret "id=pypi-netrc,src=${NETRC}")
  fi
}
