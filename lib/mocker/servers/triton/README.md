<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# `dynamo-triton-mocker`

Minimal KServe v2 gRPC mocker used by the Dynamo Triton sidecar tests. Today the service answers `ServerLive`, `ServerReady` and `ModelReady` with `true`, serves a single fixed `ModelInferResponse`, and leaves every other RPC `unimplemented`; a fuller Triton mocker should grow in this crate alongside new test scenarios.
