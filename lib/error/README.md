<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-error

`dynamo-error` defines the structured error contract (`DynamoError`, `ErrorClass`, `ErrorReason`, `PublicDetails`) used across Dynamo components to classify failures once at their source and render consistent HTTP responses (behind the optional `http` feature) at protocol boundaries.
