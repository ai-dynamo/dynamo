<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-mocker-engine

`dynamo-mocker-engine` adapts a `dynamo-mocker` scheduler into a runtime token engine, publishing KV events, worker load, forward-pass and native engine metrics, and running disaggregated prefill/decode handoffs over the mocker bootstrap transport.
