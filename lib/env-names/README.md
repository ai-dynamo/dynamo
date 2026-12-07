<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-env-names

The names of the environment variables that configure Dynamo, as string constants grouped
by area (`logging`, `runtime`, `llm`, `model`, `router`, and so on), each with its
documentation.

The crate has no dependencies. `dynamo-runtime` re-exports it as
`dynamo_runtime::config::environment_names`.
