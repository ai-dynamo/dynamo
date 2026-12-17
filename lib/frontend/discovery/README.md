<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-discovery

`dynamo-discovery` implements the frontend's model catalog: `ModelWatcher` admits discovered workers into `WorkerSet` cohorts and builds each set's routed pipeline, while `ModelManager` serves lookups across registered models, routers, shared cache clients, and LoRA adapters.
