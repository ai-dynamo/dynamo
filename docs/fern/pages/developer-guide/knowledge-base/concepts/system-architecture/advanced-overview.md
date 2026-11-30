---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Advanced
subtitle: Replace, extend, or use a Dynamo component inside your own stack
---

Most deployments run the whole system and never need these pages. Read them when you want to swap a component for your own, extend one with a plugin, or run one part of Dynamo inside a stack you already have.

| Page | Read it to learn |
|---|---|
| [How Components Connect](how-components-connect.md) | The interfaces between Dynamo components: what each one consumes and produces, and what it needs from the rest of Dynamo. |

Each component section ends with its own extension pages:

- Frontend: [Custom Chat Processors](../../modular-components/frontend/custom-chat-processors.md)
- Router: [Write Custom Routing Strategies](../../modular-components/router/custom-worker-selection.mdx), [Write an Admission Control Plugin](../../modular-components/router/custom-admission-control.md), [Write a KV Hint Plugin](../../modular-components/router/hint-policies.md)
- Engines: [Bring Your Own Engine](../../../advanced-customizations/writing-custom-backends/custom-backend-overview.md)
- Planner: [Write a Planner Plugin](../../modular-components/planner/write-a-planner-plugin.mdx)
