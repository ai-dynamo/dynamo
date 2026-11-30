---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Session Prefix Index
subtitle: Per-session block lineage that outlives engine cache eviction
---

**Experimental.** The session prefix index records each session's block lineage, the ordered blocks of its prompts, in a logical index. The router's KV index forgets a block when the engine evicts it; the session prefix index keeps the lineage after eviction. Nothing in the routing path reads it yet, so turning it on records lineage without changing where requests go.

| Property | Value |
|---|---|
| Flag | `--enable-session-prefix-index` (`DYN_ENABLE_SESSION_PREFIX_INDEX`) |
| Default | Off |
| Updated by | The router's KV indexer, from the same KV events that keep the KV index current |
| Requires | KV events (`--router-kv-events`, the default). With `--no-router-kv-events` the frontend refuses to start. |
| Not supported with | A remote indexer (`--use-remote-indexer`). The frontend refuses to start. |
| Read by | Nothing in the shipped routing path |

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --enable-session-prefix-index
```

Lineage is kept per session ID, so only requests that carry one are recorded. See [Session IDs](../../../../use-cases/agents/session-ids.mdx).

## Related Topics

- [Session Affinity](session-affinity.mdx)
- [Request Classifier and Queue](request-classifier-and-queue.mdx)
- [Configuration and Tuning](configuration-and-tuning.md)
