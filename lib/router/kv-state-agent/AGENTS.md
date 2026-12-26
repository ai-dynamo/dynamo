# lib/router/kv-state-agent

`dynamo-kv-state-agent` owns the out-of-process KV state agent (`state_agent`), standalone host behind `python -m dynamo.kv_state_agent` (`state_agent_host`), and worker-side attachment intent owner (`attachment_owner`). Read [`lib/backends/common/src/kv_publisher/AGENTS.md`](../../backends/common/src/kv_publisher/AGENTS.md) before changing shared publisher pipeline invariants.

## Rules

- Attachment intents, source/host advertisements, recovery queries, and published KV events are cross-process wire contracts under the [N-2 worker/frontend compatibility rules](../../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility).

## Test

```bash
cargo test -p dynamo-kv-state-agent
```
