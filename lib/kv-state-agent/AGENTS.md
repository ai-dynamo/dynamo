# lib/kv-state-agent

`dynamo-kv-state-agent` owns the out-of-process KV state agent (`state_agent.rs`), the standalone host behind `python -m dynamo.kv_state_agent` (`state_agent_host.rs`), and the worker-side attachment intent owner (`attachment_owner.rs`).

## Rules

- **Layering.** Sits above `dynamo-backend-common` and `dynamo-state-sync` and must not depend on `dynamo-llm` or any crate above it. `dynamo-backend-common`, Rust sidecars, and mocker servers must not link this crate (`cargo tree -e normal -i dynamo-kv-state-agent -p dynamo-vllm-sidecar` must find nothing).
- **Shared publisher invariants.** Read [`lib/backend-common/src/kv_publisher/AGENTS.md`](../backend-common/src/kv_publisher/AGENTS.md) before changing the agent: it defines which pipeline stages are shared with the legacy publisher and which state-agent differences are intentional.
- **Wire compatibility.** Attachment intents, source/host advertisements, recovery queries, and published KV events cross process boundaries between engines, state agents, and routers. Treat them as cross-process wire contracts under the [N-2 worker/frontend compatibility rules](../llm/AGENTS.md#n-2-worker--frontend-compatibility). Metric names, labels, env vars, and topics are operational contracts.
- **Log targets.** Module-path logs report `dynamo_kv_state_agent::{state_agent, state_agent_host, attachment_owner}` (use `DYN_LOG=dynamo_kv_state_agent=debug`).

## Test

```bash
cargo test -p dynamo-kv-state-agent
cargo tree -p dynamo-kv-state-agent | grep dynamo-llm   # must print nothing
```
