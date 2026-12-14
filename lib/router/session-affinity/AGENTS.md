# lib/router/session-affinity

`dynamo-session-affinity` is the session affinity stage: it binds a session to a worker and turns that binding into a routing constraint. Hosts outside `lib/router` import through `host`.

## Rules

- **Adding a public item a host needs.** Re-export it by name from `src/host.rs`; that list is the host contract.
- **Changing how a session binds.** Keep the order acquire, commit, release. `try_acquire` returns a `Hold`; the host commits it with the worker it dispatched to; the `AffinityLease` keeps the binding alive until it drops. In `Hard` mode a dispatch to another worker or rank is an error (`validate_dispatch_target`); in `Soft` mode the session rebinds to it (`rebound_target`).
- **Changing what a dispatch is stamped with.** `Hold::stamp_version` returns the version `commit` will publish for the dispatch target, and the worker records it for `apply_recovered_binding` on a router that starts later. A version that `commit` allocates (a new session, a `Soft` rebind) is reserved in `stamp_version` and used by `commit`. A dispatch that leaves the session bound to another worker is not stamped.
- **Changing `apply_replica_update`.** A replica update never replaces an `Initializing` entry. It replaces the target of an unexpired binding only when its `AffinityVersion` is strictly higher (sequence first, then writer id). Every result is a `ReplicaApplyOutcome` variant; add a variant for a new case.
- **Changing replication wire types (`src/wire.rs`: `AffinityBindingEvent`, `SessionAffinityUpdate`, `SessionAffinityUpdateRef`).** Router replicas send them to each other across rolling upgrades. Keep `SessionAffinityUpdateRef` byte-identical to `SessionAffinityUpdate`, give any new field `#[serde(default)]` so an event without it still decodes, and don't rename or remove a field.
- **Adding a transport.** Not here. The table publishes through `AffinityReplicaSink` or attaches to a runtime-free `dynamo_state_sync_core::ReplicaBus` via `attach_replica_bus`; concrete transports live in `dynamo-state-sync` (`EventPlaneSubjectBus`) and `lib/router/kv-router/src/services/common/replica_sync.rs`.
- **Adding a test hook.** Put it behind `#[cfg(any(test, feature = "testing"))]`, beside the existing hooks. No normal dependency may enable `testing`.

## Test

```bash
cargo test -p dynamo-session-affinity --lib
cargo test -p dynamo-router-host --lib session_affinity::   # replication between tables
```
