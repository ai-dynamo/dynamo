---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Standalone KV Indexer
subtitle: Run the KV cache indexer as an independent HTTP service for querying block state
---

## Overview

The standalone KV indexer (`python -m dynamo.indexer`) is a lightweight service that maintains a radix tree of cached blocks and exposes HTTP endpoints for querying and managing workers.

- It subscribes to ZMQ KV event streams directly from workers.
- It exposes an HTTP API for registration, inspection, and overlap queries.
- It preserves P2P recovery and gap detection/replay for the standalone ZMQ path.
- It indexes device, host-pinned, and disk tier blocks and reports per-tier matches in `/query` responses.

This is distinct from the [Standalone Router](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/router/README.md), which is a full routing service. The standalone indexer provides only the indexing and query layer without routing logic.

For Dynamo-native remote indexing, use `--serve-indexer` on `dynamo.frontend` or `dynamo.router` and `--use-remote-indexer` on consumers instead. That request-plane service reuses the router's existing event ingestion and recovery machinery; it is not implemented by `dynamo.indexer`.

The HTTP API follows the [Mooncake KV Indexer RFC](https://github.com/kvcache-ai/Mooncake/issues/1403) conventions.

`DYN_ROUTER_MIN_INITIAL_WORKERS` is also honored here. When set to a positive integer, the
standalone indexer registers the initial `--workers` entries, attempts `--peers` recovery, and
then waits for that catalog count before binding its HTTP listener. Because `/register` is
unavailable during this wait, the threshold must be met by initial workers, workers recovered
from peers, or a combination of both.

## Model and Routing Group Support

The indexer maintains one radix tree per `(model_name, routing_group)` pair. Workers registered with different model names or routing groups are isolated into separate indexers. Queries against one pair never return scores from another.

- **`model_name`** (required on `/register` and `/query`): Identifies the model. Workers serving different models get separate radix trees.
- **`routing_group`** (optional, defaults to `"default"`): Identifies a statically assigned worker pool within the model. Omit it when the model does not need independently selectable pools.
- **`block_size`** is per-indexer: the first `/register` call for a given `(model_name, routing_group)` sets the block size. Subsequent registrations for the same pair must use the same block size or the request will fail.

## Compatibility

The standalone indexer works with any engine that publishes KV cache events over ZMQ in the expected msgpack format. This includes bare vLLM and SGLang engines, which emit ZMQ KV events natively — no Dynamo-specific wrapper is required.

Events tagged with non-device storage tiers (host-pinned, disk, external) are routed into a lower-tier slot rather than dropped, and surface in `/query` responses as `cpu` / `disk` reach.

## Use Cases

- **Debugging**: Inspect the radix tree state to verify which blocks are cached on which workers.
- **State verification**: Confirm that the indexer's view of KV cache state matches the router's internal state (used in integration tests).
- **Custom routing**: Build external routing logic that queries the indexer for overlap scores and makes its own worker selection decisions.
- **Monitoring**: Observe KV cache distribution across workers without running a full router.
- **Standalone microservice**: Run an indexer independently of the router/frontend when you want direct HTTP inspection and ZMQ-based ingestion.

## P2P Recovery

Multiple indexer replicas can subscribe to the same ZMQ worker endpoints for fault tolerance. When a replica starts (or restarts after a crash), it bootstraps its radix tree state from a healthy peer before processing live events.

### How It Works

1. Workers are registered via `--workers` or `/register`. Each ZMQ listener enters `pending` state and begins its initial subscribe/connect attempt in the background.
2. A 1-second delay biases peer recovery past the slow-joiner window, so the dump covers events that may have occurred before a fresh listener can safely start draining.
3. The indexer tries peers in `--peers` order until it accepts a `/dump`.
4. Dump events populate the radix tree. For translated SGLang sources, normalization state and the raw-event cursor are restored before live ingestion.
5. After recovery completes, the ready gate opens. Any listener whose initial ZMQ connect has already succeeded transitions to `active` and begins draining buffered events; listeners for workers that are still down remain `pending` until they connect.

A peer is rejected if any dumped partition's `block_size` differs from the local size
for the same `(model_name, routing_group)`. This check covers every partition before
importing events or listener state, so rejection preserves existing local data. The
indexer then tries the next peer. If no peer is accepted, the indexer still completes
startup.

### Example: Two-Replica Setup

```bash
# Replica A (first instance, no peers)
python -m dynamo.indexer --port 8090 --block-size 16 \
  --workers "1=tcp://worker1:5557,2=tcp://worker2:5558"

# Replica B (recovers from A on startup)
python -m dynamo.indexer --port 8091 --block-size 16 \
  --workers "1=tcp://worker1:5557,2=tcp://worker2:5558" \
  --peers "http://localhost:8090"
```

Both replicas subscribe to the same workers. Replica B recovers A's tree state on startup, then both independently process live ZMQ events going forward.

### Consistency

Native-ID sources retain a weakly consistent breadth-first snapshot of the radix tree: concurrent writes may race with the traversal. This is acceptable because:

- **Stale blocks** (partially removed branches): live `Remove` events will clean them up.
- **Missing blocks** (partially added branches): live `Stored` events will add them.
- The tree converges to the correct state after live events catch up.

Each partition with translated sources takes its own checkpoint. Its listeners pause between batches while the indexer captures their block mappings, namespaces, and event cursors. Ingestion resumes for that partition before the service serializes the response. Unrelated partitions continue draining their sockets. A listener with no replay endpoint can still lose events if its own checkpoint fills its socket queue.

A translated source with a compatible checkpoint resumes from its saved cursor. Without one, it clears the rank's recovered entries before admitting fresh stores. Registration can wait for the partition's reset queue. Native-only partitions keep their existing recovery behavior.

Dynamo v1.7.1 native snapshots omit cache-group metadata. After restoring one of these snapshots, an indexer can miss an eviction that names only the group ID until a live store identifies the group's type.

Before Dynamo v1.9.0, an indexer matches a vLLM block to requests even when the block's `extra_keys` include a key that requests cannot reproduce, such as a cache salt set outside Dynamo. From v1.9.0, no request matches such a block. An upgraded indexer that restores one of these blocks from the `/dump` of a peer that runs an earlier version can keep the earlier entry after the engine evicts the block, so overlap queries can still report it. To upgrade replicas, list only upgraded replicas in `--peers` (or the selection service's `--indexer-peers`), and start the first upgraded replica without peers so it fills from live events.

When a worker reuses a rank, registration waits for the previous listener to stop and its entries to be removed. Cleanup continues if the caller disconnects. A native worker joining a partition that already uses canonical IDs learns its engine's IDs from fresh stores. The indexer can issue transfer hints once it has the selected source's full native chain.

When scoped registration succeeds, the indexer retires recovered native ranks in that partition that have no local listener. Registered native listeners with indexed blocks, including blocks restored from a peer, still require draining. Independently owned cache entries also remain in the partition. Drain these entries or use a separate `routing_group` before enabling `mm_request_cache_scope`.

Use the same `universal_image_token_id` on every replica of a partition because native rows restored from a peer with a different setting can miss image prefixes until the engine evicts those rows. To change the setting, use a new `routing_group` or restart the replicas without `--peers`.

### Peer Management

Peers can be registered at startup via `--peers` or dynamically via the HTTP API. The peer list is used for recovery only — peers do not synchronize state in real time.

## Building

The service is exposed through the Python bindings package and launched with `python -m dynamo.indexer` after building the bindings with maturin. Feature flags control which capabilities are compiled in:

| Feature | Description |
|---------|-------------|
| `kv-indexer` | Core standalone indexer service path (`python -m dynamo.indexer`: HTTP API, ZMQ listeners, P2P recovery) |
| `kv-indexer-metrics` | Optional `/metrics` endpoint |

### Standalone build

```bash
cd lib/bindings/python && VIRTUAL_ENV=../../../.venv ../../../.venv/bin/maturin develop --uv --features kv-indexer
```

After installation, launch the service from `lib/bindings/python` with
`../../../.venv/bin/python -m dynamo.indexer`.

### Standalone build with metrics

```bash
cd lib/bindings/python && VIRTUAL_ENV=../../../.venv ../../../.venv/bin/maturin develop --uv --features kv-indexer,kv-indexer-metrics
```

This keeps the default `kv-indexer` build lean while still allowing Prometheus metrics when needed.

## CLI

```bash
python -m dynamo.indexer --port 8090 [--threads 4] [--block-size 16 --model-name my-model --routing-group default --workers "1=tcp://host:5557,2:1=tcp://host:5558"] [--peers "http://peer1:8090,http://peer2:8091"]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--block-size` | (none) | KV cache block size for initial `--workers` (required when `--workers` is set) |
| `--port` | `8090` | HTTP server listen port |
| `--threads` | `4` | Number of indexer threads (1 = single-threaded, >1 = thread pool) |
| `--workers` | (none) | Initial workers as `instance_id[:dp_rank]=zmq_address,...` pairs (dp_rank defaults to 0) |
| `--engine-owned-mm-identity` | `false` | Enable [wide-pad exclusion](#multimodal-event-sources) for every initial `--workers` entry. Later HTTP registrations use their own field. |
| `--universal-image-token-id` | unset | Set the [image placeholder token ID](#multimodal-event-sources) for universal hashing on every initial `--workers` entry. Later HTTP registrations use their own field. |
| `--mm-request-cache-scope` | `false` | Enable canonical routing IDs and span translation for initial `--workers` that meet the [routing-label prerequisites](../backends/multimodal.mdx#routing-labels). Later HTTP registrations use their own field. |
| `--idempotent-stores` | `false` | Do not count [repeated block stores](#repeated-block-stores) for every initial `--workers` entry. Set it for SGLang sources. Later HTTP registrations use their own field. |
| `--model-name` | `default` | Model name for initial `--workers` |
| `--routing-group` | `default` | Routing group for initial `--workers` |
| `--peers` | (none) | Comma-separated peer indexer URLs for P2P recovery on startup |
| `--access-log` | (none) | Write one JSON access-log record per request to this file |
| `--trace-id-header` | `x-trace-id` | Request header copied into each access-log record's `trace_id` field |
| `DYN_ZMQ_IO_THREADS` | `4` | Environment variable: I/O threads per shared ZMQ context; KV-event and replay sockets share contexts of up to 1023 sockets each, the libzmq limit |
| `--access-log-local-time` | disabled | Use local time for access-log timestamps instead of UTC |

### Shared Startup Gate

Set `DYN_ROUTER_MIN_INITIAL_WORKERS=<n>` to require at least `<n>` workers before the
standalone indexer, frontend push-router path, and KV router config-ready gate all proceed.
For the standalone indexer, the gate runs before the HTTP listener is bound, so its count can
only be satisfied by initial `--workers` and workers recovered through `--peers`; `/register`
cannot satisfy it. Leave the variable unset or set it to `0` to disable the startup wait.

## HTTP API

### `GET /health` — Liveness check

Returns `200 OK` unconditionally.

```bash
curl http://localhost:8090/health
```

### `GET /metrics` — Prometheus metrics

Returns metrics in Prometheus text exposition format. Available when the Python bindings are built with the `kv-indexer-metrics` feature.

```bash
curl http://localhost:8090/metrics
```

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `dynamo_kvindexer_request_duration_seconds` | Histogram | `endpoint` | HTTP request latency |
| `dynamo_kvindexer_requests_total` | Counter | `endpoint`, `method` | Total HTTP requests |
| `dynamo_kvindexer_errors_total` | Counter | `endpoint`, `status_class` | HTTP error responses (4xx/5xx) |
| `dynamo_kvindexer_models` | Gauge | — | Number of active model+routing-group indexers |
| `dynamo_kvindexer_workers` | Gauge | — | Number of registered worker instances |
| `dynamo_kvindexer_listeners` | Gauge | `status` | Number of ZMQ listeners by status (`pending`, `active`, `paused`, `failed`) |
| `dynamo_kvrouter_kv_cache_events_applied` | Counter | `event_type`, `status` | Primary device-tier KV events applied, partitioned by event type and result |
| `dynamo_kvrouter_kv_cache_event_warnings` | Counter | `warning_kind` | Suspicious-but-valid primary device-tier events, including duplicate STORE content |

The core event counters aggregate process-wide across model and routing-group indexers and
across all indexer threads. A `duplicate_store` warning is not necessarily an error:
peer recovery replay can reapply content already restored from a snapshot. Lower-tier
events and listener transport or replay failures are not represented by these core
event counters; use the standalone service metrics and logs for those paths. These
device-tier-only semantics apply to the standalone indexer. The frontend-embedded
router's component-scoped `dynamo_component_kv_cache_events_applied` counter includes
both device- and lower-tier events. See [KV Indexer Metrics](../../../../reference/observability/metrics-catalog.mdx#kv-indexer-metrics).

### `POST /reopen_logs` — Reopen the access log

Reopen the file configured by `--access-log` after an external log rotation renames or
moves the active file. When access logging is disabled, the endpoint returns the same
successful no-op response.

```bash
curl -X POST http://localhost:8090/reopen_logs
```

Returns:

```json
{"status":"ok"}
```

### `POST /register` — Register an endpoint

Register a ZMQ endpoint for an instance. Each call creates or reuses the indexer for the given `(model_name, routing_group)` pair.
Registration is non-blocking: if the worker is not up yet, the listener is accepted in `pending` state and transitions to `active` once the initial ZMQ connection succeeds.

Repeating `/register` for an existing `instance_id` and `dp_rank` returns an error;
it does not replace the listener or reset its sequence watermark. For worker restarts,
see [Worker Restarts](#worker-restarts).

```bash
# Single model, default routing group
curl -X POST http://localhost:8090/register \
  -H 'Content-Type: application/json' \
  -d '{
    "instance_id": 1,
    "endpoint": "tcp://127.0.0.1:5557",
    "model_name": "llama-3-8b",
    "block_size": 16
  }'

# With an explicit routing group
curl -X POST http://localhost:8090/register \
  -H 'Content-Type: application/json' \
  -d '{
    "instance_id": 2,
    "endpoint": "tcp://127.0.0.1:5558",
    "model_name": "llama-3-8b",
    "routing_group": "customer-a",
    "block_size": 16,
    "dp_rank": 0
  }'
```

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `instance_id` | yes | — | Worker instance identifier |
| `endpoint` | yes | — | ZMQ PUB address to subscribe to |
| `model_name` | yes | — | Model name (used to select the indexer) |
| `block_size` | yes | — | KV cache block size (must match the engine) |
| `routing_group` | no | `"default"` | Worker routing group |
| `dp_rank` | no | `0` | Data parallel rank |
| `replay_endpoint` | no | — | ZMQ ROUTER address for gap replay (e.g. `tcp://host:5560`) |
| `engine_owned_mm_identity` | no | `false` | Boolean: enable [wide-pad exclusion](#multimodal-event-sources) for this source. |
| `universal_image_token_id` | no | unset | Unsigned 32-bit [image placeholder token ID](#multimodal-event-sources) for a source that uses universal image hashes. |
| `mm_request_cache_scope` | no | `false` | Boolean: enable canonical IDs and routing-label translation for a source meeting the [routing-label prerequisites](../backends/multimodal.mdx#routing-labels). |
| `idempotent_stores` | no | `false` | Boolean: do not count [repeated block stores](#repeated-block-stores) for this source. Set it to `true` for SGLang sources. |
| `additional_salt` | no | — | Per-tenant salt (Mooncake RFC #1403 `additionalsalt`, alias accepted). Currently parsed for forward compatibility — engines apply their own salting today. |

For transition compatibility, indexer HTTP inputs also accept a string `tenant_id`, and the
CLI accepts the hidden `--tenant-id` flag. These values are ignored. `routing_group` always
controls worker eligibility; when it is omitted, the endpoint's normal default or all-groups
behavior applies. Responses never include `tenant_id`.

#### Repeated Block Stores

An engine can report a store for the same block more than once. vLLM sends a remove for each store, so the indexer counts the stores and keeps the block until its last copy is removed. SGLang sends one remove per block however many times it stored the block, so a counted block would stay in the index after its only remove. Set `idempotent_stores` to `true` in the registration of each SGLang source. Leave it `false` for vLLM.

```bash
curl -X POST http://localhost:8090/register \
  -H 'Content-Type: application/json' \
  -d '{
    "instance_id": 4,
    "endpoint": "tcp://127.0.0.1:5560",
    "model_name": "Qwen/Qwen3-0.6B",
    "block_size": 16,
    "idempotent_stores": true
  }'
```

For initial `--workers`, the indexer's `--idempotent-stores` flag applies to every listed source. Changing an existing registration requires unregistering it first, as described in [Worker Restarts](#worker-restarts).

#### Multimodal Event Sources

Set `universal_image_token_id` only for a vLLM source that receives precomputed image ranges containing **only placeholder tokens**. Each event must pair the image's 64 lowercase hexadecimal digits with its start offset relative to the block. Use the same release for routers and workers. Leave this setting unset when vLLM expands the prompt itself. The indexer rejects it together with `engine_owned_mm_identity` or `mm_request_cache_scope`.

For these sources, send the local block hashes from [`Request::into_blocks`](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/kv-hashing/README.md) to `/query_by_hash` as signed 64-bit integers with the same bits. An image block with lookahead or a non-placeholder at the reported start cannot match. If the range began in an earlier block, the indexer cannot detect framing tokens there and can infer the wrong image row.

For direct sources using [wide-token SGLang builds](../backends/multimodal.mdx#wide-token-sglang-builds), set `engine_owned_mm_identity` to `true` in each source's registration. The indexer excludes media blocks and their descendants from predicted cache hits. For sources meeting the complete [routing-label and request-namespace contract](../backends/multimodal.mdx#routing-labels), also set `mm_request_cache_scope: true` to enable span translation and canonical IDs. This independent boolean defaults to `false`; wide-pad exclusion alone preserves native text IDs. Leave it `false` for text-only models and for legacy sources whose media tokens already match Dynamo's routing tokens. Like other SGLang sources, these also set [`idempotent_stores`](#repeated-block-stores).

```bash
curl -X POST http://localhost:8090/register \
  -H 'Content-Type: application/json' \
  -d '{
    "instance_id": 3,
    "endpoint": "tcp://127.0.0.1:5559",
    "model_name": "Qwen/Qwen3-VL-2B-Instruct",
    "block_size": 16,
    "engine_owned_mm_identity": true,
    "idempotent_stores": true
  }'
```

The flag depends on the SGLang build, not the model. For initial `--workers`, the indexer's `--engine-owned-mm-identity` flag applies to every listed source. Use separate HTTP registrations for sources with different event formats. Changing an existing registration requires unregistering it first, as described in [Worker Restarts](#worker-restarts).

### `POST /unregister` — Deregister an instance

Remove an instance. Omitting `routing_group` removes the instance from every routing group for the given model; providing it targets one routing group.

```bash
# Remove from all routing groups
curl -X POST http://localhost:8090/unregister \
  -H 'Content-Type: application/json' \
  -d '{"instance_id": 1, "model_name": "llama-3-8b"}'

# Remove from a specific routing group
curl -X POST http://localhost:8090/unregister \
  -H 'Content-Type: application/json' \
  -d '{"instance_id": 1, "model_name": "llama-3-8b", "routing_group": "customer-a"}'

# Remove a specific dp_rank
curl -X POST http://localhost:8090/unregister \
  -H 'Content-Type: application/json' \
  -d '{"instance_id": 1, "model_name": "llama-3-8b", "routing_group": "default", "dp_rank": 0}'
```

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `instance_id` | yes | — | Worker instance to remove |
| `model_name` | yes | — | Model name (identifies the indexer) |
| `routing_group` | no | — | Routing group (omit to remove from every group) |
| `dp_rank` | no | — | Specific dp_rank to remove (omit to remove all) |

### `GET /workers` — List registered instances

Returns all registered workers, optionally filtered by model and routing group.

| Query parameter | Description |
|-----------------|-------------|
| `model_name` | Return only workers registered for this model. Omit to return all models. |
| `routing_group` | Return only workers registered for this routing group. Omit to return all groups. |

```bash
# All workers
curl http://localhost:8090/workers

# Workers for a specific model
curl "http://localhost:8090/workers?model_name=llama-3-8b"

# Workers for a specific model and routing group
curl "http://localhost:8090/workers?model_name=llama-3-8b&routing_group=customer-a"
```

Returns:
```json
[
  {
    "instance_id": 1,
    "source": "zmq",
    "status": "active",
    "model_name": "llama-3-8b",
    "routing_group": "default",
    "block_size": 16,
    "endpoints": {
      "0": "tcp://127.0.0.1:5557",
      "1": "tcp://127.0.0.1:5558"
    },
    "listeners": {
      "0": {
        "endpoint": "tcp://127.0.0.1:5557",
        "status": "active"
      },
      "1": {
        "endpoint": "tcp://127.0.0.1:5558",
        "status": "active"
      }
    }
  }
]
```

| Response field | Description |
|----------------|-------------|
| `instance_id` | Worker instance identifier |
| `source` | Always `"zmq"` for ZMQ-managed workers |
| `status` | Aggregated listener status: `failed > pending > active > paused` |
| `model_name` | Model this worker is registered under |
| `routing_group` | Routing group this worker is registered under |
| `block_size` | KV cache block size for this worker's `(model_name, routing_group)` indexer |
| `endpoints` | Map of `dp_rank → zmq_address` |
| `listeners` | Per-dp_rank listener detail; each entry may include a `last_error` field when the most recent startup or recv-loop attempt failed |

Filters are independent — providing both `model_name` and `routing_group` returns only workers matching both. An empty array is returned (not a 404) when no workers match the filter.

### `POST /query` — Query overlap for token IDs

Given raw token IDs, compute block hashes and return per-instance overlap scores (in matched tokens):

```bash
curl -X POST http://localhost:8090/query \
  -H 'Content-Type: application/json' \
  -d '{"token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], "model_name": "llama-3-8b"}'
```

Returns:
```json
{
  "scores": {"1": {"0": 32}, "2": {"1": 0}},
  "frequencies": [1, 1],
  "instances": {
    "1": {
      "longest_matched": 48,
      "gpu": 32,
      "dp": {"0": 32},
      "cpu": 48,
      "disk": 48
    },
    "2": {
      "longest_matched": 0,
      "gpu": 0,
      "dp": {"1": 0},
      "cpu": 0,
      "disk": 0
    }
  }
}
```

All counts are in **matched tokens** (block overlap count × block size).

- `scores` / `frequencies`: legacy device-tier overlap. `scores` is nested by `instance_id` then `dp_rank`. Preserved for backward compatibility — existing callers do not need to change.
- `instances`: per-instance, per-tier breakdown aligned with [Mooncake RFC #1403](https://github.com/kvcache-ai/Mooncake/issues/1403). See [Per-instance tier breakdown](#per-instance-tier-breakdown) below.

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `token_ids` | yes | — | Token sequence to query |
| `model_name` | yes | — | Model name (selects the indexer) |
| `routing_group` | no | `"default"` | Worker routing group |
| `lora_name` | no | — | LoRA adapter (overrides indexer-level lora_name for this query) |
| `cache_salt` | no | — | Per-request cache salt (Mooncake RFC #1403). The indexer mixes it into hashes computed from `token_ids`; equal tokens with different salts do not match. |

For a worker that serves a hybrid model (attention plus recurrent state), the indexer credits a match only up to a recurrent-state checkpoint that the worker holds. `/query` also leaves out the block that holds the final token of `token_ids`: the engine always computes that token, so a prompt that ends exactly at a block boundary scores one block less on such a worker. Other workers keep their full match.

### `POST /query_by_hash` — Query overlap for pre-computed hashes

```bash
curl -X POST http://localhost:8090/query_by_hash \
  -H 'Content-Type: application/json' \
  -d '{"block_hashes": [123456, 789012], "model_name": "llama-3-8b"}'
```

Same response format as `/query`, including the per-instance `instances` map. Scores are in matched tokens. Block hashes do not give the prompt's length, so this endpoint does not leave out the final token's block for a hybrid worker as `/query` does.

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `block_hashes` | yes | — | Pre-computed block hash array |
| `model_name` | yes | — | Model name (selects the indexer) |
| `routing_group` | no | `"default"` | Worker routing group |
| `cache_salt` | no | — | Must be omitted or `null`. Any string value, including an empty string, returns `400 Bad Request`. |

`block_hashes` are opaque outputs of token hashing, so the indexer cannot apply or verify a salt
after they have been computed. Callers must precompute these hashes with the intended cache salt
and omit `cache_salt` from `/query_by_hash`. Use `/query` when the indexer should compute salted
hashes from tokens server-side.

### Per-instance tier breakdown

Each entry in `instances` is keyed by `instance_id` (as a string) and reports prefix reach across the device, host-pinned, and disk storage tiers:

| Field | Description |
|-------|-------------|
| `gpu` | Tokens matched on the device tier (the longest device-tier prefix for any `dp_rank` of this instance). |
| `dp` | Per-`dp_rank` device-tier match count, as `{rank: tokens}`. |
| `cpu` | Tokens matched through the host-pinned tier. **Cumulative** through the device tier — includes everything counted in `gpu` plus any host-pinned extension. |
| `disk` | Tokens matched through the disk (or external) tier. **Cumulative** through the device → host-pinned walk. |
| `longest_matched` | The maximum of `gpu`, `cpu`, and `disk` — a single "best prefix length" the gateway can sort on. |

Tier counts are cumulative because the lower-tier walk reports each tier's *extension* on top of the previous one. Under a natural offload pipeline (device → host → disk), this guarantees `gpu ≤ cpu ≤ disk` for every instance — lower tiers extend the device-tier prefix rather than shrink it.

Legacy callers that only consume `scores` keep working: those values are equal to each instance's per-`dp_rank` `gpu` count.

### `GET /dump` — Dump all radix tree events

Returns the full radix tree state as a JSON object keyed by `model_name:routing_group`:

```bash
curl http://localhost:8090/dump
```

Returns:
```json
{
  "llama-3-8b:default": {
    "block_size": 16,
    "events": [<RouterEvent>, ...]
  },
  "mistral-7b:customer-a": {
    "block_size": 16,
    "events": [<RouterEvent>, ...]
  }
}
```

Each indexer is dumped concurrently. The `block_size` field lets recovering peers create indexers with the correct block size without requiring `--block-size` on every replica.

### `POST /register_peer` — Register a peer indexer

```bash
curl -X POST http://localhost:8090/register_peer \
  -H 'Content-Type: application/json' \
  -d '{"url": "http://peer:8091"}'
```

### `POST /deregister_peer` — Remove a peer indexer

```bash
curl -X POST http://localhost:8090/deregister_peer \
  -H 'Content-Type: application/json' \
  -d '{"url": "http://peer:8091"}'
```

### `GET /peers` — List registered peers

```bash
curl http://localhost:8090/peers
```

Returns:
```json
["http://peer:8091"]
```

## DP Rank Handling

When a worker registers with the standalone KV indexer (`/register`), it provides an `instance_id`, a ZMQ `endpoint`, and an optional `dp_rank` (defaults to 0). The service spawns one ZMQ listener per registration.

Each incoming `KvEventBatch` may carry an optional `data_parallel_rank` field. If present, it **overrides** the statically-registered `dp_rank` for that batch. This allows a single ZMQ port to multiplex events from multiple DP ranks.

**Caveat**: the registry only tracks dp_ranks from explicit `/register` calls. If an engine dynamically emits batches with a dp_rank that was never registered, the indexer will store those blocks correctly (under the dynamic `WorkerWithDpRank` key), but per-dp_rank deregistration (`/unregister` with `dp_rank`) will not find them. Full-instance deregistration (`/unregister` without `dp_rank`) still cleans up all dp_ranks for a given `worker_id` in the tree via `remove_worker`.

## Gap Detection and Replay

ZMQ PUB/SUB is lossy — messages can be dropped under backpressure or brief disconnects. The indexer detects gaps by tracking the sequence number of each batch: if `seq > last_seq + 1`, a gap is detected.

When a `replay_endpoint` is provided during `/register`, the indexer connects a DEALER socket to the engine's ROUTER socket and requests the missing batches by sequence number. The engine streams back buffered `(seq, payload)` pairs from its ring buffer until an empty-payload sentinel.

If no `replay_endpoint` is configured, gaps are logged as warnings but not recovered.

Deregistration removes the listener's sequence watermark. Re-registering the same worker and
DP rank therefore starts with a fresh watermark; it does not continue incremental replay from
the previous listener's `last_seq`. If the first live batch starts above sequence `0`, a configured
`replay_endpoint` triggers replay from sequence `0` before that live batch is applied. This only
recovers history still retained by the engine. Without a replay endpoint, or when the requested
range is no longer retained, restart with a healthy indexer in `--peers` to recover its startup
snapshot, or perform another full resynchronization before relying on the rebuilt worker state.

## Worker Restarts

A ZMQ reconnect does not identify a new worker or cache-event publisher lifetime.
If the publisher restarts with its sequence reset, an existing listener retains its
watermark and discards batches at or below it. Previously indexed ownership can also
remain stale.

On a worker or publisher restart, call `/unregister` and wait for the response before
calling `/register` with the current worker metadata. For a whole-worker restart,
omit `dp_rank` from `/unregister` to remove all ranks. Apply this lifecycle change to
every indexer replica; peer registration does not propagate worker lifecycle changes.
Serialize lifecycle operations for the same worker.

This sequence requests removal of old cache ownership and starts a fresh sequence
watermark. It does not certify a complete cache view or provide an atomic boundary
against in-flight old events. Registration success and listener status `active` do
not establish that startup events were received or replayed. Recover missing history
before relying on cache overlap, subject to the limits in
[Gap Detection and Replay](#gap-detection-and-replay).

The [standalone selector](standalone-selection.md#worker-restarts) has a different
registration API: updating a schedulable worker reconciles its indexer registration
per rank, keeping listeners whose endpoints did not change, and a restart at the same
address needs `DELETE /workers/{worker_id}` before the new `POST /workers`.

## Limitations

- **Standalone mode is ZMQ only**: Workers must publish KV events via ZMQ PUB sockets.
- **No routing logic**: The indexer only maintains the radix tree and answers queries. It does not track active blocks, manage request lifecycle, or perform worker selection.

## Architecture

### Standalone Mode

![Workers publish KV events from ZMQ PUB sockets. Inside the standalone indexer, ZMQ listeners receive the events and apply them to the indexer map, which keeps one radix tree per model and routing group. An external client registers workers with POST /register; the worker registry then starts a listener for each worker. The client queries cache overlap with POST /query and reads the tree with GET /dump through the HTTP API, which reads the indexer map.](../../../../../assets/img/router-standalone-indexer.svg)

### P2P Recovery Flow

![A new indexer replica B starts with peers configured. It connects its ZMQ SUB sockets to the workers and buffers their events (step 1), waits one second so the peer's tree has moved past that point, then requests GET /dump from healthy replica A (step 2). A returns a radix tree snapshot with block sizes (step 3). B applies the dump (step 4), then unblocks its listeners and applies the buffered events (step 5). B is then ready to serve queries.](../../../../../assets/img/router-indexer-peer-recovery.svg)

## See Also

- **[Mooncake KV Indexer RFC](https://github.com/kvcache-ai/Mooncake/issues/1403)**: Community API standardization for KV cache indexers
- **[Configuration and Tuning](configuration-and-tuning.md)**: Full KV router configuration and tuning
- **[Router Design](router-design.md)**: Architecture and event transport modes
- **[Standalone Router](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/router/README.md)**: Full routing service (routes requests to workers)
