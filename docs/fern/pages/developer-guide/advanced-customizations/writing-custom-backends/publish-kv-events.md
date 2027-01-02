---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Publish KV Events from a Custom Backend
subtitle: Report cache allocation and eviction events to Dynamo's KV router
---

Publish KV events from a custom inference engine so Dynamo's KV router can track which workers hold
each cached prefix. This guide covers direct publishing and relaying an engine's existing ZeroMQ
(ZMQ) event stream.

> [!NOTE]
> This guide covers lower-level Python workers and custom runtime integrations
> that instantiate `KvEventPublisher` directly. Unified backends should prefer
> `LLMEngine.kv_event_sources()` and let `Worker` construct publishers; see
> [KV event publishing for unified backends](writing-unified-backends.md#python-kv-event-publishing-optional).

## Overview

The KV Router relies on real-time events from backend workers to track which KV cache blocks are stored on each worker. When your custom engine allocates or evicts KV cache blocks, it should publish these events so the router can make optimal routing decisions.

Events are published over the **Dynamo event plane**, a transport-agnostic pub/sub layer that supports both NATS and ZMQ backends (see [Event Plane](../../knowledge-base/concepts/system-architecture/architecture.md#event-plane) for details). The `KvEventPublisher` binding handles all transport concerns — your engine code does not interact with the event plane directly.

`KvEventPublisher` supports two publishing modes:

1. **Direct publishing** — Your engine calls `publish_stored()` / `publish_removed()` to push events directly over the event plane. Simplest approach for custom engines.
2. **ZMQ relay** — For engines that emit raw KV events over a ZMQ socket (like SGLang and vLLM). The publisher subscribes to the ZMQ endpoint and relays events to the event plane automatically.

## Event Types

The KV cache supports three event types:

| Event Type | Description | When to Publish |
|------------|-------------|-----------------|
| `BlockStored` | New blocks added to cache | After KV cache allocation succeeds |
| `BlockRemoved` | Blocks evicted from cache | When blocks are evicted or freed |
| `AllBlocksCleared` | All blocks removed | On cache reset or worker restart |

### Event Structure

Each event contains:
- **`event_id`**: Monotonically increasing identifier per worker (managed internally by the publisher)
- **`dp_rank`**: Data parallel rank (0 if DP not enabled)
- **`data`**: One of `Stored`, `Removed`, or `Cleared`

For `BlockStored` events:
- **`token_ids`**: List of token IDs for the stored blocks
- **`block_hashes`**: List of **sequence block hashes** from the engine's block manager. These are cumulative hashes that incorporate all tokens from the start of the sequence up to and including the current block (not just the tokens within that block). This enables prefix matching across requests.
- **`num_block_tokens`**: Number of tokens per block (should all equal `kv_block_size`)
- **`parent_hash`**: Hash of the parent block. Required for all blocks except the first block in a sequence (which has no parent).
- **`lora_name`**: LoRA adapter name string (omit or `None` for base model). When set, the adapter name is incorporated into block hash computation so that blocks for different LoRA adapters (or the base model) are never conflated.

For `BlockRemoved` events:
- **`block_hashes`**: List of sequence block hashes being evicted

## Direct Publishing (Recommended for Custom Engines)

Call `publish_stored()` and `publish_removed()` directly from your engine code. The publisher handles event IDs, serialization, and transport.

![Inside the backend worker, your engine's KV cache manager calls publish_stored() and publish_removed() on Dynamo's KV event publisher, which assigns event IDs and sends the events on the event plane topic kv-events (ZMQ or NATS). The router's KV indexer receives the stored, removed and cleared events.](../../../../assets/img/backends-kv-events-direct.svg)

**When to use:**
- Building a custom inference engine from scratch
- Your engine doesn't have a ZMQ-based event system
- You want the simplest integration path

### Basic Setup

```python
from dynamo.llm import KvEventPublisher

class CustomEnginePublisher:
    def __init__(self, endpoint, block_size: int, dp_rank: int = 0):
        self.block_size = block_size
        self.kv_publisher = KvEventPublisher(
            endpoint=endpoint,
            kv_block_size=block_size,
            dp_rank=dp_rank,
        )

    def on_blocks_stored(self, token_ids: list[int], block_hashes: list[int],
                         parent_hash: int | None = None,
                         lora_name: str | None = None):
        """Call after KV cache blocks are allocated."""
        num_block_tokens = [self.block_size] * len(block_hashes)
        self.kv_publisher.publish_stored(
            token_ids=token_ids,
            num_block_tokens=num_block_tokens,
            block_hashes=block_hashes,
            parent_hash=parent_hash,
            lora_name=lora_name,
        )

    def on_blocks_removed(self, block_hashes: list[int]):
        """Call when KV cache blocks are evicted."""
        self.kv_publisher.publish_removed(block_hashes=block_hashes)
```

### Integration with Your Engine

```python
async def main(runtime):
    # The same endpoint your worker serves and registers with register_model()
    endpoint = runtime.endpoint("dynamo.backend.generate")

    publisher = CustomEnginePublisher(
        endpoint=endpoint,
        block_size=16,  # Match your engine's block size
    )

    def on_prefill_complete(request_id, token_ids, blocks):
        block_hashes = [block.hash for block in blocks]
        publisher.on_blocks_stored(token_ids=token_ids, block_hashes=block_hashes)

    def on_cache_eviction(evicted_blocks):
        block_hashes = [block.hash for block in evicted_blocks]
        publisher.on_blocks_removed(block_hashes=block_hashes)
```

## ZMQ Relay (For Engines with Raw KV Events)

For engines that already publish raw KV events over a ZMQ socket (like SGLang and vLLM), use the same `KvEventPublisher` with a `zmq_endpoint`. The publisher subscribes to the ZMQ socket and relays events to the event plane automatically.

![Inside the backend worker, the engine (a custom engine, SGLang or vLLM) publishes raw KV events on a ZMQ PUB socket such as tcp://127.0.0.1:5557. Dynamo's KV event publisher, created with zmq_endpoint, subscribes to the socket and relays the events on the event plane topic kv-events (ZMQ or NATS). The router's KV indexer receives the stored, removed and cleared events.](../../../../assets/img/backends-kv-events-zmq-relay.svg)

**When to use:**
- Your engine already publishes KV events via ZMQ (like SGLang or vLLM)
- You want to decouple event publishing from your engine's main loop

### Setup

Pass `zmq_endpoint` (and optional `zmq_topic`) to the same `KvEventPublisher`:

```python
from dynamo.llm import KvEventPublisher

kv_publisher = KvEventPublisher(
    endpoint=endpoint,
    kv_block_size=block_size,
    zmq_endpoint="tcp://127.0.0.1:5557",  # Where your engine publishes
    zmq_topic="",                          # Subscribe to all topics
)
```

No further calls to `publish_stored()` / `publish_removed()` are needed — the publisher reads events from the ZMQ socket and forwards them automatically.

### ZMQ Wire Format

The ZMQ message format (compatible with SGLang / vLLM):

| Frame | Description |
|-------|-------------|
| 1 | Topic (empty string for all topics) |
| 2 | Sequence number (8 bytes, big-endian) |
| 3 | Msgpack payload: `[timestamp, [events], dp_rank]` |

Each event in the payload is a dictionary with a `type` field (`BlockStored`, `BlockRemoved`, or `AllBlocksCleared`).

For `BlockStored`:
```python
{
    "type": "BlockStored",
    "block_hashes": [signed_i64, ...],      # Sequence block hashes
    "parent_block_hash": signed_i64 | None,  # Parent hash
    "token_ids": [int, ...],                 # Token IDs
    "block_size": int,                       # Tokens per block
    "lora_name": str | None,                 # LoRA adapter name
}
```

For `BlockRemoved`:
```python
{
    "type": "BlockRemoved",
    "block_hashes": [signed_i64, ...],
}
```

For `AllBlocksCleared`:
```python
{"type": "AllBlocksCleared"}
```

## API Reference

### `KvEventPublisher`

Common constructor parameters:

```python
KvEventPublisher(
    endpoint: Endpoint,
    worker_id: int | None = None,
    kv_block_size: int = 0,            # Required: 0 raises an error
    dp_rank: int = 0,
    enable_local_indexer: bool = False,
    zmq_endpoint: str | None = None,   # Set for relay mode
    zmq_topic: str | None = None,      # Defaults to "" when zmq_endpoint is set
    batching_timeout_ms: int | None = None,
    ...                                # Engine-specific options, described below
)
```

Prefer keyword arguments after `endpoint` to avoid passing the block size as `worker_id`.

| Parameter | Description |
|-----------|-------------|
| `endpoint` | The Dynamo endpoint this worker serves; events are published for its component |
| `worker_id` | Worker ID to publish under (defaults to the endpoint's connection ID) |
| `kv_block_size` | Number of tokens per block (must be > 0, must match your engine) |
| `dp_rank` | Data parallel rank (defaults to 0) |
| `enable_local_indexer` | Enable a worker-local KV indexer for direct overlap queries |
| `zmq_endpoint` | ZMQ endpoint to subscribe to for relay mode (e.g. `"tcp://127.0.0.1:5557"`) |
| `zmq_topic` | ZMQ topic filter (defaults to `""` = all topics) |
| `batching_timeout_ms` | Maximum time in milliseconds to retain compatible events across input lists, capped at 15,000. `None` or `0` flushes at each list boundary; events within a list can still be coalesced. |

The remaining options cover multimodal tokens, recurrent state, lookahead hashing, and a separate
KV-state endpoint. The [type stub](https://github.com/ai-dynamo/dynamo/blob/main/lib/bindings/python/src/dynamo/_core.pyi) describes each one.

#### `publish_stored()`

```python
publish_stored(
    token_ids: list[int],
    num_block_tokens: list[int],
    block_hashes: list[int],
    parent_hash: int | None = None,
    block_mm_infos: list[dict | None] | None = None,
    lora_name: str | None = None,
    is_eagle: bool | None = None,
    cache_salt: str | None = None,
    lookahead_tokens: int | None = None,
)
```

Publish a block-stored event. Event IDs are managed internally. Dynamo incorporates `lora_name` and `cache_salt` into its token hashes to distinguish requests using different adapters or cache namespaces.

If your engine's block hashes also cover tokens after each block, set `lookahead_tokens` to that number and include the extra tokens at the end of `token_ids`. `is_eagle=True` is the legacy equivalent of `lookahead_tokens=1`. An explicit `lookahead_tokens` takes precedence.

#### `publish_removed()`

```python
publish_removed(block_hashes: list[int])
```

Publish a block-removed event. Event IDs are managed internally.

#### `publish_batch()`

```python
publish_batch(events: Sequence[KvStoredEventInput | KvRemovedEventInput])
```

Publish an ordered list of events as one processor input. Each event dictionary has a `type` of `"stored"` or `"removed"`, plus the parameters of `publish_stored()` or `publish_removed()`:

```python
kv_publisher.publish_batch([
    {"type": "removed", "block_hashes": evicted_hashes},
    {
        "type": "stored",
        "token_ids": token_ids,
        "num_block_tokens": [block_size] * len(block_hashes),
        "block_hashes": block_hashes,
        "parent_hash": parent_hash,
    },
])
```

The complete list is deserialized before enqueueing. If an event dictionary lacks a required field or contains an unknown field, the call raises `ValueError` and no events from that list are enqueued.

#### `shutdown()`

```python
shutdown()
```

Stop background tasks (ZMQ listener, event forwarding).

## Best Practices

1. **`kv_block_size` must match** your engine's actual block size.

2. **`parent_hash` is required** for all blocks except the first in a sequence — it links blocks to enable prefix matching.

3. **Block hashes are signed 64-bit integers** in the Python API. The publisher handles conversion internally.

4. **Event ordering is automatic** — the publisher assigns monotonically increasing event IDs. You do not need to track event IDs yourself.

## See Also

- **[Event Plane](../../knowledge-base/concepts/system-architecture/architecture.md#event-plane)**: Transport options (NATS, ZMQ) and configuration
- **[Configuration and Tuning](../../knowledge-base/modular-components/router/configuration-and-tuning.md)**: Router flags, tuning, and production setup
- **[Router Design](../../knowledge-base/modular-components/router/router-design.md)**: Architecture details and event transport modes
