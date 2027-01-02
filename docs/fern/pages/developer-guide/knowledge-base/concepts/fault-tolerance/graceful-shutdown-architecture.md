---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Graceful Shutdown Architecture
---

This document describes the internals of how Dynamo components handle shutdown signals to ensure in-flight requests complete successfully and resources are properly cleaned up.

This is an architecture reference. For how to tune graceful shutdown for a deployment — grace periods, drain windows, and enabling migration — see the [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md) use-case guide.

## Overview

Backend workers that withdraw endpoints from discovery before shutdown use a grace period to let routing updates propagate.

1. **Routing stops quickly** - Endpoints are unregistered from discovery first
2. **In-flight requests can finish** - Workers keep serving during a short grace period
3. **Endpoints drain** - After the grace period, endpoints are invalidated and optionally wait for in-flight work
4. **Resources are cleaned up** - Engines, connections, and temporary files are released
5. **Pods restart cleanly** - Exit codes signal Kubernetes for proper restart behavior

## Signal Handling

A component can handle these signals itself or let the Python worker decorator handle them.

| Signal | Trigger | Behavior |
|--------|---------|----------|
| `SIGTERM` | Kubernetes pod termination | Graceful shutdown initiated |
| `SIGINT` | Ctrl+C / manual interrupt | Graceful shutdown initiated |

### Implementation

Python components that need a discovery grace period can install their own
handlers at startup with `install_signal_handlers()`. Use this helper only
when the component owns both signals.

```python
from dynamo.common.utils.graceful_shutdown import install_signal_handlers

install_signal_handlers(loop, runtime, endpoints)
```

The first signal schedules `graceful_shutdown_with_discovery()`, which runs
the following steps.

1. Logs the shutdown signal
2. Unregisters all endpoints from discovery
3. Waits for a configurable grace period (`DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS`, default 5s)
4. Awaits the optional `drain_callback` and `pre_shutdown_callback`, in that order
5. Sets `shutdown_event`, if provided, to initiate cancellation of unfinished requests
6. Awaits the optional `cleanup_callback` before runtime teardown
7. Calls `runtime.shutdown()` to initiate runtime shutdown
8. Returns while the runtime waits for request handlers to finish, including with an error (based on `graceful_shutdown` per endpoint)

### Python Workers Using the Decorator

[`@dynamo_worker(register_shutdown=True)`](../../../advanced-customizations/writing-custom-backends/writing-python-workers.md#graceful-shutdown)
installs both handlers. Do not also call `install_signal_handlers()` or
`loop.add_signal_handler()` for these signals. They would replace the
decorator's handlers.

The first signal calls `runtime.shutdown()` immediately, without the discovery
grace period. Once the worker exits, the decorator waits for the runtime's
bounded endpoint drain before running cleanup callbacks.

## Endpoint Draining

`runtime.shutdown()` stops endpoints from accepting new requests. The
`graceful_shutdown` parameter on `serve_endpoint()` controls whether the
runtime waits for that endpoint's in-flight requests.

The runtime waits up to `DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`
(default 900 seconds). If this deadline expires, Dynamo logs the remaining
endpoint count and proceeds with teardown. The decorator uses the same deadline,
so callbacks can run with requests still in flight after a timeout.

### Configuration

When registering an endpoint, the `graceful_shutdown` parameter controls draining behavior:

```python
generate_endpoint.serve_endpoint(
    handler.generate,
    graceful_shutdown=True,  # Wait for all requests to finish
    metrics_labels=[("model", model_name)],
    health_check_payload=health_check_payload,
)
```

| `graceful_shutdown` | Behavior |
|---------------------|----------|
| `True` | Wait for all in-flight requests to complete, bounded by `DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` |
| `False` | Return immediately without waiting for requests |

### Component-Specific Behavior

| Component | Default Behavior | Rationale |
|-----------|------------------|-----------|
| **Frontend** | HTTP request draining | Stop admission while response bodies and upgraded WebSocket tasks complete |
| **Prefill Workers** | `graceful_shutdown=True` | Prefill operations must complete to avoid wasted computation |
| **Decode Workers** | `graceful_shutdown=True` | Decode operations should complete to avoid wasted computation |
| **Router** | `graceful_shutdown=True` | Ensure routing decisions complete |

### Frontend HTTP Draining

The Frontend uses a separate HTTP drain state before it cancels the distributed runtime:

1. Mark the server as draining.
2. Return `503 Service Unavailable` from `/health` and reject new OpenAI-compatible requests with 503.
3. Keep `/live` at `200 OK` so liveness probes do not restart the process while requests drain.
4. Wait for admitted response bodies, including streaming responses, to complete.
5. Continue tracking accepted `/v1/realtime` WebSocket sessions until their tasks exit, even though the HTTP upgrade response has completed.
6. After `DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` expires (default `5` seconds), enter the stopping state and cancel runtime state.

The KServe gRPC frontend drains through the same sequence and timeout. While it drains it reports not ready, rejects new inference RPCs with `UNAVAILABLE`, and ends open streams that are idle. It waits for the RPCs in flight, and cancels the ones still running when the timeout expires.

This separates readiness from liveness: traffic is removed promptly without turning an intentional
drain into a restart loop.

### Migration Integration

Backend workers always use `graceful_shutdown=True`, meaning they wait for in-flight requests to complete until the engine is stopped. Request migration is configured at the **frontend** level via `--migration-limit`:

- When migration is enabled at the frontend, requests interrupted by worker failure or graceful shutdown after grace expires are retried on healthy workers, subject to the retry budget and request limits
- Workers don't need to know about migration configuration - they simply complete their work or signal incomplete streams
- See [Request Migration Architecture](request-migration-architecture.md) for details on how migration works

## Resource Cleanup

After endpoint draining, components clean up their resources in `finally` blocks:

### vLLM Worker Cleanup

```python
finally:
    logger.debug("Cleaning up worker")
    handler.cleanup()
```

The handler's `cleanup()` method:
- Removes temporary directories (LoRA adapters, etc.)
- Releases engine resources

### SGLang Worker Cleanup

```python
def cleanup(self) -> None:
    # Cancel pending consume tasks
    for task in self._consume_tasks:
        if not task.done():
            task.cancel()
    self._consume_tasks.clear()

    # Shutdown engine
    self.engine.shutdown()
```

### TensorRT-LLM Worker Cleanup

```python
async def cleanup(self):
    if self._llm:
        try:
            self._llm.shutdown()
        except Exception as e:
            logging.error(f"Error during cleanup: {e}")
        finally:
            self._llm = None
```

## Error-Initiated Shutdown

Workers can initiate graceful shutdown when fatal errors occur:

### Engine Health Monitoring (vLLM)

The `VllmEngineMonitor` continuously checks engine health:

```python
async def _check_engine_health(self):
    while True:
        try:
            await self.engine_client.check_health()
            await asyncio.sleep(HEALTH_CHECK_INTERVAL)  # 2 seconds
        except EngineDeadError as e:
            logger.error(f"Health check failed: {e}")
            self._shutdown_engine()
            self.runtime.shutdown()
            os._exit(1)
```

Configuration:
- `HEALTH_CHECK_INTERVAL`: 2 seconds between checks
- `ENGINE_SHUTDOWN_TIMEOUT`: 30 seconds max for engine shutdown

### Fatal Error Handling (TensorRT-LLM)

```python
async def _initiate_shutdown(self, error: Exception):
    logging.warning(f"Initiating graceful shutdown due to: {error}")

    try:
        if self.runtime:
            self.runtime.shutdown()
        if self.engine:
            await self.engine.cleanup()
    except Exception as cleanup_error:
        logging.error(f"Error during graceful shutdown: {cleanup_error}")
    finally:
        logging.critical("Forcing process exit for restart")
        os._exit(1)
```

## Kubernetes Integration

### Pod Termination Flow

1. Kubernetes sends `SIGTERM` to the pod
2. Dynamo initiates graceful shutdown
3. Dynamo operator-created pods have `terminationGracePeriodSeconds` to complete (default: 60s)
4. If not terminated, Kubernetes sends `SIGKILL`

### Health Check Integration

Kubernetes uses health endpoints to determine pod readiness:

- **During shutdown**: Endpoints become unavailable
- **Readiness probe fails**: Traffic stops routing to the pod
- **Graceful draining**: Existing requests have time to complete

## Related Documentation

- [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md) - How to tune grace periods and drain windows (use-case guide)
- [Request Migration Architecture](request-migration-architecture.md) - How requests migrate during shutdown
- [Request Cancellation Architecture](request-cancellation-architecture.md) - Canceling in-flight requests
- [Health Check Reference](../../../../reference/observability/health-checks.mdx) - Liveness and readiness endpoints
- [Test Fault Handling](test-fault-handling.mdx#stop-a-worker-gracefully) - Stop a worker with SIGTERM and confirm it drains
