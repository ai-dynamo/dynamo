---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Test Fault Handling
subtitle: Kill a worker under load, stop one gracefully, and disconnect a client, then confirm what Dynamo did each time
---

This page walks through the three failures a deployment sees most often: a worker that dies, a worker that is told to stop, and a client that goes away. For each one, you cause the failure on purpose and read the frontend and worker metrics that show how Dynamo handled it. Everything runs on one machine with CPU-only [Mocker](../../../../cli/operations/simulation-with-dynosim/mocker-live-simulation.mdx) workers, so you can check the frontend's behavior before you spend GPU time.

| Failure | Mechanism under test | Expected result |
|---|---|---|
| A worker process is killed | [Request migration](request-migration-architecture.md) | Every stream finishes; the frontend counts one migration per interrupted request |
| A worker receives `SIGTERM` | [Graceful shutdown](graceful-shutdown-architecture.md) | The worker leaves discovery and stops cleanly. A Mocker worker finishes its streams and nothing migrates; an engine worker ends streams still running after its grace period, and they migrate |
| A client disconnects mid-stream | [Request cancellation](request-cancellation-architecture.md) | The frontend and the worker each count one cancellation, and the worker stops the request |

To configure these mechanisms in a Kubernetes deployment, see [Request Migration](../../../../kubernetes/fault-tolerance/request-migration.md) and [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md). To run Dynamo's own fault tolerance test suite against real engines, see [Fault Tolerance Testing](fault-tolerance-testing.md).

## Prerequisites

- Dynamo installed in a Python environment on Linux. See [Install Dynamo](../../../../cli/installation/install-dynamo.mdx).
- `curl`, and access to Hugging Face to download the `Qwen/Qwen3-0.6B` tokenizer.

The commands use file-based discovery, so etcd and NATS are not needed. Run them from one shell in an empty directory; each process writes its log to a file there.

## Start a Frontend and Two Workers

<Steps>
<Step title="Start the frontend with migration on">

```bash
python3 -m dynamo.frontend --http-port 8000 --discovery-backend file --migration-limit 3 > frontend.log 2>&1 &
echo $! > frontend.pid
```

`--migration-limit 3` lets the frontend move one request to another worker up to three times. Migration is off by default (`0`).

</Step>
<Step title="Start two workers">

```bash
DYN_SYSTEM_PORT=9091 python3 -m dynamo.mocker --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file --speedup-ratio 0.1 > worker-a.log 2>&1 &
echo $! > worker-a.pid
DYN_SYSTEM_PORT=9092 python3 -m dynamo.mocker --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file --speedup-ratio 0.1 > worker-b.log 2>&1 &
echo $! > worker-b.pid
```

`--speedup-ratio 0.1` runs Mocker at a tenth of its modeled speed, so a 500-token response streams for long enough to interrupt. `DYN_SYSTEM_PORT` gives each worker its own `/metrics` port.

</Step>
<Step title="Wait for the model">

```bash
until curl -s localhost:8000/v1/models | grep -q Qwen3-0.6B; do sleep 2; done
curl -s localhost:8000/v1/models
```

```text
{"object":"list","data":[{"id":"Qwen/Qwen3-0.6B","object":"model","created":1795925302,"owned_by":"nvidia","context_window":0}]}
```

</Step>
</Steps>

## Kill a Worker Under Load

<Steps>
<Step title="Start 16 streaming requests">

Define a helper that starts `N` long streaming requests in the background and records their process IDs, then start 16:

```bash
send_streams() {
  rm -rf streams && mkdir streams
  for i in $(seq 1 "$1"); do
    curl -sN localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "Qwen/Qwen3-0.6B",
      "messages": [{"role": "user", "content": "Write a long story."}],
      "max_tokens": 500,
      "stream": true
    }' > streams/$i.out &
    echo $! >> streams/pids
  done
}
send_streams 16
```

</Step>
<Step title="Kill worker A while the streams run">

Check that both workers hold streams, then kill worker A without giving it a chance to clean up:

```bash
sleep 4
curl -s localhost:9091/metrics | grep -E '^dynamo_component_inflight_requests.*"generate"'
curl -s localhost:9092/metrics | grep -E '^dynamo_component_inflight_requests.*"generate"'
kill -9 $(cat worker-a.pid)
```

```text
dynamo_component_inflight_requests{dynamo_component="backend",dynamo_endpoint="generate",dynamo_namespace="dynamo",worker_id="85786ab66f097519"} 9
dynamo_component_inflight_requests{dynamo_component="backend",dynamo_endpoint="generate",dynamo_namespace="dynamo",worker_id="a651b42e76ac4e4f"} 7
```

</Step>
<Step title="Confirm every stream finished">

```bash
wait $(cat streams/pids)
grep -l 'data: \[DONE\]' streams/*.out | wc -l
grep -L '"finish_reason":"length"' streams/*.out
```

The first command prints `16`. The second prints nothing: every stream reached its full `max_tokens` length, including the ones that started on worker A.

</Step>
<Step title="Read the migration counter">

```bash
curl -s localhost:8000/metrics | grep -E '^dynamo_frontend_model_migration_total'
```

```text
dynamo_frontend_model_migration_total{migration_type="new_request",model="Qwen/Qwen3-0.6B"} 5
dynamo_frontend_model_migration_total{migration_type="ongoing_request",model="Qwen/Qwen3-0.6B"} 9
```

The `ongoing_request` count matches the number of streams worker A held when it died (9 in this run). A `new_request` series can also appear: a retry sent to worker A in the moment before the frontend stopped routing to it fails to connect, and the frontend retries it once more on worker B. Each retry uses one of the request's `--migration-limit` attempts, so keep the limit above 1.

The frontend log records each migration, with the number of tokens the new worker continued from:

```bash
grep 'migration retry scheduled' frontend.log | grep -m1 '"disconnected"'
```

```text
INFO http-request: request_span: migration retry scheduled request.attempt=1 migration.is_retry=true migration.reason="disconnected" migration.from_worker_id=18177283760028296414 migration.tokens_completed=68 ...
```

</Step>
</Steps>

With `--migration-limit 0`, the same failure ends each interrupted stream with an error event instead, and the client sees a partial response:

```text
data: {"error":{"message":"Service temporarily unavailable","type":"service_unavailable","code":503}}
data: [DONE]
```

Before you continue, start worker A again and wait until it serves metrics:

```bash
DYN_SYSTEM_PORT=9091 python3 -m dynamo.mocker --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file --speedup-ratio 0.1 > worker-a.log 2>&1 &
echo $! > worker-a.pid
until curl -s localhost:9091/metrics | grep -q '^dynamo_component_inflight_requests.*"generate"'; do sleep 2; done
```

## Stop a Worker Gracefully

<Steps>
<Step title="Start four streaming requests">

```bash
send_streams 4
```

The frontend routes round robin by default, so each worker gets two streams.

</Step>
<Step title="Send SIGTERM to worker A">

```bash
sleep 4
kill -TERM $(cat worker-a.pid)
```

Worker A unregisters from discovery, so the frontend sends it no new requests, and keeps serving the streams it already has.

</Step>
<Step title="Confirm the streams finished without migrating">

```bash
wait $(cat streams/pids)
grep -L '"finish_reason":"length"' streams/*.out
curl -s localhost:8000/metrics | grep -E '^dynamo_frontend_model_migration_total'
grep 'Last endpoint completed' worker-a.log | head -1
```

The first command prints nothing, and the migration counter has not changed since the previous section: worker A finished its two streams itself. Its log shows the drain completing just before it exits:

```text
INFO dynamo_runtime::utils::graceful_shutdown: Last endpoint completed, notifying all waiters
```

</Step>
</Steps>

A Mocker worker waits for its streams for up to `DYN_RUNTIME_GRACEFUL_SHUTDOWN_TIMEOUT_SECS` (default 900 seconds). vLLM, SGLang, and TensorRT-LLM workers behave differently: they leave discovery, keep serving for `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` (default 5 seconds), then end the streams still running with `engine_shutdown`, and with migration on those streams continue on another worker. [Test Fault Handling on Kubernetes](test-fault-handling-on-kubernetes.mdx) shows this with vLLM. In both cases, requests still running when the runtime timeout ends are cancelled and, with migration on, retried on another worker. On Kubernetes, keep this timeout below the pod's `terminationGracePeriodSeconds`; see [Graceful Shutdown](../../../../kubernetes/fault-tolerance/graceful-shutdown.md).

Start worker A again before you continue:

```bash
DYN_SYSTEM_PORT=9091 python3 -m dynamo.mocker --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file --speedup-ratio 0.1 > worker-a.log 2>&1 &
echo $! > worker-a.pid
until curl -s localhost:9091/metrics | grep -q '^dynamo_component_inflight_requests.*"generate"'; do sleep 2; done
```

## Disconnect a Client

<Steps>
<Step title="Drop a stream after three seconds">

```bash
curl -sN --max-time 3 localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen3-0.6B",
  "messages": [{"role": "user", "content": "Write a long story."}],
  "max_tokens": 1000,
  "stream": true
}' > cancelled.out
```

`curl` exits with code 28 when `--max-time` expires and closes the connection.

</Step>
<Step title="Read the cancellation counters">

```bash
curl -s localhost:8000/metrics | grep -E '^dynamo_frontend_model_cancellation_total'
curl -s localhost:9091/metrics | grep -E '^dynamo_component_(cancellation_total|inflight_requests).*"generate"'
curl -s localhost:9092/metrics | grep -E '^dynamo_component_(cancellation_total|inflight_requests).*"generate"'
```

```text
dynamo_frontend_model_cancellation_total{endpoint="chat_completions",model="Qwen/Qwen3-0.6B",request_type="stream"} 1
dynamo_component_cancellation_total{dynamo_component="backend",dynamo_endpoint="generate",dynamo_namespace="dynamo",worker_id="57039999d57cbf3b"} 0
dynamo_component_inflight_requests{dynamo_component="backend",dynamo_endpoint="generate",dynamo_namespace="dynamo",worker_id="57039999d57cbf3b"} 0
dynamo_component_cancellation_total{dynamo_component="backend",dynamo_endpoint="generate",dynamo_namespace="dynamo",worker_id="38f872b9a5cd4bcc"} 1
dynamo_component_inflight_requests{dynamo_component="backend",dynamo_endpoint="generate",dynamo_namespace="dynamo",worker_id="38f872b9a5cd4bcc"} 0
```

The frontend counted the disconnect, the worker that served the stream counted the cancellation signal, and neither worker holds the request any more. The frontend log shows `Stream closed unexpectedly; issuing cancellation`.

</Step>
</Steps>

`dynamo_component_cancellation_total` counts cancellation signals the worker received. Whether the engine stops generating is up to the engine integration. The in-flight gauge returning to `0` right after the disconnect shows that the worker stopped serving the request. See [Request Cancellation Architecture](request-cancellation-architecture.md#metrics).

## Clean Up

```bash
kill $(cat frontend.pid) $(cat worker-a.pid) $(cat worker-b.pid)
rm -rf streams frontend.pid worker-a.pid worker-b.pid
```

## Test With Real Engines

Migration and cancellation start in the frontend and the Dynamo runtime, so killing a worker and disconnecting a client behave the same for every engine; a graceful stop differs as described above; Dynamo's CI runs the same failures against vLLM, SGLang and TensorRT-LLM workers (see [Fault Tolerance Testing](fault-tolerance-testing.md)). To repeat the tests with GPUs, replace each Mocker command with your engine's worker command from [Backends](../../modular-components/backends/overview.md), give each worker its own `DYN_SYSTEM_PORT`, and keep `--discovery-backend file` on every process. Raise `max_tokens` until a response streams for several seconds, so the failure lands mid-stream.

## Troubleshooting

<AccordionGroup>
<Accordion title="Streams fail even though migration is on">

Check the frontend log for `Request migration enabled (limit: 3)` at startup. Migration is skipped for requests with `n > 1` and for guided decoding (structured output); see [Known Limitations](../../../../kubernetes/fault-tolerance/request-migration.md#known-limitations). A request also fails once it has used its migration limit, so a test that kills every worker fails.

</Accordion>
<Accordion title="All streams land on one worker">

The frontend routes round robin by default, so requests split evenly. With a KV-aware router, requests with the same prompt can all go to one worker. Vary the prompt, or check both workers' `dynamo_component_inflight_requests` before you kill one.

</Accordion>
<Accordion title="The stream finished before the kill">

Raise `max_tokens` or lower `--speedup-ratio` so each response streams for longer than the `sleep` before the kill.

</Accordion>
</AccordionGroup>
