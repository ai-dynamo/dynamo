---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configure the Frontend
subtitle: Set the listen address, TLS, the APIs the frontend serves, request limits, and which workers it discovers
---

The frontend starts with working defaults: plain HTTP on port 8000, the OpenAI-compatible routes for every model its workers register, and every worker it can discover. This page changes the settings most deployments touch. Every option is in the [Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx); routing options are on the [router pages](../router/configuration-and-tuning.md).

## Before You Begin

- A frontend and at least one worker, started with the [CLI quickstart](../../../../cli/getting-started/quickstart.mdx) or deployed on [Kubernetes](../../../../kubernetes/getting-started/quickstart.mdx).
- `curl`, to check each change.

## Set an Option as a Flag or an Environment Variable

Every frontend flag has an environment variable, and a few settings exist only as environment variables. The flag wins when both are set. These two commands start the same frontend:

```bash
python3 -m dynamo.frontend --discovery-backend file --http-port 8030 --router-mode least-loaded
```

```bash
export DYN_HTTP_PORT=8030
export DYN_ROUTER_MODE=least-loaded
python3 -m dynamo.frontend --discovery-backend file
```

On Kubernetes, set the environment variables on the Frontend component's `main` container in your DynamoGraphDeployment:

```yaml
spec:
  components:
  - name: Frontend
    type: frontend
    podTemplate:
      spec:
        containers:
        - name: main
          env:
          - name: DYN_HTTP_BODY_LIMIT_MB
            value: "200"
```

The operator already sets `DYN_HTTP_PORT` and the discovery scope on the frontend; keep its port unless you also change the Service.

## Configure the Frontend

<Steps>
<Step title="Set the listen address and port">

`--http-port` (`DYN_HTTP_PORT`, default `8000`) sets the port. `--http-host` (`DYN_HTTP_HOST`, default `0.0.0.0`) sets the address. `0.0.0.0` accepts IPv4 connections only; on an IPv6-only host, use `--http-host ::`.

```bash
python3 -m dynamo.frontend --discovery-backend file --http-port 8010
curl -s localhost:8010/v1/models
```

</Step>
<Step title="Turn on TLS">

Pass a PEM certificate and key. Both are required:

```bash
python3 -m dynamo.frontend --discovery-backend file --http-port 8443 \
  --tls-cert-path cert.pem --tls-key-path key.pem
curl -s --cacert cert.pem https://localhost:8443/v1/models
```

The port then serves HTTPS only; a plain `http://` request gets no response. To require client certificates (mutual TLS), add `--tls-client-ca-cert-path` with the CA that signs them. These settings cover the client-facing port only, not the internal request and event planes. For certificate rotation and internal TLS, see the [TLS reference](../../../../reference/components/tls-configuration.mdx).

</Step>
<Step title="Choose the APIs the frontend serves">

The OpenAI-compatible routes and the Anthropic Messages routes (`/v1/messages`, `/v1/messages/count_tokens`) turn on by themselves: a route such as `/v1/chat/completions`, `/v1/embeddings` or `/v1/messages` goes live when a worker registers a model that supports it. The other APIs are opt-in:

| API | How to turn it on |
|---|---|
| KServe gRPC v2 | `--kserve-grpc-server`. See [KServe gRPC Frontend](frontend-guide.md). |
| Your own HTTP routes | `--frontend-route-extension`. See [Python Route Extensions](python-route-extensions.md). |

Check the Anthropic route:

```bash
curl -s localhost:8000/v1/messages -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}'
```

The reply is an Anthropic `message` object with `content`, `stop_reason` and `usage`. To point Claude Code or another agent harness at this route, see [Run an Agent on Dynamo](../../../../use-cases/agents/run-an-agent-on-dynamo.md).

For a frontend that serves only text models, `--reject-media` refuses requests that carry images, video or audio before they reach a worker, with status `415` by default.

</Step>
<Step title="Set request limits">

These limits are environment variables only:

| Variable | Default | What it limits |
|---|---|---|
| `DYN_MAX_REQUEST_SIZE_MB` | Unset | Shared limit in MiB for HTTP bodies, TCP frames, KServe gRPC messages and sidecar engine messages. Set on the frontend and workers. |
| `DYN_HTTP_BODY_LIMIT_MB` | `64` | Overrides the shared limit for HTTP bodies in MiB. A larger body gets `413`. TCP also returns `413` for serialized frames above its 32 MiB send limit. To raise that limit, set `DYN_MAX_REQUEST_SIZE_MB` or `DYN_TCP_MAX_MESSAGE_SIZE` on workers first, then on frontends. |
| `DYN_HTTP_OVERLOAD_STATUS_CODE` | `529` | Status returned when admission control rejects a request. Use `503` only for clients that cannot handle `529`. |
| `DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS` | `0` (off) | Interval of keep-alive comments on a quiet stream, for proxies that close idle connections. |
| `DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS` | off | When on, unknown top-level fields on `/v1/chat/completions` and `/v1/completions` are dropped instead of rejected with `400`. |

For example, with a 1 MB cap a 2 MB request is refused:

```bash
DYN_HTTP_BODY_LIMIT_MB=1 python3 -m dynamo.frontend --discovery-backend file --http-port 8010
```

```text
{"message":"Request body exceeds the limit of 1 MB set by DYN_HTTP_BODY_LIMIT_MB","type":"Payload Too Large","code":413}
```

How many requests the frontend admits per worker is set by the router's busy thresholds. See [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md).

</Step>
<Step title="Limit which workers the frontend discovers">

By default the frontend serves every model it finds in discovery. `--namespace` (`DYN_NAMESPACE`) limits it to the workers in one Dynamo namespace, and `--namespace-prefix` (`DYN_NAMESPACE_PREFIX`) to every namespace that starts with a prefix:

```bash
python3 -m dynamo.frontend --discovery-backend file --http-port 8010 --namespace qwen3
curl -s localhost:8010/v1/models
```

Only the models registered in namespace `qwen3` are listed. On Kubernetes the operator sets the prefix to the DynamoGraphDeployment's own namespace, so each deployment's frontend serves only its own workers. To serve several models from one frontend, see [Serve Several Models from One Frontend](serve-several-models.mdx).

</Step>
<Step title="Check the resolved configuration">

`--dump-config-to` writes the configuration the frontend resolved from flags, environment and defaults, with version and system information, to a JSON file:

```bash
python3 -m dynamo.frontend --discovery-backend file --dump-config-to /tmp/frontend-config.json
```

The file's top-level keys are `config`, `dynamo_version`, `environment`, `gpu_info`, `installed_packages`, `runtime_info`, `system_info` and the engine version. Attach it when you report a problem.

</Step>
</Steps>

## Next Steps

- [Verify and Monitor the Frontend](verify-and-monitor-the-frontend.mdx): health checks and metrics.
- [Change the Chat Template](change-the-chat-template.mdx): template defaults that the frontend applies to every request.
- [Tool Calling and Reasoning](../../../../use-cases/tool-calling-and-reasoning/overview.mdx): parsers for tool calls and reasoning output.
- [Expose the Frontend](../../../../kubernetes/model-deployment/expose-the-frontend.md): reach it from outside a Kubernetes cluster.
