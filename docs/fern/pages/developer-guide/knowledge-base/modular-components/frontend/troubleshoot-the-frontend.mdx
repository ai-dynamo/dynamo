---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot the Frontend
subtitle: Fixes for request errors, models missing from /v1/models, and workers that do not register
---

Start from the status code and the error message. The frontend's errors are JSON objects with `message`, `type` and `code`; the `/v1/messages` route uses the Anthropic error format. For tool calls that come back wrong, see [Troubleshooting Tool Calls](../../../../use-cases/tool-calling-and-reasoning/troubleshooting-tool-calls.md).

## Collect Information First

```bash
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/models/<model>/ready
curl -s 'localhost:8000/health?instances=true'
```

These show which models the frontend serves, which worker types each one is missing, and which worker endpoints it discovers. The frontend logs an `http response sent` line for each request, with its `status`. For more detail, restart the frontend with `DYN_LOG=debug`.

## Request Errors

<AccordionGroup>
<Accordion title="404: Model not found">

```json
{"message":"Model not found","type":"Not Found","code":404}
```

No registered worker serves this model name on this route.

- Compare the request's `model` with the IDs in `/v1/models`. The name is the worker's served model name, which can differ from the model path (`--served-model-name`).
- The worker may still be loading. Poll `/v1/models/<model>/ready` until it returns `200`.
- The model may not support this route, for example `/v1/embeddings` for a chat model. The error then says "Model not found" too.
- A frontend started with `--namespace` or `--namespace-prefix` serves only those namespaces.

</Accordion>
<Accordion title="404 with an empty body">

No model the frontend serves supports this route yet, so the route is not active. This happens on every inference route before the first worker registers. Check `/v1/models`; see [Configure the Frontend](configure-the-frontend.mdx#configure-the-frontend) for the opt-in APIs.

</Accordion>
<Accordion title="503: Model is not ready to serve requests yet">

```json
{"message":"Model `decode-only` is not ready to serve requests yet. The deployment may still be starting up or is not fully provisioned. Please retry shortly.","type":"Service Unavailable","code":503}
```

The model is registered, but no namespace has every worker type it needs. `/v1/models/<model>/ready` names the missing type:

```json
{"model":"decode-only","ready":false,"reason":"no namespace has all required worker types live","namespaces":{"dis":{"ready":false,"reason":"missing worker types: prefill", ...}}}
```

In a disaggregated deployment, start the missing prefill or decode workers. While the model is not ready it is left out of `/v1/models`.

</Accordion>
<Accordion title="400: Unsupported parameter(s)">

```json
{"message":"Validation: Unsupported parameter(s): `foo`","type":"Bad Request","code":400}
```

The request has a top-level field the frontend does not accept. Remove it, or start the frontend with `DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS=1` to drop unknown fields on `/v1/chat/completions` and `/v1/completions`. Dynamo-specific fields go under `nvext`; see [NVIDIA Request Extensions](../../../additional-resources/nvidia-request-extensions-nvext.md). Other `Validation:` messages name the field and the limit, for example `Max tokens must not exceed 1048576`.

</Accordion>
<Accordion title="400: Failed to deserialize the JSON body">

```json
{"message":"Failed to deserialize the JSON body into the target type: EOF while parsing a value at line 1 column 9","type":"Bad Request","code":400}
```

The body is not valid JSON, or a field has the wrong type. The message gives the position.

</Accordion>
<Accordion title="415: Expected request with Content-Type application/json">

Add `-H 'Content-Type: application/json'` to the request. A `415` can also come from `--reject-media`, which refuses images, video and audio on a text-only frontend.

</Accordion>
<Accordion title="413: Request body exceeds the limit">

```json
{"message":"Request body exceeds the limit of 1 MB set by DYN_HTTP_BODY_LIMIT_MB","type":"Payload Too Large","code":413}
```

Raise `DYN_HTTP_BODY_LIMIT_MB` (default 64 MiB) on the frontend, or send images as `https://` URLs instead of inline data.

If the error says `Request payload is too large for this deployment`, check the serialized TCP frame size. The frontend rejects frames over 32 MiB by default even when the HTTP body fits. Raise `DYN_MAX_REQUEST_SIZE_MB` (MiB) or `DYN_TCP_MAX_MESSAGE_SIZE` (bytes) on all workers before updating the frontend. See [Set request limits](configure-the-frontend.mdx#configure-the-frontend).

</Accordion>
<Accordion title="529 or 503 under load">

Admission control rejected the request because every worker was busy. `dynamo_frontend_model_rejection_total` counts these. Add workers or adjust the busy thresholds; see [Request Rejection](../../../../kubernetes/fault-tolerance/request-rejection.md). `DYN_HTTP_OVERLOAD_STATUS_CODE` changes the status from `529`.

</Accordion>
<Accordion title="A stream returns 200, then an error event">

The frontend sends a streaming response's `200` before the worker produces anything, so a failure after that arrives as an error event inside the stream. Clients must check for it. To return early failures as an HTTP error status instead, set `DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS`, for example `500`. See [Streaming errors](../../../../reference/components/frontend-configuration.mdx#streaming-errors).

</Accordion>
</AccordionGroup>

## A Model Is Missing from /v1/models

<AccordionGroup>
<Accordion title="Frontend log: Model materialization failed; scheduling retry">

```text
WARN dynamo_llm::discovery::controller: Model materialization failed; scheduling retry group=["private-qwen", ...] attempt=1 retry_ms=1000 error="fetching http://<worker-ip>:<system-port>/v1/metadata/priv/backend/generate/private-qwen/_base/config.json returned status 500 Internal Server Error"
```

The frontend needs each model's config, tokenizer and chat template files, but not its weights. A worker with a system port (`DYN_SYSTEM_PORT`) serves them from `/v1/metadata/...` on that port, and the frontend retries with backoff until the fetch succeeds. Check that:

- the frontend can reach the worker's system port;
- the worker can still read the files at its `--model-path` (a `500` means it cannot).

This works for Hugging Face model IDs and local directories alike, so the frontend needs neither Hub access nor a copy of the model. A worker without a system port, or with `DYN_SELF_HOST_METADATA=0`, does not serve the files. The frontend then downloads a Hugging Face model from the Hub itself, and for a local directory it needs the directory at the same path, or passed with its own `--model-path`.

</Accordion>
<Accordion title="Worker stops: a different model is already registered there">

```text
Cannot register model 'Qwen/Qwen3-0.6B' on endpoint 'dynamo/backend/generate': a different model 'Qwen/Qwen2.5-0.5B-Instruct' is already registered there
```

Two workers registered different models on one endpoint. Give each model its own namespace; see [Serve Several Models from One Frontend](serve-several-models.mdx).

</Accordion>
</AccordionGroup>

## Warnings You Can Ignore

<AccordionGroup>
<Accordion title="Worker: Server download failed ... invalid compression flag">

```text
WARN dynamo_llm::hub: Server download failed for model 'Qwen/Qwen2.5-0.5B-Instruct': gRPC error: status: Internal, message: "protocol error: received message with invalid compression flag: 123 (valid flags are 0 and 1) ..."
```

Without `MODEL_EXPRESS_URL`, a worker asks a Model Express server on `localhost:8001` for the model, then downloads it directly. If a frontend listens on port 8001 on the same host, the worker reaches the frontend instead and logs this. The download still succeeds. Use another frontend port, or see [Model Express](../model-express/overview.mdx) to run a real server.

</Accordion>
<Accordion title="Tokenizer fallback warnings">

With `--tokenizer fastokens` or `basetenkenizer`, a tokenizer that the backend cannot load falls back to HuggingFace with a warning. See [Tokenizer](tokenizer.md).

</Accordion>
</AccordionGroup>

## Related Topics

- [Verify and Monitor the Frontend](verify-and-monitor-the-frontend.mdx)
- [Configure the Frontend](configure-the-frontend.mdx)
- [Frontend Configuration Reference](../../../../reference/components/frontend-configuration.mdx)
