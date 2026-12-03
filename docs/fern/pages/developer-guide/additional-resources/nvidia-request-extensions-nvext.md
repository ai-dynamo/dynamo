---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: NVIDIA Request Extensions (nvext)
---

`nvext` is a top-level JSON object on the request body that provides NVIDIA-specific extensions to the OpenAI-compatible API. `nvext` fields are consumed by the Dynamo frontend, preprocessor, router, and backend workers to control routing, preprocessing, response metadata, scheduling, and engine-level priority.

## Usage

Include `nvext` as a top-level field alongside standard OpenAI-compatible fields:

```json
{
    "model": "my-model",
    "messages": [{"role": "user", "content": "Hello"}],
    "nvext": {
        "greed_sampling": true,
        "extra_fields": ["worker_id", "timing"],
        "agent_hints": {
            "osl": 1024,
            "priority": 5,
            "strict_priority": 1
        }
    }
}
```

## Field Reference

| Field | Type | Default | Consumed By | Description |
|-------|------|---------|-------------|-------------|
| `greed_sampling` | `bool` | `None` | Preprocessor | Forces greedy sampling regardless of other sampling parameters. |
| `use_raw_prompt` | `bool` | `None` | Preprocessor | Bypasses the prompt template and passes the prompt directly to the tokenizer. |
| `annotations` | `string[]` | `None` | Preprocessor | Triggers out-of-band information in the SSE stream via the `event:` field. |
| `backend_instance_id` | `u64` | `None` | Router | Routes the request to a specific backend instance. |
| `token_data` | `u32[]` | `None` | Preprocessor | Pre-tokenized prompt tokens. When present, the frontend skips tokenization. |
| `max_thinking_tokens` | `u32` | `None` | Backend | Maximum thinking tokens allowed (passed through to backends). |
| `cache_salt` | `string` | `None` | Router / supported backends | Namespaces Dynamo KV routing. Supported backends also isolate backend KV-cache reuse; see [Backend support](#backend-support). This is the recommended cache-isolation input. |
| `extra_fields` | `string[]` | `None` | Response builder | Fields to include in the response `nvext`. Supported: `"worker_id"`, `"timing"`, `"monitor_scores_handle"`, `"routed_experts"`, `"engine_data"`, `"stop_reason"`, `"detailed_finish_reason"`, `"prompt_token_ids"`, `"completion_token_ids"`, `"prompt_logprobs"`. |
| `metadata_upload` | object | `None` | SGLang backend | Uploads final cumulative SGLang `meta_info` out of band. The object accepts one required `url` field. Requires an RL-enabled SGLang worker. |
| `prefill_worker_id` | `u64` | `None` | Router | Routes the request to a specific prefill worker (disaggregated serving). |
| `decode_worker_id` | `u64` | `None` | Router | Routes the request to a specific decode worker (disaggregated serving). |
| `dp_rank` | `u32` | `None` | Router/backend | Data-parallel rank for the decode worker. Typically set by EPP routing headers. |
| `prefill_dp_rank` | `u32` | `None` | Router/backend | Data-parallel rank for the prefill worker in disaggregated serving. Typically set by EPP routing headers. |
| `agent_hints` | object | `None` | Router | Per-request hints for scheduling and load balancing. See [Agent Hints](#agent-hints). |

Related root-level Dynamo output option:

| Field | Type | Default | Consumed By | Description |
|-------|------|---------|-------------|-------------|
| `return_tokens_as_token_ids` | `bool` | `false` | Response builder | Formats logprob token strings as `token_id:<id>` instead of decoded text. |

`return_tokens_as_token_ids` only changes returned logprob token display. To stop on
token IDs, pass integer IDs in the normal `stop` array, for example
`"stop": [576]`. Strings such as `"token_id:576"` remain literal string stop
sequences and are not parsed as token IDs.

### Header Overrides

Routing fields can also be set via HTTP headers, which take priority over `nvext` values:

| Header | Overrides |
|--------|-----------|
| `x-dynamo-worker-instance-id` | `backend_instance_id` and `decode_worker_id` |
| `x-dynamo-prefill-instance-id` | `prefill_worker_id` |
| `x-dynamo-dp-rank` | `dp_rank` |
| `x-dynamo-prefill-dp-rank` | `prefill_dp_rank` |
| `x-tenant-id` | `cache_salt` |

> [!WARNING]
> The unprefixed forms (`x-worker-instance-id`, `x-prefill-instance-id`, `x-dp-rank`,
> `x-data-parallel-rank`, and `x-prefill-dp-rank`) are compatibility aliases planned for future
> deprecation. Use the `x-dynamo-*` headers for new integrations.

### Cache salt and tenant isolation

Use `nvext.cache_salt` to namespace KV-cache routing. Dynamo also forwards the salt to supported
backend engines so identical prompts in different namespaces cannot reuse the same backend
KV-cache entries:

```json
{
    "model": "my-model",
    "messages": [{"role": "user", "content": "Hello"}],
    "nvext": {
        "cache_salt": "tenant-a"
    }
}
```

#### Backend support

| Backend | Support | Behavior |
|---------|---------|----------|
| vLLM | Supported | Router matching and backend KV-cache reuse are isolated by salt. |
| TensorRT-LLM | Supported | Router matching and backend KV-cache reuse are isolated by salt. |
| SGLang | Supported for Python text workers | Workers started with `python -m dynamo.sglang` isolate router matching and backend KV-cache reuse in aggregated and disaggregated text generation, including native `/generate`, on supported Dynamo CUDA runtimes. See the [compatibility matrix](../../reference/general/compatibility.mdx) for backend versions. |

SGLang cache salt routing is available in Dynamo development builds that include
[PR #14803](https://github.com/ai-dynamo/dynamo/pull/14803). Updating SGLang alone does not
enable this support. The SGLang sidecar, dedicated multimodal workers, LoRA combinations,
diffusion, and storage extensions do not provide this cache salt isolation guarantee.

Before sending salted requests to SGLang, update all Dynamo SGLang workers and router KV-event
consumers to a build with this support. Unsalted requests continue to work during the upgrade.
The pinned XPU image with SGLang 0.5.11 supports unsalted requests only; salted requests
produce an unsupported-feature error.
Native SGLang `/generate` accepts its top-level `cache_salt` body field as a string; it does not
use `x-tenant-id`. An empty string is treated as absent.

Chat completion and completion requests accept three inputs, in descending precedence:

1. The non-empty `x-tenant-id` HTTP header, intended for gateway-controlled tenant identity.
2. The recommended `nvext.cache_salt` request field.
3. The compatibility top-level `cache_salt` field on chat and completion requests.

Empty strings are treated as absent. In particular, an empty `nvext.cache_salt` falls back to a
non-empty top-level compatibility value. Requests without a salt retain the unsalted hashing and
cache-reuse behavior. Responses and Anthropic Messages accept the first two inputs. Classify and
pooling requests accept only their independent top-level `cache_salt` field. Embeddings requests do
not accept a cache salt.

`DYN_DISABLE_FRONTEND_NVEXT=true` disables non-salt NvExt fields, non-salt routing headers, and
response `extra_fields` on endpoints that support those features. Cache isolation is exempt.
Dynamo continues to use `nvext.cache_salt` and `x-tenant-id` on chat completions, completions,
Responses, and Anthropic Messages. Top-level cache salts remain active on chat completions,
completions, classify, and pooling. On embeddings, classify, and pooling, the switch only drops the
legacy NvExt annotations; these endpoints do not use `x-tenant-id` or the `x-dynamo-*` routing
headers in either mode. The same precedence and empty-value rules apply when NvExt is disabled.
Cache salt is an isolation key, not an authentication or authorization mechanism. Gateways must
still authenticate the tenant identity they place in `x-tenant-id`.

Session identity is header-only. Use the coding-agent headers or Dynamo
session headers described in [Session IDs](../../use-cases/agents/session-ids.mdx);
`nvext` does not accept session identity fields.

When session affinity is enabled with `--router-session-affinity-ttl-secs`, the
router also uses `X-Dynamo-Session-ID` for router-local affinity. See
[Configuration and Tuning](../knowledge-base/modular-components/router/configuration-and-tuning.md#session-affinity)
for routing behavior and TTL settings.

For trace sink configuration and JSONL schema details, see
[Trace an Agent Run](../../use-cases/agents/agent-tracing.md).

## Agent Hints

The `agent_hints` sub-object carries per-request hints that the router uses for scheduling, load balancing, and KV cache optimization.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `priority` | `i32` | `None` | Unified soft request priority. Used for router policy scoring and backend scheduling/eviction. |
| `strict_priority` | `u32` | `None` | Router pending-queue tier for `fcfs`, `lcfs` (synthetic fallback class only), and `wspt` classes. Higher values always precede lower values; see [Priority Scheduling](../../use-cases/agents/priority-scheduling.mdx) for due-time ordering within a tier. Unset is equivalent to `0`. The `edf` queue policy, the default for configured policy classes, ignores it. |
| `osl` | `u32` | `None` | Expected output sequence length (tokens). Used for output block tracking and resource estimation. |
| `speculative_prefill` | `bool` | `false` | When `true`, speculatively prefills the predicted next-turn prompt after the current turn completes to warm the KV cache. |

### `priority`

`priority` is the cross-layer scheduling hint. Higher values mean "more
important" across Dynamo.

When the router queue is active and the request's policy class uses `fcfs` or `wspt`, such as the synthetic class that `--router-queue-threshold` enables, higher-priority requests are shifted earlier in the router queue. An `edf` class, the default for configured policy classes, does not reorder by priority. Once dispatched, Dynamo forwards the same semantic priority to the backend engine for queue ordering, preemption, and KV cache eviction. Dynamo normalizes backend-specific polarity internally, including vLLM's lower-is-higher convention.

For layer-by-layer behavior and backend requirements, see
[Priority Scheduling](../../use-cases/agents/priority-scheduling.mdx).

```json
{
    "nvext": {
        "agent_hints": {
            "priority": 5
        }
    }
}
```

### `strict_priority`

`strict_priority` is an unsigned router-only tier for requests waiting in a
router scheduler queue whose class uses `fcfs`, `lcfs`, or `wspt`. That queue orders
requests by `(strict_priority, due_at, configured_policy_key)`, so FCFS, LCFS, or WSPT
still orders requests within the same tier; see
[Priority Scheduling](../../use-cases/agents/priority-scheduling.mdx) for how due-time
ordering applies within a tier. An `edf` class, the default for configured policy
classes, orders by due time and arrival alone and ignores `strict_priority`. Only the
synthetic fallback class can use `lcfs`, through the router-wide queue policy;
policy-class YAML rejects it.

This field does not change backend engine priority, preempt running work, or
provide ordering across router replicas. It also does not prevent an eligible
new arrival from being admitted directly while other requests are parked.

```json
{
    "nvext": {
        "agent_hints": {
            "strict_priority": 2
        }
    }
}
```

### `osl`

Expected output sequence length — the estimated number of output tokens the request will generate. The router uses this hint in two ways:

1. **Output block tracking**: When `--router-track-output-blocks` is enabled, the router adds placeholder blocks during generation and applies fractional decay based on progress toward `osl`.
2. **Resource estimation**: Helps the router estimate total resource requirements when making routing decisions.

```json
{
    "nvext": {
        "agent_hints": {
            "osl": 1024
        }
    }
}
```

### `speculative_prefill`

When set to `true`, the system speculatively prefills the predicted next-turn prompt after the current assistant turn completes. This is designed for multi-turn agentic workloads where the next request's prefix is predictable.

How it works:

1. As the assistant response streams, the system accumulates the full response text.
2. Once the response finishes, a background task constructs the next-turn prompt by appending the assistant response to the conversation history (with thinking content stripped for non-last turns).
3. The constructed prompt is tokenized and sent as a `max_tokens=1` request to warm the KV cache on a worker.
4. When the actual next request arrives, it benefits from the already-warm KV cache, reducing TTFT.

Warmup rendering retains the current request's tool definitions, tool choice, response format, and effective chat-template arguments, including thinking controls. Cache reuse depends on the next request using compatible settings and on how the formatter renders completed history.

```json
{
    "nvext": {
        "agent_hints": {
            "speculative_prefill": true
        }
    }
}
```

Backend details:

- **SGLang**: Requires [`--enable-priority-scheduling`](../knowledge-base/modular-components/backends/sglang/agents-on-sglang.md#priority-scheduling) for queue ordering and [`--radix-eviction-policy priority`](../knowledge-base/modular-components/backends/sglang/agents-on-sglang.md#priority-based-kv-cache-eviction) for priority-based eviction.
- **vLLM**: Requires [`--scheduling-policy priority`](../knowledge-base/modular-components/backends/vllm/reference-guide.md#priority-scheduling).
- **TensorRT-LLM**: Requires `--trtllm.scheduler_config.waiting_queue_policy priority` for queue ordering. Dynamo maps `priority` onto TensorRT-LLM's 0.0 to 1.0 scale; see [Priority Scheduling](../../use-cases/agents/priority-scheduling.mdx). Priority-based eviction is not supported.

```json
{
    "nvext": {
        "agent_hints": {
            "priority": 5
        }
    }
}
```

## Response Extensions

When the client requests response metadata via `extra_fields`, the response includes an `nvext` object with the requested fields:

| Field | Requested Via | Description |
|-------|---------------|-------------|
| `worker_id` | `extra_fields: ["worker_id"]` | Prefill/decode worker IDs and data parallel ranks that processed the request. After a request migration, these name the workers of the latest attempt. |
| `timing` | `extra_fields: ["timing"]` | Per-request timing information (TTFT, ITL, queue time, etc.). |
| `routed_experts` | `extra_fields: ["routed_experts"]` | Backend-specific routed expert capture payload returned by compatible vLLM and SGLang engines. |
| `engine_data` | `extra_fields: ["engine_data"]` | Opaque backend-provided engine metadata. |
| `stop_reason` | `extra_fields: ["stop_reason"]` | Backend-specific matched stop condition, returned under `nvext` because it is not part of the OpenAI completions schema. Dynamo currently serves this as a response-level field for single-choice requests; supporting `n > 1` will require an indexed per-choice shape. |
| `monitor_scores_handle` | `extra_fields: ["monitor_scores_handle"]` | Identifies the scorer owner and request for [activation monitor score lookups](#activation-monitor-scores). |
| `detailed_finish_reason` | `extra_fields: ["detailed_finish_reason"]` | Dynamo's internal finish reason before OpenAI conversion. Backend-specific values are normalized first. See [Detailed Finish Reason](#detailed-finish-reason). |
| `prompt_token_ids` | `extra_fields: ["prompt_token_ids"]` | Effective single-prompt token sequence used after preprocessing, including pre-tokenized input supplied through the request. Emitted on the final response. |
| `completion_token_ids` | `extra_fields: ["completion_token_ids"]` | Generated token IDs. Requires a single prompt and one generated choice. |
| `prompt_logprobs` | `extra_fields: ["prompt_logprobs"]` | Prompt log probabilities requested with the top-level `prompt_logprobs` field. Emitted on the final response. |
| `token_ids` | Automatic (GAIE Stage 1) | Tokenized prompt for reuse in Stage 2 query-only mode. |

### Activation monitor scores

**Single fixed scorer.** A sidecar-enabled worker sends monitor data to a separate, running scorer.
For SGLang, start `python -m sglang_activation_monitor_sidecar` with a named probe such as
`--monitor cyber=/models/probe`. Launch each Dynamo SGLang worker with
`--activation-monitor-sidecar-probes '[{"name":"cyber","checkpoint":"/models/probe"}]'` and
`--activation-monitor-sidecar-endpoint tcp://scorer-a:5557`. Add
`--activation-monitor-sidecar-input-scores` to collect prompt scores.
See the [upstream SGLang setup instructions](https://github.com/sgl-project/sglang/blob/50b27e929f368245e3bf814d35cdaa562f216bd9/docs/docs/advanced_features/activation_monitors.mdx#L162-L205).

Set `DYN_MONITOR_SCORES_OWNER=a` on workers that export to this scorer. Each owner
identifies one logical score store. For disaggregated serving, use an engine that supports
disaggregated scoring and point each eligible prefill/decode pair at the same store.
SGLang uses the prefill lookup ID for both prompt and generated scores across handoff.

Set the same owner map on every frontend, for example `DYN_MONITOR_SCORES_ENDPOINTS='{"a":"http://scorer-a:8001"}'`.
Setting this variable enables `GET /v1/monitor_scores`. Each value must be a bare HTTP(S) origin
without credentials, a path, a query, or a fragment. Dynamo appends `/v1/monitor_scores`.

**SGLang per-request scorer pool.** To let Dynamo choose a scorer for each request, use an SGLang build with per-request scorer routing. List each scorer’s advertised HTTP **IP and port** (bracket IPv6) and its worker-facing feature socket in `scorers.yaml`.

```yaml
scorers:
  - score_http: 10.0.0.7:8001
    feature_endpoint: tcp://10.0.0.7:5557
    default: true
  - score_http: 10.0.0.8:8001
    feature_endpoint: tcp://10.0.0.8:5557
```

From the Dynamo repository root, render the settings for the worker's `--served-model-name`.

```bash
python3 examples/backends/sglang/deploy/render_scorer_pool.py --model my-model scorers.yaml > scorer-pool.env
```

Source the generated file before starting each frontend and worker. Each frontend reads the model’s scorer addresses from `DYN_SGLANG_SCORER_POOLS` and uses them for both assignment and score reads. The public score handle contains an opaque owner ID. On each aggregate, prefill, or decode worker, pass `--activation-monitor-sidecar-owners "$SGLANG_SCORER_OWNERS"` and `--activation-monitor-sidecar-default-owner "$SGLANG_SCORER_DEFAULT_OWNER"` along with the single-scorer probe settings. The default handles worker-local traffic such as health checks.

Dynamo selects an owner before prefix lookup and keeps it through prefill and decode. Send the same `X-Dynamo-Session-ID` on each turn to reuse the same scorer across frontends with the same pool, model, and cache salt. Dynamo also recognizes [agent session headers](../../use-cases/agents/session-ids.mdx#native-agent-headers). Without a session ID, each request gets a random scorer. Use frontend-tokenized LLM workers. For native HTTP re-prefill after retraction, both workers need the same `SGLANG_SCORER_ROUTING_KEY` and, if enabled, the same SGLang API key. The prefill ingress must accept the signed retry. A scorer restart can invalidate retained history.

Render after individual addresses have been assigned. Processes can then start together. If addresses or membership change, regenerate the file and roll it out to workers and frontends. Add new owners to eligible workers before frontends can select them. Drain retiring scorers before removing their routes. Removing a read route also makes outstanding handles for that owner unreachable through Dynamo.

**Request and read scores.** For a single-choice, frontend-tokenized chat or text completion,
include `{"nvext":{"extra_fields":["monitor_scores_handle"]}}` in the request body.
For example, the response can contain `{"nvext":{"monitor_scores_handle":{"owner":"a","rid":"r1"}}}`.

Requesting a handle disables worker retries because the score history belongs to one generation attempt.
If that worker fails, the request fails. A worker that finishes without returning the requested handle also produces an error.

Save the non-streaming response as `response.json` and set `FRONTEND` to the base URL of any
configured frontend. Read the output scores using the handle from that response.

```bash
OWNER=$(jq -er '.nvext.monitor_scores_handle.owner' response.json)
RID=$(jq -er '.nvext.monitor_scores_handle.rid' response.json)
curl -G "$FRONTEND/v1/monitor_scores" --data-urlencode "owner=$OWNER" \
  --data-urlencode "rid=$RID" -d scope=output -d since=0
```

Use `scope=input` for prompt scores, `stream=true` for SSE, and the returned cursor as `since` to resume.
Authorize score reads at the gateway and protect access logs. A missing handle or expired record makes scores unavailable.

### Detailed Finish Reason

The OpenAI-compatible API uses standard values in `finish_reason`.
Dynamo maps an external cancellation to `stop` to keep this API compatible.

The `nvext.detailed_finish_reason` field contains Dynamo's internal finish reason.
Dynamo normalizes backend-specific values before it creates this field.
For example, SGLang's `abort` becomes `cancelled`.
The field supports these values:

- `eos`
- `length`
- `stop`
- `cancelled`
- `content_filter`

Add `detailed_finish_reason` to `nvext.extra_fields`:

```json
{
    "nvext": {
        "extra_fields": ["detailed_finish_reason"]
    }
}
```

If SGLang aborts the request, Dynamo returns this response data:

```json
{
    "choices": [
        {
            "finish_reason": "stop"
        }
    ],
    "nvext": {
        "detailed_finish_reason": "cancelled"
    }
}
```

This response field is available for `/v1/chat/completions` and `/v1/completions`.
Dynamo supports this field for requests with one choice.

### Example response `nvext`

```json
{
    "nvext": {
        "worker_id": {
            "prefill_worker_id": 1,
            "prefill_dp_rank": 0,
            "decode_worker_id": 2,
            "decode_dp_rank": 0
        },
        "timing": {
            "ttft_ms": 45.2,
            "itl_ms": 12.1
        }
    }
}
```

### Image Accounting

`/v1/images/generations` and `/v1/images/edits` report per-request accounting in two fields with
different contracts:

| Field | Source contract | Value |
|-------|-----------------|-------|
| `usage` | OpenAI Images API token usage | The backend's token counts, or `null`. Diffusion models served through vLLM-Omni report no token counts, so the field is `null`. |
| `nvext.usage` | Dynamo extension | Image-based accounting. Present whenever the backend reports it; no `extra_fields` opt-in. The image counts are always present; an unknown step count is omitted, never written as `0`. |

`nvext.usage` carries these fields:

| Field | Type | Meaning |
|-------|------|---------|
| `output_images` | integer | Images generated and returned in `data`. Counts the output, not the requested `n`. |
| `input_images` | integer | Reference images the request consumed: `0` for text-to-image, `1` for a request with `input_reference` or an `/v1/images/edits` request. |
| `num_inference_steps` | integer, optional | The step count the backend ran. Omitted when the backend does not know it. |

The response also fills the OpenAI `size` (`WIDTHxHEIGHT` of the generated images) and
`output_format` fields from the images themselves.

Example response for a request with `"n": 2`:

```json
{
  "created": 1760000000,
  "data": [{"b64_json": "..."}, {"b64_json": "..."}],
  "size": "1024x1024",
  "output_format": "png",
  "usage": null,
  "nvext": {
    "usage": {
      "output_images": 2,
      "input_images": 0,
      "num_inference_steps": 4
    }
  }
}
```

When a worker returns the images of one request in several chunks, the frontend merges them:
`data` is concatenated; `output_images` adds up over the chunks that report it; `created`,
`input_images`, and token `usage` keep the first reported value; `size`, `output_format`, and
`num_inference_steps` are dropped (`null` or omitted) when chunks disagree or one does not report
them, so the response never claims a value that does not hold for every image.

Backend support:

| Backend | `nvext.usage` | `size`, `output_format` |
|---------|---------------|-------------------------|
| vLLM-Omni | Yes | Yes |
| SGLang | Not yet | Not yet |
| TensorRT-LLM | Not yet | Not yet |

vLLM-Omni reports the step count the request asked for in `nvext.num_inference_steps` and omits it
when the model default applied: its engine output does not carry the count it ran.

## See Also

| Document | Description |
|----------|-------------|
| [KServe gRPC Frontend](../knowledge-base/modular-components/frontend/frontend-guide.md) | KServe endpoints, backend registration, and flow-control tuning |
| [Reinforcement Learning Integration](../../use-cases/reinforcement-learning/overview.mdx) | Token-level rollout data, worker discovery, direct engine routes, and SGLang metadata upload |
| [Configuration and Tuning](../knowledge-base/modular-components/router/configuration-and-tuning.md) | Full router configuration and CLI arguments |
| [Identify Agent Sessions](../../use-cases/agents/session-ids.mdx) | Passive session identity |
| [Trace an Agent Run](../../use-cases/agents/agent-tracing.md) | JSONL request traces, inferred tool-call metadata, and harness tool-event ingestion |
| [Prioritize Requests](../../use-cases/agents/priority-scheduling.mdx) | Per-request serving hints for routing, scheduling, and cache behavior |
| [SGLang for Agentic Workloads](../knowledge-base/modular-components/backends/sglang/agents-on-sglang.md) | SGLang engine flags for priority scheduling and KV eviction policies |
