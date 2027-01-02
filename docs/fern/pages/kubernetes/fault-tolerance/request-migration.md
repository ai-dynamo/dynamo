---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Request Migration
subtitle: Keep in-flight generations alive across worker failures and shutdown interruptions by retrying them on a healthy worker.
---

When a worker fails mid-generation or its shutdown grace period expires, Dynamo can migrate the in-progress request to a healthy worker and continue from the point of failure — no tokens lost or duplicated, and no interruption visible to the client. [Continuation After Migration](#continuation-after-migration) covers when the tokens after that point match an uninterrupted generation, and the `prompt_embeds` requests that restart instead. Migration is configured once on the **Frontend** and applies globally to every model it serves.

Migration is **off by default** (`--migration-limit 0`). The steps below turn it on, optionally bound its memory use, and verify it is working.

> **How it works:** the Migrator's position in the pipeline, token-state accumulation, and the two failure scenarios it handles are documented in [Request Migration Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/request-migration-architecture.md).

<Steps toc={true} tocDepth={2}>

<Step title="Enable migration on the Frontend">

Set `--migration-limit N` — the maximum number of times a single request may be migrated to another worker. Configure it on the **Frontend** component, either as an `args:` entry or via the `DYN_MIGRATION_LIMIT` environment variable in `env:`:

```yaml
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
          env:
          - name: DYN_MIGRATION_LIMIT
            value: "3"                 # allow up to 3 migration attempts
```

The limit applies to all models served by this frontend. A value of `0` (the default) disables migration. Start with `3` — enough to survive transient worker loss without retrying indefinitely.

</Step>

<Step title="Bound memory for long sequences">

Optional. Migration caches token state for each in-flight request so it can be replayed on a new worker. For very long sequences this cache grows, so you can cap it with `--migration-max-seq-len` (or `DYN_MIGRATION_MAX_SEQ_LEN`) on the Frontend:

```yaml
          env:
          - name: DYN_MIGRATION_MAX_SEQ_LEN
            value: "32000"
```

Once a request's total sequence length (prompt + generated tokens) **strictly exceeds** this limit, migration is disabled for that request and token tracking stops. Exactly at the limit is still migratable. The check runs both at request start (prompt length) and during generation. Leave it unset for no limit.

</Step>

<Step title="Tune temporary worker inhibition">

After a request-path failure, each runtime client temporarily removes the failed worker from its local
routing set while service discovery propagates the authoritative worker state. The default local
inhibition window is `5` seconds. Usually no change is required.

To shorten, extend, or disable that local protection, set `DYN_RUNTIME_INHIBITED_DURATION_SECS` on
the client process, such as the Frontend or another component that dispatches requests:

```yaml
          env:
            - name: DYN_RUNTIME_INHIBITED_DURATION_SECS
              value: "10"
```

Set the value to `0` to disable local inhibition. The runtime reads it once when the first client is
initialized, so restart the process after changing it. Discovery updates can restore or remove a
worker before the window expires. Direct dispatch bypasses local inhibition and continues to honor an
upstream-selected worker while that worker remains in service discovery.

See [Runtime Configuration](../../reference/components/runtime-configuration.mdx#fault-tolerance) for the field
reference and [Distributed Runtime](../../developer-guide/knowledge-base/concepts/system-architecture/architecture.md#local-worker-inhibition) for
the routing behavior.

</Step>

<Step title="Verify migrations">

Migration counters are exposed on the Frontend's `/metrics` endpoint (default port 8000). Port-forward the Frontend and scrape for the migration counter:

```bash
kubectl port-forward svc/<deployment-name>-frontend 8000:8000 -n ${NAMESPACE}
curl -s localhost:8000/metrics | grep dynamo_frontend_model_migration
```

- `dynamo_frontend_model_migration_total` — total permitted migration attempts, labeled by `model` and `migration_type` (`new_request` vs `ongoing_request`). Each retry counts once when it begins, even if it later fails or is cancelled. The initial request and retries blocked by the migration limit or sequence-length cap do not count.
- `dynamo_frontend_model_migration_duration_seconds` — time from detecting a migratable failure until recovery, terminal failure, or cancellation, labeled by `model`, `migration_type`, and `outcome` (`success`, `failure`, or `cancelled`). Use the histogram's `_count` series to count completed migration events by outcome.
- `dynamo_frontend_model_migration_max_seq_len_exceeded_total` — times migration was disabled because a request exceeded `--migration-max-seq-len`.

A rising `max_seq_len_exceeded` counter means your limit may be too low for the workload. For full field definitions and labels, see [Migration](../../reference/observability/metrics-catalog.mdx#migration) in the Metrics Catalog.

</Step>

</Steps>

## Continuation After Migration

The retry sends the original prompt plus every token already delivered. Except for a `prompt_embeds` request (see below), the replacement worker rebuilds the delivered tokens' KV cache with a prefill instead of the decode steps that first produced them (prefix-cache hits on the replacement worker skip part of it). The tokens generated after the failure, and their logprobs, are identical to an uninterrupted generation only when all of these hold:

- **The engine's prefill reproduces its decode bit for bit.** vLLM does when every worker sets `VLLM_BATCH_INVARIANT=1`, and SGLang does when every worker runs with `--enable-deterministic-inference`. Each engine's docs list the GPUs, models and attention backends these modes support, and both modes slow generation. Without these modes, the recomputed tokens can get slightly different logits, and a greedy or sampled choice can then flip later in the sequence.
- **Sampling is greedy or seeded.** In those modes, vLLM and SGLang derive a seeded request's random draw from the seed and the token's position in the sequence, so the replacement worker draws the same value. vLLM gives a request without `seed` a new random seed on the replacement worker.
- **The request sets no `frequency_penalty` or `presence_penalty`, and on SGLang no `repetition_penalty`.** These count only generated tokens, and the retry moves the delivered tokens into the prompt. vLLM's `repetition_penalty` also counts prompt tokens, so it carries over.

The retry does not adjust a thinking-token budget (`thinking_token_budget` or `nvext.max_thinking_tokens`): it sends the original budget, with no count of the thinking tokens already generated. Whether the replacement worker ends thinking at the same token depends on how its engine counts thinking tokens that are already in the prompt.

TensorRT-LLM continuations can differ even with greedy decoding, because its prefill of the delivered tokens does not reproduce its decode bit for bit. Its sampler also numbers a seeded request's random draws from the start of each request, so a retry restarts that sequence.

A request that sends `prompt_embeds` restarts instead of continuing. The retry appends the delivered tokens to the request's token IDs, but the vLLM worker builds a `prompt_embeds` prompt from the embeddings alone, so the replacement worker generates from the original prompt again. The client receives the delivered tokens followed by a new generation from the start, cut at the remaining `max_tokens`.

For every other request, the delivered tokens, the remaining `max_tokens` and `min_tokens` budgets, and the stop-sequence state carry over to the retry. Only the tokens generated after the failure can differ.

## Known Limitations

Migration is silently skipped for two request types even when `--migration-limit` is greater than 0. Know these before relying on it:

### Multiple Choices (`n > 1`)

Request migration is **not supported** for OpenAI-compatible requests that ask for multiple generated choices with `n > 1`. Multi-choice generation maintains separate per-choice output state; the current migration path preserves a single continuation state, so retrying an interleaved `n > 1` request could duplicate or drop choice-specific output. This does not affect normal single-choice requests where `n` is omitted or set to 1.

### Guided Decoding (Structured Output)

Request migration is **not supported** for requests that use guided decoding (structured output / JSON schema). When a worker fails mid-stream, the error is propagated to the client instead of migrating. Inference backends initialize the guided-decoding finite state machine (FSM) fresh for every request and advance it only on newly-generated tokens; a migrated worker replays prior tokens as context but starts the FSM from the schema root, and that mismatch produces corrupted output (typically duplicated or nested JSON). This applies equally to all backends (vLLM, SGLang, TRT-LLM).

## Benefits

Except for requests that send `prompt_embeds`, migration preserves partial generations rather than restarting them, so individual worker failures become transparent to clients — the system continues operating with no token loss and no visible interruption, tunable per deployment via the migration limit.

## Related Documentation

- [Request Migration Architecture](../../developer-guide/knowledge-base/concepts/fault-tolerance/request-migration-architecture.md) - Pipeline position, token-state tracking, and failure scenarios
- [Graceful Shutdown](graceful-shutdown.md) - Draining in-flight requests on planned shutdown
- [Metrics Catalog](../../reference/observability/metrics-catalog.mdx#migration) - Migration metrics
- [Test Fault Handling](../../developer-guide/knowledge-base/concepts/fault-tolerance/test-fault-handling.mdx#kill-a-worker-under-load) - Kill a worker under load and confirm the migrations
