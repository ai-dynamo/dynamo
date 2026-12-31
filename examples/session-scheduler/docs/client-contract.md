<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Headers and hints

> [!WARNING]
> **Experimental.** Headers and hints can change between builds.

The session scheduler schedules sessions, not single requests, so it needs to know who sent each request and which session it belongs to. The gateway in front of Dynamo owns identity (tenant and tier). The client owns the session: its id, its parent, its end, and optional hints about what comes next.

> [!IMPORTANT]
> Send the tenant header on every request. A session is known by its id and its tenant, so without a tenant header all clients share one set of session ids, and a client that sends another's id gets that client's session, seat included.

## Headers

| Header | Set by | Required | Meaning |
| --- | --- | --- | --- |
| `x-dynamo-meta-tenant` | Gateway | Yes, when the gateway serves more than one customer | The tenant. It keeps one customer's session ids apart from another's, and fairness is per tenant within a tier. |
| `x-dynamo-meta-tier` | Gateway | Recommended | The tier, for example `gold`. Missing or unknown: `advanced.default_tier`. |
| `x-dynamo-meta-policy-class` | Gateway | Recommended | The performance class, for example `standard`. Missing: the router's `default_policy_class`. A name the policy does not define fails the request. |
| `x-dynamo-session-id` | Client | Yes | The session. Every turn of one conversation or agent run carries the same id. |
| `x-dynamo-parent-session-id` | Client | For subagents, on every request | The session that spawned this one. Makes the session part of its parent's family. |
| `x-dynamo-session-final` | Client | Recommended | `true` on the session's last request. Frees its KV booking when that request ends, and the seat when no other session of its family is left. |
| `x-dynamo-turn-id` | Client | Optional | A stable id for one turn, the same on every retry of it. |
| `x-dynamo-hint-next-request-ms` | Client | Optional | Time until the session's next request, a whole number of milliseconds. Decides stopping points, how long an idle seat is kept under KV pressure, and when a quiet client is taken to be gone. |
| `x-dynamo-hint-next-new-tokens` | Client | Optional | New prompt tokens the next request will add, a whole number. Counts toward the KV a seated session of a `protect` tier is expected to need, which sets how many seats that tier can have. No effect on other tiers. |
| `x-dynamo-hint-stopping-point` | Client | Optional | `true` (or `1`) on a request after which the session pauses: the agent hands back to the user, or waits long on a tool. |
| `x-dynamo-hint-compacted` | Client | Optional | `true` (or `1`) on the first request after the client shortened its conversation. The session's KV booking drops to that request's size. |
| `x-request-id` | Client | Optional | The public request id. A retry may reuse it once the refused attempt has ended; two requests in flight at once must not share one. |

The tier and class headers name a pair. The plugin trusts the pair the gateway sends with a session's first request, and the session keeps it until it ends: its seat, its place in line and its family are of that tier. A later request of the session that names another tier or class is still served as the session's first pair. The plugin logs a warning on the first one and counts them as `pair_changes`. To move a user to another tier, start a new session. Send each tier with the class its line in the policy names. In the example policy those pairs are gold with `standard`, silver with `standard`, and bronze with `best_effort`.

> [!IMPORTANT]
> The frontend turns every `x-dynamo-meta-*` header into request metadata. Dynamo does not check who sent it. The gateway must set the tenant, tier and class headers and strip any a client sent; otherwise a client can name its own tier.

A session id, and a parent session id, name a session of the same tenant only. Two tenants may use the same id without reaching each other's seat, place or KV booking. The scheduler's logs show the id as the client sent it, with the tenant beside it in most of them.

It is still best to make session ids unique across tenants, for example with a random part. The router's own session affinity, when it is on, goes by the session id alone. Two tenants that use the same id are then sent to the same worker. Their seats and service levels stay apart, but both sessions load that worker.

The plugin reads the metadata keys `tenant` and `tier`. Those two names, and the class key `policy-class`, are fixed. The `x-dynamo-meta-` prefix can be changed with `DYN_METADATA_HEADER` on the frontend.

`x-dynamo-session-final` accepts `true`, `1`, `yes` or `on` (any case) as true. The stopping-point and compaction headers are true only for `true` or `1`. The two number headers are ignored when they are not whole numbers.

Dynamo also accepts the [native agent session headers](../../../docs/fern/pages/use-cases/agents/session-ids.mdx#native-agent-headers) of Claude Code, Codex and OpenCode in place of `x-dynamo-session-id` and `x-dynamo-parent-session-id`.

## Hints

Hints are optional. All but one are the `x-dynamo-hint-*` headers above. The expected output length of this request is `nvext.agent_hints.osl` in the body, an integer number of tokens. It sizes the session's KV after the turn.

The gateway does not have to check hints. The plugin limits each one, so that a wrong number costs other sessions no more than a session with the longest context would:

- `osl` and `x-dynamo-hint-next-new-tokens` count only as far as the session's context, its output and its next prompt fit in the model's context length together. The context length is the one the workers report. Where they report none, it is the KV of one decode worker. No session's hints count for more than half of the GPU KV its tier may book.
- `x-dynamo-hint-next-request-ms` counts as `advanced.idle_end_s` at the most (24 h by default).

How many such turns it takes to fill the GPU KV depends on the pool. With the example manifests, a context of about 1 million tokens and two decode workers of about 66 million tokens each, it is about 113 turns in flight at once. A pool that holds only ten contexts is full after nine.

The plugin does not see the request's `max_tokens`, so an `osl` above it is not cut to it. Send the smaller of the two.

Estimates are good enough. In simulation, with `osl` and the two `next` hints each off by up to 20%, on-time shares changed by at most .006 and on-time output by about 0.1% (an oversold pool, two seeds, on an [earlier build](how-it-works.md#where-the-numbers-come-from)).

Leave `x-dynamo-hint-next-request-ms` out on the session's last request, and send `x-dynamo-session-final: true` instead.

```bash
curl localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-dynamo-session-id: run-42" \
  -H "x-dynamo-turn-id: run-42:7" \
  -H "x-dynamo-hint-next-request-ms: 45000" \
  -H "x-dynamo-hint-next-new-tokens: 2000" \
  -d '{
    "model": "my-model",
    "messages": [{"role": "user", "content": "..."}],
    "nvext": {"agent_hints": {"osl": 512}}
  }'
```

## When something is missing

| Missing or wrong | What the plugin does | What it costs |
| --- | --- | --- |
| Tenant header | All requests without one share one set of session ids. For fairness each session is its own tenant | A client that sends another's session id is served as that session, on its seat and in its tier. Required when the gateway serves more than one customer |
| Tier header, or a tier the policy does not define | The request takes `advanced.default_tier`, by default the tier that gives way first. An undefined tier is also warned of once and counted | The tenant gets that tier's service. Look for it under the default tier in the metrics. |
| Class header | The router's class for the request, else `default_policy_class` | Usually right; a tier sent with the wrong class is judged against the wrong targets |
| Class header naming an undefined class | The request fails with a 400 | - |
| Session id | A one-request session, `sessionless:<request id>`; a warning on the first one | No KV booked between turns and no place kept in line. Every request competes as a new session. |
| Parent session id on a subagent, or on some of its requests | The subagent is a family of its own whenever its first request to reach the plugin has no parent | It waits for its own seat and holds a second one |
| `x-dynamo-session-final` | The session ends after `advanced.idle_end_s` without a request (24 h by default). Its seat goes earlier when others wait: see [Users Who Go Quiet](#users-who-go-quiet) | The seat and booking stay until then |
| `x-dynamo-turn-id` | A request after a refusal is taken as the retry of the refused turn | Nothing, as long as a session has one turn outstanding at a time |
| `osl` | The plugin sizes the turn's KV without an output estimate | Bookings run slightly low until the turn ends |
| `x-dynamo-hint-next-request-ms` | Stopping points come only from the hint header, 64 requests, or 120 s idle | Seats rotate late, and a client that has gone is noticed only after 10 minutes |
| `x-dynamo-hint-next-new-tokens` | A `protect` tier is sized by the context its sessions have now | It can take a few more sessions than fit once their contexts grow |
| Stopping-point header | The gap, request-count and idle rules decide | See [Stopping Points](#stopping-points) |
| `x-dynamo-hint-compacted` | The booking drops only when a prompt falls below half of it | After a smaller cut the session books more KV than it uses |

## Stopping points

A seat may rotate to another session only at a stopping point, never in the middle of a burst of agent work. A finished request is a stopping point when:

1. The session has sent `x-dynamo-hint-stopping-point` before, and this request carries it with `true`. Once a session sends the header, the next-think rule below no longer applies to it.
2. Otherwise, its `x-dynamo-hint-next-request-ms` hint is at least 30 seconds.
3. It is the 64th request since the last stopping point (`advanced.max_requests`).
4. The seat has been idle for 120 seconds.

For families, the rules apply to the family as a whole: a gap counts only while no request of the family is open.

A client that marks its real pauses gets rotated at those pauses. A client that sends no hints is rotated only after 64 requests or 2 idle minutes.

**The scheduler does not yet use how a reply ended.** Dynamo tells a request classifier whether a reply ended in a tool call (`RequestProgress::reply_tool_call()`) or in a plain stop (`RequestProgress::reply_single_choice_stop()`), where the frontend can tell. [ThunderAgent](../../../docs/fern/pages/use-cases/agents/thunderagent-program-scheduler.md) can use the second, with `non_tool_retention_seconds`. The session scheduler reads neither, so it cannot tell a tool call from an agent that is done and waits for its user, unless the client says so.

**We cannot say that hints improve results.** Our published results come from a load client that sends `osl` and the two `next` hints. On two seeds of case B in simulation, turning those three off made no clear difference to `gold` or `silver`. Other cases, and real clients, are not measured. We expect hints to matter more with long tool calls, with small KV pools, and for planning ahead for users who will return. That is an expectation, not a result. If your client can send them, do, so that later versions can build on them.

`x-dynamo-session-final` stayed on in that test. Always send it: it frees the KV when the session ends, and the seat with it once no other session of the family is left.

## Users who go quiet

A client that stops without `x-dynamo-session-final` leaves an idle seat. The seat is not lost for the whole `idle_end_s`:

- **When families of a `cycle` or `share` tier wait,** the seat of a client that seems to have gone is given away first. A client seems gone after twice its hinted pause (`x-dynamo-hint-next-request-ms`), but at least 2 minutes, or after 10 minutes if it sent none.
- **When KV is short,** idle seats end, lowest tier first. A seat counts as idle after 60 seconds or twice its hinted pause, whichever is longer. A seat of a higher tier than the one waiting ends only after an hour idle.

A family whose seat was taken this way keeps its place: see [Coming Back](#coming-back).

## Families and subagents

A session that names a parent with `x-dynamo-parent-session-id` joins the parent's family. A family holds one seat and one place in line: subagents ride the root's seat and never wait for one of their own. If the parent has not arrived, or has ended, siblings naming the same parent share one seat.

- A subagent must use the same tier and class as its root. One that differs becomes a family of its own, and the plugin logs a warning and counts it as `family_mismatches`.
- When the root ends while subagents still run, one member takes over the seat.
- When the root ends and a subagent starts right after, it goes on with the family's seat. This holds for 60 seconds after the last request of the family ended. A subagent that starts later waits in line.
- Send the parent header on every request of the subagent, not only its first. Requests can reach the router in another order than the client sent them, and the plugin builds the family from whichever request comes first. A client that sends the header only on a subagent's first request leaves some subagents as families of their own, each holding a seat.

## No session id

A request with no session id should not happen in normal use. The plugin still serves it: the request becomes a one-request session of its own, `sessionless:<request id>`, in its tier and class, and goes through the gate like any other. It ends when the request ends. The plugin logs a warning on the first such request and counts the rest as `sessionless` in its stats line. Sessionless requests count in the turn views and are left out of the session views.

Without a session id the plugin cannot keep KV booked between turns or keep the session's place in line, so each request of a multi-turn conversation competes as a new session. In a `cycle` tier it can then be refused as one.

## Refusals and retries

A turn of a session without a seat waits in the lobby. If it is still waiting at its due time, its arrival plus its tier's `max_wait_s`, the router refuses it with HTTP 429. There is no `Retry-After` header. Turns of a seated session, and of a session that gave up its seat in a rotation and comes back, have no due time and are not refused for waiting. There is one exception: a turn of a subagent that is first sent after its parent has finished has the wait limit, even if the scheduler took the family's seat.

A session refused at its wait limit keeps its place in line:

- A retry that comes within one wait limit of the 429 takes the same place and keeps the first attempt's arrival time, so its attainment is judged from the first offer. With the example's limit of 180 seconds for `gold` and `silver`, the client has 3 minutes after the 429. The retry can then wait for the whole limit again, and the same holds after each further 429.
- While the client is away and none of its family's requests wait, the family holds nobody up. Sessions behind it go first. That includes a client that closes its connection while its turn is held: the turn leaves the line at once.
- If the retry does not come within that time, the session loses its place, and the retry counts as a new turn. Its earlier wait then no longer counts against the on-time share.

Retry the same request with the same session id, tenant, tier and class headers. If you send `x-dynamo-turn-id`, send the same value: a request with a different turn id counts as the session's next turn, with a new clock and wait. Back off between attempts; the reference client waits 2, 4, 8, 16, then 30 seconds.

### Refused early

In a `cycle` tier, a request that would start a new family may be refused at once, before it waits at all. This happens when the family would wait too long to get a turn, so the client learns it early instead of after `max_wait_s`. [Taking turns](how-it-works.md#taking-turns) has the rules.

This 429 keeps no place. Its message starts with `no_capacity`, where the message of a wait-limit refusal is `request deadline exceeded`. A gateway can send the family to another pool. A client that retries here is judged as a new family again, against the line as it is then.

A family that is seated, waiting, or retrying after a wait-limit refusal is never refused this way. Neither is a subagent of such a family.

### Coming back

A family that lost its seat because the scheduler took it, for a waiting family or to free KV, may always come back to the line. It is not refused early, however full the tier is. It joins behind every family already waiting and ahead of those that come later.

- The operator can limit this with `keep_place_s`. A family that comes back later than that is judged like a new one.
- A family that left by itself is judged like a new one when it has been away for more than 15 minutes. It left by itself if it sent `x-dynamo-session-final`, or sat idle for the whole `idle_end_s`.
- Within those 15 minutes it is not refused early, but it waits in line for a seat again. A turn still waiting after `max_wait_s` gets a 429, and its retry keeps the place. This also happens when a worker or subagent starts after every other session of its family has sent `x-dynamo-session-final`.

Other responses:

| Response | Cause | Client action |
| --- | --- | --- |
| 429 | Waited past the tier's wait limit | Retry with backoff; the place is kept |
| 429 `no_capacity` | A new family would wait too long for its turns, or a family that was let in before is already waiting long | Route elsewhere, or retry later; no place is kept |
| 429 `turn_table_full` | The scheduler already tracks as many turns as it may | Retry with backoff; nothing about the session changes |
| 503 | There is no active prefill pool, so the scheduler cannot see the request. Dynamo does not send it to decode unclassified | Retry with backoff |
| 400 for an unknown policy class | The class header names a class the policy does not define | Fix the gateway mapping |
