<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# dynamo-ft-controller

The world controller for vLLM fault tolerance: one decider per vLLM
fault-tolerance world, running outside the GPU pods. It watches every rank's
front end through vLLM's own fault-tolerance HTTP API and, after a fault,
either recovers the world in place (a `retry` or `scale_down` round) or
escalates to the world's supervisor, which restarts the whole world.

This crate is phase 1 of the DEP: a standalone binary for one world, with a
decision core that later hosts (Engine Group, the DEP #18892 world
controller) can drive unchanged.

Engine Group is a Kubernetes resource for one engine world, proposed in the
[Elastic EP DEP #13121](https://github.com/ai-dynamo/dynamo/issues/13121).
For Engine Group-managed worlds, Engine Group owns the durable recovery
operation and restart decision. FT logic executes recovery and reports
correlated results; the standalone autonomous controller must not run
alongside it.

## How it works

Every `--poll-interval` the controller reads
`GET {base}/v1/fault_tolerance/status` from every rank, all ranks at once.
With external load balancing each front end manages exactly one engine. A
poll step waits for its slowest answer, so while a front end hangs the
controller polls once per `--call-timeout`.

1. **Form.** The controller acts only after every rank has answered one
   poll. Every answer's engine id must equal its `--rank` (in vLLM 0.34.0 the
   id is the global data-parallel rank, which a scale_down never
   renumbers); a mismatch means swapped or duplicated URLs and stops the
   controller with exit code 2. While ranks have not answered, it logs a
   warning every 30 s: the world is not protected until every rank answers.
   The poll that completes formation is already checked for a fault; a
   `dead` answer in an earlier poll, while some rank had not answered yet,
   is not remembered.
2. **Detect.** A fault is suspected as soon as any rank is not healthy. A
   rank is *dead* only when its own front end answers a status poll with
   `dead`, and it stays dead for the rest of the incident, even if its front
   end then becomes unreachable. A rank is *unreachable* while its status
   calls fail: no connection, a timeout, any non-2xx answer (such as vLLM's
   503 while an elastic-EP resize runs or from a retired rank, or a 401), or
   an answer the controller cannot read. That is no fault report, and never
   proof that the rank is dead: a network fault looks the same.
3. **Start the clock.** The recovery deadline (`--recovery-deadline`) runs
   from the first survivor that reports anything but `healthy`. vLLM's own
   recovery clock (`engine_recovery_timeout_sec`, 120 s by default) starts
   a little later, when that survivor reports `unhealthy`. A survivor that
   a `--pause-survivors` pause may have stopped starts the deadline only
   when it reports `unhealthy`, not when it reports `diagnosing`: that
   `diagnosing` can come from the pause and last a whole stuck step (see
   Pause). `--pause-deadline` bounds that wait (see Pause).
   An unreachable rank never starts the deadline, and neither does a rank
   that reports `dead`, even if it reported `diagnosing` or `unhealthy` on
   its way: it is no survivor. While no survivor reports a fault,
   for example because the controller lost contact with some ranks or with
   all of them, nothing escalates, except at `--pause-deadline` for a paused
   survivor that still reports `diagnosing` or stopped answering after it
   did (see Pause): the controller keeps waking healthy
   survivors and, once the incident has lasted `--recovery-deadline`
   (counted from its first evidence), logs an error every 30 s. (Survivors
   usually notice a dead peer only when a wait on it times out: in a CPU
   collective, vLLM's `--cpu-distributed-timeout-seconds`, or PyTorch's
   1800 s when it is not set; in a `nixl_ep` all2all GPU kernel, 30 s by
   default. So most incidents start like this. A CPU collective can also
   fail at once, when the dead peer's process has exited.)
   Two exceptions: once a rank has reported `dead`, a deadline that an
   earlier survivor fault started keeps running, and escalates, even after
   that fault clears; and a rank that reported `dead` while every other rank
   is unreachable counts as a fault report (see Decide). Otherwise, a
   survivor fault that clears before any round is sent stops the deadline
   it started, and the next fault starts it again. Cleared means every
   survivor that reported the fault answers `healthy` again; one that only
   stops answering has not cleared, because inside vLLM it still waits and
   its own clock still runs. If no rank reported `dead`, the controller goes
   back to watching once every rank answers `healthy` again.
4. **Wake.** An idle survivor only notices a dead peer when a request runs.
   Survivors still `healthy` `--wake-after` after the fault was suspected (an
   unreachable rank is enough, so an idle world notices a lost node) get one
   tiny completion (`POST {base}/v1/completions`, model from
   `GET {base}/v1/models`, `max_tokens` 1, short timeout, result ignored).
   The gap between wakes of one rank doubles up to `--wake-max-gap` and
   stays there while the fault lasts. With `--pause-survivors`, survivors
   still `healthy` get vLLM's `pause` order instead, at once, while the
   pause trigger holds (see Pause).
5. **Decide.**
   - No fault report from vLLM (say, only some ranks are unreachable):
     nothing but the wakes. With `--pause-survivors`, a rank's `dead`
     answer while every survivor answers its polls brings pauses instead
     (see Pause); lost contact alone never does.
   - vLLM reports a fault while a rank has been unreachable for
     `--unreachable-grace`: escalate, and send no round. Nothing proves
     that rank dead, so no round can recover the world without it; until
     fencing exists (phase 3), only a full restart can. The fault report is
     a survivor's, or a rank's `dead` answer while every other rank is
     unreachable; a survivor of a sent round that becomes unreachable
     escalates the same way. While a survivor still works on a recovery
     that no round of this incident started (for example one the
     controller sent before it restarted), the controller first waits for
     that recovery to end; `--recovery-deadline` bounds the wait.
   - Otherwise, once every survivor reports `unhealthy` (vLLM accepts
     orders from no other state): no rank reported `dead` means `retry` on
     every rank; ranks that reported `dead` mean `scale_down` of exactly
     those ranks.
6. **Send one round.** The round is recorded on disk, then the same
   instruction and request id go to every survivor at once
   (`POST {base}/v1/fault_tolerance/apply`), each exactly once.
7. **Judge.** Polling continues until every survivor is `healthy` again
   (recovered), every survivor's order has ended without success (failed:
   its front end refused the order, or the survivor reports that it failed
   this round), or something fatal happens. vLLM answers an order before
   its recovery task starts, so a survivor that is still `unhealthy` and
   idle may start its order at any time: the controller keeps waiting, and
   never sends a new round while any part of the round can still start. A
   round may run until the recovery deadline; `--round-timeout` caps it. A
   round that has not ended by then escalates, even when no survivor took
   it up. The round's end is fixed before it is recorded (the record's
   `not_after`), and the round is timed from when the orders go out: a slow
   disk can shorten a round, never extend it, and a round whose end passes
   while it is recorded is not sent.
8. **Recovered:** the removed ranks leave the membership and the controller
   keeps watching. **Failed:** a new round with a new request id, within
   the deadline; once `--max-rounds` rounds have failed, the controller
   escalates at once, whatever the survivors report. **Fatal:** escalate.

The controller escalates when no survivor is left (every rank reported
`dead`), vLLM reports a fault while a rank has been unreachable for
`--unreachable-grace`, a survivor of a sent round dies (reports `dead` or
stays unreachable for `--unreachable-grace`), the evidence conflicts (a rank
that reported `dead` answers again; a round recovers some survivors and
fails on others; a survivor works on, or finished, a round this controller
did not send), a round has not ended when its time runs out (an order a
survivor has not taken up may still start, and one still in flight has not
ended, so no new round can safely follow), a survivor that a pause may have
stopped still reports `diagnosing`, or went silent after it did,
`--pause-deadline` after its last pause (see Pause), the round budget is
spent, the recovery deadline passes, a round cannot be recorded or its end passes
while it is recorded (it is then never sent), or, after a restart, a round
is due while no controller saw the last round that removed ranks recover
the world (see Restarts).

## vLLM prerequisites

The GPU world must be set up as follows, or recovery cannot work:

- **EPLB with redundant experts for `scale_down`.** In vLLM 0.34.0 a worker
  refuses `scale_down` unless EPLB is on with `num_redundant_experts` > 0,
  which re-hosts the dead rank's experts. That refusal happens after
  check-in, where any scale_down failure is terminal: every survivor turns
  `dead`, so the controller escalates on every rank loss. A `retry` still
  works.
- **Fault tolerance, external load balancing, one API server.** Start every
  rank with `--enable-fault-tolerance`, external data-parallel load
  balancing (one front end per rank) and `--api-server-count 1`. Without
  them vLLM refuses to start or serves no `/v1/fault_tolerance/*` routes,
  and the controller waits in forming.
- **Elastic EP off.** While every rank answers vLLM's 503 resize gate, the
  controller sees no fault report and does nothing. A resize that fails can
  leave that gate up, and the world then stays down with only an error
  logged every 30 s. DEP #19575 requires elastic EP off in fault-tolerance
  worlds.
- **A store host the other ranks can reach.** `dp_master_ip` defaults to the
  host of the rank's `--rank` URL. That is wrong when the URL is a Service, a
  gateway or a port-forward: pass `--store-host R=<pod IP>` for every rank.
  A loopback URL host is refused unless `--store-host` names it explicitly
  (for single-node tests).
- **No API key.** The controller sends no API key. A rank started with
  `--api-key` answers 401, which the controller counts as unreachable, so it
  never forms.
- **Separate store ports per world.** Each store rebuild takes the next port
  from `--store-port-base`. Worlds that share nodes need ranges that do not
  overlap.
- **Direct connections.** The controller ignores `HTTP_PROXY`, `HTTPS_PROXY`
  and `ALL_PROXY` and always connects to the ranks directly. Redirects are
  not followed: give each rank's final URL (a rank behind an http-to-https
  redirect never forms).

## Front ends

vLLM has two OpenAI front ends. The controller is written for both. It has
run on GPUs only with the Python front end (vLLM 0.34.0, 4 × H100), never
with the Rust one. For the Rust one, the automated tests use a fake front
end that follows vllm#69913 at fbaf15596d, and a separate manual CPU run
drove the controller against #69913's real Rust front end, with mock
engines behind it. `--pause-survivors` (vllm#65200) has not run on GPUs at
all: only the fake front end tests it.

- **Python** (`vllm serve`, the default).
- **Rust** (`VLLM_USE_RUST_FRONTEND=1 vllm serve`). It serves the
  fault-tolerance routes only with vllm#69913, which no vLLM release
  contains yet; vLLM 0.34.0 refuses `--enable-fault-tolerance` with it.
  With #69913, start every rank as

  ```bash
  VLLM_USE_RUST_FRONTEND=1 vllm serve <model> --enable-fault-tolerance \
    --data-parallel-rank R --api-server-count 1 ...
  ```

  with the rank's other data-parallel flags in place of `...` (and
  `--grpc-port P` for Dynamo's sidecar). `vllm-rs serve` refuses fault
  tolerance, because its managed engine runs without external load
  balancing; so does any launch without one front end per engine, such as
  `--data-parallel-hybrid-lb`.

What the controller sees from each:

| | Python, vLLM 0.34.0 | Rust, vllm#69913 |
|---|---|---|
| Routes and bodies | FT status and apply, `/v1/models`, `/v1/completions` | The same |
| After `202 Accepted` | Marks the order `recovering` a moment later, in a background task | Has already marked it |
| A malformed order | 400, `{"error": {"message": ..., "type": "Bad Request", ...}}` | 400, the same with `"type": "BadRequestError"`; also refuses a non-boolean `abort` |
| `pause` (vllm#65200) | 400 `Invalid instruction: 'pause'.` (vLLM 0.35.0 too); vLLM v0.36.0rc0 and later answer 202 | 400, the same message |
| Fault tolerance off | 404 on the FT routes | 404 |
| Elastic-EP gate | 503 `{"error": ...}` on every route but `/health` and `/is_scaling_elastic_ep` while a resize runs or once the rank is retired | None: the resize routes answer 501 |
| `/health` while faulted | 200 | 200 |
| Inference while faulted | 503 | 503 |

With vLLM's default middleware the Python front end serves no other request
before that mark (inferred). Any `BaseHTTPMiddleware` can let a status poll
in first (inferred): a function or a `BaseHTTPMiddleware` class passed to
`--middleware`, `VLLM_DEBUG_LOG_API_SERVER_RESPONSE=1`, or
`VLLM_ENABLE_COHERE_API=1` with the `cohere` SDK installed. The controller
judges a round from status polls only, and a survivor that shows no sign of
the order yet may still start it, so the controller keeps waiting (step 7
of How it works); such a poll is safe. Any 4xx answer to an order is a
refusal, whatever its body: that survivor's order has ended without
success. A rank without fault tolerance answers every status poll with 404,
which the controller treats as no answer, so it waits in forming. It never
reads `/health`.

## Round rules (vLLM 0.34.0)

- One round is the same instruction and the same `request_id` sent to every
  surviving engine; all must check in within 10 s
  (`_ROUND_CHECKIN_TIMEOUT_SEC`).
- vLLM never deletes check-in keys, so a request id is never reused. Ids
  are `<world>-e<epoch>-r<seq>-<8 random hex>`: the epoch grows each time the
  controller starts, the sequence number with each order (a round, or a
  batch of pauses).
- Orders are accepted only by engines whose status is `unhealthy`. A refusal
  shows in the status: `ft_state` `failed`, the reason in `ft_error` (for
  example `status is HEALTHY`). A second order while one is in flight at the
  same front end is rejected without any change to the status, so the
  controller never sends one: it waits until the round has ended.
- The front end answers an order (202) before its recovery task takes it
  up. Until a survivor shows the order (`ft_state` `recovering`, or
  `failed` with the round's `last_ft_request_id`), it may still start.
- The front end keeps `ft_state`, `last_ft_request_id` and `ft_error` only
  until the engine pushes a new status. After a successful round a survivor
  reports plain `healthy`.
- `retry` params: `{}`. With `--retry-abort` the controller adds
  `{"abort": true}`, which vLLM 0.34.0 ignores.
- `scale_down` params: `{"removed_dp_ranks": [...]}`. When the removed set
  includes the rank hosting the coordination store (the lowest live rank),
  the round also carries `dp_master_ip` (the store address of the new lowest
  surviving rank) and `dp_store_port`. vLLM 0.34.0 rebuilds the store, before
  check-in, only in such a round; it ignores a store address anywhere else.
- Once a round has carried `dp_master_ip` and `dp_store_port`, every later
  round carries them again, on a new port: survivors of a failed store round
  may point at different stores. Ports start at `--store-port-base` and each
  store round takes the next one.
- A check-in timeout or an invalid order (for example a missing store
  address) fails the round before the survivors vote, and they stay
  `unhealthy` with `ft_state` `failed`, so a new round may follow once every
  survivor's order has ended. A failure after check-in fails the vote: a
  `retry` leaves the survivors `unhealthy`, but a `scale_down` turns them
  `dead` (vLLM requires a full restart). A survivor that takes its order up
  after the others timed out passes check-in on their keys, then waits in
  the group rebuild for ranks that gave the round up. With vLLM's default
  timeouts that wait lasts up to 1800 s (the DP store's timeout; only the
  lowest live rank gives up sooner, with a short
  `cpu_distributed_timeout_seconds`), longer than the survivor's own 120 s
  recovery clock. So it reports `recovering`, and the round escalates when
  its time runs out. A lost order ends the same way.
- vLLM never kills another rank's process. A survivor that is not healthy
  again `engine_recovery_timeout_sec` (120 s by default) after its own fault
  exits. Keep `--recovery-deadline` below that.
- A round can include what is left of the `nixl_ep` all2all GPU kernel
  timeout (30 s by default; `--all2all-timeout-seconds` sets it from vLLM
  v0.36.0rc0 on). vLLM's `retry` and `scale_down` first wait for the GPU,
  and a survivor can report `unhealthy` while its kernel is still stuck,
  for example when its connection to the dead peer closes, or when a
  shorter `--cpu-distributed-timeout-seconds` ends its step first. A
  `scale_down` round also redistributes experts, possibly reloading them
  from disk. Measure a real round before setting `--round-timeout`.

## Pause (`--pause-survivors`)

vLLM v0.36.0rc0 and later, like vLLM main since vllm#65200, have a third
order, `pause`. vLLM 0.34.0 and 0.35.0 do not have it. The controller
sends it only with `--pause-survivors`, which is off by default. Turn it on
only when every rank runs a vLLM build with #65200. This option has not run
on GPUs: only the fake front end of the tests drives it.

- **What vLLM does.** A `healthy` engine that gets `pause` stops taking
  requests and reports `diagnosing` at once. Once its current step ends, it
  reports `unhealthy` with `fault_info` `FaultTolerancePause`, ready for a
  round. An idle engine should get there within about 1 s (inferred from
  vLLM's code, not measured), instead of after the collective timeout that
  a wake leads to (vLLM's `--cpu-distributed-timeout-seconds`, for example
  30 s; up to PyTorch's 1800 s when it is not set). A pause does not
  interrupt a step that is already running: a busy engine stuck on a dead
  peer still waits for its timeouts, then reports its real fault. In a CPU
  collective that is `--cpu-distributed-timeout-seconds`; in a `nixl_ep`
  all2all GPU kernel it is `--all2all-timeout-seconds` (30 s by default,
  also in vLLM builds without the flag). An engine can wait for both, one
  after the other. By default (`request_failure_policy` `fail`) the engine
  aborts all its unfinished requests, queued ones too.
- **Who gains.** Idle survivors, as long as no `scale_down` has removed a
  rank since the world started. After a `scale_down`, vLLM keeps the
  survivors stepping all the time, so in later incidents they meet the dead
  peer in a running step, as busy survivors do, and a pause gains nothing.
- **When: the pause trigger.** A rank answered `dead` in this incident, or a
  survivor answers `diagnosing` or `unhealthy`; and every survivor answers
  its status polls, and none works on a recovery. Then every survivor still
  `healthy` gets a pause at once, without waiting `--wake-after`. On lost
  contact or an unknown status alone, survivors are woken as without the
  option.
- **Not a round.** A pause is not recorded in the state directory and does
  not count toward `--max-rounds`. Its request id is
  `<world>-e<epoch>-p<seq>-<8 random hex>`. Pauses and rounds take their
  numbers from one sequence, so each order of an epoch is numbered above
  every earlier one, and no id is sent twice. vLLM answers 202 before it
  handles a pause, and records nothing about it, so the controller learns
  only from status polls whether a pause took.
- **Again, then a wake.** vLLM shows an accepted pause a moment after its
  202. A rank still `healthy` `--wake-after` after a pause's answer gets
  another one on the next poll, at most 3 per incident; after the third, it
  is woken as usual. With the defaults (a poll every 500 ms) that is pauses
  at about 0 s, 2.5 s and 5 s, then wakes from about 7.5 s. Only a pause
  that got an answer (a 202, or a 4xx such as a gateway's 429) is followed
  by another one. After a pause that got no answer (a timeout, a dropped
  connection or a 5xx), the rank gets no further pause in this incident,
  only wakes: see the next point.
- **A late pause stops a recovered engine (a vLLM gap).** vLLM's `pause`
  checks neither the request id nor whether the engine has recovered since
  the pause was sent: a `healthy` engine takes any pause it gets
  (`engine_core_sentinel.py`). A pause that got no answer may still be on
  its way, for example held by a gateway in front of the rank. If it
  arrives after the round has recovered the engine, the engine stops, and
  by default aborts its requests: a new incident with nothing wrong. The
  controller cannot call a pause back, so it limits its own share: it
  never sends a second pause after one that got no answer, and it reaches
  each rank directly, with no proxy and no redirects (see vLLM
  prerequisites). It still needs nothing between it and a rank that holds
  a request and sends it on later. The fix belongs in vLLM: each order
  should carry the controller's epoch and its number, and an engine should
  refuse an order below the highest (epoch, number) it has taken. Pauses
  and rounds share one sequence, so the round that recovers an engine is
  numbered above any pause sent before it, and the engine would refuse
  that pause. The check cannot help an engine that has taken no later
  order: after a fault that clears before any round is sent, or after the
  engine restarts, a late pause is still the highest number it has seen.
- **A refusal turns pauses off.** A front end without #65200 answers 400
  `Invalid instruction: 'pause'.`. After the first HTTP 400 answer to a
  pause, whatever its body, the controller sends no pause to any rank for
  the rest of its run, and wakes survivors instead. A round waits for every
  survivor, so pausing only some of them gains nothing, while their
  recovery clocks would start early. Any other answer, such as a 408 or
  429 from a gateway in front of the rank, or no answer at all, leaves
  pauses on.
- **Recovery deadline.** A paused survivor's `diagnosing` comes from the
  pause, so it does not start `--recovery-deadline`; its `unhealthy` does,
  which is also when vLLM's own clock starts. So a busy survivor's stuck
  step starts no deadline by itself. A survivor counts as paused once this
  controller process sent it a pause in this incident that its front end
  did not decline with an HTTP 4xx; a pause that got no answer may have
  arrived, so it counts, and a later pause that is declined does not undo
  an earlier one. A dry run sends no pause, so no survivor counts as
  paused. A survivor that answers `healthy` on a status poll the controller
  sent `--wake-after` or more after its last pause's answer did not get its
  pauses, and no longer counts. An earlier poll proves nothing: the front
  end answers `healthy` until its engine tells it about the pause. Any other fault report,
  such as the `unhealthy` of an idle survivor whose pause took, still
  starts the deadline, which can then run out while a paused survivor is
  still `diagnosing`. `--pause-deadline` bounds how long a paused survivor
  may stay `diagnosing` (next bullet).
- **Pause deadline (`--pause-deadline`, 75 s by default).** vLLM sets no
  timer on `diagnosing`. A paused survivor leaves it only when its current
  step ends. That takes milliseconds when the engine is idle. It takes about
  30 s to 60 s when vLLM's `--cpu-distributed-timeout-seconds` and
  `nixl_ep`'s `--all2all-timeout-seconds` are 30 s. It takes up to about
  1920 s when `--cpu-distributed-timeout-seconds` is not set, and forever in
  a frozen engine (inferred from vLLM's code). A round needs every survivor
  `unhealthy`, so one such survivor blocks it. So the controller escalates
  when a survivor that a pause may have stopped still reports `diagnosing`
  `--pause-deadline` after the poll that sent it that pause. A survivor that
  stops answering after it reported `diagnosing` still counts: inside vLLM
  it still waits. A later pause that its front end accepts, or does not
  answer, starts the time again; a declined one (HTTP 4xx) does not. A
  survivor stops counting once it reports anything else. A survivor whose
  own fault report already started `--recovery-deadline` never counts, and
  neither does any survivor of a sent round. So the pause deadline can fire
  only before the first round. It runs beside `--recovery-deadline`, and
  whichever runs out first escalates. It still applies after an HTTP 400
  turned pauses off. Pauses that front ends declined, and a dry run's
  pauses, start none.
- **Sizing the pause deadline.** Set it to about 2 times the longer of
  vLLM's `--cpu-distributed-timeout-seconds` and `nixl_ep`'s
  `--all2all-timeout-seconds`, plus about 15 s. The default of 75 s is
  30 s + 30 s + 15 s, the same sum vLLM's own fault-tolerance test uses to
  detect a fault. A survivor whose pause took at once starts vLLM's own
  clock (`engine_recovery_timeout_sec`, 120 s by default) at about the
  pause. So check that this clock covers `--pause-deadline` plus your round
  plus one poll: with the defaults that leaves about 45 s for both, so about
  30 s for the round after a margin. With `deepep_low_latency` (a fixed
  kernel timeout of about 130 s), raise `--pause-deadline`,
  `--recovery-deadline` and `engine_recovery_timeout_sec` together. With
  `--pause-survivors`, `--pause-deadline` must be longer than 3 times
  `--call-timeout` plus `--poll-interval` (6.5 s by default) and shorter
  than `--recovery-deadline`. When `--cpu-distributed-timeout-seconds` is
  not set, a busy world escalates at the pause deadline. Waiting longer
  would not help: the stuck worker stays stuck for up to 1800 s, and the
  round's worker call has no timeout (inferred from vLLM's code).
- **Not covered.** A survivor whose pause may have arrived but that never
  shows it keeps answering `healthy`, for example a frozen engine or a lost
  pause. It starts no deadline. If no other survivor reports a fault, the
  controller only logs an error every 30 s, as without `--pause-survivors`.
  So does a survivor that stops answering before it ever showed its pause.
- **No pause while no round can follow.** A restarted controller that has
  not confirmed the last round that removed ranks wakes survivors instead
  (see Restarts). When the round would need a new store port and none is
  left below 65536 (see Round rules), the controller escalates before it
  pauses anyone.
- **Small costs.** The controller waits for each batch of pauses, up to
  `--call-timeout` while a front end hangs, so a poll can start that much
  late; each rank is in at most 3 batches per incident. A pause that
  reaches an engine no longer `healthy`, although the poll showed it
  `healthy`, makes vLLM log an ERROR such as `cannot pause: status is ...`,
  after its front end answered 202. The controller still counts that survivor as paused, so
  its own `diagnosing` starts no deadline; its `unhealthy` does;
  `--pause-deadline` bounds that `diagnosing`.
- **What vLLM's own tests cover.** A pause of idle survivors before a
  `scale_down` of rank 0, whose data-parallel coordinator they kill along
  with its worker; and a pause followed by `retry` with no dead rank. No
  vLLM test covers a pause before a `scale_down` of another rank while its
  coordinator runs, a round whose survivors mix paused and real faults, or
  a second incident after a `scale_down`.

## Usage

```bash
dynamo-ft-controller \
  --world dsr1-world-0 \
  --rank 0=http://10.0.0.5:8000 \
  --rank 1=http://10.0.0.6:8000 \
  --rank 2=http://10.0.0.7:8000 \
  --rank 3=http://10.0.0.8:8000 \
  --state-dir /var/lib/ft-controller \
  --escalate-cmd 'kubectl delete pod -l world={world}'
```

For a single-node test where every front end listens on 127.0.0.1, name the
store host explicitly: `--store-host 0=127.0.0.1 --store-host 1=127.0.0.1`
and so on.

| Flag | Default | Meaning |
|------|---------|---------|
| `--world NAME` | required | World name, used in request ids and state file names (`[A-Za-z0-9._-]`) |
| `--rank R=URL` | required, repeated | Front-end base URL of rank `R`, the rank's global data-parallel rank |
| `--store-host R=HOST` | the URL's host, if not loopback | Address rank `R` hosts the coordination store on (`dp_master_ip`) |
| `--initial-store-rank` | the lowest `--rank` | Rank hosting the store at start; must be the lowest `--rank` (vLLM's rule) |
| `--store-port-base` | `29650` | Port of the first store rebuild |
| `--poll-interval` | `500ms` | Time between status polls |
| `--call-timeout` | `2s` | Timeout of each status poll and order |
| `--unreachable-grace` | `10s` | During a fault, escalate once a rank has been unreachable this long (nothing proves it dead); must be longer than `--call-timeout` plus `--poll-interval` |
| `--wake-after` | `2s` | Wake survivors still healthy this long after the fault |
| `--wake-max-gap` | `30s` | Longest gap between two wakes of one rank |
| `--wake-timeout` | `2s` | Timeout of a wake request |
| `--max-rounds` | `3` | Rounds per incident before escalating |
| `--round-timeout` | none | Escalate if a round has not ended after this; by default it may run until the recovery deadline |
| `--recovery-deadline` | `110s` | Escalate if not recovered this long after the first survivor fault |
| `--retry-abort` | off | Send `{"abort": true}` with retry rounds (vLLM 0.34.0 ignores it) |
| `--pause-survivors` | off | Send vLLM's `pause` order instead of a wake to healthy survivors while the pause trigger holds; every rank needs vllm#65200 (vLLM v0.36.0rc0 or later); not yet run on GPUs (see Pause) |
| `--pause-deadline` | `75s` | With `--pause-survivors`: escalate when a survivor that a pause may have stopped still reports `diagnosing` this long after its last pause; must be longer than 3 × `--call-timeout` + `--poll-interval` and shorter than `--recovery-deadline` (see Pause) |
| `--state-dir DIR` | required unless `--dry-run` | Epoch and last round record |
| `--escalate-cmd TEMPLATE` | none | Run through `sh -c` when escalating (see Escalation command) |
| `--escalate-timeout` | `30s` | Kill the escalation command and its process group after this |
| `--dry-run` | off | Log decisions; send nothing, run nothing, write nothing (see below) |
| `--log-format` | `text` | `text` or `json` logs on stderr; `RUST_LOG` sets the level |

Durations accept `500ms`, `10s`, `2m` and so on. Each must be positive and
at most one day.

## State, escalation and output

- **State directory.** `<world>.epoch.json` holds the epoch and
  `<world>.round.json` the last round record: `world`, `epoch`, `seq`,
  `request_id`, `instruction`, `params`, `removed`, `survivors`, `store`,
  `sent_at` (when it was recorded) and `not_after` (the round's end; both
  RFC 3339, UTC), `next_store_port`, `escalated`, and `recovered`. Each file
  is replaced atomically (temporary file, fsync, rename, fsync of the
  directory). A missing state directory is created at start (a dry run
  creates nothing), and the parent of each directory created is synced too.
  Every start (except a dry run) also syncs the state directory's
  ancestors, up to the first one the controller may not read or whose
  filesystem cannot sync directories, in case an earlier start stopped
  before it could. The record is written before any
  order is sent; a round that cannot be recorded is not sent and the
  controller escalates. Once the round recovers the world, or a restarted
  controller sees every rank healthy (see Restarts), `recovered` is set.
- **Restarts.** A restarted controller starts a new epoch and continues the
  store port sequence after `next_store_port`, so ports never repeat while
  the record is kept. If the last round was not followed by an escalation,
  the world runs with that round's survivors: `--rank` must list exactly
  those, because every round must reach every survivor (anything else
  exits with code 2 and names the listed ranks that are not survivors and
  the survivors left out), and if that round carried a store address,
  every later round carries one too. The record is written before the
  orders go out. So if that round removed ranks and the controller stopped
  before the round recovered the world (`recovered` is false), the removal
  may not have been applied: the engines may still count the removed ranks
  as members. A restarted controller then escalates instead of sending a
  round, until it has seen every rank healthy, which shows that the round
  took effect; it then sets `recovered` (a dry run writes nothing). After an
  escalation (`escalated` is true) the supervisor restarts the whole world,
  so any `--rank` list is accepted and the store is back on the lowest rank.
  Pauses are not recorded: a survivor that a pause stopped reports
  `unhealthy`, and a restarted controller treats it like any other
  `unhealthy` survivor. But a survivor still `diagnosing` from an earlier
  controller's pause counts as not paused: its `diagnosing` starts
  `--recovery-deadline` at once, which can run out, and escalate, before
  its stuck step ends. No pause deadline applies to it.
  To protect a world that was restarted some other way, delete
  `<world>.round.json` first; the epoch file keeps request ids unique.
- **Escalation fails closed.** The controller logs at error level, marks the
  last round record `escalated`, runs `--escalate-cmd` (see Escalation
  command) in its own process group, which is
  killed as a whole if the command runs longer than `--escalate-timeout` (a
  process that starts its own session, such as with `setsid` or as a
  daemon, leaves the group and is the command's own job), prints
  `FT_CONTROLLER_ESCALATED world=... reason=...` and exits with code 3, so a
  supervisor restarts the world. The reason is always one line: line breaks
  in vLLM errors are escaped.
- **Escalation command.** `--escalate-cmd` runs through `sh -c` with the
  world name in `FT_CONTROLLER_WORLD` and the reason in
  `FT_CONTROLLER_REASON`. `{world}` in the template becomes the world name in
  single quotes, which `--world` limits to letters, digits, `-`, `_` and `.`. The reason
  can carry text from a front end, such as a vLLM error, and the shell runs
  text put into its command as code, so the reason never goes there: a
  template with `{reason}` makes the controller refuse to start (exit code
  2). Read the reason from the environment, in double quotes
  (`notify "$FT_CONTROLLER_REASON"`), and pass it on only as data, such as
  `jq --arg r "$FT_CONTROLLER_REASON"` or
  `awk 'BEGIN { print ENVIRON["FT_CONTROLLER_REASON"] }'`. Anything that
  runs its input as code (`eval`, `sh -c`, `ssh`, shell arithmetic such as
  `$(( ))`) runs the reason as code too: never give it the reason.
- **Dry run.** Where it would escalate, a dry run prints
  `FT_CONTROLLER_WOULD_ESCALATE world=... reason=...`, does not exit, and
  watches again once every rank is healthy. As it sends no wakes or pauses,
  idle survivors never notice a fault, so a dry run often ends on the
  deadline. It logs the pauses it would send, at most 3 per rank and
  incident, as a real run sends. It sends no pause, so no pause deadline
  applies.
- **Exit codes.** 0 after SIGINT or SIGTERM, 1 when the controller itself
  fails (for example an unreadable state directory), 2 for bad arguments or
  a world that contradicts them (an engine id that is not its rank, a
  `--rank` list that is not exactly the last round's survivors unless an
  escalation followed that round), 3 after an escalation. A dry run never
  exits with code 3.
- **Recovery summary.** After each recovery the controller prints one line
  on stdout:

  ```text
  FT_CONTROLLER_RECOVERED world=w instruction=scale_down removed=[2] survivors=[0,1,3] rounds=1 detect_s=2.503 round_s=31.204 total_s=33.707 request_id=w-e1-r1-1a2b3c4d
  ```

  `detect_s` runs from the first fault evidence to the first round sent,
  `round_s` from the successful round to every survivor healthy, and
  `total_s` from the first evidence to recovered.
- **Logs** are structured `tracing` events on stderr, inside an
  `ft_controller{world=...}` span, with a `phase` field (`forming`, `watch`,
  `detect`, `wake`, `pause`, `decide`, `round`, `recovered`, `escalate`), the
  request id and elapsed times. Rank state changes are logged once per
  change.

## Design

| Module | Contents |
|--------|----------|
| `decision` | The host-neutral decision core: `decide` turns per-rank observations into `Wait`, `Wake`, `Pause`, `Cleared`, `Retry`, `ScaleDown` or `Escalate`; `judge_round` judges a round in flight; `check_identity` checks an engine id. No I/O, no clock reads |
| `engine` | `EngineFt` (status, apply, wake) and its HTTP implementation |
| `round` | `RoundStore` (epoch and round records) with file and memory implementations; request ids |
| `escalate` | `Escalator` and the `--escalate-cmd` implementation |
| `controller` | The loop that polls, decides and acts through those traits |
| `protocol`, `cli` | vLLM's wire types; the binary's arguments |

The I/O sits behind the three traits so the same core can run inside Engine
Group or the DEP #18892 world controller, and so tests can run it without
GPUs.

## Phase 1 limits

- One world per process, and a single controller replica: there is no lease
  yet, so two controllers for one world would race.
- Static membership from the command line, checked against the last round
  record at start (see Restarts).
- External load balancing only: each front end must manage one engine.
- No API key or client certificate support.
- The controller decides and orders; it never kills a process. A rank that
  is removed but still alive is left to vLLM and the supervisor.
- No fencing. Nothing can prove an unreachable rank dead, so a fault while a
  rank stays unreachable for `--unreachable-grace` ends in a full restart
  (escalation), never in a `scale_down` of that rank. This includes a rank
  whose front end exits before any status poll sees it answer `dead`, or,
  while the controller forms, before the poll that completes formation.

## Later phases

- Membership from discovery instead of flags.
- A lease with epoch fencing, for highly available controller replicas.
- Sidecar agents next to each rank, for evidence beyond the HTTP status and
  for fencing: a fenced rank is proven dead even when it is unreachable, so
  the world can scale it down instead of restarting.
- Rendering the controller and its world from Kubernetes resources.

## Tests

```bash
cargo test -p dynamo-ft-controller
```

Unit tests cover the decision core, the wire types, the state files, the
escalation command and the arguments. Integration tests (`tests/`) run the
controller over real HTTP against one fake front end per rank (axum). The
engine side follows vLLM 0.34.0: the status machine, the check-in rule
(scaled down from 10 s), failures before the vote that leave survivors
`unhealthy`, status pushes that replace the front end's entry, the
rejection of a second order in flight, store rebuilds, idle engines and lost
contact. The front end plays either the Python one of vLLM 0.34.0 or the
Rust one of vllm#69913 (see Front ends). Lost orders, orders taken up late
(after the 202 answer) and the 503 answers of the elastic-EP resize gate
are Python only. The scale_down, retry, store-host and unreachable-rank
tests also run in Rust mode. On those paths the Rust mode answers exactly
as the Python mode does by default, so these runs show the controller
works with both; they cannot tell the two apart. What does differ is
tested on its own: the 400 bodies and the orders each front end accepts,
the 404 without fault tolerance, and a status poll between the Python
front end's 202 and its mark. The Rust mode, and the #69913 bodies in the
`protocol.rs` and `engine.rs` unit tests, are a copy of #69913 at
fbaf15596d made by hand. Nothing compares them with upstream, so they must
be re-checked whenever #69913 changes (the spans to re-read are listed at
`FrontEnd` in `tests/common/mod.rs`). The fake records every controller
mistake it can see, including an order that removes a rank whose front end
never reported `dead`, and an order sent while an earlier one may still
start. The front end also plays vLLM main with vllm#65200: the Python one of
0.34.0 plus `pause`, read from #65200 by hand, and the check that `abort`
is a boolean, which vLLM 0.35.0 added. The other two refuse `pause` with
400. A test must allow pauses (`expect_pauses`); otherwise the fake
records any pause as a mistake. So the tests without `--pause-survivors`
show that the controller then sends no pause, and the tests that turn it
on without allowing pauses show that it sends none on lost contact, after
an unconfirmed removal, or in a dry run. The step in which an
engine meets the dead peer can be made to hang (`wake_hang` for a woken
idle engine, `stuck_step` for a busy one), as a stand-in for the collective
timeout. So a test shows that a paused idle world recovers without that
wait, and another that a paused survivor stuck in such a step starts the
deadline only at its real fault. Another stuck longer than
`--pause-deadline` escalates at it, also next to an idle survivor whose
`unhealthy` already runs the recovery deadline, and after another front end
refused its pause with 400. Pauses that every front end refuses, or that
never show, start no pause deadline. vLLM handles a pause after its 202
answer, so a status poll can still show the rank `healthy`: a test lets
every pause reach its engine only after one more poll, and the controller
sends no second pause. Another test has a gateway answer a pause with 429:
the controller sends a new pause, and pauses stay on.
`tests/binary.rs` runs the binary itself.
Timeouts are scaled down to milliseconds, so the whole suite runs in a few
seconds.
