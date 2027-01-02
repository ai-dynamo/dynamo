<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experimental restoration with pre-provisioned standbys

The [RFC](../../docs/fern/pages/developer-guide/knowledge-base/concepts/fault-tolerance/ft-scale-up-rfc.md)
describes the deployment model. This adapter handles one external-LB world.
Keep a single writer and disable planned Elastic EP changes for that world.
The supervisor owns process fencing, placement, device mapping, launcher
credentials, routes and full restarts. It must be able to observe the journal.
This controller does not create Kubernetes pods or reset GPUs.

## Start a world

Use a qualified build implementing [vLLM #68379](https://github.com/vllm-project/vllm/pull/68379).
All ranks need the same model and configuration, one rank and API server per
allocation, TP=1, FT, external DP load balancing, expert parallelism, EPLB with
enough redundant experts, accessible weights, NIXL EP and Elastic EP enabled
with a maximum DP size at least the initial width. Keep FT status readable
during growth. The capability declaration below is the supervisor's attestation.
The controller cannot infer this capability from the status schema.

```bash
dynamo-ft-controller --world decode --state-dir /state \
  --rank 0=http://10.1.0.10:8000 --rank 1=http://10.1.0.11:8000 \
  --restore-capacity=standby --standby-inventory /run/ft/world.json \
  --launcher-token-file /run/secrets/launcher-token
```

Provide an atomic JSON snapshot. The array index is the permanent DP slot.
Replace the example expiry with a short, renewable RFC 3339 deadline.
Increase the revision on every update. Use a unique immutable instance UID
per process incarnation and a device UUID per allocation.

```json
{
  "world": "decode",
  "incarnation": "decode-1",
  "revision": 1,
  "valid_until": "2027-01-01T00:00:00Z",
  "vllm_build": "dfe3895a",
  "ft_scale_up": true,
  "rpc_port": 13345,
  "slots": [
    {
      "instance": {"uid":"a","api":"http://10.1.0.10:8000","host":"10.1.0.10","device":"GPU-A"},
      "eligible": true
    },
    {
      "instance": {"uid":"b","api":"http://10.1.0.11:8000","host":"10.1.0.11","device":"GPU-B"},
      "eligible": true
    }
  ]
}
```

The supervisor must restrict writes to this file. Use direct endpoints on
a protected network. The launcher receives a bearer token and requires HTTPS
except on loopback. Keep its identity stable for the entire operation. The
DP RPC port is independent of the FT store port range. Use a durable state
directory and a supervisor that handles exit code 3.

## Handle a loss

1. Resolve hardware events against the current device, process UID and slot.
   Discard stale observations upstream. Set `eligible` to false on affected
   slots. An alert wakes an active engine once per quarantine interval.
   Only a vLLM `dead` report proves death. Keep the failed allocation out
   of routing. Expired snapshots prevent new growth. A fault that requires
   a new recovery order without a valid placement escalates to the supervisor.
2. Watch `/state/decode.round.json`. After a confirmed shrink, the controller
   checks every survivor and records `capacity.serving_restored_at`. Fence
   the displaced process against restart. For each missing slot, retain the
   old instance, set eligibility for the replacement, and add a candidate
   with the current `capacity.generation`. For the first loss of slot 1
   the updated slot could look like this.

   ```json
   {
     "instance": {"uid":"b","api":"http://10.1.0.11:8000","host":"10.1.0.11","device":"GPU-B"},
     "eligible": true,
     "candidate": {
       "generation": 1,
       "fenced_uid": "b",
       "instance": {"uid":"c","api":"http://10.1.0.12:8000","host":"10.1.0.12","device":"GPU-C"},
       "launcher": "https://launcher-c.example.org"
     }
   }
   ```

3. Supply a launcher implementing the [IRO-style contract](https://github.com/llm-d-incubation/llm-d-resiliency/pull/130).
   GET `/ranks/1` returns `{"rank":1,"size":2,"pod_uid":"c","state":"standby","request_id":""}`.
   After every survivor accepts the same growth request, the controller
   POSTs `pod_uid`, `request_id`, `master_ip` and `rpc_port` to the same path.
   Start the fixed profile with `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH=1`, the
   original rank, full DP width, local size one and supplied bootstrap address.
   Deduplicate identical requests, reject conflicts and report `started` with
   that request ID only while the process is running.
4. Wait for `capacity.growth.publishing=true` on a non-escalated, unexpired
   operation. Survivors must report matching completion and every rank must
   pass health and eight-token inference checks. Publish routes idempotently
   for the verified set. Atomically promote each candidate's instance, remove
   the candidate and set the top-level `published_request_id` in the inventory
   to `capacity.growth.id`. Keep launchers available until the controller
   rechecks inference and records `capacity.capacity_restored_at` and the new
   active set in `survivors`. Withdraw routes if the operation escalates.
   The journal retains the last shrink's instruction and removed list.

## Deadlines and restarts

The default capacity wait of 15 minutes logs a deficit and continues watching.
The growth deadline of 8 minutes includes publication. Verification gets 30
seconds per phase. Override these with `--capacity-wait-timeout`,
`--growth-timeout` and `--verify-timeout`. Configure `--call-timeout` for
individual HTTP requests, including a direct eight-token completion.

Restart with the same baseline rank arguments, state directory and fresh
inventory. The journal supplies the current endpoints. A restart never
replays a survivor order or extends a growth deadline. A conflict or expired
growth escalates to the supervisor. A full restart needs a new incarnation
and matching initial ranks. Enable the feature on a fresh world without
legacy rounds. Keep the default `off` for unqualified builds.

Run `cargo test -p dynamo-ft-controller --test standby` to exercise the
controller binary against loopback HTTP fixtures. GPU qualification and
model quality checks are separate.
