---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Write a Planner Plugin
subtitle: Add your own prediction, scaling or limit logic to the Planner as a gRPC plugin that runs next to it
---

A Planner plugin adds your own logic to the Planner's decisions without changing Dynamo: your own traffic forecast, your own replica proposal, or a limit such as "never more than two decode workers". This page runs the reference plugin next to a Planner on Kubernetes, registers it, and checks that it changes decisions. Then it shows where to put your own logic.

For how the pipeline runs each tick, see [Planner Design](planner-design.md). For every configuration field, see [ExternalPluginEntry](../../../../reference/components/planner-configuration.mdx#externalpluginentry).

## Choose a Stage

Every tick runs four stages in order. A plugin serves one stage. The Planner's own algorithms run as builtin plugins in the same stages, so your plugin's result is merged with theirs.

| Stage | Your plugin returns | Use it to |
|---|---|---|
| `predict` | Predicted request count, input and output sequence length, KV hit rate, accept length. Fields you leave unset keep the previous plugin's value | Replace or refine the traffic forecast for throughput-based scaling |
| `propose` | Replica targets per component, each `SET`, `AT_LEAST` or `AT_MOST` | Propose your own replica counts |
| `reconcile` | Replica targets, same form | Reshape the merged proposals |
| `constrain` | Bounds only: `AT_LEAST` raises a floor, `AT_MOST` lowers a ceiling. A `SET` is dropped | Enforce limits, such as a ceiling per component |

Within a stage, a smaller `priority` number is more authoritative. After `constrain`, the Planner still applies the replica floors and the GPU budget to every target.

The contract is `components/src/dynamo/planner/plugins/proto/v1/plugin.proto`. Any language with gRPC can serve it. The Python reference implementation is `components/src/dynamo/planner/examples/external_plugin/reference_runner.py`, which ships in the `dynamo-planner` image.

## Run the Reference Plugin

This procedure adds a `constrain` plugin that caps decode at two replicas, to a DGD whose Planner already scales decode.

<Steps>
<Step title="Run the plugin next to the Planner">

Add the plugin as a second container of the Planner component. It listens on the pod's loopback interface, so only containers in the Planner pod can reach it.

```yaml
  - name: Planner
    type: planner
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/dynamo-planner:<version>
          command: [python3, -m, dynamo.planner]
          args:
          - --config
          - '<planner configuration, see the next step>'
        - name: decode-cap
          image: nvcr.io/nvidia/ai-dynamo/dynamo-planner:<version>
          command: [python3, -m, dynamo.planner.examples.external_plugin.reference_runner]
          args: [--listen=127.0.0.1:9099, --stage=constrain, --plugin-id=decode-cap, --prefill=4, --decode=2]
```

`--prefill` and `--decode` are the ceilings the reference plugin returns on every call.

</Step>
<Step title="Register the plugin" id="register-the-plugin">

List the plugin under `scheduling.external_plugins` in the Planner configuration, and allow plaintext gRPC:

```json
{
  "environment": "kubernetes",
  "backend": "vllm",
  "mode": "disagg",
  "scheduling": {
    "external_plugins": [
      {"plugin_id": "decode-cap", "plugin_type": "constrain", "priority": 1, "endpoint": "grpc://127.0.0.1:9099"}
    ]
  },
  "plugin_registration": {
    "auth": {"trusted_sources": ["allow_unauthenticated"]},
    "transport": {"allow_insecure_grpc": true}
  }
}
```

- `allow_insecure_grpc` is required for any `grpc://` endpoint; the Planner does not support TLS to plugins yet. Without it, the plugin is rejected and the Planner runs without it.
- `allow_unauthenticated` is for development. For production, set `trusted_sources: ["static_secret"]` with `static_secrets`, and the matching `auth_token` on the plugin entry, from a mounted Secret; see [plugin_registration](../../../../reference/components/planner-configuration.mdx#scheduling-and-plugin-pipeline).

In a DGDR, put the same fields under `spec.features.planner`.

</Step>
<Step title="Check that the Planner accepted it">

```bash
kubectl logs -n "$NAMESPACE" <planner-pod> -c main | grep -E "decode-cap|external plugin bootstrap"
```

```text
register accepted plugin_id=decode-cap type=constrain priority=1 endpoint=grpc://127.0.0.1:9099 subject=anonymous auth_source=allow_unauthenticated
register_external_from_config: accepted plugin_id=decode-cap type=constrain endpoint=grpc://127.0.0.1:9099
external plugin bootstrap: accepted=1 (all entries OK)
```

`accepted=0 failed=1` with `reason=transport_build_failed` means `allow_insecure_grpc` is not set; see [An External Plugin Is Rejected](troubleshoot-the-planner.mdx#an-external-plugin-is-rejected).

</Step>
<Step title="Check that it changes decisions">

Send enough traffic that the Planner wants a third decode worker, then read the summary and the plugin metrics:

```bash
kubectl logs -n "$NAMESPACE" <planner-pod> -c main | grep "\[summary\]" | tail -3
kubectl port-forward -n "$NAMESPACE" pod/<planner-pod> 9085:9085
curl -s localhost:9085/metrics | grep -E "plugin_evaluations_total|constrain_capped_total" | grep -v "^#"
```

```text
[summary] HOLD | current: prefill=1 decode=2 | recommended: prefill=- decode=- (delta: +0 / +0) | load_reason=scale_up throughput_reason=n/a | est_ttft=0.0ms est_itl=0.0ms

dynamo_planner_plugin_evaluations_total{plugin_id="decode-cap",result="at_most",stage="constrain"} 25.0
dynamo_planner_constrain_capped_total{source="decode-cap",sub_component_type="decode"} 11.0
```

Load-based scaling still proposes a scale-up (`load_reason=scale_up`), but the ceiling holds decode at two. `constrain_capped_total` counts the ticks your plugin lowered a target.

</Step>
</Steps>

## Write Your Own Plugin

1. Copy `reference_runner.py` into your own package.
2. Replace the fixed response in the class for your stage (`_DeterministicPredictPlugin`, `_DeterministicProposePlugin`, `_DeterministicReconcilePlugin` or `_DeterministicConstrainPlugin`) with your logic. The request carries the tick's pipeline context: observed traffic, forward pass metrics, worker state and, after `predict`, the predictions.
3. Return the same message types. Leave a field or a component target unset to express no opinion.
4. Build an image and run it as in [Run the Reference Plugin](#run-the-reference-plugin).

Keep each call fast. The Planner waits `plugin_registration.transport.request_timeout_seconds` (default 5) for one plugin call, and `scheduling.tick_max_duration_seconds` (default 30) for a whole tick. A plugin that times out is skipped for that tick and the stage continues with the other plugins.

To run a plugin less often than every tick, set `execution_interval_seconds` on its entry, and `hold_policy` to reuse its last answer (`HOLD_LAST`) or give no opinion (`ACCEPT_WHEN_IDLE`) in between. Plugins can also register themselves at runtime through the registration gateway (`scheduling.gateway`), or run inside the Planner process (`plugin_registration.in_process_plugins`); see the [Planner Configuration reference](../../../../reference/components/planner-configuration.mdx#scheduling-and-plugin-pipeline).

A Planner with live retune and scaling enabled rejects external plugins; see [Retune](../../../../reference/components/planner-configuration.mdx#retune-experimental).

## Related Topics

- [Planner Design](planner-design.md)
- [Verify and Monitor the Planner](verify-and-monitor-the-planner.mdx)
- [Troubleshoot the Planner](troubleshoot-the-planner.mdx)
