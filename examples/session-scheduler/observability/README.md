<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Session scheduler dashboard

`session-scheduler-dashboard.json` shows if each tier gets what it was promised, and if not, why. It
uses standard Grafana panels only. Tier names come from the metrics, so your own tiers show up without
an edit.

## Import the dashboard

By hand: in Grafana, open **Dashboards > New > Import**, upload `session-scheduler-dashboard.json`,
and choose your Prometheus as the data source at the top of the page.

On Kubernetes, if Grafana runs with the dashboard sidecar, as in `kube-prometheus-stack`, run this from
`examples/session-scheduler`:

```bash
kubectl apply -k observability
```

This adds one ConfigMap to the `monitoring` namespace. If Grafana watches another namespace, change it
in `kustomization.yaml`.

## One deployment per namespace

**The dashboard adds up everything in the namespaces you choose.** Two deployments that run at the same time
then show as one: if one has 90% of a tier's turns on time and the other 0%, you see a figure in between.

- Give each deployment its own Kubernetes namespace. The manifests in `kubernetes` use fixed names, so two of
  them do not fit in one namespace anyway.
- If more than one namespace runs the scheduler, choose one under **Namespace** at the top of the page. The
  default, **All**, adds them up.

There is no choice by deployment, because no label names the deployment on every metric. `dynamo_namespace`
comes closest. On the router's metrics it is the namespace and name of the deployment. On the scheduler's and
the engines' metrics a hash of the worker settings follows, which changes when you change the workers. The load
client's metrics do not have the label.

## What Prometheus must scrape

| Source | Endpoint | Panels |
|---|---|---|
| Frontend: the scheduler and the router | `/metrics` on port 8000 | Every row but the last |
| Prefill and decode workers: vLLM | `/metrics` on port 9090 | The **(engines)** panels |
| Load client, if you run it | `/metrics` on its `--metrics-port` | The **Load client** row |

**Do not add a monitor for the frontend or the workers if you installed the Dynamo operator with its Helm
chart.** The chart makes PodMonitors for both when it finds the Prometheus operator's PodMonitor type in the
cluster. The setting is `dynamo-operator.dynamo.metrics.podMonitors.enabled` in the platform chart: `null`, the
default, detects it, `true` always makes them and `false` never does. If your Prometheus picks monitors by
label and shows no data, give them that label with `dynamo-operator.dynamo.metrics.podMonitors.labels`.

**The Load client row needs the `session-scheduler` branch of [this fork of AIPerf](https://github.com/callanjfox/aiperf/tree/session-scheduler).**
With any other client, or none, it stays empty. Add a scrape target for the client yourself. The per-worker panels group by the `pod` label, which
the PodMonitors add.

One scrape per frontend is right. If a second job scrapes the same pods, Prometheus holds every series twice.
The dashboard's queries count each series once, so its numbers stay correct, but your own queries may double.

After you change a query here or in `dev/observability`, run `python3 -m unittest test_queries.py` in this
directory. It finds queries that would count twice, and grouping mistakes that Prometheus rejects. It does not
parse PromQL: for the alert rules, also run `promtool check rules`.

## How to read it

Read from the top. Each panel has a short description behind its info icon.

| Row | Question it answers |
|---|---|
| Promises | Is each tier on time, and does anyone wait past the limit? |
| Who is where | How many families are seated, waiting, resting or refused? |
| Output | How many tokens per second, and how many of them on time? |
| Why turns are held or refused | Which rule holds or refuses them? |
| What the scheduler is acting on | How close is each forecast or load to its limit, and was the forecast right? |
| Engines | Are the prefill and decode workers busy, and does the KV fit? |
| Load client | What did the users see? Closed by default |

- **Offered** counts every turn users sent. **Admitted** counts turns of families that were let in. Read
  them together. Offered low with admitted high means the tier has more users than fit. Admitted low
  means turns that were let in ran late.
- A family is a session and its sub-agents.
- The end of each title names the source: scheduler, router, engines or load client. The scheduler and
  the load client can differ. The client's times include the network, and the scheduler counts each
  retry of a refused turn as a refusal.
- A turn is counted when it ends or is first refused. **Late, no token yet** shows late turns that are
  not counted yet.
- p50 and p90 are estimated from histogram buckets. They are exact only at a bucket edge.
- **What agents are doing**, in the **Load client** row, needs the load client option
  `--metrics-per-agent`.
