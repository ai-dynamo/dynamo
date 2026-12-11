---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Set Up Alerts
subtitle: Load Prometheus alerting rules that catch an unservable model, failing requests, overload, and slow tokens
---

Load a set of Prometheus alerting rules that fire when a Dynamo deployment stops serving a model, fails requests, sheds load, or misses a latency target. The rules use only Dynamo's own metrics, so they work with every engine. This page loads them into the Prometheus that the Kubernetes or local observability stack installs, then tests one.

Prerequisites: Prometheus already scrapes the frontend and the workers. On Kubernetes, install the stack from [Observability](../../../../kubernetes/installation/observability.md); locally, from [Install Observability](../../../../cli/installation/observability.mdx).

## What the Rules Cover

| Alert | Fires when | Severity |
|---|---|---|
| `DynamoFrontendDown` | Prometheus cannot scrape a frontend for 1 minute | critical |
| `DynamoModelMissing` | No frontend has the named model registered for 2 minutes | critical |
| `DynamoModelNotReady` | A frontend has the model registered but cannot route to it for 2 minutes | critical |
| `DynamoRequestFailures` | Requests fail for a server-side reason for 5 minutes | critical |
| `DynamoWorkersExcluded` | Discovered workers stay excluded from routing for 5 minutes | warning |
| `DynamoOverloadRejections` | Dynamo rejects requests as overloaded (HTTP 529 by default, set by `DYN_HTTP_OVERLOAD_STATUS_CODE`, or 429) for 5 minutes | warning |
| `DynamoSlowTimeToFirstToken` | p95 time to first token stays above the target for 10 minutes | warning |
| `DynamoSlowInterTokenLatency` | p95 inter-token latency stays above the target for 10 minutes | warning |
| `DynamoEngineErrors` | An engine's `generate()` returns errors for 5 minutes | warning |
| `DynamoRequestMigrations` | Requests were moved off a failed worker in the last 10 minutes | info |
| `DynamoMetricsDropped` | A process dropped a metric family from `/metrics` | warning |

The availability alerts watch the model's readiness series and `dynamo_frontend_failures_total`, not an error rate computed from `dynamo_frontend_requests_total`. When every worker of a model is gone, the frontend first answers 503 and then removes the model and answers 404, and most of those responses never reach the per-model request counter. An error-rate alert stays quiet through such an outage. [Requests Fail with 404 or 503](find-the-metric-for-a-symptom.mdx#requests-fail-with-404-or-503) explains how each response is counted.

## Write the Rule File

Save the rules as `dynamo-alerts.yml`, then change two things for your deployment:

- In `DynamoModelMissing`, replace `Qwen/Qwen3-0.6B` with the model name you serve. Copy the rule once per model.
- In `DynamoSlowTimeToFirstToken` and `DynamoSlowInterTokenLatency`, replace `2` seconds and `0.1` seconds with your latency targets.

```yaml title="dynamo-alerts.yml"
groups:
  - name: dynamo
    rules:
      - alert: DynamoFrontendDown
        expr: up{job=~".*dynamo-frontend"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Prometheus cannot scrape the Dynamo frontend {{ $labels.instance }}"

      - alert: DynamoModelNotReady
        expr: dynamo_frontend_model_ready == 0
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Frontend {{ $labels.instance }} cannot route requests for {{ $labels.model }}"

      - alert: DynamoModelMissing
        expr: absent(dynamo_frontend_model_ready{model="Qwen/Qwen3-0.6B"})
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "No frontend has Qwen/Qwen3-0.6B registered"

      - alert: DynamoWorkersExcluded
        expr: dynamo_frontend_router_workers{state="excluded"} > 0
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "{{ $value }} {{ $labels.worker_type }} workers for {{ $labels.model }} are discovered but not routable"

      - alert: DynamoRequestFailures
        expr: |
          sum by (instance, class, reason) (
            rate(dynamo_frontend_failures_total{class=~"Unavailable|DeadlineExceeded|Internal|BackendProtocol"}[5m])
          ) > 0
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "Frontend {{ $labels.instance }} fails requests: {{ $labels.class }} ({{ $labels.reason }})"

      - alert: DynamoOverloadRejections
        expr: sum by (model) (rate(dynamo_frontend_requests_total{error_type="overload"}[5m])) > 0
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Dynamo is rejecting {{ $labels.model }} requests as overloaded"

      - alert: DynamoSlowTimeToFirstToken
        expr: |
          histogram_quantile(0.95,
            sum by (model, le) (rate(dynamo_frontend_time_to_first_token_seconds_bucket[5m]))
          ) > 2
        for: 10m
        labels:
          severity: warning
        annotations:
          summary: "p95 time to first token for {{ $labels.model }} is {{ $value | humanizeDuration }}"

      - alert: DynamoSlowInterTokenLatency
        expr: |
          histogram_quantile(0.95,
            sum by (model, le) (rate(dynamo_frontend_inter_token_latency_seconds_bucket[5m]))
          ) > 0.1
        for: 10m
        labels:
          severity: warning
        annotations:
          summary: "p95 inter-token latency for {{ $labels.model }} is {{ $value | humanizeDuration }}"

      - alert: DynamoEngineErrors
        expr: sum by (dynamo_namespace, dynamo_component, instance) (rate(dynamo_component_errors_total{error_type="generate"}[5m])) > 0
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Engine on {{ $labels.instance }} returns errors"

      - alert: DynamoRequestMigrations
        expr: |
          sum by (model) (increase(dynamo_frontend_model_migration_total[10m])) > 0
          or
          (
            sum by (model) (dynamo_frontend_model_migration_total)
            unless
            sum by (model) (dynamo_frontend_model_migration_total offset 10m)
          )
        labels:
          severity: info
        annotations:
          summary: "Requests for {{ $labels.model }} were moved off a failed worker"

      - alert: DynamoMetricsDropped
        expr: increase(dynamo_metrics_merge_conflicts_total[15m]) > 0
        labels:
          severity: warning
        annotations:
          summary: "{{ $labels.instance }} dropped a metric family from /metrics"
```

Notes on the expressions:

- `DynamoFrontendDown` matches the scrape job by suffix. The local stack names the job `dynamo-frontend`; on Kubernetes the operator's `PodMonitor` produces `dynamo-system/dynamo-frontend`, with the namespace of the Dynamo platform release in front.
- `DynamoModelNotReady` and `DynamoModelMissing` cover different failures. The readiness series reads `0` when the model is registered but no complete serving topology exists, for example decode workers without a prefill worker. When every worker of an aggregated model exits, the series disappears instead, and only `DynamoModelMissing` fires.
- The migration counter gets its first series at the first migration, and `increase()` cannot see that first step. The second half of `DynamoRequestMigrations` fires on a series that is new in the last 10 minutes.

Check the file before loading it. The Prometheus image includes `promtool`:

```bash
docker run --rm -v "$PWD:/rules" --entrypoint promtool \
  prom/prometheus:v3.4.1 check rules /rules/dynamo-alerts.yml
```

```text
Checking /rules/dynamo-alerts.yml
  SUCCESS: 11 rules found
```

## Load the Rules on Kubernetes

The kube-prometheus-stack chart runs the Prometheus Operator, which loads rules from `PrometheusRule` resources. With the install command on the [Observability](../../../../kubernetes/installation/observability.md#kube-prometheus-stack) page, Prometheus selects rules labeled `release: prometheus`, the Helm release name, from every namespace.

<Steps toc={true}>
<Step title="Check the rule selector" id="check-the-rule-selector">

Confirm the label your Prometheus selects:

```bash
kubectl get prometheus -n monitoring -o jsonpath='{.items[0].spec.ruleSelector}'
```

```text
{"matchLabels":{"release":"prometheus"}}
```

If your release has another name, use its label in the next step.

</Step>
<Step title="Create the PrometheusRule" id="create-the-prometheusrule">

Wrap the rule file in a `PrometheusRule` and apply it:

```bash
kubectl apply -n monitoring -f - <<EOF
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: dynamo-alerts
  labels:
    release: prometheus
spec:
$(sed 's/^/  /' dynamo-alerts.yml)
EOF
```

</Step>
<Step title="Verify that Prometheus loaded the rules" id="verify-kubernetes-rules">

Port-forward Prometheus and open `http://localhost:9090/rules`:

```bash
kubectl port-forward svc/prometheus-kube-prometheus-prometheus 9090:9090 -n monitoring
```

The `dynamo` group lists 11 rules, each with health `OK`. The Prometheus Operator reloads Prometheus after it sees the new resource, so the group can take a minute to appear.

</Step>
</Steps>

## Load the Rules on the Local Stack

The local stack runs Prometheus from `dev/docker-observability.yml` with the configuration in `dev/observability/prometheus.yml`. Run these steps from the root of the Dynamo repository.

<Steps toc={true}>
<Step title="Add the rule file to the configuration" id="add-the-rule-file">

Save the rules as `dev/observability/dynamo-alerts.yml`, then add this block to the end of `dev/observability/prometheus.yml`:

```yaml
rule_files:
  - /etc/prometheus/dynamo-alerts.yml
```

</Step>
<Step title="Mount the rule file" id="mount-the-rule-file">

In `dev/docker-observability.yml`, add the file to the `prometheus` service's volumes:

```yaml
    volumes:
      - ./observability/prometheus.yml:/etc/prometheus/prometheus.yml
      - ./observability/dynamo-alerts.yml:/etc/prometheus/dynamo-alerts.yml
```

</Step>
<Step title="Recreate Prometheus" id="recreate-prometheus">

```bash
docker compose -f dev/docker-observability.yml up -d prometheus
```

Open `http://localhost:9090/rules` and confirm the `dynamo` group lists 11 rules. After later edits to the rule file, reload without a restart:

```bash
curl -X POST http://localhost:9090/-/reload
```

</Step>
</Steps>

## Test an Alert

Stop the workers of a running deployment and watch the availability alerts. This takes the model offline, so use a test deployment.

<Steps toc={true}>
<Step title="Stop the workers" id="stop-the-workers">

Locally, stop every worker process. On Kubernetes, scale the worker components of a test deployment to zero.

</Step>
<Step title="Watch the alerts" id="watch-the-alerts">

Open `http://localhost:9090/alerts`. Within a scrape interval `DynamoModelMissing` turns `PENDING`, and after its 2-minute `for` period it turns `FIRING`. Requests sent while the frontend still knows the model return 503 and count toward `DynamoRequestFailures`.

</Step>
<Step title="Restore the workers" id="restore-the-workers">

Start the workers again. The model's readiness series returns and the alerts resolve at the next evaluation.

</Step>
</Steps>

## Send Alerts to People

Prometheus evaluates the rules; Alertmanager sends the notifications. kube-prometheus-stack installs Alertmanager by default and connects Prometheus to it, so configure receivers, such as email, Slack, or PagerDuty, in its `alertmanager.config` Helm value; see the [Alertmanager configuration reference](https://prometheus.io/docs/alerting/latest/configuration/). The local stack has no Alertmanager: firing alerts appear only on the Prometheus `/alerts` page.

## Related Topics

- [Find the Metric for a Symptom](find-the-metric-for-a-symptom.mdx): what to check when an alert fires
- [Follow a Request Through the Logs](follow-a-request-through-the-logs.mdx): find the requests behind a failure
- [Metrics Catalog](../../../../reference/observability/metrics-catalog.mdx): definitions of every metric the rules use
