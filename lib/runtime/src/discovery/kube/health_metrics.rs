// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use anyhow::Result;
use kube::{Api, api::ListParams};
use parking_lot::Mutex;
use prometheus::{Gauge, IntCounter, IntCounterVec, Opts};
use tokio::time::{Instant, MissedTickBehavior, interval, timeout};
use tokio_util::task::AbortOnDropHandle;

use super::DynamoWorkerMetadata;
use crate::{CancellationToken, MetricsRegistry};

const PROBE_INTERVAL: Duration = Duration::from_secs(10);
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);
const PROBE_AGE: &str = "dynamo_runtime_kube_discovery_last_successful_probe_age_seconds";
const WATCH_ERRORS: &str = "dynamo_runtime_kube_discovery_watch_errors_total";

/// A bounded metadata list checks API access even before any workers register.
/// It says nothing about watch progress or local cache synchronization.
pub(super) async fn check_connection(api: &Api<DynamoWorkerMetadata>) -> Result<()> {
    api.list_metadata(&ListParams::default().limit(1)).await?;
    Ok(())
}

pub(super) struct HealthMetrics {
    pub(super) endpoint_slice_errors: IntCounter,
    pub(super) pod_errors: IntCounter,
    pub(super) metadata_errors: IntCounter,
    last_success: Option<Arc<Mutex<Instant>>>,
}

impl HealthMetrics {
    pub(super) fn new(registry: Option<&MetricsRegistry>) -> Self {
        let errors = IntCounterVec::new(
            Opts::new(
                WATCH_ERRORS,
                "Kubernetes discovery reflector errors by watched resource",
            ),
            &["resource"],
        )
        .expect("fixed discovery counter name and label are valid");
        let endpoint_slice_errors = errors.with_label_values(&["endpointslices"]);
        let pod_errors = errors.with_label_values(&["pods"]);
        let metadata_errors = errors.with_label_values(&["dynamoworkermetadatas"]);

        let last_success = registry.map(|registry| {
            registry.add_metric_or_warn(Box::new(errors), WATCH_ERRORS);
            let age = Gauge::new(
                PROBE_AGE,
                "Seconds since the last successful Kubernetes API probe, or since monitoring started if none succeeded",
            )
            .expect("fixed discovery gauge name is valid");
            registry.add_metric_or_warn(Box::new(age.clone()), PROBE_AGE);

            // Sample at scrape time so age keeps growing even during a stalled request.
            let last_success = Arc::new(Mutex::new(Instant::now()));
            let timestamp = last_success.clone();
            registry.add_update_callback(Arc::new(move || {
                age.set(timestamp.lock().elapsed().as_secs_f64());
                Ok(())
            }));
            last_success
        });
        Self {
            endpoint_slice_errors,
            pod_errors,
            metadata_errors,
            last_success,
        }
    }

    /// The daemon owns the handle so a terminated reflector also stops the probe.
    pub(super) fn spawn_probe(
        &self,
        api: &Api<DynamoWorkerMetadata>,
        cancel: &CancellationToken,
    ) -> Option<AbortOnDropHandle<()>> {
        let last_success = self.last_success.clone()?;
        let api = api.clone();
        let cancel = cancel.clone();
        Some(AbortOnDropHandle::new(tokio::spawn(async move {
            let mut ticks = interval(PROBE_INTERVAL);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
            cancel
                .run_until_cancelled(async {
                    loop {
                        ticks.tick().await;
                        if let Ok(Ok(())) = timeout(PROBE_TIMEOUT, check_connection(&api)).await {
                            *last_success.lock() = Instant::now();
                        }
                    }
                })
                .await;
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        daemon::{DaemonOutputs, DaemonState, DiscoveryDaemon},
        utils::{KubeDiscoveryMode, KubeDiscoveryTarget, PodInfo},
    };
    use super::*;
    use axum::{body::Body, http::Response};
    use std::io;
    use tokio::sync::{broadcast, mpsc, oneshot, watch};

    type Reply = oneshot::Sender<io::Result<Response<Body>>>;

    fn start_probe(
        registry: &MetricsRegistry,
        cancel: &CancellationToken,
    ) -> (AbortOnDropHandle<()>, mpsc::Receiver<Reply>) {
        let (tx, rx) = mpsc::channel(1);
        let service = tower::service_fn(move |_| {
            let (reply, response) = oneshot::channel();
            tx.try_send(reply).unwrap();
            async move { response.await.unwrap() }
        });
        let api = Api::namespaced(kube::Client::new(service, "default"), "default");
        let task = HealthMetrics::new(Some(registry))
            .spawn_probe(&api, cancel)
            .unwrap();
        (task, rx)
    }

    async fn next_probe(rx: &mut mpsc::Receiver<Reply>) -> Reply {
        timeout(PROBE_INTERVAL + Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap()
    }

    async fn succeed(reply: Reply) {
        let body = Body::from(
            r#"{"apiVersion":"meta.k8s.io/v1","kind":"PartialObjectMetadataList","metadata":{},"items":[]}"#,
        );
        reply.send(Ok(Response::new(body))).unwrap();
        // With paused time, advance only after the client has consumed the response.
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    fn age(registry: &MetricsRegistry) -> f64 {
        let text = registry.prometheus_expfmt_combined().unwrap();
        text.lines()
            .find_map(|line| line.strip_prefix(PROBE_AGE))
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }

    fn assert_errors(registry: &MetricsRegistry, expected: [u64; 3]) {
        let text = registry.prometheus_expfmt_combined().unwrap();
        assert!(text.contains(&format!("# TYPE {PROBE_AGE} gauge")));
        assert!(text.contains(&format!("# TYPE {WATCH_ERRORS} counter")));
        let samples: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with(WATCH_ERRORS))
            .collect();
        assert_eq!(samples.len(), 3);
        let resources = ["endpointslices", "pods", "dynamoworkermetadatas"];
        for (resource, count) in resources.into_iter().zip(expected) {
            let sample = format!(r#"{WATCH_ERRORS}{{resource="{resource}"}} {count}"#);
            assert!(samples.contains(&sample.as_str()), "{text}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn healthy_probes_reset_age_without_watch_errors() {
        let registry = MetricsRegistry::new();
        let cancel = CancellationToken::new();
        let (task, mut rx) = start_probe(&registry, &cancel);
        succeed(next_probe(&mut rx).await).await;
        let second = next_probe(&mut rx).await;
        assert!(age(&registry) >= PROBE_INTERVAL.as_secs_f64() - 0.01);
        succeed(second).await;
        assert!(age(&registry) < 0.01);
        assert_errors(&registry, [0, 0, 0]);
        cancel.cancel();
        timeout(Duration::from_millis(10), task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn refused_and_hung_probes_age_until_recovery_and_cancel_in_flight() {
        let registry = MetricsRegistry::new();
        let cancel = CancellationToken::new();
        let (task, mut rx) = start_probe(&registry, &cancel);
        succeed(next_probe(&mut rx).await).await;
        next_probe(&mut rx)
            .await
            .send(Err(io::ErrorKind::ConnectionRefused.into()))
            .unwrap();
        let mut hung = next_probe(&mut rx).await;
        let refused_age = age(&registry);
        assert!(refused_age >= 2.0 * PROBE_INTERVAL.as_secs_f64() - 0.01);
        timeout(PROBE_TIMEOUT + Duration::from_millis(10), hung.closed())
            .await
            .unwrap();
        assert!(age(&registry) >= refused_age + PROBE_TIMEOUT.as_secs_f64());
        let recovery = next_probe(&mut rx).await;
        assert!(age(&registry) >= 3.0 * PROBE_INTERVAL.as_secs_f64() - 0.01);
        succeed(recovery).await;
        assert!(age(&registry) < 0.01);
        assert_errors(&registry, [0, 0, 0]);

        let in_flight = next_probe(&mut rx).await;
        cancel.cancel();
        timeout(Duration::from_millis(10), task)
            .await
            .unwrap()
            .unwrap();
        assert!(in_flight.is_closed());
    }

    #[tokio::test(start_paused = true)]
    async fn dropping_the_daemon_probe_aborts_a_pending_request() {
        let registry = MetricsRegistry::new();
        let cancel = CancellationToken::new();
        let (task, mut rx) = start_probe(&registry, &cancel);
        let mut pending = next_probe(&mut rx).await;
        tokio::time::sleep(PROBE_TIMEOUT / 2).await;
        assert!(age(&registry) >= (PROBE_TIMEOUT / 2).as_secs_f64());
        drop(task);
        timeout(Duration::from_millis(10), pending.closed())
            .await
            .unwrap();
        assert!(!cancel.is_cancelled());
    }

    #[rstest::rstest]
    #[case(KubeDiscoveryMode::Pod, [1, 0, 1])]
    #[case(KubeDiscoveryMode::Container, [0, 1, 1])]
    #[tokio::test(start_paused = true)]
    async fn watch_errors_follow_the_active_reflectors(
        #[case] mode: KubeDiscoveryMode,
        #[case] expected: [u64; 3],
    ) {
        let registry = MetricsRegistry::new();
        let metrics = HealthMetrics::new(Some(&registry));
        assert_errors(&registry, [0, 0, 0]);
        let service = tower::service_fn(|_| async {
            Err::<Response<Body>, _>(io::Error::from(io::ErrorKind::ConnectionRefused))
        });
        let pod = PodInfo {
            pod_name: "worker".into(),
            pod_namespace: "default".into(),
            pod_uid: "uid".into(),
            mode,
            target: match mode {
                KubeDiscoveryMode::Pod => KubeDiscoveryTarget::Pod("worker".into()),
                KubeDiscoveryMode::Container => {
                    KubeDiscoveryTarget::Container("worker".into(), "main".into())
                }
            },
        };
        let cancel = CancellationToken::new();
        let daemon = DiscoveryDaemon::new(
            kube::Client::new(service, "default"),
            pod,
            cancel.clone(),
            watch::channel(false).1,
        )
        .unwrap();
        let (state_tx, state) = watch::channel(DaemonState::Pending);
        let outputs = DaemonOutputs {
            list_state: Default::default(),
            event_tx: broadcast::channel(1).0,
            state_tx,
        };
        let task = tokio::spawn(daemon.run(outputs, metrics));
        // Poll the initial lists and the independent probe before the first backoff expires.
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_errors(&registry, expected);
        assert_eq!(*state.borrow(), DaemonState::Pending);
        cancel.cancel();
        timeout(Duration::from_millis(10), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(*state.borrow(), DaemonState::Stopped);
    }
}
