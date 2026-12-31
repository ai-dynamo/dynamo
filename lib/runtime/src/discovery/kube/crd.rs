// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Custom Resource Definition for DynamoWorkerMetadata
//!
//! This module defines the Rust types for the DynamoWorkerMetadata CRD,
//! which stores discovery metadata for Dynamo worker pods in Kubernetes.
//!
//! The CRD schema is defined at:
//! `deploy/operator/config/crd/bases/nvidia.com_dynamoworkermetadatas.yaml`

use std::time::Duration;

use anyhow::Result;
use k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference;
use kube::{Api, Client as KubeClient, CustomResource, api::PostParams};
use serde::{Deserialize, Serialize};
use tokio::time::Instant;

use crate::discovery::{DiscoveryMetadata, EventScope};

/// Field manager name for discovery snapshot writes.
const FIELD_MANAGER: &str = "dynamo-worker";
const WRITE_ID_ANNOTATION: &str = "nvidia.com/discovery-write-id";
const APPLY_ATTEMPTS: u32 = 3;
const APPLY_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(10);
const APPLY_RETRY_DELAY: Duration = Duration::from_millis(500);
const APPLY_CONFLICT_DEADLINE: Duration = Duration::from_secs(10);
const CONFLICT_INITIAL_BACKOFF_MS: u64 = 100;
const CONFLICT_MAX_BACKOFF_MS: u64 = 500;

/// Spec for DynamoWorkerMetadata custom resource
/// The `data` field stores the serialized `DiscoveryMetadata` as a JSON blob.
#[derive(CustomResource, Clone, Debug, Deserialize, Serialize)]
#[kube(
    group = "nvidia.com",
    version = "v1alpha1",
    kind = "DynamoWorkerMetadata",
    namespaced,
    schema = "disabled"
)]
pub struct DynamoWorkerMetadataSpec {
    /// Raw JSON blob containing the DiscoveryMetadata
    pub data: serde_json::Value,
}

impl DynamoWorkerMetadataSpec {
    pub fn new(data: serde_json::Value) -> Self {
        Self { data }
    }
}

/// Build a DynamoWorkerMetadata CR with owner reference set to the pod
/// # Arguments
/// * `cr_name` - Name of the CR (from KubeDiscoveryTarget::cr_name)
/// * `pod_name` - Name of the pod (used in owner reference)
/// * `pod_uid` - UID of the pod (for owner reference - enables garbage collection)
/// * `metadata` - The DiscoveryMetadata to serialize into the CR's data field
///
/// # Returns
/// A `DynamoWorkerMetadata` CR ready to be applied to the cluster
pub fn build_cr(
    cr_name: &str,
    pod_name: &str,
    pod_uid: &str,
    metadata: &DiscoveryMetadata,
) -> Result<DynamoWorkerMetadata> {
    let mut data = serde_json::to_value(metadata)?;
    add_legacy_event_channel_fields(&mut data)?;
    let spec = DynamoWorkerMetadataSpec::new(data);
    let mut cr = DynamoWorkerMetadata::new(cr_name, spec);

    // Set owner reference to the pod for automatic garbage collection
    cr.metadata.owner_references = Some(vec![OwnerReference {
        api_version: "v1".to_string(),
        kind: "Pod".to_string(),
        name: pod_name.to_string(),
        uid: pod_uid.to_string(),
        // Mark pod as the controlling owner - CR will be garbage collected when pod is deleted.
        // In container mode multiple CRs may share one pod; only one can be controller.
        controller: Some(cr_name == pod_name),
        // Don't block pod deletion - allow CR cleanup to happen asynchronously
        block_owner_deletion: Some(false),
    }]);

    Ok(cr)
}

/// Accept the pre-scope event-channel shape at the Kubernetes DWM boundary.
pub(super) fn deserialize_metadata(mut data: serde_json::Value) -> Result<DiscoveryMetadata> {
    add_current_event_channel_scopes(&mut data)?;
    Ok(serde_json::from_value(data)?)
}

fn add_legacy_event_channel_fields(data: &mut serde_json::Value) -> Result<()> {
    let Some(channels) = data
        .get_mut("event_channels")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return Ok(());
    };

    for channel in channels.values_mut() {
        let Some(channel) = channel.as_object_mut() else {
            continue;
        };
        let Some(scope) = channel.get("scope").cloned() else {
            continue;
        };
        let scope = serde_json::from_value::<EventScope>(scope)?;

        channel.insert(
            "namespace".to_string(),
            serde_json::Value::String(scope.namespace().to_string()),
        );
        channel.insert(
            "component".to_string(),
            // v1.2 represented namespace-scoped publishers with an empty component.
            serde_json::Value::String(scope.component().unwrap_or("").to_string()),
        );
    }

    Ok(())
}

fn add_current_event_channel_scopes(data: &mut serde_json::Value) -> Result<()> {
    let Some(channels) = data
        .get_mut("event_channels")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return Ok(());
    };

    for channel in channels.values_mut() {
        let Some(channel) = channel.as_object_mut() else {
            continue;
        };
        if channel.contains_key("scope") {
            continue;
        }
        let (Some(namespace), Some(component)) = (
            channel.get("namespace").and_then(serde_json::Value::as_str),
            channel.get("component").and_then(serde_json::Value::as_str),
        ) else {
            continue;
        };
        let scope = if component.is_empty() {
            EventScope::Namespace {
                name: namespace.to_string(),
            }
        } else {
            EventScope::Component {
                namespace: namespace.to_string(),
                component: component.to_string(),
            }
        };

        channel.insert("scope".to_string(), serde_json::to_value(scope)?);
    }

    Ok(())
}

fn is_conflict_error(error: &kube::Error) -> bool {
    matches!(error, kube::Error::Api(response) if response.code == 409)
}

/// Persist a discovery snapshot with bounded retries.
///
/// Fresh resourceVersion preconditions fence requests that outlive a timeout.
/// Each logical write changes an annotation so even a no-op snapshot advances
/// the version and fences earlier writes. An error can still mean the server
/// committed the snapshot without acknowledging it.
pub async fn apply_cr(
    kube_client: &KubeClient,
    namespace: &str,
    cr: &DynamoWorkerMetadata,
) -> Result<()> {
    let api: Api<DynamoWorkerMetadata> = Api::namespaced(kube_client.clone(), namespace);
    let cr_name = cr
        .metadata
        .name
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("CR must have a name"))?;
    let write_id = uuid::Uuid::new_v4().to_string();
    let mut candidate = cr.clone();
    candidate
        .metadata
        .annotations
        .get_or_insert_default()
        .insert(WRITE_ID_ANNOTATION.into(), write_id.clone());

    apply_with_retry(namespace, cr_name, || async {
        let params = PostParams {
            field_manager: Some(FIELD_MANAGER.into()),
            ..Default::default()
        };
        if let Some(mut current) = api.get_opt(cr_name).await? {
            current.spec = candidate.spec.clone();
            current.metadata.owner_references = candidate.metadata.owner_references.clone();
            current
                .metadata
                .annotations
                .get_or_insert_default()
                .insert(WRITE_ID_ANNOTATION.into(), write_id.clone());
            api.replace(cr_name, &params, &current).await
        } else {
            // A delayed create cannot overwrite a newer, already-created snapshot.
            api.create(&params, &candidate).await
        }
    })
    .await
}

async fn apply_with_retry<Fut>(
    namespace: &str,
    cr_name: &str,
    apply: impl Fn() -> Fut,
) -> Result<()>
where
    Fut: Future<Output = kube::Result<DynamoWorkerMetadata>>,
{
    let write = || tokio::time::timeout(APPLY_ATTEMPT_TIMEOUT, apply());
    let mut result = write().await;
    let mut attempt = 0;
    let mut transient_failures = 0;
    let mut conflict_deadline = None;
    let mut backoff_ms = CONFLICT_INITIAL_BACKOFF_MS;

    let (error, reason) = loop {
        attempt += 1;
        let error = match result {
            Ok(Ok(applied)) => {
                tracing::info!(
                    namespace,
                    cr_name,
                    resource_version = ?applied.metadata.resource_version,
                    "Applied DynamoWorkerMetadata CR"
                );
                return Ok(());
            }
            Ok(Err(error)) if is_conflict_error(&error) => {
                // One deadline for all contention on this snapshot, including each re-read.
                let deadline = *conflict_deadline
                    .get_or_insert_with(|| Instant::now() + APPLY_CONFLICT_DEADLINE);
                let delay = Duration::from_millis(fastrand::u64(backoff_ms / 2..=backoff_ms));
                backoff_ms = (backoff_ms * 2).min(CONFLICT_MAX_BACKOFF_MS);
                tracing::debug!(
                    namespace, cr_name, attempt, ?delay, error = %error,
                    "Retrying discovery persistence after conflict"
                );
                tokio::select! {
                    biased;
                    _ = tokio::time::sleep_until(deadline) => {
                        break (anyhow::Error::from(error), "conflict deadline elapsed");
                    }
                    next = async {
                        tokio::time::sleep(delay).await;
                        write().await
                    } => result = next,
                }
                continue;
            }
            Ok(Err(error)) => {
                let retryable = match &error {
                    kube::Error::Api(response) => {
                        matches!(response.code, 408 | 429 | 500..=599)
                    }
                    kube::Error::HyperError(_) | kube::Error::Service(_) => true,
                    _ => false,
                };
                if !retryable {
                    break (anyhow::Error::from(error), "non-retryable error");
                }
                anyhow::Error::from(error)
            }
            Err(error) => {
                anyhow::Error::from(error).context("discovery persistence attempt timed out")
            }
        };
        transient_failures += 1;
        if transient_failures == APPLY_ATTEMPTS {
            break (error, "retry limit reached");
        }
        tracing::warn!(namespace, cr_name, attempt, error = %error, "Retrying discovery persistence");
        tokio::time::sleep(APPLY_RETRY_DELAY).await;
        result = write().await;
    };

    // Some registration callers only display the outermost anyhow context.
    let detail = match error.downcast_ref::<kube::Error>() {
        Some(kube::Error::Api(status)) => format!("{status} (code: {})", status.code),
        _ => error.to_string(),
    };
    Err(error.context(format!(
        "Failed to apply DynamoWorkerMetadata {namespace}/{cr_name} ({reason}, attempt {attempt}): {detail}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{
        DiscoveryInstance, DiscoveryQuery, EventChannelQuery, EventScope, EventSourceQuery,
        EventTransport, MAX_JSON_SAFE_PUBLISHER_ID,
    };
    use crate::protocols::EndpointId;
    use axum::{
        Json,
        http::{Request, StatusCode},
        response::{IntoResponse, Response},
    };
    use std::convert::Infallible;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio::time::Instant;

    fn test_cr() -> DynamoWorkerMetadata {
        DynamoWorkerMetadata::new("pod", DynamoWorkerMetadataSpec::new(serde_json::json!({})))
    }

    fn api_error(code: u16, reason: &str, attempt: usize) -> Response {
        (
            StatusCode::from_u16(code).unwrap(),
            Json(serde_json::json!({
                "status": "Failure", "reason": reason, "code": code,
                "message": format!("write {attempt} failed"),
            })),
        )
            .into_response()
    }

    #[tokio::test(start_paused = true)]
    async fn contending_writers_reread_the_shared_cr() {
        const WRITERS: usize = 5;
        let version = Arc::new(AtomicUsize::new(0));
        // Hold each round's reads until every remaining writer has the same stale version.
        let rounds = Arc::new(
            (1..=WRITERS)
                .rev()
                .map(tokio::sync::Barrier::new)
                .collect::<Vec<_>>(),
        );
        let current = version.clone();
        let service = tower::service_fn(move |request: Request<kube::client::Body>| {
            let version = current.clone();
            let rounds = rounds.clone();
            async move {
                let response = if request.method() == "GET" {
                    let observed = version.load(Ordering::SeqCst);
                    rounds[observed].wait().await;
                    if observed == 0 {
                        api_error(404, "NotFound", 0)
                    } else {
                        let mut cr = test_cr();
                        cr.metadata.resource_version = Some(observed.to_string());
                        Json(cr).into_response()
                    }
                } else {
                    let (parts, body) = request.into_parts();
                    let body = axum::body::to_bytes(axum::body::Body::new(body), usize::MAX)
                        .await
                        .unwrap();
                    let cr: DynamoWorkerMetadata = serde_json::from_slice(&body).unwrap();
                    let expected = cr
                        .metadata
                        .resource_version
                        .as_deref()
                        .unwrap_or("0")
                        .parse::<usize>()
                        .unwrap();
                    let (method, reason) = if expected == 0 {
                        ("POST", "AlreadyExists")
                    } else {
                        ("PUT", "Conflict")
                    };
                    assert_eq!(parts.method, method);
                    match version.compare_exchange(
                        expected,
                        expected + 1,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => Json(cr).into_response(),
                        Err(_) => api_error(409, reason, expected + 1),
                    }
                };
                Ok::<_, Infallible>(response)
            }
        });
        let client = KubeClient::new(service, "ns");
        let cr = test_cr();
        let writes = (0..WRITERS).map(|_| apply_cr(&client, "ns", &cr));
        let results =
            tokio::time::timeout(Duration::from_secs(10), futures::future::join_all(writes))
                .await
                .expect("writers did not finish");
        assert!(results.iter().all(Result::is_ok), "{results:?}");
        assert_eq!(version.load(Ordering::SeqCst), WRITERS);
    }

    // A missing response leaves the request in flight until the caller times out.
    async fn apply_with_writes(
        write: impl Fn(usize) -> Option<Response> + Send + 'static,
    ) -> (Result<()>, Vec<Instant>) {
        let writes = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let times = writes.clone();
        let service = tower::service_fn(move |request: Request<kube::client::Body>| {
            let response = match request.method().as_str() {
                "GET" => Some(api_error(404, "NotFound", 0)),
                "POST" => {
                    let mut times = times.lock();
                    times.push(Instant::now());
                    write(times.len())
                }
                method => panic!("unexpected method: {method}"),
            };
            async move {
                Ok::<_, Infallible>(match response {
                    Some(response) => response,
                    None => std::future::pending().await,
                })
            }
        });
        let client = KubeClient::new(service, "ns");
        let result =
            tokio::time::timeout(Duration::from_secs(35), apply_cr(&client, "ns", &test_cr()))
                .await
                .expect("apply_cr did not finish");
        (result, std::mem::take(&mut *writes.lock()))
    }

    #[tokio::test(start_paused = true)]
    async fn persistent_conflicts_report_the_last_write_at_the_deadline() {
        let start = Instant::now();
        let (result, writes) =
            apply_with_writes(|n| Some(api_error(409, "AlreadyExists", n))).await;
        let message = result.unwrap_err().to_string();
        assert_eq!(start.elapsed(), Duration::from_secs(10), "{message}");
        assert!(writes.len() > 3);
        assert!(writes.last().unwrap() < &Instant::now());
        for (i, pair) in writes.windows(2).enumerate() {
            let cap = [100, 200, 400].get(i).copied().unwrap_or(500);
            let delay = (pair[1] - pair[0]).as_millis();
            assert!(
                (cap / 2..=cap).contains(&delay),
                "retry {i} after {delay} ms"
            );
        }
        assert!(
            message.contains("409") && message.contains(&format!("write {} failed", writes.len())),
            "{message}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn conflict_deadline_bounds_an_in_flight_retry() {
        let start = Instant::now();
        let (result, writes) =
            apply_with_writes(|n| (n == 1).then(|| api_error(409, "Conflict", n))).await;
        let message = result.unwrap_err().to_string();
        assert_eq!(start.elapsed(), Duration::from_secs(10), "{message}");
        assert_eq!(writes.len(), 2);
        assert!(message.contains("conflict deadline"), "{message}");
        assert!(
            message.contains("409") && message.contains("write 1 failed"),
            "{message}"
        );
    }

    #[rstest::rstest]
    #[case::server_error(Some(500), "write 3 failed", 1)]
    #[case::throttled(Some(429), "write 3 failed", 1)]
    #[case::timeout(None, "discovery persistence attempt timed out", 31)]
    #[tokio::test(start_paused = true)]
    async fn transient_failures_keep_three_attempts(
        #[case] code: Option<u16>,
        #[case] last_error: &str,
        #[case] seconds: u64,
    ) {
        let start = Instant::now();
        let (result, writes) =
            apply_with_writes(move |n| code.map(|code| api_error(code, "Transient", n))).await;
        let message = result.unwrap_err().to_string();
        assert_eq!(writes.len(), 3);
        assert_eq!(start.elapsed(), Duration::from_secs(seconds));
        assert!(
            message.contains("ns/pod") && message.contains(last_error),
            "{message}"
        );
    }

    #[rstest::rstest]
    #[case::recovers(true)]
    #[case::exhausted(false)]
    #[tokio::test(start_paused = true)]
    async fn conflicts_preserve_the_transient_budget(#[case] recover: bool) {
        let (result, writes) = apply_with_writes(move |n| {
            Some(match n {
                2 | 4 => api_error(409, "AlreadyExists", n),
                5 if recover => Json(test_cr()).into_response(),
                _ => api_error(500, "InternalError", n),
            })
        })
        .await;
        assert_eq!(writes.len(), 5);
        if recover {
            result.unwrap();
        } else {
            assert!(result.unwrap_err().to_string().contains("write 5 failed"));
        }
    }

    #[test]
    fn event_source_round_trips_through_kubernetes_metadata() {
        let mut metadata = DiscoveryMetadata::new();
        let endpoint = EndpointId {
            namespace: "workers".to_string(),
            component: "backend".to_string(),
            name: "kv-state".to_string(),
        };
        let source = DiscoveryInstance::EventSource {
            scope: EventScope::Endpoint {
                endpoint: endpoint.clone(),
            },
            topic: "kv-events".to_string(),
            publisher_id: MAX_JSON_SAFE_PUBLISHER_ID,
            metadata: serde_json::json!({"worker_id": 7, "dp_rank": 0}),
        };
        metadata.register_event_source(source.clone()).unwrap();

        let cr = build_cr("test-pod", "test-pod", "pod-uid", &metadata).unwrap();
        let publisher_id = cr.spec.data["event_sources"]
            .as_object()
            .and_then(|sources| sources.values().next())
            .and_then(|source| source.get("publisher_id"))
            .expect("serialized event source publisher ID");
        assert_eq!(publisher_id.as_u64(), Some(MAX_JSON_SAFE_PUBLISHER_ID));

        let round_trip = deserialize_metadata(cr.spec.data).unwrap();

        assert_eq!(
            round_trip.filter(&DiscoveryQuery::EventSources(
                EventSourceQuery::endpoint_topic(endpoint, "kv-events")
            )),
            vec![source]
        );
    }

    #[test]
    fn event_channel_metadata_supports_v1_2_wire_shape() {
        #[derive(serde::Deserialize)]
        #[serde(tag = "type")]
        enum LegacyDiscoveryInstance {
            EventChannel {
                namespace: String,
                component: String,
                topic: String,
                instance_id: u64,
                transport: EventTransport,
            },
        }

        let endpoint = EndpointId {
            namespace: "workers".to_string(),
            component: "backend".to_string(),
            name: "generate".to_string(),
        };
        let transport = EventTransport::zmq("tcp://worker:5555");
        let channel = DiscoveryInstance::EventChannel {
            scope: EventScope::Endpoint {
                endpoint: endpoint.clone(),
            },
            topic: "kv-events".to_string(),
            instance_id: 42,
            transport: transport.clone(),
        };
        let mut metadata = DiscoveryMetadata::new();
        metadata.register_event_channel(channel.clone()).unwrap();

        let cr = build_cr("test-pod", "test-pod", "pod-uid", &metadata).unwrap();
        let encoded_channel = cr.spec.data["event_channels"]
            .as_object()
            .and_then(|channels| channels.values().next())
            .cloned()
            .expect("serialized event channel");
        let LegacyDiscoveryInstance::EventChannel {
            namespace,
            component,
            topic,
            instance_id,
            transport: legacy_transport,
        } = serde_json::from_value(encoded_channel).expect("v1.2 event channel shape");
        assert_eq!(
            (namespace, component, topic, instance_id, legacy_transport),
            (
                "workers".to_string(),
                "backend".to_string(),
                "kv-events".to_string(),
                42,
                transport.clone(),
            )
        );
        let current_round_trip = deserialize_metadata(cr.spec.data).unwrap();
        assert_eq!(
            current_round_trip.filter(&DiscoveryQuery::EventChannels(
                EventChannelQuery::endpoint_topic(endpoint, "kv-events")
            )),
            vec![channel]
        );

        let namespace_transport = EventTransport::nats("namespace.workers");
        let legacy_metadata = serde_json::json!({
            "endpoints": {},
            "model_cards": {},
            "event_channels": {
                "workers/backend/kv-events/2a": {
                    "type": "EventChannel",
                    "namespace": "workers",
                    "component": "backend",
                    "topic": "kv-events",
                    "instance_id": 42,
                    "transport": transport,
                },
                "workers//namespace-events/2b": {
                    "type": "EventChannel",
                    "namespace": "workers",
                    "component": "",
                    "topic": "namespace-events",
                    "instance_id": 43,
                    "transport": namespace_transport,
                }
            }
        });
        let upgraded = deserialize_metadata(legacy_metadata).unwrap();
        assert_eq!(
            upgraded.filter(&DiscoveryQuery::EventChannels(EventChannelQuery::topic(
                "workers",
                "backend",
                "kv-events",
            ))),
            vec![DiscoveryInstance::EventChannel {
                scope: EventScope::Component {
                    namespace: "workers".to_string(),
                    component: "backend".to_string(),
                },
                topic: "kv-events".to_string(),
                instance_id: 42,
                transport,
            }]
        );
        assert_eq!(
            upgraded.filter(&DiscoveryQuery::EventChannels(
                EventChannelQuery::namespace_topic("workers", "namespace-events")
            )),
            vec![DiscoveryInstance::EventChannel {
                scope: EventScope::Namespace {
                    name: "workers".to_string(),
                },
                topic: "namespace-events".to_string(),
                instance_id: 43,
                transport: namespace_transport,
            }]
        );
    }
}
