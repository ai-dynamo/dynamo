// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::component::TransportType;
use crate::discovery::{
    DiscoveryQuery, DiscoverySpec, DiscoveryStream, MockDiscovery, SharedMockRegistry,
};
use crate::routing_policy::{RoutingOccupancyState, get_or_create_routing_occupancy_state};
use crate::{DistributedRuntime, Runtime, distributed::DistributedConfig};
use futures::future::try_join_all;

/// A backend whose watch producer, like the Kubernetes watcher, parks on its own feed and ends
/// only when the token it was given cancels. A test sends events to a watch through `feeds`.
struct ParkedProducerDiscovery {
    inner: MockDiscovery,
    producers: StdMutex<Vec<tokio::task::JoinHandle<()>>>,
    feeds: StdMutex<Vec<tokio::sync::mpsc::UnboundedSender<Result<DiscoveryEvent>>>>,
}

#[async_trait::async_trait]
impl Discovery for ParkedProducerDiscovery {
    fn instance_id(&self) -> u64 {
        self.inner.instance_id()
    }

    async fn register_internal(&self, spec: DiscoverySpec) -> Result<DiscoveryInstance> {
        self.inner.register_internal(spec).await
    }

    async fn unregister(&self, instance: DiscoveryInstance) -> Result<()> {
        self.inner.unregister(instance).await
    }

    async fn list(&self, query: DiscoveryQuery) -> Result<Vec<DiscoveryInstance>> {
        self.inner.list(query).await
    }

    async fn list_and_watch(
        &self,
        _query: DiscoveryQuery,
        cancel_token: Option<CancellationToken>,
    ) -> Result<DiscoveryStream> {
        let (feed_tx, mut feed) = tokio::sync::mpsc::unbounded_channel::<Result<DiscoveryEvent>>();
        self.feeds.lock().unwrap().push(feed_tx.clone());
        let producer = tokio::spawn(async move {
            let _feed_tx = feed_tx;
            match cancel_token {
                Some(token) => token.cancelled().await,
                None => std::future::pending::<()>().await,
            }
        });
        self.producers.lock().unwrap().push(producer);

        Ok(Box::pin(async_stream::stream! {
            while let Some(event) = feed.recv().await {
                yield event;
            }
        }))
    }
}

#[tokio::test]
async fn test_instance_by_id_returns_owned_current_instance() {
    use crate::component::TransportType;

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_instance_lookup".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("test_endpoint".to_string());
    let mut client = endpoint.client().await.unwrap();
    let instances: Vec<_> = (1..=2)
        .map(|instance_id| Instance {
            namespace: "test_instance_lookup".to_string(),
            component: "test_component".to_string(),
            endpoint: "test_endpoint".to_string(),
            instance_id,
            transport: TransportType::Tcp(format!("127.0.0.1:{}", 9000 + instance_id)),
            device_type: None,
            request_plane_codec: None,
        })
        .collect();
    let (tx, rx) = tokio::sync::watch::channel(instances.clone());
    client.instance_source = Arc::new(rx);

    assert_eq!(client.instance_by_id(1), Some(instances[0].clone()));
    let selected = client.instance_by_id(2).unwrap();
    assert_eq!(selected, instances[1]);
    assert!(client.instance_by_id(3).is_none());

    let mut updated = selected.clone();
    updated.transport = TransportType::Nats("updated.subject".to_string());
    tx.send(vec![instances[0].clone(), updated.clone()])
        .unwrap();
    assert_eq!(client.instance_by_id(2), Some(updated));

    tx.send(vec![instances[0].clone()]).unwrap();
    assert!(client.instance_by_id(2).is_none());
    assert_eq!(client.instance_by_id(1), Some(instances[0].clone()));

    rt.shutdown();
}

async fn wait_for_watch_state<T>(
    receiver: &mut tokio::sync::watch::Receiver<Vec<T>>,
    predicate: impl Fn(&[T]) -> bool,
) {
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if predicate(receiver.borrow_and_update().as_slice()) {
                return;
            }
            receiver
                .changed()
                .await
                .expect("instance availability feed closed");
        }
    })
    .await
    .expect("expected instance availability state was not observed");
}

#[test]
fn test_inhibited_duration_from_env() {
    assert_eq!(
        inhibited_duration_from_env(|_| None),
        Duration::from_secs(DEFAULT_INHIBITED_DURATION_SECS)
    );
    assert_eq!(
        inhibited_duration_from_env(|_| Some("17".to_string())),
        Duration::from_secs(17)
    );
    assert_eq!(
        inhibited_duration_from_env(|_| Some("0".to_string())),
        Duration::ZERO
    );
    assert_eq!(
        inhibited_duration_from_env(|_| Some("invalid".to_string())),
        Duration::from_secs(DEFAULT_INHIBITED_DURATION_SECS)
    );
}

#[tokio::test]
async fn wait_for_routable_instances_waits_for_routing_publication() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_wait_routing".to_string())
        .unwrap()
        .component("backend".to_string())
        .unwrap()
        .endpoint("generate".to_string());
    let instance = Instance {
        namespace: "test_wait_routing".into(),
        component: "backend".into(),
        endpoint: "generate".into(),
        instance_id: 1,
        transport: TransportType::Nats("test.subject".into()),
        device_type: None,
        request_plane_codec: None,
    };
    let (source_tx, source_rx) = tokio::sync::watch::channel(vec![instance.clone()]);
    let source =
        EndpointDiscoverySource::new(source_rx.clone(), CancellationToken::new().drop_guard());
    let (routing, available) = RoutingInstancesState::new(vec![]);
    let client = Client {
        endpoint,
        endpoint_discovery_source: Arc::new(source),
        instance_source: Arc::new(source_rx),
        routing_instances: Arc::new(routing),
        device_types: Arc::default(),
        instance_avail_owner: Arc::new(available),
        reconcile_interval: Duration::ZERO,
    };

    // Discovery publishes first; the routing monitor has not consumed it yet.
    assert_eq!(
        client.wait_for_instances().await.unwrap(),
        vec![instance.clone()]
    );
    let ready = client.wait_for_routable_instances();
    tokio::pin!(ready);
    assert!(futures::poll!(ready.as_mut()).is_pending());
    client.routing_instances.reconcile_discovered(vec![1]);
    assert_eq!(ready.await.unwrap(), vec![instance]);
    assert_eq!(client.instance_ids_avail(), vec![1]);

    client.routing_instances.reconcile_discovered(vec![]);
    drop(source_tx);
    assert!(client.wait_for_routable_instances().await.is_err());
    rt.shutdown();
}

#[test]
fn device_types_keep_only_instances_that_report_a_device() {
    let instance = |instance_id, device_type| Instance {
        namespace: "ns".into(),
        component: "encoder".into(),
        endpoint: "generate".into(),
        instance_id,
        transport: TransportType::Nats("test.subject".into()),
        device_type,
        request_plane_codec: None,
    };
    let devices = DeviceTypes::new(&[
        instance(1, None),
        instance(2, Some(DeviceType::Cpu)),
        instance(3, Some(DeviceType::Cuda)),
    ]);
    assert_eq!(devices.get(1), None);
    assert_eq!(devices.get(2), Some(&DeviceType::Cpu));
    assert_eq!(devices.get(3), Some(&DeviceType::Cuda));
}

#[tokio::test]
async fn concurrent_clients_share_one_discovery_source() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt, DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_shared_discovery_source".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("decode".to_string());

    // Every client passes the registry lookup before the first one establishes its watch, so
    // they all take the slow path and race on the insert.
    let clients = try_join_all((0..8).map(|_| endpoint.client()))
        .await
        .unwrap();

    let shared = &clients[0].endpoint_discovery_source;
    for (index, client) in clients.iter().enumerate() {
        assert!(
            Arc::ptr_eq(shared, &client.endpoint_discovery_source),
            "client {index} watches the endpoint through a second discovery source"
        );
    }
}

#[tokio::test]
async fn dropping_a_discovery_source_stops_its_backend_watch() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt, DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_discovery_source_drop".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("decode".to_string());

    let discovery = ParkedProducerDiscovery {
        inner: MockDiscovery::new(Some(1), SharedMockRegistry::new()),
        producers: StdMutex::default(),
        feeds: StdMutex::default(),
    };

    let source = Client::spawn_dynamic_discovery_source(
        &endpoint,
        &discovery,
        drt.primary_token().child_token(),
    )
    .await
    .unwrap();
    let producer = discovery
        .producers
        .lock()
        .unwrap()
        .pop()
        .expect("the source established no backend watch");
    tokio::task::yield_now().await;
    assert!(
        !producer.is_finished(),
        "a live source must keep watching the endpoint"
    );

    drop(source);
    tokio::time::timeout(Duration::from_secs(1), producer)
        .await
        .expect("the backend watch outlives the source that established it")
        .unwrap();
}

fn endpoint_instance(endpoint: &Endpoint, instance_id: u64) -> Instance {
    Instance {
        namespace: endpoint.component.namespace.name.clone(),
        component: endpoint.component.name.clone(),
        endpoint: endpoint.name.clone(),
        instance_id,
        transport: TransportType::Tcp(format!("127.0.0.1:{}", 8000 + instance_id)),
        device_type: None,
        request_plane_codec: None,
    }
}

#[tokio::test]
async fn a_resync_replaces_the_instances_of_a_discovery_source() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt, DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_discovery_source_resync".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("decode".to_string());
    let discovery = ParkedProducerDiscovery {
        inner: MockDiscovery::new(Some(1), SharedMockRegistry::new()),
        producers: StdMutex::default(),
        feeds: StdMutex::default(),
    };

    let source = Client::spawn_dynamic_discovery_source(
        &endpoint,
        &discovery,
        drt.primary_token().child_token(),
    )
    .await
    .unwrap();
    let feed = discovery
        .feeds
        .lock()
        .unwrap()
        .pop()
        .expect("the source established no backend watch");
    let mut instances = source.instance_receiver();

    let first = endpoint_instance(&endpoint, 1);
    feed.send(Ok(DiscoveryEvent::Added(DiscoveryInstance::Endpoint(
        first.clone(),
    ))))
    .unwrap();
    wait_for_watch_state(&mut instances, |instances| {
        instances == std::slice::from_ref(&first)
    })
    .await;

    let second = endpoint_instance(&endpoint, 2);
    feed.send(Ok(DiscoveryEvent::Resync(vec![
        DiscoveryInstance::Endpoint(second.clone()),
    ])))
    .unwrap();
    wait_for_watch_state(&mut instances, |instances| {
        instances == std::slice::from_ref(&second)
    })
    .await;
}

#[tokio::test]
async fn dropping_last_client_releases_routing_state() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_client_lifecycle".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("decode".to_string());
    let client = endpoint.client().await.unwrap();
    let routing_instances = Arc::downgrade(&client.routing_instances);
    let discovery_source = Arc::downgrade(&client.endpoint_discovery_source);
    let mut raw_watcher = client.instance_source.as_ref().clone();
    let mut watcher = client.instance_avail_watcher();
    raw_watcher.borrow_and_update();
    watcher.borrow_and_update();

    drop(client);
    assert!(routing_instances.upgrade().is_some());
    assert!(discovery_source.upgrade().is_some());

    endpoint.register_endpoint_instance().await.unwrap();
    wait_for_watch_state(&mut watcher, |instances| instances.len() == 1).await;

    endpoint.unregister_endpoint_instance().await.unwrap();
    wait_for_watch_state(&mut watcher, |instances| instances.is_empty()).await;
    assert!(raw_watcher.borrow_and_update().is_empty());

    drop(watcher);

    tokio::time::timeout(Duration::from_secs(1), async {
        while routing_instances.strong_count() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("client monitor retained state after its last observer was dropped");

    tokio::time::timeout(Duration::from_secs(1), async {
        while discovery_source.strong_count() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("discovery event receiver retained its source after being dropped");

    rt.shutdown();
}

/// Test that instances removed via report_instance_down are restored after
/// the reconciliation interval elapses.
#[tokio::test]
async fn test_instance_reconciliation() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(100);

    let rt = Runtime::from_current().unwrap();
    // Use process_local config to avoid needing etcd/nats
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt.namespace("test_reconciliation".to_string()).unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    // Use a short reconcile interval for faster tests
    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();

    // Initially, instance_avail should be empty (no registered instances)
    assert!(client.instance_ids_avail().is_empty());

    // For this test, we'll directly manipulate instance_avail and verify reconciliation
    // Store some test IDs
    client.override_instance_avail(vec![1, 2, 3]);

    assert_eq!(client.instance_ids_avail(), vec![1u64, 2, 3]);

    // Simulate report_instance_down removing instance 2
    client.report_instance_down(2);
    assert_eq!(client.instance_ids_avail(), vec![1u64, 3]);

    // Wait for reconciliation interval + buffer
    // The monitor_instance_source will reset instance_avail to match instance_source
    // Since instance_source is empty, after reconciliation instance_avail should be empty
    tokio::time::sleep(TEST_RECONCILE_INTERVAL + Duration::from_millis(50)).await;

    // After reconciliation, instance_avail should match instance_source (which is empty)
    assert!(
        client.instance_ids_avail().is_empty(),
        "After reconciliation, instance_avail should match instance_source"
    );

    // An inhibited replica still present in discovery becomes selectable on the next
    // tick without a fresh registration or a membership update. A direct-mode policy
    // replica relies on this: it is registered once, and the router inhibits it after
    // it refuses to open a session.
    let worker_id = drt.connection_id();
    let mut available = client.instance_avail_watcher();
    endpoint.register_endpoint_instance().await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        available
            .wait_for(|ids| ids.contains(&worker_id))
            .await
            .unwrap();
        client.report_instance_down(worker_id);
        assert!(!client.instance_ids_free().contains(&worker_id));
        available
            .wait_for(|ids| ids.contains(&worker_id))
            .await
            .unwrap();
        assert!(client.instance_ids_free().contains(&worker_id));
    })
    .await
    .expect("a still-discovered worker should return to routing");

    rt.shutdown();
}

/// A zero inhibited duration disables local worker inhibition.
#[tokio::test]
async fn test_zero_inhibited_duration_leaves_instance_routable() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt
        .namespace("test_disabled_inhibition".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint, Duration::ZERO)
        .await
        .unwrap();

    client.override_instance_avail(vec![1, 2, 3]);
    client.report_instance_down(2);

    assert_eq!(
        client.instance_ids_avail(),
        vec![1, 2, 3],
        "a zero inhibited duration should leave the reported instance routable"
    );

    rt.shutdown();
}

#[tokio::test]
async fn test_overloaded_instance_ids_returns_none_when_empty() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt.namespace("test_overloaded_ids".to_string()).unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());
    let client = endpoint.client().await.unwrap();

    assert_eq!(client.overloaded_instance_ids(), None);

    assert!(client.set_overloaded_instances(&[7]));
    assert_eq!(
        client.overloaded_instance_ids(),
        Some(Arc::new(HashSet::from([7])))
    );
    assert!(!client.set_overloaded_instances(&[7]));

    assert!(client.set_overloaded_instances(&[]));
    assert_eq!(client.overloaded_instance_ids(), None);
    assert!(!client.set_overloaded_instances(&[]));

    rt.shutdown();
}

#[test]
fn unrelated_rebuild_keeps_the_overloaded_snapshot() {
    let (state, _rx) = RoutingInstancesState::new(vec![1, 2, 3]);
    assert!(state.set_overloaded_instances(&[1]));
    let before = state.overloaded_ids().unwrap();

    state.report_instance_down(2);
    assert!(Arc::ptr_eq(&before, &state.overloaded_ids().unwrap()));
}

#[test]
fn reporting_an_instance_that_is_already_down_publishes_nothing() {
    let (state, mut available) = RoutingInstancesState::new(vec![1, 2, 3]);
    state.report_instance_down(2);
    assert_eq!(*available.borrow_and_update(), vec![1, 3]);

    // As when the other streams on that instance fail together with the first.
    state.report_instance_down(2);
    assert!(!available.has_changed().unwrap());
}

#[test]
fn overload_updates_keep_the_available_snapshot() {
    let (state, _rx) = RoutingInstancesState::new(vec![1, 2, 3]);
    let before = state.available_ids().unwrap();

    assert!(state.set_overloaded_instances(&[1]));
    state.mark_overloaded_until(2, Instant::now() + Duration::from_secs(60));
    assert!(Arc::ptr_eq(&before, &state.available_ids().unwrap()));

    state.report_instance_down(3);
    assert_eq!(*state.available_ids().unwrap(), HashSet::from([1, 2]));
}

#[tokio::test(start_paused = true)]
async fn request_path_overload_expires_without_monitor_update() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let client = drt
        .namespace("test_request_overload_expiry".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("decode".to_string())
        .client()
        .await
        .unwrap();

    client.mark_overloaded_immediate(7);
    assert_eq!(
        client.overloaded_instance_ids(),
        Some(Arc::new(HashSet::from([7])))
    );

    tokio::time::advance(REQUEST_PATH_OVERLOAD_COOLDOWN).await;

    assert_eq!(client.overloaded_instance_ids(), None);
    assert!(!client.overload_reconciliation_needed());
    rt.shutdown();
}

#[tokio::test]
async fn request_path_expiry_preserves_monitor_overload() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let client = drt
        .namespace("test_request_expiry_preserves_monitor".to_string())
        .unwrap()
        .component("test_component".to_string())
        .unwrap()
        .endpoint("decode".to_string())
        .client()
        .await
        .unwrap();
    let now = Instant::now();

    assert!(client.set_overloaded_instances(&[11]));
    client
        .routing_instances
        .mark_overloaded_until(7, now + Duration::from_secs(1));
    client
        .routing_instances
        .mark_overloaded_until(8, now + Duration::from_secs(2));

    client
        .routing_instances
        .reconcile_expired_request_overloads(now + Duration::from_millis(1500));

    assert_eq!(
        client.overloaded_instance_ids(),
        Some(Arc::new(HashSet::from([8, 11])))
    );
    assert!(client.overload_reconciliation_needed());
    rt.shutdown();
}

#[tokio::test]
async fn test_instance_reconciliation_preserves_overloaded_existing_instances() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt
        .namespace("test_overloaded_reconciliation".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    let instances = client.wait_for_instances().await.unwrap();
    let worker_id = instances[0].id();

    for _ in 0..10 {
        if client.instance_ids_free().contains(&worker_id) {
            break;
        }
        tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
    }
    assert!(
        client.instance_ids_free().contains(&worker_id),
        "worker should be free after initial discovery reconciliation"
    );

    client.set_overloaded_instances(&[worker_id]);
    assert!(
        client.instance_ids_free().is_empty(),
        "worker should be overloaded before periodic reconciliation"
    );

    tokio::time::sleep(TEST_RECONCILE_INTERVAL + Duration::from_millis(50)).await;

    assert!(
        client.instance_ids_free().is_empty(),
        "periodic reconciliation should not mark an existing overloaded worker free"
    );

    rt.shutdown();
}

#[tokio::test]
async fn test_report_instance_down_preserves_overloaded_state() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt
        .namespace("test_report_down_preserves_overloaded".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    let instances = client.wait_for_instances().await.unwrap();
    let worker_id = instances[0].id();

    for _ in 0..10 {
        if client.instance_ids_avail().contains(&worker_id) {
            break;
        }
        tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
    }

    client.set_overloaded_instances(&[worker_id]);
    client.report_instance_down(worker_id);

    assert!(
        !client.instance_ids_avail().contains(&worker_id),
        "reported-down worker should leave routable availability"
    );
    assert_eq!(
        client.routing_instance_counts().overloaded,
        1,
        "reported-down worker should remain overloaded while still discovered"
    );
    assert!(
        client.instance_ids_free().is_empty(),
        "reported-down overloaded worker should not become free"
    );

    endpoint.unregister_endpoint_instance().await.unwrap();
    for _ in 0..10 {
        if client.routing_instance_counts().overloaded == 0 {
            break;
        }
        tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
    }

    assert_eq!(
        client.routing_instance_counts().overloaded,
        0,
        "stable discovery removal should clear overloaded state"
    );

    rt.shutdown();
}

#[tokio::test]
async fn test_instance_reconciliation_prunes_removed_overloaded_instances() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt
        .namespace("test_removed_overloaded_cleanup".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    let instances = client.wait_for_instances().await.unwrap();
    let worker_id = instances[0].id();

    client.set_overloaded_instances(&[worker_id]);
    assert_eq!(client.routing_instance_counts().overloaded, 1);
    assert!(client.instance_ids_free().is_empty());

    endpoint.unregister_endpoint_instance().await.unwrap();
    for _ in 0..10 {
        if client.routing_instance_counts().overloaded == 0 {
            break;
        }
        tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
    }

    assert_eq!(
        client.routing_instance_counts().overloaded,
        0,
        "removed discovered workers should not remain in overloaded state"
    );

    rt.shutdown();
}

#[tokio::test]
async fn test_instance_ids_free_excludes_overloaded_new_instances() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let worker_id = drt.connection_id();
    let ns = drt
        .namespace("test_new_overloaded_reconciliation".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();
    client.set_overloaded_instances(&[worker_id]);

    endpoint.register_endpoint_instance().await.unwrap();
    let instances = client.wait_for_instances().await.unwrap();
    assert_eq!(instances[0].id(), worker_id);
    assert!(
        client.instance_ids_free().is_empty(),
        "newly discovered overloaded worker should not be free"
    );

    tokio::time::sleep(TEST_RECONCILE_INTERVAL + Duration::from_millis(50)).await;

    assert!(
        client.instance_ids_free().is_empty(),
        "discovery reconciliation should not affect recomputed free workers"
    );

    rt.shutdown();
}

#[tokio::test]
async fn test_discovery_add_updates_free_without_overloaded_publish() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt
        .namespace("test_free_updates_on_discovery_add".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    let instances = client.wait_for_instances().await.unwrap();
    let worker_id = instances[0].id();

    for _ in 0..10 {
        if client.instance_ids_free().contains(&worker_id) {
            break;
        }
        tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
    }

    assert_eq!(
        client.instance_ids_free(),
        vec![worker_id],
        "newly discovered non-overloaded workers should appear free without an overload update"
    );

    rt.shutdown();
}

/// Regression test: `monitor_instance_source_with_cancellation`'s task must
/// exit on its own `cancel_token`, not only at process shutdown.
///
/// `Client::new` bound this task to the process-wide primary token
/// unconditionally. A caller building a `Client` scoped to something
/// narrower — a monitor bound to one `WorkerSet`'s lifecycle, say — had no
/// way to stop the task before then: dropping every `Client` handle does
/// not stop it, since it holds its own clone. Every WorkerSet rebuild
/// leaked one.
///
/// The observable is the strong count of `routing_instances`: the spawned
/// task captures a clone of it, so the count returning to 1 proves the
/// task actually exited and dropped that capture.
#[tokio::test]
async fn monitor_instance_source_exits_on_its_own_cancellation_token() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt
        .namespace("test_monitor_instance_source_cancellation".to_string())
        .unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let cancel_token = tokio_util::sync::CancellationToken::new();
    let client = Client::with_cancellation(endpoint.clone(), cancel_token.clone())
        .await
        .unwrap();

    // Negative control, first: the task must still be alive, and still
    // holding its capture, before cancellation.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        Arc::strong_count(&client.routing_instances) > 1,
        "monitor task must be running (and holding its capture) before cancellation"
    );

    cancel_token.cancel();
    tokio::time::timeout(Duration::from_secs(5), async {
        while Arc::strong_count(&client.routing_instances) > 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("monitor_instance_source task must exit when its cancel_token cancels");

    rt.shutdown();
}

struct ErrorCounter(Arc<std::sync::atomic::AtomicUsize>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ErrorCounter {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let metadata = event.metadata();
        if *metadata.level() == tracing::Level::ERROR
            && metadata.target() == module_path!().trim_end_matches("::tests")
        {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[tokio::test]
async fn a_source_closed_by_runtime_shutdown_is_not_logged_as_an_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tracing_subscriber::prelude::*;

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = drt
        .namespace("test_monitor_source_closed".to_string())
        .unwrap()
        .component("backend".to_string())
        .unwrap()
        .endpoint("generate".to_string());

    let errors = Arc::new(AtomicUsize::new(0));
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let _subscriber = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(ErrorCounter(errors.clone())),
    );

    // Closes the source of a monitor bound to its own token, as a WorkerSet's is, and
    // waits for the monitor to exit.
    let close_monitored_source = || async {
        let (source_tx, source_rx) = tokio::sync::watch::channel(vec![]);
        let source =
            EndpointDiscoverySource::new(source_rx.clone(), CancellationToken::new().drop_guard());
        let (routing, available) = RoutingInstancesState::new(vec![]);
        let client = Client {
            endpoint: endpoint.clone(),
            endpoint_discovery_source: Arc::new(source),
            instance_source: Arc::new(source_rx),
            routing_instances: Arc::new(routing),
            device_types: Arc::default(),
            instance_avail_owner: Arc::new(available),
            reconcile_interval: Duration::ZERO,
        };
        client.monitor_instance_source_with_cancellation(CancellationToken::new(), false);
        drop(source_tx);
        tokio::time::timeout(Duration::from_secs(5), async {
            while Arc::strong_count(&client.routing_instances) > 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the monitor exits when its source closes");
    };

    // Negative control, first: while the runtime runs, a closed source is a fault.
    close_monitored_source().await;
    assert_eq!(errors.load(Ordering::Relaxed), 1);

    // The primary token ends every discovery watch, which closes the sources they feed.
    drt.primary_token().cancel();
    close_monitored_source().await;
    assert_eq!(
        errors.load(Ordering::Relaxed),
        1,
        "a source closed by runtime shutdown must not be logged as an error"
    );

    rt.shutdown();
}

#[tokio::test]
async fn admitted_client_never_routes_unadmitted_endpoint_instances() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt.namespace("test_admitted_client".to_string()).unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());
    let endpoint_client = endpoint.client().await.unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    let worker_id = endpoint_client.wait_for_instances().await.unwrap()[0].id();

    let (admission_tx, admission_rx) = tokio::sync::watch::channel(Vec::new());
    let admitted_client = endpoint_client.with_admitted_instances(admission_rx);
    let mut admitted = admitted_client.instance_avail_watcher();
    assert!(admitted.borrow().is_empty());

    admission_tx.send_replace(vec![worker_id]);
    tokio::time::timeout(Duration::from_secs(1), admitted.changed())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(admitted.borrow_and_update().clone(), vec![worker_id]);

    admission_tx.send_replace(Vec::new());
    tokio::time::timeout(Duration::from_secs(1), admitted.changed())
        .await
        .unwrap()
        .unwrap();
    assert!(admitted.borrow_and_update().is_empty());

    rt.shutdown();
}

/// Test that concurrent least-loaded increments distribute load correctly.
#[tokio::test]
async fn test_concurrent_select_and_increment() {
    let state = Arc::new(RoutingOccupancyState::default());
    let instance_ids: Vec<u64> = vec![100, 200, 300];
    let num_requests = 90;

    let mut handles = Vec::new();
    for _ in 0..num_requests {
        let state = state.clone();
        let ids = instance_ids.clone();
        handles.push(tokio::spawn(
            async move { state.increment_least_loaded(&ids) },
        ));
    }

    for handle in handles {
        handle.await.unwrap();
    }

    assert_eq!(state.load(100), 30);
    assert_eq!(state.load(200), 30);
    assert_eq!(state.load(300), 30);
}

#[tokio::test]
async fn test_connection_counts() {
    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt.namespace("test_ll_counts".to_string()).unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let state1 = get_or_create_routing_occupancy_state(&endpoint).await;
    let state2 = get_or_create_routing_occupancy_state(&endpoint).await;

    let picked1 = state1.increment_least_loaded(&[10, 20, 30]).unwrap();
    assert_eq!(state1.load(picked1), 1);

    let picked2 = state1.increment_least_loaded(&[10, 20, 30]).unwrap();
    assert_ne!(picked1, picked2);

    // state2 should see the same counts (same underlying Arc)
    assert_eq!(state2.load(10), state1.load(10));
    assert_eq!(state2.load(20), state1.load(20));
    assert_eq!(state2.load(30), state1.load(30));

    state2.decrement(picked1);
    assert_eq!(state1.load(picked1), if picked1 == picked2 { 1 } else { 0 });

    rt.shutdown();
}

#[tokio::test]
async fn test_least_loaded_state_retain_preserves_live_counts() {
    let state = RoutingOccupancyState::default();

    // Add some connections
    state.increment_least_loaded(&[1, 2, 3]);
    state.increment_least_loaded(&[1, 2, 3]);
    state.increment_least_loaded(&[1, 2, 3]);
    // Each instance should have 1 connection
    assert_eq!(state.load(1), 1);
    assert_eq!(state.load(2), 1);
    assert_eq!(state.load(3), 1);

    // Discovery removal must not delete guard-owned accounting.
    state.retain(&[1, 3]);

    assert_eq!(state.load(1), 1);
    assert_eq!(state.load(2), 1);
    assert_eq!(state.load(3), 1);
}

#[tokio::test]
async fn test_monitor_instance_source_defers_removed_worker_cleanup() {
    const TEST_RECONCILE_INTERVAL: Duration = Duration::from_millis(50);

    let rt = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(rt.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let ns = drt.namespace("test_occupancy_cleanup".to_string()).unwrap();
    let component = ns.component("test_component".to_string()).unwrap();
    let endpoint = component.endpoint("test_endpoint".to_string());

    let client = Client::with_reconcile_interval(endpoint.clone(), TEST_RECONCILE_INTERVAL)
        .await
        .unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    client.wait_for_instances().await.unwrap();

    let worker_id = client.instance_ids_avail()[0];
    let state = get_or_create_routing_occupancy_state(&endpoint).await;
    state.increment(worker_id);
    assert_eq!(state.load(worker_id), 1);

    endpoint.unregister_endpoint_instance().await.unwrap();

    for _ in 0..10 {
        if !client.instance_ids().contains(&worker_id) {
            break;
        }
        tokio::time::sleep(TEST_RECONCILE_INTERVAL).await;
    }

    assert_eq!(
        state.load(worker_id),
        1,
        "discovery absence must retain live accounting"
    );
    state.decrement(worker_id);
    assert_eq!(state.load(worker_id), 0);

    rt.shutdown();
}
