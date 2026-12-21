// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::CancellationToken;
use crate::discovery::{DiscoveryEvent, DiscoveryMetadata};
use anyhow::Result;
use futures::StreamExt;
use k8s_openapi::api::core::v1::Pod;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::{
    Api, Client as KubeClient,
    runtime::{WatchStreamExt, reflector, watcher, watcher::Config},
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::{RwLock, broadcast, mpsc, watch};

use super::crd::DynamoWorkerMetadata;
use super::utils::{KubeDiscoveryMode, PodInfo, extract_endpoint_info, extract_ready_containers};

mod state;

use state::{
    BatchChanges, CachedCrMetadata, JoinTable, ReadinessEntry, ReadinessIndex, StateChange,
};

const SOURCE_CHANNEL_CAPACITY: usize = 1024;

/// The daemon's progress toward its first complete view of the cluster.
///
/// A list or watch waits for `Ready`. `Stopped` and `Failed` end that wait with an error, so a
/// caller never takes an empty `list_state` for an empty cluster.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DaemonState {
    /// A reflector has not completed its initial list.
    Pending,
    /// Both reflectors completed their initial list, and `list_state` holds the result.
    Ready,
    /// The daemon's cancellation token fired.
    Stopped,
    Failed(String),
}

/// The instances the daemon has joined from the cluster, by instance id.
pub(super) type ListState = Arc<RwLock<HashMap<u64, Arc<DiscoveryMetadata>>>>;

pub(super) struct DaemonOutputs {
    pub(super) list_state: ListState,
    pub(super) event_tx: broadcast::Sender<DiscoveryEvent>,
    pub(super) state_tx: watch::Sender<DaemonState>,
}

#[derive(Debug, PartialEq, Eq)]
enum ReadinessEvent {
    Apply {
        object_key: String,
        entries: Vec<(String, ReadinessEntry)>,
    },
    Delete {
        object_key: String,
    },
    Rebuild,
}

enum CrEvent {
    Apply(DynamoWorkerMetadata),
    Delete(DynamoWorkerMetadata),
    Rebuild,
}

enum DiscoverySource {
    EndpointSlice(reflector::Store<EndpointSlice>),
    Pod(reflector::Store<Pod>),
}

/// Lists starting Pods too; the join decides whether their model cards are published.
fn endpoint_slice_update(slice: &EndpointSlice) -> Option<(String, Vec<(String, ReadinessEntry)>)> {
    let object_key = slice.metadata.name.clone()?;
    let entries = extract_endpoint_info(slice)
        .into_iter()
        .map(|(instance_id, cr_key, pod_uid, is_ready)| {
            let entry = if is_ready {
                ReadinessEntry::ready(instance_id, pod_uid)
            } else {
                ReadinessEntry::starting(instance_id, pod_uid)
            };
            (cr_key, entry)
        })
        .collect();
    Some((object_key, entries))
}

fn pod_update(pod: &Pod) -> Option<(String, Vec<(String, ReadinessEntry)>)> {
    let object_key = pod.metadata.name.clone()?;
    let entries = extract_ready_containers(pod)
        .into_iter()
        .map(|(instance_id, cr_key, pod_uid)| (cr_key, ReadinessEntry::ready(instance_id, pod_uid)))
        .collect();
    Some((object_key, entries))
}

fn endpoint_slice_event(event: watcher::Event<EndpointSlice>) -> Option<ReadinessEvent> {
    match event {
        watcher::Event::Apply(slice) => {
            endpoint_slice_update(&slice).map(|(object_key, entries)| ReadinessEvent::Apply {
                object_key,
                entries,
            })
        }
        watcher::Event::Delete(slice) => slice
            .metadata
            .name
            .map(|object_key| ReadinessEvent::Delete { object_key }),
        watcher::Event::InitDone => Some(ReadinessEvent::Rebuild),
        watcher::Event::Init | watcher::Event::InitApply(_) => None,
    }
}

fn pod_event(event: watcher::Event<Pod>) -> Option<ReadinessEvent> {
    match event {
        watcher::Event::Apply(pod) => {
            pod_update(&pod).map(|(object_key, entries)| ReadinessEvent::Apply {
                object_key,
                entries,
            })
        }
        watcher::Event::Delete(pod) => pod
            .metadata
            .name
            .map(|object_key| ReadinessEvent::Delete { object_key }),
        watcher::Event::InitDone => Some(ReadinessEvent::Rebuild),
        watcher::Event::Init | watcher::Event::InitApply(_) => None,
    }
}

fn cr_event(event: watcher::Event<DynamoWorkerMetadata>) -> Option<CrEvent> {
    match event {
        watcher::Event::Apply(cr) => Some(CrEvent::Apply(cr)),
        watcher::Event::Delete(cr) => Some(CrEvent::Delete(cr)),
        watcher::Event::InitDone => Some(CrEvent::Rebuild),
        watcher::Event::Init | watcher::Event::InitApply(_) => None,
    }
}

impl DiscoverySource {
    fn new(
        pod_info: &PodInfo,
        kube_client: KubeClient,
        events: mpsc::Sender<ReadinessEvent>,
    ) -> Self {
        // One selector with both labels: a second `Config::labels` call would replace the first.
        let labels = Config::default().labels(
            "nvidia.com/dynamo-discovery-backend=kubernetes,nvidia.com/dynamo-discovery-enabled=true",
        );

        match pod_info.mode {
            KubeDiscoveryMode::Pod => {
                let api: Api<EndpointSlice> = Api::namespaced(kube_client, &pod_info.pod_namespace);
                let (reader, writer) = reflector::store();
                tracing::info!("Daemon watching EndpointSlices (pod mode)");

                let stream = reflector(writer, watcher(api, labels)).default_backoff();
                tokio::spawn(async move {
                    tokio::pin!(stream);
                    while let Some(res) = stream.next().await {
                        match res {
                            Ok(event) => {
                                if let Some(event) = endpoint_slice_event(event)
                                    && events.send(event).await.is_err()
                                {
                                    break;
                                }
                            }
                            Err(e) => {
                                tracing::warn!("EndpointSlice reflector error: {e}");
                            }
                        }
                    }
                });

                Self::EndpointSlice(reader)
            }
            KubeDiscoveryMode::Container => {
                let api: Api<Pod> = Api::namespaced(kube_client, &pod_info.pod_namespace);
                let (reader, writer) = reflector::store();
                tracing::info!("Daemon watching Pods (container mode)");

                let stream = reflector(writer, watcher(api, labels)).default_backoff();
                tokio::spawn(async move {
                    tokio::pin!(stream);
                    while let Some(res) = stream.next().await {
                        match res {
                            Ok(event) => {
                                if let Some(event) = pod_event(event)
                                    && events.send(event).await.is_err()
                                {
                                    break;
                                }
                            }
                            Err(e) => {
                                tracing::warn!("Pod reflector error: {e}");
                            }
                        }
                    }
                });

                Self::Pod(reader)
            }
        }
    }

    fn rebuild_index(&self) -> ReadinessIndex {
        let mut index = ReadinessIndex::default();
        match self {
            Self::EndpointSlice(reader) => {
                for slice in reader.state() {
                    if let Some((object_key, entries)) = endpoint_slice_update(slice.as_ref()) {
                        index.replace_object(object_key, entries);
                    }
                }
            }
            Self::Pod(reader) => {
                for pod in reader.state() {
                    if let Some((object_key, entries)) = pod_update(pod.as_ref()) {
                        index.replace_object(object_key, entries);
                    }
                }
            }
        }
        index
    }
}

/// Discovers and aggregates metadata from DynamoWorkerMetadata CRs in the cluster.
#[derive(Clone)]
pub(super) struct DiscoveryDaemon {
    kube_client: KubeClient,
    pod_info: PodInfo,
    cancel_token: CancellationToken,
    /// Turns on when the client opts in to the model cards of starting workers.
    starting_model_cards: watch::Receiver<bool>,
}

impl DiscoveryDaemon {
    pub fn new(
        kube_client: KubeClient,
        pod_info: PodInfo,
        cancel_token: CancellationToken,
        starting_model_cards: watch::Receiver<bool>,
    ) -> Result<Self> {
        Ok(Self {
            kube_client,
            pod_info,
            cancel_token,
            starting_model_cards,
        })
    }

    /// Reports `Ready` once both reflectors completed their initial list and `list_state` holds
    /// the result, and the terminal state when it ends.
    pub async fn run(self, outputs: DaemonOutputs) {
        tracing::info!("Discovery daemon starting");

        let (readiness_tx, readiness_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
        let source = DiscoverySource::new(&self.pod_info, self.kube_client.clone(), readiness_tx);

        let metadata_crs: Api<DynamoWorkerMetadata> =
            Api::namespaced(self.kube_client.clone(), &self.pod_info.pod_namespace);
        let (cr_reader, cr_writer) = reflector::store();
        let (cr_tx, cr_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);

        tracing::info!(
            "Daemon watching DynamoWorkerMetadata CRs in namespace: {}",
            self.pod_info.pod_namespace
        );

        let cr_reflector_stream =
            reflector(cr_writer, watcher(metadata_crs, Config::default())).default_backoff();
        tokio::spawn(async move {
            tokio::pin!(cr_reflector_stream);
            while let Some(res) = cr_reflector_stream.next().await {
                match res {
                    Ok(event) => {
                        if let Some(event) = cr_event(event)
                            && cr_tx.send(event).await.is_err()
                        {
                            break;
                        }
                    }
                    Err(e) => {
                        tracing::warn!("DynamoWorkerMetadata CR reflector error: {e}");
                    }
                }
            }
        });

        let state = match event_loop(
            source,
            cr_reader,
            readiness_rx,
            cr_rx,
            self.starting_model_cards,
            &outputs,
            &self.cancel_token,
        )
        .await
        {
            Ok(()) => {
                tracing::info!("Discovery daemon stopped");
                DaemonState::Stopped
            }
            Err(error) => {
                tracing::error!(%error, "Discovery daemon failed");
                DaemonState::Failed(error.to_string())
            }
        };
        outputs.state_tx.send_replace(state);
    }
}

async fn starting_model_cards_included(flag: &mut watch::Receiver<bool>) {
    if flag.wait_for(|include| *include).await.is_err() {
        // Every client handle is gone with the flag off, so it can no longer turn on.
        std::future::pending::<()>().await;
    }
}

/// Each reflector sends one `Rebuild` after its initial list. `Ready` waits for both, because
/// only then does the join table hold every instance the cluster had at start. Returns `Ok` on
/// cancellation and an error when a reflector stream ends.
async fn event_loop(
    source: DiscoverySource,
    cr_reader: reflector::Store<DynamoWorkerMetadata>,
    mut readiness_rx: mpsc::Receiver<ReadinessEvent>,
    mut cr_rx: mpsc::Receiver<CrEvent>,
    mut starting_model_cards: watch::Receiver<bool>,
    outputs: &DaemonOutputs,
    cancel_token: &CancellationToken,
) -> Result<()> {
    let mut join_table = JoinTable::new();
    let mut readiness_index = ReadinessIndex::default();
    let mut valid_cr_cache: HashMap<String, CachedCrMetadata> = HashMap::new();
    let mut has_readiness_list = false;
    let mut has_cr_list = false;

    loop {
        let mut changes = BatchChanges::default();

        tokio::select! {
            _ = cancel_token.cancelled() => {
                tracing::info!("Discovery daemon received cancellation");
                return Ok(());
            }
            event = readiness_rx.recv() => {
                let Some(event) = event else {
                    anyhow::bail!("Readiness reflector stream stopped");
                };
                if matches!(event, ReadinessEvent::Rebuild) {
                    has_readiness_list = true;
                }
                apply_readiness_event(
                    event,
                    &source,
                    &mut readiness_index,
                    &mut join_table,
                    &mut changes,
                );
            }
            event = cr_rx.recv() => {
                let Some(event) = event else {
                    anyhow::bail!("DynamoWorkerMetadata reflector stream stopped");
                };
                if matches!(event, CrEvent::Rebuild) {
                    has_cr_list = true;
                }
                apply_cr_event(
                    event,
                    &cr_reader,
                    &mut valid_cr_cache,
                    &mut join_table,
                    &mut changes,
                );
            }
            // Starting workers already in the table publish their cards now, without waiting
            // for another EndpointSlice update.
            _ = starting_model_cards_included(&mut starting_model_cards),
                if !join_table.includes_starting_model_cards() =>
            {
                join_table.include_starting_model_cards(&mut changes);
            }
        }

        let publication = changes.finish(&mut join_table);
        if !publication.state_changes.is_empty() || !publication.events.is_empty() {
            let mut state = outputs.list_state.write().await;
            for change in publication.state_changes {
                match change {
                    StateChange::Upsert(instance_id, metadata) => {
                        state.insert(instance_id, metadata);
                    }
                    StateChange::Remove(instance_id) => {
                        state.remove(&instance_id);
                    }
                }
            }
            for event in publication.events {
                outputs.event_tx.send(event).ok();
            }
        }

        // Ready follows the list_state write, so a caller that waits for it sees both lists.
        if has_readiness_list && has_cr_list && *outputs.state_tx.borrow() == DaemonState::Pending {
            tracing::info!(
                instances = join_table.known.len(),
                "Discovery daemon completed its initial sync"
            );
            outputs.state_tx.send_replace(DaemonState::Ready);
        }
    }
}

fn apply_readiness_event(
    event: ReadinessEvent,
    source: &DiscoverySource,
    readiness_index: &mut ReadinessIndex,
    join_table: &mut JoinTable,
    changes: &mut BatchChanges,
) {
    let affected = match event {
        ReadinessEvent::Apply {
            object_key,
            entries,
        } => readiness_index.replace_object(object_key, entries),
        ReadinessEvent::Delete { object_key } => readiness_index.remove_object(&object_key),
        ReadinessEvent::Rebuild => {
            let next = source.rebuild_index();
            let resolved = next.resolved_entries();
            join_table.replace_readiness(resolved, changes);
            *readiness_index = next;
            return;
        }
    };

    for cr_key in affected {
        let ready = readiness_index.resolved(&cr_key);
        join_table.set_readiness(cr_key, ready, changes);
    }
}

fn apply_cr_event(
    event: CrEvent,
    cr_reader: &reflector::Store<DynamoWorkerMetadata>,
    valid_cr_cache: &mut HashMap<String, CachedCrMetadata>,
    join_table: &mut JoinTable,
    changes: &mut BatchChanges,
) {
    match event {
        CrEvent::Apply(cr) => {
            if let Some((cr_key, cached)) = read_cr_object(&cr, valid_cr_cache) {
                join_table.set_cr(cr_key, cached, changes);
            }
        }
        CrEvent::Delete(cr) => {
            let Some(cr_key) = cr.metadata.name else {
                return;
            };
            valid_cr_cache.remove(&cr_key);
            join_table.set_cr(cr_key, None, changes);
        }
        CrEvent::Rebuild => {
            let next = scan_cr_store(cr_reader, valid_cr_cache);
            join_table.replace_crs(next, changes);
        }
    }
}

fn scan_cr_store(
    cr_reader: &reflector::Store<DynamoWorkerMetadata>,
    valid_cr_cache: &mut HashMap<String, CachedCrMetadata>,
) -> HashMap<String, CachedCrMetadata> {
    let cr_state = cr_reader.state();
    let mut new_right: HashMap<String, CachedCrMetadata> = HashMap::new();
    let mut observed: HashSet<String> = HashSet::new();

    for cr in cr_state {
        if let Some((cr_name, cached)) = read_cr_object(cr.as_ref(), valid_cr_cache) {
            observed.insert(cr_name.clone());
            if let Some(cached) = cached {
                new_right.insert(cr_name, cached);
            }
        }
    }

    valid_cr_cache.retain(|cr_name, _| observed.contains(cr_name));

    tracing::trace!(
        "CR scan: {} valid entries from {} observed CRs",
        new_right.len(),
        observed.len()
    );

    new_right
}

fn read_cr_object(
    cr: &DynamoWorkerMetadata,
    valid_cr_cache: &mut HashMap<String, CachedCrMetadata>,
) -> Option<(String, Option<CachedCrMetadata>)> {
    let cr_name = cr.metadata.name.clone()?;
    let generation = cr.metadata.generation.unwrap_or(0);
    let uid = cr.metadata.uid.clone();
    let rv_for_log = cr.metadata.resource_version.as_deref().unwrap_or("unknown");
    let owner_pod_uid = cr
        .metadata
        .owner_references
        .as_ref()
        .and_then(|refs| refs.iter().find(|owner| owner.kind == "Pod"))
        .map(|owner| owner.uid.clone());

    if cr.spec.data.is_null() {
        tracing::debug!(
            cr_name,
            uid = %uid.as_deref().unwrap_or("unknown"),
            resource_version = rv_for_log,
            generation,
            managed_fields = ?managed_fields_summary(cr),
            "DynamoWorkerMetadata CR has null spec.data; reusing last valid metadata if available"
        );
        let cached = cached_metadata_for_invalid_cr(
            &cr_name,
            uid.as_deref(),
            owner_pod_uid.as_deref(),
            valid_cr_cache,
        )
        .cloned();
        if cached.is_none() {
            valid_cr_cache.remove(&cr_name);
        }
        return Some((cr_name, cached));
    }

    if let Some(cached) = valid_cr_cache.get(&cr_name)
        && cached.uid == uid
        && cached.resource_version.is_some()
        && cached.resource_version == cr.metadata.resource_version
    {
        return Some((cr_name, Some(cached.clone())));
    }

    match super::crd::deserialize_metadata(cr.spec.data.clone()) {
        Ok(metadata) => {
            tracing::trace!("Loaded metadata from CR '{cr_name}'");
            let cached = CachedCrMetadata {
                metadata: Arc::new(metadata),
                uid,
                owner_pod_uid,
                resource_version: cr.metadata.resource_version.clone(),
            };
            valid_cr_cache.insert(cr_name.clone(), cached.clone());
            Some((cr_name, Some(cached)))
        }
        Err(error) => {
            tracing::warn!(
                cr_name,
                uid = %uid.as_deref().unwrap_or("unknown"),
                resource_version = rv_for_log,
                generation,
                managed_fields = ?managed_fields_summary(cr),
                %error,
                "Failed to deserialize metadata from DynamoWorkerMetadata CR"
            );
            let cached = cached_metadata_for_invalid_cr(
                &cr_name,
                uid.as_deref(),
                owner_pod_uid.as_deref(),
                valid_cr_cache,
            )
            .cloned();
            if cached.is_none() {
                valid_cr_cache.remove(&cr_name);
            }
            Some((cr_name, cached))
        }
    }
}

fn cached_metadata_for_invalid_cr<'a>(
    cr_key: &str,
    uid: Option<&str>,
    owner_pod_uid: Option<&str>,
    valid_cr_cache: &'a HashMap<String, CachedCrMetadata>,
) -> Option<&'a CachedCrMetadata> {
    let cached = valid_cr_cache.get(cr_key)?;
    if cached.uid.as_deref() == uid && cached.owner_pod_uid.as_deref() == owner_pod_uid {
        Some(cached)
    } else {
        None
    }
}

fn managed_fields_summary(cr: &DynamoWorkerMetadata) -> Option<String> {
    let managed_fields = cr.metadata.managed_fields.as_ref()?;

    if managed_fields.is_empty() {
        return None;
    }

    Some(
        managed_fields
            .iter()
            .map(|entry| {
                let manager = entry.manager.as_deref().unwrap_or("unknown");
                let operation = entry.operation.as_deref().unwrap_or("unknown");
                let api_version = entry.api_version.as_deref().unwrap_or("unknown");
                let subresource = entry
                    .subresource
                    .as_deref()
                    .filter(|subresource| !subresource.is_empty())
                    .unwrap_or("-");
                let time = entry
                    .time
                    .as_ref()
                    .map(|time| time.0.to_rfc3339())
                    .unwrap_or_else(|| "unknown".to_string());

                format!("{manager}/{operation}/{api_version}/subresource={subresource}/time={time}")
            })
            .collect::<Vec<_>>()
            .join(", "),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::{Instance, TransportType};
    use crate::discovery::{DiscoveryEvent, DiscoveryInstance};
    use k8s_openapi::api::core::v1::{ContainerStatus, PodStatus};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::{
        ManagedFieldsEntry, ObjectMeta, OwnerReference,
    };
    use std::time::Duration;

    const TEST_POD_UID: &str = "pod-uid-test";
    const TEST_POD_NAME: &str = "worker-a";

    #[tokio::test]
    async fn event_loop_reports_ready_after_both_initial_lists_with_the_state_written() {
        let target = super::super::utils::KubeDiscoveryTarget::Container(
            TEST_POD_NAME.to_string(),
            "main".to_string(),
        );
        let instance = DiscoveryInstance::Endpoint(Instance {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
            device_type: None,
            request_plane_codec: None,
        });
        let mut metadata = DiscoveryMetadata::new();
        metadata.register_endpoint(instance.clone()).unwrap();
        let cr =
            super::super::crd::build_cr(&target.cr_name(), TEST_POD_NAME, TEST_POD_UID, &metadata)
                .unwrap();
        let pod = Pod {
            metadata: ObjectMeta {
                name: Some(TEST_POD_NAME.to_string()),
                uid: Some(TEST_POD_UID.to_string()),
                ..Default::default()
            },
            status: Some(PodStatus {
                container_statuses: Some(vec![ContainerStatus {
                    name: "main".to_string(),
                    ready: true,
                    ..Default::default()
                }]),
                ..Default::default()
            }),
            ..Default::default()
        };

        let (pod_reader, mut pod_writer) = reflector::store();
        pod_writer.apply_watcher_event(&watcher::Event::Apply(pod));
        let (cr_reader, mut cr_writer) = reflector::store();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(cr));
        let (readiness_tx, readiness_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
        let (cr_tx, cr_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
        let (state_tx, mut state_rx) = watch::channel(DaemonState::Pending);
        let list_state: ListState = Arc::new(RwLock::new(HashMap::new()));
        let outputs = DaemonOutputs {
            list_state: list_state.clone(),
            event_tx: broadcast::channel(16).0,
            state_tx,
        };
        let cancel_token = CancellationToken::new();
        let task = tokio::spawn({
            let cancel_token = cancel_token.clone();
            async move {
                event_loop(
                    DiscoverySource::Pod(pod_reader),
                    cr_reader,
                    readiness_rx,
                    cr_rx,
                    watch::channel(false).1,
                    &outputs,
                    &cancel_token,
                )
                .await
            }
        });

        readiness_tx.send(ReadinessEvent::Rebuild).await.unwrap();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert_eq!(*state_rx.borrow(), DaemonState::Pending);

        cr_tx.send(CrEvent::Rebuild).await.unwrap();
        tokio::time::timeout(
            Duration::from_secs(1),
            state_rx.wait_for(|state| *state == DaemonState::Ready),
        )
        .await
        .expect("both initial lists must make the daemon ready")
        .unwrap();
        let listed: Vec<_> = list_state
            .read()
            .await
            .values()
            .flat_map(|metadata| metadata.get_all_endpoints())
            .collect();
        assert_eq!(listed, vec![instance]);

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    }

    /// A starting Pod with a CR lists nothing by default. Once starting model cards are
    /// included, its card is listed without another EndpointSlice update, and readiness adds
    /// only the endpoint. Otherwise both wait for readiness.
    #[rstest::rstest]
    #[case::included(true)]
    #[case::default(false)]
    #[tokio::test]
    async fn event_loop_lists_a_starting_pods_model_card_once_included(#[case] include: bool) {
        use super::super::utils::{KubeDiscoveryTarget, test_slice};
        use crate::discovery::DiscoveryQuery;

        let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let endpoint = DiscoveryInstance::Endpoint(Instance {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
            device_type: None,
            request_plane_codec: None,
        });
        let model = DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            card_json: serde_json::json!({"display_name": "model"}),
            model_suffix: None,
        };
        let mut metadata = DiscoveryMetadata::new();
        metadata.register_endpoint(endpoint.clone()).unwrap();
        metadata.register_model_card(model.clone()).unwrap();
        let cr =
            super::super::crd::build_cr(&target.cr_name(), TEST_POD_NAME, TEST_POD_UID, &metadata)
                .unwrap();
        let slice = |ready: bool| {
            test_slice(
                "slice-a",
                &[(TEST_POD_NAME, TEST_POD_UID, Some(ready), Some(false))],
            )
        };

        let (slice_reader, mut slice_writer) = reflector::store();
        slice_writer.apply_watcher_event(&watcher::Event::Apply(slice(false)));
        let (cr_reader, mut cr_writer) = reflector::store();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(cr));
        let (readiness_tx, readiness_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
        let (cr_tx, cr_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
        let (state_tx, mut state_rx) = watch::channel(DaemonState::Pending);
        let (starting_model_cards, starting_model_cards_rx) = watch::channel(false);
        let list_state: ListState = Arc::new(RwLock::new(HashMap::new()));
        let event_tx = broadcast::channel(16).0;
        let mut events = event_tx.subscribe();
        let outputs = DaemonOutputs {
            list_state: list_state.clone(),
            event_tx,
            state_tx,
        };
        let cancel_token = CancellationToken::new();
        let task = tokio::spawn({
            let cancel_token = cancel_token.clone();
            async move {
                event_loop(
                    DiscoverySource::EndpointSlice(slice_reader),
                    cr_reader,
                    readiness_rx,
                    cr_rx,
                    starting_model_cards_rx,
                    &outputs,
                    &cancel_token,
                )
                .await
            }
        });
        let listed = |query: DiscoveryQuery| {
            let list_state = list_state.clone();
            async move {
                list_state
                    .read()
                    .await
                    .values()
                    .flat_map(|metadata| metadata.filter(&query))
                    .collect::<Vec<_>>()
            }
        };

        readiness_tx.send(ReadinessEvent::Rebuild).await.unwrap();
        cr_tx.send(CrEvent::Rebuild).await.unwrap();
        tokio::time::timeout(
            Duration::from_secs(1),
            state_rx.wait_for(|state| *state == DaemonState::Ready),
        )
        .await
        .expect("both initial lists must make the daemon ready")
        .unwrap();
        assert!(listed(DiscoveryQuery::AllEndpoints).await.is_empty());
        assert!(listed(DiscoveryQuery::AllModels).await.is_empty());
        assert!(events.try_recv().is_err());

        let model = if include {
            starting_model_cards.send_replace(true);
            let added = tokio::time::timeout(Duration::from_secs(1), events.recv())
                .await
                .expect("including starting model cards must publish the card")
                .unwrap();
            assert_eq!(added, DiscoveryEvent::Added(model.clone()));
            assert!(events.try_recv().is_err());
            assert!(listed(DiscoveryQuery::AllEndpoints).await.is_empty());
            assert_eq!(listed(DiscoveryQuery::AllModels).await, vec![model.clone()]);

            // The container restarts in place and registers a different card. Watchers get
            // the new card, and a fresh list agrees, before the endpoint returns.
            let restarted = DiscoveryInstance::Model {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: "ep".to_string(),
                instance_id: target.instance_id(),
                card_json: serde_json::json!({"display_name": "model", "total_kv_blocks": 99}),
                model_suffix: None,
            };
            let mut metadata = DiscoveryMetadata::new();
            metadata.register_endpoint(endpoint.clone()).unwrap();
            metadata.register_model_card(restarted.clone()).unwrap();
            let cr = super::super::crd::build_cr(
                &target.cr_name(),
                TEST_POD_NAME,
                TEST_POD_UID,
                &metadata,
            )
            .unwrap();
            cr_tx.send(CrEvent::Apply(cr)).await.unwrap();
            for expected in [
                DiscoveryEvent::Removed(model.id()),
                DiscoveryEvent::Added(restarted.clone()),
            ] {
                let event = tokio::time::timeout(Duration::from_secs(1), events.recv())
                    .await
                    .expect("a changed card of a starting worker must be replaced")
                    .unwrap();
                assert_eq!(event, expected);
            }
            assert!(events.try_recv().is_err());
            assert!(listed(DiscoveryQuery::AllEndpoints).await.is_empty());
            assert_eq!(
                listed(DiscoveryQuery::AllModels).await,
                vec![restarted.clone()]
            );
            restarted
        } else {
            model
        };

        let event = endpoint_slice_event(watcher::Event::Apply(slice(true))).unwrap();
        readiness_tx.send(event).await.unwrap();
        let first = tokio::time::timeout(Duration::from_secs(1), events.recv())
            .await
            .expect("readiness must publish the endpoint")
            .unwrap();
        let mut published = vec![first];
        while let Ok(event) = events.try_recv() {
            published.push(event);
        }
        let mut expected = vec![DiscoveryEvent::Added(endpoint.clone())];
        if !include {
            expected.push(DiscoveryEvent::Added(model.clone()));
        }
        assert_eq!(published.len(), expected.len(), "{published:?}");
        for event in &expected {
            assert!(published.contains(event), "{published:?}");
        }
        assert_eq!(listed(DiscoveryQuery::AllEndpoints).await, vec![endpoint]);
        assert_eq!(listed(DiscoveryQuery::AllModels).await, vec![model]);

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    }

    struct DaemonWatchHarness {
        client: super::super::KubeDiscoveryClient,
        _readiness_tx: mpsc::Sender<ReadinessEvent>,
        cr_tx: mpsc::Sender<CrEvent>,
        event_tx: broadcast::Sender<DiscoveryEvent>,
        cancel_token: CancellationToken,
        task: tokio::task::JoinHandle<Result<()>>,
    }

    impl DaemonWatchHarness {
        async fn start(pods: &[(&str, &str)], initial_crs: Vec<DynamoWorkerMetadata>) -> Self {
            use super::super::utils::{KubeDiscoveryTarget, test_slice};

            let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
            let endpoints: Vec<_> = pods
                .iter()
                .map(|&(name, uid)| (name, uid, Some(true), Some(false)))
                .collect();
            let slice = test_slice("slice-a", &endpoints);
            let (slice_reader, mut slice_writer) = reflector::store();
            slice_writer.apply_watcher_event(&watcher::Event::Apply(slice));
            let (cr_reader, mut cr_writer) = reflector::store();
            for cr in initial_crs {
                cr_writer.apply_watcher_event(&watcher::Event::Apply(cr));
            }

            let (readiness_tx, readiness_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
            let (cr_tx, cr_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
            let (state_tx, daemon_state) = watch::channel(DaemonState::Pending);
            let (starting_model_cards, starting_model_cards_rx) = watch::channel(false);
            let list_state: ListState = Arc::new(RwLock::new(HashMap::new()));
            let (event_tx, _) = broadcast::channel(16);
            let outputs = DaemonOutputs {
                list_state: list_state.clone(),
                event_tx: event_tx.clone(),
                state_tx,
            };
            let cancel_token = CancellationToken::new();
            let task = tokio::spawn({
                let cancel_token = cancel_token.clone();
                async move {
                    event_loop(
                        DiscoverySource::EndpointSlice(slice_reader),
                        cr_reader,
                        readiness_rx,
                        cr_rx,
                        starting_model_cards_rx,
                        &outputs,
                        &cancel_token,
                    )
                    .await
                }
            });

            let kube_client =
                KubeClient::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap()))
                    .unwrap();
            let client = super::super::KubeDiscoveryClient {
                instance_id: target.instance_id(),
                metadata: Arc::new(RwLock::new(DiscoveryMetadata::new())),
                pending: super::super::PendingUpdates::default(),
                list_state,
                event_tx: event_tx.clone(),
                daemon_state,
                starting_model_cards,
                kube_client,
                pod_info: PodInfo {
                    pod_name: TEST_POD_NAME.to_string(),
                    pod_namespace: "ns".to_string(),
                    pod_uid: TEST_POD_UID.to_string(),
                    mode: KubeDiscoveryMode::Pod,
                    target,
                },
            };

            readiness_tx.send(ReadinessEvent::Rebuild).await.unwrap();
            cr_tx.send(CrEvent::Rebuild).await.unwrap();

            Self {
                client,
                _readiness_tx: readiness_tx,
                cr_tx,
                event_tx,
                cancel_token,
                task,
            }
        }

        fn overflow_broadcast(&self, base_instance_id: u64) {
            for i in 0..=16u64 {
                self.event_tx
                    .send(DiscoveryEvent::Removed(
                        DiscoveryInstance::Endpoint(Instance {
                            namespace: "ns".to_string(),
                            component: "comp".to_string(),
                            endpoint: "filler".to_string(),
                            instance_id: base_instance_id + i,
                            transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
                            device_type: None,
                            request_plane_codec: None,
                        })
                        .id(),
                    ))
                    .unwrap();
            }
        }

        async fn stop(self) {
            self.cancel_token.cancel();
            self.task.await.unwrap().unwrap();
        }
    }

    #[tokio::test]
    async fn ready_worker_rejected_mutation_is_not_promoted_to_list_or_lagged_watch() {
        use super::super::utils::KubeDiscoveryTarget;
        use crate::discovery::{Discovery, DiscoveryQuery, startup_contract as contract};

        let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let endpoint = |name: &str| {
            DiscoveryInstance::Endpoint(Instance {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: name.to_string(),
                instance_id: target.instance_id(),
                transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
                device_type: None,
                request_plane_codec: None,
            })
        };
        let model = |blocks: u64| DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            card_json: serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": blocks,
                    "taints": ["initial"]
                }
            }),
            model_suffix: None,
        };
        let build_worker_cr = |endpoints: &[DiscoveryInstance], card: &DiscoveryInstance| {
            let mut metadata = DiscoveryMetadata::new();
            for ep in endpoints {
                metadata.register_endpoint(ep.clone()).unwrap();
            }
            metadata.register_model_card(card.clone()).unwrap();
            super::super::crd::build_cr(&target.cr_name(), TEST_POD_NAME, TEST_POD_UID, &metadata)
                .unwrap()
        };

        let ep1 = endpoint("ep");
        let ep2 = endpoint("ep-marker");
        let original_card = model(100);
        let mutated_card = model(98);

        let harness = DaemonWatchHarness::start(
            &[(TEST_POD_NAME, TEST_POD_UID)],
            vec![build_worker_cr(std::slice::from_ref(&ep1), &original_card)],
        )
        .await;

        let mut model_watch = harness
            .client
            .list_and_watch(DiscoveryQuery::AllModels, None)
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(original_card.clone())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![original_card.clone()])
        );

        let mut endpoint_watch = harness
            .client
            .list_and_watch(DiscoveryQuery::AllEndpoints, None)
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(ep1.clone())
        );
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Resync(vec![ep1.clone()])
        );

        // Attempt an immutable model-card change on the already-ready worker alongside a
        // marker endpoint addition so we can wait deterministically for the daemon to finish.
        harness
            .cr_tx
            .send(CrEvent::Apply(build_worker_cr(
                &[ep1.clone(), ep2.clone()],
                &mutated_card,
            )))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(ep2.clone())
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![original_card.clone()]
        );

        // Overflow the 16-slot broadcast channel without yielding so the model watch hits
        // RecvError::Lagged and reconciles from list_state without promoting the rejected card.
        harness.overflow_broadcast(10_000);
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![original_card])
        );

        // Equivalent taint representation change (taints: [] -> omitted) on a ready worker emits
        // no incremental event on the watch, while updating the JSON returned by list().
        let ep3 = endpoint("ep-omitted-taints-marker");
        let empty_taints_card = DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            card_json: serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": 100,
                    "taints": []
                }
            }),
            model_suffix: None,
        };
        let omitted_taints_card = DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            card_json: serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": 100
                }
            }),
            model_suffix: None,
        };
        harness
            .cr_tx
            .send(CrEvent::Apply(build_worker_cr(
                &[ep1.clone(), ep2.clone()],
                &empty_taints_card,
            )))
            .await
            .unwrap();
        assert!(matches!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::ModelTaintsUpdated(update) if update.taints.is_empty()
        ));
        // Drain endpoint_watch's Resync from the broadcast overflow above before waiting on ep3.
        let DiscoveryEvent::Resync(_) = contract::next(&mut endpoint_watch).await else {
            panic!("expected endpoint_watch Resync after broadcast overflow");
        };
        harness
            .cr_tx
            .send(CrEvent::Apply(build_worker_cr(
                &[ep1.clone(), ep2.clone(), ep3.clone()],
                &omitted_taints_card,
            )))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(ep3.clone())
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![omitted_taints_card.clone()]
        );

        // A follow-up taint update arrives directly as the next event on model_watch,
        // proving omitting empty taints emitted no intervening incremental model event.
        let after_taint_card = DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: target.instance_id(),
            card_json: serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": 100,
                    "taints": ["after"]
                }
            }),
            model_suffix: None,
        };
        harness
            .cr_tx
            .send(CrEvent::Apply(build_worker_cr(
                &[ep1, ep2, ep3],
                &after_taint_card,
            )))
            .await
            .unwrap();
        assert!(matches!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::ModelTaintsUpdated(update) if update.taints == vec!["after".to_string()]
        ));

        harness.stop().await;
    }

    #[tokio::test]
    async fn malformed_cr_with_model_in_endpoints_keeps_list_and_watch_consistent() {
        use super::super::utils::KubeDiscoveryTarget;
        use crate::discovery::{Discovery, DiscoveryQuery, startup_contract as contract};

        const MARKER_POD_NAME: &str = "marker-pod";
        const MARKER_POD_UID: &str = "pod-uid-marker";

        let worker_target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let marker_target = KubeDiscoveryTarget::Pod(MARKER_POD_NAME.to_string());
        let endpoint_for = |target: &KubeDiscoveryTarget, name: &str| {
            DiscoveryInstance::Endpoint(Instance {
                namespace: "ns".to_string(),
                component: "comp".to_string(),
                endpoint: name.to_string(),
                instance_id: target.instance_id(),
                transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
                device_type: None,
                request_plane_codec: None,
            })
        };
        let model = |blocks: u64| DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: worker_target.instance_id(),
            card_json: serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": blocks,
                    "taints": []
                }
            }),
            model_suffix: None,
        };
        let build_cr = |target: &KubeDiscoveryTarget,
                        pod_name: &str,
                        pod_uid: &str,
                        cr_uid: &str,
                        rv: &str,
                        endpoints: &[DiscoveryInstance],
                        card: Option<&DiscoveryInstance>| {
            let mut metadata = DiscoveryMetadata::new();
            for ep in endpoints {
                metadata.register_endpoint(ep.clone()).unwrap();
            }
            if let Some(card) = card {
                metadata.register_model_card(card.clone()).unwrap();
            }
            let mut cr =
                super::super::crd::build_cr(&target.cr_name(), pod_name, pod_uid, &metadata)
                    .unwrap();
            cr.metadata.uid = Some(cr_uid.to_string());
            cr.metadata.resource_version = Some(rv.to_string());
            cr
        };

        let ep1 = endpoint_for(&worker_target, "ep1");
        let ep_malformed = endpoint_for(&worker_target, "ep-malformed");
        let ep_after = endpoint_for(&worker_target, "ep-after");
        let marker_ep = endpoint_for(&marker_target, "marker");
        let original_card = model(100);
        let mutated_card = model(98);

        let harness = DaemonWatchHarness::start(
            &[
                (TEST_POD_NAME, TEST_POD_UID),
                (MARKER_POD_NAME, MARKER_POD_UID),
            ],
            vec![build_cr(
                &worker_target,
                TEST_POD_NAME,
                TEST_POD_UID,
                "cr-uid-worker",
                "1",
                std::slice::from_ref(&ep1),
                Some(&original_card),
            )],
        )
        .await;

        let mut model_watch = harness
            .client
            .list_and_watch(DiscoveryQuery::AllModels, None)
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(original_card.clone())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![original_card.clone()])
        );

        let mut endpoint_watch = harness
            .client
            .list_and_watch(DiscoveryQuery::AllEndpoints, None)
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(ep1.clone())
        );
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Resync(vec![ep1.clone()])
        );

        // Send a malformed CR placing a changed same-ID model card in `endpoints` alongside a
        // valid new endpoint. Decoding must reject the CR and keep the last valid metadata so
        // list() and watches stay in agreement (no Added(ep_malformed), no mutated card).
        let mut malformed_cr = build_cr(
            &worker_target,
            TEST_POD_NAME,
            TEST_POD_UID,
            "cr-uid-worker",
            "2",
            &[ep1.clone(), ep_malformed.clone()],
            None,
        );
        malformed_cr.spec.data["endpoints"]
            .as_object_mut()
            .unwrap()
            .insert(
                "misplaced-model".to_string(),
                serde_json::to_value(&mutated_card).unwrap(),
            );
        harness
            .cr_tx
            .send(CrEvent::Apply(malformed_cr))
            .await
            .unwrap();

        // Synchronize on a second ready pod's valid CR arriving over the same FIFO channel.
        harness
            .cr_tx
            .send(CrEvent::Apply(build_cr(
                &marker_target,
                MARKER_POD_NAME,
                MARKER_POD_UID,
                "cr-uid-marker",
                "1",
                std::slice::from_ref(&marker_ep),
                None,
            )))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(marker_ep.clone())
        );

        let listed_endpoints = harness
            .client
            .list(DiscoveryQuery::AllEndpoints)
            .await
            .unwrap();
        assert_eq!(listed_endpoints.len(), 2, "{listed_endpoints:?}");
        assert!(listed_endpoints.contains(&ep1), "{listed_endpoints:?}");
        assert!(
            listed_endpoints.contains(&marker_ep),
            "{listed_endpoints:?}"
        );
        assert!(
            !listed_endpoints.contains(&ep_malformed),
            "{listed_endpoints:?}"
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![original_card.clone()]
        );

        // Lagging the model watch after the malformed CR still reconciles to the original card.
        harness.overflow_broadcast(20_000);
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![original_card.clone()])
        );
        let DiscoveryEvent::Resync(_) = contract::next(&mut endpoint_watch).await else {
            panic!("expected endpoint_watch Resync after broadcast overflow");
        };

        // A subsequent valid CR on the same worker updates both watch and list() cleanly.
        harness
            .cr_tx
            .send(CrEvent::Apply(build_cr(
                &worker_target,
                TEST_POD_NAME,
                TEST_POD_UID,
                "cr-uid-worker",
                "3",
                &[ep1.clone(), ep_after.clone()],
                Some(&original_card),
            )))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(ep_after.clone())
        );
        let listed_after = harness
            .client
            .list(DiscoveryQuery::AllEndpoints)
            .await
            .unwrap();
        assert_eq!(listed_after.len(), 3, "{listed_after:?}");
        assert!(listed_after.contains(&ep1), "{listed_after:?}");
        assert!(listed_after.contains(&marker_ep), "{listed_after:?}");
        assert!(listed_after.contains(&ep_after), "{listed_after:?}");
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![original_card]
        );

        harness.stop().await;
    }

    fn make_cached(uid: &str) -> CachedCrMetadata {
        CachedCrMetadata {
            metadata: Arc::new(DiscoveryMetadata::new()),
            uid: Some(uid.to_string()),
            owner_pod_uid: Some(TEST_POD_UID.to_string()),
            resource_version: None,
        }
    }

    fn make_cached_with_endpoint(uid: &str) -> CachedCrMetadata {
        let mut meta = DiscoveryMetadata::new();
        meta.register_endpoint(DiscoveryInstance::Endpoint(Instance {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id: 99,
            transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
            device_type: None,
            request_plane_codec: None,
        }))
        .unwrap();
        CachedCrMetadata {
            metadata: Arc::new(meta),
            uid: Some(uid.to_string()),
            owner_pod_uid: Some(TEST_POD_UID.to_string()),
            resource_version: None,
        }
    }

    fn readiness(entries: &[(&str, u64)]) -> HashMap<String, (u64, String)> {
        entries
            .iter()
            .map(|(k, id)| (k.to_string(), (*id, TEST_POD_UID.to_string())))
            .collect()
    }

    #[test]
    fn join_table_evicts_when_cr_removed() {
        let mut table = JoinTable::new();

        table.apply_readiness_scan(readiness(&[("worker-a", 1u64)]));
        table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-1"),
        )]));
        assert!(table.known.contains_key(&1u64));

        let events = table.apply_cr_scan(HashMap::new());
        assert!(!table.known.contains_key(&1u64));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, DiscoveryEvent::Removed(_)))
        );
    }

    #[test]
    fn join_table_no_change_on_same_revision() {
        let mut table = JoinTable::new();

        table.apply_readiness_scan(readiness(&[("worker-a", 1u64)]));
        table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-1"),
        )]));

        let events = table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-1"),
        )]));
        assert!(events.is_empty());
    }

    #[test]
    fn cached_metadata_for_invalid_cr_reuses_same_kube_object() {
        let mut cache = HashMap::new();
        cache.insert("worker-a".to_string(), make_cached("uid-1"));

        let cached =
            cached_metadata_for_invalid_cr("worker-a", Some("uid-1"), Some(TEST_POD_UID), &cache)
                .expect("cache should be reused for the same CR and owner UIDs");

        assert_eq!(cached.uid.as_deref(), Some("uid-1"));
    }

    #[test]
    fn cached_metadata_for_invalid_cr_rejects_recreated_kube_object() {
        let mut cache = HashMap::new();
        cache.insert("worker-a".to_string(), make_cached("uid-1"));

        assert!(
            cached_metadata_for_invalid_cr("worker-a", Some("uid-2"), Some(TEST_POD_UID), &cache,)
                .is_none()
        );
    }

    #[test]
    fn cached_metadata_for_invalid_cr_rejects_new_pod_owner() {
        let mut cache = HashMap::new();
        cache.insert("worker-a".to_string(), make_cached("uid-1"));

        assert!(
            cached_metadata_for_invalid_cr("worker-a", Some("uid-1"), Some("new-pod-uid"), &cache,)
                .is_none()
        );
    }

    #[test]
    fn invalid_cr_owner_change_discards_cached_metadata() {
        let mut cache = HashMap::new();
        cache.insert("worker-a".to_string(), make_cached("uid-1"));

        let mut cr = DynamoWorkerMetadata::new(
            "worker-a",
            super::super::crd::DynamoWorkerMetadataSpec::new(serde_json::Value::Null),
        );
        cr.metadata.uid = Some("uid-1".to_string());
        cr.metadata.owner_references = Some(vec![OwnerReference {
            api_version: "v1".to_string(),
            kind: "Pod".to_string(),
            name: "worker-a".to_string(),
            uid: "new-pod-uid".to_string(),
            block_owner_deletion: None,
            controller: Some(true),
        }]);

        let (cr_key, cached) =
            read_cr_object(&cr, &mut cache).expect("named CR should be processed");
        assert_eq!(cr_key, "worker-a");
        assert!(cached.is_none());
        assert!(!cache.contains_key("worker-a"));
    }

    #[test]
    fn read_cr_object_reuses_the_parse_until_the_cr_is_written() {
        let metadata = DiscoveryMetadata::new();
        let cr = |uid: &str, resource_version: &str| {
            let mut cr =
                super::super::crd::build_cr("worker-a", "worker-a", TEST_POD_UID, &metadata)
                    .unwrap();
            cr.metadata.uid = Some(uid.to_string());
            cr.metadata.resource_version = Some(resource_version.to_string());
            cr
        };
        let mut cache = HashMap::new();
        let mut read =
            |cr: DynamoWorkerMetadata| read_cr_object(&cr, &mut cache).unwrap().1.unwrap();

        let first = read(cr("uid-1", "1"));
        assert!(Arc::ptr_eq(
            &first.metadata,
            &read(cr("uid-1", "1")).metadata
        ));
        let written = read(cr("uid-1", "2"));
        assert!(!Arc::ptr_eq(&first.metadata, &written.metadata));
        let recreated = read(cr("uid-2", "2"));
        assert!(!Arc::ptr_eq(&written.metadata, &recreated.metadata));
        let unversioned = || {
            let mut cr = cr("uid-2", "2");
            cr.metadata.resource_version = None;
            cr
        };
        let first_unversioned = read(unversioned());
        assert!(!Arc::ptr_eq(
            &first_unversioned.metadata,
            &read(unversioned()).metadata
        ));
    }

    #[test]
    fn relist_events_only_wake_on_init_done() {
        assert!(endpoint_slice_event(watcher::Event::Init).is_none());
        assert!(pod_event(watcher::Event::Init).is_none());

        let slice = EndpointSlice {
            metadata: Default::default(),
            address_type: "IPv4".to_string(),
            endpoints: Vec::new(),
            ports: None,
        };
        assert!(endpoint_slice_event(watcher::Event::InitApply(slice)).is_none());
        assert_eq!(
            endpoint_slice_event(watcher::Event::InitDone),
            Some(ReadinessEvent::Rebuild)
        );
        assert!(matches!(
            cr_event(watcher::Event::InitDone),
            Some(CrEvent::Rebuild)
        ));
    }

    #[test]
    fn new_pod_replaces_old_pod_after_uid_change() {
        // Full incarnation cycle: U1 joins, U2 replaces, then U2's CR arrives.
        let mut table = JoinTable::new();

        // U1 ready + CR owner U1 → joined
        let mut cr_u1 = make_cached_with_endpoint("cr-uid-1");
        cr_u1.owner_pod_uid = Some("pod-uid-U1".to_string());
        table.apply_readiness_scan(HashMap::from([(
            "worker-0".to_string(),
            (1u64, "pod-uid-U1".to_string()),
        )]));
        table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr_u1.clone())]));
        assert!(table.known.contains_key(&1u64), "U1 should be in known");

        // U2 replaces U1 in readiness (EndpointSlice updated)
        let events = table.apply_readiness_scan(HashMap::from([(
            "worker-0".to_string(),
            (1u64, "pod-uid-U2".to_string()),
        )]));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, DiscoveryEvent::Removed(_))),
            "U1 departure must emit Removed"
        );
        assert!(!table.known.contains_key(&1u64), "U1 should be evicted");

        // Old CR still present (GC hasn't run) — must not rejoin U2
        let events = table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr_u1.clone())]));
        assert!(
            events.is_empty(),
            "old CR must not rejoin new pod incarnation"
        );

        // New CR with owner U2 arrives → U2 joins
        let mut cr_u2 = make_cached_with_endpoint("cr-uid-2");
        cr_u2.owner_pod_uid = Some("pod-uid-U2".to_string());
        let events = table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr_u2)]));
        assert!(
            events.iter().any(|e| matches!(e, DiscoveryEvent::Added(_))),
            "U2 + matching CR must produce Added"
        );
        assert!(table.known.contains_key(&1u64), "U2 should be in known");
    }

    #[test]
    fn cr_owner_change_evicts_joined_pod() {
        // CR owner changes in-place while pod U1 is still ready → evict U1.
        let mut table = JoinTable::new();

        let mut cr = make_cached_with_endpoint("cr-uid-1");
        cr.owner_pod_uid = Some("pod-uid-U1".to_string());
        table.apply_readiness_scan(HashMap::from([(
            "worker-0".to_string(),
            (1u64, "pod-uid-U1".to_string()),
        )]));
        table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr)]));
        assert!(table.known.contains_key(&1u64));

        // CR updated with new owner U2 (in-place, same CR object, different owner)
        let mut cr_new_owner = make_cached_with_endpoint("cr-uid-1");
        cr_new_owner.owner_pod_uid = Some("pod-uid-U2".to_string());
        let events = table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr_new_owner)]));

        assert!(
            events
                .iter()
                .any(|e| matches!(e, DiscoveryEvent::Removed(_))),
            "CR owner change must evict the joined pod"
        );
        assert!(!table.known.contains_key(&1u64));
    }

    #[test]
    fn managed_fields_summary_names_field_managers() {
        let mut cr = DynamoWorkerMetadata::new(
            "worker-a",
            super::super::crd::DynamoWorkerMetadataSpec::new(serde_json::Value::Null),
        );
        cr.metadata.managed_fields = Some(vec![ManagedFieldsEntry {
            manager: Some("dynamo-worker".to_string()),
            operation: Some("Apply".to_string()),
            api_version: Some("nvidia.com/v1alpha1".to_string()),
            ..Default::default()
        }]);

        let summary = managed_fields_summary(&cr).expect("managed fields should produce a summary");

        assert!(summary.contains("dynamo-worker/Apply/nvidia.com/v1alpha1"));
    }

    #[test]
    fn managed_fields_summary_returns_none_without_field_managers() {
        let cr = DynamoWorkerMetadata::new(
            "worker-a",
            super::super::crd::DynamoWorkerMetadataSpec::new(serde_json::Value::Null),
        );

        assert!(managed_fields_summary(&cr).is_none());
    }
}
