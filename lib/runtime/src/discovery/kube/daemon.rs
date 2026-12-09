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
    Rebuild(ReadinessIndex),
}

enum CrEvent {
    Apply(DynamoWorkerMetadata),
    Delete(DynamoWorkerMetadata),
    Rebuild(Vec<Arc<DynamoWorkerMetadata>>),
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

fn rebuild_endpoint_slice_index(reader: &reflector::Store<EndpointSlice>) -> ReadinessIndex {
    let mut index = ReadinessIndex::default();
    for slice in reader.state() {
        if let Some((object_key, entries)) = endpoint_slice_update(slice.as_ref()) {
            index.replace_object(object_key, entries);
        }
    }
    index
}

fn rebuild_pod_index(reader: &reflector::Store<Pod>) -> ReadinessIndex {
    let mut index = ReadinessIndex::default();
    for pod in reader.state() {
        if let Some((object_key, entries)) = pod_update(pod.as_ref()) {
            index.replace_object(object_key, entries);
        }
    }
    index
}

fn endpoint_slice_event(
    event: watcher::Event<EndpointSlice>,
    reader: &reflector::Store<EndpointSlice>,
) -> Option<ReadinessEvent> {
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
        watcher::Event::InitDone => Some(ReadinessEvent::Rebuild(rebuild_endpoint_slice_index(
            reader,
        ))),
        watcher::Event::Init | watcher::Event::InitApply(_) => None,
    }
}

fn pod_event(event: watcher::Event<Pod>, reader: &reflector::Store<Pod>) -> Option<ReadinessEvent> {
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
        watcher::Event::InitDone => Some(ReadinessEvent::Rebuild(rebuild_pod_index(reader))),
        watcher::Event::Init | watcher::Event::InitApply(_) => None,
    }
}

fn cr_event(
    event: watcher::Event<DynamoWorkerMetadata>,
    cr_reader: &reflector::Store<DynamoWorkerMetadata>,
) -> Option<CrEvent> {
    match event {
        watcher::Event::Apply(cr) => Some(CrEvent::Apply(cr)),
        watcher::Event::Delete(cr) => Some(CrEvent::Delete(cr)),
        watcher::Event::InitDone => Some(CrEvent::Rebuild(cr_reader.state())),
        watcher::Event::Init | watcher::Event::InitApply(_) => None,
    }
}

fn spawn_readiness_reflector(
    pod_info: &PodInfo,
    kube_client: KubeClient,
    events: mpsc::Sender<ReadinessEvent>,
) {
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
                            if let Some(event) = endpoint_slice_event(event, &reader)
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
                            if let Some(event) = pod_event(event, &reader)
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
        }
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
        spawn_readiness_reflector(&self.pod_info, self.kube_client.clone(), readiness_tx);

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
                        if let Some(event) = cr_event(event, &cr_reader)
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
                if matches!(event, ReadinessEvent::Rebuild(_)) {
                    has_readiness_list = true;
                }
                apply_readiness_event(
                    event,
                    &mut readiness_index,
                    &mut join_table,
                    &mut changes,
                );
            }
            event = cr_rx.recv() => {
                let Some(event) = event else {
                    anyhow::bail!("DynamoWorkerMetadata reflector stream stopped");
                };
                if matches!(event, CrEvent::Rebuild(_)) {
                    has_cr_list = true;
                }
                apply_cr_event(
                    event,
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
        ReadinessEvent::Rebuild(next) => {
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
        CrEvent::Rebuild(cr_state) => {
            let next = scan_cr_snapshot(cr_state, valid_cr_cache);
            join_table.replace_crs(next, changes);
        }
    }
}

fn scan_cr_snapshot(
    cr_state: Vec<Arc<DynamoWorkerMetadata>>,
    valid_cr_cache: &mut HashMap<String, CachedCrMetadata>,
) -> HashMap<String, CachedCrMetadata> {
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
            let write_id = cr
                .metadata
                .annotations
                .as_ref()
                .and_then(|annotations| annotations.get(super::crd::WRITE_ID_ANNOTATION))
                .cloned();
            let cached = CachedCrMetadata {
                metadata: Arc::new(metadata),
                uid,
                owner_pod_uid,
                resource_version: cr.metadata.resource_version.clone(),
                generation: cr.metadata.generation,
                write_id,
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
                    readiness_rx,
                    cr_rx,
                    watch::channel(false).1,
                    &outputs,
                    &cancel_token,
                )
                .await
            }
        });

        readiness_tx
            .send(pod_event(watcher::Event::InitDone, &pod_reader).unwrap())
            .await
            .unwrap();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert_eq!(*state_rx.borrow(), DaemonState::Pending);

        cr_tx
            .send(CrEvent::Rebuild(cr_reader.state()))
            .await
            .unwrap();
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

        readiness_tx
            .send(endpoint_slice_event(watcher::Event::InitDone, &slice_reader).unwrap())
            .await
            .unwrap();
        cr_tx
            .send(CrEvent::Rebuild(cr_reader.state()))
            .await
            .unwrap();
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

        let event =
            endpoint_slice_event(watcher::Event::Apply(slice(true)), &slice_reader).unwrap();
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

    struct TestDaemonHarness {
        client: super::super::KubeDiscoveryClient,
        readiness_tx: mpsc::Sender<ReadinessEvent>,
        cr_tx: mpsc::Sender<CrEvent>,
        event_tx: broadcast::Sender<DiscoveryEvent>,
        cancel_token: CancellationToken,
        task: tokio::task::JoinHandle<Result<()>>,
    }

    impl TestDaemonHarness {
        fn start(target: &super::super::utils::KubeDiscoveryTarget) -> Self {
            use crate::discovery::Discovery;

            let (readiness_tx, readiness_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
            let (cr_tx, cr_rx) = mpsc::channel(SOURCE_CHANNEL_CAPACITY);
            let (state_tx, daemon_state) = watch::channel(DaemonState::Pending);
            let (starting_model_cards, starting_model_cards_rx) = watch::channel(false);
            let list_state: ListState = Arc::new(RwLock::new(HashMap::new()));
            let (event_tx, _) = broadcast::channel(super::super::EVENT_CHANNEL_CAPACITY);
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
                    system_port: 0,
                    mode: KubeDiscoveryMode::Pod,
                    target: target.clone(),
                },
            };
            client.include_starting_model_cards();

            Self {
                client,
                readiness_tx,
                cr_tx,
                event_tx,
                cancel_token,
                task,
            }
        }

        async fn stop(self) {
            self.cancel_token.cancel();
            self.task.await.unwrap().unwrap();
        }
    }

    fn test_endpoint(instance_id: u64, name: &str) -> DiscoveryInstance {
        DiscoveryInstance::Endpoint(Instance {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: name.to_string(),
            instance_id,
            transport: TransportType::Tcp("127.0.0.1:1234".to_string()),
            device_type: None,
            request_plane_codec: None,
        })
    }

    fn test_model_card(instance_id: u64, blocks: u64) -> DiscoveryInstance {
        DiscoveryInstance::Model {
            namespace: "ns".to_string(),
            component: "comp".to_string(),
            endpoint: "ep".to_string(),
            instance_id,
            card_json: serde_json::json!({
                "display_name": "model",
                "runtime_config": {
                    "total_kv_blocks": blocks,
                    "taints": ["initial"]
                }
            }),
            model_suffix: None,
        }
    }

    fn build_worker_cr(
        pod_name: &str,
        pod_uid: &str,
        endpoints: &[DiscoveryInstance],
        card: Option<&DiscoveryInstance>,
        rv: &str,
        write_id: Option<&str>,
    ) -> DynamoWorkerMetadata {
        let mut metadata = DiscoveryMetadata::new();
        for ep in endpoints {
            metadata.register_endpoint(ep.clone()).unwrap();
        }
        if let Some(card) = card {
            metadata.register_model_card(card.clone()).unwrap();
        }
        let mut cr = super::super::crd::build_cr(pod_name, pod_name, pod_uid, &metadata).unwrap();
        cr.metadata.uid = Some(format!("cr-uid-{pod_name}"));
        cr.metadata.resource_version = Some(rv.to_string());
        if let Some(write_id) = write_id {
            cr.metadata.annotations.get_or_insert_default().insert(
                super::super::crd::WRITE_ID_ANNOTATION.into(),
                write_id.into(),
            );
        }
        cr
    }

    #[tokio::test]
    async fn ready_worker_rejected_mutation_is_not_promoted_to_list_or_lagged_watch() {
        use super::super::utils::{KubeDiscoveryTarget, test_slice};
        use crate::discovery::{Discovery, DiscoveryQuery, startup_contract as contract};

        let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let ep1 = test_endpoint(target.instance_id(), "ep");
        let ep2 = test_endpoint(target.instance_id(), "ep-marker");
        let original_card = test_model_card(target.instance_id(), 100);
        let mutated_card = test_model_card(target.instance_id(), 98);
        let restarted_card = test_model_card(target.instance_id(), 96);

        let marker_pod = "worker-marker";
        let marker_uid = "pod-uid-marker";
        let marker_target = KubeDiscoveryTarget::Pod(marker_pod.to_string());
        let marker_ep = test_endpoint(marker_target.instance_id(), "rebuild-barrier");
        let marker_cr = build_worker_cr(
            marker_pod,
            marker_uid,
            std::slice::from_ref(&marker_ep),
            None,
            "1",
            None,
        );

        let slice = |ready: bool| {
            test_slice(
                "slice-a",
                &[
                    (TEST_POD_NAME, TEST_POD_UID, Some(ready), Some(false)),
                    (marker_pod, marker_uid, Some(true), Some(false)),
                ],
            )
        };
        let (slice_reader, mut slice_writer) = reflector::store();
        slice_writer.apply_watcher_event(&watcher::Event::Apply(slice(true)));
        let (cr_reader, mut cr_writer) = reflector::store();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            std::slice::from_ref(&ep1),
            Some(&original_card),
            "1",
            Some("w-1"),
        )));

        let harness = TestDaemonHarness::start(&target);
        harness
            .readiness_tx
            .send(endpoint_slice_event(watcher::Event::InitDone, &slice_reader).unwrap())
            .await
            .unwrap();
        harness
            .cr_tx
            .send(CrEvent::Rebuild(cr_reader.state()))
            .await
            .unwrap();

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
        let rejected_cr = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            &[ep1.clone(), ep2.clone()],
            Some(&mutated_card),
            "2",
            Some("w-2"),
        );
        cr_writer.apply_watcher_event(&watcher::Event::Apply(rejected_cr.clone()));
        harness
            .cr_tx
            .send(CrEvent::Apply(rejected_cr))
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

        let overflow_broadcast = || {
            for i in 0..=(super::super::EVENT_CHANNEL_CAPACITY as u64) {
                harness
                    .event_tx
                    .send(DiscoveryEvent::Removed(
                        test_endpoint(10_000 + i, "filler").id(),
                    ))
                    .unwrap();
            }
        };

        // Overflow the broadcast channel (>4096 events) without yielding so the model watch
        // hits RecvError::Lagged and reconciles from list_state without promoting 98.
        overflow_broadcast();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![original_card.clone()])
        );
        // `overflow_broadcast` also lagged `endpoint_watch`; drain its Resync before waiting
        // for the readiness-flip endpoint removals below.
        let DiscoveryEvent::Resync(_) = contract::next(&mut endpoint_watch).await else {
            panic!("expected endpoint_watch Resync after broadcast overflow");
        };

        // Flip only readiness (ready -> starting), run a CR reflector rebuild, and deliver an
        // annotation-only CR update (new resourceVersion, same write_id): none may resurrect
        // the rejected card 98 into list_state or watches.
        let not_ready =
            endpoint_slice_event(watcher::Event::Apply(slice(false)), &slice_reader).unwrap();
        harness.readiness_tx.send(not_ready).await.unwrap();
        let mut removed_eps = HashSet::new();
        for _ in 0..2 {
            let DiscoveryEvent::Removed(id) = contract::next(&mut endpoint_watch).await else {
                panic!("expected endpoint removal on ready -> starting");
            };
            removed_eps.insert(id);
        }
        assert_eq!(removed_eps, HashSet::from([ep1.id(), ep2.id()]));

        let mut annotation_only_cr = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            &[ep1.clone(), ep2.clone()],
            Some(&mutated_card),
            "3",
            Some("w-2"),
        );
        annotation_only_cr
            .metadata
            .annotations
            .get_or_insert_default()
            .insert("example.com/unrelated".into(), "true".into());
        harness
            .cr_tx
            .send(CrEvent::Rebuild(cr_reader.state()))
            .await
            .unwrap();
        harness
            .cr_tx
            .send(CrEvent::Apply(annotation_only_cr))
            .await
            .unwrap();
        // `cr_rx` is FIFO, so waiting for a follow-up CR on a second ready pod guarantees
        // `event_loop` has finished processing both `CrEvent::Rebuild` and the annotation edit.
        harness.cr_tx.send(CrEvent::Apply(marker_cr)).await.unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(marker_ep)
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![original_card.clone()]
        );
        overflow_broadcast();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![original_card.clone()])
        );

        // A genuine worker write while starting (new write_id) replaces 100 with 96.
        let new_cr = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            std::slice::from_ref(&ep1),
            Some(&restarted_card),
            "4",
            Some("w-3"),
        );
        cr_writer.apply_watcher_event(&watcher::Event::Apply(new_cr.clone()));
        harness.cr_tx.send(CrEvent::Apply(new_cr)).await.unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Removed(original_card.id())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(restarted_card.clone())
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![restarted_card]
        );

        harness.stop().await;
    }

    #[tokio::test]
    async fn cr_rebuild_uses_init_done_snapshot_without_reading_ahead() {
        use super::super::utils::{KubeDiscoveryTarget, test_slice};
        use crate::discovery::{Discovery, DiscoveryQuery, startup_contract as contract};

        let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let ep1 = test_endpoint(target.instance_id(), "ep1");
        let ep2 = test_endpoint(target.instance_id(), "ep2");
        let ep3 = test_endpoint(target.instance_id(), "ep3");
        let card_100 = test_model_card(target.instance_id(), 100);
        let card_98 = test_model_card(target.instance_id(), 98);

        let marker_pod = "worker-marker";
        let marker_uid = "pod-uid-marker";
        let marker_target = KubeDiscoveryTarget::Pod(marker_pod.to_string());
        let build_marker = |name: &str, rv: &str| {
            let ep = test_endpoint(marker_target.instance_id(), name);
            let cr = build_worker_cr(
                marker_pod,
                marker_uid,
                std::slice::from_ref(&ep),
                None,
                rv,
                None,
            );
            (ep, cr)
        };

        let slice = |ready: bool| {
            test_slice(
                "slice-a",
                &[
                    (TEST_POD_NAME, TEST_POD_UID, Some(ready), Some(false)),
                    (marker_pod, marker_uid, Some(true), Some(false)),
                ],
            )
        };
        let cr_rv1 = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            std::slice::from_ref(&ep1),
            Some(&card_100),
            "1",
            Some("w-1"),
        );
        let cr_rv2 = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            &[ep1.clone(), ep2.clone()],
            Some(&card_100),
            "2",
            Some("w-2"),
        );
        let cr_rv3 = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            &[ep1.clone(), ep2.clone(), ep3.clone()],
            Some(&card_98),
            "3",
            Some("w-3"),
        );
        let cr_rv4 = build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            std::slice::from_ref(&ep1),
            Some(&card_98),
            "4",
            Some("w-4"),
        );

        let (slice_reader, mut slice_writer) = reflector::store();
        slice_writer.apply_watcher_event(&watcher::Event::Apply(slice(true)));
        let (cr_reader, mut cr_writer) = reflector::store();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(cr_rv1));

        let harness = TestDaemonHarness::start(&target);
        harness
            .readiness_tx
            .send(endpoint_slice_event(watcher::Event::InitDone, &slice_reader).unwrap())
            .await
            .unwrap();
        harness
            .cr_tx
            .send(cr_event(watcher::Event::InitDone, &cr_reader).unwrap())
            .await
            .unwrap();

        let mut model_watch = harness
            .client
            .list_and_watch(DiscoveryQuery::AllModels, None)
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(card_100.clone())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![card_100.clone()])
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

        // Capture a relist InitDone snapshot at rv1=100, then advance the reflector store
        // to rv2=100 (+ep2) and rv3=98 (+ep3) before the daemon processes the queued Rebuild.
        let rebuild_at_rv1 = cr_event(watcher::Event::InitDone, &cr_reader).unwrap();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(cr_rv2.clone()));
        cr_writer.apply_watcher_event(&watcher::Event::Apply(cr_rv3.clone()));

        // Send only rebuild_at_rv1 followed by a FIFO barrier: Rebuild must NOT read ahead
        // from cr_reader (which already holds rv3 with ep2/ep3 and card 98).
        let (marker_ep_1, marker_cr_1) = build_marker("barrier-1", "1");
        harness.cr_tx.send(rebuild_at_rv1).await.unwrap();
        harness
            .cr_tx
            .send(CrEvent::Apply(marker_cr_1))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(marker_ep_1)
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_100.clone()]
        );

        // Now deliver the queued Apply(rv2, 100) and Apply(rv3, 98) while ready: ep2 and ep3
        // appear in order, while card 98 is rejected and list_state keeps card 100.
        harness.cr_tx.send(CrEvent::Apply(cr_rv2)).await.unwrap();
        harness.cr_tx.send(CrEvent::Apply(cr_rv3)).await.unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(ep2.clone())
        );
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
            vec![card_100.clone()]
        );

        // Flip ready -> starting and replay a Rebuild captured at rv3=98: card 98 must not leak.
        let not_ready =
            endpoint_slice_event(watcher::Event::Apply(slice(false)), &slice_reader).unwrap();
        harness.readiness_tx.send(not_ready).await.unwrap();
        let mut removed_eps = HashSet::new();
        for _ in 0..3 {
            let DiscoveryEvent::Removed(id) = contract::next(&mut endpoint_watch).await else {
                panic!("expected endpoint removal on ready -> starting");
            };
            removed_eps.insert(id);
        }
        assert_eq!(removed_eps, HashSet::from([ep1.id(), ep2.id(), ep3.id()]));

        let rebuild_at_rv3 = cr_event(watcher::Event::InitDone, &cr_reader).unwrap();
        let (marker_ep_2, marker_cr_2) = build_marker("barrier-2", "2");
        harness.cr_tx.send(rebuild_at_rv3).await.unwrap();
        harness
            .cr_tx
            .send(CrEvent::Apply(marker_cr_2))
            .await
            .unwrap();
        let mut barrier_events = Vec::new();
        while !barrier_events.contains(&DiscoveryEvent::Added(marker_ep_2.clone())) {
            barrier_events.push(contract::next(&mut endpoint_watch).await);
        }
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_100.clone()]
        );

        // A genuinely new worker CR write (rv4/w-4=98) while starting replaces 100.
        harness.cr_tx.send(CrEvent::Apply(cr_rv4)).await.unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Removed(card_100.id())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(card_98.clone())
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_98]
        );

        harness.stop().await;
    }

    #[tokio::test]
    async fn readiness_rebuild_uses_init_done_snapshot_without_reading_ahead() {
        use super::super::utils::{KubeDiscoveryTarget, test_slice};
        use crate::discovery::{Discovery, DiscoveryQuery, startup_contract as contract};

        // Part A: EndpointSlice (pod mode) InitDone snapshot must not read ahead to a later
        // ready -> starting transition, which would otherwise drop endpoints prematurely and
        // let an intervening CR mutation bypass the ready-worker immutability check.
        let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let ep1 = test_endpoint(target.instance_id(), "ep1");
        let ep2 = test_endpoint(target.instance_id(), "ep2");
        let card_100 = test_model_card(target.instance_id(), 100);
        let card_98 = test_model_card(target.instance_id(), 98);

        let barrier_pod = "worker-barrier";
        let barrier_uid = "pod-uid-barrier";
        let barrier_target = KubeDiscoveryTarget::Pod(barrier_pod.to_string());
        let barrier_ep = test_endpoint(barrier_target.instance_id(), "barrier");
        let barrier_cr = build_worker_cr(
            barrier_pod,
            barrier_uid,
            std::slice::from_ref(&barrier_ep),
            None,
            "1",
            None,
        );

        let slice = |ready: bool| {
            test_slice(
                "slice-a",
                &[(TEST_POD_NAME, TEST_POD_UID, Some(ready), Some(false))],
            )
        };
        let barrier_slice = test_slice(
            "slice-barrier",
            &[(barrier_pod, barrier_uid, Some(true), Some(false))],
        );

        let (slice_reader, mut slice_writer) = reflector::store();
        slice_writer.apply_watcher_event(&watcher::Event::Apply(slice(true)));
        let (cr_reader, mut cr_writer) = reflector::store();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(build_worker_cr(
            TEST_POD_NAME,
            TEST_POD_UID,
            std::slice::from_ref(&ep1),
            Some(&card_100),
            "1",
            Some("w-1"),
        )));
        cr_writer.apply_watcher_event(&watcher::Event::Apply(barrier_cr));

        let harness = TestDaemonHarness::start(&target);
        harness
            .readiness_tx
            .send(endpoint_slice_event(watcher::Event::InitDone, &slice_reader).unwrap())
            .await
            .unwrap();
        harness
            .cr_tx
            .send(cr_event(watcher::Event::InitDone, &cr_reader).unwrap())
            .await
            .unwrap();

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

        // Capture a relist InitDone readiness snapshot while worker-a is ready, then mutate
        // the live EndpointSlice store to not-ready before the daemon dequeues that Rebuild.
        let rebuild_while_ready =
            endpoint_slice_event(watcher::Event::InitDone, &slice_reader).unwrap();
        slice_writer.apply_watcher_event(&watcher::Event::Apply(slice(false)));

        // Deliver the queued Rebuild followed by a FIFO barrier slice on readiness_tx.
        // Rebuild must use its InitDone snapshot (keeping ep1 ready, not reading ahead).
        harness
            .readiness_tx
            .send(rebuild_while_ready)
            .await
            .unwrap();
        harness
            .readiness_tx
            .send(
                endpoint_slice_event(watcher::Event::Apply(barrier_slice), &slice_reader).unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(barrier_ep)
        );

        // An intervening CR mutation (100 -> 98 + ep2) arrives before the FIFO not-ready Apply:
        // because worker-a is still ready, 98 must be rejected while ep2 is added.
        harness
            .cr_tx
            .send(CrEvent::Apply(build_worker_cr(
                TEST_POD_NAME,
                TEST_POD_UID,
                &[ep1.clone(), ep2.clone()],
                Some(&card_98),
                "2",
                Some("w-2"),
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
            vec![card_100.clone()]
        );

        // Only when the FIFO not-ready Apply is delivered are ep1/ep2 removed, and 100 stays.
        harness
            .readiness_tx
            .send(endpoint_slice_event(watcher::Event::Apply(slice(false)), &slice_reader).unwrap())
            .await
            .unwrap();
        let mut removed = HashSet::new();
        for _ in 0..2 {
            let DiscoveryEvent::Removed(id) = contract::next(&mut endpoint_watch).await else {
                panic!("expected endpoint removal on FIFO ready -> starting Apply");
            };
            removed.insert(id);
        }
        assert_eq!(removed, HashSet::from([ep1.id(), ep2.id()]));
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_100]
        );

        harness.stop().await;

        // Part B: Pod (container mode) InitDone snapshot also captures point-in-time state
        // without reading ahead when the live Pod reflector store mutates to not-ready.
        let pod = |ready: bool| Pod {
            metadata: ObjectMeta {
                name: Some(TEST_POD_NAME.to_string()),
                uid: Some(TEST_POD_UID.to_string()),
                ..Default::default()
            },
            status: Some(PodStatus {
                container_statuses: Some(vec![ContainerStatus {
                    name: "main".to_string(),
                    ready,
                    ..Default::default()
                }]),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (pod_reader, mut pod_writer) = reflector::store();
        pod_writer.apply_watcher_event(&watcher::Event::Apply(pod(true)));
        let pod_rebuild_while_ready = pod_event(watcher::Event::InitDone, &pod_reader).unwrap();
        pod_writer.apply_watcher_event(&watcher::Event::Apply(pod(false)));

        let ReadinessEvent::Rebuild(index) = pod_rebuild_while_ready else {
            panic!("expected Pod Rebuild snapshot");
        };
        assert_eq!(
            index.resolved(TEST_POD_NAME),
            Some(ReadinessEntry::ready(
                target.instance_id(),
                TEST_POD_UID.to_string()
            ))
        );
        assert_eq!(rebuild_pod_index(&pod_reader).resolved(TEST_POD_NAME), None);
    }

    #[rstest::rstest]
    #[case::null_spec(serde_json::Value::Null)]
    #[case::malformed_spec(serde_json::json!({"endpoints": "not-an-object"}))]
    #[tokio::test]
    async fn unstamped_cr_restoration_after_invalid_spec_replaces_card_while_starting(
        #[case] invalid_spec_data: serde_json::Value,
    ) {
        use super::super::utils::{KubeDiscoveryTarget, test_slice};
        use crate::discovery::{Discovery, DiscoveryQuery, startup_contract as contract};

        let target = KubeDiscoveryTarget::Pod(TEST_POD_NAME.to_string());
        let ep1 = test_endpoint(target.instance_id(), "ep1");
        let ep2 = test_endpoint(target.instance_id(), "ep2");
        let card_100 = test_model_card(target.instance_id(), 100);
        let card_98 = test_model_card(target.instance_id(), 98);

        let marker_pod = "worker-marker";
        let marker_uid = "pod-uid-marker";
        let marker_target = KubeDiscoveryTarget::Pod(marker_pod.to_string());
        let build_marker = |name: &str, rv: &str| {
            let ep = test_endpoint(marker_target.instance_id(), name);
            let cr = build_worker_cr(
                marker_pod,
                marker_uid,
                std::slice::from_ref(&ep),
                None,
                rv,
                None,
            );
            (ep, cr)
        };
        let build_unstamped = |endpoints: &[DiscoveryInstance],
                               card: &DiscoveryInstance,
                               rv: &str,
                               generation: i64| {
            let mut cr =
                build_worker_cr(TEST_POD_NAME, TEST_POD_UID, endpoints, Some(card), rv, None);
            cr.metadata.generation = Some(generation);
            cr
        };

        let slice = |ready: bool| {
            test_slice(
                "slice-a",
                &[
                    (TEST_POD_NAME, TEST_POD_UID, Some(ready), Some(false)),
                    (marker_pod, marker_uid, Some(true), Some(false)),
                ],
            )
        };
        let (slice_reader, mut slice_writer) = reflector::store();
        slice_writer.apply_watcher_event(&watcher::Event::Apply(slice(true)));
        let (cr_reader, mut cr_writer) = reflector::store();
        cr_writer.apply_watcher_event(&watcher::Event::Apply(build_unstamped(
            std::slice::from_ref(&ep1),
            &card_100,
            "1",
            1,
        )));

        let harness = TestDaemonHarness::start(&target);
        harness
            .readiness_tx
            .send(endpoint_slice_event(watcher::Event::InitDone, &slice_reader).unwrap())
            .await
            .unwrap();
        harness
            .cr_tx
            .send(cr_event(watcher::Event::InitDone, &cr_reader).unwrap())
            .await
            .unwrap();

        let mut model_watch = harness
            .client
            .list_and_watch(DiscoveryQuery::AllModels, None)
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(card_100.clone())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Resync(vec![card_100.clone()])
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

        // Reject unstamped immutable mutation 100 -> 98 at generation 2 while ready.
        let rejected_cr = build_unstamped(&[ep1.clone(), ep2.clone()], &card_98, "2", 2);
        harness
            .cr_tx
            .send(CrEvent::Apply(rejected_cr.clone()))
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
            vec![card_100.clone()]
        );

        // Flip ready -> starting: accepted card 100 stays.
        harness
            .readiness_tx
            .send(endpoint_slice_event(watcher::Event::Apply(slice(false)), &slice_reader).unwrap())
            .await
            .unwrap();
        let mut removed = HashSet::new();
        for _ in 0..2 {
            let DiscoveryEvent::Removed(id) = contract::next(&mut endpoint_watch).await else {
                panic!("expected endpoint removal on ready -> starting");
            };
            removed.insert(id);
        }
        assert_eq!(removed, HashSet::from([ep1.id(), ep2.id()]));

        // Annotation-only update at unchanged generation 2 must NOT republish 98.
        let mut annotation_only = build_unstamped(&[ep1.clone(), ep2.clone()], &card_98, "3", 2);
        annotation_only
            .metadata
            .annotations
            .get_or_insert_default()
            .insert("example.com/unrelated".into(), "true".into());
        let (marker_ep_1, marker_cr_1) = build_marker("barrier-1", "1");
        harness
            .cr_tx
            .send(CrEvent::Apply(annotation_only))
            .await
            .unwrap();
        harness
            .cr_tx
            .send(CrEvent::Apply(marker_cr_1))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut endpoint_watch).await,
            DiscoveryEvent::Added(marker_ep_1)
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_100.clone()]
        );

        // CR passes through null or malformed spec.data (generation 3): valid_cr_cache reuses
        // the last valid parsed payload (rv=3/gen=2), so card 100 still stays accepted.
        let mut invalid_cr = rejected_cr;
        invalid_cr.metadata.resource_version = Some("4".to_string());
        invalid_cr.metadata.generation = Some(3);
        invalid_cr.spec.data = invalid_spec_data;
        let (marker_ep_2, marker_cr_2) = build_marker("barrier-2", "2");
        harness
            .cr_tx
            .send(CrEvent::Apply(invalid_cr))
            .await
            .unwrap();
        harness
            .cr_tx
            .send(CrEvent::Apply(marker_cr_2))
            .await
            .unwrap();
        let mut barrier_events = Vec::new();
        while !barrier_events.contains(&DiscoveryEvent::Added(marker_ep_2.clone())) {
            barrier_events.push(contract::next(&mut endpoint_watch).await);
        }
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_100.clone()]
        );

        // Unstamped writer restores valid 98 spec at generation 4 while starting: genuine
        // spec change advances generation (2 -> 4) and must replace 100 with 98.
        let restored_cr = build_unstamped(&[ep1, ep2], &card_98, "5", 4);
        harness
            .cr_tx
            .send(CrEvent::Apply(restored_cr))
            .await
            .unwrap();
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Removed(card_100.id())
        );
        assert_eq!(
            contract::next(&mut model_watch).await,
            DiscoveryEvent::Added(card_98.clone())
        );
        assert_eq!(
            harness
                .client
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap(),
            vec![card_98]
        );

        harness.stop().await;
    }

    fn make_cached(uid: &str) -> CachedCrMetadata {
        CachedCrMetadata {
            metadata: Arc::new(DiscoveryMetadata::new()),
            uid: Some(uid.to_string()),
            owner_pod_uid: Some(TEST_POD_UID.to_string()),
            resource_version: None,
            generation: None,
            write_id: None,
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
            generation: None,
            write_id: None,
        }
    }

    fn readiness(entries: &[(&str, u64)]) -> HashMap<String, (u64, String)> {
        entries
            .iter()
            .map(|(k, id)| (k.to_string(), (*id, TEST_POD_UID.to_string())))
            .collect()
    }

    #[test]
    fn join_table_detects_cr_recreated_with_same_generation() {
        let mut table = JoinTable::new();

        table.apply_readiness_scan(readiness(&[("worker-a", 1u64)]));

        table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-1"),
        )]));
        assert!(table.known.contains_key(&1u64));

        table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-2"),
        )]));
        assert_eq!(table.cr_uid("worker-a"), Some("uid-2"));
    }

    #[test]
    fn join_table_removes_immediately_when_pod_not_ready() {
        let mut table = JoinTable::new();

        table.apply_readiness_scan(readiness(&[("worker-a", 1u64)]));
        table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-1"),
        )]));
        assert!(table.known.contains_key(&1u64));

        let events = table.apply_readiness_scan(HashMap::new());
        assert!(!table.known.contains_key(&1u64));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, DiscoveryEvent::Removed(_)))
        );
    }

    #[test]
    fn join_table_adds_when_cr_arrives_after_pod_ready() {
        let mut table = JoinTable::new();

        let events = table.apply_readiness_scan(readiness(&[("worker-a", 1u64)]));
        assert!(events.is_empty(), "no CR yet, should have no events");
        assert!(!table.known.contains_key(&1u64));

        let events = table.apply_cr_scan(HashMap::from([(
            "worker-a".to_string(),
            make_cached_with_endpoint("uid-1"),
        )]));
        assert!(!events.is_empty());
        assert!(table.known.contains_key(&1u64));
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
        let (slice_reader, _slice_writer) = reflector::store();
        let (pod_reader, _pod_writer) = reflector::store();
        assert!(endpoint_slice_event(watcher::Event::Init, &slice_reader).is_none());
        assert!(pod_event(watcher::Event::Init, &pod_reader).is_none());

        let slice = EndpointSlice {
            metadata: Default::default(),
            address_type: "IPv4".to_string(),
            endpoints: Vec::new(),
            ports: None,
        };
        assert!(endpoint_slice_event(watcher::Event::InitApply(slice), &slice_reader).is_none());
        assert_eq!(
            endpoint_slice_event(watcher::Event::InitDone, &slice_reader),
            Some(ReadinessEvent::Rebuild(ReadinessIndex::default()))
        );
        assert_eq!(
            pod_event(watcher::Event::InitDone, &pod_reader),
            Some(ReadinessEvent::Rebuild(ReadinessIndex::default()))
        );
        let (cr_reader, _cr_writer) = reflector::store();
        assert!(matches!(
            cr_event(watcher::Event::InitDone, &cr_reader),
            Some(CrEvent::Rebuild(_))
        ));
    }

    #[test]
    fn join_requires_matching_pod_uid() {
        // Pod U2 arrives while old CR still has owner=U1 — must not join.
        let mut table = JoinTable::new();

        let new_left: HashMap<String, (u64, String)> =
            HashMap::from([("worker-0".to_string(), (1u64, "pod-uid-U2".to_string()))]);
        table.apply_readiness_scan(new_left);

        let mut cr = make_cached_with_endpoint("cr-uid-1");
        cr.owner_pod_uid = Some("pod-uid-U1".to_string()); // old owner
        let events = table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr)]));

        assert!(
            events.is_empty(),
            "stale CR owner must not join new pod incarnation"
        );
        assert!(!table.known.contains_key(&1u64));
    }

    #[test]
    fn join_succeeds_when_pod_uid_matches_cr_owner() {
        let mut table = JoinTable::new();

        let new_left: HashMap<String, (u64, String)> =
            HashMap::from([("worker-0".to_string(), (1u64, "pod-uid-U1".to_string()))]);
        table.apply_readiness_scan(new_left);

        let mut cr = make_cached_with_endpoint("cr-uid-1");
        cr.owner_pod_uid = Some("pod-uid-U1".to_string());
        let events = table.apply_cr_scan(HashMap::from([("worker-0".to_string(), cr)]));

        assert!(
            !events.is_empty(),
            "matching UIDs must produce Added events"
        );
        assert!(table.known.contains_key(&1u64));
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
