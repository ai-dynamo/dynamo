// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    panic::AssertUnwindSafe,
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use dynamo_runtime::{
    discovery::{
        DiscoveryEvent, DiscoveryInstance, DiscoveryInstanceId, DiscoveryQuery, DiscoveryStream,
        ModelCardInstanceId,
    },
    protocols::EndpointId,
};
use futures::{FutureExt, StreamExt};
use tokio::{sync::watch, task::JoinSet, time::Instant};
use tokio_util::sync::CancellationToken;

use dynamo_frontend_protocols::worker::preprocessor::REQUIRES_ENCODER_RESULT;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_runtime::namespace::NamespaceFilter;

use super::worker_inventory::{WorkerGroupObservation, WorkerGroupState};

const DEFAULT_MAX_CONCURRENT_BUILDS: usize = 8;
const RECONCILIATION_INTERVAL: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub(crate) struct GroupKey {
    pub(crate) model_name: String,
    pub(crate) worker_set_key: String,
}

impl GroupKey {
    pub(crate) fn id(&self) -> String {
        serde_json::to_string(&(&self.model_name, &self.worker_set_key))
            .expect("serializing discovery group keys cannot fail")
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DesiredInstance {
    pub(crate) key: String,
    pub(crate) mcid: ModelCardInstanceId,
    pub(crate) endpoint_id: EndpointId,
    pub(crate) card: ModelDeploymentCard,
    pub(crate) group_key: GroupKey,
    pub(crate) mdc_checksum: String,
    pub(crate) projection_fingerprint: String,
    /// Digest of this worker's Qwen video prompt-expansion contract.
    pub(crate) video_contract: Option<String>,
    /// The worker advertised a complete input-modality list without images.
    pub(crate) excludes_images: bool,
}

impl DesiredInstance {
    fn materializes_worker_set(&self) -> bool {
        self.mcid.model_suffix.is_none()
    }
}

/// Returns the cohort's shared contract, if every member publishes one.
///
/// A WorkerSet has one video-routing processor, so exact video routing is
/// enabled only when all members agree.
fn cohort_video_contract(members: &[DesiredInstance]) -> Option<String> {
    let mut members = members.iter();
    let agreed = members.next()?.video_contract.clone()?;
    members
        .all(|member| member.video_contract.as_deref() == Some(agreed.as_str()))
        .then_some(agreed)
}

fn cohort_video_sampling(members: &[DesiredInstance]) -> Option<String> {
    cohort_video_sampling_defaults(members)
        .as_ref()
        .map(crate::watcher::video_sampling_defaults_digest)
}

fn cohort_video_sampling_defaults(members: &[DesiredInstance]) -> Option<serde_json::Value> {
    let mut members = members.iter();
    let mut defaults = crate::watcher::video_sampling_defaults(&members.next()?.card)?
        .as_object()?
        .clone();
    for member in members {
        let options = crate::watcher::video_sampling_defaults(&member.card);
        let options = options.as_ref().and_then(serde_json::Value::as_object);
        defaults.retain(|key, value| options.and_then(|options| options.get(key)) == Some(&*value));
    }
    (!defaults.is_empty()).then_some(serde_json::Value::Object(defaults))
}

/// Strictest handoff requirement among a pipeline's admitted consumers.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum EncoderPolicy {
    #[default]
    InlineAllowed,
    EncoderRequired,
}

impl EncoderPolicy {
    pub(crate) fn from_card(card: &ModelDeploymentCard) -> Self {
        if matches!(
            card.runtime_config
                .runtime_data
                .get(REQUIRES_ENCODER_RESULT),
            Some(serde_json::Value::Bool(true))
        ) {
            Self::EncoderRequired
        } else {
            Self::InlineAllowed
        }
    }

    pub(crate) fn project(self, card: &mut ModelDeploymentCard) {
        card.runtime_config.runtime_data.insert(
            REQUIRES_ENCODER_RESULT.into(),
            (self == Self::EncoderRequired).into(),
        );
    }
}

fn cohort_encoder_policy(members: &[DesiredInstance]) -> EncoderPolicy {
    members
        .iter()
        .map(|member| EncoderPolicy::from_card(&member.card))
        .max()
        .unwrap_or_default()
}

/// Images are omitted only when every member excludes them; other modalities
/// need not agree.
fn cohort_excludes_images(members: &[DesiredInstance]) -> bool {
    !members.is_empty() && members.iter().all(|member| member.excludes_images)
}

/// Active cohort contracts change materialization, not worker compatibility.
fn cohort_fingerprint(
    mdc_checksum: &str,
    video_contract: Option<&str>,
    excludes_images: bool,
) -> String {
    let mut fingerprint = mdc_checksum.to_string();
    if let Some(contract) = video_contract {
        fingerprint.push_str("\0video_contract\0");
        fingerprint.push_str(contract);
    }
    if excludes_images {
        fingerprint.push_str(EXCLUDES_IMAGES_FINGERPRINT);
    }
    fingerprint
}

const EXCLUDES_IMAGES_FINGERPRINT: &str = "\0excludes_images";
const VIDEO_SAMPLING_FINGERPRINT: &str = "\0video_sampling\0";

fn materialization_fingerprint(
    mdc_checksum: &str,
    video_contract: Option<&str>,
    video_sampling: Option<&str>,
    excludes_images: bool,
) -> String {
    let mut fingerprint = cohort_fingerprint(mdc_checksum, video_contract, excludes_images);
    if let Some(sampling) = video_sampling {
        fingerprint.push_str(VIDEO_SAMPLING_FINGERPRINT);
        fingerprint.push_str(sampling);
    }
    fingerprint
}

fn sampling_fingerprint(fingerprint: &str) -> Option<&str> {
    fingerprint
        .split_once(VIDEO_SAMPLING_FINGERPRINT)
        .map(|(_, sampling)| sampling)
}

fn fingerprint_parts(fingerprint: &str) -> (&str, Option<&str>, bool) {
    let fingerprint = fingerprint
        .split_once(VIDEO_SAMPLING_FINGERPRINT)
        .map_or(fingerprint, |(base, _)| base);
    let (base, excludes_images) = match fingerprint.strip_suffix(EXCLUDES_IMAGES_FINGERPRINT) {
        Some(base) => (base, true),
        None => (fingerprint, false),
    };
    match base.split_once("\0video_contract\0") {
        Some((mdc_checksum, contract)) => (mdc_checksum, Some(contract), excludes_images),
        None => (base, None, excludes_images),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GroupSpec {
    pub(crate) key: GroupKey,
    pub(crate) mdc_checksum: String,
    pub(crate) fingerprint: String,
    pub(crate) generation: u64,
    pub(crate) representative: DesiredInstance,
    /// Contract shared by the cohort, if any.
    pub(crate) video_contract: Option<String>,
    pub(crate) video_sampling: Option<serde_json::Value>,
    pub(crate) encoder_policy: EncoderPolicy,
    /// Every cohort member excludes images.
    pub(crate) excludes_images: bool,
}

#[async_trait]
pub(crate) trait ControllerHost: Send + Sync + 'static {
    type Prepared: Send + 'static;

    fn normalize(
        &self,
        instance: DiscoveryInstance,
        namespace_filter: &NamespaceFilter,
    ) -> anyhow::Result<Option<DesiredInstance>>;

    async fn prepare(
        &self,
        spec: GroupSpec,
        admitted_ids: watch::Receiver<Vec<u64>>,
        cancellation: CancellationToken,
    ) -> anyhow::Result<Self::Prepared>;

    fn commit_group(
        &self,
        spec: &GroupSpec,
        prepared: Self::Prepared,
        members: &[DesiredInstance],
        adapters: &[DesiredInstance],
    ) -> anyhow::Result<()>;

    fn replace_group(
        &self,
        key: &GroupKey,
        members: &[DesiredInstance],
        adapters: &[DesiredInstance],
    ) -> anyhow::Result<()>;

    fn replace_prepared_group(
        &self,
        spec: &GroupSpec,
        prepared: Self::Prepared,
        members: &[DesiredInstance],
        adapters: &[DesiredInstance],
    ) -> anyhow::Result<()>;

    fn remove_group(&self, key: &GroupKey);

    fn publish_group_observation(
        &self,
        _key: &GroupKey,
        _observation: Option<WorkerGroupObservation>,
    ) {
    }

    fn discard_prepared(&self, prepared: Self::Prepared);

    /// Lists the model cards for a reconciliation snapshot. `query` is the namespace filter's
    /// [`NamespaceFilter::model_query`], so an exact filter lists only its namespace.
    async fn list_instances(&self, query: DiscoveryQuery)
    -> anyhow::Result<Vec<DiscoveryInstance>>;
}

#[derive(Clone)]
enum GroupStatus {
    Idle,
    Queued {
        mdc_checksum: String,
        committed_members: Option<BTreeSet<String>>,
    },
    Building {
        mdc_checksum: String,
        generation: u64,
        cancellation: CancellationToken,
        committed_members: Option<BTreeSet<String>>,
    },
    Ready {
        mdc_checksum: String,
        committed_members: BTreeSet<String>,
    },
    Retrying {
        mdc_checksum: String,
        deadline: Instant,
        committed_members: Option<BTreeSet<String>>,
    },
    Blocked {
        mdc_checksum: String,
        deadline: Instant,
        committed_members: Option<BTreeSet<String>>,
    },
    BlockedReady {
        mdc_checksum: String,
        committed_members: BTreeSet<String>,
        deadline: Instant,
    },
}

/// The committed pipeline that keeps serving while its replacement is prepared.
/// Retired once the replacement commits or the commit is withdrawn.
struct RetainedPipeline {
    admission_tx: watch::Sender<Vec<u64>>,
    /// Contract this pipeline expands video prompts with. Held here because the
    /// group's status carries the *replacement's* fingerprint while a rebuild is
    /// pending, so it is the only record of what the retained workers must publish.
    /// `None` means it was built without exact video routing.
    contract: Option<String>,
    /// Sampling-only rebuilds keep replacements under the unchanged prompt contract.
    allow_compatible_new_members: bool,
    encoder_policy: EncoderPolicy,
    /// Whether the retained pipeline was built to omit images.
    excludes_images: bool,
}

struct DesiredGroup {
    retry_attempt: u32,
    cohorts: HashMap<String, BTreeSet<String>>,
    cohort_order: VecDeque<String>,
    reported_rejections: HashSet<String>,
    admission_tx: watch::Sender<Vec<u64>>,
    retained: Option<RetainedPipeline>,
    committed_adapters: Vec<DesiredInstance>,
    /// Encoder policy of the current status; a retained pipeline owns its prior policy.
    encoder_policy: EncoderPolicy,
    status: GroupStatus,
}

impl DesiredGroup {
    fn new() -> Self {
        let (admission_tx, _) = watch::channel(Vec::new());
        Self {
            retry_attempt: 0,
            cohorts: HashMap::new(),
            cohort_order: VecDeque::new(),
            reported_rejections: HashSet::new(),
            admission_tx,
            retained: None,
            committed_adapters: Vec::new(),
            encoder_policy: EncoderPolicy::default(),
            status: GroupStatus::Idle,
        }
    }

    fn insert(&mut self, instance: &DesiredInstance) {
        if !self.cohorts.contains_key(&instance.mdc_checksum) {
            self.cohort_order.push_back(instance.mdc_checksum.clone());
        }
        self.cohorts
            .entry(instance.mdc_checksum.clone())
            .or_default()
            .insert(instance.key.clone());
    }

    fn remove(&mut self, instance: &DesiredInstance) {
        let Some(cohort) = self.cohorts.get_mut(&instance.mdc_checksum) else {
            return;
        };
        cohort.remove(&instance.key);
        if cohort.is_empty() {
            self.cohorts.remove(&instance.mdc_checksum);
            self.cohort_order
                .retain(|checksum| checksum != &instance.mdc_checksum);
            self.reported_rejections.remove(&instance.mdc_checksum);
        }
    }

    fn selected_checksum(&self) -> Option<&str> {
        self.cohort_order.front().map(String::as_str)
    }

    fn report_rejections(&mut self, key: &GroupKey) {
        let Some(incumbent) = self.cohort_order.front() else {
            return;
        };
        for checksum in self.cohort_order.iter().skip(1) {
            if !self.reported_rejections.insert(checksum.clone()) {
                continue;
            }
            tracing::error!(
                model = %key.model_name,
                worker_set = %key.worker_set_key,
                incumbent_checksum = %incumbent,
                rejected_checksum = %checksum,
                instance = ?self.cohorts.get(checksum).and_then(|members| members.first()),
                "Rejected incompatible workers; the first accepted configuration retains the WorkerSet"
            );
        }
    }
}

enum BuildOutcome<P> {
    Prepared(P),
    Failed(anyhow::Error),
    Cancelled,
}

struct BuildResult<P> {
    spec: GroupSpec,
    outcome: BuildOutcome<P>,
}

struct ReconciliationResult {
    revision: u64,
    instances: anyhow::Result<Vec<DiscoveryInstance>>,
}

pub(crate) struct ModelDiscoveryController<H: ControllerHost> {
    host: Arc<H>,
    desired: HashMap<String, DesiredInstance>,
    groups: HashMap<GroupKey, DesiredGroup>,
    revision: u64,
    instance_revisions: HashMap<String, u64>,
    /// The revision at the last `DiscoveryEvent::Resync`. A periodic list that started before
    /// it can carry an instance the resync removed, so its result is discarded.
    resync_revision: u64,
    builds: JoinSet<BuildResult<H::Prepared>>,
    reconciliations: JoinSet<ReconciliationResult>,
    active_builds: usize,
    max_concurrent_builds: usize,
    next_build_generation: u64,
}

impl<H: ControllerHost> ModelDiscoveryController<H> {
    pub(crate) fn new(host: Arc<H>) -> Self {
        Self::with_max_concurrent_builds(host, DEFAULT_MAX_CONCURRENT_BUILDS)
    }

    fn with_max_concurrent_builds(host: Arc<H>, max_concurrent_builds: usize) -> Self {
        Self {
            host,
            desired: HashMap::new(),
            groups: HashMap::new(),
            revision: 0,
            instance_revisions: HashMap::new(),
            resync_revision: 0,
            builds: JoinSet::new(),
            reconciliations: JoinSet::new(),
            active_builds: 0,
            max_concurrent_builds: max_concurrent_builds.max(1),
            next_build_generation: 1,
        }
    }

    pub(crate) async fn run(
        mut self,
        mut discovery_stream: DiscoveryStream,
        namespace_filter: NamespaceFilter,
    ) {
        let mut reconciliation_interval = tokio::time::interval_at(
            Instant::now() + RECONCILIATION_INTERVAL,
            RECONCILIATION_INTERVAL,
        );
        reconciliation_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            self.start_queued_builds();
            let retry_deadline = self.next_retry_deadline();

            tokio::select! {
                event = discovery_stream.next() => {
                    let Some(event) = event else {
                        tracing::warn!(
                            "Model discovery stream ended; retaining committed serving state"
                        );
                        break;
                    };
                    match event {
                        Ok(event) => self.apply_event(event, &namespace_filter),
                        Err(error) => tracing::error!(%error, "Error in model discovery stream"),
                    }
                }
                result = self.builds.join_next(), if !self.builds.is_empty() => {
                    self.active_builds = self.active_builds.saturating_sub(1);
                    match result {
                        Some(Ok(result)) => self.apply_build_result(result),
                        Some(Err(error)) => tracing::error!(%error, "Model materialization task failed"),
                        None => {}
                    }
                }
                _ = reconciliation_interval.tick(), if self.reconciliations.is_empty() => {
                    self.start_reconciliation(namespace_filter.model_query());
                }
                result = self.reconciliations.join_next(), if !self.reconciliations.is_empty() => {
                    match result {
                        Some(Ok(result)) => self.apply_reconciliation(result, &namespace_filter),
                        Some(Err(error)) => tracing::error!(%error, "Model reconciliation task failed"),
                        None => {}
                    }
                }
                _ = wait_for_deadline(retry_deadline), if retry_deadline.is_some() => {
                    self.release_due_retries();
                }
            }
        }

        self.shutdown_builds().await;
    }

    fn apply_event(&mut self, event: DiscoveryEvent, namespace_filter: &NamespaceFilter) {
        match event {
            DiscoveryEvent::Added(instance) => {
                match self.host.normalize(instance, namespace_filter) {
                    Ok(Some(instance)) => self.apply_added(instance),
                    Ok(None) => false,
                    Err(error) => {
                        tracing::error!(
                            error = format!("{error:#}"),
                            "Rejected model discovery update; preserving last valid desired state"
                        );
                        false
                    }
                }
            }
            DiscoveryEvent::ModelTaintsUpdated(update) => {
                tracing::debug!(
                    instance_id = update.id.instance_id,
                    "Ignoring model taint update in structural model discovery"
                );
                false
            }
            DiscoveryEvent::Removed(DiscoveryInstanceId::Model(mcid)) => {
                self.apply_removed(&mcid.to_path())
            }
            DiscoveryEvent::Removed(_) => {
                tracing::error!("Unexpected non-model removal in model discovery stream");
                false
            }
            DiscoveryEvent::Resync(instances) => {
                // A resync supersedes every list that started before it, including one that
                // started at the current revision: the events it missed never reached the
                // controller, so nothing advanced the revision on their behalf.
                self.revision = self.revision.wrapping_add(1);
                self.resync_revision = self.revision;
                self.apply_reconciliation(
                    ReconciliationResult {
                        revision: self.revision,
                        instances: Ok(instances),
                    },
                    namespace_filter,
                );
                false
            }
        };
    }

    /// Reconcile registrations without changing an existing worker incarnation.
    /// Capability-only updates still refresh the incumbent cohort.
    fn apply_added(&mut self, instance: DesiredInstance) -> bool {
        if let Some(existing) = self.desired.get(&instance.key) {
            if existing.mdc_checksum == instance.mdc_checksum
                && existing.projection_fingerprint == instance.projection_fingerprint
                && existing.video_contract == instance.video_contract
                && crate::watcher::video_sampling_digest(&existing.card)
                    == crate::watcher::video_sampling_digest(&instance.card)
                && EncoderPolicy::from_card(&existing.card)
                    == EncoderPolicy::from_card(&instance.card)
                && existing.excludes_images == instance.excludes_images
                && super::image_edits::advertised_limit(&existing.card)
                    == super::image_edits::advertised_limit(&instance.card)
            {
                // A repeated registration still confirms liveness after an older snapshot.
                self.record_mutation(instance.key.clone());
                return false;
            }
            if existing.materializes_worker_set()
                && (existing.group_key != instance.group_key
                    || existing.mdc_checksum != instance.mdc_checksum)
            {
                tracing::error!(
                    instance = instance.key,
                    existing_group = %existing.group_key.id(),
                    candidate_group = %instance.group_key.id(),
                    "Rejected an in-place materialization change; worker instance paths identify immutable incarnations"
                );
                self.record_mutation(instance.key.clone());
                return false;
            }
        }

        let group_key = instance.group_key.clone();
        let endpoint_id = instance.endpoint_id.clone();
        let instance_id = instance.mcid.instance_id;
        let instance_key = instance.key.clone();
        let materializes_worker_set = instance.materializes_worker_set();
        let mut affects_selected = false;
        if materializes_worker_set {
            let group = self
                .groups
                .entry(group_key.clone())
                .or_insert_with(DesiredGroup::new);
            group.insert(&instance);
            affects_selected = group.selected_checksum() == Some(instance.mdc_checksum.as_str());
            group.report_rejections(&group_key);
        }
        self.desired.insert(instance.key.clone(), instance);
        self.record_mutation(instance_key);

        if materializes_worker_set {
            if affects_selected {
                self.reconcile_group(&group_key, true);
            } else {
                self.publish_group_observation(&group_key);
            }
        } else {
            for key in self.materialization_groups_for(&endpoint_id, instance_id) {
                self.reconcile_group(&key, true);
            }
        }
        true
    }

    fn apply_removed(&mut self, instance_key: &str) -> bool {
        let removed = self.desired.remove(instance_key);
        self.record_mutation(instance_key.to_string());
        let Some(instance) = removed else {
            return false;
        };
        let affected_groups = if instance.materializes_worker_set() {
            self.groups
                .get(&instance.group_key)
                .filter(|group| group.selected_checksum() == Some(instance.mdc_checksum.as_str()))
                .map(|_| vec![instance.group_key.clone()])
                .unwrap_or_default()
        } else {
            self.materialization_groups_for(&instance.endpoint_id, instance.mcid.instance_id)
        };
        if instance.materializes_worker_set()
            && let Some(group) = self.groups.get_mut(&instance.group_key)
        {
            group.remove(&instance);
        }
        for key in &affected_groups {
            self.reconcile_group(key, true);
        }
        if instance.materializes_worker_set() && !affected_groups.contains(&instance.group_key) {
            self.publish_group_observation(&instance.group_key);
        }
        true
    }

    fn publish_group_observation(&self, key: &GroupKey) {
        let observation = self.groups.get(key).and_then(|group| {
            let members = group
                .cohorts
                .values()
                .flatten()
                .filter_map(|key| self.desired.get(key))
                .collect::<Vec<_>>();
            let selected_checksum = group.selected_checksum()?;
            let representative = members
                .iter()
                .find(|member| member.mdc_checksum == selected_checksum)?;
            let checksum_mismatches = members
                .iter()
                .filter(|member| member.mdc_checksum != selected_checksum)
                .map(|member| member.mcid.instance_id)
                .collect();
            // During a replacement, the status carries the retained commit while
            // the successor is queued, building, or retrying. The retained pipeline
            // has its own admission channel, so inspect that channel until the
            // successor takes over.
            let committed_keys = status_committed_members(&group.status);
            let admission = group
                .retained
                .as_ref()
                .map_or(&group.admission_tx, |retained| &retained.admission_tx)
                .borrow();
            let committed = members
                .iter()
                .filter(|member| {
                    committed_keys.is_some_and(|keys| keys.contains(&member.key))
                        && admission.contains(&member.mcid.instance_id)
                })
                .map(|member| member.mcid.instance_id)
                .collect();
            let card = &representative.card;
            Some(WorkerGroupObservation {
                model: key.model_name.clone(),
                endpoint: representative.endpoint_id.clone(),
                model_type: card.model_type,
                worker_type: dynamo_state_sync::load::RouterLoadSource::from_worker_type(
                    card.effective_worker_type(),
                )
                .metric_label(),
                workers: members
                    .iter()
                    .map(|member| (member.mcid.instance_id, member.card.runtime_config.clone()))
                    .collect(),
                committed,
                checksum_mismatches,
                state: match &group.status {
                    GroupStatus::Ready { .. } => WorkerGroupState::Ready,
                    GroupStatus::Retrying { .. } => WorkerGroupState::MaterializationFailed,
                    GroupStatus::Blocked { .. } | GroupStatus::BlockedReady { .. } => {
                        WorkerGroupState::CommitBlocked
                    }
                    _ => WorkerGroupState::Pending,
                },
            })
        });
        self.host.publish_group_observation(key, observation);
    }

    fn reconcile_group(&mut self, key: &GroupKey, desired_changed: bool) {
        self.reconcile_group_inner(key, desired_changed);
        self.publish_group_observation(key);
    }

    fn reconcile_group_inner(&mut self, key: &GroupKey, desired_changed: bool) {
        let Some(mut group) = self.groups.remove(key) else {
            return;
        };
        let old_status = std::mem::replace(&mut group.status, GroupStatus::Idle);

        if group.cohorts.is_empty() {
            group.admission_tx.send_replace(Vec::new());
            if let Some(retained) = group.retained.take() {
                retained.admission_tx.send_replace(Vec::new());
            }
            cancel_build(&old_status);
            if status_has_commit(&old_status) {
                self.host.remove_group(key);
            }
            return;
        }

        let mdc_checksum = group
            .selected_checksum()
            .expect("non-empty group has a cohort")
            .to_string();
        let member_keys = group.cohorts[&mdc_checksum].clone();
        let members = self.members(&member_keys);
        let encoder_policy = cohort_encoder_policy(&members);
        let policy_changed = group.encoder_policy != encoder_policy;
        let video_sampling = cohort_video_sampling(&members);
        let fingerprint = materialization_fingerprint(
            &mdc_checksum,
            cohort_video_contract(&members).as_deref(),
            video_sampling.as_deref(),
            cohort_excludes_images(&members),
        );
        let contract_changed = status_checksum(&old_status)
            .is_some_and(|previous| previous != fingerprint || policy_changed);
        let mut retained_commit = status_committed_members(&old_status).cloned();
        // The contract the currently committed pipeline serves with. While a rebuild
        // is pending, `old_status` names the replacement, so the retained pipeline is
        // the authority on what its own workers must publish.
        let committed_contract = match &group.retained {
            Some(retained) => retained.contract.clone(),
            None => fingerprint_parts(status_checksum(&old_status).unwrap_or_default())
                .1
                .map(str::to_string),
        };
        let committed_policy = match &group.retained {
            Some(retained) => retained.encoder_policy,
            None => group.encoder_policy,
        };
        let committed_excludes_images = match &group.retained {
            Some(retained) => retained.excludes_images,
            None => fingerprint_parts(status_checksum(&old_status).unwrap_or_default()).2,
        };
        let allow_compatible_new_members = group
            .retained
            .as_ref()
            .is_some_and(|retained| retained.allow_compatible_new_members)
            || (cohort_video_contract(&members) == committed_contract
                && cohort_excludes_images(&members) == committed_excludes_images
                && status_checksum(&old_status).is_some_and(|previous| {
                    sampling_fingerprint(previous) != video_sampling.as_deref()
                }));
        if contract_changed {
            retained_commit = retained_commit.and_then(|committed_members| {
                let (previous_checksum, _, _) = fingerprint_parts(status_checksum(&old_status)?);
                if previous_checksum != mdc_checksum {
                    return None;
                }
                surviving_commit(
                    &members,
                    &committed_members,
                    committed_contract.as_deref(),
                    committed_policy,
                    committed_excludes_images,
                    allow_compatible_new_members,
                )
            });
            cancel_build(&old_status);
            if retained_commit.is_some() {
                // The retained pipeline keeps its own sender, or its client leaves the
                // update loop and freezes on the worker list it last saw. Retained
                // pipeline clients must never observe the successor's IDs, so the
                // successor builds against a fresh channel.
                let (successor_tx, _) = watch::channel(Vec::new());
                let previous_tx = std::mem::replace(&mut group.admission_tx, successor_tx);
                let retained = group.retained.get_or_insert_with(|| RetainedPipeline {
                    admission_tx: previous_tx,
                    contract: committed_contract,
                    allow_compatible_new_members,
                    encoder_policy: committed_policy,
                    excludes_images: committed_excludes_images,
                });
                retained.allow_compatible_new_members |= allow_compatible_new_members;
            } else {
                group.admission_tx.send_replace(Vec::new());
                if let Some(retained) = group.retained.take() {
                    retained.admission_tx.send_replace(Vec::new());
                }
                if status_has_commit(&old_status) {
                    self.host.remove_group(key);
                }
                // Retained pipeline clients must never observe the successor's IDs.
                let (admission_tx, _) = watch::channel(Vec::new());
                group.admission_tx = admission_tx;
            }
            group.reported_rejections.clear();
            group.retry_attempt = 0;
        } else if group.retained.is_some() {
            // A rebuild is already pending, so the fingerprint tracks the replacement
            // and can stay put while the retained workers change underneath it. Its
            // contract is checked again here, or a worker that republished a different
            // one keeps receiving requests expanded with the contract it dropped.
            let had_commit = retained_commit.is_some();
            retained_commit = retained_commit.and_then(|committed_members| {
                surviving_commit(
                    &members,
                    &committed_members,
                    committed_contract.as_deref(),
                    committed_policy,
                    committed_excludes_images,
                    allow_compatible_new_members,
                )
            });
            if had_commit && retained_commit.is_none() {
                self.host.remove_group(key);
            }
        }
        // Follow the retained pipeline's membership until it is retired, so a worker
        // that leaves during a slow or failing rebuild stops receiving requests.
        if let Some(retained_members) = &retained_commit
            && let Some(retained) = &group.retained
        {
            let still_serving = members
                .iter()
                .filter(|member| retained_members.contains(&member.key))
                .cloned()
                .collect::<Vec<_>>();
            let new_admitted = admitted_ids(&still_serving);
            let new_admitted_set = new_admitted.iter().copied().collect::<HashSet<_>>();
            let old_admitted = retained.admission_tx.borrow().clone();
            retained.admission_tx.send_replace(
                old_admitted
                    .into_iter()
                    .filter(|id| new_admitted_set.contains(id))
                    .collect(),
            );
            let adapters = self.adapters_for_members(retained_members);
            match self.host.replace_group(key, &still_serving, &adapters) {
                Ok(()) => {
                    group.committed_adapters = adapters;
                    retained.admission_tx.send_replace(new_admitted);
                }
                Err(error) => {
                    let safe_adapters = group
                        .committed_adapters
                        .iter()
                        .filter(|adapter| {
                            self.desired.contains_key(&adapter.key)
                                && still_serving.iter().any(|member| {
                                    member.endpoint_id == adapter.endpoint_id
                                        && member.mcid.instance_id == adapter.mcid.instance_id
                                })
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    match self.host.replace_group(key, &still_serving, &safe_adapters) {
                        Ok(()) => {
                            group.committed_adapters = safe_adapters;
                            retained.admission_tx.send_replace(new_admitted);
                            tracing::warn!(group = %key.id(), error = %error,
                                "Retained discovery-group adapter update failed; keeping accepted adapters");
                        }
                        Err(fallback_error) => {
                            retained.admission_tx.send_replace(Vec::new());
                            self.host.remove_group(key);
                            retained_commit = None;
                            tracing::warn!(group = %key.id(), error = %error, fallback_error = %fallback_error,
                                "Retained discovery-group membership replacement failed; withdrawing stale commit");
                        }
                    }
                }
            }
        }
        if retained_commit.is_none()
            && let Some(retained) = group.retained.take()
        {
            retained.admission_tx.send_replace(Vec::new());
        }
        group.report_rejections(key);
        let admitted = admitted_ids(&members);
        if !matches!(
            &old_status,
            GroupStatus::Ready { .. } | GroupStatus::BlockedReady { .. }
        ) || (contract_changed && retained_commit.is_some())
        {
            group.admission_tx.send_replace(admitted);
        }

        group.encoder_policy = encoder_policy;
        group.status = match old_status {
            GroupStatus::Ready {
                mdc_checksum: ready_checksum,
                committed_members,
            }
            | GroupStatus::BlockedReady {
                mdc_checksum: ready_checksum,
                committed_members,
                ..
            } if ready_checksum == fingerprint && !policy_changed => {
                let current_members = member_keys;
                let old_admitted = group.admission_tx.borrow().clone();
                let new_admitted = admitted_ids(&members);
                let new_admitted_set = new_admitted.iter().copied().collect::<HashSet<_>>();
                group.admission_tx.send_replace(
                    old_admitted
                        .iter()
                        .copied()
                        .filter(|id| new_admitted_set.contains(id))
                        .collect(),
                );
                let adapters = self.adapters_for_members(&current_members);
                match self.host.replace_group(key, &members, &adapters) {
                    Ok(()) => {
                        group.committed_adapters = adapters;
                        group.admission_tx.send_replace(new_admitted);
                        group.retry_attempt = 0;
                        GroupStatus::Ready {
                            mdc_checksum: fingerprint,
                            committed_members: current_members,
                        }
                    }
                    Err(error) if current_members == committed_members => {
                        group.admission_tx.send_replace(old_admitted);
                        group.retry_attempt = group.retry_attempt.saturating_add(1);
                        let delay = retry_delay(group.retry_attempt);
                        tracing::warn!(
                            group = %key.id(),
                            error = format!("{error:#}"),
                            retry_ms = delay.as_millis(),
                            "Discovery-group replacement blocked; retaining the last safe commit"
                        );
                        GroupStatus::BlockedReady {
                            mdc_checksum: fingerprint,
                            committed_members,
                            deadline: Instant::now() + delay,
                        }
                    }
                    Err(error) => {
                        group.admission_tx.send_replace(Vec::new());
                        self.host.remove_group(key);
                        group.retry_attempt = group.retry_attempt.saturating_add(1);
                        tracing::warn!(
                            group = %key.id(),
                            error = format!("{error:#}"),
                            "Discovery-group membership replacement failed; withdrawing stale commit"
                        );
                        GroupStatus::Blocked {
                            mdc_checksum: fingerprint,
                            deadline: Instant::now() + retry_delay(group.retry_attempt),
                            committed_members: None,
                        }
                    }
                }
            }
            // These arms hold a replacement whose contracts have not changed. They carry
            // `retained_commit` rather than the commit the status arrived with, so a
            // commit withdrawn above is not claimed again by the pending rebuild.
            GroupStatus::Building {
                mdc_checksum: building_checksum,
                generation,
                cancellation,
                ..
            } if building_checksum == fingerprint && !policy_changed => GroupStatus::Building {
                mdc_checksum: fingerprint,
                generation,
                cancellation,
                committed_members: retained_commit,
            },
            GroupStatus::Queued {
                mdc_checksum: queued_checksum,
                ..
            } if queued_checksum == fingerprint && !policy_changed => GroupStatus::Queued {
                mdc_checksum: fingerprint,
                committed_members: retained_commit,
            },
            GroupStatus::Retrying {
                mdc_checksum: retry_checksum,
                deadline,
                ..
            } if retry_checksum == fingerprint && !policy_changed && !desired_changed => {
                GroupStatus::Retrying {
                    mdc_checksum: fingerprint,
                    deadline,
                    committed_members: retained_commit,
                }
            }
            GroupStatus::Blocked {
                mdc_checksum: blocked_checksum,
                deadline,
                ..
            } if blocked_checksum == fingerprint && !policy_changed && !desired_changed => {
                GroupStatus::Blocked {
                    mdc_checksum: fingerprint,
                    deadline,
                    committed_members: retained_commit,
                }
            }
            previous => {
                cancel_build(&previous);
                group.admission_tx.send_replace(admitted_ids(&members));
                group.retry_attempt = 0;
                GroupStatus::Queued {
                    mdc_checksum: fingerprint,
                    committed_members: retained_commit,
                }
            }
        };
        self.groups.insert(key.clone(), group);
    }

    fn members(&self, member_keys: &BTreeSet<String>) -> Vec<DesiredInstance> {
        member_keys
            .iter()
            .filter_map(|key| self.desired.get(key).cloned())
            .collect()
    }

    fn adapters_for_members(&self, member_keys: &BTreeSet<String>) -> Vec<DesiredInstance> {
        let physical_members = member_keys
            .iter()
            .filter_map(|key| self.desired.get(key))
            .map(|member| (member.endpoint_id.clone(), member.mcid.instance_id))
            .collect::<HashSet<_>>();
        let mut adapters = self
            .desired
            .values()
            .filter(|instance| {
                !instance.materializes_worker_set()
                    && physical_members
                        .contains(&(instance.endpoint_id.clone(), instance.mcid.instance_id))
            })
            .cloned()
            .collect::<Vec<_>>();
        adapters.sort_by(|left, right| left.key.cmp(&right.key));
        adapters
    }

    fn materialization_groups_for(
        &self,
        endpoint_id: &EndpointId,
        instance_id: u64,
    ) -> Vec<GroupKey> {
        self.desired
            .values()
            .filter(|instance| {
                instance.materializes_worker_set()
                    && &instance.endpoint_id == endpoint_id
                    && instance.mcid.instance_id == instance_id
                    && self.groups.get(&instance.group_key).is_some_and(|group| {
                        group.selected_checksum() == Some(instance.mdc_checksum.as_str())
                    })
            })
            .map(|instance| instance.group_key.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect()
    }

    fn record_mutation(&mut self, instance_key: String) {
        self.revision = self.revision.wrapping_add(1);
        self.instance_revisions.insert(instance_key, self.revision);
    }

    fn start_queued_builds(&mut self) {
        if self.active_builds >= self.max_concurrent_builds {
            return;
        }
        let mut queued = self
            .groups
            .iter()
            .filter_map(|(key, group)| {
                matches!(group.status, GroupStatus::Queued { .. }).then_some(key.clone())
            })
            .collect::<Vec<_>>();
        queued.sort();

        for key in queued {
            if self.active_builds >= self.max_concurrent_builds {
                break;
            }
            let Some(group) = self.groups.get_mut(&key) else {
                continue;
            };
            let GroupStatus::Queued { .. } = &group.status else {
                continue;
            };
            let committed_members = match &group.status {
                GroupStatus::Queued {
                    committed_members, ..
                } => committed_members.clone(),
                _ => unreachable!("queued status was checked above"),
            };
            let Some(mdc_checksum) = group.selected_checksum().map(str::to_string) else {
                continue;
            };
            let Some(member_keys) = group.cohorts.get(&mdc_checksum) else {
                continue;
            };
            let members = member_keys
                .iter()
                .filter_map(|member_key| self.desired.get(member_key).cloned())
                .collect::<Vec<_>>();
            let Some(representative) = members.first().cloned() else {
                continue;
            };
            let video_contract = cohort_video_contract(&members);
            let video_sampling_defaults = cohort_video_sampling_defaults(&members);
            let video_sampling = video_sampling_defaults
                .as_ref()
                .map(crate::watcher::video_sampling_defaults_digest);
            let encoder_policy = cohort_encoder_policy(&members);
            let excludes_images = cohort_excludes_images(&members);
            let fingerprint = materialization_fingerprint(
                &mdc_checksum,
                video_contract.as_deref(),
                video_sampling.as_deref(),
                excludes_images,
            );

            let cancellation = CancellationToken::new();
            let generation = self.next_build_generation;
            self.next_build_generation = self.next_build_generation.wrapping_add(1).max(1);
            let spec = GroupSpec {
                key: key.clone(),
                mdc_checksum: mdc_checksum.clone(),
                fingerprint: fingerprint.clone(),
                generation,
                representative,
                video_contract,
                video_sampling: video_sampling_defaults,
                encoder_policy,
                excludes_images,
            };
            group.status = GroupStatus::Building {
                mdc_checksum: fingerprint,
                generation,
                cancellation: cancellation.clone(),
                committed_members,
            };

            let host = self.host.clone();
            let admitted_ids = group.admission_tx.subscribe();
            let task_spec = spec.clone();
            self.builds.spawn(async move {
                let future = AssertUnwindSafe(async {
                    tokio::select! {
                        biased;
                        _ = cancellation.cancelled() => BuildOutcome::Cancelled,
                        result = host.prepare(
                            task_spec.clone(),
                            admitted_ids,
                            cancellation.clone(),
                        ) => {
                            match result {
                                Ok(prepared) => BuildOutcome::Prepared(prepared),
                                Err(error) => BuildOutcome::Failed(error),
                            }
                        }
                    }
                });
                let outcome = match future.catch_unwind().await {
                    Ok(outcome) => outcome,
                    Err(_) => {
                        BuildOutcome::Failed(anyhow::anyhow!("model materialization panicked"))
                    }
                };
                BuildResult {
                    spec: task_spec,
                    outcome,
                }
            });
            self.active_builds += 1;
            self.publish_group_observation(&key);
        }
    }

    fn apply_build_result(&mut self, result: BuildResult<H::Prepared>) {
        let key = result.spec.key.clone();
        self.apply_build_result_inner(result);
        self.publish_group_observation(&key);
    }

    fn apply_build_result_inner(&mut self, result: BuildResult<H::Prepared>) {
        let Some(mut group) = self.groups.remove(&result.spec.key) else {
            if let BuildOutcome::Prepared(prepared) = result.outcome {
                self.host.discard_prepared(prepared);
            }
            return;
        };
        let is_current = matches!(
            &group.status,
            GroupStatus::Building {
                mdc_checksum,
                generation,
                ..
            } if mdc_checksum == &result.spec.fingerprint && *generation == result.spec.generation
        ) && group.encoder_policy == result.spec.encoder_policy
            && group.selected_checksum() == Some(result.spec.mdc_checksum.as_str())
            && group.cohorts.contains_key(&result.spec.mdc_checksum)
            && group
                .cohorts
                .get(&result.spec.mdc_checksum)
                .is_some_and(|member_keys| {
                    let members = self.members(member_keys);
                    materialization_fingerprint(
                        &result.spec.mdc_checksum,
                        cohort_video_contract(&members).as_deref(),
                        cohort_video_sampling(&members).as_deref(),
                        cohort_excludes_images(&members),
                    ) == result.spec.fingerprint
                        && cohort_encoder_policy(&members) == result.spec.encoder_policy
                });
        let committed_members = match &group.status {
            GroupStatus::Building {
                committed_members, ..
            } => committed_members.clone(),
            _ => None,
        };
        if !is_current {
            if let BuildOutcome::Prepared(prepared) = result.outcome {
                self.host.discard_prepared(prepared);
            }
            self.groups.insert(result.spec.key, group);
            return;
        }

        match result.outcome {
            BuildOutcome::Prepared(prepared) => {
                let member_keys = group
                    .cohorts
                    .get(&result.spec.mdc_checksum)
                    .cloned()
                    .unwrap_or_default();
                let members = self.members(&member_keys);
                let mut adapters = self.adapters_for_members(&member_keys);
                group.admission_tx.send_replace(admitted_ids(&members));
                let commit_result = if committed_members.is_some() {
                    let adapter_update = match self.host.replace_group(
                        &result.spec.key,
                        &members,
                        &adapters,
                    ) {
                        Ok(()) => Ok(()),
                        Err(error) => {
                            adapters = group
                                .committed_adapters
                                .iter()
                                .filter(|adapter| {
                                    self.desired.contains_key(&adapter.key)
                                        && members.iter().any(|member| {
                                            member.endpoint_id == adapter.endpoint_id
                                                && member.mcid.instance_id
                                                    == adapter.mcid.instance_id
                                        })
                                })
                                .cloned()
                                .collect();
                            tracing::warn!(group = %result.spec.key.id(), error = %error,
                                "Discovery-group adapter update failed; replacing renderer with accepted adapters");
                            self.host
                                .replace_group(&result.spec.key, &members, &adapters)
                        }
                    };
                    match adapter_update {
                        Ok(()) => self.host.replace_prepared_group(
                            &result.spec,
                            prepared,
                            &members,
                            &adapters,
                        ),
                        Err(error) => {
                            self.host.discard_prepared(prepared);
                            Err(error)
                        }
                    }
                } else {
                    self.host
                        .commit_group(&result.spec, prepared, &members, &adapters)
                };
                match commit_result {
                    Ok(()) => {
                        // The replacement has taken over, so retire the sender the
                        // superseded pipeline was watching.
                        if let Some(retained) = group.retained.take() {
                            retained.admission_tx.send_replace(Vec::new());
                        }
                        group.committed_adapters = adapters;
                        group.retry_attempt = 0;
                        group.status = GroupStatus::Ready {
                            mdc_checksum: result.spec.fingerprint,
                            committed_members: member_keys,
                        };
                    }
                    Err(error) => {
                        group.admission_tx.send_replace(Vec::new());
                        tracing::warn!(
                            group = %result.spec.key.id(),
                            error = format!("{error:#}"),
                            "Model materialization is blocked at commit"
                        );
                        group.retry_attempt = group.retry_attempt.saturating_add(1);
                        group.status = GroupStatus::Blocked {
                            mdc_checksum: result.spec.fingerprint,
                            deadline: Instant::now() + retry_delay(group.retry_attempt),
                            committed_members,
                        };
                    }
                }
            }
            BuildOutcome::Failed(error) => {
                group.retry_attempt = group.retry_attempt.saturating_add(1);
                let delay = retry_delay(group.retry_attempt);
                tracing::warn!(
                    group = %result.spec.key.id(),
                    attempt = group.retry_attempt,
                    retry_ms = delay.as_millis(),
                    error = format!("{error:#}"),
                    "Model materialization failed; scheduling retry"
                );
                group.status = GroupStatus::Retrying {
                    mdc_checksum: result.spec.fingerprint,
                    deadline: Instant::now() + delay,
                    committed_members,
                };
            }
            BuildOutcome::Cancelled => {
                group.status = GroupStatus::Queued {
                    mdc_checksum: result.spec.fingerprint,
                    committed_members,
                };
            }
        }
        self.groups.insert(result.spec.key, group);
    }

    fn next_retry_deadline(&self) -> Option<Instant> {
        self.groups
            .values()
            .filter_map(|group| match group.status {
                GroupStatus::Retrying { deadline, .. }
                | GroupStatus::Blocked { deadline, .. }
                | GroupStatus::BlockedReady { deadline, .. } => Some(deadline),
                _ => None,
            })
            .min()
    }

    fn release_due_retries(&mut self) {
        let now = Instant::now();
        let mut retained_retries = Vec::new();
        let mut queued_retries = Vec::new();
        for (key, group) in &mut self.groups {
            let (mdc_checksum, deadline, committed_members) = match &group.status {
                GroupStatus::Retrying {
                    mdc_checksum,
                    deadline,
                    committed_members,
                }
                | GroupStatus::Blocked {
                    mdc_checksum,
                    deadline,
                    committed_members,
                } => (mdc_checksum, deadline, committed_members.clone()),
                GroupStatus::BlockedReady {
                    mdc_checksum,
                    committed_members,
                    deadline,
                } if *deadline <= now => {
                    group.status = GroupStatus::Ready {
                        mdc_checksum: mdc_checksum.clone(),
                        committed_members: committed_members.clone(),
                    };
                    retained_retries.push(key.clone());
                    continue;
                }
                _ => continue,
            };
            if *deadline <= now {
                group.status = GroupStatus::Queued {
                    mdc_checksum: mdc_checksum.clone(),
                    committed_members,
                };
                queued_retries.push(key.clone());
            }
        }
        for key in queued_retries {
            self.publish_group_observation(&key);
        }
        for key in retained_retries {
            self.reconcile_group(&key, false);
        }
    }

    async fn shutdown_builds(&mut self) {
        for group in self.groups.values_mut() {
            group.admission_tx.send_replace(Vec::new());
            if let Some(retained) = group.retained.take() {
                retained.admission_tx.send_replace(Vec::new());
            }
            cancel_build(&group.status);
        }
        for key in self.groups.keys() {
            self.publish_group_observation(key);
        }
        self.builds.abort_all();
        while self.builds.join_next().await.is_some() {}
        self.reconciliations.abort_all();
        while self.reconciliations.join_next().await.is_some() {}
    }

    /// Lists `query` in the background for a reconciliation snapshot at the current revision.
    fn start_reconciliation(&mut self, query: DiscoveryQuery) {
        let host = self.host.clone();
        let revision = self.revision;
        self.reconciliations.spawn(async move {
            ReconciliationResult {
                revision,
                instances: host.list_instances(query).await,
            }
        });
    }

    fn apply_reconciliation(
        &mut self,
        result: ReconciliationResult,
        namespace_filter: &NamespaceFilter,
    ) {
        if result.revision < self.resync_revision {
            tracing::debug!(
                "Discarding a model reconciliation snapshot that predates a discovery resync"
            );
            return;
        }
        let instances = match result.instances {
            Ok(instances) => instances,
            Err(error) => {
                tracing::warn!(error = format!("{error:#}"), "Model reconciliation failed");
                return;
            }
        };
        let mut observed = HashSet::new();
        let mut normalized = Vec::new();
        for instance in instances {
            let DiscoveryInstanceId::Model(mcid) = instance.id() else {
                continue;
            };
            let key = mcid.to_path();
            observed.insert(key.clone());
            if self
                .instance_revisions
                .get(&key)
                .is_some_and(|revision| *revision > result.revision)
            {
                continue;
            }
            match self.host.normalize(instance, namespace_filter) {
                Ok(Some(instance)) => normalized.push(instance),
                Ok(None) => {}
                Err(error) => tracing::warn!(
                    instance = key,
                    error = format!("{error:#}"),
                    "Rejected model from reconciliation snapshot"
                ),
            }
        }

        for instance in normalized {
            self.apply_added(instance);
        }
        let removals = self
            .desired
            .keys()
            .filter(|key| {
                !observed.contains(*key)
                    && self
                        .instance_revisions
                        .get(*key)
                        .is_none_or(|revision| *revision <= result.revision)
            })
            .cloned()
            .collect::<Vec<_>>();
        for key in removals {
            self.apply_removed(&key);
        }
        self.instance_revisions.retain(|key, revision| {
            self.desired.contains_key(key) || observed.contains(key) || *revision > result.revision
        });
    }
}

fn admitted_ids(members: &[DesiredInstance]) -> Vec<u64> {
    let mut ids = members
        .iter()
        .map(|member| member.mcid.instance_id)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn cancel_build(status: &GroupStatus) {
    if let GroupStatus::Building { cancellation, .. } = status {
        cancellation.cancel();
    }
}

/// The committed workers that may keep serving under the pipeline's contracts.
/// `None` withdraws the commit.
fn surviving_commit(
    members: &[DesiredInstance],
    committed_members: &BTreeSet<String>,
    contract: Option<&str>,
    encoder_policy: EncoderPolicy,
    excludes_images: bool,
    allow_compatible_new_members: bool,
) -> Option<BTreeSet<String>> {
    // Keep serving the committed workers that are still here rather than demanding
    // the whole membership, so dropping the last worker of a rolling upgrade does
    // not withdraw a healthy group.
    let mut surviving = members
        .iter()
        .filter(|member| {
            committed_members.contains(&member.key)
                || (allow_compatible_new_members
                    && contract
                        .is_none_or(|contract| member.video_contract.as_deref() == Some(contract)))
        })
        .filter(|member| EncoderPolicy::from_card(&member.card) <= encoder_policy)
        .collect::<Vec<_>>();
    if surviving.is_empty() {
        return None;
    }
    // The committed pipeline expands video prompts with the contract it was built
    // from, so every worker it still serves must publish that same contract; one
    // that republished a different contract under the same ID would otherwise keep
    // receiving requests against the old one.
    if let Some(contract) = contract
        && !surviving
            .iter()
            .all(|member| member.video_contract.as_deref() == Some(contract))
    {
        return None;
    }
    if excludes_images {
        surviving.retain(|member| member.excludes_images);
    }
    if surviving.is_empty() {
        return None;
    }
    Some(
        surviving
            .into_iter()
            .map(|member| member.key.clone())
            .collect(),
    )
}

fn status_checksum(status: &GroupStatus) -> Option<&str> {
    match status {
        GroupStatus::Idle => None,
        GroupStatus::Queued { mdc_checksum, .. }
        | GroupStatus::Building { mdc_checksum, .. }
        | GroupStatus::Ready { mdc_checksum, .. }
        | GroupStatus::Retrying { mdc_checksum, .. }
        | GroupStatus::Blocked { mdc_checksum, .. }
        | GroupStatus::BlockedReady { mdc_checksum, .. } => Some(mdc_checksum),
    }
}

fn status_has_commit(status: &GroupStatus) -> bool {
    status_committed_members(status).is_some()
}

fn status_committed_members(status: &GroupStatus) -> Option<&BTreeSet<String>> {
    match status {
        GroupStatus::Ready {
            committed_members, ..
        }
        | GroupStatus::BlockedReady {
            committed_members, ..
        } => Some(committed_members),
        GroupStatus::Queued {
            committed_members, ..
        }
        | GroupStatus::Building {
            committed_members, ..
        }
        | GroupStatus::Retrying {
            committed_members, ..
        }
        | GroupStatus::Blocked {
            committed_members, ..
        } => committed_members.as_ref(),
        GroupStatus::Idle => None,
    }
}

async fn wait_for_deadline(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn retry_delay(attempt: u32) -> Duration {
    let base_seconds = match attempt {
        0 | 1 => 1,
        2 => 2,
        3 => 4,
        4 => 8,
        5 => 16,
        _ => 30,
    };
    Duration::from_secs(base_seconds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio::sync::{Semaphore, mpsc};

    use dynamo_model_card::local_model::runtime_config::VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY;

    struct Prepared(u64);

    struct FakeHost {
        starts: AtomicUsize,
        failures: AtomicUsize,
        commit_failures: AtomicUsize,
        replace_failures: AtomicUsize,
        start_tx: mpsc::UnboundedSender<GroupSpec>,
        release: Semaphore,
        committed: Mutex<HashMap<String, BTreeSet<String>>>,
        adapters: Mutex<HashMap<String, BTreeSet<String>>>,
        adapter_projections: Mutex<HashMap<String, HashMap<String, String>>>,
        admissions: Mutex<Vec<watch::Receiver<Vec<u64>>>>,
        membership_admissions: Mutex<Vec<Vec<u64>>>,
        removed_groups: AtomicUsize,
        discarded: AtomicUsize,
        inventory: super::super::worker_inventory::WorkerInventory,
        prepared_replacements: AtomicUsize,
    }

    impl FakeHost {
        fn new() -> (Arc<Self>, mpsc::UnboundedReceiver<GroupSpec>) {
            let (start_tx, start_rx) = mpsc::unbounded_channel();
            (
                Arc::new(Self {
                    starts: AtomicUsize::new(0),
                    failures: AtomicUsize::new(0),
                    commit_failures: AtomicUsize::new(0),
                    replace_failures: AtomicUsize::new(0),
                    start_tx,
                    release: Semaphore::new(0),
                    committed: Mutex::new(HashMap::new()),
                    adapters: Mutex::new(HashMap::new()),
                    adapter_projections: Mutex::new(HashMap::new()),
                    admissions: Mutex::new(Vec::new()),
                    membership_admissions: Mutex::new(Vec::new()),
                    removed_groups: AtomicUsize::new(0),
                    discarded: AtomicUsize::new(0),
                    inventory: Default::default(),
                    prepared_replacements: AtomicUsize::new(0),
                }),
                start_rx,
            )
        }

        fn members(&self, key: &GroupKey) -> BTreeSet<String> {
            self.committed
                .lock()
                .unwrap()
                .get(&key.id())
                .cloned()
                .unwrap_or_default()
        }

        fn adapters(&self, key: &GroupKey) -> BTreeSet<String> {
            self.adapters
                .lock()
                .unwrap()
                .get(&key.id())
                .cloned()
                .unwrap_or_default()
        }

        fn adapter_projection(&self, key: &GroupKey, adapter_key: &str) -> Option<String> {
            self.adapter_projections
                .lock()
                .unwrap()
                .get(&key.id())
                .and_then(|adapters| adapters.get(adapter_key))
                .cloned()
        }

        fn store_adapters(&self, key: &GroupKey, adapters: &[DesiredInstance]) {
            self.adapters.lock().unwrap().insert(
                key.id(),
                adapters.iter().map(|adapter| adapter.key.clone()).collect(),
            );
            self.adapter_projections.lock().unwrap().insert(
                key.id(),
                adapters
                    .iter()
                    .map(|adapter| (adapter.key.clone(), adapter.projection_fingerprint.clone()))
                    .collect(),
            );
        }
    }

    #[async_trait]
    impl ControllerHost for FakeHost {
        type Prepared = Prepared;

        fn normalize(
            &self,
            instance: DiscoveryInstance,
            namespace_filter: &NamespaceFilter,
        ) -> anyhow::Result<Option<DesiredInstance>> {
            let DiscoveryInstance::Model {
                namespace,
                component,
                endpoint,
                instance_id,
                card_json,
                model_suffix,
            } = instance
            else {
                return Ok(None);
            };
            if !namespace_filter.matches(&namespace) {
                return Ok(None);
            }
            let card: ModelDeploymentCard = serde_json::from_value(card_json)?;
            let mdc_checksum = card
                .source_path
                .clone()
                .expect("test cards store their synthetic MDC checksum in source_path");
            let mcid = ModelCardInstanceId {
                namespace: namespace.clone(),
                component: component.clone(),
                endpoint: endpoint.clone(),
                instance_id,
                model_suffix,
            };
            Ok(Some(DesiredInstance {
                key: mcid.to_path(),
                mcid,
                endpoint_id: EndpointId {
                    namespace,
                    component,
                    name: endpoint,
                },
                group_key: group_key(),
                mdc_checksum: mdc_checksum.clone(),
                projection_fingerprint: mdc_checksum,
                video_contract: crate::watcher::qwen_video_contract_digest(&card),
                excludes_images: crate::worker_set::card_excludes_images(&card),
                card,
            }))
        }

        async fn prepare(
            &self,
            spec: GroupSpec,
            admitted_ids: watch::Receiver<Vec<u64>>,
            _cancellation: CancellationToken,
        ) -> anyhow::Result<Self::Prepared> {
            let build = self.starts.fetch_add(1, Ordering::SeqCst) as u64;
            self.admissions.lock().unwrap().push(admitted_ids);
            self.start_tx.send(spec).unwrap();
            self.release.acquire().await.unwrap().forget();
            if self
                .failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                    remaining.checked_sub(1)
                })
                .is_ok()
            {
                anyhow::bail!("injected materialization failure");
            }
            Ok(Prepared(build))
        }

        fn commit_group(
            &self,
            spec: &GroupSpec,
            prepared: Self::Prepared,
            members: &[DesiredInstance],
            adapters: &[DesiredInstance],
        ) -> anyhow::Result<()> {
            let Prepared(_build) = prepared;
            if self
                .commit_failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                    remaining.checked_sub(1)
                })
                .is_ok()
            {
                anyhow::bail!("injected commit conflict");
            }
            // `ModelManager::commit_discovery_group` refuses a group ID it already holds.
            anyhow::ensure!(
                !self.committed.lock().unwrap().contains_key(&spec.key.id()),
                "discovery group {:?} is already committed",
                spec.key.id()
            );
            self.committed.lock().unwrap().insert(
                spec.key.id(),
                members.iter().map(|member| member.key.clone()).collect(),
            );
            self.store_adapters(&spec.key, adapters);
            Ok(())
        }

        fn replace_group(
            &self,
            key: &GroupKey,
            members: &[DesiredInstance],
            adapters: &[DesiredInstance],
        ) -> anyhow::Result<()> {
            self.membership_admissions.lock().unwrap().push(
                self.admissions
                    .lock()
                    .unwrap()
                    .first()
                    .map(|admission| admission.borrow().clone())
                    .unwrap_or_default(),
            );
            if self
                .replace_failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                    remaining.checked_sub(1)
                })
                .is_ok()
            {
                anyhow::bail!("injected replacement conflict");
            }
            anyhow::ensure!(
                !adapters
                    .iter()
                    .any(|adapter| adapter.card.display_name == "conflicting-alias"),
                "injected adapter alias conflict"
            );
            // `ModelManager::replace_discovery_group` requires a committed group ID.
            anyhow::ensure!(
                self.committed.lock().unwrap().contains_key(&key.id()),
                "committed discovery group {:?} not found",
                key.id()
            );
            self.committed.lock().unwrap().insert(
                key.id(),
                members.iter().map(|member| member.key.clone()).collect(),
            );
            self.store_adapters(key, adapters);
            Ok(())
        }

        fn replace_prepared_group(
            &self,
            spec: &GroupSpec,
            prepared: Self::Prepared,
            members: &[DesiredInstance],
            adapters: &[DesiredInstance],
        ) -> anyhow::Result<()> {
            let Prepared(_build) = prepared;
            self.prepared_replacements.fetch_add(1, Ordering::SeqCst);
            self.replace_group(&spec.key, members, adapters)
        }

        fn remove_group(&self, key: &GroupKey) {
            self.committed.lock().unwrap().remove(&key.id());
            self.adapters.lock().unwrap().remove(&key.id());
            self.adapter_projections.lock().unwrap().remove(&key.id());
            self.removed_groups.fetch_add(1, Ordering::SeqCst);
        }

        fn publish_group_observation(
            &self,
            key: &GroupKey,
            observation: Option<WorkerGroupObservation>,
        ) {
            self.inventory.publish(key.id(), observation);
        }

        fn discard_prepared(&self, prepared: Self::Prepared) {
            let Prepared(_build) = prepared;
            self.discarded.fetch_add(1, Ordering::SeqCst);
        }

        async fn list_instances(
            &self,
            _query: DiscoveryQuery,
        ) -> anyhow::Result<Vec<DiscoveryInstance>> {
            Ok(Vec::new())
        }
    }

    fn group_key() -> GroupKey {
        GroupKey {
            model_name: "model".to_string(),
            worker_set_key: "group".to_string(),
        }
    }

    fn instance(id: u64, mdc_checksum: &str) -> DesiredInstance {
        build_instance(id, mdc_checksum, None)
    }

    fn build_instance(
        id: u64,
        mdc_checksum: &str,
        video_contract: Option<serde_json::Value>,
    ) -> DesiredInstance {
        let mut card = ModelDeploymentCard::with_name_only("model");
        card.source_path = Some(mdc_checksum.to_string());
        if let Some(contract) = video_contract {
            card.runtime_config.runtime_data.insert(
                VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY.to_string(),
                contract,
            );
        }
        let mcid = ModelCardInstanceId {
            namespace: "namespace".to_string(),
            component: "worker".to_string(),
            endpoint: "generate".to_string(),
            instance_id: id,
            model_suffix: None,
        };
        DesiredInstance {
            key: mcid.to_path(),
            mcid,
            endpoint_id: EndpointId {
                namespace: "namespace".to_string(),
                component: "worker".to_string(),
                name: "generate".to_string(),
            },
            group_key: group_key(),
            mdc_checksum: mdc_checksum.to_string(),
            projection_fingerprint: mdc_checksum.to_string(),
            video_contract: crate::watcher::qwen_video_contract_digest(&card),
            excludes_images: crate::worker_set::card_excludes_images(&card),
            card,
        }
    }

    /// Builds a worker that publishes a Qwen video prompt-expansion contract.
    ///
    /// The contract stays out of `mdcsum()`, so workers that differ only in
    /// `resize_mode` share a cohort and disagree only on the contract.
    fn instance_with_contract(id: u64, mdc_checksum: &str, resize_mode: &str) -> DesiredInstance {
        let instance = build_instance(
            id,
            mdc_checksum,
            Some(serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": resize_mode,
            })),
        );
        assert!(instance.video_contract.is_some());
        assert_eq!(
            instance.mdc_checksum,
            self::instance(id, mdc_checksum).mdc_checksum
        );
        instance
    }

    fn instance_with_modalities(
        id: u64,
        kv_cache_block_size: u32,
        modalities: Option<serde_json::Value>,
    ) -> DesiredInstance {
        let mut desired = instance(id, "model");
        let card = &mut desired.card;
        card.kv_cache_block_size = kv_cache_block_size;
        if let Some(value) = modalities {
            card.runtime_config.runtime_data.insert(
                dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES.into(),
                value,
            );
        }
        desired.excludes_images = crate::worker_set::card_excludes_images(card);
        desired.mdc_checksum = card.mdcsum().to_string();
        desired
    }

    fn contract_digest(resize_mode: &str) -> String {
        instance_with_contract(0, "spec", resize_mode)
            .video_contract
            .unwrap()
    }

    fn discovery_instance(instance: &DesiredInstance) -> DiscoveryInstance {
        DiscoveryInstance::Model {
            namespace: instance.mcid.namespace.clone(),
            component: instance.mcid.component.clone(),
            endpoint: instance.mcid.endpoint.clone(),
            instance_id: instance.mcid.instance_id,
            card_json: serde_json::to_value(&instance.card).unwrap(),
            model_suffix: instance.mcid.model_suffix.clone(),
        }
    }

    async fn finish_build(controller: &mut ModelDiscoveryController<FakeHost>) {
        let result = controller.builds.join_next().await.unwrap().unwrap();
        controller.active_builds -= 1;
        controller.apply_build_result(result);
    }

    fn encoder_consumer(id: u64, checksum: &str, required: bool) -> DesiredInstance {
        let mut worker = instance(id, checksum);
        let original_checksum = worker.card.mdcsum().to_owned();
        worker
            .card
            .runtime_config
            .runtime_data
            .insert("requires_encoder_result".into(), required.into());
        let uncached: ModelDeploymentCard =
            serde_json::from_value(serde_json::to_value(&worker.card).unwrap()).unwrap();
        assert_eq!(uncached.mdcsum(), original_checksum);
        worker
    }

    #[tokio::test]
    async fn encoder_policy_uses_only_selected_cohort_and_keeps_reserved_card() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let optional = instance(1, "same");
        controller.apply_added(optional.clone());
        controller.apply_added(encoder_consumer(2, "same", true));
        controller.apply_added(encoder_consumer(3, "rejected", true));
        controller.start_queued_builds();
        let spec = tokio::time::timeout(Duration::from_secs(5), starts.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(spec.encoder_policy, EncoderPolicy::EncoderRequired);
        assert_eq!(
            spec.representative
                .card
                .runtime_config
                .runtime_data
                .get("requires_encoder_result"),
            None
        );
        assert_eq!(spec.representative.mdc_checksum, optional.mdc_checksum);
        assert_eq!(
            host.admissions.lock().unwrap()[0].borrow().as_slice(),
            &[1, 2]
        );
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.inventory.snapshot().pop().unwrap().1.committed,
            HashSet::from([1, 2])
        );

        // Updating a rejected cohort cannot rebuild or relax the selected pipeline.
        controller.apply_added(encoder_consumer(3, "rejected", false));
        controller.start_queued_builds();
        assert!(starts.try_recv().is_err());
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stricter_same_id_consumers_leave_retained_permissive_admission_immediately() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        for id in 1..=3 {
            controller.apply_added(instance(id, "same"));
        }
        controller.start_queued_builds();
        let initial = tokio::time::timeout(Duration::from_secs(5), starts.recv())
            .await
            .unwrap()
            .unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let old_admission = host.admissions.lock().unwrap()[0].clone();
        assert_eq!(old_admission.borrow().as_slice(), &[1, 2, 3]);

        assert!(controller.apply_added(encoder_consumer(1, "same", true)));
        assert_eq!(old_admission.borrow().as_slice(), &[2, 3]);
        assert_eq!(
            host.inventory.snapshot().pop().unwrap().1.committed,
            HashSet::from([2, 3])
        );
        controller.start_queued_builds();
        let replacement = tokio::time::timeout(Duration::from_secs(5), starts.recv())
            .await
            .unwrap()
            .unwrap();
        assert_ne!(replacement.generation, initial.generation);
        assert_eq!(replacement.fingerprint, initial.fingerprint);
        assert_eq!(initial.encoder_policy, EncoderPolicy::InlineAllowed);
        assert_eq!(replacement.encoder_policy, EncoderPolicy::EncoderRequired);

        // The pending replacement is already strict, but worker 2 must still
        // leave the old permissive channel.
        assert!(controller.apply_added(encoder_consumer(2, "same", true)));
        assert_eq!(old_admission.borrow().as_slice(), &[3]);
        controller.start_queued_builds();
        assert!(starts.try_recv().is_err());
        controller.apply_removed(&instance(3, "same").key);
        assert!(old_admission.borrow().is_empty());
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([instance(1, "same").key, instance(2, "same").key])
        );
        assert_eq!(
            host.admissions.lock().unwrap()[1].borrow().as_slice(),
            &[1, 2]
        );

        let strict_admission = host.admissions.lock().unwrap()[1].clone();
        controller.apply_added(instance(1, "same"));
        controller.apply_added(instance(2, "same"));
        assert_eq!(*strict_admission.borrow(), vec![1, 2]);
        let relaxed = commit_next_build(&mut controller, &host, &mut starts).await;
        assert_ne!(replacement.generation, relaxed.generation);
        assert_eq!(relaxed.encoder_policy, EncoderPolicy::InlineAllowed);
        assert_eq!(relaxed.fingerprint, relaxed.mdc_checksum);
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);
        assert_eq!(host.prepared_replacements.load(Ordering::SeqCst), 1);
    }

    /// Starts and commits the next queued build, returning its spec.
    async fn commit_next_build(
        controller: &mut ModelDiscoveryController<FakeHost>,
        host: &FakeHost,
        starts: &mut mpsc::UnboundedReceiver<GroupSpec>,
    ) -> GroupSpec {
        controller.start_queued_builds();
        let spec = starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(controller).await;
        spec
    }

    /// A committed cohort whose only member, ID 1, is text-only.
    async fn text_only_cohort() -> (
        Arc<FakeHost>,
        mpsc::UnboundedReceiver<GroupSpec>,
        ModelDiscoveryController<FakeHost>,
    ) {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        controller.apply_added(instance_with_modalities(
            1,
            16,
            Some(serde_json::json!(["text"])),
        ));
        assert!(
            commit_next_build(&mut controller, &host, &mut starts)
                .await
                .excludes_images
        );
        (host, starts, controller)
    }

    #[test]
    fn excludes_images_fingerprint_is_independent_of_checksum_and_video() {
        for video in [None, Some("video-digest")] {
            for excludes_images in [false, true] {
                let fingerprint = cohort_fingerprint("checksum", video, excludes_images);
                assert_eq!(
                    fingerprint_parts(&fingerprint),
                    ("checksum", video, excludes_images)
                );
                if video.is_none() && !excludes_images {
                    assert_eq!(fingerprint, "checksum");
                }
                let sampling = materialization_fingerprint(
                    "checksum",
                    video,
                    Some("sampling"),
                    excludes_images,
                );
                assert_eq!(
                    fingerprint_parts(&sampling),
                    ("checksum", video, excludes_images)
                );
                assert_eq!(sampling_fingerprint(&sampling), Some("sampling"));
            }
        }
    }

    #[tokio::test]
    async fn retained_admission_enforces_encoder_and_image_contracts_together() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (host, mut starts) = FakeHost::new();
            let mut controller = ModelDiscoveryController::new(host.clone());
            for id in 1..=3 {
                controller.apply_added(instance_with_modalities(
                    id,
                    16,
                    Some(serde_json::json!(["text"])),
                ));
            }
            let initial = commit_next_build(&mut controller, &host, &mut starts).await;
            assert_eq!(initial.encoder_policy, EncoderPolicy::InlineAllowed);
            assert!(initial.excludes_images);
            let retained = host.admissions.lock().unwrap()[0].clone();

            let mut strict = instance_with_modalities(1, 16, Some(serde_json::json!(["text"])));
            EncoderPolicy::EncoderRequired.project(&mut strict.card);
            controller.apply_added(strict);
            assert_eq!(*retained.borrow(), vec![2, 3]);
            controller.apply_added(instance_with_modalities(2, 16, None));
            assert_eq!(*retained.borrow(), vec![3]);
            assert_eq!(
                host.inventory.snapshot().pop().unwrap().1.committed,
                HashSet::from([3])
            );

            let successor = commit_next_build(&mut controller, &host, &mut starts).await;
            assert_eq!(successor.encoder_policy, EncoderPolicy::EncoderRequired);
            assert!(!successor.excludes_images);
            assert_ne!(successor.generation, initial.generation);
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
            assert!(retained.borrow().is_empty());
            assert!(retained.has_changed().is_err());
            assert_eq!(*host.admissions.lock().unwrap()[1].borrow(), vec![1, 2, 3]);
        })
        .await
        .expect("combined cohort contract update timed out");
    }

    #[tokio::test]
    async fn legacy_member_keeps_images_until_it_leaves() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (host, mut starts) = FakeHost::new();
            let mut controller = ModelDiscoveryController::new(host.clone());
            let text = instance_with_modalities(1, 16, Some(serde_json::json!(["text"])));
            let legacy = instance_with_modalities(2, 16, None);
            assert_eq!(text.mdc_checksum, legacy.mdc_checksum);
            controller.apply_added(text);
            controller.apply_added(legacy.clone());
            let mixed = commit_next_build(&mut controller, &host, &mut starts).await;
            assert!(!mixed.excludes_images);
            assert_eq!(host.members(&group_key()).len(), 2);

            // A different cohort does not displace the selected one.
            let competing = instance_with_modalities(9, 32, Some(serde_json::json!(["image"])));
            assert_ne!(competing.mdc_checksum, mixed.mdc_checksum);
            controller.apply_added(competing);
            assert_eq!(host.starts.load(Ordering::SeqCst), 1);

            controller.apply_removed(&legacy.key);
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
            let known = commit_next_build(&mut controller, &host, &mut starts).await;
            assert!(known.excludes_images);
        })
        .await
        .expect("legacy modality cohort timed out");
    }

    #[tokio::test]
    async fn image_capable_member_rebuilds_without_dropping_text_only_admissions() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (host, mut starts, mut controller) = text_only_cohort().await;
            let vision =
                instance_with_modalities(3, 16, Some(serde_json::json!(["text", "image"])));
            controller.apply_added(vision.clone());
            controller.start_queued_builds();
            assert!(!starts.recv().await.unwrap().excludes_images);
            assert_eq!(*host.admissions.lock().unwrap()[0].borrow(), vec![1]);
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            assert_eq!(host.members(&group_key()).len(), 2);

            // Republishing with another non-image modality keeps the same policy.
            let admissions = host.admissions.lock().unwrap().last().unwrap().clone();
            controller.apply_added(instance_with_modalities(
                3,
                16,
                Some(serde_json::json!(["text", "image", "audio"])),
            ));
            assert_eq!(*admissions.borrow(), vec![1, 3]);
            controller.start_queued_builds();
            assert!(starts.try_recv().is_err());

            controller.apply_removed(&vision.key);
            let text_only = commit_next_build(&mut controller, &host, &mut starts).await;
            assert!(text_only.excludes_images);
        })
        .await
        .expect("image-capable member lifecycle timed out");
    }

    #[tokio::test]
    async fn non_image_modalities_do_not_rebuild_a_text_only_cohort() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (host, mut starts, mut controller) = text_only_cohort().await;
            controller.apply_added(instance_with_modalities(
                4,
                16,
                Some(serde_json::json!(["text", "audio"])),
            ));
            assert_eq!(host.members(&group_key()).len(), 2);
            controller.apply_added(instance_with_modalities(
                1,
                16,
                Some(serde_json::json!(["text", "video"])),
            ));
            controller.start_queued_builds();
            assert!(starts.try_recv().is_err());
            assert_eq!(host.members(&group_key()).len(), 2);
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
        })
        .await
        .expect("non-image modality update timed out");
    }

    #[tokio::test]
    async fn republishing_without_a_contract_withdraws_a_text_only_commit() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let (host, mut starts, mut controller) = text_only_cohort().await;
            // The pipeline omits images, so it must not keep serving this worker.
            controller.apply_added(instance_with_modalities(1, 16, None));
            assert!(host.members(&group_key()).is_empty());
            let unknown = commit_next_build(&mut controller, &host, &mut starts).await;
            assert!(!unknown.excludes_images);

            controller.apply_added(instance_with_modalities(
                1,
                16,
                Some(serde_json::json!(["text"])),
            ));
            let text_only = commit_next_build(&mut controller, &host, &mut starts).await;
            assert!(text_only.excludes_images);
        })
        .await
        .expect("contract withdrawal timed out");
    }

    #[tokio::test]
    async fn republished_modality_keeps_safe_members_during_rebuilds() {
        tokio::time::timeout(Duration::from_secs(5), async {
            for (start_rebuild, fail_rebuild, modalities) in [
                (false, false, None),
                (true, false, Some(serde_json::json!(["image"]))),
                (true, true, Some(serde_json::json!(["text", 1]))),
            ] {
                let (host, mut starts) = FakeHost::new();
                let mut controller = ModelDiscoveryController::new(host.clone());
                for id in [1, 2] {
                    controller.apply_added(instance_with_modalities(
                        id,
                        16,
                        Some(serde_json::json!(["text"])),
                    ));
                }
                controller.start_queued_builds();
                starts.recv().await.unwrap();
                host.release.add_permits(1);
                finish_build(&mut controller).await;
                let admissions = host.admissions.lock().unwrap()[0].clone();
                controller.apply_added(instance_with_modalities(
                    1,
                    16,
                    Some(serde_json::json!(["text", "audio"])),
                ));
                assert_eq!(*admissions.borrow(), vec![1, 2]);
                controller.start_queued_builds();
                assert!(starts.try_recv().is_err());
                if start_rebuild {
                    host.failures
                        .store(usize::from(fail_rebuild), Ordering::SeqCst);
                    controller.apply_added(instance_with_modalities(3, 16, None));
                    controller.start_queued_builds();
                    assert!(!starts.recv().await.unwrap().excludes_images);
                    if fail_rebuild {
                        host.release.add_permits(1);
                        finish_build(&mut controller).await;
                    }
                }
                controller.apply_added(instance_with_modalities(1, 16, modalities));
                assert_eq!(host.members(&group_key()).len(), 1);
                assert_eq!(*admissions.borrow(), vec![2]);
                assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
                let observation = host.inventory.snapshot().pop().unwrap().1;
                assert_eq!(observation.committed, HashSet::from([2]));
                if !start_rebuild || fail_rebuild {
                    controller.start_queued_builds();
                    assert!(!starts.recv().await.unwrap().excludes_images);
                }
                host.release.add_permits(1);
                finish_build(&mut controller).await;
                assert_eq!(
                    host.members(&group_key()).len(),
                    if start_rebuild { 3 } else { 2 }
                );
                assert!(admissions.has_changed().is_err());
                let observation = host.inventory.snapshot().pop().unwrap().1;
                assert!(observation.committed.contains(&1));
                assert!(observation.committed.contains(&2));
            }
        })
        .await
        .expect("modality cohort lifecycle timed out");
    }

    #[tokio::test]
    async fn contract_agreement_drives_the_fingerprint_and_survives_a_rolling_upgrade() {
        for video_defaults in [None, Some(serde_json::json!({"fps": 1}))] {
            let (host, mut starts) = FakeHost::new();
            let mut controller = ModelDiscoveryController::new(host.clone());
            let legacy = if video_defaults.is_some() {
                instance_with_contract(1, "same", "round_ties_even")
            } else {
                instance(1, "same")
            };
            let mut upgraded = instance_with_contract(2, "same", "round_ties_even");
            if let Some(defaults) = video_defaults {
                upgraded
                    .card
                    .runtime_config
                    .runtime_data
                    .insert("vllm_video_io_defaults".into(), defaults);
                upgraded.video_contract =
                    crate::watcher::qwen_video_contract_digest(&upgraded.card);
            }
            assert_eq!(legacy.card.mdcsum(), upgraded.card.mdcsum());
            assert_eq!(legacy.mdc_checksum, upgraded.mdc_checksum);

            controller.apply_added(legacy.clone());
            controller.apply_added(upgraded.clone());
            controller.start_queued_builds();
            let mixed_spec = starts.recv().await.unwrap();
            assert_eq!(mixed_spec.video_contract, legacy.video_contract);
            assert_eq!(mixed_spec.video_sampling, None);
            assert_eq!(
                mixed_spec.fingerprint,
                cohort_fingerprint(
                    &mixed_spec.mdc_checksum,
                    legacy.video_contract.as_deref(),
                    false,
                )
            );
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            assert_eq!(
                host.members(&group_key()),
                BTreeSet::from([legacy.key.clone(), upgraded.key.clone()])
            );
            let committed_admissions = host.admissions.lock().unwrap()[0].clone();
            assert_eq!(*committed_admissions.borrow(), vec![1, 2]);

            // Removing the last legacy worker changes membership and contract agreement
            // at once. Text service must keep running while the replacement is prepared.
            controller.apply_removed(&legacy.key);
            assert_eq!(
                host.members(&group_key()),
                BTreeSet::from([upgraded.key.clone()]),
                "the committed group must survive the upgrade's last legacy worker leaving"
            );
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
            let observation = host.inventory.snapshot().pop().unwrap().1;
            assert_eq!(observation.committed, HashSet::from([2]));
            // The retained pipeline keeps its channel and stops admitting the worker
            // that left, so it never routes to a worker that is gone.
            assert_eq!(*committed_admissions.borrow(), vec![2]);
            assert!(committed_admissions.has_changed().is_ok());

            controller.start_queued_builds();
            let upgraded_spec = starts.recv().await.unwrap();
            let observation = host.inventory.snapshot().pop().unwrap().1;
            assert_eq!(observation.state, WorkerGroupState::Pending);
            assert_eq!(observation.committed, HashSet::from([2]));
            assert_eq!(upgraded_spec.video_contract, upgraded.video_contract);
            assert_eq!(
                upgraded_spec.fingerprint,
                materialization_fingerprint(
                    &upgraded_spec.mdc_checksum,
                    upgraded.video_contract.as_deref(),
                    crate::watcher::video_sampling_digest(&upgraded.card).as_deref(),
                    false,
                )
            );
            host.release.add_permits(1);
            finish_build(&mut controller).await;

            // A retained commit is replaced in place, never committed a second time.
            assert_eq!(host.prepared_replacements.load(Ordering::SeqCst), 1);
            assert_eq!(host.members(&group_key()), BTreeSet::from([upgraded.key]));
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
        }
    }

    #[tokio::test]
    async fn sampling_upgrade_keeps_replacement_admitted_before_rebuild_starts() {
        for (old_defaults, new_defaults, shared_defaults) in [
            (None, serde_json::json!({"fps": 1}), None),
            (
                Some(serde_json::json!({"fps": 1})),
                serde_json::json!({"fps": 2}),
                None,
            ),
            (
                Some(serde_json::json!({"fps": 1})),
                serde_json::json!({"fps": 1, "uniform_sampling": true}),
                Some(serde_json::json!({"fps": 1.0})),
            ),
        ] {
            let (host, mut starts) = FakeHost::new();
            let mut controller = ModelDiscoveryController::new(host.clone());
            let mut legacy = instance_with_contract(1, "same", "round_ties_even");
            if let Some(defaults) = old_defaults {
                legacy
                    .card
                    .runtime_config
                    .runtime_data
                    .insert("vllm_video_io_defaults".into(), defaults);
            }
            let mut upgraded = instance_with_contract(2, "same", "round_ties_even");
            upgraded
                .card
                .runtime_config
                .runtime_data
                .insert("vllm_video_io_defaults".into(), new_defaults);
            assert_eq!(legacy.card.mdcsum(), upgraded.card.mdcsum());
            assert_eq!(legacy.video_contract, upgraded.video_contract);
            assert_eq!(
                cohort_video_sampling_defaults(&[legacy.clone(), upgraded.clone()]),
                shared_defaults
            );

            controller.apply_added(legacy.clone());
            controller.start_queued_builds();
            starts.recv().await.unwrap();
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            let admissions = host.admissions.lock().unwrap()[0].clone();

            controller.apply_added(upgraded.clone());
            assert_eq!(*admissions.borrow(), vec![1, 2]);
            assert_eq!(
                host.members(&group_key()),
                BTreeSet::from([legacy.key.clone(), upgraded.key.clone()])
            );
            assert_eq!(
                host.membership_admissions.lock().unwrap().last(),
                Some(&vec![1])
            );
            controller.apply_removed(&legacy.key);
            assert_eq!(*admissions.borrow(), vec![2]);
            assert_eq!(
                host.members(&group_key()),
                BTreeSet::from([upgraded.key.clone()])
            );
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
            assert_eq!(
                host.inventory.snapshot().pop().unwrap().1.committed,
                HashSet::from([2])
            );

            controller.start_queued_builds();
            let spec = starts.recv().await.unwrap();
            assert_eq!(spec.video_contract, upgraded.video_contract);
            assert_eq!(
                spec.video_sampling,
                crate::watcher::video_sampling_defaults(&upgraded.card)
            );
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            assert!(admissions.borrow().is_empty());
            assert_eq!(host.members(&group_key()), BTreeSet::from([upgraded.key]));
            assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn equal_numeric_rates_preserve_cohort_sampling_defaults() {
        let mut integer = instance_with_contract(1, "same", "round_ties_even");
        integer.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 1, "sampling_fps": 2, "max_fps": 3}),
        );
        let mut floating = instance_with_contract(2, "same", "round_ties_even");
        floating.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 1.0, "sampling_fps": 2.0, "max_fps": 3.0}),
        );
        let expected = Some(serde_json::json!({"fps": 1.0, "sampling_fps": 2.0, "max_fps": 3.0}));
        for members in [
            [integer.clone(), floating.clone()],
            [floating.clone(), integer.clone()],
        ] {
            assert_eq!(cohort_video_sampling_defaults(&members), expected);
            assert_eq!(
                cohort_video_sampling(&members),
                crate::watcher::video_sampling_digest(&integer.card)
            );
        }
        floating.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 1.5, "sampling_fps": 2.0, "max_fps": 3.0}),
        );
        assert_eq!(
            cohort_video_sampling_defaults(&[integer, floating]),
            Some(serde_json::json!({"sampling_fps": 2.0, "max_fps": 3.0}))
        );
    }

    #[tokio::test]
    async fn retained_adapter_conflict_keeps_only_surviving_workers() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let mut first = instance_with_contract(1, "same", "round_ties_even");
        first.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 1}),
        );
        let mut second = instance_with_contract(2, "same", "round_ties_even");
        second.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 1}),
        );
        let mut accepted = instance(2, "adapter");
        accepted.mcid.model_suffix = Some("accepted".into());
        accepted.key = accepted.mcid.to_path();
        controller.apply_added(first.clone());
        controller.apply_added(second.clone());
        controller.apply_added(accepted.clone());
        commit_next_build(&mut controller, &host, &mut starts).await;
        let admission = host.admissions.lock().unwrap()[0].clone();

        second.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 2}),
        );
        controller.apply_added(second.clone());
        let mut conflicting = instance(2, "adapter");
        conflicting.mcid.model_suffix = Some("conflicting".into());
        conflicting.key = conflicting.mcid.to_path();
        conflicting.card.display_name = "conflicting-alias".into();
        controller.apply_added(conflicting);
        controller.apply_removed(&first.key);

        assert_eq!(*admission.borrow(), vec![2]);
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([second.key.clone()])
        );
        assert_eq!(
            host.adapters(&group_key()),
            BTreeSet::from([accepted.key.clone()])
        );
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);

        commit_next_build(&mut controller, &host, &mut starts).await;
        assert!(admission.borrow().is_empty());
        assert_eq!(host.members(&group_key()), BTreeSet::from([second.key]));
        assert_eq!(host.adapters(&group_key()), BTreeSet::from([accepted.key]));
        assert_eq!(host.prepared_replacements.load(Ordering::SeqCst), 1);
        assert!(matches!(
            controller.groups[&group_key()].status,
            GroupStatus::Ready { .. }
        ));
    }

    #[tokio::test]
    async fn retained_membership_failure_withdraws_admissions_until_rebuild() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let mut legacy = instance_with_contract(1, "same", "round_ties_even");
        legacy.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 1}),
        );
        controller.apply_added(legacy);
        commit_next_build(&mut controller, &host, &mut starts).await;
        let admissions = host.admissions.lock().unwrap()[0].clone();

        let mut upgraded = instance_with_contract(2, "same", "round_ties_even");
        upgraded.card.runtime_config.runtime_data.insert(
            "vllm_video_io_defaults".into(),
            serde_json::json!({"fps": 2}),
        );
        host.replace_failures.store(2, Ordering::SeqCst);
        controller.apply_added(upgraded);
        assert!(admissions.borrow().is_empty());
        assert!(host.members(&group_key()).is_empty());
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);
        assert!(
            host.inventory
                .snapshot()
                .pop()
                .unwrap()
                .1
                .committed
                .is_empty()
        );

        commit_next_build(&mut controller, &host, &mut starts).await;
        assert_eq!(host.members(&group_key()).len(), 2);
        assert_eq!(*host.admissions.lock().unwrap()[1].borrow(), vec![1, 2]);
        assert!(admissions.borrow().is_empty());
        assert_eq!(host.prepared_replacements.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn republished_contract_withdraws_the_commit_it_no_longer_matches() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let worker = instance_with_contract(1, "same", "round_ties_even");
        let peer = instance_with_contract(2, "same", "round_ties_even");

        controller.apply_added(worker.clone());
        controller.apply_added(peer.clone());
        controller.start_queued_builds();
        let spec = starts.recv().await.unwrap();
        assert_eq!(
            spec.video_contract,
            Some(contract_digest("round_ties_even"))
        );
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.members(&group_key()).len(), 2);

        // The same instance ID republishes a different contract. The committed
        // pipeline expands video prompts with the old one, so it cannot be kept.
        let republished = instance_with_contract(1, "same", "legacy_ceil");
        assert_eq!(republished.key, worker.key);
        assert_ne!(republished.video_contract, worker.video_contract);
        assert!(controller.apply_added(republished));

        assert!(
            host.members(&group_key()).is_empty(),
            "a worker serving a contract it no longer publishes must lose its commit"
        );
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);

        // The cohort now disagrees, so the rebuild turns exact video routing off.
        controller.start_queued_builds();
        let rebuilt = starts.recv().await.unwrap();
        assert_eq!(rebuilt.video_contract, None);
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.prepared_replacements.load(Ordering::SeqCst), 0);
        assert_eq!(host.members(&group_key()).len(), 2);
    }

    #[tokio::test]
    async fn a_republished_contract_during_a_pending_rebuild_withdraws_the_retained_commit() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance_with_contract(1, "same", "round_ties_even");
        let second = instance_with_contract(2, "same", "round_ties_even");

        controller.apply_added(first.clone());
        controller.apply_added(second.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let committed_admissions = host.admissions.lock().unwrap()[0].clone();
        assert_eq!(*committed_admissions.borrow(), vec![1, 2]);

        // A worker without a contract joins, so the cohort stops agreeing and a
        // replacement with exact video routing off is queued. The commit built from
        // `round_ties_even` keeps serving while that replacement is prepared.
        let legacy = instance(3, "same");
        controller.apply_added(legacy.clone());
        assert_eq!(host.members(&group_key()).len(), 2);
        assert_eq!(*committed_admissions.borrow(), vec![1, 2]);
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);

        // Before that rebuild completes, a retained worker republishes a different
        // contract. The cohort still has no common contract, so the replacement's
        // fingerprint does not move -- but the retained pipeline still expands video
        // prompts with `round_ties_even`, which worker 1 no longer publishes.
        let republished = instance_with_contract(1, "same", "legacy_ceil");
        assert_eq!(republished.key, first.key);
        assert!(controller.apply_added(republished));

        assert!(
            host.members(&group_key()).is_empty(),
            "a retained pipeline must not keep serving a worker that republished a different contract"
        );
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);
        assert!(committed_admissions.borrow().is_empty());
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert!(observation.committed.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_republished_contract_during_a_failed_rebuild_withdraws_the_retained_commit() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance_with_contract(1, "same", "round_ties_even");
        let second = instance_with_contract(2, "same", "round_ties_even");

        controller.apply_added(first.clone());
        controller.apply_added(second.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let committed_admissions = host.admissions.lock().unwrap()[0].clone();
        assert_eq!(*committed_admissions.borrow(), vec![1, 2]);

        // A worker without a contract joins and the replacement build fails, so the
        // commit built from `round_ties_even` keeps serving across the retry.
        host.failures.store(1, Ordering::SeqCst);
        controller.apply_added(instance(3, "same"));
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.members(&group_key()).len(), 2);
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
        assert_eq!(*committed_admissions.borrow(), vec![1, 2]);
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert_eq!(observation.state, WorkerGroupState::MaterializationFailed);
        assert_eq!(observation.committed, HashSet::from([1, 2]));

        // A retained worker republishes a different contract while the failed rebuild
        // waits to retry. The retained pipeline still expands video prompts with
        // `round_ties_even`, so it cannot keep serving that worker.
        let republished = instance_with_contract(1, "same", "legacy_ceil");
        assert_eq!(republished.key, first.key);
        assert!(controller.apply_added(republished));

        assert!(
            host.members(&group_key()).is_empty(),
            "a failed rebuild must not keep a commit whose worker republished a different contract"
        );
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);
        assert!(committed_admissions.borrow().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_retained_pipeline_keeps_receiving_worker_updates_while_rebuilding() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance_with_contract(1, "same", "round_ties_even");
        let second = instance_with_contract(2, "same", "round_ties_even");
        let legacy = instance(3, "same");

        controller.apply_added(first.clone());
        controller.apply_added(second.clone());
        controller.apply_added(legacy.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let committed_admissions = host.admissions.lock().unwrap()[0].clone();
        assert_eq!(*committed_admissions.borrow(), vec![1, 2, 3]);

        // Dropping the legacy worker retains the commit and starts a rebuild that fails.
        host.failures.store(1, Ordering::SeqCst);
        controller.apply_removed(&legacy.key);
        assert_eq!(*committed_admissions.borrow(), vec![1, 2]);
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.members(&group_key()).len(), 2);

        // A worker leaving during the failed rebuild must still reach the retained
        // pipeline, or it keeps routing to a worker that is gone.
        controller.apply_removed(&second.key);
        assert_eq!(*committed_admissions.borrow(), vec![1]);
        assert!(committed_admissions.has_changed().is_ok());
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert_eq!(observation.committed, HashSet::from([1]));
        assert_eq!(
            observation.workers.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([1])
        );

        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.members(&group_key()), BTreeSet::from([first.key]));
        assert_eq!(host.prepared_replacements.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn membership_churn_keeps_one_build_and_commits_latest_members() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "same");
        let second = instance(2, "same");

        controller.apply_added(first.clone());
        controller.apply_added(second.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();

        controller.apply_removed(&first.key);
        host.release.add_permits(1);
        finish_build(&mut controller).await;

        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([second.key.clone()])
        );

        let third = instance(3, "same");
        controller.apply_added(third.clone());
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([second.key.clone(), third.key.clone()])
        );
        controller.apply_removed(&third.key);
        assert_eq!(host.members(&group_key()), BTreeSet::from([second.key]));
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn duplicate_and_in_place_mutation_preserve_first_valid_incarnation() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "first-spec");
        let mutation = instance(1, "different-spec");

        assert!(controller.apply_added(first.clone()));
        assert!(!controller.apply_added(first.clone()));
        assert!(!controller.apply_added(mutation));
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;

        assert_eq!(host.members(&group_key()), BTreeSet::from([first.key]));
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
    }

    /// Capability changes must refresh admission without replacing the MDC identity.
    #[tokio::test]
    async fn image_edits_capability_update_reconciles_without_changing_identity() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let legacy = instance(1, "same");
        controller.apply_added(legacy.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let admitted = host.admissions.lock().unwrap()[0].clone();

        let mut upgraded = legacy.clone();
        upgraded.card.user_data = Some(serde_json::json!({"image_edits": {
            "schema_version": 1, "max_input_images": 4
        }}));
        assert_eq!(legacy.mdc_checksum, upgraded.mdc_checksum);
        assert!(
            controller.apply_added(upgraded.clone()),
            "capability changes must not be suppressed as duplicate Added events"
        );
        assert!(!controller.apply_added(upgraded));
        assert_eq!(*admitted.borrow(), vec![1]);
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);

        // A legacy join stays admitted under the existing cohort rules. A
        // competing model identity remains outside this capability population.
        let peer = instance(2, "same");
        controller.apply_added(peer.clone());
        controller.apply_added(instance(99, "different"));
        assert_eq!(*admitted.borrow(), vec![1, 2]);
        controller.apply_removed(&peer.key);
        assert_eq!(*admitted.borrow(), vec![1]);
        assert!(controller.apply_added(legacy));
    }

    #[tokio::test]
    async fn systemone_serial_cohort_excludes_unsafe_workers_at_same_endpoint() {
        use dynamo_model_card::local_model::runtime_config::{
            SGLANG_GENERATE_CAPABILITY, SGLANG_SYSTEMONE_SERIAL_V1,
        };

        fn worker(id: u64, speculative: bool) -> DesiredInstance {
            let mut desired = instance(id, "same");
            let mut card = ModelDeploymentCard::with_name_only("model");
            card.source_path = Some("same".to_string());
            card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
            card.runtime_config.max_num_seqs = Some(1);
            card.runtime_config
                .runtime_data
                .insert(SGLANG_GENERATE_CAPABILITY.to_string(), true.into());
            card.runtime_config
                .runtime_data
                .insert(SGLANG_SYSTEMONE_SERIAL_V1.to_string(), true.into());
            if speculative {
                card.runtime_config
                    .runtime_data
                    .insert("spec_decode".to_string(), serde_json::json!({}));
            }
            desired.mdc_checksum = card.mdcsum().to_string();
            desired.card = card;
            desired
        }

        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let serial = worker(1, false);
        controller.apply_added(serial.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let unsafe_worker = worker(2, true);
        assert_eq!(unsafe_worker.endpoint_id, serial.endpoint_id);
        controller.apply_added(unsafe_worker);
        let compatible = worker(3, false);
        controller.apply_added(compatible.clone());
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([serial.key, compatible.key])
        );
        assert_eq!(*host.admissions.lock().unwrap()[0].borrow(), vec![1, 3]);
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn competing_cohorts_preserve_serving_until_complete_incumbent_drain() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let compatible = instance(1, "first-spec");
        controller.apply_added(compatible.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert!(!host.members(&group_key()).is_empty());

        let conflicting = instance(2, "second-spec");
        controller.apply_added(conflicting.clone());
        controller.apply_added(instance(3, "second-spec"));
        controller.apply_added(instance(4, "third-spec"));
        let old_admissions = host.admissions.lock().unwrap()[0].clone();
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([compatible.key.clone()])
        );
        assert_eq!(*old_admissions.borrow(), vec![1]);

        controller.apply_removed(&compatible.key);
        assert!(host.members(&group_key()).is_empty());
        assert!(old_admissions.borrow().is_empty());
        assert!(old_admissions.has_changed().is_err());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([conflicting.key, instance(3, "second-spec").key])
        );
        assert_eq!(*host.admissions.lock().unwrap()[1].borrow(), vec![2, 3]);
        assert!(old_admissions.borrow().is_empty());
    }

    #[tokio::test]
    async fn first_cohort_reserves_queued_and_active_construction() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "first-spec");
        let conflicting = instance(2, "second-spec");
        controller.apply_added(first.clone());
        controller.apply_added(conflicting.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();

        controller.apply_added(instance(3, "second-spec"));
        controller.apply_added(instance(4, "third-spec"));
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.members(&group_key()), BTreeSet::from([first.key]));
    }

    #[tokio::test]
    async fn final_removal_cancels_build_without_late_publication() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let only = instance(1, "spec");
        controller.apply_added(only.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();

        controller.apply_removed(&only.key);
        finish_build(&mut controller).await;

        assert!(host.members(&group_key()).is_empty());
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn recreated_group_rejects_prepared_result_from_prior_lifetime() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "same");

        controller.apply_added(first.clone());
        controller.start_queued_builds();
        let first_spec = starts.recv().await.unwrap();
        host.release.add_permits(1);
        let stale = controller.builds.join_next().await.unwrap().unwrap();
        controller.active_builds -= 1;

        controller.apply_removed(&first.key);
        controller.apply_added(first.clone());
        controller.start_queued_builds();
        let replacement_spec = starts.recv().await.unwrap();
        assert_ne!(first_spec.generation, replacement_spec.generation);

        controller.apply_build_result(stale);
        assert!(host.members(&group_key()).is_empty());
        assert_eq!(host.discarded.load(Ordering::SeqCst), 1);

        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.members(&group_key()), BTreeSet::from([first.key]));
    }

    #[tokio::test]
    async fn adapter_cards_neither_start_nor_keep_worker_sets_alive() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let mut adapter = instance(1, "adapter-spec");
        adapter.mcid.model_suffix = Some("adapter".to_string());
        adapter.key = adapter.mcid.to_path();

        controller.apply_added(adapter.clone());
        controller.start_queued_builds();
        assert!(starts.try_recv().is_err());

        let base = instance(1, "base-spec");
        controller.apply_added(base.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([base.key.clone()])
        );
        assert_eq!(
            host.adapters(&group_key()),
            BTreeSet::from([adapter.key.clone()])
        );
        controller.apply_removed(&adapter.key);
        assert!(host.adapters(&group_key()).is_empty());
        controller.apply_added(adapter.clone());
        assert_eq!(
            host.adapters(&group_key()),
            BTreeSet::from([adapter.key.clone()])
        );
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);

        let mut updated_adapter = adapter.clone();
        updated_adapter.projection_fingerprint = "updated-projection".to_string();
        assert!(controller.apply_added(updated_adapter));
        assert_eq!(
            host.adapter_projection(&group_key(), &adapter.key),
            Some("updated-projection".to_string())
        );
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);

        controller.apply_removed(&base.key);
        assert!(host.members(&group_key()).is_empty());
        assert!(host.adapters(&group_key()).is_empty());
        assert!(controller.desired.contains_key(&adapter.key));
        assert_eq!(host.removed_groups.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn failed_adapter_replacement_retains_safe_commit_and_retries_projection() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let base = instance(1, "base-spec");
        let mut adapter = instance(1, "adapter-spec");
        adapter.mcid.model_suffix = Some("adapter".to_string());
        adapter.key = adapter.mcid.to_path();

        controller.apply_added(adapter.clone());
        controller.apply_added(base);
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.adapter_projection(&group_key(), &adapter.key),
            Some("adapter-spec".to_string())
        );

        host.replace_failures.store(1, Ordering::SeqCst);
        let mut updated = adapter.clone();
        updated.projection_fingerprint = "updated".to_string();
        controller.apply_added(updated);
        assert_eq!(
            host.adapter_projection(&group_key(), &adapter.key),
            Some("adapter-spec".to_string())
        );
        assert_eq!(host.members(&group_key()).len(), 1);

        tokio::time::advance(Duration::from_secs(1)).await;
        controller.release_due_retries();
        assert_eq!(
            host.adapter_projection(&group_key(), &adapter.key),
            Some("updated".to_string())
        );
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn desired_change_retries_a_failed_build_immediately() {
        let (host, mut starts) = FakeHost::new();
        host.failures.store(1, Ordering::SeqCst);
        let mut controller = ModelDiscoveryController::new(host.clone());
        let desired = instance(1, "spec");
        controller.apply_added(desired.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert!(host.members(&group_key()).is_empty());

        let joined = instance(2, "spec");
        controller.apply_added(joined.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;

        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([desired.key, joined.key])
        );
        assert_eq!(host.starts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn snapshots_preserve_priority_and_recreated_cohorts_join_the_end() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "first");
        let second = instance(2, "second");
        let third = instance(3, "third");
        for member in [&first, &second, &third] {
            controller.apply_added(member.clone());
        }
        controller.apply_removed(&second.key);
        controller.apply_added(second.clone());
        controller.apply_reconciliation(
            ReconciliationResult {
                revision: controller.revision,
                instances: Ok([&second, &third, &first].map(discovery_instance).to_vec()),
            },
            &NamespaceFilter::Global,
        );

        // Snapshot order cannot promote a newcomer; disappearance resets priority.
        for incumbent in [&first, &third, &second] {
            controller.start_queued_builds();
            starts.recv().await.unwrap();
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            assert_eq!(
                host.members(&group_key()),
                BTreeSet::from([incumbent.key.clone()])
            );
            controller.apply_removed(&incumbent.key);
        }
        assert!(host.members(&group_key()).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn rejected_workers_and_adapters_cannot_reset_retry_or_change_publication() {
        for fail_at_commit in [false, true] {
            let (host, mut starts) = FakeHost::new();
            if fail_at_commit {
                host.commit_failures.store(1, Ordering::SeqCst);
            } else {
                host.failures.store(1, Ordering::SeqCst);
            }
            let mut controller = ModelDiscoveryController::new(host.clone());
            let incumbent = instance(1, "incumbent");
            let rejected = instance(2, "rejected");
            let mut adapter = instance(2, "adapter");
            adapter.mcid.model_suffix = Some("adapter".to_string());
            adapter.key = adapter.mcid.to_path();
            controller.apply_added(incumbent.clone());
            controller.start_queued_builds();
            starts.recv().await.unwrap();
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            assert!(host.members(&group_key()).is_empty());

            tokio::time::advance(Duration::from_millis(500)).await;
            controller.apply_added(rejected.clone());
            controller.apply_added(adapter.clone());
            controller.apply_removed(&rejected.key);
            controller.apply_added(rejected);
            adapter.projection_fingerprint = "updated".to_string();
            controller.apply_added(adapter.clone());
            let mut unrelated_adapter = instance(99, "adapter");
            unrelated_adapter.mcid.model_suffix = Some("unrelated-adapter".to_string());
            unrelated_adapter.key = unrelated_adapter.mcid.to_path();
            controller.apply_added(unrelated_adapter);
            controller.start_queued_builds();
            assert!(starts.try_recv().is_err());

            tokio::time::advance(Duration::from_millis(499)).await;
            controller.release_due_retries();
            controller.start_queued_builds();
            assert!(starts.try_recv().is_err());
            assert!(host.members(&group_key()).is_empty());

            tokio::time::advance(Duration::from_millis(1)).await;
            controller.release_due_retries();
            controller.start_queued_builds();
            starts.recv().await.unwrap();
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            assert_eq!(
                host.members(&group_key()),
                BTreeSet::from([incumbent.key.clone()])
            );
            assert!(host.adapters(&group_key()).is_empty());

            let mut admissions = host.admissions.lock().unwrap().last().unwrap().clone();
            admissions.borrow_and_update();
            // A publication attempt here would fail and withdraw the safe membership.
            host.replace_failures.store(1, Ordering::SeqCst);
            controller.apply_removed(&adapter.key);
            controller.apply_added(adapter);
            controller.apply_added(instance(3, "another-rejected"));
            controller.apply_removed(&instance(3, "another-rejected").key);
            assert_eq!(host.members(&group_key()), BTreeSet::from([incumbent.key]));
            assert!(!admissions.has_changed().unwrap());
            assert!(host.adapters(&group_key()).is_empty());
        }
    }

    #[tokio::test]
    async fn a_resync_replaces_the_desired_instances() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "spec");
        let second = instance(2, "spec");

        controller.apply_added(first.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([first.key.clone()])
        );

        controller.apply_event(
            DiscoveryEvent::Resync(vec![discovery_instance(&second)]),
            &NamespaceFilter::Global,
        );
        assert_eq!(host.members(&group_key()), BTreeSet::from([second.key]));
    }

    #[tokio::test]
    async fn a_list_that_predates_a_resync_cannot_revive_a_removed_instance() {
        let (host, _starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host);
        let first = instance(1, "spec");

        controller.apply_added(first.clone());
        // The periodic list starts here and captures `first` before its removal.
        let list_revision = controller.revision;
        controller.apply_removed(&first.key);
        controller.apply_event(DiscoveryEvent::Resync(Vec::new()), &NamespaceFilter::Global);
        controller.apply_reconciliation(
            ReconciliationResult {
                revision: list_revision,
                instances: Ok(vec![discovery_instance(&first)]),
            },
            &NamespaceFilter::Global,
        );
        assert!(controller.desired.is_empty());
    }

    #[tokio::test]
    async fn a_list_that_predates_a_resync_is_discarded_when_no_event_advanced_the_revision() {
        let (host, _starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host);
        let first = instance(1, "spec");

        // The periodic list starts here and captures `first`. Its registration and its
        // removal are then both lost to a backend buffer overflow, so no event reaches
        // the controller to advance the revision before the resync that follows.
        let list_revision = controller.revision;
        controller.apply_event(DiscoveryEvent::Resync(Vec::new()), &NamespaceFilter::Global);
        controller.apply_reconciliation(
            ReconciliationResult {
                revision: list_revision,
                instances: Ok(vec![discovery_instance(&first)]),
            },
            &NamespaceFilter::Global,
        );
        assert!(controller.desired.is_empty());
    }

    #[tokio::test]
    async fn reconciliation_repairs_missed_state_without_undoing_newer_events() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let first = instance(1, "spec");
        let second = instance(2, "spec");

        controller.apply_added(first.clone());
        let duplicate_revision = controller.revision;
        controller.apply_added(first.clone());
        controller.apply_reconciliation(
            ReconciliationResult {
                revision: duplicate_revision,
                instances: Ok(Vec::new()),
            },
            &NamespaceFilter::Global,
        );
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([first.key.clone()])
        );

        let snapshot_revision = controller.revision;
        controller.apply_removed(&first.key);
        controller.apply_added(second.clone());
        controller.apply_reconciliation(
            ReconciliationResult {
                revision: snapshot_revision,
                instances: Ok(vec![discovery_instance(&first)]),
            },
            &NamespaceFilter::Global,
        );

        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([second.key.clone()])
        );

        let repair_revision = controller.revision;
        controller.apply_reconciliation(
            ReconciliationResult {
                revision: repair_revision,
                instances: Ok(vec![discovery_instance(&first)]),
            },
            &NamespaceFilter::Global,
        );
        assert_eq!(host.members(&group_key()), BTreeSet::from([first.key]));
    }

    #[tokio::test]
    async fn inventory_tracks_rejected_newcomers_succession_and_final_removal() {
        let (host, mut starts) = FakeHost::new();
        let mut controller = ModelDiscoveryController::new(host.clone());
        let incumbent = instance(1, "first");
        let newcomer = instance(2, "second");
        controller.apply_added(incumbent.clone());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;

        controller.apply_added(newcomer.clone());
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert_eq!(observation.state, WorkerGroupState::Ready);
        assert_eq!(observation.workers.len(), 2);
        assert_eq!(observation.committed, HashSet::from([1]));
        assert_eq!(observation.checksum_mismatches, HashSet::from([2]));
        assert_eq!(
            host.members(&group_key()),
            BTreeSet::from([incumbent.key.clone()])
        );
        assert_eq!(host.starts.load(Ordering::SeqCst), 1);

        controller.apply_removed(&newcomer.key);
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert_eq!(observation.workers.len(), 1);
        assert_eq!(observation.committed, HashSet::from([1]));
        assert!(observation.checksum_mismatches.is_empty());
        controller.apply_added(newcomer.clone());
        controller.apply_removed(&incumbent.key);
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert_eq!(observation.state, WorkerGroupState::Pending);
        assert_eq!(
            observation.workers.keys().copied().collect::<HashSet<_>>(),
            HashSet::from([2])
        );
        assert!(observation.committed.is_empty());
        assert!(observation.checksum_mismatches.is_empty());
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        assert_eq!(host.inventory.snapshot()[0].1.committed, HashSet::from([2]));

        controller.apply_removed(&newcomer.key);
        assert!(host.inventory.snapshot().is_empty());
    }

    #[tokio::test]
    async fn inventory_reflects_each_frontends_first_observed_cohort() {
        for (first_id, rejected_id) in [(1, 2), (2, 1)] {
            let (host, mut starts) = FakeHost::new();
            let mut controller = ModelDiscoveryController::new(host.clone());
            controller.apply_added(instance(first_id, &format!("spec-{first_id}")));
            controller.apply_added(instance(rejected_id, &format!("spec-{rejected_id}")));
            let observation = host.inventory.snapshot().pop().unwrap().1;
            assert_eq!(observation.state, WorkerGroupState::Pending);
            assert!(observation.committed.is_empty());
            assert_eq!(
                observation.checksum_mismatches,
                HashSet::from([rejected_id])
            );
            controller.start_queued_builds();
            starts.recv().await.unwrap();
            host.release.add_permits(1);
            finish_build(&mut controller).await;
            let observation = host.inventory.snapshot().pop().unwrap().1;
            assert_eq!(observation.state, WorkerGroupState::Ready);
            assert_eq!(observation.committed, HashSet::from([first_id]));
            assert_eq!(
                observation.checksum_mismatches,
                HashSet::from([rejected_id])
            );
        }
    }

    #[tokio::test]
    async fn inventory_keeps_checksum_rejection_separate_from_build_failure() {
        let (host, mut starts) = FakeHost::new();
        host.failures.store(1, Ordering::SeqCst);
        let mut controller = ModelDiscoveryController::new(host.clone());
        controller.apply_added(instance(1, "first"));
        controller.apply_added(instance(2, "second"));
        controller.start_queued_builds();
        starts.recv().await.unwrap();
        host.release.add_permits(1);
        finish_build(&mut controller).await;
        let observation = host.inventory.snapshot().pop().unwrap().1;
        assert_eq!(observation.state, WorkerGroupState::MaterializationFailed);
        assert!(observation.committed.is_empty());
        assert_eq!(observation.checksum_mismatches, HashSet::from([2]));
    }

    #[tokio::test]
    async fn inventory_preserves_encode_topology_and_generation_timing_attribution() {
        use dynamo_model_card::model_type::ModelType;
        use dynamo_router_protocol::worker_type::WorkerType;

        for (capabilities, timing_type) in [
            (ModelType::Chat, "decode"),
            (ModelType::Completions, "decode"),
            (ModelType::empty(), "encode"),
        ] {
            let (host, _) = FakeHost::new();
            let mut controller = ModelDiscoveryController::new(host.clone());
            let mut worker = instance(1, "encode");
            worker.card.worker_type = Some(WorkerType::Encode);
            worker.card.model_type = capabilities;
            worker.mdc_checksum = worker.card.mdcsum().to_string();
            controller.apply_added(worker);
            let observation = host.inventory.snapshot().pop().unwrap().1;
            assert_eq!(observation.worker_type, "encode");
            assert_eq!(observation.model_type, capabilities);
            assert_eq!(observation.metric_worker_type(), timing_type);
        }
    }
}
