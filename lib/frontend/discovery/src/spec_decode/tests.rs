// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use dynamo_model_card::checked_file::CheckedFile;
use dynamo_model_card::spec_decode::{SpecDecodeRegistration, registered_needs};
use dynamo_router_host::prefill_router::PrefillRouterLifecycle;
use dynamo_router_host::worker_set_target::{CommittedWorkerSetTarget, WorkerSetTarget};
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::{DistributedRuntime, Runtime};
use serde_json::json;
use tokio::sync::watch;

use super::*;

type LinkSummary = (SpecDecodeOrder, String, Vec<(DraftStage, String)>);

/// A target's prefill router: records its links and reports a fixed pairing.
#[derive(Default)]
struct Hop {
    link: parking_lot::Mutex<Option<LinkSummary>>,
    changes: parking_lot::Mutex<usize>,
    paired: parking_lot::Mutex<Option<bool>>,
    /// Its frontend chooses a draft prefill server per session.
    draft_prefill: bool,
}

impl PrefillRouterLifecycle for Hop {
    fn set_target(&self, _: Option<WorkerSetTarget>) {}

    fn available_worker_ids_for(&self, _: &str, _: &EndpointId) -> Option<HashSet<u64>> {
        None
    }

    fn set_spec_decode_link(&self, link: Option<SpecDecodeLink>) -> bool {
        let summary = link.map(|link| {
            (
                link.order,
                link.draft_model,
                link.sets
                    .iter()
                    .map(|set| (set.stage, set.target.group.clone()))
                    .collect(),
            )
        });
        let mut current = self.link.lock();
        if *current == summary {
            return false;
        }
        *current = summary;
        *self.changes.lock() += 1;
        true
    }

    fn spec_decode_ready(&self) -> Option<bool> {
        *self.paired.lock()
    }

    fn spec_decode_chooses_draft_prefill(&self) -> bool {
        self.draft_prefill
    }
}

fn spec_card(
    name: &str,
    worker_type: WorkerType,
    role: &str,
    draft_model: Option<&str>,
    block: serde_json::Value,
) -> ModelDeploymentCard {
    let mut card = ModelDeploymentCard::with_name_only(name);
    card.worker_type = Some(worker_type);
    card.runtime_config.decode_first = block["order"] == "decode_first";
    SpecDecodeRegistration {
        model_role: Some(role.into()),
        draft_model: draft_model.map(Into::into),
        block: Some(block),
        draft_decoder: None,
    }
    .apply_to_card(&mut card)
    .unwrap();
    card.needs = registered_needs(&card, worker_type, default_needs(worker_type));
    card
}

fn default_needs(worker_type: WorkerType) -> Vec<Vec<WorkerType>> {
    match worker_type {
        WorkerType::Decode => vec![vec![WorkerType::Prefill]],
        WorkerType::Prefill => vec![vec![WorkerType::Decode]],
        _ => Vec::new(),
    }
}

fn target_card(order: &str) -> ModelDeploymentCard {
    spec_card(
        "target",
        WorkerType::Decode,
        "target",
        Some("draft"),
        json!({"version": 1, "order": order}),
    )
}

/// A session target's card, with the context length its decoders register.
fn session_target_card() -> ModelDeploymentCard {
    let mut card = target_card("session");
    card.runtime_config.context_length = Some(4096);
    card
}

fn draft_card(worker_type: WorkerType) -> ModelDeploymentCard {
    spec_card("draft", worker_type, "draft", None, json!({"version": 1}))
}

fn plain_card(name: &str, worker_type: WorkerType) -> ModelDeploymentCard {
    let mut card = ModelDeploymentCard::with_name_only(name);
    card.worker_type = Some(worker_type);
    card.needs = default_needs(worker_type);
    card
}

struct Fixture {
    drt: DistributedRuntime,
    live: Vec<watch::Sender<Vec<u64>>>,
    admissions: Vec<watch::Sender<Vec<u64>>>,
}

impl Fixture {
    async fn new() -> Self {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        Self {
            drt,
            live: Vec::new(),
            admissions: Vec::new(),
        }
    }

    /// A committed worker set on `namespace.component.generate` with `workers` live workers.
    fn worker_set(
        &mut self,
        namespace: &str,
        component: &str,
        card: ModelDeploymentCard,
        workers: usize,
    ) -> WorkerSet {
        let endpoint = self
            .drt
            .namespace(namespace)
            .unwrap()
            .component(component)
            .unwrap()
            .endpoint("generate");
        let ids = (1..=workers as u64).collect::<Vec<_>>();
        let (live, live_rx) = watch::channel(ids.clone());
        let (admissions, admitted_ids) = watch::channel(ids);
        self.live.push(live);
        self.admissions.push(admissions);
        let mut worker_set =
            WorkerSet::new(namespace.into(), card.mdcsum().to_string(), card.clone());
        worker_set.set_instance_watcher(live_rx);
        worker_set.set_topology_target(CommittedWorkerSetTarget {
            endpoint: endpoint.clone(),
            group: endpoint.id().to_string(),
            generation: 1,
            card: Arc::new(card),
            admitted_ids,
            excludes_images: false,
        });
        worker_set
    }
}

fn commit(manager: &ModelManager, worker_set: WorkerSet) -> String {
    let group = worker_set.endpoint_id().unwrap().to_string();
    let card = worker_set.card().clone();
    manager
        .commit_discovery_group(
            &group,
            &group,
            worker_set,
            vec![(format!("{group}/1"), card)],
            Vec::new(),
        )
        .unwrap();
    group
}

#[test]
fn cards_with_bad_blocks_are_refused_and_unknown_versions_are_no_block() {
    let mut card = target_card("decode_first");
    check_card(&card).unwrap();

    card.runtime_config.decode_first = false;
    let error = check_card(&card).unwrap_err().to_string();
    assert!(error.contains("model 'target'"), "{error}");
    assert!(error.contains("decode_first"), "{error}");

    card.disagg_spec_decode = Some(json!({"version": 1, "order": "later"}));
    assert!(check_card(&card).is_err());
    card.disagg_spec_decode = Some(json!({"order": "decode_first"}));
    assert!(check_card(&card).is_err());

    // An unknown version is no block: the decode_first agreement no longer applies, and the
    // set is no target.
    card.disagg_spec_decode = Some(json!({"version": 99, "order": "session"}));
    check_card(&card).unwrap();
    check_card(&card).unwrap();
    assert_eq!(target_order(&card), None);
}

#[tokio::test]
async fn draft_models_stay_out_of_the_catalog() {
    let mut fixture = Fixture::new().await;
    let manager = ModelManager::new();
    commit(
        &manager,
        fixture.worker_set("ns", "decode", target_card("decode_first"), 1),
    );
    commit(
        &manager,
        fixture.worker_set("ns", "draft_prefill", draft_card(WorkerType::Prefill), 1),
    );

    assert!(manager.get_committed_model("target").is_some());
    assert!(manager.get_committed_model("draft").is_none());
    assert!(!manager.has_registered_model("draft"));
    assert!(!manager.model_display_names().contains("draft"));
    assert!(
        manager
            .registered_model_readiness()
            .iter()
            .all(|(name, _)| name != "draft")
    );
    assert!(
        manager
            .get_model_cards()
            .iter()
            .all(|card| !card.is_spec_decode_draft()),
        "the draft's cards are hidden too"
    );
    // Discovery still holds the draft model, for linking.
    let draft = manager
        .get_model("draft")
        .expect("discovery keeps the draft");
    assert!(!draft.is_displayable());
    assert!(hides_model(&draft));

    // A model with any set that is not a draft set stays visible.
    commit(
        &manager,
        fixture.worker_set(
            "other",
            "agg",
            plain_card("draft", WorkerType::Aggregated),
            1,
        ),
    );
    assert!(manager.get_committed_model("draft").is_some());
}

#[tokio::test]
async fn links_follow_changes_to_either_model() {
    let mut fixture = Fixture::new().await;
    let manager = ModelManager::new();
    let hop = Arc::new(Hop::default());
    let mut target = fixture.worker_set("ns", "decode", target_card("decode_first"), 1);
    target.prefill_router = Some(hop.clone());
    let target_group = commit(&manager, target);
    assert_eq!(
        *hop.link.lock(),
        Some((SpecDecodeOrder::DecodeFirst, "draft".into(), Vec::new())),
        "linked before the draft model has a set"
    );

    let prefill = commit(
        &manager,
        fixture.worker_set("ns", "draft_prefill", draft_card(WorkerType::Prefill), 1),
    );
    let linked = Some((
        SpecDecodeOrder::DecodeFirst,
        "draft".into(),
        vec![(DraftStage::Prefill, prefill.clone())],
    ));
    assert_eq!(*hop.link.lock(), linked);

    // Sets the decode-first link does not use: an adapter, a draft set in another namespace,
    // and a target-model prefill set.
    let changes = *hop.changes.lock();
    commit(
        &manager,
        fixture.worker_set("ns", "adapter", draft_card(WorkerType::Decode), 1),
    );
    commit(
        &manager,
        fixture.worker_set(
            "elsewhere",
            "draft_prefill",
            draft_card(WorkerType::Prefill),
            1,
        ),
    );
    commit(
        &manager,
        fixture.worker_set(
            "ns",
            "prefill",
            plain_card("target", WorkerType::Prefill),
            1,
        ),
    );
    assert_eq!(*hop.link.lock(), linked);
    assert_eq!(*hop.changes.lock(), changes, "unrelated sets do not relink");

    // Two draft prefill sets: bind neither.
    let second = commit(
        &manager,
        fixture.worker_set("ns", "draft_prefill_2", draft_card(WorkerType::Prefill), 1),
    );
    assert_eq!(
        *hop.link.lock(),
        Some((SpecDecodeOrder::DecodeFirst, "draft".into(), Vec::new()))
    );
    manager.remove_discovery_group(&second).unwrap();
    assert_eq!(*hop.link.lock(), linked);

    // The draft model's last prefill set leaves.
    manager.remove_discovery_group(&prefill).unwrap();
    assert_eq!(
        *hop.link.lock(),
        Some((SpecDecodeOrder::DecodeFirst, "draft".into(), Vec::new()))
    );

    // Removing the target unlinks its router.
    manager.remove_discovery_group(&target_group).unwrap();
    assert_eq!(*hop.link.lock(), None);

    // A session target binds the adapter set.
    let session_hop = Arc::new(Hop::default());
    let mut session = fixture.worker_set("ns", "session_decode", target_card("session"), 1);
    session.prefill_router = Some(session_hop.clone());
    commit(&manager, session);
    let adapters = manager
        .get_model("draft")
        .unwrap()
        .worker_sets()
        .into_iter()
        .find(|worker_set| {
            worker_set.namespace() == "ns"
                && worker_set.card().worker_type == Some(WorkerType::Decode)
        })
        .unwrap()
        .endpoint_id()
        .unwrap()
        .to_string();
    assert_eq!(
        *session_hop.link.lock(),
        Some((
            SpecDecodeOrder::Session,
            "draft".into(),
            vec![(DraftStage::Adapter, adapters)]
        ))
    );
}

/// A session target binds the draft model's draft prefill servers only when its frontend
/// chooses one per session.
#[tokio::test]
async fn session_targets_bind_draft_prefill_servers_with_the_flag() {
    for draft_prefill in [false, true] {
        let mut fixture = Fixture::new().await;
        let manager = ModelManager::new();
        let adapters = commit(
            &manager,
            fixture.worker_set("ns", "adapter", draft_card(WorkerType::Decode), 1),
        );
        let servers = commit(
            &manager,
            fixture.worker_set("ns", "draft_prefill", draft_card(WorkerType::Prefill), 1),
        );
        let hop = Arc::new(Hop {
            draft_prefill,
            ..Default::default()
        });
        let mut session = fixture.worker_set("ns", "decode", target_card("session"), 1);
        session.prefill_router = Some(hop.clone());
        commit(&manager, session);
        let mut sets = vec![(DraftStage::Adapter, adapters)];
        if draft_prefill {
            sets.push((DraftStage::Prefill, servers));
        }
        assert_eq!(
            *hop.link.lock(),
            Some((SpecDecodeOrder::Session, "draft".into(), sets)),
            "draft_prefill={draft_prefill}"
        );
    }
}

#[tokio::test]
async fn decode_first_targets_are_ready_without_prefill() {
    let mut fixture = Fixture::new().await;
    for decoder_needs in [None, Some(vec![vec![WorkerType::Prefill]])] {
        let model = Model::new("target".into());
        let mut card = target_card("decode_first");
        assert!(card.needs.is_empty(), "registered with no prefill peer");
        if let Some(needs) = decoder_needs {
            // A registration path that kept the default.
            card.needs = needs;
        }
        model.add_worker_set(
            "decode".into(),
            Arc::new(fixture.worker_set("ns", "decode", card, 1)),
        );
        assert!(model.is_workers_ready("ns"), "ready with decoders alone");

        // A target prefill set with no live worker is optional too.
        model.add_worker_set(
            "prefill".into(),
            Arc::new(fixture.worker_set(
                "ns",
                "prefill",
                plain_card("target", WorkerType::Prefill),
                0,
            )),
        );
        assert!(model.is_workers_ready("ns"));
        assert!(model.namespace_readiness().ready);

        model.remove_worker_set("decode");
        assert!(!model.is_workers_ready("ns"), "not without decoders");
    }

    // Plain decode-first still needs its prefill peer.
    let model = Model::new("plain".into());
    let mut card = plain_card("plain", WorkerType::Decode);
    card.runtime_config.decode_first = true;
    model.add_worker_set(
        "decode".into(),
        Arc::new(fixture.worker_set("ns", "decode", card, 1)),
    );
    model.add_worker_set(
        "prefill".into(),
        Arc::new(fixture.worker_set("ns", "prefill", plain_card("plain", WorkerType::Prefill), 0)),
    );
    assert!(!model.is_workers_ready("ns"));

    // A block at an unknown version is no block: the decoders need prefill as before.
    let model = Model::new("unknown".into());
    let mut card = target_card("decode_first");
    card.disagg_spec_decode = Some(json!({"version": 99, "order": "decode_first"}));
    card.needs = registered_needs(&card, WorkerType::Decode, default_needs(WorkerType::Decode));
    assert_eq!(card.needs, default_needs(WorkerType::Decode));
    model.add_worker_set(
        "decode".into(),
        Arc::new(fixture.worker_set("ns", "decode", card, 1)),
    );
    assert!(!model.is_workers_ready("ns"));
}

#[tokio::test]
async fn session_targets_need_a_paired_adapter() {
    let mut fixture = Fixture::new().await;
    let model = Model::new("target".into());
    let hop = Arc::new(Hop::default());
    let mut decode = fixture.worker_set("ns", "decode", session_target_card(), 1);
    decode.prefill_router = Some(hop.clone());
    model.add_worker_set("decode".into(), Arc::new(decode));
    model.add_worker_set(
        "prefill".into(),
        Arc::new(fixture.worker_set(
            "ns",
            "prefill",
            plain_card("target", WorkerType::Prefill),
            1,
        )),
    );

    for paired in [None, Some(false)] {
        *hop.paired.lock() = paired;
        assert!(!model.is_workers_ready("ns"));
        let readiness = model.namespace_readiness();
        assert!(!readiness.ready);
        assert_eq!(
            readiness.namespaces["ns"].reason.as_deref(),
            Some("no live draft adapter is paired with a live target decoder")
        );
    }
    *hop.paired.lock() = Some(true);
    assert!(model.is_workers_ready("ns"));

    // Target prefill is still required, as today.
    let fixture_prefill = fixture.worker_set(
        "ns",
        "prefill",
        plain_card("target", WorkerType::Prefill),
        0,
    );
    model.add_worker_set("prefill".into(), Arc::new(fixture_prefill));
    assert!(!model.is_workers_ready("ns"));
    let readiness = model.namespace_readiness();
    assert_eq!(
        readiness.namespaces["ns"].reason.as_deref(),
        Some("missing worker types: prefill")
    );
}

/// A session target whose card gives no context length is not ready, paired or not, and says
/// why.
#[tokio::test]
async fn session_targets_need_a_context_length() {
    let mut fixture = Fixture::new().await;
    let model = Model::new("target".into());
    let hop = Arc::new(Hop::default());
    *hop.paired.lock() = Some(true);
    let mut decode = fixture.worker_set("ns", "decode", target_card("session"), 1);
    decode.prefill_router = Some(hop.clone());
    model.add_worker_set("decode".into(), Arc::new(decode));
    model.add_worker_set(
        "prefill".into(),
        Arc::new(fixture.worker_set(
            "ns",
            "prefill",
            plain_card("target", WorkerType::Prefill),
            1,
        )),
    );
    assert!(!model.is_workers_ready("ns"));
    let readiness = model.namespace_readiness();
    assert!(!readiness.ready);
    assert_eq!(
        readiness.namespaces["ns"].reason.as_deref(),
        Some("the session target's card gives no context length")
    );

    let mut decode = fixture.worker_set("ns", "decode", session_target_card(), 1);
    decode.prefill_router = Some(hop);
    model.add_worker_set("decode".into(), Arc::new(decode));
    assert!(model.is_workers_ready("ns"));
}

/// What a target decode set's card gives its prefill router: the context length, from the
/// runtime config or else the architecture, and whether its decoders take a release request.
#[test]
fn a_target_card_gives_its_context_length_and_whether_it_takes_a_release() {
    let mut card = target_card("session");
    assert_eq!(context_length(&card), None);
    assert!(!takes_release(&card));
    card.architectural_max_context_length = Some(2048);
    assert_eq!(context_length(&card), Some(2048));
    card.runtime_config.context_length = Some(4096);
    assert_eq!(context_length(&card), Some(4096));

    let releasing = spec_card(
        "target",
        WorkerType::Decode,
        "target",
        Some("draft"),
        json!({"version": 1, "order": "session", "release_only": true}),
    );
    assert!(takes_release(&releasing));
    // Read leniently: anything but `true` is no capability.
    let lenient = spec_card(
        "target",
        WorkerType::Decode,
        "target",
        Some("draft"),
        json!({"version": 1, "order": "session", "release_only": "yes"}),
    );
    check_card(&lenient).unwrap();
    assert!(!takes_release(&lenient));
}

/// A session target's sampling values come from its card's copy of `generation_config.json`.
/// A card without one, a file that is not JSON, and a value of another type give none.
#[tokio::test]
async fn a_session_target_takes_its_sampling_values_from_its_generation_config() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("generation_config.json");
    let config = |contents: &str| {
        std::fs::write(&path, contents).unwrap();
        Some(GenerationConfig::HfGenerationConfigJson(
            CheckedFile::from_disk(&path).unwrap(),
        ))
    };
    let mut card = target_card("session");
    assert_eq!(sampling_defaults(&card).await, SamplingDefaults::default());

    card.gen_config =
        config(r#"{"do_sample": true, "temperature": 0.6, "top_p": 0.95, "top_k": 20}"#);
    assert_eq!(
        sampling_defaults(&card).await,
        SamplingDefaults {
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
        }
    );
    // An integer temperature is a number too.
    card.gen_config = config(r#"{"temperature": 1, "top_p": "0.9", "top_k": 2.5}"#);
    assert_eq!(
        sampling_defaults(&card).await,
        SamplingDefaults {
            temperature: Some(1.0),
            ..Default::default()
        }
    );
    card.gen_config = config("not json");
    assert_eq!(sampling_defaults(&card).await, SamplingDefaults::default());
}
