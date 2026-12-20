// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated speculative decoding in discovery.
//!
//! - **Card checks.** A card whose `disagg_spec_decode` block is malformed, or whose `order`
//!   disagrees with `decode_first`, is refused. A block at a version this frontend does not
//!   know counts as no block; it is logged once per model and version.
//! - **Hiding.** A model whose every worker set says `model_role: "draft"` is a draft model.
//!   It stays out of the published catalog, so no listing shows it and a request naming it
//!   gets 404. Its worker sets still serve its targets.
//! - **Linking.** The prefill router of each target decode set gets its draft model's sets in
//!   the same namespace: the prefill set for `decode_first`, the adapter set for `session`.
//!   With several candidate sets for one stage it gets none, as the one-to-one prefill rule
//!   does.
//! - **Readiness.** A `decode_first` target is ready once its decoders are; prefill, the
//!   target's or the draft's, is optional. A `session` target also needs a context length in
//!   its card, which fills a request's open `max_tokens`, and its prefill router to see a live
//!   adapter paired with a live target decoder.
//! - **Sampling values.** A `session` target's prefill router fills the temperature, `top_p`
//!   and `top_k` a request leaves open with those of the target's `generation_config.json`, as
//!   vLLM does by default, so that the draft decoder samples with them too.

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use dashmap::DashMap;
use dynamo_model_card::model_card::{GenerationConfig, ModelDeploymentCard};
use dynamo_model_card::spec_decode::{BLOCK_KEY, BLOCK_VERSION, SpecDecodeOrder};
use dynamo_router_host::PrefillRouter;
use dynamo_router_host::prefill_router::{
    DraftSetTarget, DraftStage, SamplingDefaults, SpecDecodeLink, SpecDecodeSettings,
    TargetDecoders,
};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::component::{Client, Endpoint};

use crate::{Model, ModelManager, WorkerSet};

/// Refuse a card the frontend cannot use, and log a block at an unknown version once.
pub(crate) fn check_card(card: &ModelDeploymentCard) -> anyhow::Result<()> {
    let keys = card
        .spec_decode()
        .map_err(|error| anyhow::anyhow!("model '{}': {error}", card.name()))?;
    if let Some(version) = keys.unknown_version {
        log_unknown_version_once(card.name(), version);
    }
    Ok(())
}

fn log_unknown_version_once(model: &str, version: u64) {
    static LOGGED: OnceLock<parking_lot::Mutex<HashSet<(String, u64)>>> = OnceLock::new();
    let first = LOGGED
        .get_or_init(Default::default)
        .lock()
        .insert((model.to_string(), version));
    if first {
        tracing::warn!(
            model,
            version,
            supported_version = BLOCK_VERSION,
            "Ignoring a {BLOCK_KEY} block at an unknown version; its workers are served as if \
             they had no block"
        );
    }
}

/// The setting a target decode set's cards pick, or `None` for any other set.
fn target_order(card: &ModelDeploymentCard) -> Option<SpecDecodeOrder> {
    if card.draft_model.is_none() || card.worker_type != Some(WorkerType::Decode) {
        return None;
    }
    card.spec_decode()
        .ok()?
        .target_link()
        .map(|(order, _)| order)
}

/// Whether worker sets make up a draft model: there is at least one, and each says
/// `model_role: "draft"`.
pub(crate) fn is_draft_model<'a>(worker_sets: impl IntoIterator<Item = &'a WorkerSet>) -> bool {
    let mut any = false;
    for worker_set in worker_sets {
        if !worker_set.card().is_spec_decode_draft() {
            return false;
        }
        any = true;
    }
    any
}

/// Whether a published catalog leaves a model out: clients never reach a draft model.
pub(crate) fn hides_model(model: &Model) -> bool {
    is_draft_model(model.worker_sets().iter().map(Arc::as_ref))
}

/// The context length a target's card gives; `None` when it gives none.
fn context_length(card: &ModelDeploymentCard) -> Option<u32> {
    Some(card.effective_context_length()).filter(|length| *length > 0)
}

/// Whether a Topology B target's decoders take a release request: their card says
/// `release_only: true`.
fn takes_release(card: &ModelDeploymentCard) -> bool {
    card.spec_decode().is_ok_and(|keys| keys.takes_release())
}

/// The temperature, `top_p` and `top_k` a target's `generation_config.json` gives, read from the
/// card's copy, which discovery has downloaded. A card without the file, a file it cannot read,
/// and a value of another type give none.
async fn sampling_defaults(card: &ModelDeploymentCard) -> SamplingDefaults {
    let Some(GenerationConfig::HfGenerationConfigJson(file)) = card.gen_config.as_ref() else {
        return SamplingDefaults::default();
    };
    let Some(path) = file.path() else {
        return SamplingDefaults::default();
    };
    let config = async {
        let bytes = tokio::fs::read(path).await?;
        anyhow::Ok(serde_json::from_slice::<serde_json::Value>(&bytes)?)
    };
    match config.await {
        Ok(config) => sampling_values(&config),
        Err(error) => {
            tracing::warn!(
                model = card.name(),
                path = %path.display(),
                %error,
                "Cannot read a session target's generation_config.json: the temperature, top_p \
                 and top_k a request leaves open stay open, so the draft decoder may sample with \
                 other values than the target"
            );
            SamplingDefaults::default()
        }
    }
}

/// The temperature, `top_p` and `top_k` of a generation config.
fn sampling_values(config: &serde_json::Value) -> SamplingDefaults {
    let float = |key: &str| config.get(key)?.as_f64().map(|value| value as f32);
    SamplingDefaults {
        temperature: float("temperature"),
        top_p: float("top_p"),
        top_k: config
            .get("top_k")
            .and_then(serde_json::Value::as_i64)
            .and_then(|value| i32::try_from(value).ok()),
    }
}

/// Make a target decode set's prefill router bind its draft model's sets. Does nothing for any
/// other set.
pub(crate) async fn enable_target(
    router: &Arc<PrefillRouter>,
    card: &ModelDeploymentCard,
    manager: &ModelManager,
    endpoint: &Endpoint,
    client: &Client,
    settings: SpecDecodeSettings,
) -> anyhow::Result<()> {
    let Some(order) = target_order(card) else {
        return Ok(());
    };
    let context_length = context_length(card);
    if order == SpecDecodeOrder::Session && context_length.is_none() {
        log_no_context_length_once(card.name());
    }
    let sampling_defaults = if order == SpecDecodeOrder::Session {
        sampling_defaults(card).await
    } else {
        SamplingDefaults::default()
    };
    let configs = manager
        .get_or_create_runtime_config_watcher(endpoint)
        .await?;
    router.enable_spec_decode(
        TargetDecoders {
            endpoint_id: endpoint.id(),
            live: client.instance_avail_watcher(),
            configs,
            context_length,
            takes_release: takes_release(card),
            sampling_defaults,
        },
        settings,
    );
    Ok(())
}

fn log_no_context_length_once(model: &str) {
    static LOGGED: OnceLock<parking_lot::Mutex<HashSet<String>>> = OnceLock::new();
    let first = LOGGED
        .get_or_init(Default::default)
        .lock()
        .insert(model.to_string());
    if first {
        tracing::warn!(
            model,
            "A session target's card gives no context length, which fills a request's open \
             max_tokens; the target is not ready"
        );
    }
}

/// Link every target decode set in `namespace` to its draft model's sets there. Runs whenever
/// a set of any model in the namespace is added, removed or replaced, so a change on either
/// side relinks.
pub(crate) fn reconcile_links(models: &DashMap<String, Arc<Model>>, namespace: &str) {
    // Collect first: the draft lookups below must not run while the map is being iterated.
    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    for model in models.iter() {
        for worker_set in model.value().worker_sets() {
            if worker_set.namespace() != namespace
                || worker_set.card().lora.is_some()
                || !seen.insert(Arc::as_ptr(&worker_set))
            {
                continue;
            }
            let card = worker_set.card();
            if let (Some(router), Some(order), Some(draft_model)) = (
                worker_set.prefill_router.clone(),
                target_order(card),
                card.draft_model.clone(),
            ) {
                targets.push((worker_set, router, order, draft_model));
            }
        }
    }
    for (worker_set, router, order, draft_model) in targets {
        let draft_sets = models
            .get(&draft_model)
            .map(|model| model.value().worker_sets())
            .unwrap_or_default();
        let draft_prefill = router.spec_decode_chooses_draft_prefill();
        let (link, ambiguous) = link_for(order, draft_model, namespace, &draft_sets, draft_prefill);
        if router.set_spec_decode_link(Some(link.clone())) {
            let bound = link
                .sets
                .iter()
                .map(|set| format!("{:?}={}", set.stage, set.target.endpoint.id()))
                .collect::<Vec<_>>();
            tracing::info!(
                model_name = worker_set.card().name(),
                namespace,
                order = link.order.as_str(),
                draft_model = %link.draft_model,
                bound = ?bound,
                "Linked speculative-decoding target to its draft model"
            );
            for (stage, candidates) in ambiguous {
                tracing::warn!(
                    model_name = worker_set.card().name(),
                    namespace,
                    draft_model = %link.draft_model,
                    ?stage,
                    candidates,
                    "Draft model has several worker sets for one stage; binding none"
                );
            }
        }
    }
}

/// The link of a target with `order` to `draft_model`'s sets in `namespace`, and each stage
/// left unbound because it has several candidate sets. A `session` target binds the draft
/// model's draft prefill servers only when its frontend chooses one per session
/// (`draft_prefill`).
fn link_for(
    order: SpecDecodeOrder,
    draft_model: String,
    namespace: &str,
    draft_sets: &[Arc<WorkerSet>],
    draft_prefill: bool,
) -> (SpecDecodeLink, Vec<(DraftStage, usize)>) {
    let stages: &[DraftStage] = match order {
        SpecDecodeOrder::DecodeFirst => &[DraftStage::Prefill],
        SpecDecodeOrder::Session if draft_prefill => &[DraftStage::Adapter, DraftStage::Prefill],
        SpecDecodeOrder::Session => &[DraftStage::Adapter],
    };
    let mut sets = Vec::new();
    let mut ambiguous = Vec::new();
    for &stage in stages {
        let candidates = draft_sets
            .iter()
            .filter(|worker_set| {
                let card = worker_set.card();
                worker_set.namespace() == namespace
                    && card.lora.is_none()
                    && card.worker_type == Some(stage.worker_type())
                    && card
                        .spec_decode()
                        .is_ok_and(|keys| keys.is_bindable_draft())
            })
            .filter_map(|worker_set| worker_set.topology_target())
            .collect::<Vec<_>>();
        match candidates.as_slice() {
            [] => {}
            [target] => sets.push(DraftSetTarget {
                stage,
                target: (*target).clone(),
            }),
            several => ambiguous.push((stage, several.len())),
        }
    }
    (
        SpecDecodeLink {
            order,
            draft_model,
            sets,
        },
        ambiguous,
    )
}

/// How speculative-decoding targets change one namespace's readiness.
#[derive(Debug, Default)]
pub(crate) struct NamespaceTargets {
    /// A `decode_first` target is ready once its decoders are.
    decode_first: bool,
    /// A live `session` target whose card gives no context length.
    session_without_context_length: bool,
    /// A live `session` target whose router sees no live adapter paired with a live decoder.
    unpaired_session: bool,
}

impl NamespaceTargets {
    pub(crate) fn of(worker_sets: &[&WorkerSet]) -> Self {
        let mut targets = Self::default();
        for worker_set in worker_sets {
            match target_order(worker_set.card()) {
                Some(SpecDecodeOrder::DecodeFirst) => targets.decode_first = true,
                Some(SpecDecodeOrder::Session) if worker_set.worker_count() > 0 => {
                    if context_length(worker_set.card()).is_none() {
                        targets.session_without_context_length = true;
                        continue;
                    }
                    let paired = worker_set
                        .prefill_router
                        .as_ref()
                        .and_then(|router| router.spec_decode_ready());
                    if paired != Some(true) {
                        targets.unpaired_session = true;
                    }
                }
                Some(SpecDecodeOrder::Session) | None => {}
            }
        }
        targets
    }

    /// Whether a worker set counts toward readiness: prefill sets do not beside a
    /// `decode_first` target.
    pub(crate) fn counts(&self, worker_set: &WorkerSet) -> bool {
        !(self.decode_first && worker_set.card().worker_type == Some(WorkerType::Prefill))
    }

    /// A worker set's `needs`, without prefill beside a `decode_first` target.
    pub(crate) fn needs(&self, mut needs: Vec<Vec<WorkerType>>) -> Vec<Vec<WorkerType>> {
        if self.decode_first {
            for alternative in &mut needs {
                alternative.retain(|worker_type| *worker_type != WorkerType::Prefill);
            }
            if needs.iter().any(Vec::is_empty) {
                needs.clear();
            }
        }
        needs
    }

    /// Why the namespace is not ready although its worker types are, if it is not.
    pub(crate) fn unready_reason(&self) -> Option<&'static str> {
        if self.session_without_context_length {
            return Some("the session target's card gives no context length");
        }
        self.unpaired_session
            .then_some("no live draft adapter is paired with a live target decoder")
    }
}

#[cfg(test)]
mod tests;
