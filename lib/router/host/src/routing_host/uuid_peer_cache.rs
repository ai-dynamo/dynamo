// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use dynamo_frontend_protocols::worker::preprocessor::MultimodalData;
use dynamo_runtime::pipeline::Context;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use moka::sync::Cache;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use super::*;
use crate::FindBestMatchAdmission;

const PREFILL_BUSY_TOKENS: usize = 16_384;
// The dominant screenshot adds 2,040 visual tokens. Keep a margin of roughly
// that much work before paying for a move and its host-to-host copy.
const MOVE_MARGIN_TOKENS: usize = 2_040;
const OUTPUT_KEY: &str = "uuid_peer_cache";
const RESEND_MEDIA: &str = "Screenshot embedding unavailable; resend image data";
/// Enables session switching through peer embedding caches for KV routing.
pub(super) const ENABLE_ENV: &str = "DYN_UUID_PEER_CACHE";
/// Keeps the previews and eligibility checks but never moves a session.
const NO_SWITCH_ENV: &str = "DYN_UUID_PEER_CACHE_NO_SWITCH";

type Stream = ManyOut<Annotated<LLMEngineOutput>>;

type SessionKey = (String, String);

pub(super) struct UuidPeerCache {
    sessions: Cache<SessionKey, Arc<Mutex<Session>>>,
    /// Sessions some request still holds, so capacity eviction cannot split one session
    /// into two mutexes.
    active: std::sync::Mutex<HashMap<SessionKey, std::sync::Weak<Mutex<Session>>>>,
    allow_switches: bool,
}

impl UuidPeerCache {
    /// The session for `key`: the one a request still holds, else the idle cache's. One
    /// lock covers the lookup and the publication, so concurrent requests share one mutex.
    fn session(&self, key: SessionKey) -> Arc<Mutex<Session>> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        active.retain(|_, session| session.strong_count() > 0);
        let session = match active.get(&key).and_then(std::sync::Weak::upgrade) {
            Some(session) => {
                self.sessions.insert(key.clone(), session.clone());
                session
            }
            None => self
                .sessions
                .get_with(key.clone(), || Arc::new(Mutex::new(Session::default()))),
        };
        active.insert(key, Arc::downgrade(&session));
        session
    }

    pub(super) fn new() -> Self {
        Self {
            sessions: Cache::builder()
                .max_capacity(4_096)
                .time_to_idle(Duration::from_secs(3_600))
                .build(),
            active: Default::default(),
            allow_switches: std::env::var(NO_SWITCH_ENV).as_deref() != Ok("1"),
        }
    }
}

#[derive(Default)]
struct Session {
    owner: Option<WorkerWithDpRank>,
    prompt_tokens: usize,
    images: HashMap<String, Image>,
}

#[derive(Default)]
struct Image {
    processors: HashSet<u64>,
    grid: Option<Grid>,
    sources: Vec<(u64, Reference)>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Grid {
    image_grid_thw: [usize; 3],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Transfer {
    metadata: Grid,
    peer_host: String,
    peer_port: u16,
    size_bytes: usize,
    shape: [usize; 2],
}

impl Transfer {
    fn valid(&self) -> bool {
        let [t, h, w] = self.metadata.image_grid_thw;
        // The source may sit on another node: any IP address it advertises is reachable.
        self.peer_host.parse::<std::net::IpAddr>().is_ok()
            && self.peer_port != 0
            && self.size_bytes > 0
            && self.shape[1] > 0
            && t > 0
            && h > 0
            && w > 0
            && h.is_multiple_of(2)
            && w.is_multiple_of(2)
            && t.checked_mul(h / 2).and_then(|n| n.checked_mul(w / 2)) == Some(self.shape[0])
    }
}

#[derive(Clone, Debug, Serialize)]
struct Reference {
    uuid: String,
    mm_hash: String,
    transfer: Transfer,
    local: bool,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum SlotReference {
    Local {
        uuid: String,
        local: bool,
        image_grid_thw: [usize; 3],
        /// A peer source for when the destination's processor cache evicted the image.
        #[serde(skip_serializing_if = "Option::is_none")]
        fallback: Option<Reference>,
    },
    Peer(Reference),
}

impl SlotReference {
    fn peer(&self) -> Option<&Reference> {
        match self {
            Self::Peer(reference) => Some(reference),
            Self::Local { .. } => None,
        }
    }
}

#[derive(Deserialize)]
struct Source {
    #[serde(flatten)]
    transfer: Transfer,
    item_indices: Vec<usize>,
}

#[derive(Deserialize)]
struct Report {
    sources: HashMap<String, serde_json::Value>,
    #[serde(default)]
    grids: Vec<Option<[usize; 3]>>,
    prompt_tokens: usize,
    cached_tokens: Option<usize>,
}

pub(super) struct ImageSlot {
    uuid: String,
    fresh: bool,
}

pub(super) fn image_slots(request: &PreprocessedRequest) -> Option<Vec<ImageSlot>> {
    let Some(media) = &request.multi_modal_data else {
        return Some(Vec::new());
    };
    if media.len() != 1 {
        return None;
    }
    let images = media.get("image_url")?;
    let uuids = request.multi_modal_uuids.as_ref()?.get("image_url")?;
    if images.len() != uuids.len() || images.len() > 3 {
        return None;
    }
    images
        .iter()
        .zip(uuids)
        .map(|(item, uuid)| {
            let uuid = uuid.as_ref().filter(|uuid| !uuid.is_empty())?;
            let fresh = match item {
                MultimodalData::UuidOnly(reference) if reference == uuid => false,
                MultimodalData::RawUrl(_) | MultimodalData::Url(_) => true,
                _ => return None,
            };
            Some(ImageSlot {
                uuid: uuid.clone(),
                fresh,
            })
        })
        .collect()
}

impl Session {
    /// A local processor can resolve an image it received as pixels. A
    /// metadata-only slot always has a different worker to supply its bytes.
    fn references(
        &self,
        slots: &[ImageSlot],
        worker: u64,
        is_live: impl Fn(u64) -> bool,
    ) -> Option<Vec<Option<SlotReference>>> {
        let needs_peer = slots.iter().filter(|slot| !slot.fresh).any(|slot| {
            self.images
                .get(&slot.uuid)
                .is_none_or(|image| !image.processors.contains(&worker))
        });
        let has_fallback = || {
            slots.iter().filter(|slot| !slot.fresh).any(|slot| {
                self.images.get(&slot.uuid).is_some_and(|image| {
                    image
                        .sources
                        .iter()
                        .any(|(id, _)| *id != worker && is_live(*id))
                })
            })
        };
        // Without a peer slot, references are needed only to carry eviction fallbacks.
        if !needs_peer && !has_fallback() {
            return Some(Vec::new());
        }
        slots
            .iter()
            .map(|slot| {
                if slot.fresh {
                    return Some(None);
                }
                let image = self.images.get(&slot.uuid)?;
                let peer = image
                    .sources
                    .iter()
                    .rev()
                    .find(|(id, _)| *id != worker && is_live(*id))
                    .map(|(_, source)| source.clone());
                if image.processors.contains(&worker) {
                    return Some(image.grid.as_ref().map(|grid| SlotReference::Local {
                        uuid: slot.uuid.clone(),
                        local: true,
                        image_grid_thw: grid.image_grid_thw,
                        fallback: peer,
                    }));
                }
                Some(Some(SlotReference::Peer(peer?)))
            })
            .collect()
    }

    fn observe(
        &mut self,
        item: &mut Annotated<LLMEngineOutput>,
        worker: WorkerWithDpRank,
        slots: &[ImageSlot],
        request_id: &str,
        previous_owner: Option<WorkerWithDpRank>,
        first_token: bool,
    ) {
        let Some(output) = item.data.as_mut() else {
            return;
        };
        if first_token {
            for slot in slots.iter().filter(|slot| slot.fresh) {
                self.images
                    .entry(slot.uuid.clone())
                    .or_default()
                    .processors
                    .insert(worker.worker_id);
            }
            if self.owner != Some(worker) {
                if let Some(old) = self.owner {
                    tracing::info!(
                        request_id,
                        from_worker = old.worker_id,
                        to_worker = worker.worker_id,
                        "UUID_PEER_MOVE"
                    );
                }
                self.owner = Some(worker);
            }
        }
        let Some(report) = output
            .engine_data
            .as_deref_mut()
            .and_then(|data| data.as_object_mut())
            .and_then(|data| data.remove(OUTPUT_KEY))
            .and_then(|data| serde_json::from_value::<Report>(data).ok())
        else {
            return;
        };
        if previous_owner.is_some_and(|old| old != worker) {
            tracing::info!(
                request_id,
                worker = worker.worker_id,
                prompt_tokens = report.prompt_tokens,
                cached_tokens = report.cached_tokens.unwrap_or(0),
                "UUID_PEER_RESULT"
            );
        }
        self.prompt_tokens = report.prompt_tokens;
        for (slot, grid) in slots.iter().zip(report.grids) {
            if slot.fresh
                && let Some(image_grid_thw) = grid
            {
                self.images
                    .entry(slot.uuid.clone())
                    .or_default()
                    .grid
                    .get_or_insert(Grid { image_grid_thw });
            }
        }
        for (mm_hash, data) in report.sources {
            let Ok(source) = serde_json::from_value::<Source>(data) else {
                continue;
            };
            if !source.transfer.valid() {
                continue;
            }
            for index in source.item_indices {
                let Some(slot) = slots.get(index) else {
                    continue;
                };
                let image = self.images.entry(slot.uuid.clone()).or_default();
                if image.grid.as_ref().is_some_and(|grid| {
                    grid.image_grid_thw != source.transfer.metadata.image_grid_thw
                }) {
                    continue;
                }
                if image.sources.first().is_some_and(|(_, original)| {
                    original.mm_hash != mm_hash
                        || original.transfer.metadata.image_grid_thw
                            != source.transfer.metadata.image_grid_thw
                }) {
                    continue;
                }
                image
                    .grid
                    .get_or_insert_with(|| source.transfer.metadata.clone());
                image.sources.retain(|(id, _)| *id != worker.worker_id);
                image.sources.push((
                    worker.worker_id,
                    Reference {
                        uuid: slot.uuid.clone(),
                        mm_hash: mm_hash.clone(),
                        transfer: source.transfer.clone(),
                        local: false,
                    },
                ));
            }
        }
    }
}

fn peer_read_failed(item: &Annotated<LLMEngineOutput>) -> bool {
    item.data.as_ref().is_some_and(|output| {
        output.token_ids.is_empty()
            && matches!(&output.finish_reason, Some(FinishReason::Error(message)) if message == RESEND_MEDIA)
    })
}

impl RoutingHost {
    async fn peer_move_target(
        &self,
        request: &SingleIn<PreprocessedRequest>,
        session: &Session,
        slots: &[ImageSlot],
        owner: WorkerWithDpRank,
        budget: &CleanupBudget,
    ) -> Option<WorkerWithDpRank> {
        let preview = |worker| {
            self.select_request_outcome(
                request,
                RequestPhase::Aggregated,
                true,
                None,
                worker,
                FindBestMatchAdmission::WithoutAdmission,
                budget,
            )
        };
        let current = preview(Some(owner)).await.ok()?.into_result().ok()?;
        let owner_load = current.selected_worker_load?.active_prefill_tokens;
        if owner_load <= PREFILL_BUSY_TOKENS {
            return None;
        }
        let alternate = preview(None).await.ok()?.into_result().ok()?;
        let alternate_load = alternate.selected_worker_load?.active_prefill_tokens;
        if alternate.worker == owner || alternate_load >= owner_load {
            return None;
        }
        let visual_tokens = slots
            .iter()
            .map(|slot| {
                session
                    .images
                    .get(&slot.uuid)
                    .and_then(|image| image.sources.first())
                    .map_or(MOVE_MARGIN_TOKENS, |(_, reference)| {
                        reference.transfer.shape[0]
                    })
            })
            .sum::<usize>();
        let prompt = request.token_ids.len().saturating_add(visual_tokens);
        // UUID prompts may lack exact router-side image spans. Give the owner
        // credit for the prior turn so an unexpanded overlap estimate cannot
        // favor a cold destination over an actually reusable prefix.
        let owner_reuse = current.cached_tokens.max(session.prompt_tokens);
        let owner_work = owner_load.saturating_add(prompt.saturating_sub(owner_reuse));
        let alternate_work = alternate_load
            .saturating_add(prompt.saturating_sub(alternate.cached_tokens))
            .saturating_add(MOVE_MARGIN_TOKENS);
        if alternate_work >= owner_work {
            return None;
        }
        tracing::info!(
            request_id = request.context().id(),
            owner = owner.worker_id,
            alternate = alternate.worker.worker_id,
            owner_load,
            alternate_load,
            owner_reuse_estimate = owner_reuse,
            alternate_cached = alternate.cached_tokens,
            "UUID_PEER_ROUTE"
        );
        Some(alternate.worker)
    }

    pub(super) async fn generate_with_peer_cache(
        &self,
        request: SingleIn<PreprocessedRequest>,
        budget: CleanupBudget,
        cache: &UuidPeerCache,
        session_id: &str,
        slots: Vec<ImageSlot>,
    ) -> Result<Stream, Error> {
        let key = (request.model.clone(), session_id.to_owned());
        let session = cache.session(key);
        // A request cancelled while an earlier turn of its session streams must not wait.
        let context = request.context();
        let mut session = tokio::select! {
            session = session.lock_owned() => session,
            () = context.stopped() => return Err(invalid_argument("request cancelled")),
        };
        let phase = RequestPhase::Aggregated;
        let owner = session.owner;
        let is_live = |id| self.inner.client.is_instance_discovered(id);
        let explicit = explicit_target(request.content(), phase)?;
        let mut destination = owner.filter(|worker| is_live(worker.worker_id));
        if let Some(target) = explicit {
            self.validate_explicit_worker(request.content(), phase)?;
            destination = Some(super::kv_selection::resolve_pinned_worker_rank(
                target.worker_id,
                target.dp_rank,
                self.kv_router().unique_dp_rank_for_worker(target.worker_id),
            )?);
        } else if let Some(current) = destination
            && let Some(alternate) = self
                .peer_move_target(&request, &session, &slots, current, &budget)
                .await
            && session
                .references(&slots, alternate.worker_id, is_live)
                .is_some()
            // The benchmark control keeps both previews and the eligibility
            // check so the dispatch choice is the only policy difference.
            && cache.allow_switches
        {
            destination = Some(alternate);
        }
        let plan = self
            .plan_kv_route(&request, phase, destination, budget)
            .await?;
        let mut worker = plan.selection.worker;
        let Some(refs) = session.references(&slots, worker.worker_id, is_live) else {
            let error = invalid_argument(RESEND_MEDIA);
            plan.abort(Some(&error)).await;
            return Err(error);
        };
        let request_id = request.context().id().to_owned();
        if owner.is_some_and(|old| old != worker) {
            let remote_hashes: Vec<_> = refs
                .iter()
                .flatten()
                .filter_map(SlotReference::peer)
                .map(|reference| &reference.mm_hash)
                .collect();
            tracing::info!(
                request_id,
                worker = worker.worker_id,
                ?remote_hashes,
                "UUID_PEER_ATTEMPT"
            );
        }
        let retry_owner = owner.filter(|old| {
            *old != worker
                && explicit.is_none()
                && refs
                    .iter()
                    .flatten()
                    .any(|reference| reference.peer().is_some())
                && is_live(old.worker_id)
        });
        let refs = serde_json::to_value(refs)?;
        let client_context = request.context();
        let retry = retry_owner.map(|old| {
            let mut retry = Context::with_id_and_metadata(
                request.content().clone(),
                format!("{request_id}:uuid-peer-retry"),
                request.metadata().clone(),
            );
            retry.uuid_peer_cache = None;
            client_context.link_child(retry.context());
            (old, retry)
        });
        let request = request.map(|mut payload| {
            payload.uuid_peer_cache = Some(refs);
            payload
        });
        let (request, logical_context) = if retry.is_some() {
            // Dropping a failed transport stream stops its dispatch context.
            // Both attempts are children of the live client request so one
            // attempt cannot stop the other.
            let (payload, parent) = request.into_parts();
            let attempt = Context::with_id_and_metadata(
                payload,
                request_id.clone(),
                parent.metadata().clone(),
            );
            client_context.link_child(attempt.context());
            if client_context.is_killed() {
                client_context.kill();
            } else if client_context.is_stopped() {
                client_context.stop();
            }
            (attempt, Some(client_context))
        } else {
            (request, None)
        };
        let tracker = request.tracker.clone();
        let worker_type = self.kv_router().worker_type();
        let mut response = self.dispatch_kv_plan(request, plan).await?;
        let mut buffered = Vec::new();
        if let Some((old, mut retry)) = retry {
            while let Some(item) = response.next().await {
                if peer_read_failed(&item) {
                    drop(response);
                    let refs = session
                        .references(&slots, old.worker_id, is_live)
                        .ok_or_else(|| invalid_argument(RESEND_MEDIA))?;
                    retry.uuid_peer_cache = Some(serde_json::to_value(refs)?);
                    let plan = self
                        .plan_kv_route(&retry, phase, Some(old), CleanupBudget::default())
                        .await?;
                    response = self.dispatch_kv_plan(retry, plan).await?;
                    worker = old;
                    buffered.clear();
                    tracing::info!(worker_id = old.worker_id, "UUID_PEER_RETRY");
                    break;
                }
                let ready = item.error.is_some()
                    || item.data.as_ref().is_some_and(|output| {
                        !output.token_ids.is_empty() || output.finish_reason.is_some()
                    });
                buffered.push(item);
                if ready {
                    break;
                }
            }
        }
        let context = logical_context.unwrap_or_else(|| response.context());
        let mut emitted_token = false;
        let response = stream::iter(buffered).chain(response).map(move |mut item| {
            if !emitted_token && peer_read_failed(&item) {
                return Annotated::from_err(
                    DynamoError::builder()
                        .error_type(ErrorType::InvalidArgument)
                        .message(RESEND_MEDIA)
                        .build(),
                );
            }
            let first_token = !emitted_token
                && item
                    .data
                    .as_ref()
                    .is_some_and(|output| !output.token_ids.is_empty());
            emitted_token |= first_token;
            if first_token && let Some(tracker) = &tracker {
                tracker.record_worker(worker.worker_id, Some(worker.dp_rank), worker_type);
            }
            session.observe(&mut item, worker, &slots, &request_id, owner, first_token);
            item
        });
        Ok(ResponseStream::new(Box::pin(response), context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_token_tracks_pixels_before_a_terminal_report() {
        let worker = WorkerWithDpRank::new(2, 0);
        let mut session = Session::default();
        let fresh = ImageSlot {
            uuid: "fresh".into(),
            fresh: true,
        };
        let mut first = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![7],
            engine_data: Some(Box::new(serde_json::json!({
                "uuid_peer_cache": {
                    "sources": {},
                    "grids": [[1, 2, 2]],
                    "prompt_tokens": 10,
                    "cached_tokens": 0
                }
            }))),
            ..Default::default()
        });
        session.observe(&mut first, worker, &[fresh], "request", None, true);

        let references = session.references(
            &[ImageSlot {
                uuid: "fresh".into(),
                fresh: false,
            }],
            worker.worker_id,
            |_| true,
        );
        assert!(references.unwrap().is_empty());
        assert_eq!(session.owner, Some(worker));
        assert_eq!(
            session.images["fresh"]
                .grid
                .as_ref()
                .unwrap()
                .image_grid_thw,
            [1, 2, 2]
        );
    }

    #[test]
    fn transfer_accepts_any_ip_address_but_not_a_host_name() {
        let transfer = |peer_host: &str| Transfer {
            metadata: Grid {
                image_grid_thw: [1, 2, 2],
            },
            peer_host: peer_host.into(),
            peer_port: 9000,
            size_bytes: 1024,
            shape: [1, 128],
        };
        assert!(transfer("127.0.0.1").valid());
        assert!(transfer("10.0.0.2").valid());
        assert!(transfer("fd00::2").valid());
        assert!(!transfer("peer-pod").valid());
        assert!(!transfer("").valid());
    }

    #[test]
    fn mixed_request_can_render_a_local_slot_without_a_peer_descriptor() {
        let mut session = Session::default();
        session.images.insert(
            "old".into(),
            Image {
                sources: vec![(
                    1,
                    Reference {
                        uuid: "old".into(),
                        mm_hash: "engine-id".into(),
                        transfer: Transfer {
                            metadata: Grid {
                                image_grid_thw: [1, 2, 2],
                            },
                            peer_host: "127.0.0.1".into(),
                            peer_port: 9000,
                            size_bytes: 1024,
                            shape: [1, 128],
                        },
                        local: false,
                    },
                )],
                ..Default::default()
            },
        );
        let local = session.images.entry("local".into()).or_default();
        local.processors.insert(2);
        local.grid = Some(Grid {
            image_grid_thw: [1, 4, 4],
        });
        let slots = ["old", "local"].map(|uuid| ImageSlot {
            uuid: uuid.into(),
            fresh: false,
        });
        let references = session.references(&slots, 2, |_| true).unwrap();
        assert_eq!(
            references[0].as_ref().unwrap().peer().unwrap().mm_hash,
            "engine-id"
        );
        assert!(matches!(
            references[1],
            Some(SlotReference::Local {
                image_grid_thw: [1, 4, 4],
                ..
            })
        ));
        assert!(session.references(&slots, 2, |_| false).is_none());

        // A local slot keeps a live peer source as its eviction fallback.
        let old_source = session.images["old"].sources[0].clone();
        session
            .images
            .get_mut("local")
            .unwrap()
            .sources
            .push(old_source);
        let references = session.references(&slots, 2, |_| true).unwrap();
        assert!(matches!(
            &references[1],
            Some(SlotReference::Local { fallback: Some(peer), .. }) if peer.mm_hash == "engine-id"
        ));
    }

    #[test]
    fn a_held_session_survives_eviction_from_the_idle_cache() {
        let cache = Arc::new(UuidPeerCache::new());
        let key = ("model".to_owned(), "session".to_owned());
        let held = cache.session(key.clone());
        cache.sessions.invalidate(&key);
        assert!(Arc::ptr_eq(&held, &cache.session(key.clone())));

        // Concurrent first lookups, racing evictions, all get the same session.
        let other = ("model".to_owned(), "other".to_owned());
        let sessions: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let session = cache.session(other.clone());
                        cache.sessions.invalidate(&other);
                        session
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(sessions.iter().all(|s| Arc::ptr_eq(s, &sessions[0])));
    }

    #[test]
    fn only_pre_token_embedding_failures_qualify_for_owner_retry() {
        let failure = |message: &str, token_ids: Vec<u32>| {
            Annotated::from_data(LLMEngineOutput {
                token_ids,
                finish_reason: Some(FinishReason::Error(message.into())),
                ..Default::default()
            })
        };
        assert!(peer_read_failed(&failure(RESEND_MEDIA, vec![])));
        assert!(!peer_read_failed(&failure("unrelated error", vec![])));
        assert!(!peer_read_failed(&failure(RESEND_MEDIA, vec![7])));
    }
}
