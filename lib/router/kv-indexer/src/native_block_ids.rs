// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native aliases for canonical routing IDs, owned by one physical index tier.

use std::sync::OnceLock;

use dashmap::DashMap;
use rustc_hash::{FxBuildHasher, FxHashMap};

use dynamo_kv_events::event::{BlockIdMapping, BlockIdMappingUpdate};

use crate::kv_hints::KvTransferCandidateSource;
use crate::prelude::*;

// The usual one-to-one mapping allocates no alias list.
struct Aliases {
    first: ExternalSequenceBlockHash,
    #[allow(
        clippy::box_collection,
        reason = "Boxing rare aliases keeps the usual one-to-one entry at 16 bytes"
    )]
    rest: Option<Box<Vec<ExternalSequenceBlockHash>>>,
}

const _: () = assert!(std::mem::size_of::<Aliases>() == 16);

#[derive(Default)]
struct SourceIds {
    native: FxHashMap<ExternalSequenceBlockHash, ExternalSequenceBlockHash>,
    routing: FxHashMap<ExternalSequenceBlockHash, Aliases>,
}

impl SourceIds {
    fn insert(&mut self, mapping: &BlockIdMapping) {
        if self.native.contains_key(&mapping.native) {
            return;
        }
        self.native.insert(mapping.native, mapping.routing);
        match self.routing.entry(mapping.routing) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(Aliases {
                    first: mapping.native,
                    rest: None,
                });
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                entry
                    .get_mut()
                    .rest
                    .get_or_insert_default()
                    .push(mapping.native);
            }
        }
    }

    fn remove(&mut self, native: ExternalSequenceBlockHash) {
        let Some(routing) = self.native.remove(&native) else {
            return;
        };
        let Some(aliases) = self.routing.get_mut(&routing) else {
            return;
        };
        if aliases.first == native {
            if let Some(next) = aliases.rest.as_mut().and_then(|rest| rest.pop()) {
                aliases.first = next;
            } else {
                self.routing.remove(&routing);
                return;
            }
        } else if let Some(rest) = aliases.rest.as_mut() {
            rest.retain(|&alias| alias != native);
        }
        if aliases.rest.as_ref().is_some_and(|rest| rest.is_empty()) {
            aliases.rest = None;
        }
    }
}

#[derive(Default)]
pub(crate) struct NativeBlockIds {
    // An empty entry still marks a canonical-ID source, so a stale candidate
    // cannot fall back to sending its routing IDs to the engine.
    // A native-only tier allocates no alias table. Once initialized, a shared
    // edge may carry routing IDs even after its last translated owner leaves.
    sources: OnceLock<DashMap<KvTransferCandidateSource, SourceIds, FxBuildHasher>>,
}

fn source(owner: ResidencyOwner) -> KvTransferCandidateSource {
    match owner {
        ResidencyOwner::Worker(worker) => KvTransferCandidateSource::Worker(worker),
        owner @ ResidencyOwner::CacheOwner(_) => {
            KvTransferCandidateSource::CacheOwner(owner.compact_key())
        }
    }
}

impl NativeBlockIds {
    pub(crate) fn has_routing_block_ids(&self) -> bool {
        self.sources.get().is_some()
    }

    pub(crate) fn mark_routing_block_ids(&self) {
        self.sources.get_or_init(DashMap::default);
    }

    /// Called on the same mutation lane as the event's index write.
    pub(crate) fn observe(&self, event: &RouterEvent) {
        if matches!(event.event.data, KvCacheEventData::Cleared) {
            let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
            if let Ok(Some(scope)) = event.reset_scope() {
                if matches!(
                    scope,
                    ResetScope::All | ResetScope::Domain(ResidencyDomain::Worker)
                ) {
                    self.clear(source(ResidencyOwner::Worker(worker)));
                }
                if matches!(
                    scope,
                    ResetScope::All | ResetScope::Domain(ResidencyDomain::CacheOwner)
                ) && let Some(owner) = event.state_source
                {
                    self.clear(source(ResidencyOwner::CacheOwner(owner)));
                }
            }
            return;
        }
        let Some(update) = &event.block_id_mapping else {
            return;
        };
        let Ok(owner) = event.residency_owner() else {
            return;
        };
        let mut ids = self
            .sources
            .get_or_init(DashMap::default)
            .entry(source(owner))
            .or_default();
        for native in &update.removed {
            ids.remove(*native);
        }
        for mapping in &update.stored {
            ids.insert(mapping);
        }
    }

    fn clear(&self, source: KvTransferCandidateSource) {
        if let Some(sources) = self.sources.get()
            && let Some(mut ids) = sources.get_mut(&source)
        {
            *ids = SourceIds::default();
        }
    }

    pub(crate) fn remove_rank(&self, worker: WorkerWithDpRank) {
        self.clear(KvTransferCandidateSource::Worker(worker));
    }

    pub(crate) fn remove_worker(&self, worker_id: WorkerId) {
        let Some(sources) = self.sources.get() else {
            return;
        };
        for mut source in sources.iter_mut() {
            if matches!(source.key(), KvTransferCandidateSource::Worker(worker) if worker.worker_id == worker_id)
            {
                *source = SourceIds::default();
            }
        }
    }

    /// Returns whether this tier can contain routing IDs, even for an unknown source.
    pub(crate) fn resolve_into(
        &self,
        source: KvTransferCandidateSource,
        hashes: &[ExternalSequenceBlockHash],
        translated: &mut Option<Vec<Option<ExternalSequenceBlockHash>>>,
    ) -> bool {
        let Some(sources) = self.sources.get() else {
            return false;
        };
        if let Some(ids) = sources.get(&source) {
            let translated = translated.get_or_insert_with(|| vec![None; hashes.len()]);
            for (routing, native) in hashes.iter().zip(translated) {
                if native.is_none() {
                    *native = ids.routing.get(routing).map(|aliases| aliases.first);
                }
            }
        }
        true
    }

    /// Only export aliases for blocks that the physical index actually retained.
    pub(crate) fn attach_to_dump(&self, events: &mut [RouterEvent]) {
        let Some(sources) = self.sources.get() else {
            return;
        };
        for event in events {
            // Lower-tier dumps are retagged by their registry after this call.
            let owner = match event.residency_domain.parse() {
                Ok(Some(ResidencyDomain::CacheOwner)) => {
                    let Some(owner) = event.state_source else {
                        continue;
                    };
                    ResidencyOwner::CacheOwner(owner)
                }
                Ok(_) => ResidencyOwner::Worker(WorkerWithDpRank::new(
                    event.worker_id,
                    event.event.dp_rank,
                )),
                Err(_) => continue,
            };
            let KvCacheEventData::Stored(store) = &event.event.data else {
                continue;
            };
            let Some(ids) = sources.get(&source(owner)) else {
                // A legacy holder may be the only remaining owner of a shared
                // routing ID. The peer must keep treating its chain as unresolved.
                event.block_id_mapping = Some(Default::default());
                continue;
            };
            let mut stored = Vec::new();
            for block in &store.blocks {
                if let Some(aliases) = ids.routing.get(&block.block_hash) {
                    stored.push(BlockIdMapping {
                        native: aliases.first,
                        routing: block.block_hash,
                    });
                    if let Some(rest) = &aliases.rest {
                        stored.extend(rest.iter().map(|&native| BlockIdMapping {
                            native,
                            routing: block.block_hash,
                        }));
                    }
                }
            }
            event.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
                stored,
                removed: Vec::new(),
            }));
        }
    }
}
