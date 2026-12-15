// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `dram_guard` hint policy: `kv_fetch` plus a GPU-less DRAM Guard (proof of concept).
//!
//! It replaces `kv_fetch` in a role's `hints`. On every booking on a hint-capable worker it:
//! - sends the selection's committed copy, or else the best-effort worker fetch, as `kv_fetch`
//!   does, unless the Guard holds a longer run past the booked worker's prefix than any worker
//!   source, in which case the one `kv.fetch` names the Guard as its source (KVCR fails a request
//!   that carries two fetches with different sources);
//! - adds a `kv.prefetch` (copy) with the Guard as destination for up to `max_blocks` blocks of
//!   the booked worker's prefix that the Guard isn't known to hold. The worker's KVCR copies what
//!   it holds and fails the rest.
//!
//! The Guard's holdings come from its registrar's events ([`GuardInventory::apply_keys`]); the
//! Guard's address from those events, or from `guard_endpoint` until the first one arrives.
//! Without either, the policy behaves exactly like `kv_fetch`.
//!
//! The policy is role-agnostic: every role that lists it sends its actions to that role's booked
//! worker. In a disaggregated graph the prefill role gets both the copy to the Guard and the fetch
//! from it; the decode role lists it with `prefetch_only`, so its booked worker copies the blocks
//! it holds (earlier turns' generated blocks among them) and never fetches: the decode worker loads
//! the prompt from prefill over NIXL. `prefetch` and `fetch` turn either kind of action off for a
//! role.
//!
//! The router can name a block the Guard holds only by the engine's hash, which it learns from a
//! worker's index. A block no worker holds any more is found through the router's own sequence
//! hash, mapped to the engine hash the last time a booking's chain contained it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_hints::KvSourceLocationsPayload;
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::identity::{RoutingPartitionId, RoutingPartitionRef};
use dynamo_scheduler::RequestChain;
use dynamo_tokens::SequenceHash;
use parking_lot::{Mutex, RwLock};

use super::kv_fetch::{fetch_action, kvcr_fetch};
use super::{
    Commitments, HintContext, HintPolicy, HintPolicyConstructor, HintPolicyError,
    HintPolicyProviderError, HintPolicyRegistryError, KvHintAction,
};
use crate::plugins::{RouterPluginRegistry, WorkerInputs};

/// Hint-policy type listed as `worker_selection.<role>.hints[].type`.
pub const POLICY_TYPE: &str = "dram_guard";

/// KVCR's copy-to-destination action, received by the source.
pub const KV_PREFETCH_ACTION_TYPE: &str = "kv.prefetch";
/// The `kv.prefetch` payload version this policy sends.
pub const KV_PREFETCH_ACTION_VERSION: &str = "1.0";

/// Registrar key prefix that carries the Guard's KV control endpoint instead of a block hash.
pub const ENDPOINT_KEY_PREFIX: &str = "endpoint=";
/// Registrar key prefix that carries the Guard instance id. A change of id means the Guard (or
/// its registrar) restarted, so what the router learned about its holdings is stale.
pub const INSTANCE_KEY_PREFIX: &str = "instance=";

/// The `kv.prefetch@1.0` action that asks the booked worker to copy `block_hashes` to
/// `destination`.
fn prefetch_action(destination: &str, block_hashes: &[ExternalSequenceBlockHash]) -> KvHintAction {
    KvHintAction::unnumbered(
        KV_PREFETCH_ACTION_TYPE,
        KV_PREFETCH_ACTION_VERSION,
        BTreeMap::from([
            (
                "destination_control_endpoint".to_string(),
                serde_json::json!(destination),
            ),
            ("block_hashes".to_string(), serde_json::json!(block_hashes)),
        ]),
    )
}

/// What this router knows about the Guard. One per routing partition.
#[derive(Default)]
pub struct GuardInventory {
    state: RwLock<GuardState>,
}

#[derive(Default)]
struct GuardState {
    /// The Guard's KV control endpoint, as its registrar last announced it.
    endpoint: Option<String>,
    /// The Guard instance id, as its registrar last announced it.
    instance: Option<String>,
    /// Engine block hashes the Guard reported stored and not since removed.
    held: HashSet<ExternalSequenceBlockHash>,
    /// Router sequence hash to engine hash, learned from booked chains.
    engine_hash: HashMap<SequenceHash, ExternalSequenceBlockHash>,
}

impl GuardState {
    /// The engine hash of request block `position`: from the retained chain, else learned.
    fn engine_hash(
        &self,
        chain: &RequestChain<'_>,
        position: usize,
    ) -> Option<ExternalSequenceBlockHash> {
        chain.kv_block_hashes().get(position).copied().or_else(|| {
            chain
                .sequence_hashes()
                .get(position)
                .and_then(|hash| self.engine_hash.get(hash))
                .copied()
        })
    }
}

impl GuardInventory {
    /// Apply one registrar event. A key is a decimal engine block hash, or
    /// [`ENDPOINT_KEY_PREFIX`] followed by the Guard's control endpoint. Other keys are ignored.
    ///
    /// A different endpoint or instance id replaces a known one: the new Guard starts empty, so
    /// the old Guard's holdings and the learned hashes are dropped. Removals apply before
    /// additions, so a hash named in both lists ends up held.
    pub fn apply_keys(&self, added: &[String], removed: &[String]) {
        let mut state = self.state.write();
        for id in added
            .iter()
            .filter_map(|key| key.strip_prefix(INSTANCE_KEY_PREFIX))
        {
            if state.instance.as_deref().is_some_and(|known| known != id) {
                state.held.clear();
                state.engine_hash.clear();
            }
            state.instance = Some(id.to_string());
        }
        for endpoint in added
            .iter()
            .filter_map(|key| key.strip_prefix(ENDPOINT_KEY_PREFIX))
        {
            let endpoint = (!endpoint.is_empty()).then(|| endpoint.to_string());
            if state.endpoint.is_some() && endpoint.is_some() && state.endpoint != endpoint {
                state.held.clear();
                state.engine_hash.clear();
            }
            state.endpoint = endpoint;
        }
        for key in removed {
            if key.starts_with(ENDPOINT_KEY_PREFIX) {
                state.endpoint = None;
            } else if let Ok(hash) = key.parse::<u64>() {
                state.held.remove(&ExternalSequenceBlockHash(hash));
            }
        }
        for key in added {
            if key.starts_with(ENDPOINT_KEY_PREFIX) || key.starts_with(INSTANCE_KEY_PREFIX) {
                continue;
            }
            if let Ok(hash) = key.parse::<u64>() {
                state.held.insert(ExternalSequenceBlockHash(hash));
            }
        }
    }

    /// The Guard's announced control endpoint.
    pub fn endpoint(&self) -> Option<String> {
        self.state.read().endpoint.clone()
    }

    /// Blocks the Guard is known to hold.
    pub fn held_blocks(&self) -> usize {
        self.state.read().held.len()
    }
}

/// The Guard inventory of one routing partition, which the router host's registrar subscriber
/// feeds. Each partition has its own, so one model's learned hashes and Guard endpoint never
/// reach another's.
pub fn guard_inventory(partition: RoutingPartitionRef<'_>) -> Arc<GuardInventory> {
    static INVENTORIES: OnceLock<Mutex<HashMap<RoutingPartitionId, Arc<GuardInventory>>>> =
        OnceLock::new();
    let mut inventories = INVENTORIES.get_or_init(Default::default).lock();
    if let Some(inventory) = inventories.get(&partition.into_owned()) {
        return Arc::clone(inventory);
    }
    let inventory = Arc::<GuardInventory>::default();
    inventories.insert(partition.into_owned(), Arc::clone(&inventory));
    inventory
}

/// What one booking sends to and from the Guard.
#[derive(Debug, Default, PartialEq, Eq)]
struct GuardPlan {
    /// Booked-worker blocks to copy to the Guard, root first.
    prefetch: Vec<ExternalSequenceBlockHash>,
    /// Hashes from block 0 through the end of the Guard's run, when the Guard adds more blocks
    /// past the booked worker's prefix than `worker_source_end`.
    guard_fetch: Option<Vec<ExternalSequenceBlockHash>>,
}

/// Plan one booking. `worker_source_end` is the prefix, in blocks, of the best worker source the
/// booking could fetch from instead (0 for none).
fn plan(
    state: &GuardState,
    chain: &RequestChain<'_>,
    worker_source_end: usize,
    max_blocks: usize,
    min_additional_blocks: usize,
) -> GuardPlan {
    let local = chain.local_prefix_blocks();
    let prefetch = chain.kv_block_hashes()[..local]
        .iter()
        .filter(|hash| !state.held.contains(hash))
        .take(max_blocks)
        .copied()
        .collect();
    // The Guard's unbroken run from the end of the booked worker's prefix.
    let mut guard_end = local;
    while state
        .engine_hash(chain, guard_end)
        .is_some_and(|hash| state.held.contains(&hash))
    {
        guard_end += 1;
    }
    let guard_fetch = (guard_end - local >= min_additional_blocks && guard_end > worker_source_end)
        .then(|| {
            (0..guard_end)
                .map(|position| state.engine_hash(chain, position))
                .collect::<Option<Vec<_>>>()
        })
        .flatten();
    GuardPlan {
        prefetch,
        guard_fetch,
    }
}

#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Parameters {
    /// The Guard's KV control endpoint until its registrar announces one.
    guard_endpoint: Option<String>,
    /// At most this many blocks per `kv.prefetch` to the Guard.
    max_blocks: usize,
    /// As `kv_fetch`: blocks a best-effort worker fetch must add.
    min_additional_blocks: usize,
    /// Bound on learned router-to-engine hash pairs; the map is cleared when a booking would pass
    /// it, and a booking longer than the bound keeps only its last pairs.
    max_tracked_blocks: usize,
    /// Send `kv.prefetch` copies to the Guard from this role's booked workers.
    prefetch: bool,
    /// Send best-effort `kv.fetch` actions, from the Guard or a worker. Committed copies are
    /// always sent. Also accepted as `guard_fetch`.
    #[serde(alias = "guard_fetch")]
    fetch: bool,
    /// Send only `kv.prefetch` and take no committed copies (the P/D decode role).
    prefetch_only: bool,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            guard_endpoint: None,
            max_blocks: 64,
            min_additional_blocks: 1,
            max_tracked_blocks: 1 << 20,
            prefetch: true,
            fetch: true,
            prefetch_only: false,
        }
    }
}

struct DramGuard {
    /// The role that lists this policy, for the booking log.
    role: WorkerType,
    parameters: Parameters,
    inventory: Arc<GuardInventory>,
}

impl DramGuard {
    /// Remember the engine hash of every chain block the router can name both ways.
    fn learn(&self, chain: &RequestChain<'_>) {
        let count = chain
            .sequence_hashes()
            .len()
            .min(chain.kv_block_hashes().len());
        // A booking with no sequence chain (a prefill hop with block tracking off) has nothing
        // to record, and must not evict what earlier chains taught.
        if count == 0 {
            return;
        }
        let mut state = self.inventory.state.write();
        if state.engine_hash.len() + count > self.parameters.max_tracked_blocks {
            state.engine_hash.clear();
        }
        // A booking longer than the bound keeps only its last pairs.
        let skip = count.saturating_sub(self.parameters.max_tracked_blocks);
        state.engine_hash.extend(
            chain
                .sequence_hashes()
                .iter()
                .zip(chain.kv_block_hashes())
                .skip(skip)
                .map(|(&sequence, &engine)| (sequence, engine)),
        );
    }
}

impl HintPolicy for DramGuard {
    // The booked worker's copy source and the request chain.
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::KV_COPY
    }

    // Learns from the request chain.
    fn reads_request_chain(&self) -> bool {
        true
    }

    // Replaces `kv_fetch`, so it sends the selection's committed copies; with `prefetch_only` it
    // takes none, and a role whose selection commits copies is rejected at config resolution.
    fn commitments(&self) -> Commitments {
        if self.parameters.prefetch_only {
            Commitments::NONE
        } else {
            Commitments::KV_COPY
        }
    }

    fn build_hints(&self, context: &HintContext<'_>) -> Result<Vec<KvHintAction>, HintPolicyError> {
        let committed = context.committed_kv_copy();
        let worker_source = context
            .kv_copy_source()
            .filter(|_| committed.is_none())
            .filter(|source| source.additional_blocks() >= self.parameters.min_additional_blocks)
            .filter(|source| context.kv_copy_locations(source).is_some());
        let worker_source_end = worker_source
            .and_then(|source| context.kv_copy_locations(source))
            .map_or(0, |locations| locations.source_prefix_blocks());
        let chain = context.request_chain();
        let (endpoint, plan) = {
            let state = self.inventory.state.read();
            let endpoint = state
                .endpoint
                .clone()
                .or_else(|| self.parameters.guard_endpoint.clone());
            let plan = if endpoint.is_some() {
                plan(
                    &state,
                    &chain,
                    worker_source_end,
                    self.parameters.max_blocks,
                    self.parameters.min_additional_blocks,
                )
            } else {
                GuardPlan::default()
            };
            (endpoint, plan)
        };
        // One line per booking, to check that a prefill booking's chain has both halves: the
        // router's sequence hashes and the engine's retained block hashes.
        tracing::info!(
            target: "dram_guard",
            request_id = context.request_id(),
            role = self.role.as_str(),
            prefetch_only = self.parameters.prefetch_only,
            sequence_blocks = chain.sequence_hashes().len(),
            kv_blocks = chain.kv_block_hashes().len(),
            local_prefix_blocks = chain.local_prefix_blocks(),
            guard_endpoint = endpoint.as_deref().unwrap_or(""),
            "dram_guard booking"
        );

        if endpoint.is_some() && chain.kv_block_hashes().is_empty() {
            // Normal for a cold request; also what a hybrid worker without a recurrent
            // checkpoint on the prefix gives. At most one line a minute.
            static LAST_LOGGED: AtomicU64 = AtomicU64::new(0);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_secs());
            let last = LAST_LOGGED.load(Ordering::Relaxed);
            if now >= last + 60
                && LAST_LOGGED
                    .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                tracing::info!(
                    target: "dram_guard",
                    request_id = context.request_id(),
                    role = self.role.as_str(),
                    "dram_guard booking has no retained KV block hashes: nothing to prefetch (at most once a minute)"
                );
            }
        }

        let mut actions = Vec::with_capacity(2);
        if let Some(copy) = committed {
            actions.push(kvcr_fetch(context, copy)?);
        } else if !self.parameters.fetch || self.parameters.prefetch_only {
            // No best-effort fetch from this role, from the Guard or a worker.
        } else if let (Some(endpoint), Some(block_hashes)) = (&endpoint, plan.guard_fetch) {
            actions.push(fetch_action(KvSourceLocationsPayload {
                source_control_endpoint: endpoint.clone(),
                block_hashes,
            }));
        } else if let Some(source) = worker_source {
            match kvcr_fetch(context, source) {
                Ok(action) => actions.push(action),
                Err(error) => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            target: "dram_guard",
                            request_id = context.request_id(),
                            %error,
                            "dram_guard skipped a worker fetch (logged once)"
                        );
                    }
                }
            }
        }
        if let Some(endpoint) = &endpoint {
            if self.parameters.prefetch && !plan.prefetch.is_empty() {
                actions.push(prefetch_action(endpoint, &plan.prefetch));
            }
            self.learn(&chain);
        }
        Ok(actions)
    }
}

/// Register `dram_guard`. It runs only where a role lists it in `hints`.
pub(crate) fn register(registry: &mut RouterPluginRegistry) -> Result<(), HintPolicyRegistryError> {
    registry.register_hint_policy(
        POLICY_TYPE,
        Arc::new(|parameters| {
            let parameters: Parameters = parameters.deserialize()?;
            if parameters.min_additional_blocks == 0 {
                return Err(HintPolicyProviderError::new(
                    "min_additional_blocks must be at least 1",
                ));
            }
            if parameters.prefetch_only && !parameters.prefetch {
                return Err(HintPolicyProviderError::new("prefetch_only needs prefetch"));
            }
            if parameters.guard_endpoint.as_deref() == Some("") {
                return Err(HintPolicyProviderError::new(
                    "guard_endpoint must not be empty",
                ));
            }
            Ok(HintPolicyConstructor::new(move |_, role, partition| {
                Arc::new(DramGuard {
                    role,
                    parameters: parameters.clone(),
                    inventory: guard_inventory(partition),
                })
            }))
        }),
        [],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_hints::KvHint;
    use dynamo_router_protocol::worker::WorkerWithDpRank;

    #[test]
    fn inventories_are_scoped_per_partition() {
        let a = guard_inventory(RoutingPartitionRef::new("model-a", "default"));
        let b = guard_inventory(RoutingPartitionRef::new("model-b", "default"));
        a.apply_keys(
            &["7".to_string(), "endpoint=tcp://guard-a:1".to_string()],
            &[],
        );
        assert_eq!(a.held_blocks(), 1);
        assert_eq!(b.held_blocks(), 0);
        assert_eq!(b.endpoint(), None);
        let again = guard_inventory(RoutingPartitionRef::new("model-a", "default"));
        assert!(Arc::ptr_eq(&a, &again));
    }

    fn hashes(range: std::ops::Range<u64>) -> Vec<ExternalSequenceBlockHash> {
        range.map(ExternalSequenceBlockHash).collect()
    }

    fn keys(range: std::ops::Range<u64>) -> Vec<String> {
        range.map(|hash| hash.to_string()).collect()
    }

    /// The wire shape KVCR's `kv.prefetch@1.0` parser reads.
    #[test]
    fn serializes_versioned_prefetch_action() {
        let mut action = prefetch_action("tcp://10.0.0.9:23280", &hashes(11..13));
        action.action_id = "a2".to_string();
        let hint = KvHint::new("msg-123", vec![action]);

        assert_eq!(
            serde_json::to_value(hint).unwrap(),
            serde_json::json!({
                "protocol_version": "0.1",
                "message_id": "msg-123",
                "actions": [{
                    "action_id": "a2",
                    "action_type": "kv.prefetch",
                    "action_version": "1.0",
                    "payload": {
                        "destination_control_endpoint": "tcp://10.0.0.9:23280",
                        "block_hashes": [11, 12],
                    },
                }],
            })
        );
    }

    #[test]
    fn prefetches_the_booked_prefix_the_guard_lacks_capped() {
        let inventory = GuardInventory::default();
        inventory.apply_keys(&keys(100..102), &[]);
        let chain_hashes = hashes(100..110);
        // The booked worker holds 8 of the 10 retained blocks.
        let chain = RequestChain::new(&[], &chain_hashes, 8);
        let state = inventory.state.read();

        let plan = plan(&state, &chain, 0, 64, 1);
        assert_eq!(plan.prefetch, hashes(102..108));
        assert_eq!(plan.guard_fetch, None);
        // The cap keeps the root-most blocks.
        assert_eq!(plan_prefetch(&state, &chain, 3), hashes(102..105));
        assert!(plan_prefetch(&state, &chain, 0).is_empty());
    }

    fn plan_prefetch(
        state: &GuardState,
        chain: &RequestChain<'_>,
        max_blocks: usize,
    ) -> Vec<ExternalSequenceBlockHash> {
        plan(state, chain, 0, max_blocks, 1).prefetch
    }

    #[test]
    fn fetches_from_the_guard_only_past_every_worker_source() {
        let policy = DramGuard {
            role: WorkerType::Prefill,
            parameters: Parameters::default(),
            inventory: Arc::new(GuardInventory::default()),
        };
        let sequence: Vec<SequenceHash> = (1000..1006).collect();
        let engine = hashes(100..106);
        // An earlier booking saw the whole chain, and the Guard reported all of it stored.
        policy.learn(&RequestChain::new(&sequence, &engine, 6));
        policy.inventory.apply_keys(&keys(100..106), &[]);

        // Now workers retain only 2 blocks, and the booked worker holds 1.
        let chain = RequestChain::new(&sequence, &engine[..2], 1);
        let guard_fetch = |worker_source_end| {
            plan(
                &policy.inventory.state.read(),
                &chain,
                worker_source_end,
                64,
                1,
            )
            .guard_fetch
        };
        assert_eq!(guard_fetch(0), Some(engine.clone()));
        assert_eq!(guard_fetch(5), Some(engine.clone()));
        // A worker source as long as the Guard's run wins.
        assert_eq!(guard_fetch(6), None);

        // `min_additional_blocks` counts the Guard's blocks past the booked worker's prefix (5).
        let with_min = |min| plan(&policy.inventory.state.read(), &chain, 0, 64, min).guard_fetch;
        assert_eq!(with_min(5), Some(engine.clone()));
        assert_eq!(with_min(6), None);

        // A hole in the Guard ends its run.
        policy.inventory.apply_keys(&[], &keys(103..104));
        assert_eq!(guard_fetch(0), Some(hashes(100..103)));
        assert_eq!(guard_fetch(3), None);
        // Nothing the booked worker holds is resent.
        assert!(
            plan(&policy.inventory.state.read(), &chain, 0, 64, 1)
                .prefetch
                .is_empty()
        );
    }

    #[test]
    fn a_chain_without_sequence_hashes_learns_nothing() {
        let policy = DramGuard {
            role: WorkerType::Prefill,
            parameters: Parameters {
                max_tracked_blocks: 2,
                ..Parameters::default()
            },
            inventory: Arc::new(GuardInventory::default()),
        };
        let sequence: Vec<SequenceHash> = vec![1000, 1001];
        let engine = hashes(100..102);
        policy.learn(&RequestChain::new(&sequence, &engine, 0));
        policy.learn(&RequestChain::new(&[], &engine, 0));
        assert_eq!(policy.inventory.state.read().engine_hash.len(), 2);
    }

    /// A prefill booking (the role P/D lists the policy on) gets the fetch from the Guard and
    /// the copy of its own prefix to the Guard; `fetch: false` drops the fetch.
    #[test]
    fn a_booking_gets_the_guard_fetch_and_the_prefetch() {
        let policy = |fetch| DramGuard {
            role: WorkerType::Prefill,
            parameters: Parameters {
                guard_endpoint: Some("tcp://guard:23280".to_string()),
                fetch,
                ..Parameters::default()
            },
            inventory: Arc::new(GuardInventory::default()),
        };
        let sequence: Vec<SequenceHash> = (1000..1006).collect();
        let engine = hashes(100..106);
        // The Guard holds blocks 3..6, known from an earlier chain; the booked prefill worker
        // holds blocks 0..3 and nobody else holds more.
        let chain = RequestChain::new(&sequence, &engine[..3], 3);
        let actions = |policy: &DramGuard| {
            policy.learn(&RequestChain::new(&sequence, &engine, 0));
            policy.inventory.apply_keys(&keys(103..106), &[]);
            let context = HintContext::for_testing("request-1", WorkerWithDpRank::new(7, 0), chain);
            policy
                .build_hints(&context)
                .unwrap()
                .into_iter()
                .map(|action| (action.action_type, serde_json::json!(action.payload)))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            actions(&policy(true)),
            [
                (
                    "kv.fetch".to_string(),
                    serde_json::json!({
                        "source_control_endpoint": "tcp://guard:23280",
                        "block_hashes": [100, 101, 102, 103, 104, 105],
                    })
                ),
                (
                    "kv.prefetch".to_string(),
                    serde_json::json!({
                        "destination_control_endpoint": "tcp://guard:23280",
                        "block_hashes": [100, 101, 102],
                    })
                ),
            ]
        );
        let without_fetch = actions(&policy(false));
        assert_eq!(without_fetch.len(), 1);
        assert_eq!(without_fetch[0].0, "kv.prefetch");
    }

    /// A P/D decode booking (`prefetch_only`) copies the blocks its worker holds to the Guard,
    /// never fetches, and takes no committed copies.
    #[test]
    fn a_prefetch_only_booking_gets_only_the_prefetch() {
        let policy = DramGuard {
            role: WorkerType::Decode,
            parameters: Parameters {
                guard_endpoint: Some("tcp://guard:23280".to_string()),
                prefetch_only: true,
                ..Parameters::default()
            },
            inventory: Arc::new(GuardInventory::default()),
        };
        assert_eq!(policy.commitments(), Commitments::NONE);
        let sequence: Vec<SequenceHash> = (1000..1006).collect();
        let engine = hashes(100..106);
        // As above: the Guard holds blocks 3..6 and could serve a fetch; the booked decode
        // worker holds blocks 0..3.
        policy.learn(&RequestChain::new(&sequence, &engine, 0));
        policy.inventory.apply_keys(&keys(103..106), &[]);
        let chain = RequestChain::new(&sequence, &engine[..3], 3);
        let context = HintContext::for_testing("request-1", WorkerWithDpRank::new(8, 0), chain);
        let actions = policy
            .build_hints(&context)
            .unwrap()
            .into_iter()
            .map(|action| (action.action_type, serde_json::json!(action.payload)))
            .collect::<Vec<_>>();
        assert_eq!(
            actions,
            [(
                "kv.prefetch".to_string(),
                serde_json::json!({
                    "destination_control_endpoint": "tcp://guard:23280",
                    "block_hashes": [100, 101, 102],
                })
            )]
        );
    }

    #[test]
    fn registrar_keys_set_the_endpoint_and_holdings() {
        let inventory = GuardInventory::default();
        inventory.apply_keys(
            &[
                "endpoint=tcp://guard:23280".to_string(),
                "7".to_string(),
                "not-a-hash".to_string(),
            ],
            &[],
        );
        assert_eq!(inventory.endpoint().as_deref(), Some("tcp://guard:23280"));
        assert_eq!(inventory.held_blocks(), 1);
        inventory.apply_keys(&[], &["7".to_string(), "endpoint=".to_string()]);
        assert_eq!(inventory.endpoint(), None);
        assert_eq!(inventory.held_blocks(), 0);
    }

    #[test]
    fn learned_hashes_are_bounded() {
        let policy = DramGuard {
            role: WorkerType::Prefill,
            parameters: Parameters {
                max_tracked_blocks: 4,
                ..Parameters::default()
            },
            inventory: Arc::new(GuardInventory::default()),
        };
        let (sequence, engine) = ((0..3).collect::<Vec<SequenceHash>>(), hashes(10..13));
        policy.learn(&RequestChain::new(&sequence, &engine, 0));
        let (sequence, engine) = ((3..6).collect::<Vec<SequenceHash>>(), hashes(13..16));
        policy.learn(&RequestChain::new(&sequence, &engine, 0));
        let state = policy.inventory.state.read();
        assert_eq!(state.engine_hash.len(), 3);
        assert_eq!(
            state.engine_hash.get(&3),
            Some(&ExternalSequenceBlockHash(13))
        );
    }

    #[test]
    fn one_booking_longer_than_the_bound_keeps_its_last_pairs() {
        let policy = DramGuard {
            role: WorkerType::Prefill,
            parameters: Parameters {
                max_tracked_blocks: 4,
                ..Parameters::default()
            },
            inventory: Arc::new(GuardInventory::default()),
        };
        let (sequence, engine) = ((0..6).collect::<Vec<SequenceHash>>(), hashes(10..16));
        policy.learn(&RequestChain::new(&sequence, &engine, 0));
        let state = policy.inventory.state.read();
        assert_eq!(state.engine_hash.len(), 4);
        assert_eq!(
            state.engine_hash.get(&5),
            Some(&ExternalSequenceBlockHash(15))
        );
        assert_eq!(state.engine_hash.get(&1), None);
    }

    #[test]
    fn a_hash_in_both_lists_ends_up_held() {
        let inventory = GuardInventory::default();
        inventory.apply_keys(&["7".to_string()], &["7".to_string()]);
        assert_eq!(inventory.held_blocks(), 1);
    }

    #[test]
    fn a_new_guard_endpoint_drops_the_old_guards_holdings() {
        let inventory = GuardInventory::default();
        inventory.apply_keys(
            &["endpoint=tcp://guard-a:1".to_string(), "7".to_string()],
            &[],
        );
        inventory
            .state
            .write()
            .engine_hash
            .insert(1000, ExternalSequenceBlockHash(7));
        // Re-announcing the same endpoint keeps what it holds.
        inventory.apply_keys(&["endpoint=tcp://guard-a:1".to_string()], &[]);
        assert_eq!(inventory.held_blocks(), 1);
        inventory.apply_keys(&["endpoint=tcp://guard-b:1".to_string()], &[]);
        assert_eq!(inventory.endpoint().as_deref(), Some("tcp://guard-b:1"));
        assert_eq!(inventory.held_blocks(), 0);
        assert!(inventory.state.read().engine_hash.is_empty());
    }

    #[test]
    fn a_new_instance_id_drops_the_old_holdings_even_at_the_same_endpoint() {
        let inventory = GuardInventory::default();
        let announce = |id: &str| {
            vec![
                "endpoint=tcp://guard:1".to_string(),
                format!("instance={id}"),
            ]
        };
        inventory.apply_keys(&announce("a"), &[]);
        inventory.apply_keys(&["7".to_string()], &[]);
        inventory.apply_keys(&announce("a"), &[]);
        assert_eq!(inventory.held_blocks(), 1);
        inventory.apply_keys(&announce("b"), &[]);
        assert_eq!(inventory.held_blocks(), 0);
        assert_eq!(inventory.endpoint().as_deref(), Some("tcp://guard:1"));
    }

    #[test]
    fn a_huge_min_additional_blocks_does_not_overflow() {
        let sequence: Vec<SequenceHash> = vec![1000, 1001, 1002];
        let engine = hashes(100..103);
        let chain = RequestChain::new(&sequence, &engine, 1);
        let inventory = GuardInventory::default();
        inventory.apply_keys(&keys(100..103), &[]);
        let state = inventory.state.read();
        assert!(
            plan(&state, &chain, 0, 64, usize::MAX)
                .guard_fetch
                .is_none()
        );
    }
}
