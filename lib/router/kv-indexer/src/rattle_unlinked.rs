// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stands in for `rattle.rs` in a build without the `rattle` feature, so that
//! [`crate::Indexer::Rattle`] exists in every build but can't be constructed.

use std::sync::Arc;

use crate::prelude::*;
use crate::{KvIndexerMetrics, MatchDetails, MatchObserver, SyncIndexer, WorkerTask};

/// Whether this build links the Rattle KV indexer.
pub const LINKED: bool = false;

const UNLINKED: &str = "this build of dynamo-kv-indexer lacks the `rattle` feature";

/// Can't be made: the build doesn't link the Rattle KV indexer.
pub struct RattleIndexer {
    pub(crate) native_block_ids: crate::native_block_ids::NativeBlockIds,
}

impl RattleIndexer {
    // No `Default`: this one panics, and `Default` would hide that.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        panic!("{UNLINKED}")
    }

    pub fn find_match_details(
        &self,
        _sequence: &[LocalBlockHash],
        _early_exit: bool,
    ) -> MatchDetails {
        unreachable!("{UNLINKED}")
    }

    pub fn find_match_details_with_options(
        &self,
        _sequence: &[LocalBlockHash],
        _early_exit: bool,
        _retain_kv_transfer_chain: bool,
    ) -> MatchDetails {
        unreachable!("{UNLINKED}")
    }

    pub fn find_match_details_with_observer(
        &self,
        _sequence: &[LocalBlockHash],
        _retain_kv_transfer_chain: bool,
        _observer: &mut dyn MatchObserver,
    ) -> MatchDetails {
        unreachable!("{UNLINKED}")
    }
}

impl SyncIndexer for RattleIndexer {
    fn worker(
        &self,
        _event_receiver: flume::Receiver<WorkerTask>,
        _metrics: Option<Arc<KvIndexerMetrics>>,
    ) -> anyhow::Result<()> {
        unreachable!("{UNLINKED}")
    }

    fn find_matches(&self, _sequence: &[LocalBlockHash], _early_exit: bool) -> OverlapScores {
        unreachable!("{UNLINKED}")
    }
}
