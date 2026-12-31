// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a request classifier reads about the worker pools of its model.

use dynamo_router_protocol::columns::WorkerInfo;

/// One worker rank of a pool: what it advertises, and how much of its KV memory is in use.
/// Read with `RequestClassifierContext::pool`.
#[derive(Clone, Copy, Debug)]
pub struct PoolWorker {
    info: WorkerInfo,
    block_size: Option<u32>,
    context_length: Option<u32>,
    used_kv_blocks: Option<u64>,
    cache_owner_blocks: Option<u64>,
}

impl PoolWorker {
    /// A rank whose block size, context length and KV use are unknown, until set below. The host builds these;
    /// a plugin does in its tests.
    pub fn new(info: WorkerInfo) -> Self {
        Self {
            info,
            block_size: None,
            context_length: None,
            used_kv_blocks: None,
            cache_owner_blocks: None,
        }
    }

    pub fn with_block_size(mut self, block_size: Option<u32>) -> Self {
        self.block_size = block_size;
        self
    }

    pub fn with_context_length(mut self, tokens: Option<u32>) -> Self {
        self.context_length = tokens;
        self
    }

    pub fn with_used_kv_blocks(mut self, blocks: Option<u64>) -> Self {
        self.used_kv_blocks = blocks;
        self
    }

    pub fn with_cache_owner_blocks(mut self, blocks: Option<u64>) -> Self {
        self.cache_owner_blocks = blocks;
        self
    }

    /// The rank and the capacity it advertises.
    pub fn info(&self) -> WorkerInfo {
        self.info
    }

    /// Tokens per KV block on this rank, the unit of its block counts, when the host knows it.
    /// Prefill and decode pools can differ.
    pub fn block_size(&self) -> Option<u32> {
        self.block_size
    }

    /// The most tokens, prompt and output together, the engine accepts in one request, when the
    /// worker reports it.
    pub fn context_length(&self) -> Option<u32> {
        self.context_length
    }

    /// Blocks of [`WorkerInfo::total_kv_blocks`] in use, as the engine last reported.
    pub fn used_kv_blocks(&self) -> Option<u64> {
        self.used_kv_blocks
    }

    /// Host-memory blocks the router has indexed for the KVCR instance attached to the rank.
    /// Experimental, with the meaning and the limits of `cache_owner_blocks` in
    /// `experimental::resident_blocks`, where the matching capacity is.
    pub fn cache_owner_blocks(&self) -> Option<u64> {
        self.cache_owner_blocks
    }
}
