// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};

use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_kv_hashing::multimodal::{
    MM_PAD_SHIFT_VALUE, pad_value_for_mm_hash, parse_mm_hash_from_extra_key,
};
use serde_json::Value;

use crate::CachePrefix;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MediaRequirement {
    None,
    Unknown,
    NeedsPrefill,
    Blocks(usize),
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum MediaCoverage {
    NoMedia,
    Covered,
    Uncovered,
    Unknown,
}

impl MediaCoverage {
    pub(super) fn permits_bypass(&self) -> bool {
        matches!(self, Self::NoMedia | Self::Covered)
    }
}

impl MediaRequirement {
    pub(super) fn from_request(request: &PreprocessedRequest, block_size: usize) -> Self {
        let payload_count = request
            .multi_modal_data
            .iter()
            .flat_map(|data| data.values())
            .map(Vec::len)
            .sum::<usize>();
        let uuid_count = request
            .multi_modal_uuids
            .iter()
            .flat_map(|uuids| uuids.values().flatten())
            .filter(|uuid| uuid.as_ref().is_some_and(|uuid| !uuid.is_empty()))
            .count();
        let transferred_count = request.extra_args.as_ref().map_or(0, |args| {
            ["/mm_kwargs_shm/items", "/mm_kwargs_nixl/tensor_specs"]
                .iter()
                .filter_map(|path| args.pointer(path)?.as_array())
                .map(Vec::len)
                .sum()
        });
        let media_count = payload_count.max(uuid_count).max(transferred_count);
        let (tokens, blocks) = request.block_mm_routing_info();
        let extra = request.extra_args.as_ref();
        let native_features = extra
            .and_then(|args| args.pointer("/vllm_tito/features"))
            .is_some_and(|features| !features.is_null());
        let marked_hashes = extra.and_then(|args| args.get("dynamo_mm_routing_hashes"));
        let hashes = extra.and_then(|args| {
            args.get("mm_hashes_by_modality")
                .or_else(|| args.get("mm_hashes"))
        });
        let has_block_media = blocks.is_some_and(|blocks| blocks.iter().any(Option::is_some));
        if media_count == 0
            && !has_block_media
            && marked_hashes.is_none()
            && hashes.is_none()
            && !native_features
        {
            return Self::None;
        }
        if request.output_options.prompt_logprobs.is_some()
            || extra.is_some_and(|args| {
                ["skip_reading_prefix_cache", "bypass_prefix_cache"]
                    .iter()
                    .any(|key| args.get(key).and_then(Value::as_bool) == Some(true))
            })
        {
            return Self::Unknown;
        }
        let Some(blocks) = blocks.filter(|_| block_size != 0) else {
            return Self::Unknown;
        };

        let prompt_len = request.expanded_prompt_token_count();
        // Legacy callers may omit expanded_prompt_len; their routing sequence
        // can still locate the media, but padding must never prove cache reuse.
        let routed_len = request
            .mm_routing_info
            .as_ref()
            .map(|info| info.expanded_prompt_len)
            .filter(|&len| len != 0)
            .unwrap_or(tokens.len());
        let Some(real_tokens) = tokens.get(..routed_len) else {
            return Self::Unknown;
        };
        if blocks.len() > routed_len.div_ceil(block_size) {
            return Self::Unknown;
        }

        let mut block_hashes = HashSet::new();
        let mut required = 0;
        for (index, block) in blocks.iter().enumerate() {
            if let Some(block) = block {
                if block.mm_objects.is_empty() {
                    return Self::Unknown;
                }
                required = index + 1;
                block_hashes.extend(block.mm_objects.iter().map(|object| object.mm_hash));
            }
        }

        if let Some(hash_metadata) = marked_hashes.or(hashes) {
            let hashes = if marked_hashes.is_some() {
                hash_metadata.as_array().and_then(|hashes| {
                    hashes
                        .iter()
                        .map(|hash| parse_mm_hash_from_extra_key(hash.as_str()?))
                        .collect()
                })
            } else {
                read_hashes(hash_metadata)
            };
            let Some(hashes) = hashes else {
                return Self::Unknown;
            };
            if hashes.len() < media_count {
                return Self::Unknown;
            }
            // Match the request's canonical pads. Numeric token ranges alone
            // cannot distinguish a media pad from an ordinary token.
            let mut pending = HashMap::new();
            for hash in hashes {
                let pad = pad_value_for_mm_hash(hash);
                let required_pad = !block_hashes.contains(&hash);
                pending
                    .entry(pad)
                    .and_modify(|needed| *needed |= required_pad)
                    .or_insert(required_pad);
            }
            for (index, token) in real_tokens.iter().enumerate() {
                if u64::from(*token) >= MM_PAD_SHIFT_VALUE
                    && let Some(needed) = pending.get_mut(token)
                {
                    *needed = false;
                    required = required.max(index / block_size + 1);
                }
            }
            if pending.values().any(|&needed| needed) {
                return Self::Unknown;
            }
        } else if tokens != request.token_ids.as_slice()
            || blocks.len() != routed_len.div_ceil(block_size)
            || block_hashes.len() < media_count
        {
            // A sparse legacy block vector cannot establish complete coverage.
            return Self::Unknown;
        }

        // The routing view can pad the final partial block. Workers such as
        // vLLM also cap prefix hits at prompt length minus one to produce logits.
        match required {
            0 => Self::Unknown,
            required if required > prompt_len.saturating_sub(1) / block_size => Self::NeedsPrefill,
            required => Self::Blocks(required),
        }
    }

    pub(super) fn coverage(self, prefix: Option<CachePrefix>) -> MediaCoverage {
        match (self, prefix) {
            (Self::None, _) => MediaCoverage::NoMedia,
            (Self::NeedsPrefill, _) => MediaCoverage::Uncovered,
            (Self::Blocks(required), Some(prefix))
                if required <= prefix.primary_blocks as usize =>
            {
                MediaCoverage::Covered
            }
            (Self::Blocks(required), Some(prefix))
                if required > prefix.possible_local_blocks as usize =>
            {
                MediaCoverage::Uncovered
            }
            _ => MediaCoverage::Unknown,
        }
    }
}

fn read_hashes(value: &Value) -> Option<Vec<u64>> {
    let read_hash = |value: &Value| {
        let hash = value.as_str()?;
        match hash.len() {
            16 | 64 if hash.bytes().all(|byte| byte.is_ascii_hexdigit()) => {
                u64::from_str_radix(&hash[..16], 16).ok()
            }
            _ => None,
        }
    };
    if let Some(groups) = value.as_object() {
        let mut hashes = Vec::new();
        for group in groups.values() {
            for hash in group.as_array()? {
                hashes.push(read_hash(hash)?);
            }
        }
        Some(hashes)
    } else {
        value.as_array()?.iter().map(read_hash).collect()
    }
}
