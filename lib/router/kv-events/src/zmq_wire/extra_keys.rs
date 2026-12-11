// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU64, Ordering};

use dynamo_kv_hashing::multimodal::{
    BlockExtraInfo, BlockMmObjectInfo, parse_mm_hash_from_extra_key,
};
use dynamo_kv_hashing::{LocalBlockHash, compute_hash_v2};

use super::types::{ExtraKeyItem, OpaqueExtraKey};

// Must match _DYNAMO_CACHE_SALT_PREFIX in components/src/dynamo/vllm/handlers.py.
pub const DYNAMO_CACHE_SALT_PREFIX: &str = "dynamo-cache-salt:";

/// Seed of folded block hashes.
const FOLD_DOMAIN: u64 = u64::from_le_bytes(*b"dyn-fold");

/// Extract a vLLM cache salt from `extra_keys` when a producer does not emit
/// top-level `cache_salt`. vLLM aligns `extra_keys` with blocks and includes
/// cache salt only in the first block. Dynamo tags the opaque value before
/// passing it to vLLM because bare strings are otherwise ambiguous with LoRA
/// names and legacy multimodal hashes. The first matching LoRA item is skipped
/// before looking for the tag so a salt equal to the LoRA name still works.
pub fn extra_keys_to_cache_namespace(
    extra_keys: Option<&[Option<Vec<ExtraKeyItem>>]>,
    lora_name: Option<&str>,
) -> Option<String> {
    let first_block = extra_keys?.first()?.as_ref()?;
    let mut unmatched_lora = lora_name.filter(|name| !name.is_empty());
    first_block.iter().find_map(|key| {
        let ExtraKeyItem::Hash(value) = key else {
            return None;
        };
        if unmatched_lora.is_some_and(|name| name == value) {
            unmatched_lora = None;
            return None;
        }
        value
            .strip_prefix(DYNAMO_CACHE_SALT_PREFIX)
            .filter(|namespace| !namespace.is_empty())
            .map(str::to_owned)
    })
}

/// Which blocks hold an extra key a request cannot reproduce. Conversion folds
/// those blocks' hashes, so no request reaches them, nor the blocks chained
/// after them. Other blocks keep the hashes requests compute, so the blocks
/// before the first such key stay reachable.
///
/// Mapped, and not folded: the first occurrence of the event's LoRA name in each
/// block, in the first block the first Dynamo salt tag naming the event's
/// namespace, and marked multimodal hashes. Left as before: multimodal
/// `(identifier, offset)` keys, so token-only multimodal requests still match
/// native identifiers, and raw binary keys, which `mark_first_raw_key_block`
/// excludes. Any other key folds its block, and an `extra_keys` list whose
/// length differs from the block count folds every block.
///
/// Returns `None` when no block folds, otherwise one flag per block.
pub(super) fn unmapped_extra_key_folds(
    extra_keys: Option<&[Option<Vec<ExtraKeyItem>>]>,
    block_count: usize,
    lora_name: Option<&str>,
    cache_namespace: Option<&str>,
) -> Option<Vec<bool>> {
    let extra_keys = extra_keys?;
    if extra_keys.len() != block_count {
        warn_misaligned_keys(extra_keys.len(), block_count);
        return (block_count > 0).then(|| vec![true; block_count]);
    }
    let lora_name = lora_name.filter(|name| !name.is_empty());
    let cache_namespace = cache_namespace.filter(|namespace| !namespace.is_empty());
    let mut folds: Option<Vec<bool>> = None;
    for (block, keys) in extra_keys.iter().enumerate() {
        let namespace = if block == 0 { cache_namespace } else { None };
        if keys
            .as_deref()
            .is_some_and(|keys| has_unmapped_key(keys, lora_name, namespace))
        {
            folds.get_or_insert_with(|| vec![false; block_count])[block] = true;
        }
    }
    folds
}

/// Checks every key, so each unrecognized one is counted.
fn has_unmapped_key(
    keys: &[ExtraKeyItem],
    mut unmatched_lora: Option<&str>,
    mut unmatched_namespace: Option<&str>,
) -> bool {
    let mut unmapped = false;
    for key in keys {
        unmapped |= match key {
            ExtraKeyItem::Hash(value) => {
                if unmatched_lora == Some(value.as_str()) {
                    unmatched_lora = None;
                    false
                } else if unmatched_namespace.is_some()
                    && value.strip_prefix(DYNAMO_CACHE_SALT_PREFIX) == unmatched_namespace
                {
                    unmatched_namespace = None;
                    false
                } else {
                    parse_mm_hash_from_extra_key(value).is_none()
                }
            }
            ExtraKeyItem::Signed(_)
            | ExtraKeyItem::Unsigned(_)
            | ExtraKeyItem::Float(_)
            | ExtraKeyItem::Bool(_) => true,
            ExtraKeyItem::Opaque(key) => {
                warn_unrecognized_key(key);
                true
            }
            ExtraKeyItem::HashWithSignedOffset(_)
            | ExtraKeyItem::HashWithUnsignedOffset(_)
            | ExtraKeyItem::Bytes(_) => false,
        };
    }
    unmapped
}

/// The local hash of a folded block: its plain local hash mixed with its engine
/// hash. No request produces it, except by a 64-bit collision. Mixing in the
/// engine hash keeps apart blocks that differ only in a folded key, such as two
/// untagged salts on one prompt. The index keeps one engine hash per position,
/// so if they shared one, the stores chained under the second block would fail.
pub(super) fn fold_block_hash(local: LocalBlockHash, engine_hash: u64) -> LocalBlockHash {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&local.0.to_le_bytes());
    bytes[8..].copy_from_slice(&engine_hash.to_le_bytes());
    LocalBlockHash(compute_hash_v2(&bytes, FOLD_DOMAIN))
}

/// Keys of an unrecognized shape that folded a block in this process.
static UNRECOGNIZED_KEYS: AtomicU64 = AtomicU64::new(0);

/// `extra_keys` lists whose length differs from their event's block count, in
/// this process.
static MISALIGNED_KEY_LISTS: AtomicU64 = AtomicU64::new(0);

/// Counts one more and returns the count when it is a power of two, so a steady
/// stream warns a handful of times.
fn count_for_warning(counter: &AtomicU64) -> Option<u64> {
    let count = counter.fetch_add(1, Ordering::Relaxed) + 1;
    count.is_power_of_two().then_some(count)
}

fn warn_unrecognized_key(key: &OpaqueExtraKey) {
    if let Some(count) = count_for_warning(&UNRECOGNIZED_KEYS) {
        tracing::warn!(
            tag = key.tag.as_str(),
            count,
            "Unrecognized KV event extra key: blocks that carry it do not match requests"
        );
    }
}

fn warn_misaligned_keys(lists: usize, blocks: usize) {
    if let Some(count) = count_for_warning(&MISALIGNED_KEY_LISTS) {
        tracing::warn!(
            lists,
            blocks,
            count,
            "KV event extra_keys length differs from its block count: none of its blocks match requests"
        );
    }
}

/// Convert vLLM BlockStored extra_keys to block-level MM infos.
/// extra_keys is a list aligned with blocks:
/// - None => no MM content in that block
/// - ["hash1", "hash2", ...] => one or more MM objects in that block
/// - [[hash, start_offset], ...] => one or more MM objects with block-relative
///   start offsets (vLLM 0.19+)
pub fn extra_keys_to_block_mm_infos(
    extra_keys: Option<Vec<Option<Vec<ExtraKeyItem>>>>,
) -> Option<Vec<Option<BlockExtraInfo>>> {
    let extra_keys = extra_keys?;
    if extra_keys.is_empty() {
        return None;
    }

    let infos: Vec<Option<BlockExtraInfo>> = extra_keys
        .into_iter()
        .map(|block_keys| {
            let mm_objects: Vec<BlockMmObjectInfo> = block_keys
                .unwrap_or_default()
                .iter()
                .filter_map(|key| match key {
                    ExtraKeyItem::Hash(hash)
                    | ExtraKeyItem::HashWithSignedOffset((hash, _))
                    | ExtraKeyItem::HashWithUnsignedOffset((hash, _)) => {
                        parse_mm_hash_from_extra_key(hash)
                    }
                    ExtraKeyItem::Bytes(_)
                    | ExtraKeyItem::Signed(_)
                    | ExtraKeyItem::Unsigned(_)
                    | ExtraKeyItem::Float(_)
                    | ExtraKeyItem::Bool(_)
                    | ExtraKeyItem::Opaque(_) => None,
                })
                .map(|mm_hash| BlockMmObjectInfo {
                    mm_hash,
                    // vLLM extra_keys exposes MM start offsets but not MM lengths.
                    // Dynamo's block hash only depends on mm_hash today, so keep
                    // offsets empty rather than inventing a synthetic range.
                    offsets: vec![],
                })
                .collect();

            if mm_objects.is_empty() {
                None
            } else {
                Some(BlockExtraInfo { mm_objects })
            }
        })
        .collect();

    if infos.iter().all(|i| i.is_none()) {
        return None;
    }

    Some(infos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_embedding_bytes_are_not_cache_namespace() {
        let extra_keys = [Some(vec![ExtraKeyItem::Bytes(b"prompt-embed".to_vec())])];
        assert_eq!(extra_keys_to_cache_namespace(Some(&extra_keys), None), None);
    }

    #[test]
    fn untagged_strings_are_not_cache_namespaces() {
        let extra_keys = [Some(vec![ExtraKeyItem::Hash("tenant-a".to_string())])];
        assert_eq!(extra_keys_to_cache_namespace(Some(&extra_keys), None), None);
    }

    #[test]
    fn tagged_cache_namespace_is_decoded() {
        let extra_keys = [Some(vec![ExtraKeyItem::Hash(
            "dynamo-cache-salt:tenant-a".to_string(),
        )])];
        assert_eq!(
            extra_keys_to_cache_namespace(Some(&extra_keys), None).as_deref(),
            Some("tenant-a")
        );
    }

    #[test]
    fn cache_namespace_equal_to_lora_name_is_decoded() {
        let extra_keys = [Some(vec![
            ExtraKeyItem::Hash("adapter-a".to_string()),
            ExtraKeyItem::Hash("dynamo-cache-salt:adapter-a".to_string()),
        ])];
        assert_eq!(
            extra_keys_to_cache_namespace(Some(&extra_keys), Some("adapter-a")).as_deref(),
            Some("adapter-a")
        );
    }

    #[test]
    fn unrecognized_keys_are_counted() {
        let keys: Vec<Option<Vec<ExtraKeyItem>>> = rmp_serde::from_slice(
            &rmp_serde::to_vec(&serde_json::json!([[["fold-count-test", "x"]], null])).unwrap(),
        )
        .unwrap();
        let before = UNRECOGNIZED_KEYS.load(Ordering::Relaxed);
        for _ in 0..3 {
            assert!(unmapped_extra_key_folds(Some(&keys), 2, None, None).is_some());
        }
        // Other tests count unrecognized keys concurrently.
        assert!(UNRECOGNIZED_KEYS.load(Ordering::Relaxed) >= before + 3);
    }

    #[test]
    fn misaligned_lists_fold_every_block_and_are_counted() {
        let before = MISALIGNED_KEY_LISTS.load(Ordering::Relaxed);
        for lists in [vec![None], vec![None, None, None]] {
            assert_eq!(
                unmapped_extra_key_folds(Some(&lists), 2, None, None),
                Some(vec![true; 2])
            );
        }
        // Other tests count misaligned lists concurrently.
        assert!(MISALIGNED_KEY_LISTS.load(Ordering::Relaxed) >= before + 2);
    }
}
