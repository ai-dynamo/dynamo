// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicU64, Ordering};

use dynamo_kv_hashing::multimodal::{
    BlockExtraInfo, BlockMmObjectInfo, parse_mm_hash_from_extra_key,
};
use dynamo_kv_hashing::{
    LocalBlockHash, TokenBlockMmInfo, compute_block_bytes_with_mm, compute_block_hash,
    compute_hash_v2, compute_salt_hash,
};

use super::types::{BlockExtraKeys, ExtraKeyItem};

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

/// A block with a key the request cannot reproduce folds even if it
/// carries image pairs. Keep pairs for the normalizer otherwise.
/// Not folded: the first occurrence of the event's LoRA name in each block, the
/// first Dynamo salt tag naming the event's namespace in the first block, marked
/// multimodal hashes, multimodal `(identifier, offset)` keys, and raw binary keys,
/// which `mark_first_raw_key_block` excludes. A list whose length differs from
/// the block count folds every block.
pub(super) fn decode_extra_keys(
    extra_keys: Option<Vec<Option<Vec<ExtraKeyItem>>>>,
    block_count: usize,
    lora_name: Option<&str>,
    cache_namespace: Option<&str>,
    read_image_pairs: bool,
) -> Option<Vec<BlockExtraKeys>> {
    let extra_keys = extra_keys?;
    if extra_keys.len() != block_count {
        warn_misaligned_keys(extra_keys.len(), block_count);
        return (block_count > 0).then(|| vec![BlockExtraKeys::Fold; block_count]);
    }
    let lora_name = lora_name.filter(|name| !name.is_empty());
    let cache_namespace = cache_namespace.filter(|namespace| !namespace.is_empty());
    let mut decoded = None;
    for (block, keys) in extra_keys.into_iter().enumerate() {
        let Some(keys) = keys else { continue };
        let namespace = if block == 0 { cache_namespace } else { None };
        let action = classify_keys(keys, lora_name, namespace, read_image_pairs);
        if !matches!(action, BlockExtraKeys::Legacy) {
            decoded.get_or_insert_with(|| vec![BlockExtraKeys::Legacy; block_count])[block] =
                action;
        }
    }
    decoded
}

/// Check every key, so each unrecognized one is counted.
fn classify_keys(
    keys: Vec<ExtraKeyItem>,
    mut unmatched_lora: Option<&str>,
    mut unmatched_namespace: Option<&str>,
    read_image_pairs: bool,
) -> BlockExtraKeys {
    let mut paired = false;
    let mut unmapped = false;
    for key in &keys {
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
            ExtraKeyItem::Opaque(_) => {
                warn_unrecognized_key();
                true
            }
            ExtraKeyItem::HashWithSignedOffset(_) | ExtraKeyItem::HashWithUnsignedOffset(_) => {
                paired = true;
                false
            }
            ExtraKeyItem::Bytes(_) => false,
        };
    }
    if unmapped {
        BlockExtraKeys::Fold
    } else if paired && read_image_pairs {
        BlockExtraKeys::ImagePairs(keys)
    } else {
        BlockExtraKeys::Legacy
    }
}

/// A folded block's local hash: its plain local hash mixed with its engine hash.
/// No request produces it, and blocks that differ only in a folded key, such as
/// two untagged salts on one prompt, keep separate index positions. The index
/// holds one engine hash per position, so stores chained under the second of two
/// such blocks would otherwise fail.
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

fn warn_unrecognized_key() {
    if let Some(count) = count_for_warning(&UNRECOGNIZED_KEYS) {
        tracing::warn!(
            unrecognized_keys = count,
            "Unrecognized KV event extra key: blocks that carry it do not match requests"
        );
    }
}

fn warn_misaligned_keys(extra_keys_len: usize, block_count: usize) {
    if let Some(count) = count_for_warning(&MISALIGNED_KEY_LISTS) {
        tracing::warn!(
            extra_keys_len,
            block_count,
            misaligned_lists = count,
            "KV event extra_keys length differs from its block count: none of its blocks match requests"
        );
    }
}

pub(super) enum ImageHash {
    Legacy,
    Universal(LocalBlockHash),
    Fold,
}

fn image_pair(key: &ExtraKeyItem) -> Option<(&str, i128)> {
    match key {
        ExtraKeyItem::HashWithSignedOffset((id, offset)) => Some((id, i128::from(*offset))),
        ExtraKeyItem::HashWithUnsignedOffset((id, offset)) => Some((id, i128::from(*offset))),
        _ => None,
    }
}

/// Marker blocks have already taken the legacy path. Check all remaining
/// IDs before interpreting any offsets, including those of adjacent images.
pub(super) fn universal_image_hash(
    keys: &[ExtraKeyItem],
    tokens: &[u32],
    placeholder: u32,
    lookahead: usize,
    cache_namespace: Option<&str>,
    lora_name: Option<&str>,
) -> ImageHash {
    let pairs = keys.iter().filter_map(image_pair);
    if pairs.clone().next().is_none()
        || !pairs.clone().all(|(id, _)| {
            id.len() == 64 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        })
    {
        return ImageHash::Legacy;
    }

    if lookahead == 0
        && let Some((origin, runs)) = image_runs(tokens, placeholder, pairs)
    {
        let bytes = compute_block_bytes_with_mm(tokens, origin, &runs);
        let seed = compute_salt_hash(cache_namespace, lora_name)
            .expect("string salt derivation is infallible");
        return ImageHash::Universal(LocalBlockHash(compute_block_hash(&bytes, seed)));
    }

    static INVALID_IMAGE_BLOCKS: AtomicU64 = AtomicU64::new(0);
    if let Some(count) = count_for_warning(&INVALID_IMAGE_BLOCKS) {
        tracing::warn!(
            invalid_image_blocks = count,
            lookahead,
            "Universal image block has invalid placeholder ranges or lookahead and cannot match requests"
        );
    }
    ImageHash::Fold
}

/// The canonical encoder expects prompt-relative runs. Put a continuation's
/// original start at zero and move the block origin forward by its first row.
/// In that coordinate system every following image starts within this block.
fn image_runs<'a>(
    tokens: &[u32],
    placeholder: u32,
    pairs: impl Iterator<Item = (&'a str, i128)>,
) -> Option<(usize, Vec<TokenBlockMmInfo>)> {
    let mut pairs = pairs.peekable();
    let origin = u32::try_from((-pairs.peek()?.1).max(0)).ok()? as usize;
    origin.checked_add(tokens.len())?;
    let mut runs = Vec::new();
    while let Some((id, offset)) = pairs.next() {
        let start = usize::try_from(offset.max(0)).ok()?;
        let limit = match pairs.peek() {
            Some((_, next)) => usize::try_from(*next).ok()?,
            None => tokens.len(),
        };
        // In wire order, a non-increasing start or second continuation
        // leaves an invalid or empty slice. Adjacent images stay separate.
        let length = tokens
            .get(start..limit)?
            .iter()
            .take_while(|&&token| token == placeholder)
            .count();
        let last_slot = start + length.checked_sub(1)?;
        let last_row = u32::try_from(last_slot as i128 - offset).ok()?;
        runs.push(TokenBlockMmInfo {
            mm_hash: u64::from_str_radix(&id[..16], 16).ok()?,
            offset: usize::try_from(origin as i128 + offset).ok()?,
            length: last_row as usize + 1,
        });
    }
    Some((origin, runs))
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
    marker_infos(extra_keys.as_deref())
}

/// The legacy path only uses hashes. Allocate its metadata on the first
/// Dynamo marker and leave signed offsets for the source-aware normalizer.
pub(super) fn marker_infos(
    keys: Option<&[Option<Vec<ExtraKeyItem>>]>,
) -> Option<Vec<Option<BlockExtraInfo>>> {
    let keys = keys?;
    let mut markers = None;
    for (block, items) in keys.iter().enumerate() {
        for key in items.iter().flatten() {
            let id = match key {
                ExtraKeyItem::Hash(id)
                | ExtraKeyItem::HashWithSignedOffset((id, _))
                | ExtraKeyItem::HashWithUnsignedOffset((id, _)) => id,
                _ => continue,
            };
            if let Some(mm_hash) = parse_mm_hash_from_extra_key(id) {
                let markers = markers.get_or_insert_with(|| vec![None; keys.len()]);
                let info =
                    markers[block].get_or_insert_with(|| BlockExtraInfo { mm_objects: vec![] });
                info.mm_objects.push(BlockMmObjectInfo {
                    mm_hash,
                    offsets: vec![],
                });
            }
        }
    }
    markers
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
}
