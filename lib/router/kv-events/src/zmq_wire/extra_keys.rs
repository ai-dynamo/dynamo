// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{LazyLock, Mutex, PoisonError};

use rustc_hash::FxHashMap;

use dynamo_kv_hashing::compute_hash_v2;
use dynamo_kv_hashing::multimodal::{
    BlockExtraInfo, BlockMmObjectInfo, parse_mm_hash_from_extra_key,
};

use super::types::{ExtraKeyItem, OpaqueExtraKey, TaggedExtraKey};

// Must match _DYNAMO_CACHE_SALT_PREFIX in components/src/dynamo/vllm/handlers.py.
pub const DYNAMO_CACHE_SALT_PREFIX: &str = "dynamo-cache-salt:";

/// Seed of fold digests and of the block seeds they produce.
const FOLD_DOMAIN: u64 = u64::from_le_bytes(*b"dyn-fold");

/// Tags of the encoding [`unmapped_extra_key_folds`] hashes. Changing one changes
/// folded block hashes.
#[derive(Clone, Copy)]
#[repr(u8)]
enum FoldKey {
    Str = 1,
    Signed = 2,
    Unsigned = 3,
    Float = 4,
    Bool = 5,
    Opaque = 6,
    TaggedSalt = 7,
    TaggedLoraName = 8,
    TaggedLoraPath = 9,
    Misaligned = 10,
}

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
        let salt = match key {
            ExtraKeyItem::Hash(value) => {
                if unmatched_lora.is_some_and(|name| name == value) {
                    unmatched_lora = None;
                    return None;
                }
                value
            }
            ExtraKeyItem::Tagged(TaggedExtraKey::CacheSalt(value)) => value,
            _ => return None,
        };
        salt.strip_prefix(DYNAMO_CACHE_SALT_PREFIX)
            .filter(|namespace| !namespace.is_empty())
            .map(str::to_owned)
    })
}

/// Digest, per block, of the extra keys a request cannot reproduce. Conversion
/// folds a non-zero digest into that block's hash seed, so no request reaches
/// the block, nor the blocks chained after it. Other blocks keep the hashes
/// requests compute, so the blocks before the first such key stay reachable.
///
/// Mapped, and not folded: the first occurrence of the event's LoRA name in each
/// block, and in the first block the first Dynamo salt tag naming the event's
/// namespace, both bare or tagged; bare marked multimodal hashes. Left as
/// before, bare or tagged: multimodal `(identifier, offset)` keys, so token-only
/// multimodal requests still match native identifiers, and raw binary keys,
/// which `mark_first_raw_key_block` excludes. Every other key is folded in
/// producer order, including the path of a tagged LoRA key, and an `extra_keys`
/// list whose length differs from the block count folds every block.
///
/// Returns `None` when no block folds, otherwise one digest per block, 0 where
/// the block does not fold.
pub(super) fn unmapped_extra_key_folds(
    extra_keys: Option<&[Option<Vec<ExtraKeyItem>>]>,
    block_count: usize,
    lora_name: Option<&str>,
    cache_namespace: Option<&str>,
) -> Option<Vec<u64>> {
    let extra_keys = extra_keys?;
    let lora_name = lora_name.filter(|name| !name.is_empty());
    let cache_namespace = cache_namespace.filter(|namespace| !namespace.is_empty());
    let mut folds: Option<Vec<u64>> = None;
    let mut encoded = Vec::new();
    for block in 0..block_count {
        encoded.clear();
        if extra_keys.len() != block_count {
            encoded.push(FoldKey::Misaligned as u8);
            encoded.extend_from_slice(&(block_count as u64).to_le_bytes());
            encoded.extend_from_slice(&(extra_keys.len() as u64).to_le_bytes());
        }
        if let Some(Some(keys)) = extra_keys.get(block) {
            let namespace = if block == 0 { cache_namespace } else { None };
            encode_unmapped_keys(keys, lora_name, namespace, &mut encoded);
        }
        if !encoded.is_empty() {
            let digest = compute_hash_v2(&encoded, FOLD_DOMAIN).max(1);
            folds.get_or_insert_with(|| vec![0; block_count])[block] = digest;
        }
    }
    folds
}

fn encode_unmapped_keys(
    keys: &[ExtraKeyItem],
    mut unmatched_lora: Option<&str>,
    mut unmatched_namespace: Option<&str>,
    out: &mut Vec<u8>,
) {
    let mut is_namespace_tag = |salt: &str| {
        let matched = unmatched_namespace.is_some()
            && salt.strip_prefix(DYNAMO_CACHE_SALT_PREFIX) == unmatched_namespace;
        if matched {
            unmatched_namespace = None;
        }
        matched
    };
    for key in keys {
        match key {
            ExtraKeyItem::Hash(value) => {
                if unmatched_lora == Some(value.as_str()) {
                    unmatched_lora = None;
                } else if !is_namespace_tag(value) && parse_mm_hash_from_extra_key(value).is_none()
                {
                    write_text(out, FoldKey::Str, value);
                }
            }
            ExtraKeyItem::Tagged(TaggedExtraKey::CacheSalt(salt)) => {
                if !is_namespace_tag(salt) {
                    write_text(out, FoldKey::TaggedSalt, salt);
                }
            }
            ExtraKeyItem::Tagged(TaggedExtraKey::Lora { name, path }) => {
                if unmatched_lora == Some(name.as_str()) {
                    unmatched_lora = None;
                } else {
                    write_text(out, FoldKey::TaggedLoraName, name);
                }
                // Requests name the adapter but not its path, which vLLM hashes.
                write_text(out, FoldKey::TaggedLoraPath, path);
            }
            ExtraKeyItem::Signed(value) => write_fixed(out, FoldKey::Signed, value.to_le_bytes()),
            ExtraKeyItem::Unsigned(value) => {
                write_fixed(out, FoldKey::Unsigned, value.to_le_bytes())
            }
            ExtraKeyItem::Float(value) => {
                write_fixed(out, FoldKey::Float, value.to_bits().to_le_bytes())
            }
            ExtraKeyItem::Bool(value) => write_fixed(out, FoldKey::Bool, [u8::from(*value)]),
            ExtraKeyItem::Opaque(key) => {
                record_opaque_fold(key);
                write_fixed(out, FoldKey::Opaque, key.digest.to_le_bytes());
            }
            ExtraKeyItem::HashWithSignedOffset(_)
            | ExtraKeyItem::HashWithUnsignedOffset(_)
            | ExtraKeyItem::Tagged(TaggedExtraKey::Mm(..))
            | ExtraKeyItem::Bytes(_)
            | ExtraKeyItem::Tagged(TaggedExtraKey::PromptEmbeds(_)) => {}
        }
    }
}

fn write_text(out: &mut Vec<u8>, tag: FoldKey, text: &str) {
    out.push(tag as u8);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn write_fixed<const N: usize>(out: &mut Vec<u8>, tag: FoldKey, bytes: [u8; N]) {
    out.push(tag as u8);
    out.extend_from_slice(&bytes);
}

/// The hash seed of a folded block: its salt seed mixed with the block's fold
/// digest. It is a hash rather than a sum, so no request seed equals it except by
/// a 64-bit collision.
pub(super) fn fold_block_seed(base_seed: u64, digest: u64) -> u64 {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&base_seed.to_le_bytes());
    bytes[8..].copy_from_slice(&digest.to_le_bytes());
    compute_hash_v2(&bytes, FOLD_DOMAIN)
}

/// Distinct opaque-key tags counted on their own; later tags share one count.
const MAX_OPAQUE_TAGS: usize = 64;
const OTHER_OPAQUE_TAGS: &str = "<other>";

static OPAQUE_FOLDS: LazyLock<Mutex<FxHashMap<String, u64>>> = LazyLock::new(Default::default);

/// Count a folded opaque key by its tag, and warn on each power-of-two count so
/// a steady stream of one unknown shape logs a handful of times.
fn record_opaque_fold(key: &OpaqueExtraKey) {
    let (tag, count) = count_opaque_fold(
        &mut OPAQUE_FOLDS.lock().unwrap_or_else(PoisonError::into_inner),
        &key.tag,
    );
    if count.is_power_of_two() {
        tracing::warn!(
            tag,
            count,
            "Folding an unrecognized KV event extra key: no request can match the block that carries it"
        );
    }
}

/// Bump the count of `tag`, or the shared count once `MAX_OPAQUE_TAGS` tags have their own.
fn count_opaque_fold<'a>(counts: &mut FxHashMap<String, u64>, tag: &'a str) -> (&'a str, u64) {
    let tag = if counts.len() < MAX_OPAQUE_TAGS || counts.contains_key(tag) {
        tag
    } else {
        OTHER_OPAQUE_TAGS
    };
    let count = match counts.get_mut(tag) {
        Some(count) => {
            *count += 1;
            *count
        }
        None => {
            counts.insert(tag.to_owned(), 1);
            1
        }
    };
    (tag, count)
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
                    | ExtraKeyItem::HashWithUnsignedOffset((hash, _))
                    | ExtraKeyItem::Tagged(TaggedExtraKey::Mm(hash, _)) => {
                        parse_mm_hash_from_extra_key(hash)
                    }
                    ExtraKeyItem::Bytes(_)
                    | ExtraKeyItem::Signed(_)
                    | ExtraKeyItem::Unsigned(_)
                    | ExtraKeyItem::Float(_)
                    | ExtraKeyItem::Bool(_)
                    | ExtraKeyItem::Tagged(_)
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
    fn tagged_cache_salt_is_a_cache_namespace() {
        let tagged = |salt: &str| {
            [Some(vec![
                ExtraKeyItem::Tagged(TaggedExtraKey::Lora {
                    name: "dynamo-cache-salt:adapter-a".to_string(),
                    path: "/a".to_string(),
                }),
                ExtraKeyItem::Tagged(TaggedExtraKey::CacheSalt(salt.to_string())),
            ])]
        };
        assert_eq!(
            extra_keys_to_cache_namespace(Some(&tagged("dynamo-cache-salt:tenant-a")), None)
                .as_deref(),
            Some("tenant-a")
        );
        assert_eq!(
            extra_keys_to_cache_namespace(Some(&tagged("tenant-a")), None),
            None
        );
    }

    fn hash(value: &str) -> ExtraKeyItem {
        ExtraKeyItem::Hash(value.to_string())
    }

    /// The fold of a one-block event whose block carries `keys`, or 0.
    fn block_fold(keys: Vec<ExtraKeyItem>) -> u64 {
        unmapped_extra_key_folds(Some(&[Some(keys)]), 1, None, None).map_or(0, |folds| folds[0])
    }

    #[test]
    fn fold_digests_and_seeds_are_pinned() {
        // Changing any of these changes the hashes workers publish.
        assert_eq!(block_fold(vec![hash("tenant-a")]), 0xb8a5_4e9f_150d_8d07);
        assert_eq!(
            block_fold(vec![ExtraKeyItem::Signed(7)]),
            0xce6e_1f35_2c95_603c
        );
        assert_eq!(
            block_fold(vec![ExtraKeyItem::Tagged(TaggedExtraKey::Lora {
                name: "adapter-a".to_string(),
                path: "/a".to_string(),
            })]),
            0x51dd_970d_f901_b7f5
        );
        assert_eq!(
            unmapped_extra_key_folds(Some(&[None]), 2, None, None),
            Some(vec![0x7634_103d_a23d_2f7d; 2])
        );
        assert_eq!(fold_block_seed(1337, 42), 0x1e83_f139_5aa3_1106);
    }

    #[test]
    fn fold_digests_separate_order_type_and_length() {
        assert_ne!(
            block_fold(vec![hash("a"), hash("b")]),
            block_fold(vec![hash("b"), hash("a")])
        );
        assert_ne!(
            block_fold(vec![hash("ab"), hash("c")]),
            block_fold(vec![hash("a"), hash("bc")])
        );
        let sevens = [
            hash("7"),
            ExtraKeyItem::Signed(7),
            ExtraKeyItem::Unsigned(7),
            ExtraKeyItem::Float(7.0),
            ExtraKeyItem::Bool(true),
            ExtraKeyItem::Tagged(TaggedExtraKey::CacheSalt("7".to_string())),
            ExtraKeyItem::Tagged(TaggedExtraKey::Lora {
                name: "7".to_string(),
                path: String::new(),
            }),
            ExtraKeyItem::Tagged(TaggedExtraKey::Lora {
                name: String::new(),
                path: "7".to_string(),
            }),
            ExtraKeyItem::Opaque(OpaqueExtraKey {
                digest: 7,
                tag: "fold-unit-tests".to_string(),
            }),
        ];
        let digests: std::collections::HashSet<u64> = sevens
            .into_iter()
            .map(|key| block_fold(vec![key]))
            .collect();
        assert_eq!(digests.len(), 9);
        assert!(!digests.contains(&0));

        // Misalignment folds every block, and the counts separate the digests.
        let short = unmapped_extra_key_folds(Some(&[None]), 2, None, None).unwrap();
        let long = unmapped_extra_key_folds(Some(&[None, None, None]), 2, None, None).unwrap();
        assert!(short.iter().chain(&long).all(|&fold| fold != 0));
        assert_ne!(short[0], long[0]);
        // A block's own unmapped keys still count when the list is misaligned.
        let with_key =
            unmapped_extra_key_folds(Some(&[Some(vec![hash("a")])]), 2, None, None).unwrap();
        assert_ne!(with_key[0], short[0]);
        assert_eq!(with_key[1], short[1]);
    }

    #[test]
    fn fold_seed_depends_on_the_salt_seed_and_the_digest() {
        assert_ne!(fold_block_seed(1337, 42), fold_block_seed(1338, 42));
        assert_ne!(fold_block_seed(1337, 42), fold_block_seed(1337, 43));
        assert_ne!(fold_block_seed(1337, 42), fold_block_seed(42, 1337));
    }

    #[test]
    fn opaque_folds_are_counted_by_tag() {
        let keys: Vec<Option<Vec<ExtraKeyItem>>> = rmp_serde::from_slice(
            &rmp_serde::to_vec(&serde_json::json!([[["fold-count-test", "x"]], null])).unwrap(),
        )
        .unwrap();
        let count = || {
            OPAQUE_FOLDS
                .lock()
                .unwrap()
                .get("fold-count-test")
                .copied()
                .unwrap_or(0)
        };
        let before = count();
        for _ in 0..3 {
            assert!(unmapped_extra_key_folds(Some(&keys), 2, None, None).is_some());
        }
        assert_eq!(count(), before + 3);

        let mut counts = FxHashMap::default();
        for tag in 0..MAX_OPAQUE_TAGS {
            assert_eq!(count_opaque_fold(&mut counts, &tag.to_string()).1, 1);
        }
        assert_eq!(count_opaque_fold(&mut counts, "0"), ("0", 2));
        assert_eq!(
            count_opaque_fold(&mut counts, "late"),
            (OTHER_OPAQUE_TAGS, 1)
        );
        assert_eq!(
            count_opaque_fold(&mut counts, "later"),
            (OTHER_OPAQUE_TAGS, 2)
        );
        assert_eq!(counts.len(), MAX_OPAQUE_TAGS + 1);
    }
}
