// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust prefix block hashing matching vLLM's `hash_block_tokens`,
//! `get_request_block_hasher`, and `init_none_hash`.
//!
//! Supports vLLM's two cryptographic prefix-caching hash algorithms:
//! - `sha256`: SHA-256 over CPython `pickle.dumps(obj, protocol=5)`.
//! - `sha256_cbor`: SHA-256 over canonical CBOR (`cbor2.dumps(obj, canonical=True)`).

use sha2::{Digest, Sha256};

/// vLLM's default `NONE_HASH` seed when `PYTHONHASHSEED` is unset.
pub const DEFAULT_NONE_HASH_SEED: &str = "vllm-none-hash";

/// CPython's C pickler opens a second `FRAME` once a frame reaches 64 KiB.
/// Larger keys are rejected so we never emit a mismatched digest.
const PICKLE_FRAME_SIZE_TARGET: usize = 64 * 1024;

const PICKLE_MEMOIZE: u8 = 0x94;
const CBOR_BYTES: u8 = 0x40;
const CBOR_TEXT: u8 = 0x60;
const CBOR_ARRAY: u8 = 0x80;
const CBOR_NULL: u8 = 0xf6;

/// Prefix-caching hash algorithm used by a vLLM engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VllmHashAlgo {
    /// vLLM default: `pickle.dumps(obj, protocol=5)` hashed with SHA-256.
    #[default]
    Sha256,
    /// `cbor2.dumps(obj, canonical=True)` hashed with SHA-256.
    Sha256Cbor,
}

impl VllmHashAlgo {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "sha256" => Some(Self::Sha256),
            "sha256_cbor" => Some(Self::Sha256Cbor),
            _ => None,
        }
    }
}

/// Derive vLLM's initial `NONE_HASH` from `seed` (`init_none_hash(hash_fn)`).
pub fn init_none_hash(algo: VllmHashAlgo, seed: &str) -> Option<[u8; 32]> {
    let mut encoded = Vec::with_capacity(seed.len() + 24);
    match algo {
        VllmHashAlgo::Sha256 => encode_pickle_seed(&mut encoded, seed)?,
        VllmHashAlgo::Sha256Cbor => encode_cbor_str(&mut encoded, seed),
    }
    Some(Sha256::digest(&encoded).into())
}

/// Convert a 32-byte vLLM `BlockHash` to the 64-bit integer emitted when
/// `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1` (`int.from_bytes(h, "big") & ((1 << 64) - 1)`).
pub fn block_hash_to_external_u64(hash: &[u8; 32]) -> u64 {
    let tail: [u8; 8] = hash[24..32].try_into().expect("32-byte digest tail");
    u64::from_be_bytes(tail)
}

/// Convert a 64-hex-char vLLM `BlockHash` string to its 64-bit event hash.
pub fn block_hash_hex_to_external_u64(hex: &str) -> Option<u64> {
    if hex.len() != 64 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(&hex[48..64], 16).ok()
}

/// Hash all full blocks of `tokens` using vLLM's chained prefix hash.
///
/// Matches `vllm.v1.core.kv_cache_utils.get_request_block_hasher`:
/// - Partial trailing blocks are not hashed.
/// - When `num_lookahead_tokens > 0`, a block is hashed only once its lookahead
///   tokens are present in `tokens`, and its extra keys become `(base, *lookahead)`.
/// - A non-empty `cache_salt` adds `(("cache_salt", salt),)` to block 0 only.
/// - Returns `None` if an input cannot be encoded identically to CPython pickle.
pub fn hash_vllm_blocks(
    tokens: &[u32],
    block_size: u32,
    algo: VllmHashAlgo,
    none_hash_seed: Option<&str>,
    cache_salt: Option<&str>,
    num_lookahead_tokens: u32,
) -> Option<Vec<[u8; 32]>> {
    let block_size = block_size as usize;
    let lookahead = num_lookahead_tokens as usize;
    if block_size == 0 {
        return Some(Vec::new());
    }

    // The engine core decodes the salt from msgpack, so pickle writes it out in full even
    // when it equals the "cache_salt" tag (memoization is by object identity).
    let cache_salt = cache_salt.filter(|salt| !salt.is_empty());

    let seed = none_hash_seed.unwrap_or(DEFAULT_NONE_HASH_SEED);
    let mut parent = init_none_hash(algo, seed)?;

    let num_blocks = tokens.len().saturating_sub(lookahead) / block_size;
    let mut hashes = Vec::with_capacity(num_blocks);
    let mut buffer = Vec::new();

    for block_idx in 0..num_blocks {
        let start = block_idx * block_size;
        let end = start + block_size;
        let block_tokens = &tokens[start..end];
        let block_salt = (block_idx == 0).then_some(cache_salt).flatten();
        let lookahead_slice = &tokens[end..end + lookahead];

        buffer.clear();
        match algo {
            VllmHashAlgo::Sha256 => {
                encode_pickle_block(
                    &mut buffer,
                    &parent,
                    block_tokens,
                    block_salt,
                    lookahead_slice,
                )?;
            }
            VllmHashAlgo::Sha256Cbor => {
                encode_cbor_block(
                    &mut buffer,
                    &parent,
                    block_tokens,
                    block_salt,
                    lookahead_slice,
                );
            }
        }
        parent = Sha256::digest(&buffer).into();
        hashes.push(parent);
    }

    Some(hashes)
}

fn finish_pickle_frame(out: &mut [u8], frame_len_at: usize) -> Option<()> {
    let frame_len = out.len() - frame_len_at - 8;
    if frame_len >= PICKLE_FRAME_SIZE_TARGET {
        return None;
    }
    out[frame_len_at..frame_len_at + 8].copy_from_slice(&(frame_len as u64).to_le_bytes());
    Some(())
}

fn begin_pickle_frame(out: &mut Vec<u8>) -> usize {
    // PROTO 5, then FRAME with an 8-byte little-endian payload length.
    out.extend_from_slice(&[0x80, 0x05, 0x95]);
    let frame_len_at = out.len();
    out.extend_from_slice(&[0; 8]);
    frame_len_at
}

fn encode_pickle_seed(out: &mut Vec<u8>, seed: &str) -> Option<()> {
    let frame_len_at = begin_pickle_frame(out);
    write_pickle_str(out, seed)?;
    out.push(b'.');
    finish_pickle_frame(out, frame_len_at)
}

fn encode_pickle_block(
    out: &mut Vec<u8>,
    parent: &[u8; 32],
    block_tokens: &[u32],
    cache_salt: Option<&str>,
    lookahead_tokens: &[u32],
) -> Option<()> {
    let frame_len_at = begin_pickle_frame(out);

    // SHORT_BINBYTES for the 32-byte parent digest.
    out.push(b'C');
    out.push(parent.len() as u8);
    out.extend_from_slice(parent);
    out.push(PICKLE_MEMOIZE);

    write_pickle_tuple(out, block_tokens.len(), |out| {
        for &token in block_tokens {
            write_pickle_u32(out, token);
        }
        Some(())
    })?;

    if lookahead_tokens.is_empty() {
        write_pickle_base_extra_keys(out, cache_salt)?;
    } else {
        write_pickle_tuple(out, 1 + lookahead_tokens.len(), |out| {
            write_pickle_base_extra_keys(out, cache_salt)?;
            for &token in lookahead_tokens {
                write_pickle_u32(out, token);
            }
            Some(())
        })?;
    }

    // TUPLE3 for (parent, block_tokens, extra_keys), MEMOIZE, STOP.
    out.extend_from_slice(&[0x87, PICKLE_MEMOIZE, b'.']);
    finish_pickle_frame(out, frame_len_at)
}

fn write_pickle_base_extra_keys(out: &mut Vec<u8>, cache_salt: Option<&str>) -> Option<()> {
    match cache_salt {
        None => {
            out.push(b'N');
            Some(())
        }
        Some(salt) => write_pickle_tuple(out, 1, |out| {
            write_pickle_tuple(out, 2, |out| {
                write_pickle_str(out, "cache_salt")?;
                write_pickle_str(out, salt)
            })
        }),
    }
}

fn write_pickle_tuple(
    out: &mut Vec<u8>,
    len: usize,
    write_items: impl FnOnce(&mut Vec<u8>) -> Option<()>,
) -> Option<()> {
    if len == 0 {
        out.push(b')');
        return Some(());
    }
    if len > 3 {
        out.push(b'(');
    }
    write_items(out)?;
    out.push(match len {
        1 => 0x85, // TUPLE1
        2 => 0x86, // TUPLE2
        3 => 0x87, // TUPLE3
        _ => b't', // TUPLE
    });
    out.push(PICKLE_MEMOIZE);
    Some(())
}

fn write_pickle_u32(out: &mut Vec<u8>, value: u32) {
    match value {
        0..=0xff => out.extend_from_slice(&[b'K', value as u8]),
        0x100..=0xffff => {
            out.push(b'M');
            out.extend_from_slice(&(value as u16).to_le_bytes());
        }
        0x1_0000..=0x7fff_ffff => {
            out.push(b'J');
            out.extend_from_slice(&value.to_le_bytes());
        }
        // Values >= 2^31 do not fit signed 32-bit BININT; CPython writes LONG1 (5 LE bytes).
        0x8000_0000..=0xffff_ffff => {
            out.extend_from_slice(&[0x8a, 0x05]);
            out.extend_from_slice(&value.to_le_bytes());
            out.push(0x00);
        }
    }
}

fn write_pickle_str(out: &mut Vec<u8>, value: &str) -> Option<()> {
    match u8::try_from(value.len()) {
        Ok(len) => out.extend_from_slice(&[0x8c, len]),
        Err(_) => {
            out.push(b'X');
            out.extend_from_slice(&u32::try_from(value.len()).ok()?.to_le_bytes());
        }
    }
    out.extend_from_slice(value.as_bytes());
    out.push(PICKLE_MEMOIZE);
    Some(())
}

fn encode_cbor_str(out: &mut Vec<u8>, value: &str) {
    write_cbor_head(out, CBOR_TEXT, value.len() as u64);
    out.extend_from_slice(value.as_bytes());
}

fn encode_cbor_block(
    out: &mut Vec<u8>,
    parent: &[u8; 32],
    block_tokens: &[u32],
    cache_salt: Option<&str>,
    lookahead_tokens: &[u32],
) {
    out.push(CBOR_ARRAY | 3);
    write_cbor_head(out, CBOR_BYTES, parent.len() as u64);
    out.extend_from_slice(parent);
    write_cbor_head(out, CBOR_ARRAY, block_tokens.len() as u64);
    for &token in block_tokens {
        write_cbor_head(out, 0x00, u64::from(token));
    }
    if lookahead_tokens.is_empty() {
        write_cbor_base_extra_keys(out, cache_salt);
    } else {
        write_cbor_head(out, CBOR_ARRAY, (1 + lookahead_tokens.len()) as u64);
        write_cbor_base_extra_keys(out, cache_salt);
        for &token in lookahead_tokens {
            write_cbor_head(out, 0x00, u64::from(token));
        }
    }
}

fn write_cbor_base_extra_keys(out: &mut Vec<u8>, cache_salt: Option<&str>) {
    match cache_salt {
        None => out.push(CBOR_NULL),
        Some(salt) => {
            out.push(CBOR_ARRAY | 1);
            out.push(CBOR_ARRAY | 2);
            encode_cbor_str(out, "cache_salt");
            encode_cbor_str(out, salt);
        }
    }
}

fn write_cbor_head(out: &mut Vec<u8>, major: u8, value: u64) {
    match value {
        0..=23 => out.push(major | value as u8),
        24..=0xff => out.extend_from_slice(&[major | 24, value as u8]),
        0x100..=0xffff => {
            out.push(major | 25);
            out.extend_from_slice(&(value as u16).to_be_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(major | 26);
            out.extend_from_slice(&(value as u32).to_be_bytes());
        }
        _ => {
            out.push(major | 27);
            out.extend_from_slice(&value.to_be_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::shared_cache::hex_encode;
    use super::*;

    const EDGE_TOKENS: [u32; 10] = [0, 1, 23, 24, 255, 256, 65535, 65536, 151_645, 0x7fff_ffff];

    fn repeated_edge_prompt() -> Vec<u32> {
        let mut prompt = Vec::with_capacity(32);
        for _ in 0..3 {
            prompt.extend_from_slice(&EDGE_TOKENS);
        }
        prompt.extend_from_slice(&[7, 8]);
        prompt
    }

    #[test]
    fn test_init_none_hash_matches_vllm_default_and_custom_seeds() {
        assert_eq!(
            hex_encode(&init_none_hash(VllmHashAlgo::Sha256, DEFAULT_NONE_HASH_SEED).unwrap()),
            "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198"
        );
        assert_eq!(
            hex_encode(&init_none_hash(VllmHashAlgo::Sha256Cbor, DEFAULT_NONE_HASH_SEED).unwrap()),
            "9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0"
        );
        assert_eq!(
            hex_encode(&init_none_hash(VllmHashAlgo::Sha256, "custom-seed").unwrap()),
            "924039c90a167b911fc350f1b89b0bc32437c10883b718dce158da870a06b1e7"
        );
        assert_eq!(
            hex_encode(&init_none_hash(VllmHashAlgo::Sha256, &"s".repeat(300)).unwrap()),
            "2b711bc62cb1e211c9d3ca5c41635662fdb84f7e1a2adac99d838824df265e0c"
        );
    }

    #[test]
    fn test_sha256_block_hashes_match_vllm_golden_vectors() {
        let prompt = repeated_edge_prompt();
        let hashes: Vec<String> =
            hash_vllm_blocks(&prompt, 16, VllmHashAlgo::Sha256, None, None, 0)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            hashes,
            vec![
                "00e88e4087ec88315eb29afe9c001411b274ead7ffbc56e35b824d2c8817b280",
                "70de07ec6eed1e78ee32aa5f2c17e7eddda8068507c29e9562b43e0f0a872fe0",
            ]
        );

        let block_1: Vec<String> =
            hash_vllm_blocks(&[0, 300, 70_000], 1, VllmHashAlgo::Sha256, None, None, 0)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            block_1,
            vec![
                "1876a790824e1c62cc68ce0472a1542ccc7bf2d1d5c9e53827fc516bb9f88601",
                "e66ffb905fd6547fc758c2df71343e839aa7a51f71ad3c7b0770016a493ed7cd",
                "e4b0a447a032eac68f97ed77776d9f506446b12d46ec513801b12717ecaf3c8c",
            ]
        );

        let block_3: Vec<String> =
            hash_vllm_blocks(&EDGE_TOKENS, 3, VllmHashAlgo::Sha256, None, None, 0)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            block_3,
            vec![
                "588c1268ece56d895e2730c39f59ae5f370f7ea121e4fdaa9569c7bca0ea6a00",
                "27f3c01741e55cd9536e7db68dfba985c5d39f267f66081f50f4de486588e20c",
                "bcfc515ddd274ab841f7c2a32d5b90a6dc4efb881d1c237b89437edafaedb691",
            ]
        );
    }

    #[test]
    fn test_sha256_cbor_block_hashes_match_vllm_golden_vectors() {
        let prompt = repeated_edge_prompt();
        let hashes: Vec<String> =
            hash_vllm_blocks(&prompt, 16, VllmHashAlgo::Sha256Cbor, None, None, 0)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            hashes,
            vec![
                "b4e3d7f45cf989fa34b8f87e41e8da20296ed03ac04537e363d47ede8f6910aa",
                "ab9339ba27613a3dbdd8ad445cd43a3f8175baca60c547911cc500c3ec5b409d",
            ]
        );

        let block_1: Vec<String> = hash_vllm_blocks(
            &[0, 300, 70_000],
            1,
            VllmHashAlgo::Sha256Cbor,
            None,
            None,
            0,
        )
        .unwrap()
        .iter()
        .map(|h| hex_encode(h))
        .collect();
        assert_eq!(
            block_1,
            vec![
                "493f37dcda994a276ed9f9f27341b870a0da995cb22a36dc0e43fbf55d0cd662",
                "6edeb0b0002590ff50d03ea30340c737c56ec7670d25b43e727800e1b2b37514",
                "5b6d403bb7875016220be9de56c3271affb85e0a77f6e4b6ac442523277bad78",
            ]
        );
    }

    #[test]
    fn test_cache_salt_and_lookahead_match_vllm_golden_vectors() {
        let prompt = repeated_edge_prompt();

        let salted_sha256: Vec<String> =
            hash_vllm_blocks(&prompt, 5, VllmHashAlgo::Sha256, None, Some("tenant-1"), 0)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            salted_sha256,
            vec![
                "06241d30c0c0700c890353e7487fbad2355e3a3f4fc34c8bb54d75e8e3005a7f",
                "b2b9513d3e227a005a6bcacecf127ca8aded0ac9848aebe59b8fe6b23addae57",
                "e30ad49081e476993cd27585cab926c337f6148b271eeba88266660ffcf9ed0e",
                "ed73f2afc31b85ea1b745bcd37622a6e898905da9a21ce2d3c22471724ce311e",
                "f227e68c3740320b632eab7694f1adf994f84cc3175ee7b312112c390ff85419",
                "f46b061b047585f338cc8ea37c19f3fe634ea9b23d35985d759ba143ff19bc91",
            ]
        );

        let salted_lookahead_cbor: Vec<String> = hash_vllm_blocks(
            &prompt,
            5,
            VllmHashAlgo::Sha256Cbor,
            None,
            Some("tenant-1"),
            3,
        )
        .unwrap()
        .iter()
        .map(|h| hex_encode(h))
        .collect();
        assert_eq!(
            salted_lookahead_cbor,
            vec![
                "ec7caf3a4a17c4680fa13870361419627219bf4b90f6c678370584de10016ec8",
                "65f8d7ae0df13ce22ffe42343e0376664363cb41382f553263c79d3ab3aff18a",
                "f2a9ffd77b13a777998504e2ebcda27a964ee857964bfbce9f10aa3abdb28d25",
                "65541a79ee789b6f09e34a1619430402e6884bf2b1cfc04acb0e346baafb7e26",
                "798b35d9c87d9e14182d410b87757a5c90fd3b3054204af3b0a0e014646deb01",
            ]
        );

        let lookahead_1_sha256: Vec<String> =
            hash_vllm_blocks(&prompt, 5, VllmHashAlgo::Sha256, None, None, 1)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            lookahead_1_sha256[0],
            "3c7c5bb68aa46add1384d9ea79ddb81fc222eada29c779ff6a3a50485fc44e28"
        );
        assert_eq!(
            lookahead_1_sha256[5],
            "158d6ea13b7352c92eb0cd1fc2ce1683b2b3ab280351d2901a4f500ee4c032e8"
        );

        let lookahead_1_cbor: Vec<String> =
            hash_vllm_blocks(&prompt, 5, VllmHashAlgo::Sha256Cbor, None, None, 1)
                .unwrap()
                .iter()
                .map(|h| hex_encode(h))
                .collect();
        assert_eq!(
            lookahead_1_cbor[0],
            "2cd1c535592d7e8f81d1153412b0c7fb319d247d1c27098daee7261bd53392c1"
        );
        assert_eq!(
            lookahead_1_cbor[5],
            "a7f254fe782288d4a742c4fb9057e94edb970e8584c3e3b958baae0b259614ad"
        );

        // Values >= 2^31 match CPython LONG1 encoding.
        let wide_tokens = [
            0,
            1,
            255,
            256,
            65535,
            65536,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
        ];
        let wide_hash =
            hash_vllm_blocks(&wide_tokens, 9, VllmHashAlgo::Sha256, None, None, 0).unwrap();
        assert_eq!(
            hex_encode(&wide_hash[0]),
            "fdd3377b71154e8604b0e082d44cd1373b15a9a5c9b5ecfcb3ba1284dc56e78c"
        );
    }

    /// Expected values come from CPython 3.11 hashing the salt as vLLM 0.34's engine core
    /// receives it: decoded from a msgpack `EngineCoreRequest` by msgspec.
    #[test]
    fn test_cache_salt_matches_engine_core_pickle_bytes() {
        let none_hash = init_none_hash(VllmHashAlgo::Sha256, DEFAULT_NONE_HASH_SEED).unwrap();
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8];
        let cases = [
            (
                "cache_salt",
                "8005954f000000000000004320066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d7119894284b014b024b034b0474948c0a63616368655f73616c74948c0a63616368655f73616c74948694859487942e",
                [
                    "9909138b74a223a7e365df0bfad52fb7ece9156c441f3edd474f69a23c90bc7b",
                    "dd09450261bd2fd7cfabff444852b80cd79056eacf1d77ef85891a8fc697774e",
                ],
                [
                    "485f3d16259e1953c9867702307999fae6a198769c9aa12c92d0581f6446bd4f",
                    "67eb97aa8b74b1d4bb2d16b8b0b896417def5942dff06bebd97d3a59f054992c",
                ],
            ),
            (
                "dynamo-cache-salt:cache_salt",
                "80059561000000000000004320066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d7119894284b014b024b034b0474948c0a63616368655f73616c74948c1c64796e616d6f2d63616368652d73616c743a63616368655f73616c74948694859487942e",
                [
                    "2e5d142e578caeabda3007eb7c15d65b81cd6f2eaf1bce3bfdc9308c321cf790",
                    "842128f5fa3549b7b917ef6967ae2da321436f2723f28eb42e9135ccd8d979a8",
                ],
                [
                    "469c1fe841924fffcc3652ae95207d62a0faf5e15f888827ce5648e4cc8d6568",
                    "c5d4ada5658deee07ac75b7e15a2fa4890f76aa62e8488182e97d7c50278b49c",
                ],
            ),
        ];
        for (salt, pickle_block0, sha256, sha256_cbor) in cases {
            let mut block0 = Vec::new();
            encode_pickle_block(&mut block0, &none_hash, &tokens[..4], Some(salt), &[]).unwrap();
            assert_eq!(hex_encode(&block0), pickle_block0, "salt {salt:?}");
            for (algo, expected) in [
                (VllmHashAlgo::Sha256, sha256),
                (VllmHashAlgo::Sha256Cbor, sha256_cbor),
            ] {
                let hashes: Vec<String> = hash_vllm_blocks(&tokens, 4, algo, None, Some(salt), 0)
                    .unwrap()
                    .iter()
                    .map(|h| hex_encode(h))
                    .collect();
                assert_eq!(hashes, expected, "salt {salt:?}, {algo:?}");
            }
        }
    }

    #[test]
    fn test_block_hash_external_u64_uses_low_64_bits_big_endian() {
        let hash =
            hash_vllm_blocks(&[0, 300, 70_000], 1, VllmHashAlgo::Sha256, None, None, 0).unwrap()[0];
        let hex = hex_encode(&hash);
        assert_eq!(
            hex,
            "1876a790824e1c62cc68ce0472a1542ccc7bf2d1d5c9e53827fc516bb9f88601"
        );
        // Matches Python: int.from_bytes(bytes.fromhex(hex), "big") & ((1 << 64) - 1)
        assert_eq!(block_hash_to_external_u64(&hash), 0x27fc_516b_b9f8_8601);
        assert_eq!(
            block_hash_hex_to_external_u64(&hex),
            Some(0x27fc_516b_b9f8_8601)
        );
    }

    #[test]
    fn test_edge_cases_and_guardrails() {
        assert_eq!(
            hash_vllm_blocks(&[1, 2, 3], 4, VllmHashAlgo::Sha256, None, None, 0),
            Some(vec![])
        );
        assert_eq!(
            hash_vllm_blocks(&[1, 2, 3, 4], 4, VllmHashAlgo::Sha256, None, None, 1),
            Some(vec![])
        );
        assert_eq!(
            hash_vllm_blocks(&[1, 2, 3, 4], 4, VllmHashAlgo::Sha256, None, Some(""), 0),
            hash_vllm_blocks(&[1, 2, 3, 4], 4, VllmHashAlgo::Sha256, None, None, 0)
        );
        let huge = vec![70_000; 16 * 1024];
        assert_eq!(
            hash_vllm_blocks(&huge, 16 * 1024, VllmHashAlgo::Sha256, None, None, 0),
            None
        );
        assert!(
            hash_vllm_blocks(&huge, 16 * 1024, VllmHashAlgo::Sha256Cbor, None, None, 0).is_some()
        );
    }
}
