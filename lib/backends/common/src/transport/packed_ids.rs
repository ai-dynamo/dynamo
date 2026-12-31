// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prompt's token ids written as a packed protobuf field in one pass.
//!
//! prost writes a packed repeated integer field one varint byte at a time: each byte is a
//! separate append to the output buffer, after it has sized the field once per enclosing message.
//! With a 50k-token prompt that is most of the CPU a sidecar spends sending a request.
//! `PackedIds` writes the same bytes after sizing the ids once.

use bytes::BufMut;
use prost::encoding::{WireType, encode_key, encode_varint, encoded_len_varint, key_len};

/// A token id as a generated message holds it.
pub trait PackedId: Copy + Send + Sync + 'static {
    /// The value protobuf writes as a varint.
    fn varint(self) -> u64;
}

impl PackedId for u32 {
    #[inline]
    fn varint(self) -> u64 {
        u64::from(self)
    }
}

/// `int64`: protobuf writes a negative value as its 64-bit two's complement, in ten bytes.
impl PackedId for i64 {
    #[inline]
    fn varint(self) -> u64 {
        self as u64
    }
}

/// Size the token vector once, before dispatch. Reuse that length for the
/// protobuf length prefixes when tonic asks the codec to write the request.
pub struct PackedIds<T> {
    ids: Vec<T>,
    packed: usize,
}

impl<T: PackedId> PackedIds<T> {
    pub fn new(ids: Vec<T>) -> Self {
        let packed = ids.iter().map(|&id| encoded_len_varint(id.varint())).sum();
        Self { ids, packed }
    }

    pub fn encoded_len(&self, path: &[u32]) -> usize {
        let (&field, messages) = path.split_last().expect("a path names the packed field");
        // Prost omits an empty repeated field but retains its enclosing messages.
        let len = if self.ids.is_empty() {
            0
        } else {
            field_len(field, self.packed)
        };
        messages
            .iter()
            .rev()
            .fold(len, |size, &field| field_len(field, size))
    }

    pub fn write(&self, path: &[u32], dst: &mut impl BufMut) {
        let (&ids_field, messages) = path.split_last().expect("a path names the packed field");
        for (depth, &field) in messages.iter().enumerate() {
            let content = self.encoded_len(&path[depth + 1..]);
            encode_key(field, WireType::LengthDelimited, dst);
            encode_varint(content as u64, dst);
        }
        if self.ids.is_empty() {
            return;
        }
        encode_key(ids_field, WireType::LengthDelimited, dst);
        encode_varint(self.packed as u64, dst);
        let mut block = [0u8; BLOCK_IDS * MAX_VARINT_LEN];
        for ids in self.ids.chunks(BLOCK_IDS) {
            let len = pack_varints(ids, &mut block);
            dst.put_slice(&block[..len]);
        }
    }
}

/// Encoded length of length-delimited field `field` holding `content` bytes.
fn field_len(field: u32, content: usize) -> usize {
    key_len(field) + encoded_len_varint(content as u64) + content
}

/// Ids packed into the stack block before each append to the output.
const BLOCK_IDS: usize = 512;

/// Bytes in the longest varint, a 64-bit value.
const MAX_VARINT_LEN: usize = 10;

/// The continuation bits of a varint of `len` bytes, as the low bytes of a little-endian word.
const CONTINUATION: [u32; 5] = [0, 0, 0x80, 0x8080, 0x80_8080];

/// Write `ids` as varints into `out`, which must hold `MAX_VARINT_LEN` bytes per id: an id below
/// 2^28 is stored as a whole 4-byte word, of which a shorter varint keeps only the first bytes.
/// Returns the packed length.
fn pack_varints<T: PackedId>(ids: &[T], out: &mut [u8]) -> usize {
    let mut at = 0;
    for &id in ids {
        let mut value = id.varint();
        if value < 1 << 28 {
            // Token ids land here. Spread the four 7-bit groups over four bytes, then set the
            // continuation bits. Bytes past the varint's length are zero and the next id
            // overwrites them.
            let id = value as u32;
            let len = 1
                + usize::from(id >= 1 << 7)
                + usize::from(id >= 1 << 14)
                + usize::from(id >= 1 << 21);
            let word = (id & 0x7f)
                | ((id << 1) & 0x7f00)
                | ((id << 2) & 0x7f_0000)
                | ((id << 3) & 0x7f00_0000)
                | CONTINUATION[len];
            out[at..at + 4].copy_from_slice(&word.to_le_bytes());
            at += len;
        } else {
            while value >= 0x80 {
                out[at] = value as u8 | 0x80;
                value >>= 7;
                at += 1;
            }
            out[at] = value as u8;
            at += 1;
        }
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values on both sides of every varint length boundary, then a long run of mixed lengths.
    fn sample() -> Vec<u64> {
        let mut values = vec![0, 1, u64::from(u32::MAX), u64::MAX];
        for bits in (7..64).step_by(7) {
            values.extend([(1 << bits) - 1, 1 << bits]);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..50_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Shift by a varying amount so every varint length occurs.
            values.push(state >> (state % 64));
        }
        values
    }

    fn put<T: PackedId>(path: &[u32], ids: &[T]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let packed = PackedIds::new(ids.to_vec());
        packed.write(path, &mut bytes);
        assert_eq!(packed.encoded_len(path), bytes.len());
        bytes
    }

    #[test]
    fn a_packed_field_is_what_prost_writes() {
        let unsigned: Vec<u32> = sample().iter().map(|&value| value as u32).collect();
        let mut expected = Vec::new();
        prost::encoding::uint32::encode_packed(1, &unsigned, &mut expected);
        assert_eq!(put(&[1], &unsigned), expected);

        // Half of these are negative: ten bytes each.
        let signed: Vec<i64> = sample().iter().map(|&value| value as i64).collect();
        let mut expected = Vec::new();
        prost::encoding::int64::encode_packed(1, &signed, &mut expected);
        assert_eq!(put(&[1], &signed), expected);
    }

    #[test]
    fn enclosing_messages_carry_the_lengths_prost_writes() {
        // `outer { middle = 300 { inner = 1 { ids = 1 } } }`, built with prost's own field
        // writers. Field 300 has a two-byte key.
        for ids in [vec![], vec![0u32], vec![300; 200], vec![u32::MAX; 20_000]] {
            let mut packed = Vec::new();
            prost::encoding::uint32::encode_packed(1, &ids, &mut packed);
            let mut inner = Vec::new();
            prost::encoding::bytes::encode(1, &packed, &mut inner);
            let mut expected = Vec::new();
            prost::encoding::bytes::encode(300, &inner, &mut expected);
            assert_eq!(put(&[300, 1, 1], &ids), expected, "{} ids", ids.len());
        }
    }
}
