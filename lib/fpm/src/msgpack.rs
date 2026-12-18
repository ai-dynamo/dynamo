// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Minimal msgpack helpers for msgspec-encoded `ForwardPassMetrics` frames:
//! skip arbitrary values and re-stamp the `worker_id` field without decoding
//! (and re-encoding) the rest of the frame.

/// How deep `skip_msgpack_value` follows nested arrays and maps. A
/// `ForwardPassMetrics` frame nests two levels.
pub const MSGPACK_SKIP_DEPTH: u32 = 32;

/// Advance the cursor past one msgpack value of any type, or return `None`
/// for a value nested deeper than `depth`, so that a malformed frame cannot
/// exhaust the stack.
///
/// Handles all msgpack formats needed for `ForwardPassMetrics` fields:
/// positive/negative fixint, uint/int 8-64, float 32/64, fixstr/str 8-32,
/// bool, nil, fixarray/array 16-32, fixmap/map 16-32, bin 8-32.
pub fn skip_msgpack_value(cursor: &mut std::io::Cursor<&[u8]>, depth: u32) -> Option<()> {
    use rmp::Marker;

    let marker = rmp::decode::read_marker(cursor).ok()?;
    match marker {
        // Integers
        Marker::FixPos(_) | Marker::FixNeg(_) => {}
        Marker::U8 | Marker::I8 => skip_bytes(cursor, 1)?,
        Marker::U16 | Marker::I16 => skip_bytes(cursor, 2)?,
        Marker::U32 | Marker::I32 | Marker::F32 => skip_bytes(cursor, 4)?,
        Marker::U64 | Marker::I64 | Marker::F64 => skip_bytes(cursor, 8)?,
        // Nil / Bool
        Marker::Null | Marker::True | Marker::False => {}
        // Strings
        Marker::FixStr(len) => skip_bytes(cursor, len as u64)?,
        Marker::Str8 => {
            let len = read_u8(cursor)? as u64;
            skip_bytes(cursor, len)?;
        }
        Marker::Str16 => {
            let len = read_u16(cursor)? as u64;
            skip_bytes(cursor, len)?;
        }
        Marker::Str32 => {
            let len = read_u32(cursor)? as u64;
            skip_bytes(cursor, len)?;
        }
        // Binary
        Marker::Bin8 => {
            let len = read_u8(cursor)? as u64;
            skip_bytes(cursor, len)?;
        }
        Marker::Bin16 => {
            let len = read_u16(cursor)? as u64;
            skip_bytes(cursor, len)?;
        }
        Marker::Bin32 => {
            let len = read_u32(cursor)? as u64;
            skip_bytes(cursor, len)?;
        }
        // Arrays (recurse to skip each element)
        Marker::FixArray(len) => {
            for _ in 0..len {
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
            }
        }
        Marker::Array16 => {
            let len = read_u16(cursor)?;
            for _ in 0..len {
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
            }
        }
        Marker::Array32 => {
            let len = read_u32(cursor)?;
            for _ in 0..len {
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
            }
        }
        // Maps (recurse to skip each key-value pair)
        Marker::FixMap(len) => {
            for _ in 0..len {
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
            }
        }
        Marker::Map16 => {
            let len = read_u16(cursor)?;
            for _ in 0..len {
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
            }
        }
        Marker::Map32 => {
            let len = read_u32(cursor)?;
            for _ in 0..len {
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
                skip_msgpack_value(cursor, depth.checked_sub(1)?)?;
            }
        }
        // Ext types
        Marker::FixExt1 => skip_bytes(cursor, 2)?,
        Marker::FixExt2 => skip_bytes(cursor, 3)?,
        Marker::FixExt4 => skip_bytes(cursor, 5)?,
        Marker::FixExt8 => skip_bytes(cursor, 9)?,
        Marker::FixExt16 => skip_bytes(cursor, 17)?,
        Marker::Ext8 => {
            let len = read_u8(cursor)? as u64;
            skip_bytes(cursor, 1 + len)?;
        }
        Marker::Ext16 => {
            let len = read_u16(cursor)? as u64;
            skip_bytes(cursor, 1 + len)?;
        }
        Marker::Ext32 => {
            let len = read_u32(cursor)? as u64;
            skip_bytes(cursor, 1 + len)?;
        }
        Marker::Reserved => return None,
    }
    Some(())
}

fn skip_bytes(cursor: &mut std::io::Cursor<&[u8]>, n: u64) -> Option<()> {
    let new_pos = cursor.position().checked_add(n)?;
    if new_pos > cursor.get_ref().len() as u64 {
        return None;
    }
    cursor.set_position(new_pos);
    Some(())
}

fn read_u8(cursor: &mut std::io::Cursor<&[u8]>) -> Option<u8> {
    use std::io::Read;
    let mut buf = [0u8; 1];
    cursor.read_exact(&mut buf).ok()?;
    Some(buf[0])
}

fn read_u16(cursor: &mut std::io::Cursor<&[u8]>) -> Option<u16> {
    use std::io::Read;
    let mut buf = [0u8; 2];
    cursor.read_exact(&mut buf).ok()?;
    Some(u16::from_be_bytes(buf))
}

fn read_u32(cursor: &mut std::io::Cursor<&[u8]>) -> Option<u32> {
    use std::io::Read;
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf).ok()?;
    Some(u32::from_be_bytes(buf))
}

/// Read a msgpack string and advance the cursor past it.
pub fn read_msgpack_str<'a>(cursor: &mut std::io::Cursor<&'a [u8]>) -> Option<&'a str> {
    let len = rmp::decode::read_str_len(cursor).ok()? as usize;
    let data: &'a [u8] = cursor.get_ref();
    let start = cursor.position() as usize;
    let end = start.checked_add(len)?;
    let bytes = data.get(start..end)?;
    cursor.set_position(end as u64);
    std::str::from_utf8(bytes).ok()
}

/// Return a copy of a msgspec-encoded `ForwardPassMetrics` frame whose
/// top-level `worker_id` is replaced by `worker_id`. Every other byte is kept
/// as is, so fields this crate does not know about survive the rewrite.
///
/// Returns `None` when the frame is not a map or has no string `worker_id`.
pub fn restamp_worker_id(frame: &[u8], worker_id: &str) -> Option<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(frame);
    let map_len = rmp::decode::read_map_len(&mut cursor).ok()?;
    for _ in 0..map_len {
        let key = read_msgpack_str(&mut cursor)?;
        let value_start = cursor.position() as usize;
        if key == "worker_id" {
            read_msgpack_str(&mut cursor)?;
            let value_end = cursor.position() as usize;
            let mut out = Vec::with_capacity(frame.len() + worker_id.len());
            out.extend_from_slice(&frame[..value_start]);
            rmp::encode::write_str(&mut out, worker_id).ok()?;
            out.extend_from_slice(&frame[value_end..]);
            return Some(out);
        }
        skip_msgpack_value(&mut cursor, MSGPACK_SKIP_DEPTH)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    struct Frame {
        version: i32,
        worker_id: String,
        dp_rank: i32,
        nested: std::collections::BTreeMap<String, f64>,
        // Aligns attention-DP ranks of one pass; must survive the rewrite.
        iteration_id: Option<u64>,
    }

    fn frame(worker_id: &str) -> Frame {
        Frame {
            version: 1,
            worker_id: worker_id.to_string(),
            dp_rank: 3,
            nested: [("a".to_string(), 0.5)].into(),
            iteration_id: Some(7),
        }
    }

    #[test]
    fn restamp_replaces_only_the_worker_id() {
        let original = rmp_serde::to_vec_named(&frame("placeholder")).unwrap();
        // Lengths that need fixstr and str8 encodings.
        for worker_id in ["7", &"x".repeat(40)] {
            let restamped = restamp_worker_id(&original, worker_id).unwrap();
            let decoded: Frame = rmp_serde::from_slice(&restamped).unwrap();
            assert_eq!(decoded, frame(worker_id));
        }
    }

    #[test]
    fn restamp_rejects_frames_without_a_worker_id() {
        #[derive(Serialize)]
        struct NoWorker {
            version: i32,
        }
        let bytes = rmp_serde::to_vec_named(&NoWorker { version: 1 }).unwrap();
        assert!(restamp_worker_id(&bytes, "7").is_none());
        assert!(restamp_worker_id(b"not msgpack", "7").is_none());
    }
}
