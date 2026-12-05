// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compact serde encoding for opaque snapshot byte payloads.
//!
//! - [`SnapshotByteEncoding::Bytes`] (the default for `Serialize` and plain
//!   `GET /dump`) writes JSON integer arrays (`[u8]`) on human-readable
//!   serializers for backward compatibility with older readers.
//! - [`SnapshotByteEncoding::Base64`] (opt-in via `GET /dump?snapshot_encoding=base64`
//!   or `#[serde(with = "compact_bytes")]`) writes a single standard RFC 4648
//!   base64 string (`+`, `/`, canonical `=` padding) on human-readable serializers.
//! - Human-readable deserializers accept both standard base64 strings and
//!   JSON integer-array encoding (`[u8]`).
//! - Binary serializers and deserializers (such as `rmp_serde`) preserve
//!   compact raw-byte framing (`serialize_bytes` / `deserialize_byte_buf`)
//!   without base64 encoding regardless of [`SnapshotByteEncoding`].

use std::fmt;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserializer, Serialize, Serializer, de};

/// Upper bound on initial `Vec::with_capacity` from an untrusted `SeqAccess::size_hint`.
/// Keeps initial allocation bounded when a binary stream carries a forged length header.
const MAX_PREALLOC_BYTES: usize = 4096;

/// Wire encoding for opaque snapshot byte payloads under human-readable serializers.
///
/// Binary serializers always emit compact raw bytes (`serialize_bytes`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SnapshotByteEncoding {
    /// Legacy JSON integer-array encoding (`[u8]`), preserving compatibility with older readers.
    #[default]
    Bytes,
    /// Compact standard RFC 4648 base64 string encoding in human-readable formats.
    Base64,
}

impl SnapshotByteEncoding {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bytes => "bytes",
            Self::Base64 => "base64",
        }
    }

    pub fn parse_query_value(value: Option<&str>) -> Result<Self, String> {
        match value {
            None | Some("bytes") => Ok(Self::Bytes),
            Some("base64") => Ok(Self::Base64),
            Some(other) => Err(format!(
                "unsupported snapshot_encoding `{other}`; expected `bytes` or `base64`"
            )),
        }
    }
}

/// Zero-copy serializer wrapper for opaque byte slices using an explicit [`SnapshotByteEncoding`].
pub struct EncodedBytes<'a> {
    bytes: &'a [u8],
    encoding: SnapshotByteEncoding,
}

impl<'a> EncodedBytes<'a> {
    pub const fn new(bytes: &'a [u8], encoding: SnapshotByteEncoding) -> Self {
        Self { bytes, encoding }
    }
}

impl Serialize for EncodedBytes<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self.encoding {
            SnapshotByteEncoding::Base64 if serializer.is_human_readable() => {
                serializer.collect_str(&base64::display::Base64Display::new(self.bytes, &STANDARD))
            }
            SnapshotByteEncoding::Bytes | SnapshotByteEncoding::Base64 => {
                serializer.serialize_bytes(self.bytes)
            }
        }
    }
}

pub fn serialize<S>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    EncodedBytes::new(bytes, SnapshotByteEncoding::Base64).serialize(serializer)
}

pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
where
    D: Deserializer<'de>,
{
    if deserializer.is_human_readable() {
        deserializer.deserialize_any(HumanReadableBytesVisitor)
    } else {
        deserializer.deserialize_byte_buf(BinaryBytesVisitor)
    }
}

fn read_byte_seq<'de, A>(mut seq: A) -> Result<Vec<u8>, A::Error>
where
    A: de::SeqAccess<'de>,
{
    let capacity = seq.size_hint().unwrap_or(0).min(MAX_PREALLOC_BYTES);
    let mut bytes = Vec::with_capacity(capacity);
    while let Some(byte) = seq.next_element::<u8>()? {
        bytes.push(byte);
    }
    Ok(bytes)
}

struct HumanReadableBytesVisitor;

impl<'de> de::Visitor<'de> for HumanReadableBytesVisitor {
    type Value = Vec<u8>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a standard base64 string or a byte array")
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        STANDARD
            .decode(value)
            .map_err(|error| E::custom(format!("invalid base64 byte payload: {error}")))
    }

    fn visit_bytes<E>(self, value: &[u8]) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_vec())
    }

    fn visit_byte_buf<E>(self, value: Vec<u8>) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value)
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: de::SeqAccess<'de>,
    {
        read_byte_seq(seq)
    }
}

struct BinaryBytesVisitor;

impl<'de> de::Visitor<'de> for BinaryBytesVisitor {
    type Value = Vec<u8>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("raw bytes or a byte sequence")
    }

    fn visit_bytes<E>(self, value: &[u8]) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_vec())
    }

    fn visit_byte_buf<E>(self, value: Vec<u8>) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value)
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: de::SeqAccess<'de>,
    {
        read_byte_seq(seq)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct Envelope {
        #[serde(with = "super")]
        payload: Vec<u8>,
    }

    #[derive(Debug, Clone, Serialize)]
    struct IntegerArrayEnvelope {
        payload: Vec<u8>,
    }

    #[test]
    fn json_writes_rfc4648_base64_and_reads_base64_and_integer_arrays() {
        // Hardcoded RFC 4648 standard alphabet vector exercising '+', '/', and '=' padding.
        let rfc_vec = Envelope {
            payload: vec![0xfb, 0xff],
        };
        assert_eq!(
            serde_json::to_string(&rfc_vec).unwrap(),
            r#"{"payload":"+/8="}"#
        );
        assert_eq!(
            serde_json::from_str::<Envelope>(r#"{"payload":"+/8="}"#).unwrap(),
            rfc_vec
        );

        for raw in [
            vec![],
            vec![0],
            vec![0, 1],
            vec![0, 1, 2],
            (0_u8..=255).collect(),
        ] {
            let envelope = Envelope {
                payload: raw.clone(),
            };
            let value = serde_json::to_value(&envelope).unwrap();
            assert_eq!(
                value["payload"].as_str(),
                Some(STANDARD.encode(&raw).as_str())
            );
            assert_eq!(
                serde_json::from_str::<Envelope>(&serde_json::to_string(&envelope).unwrap())
                    .unwrap(),
                envelope
            );
            assert_eq!(serde_json::from_value::<Envelope>(value).unwrap(), envelope);

            let array_json = serde_json::to_string(&IntegerArrayEnvelope { payload: raw }).unwrap();
            assert_eq!(
                serde_json::from_str::<Envelope>(&array_json).unwrap(),
                envelope
            );
        }
    }

    #[test]
    fn human_readable_visitor_accepts_buffered_bytes() {
        #[derive(Debug, PartialEq, Eq, Deserialize)]
        struct Outer {
            #[serde(flatten)]
            inner: Envelope,
        }

        let json_str = r#"{"payload":"+/8="}"#;
        assert_eq!(
            serde_json::from_str::<Outer>(json_str).unwrap().inner,
            Envelope {
                payload: vec![0xfb, 0xff],
            }
        );

        let expected = vec![0xde, 0xad, 0xbe, 0xef];
        let borrowed =
            de::Visitor::visit_bytes::<de::value::Error>(HumanReadableBytesVisitor, &expected)
                .unwrap();
        let owned = de::Visitor::visit_byte_buf::<de::value::Error>(
            HumanReadableBytesVisitor,
            expected.clone(),
        )
        .unwrap();
        assert_eq!(borrowed, expected);
        assert_eq!(owned, expected);
    }

    #[test]
    fn binary_msgpack_preserves_raw_bin_accepts_seq_and_guards_forged_headers() {
        let raw: Vec<u8> = (0_u8..=255).collect();
        let envelope = Envelope {
            payload: raw.clone(),
        };

        for encoded in [
            rmp_serde::to_vec_named(&envelope).unwrap(),
            rmp_serde::to_vec(&envelope).unwrap(),
        ] {
            assert!(encoded.len() < raw.len() + 32);
            let pos = encoded
                .windows(raw.len())
                .position(|window| window == raw.as_slice())
                .expect("raw bytes must appear verbatim in MessagePack bin payload");
            assert_eq!(&encoded[pos - 3..pos], &[0xc5, 0x01, 0x00]);
            assert_eq!(
                rmp_serde::from_slice::<Envelope>(&encoded).unwrap(),
                envelope
            );
        }

        // Legacy MessagePack byte sequences (`array` of u8) also decode cleanly.
        let legacy_seq = rmp_serde::to_vec_named(&IntegerArrayEnvelope {
            payload: raw.clone(),
        })
        .unwrap();
        assert_eq!(
            rmp_serde::from_slice::<Envelope>(&legacy_seq).unwrap(),
            envelope
        );

        // Binary mode rejects MessagePack UTF-8 strings rather than reading raw ASCII bytes.
        #[derive(Serialize)]
        struct StringEnvelope<'a> {
            payload: &'a str,
        }
        let encoded_str = rmp_serde::to_vec_named(&StringEnvelope {
            payload: &STANDARD.encode(&raw),
        })
        .unwrap();
        assert!(rmp_serde::from_slice::<Envelope>(&encoded_str).is_err());

        // Forged MessagePack `array32` header claiming u32::MAX elements must fail without OOM.
        let forged_array32 = [0xdd, 0xff, 0xff, 0xff, 0xff];
        let mut de = rmp_serde::Deserializer::new(&forged_array32[..]);
        assert!(deserialize(&mut de).is_err());
    }

    #[test]
    fn read_byte_seq_caps_preallocation_for_huge_size_hint() {
        struct HugeEmptySeqAccess;

        impl<'de> de::SeqAccess<'de> for HugeEmptySeqAccess {
            type Error = de::value::Error;

            fn next_element_seed<T>(&mut self, _seed: T) -> Result<Option<T::Value>, Self::Error>
            where
                T: de::DeserializeSeed<'de>,
            {
                Ok(None)
            }

            fn size_hint(&self) -> Option<usize> {
                Some(1 << 30)
            }
        }

        let bytes = read_byte_seq(HugeEmptySeqAccess).unwrap();
        assert!(bytes.is_empty());
        assert!(
            bytes.capacity() <= MAX_PREALLOC_BYTES,
            "capacity {} exceeded MAX_PREALLOC_BYTES ({MAX_PREALLOC_BYTES})",
            bytes.capacity()
        );
    }

    #[test]
    fn binary_deserializer_uses_byte_buf_without_calling_deserialize_any() {
        struct StrictBinaryByteBufDeserializer(Vec<u8>);

        impl<'de> de::Deserializer<'de> for StrictBinaryByteBufDeserializer {
            type Error = de::value::Error;

            fn is_human_readable(&self) -> bool {
                false
            }

            fn deserialize_any<V>(self, _visitor: V) -> Result<V::Value, Self::Error>
            where
                V: de::Visitor<'de>,
            {
                panic!("non-human-readable deserializer must not call deserialize_any");
            }

            fn deserialize_byte_buf<V>(self, visitor: V) -> Result<V::Value, Self::Error>
            where
                V: de::Visitor<'de>,
            {
                visitor.visit_byte_buf(self.0)
            }

            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes option unit unit_struct newtype_struct seq tuple tuple_struct map
                struct enum identifier ignored_any
            }
        }

        let expected = vec![0xde, 0xad, 0xbe, 0xef];
        assert_eq!(
            deserialize(StrictBinaryByteBufDeserializer(expected.clone())).unwrap(),
            expected
        );
    }

    #[test]
    fn json_rejects_malformed_base64_numeric_edges_and_wrong_types() {
        // Raw JSON inputs exercising invalid base64, padding, numeric edge cases
        // (-0, scientific notation, > u64::MAX, > 255, negative), and wrong JSON types.
        let invalid_raw_json = [
            r#"{"payload":"not!valid@base64"}"#,
            r#"{"payload":"AQ ID"}"#,
            r#"{"payload":"_-=="}"#,
            r#"{"payload":"AQ"}"#,
            r#"{"payload":"AQ="}"#,
            r#"{"payload":"AR=="}"#,
            r#"{"payload":[-0]}"#,
            r#"{"payload":[1e0]}"#,
            r#"{"payload":[18446744073709551616]}"#,
            r#"{"payload":[0,256,1]}"#,
            r#"{"payload":[0,-1,1]}"#,
            r#"{"payload":[1.5]}"#,
            r#"{"payload":["1"]}"#,
            r#"{"payload":{}}"#,
            r#"{"payload":true}"#,
            r#"{"payload":42}"#,
            r#"{"payload":null}"#,
        ];

        for raw in invalid_raw_json {
            assert!(
                serde_json::from_str::<Envelope>(raw).is_err(),
                "expected deserialization error for {raw}"
            );
        }

        // Non-UTF-8 raw bytes inside a JSON string must fail decoding.
        assert!(serde_json::from_slice::<Envelope>(b"{\"payload\":\"\xff\xfe\"}").is_err());
    }

    #[test]
    fn snapshot_byte_encoding_query_parsing_and_encoded_bytes() {
        assert_eq!(
            SnapshotByteEncoding::parse_query_value(None).unwrap(),
            SnapshotByteEncoding::Bytes
        );
        assert_eq!(
            SnapshotByteEncoding::parse_query_value(Some("bytes")).unwrap(),
            SnapshotByteEncoding::Bytes
        );
        assert_eq!(
            SnapshotByteEncoding::parse_query_value(Some("base64")).unwrap(),
            SnapshotByteEncoding::Base64
        );
        for invalid in ["", "BASE64", "hex", "invalid"] {
            assert!(SnapshotByteEncoding::parse_query_value(Some(invalid)).is_err());
        }

        let raw = [0xfb_u8, 0xff];
        assert_eq!(
            serde_json::to_string(&EncodedBytes::new(&raw, SnapshotByteEncoding::Bytes)).unwrap(),
            "[251,255]"
        );
        assert_eq!(
            serde_json::to_string(&EncodedBytes::new(&raw, SnapshotByteEncoding::Base64)).unwrap(),
            r#""+/8=""#
        );
    }
}
