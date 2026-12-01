// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read owned sampling scalars before Serde's flatten buffer captures them.
//!
//! `serde_json/arbitrary_precision` reports decimal numbers through a private
//! map during `deserialize_any`. Serde's flatten buffer retains that map, which
//! later fails to deserialize as f32. Read only the endpoint's owned top-level
//! f32 fields directly from the JSON parser and replay native numeric events.
//! Nested tool/schema JSON keeps its arbitrary precision. Original object,
//! string, and boolean inputs still fail the typed f32 parser; no map keys or
//! nested JSON numbers are inspected or rewritten.

use serde::Deserializer;
use serde::de::{self, DeserializeOwned, DeserializeSeed, MapAccess, Visitor};
use std::fmt;

#[cfg(test)]
mod tests;

pub(super) fn from_slice<T: DeserializeOwned>(
    endpoint: &str,
    body: &[u8],
) -> Result<T, serde_json::Error> {
    let fields: &'static [&'static str] = match endpoint {
        "chat completions" | "completions" => &[
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "min_p",
            "repetition_penalty",
        ],
        "responses" => &["temperature", "top_p"],
        _ => return serde_json::from_slice(body),
    };
    let mut deserializer = serde_json::Deserializer::from_slice(body);
    let request = T::deserialize(RequestDeserializer {
        inner: &mut deserializer,
        fields,
    })?;
    deserializer.end()?;
    Ok(request)
}

struct RequestDeserializer<D> {
    inner: D,
    fields: &'static [&'static str],
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for RequestDeserializer<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.inner.deserialize_any(RequestVisitor {
            inner: visitor,
            fields: self.fields,
        })
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum
        identifier ignored_any
    }
}

struct RequestVisitor<V> {
    inner: V,
    fields: &'static [&'static str],
}

impl<'de, V: Visitor<'de>> Visitor<'de> for RequestVisitor<V> {
    type Value = V::Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        self.inner.expecting(formatter)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.inner.visit_map(RequestMap {
            inner: map,
            fields: self.fields,
            sampling_float: false,
        })
    }
}

struct RequestMap<A> {
    inner: A,
    fields: &'static [&'static str],
    sampling_float: bool,
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for RequestMap<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        let Some(key) = self.inner.next_key::<String>()? else {
            return Ok(None);
        };
        self.sampling_float = self.fields.contains(&key.as_str());
        seed.deserialize(de::value::StringDeserializer::<A::Error>::new(key))
            .map(Some)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        if self.sampling_float {
            match self.inner.next_value::<Option<f32>>()? {
                Some(number) => {
                    seed.deserialize(de::value::F32Deserializer::<A::Error>::new(number))
                }
                None => seed.deserialize(de::value::UnitDeserializer::<A::Error>::new()),
            }
        } else {
            self.inner.next_value_seed(seed)
        }
    }

    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}
