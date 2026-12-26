// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang routing-label spans with Dynamo-owned multimodal block ids.
//!
//! Events are encoded the way SGLang publishes them (tagged msgpack maps) and
//! decoded with the production decoder, so these tests cover decoding,
//! normalization and indexing together.

use serde_json::Value;

use dynamo_kv_events::placement::PlacementEvent;
use dynamo_kv_events::zmq_wire::ZmqEventNormalizer;

use crate::mm_test_utils::*;
use crate::prelude::*;

const A: u64 = 1;
const B: u64 = 2;

/// Routing labels: Dynamo's per-item hash, e.g. of an image URL.
const LABEL_U: u64 = 0x9e37_79b9_7f4a_7c15;
const LABEL_V: u64 = 0x0123_4567_89ab_cdef;
/// SGLang's internal media namespace for special cases such as sessions.
const ENGINE_SALT_X: &str =
    "sglang-mm-v1:0000000000000000000000000000000000000000000000000000000000000001";
/// The caller's salt; SGLang caches multimodal requests under it.
const CALLER: &str = "tenant-a";

/// SGLang pad values for two different images (four 62-bit values each).
const IMAGE_X: [u64; 4] = [
    1_102_202_002_673_214_419,
    2_808_702_701_737_579_037,
    2_713_072_869_372_394_503,
    2_713_360_236_592_209_549,
];
const IMAGE_Y: [u64; 4] = [
    3_100_000_000_000_000_011,
    3_100_000_000_000_000_013,
    3_100_000_000_000_000_017,
    3_100_000_000_000_000_019,
];

// Engine (SGLang) block ids. Text blocks are shared; image blocks differ per image.
const E_T: u64 = 0x7e57_0000_0000_0001;
const E_IX: u64 = 0x1a6e_0000_0000_00a1;
const E_KX: u64 = 0x1a6e_0000_0000_00a2;
const E_IY: u64 = 0x1a6e_0000_0000_00b1;
const E_KY: u64 = 0x1a6e_0000_0000_00b2;

/// SGLang store for `request(label)` with image X: text, image, text blocks.
fn store_x(label: u64) -> Value {
    request_store(IMAGE_X, label, [E_T, E_IX, E_KX])
}

/// The same request with image Y; only the image's engine ids differ.
fn store_y(label: u64) -> Value {
    request_store(IMAGE_Y, label, [E_T, E_IY, E_KY])
}

fn request_store(image_values: [u64; 4], label: u64, ids: [u64; 3]) -> Value {
    stored(
        None,
        &[
            block(ids[0], text(100)),
            block(ids[1], image(image_values, BLOCK)).label(label),
            block(ids[2], text(300)),
        ],
    )
}

/// Sets SGLang's engine namespace and the caller's (request) salt on a store.
fn with_sglang_salts(mut wire: Value, engine: Option<&str>, caller: Option<&str>) -> Value {
    if let Some(engine) = engine {
        wire["cache_salt"] = engine.into();
    }
    wire["request_cache_salt"] = caller.into();
    wire
}

fn parent_id(event: &PlacementEvent) -> Option<u64> {
    store_data(event)
        .expect("store published")
        .parent_hash
        .map(|id| id.0)
}

mod alias_lifecycle;
mod request_scope;
mod span_parity;
