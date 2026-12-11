// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The request plane's JSON and msgpack codecs carry `PreprocessedRequest` extension numbers
//! natively. It lives here, not in `dynamo-frontend-protocols`, because it needs the runtime's codec.

use dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest;
use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;
use serde::Deserialize;

#[derive(Deserialize)]
struct BackendSettings {
    temperature: f64,
    ranks: Vec<u64>,
}

#[derive(Deserialize)]
struct BackendRequest {
    extra_args: BackendSettings,
}

#[test]
fn worker_extension_numbers_remain_native_for_independent_receivers() {
    let request: PreprocessedRequest = serde_json::from_value(serde_json::json!({
        "model": "m", "token_ids": [1, 2, 3], "stop_conditions": {},
        "sampling_options": {}, "output_options": {},
        "extra_args": {"temperature": 0.7, "ranks": [0, 5]}
    }))
    .unwrap();
    for codec in [
        RequestPlanePayloadCodec::Json,
        RequestPlanePayloadCodec::Msgpack,
    ] {
        let received: BackendRequest = codec.decode(&codec.encode(&request).unwrap()).unwrap();
        assert_eq!(received.extra_args.temperature, 0.7);
        assert_eq!(received.extra_args.ranks, vec![0, 5]);
    }
}
