// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::Value;
use std::io::Seek;

pub fn capture<T>(level: &str, select: impl FnOnce() -> T) -> (T, Vec<Value>) {
    let mut log = tempfile::tempfile().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_env_filter(format!(
            "off,dynamo_router_policies::score_breakdown={level}"
        ))
        .with_writer(log.try_clone().unwrap())
        .finish();
    // Another test thread can register the callsite first with no subscriber.
    // Keep two dispatchers alive so tracing checks interest across threads.
    let _other = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let selection = tracing::subscriber::with_default(subscriber, select);
    log.rewind().unwrap();
    let events = serde_json::Deserializer::from_reader(log)
        .into_iter::<Value>()
        .map(|event| event.unwrap()["fields"].take())
        .collect();
    (selection, events)
}
