// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in per-origin booking journal for the offline comparison.
use std::{
    fs::File,
    io::Write,
    sync::{LazyLock, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

static TRACE: LazyLock<Option<(u32, Mutex<File>)>> = LazyLock::new(|| {
    let path = std::env::var_os("DYN_DEMO_TRACE")?;
    let id = std::env::var("DYN_DEMO_FE").ok()?.parse().ok()?;
    let file = File::create(path).expect("cannot create DYN_DEMO_TRACE");
    Some((id, Mutex::new(file)))
});

pub(crate) fn record(
    event: &str,
    request: &str,
    worker: Option<u64>,
    priority: u32,
    blocks: usize,
) {
    let Some((fe, _)) = TRACE.as_ref() else {
        return;
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    record_for(now, *fe, event, request, worker, priority, blocks, None);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_for(
    ts_us: u64,
    fe: u32,
    event: &str,
    request: &str,
    worker: Option<u64>,
    priority: u32,
    blocks: usize,
    revision: Option<u64>,
) {
    let Some((_, file)) = TRACE.as_ref() else {
        return;
    };
    let mut row = serde_json::json!({"ts_us":ts_us, "fe":fe, "event":event, "request":request,
        "worker":worker.map(|id|id.to_string()).unwrap_or_default(),"vip":priority>0,"blocks":blocks});
    if let Some(revision) = revision {
        row["revision"] = revision.into();
    }
    if let Err(error) = writeln!(file.lock().unwrap(), "{row}") {
        tracing::error!(%error,"cannot write booking journal");
    }
}
