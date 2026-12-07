// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use dynamo_model_selector::ModelSelectorRegistry;
use dynamo_runtime::config::environment_names::logging as env_logging;

/// The log filter without `DYN_LOG`: the router core logs each selection at
/// INFO, which `--use-selection-core` would turn into a line per request.
const DEFAULT_LOG: &str = "info,dynamo_kv_router::scheduling::selector=warn";

fn main() -> Result<()> {
    if std::env::var_os(env_logging::DYN_LOG).is_none() {
        // SAFETY: no other thread has started yet.
        unsafe { std::env::set_var(env_logging::DYN_LOG, DEFAULT_LOG) };
    }
    start()
}

#[tokio::main]
async fn start() -> Result<()> {
    dynamo_global_frontend::run(ModelSelectorRegistry::with_builtins()).await
}
