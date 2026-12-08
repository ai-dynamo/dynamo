// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod selector;

use dynamo_model_selector::ModelSelectorRegistry;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut registry = ModelSelectorRegistry::with_builtins();
    selector::register(&mut registry)?;
    dynamo_global_frontend::run(registry).await
}
