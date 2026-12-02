// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use dynamo_backend_common::{Worker, WorkerConfig};
use dynamo_sidecar_common::SidecarStartupError;
use dynamo_vllm::{AsrEngine, AsrOptions};

pub(crate) fn run(options: AsrOptions, config: WorkerConfig) -> anyhow::Result<()> {
    dynamo_sidecar_common::run_with_drt(
        config.runtime.clone(),
        async move {
            let engine = AsrEngine::connect(options)
                .await
                .map_err(SidecarStartupError::from)?;
            Ok((engine, config))
        },
        |drt, (engine, config), shutdown| async move {
            Worker::new_bidirectional(Arc::new(engine), config)
                .run_with_drt(drt, shutdown)
                .await
                .map_err(Into::into)
        },
    )
}
