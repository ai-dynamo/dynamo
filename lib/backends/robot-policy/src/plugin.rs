// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Policy-scheduler as an engine plugin: the experimental `policy-scheduler` engine type, for a
//! frontend that dials gRPC policy schedulers directly.

use std::sync::Arc;

use dynamo_backend_common::{ModelInput, plugins::*, transport::GrpcEndpoint};
use futures::FutureExt;

use crate::PolicyReplica;

/// The engine type policy-scheduler registers as.
pub const ENGINE_TYPE: &str = "policy-scheduler";

/// Register the experimental `policy-scheduler` engine type for the direct host. It takes no
/// parameters.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Direct],
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            Ok(engine_factory())
        }),
    )
}

/// Build one [`ActionEngine`](dynamo_backend_common::experimental::actions::ActionEngine) per
/// listed gRPC policy-scheduler endpoint.
///
/// Each replica registers its own Actions card under the model name its scheduler reports.
/// Replicas that report the same name join one `WorkerSet`, so the frontend's router
/// (`round-robin`, `random`, or `least-loaded`) places sessions among them and discovery
/// handles per-replica withdrawal and recovery. Replicas that report different names are
/// separate policies.
pub(crate) fn engine_factory() -> EngineFactory {
    Arc::new(|target: EngineTarget| {
        async move {
            let endpoint = GrpcEndpoint::parse(&target.url, "--engine-url")?;
            let replica = PolicyReplica::connect(&endpoint)?;
            let config = WorkerConfig {
                component: ENGINE_TYPE.into(),
                model_input: ModelInput::Text,
                ..target.worker
            };
            Ok(EngineBuild::one(
                EngineKind::Action(Arc::new(replica)),
                config,
            ))
        }
        .boxed()
    })
}
