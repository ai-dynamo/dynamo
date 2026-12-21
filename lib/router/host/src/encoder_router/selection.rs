// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use anyhow::Result;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::WorkerSelectionPolicyHostExt;
use dynamo_kv_router::plugins::worker_selection::WorkerSelectionPolicyContext;
use dynamo_router_policies::router_modes;
use dynamo_router_protocol::WorkerType;
use dynamo_runtime::{
    component::Client,
    pipeline::{InstanceSelector, PushRouterOptions, RouterMode},
};
use dynamo_worker_selection::host::SelectionConfig;

use super::EncodePushRouter;
use crate::{SelectionPolicySource, plugins::HostedInstanceSelector};

/// The selection resolved once for a dedicated Encode worker set. The serving
/// KV chooser (including an Encode set with its own public API) is independent.
#[derive(Clone)]
pub struct EncoderSelection {
    mode: RouterMode,
    selector: Arc<dyn InstanceSelector>,
}

impl EncoderSelection {
    /// Validate only the non-KV hop, before publishing its worker set.
    pub fn resolve(
        model: &str,
        config: &KvRouterConfig,
        source: SelectionPolicySource,
    ) -> Result<Option<Self>> {
        let role = WorkerType::Encode;
        anyhow::ensure!(
            config
                .worker_selection_config()?
                .and_then(|selection| selection.hints(role))
                .is_none_or(|hints| hints.is_empty()),
            "worker_selection.encode.hints requires KV routing and cannot run on a dedicated encoder"
        );
        let Some(name) = config.selected_worker_selection_policy_instance_for(role)? else {
            return Ok(None);
        };
        let factory = source.resolve(config, role, role.as_str())?;
        let partition = crate::embedded::embedded_partition_key(Some(model));
        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(config),
            role,
            partition.as_ref(),
        ));
        let picker = policy.into_hosted_picker().map_err(|_| anyhow::anyhow!(
            "worker_selection.encode '{name}' cannot run on a dedicated encoder: use a picker without filters, scorers or KV inputs (for example, least-loaded)"
        ))?;
        // A custom picker needs only a selector slot. Its declared inputs
        // control occupancy, and its own name identifies it in telemetry.
        let mode = match name.as_str() {
            router_modes::RANDOM => RouterMode::Random,
            router_modes::LEAST_LOADED => RouterMode::LeastLoaded,
            router_modes::DEVICE_AWARE_WEIGHTED => RouterMode::DeviceAwareWeighted,
            _ => RouterMode::RoundRobin,
        };
        tracing::info!(model, policy = %name, "Resolved multimodal encoder picker");
        Ok(Some(Self {
            mode,
            selector: Arc::new(HostedInstanceSelector {
                picker,
                name: Some(name),
            }),
        }))
    }

    pub(super) async fn bind(self, client: Client) -> Result<EncodePushRouter> {
        let Self { mode, selector } = self;
        // Install only this binding's selector. PushRouter owns admission,
        // atomic occupancy reservation, fallback and the pinned return route.
        let options = PushRouterOptions {
            selectors: Some(Arc::new(move |requested| {
                (requested == mode).then(|| selector.clone())
            })),
            ..Default::default()
        };
        EncodePushRouter::from_client_with_options(client, mode, options).await
    }
}
