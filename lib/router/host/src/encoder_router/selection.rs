// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use anyhow::{Context, Result};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::WorkerSelectionPolicyHostExt;
use dynamo_kv_router::plugins::worker_selection::WorkerSelectionPolicyContext;
use dynamo_router_protocol::WorkerType;
use dynamo_runtime::pipeline::{InstanceSelector, ModeSelectors, RouterMode};
use dynamo_worker_selection::host::SelectionConfig;

use super::work::WorkPicker;
use crate::plugins::{HostedInstanceSelector, RouterPluginBuilder};

/// The selection resolved once for a dedicated Encode worker set. The serving
/// KV chooser (including an Encode set with its own public API) is independent.
#[derive(Clone)]
pub struct EncoderSelection {
    selector: Arc<dyn InstanceSelector>,
    pub(super) work: Option<Arc<WorkPicker>>,
}

impl EncoderSelection {
    /// Validate only the non-KV hop, before publishing its worker set.
    pub fn resolve(
        model: &str,
        config: &KvRouterConfig,
        plugins: &RouterPluginBuilder,
    ) -> Result<Option<Self>> {
        let role = WorkerType::Encode;
        let path = config
            .router_policy_config
            .as_deref()
            .unwrap_or("<programmatic>");
        let file = config.worker_selection_config()?;
        let Some((name, factory)) = plugins
            .dedicated_encoder(file)
            .with_context(|| format!("model {model} ({path}) worker_selection.encode"))?
        else {
            return Ok(None);
        };
        anyhow::ensure!(
            file.and_then(|selection| selection.hints(role))
                .is_none_or(|hints| hints.is_empty()),
            "model {model} ({path}) worker_selection.encode.hints for '{name}' requires KV routing and cannot run on a dedicated encoder"
        );
        let partition = crate::embedded::embedded_partition_key(Some(model));
        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(config),
            role,
            partition.as_ref(),
        ));
        let picker = policy.into_encoder_picker().map_err(|_| anyhow::anyhow!(
            "model {model} ({path}) worker_selection.encode '{name}' cannot run on a dedicated encoder: use a picker without filters, scorers or KV inputs (for example, least-loaded)"
        ))?;
        tracing::info!(model, policy = %name, "Resolved multimodal encoder picker");
        let selector = Arc::new(HostedInstanceSelector {
            picker,
            name: Some(name),
        });
        let work = selector
            .picker
            .inputs()
            .contains(dynamo_worker_selection::WorkerInputs::ENCODER_WORK)
            .then(|| Arc::new(WorkPicker::new(selector.clone())));
        Ok(Some(Self { selector, work }))
    }

    pub(super) fn selectors(self) -> ModeSelectors {
        // Use one dispatch slot for every picker. Its declared inputs control
        // occupancy and its own name identifies the policy in logs and spans.
        Arc::new(move |mode| (mode == RouterMode::RoundRobin).then(|| self.selector.clone()))
    }
}
