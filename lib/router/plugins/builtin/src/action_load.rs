// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `dynamo-action-load`: configurable hosted picker for action policies and other non-KV
//! endpoints. Selects by active session count (`active_requests`), engine-reported advisory
//! load (`estimated_finish_ms`), or both (`hybrid`).

use std::sync::Arc;

use dynamo_kv_router::plugins::experimental::advisory_load::{ADVISORY_LOAD, AdvisoryLoadByRow};
use dynamo_kv_router::plugins::worker_selection::*;
use serde::Deserialize;

/// Policy type name for YAML (`worker_selection.aggregated: dynamo-action-load`).
pub const POLICY_TYPE: &str = "dynamo-action-load";

const DEFAULT_SESSION_WEIGHT_MS: u64 = 50;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionLoadSignal {
    ActiveRequests,
    EstimatedFinishMs,
    #[default]
    Hybrid,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionLoadParameters {
    #[serde(default)]
    signal: ActionLoadSignal,
    #[serde(default = "default_session_weight_ms")]
    session_weight_ms: u64,
}

fn default_session_weight_ms() -> u64 {
    DEFAULT_SESSION_WEIGHT_MS
}

struct ActionLoadPicker {
    signal: ActionLoadSignal,
    session_weight_ms: u64,
}

impl WorkerPicker for ActionLoadPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        match self.signal {
            ActionLoadSignal::ActiveRequests => WorkerInputs::ACTIVE_REQUESTS,
            ActionLoadSignal::EstimatedFinishMs => ADVISORY_LOAD,
            ActionLoadSignal::Hybrid => WorkerInputs::ACTIVE_REQUESTS | ADVISORY_LOAD,
        }
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let mut best = None;
        let mut best_load = u64::MAX;
        let mut ties = 0usize;
        for row in 0..input.len() {
            let load = match self.signal {
                ActionLoadSignal::ActiveRequests => input.active_requests(row).unwrap_or(0),
                ActionLoadSignal::EstimatedFinishMs => input.advisory_load(row).unwrap_or(0),
                ActionLoadSignal::Hybrid => {
                    let est = input.advisory_load(row).unwrap_or(0);
                    let active = input.active_requests(row).unwrap_or(0);
                    est.saturating_add(active.saturating_mul(self.session_weight_ms))
                }
            };
            if load < best_load {
                best = Some(row);
                best_load = load;
                ties = 1;
            } else if load == best_load {
                ties += 1;
                if fastrand::usize(..ties) == 0 {
                    best = Some(row);
                }
            }
        }
        best.ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
    }
}

/// Register the `dynamo-action-load` hosted worker-selection policy.
pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    registry.register_worker_selection(
        POLICY_TYPE,
        Arc::new(|parameters: &WorkerSelectionPolicyParameters| {
            let params: ActionLoadParameters = parameters.deserialize()?;
            Ok(Arc::new(
                move |context: WorkerSelectionPolicyContext<'_>| {
                    WorkerSelectionPolicy::new(
                        context.worker_type().as_str(),
                        Vec::new(),
                        Box::new(ActionLoadPicker {
                            signal: params.signal,
                            session_weight_ms: params.session_weight_ms,
                        }),
                    )
                },
            ))
        }),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::host::{
        HostedSelectionRequest, RouterPluginRegistryHostExt, WorkerSelectionPolicyHostExt,
    };

    use super::*;

    fn hosted_from_yaml(yaml: &str) -> dynamo_kv_router::plugins::host::HostedWorkerPicker {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), yaml).unwrap();
        let cfg = dynamo_kv_router::config::KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            ..Default::default()
        };
        let mut reg = crate::default_registry();
        crate::register(&mut reg).unwrap();
        let factory = reg.resolve(&cfg).unwrap().unwrap();
        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&cfg),
            WorkerType::Aggregated,
            RoutingPartitionRef::new("policy", "default"),
        ));
        policy
            .into_hosted_picker()
            .ok()
            .expect("dynamo-action-load must run hosted")
    }

    #[test]
    fn estimated_finish_ms_signal_picks_lowest_advisory_load() {
        let picker = hosted_from_yaml(
            r#"
worker_selection:
  aggregated:
    type: dynamo-action-load
    parameters:
      signal: estimated_finish_ms
"#,
        );
        assert_eq!(picker.inputs(), ADVISORY_LOAD);
        let advisory = |id: WorkerId| match id {
            1 => Some(120),
            2 => Some(30),
            _ => Some(80),
        };
        let chosen = picker
            .select_with_advisory_load(
                &[1, 2, 3],
                None,
                Some(&advisory),
                &HostedSelectionRequest::new(0),
            )
            .unwrap();
        assert_eq!(chosen, 2);
    }

    #[test]
    fn hybrid_signal_combines_estimated_finish_ms_and_active_requests() {
        let picker = hosted_from_yaml(
            r#"
worker_selection:
  aggregated:
    type: dynamo-action-load
    parameters:
      signal: hybrid
      session_weight_ms: 100
"#,
        );
        assert_eq!(
            picker.inputs(),
            WorkerInputs::ACTIVE_REQUESTS | ADVISORY_LOAD
        );
        // Worker 1 has lower advisory load (20ms) but 2 active sessions (220); worker 2 has 80ms + 0 sessions (80).
        let active = |id: WorkerId| if id == 1 { 2 } else { 0 };
        let advisory = |id: WorkerId| if id == 1 { Some(20) } else { Some(80) };
        let chosen = picker
            .select_with_advisory_load(
                &[1, 2],
                Some(&active),
                Some(&advisory),
                &HostedSelectionRequest::new(0),
            )
            .unwrap();
        assert_eq!(chosen, 2);
    }
}
