// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `dynamo-metric-load`: hosted picker selecting by a named metric from
//! `experimental::worker_metrics`, optionally combined with `ACTIVE_REQUESTS`.

use std::cmp::Ordering;
use std::sync::Arc;

use dynamo_kv_router::plugins::experimental::worker_metrics::{WORKER_METRICS, WorkerMetricsByRow};
use dynamo_kv_router::plugins::worker_selection::*;
use serde::Deserialize;

const POLICY_TYPE: &str = "dynamo-metric-load";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MetricLoadParameters {
    metric: String,
    #[serde(default)]
    active_weight: u64,
}

struct MetricLoadPicker {
    metric: String,
    active_weight: u64,
}

impl WorkerPicker for MetricLoadPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        if self.active_weight > 0 {
            WorkerInputs::ACTIVE_REQUESTS | WORKER_METRICS
        } else {
            WORKER_METRICS
        }
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let mut best: Option<(usize, (bool, u64))> = None;
        let mut ties = 0usize;
        for row in 0..input.len() {
            let active_term = if self.active_weight > 0 {
                input
                    .active_requests(row)
                    .unwrap_or(0)
                    .saturating_mul(self.active_weight)
            } else {
                0
            };
            // Reported readings (false) rank ahead of missing ones (true).
            let key = match input.worker_metric(row, &self.metric) {
                Some(value) => (false, value.saturating_add(active_term)),
                None => (true, active_term),
            };
            match &mut best {
                None => {
                    best = Some((row, key));
                    ties = 1;
                }
                Some((best_row, best_key)) => match key.cmp(best_key) {
                    Ordering::Less => {
                        *best_row = row;
                        *best_key = key;
                        ties = 1;
                    }
                    Ordering::Equal => {
                        ties += 1;
                        if fastrand::usize(..ties) == 0 {
                            *best_row = row;
                        }
                    }
                    Ordering::Greater => {}
                },
            }
        }
        best.map(|(row, _)| row)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
    }
}

pub fn register(registry: &mut RouterPluginRegistry) -> Result<(), RouterPluginRegistryError> {
    registry.register_worker_selection(
        POLICY_TYPE,
        Arc::new(|parameters: &WorkerSelectionPolicyParameters| {
            let params: MetricLoadParameters = parameters.deserialize()?;
            if params.metric.trim().is_empty() {
                return Err(WorkerSelectionPolicyProviderError::new(
                    "parameter 'metric' must not be empty",
                ));
            }
            Ok(Arc::new(
                move |context: WorkerSelectionPolicyContext<'_>| {
                    WorkerSelectionPolicy::new(
                        context.worker_type().as_str(),
                        Vec::new(),
                        Box::new(MetricLoadPicker {
                            metric: params.metric.clone(),
                            active_weight: params.active_weight,
                        }),
                    )
                },
            ))
        }),
    )?;
    Ok(())
}
