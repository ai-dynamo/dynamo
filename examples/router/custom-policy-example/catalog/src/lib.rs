// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Catalog for the custom worker-selection policy examples.

use dynamo_kv_router::plugins::worker_selection::*;

/// Register every policy type supplied by this example catalog.
pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    hotspot_progress_policy::register(registry)?;
    soft_pin_repin_policy::register(registry)?;
    simple_filter_score_pick_policy::register(registry)?;
    disagg_filter_score_pick_policy::register(registry)?;
    simple_stacked_score_pick_policy::register(registry)?;
    adaptive_imbalance_policy::register(registry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_all_policies() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();

        assert!(matches!(
            hotspot_progress_policy::register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "hotspot-progress"
        ));
        assert!(matches!(
            soft_pin_repin_policy::register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "soft-pin-repin"
        ));
        assert!(matches!(
            simple_filter_score_pick_policy::register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "simple-filter-score-pick"
        ));
        assert!(matches!(
            disagg_filter_score_pick_policy::register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "disagg-filter-score-pick"
        ));
        assert!(matches!(
            simple_stacked_score_pick_policy::register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "simple-stacked-score-pick"
        ));
        assert!(matches!(
            adaptive_imbalance_policy::register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "adaptive-imbalance"
        ));
    }
}
