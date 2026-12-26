// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The default KV policy, composed from a scorer and a picker using the public plugin API.

mod kvcr;
mod parameters;
mod scorer;

pub use parameters::KVCR_POLICY_TYPE;
use parameters::PolicyParameters;
pub(super) use parameters::register;

use dynamo_kv_router::plugins::host::SoftmaxPickerHostExt;
use dynamo_kv_router::plugins::worker_selection::*;
use parking_lot::Mutex;
use std::sync::Arc;

/// The cost functions this module builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Preset {
    /// Dynamo's default cost, with no KV copy credit.
    Default,
    /// The default cost plus credit for the blocks a worker could copy from a peer. Its scorer
    /// reads `KV_COPY` when the shared-cache multiplier is above 0, so the router commits the
    /// selected worker to that copy.
    Kvcr,
}

/// Construct the builtin default from configured policy parameters.
/// Per-request score overrides are not used. Request load-tracking remains host-owned.
pub fn default_policy(
    config: SelectionConfig,
    worker_label: &'static str,
) -> WorkerSelectionPolicy {
    default_policy_with_rng(config, worker_label, None)
}

/// [`default_policy`] on an explicit random stream. `None` draws from entropy; `Some` shares the
/// stream with every policy built from the same handle, so a seeded selection is reproducible and
/// a runtime rebuild keeps drawing from it.
pub fn default_policy_with_rng(
    config: SelectionConfig,
    worker_label: &'static str,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
) -> WorkerSelectionPolicy {
    let parameters = PolicyParameters::from(&config);
    runtime_policy(config, parameters, Preset::Default, worker_label, rng)
}

/// Construct the `kvcr` preset from configured policy parameters: the default cost plus credit for
/// the blocks a worker could copy from a peer, weighted by `shared_cache_multiplier`. The selected
/// worker is committed to the copy its cost assumed.
pub fn kvcr_policy(config: SelectionConfig, worker_label: &'static str) -> WorkerSelectionPolicy {
    let parameters = PolicyParameters::from(&config);
    runtime_policy(config, parameters, Preset::Kvcr, worker_label, None)
}

/// Resolved runtime parameters a default policy starts with for `role`.
///
/// This is the map that `default_factory` exposes through `runtime_config()` at revision 0 and
/// that `PATCH /router_policy` patches: the startup values resolved from `config`, with cache
/// credits forced to zero on plain decode workers (decode without conditional disaggregation).
/// Keys are the policy parameter names, and every value is a JSON number. A selected policy
/// instance's own `parameters` are not applied: this describes the factory with no instance.
pub fn startup_policy_parameters(
    config: &SelectionConfig,
    role: WorkerType,
) -> serde_json::Map<String, serde_json::Value> {
    role_parameters(config, role, PolicyParameters::from(config)).snapshot()
}

/// Build a runtime-configurable policy. A rebuild from patched parameters keeps `rng`, so a
/// seeded selector continues its random stream across updates.
fn runtime_policy(
    config: SelectionConfig,
    parameters: PolicyParameters,
    preset: Preset,
    worker_label: &'static str,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
) -> WorkerSelectionPolicy {
    let initial = parameters.snapshot();
    let policy = policy_with_rng(parameters, preset, worker_label, rng.clone());
    policy.with_runtime_config(
        initial,
        Arc::new(move |values| {
            let parameters = PolicyParameters::from_runtime(values, &config)?;
            Ok(policy_with_rng(
                parameters,
                preset,
                worker_label,
                rng.clone(),
            ))
        }),
    )
}

fn policy_with_rng(
    parameters: PolicyParameters,
    preset: Preset,
    worker_label: &'static str,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
) -> WorkerSelectionPolicy {
    let picker = Box::new(SoftmaxPicker::with_rng(parameters.router_temperature, rng));
    let scorer = match preset {
        Preset::Default => scorer::build(&parameters, worker_label),
        Preset::Kvcr => kvcr::build(&parameters, worker_label),
    };
    WorkerSelectionPolicy::new(worker_label, vec![scorer], picker).with_exclusive_affinity(true)
}

/// Reuse the default cost function with a placement policy that chooses the row.
pub(super) fn with_picker(
    config: &SelectionConfig,
    role: WorkerType,
    picker: Box<dyn WorkerPicker>,
) -> WorkerSelectionPolicy {
    let parameters = role_parameters(config, role, PolicyParameters::from(config));
    let label = role.default_selector_label();
    WorkerSelectionPolicy::new(label, vec![scorer::build(&parameters, label)], picker)
}

/// Factory installed by routing hosts, including hosts without a custom catalog.
pub fn default_factory() -> WorkerSelectionPolicyFactory {
    Arc::new(|context| {
        policy_for_role(
            context.selection_config().clone(),
            context.worker_type(),
            PolicyParameters::from(context.selection_config()),
            Preset::Default,
        )
    })
}

fn policy_for_role(
    config: SelectionConfig,
    role: WorkerType,
    parameters: PolicyParameters,
    preset: Preset,
) -> WorkerSelectionPolicy {
    let parameters = role_parameters(&config, role, parameters);
    runtime_policy(
        config,
        parameters,
        preset,
        role.default_selector_label(),
        None,
    )
}

fn role_parameters(
    config: &SelectionConfig,
    role: WorkerType,
    parameters: PolicyParameters,
) -> PolicyParameters {
    let is_plain_decode = role == WorkerType::Decode && !config.conditional_disagg_enabled();
    // Plain decode has no cache inputs; expose its effective startup values so runtime
    // attempts to enable any cache credit are rejected by the input-capability check.
    if is_plain_decode {
        PolicyParameters {
            overlap_score_credit: 0.0,
            host_cache_hit_weight: 0.0,
            disk_cache_hit_weight: 0.0,
            shared_cache_multiplier: 0.0,
            ..parameters
        }
    } else {
        parameters
    }
}
