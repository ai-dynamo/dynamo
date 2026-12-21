// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the router does for one role, worked out once from its plugins' declarations.
//!
//! [`resolve_role`] reads every configured plugin's declarations when the router is built for a
//! role, checks that they fit together, and records the result in a [`RouterResponsibilities`].
//! Each part of the router reads one field instead of deriving its piece from the plugins.

use crate::hint_policy::RoleHintPolicies;
use crate::hint_policy::runtime::HintPolicySlot;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_worker_selection::{WorkerInputs, WorkerSelectionPolicy};

/// What the router does for one role, worked out once from its plugins' declarations.
pub(crate) struct RouterResponsibilities {
    /// Union of the worker-selection policy's inputs and those of the configured hint policies.
    /// Decides which resources start: the KV index and its event subscription, the shared cache,
    /// load tracking. Default hint policies add nothing.
    pub(crate) prepare_inputs: WorkerInputs,
    /// Some scorer reads [`WorkerInputs::KV_COPY`]: compute a copy offer for every candidate,
    /// keep the request's block chain, for previews as well as bookings, and commit the selected
    /// worker to its offer.
    pub(crate) commit_kv_copy: bool,
    /// Some hint policy, configured or default, reads [`WorkerInputs::KV_COPY`]: compute the
    /// booked worker's copy source at booking.
    pub(crate) compute_booked_copy_source: bool,
    /// The role's hint policies in run order: the one that sends committed copies first, then
    /// configured order.
    pub(crate) run_hint_policies: Vec<HintPolicySlot>,
}

impl RouterResponsibilities {
    /// The worker inputs whose resources the router starts for this role.
    pub(crate) fn prepare_inputs(&self) -> WorkerInputs {
        self.prepare_inputs
    }

    /// The role's hint-policy names, in run order.
    pub(crate) fn hint_policy_names(&self) -> impl Iterator<Item = &str> {
        self.run_hint_policies.iter().map(|slot| slot.name.as_ref())
    }
}

impl std::fmt::Debug for RouterResponsibilities {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RouterResponsibilities")
            .field("prepare_inputs", &self.prepare_inputs)
            .field("commit_kv_copy", &self.commit_kv_copy)
            .field(
                "compute_booked_copy_source",
                &self.compute_booked_copy_source,
            )
            .field(
                "run_hint_policies",
                &self.hint_policy_names().collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// A role's plugins don't fit together. Each message names the fix.
#[derive(Debug, thiserror::Error)]
pub enum PluginConfigError {
    #[error(
        "hint policies {first:?} and {second:?} for {role} both send committed KV copies; keep one of them"
    )]
    ConflictingCopyConsumers {
        role: &'static str,
        first: String,
        second: String,
    },
    #[error(
        "hint policy {policy:?} for {role} reads KV copy sources, which need a local, event-driven KV index without a remote or predicted-TTL indexer; enable KV events or remove the policy"
    )]
    CopySourcesUnavailable { role: &'static str, policy: String },
    #[error(
        "the worker-selection policy for {role} commits KV copies, but none of the hints in worker_selection.{role}.hints sends them; add one that does, such as kv_fetch"
    )]
    UnsentCopies { role: &'static str },
    #[error(
        "the worker-selection policy for {role} commits KV copies, but none of its default hints sends them; list one that does, such as kv_fetch, in worker_selection.{role}.hints"
    )]
    UnsentDefaultCopies { role: &'static str },
    #[error(
        "the worker-selection policy for {role} reads KV copy offers, which need a local, event-driven KV index without a remote or predicted-TTL indexer; enable KV events or select a policy without copy credit"
    )]
    CopyOffersUnavailable { role: &'static str },
    #[error(
        "hint policy {policy:?} for {role} declares {inputs}, which hint policies can't read; a hint policy may declare only WorkerInputs::KV_COPY"
    )]
    UnreadableHintInputs {
        role: &'static str,
        policy: String,
        inputs: String,
    },
    #[error(
        "the worker-selection policy for {role} reads worker devices, which the KV path does not supply; select it with its --router-mode, such as --router-mode device-aware-weighted, instead of naming it in worker_selection.{role}"
    )]
    DevicesUnavailable { role: &'static str },
    #[error(
        "the worker-selection policy for {role} reads encoder work, which only a dedicated encoder picker can access"
    )]
    EncoderWorkUnavailable { role: &'static str },
}

/// Work out the router's responsibilities for one role, or reject the config with a message that
/// names the fix.
///
/// Rejects the config when:
/// - the selection commits copies (a scorer reads [`WorkerInputs::KV_COPY`]) and no hint policy
///   declares [`Commitments::KV_COPY`](crate::hint_policy::Commitments::KV_COPY), or more than
///   one does;
/// - the selection, or a configured hint policy, reads [`WorkerInputs::KV_COPY`] but the KV index
///   can't keep the request's block chain (`kv_chain_retention` is false);
/// - the selection reads worker devices ([`WorkerInputs::DEVICE`]), which only `PushRouter`'s
///   hosted path supplies, or encoder work, which only a dedicated Encode picker receives.
///
/// Default hint policies are passive: they add no inputs, and do without copy data where the
/// index can't provide it.
///
/// Also rejects any hint policy, default or configured, that declares an input other than
/// [`WorkerInputs::KV_COPY`]: [`HintContext`](crate::hint_policy::HintContext) can't serve
/// it, so the router would start resources the policy never reads.
pub(crate) fn resolve_role(
    role: WorkerType,
    selection: &WorkerSelectionPolicy,
    hint_policies: RoleHintPolicies,
    kv_chain_retention: bool,
) -> Result<RouterResponsibilities, PluginConfigError> {
    let role_label = role.as_str();
    let (policies, defaults) = hint_policies.into_parts();
    let selection_inputs = selection.required_worker_inputs();
    if selection_inputs.contains(WorkerInputs::ENCODER_WORK) {
        return Err(PluginConfigError::EncoderWorkUnavailable { role: role_label });
    }
    if selection_inputs.contains(WorkerInputs::DEVICE) {
        return Err(PluginConfigError::DevicesUnavailable { role: role_label });
    }
    let commit_kv_copy = selection_inputs.contains(WorkerInputs::KV_COPY);
    if commit_kv_copy && !kv_chain_retention {
        return Err(PluginConfigError::CopyOffersUnavailable { role: role_label });
    }
    let mut prepare_inputs = selection_inputs;
    let mut consumers: Vec<HintPolicySlot> = Vec::new();
    let mut others = Vec::with_capacity(policies.len());
    for (name, policy) in policies {
        let slot = HintPolicySlot::new(name, policy);
        let inputs = slot.policy.required_worker_inputs();
        let unreadable = inputs.without(WorkerInputs::KV_COPY);
        if unreadable != WorkerInputs::NONE {
            return Err(PluginConfigError::UnreadableHintInputs {
                role: role_label,
                policy: slot.name.to_string(),
                inputs: input_names(unreadable),
            });
        }
        if !defaults {
            prepare_inputs = prepare_inputs | inputs;
            if slot.reads_copy_source && !kv_chain_retention {
                return Err(PluginConfigError::CopySourcesUnavailable {
                    role: role_label,
                    policy: slot.name.to_string(),
                });
            }
        }
        if slot.consumes_kv_copy {
            if let Some(first) = consumers.first() {
                return Err(PluginConfigError::ConflictingCopyConsumers {
                    role: role_label,
                    first: first.name.to_string(),
                    second: slot.name.to_string(),
                });
            }
            consumers.push(slot);
        } else {
            others.push(slot);
        }
    }
    if commit_kv_copy && consumers.is_empty() {
        return Err(if defaults {
            PluginConfigError::UnsentDefaultCopies { role: role_label }
        } else {
            PluginConfigError::UnsentCopies { role: role_label }
        });
    }
    consumers.append(&mut others);
    let compute_booked_copy_source = consumers.iter().any(|slot| slot.reads_copy_source);
    Ok(RouterResponsibilities {
        prepare_inputs,
        commit_kv_copy,
        compute_booked_copy_source,
        run_hint_policies: consumers,
    })
}

/// Check, for a routing host building a router, that one role's plugins fit together, and return
/// the worker inputs whose resources the router starts for that role: the worker-selection
/// policy's, plus those of the role's configured hint policies.
///
/// Rejects the same configurations as the router's own setup, with a message that names the fix.
/// `kv_chain_retention` is whether the role's KV index keeps the request's block chain.
pub fn check_role(
    role: WorkerType,
    selection: &WorkerSelectionPolicy,
    hint_policies: RoleHintPolicies,
    kv_chain_retention: bool,
) -> Result<WorkerInputs, PluginConfigError> {
    resolve_role(role, selection, hint_policies, kv_chain_retention)
        .map(|responsibilities| responsibilities.prepare_inputs())
}

/// `inputs` as the constants that name them, for error messages.
fn input_names(inputs: WorkerInputs) -> String {
    [
        (WorkerInputs::CACHE, "CACHE"),
        (WorkerInputs::LOAD, "LOAD"),
        (WorkerInputs::PREFERRED_TAINT, "PREFERRED_TAINT"),
        (WorkerInputs::ACTIVE_REQUESTS, "ACTIVE_REQUESTS"),
        (WorkerInputs::DEVICE, "DEVICE"),
        (WorkerInputs::ENCODER_WORK, "ENCODER_WORK"),
    ]
    .into_iter()
    .filter(|(input, _)| inputs.contains(*input))
    .map(|(_, name)| format!("WorkerInputs::{name}"))
    .collect::<Vec<_>>()
    .join(" | ")
}
