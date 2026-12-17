// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the router does for one role, worked out once from its plugins' declarations.
//!
//! [`resolve_role`] reads every configured plugin's declarations when the router is built for a
//! role, checks that they fit together, and records the result in a [`RouterResponsibilities`].
//! Each part of the router reads one field instead of deriving its piece from the plugins.

use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_worker_selection::host::WorkerSelectionPolicyHostExt;
use dynamo_worker_selection::{WorkerInputs, WorkerSelectionPolicy};

/// What the router does for one role, worked out once from its plugins' declarations.
#[derive(Debug)]
pub(crate) struct RouterResponsibilities {
    /// The worker-selection policy's inputs, including those of its attached hint rules. Decides
    /// which resources start: the KV index and its event subscription, the shared cache, load
    /// tracking.
    pub(crate) prepare_inputs: WorkerInputs,
    /// Some scorer reads [`WorkerInputs::KV_COPY`]: compute a copy offer for every candidate and
    /// keep the request's block chain, for previews as well as bookings, so the booked worker's
    /// copy is the one its cost counted.
    pub(crate) score_kv_copy: bool,
    /// The picker has attached hint rules: at booking, build the decided hints' payloads.
    pub(crate) build_hints: bool,
    /// What the attached hints read, all together. At booking the router builds only these, for
    /// example the booked worker's copy only when a hint declares [`WorkerInputs::KV_COPY`].
    pub(crate) hint_inputs: WorkerInputs,
}

impl RouterResponsibilities {
    /// The worker inputs whose resources the router starts for this role.
    pub(crate) fn prepare_inputs(&self) -> WorkerInputs {
        self.prepare_inputs
    }
}

/// A role's plugins don't fit together. Each message names the fix.
#[derive(Debug, thiserror::Error)]
pub enum PluginConfigError {
    #[error(
        "the worker-selection policy for {role} reads KV copy offers, which need a local, event-driven KV index without a remote or predicted-TTL indexer; enable KV events or select a policy without copy credit"
    )]
    CopyOffersUnavailable { role: &'static str },
    #[error(
        "the worker-selection policy for {role} attaches more than one hint rule that sends {action_type:?}; attach one"
    )]
    DuplicateHintType {
        role: &'static str,
        action_type: &'static str,
    },
    #[error(
        "the worker-selection policy for {role} attaches a hint whose payload declares {inputs}; a hint payload can read only KV_COPY"
    )]
    UnreadableHintInputs { role: &'static str, inputs: String },
    #[error(
        "the worker-selection policy for {role} reads worker devices, which the KV path does not supply; select it with its --router-mode, such as --router-mode device-aware-weighted, instead of naming it in worker_selection.{role}"
    )]
    DevicesUnavailable { role: &'static str },
}

/// Work out the router's responsibilities for one role, or reject the config with a message that
/// names the fix.
///
/// Rejects the config when:
/// - a scorer reads [`WorkerInputs::KV_COPY`] but the KV index can't keep the request's block
///   chain (`kv_chain_retention` is false);
/// - two of the picker's attached hint rules send the same action type;
/// - an attached hint declares a worker input other than [`WorkerInputs::KV_COPY`];
/// - the selection reads worker devices ([`WorkerInputs::DEVICE`]), which only `PushRouter`'s
///   hosted path supplies.
///
/// Hint rules are passive about the KV index: where it can't keep the chain, the booked worker's
/// copy is `None` and a hint that needs it sends nothing.
pub(crate) fn resolve_role(
    role: WorkerType,
    selection: &WorkerSelectionPolicy,
    kv_chain_retention: bool,
) -> Result<RouterResponsibilities, PluginConfigError> {
    let role_label = role.as_str();
    let prepare_inputs = selection.required_worker_inputs();
    if prepare_inputs.contains(WorkerInputs::DEVICE) {
        return Err(PluginConfigError::DevicesUnavailable { role: role_label });
    }
    let score_kv_copy = prepare_inputs.contains(WorkerInputs::KV_COPY);
    if score_kv_copy && !kv_chain_retention {
        return Err(PluginConfigError::CopyOffersUnavailable { role: role_label });
    }
    let hint_inputs = selection.hint_inputs();
    let unreadable = hint_inputs.without(WorkerInputs::KV_COPY);
    if unreadable != WorkerInputs::NONE {
        return Err(PluginConfigError::UnreadableHintInputs {
            role: role_label,
            inputs: input_names(unreadable),
        });
    }
    let hint_types = selection.hint_types();
    for (index, action_type) in hint_types.iter().enumerate() {
        if hint_types[..index].contains(action_type) {
            return Err(PluginConfigError::DuplicateHintType {
                role: role_label,
                action_type,
            });
        }
    }
    Ok(RouterResponsibilities {
        prepare_inputs,
        score_kv_copy,
        build_hints: !hint_types.is_empty(),
        hint_inputs,
    })
}

/// Check, for a routing host building a router, that one role's plugins fit together, and return
/// the worker inputs whose resources the router starts for that role.
///
/// Rejects the same configurations as the router's own setup, with a message that names the fix.
/// `kv_chain_retention` is whether the role's KV index keeps the request's block chain.
pub fn check_role(
    role: WorkerType,
    selection: &WorkerSelectionPolicy,
    kv_chain_retention: bool,
) -> Result<WorkerInputs, PluginConfigError> {
    resolve_role(role, selection, kv_chain_retention)
        .map(|responsibilities| responsibilities.prepare_inputs())
}

fn input_names(inputs: WorkerInputs) -> String {
    [
        (WorkerInputs::CACHE, "CACHE"),
        (WorkerInputs::LOAD, "LOAD"),
        (WorkerInputs::PREFERRED_TAINT, "PREFERRED_TAINT"),
        (WorkerInputs::RESIDENT_BLOCKS, "RESIDENT_BLOCKS"),
        (WorkerInputs::DECODE_PROGRESS, "DECODE_PROGRESS"),
        (WorkerInputs::ACTIVE_REQUESTS, "ACTIVE_REQUESTS"),
        (WorkerInputs::DEVICE, "DEVICE"),
    ]
    .into_iter()
    .filter(|(input, _)| inputs.contains(*input))
    .map(|(_, name)| format!("WorkerInputs::{name}"))
    .collect::<Vec<_>>()
    .join(" | ")
}
