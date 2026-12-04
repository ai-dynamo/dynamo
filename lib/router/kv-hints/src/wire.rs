// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KV transfer hints attached to backend requests and the runtime-config keys that advertise
//! them. Who can be the source of a fetch is `dynamo-kv-indexer`'s vocabulary; see the crate doc.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use dynamo_kv_hashing::ExternalSequenceBlockHash;

/// The selected worker can consume a `TRANSFER` hint with the v1 payload.
// TODO: Rename these constants and wire values with the matching KVCC names.
pub const KV_HINT_TRANSFER_CAPABILITY_KEY: &str = "router_hint";

/// Worker runtime-data key: the hint worker type; a target fetches only from a source of the
/// same type.
pub const KV_HINT_TRANSFER_WORKER_TYPE_RUNTIME_KEY: &str = "router_hint_worker_type";
/// Worker runtime-data key: the control endpoint of each global DP rank that can be a source,
/// as a JSON map from rank to endpoint.
pub const KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY: &str =
    "router_hint_source_control_endpoints";

/// Action type by which the frontend's draft router names the draft worker of a request to
/// the request's speculative decoding verifier. The payload has `worker_id` (a decimal
/// string), `session_endpoint` and `transport_endpoint` (`host:port`), and `island` when the
/// draft declared a topology domain.
pub const SPECDEC_DRAFT_ACTION_TYPE: &str = "specdec.draft";
/// The version of [`SPECDEC_DRAFT_ACTION_TYPE`] that the draft router writes.
pub const SPECDEC_DRAFT_ACTION_VERSION: &str = "1.0";
/// Prefix of the action types that a pipeline stage before the router addresses to the engine
/// that serves the request. They are not KV cache actions: the router does not compose them,
/// and it keeps them when it replaces the hint of a request.
pub const ENGINE_ACTION_TYPE_PREFIX: &str = "specdec.";

const KV_HINT_PROTOCOL_VERSION: &str = "0.1";
/// Upper bound on the actions one hint carries.
pub const MAX_KV_HINT_ACTIONS: usize = 32;
/// Typed payload for the `kv.fetch@1.0` point-to-point action.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KvSourceLocationsPayload {
    /// The source's control endpoint the target fetches from.
    pub source_control_endpoint: String,
    /// Root-aligned request hashes through the fetchable end. `block_hashes[i]`
    /// corresponds to request block `i`; the target fetches its missing suffix.
    /// With fetch continuation, the source need not hold the target's local prefix.
    /// If that prefix has been evicted, the receiver must use actual fetch
    /// results and recompute from any remaining gap; the hint is not a pin.
    pub block_hashes: Vec<ExternalSequenceBlockHash>,
}

/// One versioned action in a [`KvHint`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KvHintAction {
    /// Caller-chosen id, unique within the hint.
    pub action_id: String,
    /// The action's type, such as `kv.fetch`.
    pub action_type: String,
    /// The version of that type the payload follows.
    pub action_version: String,
    /// The payload, kept opaque so an engine forwards actions it does not know.
    pub payload: BTreeMap<String, serde_json::Value>,
}

impl KvHintAction {
    /// An action without an ID. The router numbers every action when it composes the hint
    /// (see [`KvHint::append_numbered`]), so a hint policy never chooses one.
    pub fn unnumbered(
        action_type: impl Into<String>,
        action_version: impl Into<String>,
        payload: BTreeMap<String, serde_json::Value>,
    ) -> Self {
        Self {
            action_id: String::new(),
            action_type: action_type.into(),
            action_version: action_version.into(),
            payload,
        }
    }
}

/// One versioned KV hint message for the selected backend request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KvHint {
    /// The hint protocol version the message follows.
    pub protocol_version: String,
    /// Caller-chosen id of this message.
    pub message_id: String,
    /// The actions, applied in order.
    pub actions: Vec<KvHintAction>,
}

impl KvHint {
    /// A hint at the current protocol version.
    pub fn new(message_id: impl Into<String>, actions: Vec<KvHintAction>) -> Self {
        Self {
            protocol_version: KV_HINT_PROTOCOL_VERSION.to_string(),
            message_id: message_id.into(),
            actions,
        }
    }

    /// An empty hint for one routed request. Its message ID is the request ID.
    pub fn for_request(request_id: impl Into<String>) -> Self {
        Self::new(request_id, Vec::new())
    }

    /// Append one producer's actions whole, numbering each by its position in the hint: `a1`,
    /// `a2`, and so on. Numbering replaces any ID the producer set, so action IDs are unique
    /// without producers coordinating them.
    ///
    /// Rejects all of `actions`, leaving the hint unchanged, when they would take it past
    /// [`MAX_KV_HINT_ACTIONS`].
    pub fn append_numbered(
        &mut self,
        actions: Vec<KvHintAction>,
    ) -> Result<(), KvHintActionLimitError> {
        if self.actions.len() + actions.len() > MAX_KV_HINT_ACTIONS {
            return Err(KvHintActionLimitError {
                present: self.actions.len(),
                added: actions.len(),
            });
        }
        for mut action in actions {
            action.action_id = format!("a{}", self.actions.len() + 1);
            self.actions.push(action);
        }
        Ok(())
    }

    /// Whether the hint carries no action.
    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    /// The hint that a dispatch of request `request_id` carries: the hint `routed` that the
    /// router composed for the selected worker, and after it the actions of `carried` (the hint
    /// the request arrived with) that an earlier pipeline stage addressed to the engine
    /// ([`ENGINE_ACTION_TYPE_PREFIX`]). Every other action of `carried` is dropped, so a
    /// request that is dispatched again does not collect the router's actions of each attempt.
    ///
    /// The engine actions are left out, and the error says so, when they would take the hint
    /// past [`MAX_KV_HINT_ACTIONS`].
    pub fn for_dispatch(
        request_id: &str,
        carried: Option<KvHint>,
        routed: Option<KvHint>,
    ) -> (Option<KvHint>, Result<(), KvHintActionLimitError>) {
        let engine_actions = carried
            .map(|hint| {
                hint.actions
                    .into_iter()
                    .filter(|action| action.action_type.starts_with(ENGINE_ACTION_TYPE_PREFIX))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if engine_actions.is_empty() {
            return (routed, Ok(()));
        }
        let has_routed = routed.is_some();
        let mut hint = routed.unwrap_or_else(|| Self::for_request(request_id));
        let appended = hint.append_numbered(engine_actions);
        ((has_routed || appended.is_ok()).then_some(hint), appended)
    }
}

/// Actions that would take a hint past [`MAX_KV_HINT_ACTIONS`].
#[derive(Debug)]
pub struct KvHintActionLimitError {
    present: usize,
    added: usize,
}

impl std::fmt::Display for KvHintActionLimitError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a hint carries at most {MAX_KV_HINT_ACTIONS} actions; "
        )?;
        write!(
            formatter,
            "it has {} and {} more were offered",
            self.present, self.added
        )
    }
}

impl std::error::Error for KvHintActionLimitError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dispatch_keeps_the_engine_actions_and_replaces_the_rest() {
        let action =
            |action_type: &str| KvHintAction::unnumbered(action_type, "1.0", BTreeMap::new());
        let types = |hint: &KvHint| {
            hint.actions
                .iter()
                .map(|action| (action.action_id.clone(), action.action_type.clone()))
                .collect::<Vec<_>>()
        };
        let pair = |id: &str, action_type: &str| (id.to_string(), action_type.to_string());

        // No engine action: the routed hint is the dispatch hint, unchanged.
        let routed = KvHint::new("routed", vec![action("kv.fetch")]);
        let carried = KvHint::new("carried", vec![action("kv.fetch")]);
        let (hint, engine_actions) =
            KvHint::for_dispatch("request-1", Some(carried), Some(routed.clone()));
        assert!(engine_actions.is_ok());
        assert_eq!(hint, Some(routed.clone()));
        assert_eq!(KvHint::for_dispatch("request-1", None, None).0, None);

        // The engine action follows the router's actions. The carried KV action is dropped.
        let carried = KvHint::new("carried", vec![action("kv.fetch"), action("specdec.draft")]);
        let mut numbered = KvHint::for_request("routed");
        numbered.append_numbered(routed.actions.clone()).unwrap();
        let (hint, engine_actions) =
            KvHint::for_dispatch("request-1", Some(carried.clone()), Some(numbered));
        assert!(engine_actions.is_ok());
        let hint = hint.unwrap();
        assert_eq!(hint.message_id, "routed");
        assert_eq!(
            types(&hint),
            [pair("a1", "kv.fetch"), pair("a2", "specdec.draft")]
        );

        // A second dispatch of the same request does not collect actions.
        let (again, _) = KvHint::for_dispatch("request-1", Some(hint.clone()), None);
        let again = again.unwrap();
        assert_eq!(again.message_id, "request-1");
        assert_eq!(types(&again), [pair("a1", "specdec.draft")]);

        // A full routed hint stays whole; the engine action is left out.
        let mut full = KvHint::for_request("routed");
        full.append_numbered(
            (0..MAX_KV_HINT_ACTIONS)
                .map(|_| action("kv.fetch"))
                .collect(),
        )
        .unwrap();
        let (hint, engine_actions) =
            KvHint::for_dispatch("request-1", Some(carried), Some(full.clone()));
        assert!(engine_actions.is_err());
        assert_eq!(hint, Some(full));
    }

    #[test]
    fn appended_actions_are_numbered_and_bounded() {
        let action = |id: &str| KvHintAction {
            action_id: id.to_string(),
            action_type: "test.action".to_string(),
            action_version: "1".to_string(),
            payload: BTreeMap::new(),
        };
        let mut hint = KvHint::for_request("request-1");
        assert!(hint.is_empty());
        hint.append_numbered(vec![
            action("x"),
            KvHintAction::unnumbered("test.action", "1", BTreeMap::new()),
        ])
        .unwrap();
        hint.append_numbered(vec![action("x")]).unwrap();
        let ids: Vec<_> = hint
            .actions
            .iter()
            .map(|action| action.action_id.as_str())
            .collect();
        assert_eq!(ids, ["a1", "a2", "a3"]);
        assert_eq!(hint.message_id, "request-1");

        // A batch that would overflow the hint is rejected whole.
        let error = hint
            .append_numbered(vec![action("y"); MAX_KV_HINT_ACTIONS - 2])
            .unwrap_err();
        assert!(error.to_string().contains("at most 32 actions"), "{error}");
        assert_eq!(hint.actions.len(), 3);
        hint.append_numbered(vec![action("y"); MAX_KV_HINT_ACTIONS - 3])
            .unwrap();
        assert_eq!(hint.actions.len(), MAX_KV_HINT_ACTIONS);
        assert_eq!(hint.actions[MAX_KV_HINT_ACTIONS - 1].action_id, "a32");
    }

    #[test]
    fn deserializes_unknown_action_as_opaque_transport_data() {
        let value = serde_json::json!({
            "protocol_version": "0.1",
            "message_id": "msg-future",
            "actions": [{
                "action_id": "a-future",
                "action_type": "kv.future_action",
                "action_version": "7.3",
                "payload": {
                    "nested": {"enabled": true},
                    "items": [1, 2, 3],
                },
            }],
        });

        let hint: KvHint = serde_json::from_value(value.clone()).unwrap();

        assert_eq!(hint.actions[0].action_type, "kv.future_action");
        assert_eq!(serde_json::to_value(hint).unwrap(), value);
    }
}
