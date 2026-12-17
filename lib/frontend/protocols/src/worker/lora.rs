// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LoRA resolver metadata on the frontend-to-worker wire.

use dynamo_lora::runtime::RuntimeLoraSourceUri;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct RuntimeLoraHints {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_source_uri: Option<RuntimeLoraSourceUri>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_resolution_version: Option<u16>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::preprocessor::RoutingHints;

    #[derive(Debug, Serialize, Deserialize)]
    struct OldHints {
        lora_name: Option<String>,
        base_model_name: Option<String>,
        lora_source_uri: Option<String>,
        lora_resolution_version: Option<u16>,
    }

    fn canonical(mut value: serde_json::Value) -> serde_json::Value {
        for path in [
            "/allowed_worker_ids",
            "/routing_constraints/required_taints",
            "/routing/allowed_worker_ids",
            "/routing/routing_constraints/required_taints",
        ] {
            if let Some(items) = value
                .pointer_mut(path)
                .and_then(serde_json::Value::as_array_mut)
            {
                items.sort_by_cached_key(serde_json::Value::to_string);
            }
        }
        value
    }

    #[test]
    fn populated_routing_hints_and_enclosing_request_preserve_named_wire_values() {
        use crate::worker::{
            OutputOptions, SamplingOptions, StopConditions, preprocessor::PreprocessedRequest,
        };
        let old = serde_json::json!({
            "backend_instance_id": u64::MAX, "prefill_worker_id": 12,
            "decode_worker_id": 13, "dp_rank": u32::MAX, "prefill_dp_rank": 2,
            "expected_output_tokens": 0, "lora_name": "adapter",
            "base_model_name": "base", "lora_source_uri": "custom:///opaque",
            "lora_resolution_version": 2, "cache_salt": "tenant",
            "priority_jump": -0.75, "strict_priority": 4, "priority": -23,
            "allowed_worker_ids": [7, 9],
            "routing_constraints": {"required_taints": ["zone=a"], "preferred_taints": {"rack=b": 0.5}}
        });
        let hints: RoutingHints = serde_json::from_value(old.clone()).unwrap();
        let normalized = canonical(serde_json::to_value(&hints).unwrap());
        assert_eq!(
            normalized["backend_instance_id"],
            old["backend_instance_id"]
        );
        assert_eq!(normalized["priority_jump"], -0.75);
        let from_old: RoutingHints =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&old).unwrap()).unwrap();
        assert_eq!(
            canonical(serde_json::to_value(from_old).unwrap()),
            normalized
        );
        let old_reader: serde_json::Value =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&hints).unwrap()).unwrap();
        assert_eq!(canonical(old_reader), normalized);

        let mut request = PreprocessedRequest::builder()
            .model("base".to_string())
            .token_ids(vec![1, 2])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        request.routing = Some(hints);
        let mut old_request = serde_json::to_value(&request).unwrap();
        old_request["routing"] = old;
        let from_json: PreprocessedRequest = serde_json::from_value(old_request.clone()).unwrap();
        let from_old: PreprocessedRequest =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&old_request).unwrap()).unwrap();
        assert_eq!(
            canonical(serde_json::to_value(&from_old).unwrap()),
            canonical(serde_json::to_value(&from_json).unwrap())
        );
        let old_reader: serde_json::Value =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&from_old).unwrap()).unwrap();
        assert_eq!(
            canonical(old_reader),
            canonical(serde_json::to_value(&from_json).unwrap())
        );
    }

    #[test]
    fn runtime_metadata_preserves_json_and_named_messagepack_both_directions() {
        let old = OldHints {
            lora_name: Some("dyn-lora-key".into()),
            base_model_name: Some("base".into()),
            lora_source_uri: Some("wandb-artifact:///opaque/ref".into()),
            lora_resolution_version: Some(2),
        };
        let json = serde_json::to_value(&old).unwrap();
        let new: RoutingHints = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(&new).unwrap(), json);
        let decoded: OldHints =
            serde_json::from_value(serde_json::to_value(&new).unwrap()).unwrap();
        assert_eq!(decoded.lora_source_uri, old.lora_source_uri);
        let new: RoutingHints =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&old).unwrap()).unwrap();
        assert_eq!(new.runtime_lora.lora_resolution_version, Some(2));
        let decoded: OldHints =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&new).unwrap()).unwrap();
        assert_eq!(serde_json::to_value(&decoded).unwrap(), json);
    }

    #[test]
    fn empty_metadata_is_omitted_and_unknown_keys_remain_compatible() {
        let empty = RoutingHints::default();
        assert_eq!(serde_json::to_value(&empty).unwrap(), serde_json::json!({}));
        let old: OldHints =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&empty).unwrap()).unwrap();
        assert!(old.lora_resolution_version.is_none());
        let hints: RoutingHints =
            serde_json::from_value(serde_json::json!({"future_field": 1})).unwrap();
        assert!(hints.runtime_lora.base_model_name.is_none());
    }
}
