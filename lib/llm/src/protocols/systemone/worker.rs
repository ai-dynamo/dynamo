// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use dynamo_decisions::{CanonicalRequest, QuestionOutcome, Usage};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerDecisionOutcome {
    pub ordinal: usize,
    pub outcome: QuestionOutcome,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum CanonicalDecisionProtocol {
    #[serde(rename = "worker_canonical_decision_v1")]
    V1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionWorkerRequest {
    #[serde(rename = "type")]
    pub protocol: CanonicalDecisionProtocol,
    /// The model name is resolved by the frontend. Caller metadata is opaque.
    pub request: Arc<CanonicalRequest>,
    /// Enforce this aggregate rendered input-token budget and the model context limit
    /// before submitting inference. Bound rendering and tokenization work independently.
    ///
    /// Use request-local cache isolation (or disable caching), and cancel and settle
    /// engine work on request-context cancellation before releasing worker capacity.
    pub max_input_tokens: usize,
    /// Framework-native execution options; interpreted and validated by the worker.
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub read_kwargs: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionWorkerResponse {
    #[serde(rename = "type")]
    pub protocol: CanonicalDecisionProtocol,
    pub outcomes: Vec<WorkerDecisionOutcome>,
    pub usage: Usage,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_worker_v1_fixture_preserves_typed_candidates_and_usage() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/data/canonical-decision-v1.json"
        ))
        .unwrap();
        let request: DecisionWorkerRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let response: DecisionWorkerResponse =
            serde_json::from_value(fixture["response"].clone()).unwrap();
        assert_eq!(serde_json::to_value(request).unwrap(), fixture["request"]);
        assert_eq!(serde_json::to_value(response).unwrap(), fixture["response"]);
    }

    #[test]
    fn canonical_worker_transport_requires_a_supported_protocol() {
        let canonical = dynamo_decisions::parse_request(
            &serde_json::to_vec(&json!({"model":"test","input":"evidence", "questions":[
                {"type":"predicate","instructions":"Is this evidence?"}
            ]}))
            .unwrap(),
            dynamo_decisions::Route::Decisions,
        )
        .unwrap();
        let request = DecisionWorkerRequest {
            protocol: CanonicalDecisionProtocol::V1,
            request: Arc::new(canonical),
            max_input_tokens: 100,
            read_kwargs: Default::default(),
        };
        let request = serde_json::to_value(request).unwrap();
        assert_eq!(request["type"], "worker_canonical_decision_v1");
        assert_eq!(request["request"]["input"], "evidence");
        assert_eq!(request.as_object().unwrap().len(), 3);
        let response = json!({"type":"worker_canonical_decision_v1","outcomes":[],"usage":{
            "input_tokens":1,"output_tokens":0,"cached_tokens":0,"reasoning_tokens":0
        }});
        assert!(serde_json::from_value::<DecisionWorkerRequest>(request.clone()).is_ok());
        assert!(serde_json::from_value::<DecisionWorkerResponse>(response.clone()).is_ok());
        for protocol in [
            serde_json::Value::Null,
            json!("worker_canonical_decision_v2"),
        ] {
            let mut request = request.clone();
            request["type"] = protocol.clone();
            assert!(serde_json::from_value::<DecisionWorkerRequest>(request).is_err());
            let mut response = response.clone();
            response["type"] = protocol;
            assert!(serde_json::from_value::<DecisionWorkerResponse>(response).is_err());
        }
        let mut with_options = request.clone();
        with_options["read_kwargs"] = json!({"framework_option":true});
        let with_options: DecisionWorkerRequest = serde_json::from_value(with_options).unwrap();
        assert_eq!(with_options.read_kwargs["framework_option"], true);
        assert_eq!(
            serde_json::to_value(with_options).unwrap()["read_kwargs"]["framework_option"],
            true
        );
        let mut additive = response;
        additive["future_metadata"] = json!({});
        assert!(serde_json::from_value::<DecisionWorkerResponse>(additive).is_ok());
    }
}
