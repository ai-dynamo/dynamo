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
pub struct CanonicalDecisionWorkerRequest {
    #[serde(rename = "type")]
    pub protocol: CanonicalDecisionProtocol,
    pub request: Arc<CanonicalRequest>,
    pub max_input_tokens: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CanonicalDecisionWorkerResponse {
    #[serde(rename = "type")]
    pub protocol: CanonicalDecisionProtocol,
    pub outcomes: Vec<WorkerDecisionOutcome>,
    pub usage: Usage,
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_model_card::decision::WORKER_CANONICAL_V1;
    use serde_json::json;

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
        let request = CanonicalDecisionWorkerRequest {
            protocol: CanonicalDecisionProtocol::V1,
            request: Arc::new(canonical),
            max_input_tokens: 100,
        };
        let request = serde_json::to_value(request).unwrap();
        assert_eq!(request["type"], WORKER_CANONICAL_V1);
        assert_eq!(request["request"]["input"], "evidence");
        assert_eq!(request.as_object().unwrap().len(), 3);
        let response = json!({"type":WORKER_CANONICAL_V1,"outcomes":[],"usage":{
            "input_tokens":1,"output_tokens":0,"cached_tokens":0,"reasoning_tokens":0
        }});
        assert!(serde_json::from_value::<CanonicalDecisionWorkerRequest>(request.clone()).is_ok());
        assert!(
            serde_json::from_value::<CanonicalDecisionWorkerResponse>(response.clone()).is_ok()
        );
        for protocol in [
            serde_json::Value::Null,
            json!("worker_canonical_decision_v2"),
        ] {
            let mut request = request.clone();
            request["type"] = protocol.clone();
            assert!(serde_json::from_value::<CanonicalDecisionWorkerRequest>(request).is_err());
            let mut response = response.clone();
            response["type"] = protocol;
            assert!(serde_json::from_value::<CanonicalDecisionWorkerResponse>(response).is_err());
        }
        let mut additive = response;
        additive["future_metadata"] = json!({});
        assert!(serde_json::from_value::<CanonicalDecisionWorkerResponse>(additive).is_ok());
    }
}
