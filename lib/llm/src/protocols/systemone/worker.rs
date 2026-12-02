// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use dynamo_decisions::{CanonicalRequest, Capabilities, QuestionKind, QuestionOutcome, Usage};
use serde::{Deserialize, Serialize};

/// Whole-request canonical execution, independent of the serving framework.
pub(crate) const WORKER_CANONICAL_V1: &str = "worker_canonical_decision_v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorkerDecisionOutcome {
    pub ordinal: usize,
    pub outcome: QuestionOutcome,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum CanonicalDecisionProtocol {
    #[serde(rename = "worker_canonical_decision_v1")]
    V1,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct CanonicalDecisionWorkerRequest {
    #[serde(rename = "type")]
    pub protocol: CanonicalDecisionProtocol,
    pub request: Arc<CanonicalRequest>,
    pub max_input_tokens: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct CanonicalDecisionWorkerResponse {
    #[serde(rename = "type")]
    pub protocol: CanonicalDecisionProtocol,
    pub outcomes: Vec<WorkerDecisionOutcome>,
    pub usage: Usage,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorkerDecisionCapabilities {
    pub max_questions: usize,
    pub max_candidates: usize,
    pub question_types: Vec<QuestionKind>,
    pub measured_cache_reads: bool,
    pub prompt_format_version: u32,
}

impl WorkerDecisionCapabilities {
    pub(crate) fn parse(value: &serde_json::Value) -> anyhow::Result<Self> {
        let mut capabilities: Self = match value {
            serde_json::Value::String(value) => serde_json::from_str(value)?,
            value => serde_json::from_value(value.clone())?,
        };
        anyhow::ensure!(
            capabilities.max_questions > 0
                && capabilities.max_candidates > 0
                && capabilities.prompt_format_version == 1
                && !capabilities.question_types.is_empty()
                && !capabilities
                    .question_types
                    .iter()
                    .enumerate()
                    .any(|(i, kind)| capabilities.question_types[..i].contains(kind))
                && (!capabilities
                    .question_types
                    .contains(&QuestionKind::Predicate)
                    || capabilities.max_candidates >= 2),
            "invalid canonical decision capabilities"
        );
        capabilities.question_types.sort_by_key(|kind| match kind {
            QuestionKind::Predicate => 0,
            QuestionKind::Choice => 1,
            QuestionKind::Score => 2,
        });
        Ok(capabilities)
    }

    pub(crate) fn decision_capabilities(&self) -> Capabilities {
        Capabilities {
            max_questions: self.max_questions,
            max_candidates: self.max_candidates,
            supports_predicate: self.question_types.contains(&QuestionKind::Predicate),
            supports_choice: self.question_types.contains(&QuestionKind::Choice),
            supports_score: self.question_types.contains(&QuestionKind::Score),
            measured_cache_reads: self.measured_cache_reads,
            prompt_format_version: self.prompt_format_version,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
