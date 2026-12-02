// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::{DisaggregationMode, DynamoError, PreprocessedRequest};
use dynamo_frontend_protocols::systemone::{build_native_score_request, parse_candidate_scores};
use serde_json::{Value, json};
use tokio::time::{Instant, timeout_at};

use crate::{client, discovery::EngineInfo, generate_format::PAYLOAD_KEY, proto as pb};

pub(crate) fn qualify(info: &EngineInfo) -> Result<(), DynamoError> {
    if info.version.split('+').next() != Some("0.5.23")
        || info.max_num_seqs != Some(1)
        || info.dp_size != 1
        || info.dp_rank != 0
        || info.dcp_size != 1
        || info.table.listeners.len() != 1
        || info.disaggregation_mode != DisaggregationMode::Aggregated
        || info
            .speculative_algorithm
            .as_deref()
            .is_some_and(|value| !value.is_empty())
        || info.allow_auto_truncate
        || info.reasoning_parser.is_some()
        || info.context_length.is_none_or(|limit| limit < 2)
    {
        return Err(client::invalid_argument(
            "--systemone-serial requires SGLang 0.5.23, max-running-requests=1, DP=1, aggregated serving, no speculative decoding or reasoning parser, and no auto-truncation",
        ));
    }
    Ok(())
}

pub(crate) fn request(
    request: &PreprocessedRequest,
    rid: &str,
) -> Result<Option<pb::GenerateRequest>, DynamoError> {
    let Some(body) = request
        .extra_args
        .as_ref()
        .and_then(|extra| extra.get(PAYLOAD_KEY))
    else {
        return Ok(None);
    };
    if body
        .pointer("/sampling_params/max_new_tokens")
        .and_then(Value::as_u64)
        != Some(0)
        || body.get("token_ids_logprob").is_none()
    {
        return Ok(None);
    }
    let ids: Vec<u32> = serde_json::from_value(body["token_ids_logprob"].clone())
        .map_err(|error| client::invalid_argument(format!("invalid candidate IDs: {error}")))?;
    if ids.len() > 255 || request.prompt_embeds.is_some() || request.multi_modal_data.is_some() {
        return Err(client::invalid_argument(
            "decision gRPC supports text and at most 255 candidates",
        ));
    }
    let salt = body
        .get("cache_salt")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut expected = build_native_score_request(&request.token_ids, &ids, salt)
        .map_err(|error| client::invalid_argument(error.to_string()))?;
    expected
        .as_object_mut()
        .ok_or_else(|| client::protocol_error("scoring builder returned a non-object"))?
        .remove("input_ids");
    if let Some(id) = body.get("rid") {
        expected["rid"] = id.clone();
    }
    // Do not silently discard native controls when switching from HTTP to gRPC.
    if body != &expected
        || request
            .routing
            .as_ref()
            .is_some_and(|routing| routing.lora_name.is_some())
    {
        return Err(client::invalid_argument(
            "unsupported native decision scoring controls",
        ));
    }
    expected["input_ids"] = json!(request.token_ids);
    expected["rid"] = json!(rid);
    if let Some(priority) = request
        .routing
        .as_ref()
        .and_then(|routing| routing.priority)
    {
        expected["priority"] = json!(priority);
    }
    serde_json::from_value(expected).map(Some).map_err(|error| {
        client::invalid_argument(format!("invalid native scoring request: {error}"))
    })
}

pub(crate) async fn probe(
    client: &mut client::Client,
    deadline: Instant,
) -> Result<(), DynamoError> {
    let rid = format!(
        "dynamo-decision-probe-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    );
    let outcome = timeout_at(deadline, async {
        let body = build_native_score_request(&[1, 2], &[3, 4], &rid)
            .map_err(|error| client::invalid_argument(error.to_string()))?;
        let mut native: pb::GenerateRequest = serde_json::from_value(body)
            .map_err(|error| client::invalid_argument(error.to_string()))?;
        native.rid = Some(pb::StringOrList {
            value: Some(pb::string_or_list::Value::One(rid.clone())),
        });
        let mut stream = client
            .generate(native)
            .await
            .map_err(|status| client::stream_status_to_dynamo("decision probe", status))?
            .into_inner();
        while let Some(item) = stream
            .message()
            .await
            .map_err(|status| client::stream_status_to_dynamo("decision probe", status))?
        {
            match item.item {
                Some(pb::generate_stream_item::Item::Frame(frame)) => {
                    if frame
                        .output_ids
                        .as_ref()
                        .is_some_and(|ids| !ids.ids.is_empty())
                    {
                        return Err(client::protocol_error(
                            "decision probe generated output tokens",
                        ));
                    }
                    if let Some(meta) = frame
                        .meta_info
                        .as_ref()
                        .filter(|meta| meta.finish_reason.is_some())
                    {
                        if meta.prompt_tokens != 2 || meta.cached_tokens > meta.prompt_tokens {
                            return Err(client::protocol_error(
                                "decision probe returned invalid prompt or cache usage",
                            ));
                        }
                        let body = serde_json::to_value(frame)
                            .map_err(|error| client::protocol_error(error.to_string()))?;
                        let scores = parse_candidate_scores(&body, &[3, 4])
                            .map_err(|error| client::protocol_error(error.to_string()))?;
                        if scores.iter().any(|score| *score > 0.0) {
                            return Err(client::protocol_error(
                                "decision probe returned positive logprobs",
                            ));
                        }
                        return Ok(());
                    }
                }
                _ => {
                    return Err(client::protocol_error(
                        "decision probe received an invalid stream item",
                    ));
                }
            }
        }
        Err(client::protocol_error(
            "decision probe ended without candidate scores",
        ))
    })
    .await
    .unwrap_or_else(|_| {
        Err(client::connection_timeout(
            "decision probe exceeded startup deadline",
        ))
    });
    if outcome.is_err() {
        let _ = client::abort(client, &rid, std::time::Duration::from_secs(1)).await;
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::systemone::build_native_score_request;
    use serde_json::json;

    fn scoring_request() -> PreprocessedRequest {
        let mut native = build_native_score_request(&[11, 22], &[43, 42], "isolated").unwrap();
        native.as_object_mut().unwrap().remove("input_ids");
        native["rid"] = json!("frontend-id");
        PreprocessedRequest::builder()
            .model("test".into())
            .token_ids(vec![11, 22])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .extra_args(Some(json!({"sglang_tito": native})))
            .build()
            .unwrap()
    }

    #[test]
    fn causal_candidates_use_zero_output_native_grpc() {
        let native = request(&scoring_request(), "dispatch-id").unwrap().unwrap();
        let wire = serde_json::to_value(native).unwrap();
        assert_eq!(wire["input_ids"], json!([11, 22]));
        assert_eq!(wire["token_ids_logprob"], json!([43, 42]));
        assert_eq!(wire["sampling_params"]["max_new_tokens"], 0);
        assert_eq!(wire["cache_salt"], "isolated");
        assert_eq!(wire["rid"], "dispatch-id");
        assert_eq!(wire["return_logprob"], true);
    }

    #[test]
    fn ordinary_generation_is_not_reinterpreted_as_a_decision() {
        let mut value = scoring_request();
        value.extra_args.as_mut().unwrap()["sglang_tito"]["sampling_params"]["max_new_tokens"] =
            json!(8);
        assert!(request(&value, "test").unwrap().is_none());
    }

    #[test]
    fn scoring_never_drops_native_controls_or_invalid_candidates() {
        for (field, value) in [
            ("token_ids_logprob", json!([])),
            ("token_ids_logprob", json!([3, 3])),
            ("token_ids_logprob", json!([-1, 3])),
            ("token_ids_logprob", json!((0..256).collect::<Vec<_>>())),
            ("cache_salt", json!("")),
            ("return_text_in_logprobs", json!(true)),
            ("unknown_control", json!(true)),
        ] {
            let mut input = scoring_request();
            input.extra_args.as_mut().unwrap()["sglang_tito"][field] = value;
            assert!(request(&input, "test").is_err(), "{field}");
        }
    }

    #[test]
    fn terminal_candidates_and_measured_cache_usage_survive_conversion() {
        let native = json!({"output_ids": [], "meta_info": {
            "id": "native-id", "prompt_tokens": 2, "completion_tokens": 0,
            "cached_tokens": 1, "finish_reason": {"type": "length", "length": 0},
            "output_token_ids_logprobs": [[[-1.0, 43, null], [-2.0, 42, null]]]
        }});
        let frame: pb::GenerateResponse = serde_json::from_value(native).unwrap();
        let mut converter =
            crate::protocol::ResponseConverter::new(false, true, Default::default(), 2)
                .retain_native_response(true);
        let crate::protocol::FrameOutput::Terminal(output) = converter.frame(frame).unwrap() else {
            panic!("expected terminal scoring output");
        };
        assert!(output.token_ids.is_empty());
        let response = &output.engine_data.unwrap()["sglang_response"];
        assert_eq!(
            parse_candidate_scores(response, &[43, 42]).unwrap(),
            [-1.0, -2.0]
        );
        assert_eq!(response["meta_info"]["cached_tokens"], 1);
        assert_eq!(response["meta_info"]["completion_tokens"], 0);
    }
}
