// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request and response conversion, and the error mapping.

use dynamo_backend_common::engine::RoutingHints;
use dynamo_backend_common::{FinishReason, GuidedDecodingOptions, MultimodalData, StopReason};

use super::*;
use crate::convert::{ResponseState, build_generate_request, build_handoff_cleanup_request};
use crate::pb;

fn build(request: &PreprocessedRequest) -> Result<pb::GenerateRequest, DynamoError> {
    build_generate_request(request, "request-1", &discovered(AGG))
}

#[test]
fn json_object_requires_explicit_support_and_keeps_the_output_budget() {
    use pb::GuidedDecodingMode::{Choice, JsonObject, JsonSchema};

    let mut request = request();
    request.stop_conditions.max_tokens = Some(1);
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(json!({"type":"object"})),
        ..Default::default()
    });
    let engine = |supported, modes| {
        let mut model = fake::model_info();
        model.generation = Some(pb::GenerationCapabilities {
            guided_decoding: Some(pb::GuidedDecodingCapabilities { supported, modes }),
            ..Default::default()
        });
        DiscoveredEngine::check(fake::server_info(AGG), model, AGG).expect("valid model")
    };
    for unsupported in [
        engine(None, vec![JsonObject as i32]),
        engine(Some(false), vec![JsonObject as i32]),
        engine(Some(true), vec![Choice as i32]),
    ] {
        assert!(!unsupported.supports_json_object);
        assert!(build_generate_request(&request, "test", &unsupported).is_err());
        assert!(
            !unsupported
                .engine_config()
                .runtime_data
                .contains_key("tool_call_structural_tag_reasoning_gate")
        );
    }
    let tags_only = engine(
        Some(true),
        vec![pb::GuidedDecodingMode::StructuralTag as i32],
    );
    assert_eq!(
        tags_only.engine_config().runtime_data["tool_call_structural_tag_reasoning_gate"],
        false
    );
    let schema_only = engine(Some(true), vec![JsonSchema as i32]);
    let sent = build_generate_request(&request, "test", &schema_only).unwrap();
    assert_eq!(sent.stopping.unwrap().max_tokens, Some(1));
    assert_eq!(
        schema_only.engine_config().runtime_data["tool_call_structural_tag_reasoning_gate"],
        false
    );
    let supported = engine(
        Some(true),
        vec![0, Choice as i32, i32::MAX, JsonObject as i32],
    );
    assert_eq!(
        supported.engine_config().runtime_data["tool_call_structural_tag_reasoning_gate"],
        false
    );
    let sent = build_generate_request(&request, "test", &supported).unwrap();
    assert_eq!(sent.stopping.unwrap().max_tokens, Some(1));
    assert_eq!(
        sent.input,
        Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
            ids: request.token_ids.as_ref().clone()
        }))
    );
}

fn stop_id(id: u32) -> pb::StopCondition {
    pb::StopCondition {
        condition: Some(pb::stop_condition::Condition::StopTokenId(id)),
    }
}

#[test]
fn every_supported_field_is_forwarded() {
    let mut request = request();
    request.routing = Some(RoutingHints {
        lora_name: Some("adapter".to_string()),
        dp_rank: Some(0),
        priority: Some(0),
        // Targets the prefill worker, not this one.
        prefill_dp_rank: Some(3),
        ..Default::default()
    });
    request.stop_conditions.stop_token_ids_visible = Some(vec![200012, 7]);
    let sent = build(&request).expect("a supported request");

    assert_eq!(sent.request_id, "request-1");
    assert_eq!(sent.model, SERVED);
    assert_eq!(
        sent.input,
        Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
            ids: vec![128000, 9906, 1917],
        }))
    );
    assert_eq!(
        sent.sampling,
        Some(pb::SamplingParams {
            temperature: Some(0.5),
            top_p: Some(0.75),
            top_k: Some(4),
            min_p: Some(0.25),
            frequency_penalty: Some(0.375),
            presence_penalty: Some(0.125),
            repetition_penalty: Some(1.5),
            seed: Some(123),
            num_sequences: Some(1),
        })
    );
    assert_eq!(
        sent.stopping,
        Some(pb::StoppingOptions {
            max_tokens: Some(16),
            min_tokens: Some(1),
            // All three lists, deduplicated. The stop string stays with the
            // frontend.
            conditions: vec![
                stop_id(7),
                stop_id(128001),
                stop_id(128009),
                stop_id(200012)
            ],
            ignore_eos: Some(false),
            include_stop_in_output: Some(false),
        })
    );
    assert_eq!(sent.lora_name, "adapter", "the engine rejects LoRA itself");
    assert!(sent.response.is_none());
    assert!(sent.kv.is_none());
    assert!(sent.guided.is_none());
    assert!(sent.media.is_empty());
    assert!(sent.extra.is_none());
}

/// The budget sent for a `len`-token prompt and `max_tokens` to an engine
/// with a 4096-token context window. The fill depends only on the window the
/// engine reports, not on which engine or role reports it.
fn sent_max_tokens(len: usize, max_tokens: Option<u32>) -> Option<u32> {
    let mut model = fake::model_info();
    model.max_context_length = Some(4096);
    let engine = DiscoveredEngine::check(fake::server_info(AGG), model, AGG).expect("accepted");
    let mut request = request();
    request.token_ids = std::sync::Arc::new(vec![1; len]);
    request.stop_conditions.max_tokens = max_tokens;
    build_generate_request(&request, "request-1", &engine)
        .expect("accepted")
        .stopping
        .expect("stopping")
        .max_tokens
}

/// The LPU-only engine rejects a request without a budget, so an absent one is
/// filled the way the hybrid engine fills it, which sees no difference. The
/// vectors are that engine's own for a 4096-token window: the rest of the
/// window, and one boundary token once the prompt fills or overflows it.
/// An explicit budget passes through, including zero and oversized values.
#[test]
fn max_tokens_is_filled_only_when_absent() {
    for (prompt, max_tokens, expected) in [
        (96, None, 4000),
        (4096, None, 1),
        (5000, None, 1),
        (96, Some(100_000), 100_000),
        (96, Some(0), 0),
    ] {
        assert_eq!(
            sent_max_tokens(prompt, max_tokens),
            Some(expected),
            "a {prompt}-token prompt"
        );
    }
}

/// -1 and 0 mean "all tokens"; any other value reaches the engine, which
/// rejects a negative one itself.
#[test]
fn top_k_means_all_tokens_at_minus_one_and_zero() {
    for (top_k, expected) in [
        (None, None),
        (Some(-1), None),
        (Some(0), None),
        (Some(-2), Some(-2)),
    ] {
        let mut request = request();
        request.sampling_options.top_k = top_k;
        let sent = build(&request).expect("accepted");
        assert_eq!(sent.sampling.expect("sampling").top_k, expected);
    }
}

type Mutation = fn(&mut PreprocessedRequest);

/// One row per sidecar rejection; each must name what was refused.
#[test]
fn unsupported_requests_are_rejected_before_dispatch() {
    let rows: &[(Mutation, &str)] = &[
        (
            |r| r.token_ids = std::sync::Arc::new(Vec::new()),
            "token_ids must not be empty",
        ),
        (
            |r| r.prompt_embeds = Some("embeds".into()),
            "prompt embeddings",
        ),
        (
            |r| {
                r.multi_modal_data = Some(std::sync::Arc::new(
                    [(
                        "image_url".to_string(),
                        vec![MultimodalData::RawUrl("data:,".to_string())],
                    )]
                    .into_iter()
                    .collect(),
                ))
            },
            "multimodal",
        ),
        (
            |r| r.mm_routing_info = Some(Default::default()),
            "multimodal",
        ),
        (|r| r.encoder_result = Some(json!({})), "multimodal"),
        (
            |r| r.bootstrap_info = Some(bootstrap()),
            "bootstrap handoff",
        ),
        (
            |r| r.sampling_options.best_of = Some(2),
            "best_of must be 1",
        ),
        (
            |r| r.sampling_options.use_beam_search = Some(true),
            "beam search",
        ),
        (
            |r| r.sampling_options.watermarking = Some(false),
            "watermarking",
        ),
        (
            |r| r.sampling_options.watermarking = Some(true),
            "watermarking",
        ),
        (
            |r| {
                r.sampling_options.logit_bias = Some(std::collections::HashMap::from([(18, -10.0)]))
            },
            "logit_bias",
        ),
        (
            |r| r.output_options.prompt_logprobs = Some(1),
            "prompt logprobs",
        ),
        (|r| r.output_options.logprobs = Some(0), "logprobs"),
        (
            |r| r.extra_args = Some(json!({"sampling_options": {"allowed_token_ids": []}})),
            "allowed_token_ids",
        ),
        (
            |r| r.extra_args = Some(json!({"sampling_options": {"bad_words_token_ids": [[2, 3]]}})),
            "bad_words_token_ids",
        ),
        (
            |r| r.extra_args = Some(json!({"sampling_options": {"logprob_token_ids": []}})),
            "logprob_token_ids",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    json: Some(json!({"type": "object"})),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    regex: Some("a+".to_string()),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    choice: Some(vec!["yes".to_string(), "no".to_string()]),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    grammar: Some("root ::= \"yes\"".to_string()),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    structural_tag: Some(json!({"type": "structural_tag"})),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    backend: Some("xgrammar".to_string()),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| {
                r.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                    whitespace_pattern: Some(" *".to_string()),
                    ..Default::default()
                })
            },
            "guided decoding",
        ),
        (
            |r| r.sampling_options.include_stop_str_in_output = Some(true),
            "include_stop_str_in_output",
        ),
        (
            |r| r.stop_conditions.max_thinking_tokens = Some(8),
            "max_thinking_tokens",
        ),
        (
            |r| {
                r.routing = Some(RoutingHints {
                    cache_namespace: Some("tenant".to_string()),
                    ..Default::default()
                })
            },
            "cache namespace",
        ),
        (
            |r| {
                r.routing = Some(RoutingHints {
                    priority: Some(1),
                    ..Default::default()
                })
            },
            "priority",
        ),
        (
            |r| {
                r.routing = Some(RoutingHints {
                    dp_rank: Some(1),
                    ..Default::default()
                })
            },
            "data-parallel rank",
        ),
        (
            |r| r.sampling_options.seed = Some(-1),
            "seed must be non-negative",
        ),
    ];
    for &(mutate, expect) in rows {
        let mut request = request();
        mutate(&mut request);
        let error = build(&request).expect_err(expect);
        assert_backend(&error, BackendError::InvalidArgument);
        assert!(
            error.to_string().contains(expect),
            "error {error} should mention {expect:?}"
        );
    }
}

#[test]
fn a_decode_leg_carries_both_the_handoff_and_the_cache_salt() {
    let engine = discovered_with_cache_salt(DECODE, true);
    for namespace in [None, Some(""), Some("tenant")] {
        for salt in [None, Some(""), namespace] {
            let (mut request, kv) = namespaced_decode_request(namespace);
            request.extra_args = Some(json!({"nvext": {"cache_salt": salt}}));
            let sent = build_generate_request(&request, "request-1", &engine).expect("accepted");
            assert_eq!(sent.kv, Some(kv), "{namespace:?}, {salt:?}");
        }
    }
}

#[test]
fn invalid_or_unsupported_cache_salts_are_rejected_even_for_cleanup() {
    let unsupported = discovered_with_cache_salt(DECODE, false);
    let (request, _) = namespaced_decode_request(Some("tenant"));
    let message = "cache namespace isolation is not supported by lpx-test";
    assert_salt_error(&request, &unsupported, message);

    let supported = discovered_with_cache_salt(DECODE, true);
    let mismatch = "extra_args.nvext.cache_salt must match routing.cache_salt";
    for (namespace, salt) in [
        (None, json!("tenant")),
        (None, json!(42)),
        (Some("other"), json!("tenant")),
        (Some("tenant"), json!(42)),
    ] {
        let (mut request, _) = namespaced_decode_request(namespace);
        request.extra_args = Some(json!({"nvext": {"cache_salt": salt}}));
        assert_salt_error(&request, &unsupported, mismatch);
        assert_salt_error(&request, &supported, mismatch);
    }
}

fn assert_salt_error(request: &PreprocessedRequest, engine: &DiscoveredEngine, expected: &str) {
    let prefill = request.prefill_result.as_ref().unwrap();
    for result in [
        build_generate_request(request, "request-1", engine),
        build_handoff_cleanup_request(request, prefill, "request-1", engine),
    ] {
        let error = result.expect_err(expected);
        assert_backend(&error, BackendError::InvalidArgument);
        assert_eq!(error.message(), expected);
    }
}

fn bootstrap() -> dynamo_backend_common::BootstrapInfo {
    serde_json::from_value(json!({
        "bootstrap_host": "10.0.0.2",
        "bootstrap_port": 8998,
        "bootstrap_room": 7
    }))
    .expect("bootstrap info")
}

#[test]
fn neutral_options_are_accepted() {
    let rows: &[Mutation] = &[
        |r| r.sampling_options.logit_bias = Some(Default::default()),
        |r| r.sampling_options.guided_decoding = Some(GuidedDecodingOptions::default()),
        |r| r.extra_args = Some(json!({"sampling_options": {"detokenize": false}})),
        |r| r.extra_args = Some(json!({"sampling_options": {"detokenize": true}})),
        |r| r.extra_args = Some(json!({"sampling_options": {"bad_words_token_ids": []}})),
        // The frontend applies these to the stop token the sidecar returns.
        |r| r.output_options.no_stop_trim = Some(true),
        |r| {
            r.output_options.no_stop_trim = Some(true);
            r.output_options.skip_special_tokens = Some(false);
        },
        |r| r.output_options.retain_model_stop_token_text = Some(true),
    ];
    for mutate in rows {
        let mut request = request();
        mutate(&mut request);
        build(&request).expect("no unsupported constraint or output option");
    }
}

// ---------------------------------------------------------------------------
// Responses
// ---------------------------------------------------------------------------

fn token(ids: &[u32], output_index: Option<u32>) -> pb::GenerateResponse {
    pb::GenerateResponse {
        request_id: "r".to_string(),
        event: Some(pb::generate_response::Event::Token(pb::TokenOutput {
            output_index,
            tokens: ids
                .iter()
                .map(|id| pb::TokenInfo {
                    token_id: *id,
                    ..Default::default()
                })
                .collect(),
            text: String::new(),
        })),
        usage: None,
    }
}

fn finished(
    reason: pb::FinishReason,
    stop_match: Option<pb::stop_match::Match>,
    usage: Option<pb::Usage>,
) -> pb::GenerateResponse {
    pb::GenerateResponse {
        request_id: "r".to_string(),
        event: Some(pb::generate_response::Event::Finished(
            pb::GenerationFinished {
                output_index: Some(0),
                reason: reason as i32,
                message: String::new(),
                stop_match: stop_match.map(|matched| pb::StopMatch {
                    r#match: Some(matched),
                }),
            },
        )),
        usage,
    }
}

fn engine_usage(prompt: u32, completion: u32, cached: Option<u32>) -> pb::Usage {
    pb::Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt + completion,
        cached_prompt_tokens: cached,
        reasoning_tokens: None,
    }
}

#[test]
fn a_schema_only_worker_requires_explicit_support_and_ignores_an_empty_choice() {
    for supported in [None, Some(false), Some(true)] {
        let mut model = model_with_cache_salt(true);
        model.generation.as_mut().unwrap().guided_decoding = Some(pb::GuidedDecodingCapabilities {
            supported,
            modes: vec![pb::GuidedDecodingMode::JsonSchema as i32],
        });
        let engine = DiscoveredEngine::check(fake::server_info(AGG), model, AGG).unwrap();
        for json in [
            None,
            Some(json!({"type":"object"})),
            Some(json!({"type":"string"})),
        ] {
            let mut req = request();
            req.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
                choice: Some(Vec::new()),
                json: json.clone(),
                ..Default::default()
            });
            let result = build_generate_request(&req, "id", &engine);
            if supported != Some(true) && json.is_some() {
                assert!(result.is_err());
            } else {
                assert_eq!(
                    result.unwrap().guided.and_then(|g| g.guide),
                    json.map(|s| pb::guided_decoding::Guide::JsonSchema(s.to_string()))
                );
            }
        }
    }
}

#[test]
fn advertised_modes_do_not_allow_conflicting_or_serialized_guides() {
    let mut engine = discovered(AGG);
    engine.supports_json_schema = true;
    engine.supports_json_object = true;
    engine.supports_structural_tag = true;
    for (json, structural_tag) in [
        (Some(json!({"type":"object"})), Some(json!({}))),
        (Some(json!("{}")), None),
        (None, Some(json!("{}"))),
    ] {
        let mut request = request();
        request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
            json,
            structural_tag,
            ..Default::default()
        });
        assert!(build_generate_request(&request, "test", &engine).is_err());
    }
}

#[test]
fn only_the_first_nonempty_json_delta_marks_the_answer_boundary() {
    let mut request = request();
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(json!({"type":"object"})),
        ..Default::default()
    });
    let mut state = ResponseState::new(&request, &discovered(AGG));
    assert!(state.convert(token(&[], Some(0))).unwrap().is_none());
    let first = state.convert(token(&[11], Some(0))).unwrap().unwrap();
    assert_eq!(
        first.extra_args.as_deref(),
        Some(&json!({"immediate_json":true}))
    );
    assert!(
        state
            .convert(token(&[12], Some(0)))
            .unwrap()
            .unwrap()
            .extra_args
            .is_none()
    );
}

// Match the Harmony decoder fixture. The argument is one token containing
// a literal return marker. The engine withholds the next, actual return.
#[test]
fn forced_schema_counts_a_separate_return_without_decoding_it() {
    let mut engine = discovered(AGG);
    engine.supports_json_schema = true;
    let mut request = request();
    request.stop_conditions.stop_token_ids_hidden = Some(vec![42, 43]);
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(
            json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
        ),
        ..Default::default()
    });
    let sent = build_generate_request(&request, "r", &engine).unwrap();
    assert!(matches!(
        sent.guided.unwrap().guide,
        Some(pb::guided_decoding::Guide::JsonSchema(_))
    ));
    let mut state = ResponseState::new(&request, &engine);
    let args = state.convert(token(&[4], Some(0))).unwrap().unwrap();
    assert_eq!(args.token_ids, [4]);
    assert_eq!(args.text, None);
    let stop = state
        .convert(finished(
            pb::FinishReason::Stop,
            Some(pb::stop_match::Match::StopTokenId(43)),
            None,
        ))
        .unwrap()
        .unwrap();
    assert_eq!(stop.token_ids, [43]);
    assert_eq!(stop.text.as_deref(), Some(""));
    assert_eq!(stop.finish_reason, Some(FinishReason::Stop));
    assert_eq!(stop.completion_usage.unwrap().completion_tokens, 2);
}

#[test]
fn tokens_stream_and_the_terminal_carries_authoritative_usage() {
    let mut state = ResponseState::new(&request(), &discovered(AGG));
    let output = state
        .convert(token(&[11, 12], Some(0)))
        .expect("token")
        .expect("a delta");
    assert_eq!(output.token_ids, [11, 12]);
    assert!(output.extra_args.is_none());
    assert_eq!(output.index, Some(0));
    assert!(output.finish_reason.is_none());
    assert!(
        state.convert(token(&[], Some(0))).expect("empty").is_none(),
        "an empty delta is skipped"
    );

    let terminal = state
        .convert(finished(
            pb::FinishReason::Stop,
            None,
            Some(engine_usage(5, 3, Some(2))),
        ))
        .expect("finished")
        .expect("terminal");
    assert!(terminal.token_ids.is_empty());
    assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
    let usage = terminal.completion_usage.expect("usage");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (5, 3));
    assert_eq!(usage.total_tokens, 8);
    // Aggregated: the engine's own cache count stands.
    assert_eq!(
        usage
            .prompt_tokens_details
            .and_then(|details| details.cached_tokens),
        Some(2)
    );
}

#[test]
fn reported_reasoning_tokens_are_a_subset_of_the_completion() {
    for (reported, expected) in [
        (None, None),
        (Some(0), None),
        (Some(2), Some(2)),
        (Some(9), Some(8)),
    ] {
        let mut state = ResponseState::new(&request(), &discovered(AGG));
        let usage = state
            .convert(finished(
                pb::FinishReason::Stop,
                None,
                Some(pb::Usage {
                    reasoning_tokens: reported,
                    ..engine_usage(5, 8, None)
                }),
            ))
            .expect("finished")
            .expect("terminal")
            .completion_usage
            .expect("usage");
        assert_eq!((usage.completion_tokens, usage.total_tokens), (8, 13));
        assert_eq!(
            usage
                .completion_tokens_details
                .and_then(|details| details.reasoning_tokens),
            expected
        );
    }
}

#[test]
fn finish_reasons_map_and_unspecified_fails_closed() {
    use pb::stop_match::Match;

    let terminal = ResponseState::new(&request(), &discovered(AGG))
        .convert(finished(pb::FinishReason::Cancelled, None, None))
        .unwrap()
        .unwrap();
    assert_eq!(terminal.finish_reason, Some(FinishReason::Cancelled));
    // Without reported usage, the streamed counts stand.
    let usage = terminal.completion_usage.expect("usage");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (3, 0));
    for (matched, expected) in [
        (Match::EosTokenId(128009), StopReason::Int(128009)),
        (
            Match::StopText("done".into()),
            StopReason::String("done".into()),
        ),
    ] {
        let terminal = ResponseState::new(&request(), &discovered(AGG))
            .convert(finished(pb::FinishReason::Stop, Some(matched), None))
            .expect("finished")
            .expect("terminal");
        assert_eq!(terminal.stop_reason, Some(expected));
    }

    let error = ResponseState::new(&request(), &discovered(AGG))
        .convert(finished(pb::FinishReason::Unspecified, None, None))
        .expect_err("unspecified");
    assert!(error.to_string().contains("unspecified finish reason"));
}

/// Both engines withhold the stop token they matched and name it in the finish
/// event. The sidecar returns it once, so the frontend counts it: bare when the
/// frontend keeps its text (gpt-oss's `<|call|>`, 200012), with empty
/// pre-decoded text otherwise.
#[test]
fn a_matched_stop_token_is_returned_once_and_counted() {
    use pb::stop_match::Match;

    // 128009 and 7 are client stops, and 128009 and 128001 hidden ones.
    let request_with = |mutate: Mutation| {
        let mut request = request();
        request.stop_conditions.stop_token_ids_visible = Some(vec![200012]);
        mutate(&mut request);
        request
    };
    let terminal = |request: &PreprocessedRequest,
                    reason: pb::FinishReason,
                    matched: Match,
                    reported: Option<pb::Usage>| {
        let mut state = ResponseState::new(request, &discovered(AGG));
        state.convert(token(&[11], Some(0))).expect("token");
        state
            .convert(finished(reason, Some(matched), reported))
            .expect("finished")
            .expect("terminal")
    };
    let visible = request_with(|_| {});
    for (reason, finish, reported) in [
        // The hybrid engine counts the token it withholds.
        (
            pb::FinishReason::Stop,
            FinishReason::Stop,
            Some(engine_usage(3, 2, None)),
        ),
        // The LPU-only engine does not.
        (
            pb::FinishReason::Stop,
            FinishReason::Stop,
            Some(engine_usage(3, 1, None)),
        ),
        // A matched stop is withheld whatever the finish reason.
        (pb::FinishReason::Length, FinishReason::Length, None),
    ] {
        let terminal = terminal(&visible, reason, Match::StopTokenId(200012), reported);
        assert_eq!(terminal.token_ids, [200012]);
        assert_eq!(terminal.text, None, "the frontend decodes a kept stop");
        assert_eq!(terminal.finish_reason, Some(finish));
        assert_eq!(terminal.stop_reason, Some(StopReason::Int(200012)));
        let usage = terminal.completion_usage.expect("usage");
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (3, 2, 5)
        );
    }

    let untrimmed = request_with(|r| r.output_options.no_stop_trim = Some(true));
    let retained = request_with(|r| r.output_options.retain_model_stop_token_text = Some(true));
    for (request, matched, sent, text) in [
        // The frontend trims hidden and client stops by default: counted, with
        // their text hidden.
        (&visible, Match::EosTokenId(128001), Some(128001), Some("")),
        (&visible, Match::StopTokenId(7), Some(7), Some("")),
        (&visible, Match::StopText("done".into()), None, None),
        // Keeping stop text needs every stop token as a bare ID; the frontend
        // still trims the client's own under `retain_model_stop_token_text`.
        (&untrimmed, Match::StopTokenId(7), Some(7), None),
        (&retained, Match::EosTokenId(128001), Some(128001), None),
        (&retained, Match::StopTokenId(7), Some(7), None),
    ] {
        let terminal = terminal(request, pb::FinishReason::Stop, matched, None);
        assert_eq!(terminal.token_ids, Vec::from_iter(sent));
        assert_eq!(terminal.text.as_deref(), text);
        assert_eq!(
            terminal.completion_usage.expect("usage").completion_tokens,
            1 + u32::from(sent.is_some())
        );
    }

    // The hybrid engine names no stop when its final batch is empty, and then
    // withholds nothing.
    let terminal = ResponseState::new(&visible, &discovered(AGG))
        .convert(finished(pb::FinishReason::Stop, None, None))
        .expect("finished")
        .expect("terminal");
    assert!(terminal.token_ids.is_empty());
    assert_eq!(terminal.text, None);
    assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
}

/// A decode engine counts the transferred blocks as cache hits; on a decode
/// leg only the prefill worker's count means anything, clamped to the prompt.
#[test]
fn a_decode_leg_reports_the_prefill_cache_hits() {
    let mut request = decode_request();
    let state_with = |cached: Option<u32>, request: &mut PreprocessedRequest| {
        request.prefill_result = Some(prefill_result(wrapped(vllm_params()), cached));
        ResponseState::new(request, &discovered(DECODE))
    };
    let cached = |mut state: ResponseState| {
        state
            .convert(finished(
                pb::FinishReason::Length,
                None,
                Some(engine_usage(3, 2, Some(3))),
            ))
            .unwrap()
            .unwrap()
            .completion_usage
            .unwrap()
            .prompt_tokens_details
            .and_then(|details| details.cached_tokens)
    };
    assert_eq!(cached(state_with(Some(1), &mut request)), Some(1));
    assert_eq!(
        cached(state_with(Some(99), &mut request)),
        Some(3),
        "clamped"
    );
    assert_eq!(
        cached(state_with(None, &mut request)),
        None,
        "never the decode engine's count"
    );
}

#[test]
fn protocol_drift_is_an_error() {
    let drift = |response: pb::GenerateResponse, expect: &str| {
        let error = ResponseState::new(&request(), &discovered(AGG))
            .convert(response)
            .expect_err(expect);
        assert_backend(&error, BackendError::Unknown);
        assert!(error.to_string().contains("invalid lpx-test gRPC response"));
        assert!(error.to_string().contains(expect), "{error}");
    };
    drift(
        pb::GenerateResponse {
            request_id: "r".into(),
            event: None,
            usage: None,
        },
        "no event",
    );
    drift(token(&[1], None), "no output index");
    drift(token(&[1], Some(1)), "output index 1");
    drift(
        pb::GenerateResponse {
            request_id: "r".into(),
            event: Some(pb::generate_response::Event::PrefillReady(
                pb::PrefillReady { kv_session: None },
            )),
            usage: None,
        },
        "prefill_ready",
    );
    drift(
        pb::GenerateResponse {
            request_id: "r".into(),
            event: Some(pb::generate_response::Event::Prompt(pb::PromptOutput {
                tokens: Vec::new(),
            })),
            usage: None,
        },
        "prompt event",
    );
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A failure the engine reports in-band on a request it accepted, mapped by
/// code and retryability: one row per mapping.
#[test]
fn in_band_errors_map_by_code_and_retryability() {
    let error = |code: pb::ErrorCode, retryable: bool, message: &str| {
        ResponseState::new(&request(), &discovered(AGG))
            .convert(pb::GenerateResponse {
                request_id: "r".to_string(),
                event: Some(pb::generate_response::Event::Error(pb::EngineError {
                    code: code as i32,
                    message: message.to_string(),
                    retryable,
                })),
                usage: None,
            })
            .expect_err("an in-band error fails the request")
    };
    for (code, retryable, expected) in [
        // Retryable is migratable whatever the code.
        (
            pb::ErrorCode::InvalidArgument,
            true,
            BackendError::EngineShutdown,
        ),
        (
            pb::ErrorCode::UnsupportedFeature,
            false,
            BackendError::InvalidArgument,
        ),
        // How a decode engine reports a failed KV pull: its message passes through.
        (pb::ErrorCode::Internal, false, BackendError::Unknown),
    ] {
        let error = error(code, retryable, "boom");
        assert_backend(&error, expected);
        assert!(
            error.to_string().contains("lpx-test engine error: boom"),
            "{error}"
        );
    }
}

#[test]
fn json_object_rejects_unsupported_constraints_and_modifiers() {
    let mut engine = discovered(AGG);
    engine.supports_json_object = true;
    let reject = |options, field: &str| {
        let mut request = request();
        request.sampling_options.guided_decoding = Some(options);
        let error = build_generate_request(&request, "test", &engine).expect_err(field);
        assert_backend(&error, BackendError::InvalidArgument);
        assert!(error.message().contains(field), "{error}");
    };
    for backend in ["", "llguidance", "xgrammar"] {
        for json in [None, Some(json!({"type":"object"}))] {
            reject(
                GuidedDecodingOptions {
                    json,
                    backend: Some(backend.into()),
                    ..Default::default()
                },
                "backend",
            );
        }
    }
    reject(
        GuidedDecodingOptions {
            json: Some(json!({"type":"object"})),
            whitespace_pattern: Some(" *".into()),
            ..Default::default()
        },
        "whitespace_pattern",
    );
    reject(
        GuidedDecodingOptions {
            grammar: Some(r#"root ::= "yes""#.into()),
            ebnf_full_assistant: true,
            ..Default::default()
        },
        "ebnf_full_assistant",
    );
    for json in [
        json!({"type":"object","required":["answer"]}),
        json!({"type":"object","properties":{}}),
        json!({"type":"string"}),
        json!(r#"{"type":"object"}"#),
        json!({}),
        json!(true),
    ] {
        reject(
            GuidedDecodingOptions {
                json: Some(json),
                ..Default::default()
            },
            "JSON Schema",
        );
    }
    for json in [None, Some(json!({"type":"object"}))] {
        reject(
            GuidedDecodingOptions {
                choice: Some(vec!["A".into(), "B".into()]),
                json: json.clone(),
                ..Default::default()
            },
            "choice",
        );
        reject(
            GuidedDecodingOptions {
                regex: Some("A+".into()),
                json: json.clone(),
                ..Default::default()
            },
            "regex",
        );
        reject(
            GuidedDecodingOptions {
                grammar: Some(r#"root ::= "A""#.into()),
                json: json.clone(),
                ..Default::default()
            },
            "grammar",
        );
        reject(
            GuidedDecodingOptions {
                structural_tag: Some(json!({"type":"structural_tag"})),
                json,
                ..Default::default()
            },
            "structural_tag",
        );
    }
}
