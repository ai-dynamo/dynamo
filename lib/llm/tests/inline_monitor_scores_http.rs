// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::SeqCst},
    },
    time::Duration,
};

use anyhow::{Error, Result};
use axum::{
    Json, Router,
    extract::{Query, State},
    routing::get,
};
use dynamo_llm::{
    http::service::service_v2::HttpService,
    model_card::ModelDeploymentCard,
    protocols::{
        Annotated,
        codec::create_message_stream,
        common::metrics::LLMMetricAnnotation,
        openai::{
            DeltaGeneratorExt,
            chat_completions::{
                NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
            },
            completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
        },
    },
};
use dynamo_runtime::{
    CancellationToken,
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
    },
};
use futures::StreamExt;
use serde_json::{Value, json};

#[path = "common/ports.rs"]
mod ports;

#[derive(Clone, Copy, Default, PartialEq)]
enum Scorer {
    #[default]
    Ready,
    Stalled,
    MissingHandle,
}

#[derive(Default)]
struct MonitorFixture {
    finished: Arc<AtomicBool>,
    queried: AtomicBool,
    early: AtomicBool,
    scorer: Mutex<Scorer>,
    expected_ttft: Mutex<Option<(String, u64)>>,
    observed_arrival: AtomicBool,
}

// Exercise the actual postprocessor projection on both public protocols. A handle arrives once,
// and two distinct positions share a token ID in the same chunk.
macro_rules! generate {
    ($request:ty, $response:ty, $project:expr) => {
        #[async_trait]
        impl AsyncEngine<SingleIn<$request>, ManyOut<Annotated<$response>>, Error> for MonitorFixture {
            async fn generate(&self, request: SingleIn<$request>) -> Result<ManyOut<Annotated<$response>>> {
                let (request, ctx) = request.transfer(());
                let ctx = ctx.context();
                let rid = ctx.id().to_string();
                let mut generator = request.response_generator(rid.clone());
                generator.update_isl(1);
                let handle = (*self.scorer.lock().unwrap() != Scorer::MissingHandle)
                    .then(|| json!({"monitor_scores_handle":{"owner":"decode","rid":rid}}));
                let first = serde_json::from_value(json!({
                    "token_ids": [7,7], "tokens": ["ha","ha"], "text":"haha", "index":0,
                    "engine_data":handle
                }))?;
                let last = serde_json::from_value(json!({
                    "token_ids": [9], "tokens": ["!"], "text":"!", "index":0, "finish_reason":"stop"
                }))?;
                let finished = self.finished.clone();
                finished.store(false, SeqCst);
                let chunks = async_stream::stream! {
                    let mut first_frame = LLMMetricAnnotation { input_tokens: 1, output_tokens: 2, chunk_tokens: 2, ..Default::default() }.to_annotation().unwrap();
                    first_frame.data = Some(($project)(generator.choice_from_postprocessor(first).unwrap(), true));
                    yield first_frame;
                    finished.store(true, SeqCst);
                    let mut last_frame = LLMMetricAnnotation { input_tokens: 1, output_tokens: 3, chunk_tokens: 1, decode_worker_id: Some(42), decode_dp_rank: Some(0), ..Default::default() }.to_annotation().unwrap();
                    last_frame.data = Some(($project)(generator.choice_from_postprocessor(last).unwrap(), false));
                    yield last_frame;
                };
                Ok(ResponseStream::new(Box::pin(chunks),ctx))
            }
        }
    }
}
// Tool-call arguments span the same two generated chunks that form plain text on /completions.
fn tool_delta(
    mut response: NvCreateChatCompletionStreamResponse,
    first: bool,
) -> NvCreateChatCompletionStreamResponse {
    let choice = &mut response.inner.choices[0];
    choice.delta.content = None;
    choice.delta.tool_calls = Some(serde_json::from_value(if first {
        json!([{"index":0,"id":"call-1","type":"function","function":{"name":"ping","arguments":"{"}}])
    } else { json!([{"index":0,"function":{"arguments":"}"}}]) }).unwrap());
    response
}

generate!(
    NvCreateChatCompletionRequest,
    NvCreateChatCompletionStreamResponse,
    tool_delta
);
generate!(
    NvCreateCompletionRequest,
    NvCreateCompletionResponse,
    |data, _| data
);

fn worker_itl() -> f64 {
    dynamo_http_server::metrics::WORKER_LAST_INTER_TOKEN_LATENCY_GAUGE
        .with_label_values(&["42", "0", "decode"])
        .get()
}

async fn generation_metrics(url: &str) -> (u64, f64, u64) {
    let metrics = reqwest::get(url).await.unwrap().text().await.unwrap();
    let sample = |metric: &str| {
        let prefix = format!("dynamo_frontend_{metric}{{model=\"test\"}} ");
        metrics
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or("0")
    };
    (
        sample("time_to_first_token_seconds_count").parse().unwrap(),
        sample("inter_token_latency_seconds_sum").parse().unwrap(),
        sample("inter_token_latency_seconds_count").parse().unwrap(),
    )
}

async fn page(
    State(fixture): State<Arc<MonitorFixture>>,
    Query(q): Query<HashMap<String, String>>,
) -> Json<Value> {
    let sample = fixture.expected_ttft.lock().unwrap().take();
    if let Some((url, expected)) = sample {
        fixture.observed_arrival.store(
            generation_metrics(&url).await.0 == expected && worker_itl() >= 0.0,
            SeqCst,
        );
    }
    fixture.queried.store(true, SeqCst);
    fixture
        .early
        .fetch_or(!fixture.finished.load(SeqCst), SeqCst);
    assert_eq!(q["scope"], "output");
    if *fixture.scorer.lock().unwrap() == Scorer::Stalled {
        std::future::pending::<()>().await;
    }
    let offset = match &q["since"][..] {
        "0" => 0,
        cursor => cursor
            .strip_prefix("fixture:")
            .unwrap()
            .parse::<usize>()
            .unwrap(),
    };
    let done = fixture.finished.load(SeqCst);
    let available = if done { 3 } else { 2 };
    let end = (offset + q["limit"].parse::<usize>().unwrap()).min(available);
    let monitor = |scores: Value, valid: [bool; 3]| {
        json!({
            "outputs":[{"name":"score","score_type":"logit"}], "scores":&scores.as_array().unwrap()[offset..end], "valid":&valid[offset..end]
        })
    };
    Json(json!({
        "rid":q["rid"], "scorer_instance_id":"scorer1", "offset":offset, "cursor":format!("fixture:{end}"),
        "output_length":done.then_some(3), "complete":done,"has_more":end<available,"status":if done {"completed"} else {"running"},
        "monitors":{
            "cyber":monitor(json!([[0.125],[0.25],[0.375]]), [true,true,true]),
            "second":monitor(json!([[1.0],null,[3.0]]), [true,false,true])
        }
    }))
}

#[tokio::test]
async fn aligns_inline_scores_on_chat_and_text_http_routes() -> Result<()> {
    let fixture = Arc::new(MonitorFixture::default());
    let (scorer_listener, scorer_port) = ports::bind_random_port().await;
    let router = Router::new()
        .route("/v1/monitor_scores", get(page))
        .with_state(fixture.clone());
    let scorer = tokio::spawn(axum::serve(scorer_listener, router).into_future());
    let origins = json!({"decode": format!("http://127.0.0.1:{scorer_port}")}).to_string();
    let (listener, port) = ports::bind_random_port().await;
    let service = temp_env::with_vars(
        [
            ("DYN_MONITOR_SCORES_ENDPOINTS", Some(origins.as_str())),
            ("DYN_MONITOR_SCORES_WAIT_MS", Some("150")),
        ],
        || {
            HttpService::builder()
                .port(port)
                .enable_chat_endpoints(true)
                .enable_cmpl_endpoints(true)
                .build()
        },
    )?;
    let card = ModelDeploymentCard::with_name_only("test");
    let manager = service.model_manager();
    manager.add_chat_completions_model("test", card.mdcsum(), fixture.clone())?;
    manager.add_completions_model("test", card.mdcsum(), fixture.clone())?;
    let cancel = CancellationToken::new();
    let serve = service.spawn_with_listener(cancel.clone(), listener).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    for extra in [
        json!({"prompt":["a","b"]}),
        json!({"prompt":"a","n":2}),
        json!({"prompt":"a","best_of":2}),
    ] {
        let mut body = extra;
        body["model"] = json!("test");
        body["nvext"] = json!({"extra_fields":["activation_scores"]});
        let result = client
            .post(format!("http://127.0.0.1:{port}/v1/completions"))
            .json(&body)
            .send()
            .await?;
        assert_eq!(result.status(), reqwest::StatusCode::BAD_REQUEST);
        assert!(result.text().await?.contains("single prompt"));
    }
    let expected_rows = json!([{"cyber":[0.125], "second":[1.0]},{"cyber":[0.25],"second":null},{"cyber":[0.375],"second":[3.0]}]);
    for (route, request) in [
        (
            "chat/completions",
            json!({"messages":[{"role":"user","content":"hi"}], "tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}]}),
        ),
        ("completions", json!({"prompt":"hi"})),
    ] {
        *fixture.scorer.lock().unwrap() = Scorer::MissingHandle;
        for streaming in [false, true] {
            let mut legacy = request.clone();
            legacy["model"] = json!("test");
            legacy["stream"] = json!(streaming);
            legacy["nvext"] = json!({"extra_fields":["monitor_scores_handle"]});
            let result = client
                .post(format!("http://127.0.0.1:{port}/v1/{route}"))
                .json(&legacy)
                .send()
                .await?;
            if !streaming {
                assert_eq!(result.status(), reqwest::StatusCode::BAD_REQUEST);
            }
            let raw = result.text().await?;
            assert!(
                raw.contains("did not return the requested monitor_scores_handle"),
                "{raw}"
            );
        }
        for (stream, fields, scorer_state) in [
            (false, vec!["activation_scores"], Scorer::Ready),
            (true, vec!["activation_scores"], Scorer::Ready),
            (
                false,
                vec!["activation_scores", "monitor_scores_handle"],
                Scorer::Ready,
            ),
            (
                true,
                vec!["activation_scores", "monitor_scores_handle"],
                Scorer::Ready,
            ),
            (true, vec![], Scorer::Ready),
            (true, vec!["activation_scores"], Scorer::Stalled),
            (false, vec!["activation_scores"], Scorer::Stalled),
            (true, vec!["activation_scores"], Scorer::MissingHandle),
        ] {
            let mut body = request.clone();
            body["model"] = json!("test");
            body["stream"] = json!(stream);
            if !fields.is_empty() {
                body["nvext"] = json!({"extra_fields":fields});
            }
            *fixture.scorer.lock().unwrap() = scorer_state;
            fixture.early.store(false, SeqCst);
            fixture.queried.store(false, SeqCst);
            // Sample the generation histogram inside the scorer, before it can
            // return the first row or the frontend can release the scored chunk.
            let check_arrival = stream
                && scorer_state != Scorer::MissingHandle
                && fields.contains(&"activation_scores");
            let metrics_url = format!("http://127.0.0.1:{port}/metrics");
            let mut before_itl = (0.0, 0);
            if check_arrival {
                dynamo_http_server::metrics::WORKER_LAST_INTER_TOKEN_LATENCY_GAUGE
                    .with_label_values(&["42", "0", "decode"])
                    .set(-1.0);
                let (last, sum, count) = generation_metrics(&metrics_url).await;
                before_itl = (sum, count);
                *fixture.expected_ttft.lock().unwrap() = Some((metrics_url.clone(), last + 1));
                fixture.observed_arrival.store(false, SeqCst);
            }
            let raw = client
                .post(format!("http://127.0.0.1:{port}/v1/{route}"))
                .json(&body)
                .send()
                .await?
                .error_for_status()?
                .text()
                .await?;
            if check_arrival {
                assert!(
                    fixture.observed_arrival.load(SeqCst),
                    "{route} failed to observe both token arrivals before the first score response"
                );
                let (_, sum, count) = generation_metrics(&metrics_url).await;
                assert_eq!(count, before_itl.1 + 1);
                // The one new interval was already published to the worker gauge
                // before the scorer could respond. The histogram must use it too.
                assert!((sum - before_itl.0 - worker_itl()).abs() < 1e-9);
            }
            let frames: Vec<Value> = if stream {
                assert!(raw.trim_end().ends_with("data: [DONE]"), "{raw}");
                create_message_stream(&raw)
                    .filter_map(|event| async move {
                        let data = event.unwrap().data.unwrap();
                        (data != "[DONE]").then(|| serde_json::from_str(&data).unwrap())
                    })
                    .collect()
                    .await
            } else {
                vec![serde_json::from_str(&raw).unwrap()]
            };
            let mut received_handle = false;
            let mut rendered = String::new();
            let mut position = 0;
            let expected = if scorer_state != Scorer::Ready {
                json!([null, null, null])
            } else {
                expected_rows.clone()
            };
            for frame in &frames {
                assert!(frame.get("error").is_none(), "{frame}");
                let nv = &frame["nvext"];
                received_handle |= nv["monitor_scores_handle"]["owner"] == "decode";
                let choice = &frame["choices"][0];
                let text = choice["text"].as_str().or_else(|| {
                    let message = &choice[if stream { "delta" } else { "message" }];
                    message["tool_calls"][0]["function"]["arguments"].as_str()
                });
                rendered.push_str(text.unwrap_or_default());
                if let Some(tokens) = nv["completion_token_ids"].as_array() {
                    let end = position + tokens.len();
                    assert_eq!(tokens, &[7, 7, 9][position..end], "{frame}");
                    assert_eq!(
                        nv["activation_scores"],
                        json!(&expected.as_array().unwrap()[position..end]),
                        "{frame}"
                    );
                    position = end;
                } else {
                    assert!(nv.get("activation_scores").is_none(), "{frame}");
                }
            }
            assert_eq!(
                rendered,
                if route == "completions" {
                    "haha!"
                } else {
                    "{}"
                }
            );
            assert_eq!(received_handle, fields.contains(&"monitor_scores_handle"));
            assert_eq!(position, if fields.is_empty() { 0 } else { 3 });
            assert_eq!(
                fixture.queried.load(SeqCst),
                !fields.is_empty() && scorer_state != Scorer::MissingHandle
            );
            assert!(
                stream || !fixture.early.load(SeqCst),
                "unary fetched before generation finished"
            );
        }
    }
    cancel.cancel();
    serve.await??;
    scorer.abort();
    Ok(())
}
