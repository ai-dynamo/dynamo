// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image dimension fetches on the URL-passthrough path. A separate binary, since
//! the media URL policy is read once per process and unit tests block loopback.

#![cfg(feature = "mm-routing")]

use std::io::Cursor;
use std::sync::Arc;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::{Path, State};
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::get;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_runtime::error::{DynamoError, ErrorType};
use tokio::sync::Notify;

const IMAGE_WIDTH: u32 = 64;
const IMAGE_HEIGHT: u32 = 48;

fn allow_loopback_fetches() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: set once before any preprocessor is built; nothing else in
        // this binary touches the environment concurrently.
        unsafe {
            std::env::set_var("DYN_MM_ALLOW_INTERNAL", "1");
            std::env::set_var("DYN_MM_ALLOW_REMOTE_URLS", "1");
            std::env::set_var("NO_PROXY", "127.0.0.1");
            std::env::set_var("no_proxy", "127.0.0.1");
        }
    });
}

#[derive(Default)]
struct FetchCounters {
    total: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    seventeenth_request: Notify,
}

struct ImageServer {
    port: u16,
    counters: Arc<FetchCounters>,
}

#[derive(Clone)]
struct ServerState {
    counters: Arc<FetchCounters>,
}

async fn serve_image(
    State(state): State<ServerState>,
    Path((_name, index)): Path<(String, u32)>,
) -> impl IntoResponse {
    let counters = &state.counters;
    let total = counters.total.fetch_add(1, Ordering::SeqCst) + 1;
    if total == 17 {
        counters.seventeenth_request.notify_one();
    }
    let now = counters.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    counters.max_in_flight.fetch_max(now, Ordering::SeqCst);
    if index == 0 {
        tokio::time::timeout(
            Duration::from_secs(5),
            counters.seventeenth_request.notified(),
        )
        .await
        .expect("the seventeenth fetch starts while the first is waiting");
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    counters.in_flight.fetch_sub(1, Ordering::SeqCst);

    let mut png = Vec::new();
    image::RgbImage::new(IMAGE_WIDTH + index, IMAGE_HEIGHT + index)
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let len = png.len();
    (
        StatusCode::PARTIAL_CONTENT,
        [
            (header::CONTENT_TYPE, "image/png".to_string()),
            (header::CONTENT_RANGE, format!("bytes 0-{}/{len}", len - 1)),
        ],
        png,
    )
}

async fn start_image_server() -> ImageServer {
    let counters = Arc::new(FetchCounters::default());
    let app = Router::new()
        .route("/img/{name}/{index}", get(serve_image))
        .with_state(ServerState {
            counters: counters.clone(),
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    ImageServer { port, counters }
}

fn preprocessor() -> Arc<OpenAIPreprocessor> {
    allow_loopback_fetches();
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    OpenAIPreprocessor::new(mdc).unwrap()
}

fn request_with_images(urls: &[String]) -> NvCreateChatCompletionRequest {
    let mut content = vec![serde_json::json!({"type": "text", "text": "Describe these images."})];
    content.extend(
        urls.iter()
            .map(|url| serde_json::json!({"type": "image_url", "image_url": {"url": url}})),
    );
    serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": content}]
    }))
    .unwrap()
}

fn image_urls(server: &ImageServer, test: &str, count: usize) -> Vec<String> {
    (0..count)
        .map(|i| format!("http://127.0.0.1:{}/img/{test}/{i}", server.port))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejects_image_count_over_limit_before_fetching_dimensions() {
    let preprocessor = preprocessor();
    let server = start_image_server().await;
    let request = request_with_images(&image_urls(&server, "over-limit", 257));

    let mut builder = PreprocessedRequest::builder();
    let error = preprocessor
        .gather_multi_modal_data(&request, &mut builder, None, &[])
        .await
        .expect_err("a request with more than 256 image URLs is rejected");

    let dynamo_error = error
        .downcast_ref::<DynamoError>()
        .expect("error should preserve the DynamoError type");
    assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
    assert_eq!(server.counters.total.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bounds_concurrent_image_dimension_fetches() {
    let preprocessor = preprocessor();
    let server = start_image_server().await;
    let request = request_with_images(&image_urls(&server, "bounded", 48));

    let mut builder = PreprocessedRequest::builder();
    let entries = tokio::time::timeout(
        Duration::from_secs(10),
        preprocessor.gather_multi_modal_data(&request, &mut builder, None, &[]),
    )
    .await
    .expect("dimension fetching finishes without holding completed slots")
    .expect("a request under the image limit succeeds");

    assert_eq!(entries.len(), 48);
    for (index, entry) in entries.iter().enumerate() {
        let index = index as u32;
        assert_eq!(
            (entry.width, entry.height),
            (IMAGE_WIDTH + index, IMAGE_HEIGHT + index),
        );
    }
    assert_eq!(server.counters.total.load(Ordering::SeqCst), 48);
    let max_in_flight = server.counters.max_in_flight.load(Ordering::SeqCst);
    assert!(
        (1..=16).contains(&max_in_flight),
        "max in-flight dimension fetches was {max_in_flight}"
    );
}
