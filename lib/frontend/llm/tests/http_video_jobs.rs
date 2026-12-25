// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/videos` jobs (`DYN_VIDEO_JOBS`) through the HTTP service. The store reads its
//! configuration once per process, so the tests in this binary share the one `configure` sets,
//! and one store: each test uses its own job ids.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Once};
use std::time::Duration;

use anyhow::Error;
use async_stream::stream;
use base64::Engine as _;
use dynamo_frontend_protocols::{
    Annotated,
    openai::{
        MediaDelivery,
        videos::{NvCreateVideoRequest, NvVideosResponse, VideoData},
    },
    worker::video_job::{VIDEO_JOB_ANNOTATION, VideoJobEvent},
};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_model_card::{endpoint_type::EndpointType, model_card::ModelDeploymentCard};
use dynamo_runtime::{
    CancellationToken,
    error::{DynamoError, ErrorType as DynamoErrorType},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
    },
};
use reqwest::StatusCode;
use serde_json::{Value, json};
use tokio::sync::Notify;

#[path = "common/ports.rs"]
mod ports;
use ports::bind_random_port;

const CLIP: &[u8] = b"\x00\x00\x00\x18ftypmp42 not really a video";
const WAIT: Duration = Duration::from_secs(10);

/// The hand-off directory `DYN_VIDEO_JOBS_FILE_ROOT` names. Never dropped.
static FILE_ROOT: LazyLock<tempfile::TempDir> = LazyLock::new(|| tempfile::tempdir().unwrap());

fn configure() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        std::env::set_var("DYN_VIDEO_JOBS", "1");
        std::env::set_var("DYN_VIDEO_STATUS_WAIT_MS", "10000");
        std::env::set_var("DYN_VIDEO_JOBS_FILE_ROOT", FILE_ROOT.path());
    });
}

fn job_object(id: &str, status: &str, data: Vec<VideoData>) -> Annotated<NvVideosResponse> {
    let mut response = NvVideosResponse::empty();
    response.id = id.to_string();
    response.status = status.to_string();
    response.data = data;
    Annotated::from_data(response)
}

fn clip(url: Option<String>, b64_json: Option<String>) -> VideoData {
    VideoData {
        output_format: "mp4".to_string(),
        url,
        b64_json,
        fps: None,
        audio_sample_rate: None,
    }
}

/// A worker that sends the clip once released, named by the request id as workers name it: as
/// a hand-off file when the frontend asks for `url`, as base64 otherwise (or always, with
/// `always_b64`). A failing one sends an error instead. A cancelled one ends its stream without
/// a video, and notes whether it was killed rather than stopped.
struct JobEngine {
    name: &'static str,
    always_b64: bool,
    fail: bool,
    release: Arc<Notify>,
    cancelled: Arc<Notify>,
    killed: Arc<AtomicBool>,
}

impl JobEngine {
    fn new(name: &'static str, always_b64: bool) -> Self {
        Self {
            name,
            always_b64,
            fail: false,
            release: Arc::new(Notify::new()),
            cancelled: Arc::new(Notify::new()),
            killed: Arc::new(AtomicBool::new(false)),
        }
    }

    fn failing(name: &'static str) -> Self {
        Self {
            fail: true,
            ..Self::new(name, true)
        }
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateVideoRequest>, ManyOut<Annotated<NvVideosResponse>>, Error>
    for JobEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateVideoRequest>,
    ) -> Result<ManyOut<Annotated<NvVideosResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let response_ctx = ctx.clone();
        let id = ctx.id().to_string();
        let (name, fail) = (self.name, self.fail);
        let to_file = !self.always_b64 && request.response_format == Some(MediaDelivery::Url);
        let (release, cancelled, killed) = (
            self.release.clone(),
            self.cancelled.clone(),
            self.killed.clone(),
        );
        let stream = stream! {
            tokio::select! {
                _ = release.notified() => {}
                _ = ctx.stopped() => {
                    killed.store(ctx.is_killed(), Ordering::SeqCst);
                    cancelled.notify_one();
                    return;
                }
            }
            if fail {
                yield error_item("the engine lost its GPU");
                return;
            }
            let data = if to_file {
                let path = FILE_ROOT.path().join(format!("{name}.mp4"));
                std::fs::write(&path, CLIP).unwrap();
                clip(Some(format!("file://{}", path.display())), None)
            } else {
                clip(None, Some(base64::engine::general_purpose::STANDARD.encode(CLIP)))
            };
            yield job_object(&id, "completed", vec![data]);
        };
        Ok(ResponseStream::new(Box::pin(stream), response_ctx))
    }
}

fn error_item(message: &str) -> Annotated<NvVideosResponse> {
    let error = DynamoError::builder()
        .error_type(DynamoErrorType::InvalidArgument)
        .message(message)
        .public_message(message)
        .build();
    Annotated {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(error),
    }
}

/// A worker that rejects the request at once, or with `empty` ends its stream without a video.
struct FastEngine {
    empty: bool,
}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateVideoRequest>, ManyOut<Annotated<NvVideosResponse>>, Error>
    for FastEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateVideoRequest>,
    ) -> Result<ManyOut<Annotated<NvVideosResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let empty = self.empty;
        let stream = stream! {
            if !empty {
                yield error_item("num_frames must be at most 241");
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context.context()))
    }
}

/// A worker that reports its jobs, named `id` as its engine names them: the report as soon as
/// the job is accepted, a progress report once `progress` is notified, and the clip (base64)
/// once `release` is.
struct ReportingEngine {
    id: &'static str,
    asked: Arc<AtomicBool>,
    progress: Arc<Notify>,
    release: Arc<Notify>,
}

impl ReportingEngine {
    fn new(id: &'static str) -> Self {
        Self {
            id,
            asked: Arc::new(AtomicBool::new(false)),
            progress: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        }
    }
}

fn report(id: &str, status: &str, progress: i32) -> Annotated<NvVideosResponse> {
    let event = VideoJobEvent {
        id: id.to_string(),
        status: status.to_string(),
        progress,
    };
    Annotated::from_annotation(VIDEO_JOB_ANNOTATION, &event).unwrap()
}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateVideoRequest>, ManyOut<Annotated<NvVideosResponse>>, Error>
    for ReportingEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateVideoRequest>,
    ) -> Result<ManyOut<Annotated<NvVideosResponse>>, Error> {
        let (request, context) = request.transfer(());
        let asked = request
            .nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.as_ref())
            .is_some_and(|names| names.iter().any(|name| name == VIDEO_JOB_ANNOTATION));
        self.asked.store(asked, Ordering::SeqCst);
        let id = self.id;
        let (progress, release) = (self.progress.clone(), self.release.clone());
        let stream = stream! {
            yield report(id, "queued", 0);
            progress.notified().await;
            yield report(id, "in_progress", 60);
            release.notified().await;
            let data = clip(None, Some(base64::engine::general_purpose::STANDARD.encode(CLIP)));
            yield job_object(id, "completed", vec![data]);
        };
        Ok(ResponseStream::new(Box::pin(stream), context.context()))
    }
}

struct Service {
    port: u16,
    token: CancellationToken,
    task: tokio::task::JoinHandle<anyhow::Result<()>>,
    client: reqwest::Client,
}

impl Service {
    async fn start<E>(engine: Arc<E>) -> Self
    where
        E: AsyncEngine<SingleIn<NvCreateVideoRequest>, ManyOut<Annotated<NvVideosResponse>>, Error>
            + Send
            + Sync
            + 'static,
    {
        configure();
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder().port(port).build().unwrap();
        service
            .enable_model_endpoint(EndpointType::Videos, true)
            .unwrap();
        let card = ModelDeploymentCard::with_name_only("video-model");
        service
            .state_clone()
            .manager()
            .add_videos_model("video-model", card.mdcsum(), engine)
            .unwrap();
        let token = CancellationToken::new();
        let task = service.spawn_with_listener(token.clone(), listener).await;
        let client = reqwest::Client::new();
        let health = format!("http://localhost:{port}/health");
        tokio::time::timeout(WAIT, async {
            while client.get(&health).send().await.is_err() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("service did not start");
        Self {
            port,
            token,
            task,
            client,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://localhost:{}{path}", self.port)
    }

    async fn post(&self, path: &str) -> (StatusCode, Value) {
        let response = self
            .client
            .post(self.url(path))
            .json(&json!({"model": "video-model", "prompt": "a cat"}))
            .send()
            .await
            .unwrap();
        (response.status(), response.json().await.unwrap())
    }

    async fn get(&self, path: &str) -> reqwest::Response {
        self.client.get(self.url(path)).send().await.unwrap()
    }

    /// The job as the list route shows it, which answers at once even while a status read of
    /// an unfinished job is held.
    async fn listed(&self, job_id: &str) -> Option<Value> {
        let list: Value = self.get("/v1/videos").await.json().await.unwrap();
        list["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|job| job["id"] == job_id)
            .cloned()
    }

    async fn stop(self) {
        self.token.cancel();
        self.task.await.unwrap().unwrap();
    }
}

#[tokio::test]
async fn a_job_is_queued_then_read_downloaded_listed_and_deleted() {
    for (name, always_b64) in [("video_file", false), ("video_b64", true)] {
        let engine = Arc::new(JobEngine::new(name, always_b64));
        let service = Service::start(engine.clone()).await;

        // The worker has not answered within the accept window: the job is queued.
        let (status, job) = service.post("/v1/videos").await;
        assert_eq!(status, StatusCode::OK, "{job}");
        assert_eq!(job["status"], "queued");
        let job_id = job["id"].as_str().unwrap().to_string();
        assert!(!job_id.is_empty(), "{job}");

        // A status read of the running job is held, and answers when the job ends.
        let mut held = tokio::spawn({
            let request = service
                .client
                .get(service.url(&format!("/v1/videos/{job_id}")));
            async move { request.send().await.unwrap().json::<Value>().await.unwrap() }
        });
        let early = tokio::time::timeout(Duration::from_millis(200), &mut held).await;
        assert!(
            early.is_err(),
            "the status read must wait for the job: {early:?}"
        );
        engine.release.notify_one();
        let done = tokio::time::timeout(WAIT, held).await.unwrap().unwrap();
        assert_eq!(done["status"], "completed", "{done}");
        assert_eq!(done["id"], job_id.as_str());
        assert!(
            done["data"][0]["b64_json"].is_null(),
            "no inline media: {done}"
        );

        let content = service.get(&format!("/v1/videos/{job_id}/content")).await;
        assert_eq!(content.status(), StatusCode::OK);
        assert_eq!(content.headers()["content-type"], "video/mp4");
        assert_eq!(content.bytes().await.unwrap().as_ref(), CLIP);
        let hand_off = FILE_ROOT.path().join(format!("{name}.mp4"));
        assert_eq!(hand_off.exists(), !always_b64);

        let list: Value = service.get("/v1/videos").await.json().await.unwrap();
        assert_eq!(list["object"], "list");
        let listed = list["data"].as_array().unwrap();
        assert!(
            listed.iter().any(|job| job["id"] == job_id.as_str()),
            "{list}"
        );

        let deleted: Value = service
            .client
            .delete(service.url(&format!("/v1/videos/{job_id}")))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(deleted["deleted"], true);
        // The file goes once the job and the finished download release it.
        tokio::time::timeout(WAIT, async {
            while hand_off.exists() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the hand-off file must go with the job");
        let gone = service.get(&format!("/v1/videos/{job_id}")).await;
        assert_eq!(gone.status(), StatusCode::NOT_FOUND);
        service.stop().await;
    }
}

#[tokio::test]
async fn a_clip_made_at_once_completes_the_post() {
    let engine = Arc::new(JobEngine::new("video_at_once", false));
    engine.release.notify_one();
    let service = Service::start(engine).await;
    let (status, job) = service.post("/v1/videos").await;
    assert_eq!(status, StatusCode::OK, "{job}");
    assert_eq!(job["status"], "completed");
    assert!(job["data"][0]["url"].is_null(), "no hand-off path: {job}");
    let job_id = job["id"].as_str().unwrap();
    let content = service.get(&format!("/v1/videos/{job_id}/content")).await;
    assert_eq!(content.status(), StatusCode::OK);
    assert_eq!(content.bytes().await.unwrap().as_ref(), CLIP);
    service.stop().await;
}

#[tokio::test]
async fn a_job_the_worker_fails_later_is_failed() {
    let engine = Arc::new(JobEngine::failing("video_failing"));
    let service = Service::start(engine.clone()).await;
    let (_, job) = service.post("/v1/videos").await;
    assert_eq!(job["status"], "queued");
    engine.release.notify_one();
    let job_id = job["id"].as_str().unwrap();
    let failed: Value = service
        .get(&format!("/v1/videos/{job_id}"))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(failed["status"], "failed", "{failed}");
    assert!(
        failed["error"]
            .as_str()
            .is_some_and(|e| e.contains("the engine lost its GPU")),
        "{failed}"
    );
    let content = service.get(&format!("/v1/videos/{job_id}/content")).await;
    assert_ne!(content.status(), StatusCode::OK);
    service.stop().await;
}

/// The `dynamo_frontend_requests_total` samples of this service's video requests.
async fn video_request_counts(service: &Service) -> Vec<String> {
    let metrics = service.get("/metrics").await.text().await.unwrap();
    metrics
        .lines()
        .filter(|line| {
            line.starts_with("dynamo_frontend_requests_total{")
                && line.contains(r#"endpoint="videos""#)
        })
        .map(str::to_string)
        .collect()
}

#[tokio::test]
async fn deleting_a_running_job_stops_its_request_and_counts_it_cancelled() {
    let engine = Arc::new(JobEngine::new("video_running", false));
    let service = Service::start(engine.clone()).await;
    let (_, job) = service.post("/v1/videos").await;
    assert_eq!(job["status"], "queued");
    let job_id = job["id"].as_str().unwrap();

    let deleted = service
        .client
        .delete(service.url(&format!("/v1/videos/{job_id}")))
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::OK);
    tokio::time::timeout(WAIT, engine.cancelled.notified())
        .await
        .expect("the worker must see its request cancelled");
    // Stopped, not killed: the worker ends the stream itself, so its runtime does not report
    // the stream's end as lost.
    assert!(
        !engine.killed.load(Ordering::SeqCst),
        "the request was killed"
    );
    let gone = service.get(&format!("/v1/videos/{job_id}")).await;
    assert_eq!(gone.status(), StatusCode::NOT_FOUND);

    // The request ends as the client's cancellation, not as an internal error.
    let counts = tokio::time::timeout(WAIT, async {
        loop {
            let counts = video_request_counts(&service).await;
            if !counts.is_empty() {
                return counts;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the job's request must be counted");
    assert!(
        counts.len() == 1 && counts[0].contains(r#"error_type="cancelled""#),
        "{counts:?}"
    );
    service.stop().await;
}

#[tokio::test]
async fn the_sync_route_answers_with_the_clip_and_keeps_no_job() {
    let engine = Arc::new(JobEngine::new("video_sync", true));
    engine.release.notify_one();
    let service = Service::start(engine).await;
    let (status, response) = service.post("/v1/videos/sync").await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["status"], "completed");
    let b64 = response["data"][0]["b64_json"].as_str().unwrap();
    assert_eq!(
        base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap(),
        CLIP
    );
    let id = response["id"].as_str().unwrap();
    let job = service.get(&format!("/v1/videos/{id}")).await;
    assert_eq!(job.status(), StatusCode::NOT_FOUND);
    service.stop().await;
}

#[tokio::test]
async fn a_request_the_worker_rejects_fails_the_post() {
    let service = Service::start(Arc::new(FastEngine { empty: false })).await;
    let (status, error) = service.post("/v1/videos").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(
        error.to_string().contains("num_frames must be at most 241"),
        "{error}"
    );
    service.stop().await;
}

#[tokio::test]
async fn a_stream_without_a_video_fails_the_post() {
    let service = Service::start(Arc::new(FastEngine { empty: true })).await;
    let (status, error) = service.post("/v1/videos").await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{error}");
    assert!(error.to_string().contains("without a video"), "{error}");
    service.stop().await;
}

#[tokio::test]
async fn a_job_the_worker_reports_is_named_by_the_worker_and_shows_its_progress() {
    let engine = Arc::new(ReportingEngine::new("0b7f3c1e-8d2a-4c1b-9f3e-2a7d5e6f8a9b"));
    let service = Service::start(engine.clone()).await;

    // The POST answers with the worker's job id as soon as the worker reports the job.
    let (status, job) = service.post("/v1/videos").await;
    assert_eq!(status, StatusCode::OK, "{job}");
    assert!(
        engine.asked.load(Ordering::SeqCst),
        "the frontend asks for reports"
    );
    assert_eq!(job["id"], engine.id);
    assert_eq!(job["status"], "queued");
    assert_eq!(job["model"], "video-model");

    // A later report updates the stored job.
    engine.progress.notify_one();
    let running = tokio::time::timeout(WAIT, async {
        loop {
            if let Some(job) = service.listed(engine.id).await
                && job["status"] == "in_progress"
            {
                return job;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the progress report must reach the stored job");
    assert_eq!(running["progress"], 60);

    engine.release.notify_one();
    let done: Value = service
        .get(&format!("/v1/videos/{}", engine.id))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["id"], engine.id);
    assert_eq!(done["progress"], 100);
    let content = service
        .get(&format!("/v1/videos/{}/content", engine.id))
        .await;
    assert_eq!(content.status(), StatusCode::OK);
    assert_eq!(content.bytes().await.unwrap().as_ref(), CLIP);
    service.stop().await;
}

#[tokio::test]
async fn a_worker_id_that_is_unusable_or_taken_leaves_the_request_id() {
    for id in ["video/../evil", "video_twice"] {
        let engine = Arc::new(ReportingEngine::new(id));
        let service = Service::start(engine.clone()).await;
        let (_, first) = service.post("/v1/videos").await;
        let (_, second) = service.post("/v1/videos").await;
        let ids = [
            first["id"].as_str().unwrap(),
            second["id"].as_str().unwrap(),
        ];
        assert_ne!(ids[0], ids[1], "{first} {second}");
        let named_by_worker = ids.iter().filter(|job_id| **job_id == id).count();
        assert_eq!(named_by_worker, usize::from(id == "video_twice"), "{ids:?}");
        for job_id in ids {
            assert_eq!(service.listed(job_id).await.unwrap()["status"], "queued");
        }
        service.stop().await;
    }
}
