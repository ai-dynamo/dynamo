// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine for SGLang's diffusion HTTP server (`sglang serve --model-type diffusion`), which
//! serves OpenAI's asynchronous video job API (`/v1/videos`) and no gRPC.
//!
//! [`SglangVideoEngine`] is a [`RawEngine`]: it posts the client's request to `/v1/videos`,
//! follows the job SGLang accepted with status reads, and yields the terminal status with the
//! clip's path (or its bytes), as the in-process video worker does. A frontend that keeps video
//! jobs asks for [`VIDEO_JOB_ANNOTATION`] reports: the engine then names the job with SGLang's
//! id as soon as SGLang accepts it, and reports its progress. Hosted by the SGLang sidecar
//! (`--video`) it serves the request plane; hosted by a `--direct` frontend
//! (`--direct-backend sglang-video`) it runs in the frontend itself.
//!
//! SGLang keeps its jobs in memory and pushes nothing, so the engine learns that a job ended by
//! reading its status. On Linux it times those reads by the job's output file (inotify): SGLang's
//! encoder closes the clip, then SGLang finishes the job some milliseconds later, after its
//! output hooks, some of which read the clip back. The engine reads the status about when that
//! happens, from the delay it saw on the jobs before, and not while the clip is open; while the
//! job denoises it reads the status only for progress. Those reads after the close are timed by
//! a kernel timer (timerfd): tokio's timer rounds a sleep up to its millisecond tick and parks
//! for whole milliseconds, which put them 1-2 ms late.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use dynamo_backend_common::error::{
    backend_error, cannot_connect, invalid_argument, stream_incomplete,
};
use dynamo_backend_common::transport::{HttpEndpoint, startup_deadline};
use dynamo_backend_common::{
    AsyncEngineContext, BackendError, DisaggregationMode, DynamoError, EngineConfig,
    GenerateContext, ModelInput, RawEngine, WorkerConfig, raw_annotation,
};
use dynamo_frontend_protocols::worker::video_job::{VIDEO_JOB_ANNOTATION, VideoJobEvent};
use futures::stream::BoxStream;
use reqwest::StatusCode;
use serde_json::{Map, Value, json};
use tokio::time::Instant;

use crate::native_http::NativeHttp;

/// The request fields the frontend models and SGLang takes as they are.
const TYPED_FIELDS: [&str; 5] = [
    "seconds",
    "size",
    "input_reference",
    "user",
    "output_format",
];
const TERMINAL: [&str; 7] = [
    "completed",
    "succeeded",
    "success",
    "failed",
    "cancelled",
    "canceled",
    "deleted",
];
const SUCCEEDED: [&str; 3] = ["completed", "succeeded", "success"];
const METRIC_FIELDS: [&str; 2] = ["inference_time_s", "peak_memory_mb"];

/// Jobs whose delays the read timing learns from.
const LEARNED_JOBS: usize = 16;
/// Read this much before the earliest a job has ended after its clip was written, and after a
/// reader closed it. Arbitrary; SGLang's finish varies by about 1-3 ms run to run.
const WRITE_GUARD: Duration = Duration::from_millis(2);
const READ_GUARD: Duration = Duration::from_micros(500);
/// How far a status read aimed at a job's end, after its clip's reader closed the clip, moves
/// the aim later when it finds the job still running; a read that finds it ended moves the aim
/// earlier by the share of this step that makes [`VideoTiming::aim_miss_pct`] percent of the aimed
/// reads miss.
const AIM_STEP: Duration = Duration::from_micros(200);
/// Longest a reader of the clip holds the status reads back: a reader that keeps it open, such as
/// a viewer, must not stall the job.
const READER_HOLD: Duration = Duration::from_millis(100);
/// Longest the status reads wait for the reader that every recent job's clip had before its job
/// ended, when this job's does not come (SGLang's check of the output may fail before it opens
/// the clip). Arbitrary, like `READER_HOLD`.
const READER_WAIT: Duration = Duration::from_millis(100);
/// SGLang's keep-alive (uvicorn) closes idle connections after 5 s.
const POOL_IDLE: Duration = Duration::from_secs(2);
const DELETE_TIMEOUT: Duration = Duration::from_secs(10);

/// When the engine reads a job's status. A frontend that hosts the engine passes it no
/// parameters, so every field also has an environment variable ([`VideoTiming::from_env`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoTiming {
    /// First read after SGLang accepted the job (`DYN_SGLANG_VIDEO_FIRST_POLL_MS`).
    pub first_poll: Duration,
    /// Reads while the job runs, for its progress (`DYN_SGLANG_VIDEO_POLL_MS`).
    pub poll: Duration,
    /// Reads from the time the job may end until it does (`DYN_SGLANG_VIDEO_CONFIRM_US`).
    pub confirm: Duration,
    /// Learn how long SGLang takes to end a job after its clip is written, and read no earlier
    /// (`DYN_SGLANG_VIDEO_LEARN`). Off: read from the clip's close on.
    pub learn: bool,
    /// While learning: once every recent job's clip was read back before its job ended (SGLang's
    /// own check of the output, such as MiniMax-H3's ffprobe), read a job's status only after its
    /// clip is read back too, or [`READER_WAIT`] after it was written
    /// (`DYN_SGLANG_VIDEO_EXPECT_READER`). The job cannot end before, and a read in between takes
    /// SGLang's event loop while it starts that reader.
    pub expect_reader: bool,
    /// Time the reads by the job's output file, on Linux (`DYN_SGLANG_VIDEO_WATCH`). Off: read
    /// every `poll` until the job ends.
    pub watch: bool,
    /// Forward SGLang's status and progress while the job runs (`DYN_SGLANG_VIDEO_PROGRESS`).
    pub forward_progress: bool,
    /// Ask SGLang to hold a read until the job moves, up to this long, on a server that tags its
    /// replies with an ETag (`DYN_SGLANG_VIDEO_STATUS_WAIT_MS`; zero: off).
    pub status_wait: Duration,
    /// While learning: aim the first read after the clip's reader closed it so that about this
    /// percent of jobs need the next read too (`DYN_SGLANG_VIDEO_AIM_MISS_PCT`, at most 50; 0:
    /// read at the shortest delay seen, less a guard). SGLang ends a job a near constant time
    /// after that close; a read that misses costs a confirm interval, while one sent too late
    /// costs only the lateness, so an aim that rarely misses ends jobs sooner on average.
    pub aim_miss_pct: u32,
}

impl Default for VideoTiming {
    fn default() -> Self {
        Self {
            first_poll: Duration::from_millis(250),
            poll: Duration::from_secs(1),
            confirm: Duration::from_millis(1),
            learn: true,
            expect_reader: true,
            watch: true,
            forward_progress: true,
            status_wait: Duration::ZERO,
            aim_miss_pct: 10,
        }
    }
}

impl VideoTiming {
    /// The defaults, with each field its environment variable sets.
    pub fn from_env() -> Result<Self, DynamoError> {
        let defaults = Self::default();
        Ok(Self {
            first_poll: env_duration("DYN_SGLANG_VIDEO_FIRST_POLL_MS", 1_000, defaults.first_poll)?,
            poll: env_duration("DYN_SGLANG_VIDEO_POLL_MS", 1_000, defaults.poll)?,
            confirm: env_duration("DYN_SGLANG_VIDEO_CONFIRM_US", 1, defaults.confirm)?,
            learn: env_flag("DYN_SGLANG_VIDEO_LEARN", defaults.learn)?,
            expect_reader: env_flag("DYN_SGLANG_VIDEO_EXPECT_READER", defaults.expect_reader)?,
            watch: env_flag("DYN_SGLANG_VIDEO_WATCH", defaults.watch)?,
            forward_progress: env_flag("DYN_SGLANG_VIDEO_PROGRESS", defaults.forward_progress)?,
            status_wait: env_duration(
                "DYN_SGLANG_VIDEO_STATUS_WAIT_MS",
                1_000,
                defaults.status_wait,
            )?,
            aim_miss_pct: env_percent("DYN_SGLANG_VIDEO_AIM_MISS_PCT", 50, defaults.aim_miss_pct)?,
        })
    }

    fn validate(&self) -> Result<(), DynamoError> {
        if self.poll.is_zero() || self.confirm < Duration::from_micros(100) {
            return Err(invalid_argument(
                "SGLang video reads need a poll interval above zero and a confirm interval of at \
                 least 100 us",
            ));
        }
        Ok(())
    }
}

/// `name` as a duration of `nanos_per_unit / 1000` microseconds per unit (1000: milliseconds,
/// 1: microseconds), or `default` when unset.
fn env_duration(
    name: &str,
    micros_per_unit: u64,
    default: Duration,
) -> Result<Duration, DynamoError> {
    match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse::<u64>()
            .ok()
            .and_then(|units| units.checked_mul(micros_per_unit))
            .map(Duration::from_micros)
            .ok_or_else(|| invalid_argument(format!("{name}={value} is not a whole number"))),
        Err(_) => Ok(default),
    }
}

/// `name` as a whole percent of at most `max`, or `default` when unset.
fn env_percent(name: &str, max: u32, default: u32) -> Result<u32, DynamoError> {
    match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&percent| percent <= max)
            .ok_or_else(|| {
                invalid_argument(format!("{name}={value} is not a percent of at most {max}"))
            }),
        Err(_) => Ok(default),
    }
}

fn env_flag(name: &str, default: bool) -> Result<bool, DynamoError> {
    match std::env::var(name) {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(invalid_argument(format!("{name}={value} is not a boolean"))),
        },
        Err(_) => Ok(default),
    }
}

/// What [`SglangVideoEngine::connect`] needs.
#[derive(Clone, Debug)]
pub struct SglangVideoOptions {
    /// SGLang's HTTP server, as `http://HOST:PORT`.
    pub endpoint: HttpEndpoint,
    /// How long SGLang has to answer `/health`, which it does once its warmup is done
    /// (`DYN_SGLANG_VIDEO_STARTUP_S`).
    pub startup_deadline: Duration,
    /// Between `/health` probes.
    pub retry_interval: Duration,
    pub connect_timeout: Duration,
    pub timing: VideoTiming,
    /// The host's worker settings; [`SglangVideoEngine::connect`] returns them with what SGLang
    /// reports filled in.
    pub worker: WorkerConfig,
}

impl SglangVideoOptions {
    pub fn new(endpoint: HttpEndpoint) -> Self {
        Self {
            endpoint,
            startup_deadline: Duration::from_secs(3600),
            retry_interval: Duration::from_millis(200),
            connect_timeout: Duration::from_secs(5),
            timing: VideoTiming::default(),
            worker: WorkerConfig::default(),
        }
    }

    /// [`Self::new`] with the timing and startup deadline the environment sets.
    pub fn from_env(endpoint: HttpEndpoint) -> Result<Self, DynamoError> {
        let mut options = Self::new(endpoint);
        options.timing = VideoTiming::from_env()?;
        options.startup_deadline = env_duration(
            "DYN_SGLANG_VIDEO_STARTUP_S",
            1_000_000,
            options.startup_deadline,
        )?;
        Ok(options)
    }

    pub fn validate(&self) -> Result<(), DynamoError> {
        self.timing.validate()?;
        startup_deadline(self.startup_deadline)?;
        if self.worker.disaggregation_mode != DisaggregationMode::Aggregated {
            return Err(invalid_argument(format!(
                "an SGLang video worker serves aggregated only; got {:?}",
                self.worker.disaggregation_mode
            )));
        }
        Ok(())
    }
}

/// A Dynamo video engine over one SGLang diffusion HTTP server.
pub struct SglangVideoEngine {
    inner: Arc<Inner>,
}

struct Inner {
    http: reqwest::Client,
    videos: url::Url,
    served_model_name: String,
    model_path: Option<String>,
    timing: VideoTiming,
    watch: Mutex<Option<watch::OutputWatch>>,
    learned: Mutex<Learned>,
    /// Each running request's job, by request id, so `abort` can cancel it.
    jobs: Mutex<HashMap<String, Arc<JobHandle>>>,
}

impl Inner {
    fn watch_active(&self) -> bool {
        self.watch.lock().unwrap().is_some()
    }
}

impl SglangVideoEngine {
    /// Wait until SGLang serves, ask it what it serves, and return the engine with the worker
    /// settings that register it: a video model under SGLang's served name, taking text.
    pub async fn connect(options: SglangVideoOptions) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        let http = reqwest::Client::builder()
            .connect_timeout(options.connect_timeout)
            .pool_idle_timeout(POOL_IDLE)
            .tcp_nodelay(true)
            // SGLang runs beside the host; a proxy from the environment must not carry its reads.
            .no_proxy()
            .build()
            .map_err(|error| {
                invalid_argument(format!("could not configure SGLang HTTP client: {error}"))
            })?;
        let deadline = startup_deadline(options.startup_deadline)?;
        NativeHttp::await_health(
            &http,
            options.endpoint.with_path("/health"),
            deadline,
            options.retry_interval,
        )
        .await?;
        let models = get_json(&http, options.endpoint.with_path("/v1/models")).await?;
        let served_model_name = served_model(&models)?;
        // Only the canonical name on the card; SGLang answers it with what it loaded.
        let model_path = get_json(&http, options.endpoint.with_path("/v1/model_info"))
            .await
            .ok()
            .and_then(|info| {
                info.get("model_path")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
        let watch = if options.timing.watch {
            match watch::OutputWatch::new() {
                Ok(watch) => watch,
                Err(error) => {
                    tracing::warn!(%error, "cannot watch SGLang's outputs; reading job status by interval");
                    None
                }
            }
        } else {
            None
        };
        let mut worker = options.worker;
        worker.model_input = ModelInput::Text;
        worker.endpoint_types = "videos".to_string();
        tracing::info!(
            endpoint = %options.endpoint,
            model = %served_model_name,
            model_path = model_path.as_deref().unwrap_or(""),
            timing = ?options.timing,
            watch = watch.is_some(),
            "SGLang video server ready"
        );
        let inner = Inner {
            http,
            videos: options.endpoint.with_path("/v1/videos"),
            served_model_name,
            model_path,
            timing: options.timing,
            watch: Mutex::new(watch),
            learned: Mutex::new(Learned::default()),
            jobs: Mutex::new(HashMap::new()),
        };
        Ok((
            Self {
                inner: Arc::new(inner),
            },
            worker,
        ))
    }
}

#[async_trait]
impl RawEngine for SglangVideoEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        let inner = &self.inner;
        Ok(EngineConfig {
            model: inner
                .model_path
                .clone()
                .unwrap_or_else(|| inner.served_model_name.clone()),
            served_model_name: Some(inner.served_model_name.clone()),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        request: Value,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<Value, DynamoError>>, DynamoError> {
        let body = engine_request(&request, &self.inner.served_model_name)?;
        let delivery_url = request.get("response_format").and_then(Value::as_str) == Some("url");
        let report = asks_for_reports(&request);
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let ctx = ctx.inner_arc();
        let handle = Arc::new(JobHandle::default());
        self.inner
            .jobs
            .lock()
            .unwrap()
            .insert(ctx.id().to_owned(), handle.clone());
        let job = Job {
            inner: self.inner.clone(),
            ctx,
            handle,
            model,
            delivery_url,
            report,
        };
        Ok(Box::pin(job.run(body)))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        let handle = self.inner.jobs.lock().unwrap().get(ctx.id()).cloned();
        if let Some(handle) = handle {
            handle.cancel(&self.inner).await;
        }
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        // Dropping the watch stops its reader; a second cleanup finds none.
        self.inner.watch.lock().unwrap().take();
        Ok(())
    }
}

/// One request's SGLang job, shared with `abort`.
#[derive(Default)]
struct JobHandle {
    id: std::sync::OnceLock<String>,
    /// Set once the job ended or a cancel was sent: nothing is cancelled twice.
    settled: AtomicBool,
}

impl JobHandle {
    /// Cancel the job on SGLang, once, if it was accepted and has not ended.
    async fn cancel(&self, inner: &Inner) {
        let Some(id) = self.id.get() else { return };
        if self.settled.swap(true, Ordering::AcqRel) {
            return;
        }
        delete_job(&inner.http, &inner.videos, id).await;
    }
}

async fn delete_job(http: &reqwest::Client, videos: &url::Url, id: &str) {
    let url = job_url(videos, id);
    match http.delete(url).timeout(DELETE_TIMEOUT).send().await {
        Ok(reply) => {
            tracing::debug!(job = id, status = %reply.status(), "cancelled SGLang video job")
        }
        Err(error) => tracing::warn!(job = id, %error, "cancel of SGLang video job failed"),
    }
}

/// A request in flight.
struct Job {
    inner: Arc<Inner>,
    ctx: Arc<dyn AsyncEngineContext>,
    handle: Arc<JobHandle>,
    model: String,
    delivery_url: bool,
    /// The frontend asked for [`VIDEO_JOB_ANNOTATION`] reports.
    report: bool,
}

/// Removes a request's job from the engine's map, and cancels on SGLang a job that is still
/// running when its stream is dropped, however it is dropped.
struct JobGuard {
    inner: Arc<Inner>,
    request_id: String,
    handle: Arc<JobHandle>,
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        self.inner.jobs.lock().unwrap().remove(&self.request_id);
        if let Some(id) = self.handle.id.get()
            && !self.handle.settled.swap(true, Ordering::AcqRel)
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            let http = self.inner.http.clone();
            let videos = self.inner.videos.clone();
            let id = id.clone();
            runtime.spawn(async move { delete_job(&http, &videos, &id).await });
        }
    }
}

/// When the job's clip was written and read, as the watch saw it, and when its status is next
/// read.
#[derive(Debug, Default)]
struct Clip {
    /// The last time a writer closed the clip.
    written: Option<Instant>,
    /// The last time a reader closed the clip after it was written.
    read: Option<Instant>,
    /// Openers that have not closed it yet, and since when the first of them holds it.
    open: u32,
    held_since: Option<Instant>,
}

impl Clip {
    fn observe(&mut self, event: watch::FileEvent) {
        match event.kind {
            watch::FileEventKind::Opened => {
                self.open += 1;
                self.held_since.get_or_insert(event.at);
            }
            watch::FileEventKind::WriteClosed => {
                self.open = self.open.saturating_sub(1);
                self.written = Some(event.at);
                self.read = None;
            }
            watch::FileEventKind::Moved => {
                self.open = 0;
                self.written = Some(event.at);
                self.read = None;
            }
            watch::FileEventKind::ReadClosed => {
                self.open = self.open.saturating_sub(1);
                if self.written.is_some() {
                    self.read = Some(event.at);
                }
            }
        }
        if self.open == 0 {
            self.held_since = None;
        }
    }

    /// The earliest the job may have ended: the learned delay after the clip was written and
    /// after its last reader closed it, not before the reader every recent job had (up to
    /// `READER_WAIT`), and never while someone holds it (up to `READER_HOLD`).
    fn earliest_end(&self, learned: &Learned, timing: &VideoTiming) -> Option<Instant> {
        let written = self.written?;
        let (after_write, after_read) = if timing.learn {
            (learned.after_write(), learned.after_read())
        } else {
            (Duration::ZERO, Duration::ZERO)
        };
        let mut earliest = written + after_write;
        match self.read {
            Some(read) => earliest = earliest.max(read + after_read),
            None if timing.learn && timing.expect_reader && learned.expects_reader() => {
                earliest = earliest.max(written + READER_WAIT);
            }
            None => {}
        }
        if let Some(held) = self.held_since {
            earliest = earliest.max(held + READER_HOLD);
        }
        Some(earliest)
    }
}

/// The delays between a job's clip events and the first status read that found the job ended,
/// for the last [`LEARNED_JOBS`] jobs. The read was sent after the job ended, so a delay is never
/// shorter than SGLang's own; the shortest of them, less a guard, is when to read first. A job
/// whose first read already finds it ended lowers that by the guard.
#[derive(Debug, Default)]
struct Learned {
    after_write: VecDeque<Duration>,
    after_read: VecDeque<Duration>,
    /// Whether each job's clip was read back between its write and the read that found the job
    /// ended.
    read_back: VecDeque<bool>,
    /// The delay after the reader's close to aim the first read at, once one was aimed
    /// ([`VideoTiming::aim_miss_pct`]).
    read_aim: Option<Duration>,
}

impl Learned {
    /// Every recent job's clip was read back before its job ended.
    fn expects_reader(&self) -> bool {
        !self.read_back.is_empty() && self.read_back.iter().all(|&read| read)
    }

    fn after_write(&self) -> Duration {
        Self::holdoff(&self.after_write, WRITE_GUARD)
    }

    fn after_read(&self) -> Duration {
        self.read_aim
            .unwrap_or_else(|| Self::holdoff(&self.after_read, READ_GUARD))
    }

    /// The delay after the reader's close to aim a read at, once there is one: a job's delay
    /// learned, or an earlier aim. Until then no read is aimed.
    fn aim_delay(&self) -> Option<Duration> {
        (self.read_aim.is_some() || !self.after_read.is_empty()).then(|| self.after_read())
    }

    /// A read aimed at `after_read` past the reader's close found the job `ended`, or not: move
    /// the aim earlier, or later up to `cap`, so that about `miss_pct` percent of them miss.
    fn aim(&mut self, ended: bool, miss_pct: u32, cap: Duration) {
        let miss_pct = miss_pct.min(50);
        let aim = self.after_read();
        self.read_aim = Some(if ended {
            aim.saturating_sub(AIM_STEP * miss_pct / (100 - miss_pct))
        } else {
            (aim + AIM_STEP).min(cap)
        });
    }

    fn holdoff(delays: &VecDeque<Duration>, guard: Duration) -> Duration {
        delays
            .iter()
            .min()
            .map_or(Duration::ZERO, |shortest| shortest.saturating_sub(guard))
    }

    fn record(&mut self, clip: &Clip, ended_read_sent: Instant) {
        if let Some(written) = clip.written {
            push_bounded(
                &mut self.after_write,
                ended_read_sent.saturating_duration_since(written),
            );
            push_bounded(&mut self.read_back, clip.read.is_some());
            if let Some(read) = clip.read {
                push_bounded(
                    &mut self.after_read,
                    ended_read_sent.saturating_duration_since(read),
                );
            }
        }
    }
}

fn push_bounded<T>(recent: &mut VecDeque<T>, value: T) {
    if recent.len() == LEARNED_JOBS {
        recent.pop_front();
    }
    recent.push_back(value);
}

/// Per-job counters for the job's log line.
#[derive(Debug, Default)]
struct Stats {
    reads: u32,
    /// Reads from the clip's close on.
    confirm_reads: u32,
    /// Whether the read aimed at the job's end after its reader closed the clip found it ended.
    aimed: Option<bool>,
    clip_events: u32,
    first_close: Option<Instant>,
}

/// What following a job produced next.
enum Step {
    /// The job moved while it runs: forward SGLang's reply.
    Progress(Value),
    /// SGLang's reply that ends the job.
    Ended(Value),
    /// The request was cancelled.
    Stopped,
    Failed(DynamoError),
}

/// Reads one job's status until it ends, timing the reads by its clip.
struct Follower {
    url: url::Url,
    clip_events: Option<watch::Expectation>,
    clip: Clip,
    last: Value,
    reported: (String, i64),
    etag: Option<String>,
    /// The next read while the job runs.
    next_poll: Instant,
    /// When the last read was sent.
    last_sent: Option<Instant>,
    /// Times the reads from the clip's close on; made at the first of them.
    timer: Option<watch::PreciseTimer>,
    timer_unavailable: bool,
    stats: Stats,
}

impl Follower {
    fn new(job: &Job, job_id: &str, reply: Value, accepted: Instant) -> Self {
        let clip_events = reply
            .get("file_path")
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty())
            .and_then(|path| job.expect(Path::new(path)));
        Self {
            url: job_url(&job.inner.videos, job_id),
            clip_events,
            clip: Clip::default(),
            reported: (status_of(&reply).to_owned(), 0),
            last: reply,
            etag: None,
            next_poll: accepted + job.inner.timing.first_poll,
            last_sent: None,
            timer: None,
            timer_unavailable: false,
            stats: Stats::default(),
        }
    }

    /// Make the precise timer once the clip is written: the reads from then on must land within
    /// a millisecond of the job's end, while the poll interval before needs no precision.
    fn make_precise_timer(&mut self) {
        if self.clip.written.is_none() || self.timer.is_some() || self.timer_unavailable {
            return;
        }
        match watch::PreciseTimer::new() {
            Ok(timer) => self.timer = timer,
            Err(error) => tracing::debug!(%error, "no precise timer; reading by tokio's timer"),
        }
        self.timer_unavailable = self.timer.is_none();
    }

    /// When to read next: by the poll interval while the job runs; once its clip is written, at
    /// the earliest the job may have ended and a confirm interval after the last read; at once
    /// while SGLang holds each read until the job moves.
    fn next_read(&self, timing: &VideoTiming, learned: &Learned) -> Instant {
        if self.etag.is_some() && !timing.status_wait.is_zero() {
            return Instant::now();
        }
        match self.clip.earliest_end(learned, timing) {
            Some(earliest) => self
                .last_sent
                .map_or(earliest, |sent| earliest.max(sent + timing.confirm)),
            None => self.next_poll,
        }
    }

    fn observe(&mut self, event: watch::FileEvent) {
        self.stats.clip_events += 1;
        if self.stats.first_close.is_none()
            && matches!(
                event.kind,
                watch::FileEventKind::WriteClosed | watch::FileEventKind::Moved
            )
        {
            self.stats.first_close = Some(event.at);
        }
        self.clip.observe(event);
    }

    async fn next(&mut self, job: &Job) -> Step {
        let timing = job.inner.timing;
        loop {
            if TERMINAL.contains(&status_of(&self.last)) {
                return Step::Ended(self.last.take());
            }
            let wait = self.next_read(&timing, &job.inner.learned.lock().unwrap());
            self.make_precise_timer();
            let timer = self.timer.as_ref();
            tokio::select! {
                biased;
                _ = job.ctx.stopped() => return Step::Stopped,
                _ = job.ctx.killed() => return Step::Stopped,
                event = recv_event(&mut self.clip_events) => {
                    match event {
                        Some(event) => self.observe(event),
                        // The watch stopped: read by interval from now on.
                        None => self.clip_events = None,
                    }
                    continue;
                }
                _ = sleep_until(timer, wait) => {}
            }
            // Events that arrived with the timer count before the read.
            while let Some(event) = self
                .clip_events
                .as_mut()
                .and_then(watch::Expectation::try_recv)
            {
                self.observe(event);
            }
            if self.next_read(&timing, &job.inner.learned.lock().unwrap()) > Instant::now() {
                continue;
            }
            let sent = Instant::now();
            let long_poll = self
                .etag
                .as_deref()
                .filter(|_| !timing.status_wait.is_zero())
                .map(|etag| {
                    (
                        format!("wait={}", timing.status_wait.as_secs_f64()),
                        etag.to_owned(),
                    )
                });
            let long_polled = long_poll.is_some();
            let read = tokio::select! {
                biased;
                _ = job.ctx.stopped() => return Step::Stopped,
                _ = job.ctx.killed() => return Step::Stopped,
                read = read_status(&job.inner.http, &self.url, long_poll) => read,
            };
            let (status, etag) = match read {
                Ok(read) => read,
                Err(error) => return Step::Failed(error),
            };
            let now = Instant::now();
            let previous = self.last_sent.replace(sent);
            self.stats.reads += 1;
            self.etag = etag;
            self.last = status;
            let ended = TERMINAL.contains(&status_of(&self.last));
            if self.clip.written.is_some() {
                self.stats.confirm_reads += 1;
                let mut learned = job.inner.learned.lock().unwrap();
                if timing.learn
                    && timing.aim_miss_pct > 0
                    && !long_polled
                    && self.stats.aimed.is_none()
                    && let Some(read) = self.clip.read.filter(|&read| sent >= read)
                    && let Some(after_read) = learned.aim_delay()
                {
                    // Only a read the aim timed counts: none before a delay was learned, and not
                    // one a confirm interval after an earlier read.
                    let aimed_at = read + after_read;
                    if previous.is_none_or(|previous| previous + timing.confirm <= aimed_at) {
                        self.stats.aimed = Some(ended);
                        learned.aim(ended, timing.aim_miss_pct, timing.confirm);
                    }
                }
                if ended {
                    learned.record(&self.clip, sent);
                }
                continue;
            }
            self.next_poll = now + timing.poll;
            if timing.forward_progress && !ended {
                let update = (status_of(&self.last).to_owned(), job_progress(&self.last));
                if update != self.reported && !update.0.is_empty() {
                    self.reported = update;
                    return Step::Progress(self.last.clone());
                }
            }
        }
    }
}

impl Job {
    fn run(
        self,
        body: Map<String, Value>,
    ) -> impl futures::Stream<Item = Result<Value, DynamoError>> {
        async_stream::stream! {
            let _guard = JobGuard {
                inner: self.inner.clone(),
                request_id: self.ctx.id().to_owned(),
                handle: self.handle.clone(),
            };
            if self.ctx.is_stopped() || self.ctx.is_killed() {
                return;
            }
            let start = Instant::now();
            let reply = match self.post(&body).await {
                Ok(reply) => reply,
                Err(error) => {
                    yield Ok(self.failed(None, &error.to_string()));
                    return;
                }
            };
            let Some(job_id) = reply.get("id").and_then(Value::as_str).map(str::to_owned) else {
                yield Ok(self.failed(None, &format!("SGLang returned no job id: {reply}")));
                return;
            };
            let _ = self.handle.id.set(job_id.clone());
            let accepted = Instant::now();
            // Name the job with SGLang's id before it ends, so a frontend that answers the POST
            // at once hands the client the id SGLang's logs carry.
            if self.report {
                yield job_report(&job_id, &reply, 0);
            }

            let mut follower = Follower::new(&self, &job_id, reply, accepted);
            let last = loop {
                match follower.next(&self).await {
                    Step::Progress(reply) => {
                        if self.report {
                            yield job_report(&job_id, &reply, follower.reported.1);
                        }
                    }
                    Step::Ended(last) => break last,
                    Step::Stopped => {
                        self.handle.cancel(&self.inner).await;
                        tracing::debug!(job = %job_id, "SGLang video job cancelled");
                        return;
                    }
                    Step::Failed(error) => {
                        yield Ok(self.failed(Some(&job_id), &error.to_string()));
                        return;
                    }
                }
            };
            let terminal = Instant::now();
            self.handle.settled.store(true, Ordering::Release);
            let stats = std::mem::take(&mut follower.stats);
            let (written, read) = (follower.clip.written, follower.clip.read);
            let (after_write, after_read) = {
                let learned = self.inner.learned.lock().unwrap();
                (learned.after_write(), learned.after_read())
            };
            // Stop watching the clip before the frontend reads it.
            drop(follower);

            let status = status_of(&last);
            if !SUCCEEDED.contains(&status) {
                let error = last
                    .get("error")
                    .map(error_message)
                    .unwrap_or_else(|| "no error given".to_owned());
                yield Ok(self.failed(
                    Some(&job_id),
                    &format!("SGLang job {job_id} ended {status}: {error}"),
                ));
                return;
            }
            let data = match self.deliver(&job_id, &last).await {
                Ok(data) => data,
                Err(error) => {
                    yield Ok(self.failed(Some(&job_id), &error.to_string()));
                    return;
                }
            };
            let done = Instant::now();
            if self.inner.watch_active() && stats.first_close.is_none() {
                tracing::warn!(job = %job_id, "no event on the clip; the job was read by interval");
            }
            tracing::info!(
                job = %job_id,
                submit_ms = ms(accepted - start),
                engine_s = (terminal - accepted).as_secs_f64(),
                reads = stats.reads,
                confirm_reads = stats.confirm_reads,
                aimed = ?stats.aimed,
                clip_events = stats.clip_events,
                close_to_terminal_ms = stats.first_close.map(|close| ms(terminal - close)),
                written_to_terminal_ms = written.map(|at| ms(terminal - at)),
                read_to_terminal_ms = read.map(|at| ms(terminal - at)),
                holdoff_write_ms = ms(after_write),
                holdoff_read_ms = ms(after_read),
                delivery_ms = ms(done - terminal),
                "SGLang video job done"
            );
            let mut completed = status_item(&job_id, &self.model, &last, 100, vec![data]);
            completed["status"] = json!("completed");
            for key in METRIC_FIELDS {
                if let Some(value) = last.get(key).and_then(Value::as_f64) {
                    completed[key] = json!(value);
                }
            }
            yield Ok(completed);
        }
    }

    async fn post(&self, body: &Map<String, Value>) -> Result<Value, DynamoError> {
        let reply = self
            .inner
            .http
            .post(self.inner.videos.clone())
            .json(body)
            .send()
            .await
            .map_err(|error| cannot_connect(format!("SGLang POST /v1/videos: {error}")))?;
        read_json(reply, "POST /v1/videos")
            .await
            .map(|(value, _)| value)
    }

    fn expect(&self, path: &Path) -> Option<watch::Expectation> {
        let watch = self.inner.watch.lock().unwrap();
        let watch = watch.as_ref()?;
        match watch.expect(path) {
            Ok(expectation) => Some(expectation),
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "cannot watch the clip; reading the job by interval"
                );
                None
            }
        }
    }

    /// The terminal item's `data`: the clip's path for a frontend that reads it, else its bytes.
    async fn deliver(&self, job_id: &str, last: &Value) -> Result<Value, DynamoError> {
        let path = last
            .get("file_path")
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty());
        let output_format = path
            .and_then(|path| Path::new(path).extension())
            .and_then(|extension| extension.to_str())
            .unwrap_or("mp4")
            .to_owned();
        if self.delivery_url
            && let Some(path) = path
        {
            let absolute = std::path::absolute(path)
                .map_err(|error| stream_incomplete(format!("SGLang clip path {path}: {error}")))?;
            let url = url::Url::from_file_path(&absolute).map_err(|()| {
                stream_incomplete(format!("SGLang clip path {path} is not a file path"))
            })?;
            return Ok(json!({"output_format": output_format, "url": url.as_str()}));
        }
        let bytes = match path {
            Some(path) => match tokio::fs::read(path).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    tracing::warn!(path, %error, "cannot read the clip; fetching it over HTTP");
                    self.content(job_id).await?
                }
            },
            None => self.content(job_id).await?,
        };
        Ok(json!({
            "output_format": output_format,
            "b64_json": base64::engine::general_purpose::STANDARD.encode(bytes),
        }))
    }

    async fn content(&self, job_id: &str) -> Result<Vec<u8>, DynamoError> {
        let mut url = job_url(&self.inner.videos, job_id);
        url.path_segments_mut()
            .expect("an HTTP URL has path segments")
            .push("content");
        let reply = self
            .inner
            .http
            .get(url)
            .send()
            .await
            .map_err(|error| cannot_connect(format!("SGLang content of {job_id}: {error}")))?;
        let status = reply.status();
        let bytes = reply
            .bytes()
            .await
            .map_err(|error| stream_incomplete(format!("SGLang content of {job_id}: {error}")))?;
        if !status.is_success() {
            return Err(stream_incomplete(format!(
                "SGLang content of {job_id}: HTTP {status}: {}",
                String::from_utf8_lossy(&bytes[..bytes.len().min(300)])
            )));
        }
        Ok(bytes.to_vec())
    }

    fn failed(&self, job_id: Option<&str>, error: &str) -> Value {
        tracing::error!(
            job = job_id.unwrap_or(""),
            request = self.ctx.id(),
            error,
            "SGLang video job failed"
        );
        json!({
            "id": job_id.unwrap_or(self.ctx.id()),
            "object": "video",
            "model": self.model,
            "status": "failed",
            "progress": 0,
            "created": unix_now(),
            "data": [],
            "error": error,
        })
    }
}

/// Sleep until `deadline`, by the precise timer when there is one.
async fn sleep_until(timer: Option<&watch::PreciseTimer>, deadline: Instant) {
    if let Some(timer) = timer {
        match timer.sleep_until(deadline).await {
            Ok(()) => return,
            Err(error) => {
                tracing::debug!(%error, "precise timer failed; sleeping by tokio's timer")
            }
        }
    }
    tokio::time::sleep_until(deadline).await
}

async fn recv_event(events: &mut Option<watch::Expectation>) -> Option<watch::FileEvent> {
    match events {
        Some(events) => events.recv().await,
        None => std::future::pending().await,
    }
}

fn job_url(videos: &url::Url, id: &str) -> url::Url {
    let mut url = videos.clone();
    url.path_segments_mut()
        .expect("an HTTP URL has path segments")
        .push(id);
    url
}

async fn read_status(
    http: &reqwest::Client,
    url: &url::Url,
    long_poll: Option<(String, String)>,
) -> Result<(Value, Option<String>), DynamoError> {
    let mut request = http.get(url.clone());
    if let Some((prefer, etag)) = long_poll {
        request = request
            .header("Prefer", prefer)
            .header("If-None-Match", etag);
    }
    let reply = request
        .send()
        .await
        .map_err(|error| cannot_connect(format!("SGLang GET {}: {error}", url.path())))?;
    read_json(reply, "GET /v1/videos/{id}").await
}

async fn read_json(
    reply: reqwest::Response,
    what: &str,
) -> Result<(Value, Option<String>), DynamoError> {
    let status = reply.status();
    let etag = reply
        .headers()
        .get(reqwest::header::ETAG)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let bytes = reply
        .bytes()
        .await
        .map_err(|error| stream_incomplete(format!("SGLang {what}: {error}")))?;
    let value: Value = serde_json::from_slice(&bytes).unwrap_or_else(
        |_| json!({"detail": String::from_utf8_lossy(&bytes[..bytes.len().min(300)])}),
    );
    if status == StatusCode::BAD_REQUEST || status == StatusCode::UNPROCESSABLE_ENTITY {
        return Err(invalid_argument(format!(
            "SGLang {what}: HTTP {status}: {value}"
        )));
    }
    if !status.is_success() {
        return Err(stream_incomplete(format!(
            "SGLang {what}: HTTP {status}: {value}"
        )));
    }
    Ok((value, etag))
}

async fn get_json(http: &reqwest::Client, url: url::Url) -> Result<Value, DynamoError> {
    let what = format!("GET {}", url.path());
    let reply = http
        .get(url)
        .send()
        .await
        .map_err(|error| cannot_connect(format!("SGLang {what}: {error}")))?;
    read_json(reply, &what).await.map(|(value, _)| value)
}

/// SGLang's served model name, from its `/v1/models`.
fn served_model(models: &Value) -> Result<String, DynamoError> {
    models
        .get("data")
        .and_then(Value::as_array)
        .and_then(|data| data.first())
        .and_then(|model| model.get("id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| {
            invalid_argument(format!(
                "SGLang /v1/models names no model; is this a diffusion server? {models}"
            ))
        })
}

/// The body to send SGLang: the client's own fields, as the client sent them. The frontend
/// moved the fields it does not model under `extra_args.media_passthrough`; they go back to the
/// top level. Delivery (`response_format`) is between the frontend and this engine, and `nvext`
/// is Dynamo's, so neither is forwarded.
fn engine_request(
    request: &Value,
    served_model_name: &str,
) -> Result<Map<String, Value>, DynamoError> {
    let fields = request
        .as_object()
        .ok_or_else(|| invalid_argument("a video request must be a JSON object"))?;
    let mut body = Map::new();
    let model = match fields.get("model") {
        Some(Value::String(model)) => model.clone(),
        None | Some(Value::Null) => served_model_name.to_owned(),
        Some(_) => {
            return Err(invalid_argument(
                "a video request's `model` must be a string",
            ));
        }
    };
    body.insert("model".to_owned(), Value::String(model));
    match fields.get("prompt") {
        Some(Value::String(prompt)) => {
            body.insert("prompt".to_owned(), Value::String(prompt.clone()));
        }
        _ => return Err(invalid_argument("a video request needs a string `prompt`")),
    }
    for key in TYPED_FIELDS {
        if let Some(value) = fields.get(key).filter(|value| !value.is_null()) {
            body.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(Value::Object(passthrough)) = fields
        .get("extra_args")
        .and_then(|extra| extra.get("media_passthrough"))
    {
        for (key, value) in passthrough {
            body.insert(key.clone(), value.clone());
        }
    }
    Ok(body)
}

fn status_of(reply: &Value) -> &str {
    reply
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

/// SGLang's progress, as the in-process worker reports it: 0-99 while the job runs.
fn job_progress(reply: &Value) -> i64 {
    reply
        .get("progress")
        .and_then(Value::as_f64)
        .map_or(0, |progress| progress.clamp(0.0, 99.0) as i64)
}

/// Whether the request asks for [`VIDEO_JOB_ANNOTATION`] reports in `nvext.annotations`.
fn asks_for_reports(request: &Value) -> bool {
    request
        .pointer("/nvext/annotations")
        .and_then(Value::as_array)
        .is_some_and(|names| {
            names
                .iter()
                .any(|name| name.as_str() == Some(VIDEO_JOB_ANNOTATION))
        })
}

/// A [`VIDEO_JOB_ANNOTATION`] report on the unfinished job.
fn job_report(job_id: &str, reply: &Value, progress: i64) -> Result<Value, DynamoError> {
    let status = match status_of(reply) {
        "" => "queued",
        status => status,
    };
    let event = VideoJobEvent {
        id: job_id.to_owned(),
        status: status.to_owned(),
        progress: progress.clamp(0, 99) as i32,
    };
    raw_annotation(VIDEO_JOB_ANNOTATION, &event).map_err(|e| {
        backend_error(
            BackendError::Unknown,
            format!("video job {job_id}: report: {e}"),
        )
    })
}

fn status_item(job_id: &str, model: &str, reply: &Value, progress: i64, data: Vec<Value>) -> Value {
    let status = status_of(reply);
    json!({
        "id": job_id,
        "object": "video",
        "model": model,
        "status": if status.is_empty() { "queued" } else { status },
        "progress": progress,
        "created": reply.get("created_at").and_then(Value::as_i64).unwrap_or_else(unix_now),
        "data": data,
    })
}

fn error_message(error: &Value) -> String {
    error
        .get("message")
        .and_then(Value::as_str)
        .map_or_else(|| error.to_string(), str::to_owned)
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |now| now.as_secs() as i64)
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

/// The engine's view of SGLang's output files: events on the clips of running jobs.
mod watch {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) enum FileEventKind {
        Opened,
        WriteClosed,
        ReadClosed,
        /// Renamed into place: written.
        Moved,
    }

    #[derive(Clone, Copy, Debug)]
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(super) struct FileEvent {
        pub kind: FileEventKind,
        pub at: Instant,
    }

    pub(super) use platform::{Expectation, OutputWatch, PreciseTimer};

    #[cfg(target_os = "linux")]
    mod platform {
        use std::ffi::{CString, OsStr};
        use std::io;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;
        use std::path::PathBuf;

        use tokio::io::Interest;
        use tokio::io::unix::AsyncFd;
        use tokio::sync::mpsc;

        use super::*;

        const MASK: u32 =
            libc::IN_OPEN | libc::IN_CLOSE_WRITE | libc::IN_CLOSE_NOWRITE | libc::IN_MOVED_TO;

        #[derive(Default)]
        struct State {
            /// Watched directories, by watch descriptor.
            dirs: HashMap<i32, PathBuf>,
            watched: HashMap<PathBuf, i32>,
            clips: HashMap<PathBuf, mpsc::UnboundedSender<FileEvent>>,
        }

        struct Shared {
            fd: AsyncFd<OwnedFd>,
            state: Mutex<State>,
        }

        /// One inotify instance and the task that reads it. Dropping it stops the task.
        pub(in super::super) struct OutputWatch {
            shared: Arc<Shared>,
            reader: tokio::task::AbortHandle,
        }

        impl Drop for OutputWatch {
            fn drop(&mut self) {
                self.reader.abort();
            }
        }

        impl OutputWatch {
            pub(in super::super) fn new() -> io::Result<Option<Self>> {
                // SAFETY: no pointers; a negative return is an error.
                let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // SAFETY: `fd` was just opened and is owned by nothing else.
                let fd = unsafe { OwnedFd::from_raw_fd(fd) };
                // SAFETY: the `AsyncFd` owns `fd`, which stays open and the same for its lifetime.
                let fd = unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }?;
                let shared = Arc::new(Shared {
                    fd,
                    state: Mutex::new(State::default()),
                });
                let reader = tokio::spawn(read_events(shared.clone())).abort_handle();
                Ok(Some(Self { shared, reader }))
            }

            /// Events on `path` from now on, until the expectation is dropped.
            pub(in super::super) fn expect(&self, path: &Path) -> io::Result<Expectation> {
                let dir = path
                    .parent()
                    .filter(|dir| !dir.as_os_str().is_empty())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no directory"))?
                    .to_path_buf();
                let mut state = self.shared.state.lock().unwrap();
                if !state.watched.contains_key(&dir) {
                    let cdir = CString::new(dir.as_os_str().as_bytes())
                        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
                    // SAFETY: `cdir` is a valid NUL-terminated path for the duration of the call.
                    let wd = unsafe {
                        libc::inotify_add_watch(
                            self.shared.fd.as_raw_fd(),
                            cdir.as_ptr(),
                            MASK | libc::IN_ONLYDIR,
                        )
                    };
                    if wd < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    state.watched.insert(dir.clone(), wd);
                    state.dirs.insert(wd, dir);
                }
                let (sender, events) = mpsc::unbounded_channel();
                state.clips.insert(path.to_path_buf(), sender);
                Ok(Expectation {
                    events,
                    path: path.to_path_buf(),
                    shared: Arc::downgrade(&self.shared),
                })
            }
        }

        /// A running job's clip events.
        pub(in super::super) struct Expectation {
            events: mpsc::UnboundedReceiver<FileEvent>,
            path: PathBuf,
            shared: std::sync::Weak<Shared>,
        }

        impl Expectation {
            pub(in super::super) async fn recv(&mut self) -> Option<FileEvent> {
                self.events.recv().await
            }

            pub(in super::super) fn try_recv(&mut self) -> Option<FileEvent> {
                self.events.try_recv().ok()
            }
        }

        impl Drop for Expectation {
            fn drop(&mut self) {
                if let Some(shared) = self.shared.upgrade() {
                    shared.state.lock().unwrap().clips.remove(&self.path);
                }
            }
        }

        /// A one-shot CLOCK_MONOTONIC timerfd that a task awaits: the kernel wakes the runtime's
        /// poll when it fires, with none of the millisecond rounding of tokio's own timer.
        pub(in super::super) struct PreciseTimer {
            fd: AsyncFd<OwnedFd>,
        }

        impl PreciseTimer {
            pub(in super::super) fn new() -> io::Result<Option<Self>> {
                // SAFETY: no pointers; a negative return is an error.
                let fd = unsafe {
                    libc::timerfd_create(
                        libc::CLOCK_MONOTONIC,
                        libc::TFD_NONBLOCK | libc::TFD_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                // SAFETY: `fd` was just opened and is owned by nothing else.
                let fd = unsafe { OwnedFd::from_raw_fd(fd) };
                // SAFETY: the `AsyncFd` owns `fd`, which stays open and the same for its lifetime.
                let fd = unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }?;
                Ok(Some(Self { fd }))
            }

            /// Wait until `deadline`. Arming the timer again clears an expiry nobody read, so a
            /// wait that was given up leaves nothing behind for the next.
            pub(in super::super) async fn sleep_until(&self, deadline: Instant) -> io::Result<()> {
                let delay = deadline.saturating_duration_since(Instant::now());
                if delay.is_zero() {
                    return Ok(());
                }
                let spec = libc::itimerspec {
                    it_interval: libc::timespec {
                        tv_sec: 0,
                        tv_nsec: 0,
                    },
                    it_value: libc::timespec {
                        tv_sec: delay.as_secs() as libc::time_t,
                        tv_nsec: delay.subsec_nanos() as libc::c_long,
                    },
                };
                // SAFETY: `spec` is valid for reads; the old setting is not asked for.
                let armed = unsafe {
                    libc::timerfd_settime(self.fd.as_raw_fd(), 0, &spec, std::ptr::null_mut())
                };
                if armed < 0 {
                    return Err(io::Error::last_os_error());
                }
                loop {
                    let mut ready = self.fd.readable().await?;
                    let read = ready.try_io(|fd| {
                        let mut expirations = 0u64;
                        // SAFETY: `expirations` is valid for writes of its 8 bytes.
                        let n = unsafe {
                            libc::read(
                                fd.as_raw_fd(),
                                (&mut expirations as *mut u64).cast(),
                                std::mem::size_of::<u64>(),
                            )
                        };
                        if n < 0 {
                            Err(io::Error::last_os_error())
                        } else {
                            Ok(())
                        }
                    });
                    match read {
                        Ok(result) => return result,
                        // Not fired yet (a stale readiness): wait again.
                        Err(_would_block) => continue,
                    }
                }
            }
        }

        async fn read_events(shared: Arc<Shared>) {
            let mut buffer = vec![0u8; 64 * 1024];
            loop {
                let mut ready = match shared.fd.readable().await {
                    Ok(ready) => ready,
                    Err(error) => {
                        tracing::warn!(%error, "SGLang output watch stopped");
                        return;
                    }
                };
                let read = ready.try_io(|fd| {
                    // SAFETY: `buffer` is valid for writes of its length.
                    let n = unsafe {
                        libc::read(fd.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len())
                    };
                    if n < 0 {
                        Err(io::Error::last_os_error())
                    } else {
                        Ok(n as usize)
                    }
                });
                let at = Instant::now();
                let n = match read {
                    Ok(Ok(n)) => n,
                    Ok(Err(error)) => {
                        tracing::warn!(%error, "SGLang output watch stopped");
                        return;
                    }
                    Err(_would_block) => continue,
                };
                dispatch(&shared, &buffer[..n], at);
            }
        }

        /// Hand each event in `bytes` to the job whose clip it names.
        fn dispatch(shared: &Shared, bytes: &[u8], at: Instant) {
            const HEADER: usize = 16;
            let state = shared.state.lock().unwrap();
            let mut offset = 0;
            while offset + HEADER <= bytes.len() {
                let field = |at: usize| {
                    u32::from_ne_bytes(bytes[offset + at..offset + at + 4].try_into().unwrap())
                };
                let wd = field(0) as i32;
                let mask = field(4);
                let len = field(12) as usize;
                let name_end = (offset + HEADER + len).min(bytes.len());
                let name = &bytes[offset + HEADER..name_end];
                offset = name_end;
                if mask & libc::IN_Q_OVERFLOW != 0 {
                    tracing::warn!("SGLang output watch overflowed; some jobs read by interval");
                    continue;
                }
                let kind = if mask & libc::IN_CLOSE_WRITE != 0 {
                    FileEventKind::WriteClosed
                } else if mask & libc::IN_CLOSE_NOWRITE != 0 {
                    FileEventKind::ReadClosed
                } else if mask & libc::IN_MOVED_TO != 0 {
                    FileEventKind::Moved
                } else if mask & libc::IN_OPEN != 0 {
                    FileEventKind::Opened
                } else {
                    continue;
                };
                let name = name.split(|byte| *byte == 0).next().unwrap_or_default();
                if name.is_empty() {
                    continue;
                }
                let Some(dir) = state.dirs.get(&wd) else {
                    continue;
                };
                let path = dir.join(OsStr::from_bytes(name));
                if let Some(sender) = state.clips.get(&path) {
                    let _ = sender.send(FileEvent { kind, at });
                }
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    mod platform {
        use std::io;

        use super::*;

        /// No output watch off Linux: jobs are read by interval.
        pub(in super::super) struct OutputWatch;

        impl OutputWatch {
            pub(in super::super) fn new() -> io::Result<Option<Self>> {
                Ok(None)
            }

            pub(in super::super) fn expect(&self, _path: &Path) -> io::Result<Expectation> {
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "no output watch on this OS",
                ))
            }
        }

        pub(in super::super) struct Expectation;

        impl Expectation {
            pub(in super::super) async fn recv(&mut self) -> Option<FileEvent> {
                None
            }

            pub(in super::super) fn try_recv(&mut self) -> Option<FileEvent> {
                None
            }
        }

        /// No precise timer off Linux: reads are timed by tokio's timer.
        pub(in super::super) enum PreciseTimer {}

        impl PreciseTimer {
            pub(in super::super) fn new() -> io::Result<Option<Self>> {
                Ok(None)
            }

            pub(in super::super) async fn sleep_until(&self, _deadline: Instant) -> io::Result<()> {
                match *self {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU32;

    use axum::extract::{Path as UrlPath, State};
    use axum::http::StatusCode as HttpStatus;
    use axum::routing::get;
    use axum::{Json, Router};
    use dynamo_backend_common::testing::{mock_context, run_raw_conformance};
    use futures::StreamExt;
    use tokio::net::TcpListener;

    use super::*;

    const MODEL: &str = "fake/video-model";
    const CLIP: &[u8] = b"fake mp4 bytes";

    /// How the fake server runs each job.
    #[derive(Clone, Copy)]
    struct Script {
        /// From accept to the clip's close.
        run: Duration,
        /// From the clip's close to the job's end.
        finish: Duration,
        /// A hook reads the clip back halfway through `finish`.
        validate: bool,
        /// In every other job (odd numbers) the hook starts this much later, and the job ends
        /// this much later too.
        late_reader: Duration,
        fail: bool,
    }

    impl Default for Script {
        fn default() -> Self {
            Self {
                run: Duration::from_millis(60),
                finish: Duration::from_millis(8),
                validate: false,
                late_reader: Duration::ZERO,
                fail: false,
            }
        }
    }

    #[derive(Default)]
    struct Jobs {
        status: HashMap<String, Value>,
        closed_at: HashMap<String, std::time::Instant>,
        read_back_at: HashMap<String, std::time::Instant>,
        ended_at: HashMap<String, std::time::Instant>,
        reads_after_close: HashMap<String, u32>,
        /// Status reads between the clip's close and the hook's read of it.
        reads_before_reader: HashMap<String, u32>,
    }

    /// A stand-in for SGLang's diffusion server: `/health`, `/v1/models`, `/v1/model_info` and the
    /// video job routes, writing each clip into its own directory.
    struct FakeSglang {
        dir: PathBuf,
        script: Mutex<Script>,
        jobs: Mutex<Jobs>,
        deletes: AtomicU32,
        posts: AtomicU32,
    }

    impl FakeSglang {
        async fn start(script: Script) -> (Arc<Self>, HttpEndpoint) {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "dyn-sglang-video-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let fake = Arc::new(Self {
                dir,
                script: Mutex::new(script),
                jobs: Mutex::new(Jobs::default()),
                deletes: AtomicU32::new(0),
                posts: AtomicU32::new(0),
            });
            let app = Router::new()
                .route("/health", get(|| async { "ok" }))
                .route(
                    "/v1/models",
                    get(|| async {
                        Json(json!({"object": "list", "data": [{"id": MODEL, "task_type": "T2V"}]}))
                    }),
                )
                .route(
                    "/v1/model_info",
                    get(|| async { Json(json!({"model_path": "/models/fake-video"})) }),
                )
                .route("/v1/videos", axum::routing::post(create))
                .route("/v1/videos/{id}", get(retrieve).delete(remove))
                .route("/v1/videos/{id}/content", get(content))
                .with_state(fake.clone());
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let endpoint =
                HttpEndpoint::parse(&format!("http://127.0.0.1:{port}"), "test").unwrap();
            (fake, endpoint)
        }

        fn set(&self, id: &str, updates: Value) {
            let mut jobs = self.jobs.lock().unwrap();
            if let Some(job) = jobs.status.get_mut(id) {
                for (key, value) in updates.as_object().unwrap() {
                    job[key] = value.clone();
                }
            }
        }

        fn running(&self, id: &str) -> bool {
            self.jobs.lock().unwrap().status.contains_key(id)
        }
    }

    impl Drop for FakeSglang {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    async fn create(State(fake): State<Arc<FakeSglang>>, Json(body): Json<Value>) -> Json<Value> {
        let n = fake.posts.fetch_add(1, Ordering::Relaxed);
        let id = format!("video_{n:04}");
        let path = fake.dir.join(format!("{id}.mp4"));
        let job = json!({
            "id": id,
            "object": "video",
            "model": body["model"],
            "status": "queued",
            "progress": 0,
            "created_at": 1_700_000_000,
            "file_path": path.to_str().unwrap(),
            "prompt": body["prompt"],
        });
        fake.jobs
            .lock()
            .unwrap()
            .status
            .insert(id.clone(), job.clone());
        let script = *fake.script.lock().unwrap();
        let runner = fake.clone();
        tokio::spawn(async move {
            tokio::time::sleep(script.run / 2).await;
            runner.set(&id, json!({"status": "in_progress", "progress": 50}));
            tokio::time::sleep(script.run / 2).await;
            if !runner.running(&id) {
                return;
            }
            std::fs::write(&path, CLIP).unwrap();
            runner
                .jobs
                .lock()
                .unwrap()
                .closed_at
                .insert(id.clone(), std::time::Instant::now());
            let late = if n % 2 == 1 {
                script.late_reader
            } else {
                Duration::ZERO
            };
            tokio::time::sleep(script.finish / 2 + late).await;
            if script.validate {
                assert_eq!(std::fs::read(&path).unwrap(), CLIP);
                runner
                    .jobs
                    .lock()
                    .unwrap()
                    .read_back_at
                    .insert(id.clone(), std::time::Instant::now());
            }
            tokio::time::sleep(script.finish / 2).await;
            if script.fail {
                runner.set(
                    &id,
                    json!({"status": "failed", "error": {"message": "Video generation failed"}}),
                );
            } else {
                runner.set(
                    &id,
                    json!({"status": "completed", "progress": 100, "inference_time_s": 1.5, "peak_memory_mb": 1024.0}),
                );
            }
            runner
                .jobs
                .lock()
                .unwrap()
                .ended_at
                .insert(id, std::time::Instant::now());
        });
        Json(job)
    }

    async fn retrieve(
        State(fake): State<Arc<FakeSglang>>,
        UrlPath(id): UrlPath<String>,
    ) -> Result<Json<Value>, HttpStatus> {
        let mut jobs = fake.jobs.lock().unwrap();
        if jobs.closed_at.contains_key(&id) {
            *jobs.reads_after_close.entry(id.clone()).or_default() += 1;
            if !jobs.read_back_at.contains_key(&id) {
                *jobs.reads_before_reader.entry(id.clone()).or_default() += 1;
            }
        }
        jobs.status
            .get(&id)
            .cloned()
            .map(Json)
            .ok_or(HttpStatus::NOT_FOUND)
    }

    async fn remove(
        State(fake): State<Arc<FakeSglang>>,
        UrlPath(id): UrlPath<String>,
    ) -> Result<Json<Value>, HttpStatus> {
        fake.deletes.fetch_add(1, Ordering::Relaxed);
        let mut job = fake
            .jobs
            .lock()
            .unwrap()
            .status
            .remove(&id)
            .ok_or(HttpStatus::NOT_FOUND)?;
        job["status"] = json!("deleted");
        Ok(Json(job))
    }

    async fn content(State(fake): State<Arc<FakeSglang>>, UrlPath(id): UrlPath<String>) -> Vec<u8> {
        std::fs::read(fake.dir.join(format!("{id}.mp4"))).unwrap_or_default()
    }

    fn quick_timing() -> VideoTiming {
        VideoTiming {
            first_poll: Duration::from_millis(10),
            poll: Duration::from_millis(15),
            ..VideoTiming::default()
        }
    }

    async fn engine_at(endpoint: HttpEndpoint, timing: VideoTiming) -> SglangVideoEngine {
        let mut options = SglangVideoOptions::new(endpoint);
        options.timing = timing;
        options.startup_deadline = Duration::from_secs(10);
        let (engine, worker) = SglangVideoEngine::connect(options).await.unwrap();
        assert_eq!(worker.model_input, ModelInput::Text);
        assert_eq!(worker.endpoint_types, "videos");
        engine
    }

    async fn run_job(engine: &SglangVideoEngine, request: Value) -> Vec<Value> {
        let stream = engine
            .generate(request, GenerateContext::new(mock_context(), None))
            .await
            .unwrap();
        stream.map(|item| item.unwrap()).collect().await
    }

    /// The reports among a job's items, and its other items.
    fn split_reports(items: &[Value]) -> (Vec<VideoJobEvent>, Vec<&Value>) {
        let (reports, results): (Vec<&Value>, Vec<&Value>) = items
            .iter()
            .partition(|item| item.get("_dynamo_annotated") == Some(&json!(true)));
        let reports = reports
            .into_iter()
            .map(|item| {
                assert_eq!(item["event"], VIDEO_JOB_ANNOTATION);
                serde_json::from_str(item["comment"][0].as_str().unwrap()).unwrap()
            })
            .collect();
        (reports, results)
    }

    #[tokio::test]
    async fn a_job_yields_its_id_its_progress_and_the_clip_path() {
        let (fake, endpoint) = FakeSglang::start(Script::default()).await;
        let engine = engine_at(endpoint, quick_timing()).await;
        let config = engine.start(0).await.unwrap();
        assert_eq!(config.model, "/models/fake-video");
        assert_eq!(config.served_model_name.as_deref(), Some(MODEL));
        assert!(config.llm.is_none());

        let items = run_job(
            &engine,
            json!({
                "model": MODEL, "prompt": "a cat", "response_format": "url", "size": "64x64",
                "nvext": {"annotations": [VIDEO_JOB_ANNOTATION]},
            }),
        )
        .await;
        let (reports, results) = split_reports(&items);
        assert_eq!(
            reports[0],
            VideoJobEvent {
                id: "video_0000".to_owned(),
                status: "queued".to_owned(),
                progress: 0,
            }
        );
        assert!(
            reports
                .iter()
                .any(|report| report.status == "in_progress" && report.progress == 50)
        );
        assert_eq!(results.len(), 1, "the result is the one data item");
        assert!(items.last().unwrap().get("_dynamo_annotated").is_none());
        let completed = items.last().unwrap();
        assert_eq!(completed["status"], "completed");
        assert_eq!(completed["progress"], 100);
        assert_eq!(completed["inference_time_s"], 1.5);
        assert_eq!(completed["peak_memory_mb"], 1024.0);
        let clip = fake.dir.join("video_0000.mp4");
        assert_eq!(
            completed["data"][0]["url"],
            url::Url::from_file_path(&clip).unwrap().as_str()
        );
        assert_eq!(completed["data"][0]["output_format"], "mp4");
        engine.cleanup().await.unwrap();
        engine.cleanup().await.unwrap();
    }

    #[tokio::test]
    async fn without_a_request_for_reports_the_result_is_the_only_item() {
        let (_fake, endpoint) = FakeSglang::start(Script::default()).await;
        let engine = engine_at(endpoint, quick_timing()).await;
        let items = run_job(
            &engine,
            json!({
                "model": MODEL, "prompt": "a cat", "response_format": "url",
                "nvext": {"annotations": ["request_id"]},
            }),
        )
        .await;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["id"], "video_0000");
        assert_eq!(items[0]["status"], "completed");
    }

    #[tokio::test]
    async fn without_url_delivery_the_clip_bytes_are_returned() {
        let (_fake, endpoint) = FakeSglang::start(Script::default()).await;
        let engine = engine_at(endpoint, quick_timing()).await;
        let items = run_job(&engine, json!({"model": MODEL, "prompt": "a cat"})).await;
        let completed = items.last().unwrap();
        assert_eq!(
            completed["data"][0]["b64_json"],
            base64::engine::general_purpose::STANDARD.encode(CLIP)
        );
    }

    #[tokio::test]
    async fn a_failed_job_ends_with_a_failed_item() {
        let (_fake, endpoint) = FakeSglang::start(Script {
            fail: true,
            ..Script::default()
        })
        .await;
        let engine = engine_at(endpoint, quick_timing()).await;
        let items = run_job(&engine, json!({"model": MODEL, "prompt": "a cat"})).await;
        let failed = items.last().unwrap();
        assert_eq!(failed["status"], "failed");
        assert_eq!(failed["id"], "video_0000");
        assert!(
            failed["error"]
                .as_str()
                .unwrap()
                .contains("Video generation failed"),
            "{failed}"
        );
    }

    #[tokio::test]
    async fn a_cancelled_request_deletes_its_job() {
        let script = Script {
            run: Duration::from_secs(5),
            ..Script::default()
        };
        let (fake, endpoint) = FakeSglang::start(script).await;
        let engine = engine_at(endpoint, quick_timing()).await;
        let ctx = mock_context();
        let mut stream = engine
            .generate(
                json!({
                    "model": MODEL, "prompt": "a cat",
                    "nvext": {"annotations": [VIDEO_JOB_ANNOTATION]},
                }),
                GenerateContext::new(ctx.clone(), None),
            )
            .await
            .unwrap();
        let accepted = stream.next().await.unwrap().unwrap();
        let (reports, _) = split_reports(std::slice::from_ref(&accepted));
        assert_eq!(reports[0].status, "queued");
        ctx.stop_generating();
        let rest: Vec<_> = tokio::time::timeout(Duration::from_secs(2), stream.collect::<Vec<_>>())
            .await
            .unwrap();
        assert!(rest.is_empty(), "{rest:?}");
        assert_eq!(fake.deletes.load(Ordering::Relaxed), 1);
        assert!(!fake.running("video_0000"));
        // `abort` after the stream's own cancel sends nothing more.
        engine.abort(ctx).await;
        assert_eq!(fake.deletes.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_dropped_stream_deletes_its_running_job() {
        let script = Script {
            run: Duration::from_secs(5),
            ..Script::default()
        };
        let (fake, endpoint) = FakeSglang::start(script).await;
        let engine = engine_at(endpoint, quick_timing()).await;
        let mut stream = engine
            .generate(
                json!({
                    "model": MODEL, "prompt": "a cat",
                    "nvext": {"annotations": [VIDEO_JOB_ANNOTATION]},
                }),
                GenerateContext::new(mock_context(), None),
            )
            .await
            .unwrap();
        // The report: SGLang accepted the job.
        stream.next().await.unwrap().unwrap();
        drop(stream);
        for _ in 0..100 {
            if fake.deletes.load(Ordering::Relaxed) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(fake.deletes.load(Ordering::Relaxed), 1);
        assert!(engine.inner.jobs.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn the_engine_meets_the_raw_engine_contract() {
        let (_fake, endpoint) = FakeSglang::start(Script::default()).await;
        let mut engines = vec![
            engine_at(endpoint.clone(), quick_timing()).await,
            engine_at(endpoint, quick_timing()).await,
        ];
        run_raw_conformance(move || engines.pop().unwrap())
            .await
            .unwrap();
    }

    /// With the output watch, the engine reads a job's status about when SGLang ends it, and a
    /// few times only once it learned SGLang's delay; a reader of the clip holds the reads back.
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reads_are_timed_by_the_clip() {
        let script = Script {
            run: Duration::from_millis(40),
            finish: Duration::from_millis(20),
            validate: true,
            ..Script::default()
        };
        let (fake, endpoint) = FakeSglang::start(script).await;
        // The delays learned from the clip, not the aim: with the aim on, the delay after the
        // reader's close is the aim, which a miss caps at the confirm interval. The aim has its
        // own tests.
        let timing = VideoTiming {
            aim_miss_pct: 0,
            ..quick_timing()
        };
        let engine = engine_at(endpoint, timing).await;
        assert!(engine.inner.watch_active());
        let mut lags = Vec::new();
        for n in 0..6 {
            let stream = engine
                .generate(
                    json!({"model": MODEL, "prompt": "a cat", "response_format": "url"}),
                    GenerateContext::new(mock_context(), None),
                )
                .await
                .unwrap();
            let items: Vec<Value> = stream.map(|item| item.unwrap()).collect().await;
            let received = std::time::Instant::now();
            assert_eq!(items.last().unwrap()["status"], "completed");
            let id = format!("video_{n:04}");
            let jobs = fake.jobs.lock().unwrap();
            lags.push((
                received.duration_since(jobs.ended_at[&id]),
                jobs.reads_after_close[&id],
            ));
        }
        let (after_write, after_read) = {
            let learned = engine.inner.learned.lock().unwrap();
            (learned.after_write(), learned.after_read())
        };
        // The first job reads from the close on; later ones wait for the reader, then the end.
        assert!(lags[0].1 >= 5, "{lags:?}");
        for (lag, reads) in &lags[2..] {
            assert!(*lag < Duration::from_millis(5), "{lags:?}");
            assert!(*reads <= 4, "{lags:?}");
        }
        assert!(after_write >= Duration::from_millis(10), "{after_write:?}");
        assert!(after_read >= Duration::from_millis(3), "{after_read:?}");
    }

    /// Once every job's clip was read back before the job ended, no status read comes between
    /// a clip's write and its reader, however late the reader comes; with the switch off, the
    /// reads start at the learned delay and run into a late reader.
    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_reads_wait_for_the_reader_every_job_had() {
        let script = Script {
            run: Duration::from_millis(30),
            finish: Duration::from_millis(10),
            validate: true,
            late_reader: Duration::from_millis(15),
            ..Script::default()
        };
        for expect_reader in [true, false] {
            let (fake, endpoint) = FakeSglang::start(script).await;
            let timing = VideoTiming {
                expect_reader,
                ..quick_timing()
            };
            let engine = engine_at(endpoint, timing).await;
            assert!(engine.inner.watch_active());
            let mut early = Vec::new();
            for n in 0..8 {
                let items = run_job(
                    &engine,
                    json!({"model": MODEL, "prompt": "a cat", "response_format": "url"}),
                )
                .await;
                assert_eq!(items.last().unwrap()["status"], "completed");
                let id = format!("video_{n:04}");
                let jobs = fake.jobs.lock().unwrap();
                early.push(jobs.reads_before_reader.get(&id).copied().unwrap_or(0));
            }
            // Job 0 has nothing learned and reads from the clip's close on.
            assert!(early[0] > 0, "{early:?}");
            if expect_reader {
                assert!(early[1..].iter().all(|&reads| reads == 0), "{early:?}");
            } else {
                // The late readers of jobs 3, 5 and 7 come 15 ms after the learned delay.
                let late: u32 = [3, 5, 7].iter().map(|&n| early[n]).sum();
                assert!(late >= 6, "{early:?}");
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn the_precise_timer_wakes_well_inside_a_millisecond() {
        let timer = watch::PreciseTimer::new().unwrap().unwrap();
        let mut late = Vec::new();
        for _ in 0..10 {
            let deadline = Instant::now() + Duration::from_micros(700);
            timer.sleep_until(deadline).await.unwrap();
            let woke = Instant::now();
            assert!(woke >= deadline);
            late.push(woke - deadline);
        }
        late.sort();
        // Tokio's own timer wakes at its next millisecond tick or later; the kernel timer within
        // tens of microseconds on an idle machine. The median leaves room for a loaded one.
        assert!(late[5] < Duration::from_micros(500), "{late:?}");
        // A wait that was given up leaves no expiry behind for the next: one poll arms the timer,
        // dropping the wait abandons it, and its expiry then comes and goes unread.
        {
            let given_up = timer.sleep_until(Instant::now() + Duration::from_millis(20));
            futures::pin_mut!(given_up);
            assert!(futures::poll!(given_up.as_mut()).is_pending());
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
        let deadline = Instant::now() + Duration::from_millis(2);
        timer.sleep_until(deadline).await.unwrap();
        assert!(Instant::now() >= deadline);
    }

    #[test]
    fn the_request_keeps_the_clients_fields_and_drops_dynamos() {
        let request = json!({
            "model": "m",
            "prompt": "p",
            "seconds": 4,
            "size": "1280x720",
            "user": null,
            "response_format": "url",
            "stream": false,
            "nvext": {"annotations": []},
            "extra_args": {"media_passthrough": {"num_frames": 81, "size": "832x480"}},
        });
        let body = engine_request(&request, "served").unwrap();
        assert_eq!(
            Value::Object(body),
            json!({"model": "m", "prompt": "p", "seconds": 4, "size": "832x480", "num_frames": 81})
        );
        let body = engine_request(&json!({"prompt": "p"}), "served").unwrap();
        assert_eq!(body["model"], "served");
        assert!(engine_request(&json!({"model": "m"}), "served").is_err());
        assert!(engine_request(&json!("p"), "served").is_err());
    }

    #[test]
    fn the_served_model_is_sglangs_first() {
        let models = json!({"object": "list", "data": [{"id": "MiniMaxAI/MiniMax-H3"}]});
        assert_eq!(served_model(&models).unwrap(), "MiniMaxAI/MiniMax-H3");
        assert!(served_model(&json!({"data": []})).is_err());
    }

    #[test]
    fn progress_stays_below_100_while_the_job_runs() {
        assert_eq!(job_progress(&json!({"progress": 100})), 99);
        assert_eq!(job_progress(&json!({"progress": 42.7})), 42);
        assert_eq!(job_progress(&json!({"progress": -3})), 0);
        assert_eq!(job_progress(&json!({})), 0);
    }

    fn event(kind: watch::FileEventKind, at: Instant) -> watch::FileEvent {
        watch::FileEvent { kind, at }
    }

    #[test]
    fn the_first_read_waits_for_the_learned_delay_and_any_reader() {
        use watch::FileEventKind::*;
        let t = Instant::now();
        let ms = Duration::from_millis;
        let on = VideoTiming::default();
        let no_reader = VideoTiming {
            expect_reader: false,
            ..VideoTiming::default()
        };
        let off = VideoTiming {
            learn: false,
            ..VideoTiming::default()
        };
        let mut learned = Learned::default();
        let mut clip = Clip::default();
        assert_eq!(clip.earliest_end(&learned, &on), None);
        clip.observe(event(Opened, t));
        clip.observe(event(WriteClosed, t + ms(1)));
        // Nothing learned yet: read at the close.
        assert_eq!(clip.earliest_end(&learned, &on), Some(t + ms(1)));
        // A reader holds the reads back until it closes the clip, or for READER_HOLD.
        clip.observe(event(Opened, t + ms(5)));
        assert_eq!(
            clip.earliest_end(&learned, &on),
            Some(t + ms(5) + READER_HOLD)
        );
        clip.observe(event(ReadClosed, t + ms(7)));
        assert_eq!(clip.earliest_end(&learned, &on), Some(t + ms(7)));

        // The job ended by a read sent 12 ms after the write, 6 ms after the read.
        assert!(!learned.expects_reader());
        learned.record(&clip, t + ms(13));
        assert_eq!(learned.after_write(), ms(12) - WRITE_GUARD);
        assert_eq!(learned.after_read(), ms(6) - READ_GUARD);
        assert!(learned.expects_reader());
        let mut next = Clip::default();
        next.observe(event(WriteClosed, t));
        // The job had a reader before it ended: the next waits for its reader, up to READER_WAIT.
        assert_eq!(next.earliest_end(&learned, &on), Some(t + READER_WAIT));
        assert_eq!(
            next.earliest_end(&learned, &no_reader),
            Some(t + ms(12) - WRITE_GUARD)
        );
        assert_eq!(next.earliest_end(&learned, &off), Some(t));
        next.observe(event(Opened, t + ms(9)));
        next.observe(event(ReadClosed, t + ms(9)));
        assert_eq!(
            next.earliest_end(&learned, &on),
            Some(t + ms(15) - READ_GUARD)
        );
        // A shorter delay is learned at once.
        learned.record(&next, t + ms(10));
        assert_eq!(learned.after_write(), ms(10) - WRITE_GUARD);
        assert_eq!(learned.after_read(), ms(1) - READ_GUARD);
        // A job that ended without a reader stops the wait for one.
        let mut unread = Clip::default();
        unread.observe(event(WriteClosed, t));
        learned.record(&unread, t + ms(11));
        assert!(!learned.expects_reader());
        assert_eq!(
            unread.earliest_end(&learned, &on),
            Some(t + ms(10) - WRITE_GUARD)
        );
        // Only the last LEARNED_JOBS jobs count.
        for _ in 0..LEARNED_JOBS {
            learned.record(&clip, t + ms(13));
        }
        assert_eq!(learned.after_write(), ms(12) - WRITE_GUARD);
        assert!(learned.expects_reader());
    }

    #[test]
    fn an_aimed_read_moves_the_aim() {
        use watch::FileEventKind::*;
        let ms = Duration::from_millis;
        let t = Instant::now();
        let mut learned = Learned::default();
        let mut clip = Clip::default();
        clip.observe(event(WriteClosed, t));
        clip.observe(event(Opened, t + ms(8)));
        clip.observe(event(ReadClosed, t + ms(13)));
        // Nothing learned yet: no read is aimed.
        assert_eq!(learned.aim_delay(), None);
        // Before any aimed read: the shortest delay seen, less the guard.
        learned.record(&clip, t + ms(14));
        assert_eq!(learned.after_read(), ms(1) - READ_GUARD);
        assert_eq!(learned.aim_delay(), Some(ms(1) - READ_GUARD));
        // A miss moves the aim a step later, up to the cap.
        learned.aim(false, 10, ms(1));
        assert_eq!(learned.after_read(), ms(1) - READ_GUARD + AIM_STEP);
        learned.aim(false, 10, ms(1));
        learned.aim(false, 10, ms(1));
        assert_eq!(learned.after_read(), ms(1));
        // A hit moves it earlier by a ninth of a step at 10 percent, never below zero.
        learned.aim(true, 10, ms(1));
        assert_eq!(learned.after_read(), ms(1) - AIM_STEP / 9);
        for _ in 0..100 {
            learned.aim(true, 10, ms(1));
        }
        assert_eq!(learned.after_read(), Duration::ZERO);
        // The aim, not the shortest delay seen, times the reads from now on.
        learned.record(&clip, t + ms(16));
        assert_eq!(
            clip.earliest_end(&learned, &VideoTiming::default()),
            Some(t + ms(13))
        );
    }

    #[test]
    fn the_aim_settles_where_its_share_of_reads_miss() {
        let cap = Duration::from_millis(1);
        let mut learned = Learned::default();
        // SGLang ends each job 100-500 us after the reader's close, in a fixed pseudo-random order.
        let mut seed = 12345u64;
        let mut misses = 0;
        for i in 0..4000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let end = Duration::from_micros(100 + (seed >> 33) % 400);
            let ended = learned.after_read() >= end;
            if i >= 2000 && !ended {
                misses += 1;
            }
            learned.aim(ended, 10, cap);
        }
        assert!(
            (100..=300).contains(&misses),
            "{misses} of 2000 aimed reads missed"
        );
        assert!(
            learned.after_read() > Duration::from_micros(400),
            "{:?}",
            learned.after_read()
        );
    }

    #[test]
    fn timing_comes_from_the_environment() {
        // One test owns these variables.
        unsafe {
            std::env::set_var("DYN_SGLANG_VIDEO_CONFIRM_US", "500");
            std::env::set_var("DYN_SGLANG_VIDEO_LEARN", "0");
            std::env::set_var("DYN_SGLANG_VIDEO_POLL_MS", "40");
            std::env::set_var("DYN_SGLANG_VIDEO_EXPECT_READER", "off");
            std::env::set_var("DYN_SGLANG_VIDEO_AIM_MISS_PCT", "20");
        }
        let timing = VideoTiming::from_env().unwrap();
        assert_eq!(timing.aim_miss_pct, 20);
        assert_eq!(timing.confirm, Duration::from_micros(500));
        assert!(!timing.learn);
        assert!(!timing.expect_reader);
        assert_eq!(timing.poll, Duration::from_millis(40));
        assert_eq!(timing.first_poll, VideoTiming::default().first_poll);
        unsafe { std::env::set_var("DYN_SGLANG_VIDEO_AIM_MISS_PCT", "60") };
        assert!(VideoTiming::from_env().is_err());
        unsafe { std::env::set_var("DYN_SGLANG_VIDEO_AIM_MISS_PCT", "0") };
        assert_eq!(VideoTiming::from_env().unwrap().aim_miss_pct, 0);
        unsafe { std::env::set_var("DYN_SGLANG_VIDEO_LEARN", "maybe") };
        assert!(VideoTiming::from_env().is_err());
        unsafe {
            std::env::remove_var("DYN_SGLANG_VIDEO_CONFIRM_US");
            std::env::remove_var("DYN_SGLANG_VIDEO_LEARN");
            std::env::remove_var("DYN_SGLANG_VIDEO_POLL_MS");
            std::env::remove_var("DYN_SGLANG_VIDEO_EXPECT_READER");
            std::env::remove_var("DYN_SGLANG_VIDEO_AIM_MISS_PCT");
        }
    }
}
