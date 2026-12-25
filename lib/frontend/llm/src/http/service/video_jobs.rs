// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Video jobs for `POST /v1/videos`, served as the OpenAI Videos API serves them: the POST
//! answers with a `queued` job (or with the worker's result, when it comes within
//! [`ACCEPT_WAIT`]), and the client reads the job (`GET /v1/videos/{id}`), downloads its clip
//! (`GET /v1/videos/{id}/content`), lists jobs (`GET /v1/videos`) and deletes one
//! (`DELETE /v1/videos/{id}`). The store is in memory and belongs to one frontend.
//!
//! The frontend asks the worker for `video_job` reports
//! (`dynamo_frontend_protocols::worker::video_job`). A worker that sends them has the POST
//! answered as soon as its engine accepts the job, under the engine's own job id, and keeps the
//! job's status and progress current until the job ends. Without them the job is named with the
//! request id and reads `queued` until it ends.
//!
//! Off unless `DYN_VIDEO_JOBS` is truthy. `POST /v1/videos/sync` never stores a job.
//! - `DYN_VIDEO_STATUS_WAIT_MS`: `GET /v1/videos/{id}` on an unfinished job waits up to this
//!   long and answers as soon as the job ends (long poll). 0, the default, answers at once.
//! - `DYN_VIDEO_JOBS_MAX_BYTES` / `DYN_VIDEO_JOBS_MAX_JOBS` bound the store. The oldest
//!   finished jobs are evicted first.
//! - `DYN_VIDEO_JOBS_FILE_ROOT`: workers on the same host hand the clip over as a `file://`
//!   URL under this directory instead of base64, and the content route streams that file.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use bytes::Bytes;
use dynamo_runtime::config::env_is_truthy;
use tokio::sync::watch;

use dynamo_frontend_protocols::openai::videos::NvVideosResponse;

const ENV_JOBS: &str = "DYN_VIDEO_JOBS";
const ENV_STATUS_WAIT_MS: &str = "DYN_VIDEO_STATUS_WAIT_MS";
const ENV_MAX_BYTES: &str = "DYN_VIDEO_JOBS_MAX_BYTES";
const ENV_MAX_JOBS: &str = "DYN_VIDEO_JOBS_MAX_JOBS";
const ENV_FILE_ROOT: &str = "DYN_VIDEO_JOBS_FILE_ROOT";

const DEFAULT_MAX_BYTES: usize = 8 << 30;
const DEFAULT_MAX_JOBS: usize = 1024;
/// Below common client read timeouts (30 s).
const MAX_STATUS_WAIT: Duration = Duration::from_secs(25);
/// How long `POST` waits for the worker's answer before it answers with a `queued` job.
pub(super) const ACCEPT_WAIT: Duration = Duration::from_secs(1);

/// One job as a client sees it: the job object, and its clip once it completed, in memory
/// or in the worker's hand-off file.
#[derive(Clone, Debug)]
pub(super) struct JobState {
    pub response: NvVideosResponse,
    pub content: Option<Bytes>,
    pub content_file: Option<Arc<MediaFile>>,
    pub content_type: &'static str,
}

impl JobState {
    pub fn new(response: NvVideosResponse) -> Self {
        Self {
            response,
            content: None,
            content_file: None,
            content_type: "video/mp4",
        }
    }

    pub fn is_terminal(&self) -> bool {
        is_terminal_status(&self.response.status)
    }

    fn size(&self) -> usize {
        self.content.as_ref().map_or(0, Bytes::len)
            + self
                .content_file
                .as_ref()
                .map_or(0, |file| file.len as usize)
    }
}

/// A worker's hand-off file. It is removed when no job state or download holds it.
#[derive(Debug)]
pub(super) struct MediaFile {
    pub path: PathBuf,
    pub len: u64,
}

impl Drop for MediaFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Whether `id` can name a job: a non-empty path segment of at most 128 ASCII letters, digits,
/// `-` and `_`.
pub(super) fn is_job_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub(super) fn is_terminal_status(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "cancelled")
}

/// MIME type of a container format a worker reports.
pub(super) fn content_type(output_format: &str) -> &'static str {
    match output_format {
        "webm" => "video/webm",
        "gif" => "image/gif",
        "mov" => "video/quicktime",
        _ => "video/mp4",
    }
}

struct Entry {
    tx: watch::Sender<Arc<JobState>>,
    size: usize,
    /// Creation order, for listing.
    seq: u64,
    /// Kills the request of a job that is still running, when the job is deleted.
    cancel: Option<Cancel>,
}

type Cancel = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Inner {
    jobs: HashMap<String, Entry>,
    /// Insertion order, for eviction. May name jobs already removed.
    order: VecDeque<String>,
    bytes: usize,
    next_seq: u64,
}

pub(super) struct VideoJobs {
    pub status_wait: Duration,
    /// Directory of same-host `file://` hand-offs, canonical.
    pub file_root: Option<PathBuf>,
    max_bytes: usize,
    max_jobs: usize,
    inner: Mutex<Inner>,
}

static VIDEO_JOBS: LazyLock<Result<Option<VideoJobs>, String>> = LazyLock::new(VideoJobs::from_env);

/// The store, when `DYN_VIDEO_JOBS` is on and its configuration is valid.
pub(super) fn video_jobs() -> Option<&'static VideoJobs> {
    VIDEO_JOBS.as_ref().ok().and_then(Option::as_ref)
}

/// Read the configuration at startup, so an invalid value fails there.
pub(super) fn validate_config() -> anyhow::Result<()> {
    match VIDEO_JOBS.as_ref() {
        Ok(Some(jobs)) => {
            tracing::info!(
                status_wait_ms = jobs.status_wait.as_millis() as u64,
                file_root = ?jobs.file_root,
                max_bytes = jobs.max_bytes,
                max_jobs = jobs.max_jobs,
                "video job store enabled"
            );
            Ok(())
        }
        Ok(None) => Ok(()),
        Err(message) => Err(anyhow::anyhow!(message.clone())),
    }
}

fn env_number(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        value => value
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .ok_or_else(|| format!("{name} must be a non-negative integer")),
    }
}

impl VideoJobs {
    fn from_env() -> Result<Option<Self>, String> {
        if !env_is_truthy(ENV_JOBS) {
            return Ok(None);
        }
        let status_wait_ms = env_number(ENV_STATUS_WAIT_MS, 0)?;
        let max_bytes = env_number(ENV_MAX_BYTES, DEFAULT_MAX_BYTES)?;
        let max_jobs = env_number(ENV_MAX_JOBS, DEFAULT_MAX_JOBS)?;
        if max_jobs == 0 {
            return Err(format!("{ENV_MAX_JOBS} must be at least 1"));
        }
        let file_root = match std::env::var_os(ENV_FILE_ROOT).filter(|v| !v.is_empty()) {
            Some(root) => Some(
                std::fs::canonicalize(&root)
                    .map_err(|e| format!("{ENV_FILE_ROOT} {}: {e}", Path::new(&root).display()))?,
            ),
            None => None,
        };
        let status_wait = Duration::from_millis(status_wait_ms as u64).min(MAX_STATUS_WAIT);
        Ok(Some(Self::new(status_wait, file_root, max_bytes, max_jobs)))
    }

    pub fn new(
        status_wait: Duration,
        file_root: Option<PathBuf>,
        max_bytes: usize,
        max_jobs: usize,
    ) -> Self {
        Self {
            status_wait,
            file_root,
            max_bytes,
            max_jobs,
            inner: Mutex::new(Inner::default()),
        }
    }

    /// Create or replace a job. Watchers of the job see the new state at once.
    pub fn put(&self, id: &str, state: JobState) {
        let mut inner = self.inner.lock().expect("video job store poisoned");
        self.put_locked(&mut inner, id, state);
    }

    /// Create a job unless a job has this id. Returns whether it was created.
    pub fn put_new(&self, id: &str, state: JobState) -> bool {
        let mut inner = self.inner.lock().expect("video job store poisoned");
        if inner.jobs.contains_key(id) {
            return false;
        }
        self.put_locked(&mut inner, id, state);
        true
    }

    fn put_locked(&self, inner: &mut Inner, id: &str, state: JobState) {
        let size = state.size();
        let state = Arc::new(state);
        let old_size = inner.jobs.get_mut(id).map(|entry| {
            let old = entry.size;
            entry.size = size;
            entry.tx.send_replace(state.clone());
            old
        });
        match old_size {
            Some(old) => inner.bytes = inner.bytes - old + size,
            None => {
                let (tx, _rx) = watch::channel(state);
                let seq = inner.next_seq;
                inner.next_seq += 1;
                inner.jobs.insert(
                    id.to_string(),
                    Entry {
                        tx,
                        size,
                        seq,
                        cancel: None,
                    },
                );
                inner.order.push_back(id.to_string());
                inner.bytes += size;
            }
        }
        self.evict(inner, id);
    }

    /// Apply a worker's report to an unfinished job: its status and progress. A job that
    /// ended, or that was deleted, stays as it is.
    pub fn report(&self, id: &str, status: &str, progress: i32) {
        let inner = self.inner.lock().expect("video job store poisoned");
        let Some(entry) = inner.jobs.get(id) else {
            return;
        };
        let current = entry.tx.borrow().clone();
        if current.is_terminal()
            || (current.response.status == status && current.response.progress == progress)
        {
            return;
        }
        let mut next = JobState::clone(&current);
        next.response.status = status.to_string();
        next.response.progress = progress;
        entry.tx.send_replace(Arc::new(next));
    }

    /// Update a job only if it is still in the store, so a job deleted while it ran stays
    /// deleted. Returns whether it was there.
    pub fn update(&self, id: &str, state: JobState) -> bool {
        let size = state.size();
        let terminal = state.is_terminal();
        let mut inner = self.inner.lock().expect("video job store poisoned");
        let Some(entry) = inner.jobs.get_mut(id) else {
            return false;
        };
        let old = entry.size;
        entry.size = size;
        if terminal {
            entry.cancel = None;
        }
        entry.tx.send_replace(Arc::new(state));
        inner.bytes = inner.bytes - old + size;
        self.evict(&mut inner, id);
        true
    }

    /// Register how to cancel a running job's request. A job deleted before this is cancelled
    /// at once; a finished one needs nothing.
    pub fn set_cancel(&self, id: &str, cancel: impl FnOnce() + Send + 'static) {
        let mut inner = self.inner.lock().expect("video job store poisoned");
        match inner.jobs.get_mut(id) {
            Some(entry) => {
                if !entry.tx.borrow().is_terminal() {
                    entry.cancel = Some(Box::new(cancel));
                }
            }
            None => {
                drop(inner);
                cancel();
            }
        }
    }

    /// Every job's current state, oldest first.
    pub fn list(&self) -> Vec<Arc<JobState>> {
        let inner = self.inner.lock().expect("video job store poisoned");
        let mut jobs: Vec<(u64, Arc<JobState>)> = inner
            .jobs
            .values()
            .map(|entry| (entry.seq, entry.tx.borrow().clone()))
            .collect();
        jobs.sort_unstable_by_key(|(seq, _)| *seq);
        jobs.into_iter().map(|(_, state)| state).collect()
    }

    /// Evict the oldest finished jobs, never `keep`, until the store is within its bounds.
    fn evict(&self, inner: &mut Inner, keep: &str) {
        let mut scanned = 0;
        while (inner.bytes > self.max_bytes || inner.jobs.len() > self.max_jobs)
            && scanned < inner.order.len()
        {
            let Some(id) = inner.order.pop_front() else {
                break;
            };
            let evictable = id != keep
                && inner
                    .jobs
                    .get(&id)
                    .is_some_and(|entry| entry.tx.borrow().is_terminal());
            if evictable {
                if let Some(entry) = inner.jobs.remove(&id) {
                    inner.bytes -= entry.size;
                    tracing::debug!(job_id = %id, bytes = entry.size, "evicted video job");
                }
                scanned = 0;
            } else if inner.jobs.contains_key(&id) {
                inner.order.push_back(id);
                scanned += 1;
            }
        }
    }

    /// Take over a worker's `file://` clip without reading it. The file must lie under the
    /// configured root.
    pub async fn adopt_local_file(&self, url: &str) -> Result<MediaFile, String> {
        let root = self
            .file_root
            .as_deref()
            .ok_or_else(|| format!("worker sent {url} but {ENV_FILE_ROOT} is not set"))?;
        let path = url
            .strip_prefix("file://")
            .ok_or_else(|| format!("not a file URL: {url}"))?;
        let path = tokio::fs::canonicalize(path)
            .await
            .map_err(|e| format!("worker file {path}: {e}"))?;
        if !path.starts_with(root) {
            return Err(format!(
                "worker file {} is outside {}",
                path.display(),
                root.display()
            ));
        }
        let len = tokio::fs::metadata(&path)
            .await
            .map_err(|e| format!("worker file {}: {e}", path.display()))?
            .len();
        Ok(MediaFile { path, len })
    }

    /// Whether the job is in the store.
    pub fn contains(&self, id: &str) -> bool {
        let inner = self.inner.lock().expect("video job store poisoned");
        inner.jobs.contains_key(id)
    }

    pub fn watch(&self, id: &str) -> Option<watch::Receiver<Arc<JobState>>> {
        let inner = self.inner.lock().expect("video job store poisoned");
        inner.jobs.get(id).map(|entry| entry.tx.subscribe())
    }

    /// The job's state, after waiting up to `status_wait` for it to end.
    pub async fn status(&self, id: &str) -> Option<Arc<JobState>> {
        let mut rx = self.watch(id)?;
        if !self.status_wait.is_zero() && !rx.borrow().is_terminal() {
            let _ = tokio::time::timeout(self.status_wait, rx.wait_for(|s| s.is_terminal())).await;
        }
        let state = rx.borrow().clone();
        Some(state)
    }

    /// Remove a job. A running job's request is cancelled, and its result is dropped when it
    /// comes.
    pub fn remove(&self, id: &str) -> Option<Arc<JobState>> {
        let mut inner = self.inner.lock().expect("video job store poisoned");
        let entry = inner.jobs.remove(id)?;
        inner.bytes -= entry.size;
        drop(inner);
        if let Some(cancel) = entry.cancel {
            cancel();
        }
        let state = entry.tx.borrow().clone();
        Some(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn job(id: &str, status: &str, bytes: usize) -> JobState {
        let mut response = NvVideosResponse::empty();
        response.id = id.to_string();
        response.status = status.to_string();
        let mut state = JobState::new(response);
        state.content = (bytes > 0).then(|| Bytes::from(vec![0u8; bytes]));
        state
    }

    fn store(max_bytes: usize) -> VideoJobs {
        VideoJobs::new(Duration::ZERO, None, max_bytes, 10)
    }

    fn counter() -> (Arc<AtomicUsize>, impl FnOnce() + Send + 'static) {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        (calls, move || {
            seen.fetch_add(1, Ordering::SeqCst);
        })
    }

    #[tokio::test]
    async fn adopted_file_counts_and_is_removed_with_its_job() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let path = root.join("clip.mp4");
        std::fs::write(&path, vec![1u8; 25]).unwrap();
        let jobs = VideoJobs::new(Duration::ZERO, Some(root.clone()), 1 << 20, 8);
        let outside = tempfile::NamedTempFile::new().unwrap();
        let outside_url = format!("file://{}", outside.path().display());
        assert!(jobs.adopt_local_file(&outside_url).await.is_err());
        let file = jobs
            .adopt_local_file(&format!("file://{}", path.display()))
            .await
            .unwrap();
        assert_eq!(file.len, 25);
        let mut state = job("j", "completed", 0);
        state.content_file = Some(Arc::new(file));
        jobs.put("j", state);
        assert_eq!(jobs.inner.lock().unwrap().bytes, 25);
        jobs.remove("j");
        assert!(!path.exists());
    }

    #[test]
    fn evicts_oldest_finished_jobs_first() {
        let jobs = store(100);
        jobs.put("a", job("a", "completed", 60));
        jobs.put("b", job("b", "queued", 0));
        jobs.put("c", job("c", "completed", 60));
        assert!(jobs.watch("a").is_none(), "a should be evicted");
        assert!(jobs.watch("b").is_some(), "queued jobs stay");
        assert!(jobs.watch("c").is_some(), "the job just stored stays");
    }

    #[tokio::test]
    async fn held_status_answers_when_the_job_ends() {
        let jobs = Arc::new(VideoJobs::new(Duration::from_secs(20), None, 1000, 10));
        jobs.put("j", job("j", "queued", 0));
        let reader = tokio::spawn({
            let jobs = jobs.clone();
            async move { jobs.status("j").await.unwrap() }
        });
        // Wait until the reader holds the job, then finish it.
        tokio::time::timeout(Duration::from_secs(5), async {
            while jobs.inner.lock().unwrap().jobs["j"].tx.receiver_count() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        jobs.put("j", job("j", "completed", 10));
        let state = tokio::time::timeout(Duration::from_secs(5), reader)
            .await
            .expect("the held GET must answer when the job ends, not after its 20 s hold")
            .unwrap();
        assert_eq!(state.response.status, "completed");
    }

    #[test]
    fn a_deleted_job_is_not_recreated_when_it_ends() {
        let jobs = store(1000);
        jobs.put("j", job("j", "queued", 0));
        assert!(jobs.remove("j").is_some());
        assert!(!jobs.update("j", job("j", "completed", 40)));
        assert!(jobs.watch("j").is_none());
        assert!(jobs.list().is_empty());
    }

    #[test]
    fn delete_cancels_only_a_running_job() {
        let jobs = store(1000);
        jobs.put("running", job("running", "queued", 0));
        let (cancelled, cancel) = counter();
        jobs.set_cancel("running", cancel);
        assert!(jobs.contains("running"));
        jobs.remove("running").unwrap();
        assert_eq!(cancelled.load(Ordering::SeqCst), 1);
        assert!(!jobs.contains("running"));

        jobs.put("gone", job("gone", "queued", 0));
        jobs.remove("gone").unwrap();
        let (late, cancel) = counter();
        jobs.set_cancel("gone", cancel);
        assert_eq!(
            late.load(Ordering::SeqCst),
            1,
            "deleted before registration"
        );

        jobs.put("done", job("done", "queued", 0));
        let (finished, cancel) = counter();
        jobs.set_cancel("done", cancel);
        assert!(jobs.update("done", job("done", "completed", 10)));
        jobs.remove("done").unwrap();
        assert_eq!(finished.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn list_is_in_creation_order() {
        let jobs = store(1000);
        for id in ["a", "b", "c"] {
            jobs.put(id, job(id, "queued", 0));
        }
        assert!(jobs.update("a", job("a", "completed", 5)));
        jobs.remove("b");
        jobs.put("d", job("d", "queued", 0));
        let ids: Vec<String> = jobs.list().iter().map(|s| s.response.id.clone()).collect();
        assert_eq!(ids, ["a", "c", "d"]);
        assert_eq!(jobs.list()[0].response.status, "completed");
    }

    #[test]
    fn put_new_keeps_an_existing_job() {
        let jobs = store(1000);
        assert!(jobs.put_new("j", job("j", "queued", 0)));
        assert!(!jobs.put_new("j", job("j", "in_progress", 0)));
        assert_eq!(jobs.watch("j").unwrap().borrow().response.status, "queued");
        assert_eq!(jobs.list().len(), 1);
    }

    #[test]
    fn a_report_changes_only_an_unfinished_job() {
        let jobs = store(1000);
        jobs.put("j", job("j", "queued", 0));
        let rx = jobs.watch("j").unwrap();
        jobs.report("j", "in_progress", 40);
        let state = rx.borrow().clone();
        assert_eq!(
            (state.response.status.as_str(), state.response.progress),
            ("in_progress", 40)
        );

        assert!(jobs.update("j", job("j", "completed", 10)));
        jobs.report("j", "in_progress", 90);
        let state = rx.borrow().clone();
        assert_eq!(state.response.status, "completed");
        assert_eq!(state.content.as_ref().map(Bytes::len), Some(10));

        jobs.report("missing", "in_progress", 10);
        assert!(jobs.watch("missing").is_none());
    }

    #[test]
    fn job_ids_are_plain_path_segments() {
        assert!(is_job_id("0b7f3c1e-8d2a-4c1b-9f3e-2a7d5e6f8a9b"));
        assert!(is_job_id("video_0000"));
        let long = "x".repeat(129);
        for id in ["", "a/b", "..", "a b", "caf\u{e9}", long.as_str()] {
            assert!(!is_job_id(id), "{id:?}");
        }
    }
}
