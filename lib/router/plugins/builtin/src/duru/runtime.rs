// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One bounded accounting thread. Router callbacks only submit captured observations.

use super::{
    DuruError, Result,
    accounting::{Book, OrderedAccounting, RequestScore, Snapshot},
    calibration::Calibration,
    events::*,
    transport::{Receiver, ScorePublisher, channel_path, io_error},
};
use dynamo_kv_router::plugins::{
    experimental::dispatch_gate::DispatchRecheck, request_classifier::RequestProgress,
};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize, ser::SerializeMap};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::Duration;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub ipc_dir: PathBuf,
    pub ledgers: Vec<PathBuf>,
    pub scores: PathBuf,
    pub calibration: PathBuf,
    pub runtime_contract: serde_json::Value,
    pub capacity: usize,
    #[serde(default)]
    pub dispatch_ack_timeout_seconds: Option<f64>,
    /// Maximum continuous admission wait for a fresh accounting snapshot.
    #[serde(default = "default_score_wait_timeout_seconds")]
    pub score_wait_timeout_seconds: f64,
    /// Optional validation trace: observations and snapshots, without prompt contents.
    #[serde(default)]
    pub record_events: Option<PathBuf>,
    /// Sample audit snapshots without dropping any lifecycle or work observations.
    /// Zero preserves the default of recording every published snapshot.
    #[serde(default)]
    pub record_snapshot_interval_seconds: f64,
}

fn default_score_wait_timeout_seconds() -> f64 {
    30.0
}

pub(crate) struct Shared {
    admission_alpha: Option<f64>,
    pub snapshot: RwLock<Arc<Snapshot>>,
    pub failure: RwLock<Option<Arc<DuruError>>>,
    pub recheck: OnceLock<DispatchRecheck>,
    pub stop: AtomicBool,
    finished: AtomicBool,
    completion: tokio::sync::Notify,
}
impl Shared {
    pub fn fail(&self, error: DuruError) {
        let mut failure = self.failure.write();
        if failure.is_none() {
            tracing::error!(%error, "Duru accounting unavailable");
            *failure = Some(Arc::new(error));
        }
        drop(failure);
        if let Some(wake) = self.recheck.get() {
            wake.notify();
        }
    }
}
struct Ingress {
    tx: mpsc::SyncSender<Event>,
    sequence: u64,
    retained_bytes: usize,
    // Only outstanding classified requests; terminal callbacks remove the handle.
    outputs: std::collections::HashMap<String, (RequestProgress, usize)>,
}
impl Ingress {
    fn enqueue(&mut self, data: EventData, shared: &Shared) -> Result<()> {
        let bytes = data.retained_bytes();
        if self.retained_bytes.saturating_add(bytes) > super::transport::CAPACITY {
            let error = DuruError("router event byte limit exceeded".into());
            shared.fail(error.clone());
            return Err(error);
        }
        let event = Event {
            sequence: self.sequence + 1,
            time: monotonic_seconds(),
            data,
        };
        match self.tx.try_send(event) {
            Ok(()) => {
                self.sequence += 1;
                self.retained_bytes += bytes;
                Ok(())
            }
            Err(error) => {
                let error = DuruError(format!("router event queue unavailable: {error}"));
                shared.fail(DuruError(error.0.clone()));
                Err(error)
            }
        }
    }
    fn sample_outputs(&mut self, events: &mut Vec<Event>) {
        for (request_id, (progress, previous)) in &mut self.outputs {
            let total = progress.returned_output_tokens();
            if total > *previous {
                *previous = total;
                self.sequence += 1;
                events.push(Event {
                    sequence: self.sequence,
                    time: monotonic_seconds(),
                    data: EventData::OutputProgress {
                        request_id: request_id.clone(),
                        output_tokens: total,
                    },
                });
            }
        }
    }
}
pub struct Runtime {
    pub(crate) shared: Arc<Shared>,
    ingress: Arc<Mutex<Ingress>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}
impl Runtime {
    pub fn start(config: Config) -> Result<Arc<Self>> {
        Self::start_with_alpha(config, None)
    }
    pub fn start_with_alpha(config: Config, alpha: Option<f64>) -> Result<Arc<Self>> {
        if !config.score_wait_timeout_seconds.is_finite()
            || config.score_wait_timeout_seconds <= 0.0
        {
            return Err(DuruError(
                "score_wait_timeout_seconds must be finite and positive".into(),
            ));
        }
        if config.ledgers.is_empty()
            || config.capacity == 0
            || !config.record_snapshot_interval_seconds.is_finite()
            || config.record_snapshot_interval_seconds < 0.0
            || alpha.is_some_and(|value| !value.is_finite() || value <= 0.0)
            || config
                .dispatch_ack_timeout_seconds
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(DuruError(
                "invalid accounting capacity, ledgers, alpha or acknowledgement timeout".into(),
            ));
        }
        let bytes = std::fs::read(&config.calibration).map_err(io_error)?;
        let calibration: Calibration = serde_json::from_slice(&bytes).map_err(io_error)?;
        calibration.validate(&config.runtime_contract)?;
        let book = Book::new(config.capacity, calibration)?;
        let paths = config
            .ledgers
            .iter()
            .map(|p| channel_path(&config.ipc_dir, p))
            .collect::<Result<Vec<_>>>()?;
        let publisher = ScorePublisher::bind(channel_path(&config.ipc_dir, &config.scores)?)?;
        let shared = Arc::new(Shared {
            admission_alpha: alpha,
            snapshot: RwLock::new(Arc::new(Snapshot::default())),
            failure: RwLock::new(None),
            recheck: OnceLock::new(),
            stop: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            completion: tokio::sync::Notify::new(),
        });
        let (tx, rx) = mpsc::sync_channel(8192);
        let runtime = Arc::new(Self {
            shared: Arc::clone(&shared),
            ingress: Arc::new(Mutex::new(Ingress {
                tx,
                sequence: 0,
                retained_bytes: 0,
                outputs: Default::default(),
            })),
            thread: Mutex::new(None),
        });
        runtime.emit(EventData::Header { schema: 1 })?;
        let ingress = Arc::clone(&runtime.ingress);
        let thread = std::thread::Builder::new()
            .name("duru-accounting".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(book, paths, rx, ingress, &shared, publisher, config)
                }));
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => shared.fail(error),
                    Err(_) => shared.fail(DuruError("accounting thread panicked".into())),
                }
                shared.finished.store(true, Ordering::Release);
                shared.completion.notify_waiters();
            })
            .map_err(io_error)?;
        *runtime.thread.lock() = Some(thread);
        Ok(runtime)
    }
    pub fn emit(&self, data: EventData) -> Result<()> {
        self.emit_with_outputs(data, None)
    }

    pub(crate) fn emit_with_outputs(
        &self,
        data: EventData,
        progress: Option<&RequestProgress>,
    ) -> Result<()> {
        let mut ingress = self.ingress.lock();
        if self.shared.stop.load(Ordering::Acquire) {
            return Err(DuruError("accounting ingress is closed".into()));
        }
        if let Some(progress) = progress {
            let EventData::RequestArrived { request_id, .. } = &data else {
                return Err(DuruError(
                    "output tracking requires a request arrival".into(),
                ));
            };
            if ingress.outputs.len() >= MAX_IDENTITIES || ingress.outputs.contains_key(request_id) {
                return Err(DuruError(
                    "reused request ID or output tracking limit exceeded".into(),
                ));
            }
            let id = request_id.clone();
            ingress.enqueue(data, &self.shared)?;
            ingress.outputs.insert(id, (progress.clone(), 0));
            return Ok(());
        }
        let terminal_id = match &data {
            EventData::RequestCompleted { request_id }
            | EventData::RequestCancelled { request_id }
            | EventData::RequestFailed { request_id } => Some(request_id),
            _ => None,
        };
        if let Some(id) = terminal_id
            && let Some((progress, previous)) = ingress.outputs.remove(id)
        {
            let total = progress.returned_output_tokens();
            if total > previous {
                ingress.enqueue(
                    EventData::OutputProgress {
                        request_id: id.clone(),
                        output_tokens: total,
                    },
                    &self.shared,
                )?;
            }
        }
        ingress.enqueue(data, &self.shared)
    }

    pub fn check(&self) -> Result<()> {
        if let Some(error) = self.shared.failure.read().as_ref() {
            return Err(DuruError(error.0.clone()));
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Arc<Snapshot> {
        Arc::clone(&self.shared.snapshot.read())
    }
    /// Stop ingress and drain worker accounting streams. Call after workers close
    /// their feeds; a missing stream_end record is an explicit shutdown failure.
    pub async fn close(&self) -> Result<()> {
        self.stop_ingress();
        let handle = self.thread.lock().take();
        if let Some(handle) = handle {
            tokio::task::spawn_blocking(move || handle.join())
                .await
                .map_err(io_error)?
                .map_err(|_| DuruError("accounting shutdown panicked".into()))?;
        }
        loop {
            let notified = self.shared.completion.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.shared.finished.load(Ordering::Acquire) {
                break;
            }
            notified.await;
        }
        self.check()
    }
    fn stop_ingress(&self) {
        let _ingress = self.ingress.lock();
        self.shared.stop.store(true, Ordering::Release);
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        self.stop_ingress();
        if let Some(thread) = self.thread.get_mut().take() {
            // Dynamic plugin teardown may run on an executor thread. Tokio drains
            // its blocking pool on orderly shutdown, keeping stream completion owned.
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                runtime.spawn_blocking(move || {
                    let _ = thread.join();
                });
            } else {
                let _ = thread.join();
            }
        }
    }
}

#[derive(Default)]
struct Ack {
    arrived: bool,
    dispatched: bool,
    terminal: bool,
    failed: Option<f64>,
    acknowledged: bool,
    rejected: bool,
}
fn run(
    book: Book,
    paths: Vec<PathBuf>,
    rx: mpsc::Receiver<Event>,
    ingress: Arc<Mutex<Ingress>>,
    shared: &Shared,
    publisher: ScorePublisher,
    config: Config,
) -> Result<()> {
    let timeout = config.dispatch_ack_timeout_seconds;
    let snapshot_interval = config.record_snapshot_interval_seconds;
    let mut last_recorded_snapshot = f64::NEG_INFINITY;
    let mut audit = config
        .record_events
        .map(|path| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map(|file| Audit {
                    writer: BufWriter::new(file),
                    finished: false,
                })
        })
        .transpose()
        .map_err(io_error)?;
    let mut accounting = OrderedAccounting::new(book, paths.len() + 1);
    let mut receivers: Vec<Option<Receiver>> = (0..paths.len()).map(|_| None).collect();
    // Start on the first arrival or healthy snapshot. Model startup before
    // either event has no admission waiting on it.
    let mut score_wait_anchor = None;
    let mut generation = 0;
    let mut stopping_at = None;
    let mut acknowledgements: std::collections::HashMap<String, Ack> =
        std::collections::HashMap::new();
    let mut early_worker_acks = Vec::new();
    loop {
        let now = monotonic_seconds();
        if shared.stop.load(Ordering::Acquire) {
            stopping_at.get_or_insert(now);
        }
        let events = {
            let mut ingress = ingress.lock();
            let mut events = rx.try_iter().collect::<Vec<_>>();
            ingress.retained_bytes = 0;
            if !accounting.sources[0].closed {
                ingress.sample_outputs(&mut events);
                ingress.sequence += 1;
                events.push(Event {
                    sequence: ingress.sequence,
                    time: monotonic_seconds(),
                    data: if stopping_at.is_some() {
                        EventData::StreamEnd
                    } else {
                        EventData::Watermark
                    },
                });
            }
            events
        };
        for event in events {
            if matches!(&event.data, EventData::RequestArrived { .. }) {
                score_wait_anchor.get_or_insert(event.time);
            }
            if audit.is_some() {
                record(&mut audit, &serde_json::json!({"source":0,"event":event}))?;
            }
            if timeout.is_some() {
                match &event.data {
                    EventData::RequestArrived { request_id, .. } => {
                        acknowledgements
                            .entry(request_id.clone())
                            .or_default()
                            .arrived = true;
                    }
                    EventData::RequestDispatched { request_id } => {
                        acknowledgements
                            .entry(request_id.clone())
                            .or_default()
                            .dispatched = true
                    }
                    EventData::RequestFailed { request_id }
                    | EventData::RequestCancelled { request_id } => {
                        if let Some(ack) = acknowledgements.get_mut(request_id) {
                            ack.failed.get_or_insert(event.time);
                            ack.terminal = true;
                        }
                    }
                    EventData::RequestCompleted { request_id } => {
                        if let Some(ack) = acknowledgements.get_mut(request_id) {
                            ack.terminal = true;
                        }
                    }
                    EventData::RequestDispatchRejected { request_id } => {
                        acknowledgements
                            .entry(request_id.clone())
                            .or_default()
                            .rejected = true
                    }
                    _ => {}
                }
            }
            accounting.receive(0, event)?;
        }
        // An acknowledgement can race our previous ingress drain, although the
        // router enqueues arrival before dispatch. After one more drain an absent
        // ID is direct traffic (or a duplicate), and has no timeout to satisfy.
        for id in early_worker_acks.drain(..) {
            if let Some(ack) = acknowledgements.get_mut(&id) {
                ack.acknowledged = true;
            }
        }
        // The ingress mutex timestamps records before enqueue. A standalone wall-clock tick
        // cannot overtake a concurrent submission, so only explicit ingress clock events advance it.
        for i in 0..paths.len() {
            if receivers[i].is_none() {
                match Receiver::connect(&paths[i]) {
                    Ok(receiver) => receivers[i] = Some(receiver),
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
                        ) =>
                    {
                        continue;
                    }
                    Err(error) => return Err(io_error(error)),
                }
            }
            let receiver = receivers[i].as_mut().unwrap();
            for event in receiver.read()? {
                if audit.is_some() {
                    record(&mut audit, &serde_json::json!({"source":i+1,"event":event}))?;
                }
                if let EventData::WorkerRequestFinished { requests } = &event.data
                    && timeout.is_some()
                {
                    for id in requests {
                        if let Some(ack) = acknowledgements.get_mut(&id.client_request_id) {
                            ack.acknowledged = true;
                        } else {
                            early_worker_acks.push(id.client_request_id.clone());
                        }
                    }
                }
                accounting.receive(i + 1, event)?;
            }
            if receiver.is_eof() && !accounting.sources[i + 1].closed {
                return Err(DuruError("worker disconnected before stream_end".into()));
            }
        }
        if let Some(timeout) = timeout {
            acknowledgements.retain(|id, a| {
                if a.dispatched
                    && !a.acknowledged
                    && !a.rejected
                    && a.failed.is_some_and(|at| now - at >= timeout)
                {
                    // Drop the alarm only. Book retains the identity for a late
                    // worker acknowledgement and other sessions can still run.
                    tracing::warn!(request_id = %id, "Duru worker acknowledgement timed out");
                    return false;
                }
                !(a.arrived && a.terminal && (a.acknowledged || a.rejected || !a.dispatched))
            });
            if acknowledgements.len() > MAX_IDENTITIES {
                return Err(DuruError("acknowledgement state limit exceeded".into()));
            }
        }
        generation += 1;
        if let Some(mut snapshot) = accounting.publish(generation)? {
            let checked_at = monotonic_seconds();
            if snapshot.fresh(checked_at) {
                score_wait_anchor = Some(checked_at);
            }
            snapshot.admission_alpha = shared.admission_alpha;
            if audit.is_some() && now - last_recorded_snapshot >= snapshot_interval {
                record(&mut audit, &serde_json::json!({"snapshot":snapshot}))?;
                last_recorded_snapshot = now;
            }
            publisher.publish(&WorkerSnapshot {
                schema: 1,
                observation_time: snapshot.observation_time,
                requests: WorkerRequests(&snapshot.requests),
            })?;
            *shared.snapshot.write() = Arc::new(snapshot);
            if let Some(wake) = shared.recheck.get() {
                wake.notify();
            }
        }
        if stopping_at.is_none()
            && score_wait_anchor
                .is_some_and(|at| monotonic_seconds() - at >= config.score_wait_timeout_seconds)
        {
            let slowest = accounting.sources[1..]
                .iter()
                .enumerate()
                .filter(|(_, source)| !source.closed)
                .min_by(|(_, a), (_, b)| a.received_through.total_cmp(&b.received_through))
                .map(|(i, _)| config.ledgers[i].display().to_string());
            return Err(DuruError(format!(
                "no fresh accounting snapshot for {} seconds; slowest worker ledger: {}",
                config.score_wait_timeout_seconds,
                slowest.as_deref().unwrap_or("none")
            )));
        }
        if stopping_at.is_some() && accounting.sources.iter().all(|source| source.closed) {
            break;
        }
        if stopping_at.is_some_and(|at| now - at >= 5.0) {
            return Err(DuruError(
                "accounting shutdown missing worker stream_end".into(),
            ));
        }
        std::thread::park_timeout(Duration::from_millis(20));
    }
    if let Some(audit) = &mut audit {
        audit.finish(true)?;
    }
    Ok(())
}

struct Audit {
    writer: BufWriter<std::fs::File>,
    finished: bool,
}

#[derive(Serialize)]
struct WorkerSnapshot<'a> {
    schema: u32,
    observation_time: f64,
    requests: WorkerRequests<'a>,
}
struct WorkerRequests<'a>(&'a std::collections::HashMap<String, RequestScore>);
impl Serialize for WorkerRequests<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Score {
            score: Option<f64>,
        }
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (id, row) in self.0 {
            map.serialize_entry(id, &Score { score: row.score })?;
        }
        map.end()
    }
}
impl Audit {
    fn finish(&mut self, complete: bool) -> Result<()> {
        serde_json::to_writer(
            &mut self.writer,
            &serde_json::json!({"stream_end":{"complete":complete}}),
        )
        .map_err(io_error)?;
        self.writer.write_all(b"\n").map_err(io_error)?;
        self.writer.flush().map_err(io_error)?;
        self.finished = true;
        Ok(())
    }
}
impl Drop for Audit {
    fn drop(&mut self) {
        if !self.finished
            && let Err(error) = self.finish(false)
        {
            tracing::error!(%error,"Duru trace could not be finalized");
        }
    }
}
fn record(audit: &mut Option<Audit>, value: &serde_json::Value) -> Result<()> {
    if let Some(writer) = audit {
        serde_json::to_writer(&mut writer.writer, value).map_err(io_error)?;
        writer.writer.write_all(b"\n").map_err(io_error)?;
    }
    Ok(())
}
