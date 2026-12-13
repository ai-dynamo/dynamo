// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private vLLM bridge. Python callbacks run without Rust locks or mutable pyclass borrows.

use dynamo_router_policies::duru::{
    events::{EventData, Identity, Phase, Work, monotonic_seconds},
    transport::channel_path,
    worker::{Feed, ScoreReader, Scores, ipc_directory},
};
use parking_lot::Mutex;
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyIndexError, PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
};

fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}
fn integer(object: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    object.getattr(name)?.extract()
}
fn identity(request: &Bound<'_, PyAny>) -> PyResult<Option<Identity>> {
    let params = request.getattr("sampling_params")?;
    if params.is_none() {
        return Ok(None);
    }
    let extra = params.getattr("extra_args")?;
    if extra.is_none() {
        return Ok(None);
    }
    let id = extra
        .call_method1("get", ("duru_request_id",))?
        .extract::<Option<String>>()?;
    Ok(id.filter(|s| !s.is_empty()).map(|id| Identity {
        client_request_id: id,
        root: None,
        agent: None,
    }))
}
// Reverse score order; canonical rank breaks every remaining tie. Heap entries own no Python refs.
#[derive(Clone, Copy, Debug)]
struct Priority {
    scored: bool,
    score: f64,
    arrival: f64,
    rank: i64,
}
impl PartialEq for Priority {
    fn eq(&self, rhs: &Self) -> bool {
        self.cmp(rhs) == Ordering::Equal
    }
}
impl Eq for Priority {}
impl PartialOrd for Priority {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl Ord for Priority {
    fn cmp(&self, rhs: &Self) -> Ordering {
        self.scored
            .cmp(&rhs.scored)
            .then_with(|| self.score.total_cmp(&rhs.score))
            .then_with(|| rhs.arrival.total_cmp(&self.arrival))
            .then_with(|| rhs.rank.cmp(&self.rank))
    }
}
struct Entry {
    object: Py<PyAny>,
    id: Option<String>,
    arrival: f64,
}
type Pinned = Arc<Mutex<Option<Arc<Scores>>>>;
#[pyclass]
pub(crate) struct DuruQueue {
    entries: BTreeMap<i64, Entry>,
    identities: HashMap<usize, i64>,
    heap: Option<BinaryHeap<Priority>>,
    peeked: Option<i64>,
    native: Option<Py<PyAny>>,
    untagged: BTreeSet<i64>,
    front: i64,
    back: i64,
    pinned: Pinned,
}
impl DuruQueue {
    fn wrap(old: &Bound<'_, PyAny>, pinned: Pinned) -> PyResult<Self> {
        let mut queue = Self {
            entries: BTreeMap::new(),
            identities: HashMap::new(),
            heap: None,
            peeked: None,
            native: Some(old.clone().unbind()),
            untagged: BTreeSet::new(),
            front: 0,
            back: 0,
            pinned,
        };
        for request in old.try_iter()? {
            queue.insert(&request?, false)?;
        }
        for _ in 0..queue.entries.len() {
            old.call_method0("pop_request")?;
        }
        Ok(queue)
    }
    fn priority(rank: i64, entry: &Entry, snapshot: Option<&Scores>) -> Priority {
        // vLLM checks grammar and transfer readiness when it peeks the request.
        let score = snapshot
            .and_then(|s| entry.id.as_ref().and_then(|id| s.requests.get(id)))
            .and_then(|s| s.score);
        Priority {
            scored: score.is_some(),
            score: score.unwrap_or(0.0),
            arrival: if score.is_some() { entry.arrival } else { 0.0 },
            rank,
        }
    }
    fn insert(&mut self, request: &Bound<'_, PyAny>, front: bool) -> PyResult<()> {
        let pointer = request.as_ptr() as usize;
        if self.identities.contains_key(&pointer) {
            return Err(PyValueError::new_err("Request is already queued"));
        }
        let entry = Entry {
            object: request.clone().unbind(),
            id: identity(request)?.map(|id| id.client_request_id),
            arrival: request.getattr("arrival_time")?.extract()?,
        };
        let rank = if front {
            self.front = self
                .front
                .checked_sub(1)
                .ok_or_else(|| error("queue rank exhausted"))?;
            self.front
        } else {
            self.back = self
                .back
                .checked_add(1)
                .ok_or_else(|| error("queue rank exhausted"))?;
            self.back
        };
        if entry.id.is_none() {
            self.untagged.insert(rank);
        }
        if self.heap.is_some() {
            let snapshot = self.pinned.lock().clone();
            let priority = Self::priority(rank, &entry, snapshot.as_deref());
            if let Some(heap) = &mut self.heap {
                heap.push(priority);
            }
        }
        self.entries.insert(rank, entry);
        self.identities.insert(pointer, rank);
        Ok(())
    }
    fn remove(&mut self, pointer: usize) -> Option<Py<PyAny>> {
        let rank = self.identities.remove(&pointer)?;
        self.untagged.remove(&rank);
        if self.peeked == Some(rank) {
            self.peeked = None;
        }
        self.entries.remove(&rank).map(|e| e.object)
    }
    fn reset(&mut self) {
        self.heap = None;
        self.peeked = None;
    }
}
#[pymethods]
impl DuruQueue {
    fn add_request(&mut self, request: &Bound<'_, PyAny>) -> PyResult<()> {
        self.insert(request, false)
    }
    fn prepend_request(&mut self, request: &Bound<'_, PyAny>) -> PyResult<()> {
        self.insert(request, true)
    }
    fn prepend_requests(&mut self, requests: &Bound<'_, PyAny>) -> PyResult<()> {
        for r in requests.try_iter()? {
            self.insert(&r?, true)?;
        }
        Ok(())
    }
    fn remove_request(&mut self, request: &Bound<'_, PyAny>) -> PyResult<()> {
        self.remove(request.as_ptr() as usize)
            .ok_or_else(|| PyValueError::new_err("Request is not queued"))?;
        Ok(())
    }
    fn remove_requests(&mut self, requests: &Bound<'_, PyAny>) -> PyResult<()> {
        for r in requests.try_iter()? {
            self.remove(r?.as_ptr() as usize);
        }
        Ok(())
    }
    fn peek_request(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(rank) = self.peeked {
            return Ok(self
                .entries
                .get(&rank)
                .ok_or_else(|| error("lost queue peek"))?
                .object
                .clone_ref(py));
        }
        if self.entries.is_empty() {
            return Err(PyIndexError::new_err("empty Duru queue"));
        }
        if self.heap.is_none() {
            let snapshot = self.pinned.lock().clone();
            self.heap = Some(BinaryHeap::from(
                self.entries
                    .iter()
                    .map(|(rank, e)| Self::priority(*rank, e, snapshot.as_deref()))
                    .collect::<Vec<_>>(),
            ));
        }
        if let Some(heap) = &mut self.heap {
            while let Some(priority) = heap.peek() {
                if self.entries.contains_key(&priority.rank) {
                    // Later scored arrivals cannot jump over a native health probe.
                    let rank = if self.untagged.first().is_some_and(|r| *r < priority.rank) {
                        *self.entries.first_key_value().unwrap().0
                    } else {
                        priority.rank
                    };
                    let entry = &self.entries[&rank];
                    self.peeked = Some(rank);
                    return Ok(entry.object.clone_ref(py));
                }
                heap.pop();
            }
        }
        Err(error("Duru queue ranking lost its live requests"))
    }
    fn pop_request(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let request = self.peek_request(py)?;
        self.remove(request.as_ptr() as usize);
        Ok(request)
    }
    fn __len__(&self) -> usize {
        self.entries.len()
    }
    fn __bool__(&self) -> bool {
        !self.entries.is_empty()
    }
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(
            PyList::new(py, self.entries.values().map(|e| e.object.bind(py)))?
                .call_method0("__iter__")?
                .unbind(),
        )
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(native) = &self.native {
            visit.call(native)?;
        }
        for e in self.entries.values() {
            visit.call(&e.object)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.native = None;
        self.untagged.clear();
        self.entries.clear();
        self.identities.clear();
        self.reset();
    }
}
struct Pending {
    id: String,
    request: Py<PyAny>,
    work: Work,
    accepted: bool,
    previous: usize,
}
#[derive(Default)]
struct Capture {
    batches: HashMap<usize, Vec<Pending>>,
    rejected: HashSet<String>,
}
#[pyclass(frozen)]
pub(crate) struct DuruWorker {
    feed: Mutex<Option<Feed>>,
    reader: Mutex<Option<ScoreReader>>,
    pinned: Pinned,
    capture: Mutex<Capture>,
    fallback: AtomicBool,
    scoring: bool,
}
impl DuruWorker {
    fn with_feed<T>(
        &self,
        f: impl FnOnce(&Feed) -> dynamo_router_policies::duru::Result<T>,
    ) -> PyResult<T> {
        f(self
            .feed
            .lock()
            .as_ref()
            .ok_or_else(|| error("Duru worker closed"))?)
        .map_err(error)
    }
    fn disable_reporting(&self, cause: PyErr) {
        if !self.fallback.swap(true, AtomicOrdering::AcqRel) {
            tracing::warn!(%cause, "Duru reporting stopped; continuing with native scheduling");
            *self.pinned.lock() = None;
            let pending = std::mem::take(&mut *self.capture.lock());
            drop(pending);
            let reader = self.reader.lock().take();
            drop(reader);
            // Drop the failed writer so the router sees EOF, including on overflow.
            let feed = self.feed.lock().take();
            drop(feed);
        }
    }
    fn emit(&self, data: EventData) {
        if !self.fallback.load(AtomicOrdering::Acquire)
            && let Err(e) = self.with_feed(|feed| feed.emit(data))
        {
            self.disable_reporting(e);
        }
    }
    fn transaction<T>(
        &self,
        native: impl FnOnce() -> PyResult<T>,
        observed: impl FnOnce() -> PyResult<T>,
    ) -> PyResult<T> {
        if self.fallback.load(AtomicOrdering::Acquire) {
            return native();
        }
        if let Err(e) = self.with_feed(Feed::begin) {
            self.disable_reporting(e);
            return native();
        }
        let result = observed();
        if let Some(feed) = self.feed.lock().as_ref() {
            feed.end(result.is_ok());
        }
        result
    }
    fn restore_queues(&self, scheduler: &Bound<'_, PyAny>) -> PyResult<()> {
        for name in ["waiting", "kv_holding_waiting"] {
            let old = scheduler.getattr(name)?;
            if let Ok(queue) = old.extract::<PyRef<'_, DuruQueue>>() {
                let native = queue
                    .native
                    .as_ref()
                    .ok_or_else(|| error("lost native queue"))?
                    .bind(old.py());
                for entry in queue.entries.values() {
                    native.call_method1("add_request", (entry.object.bind(old.py()),))?;
                }
                scheduler.setattr(name, native)?;
            }
        }
        Ok(())
    }
}
#[pymethods]
impl DuruWorker {
    #[new]
    fn new(scheduler: &Bound<'_, PyAny>) -> PyResult<Self> {
        if integer(scheduler, "num_spec_tokens")? != 0
            || integer(scheduler, "num_sampled_tokens_per_step")? != 1
        {
            return Err(PyValueError::new_err(
                "Duru requires non-speculative autoregressive generation",
            ));
        }
        let scoring = match std::env::var("DURU_ENABLE_SCORING")
            .as_deref()
            .unwrap_or("1")
        {
            "0" => false,
            "1" => true,
            _ => return Err(PyValueError::new_err("DURU_ENABLE_SCORING must be 0 or 1")),
        };
        let journal = match std::env::var("DURU_ACCOUNTING_TRANSPORT")
            .as_deref()
            .unwrap_or("memory")
        {
            "journal" => true,
            "memory" => false,
            _ => {
                return Err(PyValueError::new_err(
                    "DURU_ACCOUNTING_TRANSPORT must be memory or journal",
                ));
            }
        };
        let ipc = ipc_directory().map_err(error)?;
        let reader = if scoring {
            let name = std::env::var("DURU_SCORES").map_err(error)?;
            if name.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "DURU_SCORES must name the score channel",
                ));
            }
            Some(
                ScoreReader::start(channel_path(&ipc, &PathBuf::from(name)).map_err(error)?)
                    .map_err(error)?,
            )
        } else {
            None
        };
        let directory = std::env::var_os("DURU_WORK_DIR")
            .ok_or_else(|| PyValueError::new_err("DURU_WORK_DIR is required"))?;
        let feed = Feed::open(
            &PathBuf::from(directory),
            &ipc,
            journal,
            std::env::var("DURU_RECORD_EVENTS").as_deref() == Ok("1"),
        )
        .map_err(error)?;
        let worker = Self {
            feed: Mutex::new(Some(feed)),
            reader: Mutex::new(reader),
            pinned: Arc::new(Mutex::new(None)),
            capture: Mutex::new(Capture::default()),
            fallback: AtomicBool::new(false),
            scoring,
        };
        if scoring {
            for name in ["waiting", "kv_holding_waiting"] {
                scheduler.setattr(
                    name,
                    Py::new(
                        scheduler.py(),
                        DuruQueue::wrap(&scheduler.getattr(name)?, worker.pinned.clone())?,
                    )?,
                )?;
            }
        }
        Ok(worker)
    }
    fn validate_request(&self, request: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.fallback.load(AtomicOrdering::Acquire) || identity(request)?.is_none() {
            return Ok(());
        }
        if request.getattr("resumable")?.is_truthy()? {
            return Err(PyValueError::new_err(
                "Duru requires non-resumable generation requests",
            ));
        }
        Ok(())
    }
    fn schedule(
        &self,
        scheduler: &Bound<'_, PyAny>,
        callback: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        if !self.scoring {
            return Ok(callback.call(args, Some(kwargs))?.unbind());
        }
        if !self.fallback.load(AtomicOrdering::Acquire)
            && let Err(e) = self.with_feed(Feed::check)
        {
            self.disable_reporting(e);
        }
        if self.fallback.load(AtomicOrdering::Acquire) {
            self.restore_queues(scheduler)?;
            return Ok(callback.call(args, Some(kwargs))?.unbind());
        }
        let snapshot = self.reader.lock().as_ref().and_then(ScoreReader::snapshot);
        let waiting = scheduler.getattr("waiting")?;
        let holders = scheduler.getattr("kv_holding_waiting")?;
        *self.pinned.lock() = snapshot.clone();
        let result: PyResult<Py<PyAny>> = (|| {
            let mut queue = waiting.extract::<PyRefMut<'_, DuruQueue>>()?;
            queue.reset();
            // A capacity-admitted request may precede its accounting snapshot.
            // Rank it after scored work, without idling native engine capacity
            // until every producer's watermark catches up with its arrival.
            drop(queue);
            holders.extract::<PyRefMut<'_, DuruQueue>>()?.reset();
            Ok(callback.call(args, Some(kwargs))?.unbind())
        })();
        let cleanup = (|| -> PyResult<()> {
            waiting.extract::<PyRefMut<'_, DuruQueue>>()?.reset();
            holders.extract::<PyRefMut<'_, DuruQueue>>()?.reset();
            Ok(())
        })();
        *self.pinned.lock() = None;
        let result = result?;
        cleanup?;
        Ok(result)
    }
    fn after_schedule(
        &self,
        scheduler: &Bound<'_, PyAny>,
        output: &Bound<'_, PyAny>,
        callback: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.transaction(
            || Ok(callback.call1((output,))?.unbind()),
            || {
                if output
                    .getattr("scheduled_spec_decode_tokens")?
                    .is_truthy()?
                {
                    return Err(PyValueError::new_err(
                        "Speculative work is outside Duru's accounting model",
                    ));
                }
                let started = monotonic_seconds();
                let requests = scheduler.getattr("requests")?;
                let counts = output.getattr("num_scheduled_tokens")?;
                let mut pending = Vec::new();
                for (id, count) in counts.cast::<PyDict>()?.iter() {
                    let request = requests.get_item(&id)?;
                    let Some(identity) = identity(&request)? else {
                        continue;
                    };
                    let p: usize = count.extract()?;
                    let d = integer(&request, "num_computed_tokens")?;
                    let work = Work {
                        identity,
                        scheduled_at: started,
                        end: started,
                        phase: if d < integer(&request, "num_prompt_tokens")? || p > 1 {
                            Phase::Prefill
                        } else {
                            Phase::Decode
                        },
                        p,
                        d,
                        k: d.checked_add(p)
                            .ok_or_else(|| error("token count overflow"))?,
                        generated_tokens: 0,
                        accepted: false,
                    };
                    pending.push(Pending {
                        id: id.extract()?,
                        request: request.unbind(),
                        work,
                        accepted: false,
                        previous: 0,
                    });
                }
                {
                    let mut capture = self.capture.lock();
                    let key = output.as_ptr() as usize;
                    if capture.batches.contains_key(&key) || capture.batches.len() >= 8192 {
                        return Err(error(
                            "duplicate or excessive outstanding scheduler batches",
                        ));
                    }
                    capture.batches.insert(key, pending);
                }
                Ok(callback.call1((output,))?.unbind())
            },
        )
    }
    fn accept_output(
        &self,
        scheduler: &Bound<'_, PyAny>,
        output: &Bound<'_, PyAny>,
        runner: &Bound<'_, PyAny>,
        callback: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        self.transaction(
            || Ok(callback.call1((output, runner))?.unbind()),
            || {
                if output
                    .getattr("scheduled_spec_decode_tokens")?
                    .is_truthy()?
                {
                    return Err(PyValueError::new_err(
                        "Speculative work is outside Duru's accounting model",
                    ));
                }
                let mut pending = {
                    let mut capture = self.capture.lock();
                    capture.rejected.clear();
                    capture
                        .batches
                        .remove(&(output.as_ptr() as usize))
                        .ok_or_else(|| error("missing scheduled batch"))?
                };
                let py = scheduler.py();
                let requests = scheduler.getattr("requests")?;
                for item in &mut pending {
                    let request = item.request.bind(py);
                    item.accepted = requests.call_method1("get", (&item.id,))?.is(request)
                        && !request.call_method0("is_finished")?.is_truthy()?
                        && !(integer(request, "num_stale_output_tokens")? > 0
                            && request.getattr("drop_stale_output")?.is_truthy()?);
                    item.previous = integer(request, "num_output_tokens")?;
                }
                let result = callback.call1((output, runner))?;
                let ended = monotonic_seconds();
                let rejected = std::mem::take(&mut self.capture.lock().rejected);
                let mut steps = Vec::new();
                let mut finished = Vec::new();
                let observed_batch = !pending.is_empty();
                for mut item in pending {
                    let request = item.request.bind(py);
                    if item.accepted && request.call_method0("is_finished")?.is_truthy()? {
                        finished.push(item.work.identity.clone());
                    }
                    if item.accepted && !rejected.contains(&item.id) {
                        item.work.accepted = true;
                        item.work.end = ended;
                        item.work.generated_tokens =
                            integer(request, "num_output_tokens")?.saturating_sub(item.previous);
                        steps.push(item.work);
                    }
                }
                if observed_batch {
                    self.emit(EventData::AcceptedOutput { steps });
                }
                if !finished.is_empty() {
                    self.emit(EventData::WorkerRequestFinished { requests: finished });
                }
                Ok(result.unbind())
            },
        )
    }
    fn reject(&self, requests: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.fallback.load(AtomicOrdering::Acquire) {
            return Ok(());
        }
        let ids = requests
            .try_iter()?
            .map(|r| r?.extract::<String>())
            .collect::<PyResult<Vec<_>>>()?;
        self.capture.lock().rejected.extend(ids);
        Ok(())
    }
    fn finish_requests(
        &self,
        callback: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        self.transaction(
            || Ok(callback.call(args, Some(kwargs))?.unbind()),
            || {
                let result = callback.call(args, Some(kwargs))?;
                if result.is_truthy()? {
                    let requests = result
                        .try_iter()?
                        .filter_map(|r| r.and_then(|r| identity(&r)).transpose())
                        .collect::<PyResult<Vec<_>>>()?;
                    if !requests.is_empty() {
                        self.emit(EventData::WorkerRequestFinished { requests });
                    }
                }
                Ok(result.unbind())
            },
        )
    }
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.with_feed(Feed::flush))
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let feed = self.feed.lock().take();
        let reader = self.reader.lock().take();
        let capture = std::mem::take(&mut *self.capture.lock());
        *self.pinned.lock() = None;
        drop(capture);
        py.detach(move || {
            let result = if let Some(mut feed) = feed {
                feed.close().map_err(error)
            } else {
                Ok(())
            };
            drop(reader);
            result
        })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for batch in self.capture.lock().batches.values() {
            for item in batch {
                visit.call(&item.request)?;
            }
        }
        Ok(())
    }
    fn __clear__(&self) {
        let batches = std::mem::take(&mut self.capture.lock().batches);
        drop(batches);
    }
}

#[pyfunction]
pub(crate) fn duru_calibration_plan(options: &str, output: PathBuf) -> PyResult<String> {
    use dynamo_router_policies::duru::calibration::{measure::atomic_json, plan::Options};
    let plan = serde_json::from_str::<Options>(options)
        .map_err(error)?
        .design()
        .map_err(error)?;
    atomic_json(&output, &plan).map_err(error)?;
    serde_json::to_string(&plan).map_err(error)
}
struct CalibrationAdapter<'py> {
    adapter: Bound<'py, PyAny>,
}
impl dynamo_router_policies::duru::calibration::measure::Adapter for CalibrationAdapter<'_> {
    fn submit(
        &mut self,
        prompt: &[usize],
        count: usize,
        id: &str,
        salt: &str,
    ) -> dynamo_router_policies::duru::Result<
        dynamo_router_policies::duru::calibration::measure::Response,
    > {
        use dynamo_router_policies::duru::{DuruError, calibration::measure::Response};
        let run = || -> PyResult<Response> {
            let response = self
                .adapter
                .call_method1("submit", (prompt.to_vec(), count, id, salt))?;
            Ok(Response {
                output_tokens: response.get_item("output_tokens")?.extract()?,
                cached_tokens: response.get_item("cached_tokens")?.extract()?,
            })
        };
        run().map_err(|e| DuruError(e.to_string()))
    }
    fn drain(&mut self) -> dynamo_router_policies::duru::Result<()> {
        self.adapter
            .call_method0("drain")
            .map(|_| ())
            .map_err(|e| dynamo_router_policies::duru::DuruError(e.to_string()))
    }
    fn reset(&mut self) -> dynamo_router_policies::duru::Result<()> {
        self.adapter
            .call_method0("reset")
            .map(|_| ())
            .map_err(|e| dynamo_router_policies::duru::DuruError(e.to_string()))
    }
}
#[pyfunction]
pub(crate) fn duru_calibration_measure(
    directory: PathBuf,
    identity_json: &str,
    adapter: Bound<'_, PyAny>,
    resume: bool,
) -> PyResult<String> {
    use dynamo_router_policies::duru::calibration::measure::{Run, measure};
    let ledger: PathBuf = adapter.getattr("ledger")?.extract()?;
    let result = measure(
        Run {
            directory: &directory,
            ledger: &ledger,
            identity_json,
            resume,
        },
        &mut CalibrationAdapter { adapter },
    )
    .map_err(error)?;
    serde_json::to_string(&result).map_err(error)
}
