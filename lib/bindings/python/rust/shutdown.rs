// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

use dynamo_backend_common::lifecycle::{RequestGuard, RequestTracker};
use pyo3::prelude::*;

mod signals;

/// One gate shared by network requests, local health checks and bidirectional workers.
#[pyclass(name = "_ShutdownRequestTracker", frozen)]
pub(crate) struct ShutdownRequestTracker {
    pub(crate) inner: Arc<RequestTracker>,
}

#[pymethods]
impl ShutdownRequestTracker {
    #[new]
    fn new() -> Self {
        Self {
            inner: RequestTracker::new(),
        }
    }

    fn stop_accepting(&self) {
        self.inner.stop_accepting();
    }

    #[getter]
    fn accepting(&self) -> bool {
        self.inner.is_accepting()
    }

    #[getter]
    fn inflight(&self) -> u64 {
        self.inner.inflight()
    }

    fn wait_for_idle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let tracker = self.inner.clone();
        crate::future_into_py(py, async move {
            tracker.wait_for_idle().await;
            Ok(())
        })
    }

    fn acquire(&self) -> PyResult<ShutdownRequestGuard> {
        self.inner
            .try_acquire()
            .map(ShutdownRequestGuard::new)
            .map_err(|error| crate::errors::WorkerDraining::new_err(error.message().to_owned()))
    }
}

/// The Python generator owns the guard until its cleanup has completed.
#[pyclass(name = "_ShutdownRequestGuard", frozen)]
pub(crate) struct ShutdownRequestGuard {
    _guard: RequestGuard,
}

impl ShutdownRequestGuard {
    pub(crate) fn new(guard: RequestGuard) -> Self {
        Self { _guard: guard }
    }

    pub(crate) fn into_kwarg(self, py: Python<'_>) -> PyResult<(&'static str, Py<PyAny>)> {
        Ok(("_dynamo_shutdown_guard", Py::new(py, self)?.into_any()))
    }
}

/// Last-resort exit independent of both the Python GIL and the async runtime.
#[pyclass]
pub struct ShutdownWatchdog {
    cancel: Option<Sender<()>>,
}

#[pymethods]
impl ShutdownWatchdog {
    #[new]
    fn new(timeout_secs: f64) -> PyResult<Self> {
        if !timeout_secs.is_finite() || !(0.0..=630_720_005.0).contains(&timeout_secs) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid shutdown deadline",
            ));
        }
        let (cancel, receiver) = mpsc::channel();
        let origin = Instant::now();
        let timeout = Duration::from_secs_f64(timeout_secs);
        std::thread::Builder::new()
            .name("python-shutdown-watchdog".into())
            .spawn(move || {
                if receiver
                    .recv_timeout(timeout.saturating_sub(origin.elapsed()))
                    .is_err()
                {
                    // Dropping the Python handle must not disarm or advance the deadline.
                    std::thread::sleep(timeout.saturating_sub(origin.elapsed()));
                    // Even stderr and process-exit hooks can block during teardown.
                    unsafe { libc::_exit(dynamo_runtime::worker::EXIT_CODE_SHUTDOWN_TIMEOUT) }
                }
            })
            .map_err(|err| pyo3::exceptions::PyRuntimeError::new_err(err.to_string()))?;
        Ok(Self {
            cancel: Some(cancel),
        })
    }

    /// Disarm only after engine cleanup and runtime teardown have finished.
    fn finish(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            let _ = cancel.send(());
        }
    }
}

#[pyfunction]
fn worker_shutdown_timeout_secs() -> u64 {
    dynamo_runtime::worker::graceful_shutdown_timeout_secs()
}

pub fn add_to_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ShutdownRequestTracker>()?;
    module.add_class::<ShutdownWatchdog>()?;
    module.add_class::<signals::ShutdownSignals>()?;
    module.add_function(wrap_pyfunction!(worker_shutdown_timeout_secs, module)?)?;
    Ok(())
}
