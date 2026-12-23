// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Once-only `run()` / `shutdown()` lifecycle shared by the Python service bindings.

use std::future::Future;
use std::sync::OnceLock;

use dynamo_runtime::{CancellationToken, DistributedRuntime};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::to_pyerr;

pub(crate) struct ServiceLifecycle {
    /// Python class name, used in the error messages.
    name: &'static str,
    cancel_token: OnceLock<CancellationToken>,
}

impl ServiceLifecycle {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            cancel_token: OnceLock::new(),
        }
    }

    /// Claim the single run, store a runtime child token for `shutdown`, and return the
    /// future that runs `serve` with that token. The error is the message `run` raises as
    /// `RuntimeError`; it stays a `String` so the unit test does not need libpython.
    fn start<F, Fut>(
        &self,
        runtime: &DistributedRuntime,
        serve: F,
    ) -> Result<impl Future<Output = anyhow::Result<()>> + Send + 'static, String>
    where
        F: FnOnce(CancellationToken) -> Fut,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        // Check first so a second call does not create a token.
        if self.cancel_token.get().is_some() {
            return Err(format!(
                "{}.run() has already been called on this instance",
                self.name
            ));
        }

        let token = runtime.child_token();
        self.cancel_token
            .set(token.clone())
            .map_err(|_| format!("Race condition detected in {}.run()", self.name))?;

        // Hold Phase 2 of Runtime::shutdown until the service finishes draining
        // in-flight requests, so discovery watches and the response plane are not
        // torn down while streams are still draining.
        let guard = runtime.register_graceful_task();
        let serving = serve(token);
        Ok(async move {
            let _guard = guard;
            serving.await
        })
    }

    pub(crate) fn run<'p, F, Fut>(
        &self,
        py: Python<'p>,
        runtime: &DistributedRuntime,
        serve: F,
    ) -> PyResult<Bound<'p, PyAny>>
    where
        F: FnOnce(CancellationToken) -> Fut,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        let serving = self
            .start(runtime, serve)
            .map_err(PyRuntimeError::new_err)?;
        crate::future_into_py(py, async move {
            serving.await.map_err(to_pyerr)?;
            Ok(())
        })
    }

    pub(crate) fn shutdown(&self) {
        if let Some(token) = self.cancel_token.get() {
            token.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use dynamo_runtime::Runtime;
    use dynamo_runtime::distributed::DistributedConfig;
    use tokio::sync::oneshot;

    use super::*;

    #[tokio::test]
    async fn run_holds_runtime_shutdown_until_the_service_returns() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let lifecycle = ServiceLifecycle::new("KserveGrpcService");

        let (token_tx, token_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let serving = lifecycle
            .start(&drt, move |token| async move {
                token_tx.send(token).unwrap();
                release_rx.await.unwrap();
                Ok(())
            })
            .unwrap();
        let serving = tokio::spawn(serving);
        let service_token = token_rx.await.unwrap();

        assert!(
            lifecycle.start(&drt, |_| async { Ok(()) }).is_err(),
            "a second start must fail"
        );

        drt.shutdown();
        tokio::time::timeout(Duration::from_secs(10), service_token.cancelled())
            .await
            .expect("Phase 1 should cancel the service token");
        let primary = drt.primary_token();
        assert!(
            tokio::time::timeout(Duration::from_millis(200), primary.cancelled())
                .await
                .is_err(),
            "Phase 3 must wait while the service is still running"
        );

        release_tx.send(()).unwrap();
        serving.await.unwrap().unwrap();
        tokio::time::timeout(Duration::from_secs(10), primary.cancelled())
            .await
            .expect("Phase 3 should start once the service returns");
    }
}
