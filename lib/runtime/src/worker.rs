// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The [Worker] class is a convenience wrapper around the construction of the [Runtime]
//! and execution of the users application.
//!
//! In the future, the [Worker] should probably be moved to a procedural macro similar
//! to the `#[tokio::main]` attribute, where we might annotate an async main function with
//! `#[dynamo::main]` or similar.
//!
//! The [Worker::execute] method is designed to be called once from main and will block
//! the calling thread until the application completes or is canceled. The method initialized
//! the signal handler used to trap `SIGINT` and `SIGTERM` signals and trigger a graceful shutdown.
//!
//! On termination, the user application is given a graceful shutdown period controlled by
//! `DYN_WORKER_SHUTDOWN_TOTAL_TIMEOUT_SECS` (legacy alias:
//! `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT`). If the application does not
//! shutdown in time, the worker will terminate the application with an exit code of
//! [`EXIT_CODE_SHUTDOWN_TIMEOUT`].
//!
//! Both development and release builds default to 30 seconds.

use super::{CancellationToken, Runtime, RuntimeConfig};

use futures::Future;
use once_cell::sync::OnceCell;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::{signal, task::JoinHandle};

/// The one Tokio runtime for this process.
///
/// Holds the runtime itself rather than a `Handle`, because
/// `pyo3_async_runtimes::tokio::init_with_runtime` needs a `&'static Runtime`.
///
/// Set once, by whichever of [`Worker::from_config`] or [`Worker::ensure_process_runtime`] runs
/// first. Every path goes through this cell, so a process cannot end up with two runtimes.
static RT: OnceCell<tokio::runtime::Runtime> = OnceCell::new();

/// The config `RT` was built from, so [`Worker::runtime_from_existing`] can attach the matching
/// compute pool without re-reading the environment.
///
/// Only [`Worker::ensure_process_runtime`] fills this in; [`Worker::from_config`] brings its own
/// config and no pool.
static RTCONFIG: OnceCell<RuntimeConfig> = OnceCell::new();

/// Whether a [`Runtime`] has already taken the compute pool. One pool per process, however many
/// wrappers get built.
static COMPUTE_CLAIMED: AtomicBool = AtomicBool::new(false);

static INIT: OnceCell<Mutex<Option<tokio::task::JoinHandle<anyhow::Result<()>>>>> = OnceCell::new();

use crate::config::environment_names::worker as env_worker;

const SHUTDOWN_MESSAGE: &str =
    "Application received shutdown signal; attempting to gracefully shutdown";
const SHUTDOWN_TIMEOUT_MESSAGE: &str =
    "Use DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT to control the graceful shutdown timeout";

/// Exit code used when the graceful-shutdown deadline expires and the process
/// is force-terminated.
///
/// A process exit code is truncated to its low 8 bits by `wait(2)`, so the
/// previous value of 911 surfaced as `911 & 0xFF == 143` — identical to a
/// clean death by SIGTERM, making a timed-out shutdown invisible to operators
/// and to Kubernetes. 70 is `EX_SOFTWARE` from `sysexits(3)` and survives the
/// truncation intact.
pub const EXIT_CODE_SHUTDOWN_TIMEOUT: i32 = 70;

/// Last-resort exit. An engine may hold stdio locks or have registered blocking exit handlers.
pub fn force_exit_on_shutdown_timeout() -> ! {
    // SAFETY: _exit accepts any integer status and returns control to the OS immediately.
    unsafe { libc::_exit(EXIT_CODE_SHUTDOWN_TIMEOUT) }
}

/// Default graceful shutdown timeout in seconds in debug mode
pub const DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG: u64 = 30;

/// Default graceful shutdown timeout in seconds in release mode
pub const DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE: u64 = 30;

/// Resolve `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT`, falling back to the
/// build-profile default. Single source of truth for the post-signal deadline
/// and for the bound applied to transport teardown.
pub fn graceful_shutdown_timeout_secs() -> u64 {
    let default = if cfg!(debug_assertions) {
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
    } else {
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE
    };
    let name = if std::env::var(env_worker::DYN_WORKER_SHUTDOWN_TOTAL_TIMEOUT_SECS)
        .is_ok_and(|value| !value.trim().is_empty())
    {
        env_worker::DYN_WORKER_SHUTDOWN_TOTAL_TIMEOUT_SECS
    } else {
        env_worker::DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT
    };
    match std::env::var(name) {
        Err(_) => default,
        Ok(raw) if raw.trim().is_empty() => default,
        Ok(raw) => match raw.trim().parse::<u64>() {
            Ok(secs) if secs > 0 && secs <= 315_360_000 => secs,
            _ => {
                tracing::warn!(
                    env = name,
                    value = raw,
                    default_secs = default,
                    "invalid graceful shutdown timeout; using the default"
                );
                default
            }
        },
    }
}

pub fn graceful_shutdown_timeout() -> std::time::Duration {
    std::time::Duration::from_secs(graceful_shutdown_timeout_secs())
}

/// Instant the post-signal shutdown must be finished by, armed once.
///
/// The application wait and the transport teardown that follows it are two
/// sequential steps, and each used to take a full `graceful_shutdown_timeout()`
/// of its own — so worst-case shutdown was twice the configured deadline, with
/// the second half past the watchdog and therefore unbounded. Operators size
/// `terminationGracePeriodSeconds` against the configured value, so the excess
/// was paid as a SIGKILL mid-teardown.
static SHUTDOWN_DEADLINE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Arm the shared deadline, or return the one already armed.
fn arm_shutdown_deadline() -> std::time::Instant {
    *SHUTDOWN_DEADLINE.get_or_init(|| {
        std::time::Instant::now()
            .checked_add(graceful_shutdown_timeout())
            // A configured value large enough to overflow `Instant` is a
            // configuration error, not a reason to panic while shutting down.
            .unwrap_or_else(std::time::Instant::now)
    })
}

/// What is left of the shutdown deadline. The full timeout when shutdown never
/// started — the application returned on its own, so there is nothing to spend
/// down.
fn remaining_shutdown_budget() -> std::time::Duration {
    match SHUTDOWN_DEADLINE.get() {
        Some(deadline) => deadline.saturating_duration_since(std::time::Instant::now()),
        None => graceful_shutdown_timeout(),
    }
}

// The runtime's argument bounds endpoint draining only. Bound the complete
// wait as well, including lease revocation. The runtime owns its teardown task,
// so cancelling this waiter does not cancel teardown.
async fn shutdown_runtime(runtime: &Runtime, remaining: std::time::Duration) -> anyhow::Result<()> {
    runtime.shutdown_with_budget(remaining).await
}

#[derive(Debug, Clone)]
pub struct Worker {
    runtime: Runtime,
    config: RuntimeConfig,
}

impl Worker {
    /// Create a new [`Worker`] instance from [`RuntimeConfig`] settings which is sourced from the environment
    pub fn from_settings() -> anyhow::Result<Worker> {
        let config = RuntimeConfig::from_settings()?;
        Worker::from_config(config)
    }

    /// Create a new [`Worker`] instance from a provided [`RuntimeConfig`]
    pub fn from_config(config: RuntimeConfig) -> anyhow::Result<Worker> {
        // if the runtime is already initialized, return an error
        if RT.get().is_some() {
            return Err(anyhow::anyhow!("Worker already initialized"));
        }

        // create a new runtime and insert it into the OnceCell
        // there is still a potential race-condition here, two threads cou have passed the first check
        // but only one will succeed in inserting the runtime
        let rt = RT.try_insert(config.create_runtime()?).map_err(|_| {
            anyhow::anyhow!("Failed to create worker; Only a single Worker should ever be created")
        })?;

        let runtime = Runtime::from_handle(rt.handle().clone())?;
        Ok(Worker { runtime, config })
    }

    /// Share the process-wide runtime, creating it on first use.
    ///
    /// The returned [`Runtime`] only wraps a handle to `RT`, so every caller ends up on the same
    /// Tokio runtime. Creation goes through [`Worker::ensure_process_runtime`] rather than
    /// happening here, so the runtime stays reachable as a `&'static` for the pyo3 bridge.
    pub fn runtime_from_existing() -> anyhow::Result<Runtime> {
        let rt = Self::ensure_process_runtime()?;
        let handle = rt.handle().clone();

        // Only the first wrapper gets the compute pool and `block_in_place` permits: one Rayon
        // pool per process, not one per `DistributedRuntime`.
        //
        // An atomic swap rather than "did I just build `RT`?", because callers may call
        // `ensure_process_runtime` first — `DistributedRuntime::new` does — which would make
        // that question always answer no. The swap also settles the race between two threads.
        match RTCONFIG.get() {
            Some(config) if !COMPUTE_CLAIMED.swap(true, Ordering::SeqCst) => {
                Runtime::from_handle_with_config(handle, config)
            }
            _ => Runtime::from_handle(handle),
        }
    }

    /// Create the process-wide runtime if it does not exist yet, and return it. Idempotent.
    ///
    /// Exists because the pyo3 bridge needs a `&'static tokio::runtime::Runtime`, which
    /// [`Worker::from_config`] cannot provide — it errors when a runtime already exists.
    pub fn ensure_process_runtime() -> anyhow::Result<&'static tokio::runtime::Runtime> {
        // Fast path — `get_or_try_init` below would also return it, just less cheaply.
        if let Some(rt) = RT.get() {
            return Ok(rt);
        }

        // If two threads arrive together, one builds and both observe the same runtime.
        RT.get_or_try_init(|| -> anyhow::Result<tokio::runtime::Runtime> {
            let config = RuntimeConfig::from_settings()?;
            tracing::info!("dynamo runtime configuration: {config}");
            let rt = config.create_runtime()?;
            let _ = RTCONFIG.set(config);
            Ok(rt)
        })
    }

    /// Whether the process-wide runtime already exists.
    ///
    /// Never creates one, unlike [`Worker::runtime_from_existing`], so a caller can use this to
    /// find out whether it would be the owner.
    pub fn has_existing_runtime() -> bool {
        RT.get().is_some()
    }

    /// The process-wide runtime, if one was ever created. Never creates one.
    ///
    /// Unlike [`Worker::ensure_process_runtime`], this returns `None` rather than building a
    /// runtime, so a caller running at process exit can ask about the runtime without starting
    /// worker threads on the way out.
    pub fn existing_process_runtime() -> Option<&'static tokio::runtime::Runtime> {
        RT.get()
    }

    pub fn tokio_runtime(&self) -> anyhow::Result<&'static tokio::runtime::Runtime> {
        RT.get()
            .ok_or_else(|| anyhow::anyhow!("Worker not initialized"))
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    pub fn execute<F, Fut>(self, f: F) -> anyhow::Result<()>
    where
        F: FnOnce(Runtime) -> Fut + Send + 'static,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        self.runtime.secondary().block_on(self.execute_async(f))
    }

    pub async fn execute_async<F, Fut>(self, f: F) -> anyhow::Result<()>
    where
        F: FnOnce(Runtime) -> Fut + Send + 'static,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        let runtime = self.runtime.clone();
        let application = self
            .execute_internal(f)
            .await
            .unwrap_or_else(|e| Err(e.into()));
        let teardown = shutdown_runtime(&runtime, remaining_shutdown_budget()).await;
        if let (Err(app_error), Err(teardown_error)) = (&application, &teardown) {
            tracing::error!(%app_error, %teardown_error, "Application and runtime teardown both failed");
        }
        application.and(teardown)
    }

    /// Executes the provided application/closure on the [`Runtime`].
    /// This is designed to be called once from main and will block the calling thread until the application completes.
    fn execute_internal<F, Fut>(self, f: F) -> JoinHandle<anyhow::Result<()>>
    where
        F: FnOnce(Runtime) -> Fut + Send + 'static,
        Fut: Future<Output = anyhow::Result<()>> + Send + 'static,
    {
        let runtime = self.runtime.clone();
        let primary = runtime.primary();
        let secondary = runtime.secondary();

        let timeout = graceful_shutdown_timeout_secs();

        INIT.set(Mutex::new(Some(secondary.spawn(async move {
            // start signal handler
            tokio::spawn(signal_handler(runtime.primary_token().clone()));

            let cancel_token = runtime.child_token();
            let (mut app_tx, app_rx) = tokio::sync::oneshot::channel::<()>();

            // spawn a task to run the application
            let task: JoinHandle<anyhow::Result<()>> = primary.spawn(async move {
                let _rx = app_rx;
                f(runtime).await
            });

            tokio::select! {
                _ = cancel_token.cancelled() => {
                    tracing::debug!("{SHUTDOWN_MESSAGE}");
                    tracing::debug!("{} {} seconds", SHUTDOWN_TIMEOUT_MESSAGE, timeout);
                }

                _ = app_tx.closed() => {
                }
            };

            // One deadline for the application wait *and* the transport
            // teardown that follows it in `execute`/`execute_async`. Armed here
            // so both spend down the same window.
            arm_shutdown_deadline();

            let result = tokio::select! {
                result = task => {
                    result
                }

                _ = tokio::time::sleep(remaining_shutdown_budget()) => {
                    tracing::debug!("Application did not shutdown in time; terminating");
                    force_exit_on_shutdown_timeout();
                }
            }?;

            match &result {
                Ok(_) => {
                    tracing::debug!("Application shutdown successfully");
                }
                Err(e) => {
                    tracing::error!("Application shutdown with error: {:?}", e);
                }
            }

            result
        }))))
        .expect("Failed to spawn application task");

        INIT
            .get()
            .expect("Application task not initialized")
            .lock()
            .take()
            .expect("Application initialized; but another thread is awaiting it; Worker.execute() can only be called once")
    }

    pub fn from_current() -> anyhow::Result<Worker> {
        if RT.get().is_some() {
            return Err(anyhow::anyhow!("Worker already initialized"));
        }
        let runtime = Runtime::from_current()?;
        let config = RuntimeConfig::from_settings()?;
        Ok(Worker { runtime, config })
    }
}

/// Catch signals and trigger a shutdown
async fn signal_handler(cancel_token: CancellationToken) -> anyhow::Result<()> {
    let ctrl_c = async {
        signal::ctrl_c().await?;
        anyhow::Ok(())
    };

    let sigterm = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())?
            .recv()
            .await;
        anyhow::Ok(())
    };

    tokio::select! {
        _ = ctrl_c => {
            tracing::info!("Ctrl+C received, starting graceful shutdown");
        },
        _ = sigterm => {
            tracing::info!("SIGTERM received, starting graceful shutdown");
        },
        _ = cancel_token.cancelled() => {
            tracing::debug!("CancellationToken triggered; shutting down");
        },
    }

    // trigger a shutdown
    cancel_token.cancel();

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[tokio::test(start_paused = true)]
    async fn shutdown_budget_reserves_lease_revoke_after_stuck_drain() {
        for already_started in [false, true] {
            let runtime = Runtime::from_current().unwrap();
            let _stuck = runtime.graceful_shutdown_tracker().register_task();
            let token = runtime.primary_token();
            let guard = runtime.teardown_guard().unwrap();
            let revoked = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let finished = revoked.clone();
            tokio::spawn(async move {
                token.cancelled().await;
                tokio::time::sleep(Duration::from_millis(50)).await;
                finished.store(true, Ordering::SeqCst);
                guard.send(Ok(())).unwrap();
            });
            if already_started {
                runtime.shutdown();
                tokio::task::yield_now().await;
            }
            let start = tokio::time::Instant::now();
            shutdown_runtime(&runtime, Duration::from_secs(5))
                .await
                .unwrap();
            assert!(revoked.load(Ordering::SeqCst));
            assert!(start.elapsed() < Duration::from_secs(5));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_budget_includes_post_cancellation_teardown() {
        // Regression: a delayed lease revoke added five seconds after the
        // worker's drain budget. Timing out the waiter must not cancel revoke.
        let runtime = Runtime::from_current().unwrap();
        let token = runtime.primary_token();
        let (release, released) = tokio::sync::oneshot::channel();
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let completion = finished.clone();
        let guard = runtime.teardown_guard().unwrap();
        tokio::spawn(async move {
            token.cancelled().await;
            released.await.unwrap();
            completion.store(true, Ordering::SeqCst);
            guard.send(Ok(())).unwrap();
        });
        let started = tokio::time::Instant::now();
        assert!(
            shutdown_runtime(&runtime, Duration::from_secs(1))
                .await
                .is_err()
        );
        assert_eq!(started.elapsed(), Duration::from_secs(1));
        assert!(!finished.load(Ordering::SeqCst));
        release.send(()).unwrap();
        runtime.shutdown_and_wait(None).await.unwrap();
        assert!(finished.load(Ordering::SeqCst));
    }
}
