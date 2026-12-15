// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{future::Future, sync::Arc, time::Duration};

use dynamo_backend_common::error::{engine_shutdown, invalid_argument};
use dynamo_backend_common::worker::ConnectionExit;

use anyhow::Context;
use dynamo_backend_common::plugins::{EngineBuild, EngineFactory, EngineHost, EngineTarget};
use dynamo_backend_common::{
    DynamoError, EngineKind, LLMEngine, RuntimeConfig, Worker, WorkerConfig,
};
use dynamo_runtime::system_status_server::SystemProbePolicy;
use dynamo_runtime::{DistributedRuntime, Runtime, logging};
use tokio_util::sync::CancellationToken;

use crate::SidecarStartupError;

/// Result of discovering an engine and preparing its worker configuration: what an engine's
/// `connect(options)` returns, and what [`run`] takes.
pub type EngineBootstrapResult<E> = Result<(E, WorkerConfig), DynamoError>;

/// Start sidecar probes and runtime dependencies before discovering engine metadata.
/// Runtime settings accompany the bootstrap future so they take effect before
/// the first connection, including in embedded Python launchers.
/// CLI parsing must happen before constructing `bootstrap` so help and argument
/// errors do not require a listener or any runtime connections.
///
/// This is the entry point for an engine that is not an engine plugin: it takes the engine's
/// own `connect(options)` future (`lib/backends/common/AGENTS.md`, "Adding a New Engine"). The
/// sidecars Dynamo ships build through their plugins and call [`run_engine`] with
/// [`engine_bootstrap`].
pub fn run<E: LLMEngine + 'static>(
    (runtime_config, bootstrap): (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<E>>,
    ),
) -> anyhow::Result<()> {
    run_engine((runtime_config, async move {
        let (engine, config) = bootstrap.await?;
        Ok(EngineBuild::one(EngineKind::Llm(Arc::new(engine)), config))
    }))
}

/// [`run`] for what an engine plugin's factory builds: each engine is hosted in its own
/// `Worker`, and when one stops the others are shut down. A custom sidecar
/// task owns its own lifecycle until shutdown.
pub fn run_engine(
    (runtime_config, bootstrap): (
        RuntimeConfig,
        impl Future<Output = Result<EngineBuild, DynamoError>>,
    ),
) -> anyhow::Result<()> {
    run_task(|runtime, shutdown| async move {
        run_until_shutdown(runtime_config, bootstrap, &runtime, shutdown).await
    })
}

/// What [`run_engine`] takes to host the engine an engine plugin's `factory` builds at `url`:
/// `worker`'s runtime settings, and the build of an [`EngineHost::Sidecar`] target. The factory
/// is called inside the future, so it runs on the sidecar's runtime, not before it starts.
pub fn engine_bootstrap(
    factory: EngineFactory,
    url: &str,
    worker: WorkerConfig,
) -> (
    RuntimeConfig,
    impl Future<Output = Result<EngineBuild, DynamoError>> + use<>,
) {
    engine_bootstrap_with_reconnect(factory, url, worker, None)
}

/// Retain the engine factory only for single-engine sidecars that opt in.
/// As for ordinary bootstrap, the first discovery error fails startup.
pub fn engine_bootstrap_with_reconnect(
    factory: EngineFactory,
    url: &str,
    worker: WorkerConfig,
    retry_interval: Option<Duration>,
) -> (
    RuntimeConfig,
    impl Future<Output = Result<EngineBuild, DynamoError>> + use<>,
) {
    let runtime = worker.runtime.clone();
    let target = EngineTarget::new(url, EngineHost::Sidecar, worker);
    (runtime, async move {
        let Some(interval) = retry_interval else {
            return factory(target).await;
        };
        let first = factory(target.clone()).await?;
        Ok(EngineBuild::Node(Box::new(move |drt, shutdown| {
            Box::pin(serve_connections(
                drt, shutdown, factory, target, first, interval,
            ))
        })))
    })
}

async fn serve_connections(
    drt: DistributedRuntime,
    shutdown: CancellationToken,
    factory: EngineFactory,
    target: EngineTarget,
    mut build: EngineBuild,
    retry_interval: Duration,
) -> Result<(), DynamoError> {
    let runtime_shutdown = drt.runtime().shutdown_started_token();
    let mut paused = false;
    let mut initial = true;
    loop {
        let EngineBuild::Engines(mut engines) = build else {
            return Err(invalid_argument("reconnect requires one serving engine"));
        };
        if engines.len() != 1 || engines[0].1.runtime != target.worker.runtime {
            return Err(invalid_argument(
                "reconnect requires one engine on the original runtime",
            ));
        }
        let (engine, config) = engines.remove(0);
        match Worker::from_kind(engine, config)
            .run_connection(drt.clone(), &shutdown, paused)
            .await?
        {
            ConnectionExit::Shutdown => return Ok(()),
            ConnectionExit::EngineLost {
                reason,
                paused: held,
            } => {
                tracing::warn!(%reason, "Engine disconnected; waiting for a replacement");
                paused = held;
                initial = false;
            }
            ConnectionExit::StartFailed(error) if initial => return Err(error),
            ConnectionExit::StartFailed(error) => {
                tracing::warn!(%error, "Replacement engine failed to start");
            }
        }
        // The factory bounds each probe, including a wait for native
        // readiness. After serving once, there is no overall outage limit.
        build = loop {
            let retry = async {
                tokio::time::sleep(retry_interval).await;
                factory(target.clone()).await
            };
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => return Ok(()),
                _ = runtime_shutdown.cancelled() => return Err(engine_shutdown("Runtime stopped during reconnect")),
                result = retry => match result {
                    Ok(build) => break build,
                    Err(error) => tracing::warn!(%error, "Could not reconnect to engine; retrying"),
                }
            }
        };
    }
}

/// Run a sidecar task with the shared runtime and process-signal lifecycle.
/// The task owns discovery and may serve inference or relay telemetry only.
pub fn run_task<F, Fut>(task: F) -> anyhow::Result<()>
where
    F: FnOnce(Runtime, CancellationToken) -> Fut,
    Fut: Future<Output = anyhow::Result<()>>,
{
    logging::init();
    let runtime = Runtime::from_settings()?;
    let secondary = runtime.secondary();
    secondary.block_on(async move {
        let shutdown = CancellationToken::new();
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
        let signal_token = shutdown.clone();
        let signal_runtime = runtime.clone();
        let signal_handle = tokio::spawn(async move {
            tokio::select! {
                _ = sigterm.recv() => tracing::info!("SIGTERM received"),
                _ = sigint.recv() => tracing::info!("SIGINT received"),
            }
            signal_token.cancel();
            signal_runtime.mark_shutting_down();
        });

        let result = task(runtime.clone(), shutdown.clone()).await;
        shutdown.cancel();
        signal_handle.abort();
        let _ = signal_handle.await;
        runtime.shutdown();
        result
    })
}

async fn run_until_shutdown(
    runtime_config: RuntimeConfig,
    bootstrap: impl Future<Output = Result<EngineBuild, DynamoError>>,
    runtime: &Runtime,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let expected_runtime = runtime_config.clone();
    let bootstrap = async move {
        // Keep engine discovery failures distinct from runtime/Worker failures
        // for embedded launchers' existing error contracts.
        let build = bootstrap.await.map_err(SidecarStartupError::Dynamo)?;
        if let EngineBuild::Engines(engines) = &build {
            anyhow::ensure!(!engines.is_empty(), "the engine built no engine to serve");
            for (_, config) in engines {
                anyhow::ensure!(
                    config.runtime == expected_runtime,
                    "sidecar runtime settings changed during engine discovery"
                );
            }
        }
        Ok::<_, anyhow::Error>(build)
    };
    run_drt_task_until_shutdown(runtime_config, bootstrap, serve, runtime, shutdown).await
}

/// Host what the engine built until it stops or `shutdown` is cancelled.
async fn serve(
    drt: DistributedRuntime,
    build: EngineBuild,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    match build {
        EngineBuild::Engines(mut engines) if engines.len() == 1 => {
            let (engine, config) = engines.remove(0);
            Worker::from_kind(engine, config)
                .run_with_drt(drt, shutdown)
                .await
                .map_err(Into::into)
        }
        EngineBuild::Engines(engines) => serve_each(drt, engines, shutdown).await,
        EngineBuild::Node(task) => task(drt, shutdown).await.map_err(Into::into),
        _ => anyhow::bail!("the sidecar cannot host what this engine built"),
    }
}

/// Host each engine in its own `Worker`. The first to stop, or `shutdown`, ends them all; the
/// result is the first worker's, or the first error after it.
async fn serve_each(
    drt: DistributedRuntime,
    engines: Vec<(EngineKind, WorkerConfig)>,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let mut workers = tokio::task::JoinSet::new();
    for (engine, config) in engines {
        let drt = drt.clone();
        let shutdown = shutdown.clone();
        workers.spawn(async move {
            Worker::from_kind(engine, config)
                .run_with_drt(drt, shutdown)
                .await
                .map_err(anyhow::Error::from)
        });
    }
    let first = workers
        .join_next()
        .await
        .context("the sidecar started without engine workers")?;
    shutdown.cancel();
    let mut result = first
        .map_err(|error| anyhow::Error::new(error).context("an engine worker task panicked"))
        .and_then(|result| result);
    while let Some(joined) = workers.join_next().await {
        match joined {
            Ok(Ok(())) => {}
            Ok(Err(error)) if result.is_ok() => result = Err(error),
            Err(error) if result.is_ok() => {
                result = Err(anyhow::Error::new(error).context("an engine worker task panicked"))
            }
            _ => {}
        }
    }
    result
}

async fn run_drt_task_until_shutdown<T, B, F, Fut>(
    runtime_config: RuntimeConfig,
    bootstrap: B,
    task: F,
    runtime: &Runtime,
    shutdown: CancellationToken,
) -> anyhow::Result<()>
where
    B: Future<Output = anyhow::Result<T>>,
    F: FnOnce(DistributedRuntime, T, CancellationToken) -> Fut,
    Fut: Future<Output = anyhow::Result<()>>,
{
    let startup = async {
        let distributed = runtime_config.to_distributed_config()?;
        let drt = DistributedRuntime::new_with_probe_policy(
            runtime.clone(),
            distributed,
            SystemProbePolicy::RuntimeOnly,
        )
        .await?;
        tracing::info!("Sidecar runtime connected; discovering engine metadata");
        let initialized = bootstrap.await?;
        Ok::<_, anyhow::Error>((drt, initialized))
    };
    let runtime_shutdown = runtime.shutdown_started_token();
    let result = tokio::select! {
        biased;
        _ = shutdown.cancelled() => return Ok(()),
        _ = runtime_shutdown.cancelled() => {
            Err(anyhow::anyhow!("runtime shut down during sidecar initialization"))
        },
        result = startup => result,
    };
    // The signal can arrive after its select arm was polled, including while
    // startup completes. Read runtime state before the signal token: the signal
    // handler always cancels that token before marking the runtime shutting down.
    if runtime.is_shutting_down() {
        if shutdown.is_cancelled() {
            return Ok(());
        }
        anyhow::bail!("runtime shut down during sidecar initialization");
    }
    let (drt, initialized) = result?;
    task(drt, initialized, shutdown).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_backend_common::{
        EngineConfig, GenerateContext, LLMEngineOutput, PreprocessedRequest,
    };
    use futures::FutureExt;
    use futures::stream::BoxStream;

    struct UnstartedEngine;

    #[async_trait::async_trait]
    impl LLMEngine for UnstartedEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            panic!("cancelled bootstrap must not start a worker");
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            unreachable!()
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    // Cancellation and bootstrap completion may occur in the same poll. A
    // process signal is clean shutdown; independent runtime failure is an error.
    #[tokio::test]
    async fn shutdown_during_bootstrap_distinguishes_signals_from_runtime_failure() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            for signal in [false, true] {
                for outcome in ["pending", "success", "error"] {
                    let runtime = Runtime::from_current().unwrap();
                    let shutdown = CancellationToken::new();
                    let bootstrap = async {
                        if signal {
                            shutdown.cancel();
                        }
                        runtime.mark_shutting_down();
                        match outcome {
                            "pending" => std::future::pending().await,
                            "success" => Ok(EngineBuild::one(
                                EngineKind::Llm(Arc::new(UnstartedEngine)),
                                WorkerConfig::default(),
                            )),
                            "error" => Err(DynamoError::msg("bootstrap failed")),
                            _ => unreachable!(),
                        }
                    };
                    let result = tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        run_until_shutdown(
                            RuntimeConfig::default(),
                            bootstrap,
                            &runtime,
                            shutdown.clone(),
                        ),
                    )
                    .await
                    .expect("runtime shutdown cancels metadata discovery");
                    if signal {
                        result.expect("a process signal exits cleanly");
                    } else {
                        assert!(
                            result
                                .unwrap_err()
                                .to_string()
                                .contains("runtime shut down")
                        );
                    }
                    runtime.shutdown();
                }
            }
        })
        .await;
    }

    #[tokio::test]
    async fn engine_bootstrap_calls_the_factory_with_a_sidecar_target_only_when_polled() {
        let seen = Arc::new(std::sync::Mutex::new(None));
        let record = seen.clone();
        let factory: EngineFactory = Arc::new(move |target: EngineTarget| {
            *record.lock().unwrap() = Some(target);
            async { Err(DynamoError::msg("not built in this test")) }.boxed()
        });
        let worker = WorkerConfig {
            namespace: "serving".to_string(),
            ..WorkerConfig::default()
        };
        let (runtime, build) = engine_bootstrap(factory, "http://engine:50051", worker.clone());
        assert_eq!(runtime, worker.runtime);
        assert!(seen.lock().unwrap().is_none());

        assert!(build.await.is_err());
        let target = seen.lock().unwrap().take().unwrap();
        assert_eq!(target.url, "http://engine:50051");
        assert_eq!(target.host, EngineHost::Sidecar);
        assert_eq!(target.worker.namespace, "serving");
    }

    fn local_runtime_vars() -> [(&'static str, Option<&'static str>); 6] {
        [
            ("DYN_SYSTEM_PORT", None),
            ("DYN_DISCOVERY_BACKEND", Some("mem")),
            ("DYN_REQUEST_PLANE", Some("tcp")),
            ("DYN_EVENT_PLANE", Some("zmq")),
            ("NATS_SERVER", None),
            ("DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS", Some("0")),
        ]
    }

    #[tokio::test]
    async fn a_node_runs_its_task_until_shutdown() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            let runtime = Runtime::from_current().unwrap();
            let shutdown = CancellationToken::new();
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let node: dynamo_backend_common::plugins::NodeTask =
                Box::new(move |_drt, shutdown: CancellationToken| {
                    async move {
                        let _ = started_tx.send(());
                        shutdown.cancelled().await;
                        Ok(())
                    }
                    .boxed()
                });
            let stop = shutdown.clone();
            let stopper = tokio::spawn(async move {
                let started = started_rx.await.is_ok();
                if started {
                    stop.cancel();
                }
                started
            });
            let result = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                run_until_shutdown(
                    RuntimeConfig::default(),
                    async { Ok(EngineBuild::Node(node)) },
                    &runtime,
                    shutdown,
                ),
            )
            .await
            .expect("the node stops at shutdown");
            let started = stopper.await.unwrap();
            result.unwrap();
            assert!(started);
            runtime.shutdown();
        })
        .await;
    }

    #[tokio::test]
    async fn a_build_with_no_engine_fails() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            let runtime = Runtime::from_current().unwrap();
            let error = run_until_shutdown(
                RuntimeConfig::default(),
                async { Ok(EngineBuild::Engines(Vec::new())) },
                &runtime,
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("no engine to serve"), "{error}");
            runtime.shutdown();
        })
        .await;
    }

    enum LostAction {
        Wait,
        Fail(&'static str),
        Panic(&'static str),
    }

    struct FakeMultiWorkerEngine {
        model: &'static str,
        ready: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        trigger: tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
        lost: LostAction,
        cleaned: Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait::async_trait]
    impl LLMEngine for FakeMultiWorkerEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig {
                model: self.model.to_string(),
                ..EngineConfig::default()
            })
        }

        async fn on_endpoint_ready(
            &self,
            _endpoint: dynamo_runtime::component::Endpoint,
        ) -> Result<(), DynamoError> {
            if let Some(tx) = self.ready.lock().unwrap().take() {
                let _ = tx.send(());
            }
            Ok(())
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            unreachable!()
        }

        async fn engine_lost(&self) -> DynamoError {
            if let Some(rx) = self.trigger.lock().await.take() {
                let _ = rx.await;
            }
            match self.lost {
                LostAction::Wait => std::future::pending().await,
                LostAction::Fail(message) => DynamoError::msg(message),
                LostAction::Panic(message) => panic!("{message}"),
            }
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.cleaned
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    fn multi_worker_config(endpoint: &str) -> WorkerConfig {
        WorkerConfig {
            endpoint: endpoint.to_string(),
            enable_kv_routing: false,
            enable_local_indexer: false,
            ..WorkerConfig::default()
        }
    }

    /// Host two workers until the first one's engine is lost as `lost`, once the second serves.
    /// Returns the error and whether each engine was cleaned up.
    async fn lose_the_first_of_two_workers(lost: LostAction) -> (anyhow::Error, bool, bool) {
        let runtime = Runtime::from_current().unwrap();
        let (sibling_ready_tx, sibling_ready_rx) = tokio::sync::oneshot::channel();
        let cleaned_a = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cleaned_b = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let engine_a = Arc::new(FakeMultiWorkerEngine {
            model: "model-a",
            ready: std::sync::Mutex::new(None),
            trigger: tokio::sync::Mutex::new(Some(sibling_ready_rx)),
            lost,
            cleaned: cleaned_a.clone(),
        });
        let engine_b = Arc::new(FakeMultiWorkerEngine {
            model: "model-b",
            ready: std::sync::Mutex::new(Some(sibling_ready_tx)),
            trigger: tokio::sync::Mutex::new(None),
            lost: LostAction::Wait,
            cleaned: cleaned_b.clone(),
        });
        let error = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            run_until_shutdown(
                RuntimeConfig::default(),
                async move {
                    Ok(EngineBuild::Engines(vec![
                        (EngineKind::Llm(engine_a), multi_worker_config("model-a")),
                        (EngineKind::Llm(engine_b), multi_worker_config("model-b")),
                    ]))
                },
                &runtime,
                CancellationToken::new(),
            ),
        )
        .await
        .expect("multi-worker shutdown completes")
        .unwrap_err();
        runtime.shutdown();
        (
            error,
            cleaned_a.load(std::sync::atomic::Ordering::SeqCst),
            cleaned_b.load(std::sync::atomic::Ordering::SeqCst),
        )
    }

    #[tokio::test]
    async fn when_one_worker_loses_its_engine_the_others_shut_down() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            let (error, cleaned_a, cleaned_b) =
                lose_the_first_of_two_workers(LostAction::Fail("worker-a lost")).await;
            assert!(error.to_string().contains("worker-a lost"), "{error}");
            assert!(cleaned_a);
            assert!(cleaned_b);
        })
        .await;
    }

    #[tokio::test]
    async fn when_the_first_worker_panics_the_others_still_drain_and_clean_up() {
        temp_env::async_with_vars(local_runtime_vars(), async {
            let (error, _, cleaned_b) =
                lose_the_first_of_two_workers(LostAction::Panic("worker-a panicked")).await;
            assert!(
                error.to_string().contains("an engine worker task panicked"),
                "{error}"
            );
            assert!(cleaned_b);
        })
        .await;
    }
}
