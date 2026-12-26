// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::admission_gate::WorkerAdmissionGate;
use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_model_card::local_model::{
    LocalModel, register_model_card, update_model_taints as update_model_taints_rs,
};
use dynamo_runtime::discovery::EventTransportKind;
use dynamo_runtime::distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode};
use dynamo_runtime::pipeline::network::ResponsePlaneMode;
use dynamo_runtime::storage::kv;
use futures::StreamExt;
use once_cell::sync::OnceCell;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyStopAsyncIteration, PyTimeoutError, PyValueError};
use pyo3::types::{PyDict, PyString};
use pyo3::{exceptions::PyException, prelude::*};
use rs::pipeline::network::Ingress;
use std::fs;
use std::path::PathBuf;
use std::thread::sleep;
use std::{fmt::Display, sync::Arc};
use tokio::sync::Mutex;
use tracing::Instrument;

use dynamo_runtime::config;
use dynamo_runtime::{
    self as rs, logging,
    pipeline::{
        AsyncEngineContextProvider, EngineStream, ManyOut, SingleIn, context::Context as RsContext,
        network::egress::push_router::RouterMode as RsRouterMode,
    },
    protocols::annotated::Annotated as RsAnnotated,
    traits::DistributedRuntimeProvider,
};

use dynamo_kv_router::config::KvRouterConfig;
#[cfg(feature = "select-service")]
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::router_config::RouterConfig;

use crate::llm::entrypoint::RouterConfig as PyRouterConfig;

use crate::llm::local_model::{ModelRuntimeConfig, RoutingConstraints, parse_tensor_model_config};
use crate::llm::preprocessor::{MediaDecoder, MediaFetcher};

#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub enum RouterMode {
    RoundRobin,
    Random,
    KV,
    /// Direct routing - reads worker ID from each request's routing hints.
    /// Used when an external orchestrator (e.g., EPP) handles worker selection.
    Direct,
    LeastLoaded,
    DeviceAwareWeighted,
}

impl From<RouterMode> for RsRouterMode {
    fn from(mode: RouterMode) -> Self {
        match mode {
            RouterMode::RoundRobin => Self::RoundRobin,
            RouterMode::Random => Self::Random,
            RouterMode::KV => Self::KV,
            RouterMode::Direct => Self::Direct,
            RouterMode::LeastLoaded => Self::LeastLoaded,
            RouterMode::DeviceAwareWeighted => Self::DeviceAwareWeighted,
        }
    }
}

#[cfg(all(
    feature = "jemalloc",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
mod allocator;
mod backend;
mod context;
mod engine;
pub mod errors;
mod http;
mod kserve_grpc;
mod llm;
mod media;
mod parsers;
mod planner;
mod prometheus_metrics;
mod push_egress;
mod python_payload;

type PythonServerStreamingIngress = Ingress<
    SingleIn<python_payload::PythonPayload>,
    ManyOut<python_payload::EncodedPythonResponse>,
    python_payload::PythonIngressPayloadAdapter,
>;

/// Ingress for the push egress path (handlers that declare `response_sender`).
///
/// Requests still decode into a Python object (the handler wants one), but
/// responses are owned Rust values by the time they reach the channel, so the
/// response encoder never needs the GIL. See `push_egress.rs`.
type PythonPushEgressIngress = Ingress<
    SingleIn<python_payload::PythonPayload>,
    ManyOut<push_egress::PushFrame>,
    python_payload::PythonIngressPayloadAdapter,
>;

/// Ingress for bidirectional endpoints, which backend admission never sees:
/// its own adapter decodes request frames without the rank probe and encodes
/// responses without classifying them.
type PythonBidirectionalIngress = Ingress<
    rs::pipeline::ManyIn<python_payload::PythonPayload>,
    ManyOut<python_payload::PythonResponseItem>,
    python_payload::PythonBidirectionalPayloadAdapter,
>;

static INIT: OnceCell<()> = OnceCell::new();

const DEFAULT_ANNOTATED_SETTING: Option<bool> = Some(true);
const SKIP_PYTHON_LOG_INIT_ENV: &str = "DYNAMO_SKIP_PYTHON_LOG_INIT";

// Helper to get appropriate span for instrumentation - always emit spans
fn get_span_for_context(context: &context::Context, operation: &str) -> tracing::Span {
    logging::make_client_request_span(
        operation,
        context.inner().id(),
        context.trace_context(),
        None,
    )
}

// Helper to create span for direct method with instance_id
fn get_span_for_direct_context(
    context: &context::Context,
    operation: &str,
    instance_id: &str,
) -> tracing::Span {
    logging::make_client_request_span(
        operation,
        context.inner().id(),
        context.trace_context(),
        Some(instance_id),
    )
}

// Helper to create request context with proper linking and cancellation handling
fn create_request_context<T: rs::pipeline::Data>(
    request: T,
    parent_ctx: &Option<context::Context>,
) -> RsContext<T> {
    match parent_ctx {
        // If there is a parent context, link the request as a child context of it
        Some(parent_ctx) => {
            let child_ctx = RsContext::with_id_and_metadata(
                request,
                parent_ctx.inner().id().to_string(),
                parent_ctx.metadata_snapshot(),
            );
            parent_ctx.inner().link_child(child_ctx.context());
            if parent_ctx.inner().is_killed() {
                child_ctx.context().kill();
            } else if parent_ctx.inner().is_stopped() {
                // Let the server handle the cancellation for now since not all backends are
                // properly handling request exceptions
                // TODO: (DIS-830) Return an error if context is cancelled
                child_ctx.context().stop_generating();
            }
            child_ctx
        }
        // Otherwise if there is no parent context, use the request as-is
        _ => request.into(),
    }
}

#[cfg(test)]
mod request_context_tests {
    use super::*;
    use rs::pipeline::AsyncEngineContext;
    use rs::pipeline::context::Controller;

    #[test]
    fn create_request_context_preserves_killed_state() {
        let parent_controller = Arc::new(Controller::new("parent".to_string()));
        parent_controller.kill();
        let parent = context::Context::new(parent_controller, None, None, Default::default());

        let child = create_request_context(rmpv::Value::Nil, &Some(parent));

        assert!(child.context().is_killed());
    }

    #[test]
    fn create_request_context_preserves_stopped_state() {
        let parent_controller = Arc::new(Controller::new("parent".to_string()));
        parent_controller.stop_generating();
        let parent = context::Context::new(parent_controller, None, None, Default::default());

        let child = create_request_context(rmpv::Value::Nil, &Some(parent));

        assert!(child.context().is_stopped());
        assert!(!child.context().is_killed());
    }
}

/// The runtime the PyO3 bridge settled on, recorded so the exit hook can name it.
///
/// There is no way to ask PyO3 for it at exit: `get_runtime()` builds a runtime rather than
/// report that there is none, and an exiting process has no business starting worker threads.
static BRIDGE_RUNTIME: std::sync::OnceLock<&'static tokio::runtime::Runtime> =
    std::sync::OnceLock::new();

/// Offer `primary` to the PyO3 bridge and report the runtime the bridge is using.
///
/// Recording that runtime is what lets [`wait_for_bridge_tasks_at_exit`] reach the bridge when
/// something got to `future_into_py` first and PyO3 built a runtime of its own. Reading it
/// straight after the offer is what makes the read safe: by then the bridge holds either
/// `primary` or the runtime it already had, so nothing is constructed here either.
pub(crate) fn adopt_bridge_runtime(
    primary: &'static tokio::runtime::Runtime,
) -> &'static tokio::runtime::Runtime {
    // `Err(())` only means that the bridge runtime was already selected. It may already be
    // borrowing `primary`, so identity has to be checked independently by the caller.
    let _ = pyo3_async_runtimes::tokio::init_with_runtime(primary);
    bridge_runtime()
}

/// Record the selected PyO3 runtime whenever bindings access it directly.
///
/// The bridge selects its runtime once, so the recorded value never goes stale.
pub(crate) fn bridge_runtime() -> &'static tokio::runtime::Runtime {
    BRIDGE_RUNTIME.get_or_init(pyo3_async_runtimes::tokio::get_runtime)
}

/// Convert a future and record its runtime for the bounded interpreter-exit drain.
pub(crate) fn future_into_py<F, T>(py: Python<'_>, fut: F) -> PyResult<Bound<'_, PyAny>>
where
    F: std::future::Future<Output = PyResult<T>> + Send + 'static,
    T: for<'py> IntoPyObject<'py> + Send + 'static,
{
    let future = pyo3_async_runtimes::tokio::future_into_py(py, fut)?;
    // Successful conversion initialized the bridge without requiring a Dynamo runtime.
    bridge_runtime();
    Ok(future)
}

/// Preserve explicit task locals while recording the converted future's runtime.
fn future_into_py_with_locals<F, T>(
    py: Python<'_>,
    locals: pyo3_async_runtimes::TaskLocals,
    fut: F,
) -> PyResult<Bound<'_, PyAny>>
where
    F: std::future::Future<Output = PyResult<T>> + Send + 'static,
    T: for<'py> IntoPyObject<'py> + Send + 'static,
{
    let future = pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals, fut)?;
    bridge_runtime();
    Ok(future)
}

/// Longest the exit hook will wait for the runtimes it drains to go quiet.
///
/// A process whose service tasks never finish pays this in full on every exit: a frontend's
/// alive-task count never reaches zero. That cost bounds how large this may be.
const BRIDGE_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);
const BRIDGE_DRAIN_POLL: std::time::Duration = std::time::Duration::from_millis(1);

/// Give Tokio work a bounded chance to finish before CPython finalizes the interpreter.
///
/// pyo3-async-runtimes resolves a `future_into_py` future in a `spawn_blocking` closure that can
/// still be attached to Python when the awaiting coroutine resumes, so the main thread can start
/// finalizing while that closure still has Python objects to drop, and the process dies by
/// `SIGSEGV`. The bounded wait only narrows that window: at the timeout, finalization continues
/// regardless.
///
/// Drains both runtimes a bridge task can be on: Dynamo's process runtime, and the runtime PyO3
/// built for itself when something reached `future_into_py` before [`adopt_bridge_runtime`]
/// could offer the process runtime. The hook only reads the recorded runtime and never
/// initializes one.
#[pyfunction]
fn wait_for_bridge_tasks_at_exit(py: Python<'_>) {
    // At most two, so there is nothing here worth allocating for.
    let process = rs::Worker::existing_process_runtime();
    let bridge = BRIDGE_RUNTIME
        .get()
        .copied()
        .filter(|bridge| !matches!(process, Some(rt) if std::ptr::eq(rt, *bridge)));
    let runtimes: [Option<&'static tokio::runtime::Runtime>; 2] = [process, bridge];
    if runtimes.iter().all(Option::is_none) {
        return;
    }
    let busy = || -> usize {
        runtimes
            .iter()
            .flatten()
            .copied()
            .map(bridge_busy_work)
            .sum()
    };
    // An atexit callback holds the GIL and the tasks being waited on need it, so
    // waiting without releasing it would deadlock against those same threads.
    py.detach(|| {
        let deadline = std::time::Instant::now() + BRIDGE_DRAIN_TIMEOUT;
        while busy() > 0 {
            if std::time::Instant::now() >= deadline {
                // At the default level, and once per process at most: it is the only thing
                // that accounts for the extra exit delay the operator just waited through.
                tracing::info!(
                    busy_work = busy(),
                    runtimes = runtimes.iter().flatten().count(),
                    "tasks still running at interpreter exit; continuing without them"
                );
                break;
            }
            sleep(BRIDGE_DRAIN_POLL);
        }
    });
}

/// Work on `rt` that the exit hook waits for: alive tasks, plus queued and busy blocking-pool
/// closures. `future_into_py` sets each Python result in a `spawn_blocking` closure that no task
/// awaits, and `num_alive_tasks` does not count that closure.
fn bridge_busy_work(rt: &tokio::runtime::Runtime) -> usize {
    let metrics = rt.metrics();
    metrics.num_alive_tasks()
        + metrics.blocking_queue_depth()
        + metrics
            .num_blocking_threads()
            .saturating_sub(metrics.num_idle_blocking_threads())
}

#[cfg(test)]
mod bridge_drain_tests {
    use super::bridge_busy_work;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting until {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Same shape as pyo3-async-runtimes 0.30: the task that resolves a Python future ends
    /// without awaiting the `spawn_blocking` closure that sets the result.
    #[test]
    fn busy_work_counts_a_blocking_closure_that_no_task_awaits() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        rt.spawn(async move {
            tokio::task::spawn_blocking(move || {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
        });
        started_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        wait_until("the spawning task ends", || {
            rt.metrics().num_alive_tasks() == 0
        });
        assert!(bridge_busy_work(&rt) > 0);
        release_tx.send(()).unwrap();
        wait_until("the blocking closure ends", || bridge_busy_work(&rt) == 0);
    }
}

fn register_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // OTLP export no longer requires a pre-existing runtime, so initialize at import.
    if std::env::var_os(SKIP_PYTHON_LOG_INIT_ENV).is_none() {
        rs::logging::init();
    }

    let mut formats = dynamo_generate_format::Registry::default();
    dynamo_generate_format_catalog::register(&mut formats)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    if !dynamo_generate_format::install(formats) {
        return Err(PyRuntimeError::new_err(
            "generate format registry already installed",
        ));
    }

    // The engine plugins `--direct` frontends dial: the shipped ones first, so a catalog that
    // reuses one of their names fails here instead of replacing it.
    #[cfg(feature = "custom-engine")]
    let engines = llm::entrypoint::linked_engine_plugins(dynamo_engine_catalog::register);
    #[cfg(not(feature = "custom-engine"))]
    let engines = llm::entrypoint::linked_engine_plugins(|_| Ok(()));
    let engines = engines.map_err(PyRuntimeError::new_err)?;
    if !dynamo_engine_plugins::install_engine_plugin_registry(engines) {
        return Err(PyRuntimeError::new_err(
            "engine plugin registry already installed",
        ));
    }

    // Size the runtime the bridge may build for itself.
    //
    // `DistributedRuntime::new` gives the bridge a configured runtime, but only when it gets
    // there first, and often it does not — `dynamo.sglang` reaches the bridge earlier. Then
    // `get_runtime()` builds a runtime from Tokio's own defaults: one worker per CPU and a
    // 512-thread blocking ceiling, with DYN_RUNTIME_* ignored entirely.
    //
    // Setting the builder here means that runtime is sized correctly no matter who builds it.
    // Module init is the earliest our code runs, so nothing can get in ahead of it.
    match rs::RuntimeConfig::from_settings() {
        Ok(config) => pyo3_async_runtimes::tokio::init(config.tokio_builder()),
        // Not fatal: `Worker::ensure_process_runtime` reads the same settings and reports the
        // error where there is context for it. Failing here would give a bare ImportError.
        Err(e) => tracing::warn!(
            "could not resolve the runtime configuration at import ({e}); if the async bridge \
             has to build its own runtime it will fall back to Tokio's unbounded defaults"
        ),
    }

    // atexit runs before the interpreter is finalized, the last point where a bridge task
    // still touching Python objects can be waited for.
    m.py().import("atexit")?.call_method1(
        "register",
        (wrap_pyfunction!(wait_for_bridge_tasks_at_exit, m)?,),
    )?;

    m.add_function(wrap_pyfunction!(llm::kv::compute_block_hash_for_seq_py, m)?)?;
    m.add_function(wrap_pyfunction!(lora_name_to_id, m)?)?;
    m.add_function(wrap_pyfunction!(media::b64decode, m)?)?;
    m.add_function(wrap_pyfunction!(media::sha256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(
        llm::preprocessor::_is_kimi_k3_prompt_hint,
        m
    )?)?;
    #[cfg(feature = "mm-routing")]
    m.add_function(wrap_pyfunction!(resolve_routing_image_token_id, m)?)?;
    m.add_function(wrap_pyfunction!(log_message, m)?)?;
    m.add_function(wrap_pyfunction!(nvtx_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(nvtx_request_mark, m)?)?;
    m.add_function(wrap_pyfunction!(nvtx_request_range, m)?)?;
    m.add_class::<NvtxRange>()?;
    m.add_function(wrap_pyfunction!(register_model, m)?)?;
    m.add_function(wrap_pyfunction!(unregister_model, m)?)?;
    m.add_function(wrap_pyfunction!(update_model_taints, m)?)?;
    m.add_function(wrap_pyfunction!(fetch_model, m)?)?;
    m.add_function(wrap_pyfunction!(run_kv_indexer, m)?)?;
    m.add_function(wrap_pyfunction!(run_slot_tracker, m)?)?;
    m.add_function(wrap_pyfunction!(run_select_service, m)?)?;
    m.add_function(wrap_pyfunction!(llm::entrypoint::make_engine, m)?)?;
    m.add_function(wrap_pyfunction!(llm::replay::run_mocker_offline_replay, m)?)?;
    m.add_function(wrap_pyfunction!(llm::replay::run_mocker_trace_replay, m)?)?;
    m.add_function(wrap_pyfunction!(
        llm::replay::run_mocker_synthetic_trace_replay,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(llm::entrypoint::run_input, m)?)?;
    m.add_class::<DistributedRuntime>()?;
    m.add_class::<llm::replay::OfflineReplayResult>()?;
    m.add_class::<Endpoint>()?;
    m.add_class::<PyFirstTokenSource>()?;
    m.add_class::<ModelCardInstanceId>()?;
    m.add_class::<Client>()?;
    m.add_class::<Instance>()?;
    m.add_class::<TransportType>()?;
    m.add_class::<AsyncResponseStream>()?;
    m.add_class::<PyAsyncRequestStream>()?;
    m.add_class::<RuntimeConfigWatch>()?;
    m.add_class::<llm::entrypoint::EntrypointArgs>()?;
    m.add_class::<llm::frontend_routes::PyFrontendRoute>()?;
    m.add_class::<llm::frontend_routes::PyFrontendResponse>()?;
    m.add_class::<llm::frontend_routes::PyFrontendExtensionContext>()?;
    m.add_class::<llm::entrypoint::EngineConfig>()?;
    m.add_class::<llm::entrypoint::EngineType>()?;
    m.add_class::<llm::entrypoint::AisPerfConfig>()?;
    m.add_class::<llm::entrypoint::RouterConfig>()?;
    m.add_class::<llm::entrypoint::KvRouterConfig>()?;
    m.add_class::<llm::kv::LoadThresholdConfig>()?;
    m.add_class::<llm::replay::ReasoningConfig>()?;
    m.add_function(wrap_pyfunction!(llm::replay::_normalize_mocker_config, m)?)?;
    m.add_function(wrap_pyfunction!(
        llm::routed_engine::_convert_preprocessed_request,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(errors::_raise_routed_http_error, m)?)?;
    #[cfg(feature = "select-service")]
    m.add_class::<llm::kv::SelectionService>()?;
    #[cfg(feature = "select-service")]
    m.add_class::<llm::kv::WorkerSequenceEventPublisher>()?;
    #[cfg(feature = "select-service")]
    m.add_class::<llm::kv::SessionBindingStream>()?;
    #[cfg(feature = "select-service")]
    m.add_class::<llm::kv::SelectionCacheConfig>()?;
    m.add_class::<llm::kv::WorkerMetricsPublisher>()?;
    m.add_class::<llm::kv::MultimodalEmbeddingCachePublisher>()?;
    m.add_class::<llm::model_card::ModelDeploymentCard>()?; // Internal: only in _internal, not public API
    m.add_class::<llm::local_model::ModelRuntimeConfig>()?;
    m.add_class::<RoutingConstraints>()?;
    m.add_class::<llm::preprocessor::MediaDecoder>()?;
    m.add_class::<llm::preprocessor::MediaFetcher>()?;
    m.add_class::<llm::kv::OverlapScores>()?;
    m.add_class::<llm::kv::KvEventPublisher>()?;
    m.add_class::<llm::kv::RadixTree>()?;
    m.add_class::<llm::fpm::FpmEventRelay>()?;
    m.add_class::<llm::fpm::FpmDirectPublisher>()?;
    m.add_class::<llm::fpm::FpmEventSubscriber>()?;
    m.add_class::<llm::fpm::FpmHealthSnapshot>()?;
    m.add_class::<llm::lora::LoRADownloader>()?;
    m.add_class::<http::HttpService>()?;
    m.add_class::<http::HttpAsyncEngine>()?;
    m.add_class::<context::Context>()?;
    m.add_class::<context::ContextMetadata>()?;
    m.add_class::<context::SpanProxy>()?;
    m.add_class::<ModelType>()?;
    m.add_class::<ModelInput>()?;
    m.add_class::<WorkerType>()?;
    m.add_class::<llm::kv::KvRouter>()?;
    m.add_class::<llm::pool_relay::PoolRelay>()?;
    m.add_class::<llm::kv_state_agent::KvStateAgentHost>()?;
    m.add_class::<llm::kv_state_agent::KvStateAttachmentOwner>()?;
    m.add_class::<llm::routed_engine::RoutedEngine>()?;
    m.add_class::<RouterMode>()?;
    m.add_class::<kserve_grpc::KserveGrpcService>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<planner::VirtualConnectorCoordinator>()?;
    m.add_class::<planner::VirtualConnectorClient>()?;
    m.add_class::<planner::PlannerDecision>()?;

    engine::add_to_module(m)?;
    push_egress::add_to_module(m)?;
    errors::register_exceptions(m)?;
    parsers::add_to_module(m)?;
    backend::add_to_module(m)?;

    m.add_class::<prometheus_metrics::RuntimeMetrics>()?;

    Ok(())
}

pub(crate) fn router_plugins(config: &KvRouterConfig) -> anyhow::Result<RouterPlugins> {
    #[cfg(feature = "custom-policy")]
    {
        Ok(dynamo_router_host::plugins::router_plugin_registry().resolve_plugins(config)?)
    }

    #[cfg(not(feature = "custom-policy"))]
    {
        if let Some(instance) = config.selected_worker_selection_policy_instance()? {
            anyhow::bail!(
                "worker-selection instance {instance:?} is configured, but this Dynamo build has no linked router plugin catalog; rebuild with --features custom-policy"
            );
        }
        if config.request_classifier_config()?.is_some() {
            anyhow::bail!(
                "request_classifier is configured, but no router plugin catalog is installed; rebuild with --features custom-policy"
            );
        }
        Ok(dynamo_router_host::plugins::router_plugin_registry().resolve_plugins(config)?)
    }
}

#[cfg(test)]
#[test]
fn builtin_default_does_not_require_custom_frontend() {
    let config = KvRouterConfig::default();
    let registry = dynamo_router_host::plugins::router_plugin_registry();
    assert!(registry.resolve(&config).unwrap().is_some());
    let plugins = router_plugins(&config).unwrap();
    assert!(plugins.worker_selection().is_some());
    assert!(!plugins.has_custom_plugins());
}

#[cfg(feature = "select-service")]
pub(crate) fn linked_worker_selection_policy_registry() -> RouterPluginRegistry {
    dynamo_router_host::plugins::router_plugin_registry()
}

#[cfg(feature = "custom-policy")]
fn register_core_with_router_plugins(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let mut registry = dynamo_router_policies::default_registry();
    // The policies Dynamo ships register first, so a replaced catalog that reuses one of their
    // type names fails here instead of silently overriding it.
    dynamo_router_policies::register(&mut registry)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    dynamo_worker_selection_policy_catalog::register(&mut registry)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

    if !dynamo_router_host::plugins::install_router_plugin_registry(registry) {
        return Err(PyRuntimeError::new_err(
            "router plugin registry already installed",
        ));
    }
    register_core(m)
}

/// The extension-module entrypoint for a custom policy image.
#[cfg(feature = "custom-policy")]
#[pymodule(gil_used = true)]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_core_with_router_plugins(m)
}

/// The stock extension-module entrypoint.
#[cfg(not(feature = "custom-policy"))]
#[pymodule(gil_used = true)]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_core(m)
}

pub fn to_pyerr<E>(err: E) -> PyErr
where
    E: Display,
{
    PyException::new_err(format!("{}", err))
}

fn standalone_to_pyerr(err: anyhow::Error) -> PyErr {
    #[cfg(any(
        feature = "kv-indexer",
        feature = "slot-tracker",
        feature = "select-service"
    ))]
    if let Some(clap_error) = err.downcast_ref::<clap::Error>() {
        let _ = clap_error.print();
        return pyo3::exceptions::PySystemExit::new_err(clap_error.exit_code());
    }

    to_pyerr(err)
}

fn resolve_event_transport_kind(
    discovery_backend: &DiscoveryBackend,
    event_plane: Option<&str>,
) -> PyResult<EventTransportKind> {
    match event_plane {
        Some("nats") => Ok(EventTransportKind::Nats),
        Some("zmq") => Ok(EventTransportKind::Zmq),
        Some("") | None => discovery_backend
            .resolve_event_transport_kind()
            .map_err(to_pyerr),
        Some(other) => Err(PyValueError::new_err(format!(
            "Invalid event_plane value '{other}'. Valid values: 'nats', 'zmq'"
        ))),
    }
}

fn resolve_response_plane_mode(
    response_plane: Option<&str>,
) -> PyResult<Option<ResponsePlaneMode>> {
    match response_plane {
        Some("tcp") => Ok(Some(ResponsePlaneMode::Tcp)),
        Some("quic") => Ok(Some(ResponsePlaneMode::Quic)),
        Some("velo") => Ok(Some(ResponsePlaneMode::Velo)),
        Some("") | None => Ok(None),
        Some(other) => Err(PyValueError::new_err(format!(
            "Invalid response_plane value '{other}'. Valid values: 'tcp', 'quic', 'velo'"
        ))),
    }
}

#[pyfunction(name = "run_kv_indexer")]
#[pyo3(signature = (argv=None))]
fn run_kv_indexer(py: Python<'_>, argv: Option<Vec<String>>) -> PyResult<()> {
    let argv = argv.unwrap_or_default();
    py.detach(move || llm::kv::run_kv_indexer_cli(argv))
        .map_err(standalone_to_pyerr)
}

#[pyfunction(name = "run_slot_tracker")]
#[pyo3(signature = (argv=None))]
fn run_slot_tracker(py: Python<'_>, argv: Option<Vec<String>>) -> PyResult<()> {
    let argv = argv.unwrap_or_default();
    py.detach(move || llm::kv::run_slot_tracker_cli(argv))
        .map_err(standalone_to_pyerr)
}

#[pyfunction(name = "run_select_service")]
#[pyo3(signature = (argv=None))]
#[cfg(feature = "select-service")]
fn run_select_service(py: Python<'_>, argv: Option<Vec<String>>) -> PyResult<()> {
    let argv = argv.unwrap_or_default();
    py.detach(move || {
        llm::kv::run_select_service_cli(argv, linked_worker_selection_policy_registry())
    })
    .map_err(standalone_to_pyerr)
}

#[pyfunction(name = "run_select_service")]
#[pyo3(signature = (argv=None))]
#[cfg(not(feature = "select-service"))]
fn run_select_service(py: Python<'_>, argv: Option<Vec<String>>) -> PyResult<()> {
    let argv = argv.unwrap_or_default();
    py.detach(move || llm::kv::run_select_service_cli(argv))
        .map_err(standalone_to_pyerr)
}

/// Log a message from Python with file and line info
#[pyfunction]
#[pyo3(text_signature = "(level, message, module, file, line)")]
fn log_message(level: &str, message: &str, module: &str, file: &str, line: u32) {
    logging::log_message(level, message, module, file, line);
}

/// True iff built with the `nvtx` feature and `DYN_NVTX` is on (after runtime init).
#[pyfunction]
fn nvtx_enabled() -> bool {
    dynamo_runtime::nvtx::enabled()
}

/// Record a request-scoped NVTX marker: message `<stage>`, payload `rid_key(request_id)`;
/// non-empty `attrs` also emit the `dynamo.request rid=... k=v` identity mark.
/// No formatting or FFI when NVTX is disabled.
#[pyfunction]
#[pyo3(signature = (stage, request_id, attrs=None))]
fn nvtx_request_mark(
    stage: &str,
    request_id: &str,
    attrs: Option<std::collections::HashMap<String, String>>,
) {
    if dynamo_runtime::nvtx::enabled() {
        let attrs = borrowed_attrs(attrs.as_ref());
        dynamo_runtime::nvtx::request_mark_impl(stage, request_id, &attrs);
    }
}

/// Open a request-scoped NVTX start/end range (static stage, payload `rid_key(request_id)`);
/// non-empty `attrs` also emit the identity mark. Inert when NVTX is disabled.
#[pyfunction]
#[pyo3(signature = (stage, request_id, attrs=None))]
fn nvtx_request_range(
    stage: &str,
    request_id: &str,
    attrs: Option<std::collections::HashMap<String, String>>,
) -> NvtxRange {
    let guard = if dynamo_runtime::nvtx::enabled() {
        let attrs = borrowed_attrs(attrs.as_ref());
        dynamo_runtime::nvtx::request_range_impl(stage, request_id, &attrs)
    } else {
        dynamo_runtime::nvtx::NvtxRangeGuard::inactive()
    };
    NvtxRange {
        guard: std::sync::Mutex::new(Some(guard)),
    }
}

fn borrowed_attrs(attrs: Option<&std::collections::HashMap<String, String>>) -> Vec<(&str, &str)> {
    attrs
        .into_iter()
        .flatten()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

/// Handle for a request-scoped NVTX range; ends on `end()`, context exit or drop.
#[pyclass]
struct NvtxRange {
    guard: std::sync::Mutex<Option<dynamo_runtime::nvtx::NvtxRangeGuard>>,
}

#[pymethods]
impl NvtxRange {
    /// End the range. Idempotent.
    fn end(&self) {
        // Dropping the guard ends the range; a poisoned lock still holds a valid Option.
        let guard = self
            .guard
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        drop(guard);
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, _exc: &Bound<'_, pyo3::types::PyTuple>) {
        self.end();
    }
}

/// Generate a deterministic signed int32 ID from a LoRA name using blake3 hash.
#[pyfunction]
#[pyo3(text_signature = "(lora_name)")]
fn lora_name_to_id(lora_name: &str) -> i32 {
    dynamo_lora::lora_name_to_id(lora_name)
}

/// Resolve the routing-side image-placeholder token id for a model using the
/// frontend's static per-family logic. Returns the exact id
/// `OpenAIPreprocessor` substitutes `pad_value` over.
///
/// `model_id` is the HF id (used only in logs; `config.json`'s `model_type`
/// selects the family); `model_dir` is the local directory holding the model
/// configs. Returns `None` when the
/// placeholder, prompt layout, or image-token counter cannot be resolved, so
/// the worker never enables image-key normalization while the frontend is
/// limited to text-prefix routing. Request-time frontend gates are preserved
/// because event normalization only recognizes frontend-issued canonical MM
/// UUIDs.
#[cfg(feature = "mm-routing")]
#[pyfunction]
#[pyo3(text_signature = "(model_id, model_dir)")]
fn resolve_routing_image_token_id(model_id: &str, model_dir: &str) -> Option<u32> {
    let dir = std::path::Path::new(model_dir);
    dynamo_preprocessor::mm_routing::image::resolve_exact_routing_image_token_id(model_id, dir)
}

/// Create an engine and attach it to an endpoint to make it visible to the frontend.
/// This is the main way you create a Dynamo worker / backend.
///
/// If `lora_name` is provided, this function will publish a LoRA adapter instead of a base model:
/// - LoRA path: v1/mdc/{namespace}/{component}/{endpoint}/{instance_id}/{lora_slug}
/// - Base model path: v1/mdc/{namespace}/{component}/{endpoint}/{instance_id}
///
/// For LoRA mode, both `lora_name` and `base_model_path` must be provided together.
/// Providing only one of them will result in an error.
///
/// `indexer_identity` accepts optional `semantics` and `routing_scope` maps of
/// non-empty strings. Each present dimension replaces its derived defaults;
/// omitted dimensions preserve their defaults. Invalid maps fail registration.
#[pyfunction]
#[pyo3(signature = (model_input, model_type, endpoint, model_path, model_name=None, kv_cache_block_size=None, router_config=None, runtime_config=None, user_data=None, custom_template_path=None, media_decoder=None, media_fetcher=None, lora_name=None, base_model_path=None, worker_type=None, needs=None, self_host_metadata=None, *, tensor_model_config=None, ignore_weights=false, max_gpu_lora_count=None, model_aliases=None, skip_model_assets=false, indexer_identity=None))]
#[allow(clippy::too_many_arguments)]
fn register_model<'p>(
    py: Python<'p>,
    model_input: ModelInput,
    model_type: ModelType,
    endpoint: Endpoint,
    model_path: &str,
    model_name: Option<&str>,
    kv_cache_block_size: Option<u32>,
    router_config: Option<PyRouterConfig>,
    runtime_config: Option<ModelRuntimeConfig>,
    user_data: Option<&Bound<'p, PyDict>>,
    custom_template_path: Option<&str>,
    media_decoder: Option<MediaDecoder>,
    media_fetcher: Option<MediaFetcher>,
    lora_name: Option<&str>,
    base_model_path: Option<&str>,
    worker_type: Option<WorkerType>,
    needs: Option<Vec<Vec<WorkerType>>>,
    self_host_metadata: Option<bool>,
    tensor_model_config: Option<&Bound<'p, PyDict>>,
    ignore_weights: bool,
    max_gpu_lora_count: Option<u32>,
    model_aliases: Option<Vec<String>>,
    skip_model_assets: bool,
    indexer_identity: Option<&Bound<'p, PyDict>>,
) -> PyResult<Bound<'p, PyAny>> {
    // Every worker registers with an explicit `worker_type`. Reject `None`
    // outright — a missing role would produce a card whose readiness math
    // is undefined and whose ws_key would collide with other Aggregated
    // workers in the same namespace.
    let Some(worker_type_unwrapped) = worker_type else {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "register_model: `worker_type` is required. Pass one of \
             WorkerType.Prefill / Decode / Encode / Aggregated.",
        ));
    };

    // Prefill and Encode workers receive pre-tokenized requests (their engines
    // preprocess externally), so both require `ModelInput::Tokens`.
    if matches!(
        worker_type_unwrapped,
        WorkerType::Prefill | WorkerType::Encode
    ) && !matches!(model_input, ModelInput::Tokens)
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "register_model: worker_type={:?} requires model_input=ModelInput::Tokens",
            worker_type_unwrapped
        )));
    }

    // Prefill workers never expose an OpenAI surface — they are reached only
    // through the dedicated prefill router, never by the frontend. They MAY,
    // however, carry the legacy `ModelType.Prefill` *marker* bit, which new
    // prefill workers dual-emit so an old frontend still detects them during
    // the cross-version rollout (see `ModelType::Prefill`). So the only thing we
    // reject here is a genuine OpenAI *surface* on a prefill card. Encode
    // workers MAY carry a surface: an sglang multimodal encode worker is the
    // OpenAI front door that delegates generation to an internal worker,
    // whereas a vLLM-style encode helper registers Empty. Serving is driven by
    // `ModelType` (the OpenAI surface); the topology role is by `worker_type`.
    if matches!(worker_type_unwrapped, WorkerType::Prefill) {
        // Strip the allowed Prefill marker bit; whatever remains is a surface.
        let surface = model_type.inner - dynamo_model_card::model_type::ModelType::Prefill;
        if !surface.is_empty() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "register_model: worker_type={:?} must not expose an OpenAI surface \
                 (got model_type={:?}). Use ModelType.Empty or ModelType.Prefill; \
                 the prefill role is carried by worker_type, and ModelType only \
                 describes the OpenAI surface, which prefill workers don't expose.",
                worker_type_unwrapped, model_type.inner
            )));
        }
    }

    let is_actions = model_type.inner.supports_actions();
    if is_actions && !matches!(model_input, ModelInput::Text) {
        return Err(PyValueError::new_err(
            "register_model: ModelType.Actions requires ModelInput.Text (frames pass through opaque)",
        ));
    }

    let model_input = match model_input {
        ModelInput::Text => dynamo_model_card::model_type::ModelInput::Text,
        ModelInput::Tokens => dynamo_model_card::model_type::ModelInput::Tokens,
        ModelInput::Tensor => dynamo_model_card::model_type::ModelInput::Tensor,
    };

    let is_tensor_based = model_type.inner.supports_tensor();
    let is_images = model_type.inner.supports_images();
    let is_audios = model_type.inner.supports_audios();
    let is_videos = model_type.inner.supports_videos();
    let is_realtime = model_type.inner.supports_realtime();

    let model_type_obj = model_type.inner;
    let tensor_model_config = parse_tensor_model_config(tensor_model_config)?;
    if tensor_model_config.is_some() && !is_tensor_based {
        return Err(PyValueError::new_err(
            "tensor_model_config is only valid for TensorBased models",
        ));
    }

    // Model-serving-readiness fields on the MDC. `worker_type` is required
    // (see the check above). Non-Aggregated workers must declare their peers
    // explicitly — an empty `needs` would make them immediately ready with
    // no dependencies, which is only correct for Aggregated.
    let worker_type_value: Option<dynamo_router_protocol::worker_type::WorkerType> =
        Some(worker_type_unwrapped.into());
    let raw_needs: Vec<Vec<WorkerType>> = match (worker_type_unwrapped, needs) {
        (WorkerType::Aggregated, None) => Vec::new(),
        (WorkerType::Aggregated, Some(n)) => n,
        (_, None) => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "register_model: worker_type={:?} requires a non-empty `needs` \
                 (at least one peer worker type the role depends on)",
                worker_type_unwrapped
            )));
        }
        (_, Some(n)) if n.is_empty() => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "register_model: worker_type={:?} requires a non-empty `needs` \
                 (at least one peer worker type the role depends on)",
                worker_type_unwrapped
            )));
        }
        (_, Some(n)) => n,
    };
    let needs_value: Vec<Vec<dynamo_router_protocol::worker_type::WorkerType>> = raw_needs
        .into_iter()
        .map(|alt| alt.into_iter().map(|w| w.into()).collect())
        .collect();

    let inner_path = model_path.to_string();
    let model_name = model_name.map(|n| n.to_string());
    // Only embed router_config in the MDC when the caller explicitly provided it.
    // This preserves backward-compat: workers that don't specify router_config continue to
    // fall back to the frontend-level global router config via the watcher.
    let explicit_router_config: Option<RouterConfig> = router_config.map(|rc| rc.into());
    let model_aliases = model_aliases.unwrap_or_default();

    // Early validation of custom template path
    let custom_template_path_owned = custom_template_path
        .map(|s| {
            let path = PathBuf::from(s);
            if !path.exists() {
                return Err(PyErr::new::<pyo3::exceptions::PyFileNotFoundError, _>(
                    format!("Custom template file does not exist: {}", path.display()),
                ));
            }
            Ok(path)
        })
        .transpose()?;

    let indexer_identity: Option<dynamo_kv_indexer::host::IndexerIdentitySpec> = indexer_identity
        .map(|dict| pythonize::depythonize(dict))
        .transpose()
        .map_err(|err| {
            pyo3::exceptions::PyValueError::new_err(format!("Invalid indexer_identity: {err}"))
        })?;

    let user_data_json = user_data
        .map(|dict| pythonize::depythonize(dict))
        .transpose()
        .map_err(|err| {
            PyErr::new::<PyException, _>(format!("Failed to convert user_data: {}", err))
        })?;

    // Validate LoRA parameters: both or neither must be provided
    if lora_name.is_some() ^ base_model_path.is_some() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "lora_name and base_model_path must both be provided together, or neither",
        ));
    }

    // Determine source_path and lora_identifier based on registration mode
    let (source_path, lora_identifier) = match (lora_name, base_model_path) {
        (Some(lora), Some(base)) => (base.to_string(), Some(lora.to_string())),
        _ => (inner_path, None),
    };

    // Model name: use lora name if present, otherwise provided name or default to source path
    let model_name = lora_identifier
        .clone()
        .or(model_name)
        .or_else(|| Some(source_path.clone()));

    if let Some(cfg) = &runtime_config {
        cfg.validate_config()?;
    }

    let lifecycle_role = match worker_type_unwrapped {
        WorkerType::Prefill => rs::telemetry::LifecycleOperationRole::Prefill,
        WorkerType::Decode => rs::telemetry::LifecycleOperationRole::Decode,
        WorkerType::Encode => rs::telemetry::LifecycleOperationRole::Encode,
        WorkerType::Aggregated => rs::telemetry::LifecycleOperationRole::Worker,
    };
    // The gate of the worker this endpoint serves for, created by its first
    // registration with its metrics exposed on the endpoint's component. It
    // exists before the role is recorded: recording the role, before the card
    // is built and published, is what makes this endpoint a model backend,
    // whose requests that gate admits from now on, even if it is already
    // serving.
    let admission_gate = endpoint
        .admission_gate
        .get_or_create(endpoint.inner.component())
        .map_err(to_pyerr)?;
    endpoint
        .inner
        .set_lifecycle_operation_role(lifecycle_role)
        .map_err(to_pyerr)?;

    crate::future_into_py(py, async move {
        let runtime_config = runtime_config.unwrap_or_default();

        // These model types handle model loading internally. External adapters can
        // opt into the same minimal card without resolving local or HF assets.
        // Ordinary audio registrations retain the builder's metadata and checksum.
        if is_tensor_based
            || is_images
            || is_videos
            || is_realtime
            || is_actions
            || skip_model_assets
        {
            let model_name = model_name.unwrap_or_else(|| source_path.clone());
            let mut card =
                dynamo_model_card::model_card::ModelDeploymentCard::with_name_only(&model_name);
            // Preserve source_path for compatibility checks (LoRA vs base model).
            // Only set if it differs from model_name to preserve legacy MDC checksums.
            if source_path != model_name {
                card.source_path = Some(source_path.clone());
            }

            // Populate lora_info if this is a LoRA registration.
            if let Some(lora_name) = lora_identifier.clone() {
                card.lora = Some(dynamo_model_card::model_card::LoraInfo {
                    name: lora_name,
                    max_gpu_lora_count,
                });
            }
            card.model_type = model_type_obj;
            card.model_input = model_input;
            card.worker_type = worker_type_value;
            card.needs = needs_value.clone();
            card.user_data = user_data_json;
            if is_audios || is_actions {
                card.set_aliases(model_aliases);
            } else if !model_aliases.is_empty() {
                tracing::warn!(
                    model_name = %model_name,
                    "Ignoring served-model-name aliases: not supported for \
                     this minimal model card"
                );
            }

            // For base model (no lora_identifier), propagate LoRA slot capacity so
            // frontend allocator can see idle-but-LoRA-capable workers before first adapter load.
            let mut rc = runtime_config.inner;
            if lora_identifier.is_none() {
                rc.max_gpu_lora_count = max_gpu_lora_count;
            }
            card.runtime_config = rc;
            card.tensor_model_config = tensor_model_config;
            card.router_config = explicit_router_config.clone();
            card.indexer_identity = indexer_identity;

            // Register the Model Deployment Card via discovery interface
            register_model_card(&endpoint.inner, &card)
                .await
                .map_err(|e| PyException::new_err(format!("{}", e)))?;
            admission_gate.record_model_card(&card);

            return Ok(());
        }

        // For non-TensorBased models, resolve the model path (local or fetch from HuggingFace).
        // ModelExpress load paths pass ignore_weights=true because the engine already owns
        // weight acquisition; other load paths keep the default full-fetch behavior.
        let model_path = if fs::exists(&source_path)? {
            PathBuf::from(&source_path)
        } else {
            LocalModel::fetch(&source_path, ignore_weights)
                .await
                .map_err(to_pyerr)?
        };

        let mut builder = dynamo_model_card::local_model::LocalModelBuilder::default();
        builder
            // model path is the physical path on disk of the downloaded model
            .model_path(model_path)
            // source path is what the user gave as `--model-path`, either a real path (in which
            // case it matches model_path above), or an HF repo.
            .source_path(source_path.clone().into())
            // --served_model_name
            .model_name(model_name.clone())
            // --served_model_name aliases (additional names this model responds to)
            .model_aliases(model_aliases)
            .kv_cache_block_size(kv_cache_block_size)
            .router_config(explicit_router_config.clone())
            .indexer_identity(indexer_identity)
            .runtime_config({
                let mut rc = runtime_config.inner;
                // The base worker registration carries the worker's LoRA slot capacity so the
                // frontend allocator sees idle-but-LoRA-capable workers before any adapter is
                // loaded. Adapter registrations (lora_name set) carry it via LoraInfo instead.
                if lora_identifier.is_none() {
                    rc.max_gpu_lora_count = max_gpu_lora_count;
                }
                rc
            })
            .user_data(user_data_json)
            .custom_template_path(custom_template_path_owned)
            .media_decoder(media_decoder.map(|m| m.inner))
            .media_fetcher(media_fetcher.map(|m| m.inner));
        // Absence falls through to the DYN_SELF_HOST_METADATA env var default.
        if let Some(enabled) = self_host_metadata {
            builder.self_host_metadata(enabled);
        }

        let mut local_model = builder.build().await.map_err(to_pyerr)?;

        // Convert lora_identifier (Option<String>) to Option<LoraInfo>
        let lora_info =
            lora_identifier
                .as_ref()
                .map(|name| dynamo_model_card::model_card::LoraInfo {
                    name: name.clone(),
                    max_gpu_lora_count,
                });

        local_model
            .attach(
                &endpoint.inner,
                model_type_obj,
                model_input,
                lora_info,
                worker_type_value,
                needs_value,
            )
            .await
            .map_err(to_pyerr)?;
        admission_gate.record_model_card(local_model.card());

        if let Some(lora_name) = lora_identifier {
            tracing::info!("Registered LoRA '{}' MDC", lora_name);
        } else {
            tracing::info!(
                "Registered base model '{}' MDC",
                model_name.unwrap_or(source_path)
            );
        }

        Ok(())
    })
}

/// Unregister a Model Deployment Card (MDC) from the service registry
///
/// This removes an LLM deployment from the discovery system.
///
/// # Arguments
///
/// * `endpoint` - The endpoint where the model is registered
/// * `lora_name` - Optional LoRA adapter name (if unregistering a LoRA deployment)
///
/// # MDC Path Format
///
/// - Base model: `v1/mdc/{namespace}/{component}/{endpoint}/{instance_id}`
/// - LoRA model: `v1/mdc/{namespace}/{component}/{endpoint}/{instance_id}/{lora_slug}`
#[pyfunction]
#[pyo3(signature = (endpoint, lora_name=None))]
fn unregister_model<'p>(
    py: Python<'p>,
    endpoint: Endpoint,
    lora_name: Option<&str>,
) -> PyResult<Bound<'p, PyAny>> {
    let lora_name_owned = lora_name.map(|s| s.to_string());

    crate::future_into_py(py, async move {
        // Unified detach method handles both base models and LoRA adapters
        LocalModel::detach_from_endpoint(&endpoint.inner, lora_name_owned.as_deref())
            .await
            .map_err(to_pyerr)?;
        Ok(())
    })
}

/// Replace the caller-managed taints on this worker's registered model.
#[pyfunction]
#[pyo3(signature = (endpoint, taints))]
fn update_model_taints<'p>(
    py: Python<'p>,
    endpoint: Endpoint,
    taints: std::collections::HashSet<String>,
) -> PyResult<Bound<'p, PyAny>> {
    crate::future_into_py(py, async move {
        update_model_taints_rs(&endpoint.inner, taints)
            .await
            .map_err(to_pyerr)
    })
}

static FETCH_MODEL_RUNTIME_MISMATCH_WARNING: std::sync::Once = std::sync::Once::new();

/// Return Dynamo's process runtime and register it with an uninitialized PyO3 bridge.
/// Preserve an already selected bridge runtime, warning once if its identity differs.
fn ensure_fetch_model_runtime() -> anyhow::Result<&'static tokio::runtime::Runtime> {
    let primary = rs::Worker::ensure_process_runtime()?;

    let bridge = adopt_bridge_runtime(primary);

    if !std::ptr::eq(bridge, primary) {
        FETCH_MODEL_RUNTIME_MISMATCH_WARNING.call_once(|| {
            tracing::warn!(
                operation = "fetch_model",
                runtime_bridge_mismatch = true,
                pyo3_runtime_id = ?bridge.handle().id(),
                dynamo_runtime_id = ?primary.handle().id(),
                "the pyo3 async bridge was initialized before fetch_model and uses a different \
                 Tokio runtime; model fetch will continue with separate runtimes"
            );
        });
    }

    Ok(primary)
}

/// Download a model from Hugging Face, returning its local path
/// Example: `model_path = await fetch_model("Qwen/Qwen3-0.6B")`
#[pyfunction]
#[pyo3(signature = (remote_name, ignore_weights=false))]
fn fetch_model<'p>(
    py: Python<'p>,
    remote_name: &str,
    ignore_weights: bool,
) -> PyResult<Bound<'p, PyAny>> {
    let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
    let repo = remote_name.to_string();
    ensure_fetch_model_runtime().map_err(to_pyerr)?;
    crate::future_into_py_with_locals(py, locals, async move {
        LocalModel::fetch(&repo, ignore_weights)
            .await
            // pyo3 converts PathBuf to pathlib.Path. The stub returns str.
            .map(std::path::PathBuf::into_os_string)
            .map_err(to_pyerr)
    })
}

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct DistributedRuntime {
    inner: rs::DistributedRuntime,
    event_loop: Py<PyAny>,
    /// The admission gate of the Python worker this runtime serves, shared
    /// with every endpoint it creates: a Python backend's runtime is its
    /// worker, so backends sharing one runtime share one gate.
    admission_gate: WorkerAdmissionGate,
}

impl DistributedRuntime {
    #[allow(dead_code)]
    pub(crate) fn inner(&self) -> &rs::DistributedRuntime {
        &self.inner
    }
}

#[pyclass]
#[derive(Clone)]
struct CancellationToken {
    inner: rs::CancellationToken,
}

#[pyclass(from_py_object)]
#[derive(Clone)]
struct Endpoint {
    inner: rs::component::Endpoint,
    event_loop: Py<PyAny>,
    /// The admission gate of the worker this endpoint serves for: its
    /// runtime's, or the backend `Worker`'s that handed it to its engine.
    admission_gate: WorkerAdmissionGate,
}

#[pyclass(name = "FirstTokenSource")]
#[derive(Clone)]
struct PyFirstTokenSource {
    inner: dynamo_backend_common::first_token::FirstTokenSource,
}

#[pymethods]
impl PyFirstTokenSource {
    #[pyo3(signature = (context, dp_rank=None))]
    fn bind(&self, mut context: PyRefMut<'_, context::Context>, dp_rank: Option<u32>) {
        context.bind_first_token_source(&self.inner, dp_rank);
    }
}

#[pyclass]
#[derive(Clone)]
struct ModelCardInstanceId {
    inner: rs::discovery::ModelCardInstanceId,
}

#[pyclass]
#[derive(Clone)]
struct Client {
    router: rs::pipeline::PushRouter<rmpv::Value, RsAnnotated<rmpv::Value>>,
    endpoint: rs::component::Endpoint,
}

/// A read-only view of an instance's transport, wrapping the runtime
/// `TransportType`. Exposes the transport `kind` ("tcp" / "nats_tcp" / "direct") and its
/// `address`; the address format is transport-specific and not a stable parse
/// target.
#[pyclass(eq, hash, frozen)]
#[derive(Clone, PartialEq, Eq, Hash)]
struct TransportType {
    inner: rs::component::TransportType,
}

#[pymethods]
impl TransportType {
    #[getter]
    fn kind(&self) -> &str {
        match &self.inner {
            rs::component::TransportType::Nats(_) => "nats_tcp",
            rs::component::TransportType::Tcp(_) => "tcp",
            rs::component::TransportType::Direct(_) => "direct",
        }
    }

    #[getter]
    fn address(&self) -> &str {
        self.inner.address()
    }

    fn __repr__(&self) -> String {
        format!(
            "TransportType(kind={:?}, address={:?})",
            self.kind(),
            self.address()
        )
    }
}

/// A read-only view of a single registered instance of an endpoint, wrapping a
/// snapshot of the runtime `Instance`.
#[pyclass(eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
struct Instance {
    inner: rs::component::Instance,
}

#[pymethods]
impl Instance {
    #[getter]
    fn instance_id(&self) -> u64 {
        self.inner.instance_id
    }

    #[getter]
    fn namespace(&self) -> &str {
        &self.inner.namespace
    }

    #[getter]
    fn component(&self) -> &str {
        &self.inner.component
    }

    #[getter]
    fn endpoint(&self) -> &str {
        &self.inner.endpoint
    }

    #[getter]
    fn transport(&self) -> TransportType {
        TransportType {
            inner: self.inner.transport.clone(),
        }
    }

    /// Device type, e.g. "cpu" or "cuda", or None if unspecified.
    #[getter]
    fn device_type(&self) -> Option<&str> {
        self.inner.device_type.as_ref().map(|d| match d {
            rs::component::DeviceType::Cpu => "cpu",
            rs::component::DeviceType::Cuda => "cuda",
        })
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("Instance({})", self.inner)
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, PartialEq)]
struct ModelType {
    inner: dynamo_model_card::model_type::ModelType,
}

#[pymethods]
#[allow(non_upper_case_globals)]
impl ModelType {
    /// Empty value — no OpenAI surface. Used by prefill / encode workers
    /// whose role is carried by `WorkerType` rather than by a ModelType bit.
    /// (Name is `Empty` rather than `None` because `None` is reserved in
    /// Python; `Empty` is also symmetric with the other `ModelType.Foo`
    /// values.)
    #[classattr]
    const Empty: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::empty(),
    };

    #[classattr]
    const Chat: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Chat,
    };
    #[classattr]
    const Completions: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Completions,
    };
    #[classattr]
    const Embedding: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Embedding,
    };
    #[classattr]
    const TensorBased: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::TensorBased,
    };
    /// Legacy prefill marker (no OpenAI surface). The prefill role is
    /// expressed via `WorkerType::Prefill`; this bit is dual-emitted by new
    /// prefill workers for cross-version compatibility so an old frontend
    /// still detects them. Retained only for the cross-version compatibility window.
    #[classattr]
    const Prefill: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Prefill,
    };
    #[classattr]
    const Images: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Images,
    };
    #[classattr]
    const Audios: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Audios,
    };
    #[classattr]
    const Transcriptions: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Transcriptions,
    };
    #[classattr]
    const Videos: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Videos,
    };
    #[classattr]
    const Realtime: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Realtime,
    };
    #[classattr]
    const Actions: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Actions,
    };
    #[classattr]
    const Classify: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Classify,
    };
    #[classattr]
    const Pooling: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Pooling,
    };

    #[classattr]
    const Rerank: Self = ModelType {
        inner: dynamo_model_card::model_type::ModelType::Rerank,
    };

    fn supports_chat(&self) -> bool {
        self.inner.supports_chat()
    }

    fn supports_embedding(&self) -> bool {
        self.inner.supports_embedding()
    }

    fn supports_classify(&self) -> bool {
        self.inner.supports_classify()
    }

    fn supports_pooling(&self) -> bool {
        self.inner.supports_pooling()
    }

    fn supports_rerank(&self) -> bool {
        self.inner.supports_rerank()
    }

    fn __or__(&self, other: &Self) -> Self {
        ModelType {
            inner: self.inner | other.inner,
        }
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, PartialEq)]
enum ModelInput {
    Text = 1,
    Tokens = 2,
    Tensor = 3,
}

/// Processing stage a worker handles.
///
/// Each worker has exactly one role; values are not combinable. To express
/// "an encode worker needs Prefill+Decode OR Aggregated", `register_model`
/// takes `needs` in DNF form (a list of alternative AND-sets). See the Rust
/// `WorkerType` enum in `lib/router/protocol/src/worker_type.rs` and
/// `docs/proposals/health-disagg-readiness.md`.
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkerType {
    Prefill = 1,
    Decode = 2,
    Encode = 3,
    Aggregated = 4,
}

#[pymethods]
impl WorkerType {
    fn __str__(&self) -> &'static str {
        match self {
            WorkerType::Prefill => "prefill",
            WorkerType::Decode => "decode",
            WorkerType::Encode => "encode",
            WorkerType::Aggregated => "aggregated",
        }
    }

    fn __repr__(&self) -> String {
        format!("WorkerType.{:?}", self)
    }
}

impl From<WorkerType> for dynamo_router_protocol::worker_type::WorkerType {
    fn from(w: WorkerType) -> Self {
        match w {
            WorkerType::Prefill => dynamo_router_protocol::worker_type::WorkerType::Prefill,
            WorkerType::Decode => dynamo_router_protocol::worker_type::WorkerType::Decode,
            WorkerType::Encode => dynamo_router_protocol::worker_type::WorkerType::Encode,
            WorkerType::Aggregated => dynamo_router_protocol::worker_type::WorkerType::Aggregated,
        }
    }
}

impl From<dynamo_router_protocol::worker_type::WorkerType> for WorkerType {
    fn from(w: dynamo_router_protocol::worker_type::WorkerType) -> Self {
        match w {
            dynamo_router_protocol::worker_type::WorkerType::Prefill => WorkerType::Prefill,
            dynamo_router_protocol::worker_type::WorkerType::Decode => WorkerType::Decode,
            dynamo_router_protocol::worker_type::WorkerType::Encode => WorkerType::Encode,
            dynamo_router_protocol::worker_type::WorkerType::Aggregated => WorkerType::Aggregated,
        }
    }
}

#[pymethods]
impl DistributedRuntime {
    #[new]
    #[pyo3(signature = (event_loop, discovery_backend, request_plane, enable_nats=None, *, event_plane=None, response_plane=None, worker_gateway_url=None))]
    fn new(
        event_loop: Py<PyAny>,
        discovery_backend: String,
        request_plane: String,
        enable_nats: Option<bool>,
        event_plane: Option<String>,
        response_plane: Option<String>,
        worker_gateway_url: Option<String>,
    ) -> PyResult<Self> {
        if enable_nats.is_some() {
            Python::attach(|py| {
                let warnings = py.import("warnings")?;
                warnings.call_method1(
                    "warn",
                    (
                        "The 'enable_nats' parameter is deprecated and will be removed in a future release. NATS enablement is now determined automatically from the event-plane configuration.",
                        py.import("builtins")?.getattr("DeprecationWarning")?,
                        2i32, // stacklevel
                    ),
                )?;
                Ok::<(), PyErr>(())
            })?;
        }
        let discovery_backend_config = match discovery_backend.as_str() {
            "kubernetes" => DiscoveryBackend::Kubernetes,
            other => {
                let selector: kv::Selector = other.parse().map_err(to_pyerr)?;
                DiscoveryBackend::KvStore(selector)
            }
        };
        let request_plane: RequestPlaneMode = request_plane.parse().map_err(to_pyerr)?;
        let response_plane = resolve_response_plane_mode(response_plane.as_deref())?;
        let event_transport_kind =
            resolve_event_transport_kind(&discovery_backend_config, event_plane.as_deref())?;

        // Give the bridge our runtime before anything spawns on it. `run_input` wraps the whole
        // frontend in `future_into_py`, which spawns through `get_runtime()`, so this is the
        // call that decides which runtime serves traffic.
        let primary = rs::Worker::ensure_process_runtime().map_err(to_pyerr)?;
        // The bridge keeping a runtime of its own is a state to accept rather than a failure to
        // report: `backend::Worker` may have registered this same `RT`, and `dynamo.sglang`
        // reaches `get_runtime()` before we run. Refusing here broke every sglang test.
        let bridge = adopt_bridge_runtime(primary);
        if !std::ptr::eq(bridge, primary) {
            INIT.get_or_init(|| {
                // Both runtimes are sized from DYN_RUNTIME_*, since module init handed the
                // bridge the same builder. The cost is that there are two of them, so the
                // process carries twice the threads that configuration describes.
                tracing::warn!(
                    "the pyo3 async bridge built its own tokio runtime before this \
                     DistributedRuntime was created, so the process now has two; both are sized \
                     from DYN_RUNTIME_*, so the thread counts it describes are doubled"
                );
            });
        }

        // The bridge needed the tokio runtime; this wraps that same one in a dynamo `Runtime`.
        let runtime = rs::Worker::runtime_from_existing().map_err(to_pyerr)?;

        let nats_enabled = request_plane.is_nats()
            || matches!(
                event_transport_kind,
                dynamo_runtime::discovery::EventTransportKind::Nats
            );

        let runtime_config = DistributedConfig {
            discovery_backend: discovery_backend_config,
            nats_config: if nats_enabled {
                Some(dynamo_runtime::transports::nats::ClientOptions::default())
            } else {
                None
            },
            request_plane,
            response_plane,
            event_transport_kind,
        };
        let inner = runtime
            .secondary()
            .block_on(async move {
                let inner = rs::DistributedRuntime::new(runtime, runtime_config).await?;
                match worker_gateway_url {
                    Some(url) => inner.with_worker_gateway(url),
                    None => Ok(inner),
                }
            })
            .map_err(to_pyerr)?;

        Ok(DistributedRuntime {
            inner,
            event_loop,
            admission_gate: WorkerAdmissionGate::default(),
        })
    }

    #[staticmethod]
    fn detached(py: Python) -> PyResult<Self> {
        let primary = rs::Worker::ensure_process_runtime().map_err(to_pyerr)?;
        adopt_bridge_runtime(primary);
        let rt = rs::Worker::runtime_from_existing().map_err(to_pyerr)?;
        let handle = rt.primary();

        let inner = handle
            .block_on(rs::DistributedRuntime::from_settings(rt))
            .map_err(to_pyerr)?;

        Ok(DistributedRuntime {
            inner,
            event_loop: py.None(),
            admission_gate: WorkerAdmissionGate::default(),
        })
    }

    /// Get an endpoint directly by path (e.g., "namespace.component.endpoint" or "dyn://...").
    fn endpoint(&self, path: String) -> PyResult<Endpoint> {
        let trimmed_path = path.trim_start_matches("dyn://");
        let parts: Vec<&str> = trimmed_path.split('.').collect();

        if parts.len() != 3 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid endpoint path '{}'. Expected format: 'namespace.component.endpoint' or 'dyn://namespace.component.endpoint'",
                path
            )));
        }

        let namespace_name = parts[0];
        let component_name = parts[1];
        let endpoint_name = parts[2];

        // Get endpoint using existing chain
        let namespace = self
            .inner
            .namespace(namespace_name.to_string())
            .map_err(to_pyerr)?;
        let component = namespace
            .component(component_name.to_string())
            .map_err(to_pyerr)?;
        let endpoint = component.endpoint(endpoint_name.to_string());

        Ok(Endpoint {
            inner: endpoint,
            event_loop: self.event_loop.clone(),
            admission_gate: self.admission_gate.clone(),
        })
    }

    fn shutdown(&self) {
        self.inner.shutdown();
    }

    /// The response transport this runtime uses ("tcp", "quic" or "velo"),
    /// after the default and the TLS fallback are applied.
    #[getter]
    fn response_plane(&self) -> &'static str {
        self.inner.response_plane().name()
    }

    fn event_loop(&self) -> Py<PyAny> {
        self.event_loop.clone()
    }

    /// Return the local system status server URL if this runtime started one.
    ///
    /// Workers use this in their RL request-plane route descriptor so the
    /// frontend does not need to derive worker system URLs from static env vars.
    fn system_status_server_url(&self) -> Option<String> {
        self.inner
            .system_status_server_info()
            .map(|info| format!("http://{}", info.advertised_socket_addr()))
    }

    /// Register a status-aware handler at `/engine/{name}` on the system listener.
    /// Single-segment names also handle paths below that prefix.
    /// The callback receives `{method, path, body}` and returns `{status, body}`.
    fn register_engine_http_handler(
        &self,
        py: Python<'_>,
        name: String,
        callback: Py<PyAny>,
    ) -> PyResult<()> {
        if self.inner.system_status_server_info().is_none() {
            return Err(to_pyerr("control handlers require DYN_SYSTEM_PORT"));
        }
        let locals = Arc::new(pyo3_async_runtimes::tokio::get_current_locals(py)?);
        let callback = Arc::new(callback);
        let handler: rs::engine_routes::EngineHttpCallback = Arc::new(move |request| {
            let callback = Arc::clone(&callback);
            let locals = Arc::clone(&locals);
            Box::pin(async move {
                let future = Python::attach(|py| {
                    let request = pythonize::pythonize(py, &request)?;
                    let coroutine = callback.call1(py, (request,))?;
                    pyo3_async_runtimes::into_future_with_locals(&locals, coroutine.into_bound(py))
                })?;
                let result = future.await?;
                Python::attach(|py| {
                    pythonize::depythonize::<rs::engine_routes::EngineHttpResponse>(result.bind(py))
                        .map_err(anyhow::Error::from)
                })
            })
        });
        self.inner
            .engine_routes()
            .register_http(name, handler)
            .map_err(to_pyerr)
    }

    fn unregister_engine_http_handler(&self, name: &str) {
        self.inner.engine_routes().unregister_http(name);
    }

    /// Register an async Python callback for /engine/{route_name}
    ///
    /// Args:
    ///     route_name: Route path (e.g., "control/start_profile" → /engine/control/start_profile)
    ///     callback: Async function with signature: async def(body: dict) -> dict
    ///
    /// Example:
    /// ```python
    /// async def start_profile(body: dict) -> dict:
    ///     await engine.start_profile(**body)
    ///     return {"status": "ok"}
    ///
    /// runtime.register_engine_route("control/start_profile", start_profile)
    /// ```
    #[pyo3(signature = (route_name, callback))]
    fn register_engine_route(
        &self,
        py: Python<'_>,
        route_name: String,
        callback: Py<PyAny>,
    ) -> PyResult<()> {
        // Capture TaskLocals at registration time when Python's event loop is running.
        // This is needed because later, when the callback is invoked from an HTTP request,
        // we'll be on a Rust thread without a running Python event loop.
        let locals =
            Arc::new(pyo3_async_runtimes::tokio::get_current_locals(py).map_err(to_pyerr)?);
        let callback = Arc::new(callback);

        // Wrap Python async callback in Rust async closure
        let rust_callback: rs::engine_routes::EngineRouteCallback =
            Arc::new(move |body: serde_json::Value| {
                let callback = callback.clone();
                let locals = locals.clone();

                // Return a boxed future
                Box::pin(async move {
                    // Acquire GIL to call Python callback and convert coroutine to future
                    let py_future = Python::attach(|py| {
                        // Convert body to Python dict
                        let py_body = pythonize::pythonize(py, &body).map_err(|e| {
                            anyhow::anyhow!("Failed to convert request body to Python: {}", e)
                        })?;

                        // Call Python async function to get a coroutine
                        let coroutine = callback.call1(py, (py_body,)).map_err(|e| {
                            anyhow::anyhow!("Failed to call Python callback: {}", e)
                        })?;

                        // Use the TaskLocals captured at registration time
                        pyo3_async_runtimes::into_future_with_locals(
                            &locals,
                            coroutine.into_bound(py),
                        )
                        .map_err(|e| {
                            anyhow::anyhow!("Failed to convert coroutine to future: {}", e)
                        })
                    })?;

                    // Await the Python coroutine (GIL is released during await)
                    let py_result = py_future
                        .await
                        .map_err(|e| anyhow::anyhow!("Python callback failed: {}", e))?;

                    // Convert result back to serde_json::Value
                    Python::attach(|py| {
                        pythonize::depythonize::<serde_json::Value>(py_result.bind(py))
                            .map_err(|e| anyhow::anyhow!("Failed to serialize response: {}", e))
                    })
                })
            });

        self.inner
            .engine_routes()
            .register(&route_name, rust_callback);
        tracing::debug!("Registered engine route: /engine/{}", route_name);
        Ok(())
    }

    /// Set the system-level health status (Ready / NotReady).
    fn set_health_status(&self, ready: bool) -> PyResult<()> {
        let status = if ready {
            config::HealthStatus::Ready
        } else {
            config::HealthStatus::NotReady
        };
        self.inner.system_health().lock().set_health_status(status);
        Ok(())
    }
}

#[pymethods]
impl Endpoint {
    /// Create one fail-open completion source for this serving endpoint.
    fn first_token_source<'p>(
        &self,
        py: Python<'p>,
        worker_type: WorkerType,
    ) -> PyResult<Bound<'p, PyAny>> {
        let endpoint = self.inner.clone();
        crate::future_into_py(py, async move {
            Ok(
                dynamo_backend_common::first_token::FirstTokenSource::for_endpoint(
                    &endpoint,
                    worker_type.into(),
                )
                .await
                .map(|inner| PyFirstTokenSource { inner }),
            )
        })
    }

    #[pyo3(signature = (generator, graceful_shutdown = true, metrics_labels = None, health_check_payload = None, *, track_response_completion = false, worker_grpc_port = None))]
    fn serve_endpoint<'p>(
        &self,
        py: Python<'p>,
        generator: Py<PyAny>,
        graceful_shutdown: Option<bool>,
        metrics_labels: Option<Vec<(String, String)>>,
        health_check_payload: Option<&Bound<'p, PyDict>>,
        track_response_completion: bool,
        worker_grpc_port: Option<u16>,
    ) -> PyResult<Bound<'p, PyAny>> {
        if worker_grpc_port == Some(0) {
            return Err(PyValueError::new_err(
                "worker_grpc_port must be between 1 and 65535",
            ));
        }

        // The network engines read the role per request, so one recorded later
        // by `register_model` takes effect from then on, through the gate of
        // the worker this endpoint serves for.
        let backend_role = engine::BackendRole::of(&self.inner);
        let admission = self.admission_gate.clone();

        // Push egress: the handler pushes each response into a Rust channel via
        // its `response_sender` argument, instead of Rust pulling `__anext__`
        // off its generator on a tokio thread once per response. Selected per
        // handler, purely by signature -- a handler must declare a
        // `response_sender` parameter, which in practice means the TRT-LLM
        // workers' `@push_egress_capable` decorator. NOT `context`, which every
        // handler accepts and would therefore make this check always true,
        // rendering the pull path unreachable. Anything else stays on pull.
        let use_push_egress = push_egress::handler_supports_push(&generator);

        // An endpoint has two doors, and this branch answers for both: the
        // ingress that serves network requests, and the engine registered in
        // the local (in-process) registry.
        //
        // Push endpoints need BOTH. The local registry — used by in-process
        // callers and by the canary health check
        // (`lib/runtime/src/health_check.rs`) — takes a `SingleIn`/`ManyOut`
        // engine, which has nowhere to put a per-request sender. A pull engine
        // over the SAME handler supplies one: called without a
        // `response_sender`, `@push_egress_capable` hands back the handler's
        // own async generator, so that door is ordinary pull egress.
        // Registering it also keeps the endpoint in
        // `SystemHealth::health_check_targets` — without which health status
        // ignores endpoint readiness entirely and falls through to the
        // process-wide `system_health`, a permanent 503 for a worker that never
        // sets it (see `system_health.rs` tests).
        //
        // Both outcomes are logged: push mode is chosen by signature
        // inspection, which can silently answer "no", and without the pull line
        // the only symptom would be the absence of the push line.
        let endpoint_name = self.inner.name().to_string();
        let (ingress, local_engine, grpc_engine): (
            Arc<dyn rs::pipeline::network::PushWorkHandler>,
            rs::local_endpoint_registry::LocalAsyncEngine,
            Option<Arc<engine::PythonNetworkEngine>>,
        ) = if use_push_egress {
            tracing::info!(endpoint = %endpoint_name, "serving endpoint with push egress");
            // Same handler object, two engines: a refcount bump, not a copy.
            let local = Arc::new(engine::PythonAsyncEngine::new(
                generator.clone_ref(py),
                self.event_loop.clone(),
            )?);
            let grpc_engine = worker_grpc_port
                .map(|_| Arc::new(local.network_engine(backend_role.clone(), admission.clone())));
            let ingress = PythonPushEgressIngress::for_engine_with_adapter(
                Arc::new(push_egress::PythonPushEngine::new(
                    generator,
                    self.event_loop.clone(),
                    backend_role,
                    admission,
                )),
                python_payload::PythonIngressPayloadAdapter,
            )
            .map_err(to_pyerr)?;
            (ingress, local, grpc_engine)
        } else {
            tracing::debug!(endpoint = %endpoint_name, "serving endpoint with pull egress");
            let engine = Arc::new(engine::PythonAsyncEngine::new(
                generator,
                self.event_loop.clone(),
            )?);
            let network_engine = Arc::new(engine.network_engine(backend_role, admission));
            let grpc_engine = worker_grpc_port.map(|_| network_engine.clone());
            let ingress = PythonServerStreamingIngress::for_engine_with_adapter(
                network_engine,
                python_payload::PythonIngressPayloadAdapter,
            )
            .map_err(to_pyerr)?;
            (ingress, engine, grpc_engine)
        };

        // Convert Python dict to serde_json::Value if provided and validate it's an object
        let health_payload_json = health_check_payload
            .map(|dict| pythonize::depythonize::<serde_json::Value>(dict))
            .transpose()
            .map_err(|err| {
                pyo3::exceptions::PyTypeError::new_err(format!(
                    "Failed to convert health_check_payload: {}",
                    err
                ))
            })?;

        // Require an object/dict
        if let Some(ref payload) = health_payload_json
            && !payload.is_object()
        {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "health_check_payload must be a JSON object (dict)",
            ));
        }

        let endpoint = if track_response_completion {
            self.inner.clone().track_response_completion()
        } else {
            self.inner.clone()
        };
        let mut builder = endpoint
            .endpoint_builder()
            .metrics_labels(metrics_labels)
            .handler(ingress);

        // Applies to both paths. `start_with_registration` bails if a payload is
        // set while canary is enabled and no local engine is registered; the
        // push branch above registers one precisely so this stays valid.
        if let Some(payload) = health_payload_json {
            builder = builder.health_check_payload(payload);
        }

        let graceful_shutdown = graceful_shutdown.unwrap_or(true);
        let builder = builder.graceful_shutdown(graceful_shutdown);
        let Some((port, grpc_engine)) = worker_grpc_port.zip(grpc_engine) else {
            let builder = builder
                .register_local_engine(local_engine)
                .map_err(to_pyerr)?;
            return crate::future_into_py(
                py,
                async move { builder.start().await.map_err(to_pyerr) },
            );
        };
        let runtime = self.inner.drt().clone();
        crate::future_into_py(py, async move {
            let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::UNSPECIFIED, port))
                .await
                .map_err(|error| {
                    to_pyerr(format!(
                        "could not bind worker gRPC listener on port {port}: {error}"
                    ))
                })?;
            let shutdown = runtime.child_token();
            let _cancel_on_drop = shutdown.clone().drop_guard();
            let drain = graceful_shutdown.then(|| runtime.register_graceful_task());

            // Keep native registration and cleanup together if Python cancels its waiter.
            tokio::spawn(async move {
                let _drain = drain;
                let started = builder
                    .register_local_engine(local_engine)?
                    .start_with_registration()
                    .await?;
                let instance = started.instance().endpoint_instance_id();
                let grpc = rs::pipeline::network::worker_grpc::serve_worker_grpc(
                    listener,
                    instance,
                    grpc_engine,
                    python_payload::PythonIngressPayloadAdapter,
                    shutdown.clone(),
                );
                tokio::pin!(grpc);
                tokio::select! {
                    result = &mut grpc => result.and(started.shutdown().await),
                    () = shutdown.cancelled() => {
                        let (result, cleanup) = tokio::join!(grpc, started.shutdown());
                        result.and(cleanup)
                    }
                }
            })
            .await
            .map_err(to_pyerr)?
            .map_err(to_pyerr)?;
            Ok(())
        })
    }

    /// Serve a bidirectional (streaming-input, streaming-output) endpoint.
    ///
    /// The handler is a Python `async def generate(request_stream)` or
    /// `async def generate(request_stream, context)` coroutine that
    /// returns an async generator. `request_stream` is a
    /// [`PyAsyncRequestStream`] yielding inbound frames as plain Python
    /// objects (dicts/lists/etc.) decoded directly from the configured
    /// request-plane payload codec. The generator yields plain Python
    /// response objects that are serialized directly to that codec.
    ///
    /// Request-stream end (when `__anext__` raises `StopAsyncIteration`)
    /// is *not* a cancellation signal: the caller has merely stopped
    /// sending input. The engine must keep yielding response chunks until
    /// it chooses to return or observes `context.is_stopped()`.
    #[pyo3(signature = (generator, graceful_shutdown = true, metrics_labels = None))]
    fn serve_bidirectional_endpoint<'p>(
        &self,
        py: Python<'p>,
        generator: Py<PyAny>,
        graceful_shutdown: Option<bool>,
        metrics_labels: Option<Vec<(String, String)>>,
    ) -> PyResult<Bound<'p, PyAny>> {
        let engine = Arc::new(engine::PythonBidirectionalEngine::new(
            generator,
            self.event_loop.clone(),
        )?);
        let ingress: Arc<PythonBidirectionalIngress> = Ingress::for_engine_with_adapter(
            engine,
            python_payload::PythonBidirectionalPayloadAdapter,
        )
        .map_err(to_pyerr)?;

        let builder = self
            .inner
            .endpoint_builder()
            .metrics_labels(metrics_labels)
            .handler(ingress);

        // [gluo FIXME] skipping health check for now:
        // both `health_check_payload` and local in-process engine registration
        // are needed and that requires proper implementation of the bidirectional
        // engine type which is too much for this PR.
        //
        // Enabling them for bidirectional engines would require:
        //   1. A `ManyIn`-typed local-registry slot (e.g. a
        //      `LocalBidirectionalEngine` alias plus a
        //      `register_local_bidirectional_engine` builder method).
        //   2. A canary path that wraps the payload as a single-frame input
        //      stream and reads the first response (the current canary builds
        //      `SingleIn::new(payload)`).
        //   3. A `health_check_payload` that can be handled by the model
        //      (e.g. a realtime `session.update`); otherwise the engine yields
        //      an `error` frame and the probe is marked unhealthy.
        //      This needs extra caring because the bidirectional engine is likely
        //      to be stateful.

        // if let Some(payload) = health_payload_json {
        //     builder = builder.health_check_payload(payload);
        // }

        // // Register the engine in the local endpoint registry for in-process calls
        // builder = builder.register_local_engine(engine).map_err(to_pyerr)?;

        let graceful_shutdown = graceful_shutdown.unwrap_or(true);
        crate::future_into_py(py, async move {
            builder
                .graceful_shutdown(graceful_shutdown)
                .start()
                .await
                .map_err(to_pyerr)?;
            Ok(())
        })
    }

    #[pyo3(signature = (router_mode = None))]
    fn client<'p>(
        &self,
        py: Python<'p>,
        router_mode: Option<RouterMode>,
    ) -> PyResult<Bound<'p, PyAny>> {
        let router_mode = router_mode.unwrap_or(RouterMode::RoundRobin);
        let inner = self.inner.clone();
        crate::future_into_py(py, async move {
            let client = inner.client().await.map_err(to_pyerr)?;
            let push_router =
                rs::pipeline::PushRouter::<rmpv::Value, RsAnnotated<rmpv::Value>>::from_client_with_options(
                    client,
                    router_mode.into(),
                    dynamo_router_host::plugins::push_router_options(),
                )
                .await
                .map_err(to_pyerr)?;
            Ok(Client {
                router: push_router,
                endpoint: inner,
            })
        })
    }

    // Opaque unique ID for this worker. May change over worker lifetime.
    fn connection_id(&self) -> u64 {
        self.inner.drt().connection_id()
    }

    /// Get a RuntimeMetrics helper for creating Prometheus metrics
    #[getter]
    fn metrics(&self) -> prometheus_metrics::RuntimeMetrics {
        prometheus_metrics::RuntimeMetrics::from_endpoint(self.inner.clone())
    }

    /// Active requests on an endpoint configured to track response completion.
    fn inflight_requests(&self) -> Option<i64> {
        self.inner.inflight_requests()
    }

    /// Unregister this endpoint instance from discovery.
    ///
    /// This removes the endpoint from the instances bucket, preventing the router
    /// from sending requests to this worker. Use this when a worker is sleeping
    /// and should not receive any requests.
    fn unregister_endpoint_instance<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyAny>> {
        let inner = self.inner.clone();
        crate::future_into_py(py, async move {
            inner
                .unregister_endpoint_instance()
                .await
                .map_err(to_pyerr)?;
            Ok(())
        })
    }

    /// Re-register this endpoint instance to discovery.
    ///
    /// This adds the endpoint back to the instances bucket, allowing the router
    /// to send requests to this worker again. Use this when a worker wakes up
    /// and should start receiving requests.
    fn register_endpoint_instance<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyAny>> {
        let inner = self.inner.clone();
        crate::future_into_py(py, async move {
            inner.register_endpoint_instance().await.map_err(to_pyerr)?;
            Ok(())
        })
    }
}

#[pymethods]
impl ModelCardInstanceId {
    // (namespace, component, endpoint)
    // TODO: Can these be borrowed as &str?
    fn triple(&self) -> (String, String, String) {
        (
            self.inner.namespace.clone(),
            self.inner.component.clone(),
            self.inner.endpoint.clone(),
        )
    }
}

#[pymethods]
impl Client {
    /// Get list of current instances.
    /// Replaces endpoint_ids.
    fn instance_ids(&self) -> Vec<u64> {
        self.router.client.instance_ids()
    }

    /// Get a snapshot of the current instances with full transport details.
    /// Like `instance_ids()`, the result is a snapshot of the watched instance
    /// set; pair with `wait_for_instances()` to block until instances exist.
    fn instances(&self) -> Vec<Instance> {
        self.router
            .client
            .instances()
            .into_iter()
            .map(|inner| Instance { inner })
            .collect()
    }

    /// Wait for an instance to be available for work.
    /// Replaces wait_for_endpoints.
    fn wait_for_instances<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyAny>> {
        let inner = self.router.client.clone();
        crate::future_into_py(py, async move {
            inner
                .wait_for_routable_instances()
                .await
                .map(|v| v.into_iter().map(|cei| cei.id()).collect::<Vec<u64>>())
                .map_err(to_pyerr)
        })
    }

    /// Wait for exactly one ready endpoint instance whose MDC runtime_data contains
    /// the requested JSON string value.
    #[pyo3(signature = (key, value, timeout_s=None))]
    fn wait_for_instance_by_runtime_data<'p>(
        &self,
        py: Python<'p>,
        key: String,
        value: String,
        timeout_s: Option<f64>,
    ) -> PyResult<Bound<'p, PyAny>> {
        let endpoint = self.endpoint.clone();
        crate::future_into_py(py, async move {
            let last_matches = Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
            let wait_state = last_matches.clone();
            let error_key = key.clone();
            let error_value = value.clone();
            let wait = async move {
                let mut rx = dynamo_state_sync::runtime_configs::runtime_config_watch(
                    &endpoint,
                    endpoint.drt().primary_token(),
                )
                .await
                .map_err(to_pyerr)?;

                loop {
                    let matches: Vec<u64> = rx
                        .borrow_and_update()
                        .iter()
                        .filter_map(|(worker_id, runtime_config)| {
                            let matched = runtime_config
                                .runtime_data
                                .get(&key)
                                .and_then(|value| value.as_str())
                                == Some(value.as_str());
                            matched.then_some(*worker_id)
                        })
                        .collect();

                    if let Ok(mut last) = wait_state.lock() {
                        *last = matches.clone();
                    }

                    if let [worker_id] = matches.as_slice() {
                        return Ok(*worker_id);
                    }

                    rx.changed().await.map_err(to_pyerr)?;
                }
            };

            if let Some(timeout_s) = timeout_s {
                if !timeout_s.is_finite() || timeout_s < 0.0 {
                    return Err(PyValueError::new_err(
                        "timeout_s must be a finite non-negative number",
                    ));
                }
                let timeout = std::time::Duration::from_secs_f64(timeout_s);
                tokio::time::timeout(timeout, wait).await.map_err(|_| {
                    let matches = last_matches
                        .lock()
                        .map(|matches| matches.clone())
                        .unwrap_or_default();
                    PyTimeoutError::new_err(format!(
                        "Timed out waiting for one endpoint instance with runtime_data[{error_key:?}] == {error_value:?}; last_match_count={}, matching_ids={matches:?}",
                        matches.len(),
                    ))
                })?
            } else {
                wait.await
            }
        })
    }

    /// Wait until at least `min_count` ready endpoint instances have MDC runtime_data
    /// containing the requested JSON string value; returns their sorted worker ids.
    #[pyo3(signature = (key, value, min_count, timeout_s=None))]
    fn wait_for_instances_by_runtime_data<'p>(
        &self,
        py: Python<'p>,
        key: String,
        value: String,
        min_count: usize,
        timeout_s: Option<f64>,
    ) -> PyResult<Bound<'p, PyAny>> {
        if min_count == 0 {
            return Err(PyValueError::new_err("min_count must be positive"));
        }
        let endpoint = self.endpoint.clone();
        crate::future_into_py(py, async move {
            // Scope the discovery watcher to this lookup so every exit path stops it.
            let lifecycle = endpoint.drt().primary_token().child_token();
            let _guard = lifecycle.clone().drop_guard();
            let mut last_matches: Vec<u64> = Vec::new();
            let wait = async {
                let mut rx = dynamo_state_sync::runtime_configs::runtime_config_watch(
                    &endpoint,
                    lifecycle.clone(),
                )
                .await
                .map_err(to_pyerr)?;

                loop {
                    let mut matches: Vec<u64> = rx
                        .borrow_and_update()
                        .iter()
                        .filter_map(|(worker_id, runtime_config)| {
                            let matched = runtime_config
                                .runtime_data
                                .get(&key)
                                .and_then(|value| value.as_str())
                                == Some(value.as_str());
                            matched.then_some(*worker_id)
                        })
                        .collect();
                    matches.sort_unstable();

                    if matches.len() >= min_count {
                        return Ok(matches);
                    }
                    last_matches = matches;

                    rx.changed().await.map_err(to_pyerr)?;
                }
            };

            if let Some(timeout_s) = timeout_s {
                if !timeout_s.is_finite() || timeout_s < 0.0 {
                    return Err(PyValueError::new_err(
                        "timeout_s must be a finite non-negative number",
                    ));
                }
                let timeout = std::time::Duration::from_secs_f64(timeout_s);
                let result = tokio::time::timeout(timeout, wait).await;
                match result {
                    Ok(result) => result,
                    Err(_) => Err(PyTimeoutError::new_err(format!(
                        "Timed out waiting for {min_count} endpoint instances with runtime_data[{key:?}] == {value:?}; last_match_count={}, matching_ids={last_matches:?}",
                        last_matches.len(),
                    ))),
                }
            } else {
                wait.await
            }
        })
    }

    /// Watch the runtime config of each instance of this endpoint: an async
    /// iterator of `{instance_id: ModelRuntimeConfig}` maps, one per change.
    fn watch_runtime_configs(&self) -> RuntimeConfigWatch {
        RuntimeConfigWatch {
            state: Arc::new(RuntimeConfigWatchState {
                endpoint: self.endpoint.clone(),
                lifecycle: self.endpoint.drt().primary_token().child_token(),
                watch: tokio::sync::OnceCell::new(),
            }),
        }
    }

    /// Issue a request to the endpoint using the default routing strategy.
    #[pyo3(signature = (request, annotated=DEFAULT_ANNOTATED_SETTING, context=None))]
    fn generate<'p>(
        &self,
        py: Python<'p>,
        request: Py<PyAny>,
        annotated: Option<bool>,
        context: Option<context::Context>,
    ) -> PyResult<Bound<'p, PyAny>> {
        self.random(py, request, annotated, context)
    }

    /// Send a request to the next endpoint in a round-robin fashion.
    #[pyo3(signature = (request, annotated=DEFAULT_ANNOTATED_SETTING, context=None))]
    fn round_robin<'p>(
        &self,
        py: Python<'p>,
        request: Py<PyAny>,
        annotated: Option<bool>,
        context: Option<context::Context>,
    ) -> PyResult<Bound<'p, PyAny>> {
        self.route_request(py, request, annotated, context, ClientRoute::RoundRobin)
    }

    /// Send a request to a random endpoint.
    #[pyo3(signature = (request, annotated=DEFAULT_ANNOTATED_SETTING, context=None))]
    fn random<'p>(
        &self,
        py: Python<'p>,
        request: Py<PyAny>,
        annotated: Option<bool>,
        context: Option<context::Context>,
    ) -> PyResult<Bound<'p, PyAny>> {
        self.route_request(py, request, annotated, context, ClientRoute::Random)
    }

    /// Send a request using device-aware weighted routing.
    /// Preferentially routes to GPU (CUDA) workers; CPU workers receive overflow
    /// only when GPU workers are sufficiently loaded (controlled by DYN_ENCODER_CUDA_TO_CPU_RATIO).
    /// With the default ratio of 8, all requests go to GPU workers unless they are
    /// handling 8x more load than CPU workers.
    #[pyo3(signature = (request, annotated=DEFAULT_ANNOTATED_SETTING, context=None))]
    fn device_aware_weighted<'p>(
        &self,
        py: Python<'p>,
        request: Py<PyAny>,
        annotated: Option<bool>,
        context: Option<context::Context>,
    ) -> PyResult<Bound<'p, PyAny>> {
        self.route_request(
            py,
            request,
            annotated,
            context,
            ClientRoute::DeviceAwareWeighted,
        )
    }

    /// Directly send a request to a specific endpoint.
    #[pyo3(signature = (request, instance_id, annotated=DEFAULT_ANNOTATED_SETTING, context=None))]
    fn direct<'p>(
        &self,
        py: Python<'p>,
        request: Py<PyAny>,
        instance_id: u64,
        annotated: Option<bool>,
        context: Option<context::Context>,
    ) -> PyResult<Bound<'p, PyAny>> {
        self.route_request(
            py,
            request,
            annotated,
            context,
            ClientRoute::Direct(instance_id),
        )
    }
}

#[derive(Clone, Copy)]
enum ClientRoute {
    RoundRobin,
    Random,
    DeviceAwareWeighted,
    /// The destination instance, which the client span also records.
    Direct(u64),
}

impl ClientRoute {
    fn span(self, context: &context::Context) -> tracing::Span {
        match self {
            Self::RoundRobin => get_span_for_context(context, "round_robin"),
            Self::Random => get_span_for_context(context, "random"),
            Self::DeviceAwareWeighted => get_span_for_context(context, "device_aware_weighted"),
            Self::Direct(instance_id) => {
                get_span_for_direct_context(context, "direct", &instance_id.to_string())
            }
        }
    }

    async fn dispatch(
        self,
        router: &rs::pipeline::PushRouter<rmpv::Value, RsAnnotated<rmpv::Value>>,
        request: SingleIn<rmpv::Value>,
    ) -> anyhow::Result<ManyOut<RsAnnotated<rmpv::Value>>> {
        match self {
            Self::RoundRobin => router.round_robin(request).await,
            Self::Random => router.random(request).await,
            Self::DeviceAwareWeighted => router.device_aware_weighted(request).await,
            Self::Direct(instance_id) => router.direct(request, instance_id).await,
        }
    }
}

impl Client {
    // The request converts before the future is created, so a conversion error raises
    // at the call rather than at the await.
    fn route_request<'p>(
        &self,
        py: Python<'p>,
        request: Py<PyAny>,
        annotated: Option<bool>,
        context: Option<context::Context>,
        route: ClientRoute,
    ) -> PyResult<Bound<'p, PyAny>> {
        let request: rmpv::Value = pythonize::depythonize(&request.into_bound(py))?;
        let request_ctx = create_request_context(request, &context);
        let annotated = annotated.unwrap_or(false);

        let client = self.router.clone();

        crate::future_into_py(py, async move {
            let stream = match context {
                // Always instrument with appropriate span (none if no trace context)
                Some(context) => {
                    route
                        .dispatch(&client, request_ctx)
                        .instrument(route.span(&context))
                        .await
                }
                None => route.dispatch(&client, request_ctx).await,
            }
            .map_err(to_pyerr)?;
            let (tx, rx) = tokio::sync::mpsc::channel(32);
            tokio::spawn(process_stream(stream, tx));
            Ok(AsyncResponseStream::new(rx, annotated))
        })
    }
}

pub(crate) async fn pump_responses<T, F>(
    mut stream: EngineStream<RsAnnotated<T>>,
    tx: tokio::sync::mpsc::Sender<RsAnnotated<PendingPy>>,
    mut on_item: F,
) -> Result<(), ()>
where
    T: Into<PendingPy>,
    F: FnMut(&mut RsAnnotated<T>),
{
    while let Some(mut response) = stream.next().await {
        on_item(&mut response);
        let annotated = response.map_data(|data| Ok(data.into()));
        let is_error = annotated.is_error();

        tx.send(annotated).await.map_err(|_| ())?;

        if is_error {
            break;
        }
    }
    Ok(())
}

async fn process_stream(
    stream: EngineStream<RsAnnotated<rmpv::Value>>,
    tx: tokio::sync::mpsc::Sender<RsAnnotated<PendingPy>>,
) {
    if pump_responses(stream, tx, |_| {}).await.is_err() {
        tracing::debug!(receiver_closed = true, "Stopped sending responses");
    }
}

/// A response that becomes a Python object only when it is handed to Python.
///
/// A response stream's `__anext__` future returns it. pyo3-async-runtimes converts a future's
/// result on a blocking task, so the conversion takes the GIL there and not on a runtime
/// worker, which must not wait for it (see `engine::invoke_generator`).
// Boxing the larger variant would cost an allocation per streamed item.
#[allow(clippy::large_enum_variant)]
pub(crate) enum PendingPy {
    Value(rmpv::Value),
    EngineOutput(LLMEngineOutput),
}

impl From<rmpv::Value> for PendingPy {
    fn from(value: rmpv::Value) -> Self {
        Self::Value(value)
    }
}

impl From<LLMEngineOutput> for PendingPy {
    fn from(output: LLMEngineOutput) -> Self {
        Self::EngineOutput(output)
    }
}

impl<'py> IntoPyObject<'py> for PendingPy {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Self::Value(value) => pythonize::pythonize(py, &value),
            Self::EngineOutput(output) => pythonize::pythonize(py, &output),
        }
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// What [`AsyncResponseStream`] yields: the response's data, or the whole response as an
/// [`Annotated`].
enum StreamItem {
    Data(PendingPy),
    Annotated(RsAnnotated<PendingPy>),
}

impl<'py> IntoPyObject<'py> for StreamItem {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self {
            Self::Data(data) => data.into_pyobject(py),
            Self::Annotated(response) => {
                let RsAnnotated {
                    data,
                    id,
                    event,
                    comment,
                    error,
                } = response;
                let data = data
                    .map(|data| data.into_pyobject(py).map(Bound::unbind))
                    .transpose()?;
                let inner = RsAnnotated {
                    data,
                    id,
                    event,
                    comment,
                    error,
                };
                Ok(Bound::new(py, Annotated { inner })?.into_any())
            }
        }
    }
}

#[pyclass]
pub(crate) struct AsyncResponseStream {
    rx: Arc<Mutex<tokio::sync::mpsc::Receiver<RsAnnotated<PendingPy>>>>,
    annotated: bool,
    /// The stream of a `RoutedEngine`, whose errors raise `RoutedEngineError`.
    routed_engine: bool,
}

impl AsyncResponseStream {
    pub(crate) fn new(
        rx: tokio::sync::mpsc::Receiver<RsAnnotated<PendingPy>>,
        annotated: bool,
    ) -> Self {
        Self {
            rx: Arc::new(Mutex::new(rx)),
            annotated,
            routed_engine: false,
        }
    }

    /// The annotated response stream of a `RoutedEngine`.
    pub(crate) fn routed_engine(rx: tokio::sync::mpsc::Receiver<RsAnnotated<PendingPy>>) -> Self {
        Self {
            routed_engine: true,
            ..Self::new(rx, true)
        }
    }
}

#[pymethods]
impl AsyncResponseStream {
    /// This method is required to implement the `AsyncIterator` protocol.
    #[pyo3(name = "__aiter__")]
    fn aiter(slf: PyRef<Self>, py: Python) -> PyResult<Py<PyAny>> {
        slf.into_py_any(py)
    }
    /// This method is required to implement the `AsyncIterator` protocol.
    #[pyo3(name = "__anext__")]
    fn next<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyAny>> {
        let rx = self.rx.clone();
        let annotated = self.annotated;
        let routed_engine = self.routed_engine;

        crate::future_into_py(py, async move {
            loop {
                let value = rx.lock().await.recv().await;
                match value {
                    Some(response) => {
                        let response =
                            crate::errors::check_response_error(response, routed_engine)?;

                        if annotated {
                            return Ok(StreamItem::Annotated(response));
                        } else {
                            match response.data {
                                Some(data) => return Ok(StreamItem::Data(data)),
                                None => continue,
                            }
                        }
                    }
                    None => return Err(PyStopAsyncIteration::new_err("Stream exhausted")),
                }
            }
        })
    }
}

/// Python-visible inbound iterator for bidirectional engines. Wraps an
/// mpsc receiver of Python-owned request frames; `__anext__` is a thin
/// `.recv()` that returns the next `Py<PyAny>` directly, with no per-frame
/// GIL acquisition or value conversion on the consumer side. The producer
/// moves the object decoded by the ingress adapter onto the channel.
///
/// Termination follows the same shape as `AsyncResponseStream`: when the
/// channel returns `None`, `__anext__` raises `PyStopAsyncIteration` and
/// the iterator is exhausted. Note that input-stream end is *not* a
/// cancellation signal — engines must keep yielding response chunks until
/// they decide to return or observe `context.is_stopped()`.
#[pyclass]
pub(crate) struct PyAsyncRequestStream {
    rx: Arc<Mutex<tokio::sync::mpsc::Receiver<Py<PyAny>>>>,
}

impl PyAsyncRequestStream {
    pub(crate) fn new(rx: tokio::sync::mpsc::Receiver<Py<PyAny>>) -> Self {
        Self {
            rx: Arc::new(Mutex::new(rx)),
        }
    }
}

#[pymethods]
impl PyAsyncRequestStream {
    /// Required by the `AsyncIterator` protocol.
    #[pyo3(name = "__aiter__")]
    fn aiter(slf: PyRef<Self>, py: Python) -> PyResult<Py<PyAny>> {
        slf.into_py_any(py)
    }

    /// Required by the `AsyncIterator` protocol. Returns an awaitable
    /// resolving to the next Python-owned frame, or raises
    /// `StopAsyncIteration` when the inbound channel is closed.
    #[pyo3(name = "__anext__")]
    fn next<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyAny>> {
        let rx = self.rx.clone();
        crate::future_into_py(py, async move {
            match rx.lock().await.recv().await {
                Some(pyobj) => Ok(pyobj),
                None => Err(PyStopAsyncIteration::new_err("Request stream exhausted")),
            }
        })
    }
}

/// The async iterator `Client.watch_runtime_configs()` returns. It reads
/// `runtime_config_watch`, the watch the router reads, and yields its map each
/// time the map changes. The watch starts on the first `__anext__` and stops
/// when the runtime shuts down, or once this object and every pending
/// `__anext__` are gone.
#[pyclass]
pub(crate) struct RuntimeConfigWatch {
    state: Arc<RuntimeConfigWatchState>,
}

struct RuntimeConfigWatchState {
    endpoint: rs::component::Endpoint,
    /// Bounds the watch's background tasks; cancelled on drop.
    lifecycle: rs::CancellationToken,
    watch: tokio::sync::OnceCell<Mutex<dynamo_state_sync::runtime_configs::RuntimeConfigWatch>>,
}

impl Drop for RuntimeConfigWatchState {
    fn drop(&mut self) {
        self.lifecycle.cancel();
    }
}

#[pymethods]
impl RuntimeConfigWatch {
    /// Required by the `AsyncIterator` protocol.
    #[pyo3(name = "__aiter__")]
    fn aiter(slf: PyRef<Self>, py: Python) -> PyResult<Py<PyAny>> {
        slf.into_py_any(py)
    }

    /// Required by the `AsyncIterator` protocol. Resolves to the next map once
    /// it differs from the last one returned, or raises `StopAsyncIteration`
    /// when the watch has stopped.
    #[pyo3(name = "__anext__")]
    fn next<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyAny>> {
        let state = self.state.clone();
        crate::future_into_py(py, async move {
            let watch = state
                .watch
                .get_or_try_init(|| async {
                    dynamo_state_sync::runtime_configs::runtime_config_watch(
                        &state.endpoint,
                        state.lifecycle.clone(),
                    )
                    .await
                    .map(Mutex::new)
                })
                .await
                .map_err(to_pyerr)?;
            let mut watch = watch.lock().await;
            if watch.changed().await.is_err() {
                return Err(PyStopAsyncIteration::new_err(
                    "Runtime config watch stopped",
                ));
            }
            Ok(watch
                .borrow_and_update()
                .iter()
                .map(|(instance_id, config)| {
                    (
                        *instance_id,
                        ModelRuntimeConfig {
                            inner: config.clone(),
                        },
                    )
                })
                .collect::<std::collections::HashMap<_, _>>())
        })
    }
}

#[pyclass]
struct Annotated {
    inner: RsAnnotated<Py<PyAny>>,
}

#[pymethods]
impl Annotated {
    #[new]
    fn new(data: Py<PyAny>) -> Self {
        Annotated {
            inner: RsAnnotated::from_data(data),
        }
    }

    fn is_error(&self) -> bool {
        self.inner.is_error()
    }

    fn data(&self) -> Option<Py<PyAny>> {
        self.inner.data.clone()
    }

    fn event(&self) -> Option<String> {
        self.inner.event.clone()
    }

    fn comments(&self) -> Option<Vec<String>> {
        self.inner.comment.clone()
    }

    fn id(&self) -> Option<String> {
        self.inner.id.clone()
    }

    #[pyo3(name = "__repr__")]
    fn _repr(&self, py: Python) -> String {
        let data = self.inner.data.clone().map(|obj| {
            obj.call_method0(py, "__repr__")
                .and_then(|repr_obj| repr_obj.extract::<Py<PyString>>(py).map_err(Into::into))
                .map(|py_str| py_str.to_string_lossy(py).into_owned())
                .unwrap_or_else(|_| "<failed_repr>".to_string())
        });

        format!(
            "Annotated(data={}, event={}, comment={:?}, id={})",
            data.unwrap_or_else(|| "<no_data>".to_string()),
            self.inner.event.as_deref().unwrap_or("None"),
            self.inner.comment.as_deref().unwrap_or(&[]),
            self.inner.id.as_deref().unwrap_or("None")
        )
    }
}
