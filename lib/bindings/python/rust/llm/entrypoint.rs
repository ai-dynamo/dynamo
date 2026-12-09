// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fmt::Display;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use pyo3::{
    exceptions::{PyException, PyValueError},
    prelude::*,
};
use pyo3_async_runtimes::TaskLocals;

use dynamo_backend_common::admission_gate::WorkerAdmissionGate;
use dynamo_backend_common::direct::{DirectEngineOptions, DirectEngineSpec};
use dynamo_backend_common::plugins::{self, EngineParameters, host::EnginePluginRegistryHostExt};
use dynamo_discovery::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
use dynamo_discovery::{ChatEngineFactoryCallback, PrefillRoutedEngine};
use dynamo_kv_indexer::host::ApproximateCachePolicyKind as RsApproximateCachePolicyKind;
use dynamo_kv_router::config::{
    KvRouterConfig as RsKvRouterConfig, apply_deprecated_overlap_score_weight_override,
};
use dynamo_llm::entrypoint::EngineConfig as RsEngineConfig;
use dynamo_llm::entrypoint::input::Input;
use dynamo_mocker_engine::make_mocker_engine;
use dynamo_model_card::frontend_config::{
    ChatTemplateDefaults, FrontendApiConfig, MediaRejectionConfig, MetricsConfig,
};
use dynamo_model_card::local_model::DEFAULT_HTTP_PORT;
use dynamo_model_card::local_model::runtime_config::TokenizerBackend;
use dynamo_model_card::local_model::{LocalModel, LocalModelBuilder, NativeParserOverrides};
use dynamo_model_card::model_card::ModelDeploymentCard as RsModelDeploymentCard;
use dynamo_model_card::reasoning_field::ReasoningField;
use dynamo_model_card::router_config::LoadThresholdConfig as RsLoadThresholdConfig;
use dynamo_model_card::router_config::RouterConfig as RsRouterConfig;
use dynamo_preprocessor::request_envelope::RequestEnvelope;
use dynamo_router_host::session_affinity::SessionAffinityMode as RsSessionAffinityMode;
use dynamo_scheduler::host::{
    RouterPrefillLoadModel as RsRouterPrefillLoadModel,
    TrackingHashAlgorithm as RsTrackingHashAlgorithm,
};
use dynamo_worker_selection::host::ConditionalDisaggPolicyKind as RsConditionalDisaggPolicyKind;

use super::ais_callback::create_ais_prefill_load_estimator;
use super::replay::{
    materialize_mocker_config, mocker_config_from_json, mocker_config_from_python,
};
use dynamo_mocker::config::MockerConfig;
use dynamo_runtime::discovery::ModelCardInstanceId as RsModelCardInstanceId;
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::protocols::EndpointId;

use super::local_model::ModelRuntimeConfig;
use super::model_card::ModelDeploymentCard;
use crate::RouterMode;
use crate::engine::PythonAsyncEngine;

fn validate_kv_router_config(config: &RsKvRouterConfig) -> PyResult<()> {
    config.validate().map_err(PyValueError::new_err)
}

fn warn_overlap_score_weight_deprecated() {
    tracing::warn!("overlap_score_weight is deprecated; use prefill_load_scale");
}

fn apply_deprecated_overlap_score_weight(
    value: f64,
    overlap_score_credit: &mut f64,
    prefill_load_scale: &mut f64,
) {
    warn_overlap_score_weight_deprecated();
    apply_deprecated_overlap_score_weight_override(value, overlap_score_credit, prefill_load_scale);
}

#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
#[repr(i32)]
pub enum EngineType {
    Echo = 1,
    Dynamic = 2,
    Mocker = 3,
}

#[pyclass(from_py_object)]
#[derive(Default, Clone, Debug)]
pub struct KvRouterConfig {
    inner: RsKvRouterConfig,
}

impl KvRouterConfig {
    pub fn inner(&self) -> RsKvRouterConfig {
        self.inner.clone()
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Debug)]
pub struct AisPerfConfig {
    config: serde_json::Value,
}

impl AisPerfConfig {
    pub(crate) fn config(&self) -> &serde_json::Value {
        &self.config
    }
}

pub(super) fn normalize_ais_perf_config(
    py: Python<'_>,
    config: &Bound<'_, PyAny>,
) -> PyResult<serde_json::Value> {
    let mapping = if config.hasattr("to_dict")? {
        config.call_method0("to_dict")?
    } else {
        py.import("builtins")?.call_method1("dict", (config,))?
    };
    let canonical = py
        .import("aisim_core.sdk")?
        .getattr("ForwardPassPerfModelConfig")?
        .call((), Some(mapping.cast::<pyo3::types::PyDict>()?))?;
    Ok(pythonize::depythonize(&canonical.call_method0("to_dict")?)?)
}

#[pymethods]
impl AisPerfConfig {
    #[new]
    fn new(py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            config: normalize_ais_perf_config(py, config)?,
        })
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let text = serde_json::to_string(&self.config).map_err(to_pyerr)?;
        Ok(py.import("json")?.call_method1("loads", (text,))?.unbind())
    }
}

#[pymethods]
impl KvRouterConfig {
    #[new]
    #[pyo3(signature = (overlap_score_weight=None, host_cache_hit_weight=0.75, disk_cache_hit_weight=0.25, router_temperature=0.0, use_kv_events=true, *, router_replica_sync=false, router_track_active_blocks=true, router_track_output_blocks=false, router_assume_kv_reuse=true, router_track_prefill_tokens=true, router_prefill_load_model="none", router_ttl_secs=120.0, router_approximate_cache_policy="ttl", router_queue_threshold=None, router_event_threads=4, router_queue_policy="fcfs", use_remote_indexer=false, serve_indexer=false, enable_session_prefix_index=false, shared_cache_multiplier=None, shared_cache_type="none", router_predicted_ttl_secs=None, conditional_disagg_enabled=false, conditional_disagg_policy="isl_bounding", conditional_disagg_eff_isl_threshold=2048, conditional_disagg_eff_isl_ratio_threshold=0.7, conditional_disagg_prefill_busy_threshold=None, conditional_disagg_decode_busy_threshold=None, overlap_score_credit=1.0, overlap_score_credit_decay=0.0, prefill_load_scale=1.0, decode_active_request_weight=0.0, router_policy_config=None, router_prefill_policy=None, router_decode_policy=None, router_tracking_hash="public-xxh3-v1", router_tracking_key_file=None, router_tracking_key_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        overlap_score_weight: Option<f64>,
        host_cache_hit_weight: f64,
        disk_cache_hit_weight: f64,
        router_temperature: f64,
        use_kv_events: bool,
        router_replica_sync: bool,
        router_track_active_blocks: bool,
        router_track_output_blocks: bool,
        router_assume_kv_reuse: bool,
        router_track_prefill_tokens: bool,
        router_prefill_load_model: &str,
        router_ttl_secs: f64,
        router_approximate_cache_policy: &str,
        router_queue_threshold: Option<f64>,
        router_event_threads: u32,
        router_queue_policy: &str,
        use_remote_indexer: bool,
        serve_indexer: bool,
        enable_session_prefix_index: bool,
        shared_cache_multiplier: Option<f64>,
        shared_cache_type: &str,
        router_predicted_ttl_secs: Option<f64>,
        conditional_disagg_enabled: bool,
        conditional_disagg_policy: &str,
        conditional_disagg_eff_isl_threshold: usize,
        conditional_disagg_eff_isl_ratio_threshold: f64,
        conditional_disagg_prefill_busy_threshold: Option<f64>,
        conditional_disagg_decode_busy_threshold: Option<f64>,
        mut overlap_score_credit: f64,
        overlap_score_credit_decay: f64,
        mut prefill_load_scale: f64,
        decode_active_request_weight: f64,
        router_policy_config: Option<String>,
        router_prefill_policy: Option<String>,
        router_decode_policy: Option<String>,
        router_tracking_hash: &str,
        router_tracking_key_file: Option<PathBuf>,
        router_tracking_key_id: Option<String>,
    ) -> PyResult<Self> {
        if let Some(value) = overlap_score_weight {
            apply_deprecated_overlap_score_weight(
                value,
                &mut overlap_score_credit,
                &mut prefill_load_scale,
            );
        }

        let mut inner = RsKvRouterConfig {
            overlap_score_credit,
            overlap_score_credit_decay,
            prefill_load_scale,
            decode_active_request_weight,
            host_cache_hit_weight,
            disk_cache_hit_weight,
            router_temperature,
            use_kv_events,
            router_replica_sync,
            router_track_active_blocks,
            router_track_output_blocks,
            router_assume_kv_reuse,
            router_track_prefill_tokens,
            router_tracking_hash: router_tracking_hash
                .parse::<RsTrackingHashAlgorithm>()
                .map_err(PyValueError::new_err)?,
            router_tracking_key_file,
            router_tracking_key_id,
            router_prefill_load_model: router_prefill_load_model
                .parse::<RsRouterPrefillLoadModel>()
                .map_err(PyValueError::new_err)?,
            router_ttl_secs,
            router_approximate_cache_policy: router_approximate_cache_policy
                .parse::<RsApproximateCachePolicyKind>()
                .map_err(PyValueError::new_err)?,
            router_queue_threshold,
            router_policy_config,
            router_prefill_policy,
            router_decode_policy,
            policy_model_name: None,
            policy_config_cache: Default::default(),
            router_event_threads,
            skip_initial_worker_wait: false,
            router_queue_policy: router_queue_policy.parse().map_err(PyValueError::new_err)?,
            use_remote_indexer,
            serve_indexer,
            enable_session_prefix_index,
            shared_cache_multiplier,
            shared_cache_type: shared_cache_type.parse().map_err(PyValueError::new_err)?,
            conditional_disagg_enabled,
            conditional_disagg_policy: conditional_disagg_policy
                .parse::<RsConditionalDisaggPolicyKind>()
                .map_err(PyValueError::new_err)?,
            conditional_disagg_eff_isl_threshold,
            conditional_disagg_eff_isl_ratio_threshold,
            conditional_disagg_prefill_busy_threshold,
            conditional_disagg_decode_busy_threshold,
            router_predicted_ttl_secs,
        };
        inner.apply_policy_config().map_err(PyValueError::new_err)?;
        validate_kv_router_config(&inner)?;
        Ok(KvRouterConfig { inner })
    }

    #[staticmethod]
    fn from_json(config_json: &str) -> PyResult<Self> {
        let mut inner = serde_json::from_str::<RsKvRouterConfig>(config_json).map_err(|e| {
            PyValueError::new_err(format!("Failed to parse KvRouterConfig JSON: {e}"))
        })?;
        inner.apply_policy_config().map_err(PyValueError::new_err)?;
        validate_kv_router_config(&inner)?;
        Ok(KvRouterConfig { inner })
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    /// Serialize this configuration as JSON that `from_json` accepts.
    ///
    /// The serialization is lossy: the process-local fields `router_approximate_cache_policy`,
    /// `router_prefill_policy`, `router_decode_policy` and the replay model selector are not
    /// serialized, so `from_json` restores their defaults. Re-serializing the parsed result
    /// yields the same JSON.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| {
            PyValueError::new_err(format!("Failed to serialize KvRouterConfig JSON: {e}"))
        })
    }

    /// Resolved default-policy parameters a router built from this configuration starts with
    /// for `worker_type` (`"aggregated"`, `"prefill"` or `"decode"`).
    ///
    /// The keys are the `PATCH /router_policy` parameter names. Plain decode workers (decode
    /// without conditional disaggregation) report zero cache credits. Raises `ValueError` when
    /// the configuration (or `DYN_ROUTER_WORKER_SELECTION_POLICY`) selects a worker-selection
    /// policy instance for `worker_type`: its own parameters are not resolved here.
    fn policy_parameters(&self, worker_type: &str) -> PyResult<BTreeMap<String, f64>> {
        let role = dynamo_mocker::replay::parse_router_worker_type(worker_type)
            .map_err(|e| PyValueError::new_err(format!("worker_type: {e}")))?;
        let selected = self
            .inner
            .selected_worker_selection_policy_instance_for(role)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(instance) = selected {
            return Err(PyValueError::new_err(format!(
                "policy_parameters covers the builtin default policy only; this configuration \
                 selects worker-selection policy instance {instance:?} for {worker_type}"
            )));
        }
        dynamo_router_policies::startup_policy_parameters(
            &dynamo_worker_selection::host::SelectionConfig::from(&self.inner),
            role,
        )
        .into_iter()
        .map(|(name, value)| match value.as_f64() {
            Some(value) => Ok((name, value)),
            None => Err(PyValueError::new_err(format!(
                "policy parameter {name} is not a number: {value}"
            ))),
        })
        .collect()
    }

    #[getter]
    fn overlap_score_credit(&self) -> f64 {
        self.inner.overlap_score_credit
    }

    #[setter]
    fn set_overlap_score_credit(&mut self, value: f64) -> PyResult<()> {
        let mut inner = self.inner.clone();
        inner.overlap_score_credit = value;
        validate_kv_router_config(&inner)?;
        self.inner = inner;
        Ok(())
    }

    #[getter]
    fn overlap_score_credit_decay(&self) -> f64 {
        self.inner.overlap_score_credit_decay
    }

    #[setter]
    fn set_overlap_score_credit_decay(&mut self, value: f64) -> PyResult<()> {
        let mut inner = self.inner.clone();
        inner.overlap_score_credit_decay = value;
        validate_kv_router_config(&inner)?;
        self.inner = inner;
        Ok(())
    }

    #[getter]
    fn overlap_score_weight(&self) -> f64 {
        self.inner.prefill_load_scale
    }

    #[setter]
    fn set_overlap_score_weight(&mut self, value: f64) -> PyResult<()> {
        let mut inner = self.inner.clone();
        apply_deprecated_overlap_score_weight(
            value,
            &mut inner.overlap_score_credit,
            &mut inner.prefill_load_scale,
        );
        validate_kv_router_config(&inner)?;
        self.inner = inner;
        Ok(())
    }

    #[getter]
    fn prefill_load_scale(&self) -> f64 {
        self.inner.prefill_load_scale
    }

    #[setter]
    fn set_prefill_load_scale(&mut self, value: f64) -> PyResult<()> {
        let mut inner = self.inner.clone();
        inner.prefill_load_scale = value;
        validate_kv_router_config(&inner)?;
        self.inner = inner;
        Ok(())
    }

    #[getter]
    fn decode_active_request_weight(&self) -> f64 {
        self.inner.decode_active_request_weight
    }

    #[setter]
    fn set_decode_active_request_weight(&mut self, value: f64) -> PyResult<()> {
        let mut inner = self.inner.clone();
        inner.decode_active_request_weight = value;
        validate_kv_router_config(&inner)?;
        self.inner = inner;
        Ok(())
    }

    #[pyo3(signature = (overlap_score_weight=None, *, overlap_score_credit=None, overlap_score_credit_decay=None, prefill_load_scale=None, decode_active_request_weight=None))]
    fn with_overrides(
        &self,
        overlap_score_weight: Option<f64>,
        overlap_score_credit: Option<f64>,
        overlap_score_credit_decay: Option<f64>,
        prefill_load_scale: Option<f64>,
        decode_active_request_weight: Option<f64>,
    ) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        if let Some(credit) = overlap_score_credit {
            inner.overlap_score_credit = credit;
        }
        if let Some(decay) = overlap_score_credit_decay {
            inner.overlap_score_credit_decay = decay;
        }
        if let Some(scale) = prefill_load_scale {
            inner.prefill_load_scale = scale;
        }
        if let Some(weight) = decode_active_request_weight {
            inner.decode_active_request_weight = weight;
        }
        if let Some(weight) = overlap_score_weight {
            apply_deprecated_overlap_score_weight(
                weight,
                &mut inner.overlap_score_credit,
                &mut inner.prefill_load_scale,
            );
        }
        validate_kv_router_config(&inner)?;
        Ok(Self { inner })
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Debug)]
pub struct RouterConfig {
    #[pyo3(get, set)]
    pub router_mode: RouterMode,

    #[pyo3(get, set)]
    pub kv_router_config: KvRouterConfig,

    /// Threshold for active decode blocks utilization (0.0-1.0)
    active_decode_blocks_threshold: Option<f64>,
    /// Threshold for active prefill tokens utilization (literal token count)
    active_prefill_tokens_threshold: Option<u64>,
    /// Threshold for active prefill tokens as fraction of max_num_batched_tokens
    active_prefill_tokens_threshold_frac: Option<f64>,
    session_affinity_ttl_secs: Option<u64>,
    session_affinity_mode: RsSessionAffinityMode,
}

#[pymethods]
impl RouterConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (mode, config=None, active_decode_blocks_threshold=None, active_prefill_tokens_threshold=None, active_prefill_tokens_threshold_frac=None, enforce_disagg=false, session_affinity_ttl_secs=None, session_affinity_mode="hard"))]
    pub fn new(
        mode: RouterMode,
        config: Option<KvRouterConfig>,
        active_decode_blocks_threshold: Option<f64>,
        active_prefill_tokens_threshold: Option<u64>,
        active_prefill_tokens_threshold_frac: Option<f64>,
        enforce_disagg: bool,
        session_affinity_ttl_secs: Option<u64>,
        session_affinity_mode: &str,
    ) -> PyResult<Self> {
        if enforce_disagg {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| {
                tracing::warn!(
                    "enforce_disagg is deprecated and ignored; routing topology and readiness are determined from registered worker types"
                );
            });
        }
        super::kv::check_session_affinity_ttl_secs(session_affinity_ttl_secs)?;
        RsLoadThresholdConfig {
            active_decode_blocks_threshold,
            active_prefill_tokens_threshold,
            active_prefill_tokens_threshold_frac,
        }
        .validate()
        .map_err(PyValueError::new_err)?;
        let session_affinity_mode = session_affinity_mode
            .parse()
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            router_mode: mode,
            kv_router_config: config.unwrap_or_default(),
            active_decode_blocks_threshold,
            active_prefill_tokens_threshold,
            active_prefill_tokens_threshold_frac,
            session_affinity_ttl_secs,
            session_affinity_mode,
        })
    }
}

impl From<RouterConfig> for RsRouterConfig {
    fn from(rc: RouterConfig) -> RsRouterConfig {
        RsRouterConfig {
            router_mode: rc.router_mode.into(),
            kv_router_config: rc.kv_router_config.inner,
            load_threshold_config: RsLoadThresholdConfig {
                active_decode_blocks_threshold: rc.active_decode_blocks_threshold,
                active_prefill_tokens_threshold: rc.active_prefill_tokens_threshold,
                active_prefill_tokens_threshold_frac: rc.active_prefill_tokens_threshold_frac,
            },
            enforce_disagg: false,
            session_affinity_ttl_secs: rc.session_affinity_ttl_secs,
            session_affinity_mode: rc.session_affinity_mode,
        }
    }
}

/// Wrapper to hold Python callback and its TaskLocals for async execution
#[derive(Clone)]
struct PyEngineFactory {
    callback: Arc<Py<PyAny>>,
    locals: Arc<TaskLocals>,
}

impl std::fmt::Debug for PyEngineFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyEngineFactory")
            .field("callback", &"<Py<PyAny>>")
            .finish()
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct EntrypointArgs {
    engine_type: EngineType,
    model_path: Option<PathBuf>,
    model_name: Option<String>,
    endpoint_id: Option<EndpointId>,
    template_file: Option<PathBuf>,
    router_config: Option<RouterConfig>,
    kv_cache_block_size: Option<u32>,
    http_host: Option<String>,
    http_port: u16,
    http_metrics_port: Option<u16>,
    batch_gateway_url: Option<String>,
    metrics_config: Option<MetricsConfig>,
    frontend_api_config: Option<FrontendApiConfig>,
    chat_template_defaults: ChatTemplateDefaults,
    native_parser_overrides: NativeParserOverrides,
    tls_cert_path: Option<PathBuf>,
    tls_key_path: Option<PathBuf>,
    tls_client_ca_cert_path: Option<PathBuf>,
    extra_engine_args: Option<PathBuf>,
    mocker_engine_args: Option<MockerConfig>,
    runtime_config: ModelRuntimeConfig,
    namespace: Option<String>,
    namespace_prefix: Option<String>,
    is_prefill: bool,
    is_decode: bool,
    migration_limit: u32,
    migration_max_seq_len: Option<u32>,
    chat_engine_factory: Option<PyEngineFactory>,
    ais_perf_config: Option<AisPerfConfig>,
    direct: Option<DirectEngines>,
}

/// Engines the frontend dials directly over their native gRPC API (`--direct`).
#[derive(Clone)]
struct DirectEngines {
    /// What `--direct-backend` resolved to when the arguments were built, so an engine type
    /// that is not linked fails before any model is fetched.
    backend: DirectBackend,
    urls: Vec<String>,
}

/// How a `--direct` frontend builds the engines behind its URLs.
#[derive(Clone)]
enum DirectBackend {
    /// One engine per URL, built by the factory of an engine type from the linked plugins.
    Plugin(plugins::EngineFactory),
    /// One Actions policy over every URL (`dynamo_robot_policy::direct_pool`). It pools its
    /// replicas, which a plugin's factory, called once per URL, cannot, so it is not an
    /// engine plugin.
    PolicyScheduler,
}

impl std::fmt::Debug for DirectEngines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectEngines")
            .field("urls", &self.urls)
            .finish_non_exhaustive()
    }
}

#[pymethods]
impl EntrypointArgs {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (engine_type, model_path=None, model_name=None, endpoint_id=None, template_file=None, router_config=None, kv_cache_block_size=None, http_host=None, http_port=None, http_metrics_port=None, tls_cert_path=None, tls_key_path=None, extra_engine_args=None, mocker_engine_args=None, runtime_config=None, namespace=None, namespace_prefix=None, is_prefill=false, is_decode=false, migration_limit=0, migration_max_seq_len=None, chat_engine_factory=None, ais_perf_config=None, *, tls_client_ca_cert_path=None, metrics_prefix=None, enable_anthropic_api=None, enable_systemone_api=None, strip_anthropic_preamble=None, enable_streaming_tool_dispatch=None, enable_streaming_reasoning_dispatch=None, reasoning_field_name=None, tokenizer_backend=None, tokenizer_fallback=None, batch_gateway_url=None, reject_media=None, reject_media_status_code=None, default_chat_template_kwargs=None, direct_backend=None, engine_urls=None, native_tool_call_parser=None, native_reasoning_parser=None))]
    pub fn new(
        py: Python<'_>,
        engine_type: EngineType,
        model_path: Option<PathBuf>,
        model_name: Option<String>, // e.g. "dyn://namespace.component.endpoint"
        endpoint_id: Option<String>,
        template_file: Option<PathBuf>,
        router_config: Option<RouterConfig>,
        kv_cache_block_size: Option<u32>,
        http_host: Option<String>,
        http_port: Option<u16>,
        http_metrics_port: Option<u16>,
        tls_cert_path: Option<PathBuf>,
        tls_key_path: Option<PathBuf>,
        extra_engine_args: Option<PathBuf>,
        mocker_engine_args: Option<&Bound<'_, PyAny>>,
        runtime_config: Option<ModelRuntimeConfig>,
        namespace: Option<String>,
        namespace_prefix: Option<String>,
        is_prefill: bool,
        is_decode: bool,
        migration_limit: u32,
        migration_max_seq_len: Option<u32>,
        chat_engine_factory: Option<Py<PyAny>>,
        ais_perf_config: Option<AisPerfConfig>,
        tls_client_ca_cert_path: Option<PathBuf>,
        metrics_prefix: Option<String>,
        enable_anthropic_api: Option<bool>,
        enable_systemone_api: Option<bool>,
        strip_anthropic_preamble: Option<bool>,
        enable_streaming_tool_dispatch: Option<bool>,
        enable_streaming_reasoning_dispatch: Option<bool>,
        reasoning_field_name: Option<String>,
        tokenizer_backend: Option<String>,
        tokenizer_fallback: Option<bool>,
        batch_gateway_url: Option<String>,
        reject_media: Option<bool>,
        reject_media_status_code: Option<u16>,
        default_chat_template_kwargs: Option<&Bound<'_, PyAny>>,
        direct_backend: Option<String>,
        engine_urls: Option<Vec<String>>,
        native_tool_call_parser: Option<String>,
        native_reasoning_parser: Option<String>,
    ) -> PyResult<Self> {
        let endpoint_id_obj: Option<EndpointId> = endpoint_id.as_deref().map(EndpointId::from);
        if (tls_cert_path.is_some() && tls_key_path.is_none())
            || (tls_cert_path.is_none() && tls_key_path.is_some())
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tls_cert_path and tls_key_path must be provided together",
            ));
        }
        if tls_client_ca_cert_path.is_some() && (tls_cert_path.is_none() || tls_key_path.is_none())
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tls_client_ca_cert_path requires tls_cert_path and tls_key_path",
            ));
        }

        // Capture TaskLocals at registration time for the chat engine factory callback
        let chat_engine_factory = chat_engine_factory
            .map(|callback| {
                let locals = pyo3_async_runtimes::tokio::get_current_locals(py).map_err(|e| {
                    pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "Failed to get TaskLocals for chat_engine_factory: {}",
                        e
                    ))
                })?;
                Ok::<_, PyErr>(PyEngineFactory {
                    callback: Arc::new(callback),
                    locals: Arc::new(locals),
                })
            })
            .transpose()?;

        let tokenizer_backend = tokenizer_backend
            .map(|backend| {
                backend
                    .parse::<TokenizerBackend>()
                    .map_err(PyValueError::new_err)
            })
            .transpose()?;
        let reasoning_field = reasoning_field_name
            .map(|name| {
                name.parse::<ReasoningField>()
                    .map_err(|err| PyValueError::new_err(err.to_string()))
            })
            .transpose()?;

        let mut chat_template_defaults = ChatTemplateDefaults::default();
        chat_template_defaults.set_default_chat_template_kwargs(
            default_chat_template_kwargs
                .map(|kwargs| {
                    pythonize::depythonize(kwargs).map_err(|err| {
                        PyValueError::new_err(format!(
                            "default_chat_template_kwargs must be a JSON object: {err}"
                        ))
                    })
                })
                .transpose()?,
        );

        let mut runtime_config = runtime_config.unwrap_or_default();
        if let Some(tokenizer_backend) = tokenizer_backend {
            runtime_config
                .inner
                .set_tokenizer_backend(Some(tokenizer_backend));
        }
        if let Some(tokenizer_fallback) = tokenizer_fallback {
            runtime_config
                .inner
                .set_tokenizer_fallback_enabled(Some(tokenizer_fallback));
        }
        runtime_config.validate_config()?;

        // TODO(release 1.9): Remove this Anthropic no-op flag (Messages is on by default since 1.8).
        if enable_anthropic_api.is_some() {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| {
                tracing::warn!(
                    "enable_anthropic_api is deprecated and ignored and will be removed in v1.9; /v1/messages is on by default"
                );
            });
        }
        let mut frontend_api_config = FrontendApiConfig::from_optional_flags(
            enable_systemone_api,
            strip_anthropic_preamble,
            enable_streaming_tool_dispatch,
            enable_streaming_reasoning_dispatch,
            reasoning_field,
        );
        if reject_media.is_some() || reject_media_status_code.is_some() {
            let config = frontend_api_config.get_or_insert_with(FrontendApiConfig::default);
            let defaults = config.media_rejection();
            config.set_media_rejection(
                MediaRejectionConfig::new(
                    reject_media.unwrap_or_else(|| defaults.enabled()),
                    reject_media_status_code.unwrap_or_else(|| defaults.status_code()),
                )
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            );
        }

        let native_parser_overrides = NativeParserOverrides {
            tool_call_parser: native_tool_call_parser.filter(|name| !name.is_empty()),
            reasoning_parser: native_reasoning_parser.filter(|name| !name.is_empty()),
        };
        if !native_parser_overrides.is_empty()
            && (!matches!(engine_type, EngineType::Dynamic) || chat_engine_factory.is_some())
        {
            return Err(PyValueError::new_err(
                "Parser overrides require the native Dynamo chat processor",
            ));
        }

        let direct_router_mode: dynamo_runtime::pipeline::RouterMode = router_config
            .as_ref()
            .map(|rc| rc.router_mode.clone().into())
            .unwrap_or(dynamo_runtime::pipeline::RouterMode::RoundRobin);
        let direct = direct_backend
            .map(|backend| {
                let backend = resolve_direct_backend(&backend, direct_router_mode)
                    .map_err(PyValueError::new_err)?;
                Ok::<_, PyErr>(DirectEngines {
                    backend,
                    urls: engine_urls.unwrap_or_default(),
                })
            })
            .transpose()?;

        Ok(EntrypointArgs {
            engine_type,
            model_path,
            model_name,
            endpoint_id: endpoint_id_obj,
            template_file,
            router_config,
            kv_cache_block_size,
            http_host,
            http_port: http_port.unwrap_or(DEFAULT_HTTP_PORT),
            http_metrics_port,
            batch_gateway_url,
            metrics_config: metrics_prefix.map(|prefix| MetricsConfig::new(Some(prefix))),
            frontend_api_config,
            chat_template_defaults,
            native_parser_overrides,
            tls_cert_path,
            tls_key_path,
            tls_client_ca_cert_path,
            extra_engine_args,
            mocker_engine_args: mocker_engine_args
                .map(|value| mocker_config_from_python(value.py(), value))
                .transpose()?,
            runtime_config,
            namespace,
            namespace_prefix,
            is_prefill,
            is_decode,
            migration_limit,
            migration_max_seq_len,
            chat_engine_factory,
            ais_perf_config,
            direct,
        })
    }
}

#[pyclass(from_py_object)]
#[derive(Clone)]
pub(crate) struct EngineConfig {
    inner: RsEngineConfig,
}

/// Create the backend engine wrapper to run the model.
/// Download the model if necessary.
#[pyfunction]
#[pyo3(signature = (distributed_runtime, args))]
pub fn make_engine<'p>(
    py: Python<'p>,
    distributed_runtime: super::DistributedRuntime,
    args: EntrypointArgs,
) -> PyResult<Bound<'p, PyAny>> {
    let mut builder = LocalModelBuilder::default();
    builder
        .model_name(
            args.model_name
                .clone()
                .or_else(|| args.model_path.clone().map(|p| p.display().to_string())),
        )
        .endpoint_id(args.endpoint_id.clone())
        .request_template(args.template_file.clone())
        .kv_cache_block_size(args.kv_cache_block_size)
        .router_config(args.router_config.clone().map(|rc| rc.into()))
        .migration_limit(Some(args.migration_limit))
        .migration_max_seq_len(args.migration_max_seq_len)
        .http_host(args.http_host.clone())
        .http_port(args.http_port)
        .http_metrics_port(args.http_metrics_port);
    builder.batch_gateway_url(args.batch_gateway_url.clone());
    if let Some(metrics_config) = args.metrics_config.clone() {
        builder.metrics_config(metrics_config);
    }
    if let Some(frontend_api_config) = args.frontend_api_config.clone() {
        builder.frontend_api_config(frontend_api_config);
    }
    builder.chat_template_defaults(args.chat_template_defaults.clone());
    builder.native_parser_overrides(args.native_parser_overrides.clone());
    builder
        .tls_cert_path(args.tls_cert_path.clone())
        .tls_key_path(args.tls_key_path.clone())
        .tls_client_ca_cert_path(args.tls_client_ca_cert_path.clone())
        .is_mocker(matches!(args.engine_type, EngineType::Mocker))
        .extra_engine_args(args.extra_engine_args.clone())
        .runtime_config(args.runtime_config.clone().inner)
        .namespace(args.namespace.clone())
        .namespace_prefix(args.namespace_prefix.clone());
    crate::future_into_py(py, async move {
        if let Some(model_path) = args.model_path.clone() {
            let local_path = if model_path.exists() {
                model_path
            } else {
                // Mocker only needs tokenizer, not weights
                let ignore_weights = matches!(args.engine_type, EngineType::Mocker);
                // Preserve the original HF model ID as source_path so the
                // frontend can resolve model metadata even when the served
                // model name differs (e.g., --model-name model-1 --model-path
                // Qwen/Qwen3-0.6B).
                builder.source_path(model_path.clone());
                LocalModel::fetch(&model_path.display().to_string(), ignore_weights)
                    .await
                    .map_err(to_pyerr)?
            };
            builder.model_path(local_path);
        }

        let local_model = builder.build().await.map_err(to_pyerr)?;
        let inner = select_engine(distributed_runtime, args, local_model)
            .await
            .map_err(to_pyerr)?;
        Ok(EngineConfig { inner })
    })
}

/// Convert a PyEngineFactory to a Rust ChatEngineFactoryCallback
fn py_engine_factory_to_callback(factory: PyEngineFactory) -> ChatEngineFactoryCallback {
    let callback = factory.callback;
    let locals = factory.locals;

    Arc::new(
        move |instance_id: RsModelCardInstanceId,
              card: RsModelDeploymentCard,
              routed_engine: PrefillRoutedEngine|
              -> Pin<
            Box<dyn Future<Output = anyhow::Result<OpenAIChatCompletionsStreamingEngine>> + Send>,
        > {
            let callback = callback.clone();
            let locals = locals.clone();

            Box::pin(async move {
                let runtime_config = card.runtime_config.clone();
                let envelope = RequestEnvelope::from_card(&card);
                // Acquire GIL to call Python callback and convert coroutine to future
                let py_future = Python::attach(|py| {
                    let py_instance_id =
                        Py::new(py, crate::ModelCardInstanceId { inner: instance_id }).map_err(
                            |e| anyhow::anyhow!("Failed to create Python ModelCardInstanceId: {e}"),
                        )?;
                    // Create Python ModelDeploymentCard wrapper
                    let py_card = ModelDeploymentCard { inner: card };
                    let py_card_obj = Py::new(py, py_card)
                        .map_err(|e| anyhow::anyhow!("Failed to create Python MDC: {e}"))?;
                    let py_routed = Py::new(
                        py,
                        crate::llm::routed_engine::RoutedEngine::new(
                            routed_engine,
                            envelope.clone(),
                        ),
                    )
                    .map_err(|e| anyhow::anyhow!("Failed to create Python RoutedEngine: {e}"))?;

                    // Call Python async function to get a coroutine
                    let coroutine = callback
                        .call1(py, (py_instance_id, py_card_obj, py_routed))
                        .map_err(|e| anyhow::anyhow!("Failed to call chat_engine_factory: {e}"))?;

                    // Use the TaskLocals captured at registration time
                    pyo3_async_runtimes::into_future_with_locals(&locals, coroutine.into_bound(py))
                        .map_err(|e| anyhow::anyhow!("Failed to convert coroutine to future: {e}"))
                })?;

                // Await the Python coroutine (GIL is released during await)
                let py_result = py_future
                    .await
                    .map_err(|e| anyhow::anyhow!("chat_engine_factory callback failed: {}", e))?;

                // Extract PythonAsyncEngine from the Python result and wrap in Arc
                let engine: OpenAIChatCompletionsStreamingEngine = Python::attach(|py| {
                    let engine: PythonAsyncEngine = py_result.extract(py).map_err(|e| {
                        anyhow::anyhow!("Failed to extract PythonAsyncEngine: {}", e)
                    })?;
                    Ok::<_, anyhow::Error>(Arc::new(engine.chat_engine(runtime_config, envelope)))
                })?;

                Ok(engine)
            })
        },
    )
}

/// Start the engines a `--direct` frontend dials. Their dispatch is registered
/// with the runtime, which routes every request for them through it.
async fn serve_direct_engines(
    drt: &dynamo_runtime::DistributedRuntime,
    direct: DirectEngines,
    model_name: Option<String>,
    namespace: String,
    model_path: Option<String>,
) -> anyhow::Result<()> {
    let options = DirectEngineOptions {
        namespace,
        model_path,
    };
    let specs = direct_engine_specs(&direct.urls)?;
    let (specs, factory) = match direct.backend {
        DirectBackend::PolicyScheduler => {
            dynamo_robot_policy::direct_pool(specs, options.namespace, model_name)?
        }
        DirectBackend::Plugin(engine) => {
            (specs, plugins::host::direct_engine_factory(engine, options))
        }
    };
    dynamo_backend_common::direct::serve_direct_engines(drt, specs, factory).await?;
    Ok(())
}

/// The `--direct-backend` value of the policy-scheduler pool.
const POLICY_SCHEDULER: &str = "policy-scheduler";

/// The engine plugins this build links: the shipped ones, then what `catalog` registers. A
/// catalog cannot take a shipped engine type's name, which is registered first, or
/// `policy-scheduler`: `--direct-backend policy-scheduler` always selects the frontend's own
/// pool, so that plugin could never be chosen.
pub(crate) fn linked_engine_plugins(
    catalog: impl FnOnce(
        &mut plugins::EnginePluginRegistry,
    ) -> Result<(), plugins::EnginePluginRegistryError>,
) -> Result<plugins::EnginePluginRegistry, String> {
    let mut engines = dynamo_engine_plugins::default_registry();
    catalog(&mut engines).map_err(|error| error.to_string())?;
    if engines.hosts(POLICY_SCHEDULER).is_some() {
        return Err(format!(
            "engine type {POLICY_SCHEDULER:?} is reserved for the frontend's own direct backend"
        ));
    }
    Ok(engines)
}

/// What `--direct-backend` names: the policy-scheduler pool, or the factory of an engine type
/// from the engine plugins linked into this build. An unknown type is refused with the linked
/// types and `policy-scheduler`, one that does not list the direct host with the hosts it
/// supports, and an action engine with a router mode actions cannot use. [`EntrypointArgs`]
/// resolves it when it is built, before `make_engine` runs.
fn resolve_direct_backend(
    backend: &str,
    router_mode: dynamo_runtime::pipeline::RouterMode,
) -> Result<DirectBackend, String> {
    if backend == POLICY_SCHEDULER {
        if !router_mode.supports_actions() {
            return Err(format!(
                "--direct-backend {backend:?} supports --router-mode round-robin, random, or least-loaded; got {}",
                router_mode.telemetry_label()
            ));
        }
        return Ok(DirectBackend::PolicyScheduler);
    }
    resolve_direct_plugin_from(
        dynamo_engine_plugins::engine_plugin_registry(),
        backend,
        router_mode,
    )
    .map(DirectBackend::Plugin)
    .map_err(|error| match error {
        DirectPluginError::UnknownType { name, available } => format!(
            "--direct-backend: unknown engine type {name:?}; available: {available}, {POLICY_SCHEDULER}"
        ),
        DirectPluginError::Message(message) => message,
    })
}

enum DirectPluginError {
    UnknownType { name: String, available: String },
    Message(String),
}

fn resolve_direct_plugin_from(
    registry: &plugins::EnginePluginRegistry,
    backend: &str,
    router_mode: dynamo_runtime::pipeline::RouterMode,
) -> Result<plugins::EngineFactory, DirectPluginError> {
    let factory = registry
        .resolve(
            plugins::EngineHost::Direct,
            backend,
            &EngineParameters::empty(),
        )
        .map_err(|error| match error {
            plugins::EnginePluginRegistryError::UnknownType { name, available } => {
                DirectPluginError::UnknownType { name, available }
            }
            other => DirectPluginError::Message(format!("--direct-backend: {other}")),
        })?;
    if registry.kind(backend) == Some(plugins::EngineCategory::Action)
        && !router_mode.supports_actions()
    {
        return Err(DirectPluginError::Message(format!(
            "--direct-backend {backend:?} supports --router-mode round-robin, random, or least-loaded; got {}",
            router_mode.telemetry_label()
        )));
    }
    Ok(factory)
}

/// The namespace direct engines register in: the one this frontend's model
/// filter admits. A namespace prefix takes precedence over the namespace
/// there, so it does here.
fn direct_namespace(namespace: Option<&str>, namespace_prefix: Option<&str>) -> String {
    match NamespaceFilter::from_namespace_and_prefix(namespace, namespace_prefix) {
        NamespaceFilter::Exact(admitted) | NamespaceFilter::Prefix(admitted) => admitted,
        NamespaceFilter::Global => "dynamo".to_string(),
    }
}

/// One engine per `--engine-url`, named by its endpoint's normal form, so
/// every spelling of an address is the same engine. A malformed address fails
/// startup.
fn direct_engine_specs(
    urls: &[String],
) -> Result<Vec<DirectEngineSpec>, dynamo_runtime::error::DynamoError> {
    urls.iter()
        .map(|url| {
            let endpoint =
                dynamo_backend_common::transport::GrpcEndpoint::parse(url, "--engine-url")?;
            Ok(DirectEngineSpec {
                url: endpoint.as_str().to_string(),
            })
        })
        .collect()
}

async fn select_engine(
    #[allow(unused_variables)] distributed_runtime: super::DistributedRuntime,
    args: EntrypointArgs,
    local_model: LocalModel,
) -> anyhow::Result<RsEngineConfig> {
    let inner = match args.engine_type {
        EngineType::Echo => {
            // There is no validation for the echo engine
            RsEngineConfig::InProcessText {
                model: Box::new(local_model),
                engine: dynamo_discovery::engines::make_echo_engine(),
            }
        }
        EngineType::Dynamic => {
            //  Convert Python chat engine factory to Rust callback
            let chat_engine_factory = args.chat_engine_factory.map(py_engine_factory_to_callback);
            let prefill_load_estimator = args
                .ais_perf_config
                .as_ref()
                .map(|config| {
                    Python::attach(|py| create_ais_prefill_load_estimator(py, config.config()))
                })
                .transpose()?;
            if let Some(direct) = args.direct {
                serve_direct_engines(
                    &distributed_runtime.inner,
                    direct,
                    args.model_name.clone(),
                    direct_namespace(args.namespace.as_deref(), args.namespace_prefix.as_deref()),
                    args.model_path
                        .as_ref()
                        .map(|path| path.display().to_string()),
                )
                .await?;
            }
            RsEngineConfig::Dynamic {
                model: Box::new(local_model),
                chat_engine_factory,
                prefill_load_estimator,
            }
        }
        EngineType::Mocker => {
            let mut mocker_args = if let Some(mocker_engine_args) = args.mocker_engine_args {
                mocker_engine_args
            } else if let Some(extra_args_path) = args.extra_engine_args {
                tokio::fs::read_to_string(&extra_args_path)
                    .await
                    .map_err(anyhow::Error::from)
                    .and_then(|config_json| {
                        Python::attach(|py| Ok(mocker_config_from_json(py, &config_json)?))
                    })
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "Failed to load mocker args from {:?}: {}",
                            extra_args_path,
                            e
                        )
                    })?
            } else {
                tracing::warn!(
                    "No extra_engine_args specified for mocker engine. Using default mocker args."
                );
                MockerConfig::default()
            };

            mocker_args = Python::attach(|py| materialize_mocker_config(py, mocker_args))?;

            let endpoint = local_model.endpoint_id().clone();

            let engine = make_mocker_engine(
                distributed_runtime.inner,
                endpoint,
                mocker_args,
                local_model.display_name().to_string(),
            )
            .await?;

            // This config is the mocker worker: every endpoint serving it, or a
            // clone of it, admits through this one gate.
            RsEngineConfig::InProcessTokens {
                engine,
                model: Box::new(local_model),
                is_prefill: args.is_prefill,
                is_decode: args.is_decode,
                admission_gate: WorkerAdmissionGate::default(),
            }
        }
    };

    Ok(inner)
}

#[pyfunction]
#[pyo3(signature = (distributed_runtime, input, engine_config, frontend_route_extensions=None))]
pub fn run_input<'p>(
    py: Python<'p>,
    distributed_runtime: Bound<'p, super::DistributedRuntime>,
    input: &str,
    engine_config: EngineConfig,
    frontend_route_extensions: Option<Py<PyAny>>,
) -> PyResult<Bound<'p, PyAny>> {
    let input_enum: Input = input.parse().map_err(to_pyerr)?;
    // Route handlers see this same object as `ctx.runtime`.
    let frontend_route_extensions = super::frontend_routes::frontend_route_extensions_from_py(
        py,
        frontend_route_extensions,
        distributed_runtime.clone().into_any().unbind(),
    )?;
    let distributed_runtime = distributed_runtime.borrow().clone();
    let plugins = crate::router_plugins(
        &engine_config
            .inner
            .local_model()
            .router_config()
            .kv_router_config,
    )
    .map_err(to_pyerr)?;
    validate_router_plugin_input(
        &plugins,
        &input_enum,
        engine_config
            .inner
            .local_model()
            .router_config()
            .router_mode
            .is_kv_routing(),
    )
    .map_err(PyValueError::new_err)?;
    crate::future_into_py(py, async move {
        dynamo_llm::entrypoint::input::run_input_with_plugins_and_extensions(
            distributed_runtime.inner.clone(),
            input_enum,
            engine_config.inner,
            plugins,
            frontend_route_extensions,
        )
        .await
        .map_err(to_pyerr)?;
        Ok(())
    })
}

fn validate_router_plugin_input(
    plugins: &dynamo_kv_router::plugins::host::RouterPlugins,
    input: &Input,
    is_kv_routing: bool,
) -> Result<(), &'static str> {
    if plugins.has_custom_plugins() {
        if !is_kv_routing {
            return Err("linked router plugins require --router-mode kv");
        }
        if matches!(input, Input::Endpoint(_)) {
            return Err("linked router plugins require a frontend input");
        }
    }
    Ok(())
}

pub fn to_pyerr<E>(err: E) -> PyErr
where
    E: Display,
{
    PyException::new_err(format!("{}", err))
}

#[cfg(test)]
mod direct_engine_tests {
    use futures::FutureExt;

    use super::*;

    #[test]
    fn spellings_of_one_address_are_one_engine_and_a_malformed_one_fails() {
        let urls = ["10.0.0.7:30001", "grpc://10.0.0.7:30001/"].map(String::from);
        let specs = direct_engine_specs(&urls).unwrap();
        assert_eq!(specs[0], specs[1]);

        let rejected = direct_engine_specs(&["https://engine:30001".to_string()]).unwrap_err();
        assert!(rejected.to_string().contains("--engine-url"), "{rejected}");
    }

    #[test]
    fn an_unknown_direct_backend_fails_with_the_linked_engine_types() {
        let rr = dynamo_runtime::pipeline::RouterMode::RoundRobin;
        assert!(matches!(
            resolve_direct_backend("sglang", rr),
            Ok(DirectBackend::Plugin(_))
        ));
        assert!(matches!(
            resolve_direct_backend("policy-scheduler", rr),
            Ok(DirectBackend::PolicyScheduler)
        ));
        assert!(matches!(
            resolve_direct_backend(
                "policy-scheduler",
                dynamo_runtime::pipeline::RouterMode::LeastLoaded,
            ),
            Ok(DirectBackend::PolicyScheduler)
        ));
        let Err(error) = resolve_direct_backend("toy", rr) else {
            panic!("an engine type that is not linked must not resolve");
        };
        assert_eq!(
            error,
            r#"--direct-backend: unknown engine type "toy"; available: sglang, policy-scheduler"#
        );
    }

    #[test]
    fn an_action_plugin_rejects_unsupported_router_modes_at_startup() {
        let mut registry = plugins::EnginePluginRegistry::default();
        registry
            .register(
                "robot",
                plugins::EngineCategory::Action,
                &[plugins::EngineHost::Direct],
                Arc::new(|_: &EngineParameters| {
                    let factory: plugins::EngineFactory = Arc::new(|_| {
                        futures::future::ready(Err(dynamo_backend_common::error::invalid_argument(
                            "unused",
                        )))
                        .boxed()
                    });
                    Ok(factory)
                }),
            )
            .unwrap();
        for mode in [
            dynamo_runtime::pipeline::RouterMode::RoundRobin,
            dynamo_runtime::pipeline::RouterMode::Random,
            dynamo_runtime::pipeline::RouterMode::LeastLoaded,
        ] {
            assert!(resolve_direct_plugin_from(&registry, "robot", mode).is_ok());
        }
        for mode in [
            dynamo_runtime::pipeline::RouterMode::KV,
            dynamo_runtime::pipeline::RouterMode::Direct,
            dynamo_runtime::pipeline::RouterMode::DeviceAwareWeighted,
        ] {
            let Err(DirectPluginError::Message(message)) =
                resolve_direct_plugin_from(&registry, "robot", mode)
            else {
                panic!("action plugin must reject {mode:?}");
            };
            assert!(
                message.contains("round-robin, random, or least-loaded"),
                "{message}"
            );
        }
    }

    /// A catalog that registers the engine type `name` for the direct host.
    fn catalog_with(
        name: &'static str,
    ) -> impl FnOnce(&mut plugins::EnginePluginRegistry) -> Result<(), plugins::EnginePluginRegistryError>
    {
        move |registry| {
            registry.register(
                name,
                plugins::EngineCategory::Llm,
                &[plugins::EngineHost::Direct],
                Arc::new(|_: &EngineParameters| {
                    Err(plugins::EngineProviderError::new("not built in this test"))
                }),
            )
        }
    }

    #[test]
    fn a_catalog_adds_engine_types_but_cannot_take_a_shipped_or_reserved_name() {
        let linked = linked_engine_plugins(catalog_with("toy")).unwrap();
        assert_eq!(linked.engine_types().collect::<Vec<_>>(), ["sglang", "toy"]);

        let Err(shipped) = linked_engine_plugins(catalog_with("sglang")) else {
            panic!("a catalog must not replace a shipped engine type");
        };
        assert!(shipped.contains("already registered"), "{shipped}");
        let Err(reserved) = linked_engine_plugins(catalog_with("policy-scheduler")) else {
            panic!("a catalog must not take the policy-scheduler name");
        };
        assert!(reserved.contains("reserved"), "{reserved}");
    }

    #[test]
    fn direct_engines_register_in_a_namespace_the_frontend_filter_admits() {
        for (namespace, prefix) in [
            (None, None),
            (Some("serving"), None),
            (None, Some("production")),
            (Some("serving"), Some("production")),
        ] {
            let filter = NamespaceFilter::from_namespace_and_prefix(namespace, prefix);
            let registered = direct_namespace(namespace, prefix);
            assert!(filter.matches(&registered), "{filter:?} drops {registered}");
        }
    }
}

#[cfg(test)]
mod plugin_input_tests {
    use super::*;
    use dynamo_kv_router::plugins::host::RouterPlugins;

    #[test]
    fn resolved_builtin_supports_stock_inputs_and_routing_modes() {
        let plugins = crate::router_plugins(&RsKvRouterConfig::default()).unwrap();
        assert!(plugins.worker_selection().is_some());
        for input in [Input::Http, Input::Grpc, Input::Stdin, Input::Text] {
            for is_kv in [false, true] {
                assert!(validate_router_plugin_input(&plugins, &input, is_kv).is_ok());
            }
        }
    }

    #[test]
    fn explicit_policy_retains_frontend_restrictions() {
        let plugins = RouterPlugins::default()
            .with_worker_selection(dynamo_router_policies::default_factory());
        assert!(validate_router_plugin_input(&plugins, &Input::Http, true).is_ok());
        assert!(validate_router_plugin_input(&plugins, &Input::Grpc, true).is_ok());
        assert_eq!(
            validate_router_plugin_input(&plugins, &Input::Http, false),
            Err("linked router plugins require --router-mode kv")
        );
        assert_eq!(
            validate_router_plugin_input(
                &plugins,
                &Input::Endpoint("dyn://ns.comp.ep".to_string()),
                true,
            ),
            Err("linked router plugins require a frontend input")
        );
    }
}
