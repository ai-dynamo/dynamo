// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_runtime::traits::DistributedRuntimeProvider;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tokio::sync::OnceCell;

use crate::{Endpoint, to_pyerr};

#[pyclass]
pub struct PoolRelay {
    endpoint: dynamo_runtime::component::Endpoint,
    cluster_id: String,
    config: dynamo_pool_relay::PoolRelayConfig,
    inner: Arc<OnceCell<Arc<dynamo_pool_relay::PoolRelay>>>,
}

#[pymethods]
impl PoolRelay {
    #[new]
    #[pyo3(signature = (
        endpoint,
        cluster_id,
        namespace_filter=None,
        endpoint_prefix=None,
        publication_threshold=16,
        publication_delay_ms=1,
        recovery_attempt_timeout_ms=30_000,
        *,
        namespaces=None,
        endpoint_prefixes=None,
        watch_all=None,
        expected_unique_blocks=1_048_576,
        bind=None,
        tuning=None,
        sources_file=None,
        connection_revision=None,
        global_discovery_url=None,
        routing_pool=None,
        routing_pool_region=None,
        routing_pool_frontends=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        endpoint: Endpoint,
        cluster_id: String,
        namespace_filter: Option<String>,
        endpoint_prefix: Option<String>,
        publication_threshold: usize,
        publication_delay_ms: u64,
        recovery_attempt_timeout_ms: u64,
        namespaces: Option<Vec<String>>,
        endpoint_prefixes: Option<Vec<String>>,
        watch_all: Option<bool>,
        expected_unique_blocks: usize,
        bind: Option<String>,
        tuning: Option<std::collections::HashMap<String, u64>>,
        sources_file: Option<String>,
        connection_revision: Option<String>,
        global_discovery_url: Option<String>,
        routing_pool: Option<String>,
        routing_pool_region: Option<String>,
        routing_pool_frontends: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if namespace_filter.is_some() && namespaces.is_some() {
            return Err(PyValueError::new_err(
                "namespace_filter cannot be combined with namespaces",
            ));
        }
        if endpoint_prefix.is_some() && endpoint_prefixes.is_some() {
            return Err(PyValueError::new_err(
                "endpoint_prefix cannot be combined with endpoint_prefixes",
            ));
        }

        let namespaces = namespaces.unwrap_or_else(|| namespace_filter.into_iter().collect());
        let endpoint_prefixes =
            endpoint_prefixes.unwrap_or_else(|| endpoint_prefix.into_iter().collect());
        if connection_revision
            .as_ref()
            .is_some_and(|id| id.trim().is_empty())
        {
            return Err(PyValueError::new_err(
                "connection_revision must not be empty",
            ));
        }
        let sources_file = match sources_file {
            Some(path) if !path.trim().is_empty() => {
                Some(dynamo_pool_relay::PoolRelaySourcesFile {
                    path: path.into(),
                    connection_revision,
                })
            }
            Some(_) => return Err(PyValueError::new_err("sources_file must not be empty")),
            None if connection_revision.is_some() => {
                return Err(PyValueError::new_err(
                    "connection_revision requires sources_file",
                ));
            }
            None => None,
        };
        let watch_all = watch_all.unwrap_or(namespaces.is_empty() && sources_file.is_none());
        if sources_file.is_some()
            && (watch_all || !namespaces.is_empty() || !endpoint_prefixes.is_empty())
        {
            return Err(PyValueError::new_err(
                "sources_file cannot be combined with discovery filters",
            ));
        }
        if watch_all && !namespaces.is_empty() {
            return Err(PyValueError::new_err(
                "watch_all cannot be combined with discovery namespaces",
            ));
        }
        if sources_file.is_none() && !watch_all && namespaces.is_empty() {
            return Err(PyValueError::new_err(
                "at least one discovery namespace or watch_all=True is required",
            ));
        }

        let mut producer = dynamo_pool_relay::PoolRelayProducerConfig {
            publication_threshold,
            publication_delay_ms,
            recovery_attempt_timeout_ms,
            expected_unique_blocks,
        };

        let mut transport = match bind {
            Some(bind) => {
                let bind = bind.parse().map_err(|error| {
                    PyValueError::new_err(format!("invalid Pool Relay bind address: {error}"))
                })?;
                Some(dynamo_pool_relay::wan::grpc::PoolRelayGrpcConfig::new(bind))
            }
            None => None,
        };

        for (key, &value) in tuning.iter().flatten() {
            let to_usize = |value: u64| {
                usize::try_from(value).map_err(|_| {
                    PyValueError::new_err(format!("tuning value for {key} is out of range"))
                })
            };
            let wan_config = transport.as_mut();
            let require_wan = || {
                wan_config.ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "tuning key {key} requires bind to enable the WAN server"
                    ))
                })
            };
            match key.as_str() {
                "publication_threshold" => producer.publication_threshold = to_usize(value)?,
                "publication_delay_ms" => producer.publication_delay_ms = value,
                "recovery_attempt_timeout_ms" => producer.recovery_attempt_timeout_ms = value,
                "max_message_bytes" => {
                    require_wan()?.max_message_bytes = to_usize(value)?;
                }
                "keepalive_interval_ms" => {
                    require_wan()?.keepalive_interval_ms = value;
                }
                "keepalive_timeout_ms" => {
                    require_wan()?.keepalive_timeout_ms = value;
                }
                "pool_heartbeat_interval_ms" => {
                    require_wan()?.pool_heartbeat_interval_ms = value;
                }
                "readiness_heartbeat_interval_ms" => {
                    require_wan()?.readiness_heartbeat_interval_ms = value;
                }
                "snapshot_progress_timeout_ms" => {
                    require_wan()?.snapshot_progress_timeout_ms = value;
                }
                "load_window_ms" => {
                    require_wan()?.load_window_ms = value;
                }
                "load_fanout_capacity" => {
                    require_wan()?.load_fanout_capacity = to_usize(value)?;
                }
                "publication_queue_capacity" => {
                    require_wan()?.publication_queue_capacity = to_usize(value)?;
                }
                "publication_queue_bytes" => {
                    require_wan()?.publication_queue_bytes = to_usize(value)?;
                }
                "publication_encoding_concurrency" => {
                    require_wan()?.publication_encoding_concurrency = to_usize(value)?;
                }
                "max_catalog_subscribers" => {
                    require_wan()?.max_catalog_subscribers = to_usize(value)?;
                }
                "max_pool_streams_total" => {
                    require_wan()?.max_pool_streams_total = to_usize(value)?;
                }
                "max_subscribers_per_pool" => {
                    require_wan()?.max_subscribers_per_pool = to_usize(value)?;
                }
                "max_initialized_pool_hubs" => {
                    require_wan()?.max_initialized_pool_hubs = to_usize(value)?;
                }
                "max_readiness_subscribers" => {
                    require_wan()?.max_readiness_subscribers = to_usize(value)?;
                }
                "max_load_subscribers" => {
                    require_wan()?.max_load_subscribers = to_usize(value)?;
                }
                "max_serving_load_subscribers" => {
                    require_wan()?.max_serving_load_subscribers = to_usize(value)?;
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown tuning key {key}; producer keys: publication_threshold, \
                         publication_delay_ms, recovery_attempt_timeout_ms; WAN transport keys \
                         mirror the PoolRelayGrpcConfig field names"
                    )));
                }
            }
        }

        let routing_pool = routing_pool
            .map(|value| {
                let fields = value.split('/').collect::<Vec<_>>();
                let [cluster, namespace, dgd] = fields.as_slice() else {
                    return Err(PyValueError::new_err(
                        "routing_pool must be <cluster>/<namespace>/<DGD>",
                    ));
                };
                dynamo_pool_relay::RoutingPoolKey::new(*cluster, *namespace, *dgd)
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            })
            .transpose()?;
        let routing_pool_frontends = routing_pool_frontends
            .unwrap_or_default()
            .iter()
            .map(|frontend| {
                frontend.parse().map_err(|error| {
                    PyValueError::new_err(format!(
                        "invalid routing_pool_frontends entry {frontend:?}: {error}"
                    ))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            endpoint: endpoint.inner,
            cluster_id,
            config: dynamo_pool_relay::PoolRelayConfig {
                sources: match sources_file {
                    Some(file) => dynamo_pool_relay::PoolRelaySources::File(file),
                    None => dynamo_pool_relay::PoolRelaySources::Discovery(
                        dynamo_pool_relay::PoolRelayDiscoveryConfig {
                            namespaces,
                            endpoint_prefixes,
                            watch_all,
                        },
                    ),
                },
                producer,
                transport,
                global_discovery_url: global_discovery_url
                    .map(|url| url.parse())
                    .transpose()
                    .map_err(|error| {
                        PyValueError::new_err(format!("invalid global_discovery_url: {error}"))
                    })?,
                routing_pool,
                routing_pool_region,
                routing_pool_frontends,
            },
            inner: Arc::new(OnceCell::new()),
        })
    }

    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let endpoint = self.endpoint.clone();
        let cluster_id = self.cluster_id.clone();
        let config = self.config.clone();
        let inner = self.inner.clone();
        crate::future_into_py(py, async move {
            inner
                .get_or_try_init(|| async move {
                    let (mode, connection_revision) = match &config.sources {
                        dynamo_pool_relay::PoolRelaySources::Discovery(_) => ("discovery", None),
                        dynamo_pool_relay::PoolRelaySources::File(file) => {
                            ("from-file", file.connection_revision.clone())
                        }
                    };
                    let pod_uid = std::env::var("POD_UID").ok();
                    anyhow::ensure!(
                        pod_uid.is_none()
                            || connection_revision.is_none()
                            || endpoint.drt().system_status_server_info().is_some(),
                        "operator-managed Relay requires the system HTTP server"
                    );
                    let relay = Arc::new(
                        dynamo_pool_relay::PoolRelay::start(
                            endpoint.component().clone(),
                            cluster_id,
                            config,
                        )
                        .await?,
                    );
                    if endpoint.drt().system_status_server_info().is_some() {
                        let weak = Arc::downgrade(&relay);
                        endpoint.drt().engine_routes().register(
                            "state",
                            Arc::new(move |_| {
                                let weak = weak.clone();
                                let pod_uid = pod_uid.clone();
                                let connection_revision = connection_revision.clone();
                                Box::pin(async move {
                                    let relay = weak
                                        .upgrade()
                                        .ok_or_else(|| anyhow::anyhow!("Relay stopped"))?;
                                    let health = relay.health().await;
                                    let ready = (!health.wan_enabled || health.wan_serving)
                                        && !health.shutting_down
                                        && health.host_last_error.is_none()
                                        && health.wan_last_error.is_none();
                                    Ok(serde_json::json!({
                                        "podUID": pod_uid,
                                        "mode": mode,
                                        "connectionRevision": connection_revision,
                                        "ready": ready,
                                        "sources": health.sources,
                                    }))
                                })
                            }),
                        );
                    }
                    Ok::<_, anyhow::Error>(relay)
                })
                .await
                .map_err(|err| {
                    if err
                        .downcast_ref::<dynamo_pool_relay::PoolRelayStartupCancelled>()
                        .is_some()
                    {
                        crate::errors::Cancelled::new_err(err.to_string())
                    } else {
                        to_pyerr(err)
                    }
                })?;
            Ok(())
        })
    }

    #[cfg(feature = "ckf-diagnostics")]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move {
            let stats = inner.stats().await.map_err(to_pyerr)?;
            Python::attach(|py| {
                pythonize::pythonize(py, &stats)
                    .map(|value| value.unbind())
                    .map_err(to_pyerr)
            })
        })
    }

    fn health<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move {
            let health = inner.health().await;
            Python::attach(|py| {
                pythonize::pythonize(py, &health)
                    .map(|value| value.unbind())
                    .map_err(to_pyerr)
            })
        })
    }

    fn flush<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move { inner.flush().await.map_err(to_pyerr) })
    }

    #[cfg(feature = "ckf-diagnostics")]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        serving_endpoint: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move {
            let endpoint = dynamo_runtime::protocols::EndpointId::from(serving_endpoint.as_str());
            let diagnostic = inner
                .diagnostic_snapshot(&endpoint)
                .await
                .map_err(to_pyerr)?;
            Python::attach(|py| {
                pythonize::pythonize(py, &diagnostic)
                    .map(|value| value.unbind())
                    .map_err(to_pyerr)
            })
        })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move { inner.shutdown().await.map_err(to_pyerr) })
    }

    fn wait_for_shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move {
            inner.wait_for_shutdown().await;
            Ok(())
        })
    }
}

impl PoolRelay {
    fn started(&self) -> PyResult<Arc<dynamo_pool_relay::PoolRelay>> {
        self.inner
            .get()
            .cloned()
            .ok_or_else(|| PyRuntimeError::new_err("PoolRelay.start() must complete first"))
    }
}
