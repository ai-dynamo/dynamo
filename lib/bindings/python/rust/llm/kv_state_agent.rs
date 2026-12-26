// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use serde::Deserialize;
use tokio::sync::OnceCell;

use crate::{Endpoint, to_pyerr};

#[pyclass]
pub struct KvStateAgentHost {
    endpoint: dynamo_runtime::component::Endpoint,
    max_slots: usize,
    slots_per_socket: usize,
    inner: Arc<OnceCell<Arc<dynamo_kv_state_agent::KvStateAgentHost>>>,
}

#[pymethods]
impl KvStateAgentHost {
    #[new]
    #[pyo3(signature = (endpoint, max_slots=8, slots_per_socket=1))]
    fn new(endpoint: Endpoint, max_slots: usize, slots_per_socket: usize) -> Self {
        Self {
            endpoint: endpoint.inner,
            max_slots,
            slots_per_socket,
            inner: Arc::new(OnceCell::new()),
        }
    }

    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let endpoint = self.endpoint.clone();
        let max_slots = self.max_slots;
        let slots_per_socket = self.slots_per_socket;
        let inner = self.inner.clone();
        crate::future_into_py(py, async move {
            inner
                .get_or_try_init(|| async move {
                    dynamo_kv_state_agent::KvStateAgentHost::start(
                        dynamo_kv_state_agent::KvStateAgentHostConfig {
                            endpoint,
                            max_slots,
                            slots_per_socket,
                        },
                    )
                    .await
                })
                .await
                .map_err(to_pyerr)?;
            Ok(())
        })
    }

    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move {
            Python::attach(|py| {
                pythonize::pythonize(py, inner.status().as_ref())
                    .map(|value| value.unbind())
                    .map_err(to_pyerr)
            })
        })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move { inner.shutdown().await.map_err(to_pyerr) })
    }

    fn wait_terminated<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move {
            inner.wait_terminated().await;
            Ok(())
        })
    }
}

impl KvStateAgentHost {
    fn started(&self) -> PyResult<Arc<dynamo_kv_state_agent::KvStateAgentHost>> {
        self.inner
            .get()
            .cloned()
            .ok_or_else(|| PyRuntimeError::new_err("KvStateAgentHost.start() must complete first"))
    }
}

#[derive(Deserialize)]
struct AttachmentDescriptorInput {
    cache_owner_id: String,
    global_dp_rank: u32,
    kv_state_endpoint: String,
    indexer_domain_id: String,
    kv_block_size: u32,
    #[serde(default)]
    ingress_protocol: Option<dynamo_state_sync::membership::kv_state_agent::KvStateIngressProtocol>,
    raw_zmq_endpoint: String,
    #[serde(default)]
    raw_topic: String,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    engine_owned_mm_identity: bool,
    // Decode through a JSON value so Python strings cannot be read as sequences
    // of characters in the nested protocol lists.
    #[serde(default)]
    mm_request_cache_scope: bool,
    #[serde(default)]
    process_local_inventory: bool,
    #[serde(default)]
    router_hint_source: Option<serde_json::Value>,
}

#[pyclass]
pub struct KvStateAttachmentOwner {
    endpoint: dynamo_runtime::component::Endpoint,
    worker_id: u64,
    descriptors: Arc<Vec<dynamo_kv_state_agent::KvStateAttachmentDescriptor>>,
    inner: Arc<OnceCell<Arc<dynamo_kv_state_agent::KvStateAttachmentOwner>>>,
}

#[pymethods]
impl KvStateAttachmentOwner {
    #[new]
    fn new(endpoint: Endpoint, worker_id: u64, descriptors: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inputs: Vec<AttachmentDescriptorInput> =
            pythonize::depythonize(descriptors).map_err(to_pyerr)?;
        let descriptors = inputs
            .into_iter()
            .map(|input| {
                Ok(dynamo_kv_state_agent::KvStateAttachmentDescriptor {
                    cache_owner_id: input.cache_owner_id.parse()?,
                    worker: dynamo_router_protocol::worker::WorkerWithDpRank {
                        worker_id,
                        dp_rank: input.global_dp_rank,
                    },
                    kv_state_endpoint: input.kv_state_endpoint.parse()?,
                    indexer_domain_id: input.indexer_domain_id.parse()?,
                    kv_block_size: input.kv_block_size,
                    ingress_protocol: input.ingress_protocol.unwrap_or(
                        dynamo_state_sync::membership::kv_state_agent::KvStateIngressProtocol::VllmResidencyV1,
                    ),
                    raw_zmq_endpoint: input.raw_zmq_endpoint,
                    raw_topic: input.raw_topic,
                    image_token_id: input.image_token_id,
                    video_token_id: input.video_token_id,
                    engine_owned_mm_identity: input.engine_owned_mm_identity,
                    mm_request_cache_scope: input.mm_request_cache_scope,
                    process_local_inventory: input.process_local_inventory,
                    router_hint_source: input
                        .router_hint_source
                        .map(serde_json::from_value)
                        .transpose()?,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(to_pyerr)?;
        Ok(Self {
            endpoint: endpoint.inner,
            worker_id,
            descriptors: Arc::new(descriptors),
            inner: Arc::new(OnceCell::new()),
        })
    }

    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let endpoint = self.endpoint.clone();
        let worker_id = self.worker_id;
        let descriptors = self.descriptors.clone();
        let inner = self.inner.clone();
        crate::future_into_py(py, async move {
            inner
                .get_or_try_init(|| async move {
                    dynamo_kv_state_agent::KvStateAttachmentOwner::start(
                        endpoint,
                        worker_id,
                        descriptors.as_ref().clone(),
                    )
                    .await
                })
                .await
                .map_err(to_pyerr)?;
            Ok(())
        })
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = self.started()?;
        crate::future_into_py(py, async move { inner.close().await.map_err(to_pyerr) })
    }
}

impl KvStateAttachmentOwner {
    fn started(&self) -> PyResult<Arc<dynamo_kv_state_agent::KvStateAttachmentOwner>> {
        self.inner.get().cloned().ok_or_else(|| {
            PyRuntimeError::new_err("KvStateAttachmentOwner.start() must complete first")
        })
    }
}
