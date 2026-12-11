// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use anyhow::{Context, Result};
use dynamo_runtime::pipeline::{OccupancyReservation, PushRouter, RoutingOccupancyState};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_scheduler::host::KvSchedulerError;
use dynamo_worker_selection::host::{HostedSelectionRequest, HostedWorkerPicker};

use crate::plugins::worker_device;

use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;

pub(crate) struct HostedOccupancy {
    state: Arc<RoutingOccupancyState>,
}

impl HostedOccupancy {
    pub(crate) fn new(
        router: &PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<Self> {
        let state = router
            .routing_occupancy_state()
            .context("occupancy-aware router has no occupancy capability")?;
        Ok(Self { state })
    }

    /// Book `pinned_worker` when given. Otherwise take a full embedding-cache holder, unbooked,
    /// when the routing mode has one, or the picker's choice, booked.
    #[cfg(test)]
    pub(crate) fn select_and_reserve(
        &self,
        router: &PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        picker: &HostedWorkerPicker,
        request: &PreprocessedRequest,
        pinned_worker: Option<u64>,
    ) -> Result<HostedOccupancySelection> {
        self.select_and_reserve_excluding(router, picker, request, pinned_worker, &[])
    }

    pub(crate) fn select_and_reserve_excluding(
        &self,
        router: &PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        picker: &HostedWorkerPicker,
        request: &PreprocessedRequest,
        pinned_worker: Option<u64>,
        excluded_worker_ids: &[u64],
    ) -> Result<HostedOccupancySelection> {
        if let Some(worker_id) = pinned_worker {
            router.ensure_routable(worker_id)?;
            let reservation = self.state.reserve(worker_id);
            return Ok(HostedOccupancySelection {
                worker_id,
                candidate_count: 1,
                occupancy: reservation.load(),
                reservation: Some(reservation),
            });
        }

        let mut candidates = router.selectable_worker_ids()?;
        if !excluded_worker_ids.is_empty() {
            candidates.retain(|id| !excluded_worker_ids.contains(id));
            if candidates.is_empty()
                && let Some(error) = request
                    .migration_state
                    .as_ref()
                    .and_then(|state| state.exhausted_error())
            {
                return Err(anyhow::anyhow!(error));
            }
        }
        if let Some(worker_id) = router.select_full_cache_holder(request, &candidates) {
            return Ok(HostedOccupancySelection {
                worker_id,
                candidate_count: candidates.len(),
                occupancy: self.state.load(worker_id),
                reservation: None,
            });
        }
        let request = super::hosted::hosted_request(request);
        let device_type = router.device_type_lookup();
        let devices = |worker_id| device_type(worker_id).map(worker_device);
        let selection = self
            .state
            .select_and_reserve_with(&candidates, |occupancy| {
                picker
                    .select_with_devices(&candidates, Some(occupancy), &devices, &request)
                    .map_err(KvSchedulerError::from)
            })?;
        let result = HostedOccupancySelection {
            worker_id: selection.worker_id(),
            candidate_count: selection.candidate_count(),
            occupancy: selection.load(),
            reservation: Some(selection.into_reservation()),
        };
        Ok(result)
    }

    pub(crate) fn peek(
        &self,
        router: &PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        picker: &HostedWorkerPicker,
    ) -> Option<u64> {
        let candidates = router.selectable_worker_ids().ok()?;
        let occupancy = |worker_id| self.state.load(worker_id);
        let device_type = router.device_type_lookup();
        let devices = |worker_id| device_type(worker_id).map(worker_device);
        picker
            .select_with_devices(
                &candidates,
                Some(&occupancy),
                &devices,
                &HostedSelectionRequest::new(0).with_preview(true),
            )
            .ok()
    }
}

pub(crate) struct HostedOccupancySelection {
    pub(crate) worker_id: u64,
    pub(crate) candidate_count: usize,
    pub(crate) occupancy: u64,
    /// None for a full embedding-cache hit, which books no occupancy.
    pub(crate) reservation: Option<OccupancyReservation>,
}
