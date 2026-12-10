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
    ///
    /// Only the frontend's request (`preprocessed`) carries the embedding cache keys. Without
    /// it, as for the Runtime EPP, no worker is a full cache holder, and the picker chooses.
    pub(crate) fn select_and_reserve(
        &self,
        router: &PushRouter<PreprocessedRequest, Annotated<LLMEngineOutput>>,
        picker: &HostedWorkerPicker,
        preprocessed: Option<&PreprocessedRequest>,
        request: &HostedSelectionRequest,
        pinned_worker: Option<u64>,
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

        let candidates = router.selectable_worker_ids()?;
        if let Some(worker_id) = preprocessed
            .and_then(|preprocessed| router.select_full_cache_holder(preprocessed, &candidates))
        {
            return Ok(HostedOccupancySelection {
                worker_id,
                candidate_count: candidates.len(),
                occupancy: self.state.load(worker_id),
                reservation: None,
            });
        }
        let device_type = router.device_type_lookup();
        let devices = |worker_id| device_type(worker_id).map(worker_device);
        let selection = self
            .state
            .select_and_reserve_with(&candidates, |occupancy| {
                picker
                    .select_with_devices(&candidates, Some(occupancy), &devices, request)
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
}

pub(crate) struct HostedOccupancySelection {
    pub(crate) worker_id: u64,
    pub(crate) candidate_count: usize,
    pub(crate) occupancy: u64,
    /// None for a full embedding-cache hit, which books no occupancy.
    pub(crate) reservation: Option<OccupancyReservation>,
}
