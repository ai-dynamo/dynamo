// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `device-aware-weighted`: split work between CPU and accelerator workers by load.

#[cfg(not(feature = "rattle"))]
use super::ThreadRandom;
use super::{Samples, active_requests, no_candidates};
use dynamo_kv_router::plugins::worker_selection::*;

/// Sends work to the least-loaded CPU worker while the CPU workers' total load stays under
/// their weighted share, and to the least-loaded accelerator worker otherwise.
pub const DEVICE_AWARE_WEIGHTED: &str = "device-aware-weighted";

/// Accelerator-to-CPU load weight. Read when the picker is built.
const RATIO_ENV: &str = "DYN_ENCODER_CUDA_TO_CPU_RATIO";
const DEFAULT_RATIO: u64 = 8;

pub(super) struct DeviceAwareWeightedPicker {
    non_cpu_to_cpu_ratio: u64,
}

impl DeviceAwareWeightedPicker {
    /// Reads [`RATIO_ENV`]; an unset, unparsable or zero value keeps the default of 8.
    pub(super) fn from_env() -> Self {
        let non_cpu_to_cpu_ratio = std::env::var(RATIO_ENV)
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&value| value >= 1)
            .unwrap_or(DEFAULT_RATIO);
        Self {
            non_cpu_to_cpu_ratio,
        }
    }
}

impl WorkerPicker for DeviceAwareWeightedPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // DEVICE keeps the policy off the KV path, which supplies no devices.
        WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::DEVICE
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        // A worker that reports no device counts as an accelerator.
        let is_cpu = |row| input.device(row) == Some(WorkerDevice::Cpu);
        #[cfg(feature = "rattle")]
        let row = super::rattle::device_aware_weighted(
            input.len(),
            is_cpu,
            active_requests(input),
            self.non_cpu_to_cpu_ratio,
        );
        #[cfg(not(feature = "rattle"))]
        let row = device_aware_weighted(
            input.len(),
            is_cpu,
            active_requests(input),
            self.non_cpu_to_cpu_ratio,
            &mut ThreadRandom,
        );
        row.ok_or_else(no_candidates)
    }
}

/// One device group's size, total load, and least-loaded row.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[derive(Default)]
struct DeviceGroup {
    count: u64,
    total_load: u64,
    best: Option<usize>,
    best_load: u64,
    ties: usize,
}

impl DeviceGroup {
    #[inline]
    fn consider(&mut self, row: usize, load: u64, samples: &mut impl Samples) {
        self.count += 1;
        self.total_load = self.total_load.saturating_add(load);
        if self.best.is_none() || load < self.best_load {
            self.best = Some(row);
            self.best_load = load;
            self.ties = 1;
        } else if load == self.best_load {
            self.ties += 1;
            if samples.index(self.ties) == 0 {
                self.best = Some(row);
            }
        }
    }
}

/// The least-loaded row in each device group, ties broken uniformly. With both groups
/// present, the CPU row wins while the CPU total load is under
/// `accelerator_total * cpu_count / (ratio * accelerator_count)`. Reads every load once.
#[cfg_attr(feature = "rattle", allow(dead_code))]
#[inline]
pub(super) fn device_aware_weighted(
    len: usize,
    is_cpu: impl Fn(usize) -> bool,
    load: impl Fn(usize) -> u64,
    non_cpu_to_cpu_ratio: u64,
    samples: &mut impl Samples,
) -> Option<usize> {
    let mut cpu = DeviceGroup::default();
    let mut accelerator = DeviceGroup::default();
    for row in 0..len {
        let row_load = load(row);
        if is_cpu(row) {
            cpu.consider(row, row_load, samples);
        } else {
            accelerator.consider(row, row_load, samples);
        }
    }
    match (cpu.best, accelerator.best) {
        (None, None) => None,
        (Some(row), None) | (None, Some(row)) => Some(row),
        (Some(cpu_row), Some(accelerator_row)) => {
            let allowed_cpu = accelerator.total_load.saturating_mul(cpu.count)
                / non_cpu_to_cpu_ratio
                    .max(1)
                    .saturating_mul(accelerator.count);
            Some(if cpu.total_load < allowed_cpu {
                cpu_row
            } else {
                accelerator_row
            })
        }
    }
}
