// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The non-KV routing modes as worker-selection policies, one module per mode.
//!
//! `--router-mode random`, `round-robin`, `least-loaded` and `device-aware-weighted` resolve to
//! these types by name. Each picker declares at most [`WorkerInputs::ACTIVE_REQUESTS`], and
//! device-aware-weighted also declares `WorkerInputs::DEVICE`, which keeps it off the KV path.
//! `PushRouter` runs the same pickers through the instance selectors its caller passes, so each
//! algorithm lives only here.
//!
//! [`WorkerInputs::ACTIVE_REQUESTS`]: dynamo_kv_router::plugins::WorkerInputs::ACTIVE_REQUESTS

mod device_aware_weighted;
mod least_loaded;
mod random;
#[cfg(feature = "rattle")]
mod rattle;
mod round_robin;

use std::sync::Arc;

use dynamo_kv_router::plugins::worker_selection::*;

pub use device_aware_weighted::DEVICE_AWARE_WEIGHTED;
pub use least_loaded::LEAST_LOADED;
pub use random::RANDOM;
pub use round_robin::ROUND_ROBIN;

/// Uniform random indexes, injectable so tests can script each choice.
#[cfg_attr(feature = "rattle", allow(dead_code))]
trait Samples {
    /// A uniform index in `0..upper`. Callers never pass zero.
    fn index(&mut self, upper: usize) -> usize;
}

/// The thread-local `fastrand` generator.
#[cfg_attr(feature = "rattle", allow(dead_code))]
struct ThreadRandom;

impl Samples for ThreadRandom {
    #[inline]
    fn index(&mut self, upper: usize) -> usize {
        fastrand::usize(..upper)
    }
}

fn no_candidates() -> WorkerSelectionPolicyError {
    WorkerSelectionPolicyError::failed("no eligible worker")
}

/// The row's active requests. The picker declared the input, so every in-range row reads `Some`.
fn active_requests(input: WorkerInputView<'_>) -> impl Fn(usize) -> u64 + '_ {
    move |row| input.active_requests(row).unwrap_or_default()
}

/// The routing modes take no parameters, so a policy file that passes one fails to resolve.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NoParameters {}

/// A provider whose factory builds a fresh picker per call, so every partition and selector
/// keeps its own state, such as its own rotation.
fn provider<P: WorkerPicker + 'static>(
    picker: fn() -> P,
) -> impl Fn(
    &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError>
+ Send
+ Sync
+ 'static {
    move |parameters| {
        let _: NoParameters = parameters.deserialize()?;
        Ok(Arc::new(move |context| {
            WorkerSelectionPolicy::new(
                context.worker_type().as_str(),
                Vec::new(),
                Box::new(picker()),
            )
        }))
    }
}

/// Add each routing mode `registry` doesn't already provide. Every host links them through
/// [`crate::with_defaults`].
pub(crate) fn register_missing(registry: &mut RouterPluginRegistry) {
    let modes: [(&str, WorkerSelectionPolicyProvider); 4] = [
        (RANDOM, Arc::new(provider(|| random::RandomPicker))),
        (
            ROUND_ROBIN,
            Arc::new(provider(round_robin::RoundRobinPicker::default)),
        ),
        (
            LEAST_LOADED,
            Arc::new(provider(|| least_loaded::LeastLoadedPicker)),
        ),
        (
            DEVICE_AWARE_WEIGHTED,
            Arc::new(provider(
                device_aware_weighted::DeviceAwareWeightedPicker::from_env,
            )),
        ),
    ];
    for (name, provider) in modes {
        match registry.register_worker_selection(name, provider) {
            Ok(()) | Err(WorkerSelectionPolicyRegistryError::Duplicate { .. }) => {}
            Err(error) => unreachable!("{name} is a valid routing-mode type name: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Samples;
    use super::device_aware_weighted::device_aware_weighted;
    use super::least_loaded::least_loaded;
    use super::random::random;
    use super::round_robin::round_robin;

    struct ScriptedSamples {
        values: Vec<usize>,
        consumed: usize,
    }

    impl ScriptedSamples {
        fn new(values: impl Into<Vec<usize>>) -> Self {
            Self {
                values: values.into(),
                consumed: 0,
            }
        }
    }

    impl Samples for ScriptedSamples {
        fn index(&mut self, upper: usize) -> usize {
            let value = self.values[self.consumed];
            self.consumed += 1;
            value % upper
        }
    }

    #[test]
    fn empty_candidates_choose_nothing() {
        let mut samples = ScriptedSamples::new([]);
        assert_eq!(random(0, &mut samples), None);
        assert_eq!(round_robin(7, 0), None);
        assert_eq!(least_loaded(0, |_| 0, &mut samples), None);
        assert_eq!(
            device_aware_weighted(0, |_| false, |_| 0, 8, &mut samples),
            None
        );
        assert_eq!(samples.consumed, 0);
    }

    #[test]
    fn round_robin_rotates_with_the_cursor() {
        let picks: Vec<_> = (0..6)
            .map(|cursor| round_robin(cursor, 4).unwrap())
            .collect();
        assert_eq!(picks, [0, 1, 2, 3, 0, 1]);
    }

    #[test]
    fn random_uses_one_sample() {
        let mut samples = ScriptedSamples::new([2]);
        assert_eq!(random(4, &mut samples), Some(2));
        assert_eq!(samples.consumed, 1);
    }

    #[test]
    fn least_loaded_ties_follow_scripted_reservoir_samples() {
        let mut samples = ScriptedSamples::new([1, 0]);
        assert_eq!(least_loaded(3, |_| 3, &mut samples), Some(2));
        assert_eq!(samples.consumed, 2);
    }

    #[test]
    fn least_loaded_picks_the_minimum() {
        let loads = [4, 1, 3];
        let mut samples = ScriptedSamples::new([]);
        assert_eq!(least_loaded(3, |index| loads[index], &mut samples), Some(1));
    }

    #[test]
    fn device_aware_weighted_keeps_cpu_under_its_weighted_share() {
        // Rows 0 and 1 are CPU workers; rows 2 and 3 are accelerators.
        let is_cpu = |row: usize| row < 2;
        let mut samples = ScriptedSamples::new([]);
        // Accelerator total 32: the CPU share is 32 * 2 / (8 * 2) = 4.
        let under = [1, 2, 15, 17];
        assert_eq!(
            device_aware_weighted(4, is_cpu, |row| under[row], 8, &mut samples),
            Some(0)
        );
        let at_share = [1, 3, 15, 17];
        assert_eq!(
            device_aware_weighted(4, is_cpu, |row| at_share[row], 8, &mut samples),
            Some(2)
        );
    }

    #[test]
    fn device_aware_weighted_with_one_device_class_is_least_loaded() {
        let loads = [3, 1, 2];
        let mut samples = ScriptedSamples::new([]);
        assert_eq!(
            device_aware_weighted(3, |_| true, |row| loads[row], 8, &mut samples),
            Some(1)
        );
        assert_eq!(
            device_aware_weighted(3, |_| false, |row| loads[row], 8, &mut samples),
            Some(1)
        );
    }

    #[test]
    fn device_aware_weighted_reads_each_load_once() {
        let reads = std::cell::Cell::new(0);
        let mut samples = ScriptedSamples::new([]);
        device_aware_weighted(
            4,
            |row| row == 0,
            |row| {
                reads.set(reads.get() + 1);
                row as u64
            },
            8,
            &mut samples,
        );
        assert_eq!(reads.get(), 4);
    }
}
