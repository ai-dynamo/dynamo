// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routing modes' picks, made by the Rattle pickers in `lib/router/rattle/router_modes`.
//! Rust keeps the round-robin cursor and draws the random numbers; Rattle chooses the row.
//! Least-loaded and device-aware weighted draw each class's tie uniformly, as the Rust
//! reservoir does.

use std::cell::Cell;

const NO_ROW: usize = usize::MAX;
const CPU: u8 = 1;
const ACCELERATOR: u8 = 0;

#[link(name = "rattle_kv_indexer")]
unsafe extern "C" {
    fn rattle_mode_row(value: u64, rows: usize) -> usize;
    fn rattle_least_loaded(loads: *const u64, loads_len: usize, draw: u64) -> usize;
    fn rattle_device_aware_weighted(
        loads: *const u64,
        loads_len: usize,
        classes: *const u8,
        classes_len: usize,
        non_cpu_to_cpu_ratio: u64,
        cpu_draw: u64,
        accelerator_draw: u64,
    ) -> usize;
}

thread_local! {
    static LOADS: Cell<Vec<u64>> = const { Cell::new(Vec::new()) };
    static CLASSES: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

fn row(picked: usize) -> Option<usize> {
    (picked != NO_ROW).then_some(picked)
}

/// Row `value mod len`, or None when `len` is 0.
pub(super) fn row_of(value: u64, len: usize) -> Option<usize> {
    // SAFETY: the function reads its two arguments and nothing else.
    row(unsafe { rattle_mode_row(value, len) })
}

/// Runs `pick` over the rows' loads, gathered into a reused buffer.
fn with_loads<R>(len: usize, load: impl Fn(usize) -> u64, pick: impl FnOnce(&[u64]) -> R) -> R {
    let mut loads = LOADS.take();
    loads.clear();
    loads.extend((0..len).map(load));
    let picked = pick(&loads);
    LOADS.set(loads);
    picked
}

pub(super) fn least_loaded_with(
    len: usize,
    load: impl Fn(usize) -> u64,
    draw: u64,
) -> Option<usize> {
    with_loads(len, load, |loads| {
        // SAFETY: `loads` is live for the call; the function only reads it and keeps no pointer.
        row(unsafe { rattle_least_loaded(loads.as_ptr(), loads.len(), draw) })
    })
}

pub(super) fn device_aware_weighted_with(
    len: usize,
    is_cpu: impl Fn(usize) -> bool,
    load: impl Fn(usize) -> u64,
    non_cpu_to_cpu_ratio: u64,
    cpu_draw: u64,
    accelerator_draw: u64,
) -> Option<usize> {
    let mut classes = CLASSES.take();
    classes.clear();
    classes.extend((0..len).map(|row| if is_cpu(row) { CPU } else { ACCELERATOR }));
    let picked = with_loads(len, load, |loads| {
        // SAFETY: `loads` and `classes` are live for the call; the function only reads them and
        // keeps no pointer.
        row(unsafe {
            rattle_device_aware_weighted(
                loads.as_ptr(),
                loads.len(),
                classes.as_ptr(),
                classes.len(),
                non_cpu_to_cpu_ratio,
                cpu_draw,
                accelerator_draw,
            )
        })
    });
    CLASSES.set(classes);
    picked
}

pub(super) fn least_loaded(len: usize, load: impl Fn(usize) -> u64) -> Option<usize> {
    least_loaded_with(len, load, fastrand::u64(..))
}

pub(super) fn device_aware_weighted(
    len: usize,
    is_cpu: impl Fn(usize) -> bool,
    load: impl Fn(usize) -> u64,
    non_cpu_to_cpu_ratio: u64,
) -> Option<usize> {
    device_aware_weighted_with(
        len,
        is_cpu,
        load,
        non_cpu_to_cpu_ratio,
        fastrand::u64(..),
        fastrand::u64(..),
    )
}

#[cfg(test)]
mod tests {
    use super::super::Samples;
    use super::super::device_aware_weighted::device_aware_weighted as rust_device_aware;
    use super::super::least_loaded::least_loaded as rust_least_loaded;
    use super::super::round_robin::round_robin as rust_round_robin;
    use super::*;

    /// Never replaces the reservoir's pick, so the Rust pickers keep the first tie, as Rattle
    /// does with a draw of 0.
    struct KeepFirst;

    impl Samples for KeepFirst {
        fn index(&mut self, upper: usize) -> usize {
            usize::from(upper > 1)
        }
    }

    fn cases(seed: u64) -> impl Iterator<Item = (Vec<u64>, Vec<bool>)> {
        let mut rng = fastrand::Rng::with_seed(seed);
        (0..4000).map(move |_| {
            let len = rng.usize(0..24);
            let spread = [1, 3, 8, u64::MAX][rng.usize(0..4)];
            let loads = (0..len)
                .map(|_| {
                    if spread == u64::MAX {
                        rng.u64(..)
                    } else {
                        rng.u64(0..spread)
                    }
                })
                .collect();
            let cpu = (0..len).map(|_| rng.bool()).collect();
            (loads, cpu)
        })
    }

    #[test]
    fn round_robin_and_random_match_rust() {
        let mut rng = fastrand::Rng::with_seed(7);
        for _ in 0..20_000 {
            let cursor = if rng.bool() {
                rng.u64(..)
            } else {
                rng.u64(0..64)
            };
            let len = rng.usize(0..40);
            assert_eq!(
                row_of(cursor, len),
                rust_round_robin(cursor, len),
                "{cursor} {len}"
            );
        }
        assert_eq!(row_of(5, 0), None);
    }

    #[test]
    fn least_loaded_first_tie_matches_rust() {
        for (loads, _) in cases(11) {
            let rust = rust_least_loaded(loads.len(), |row| loads[row], &mut KeepFirst);
            assert_eq!(
                least_loaded_with(loads.len(), |row| loads[row], 0),
                rust,
                "{loads:?}"
            );
        }
    }

    #[test]
    fn least_loaded_draws_every_tie_once_per_cycle() {
        for (loads, _) in cases(12) {
            let Some(&low) = loads.iter().min() else {
                assert_eq!(least_loaded_with(0, |_| 0, 3), None);
                continue;
            };
            let ties: Vec<usize> = (0..loads.len()).filter(|&row| loads[row] == low).collect();
            for (draw, expected) in ties.iter().enumerate() {
                let picked = least_loaded_with(loads.len(), |row| loads[row], draw as u64);
                assert_eq!(picked, Some(*expected), "{loads:?} draw {draw}");
                let wrapped = least_loaded_with(
                    loads.len(),
                    |row| loads[row],
                    (draw + ties.len() * 3) as u64,
                );
                assert_eq!(wrapped, Some(*expected));
            }
        }
    }

    #[test]
    fn device_aware_weighted_first_tie_matches_rust() {
        for (loads, cpu) in cases(13) {
            for ratio in [1, 2, 8, 100] {
                let rust = rust_device_aware(
                    loads.len(),
                    |row| cpu[row],
                    |row| loads[row],
                    ratio,
                    &mut KeepFirst,
                );
                let rattle = device_aware_weighted_with(
                    loads.len(),
                    |row| cpu[row],
                    |row| loads[row],
                    ratio,
                    0,
                    0,
                );
                assert_eq!(rattle, rust, "{loads:?} {cpu:?} ratio {ratio}");
            }
        }
    }

    #[test]
    fn device_aware_weighted_draws_ties_within_the_chosen_class() {
        for (loads, cpu) in cases(14) {
            let first = device_aware_weighted_with(loads.len(), |r| cpu[r], |r| loads[r], 8, 0, 0);
            let Some(first) = first else {
                assert!(loads.is_empty());
                continue;
            };
            let class = cpu[first];
            for draw in 0..6 {
                let picked = device_aware_weighted_with(
                    loads.len(),
                    |r| cpu[r],
                    |r| loads[r],
                    8,
                    draw,
                    draw,
                )
                .unwrap();
                assert_eq!(cpu[picked], class);
                assert_eq!(loads[picked], loads[first]);
            }
        }
    }
}
