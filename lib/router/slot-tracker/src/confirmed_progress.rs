// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::PrefillProgressSnapshot;

#[derive(Debug)]
pub(super) struct ValidatedSnapshot {
    #[cfg(target_os = "linux")]
    page: memmap2::Mmap,
    pub(super) membership: u64,
    version: u64,
    remaining: usize,
    expires: std::time::Instant,
}

impl ValidatedSnapshot {
    #[cfg(target_os = "linux")]
    pub(super) fn from_worker(
        row: &PrefillProgressSnapshot,
        membership: u64,
        remaining: usize,
    ) -> Option<Self> {
        use std::fs::OpenOptions;
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        let path = format!("/proc/{}/fd/{}", row.pid, row.fd);
        // Sharing progress requires visibility of the worker PID and its memfd in
        // the router PID namespace. A separate host or inaccessible page falls
        // back to the native charge; this check runs on the subscriber only.
        let unavailable = || {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::info!("Worker prefill page inaccessible in router PID namespace; using native load for affected workers"));
        };
        let target = std::fs::read_link(&path).ok();
        if target.as_deref() != Some(std::path::Path::new("/memfd:dynamo-prefill (deleted)")) {
            unavailable();
            return None;
        }
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
            .inspect_err(|_| unavailable())
            .ok()?;
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let required = libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        if seals < 0 || seals & required != required || file.metadata().ok()?.len() != 16 {
            return None;
        }
        // Seals prevent truncation while mapped. Both fields use aligned atomic stores.
        let page = unsafe { memmap2::Mmap::map(&file).ok()? };
        let cookie = unsafe { &*page.as_ptr().add(8).cast::<AtomicU64>() }.load(Ordering::Acquire);
        if cookie != row.cookie {
            return None;
        }
        let mut clock = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut clock) } != 0 {
            return None;
        }
        let now_ns = clock.tv_sec as u64 * 1_000_000_000 + clock.tv_nsec as u64;
        let ttl = 500_000_000u64.checked_sub(now_ns.checked_sub(row.sampled_ns)?)?;
        Some(Self {
            page,
            membership,
            version: row.version,
            remaining,
            expires: std::time::Instant::now() + std::time::Duration::from_nanos(ttl),
        })
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn from_worker(_: &PrefillProgressSnapshot, _: u64, _: usize) -> Option<Self> {
        None
    }

    pub(super) fn bound(&self, membership: u64) -> Option<usize> {
        #[cfg(target_os = "linux")]
        if self.membership == membership && std::time::Instant::now() < self.expires {
            use std::sync::atomic::{AtomicU64, Ordering};
            let live = unsafe { &*self.page.as_ptr().cast::<AtomicU64>() }.load(Ordering::Acquire);
            if live == self.version {
                return Some(self.remaining);
            }
        }
        None
    }
}
