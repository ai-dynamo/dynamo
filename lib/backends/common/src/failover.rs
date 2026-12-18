// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The lock of a shadow-engine failover group.
//!
//! Engines that share GPUs contend for one lock file, and only the holder
//! serves. The lock is an exclusive `flock`, so the kernel releases it when
//! the holder's process ends, however it ends. The Python backends take the
//! same lock on the same file (`gpu_memory_service.failover_lock.flock`).

use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

/// How often a waiting engine asks for the lock again.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// A failover group's lock file, and the engine that asks for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailoverLock {
    pub path: PathBuf,
    /// Written into the lock file by the holder, for whoever reads the file.
    pub engine_id: String,
}

/// The lock, held until this is dropped.
#[derive(Debug)]
pub struct HeldFailoverLock {
    _file: File,
    /// Whether another engine held the lock when this one first asked: a
    /// takeover, as opposed to the first start of the group.
    pub contended: bool,
}

impl FailoverLock {
    /// Wait for the lock. Dropping the future leaves nothing held.
    pub async fn acquire(&self) -> std::io::Result<HeldFailoverLock> {
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&self.path)?;
        let mut contended = false;
        loop {
            match file.try_lock() {
                Ok(()) => break,
                Err(TryLockError::WouldBlock) => {
                    contended = true;
                    tokio::time::sleep(POLL_INTERVAL).await;
                }
                Err(TryLockError::Error(error)) => return Err(error),
            }
        }
        file.set_len(0)?;
        file.write_all(self.engine_id.as_bytes())?;
        Ok(HeldFailoverLock {
            _file: file,
            contended,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock(dir: &tempfile::TempDir, engine_id: &str) -> FailoverLock {
        FailoverLock {
            path: dir.path().join("failover.lock"),
            engine_id: engine_id.to_string(),
        }
    }

    #[tokio::test]
    async fn the_first_engine_gets_a_free_lock_and_writes_its_id() {
        let dir = tempfile::tempdir().unwrap();
        let first = lock(&dir, "engine-0");

        let held = first.acquire().await.unwrap();

        assert!(!held.contended);
        assert_eq!(std::fs::read_to_string(&first.path).unwrap(), "engine-0");
    }

    #[tokio::test]
    async fn a_second_engine_waits_until_the_holder_is_gone() {
        let dir = tempfile::tempdir().unwrap();
        let held = lock(&dir, "engine-0").acquire().await.unwrap();
        let second = lock(&dir, "engine-1");

        let mut waiting = tokio::spawn({
            let second = second.clone();
            async move { second.acquire().await }
        });
        assert!(
            tokio::time::timeout(POLL_INTERVAL * 3, &mut waiting)
                .await
                .is_err(),
            "the lock is held"
        );
        assert_eq!(std::fs::read_to_string(&second.path).unwrap(), "engine-0");

        drop(held);
        let taken = tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .expect("the lock is free")
            .unwrap()
            .unwrap();

        assert!(taken.contended);
        assert_eq!(std::fs::read_to_string(&second.path).unwrap(), "engine-1");
    }

    #[tokio::test]
    async fn an_engine_that_stops_waiting_holds_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let held = lock(&dir, "engine-0").acquire().await.unwrap();
        let second = lock(&dir, "engine-1");
        assert!(
            tokio::time::timeout(POLL_INTERVAL * 3, second.acquire())
                .await
                .is_err()
        );
        drop(held);

        let third = lock(&dir, "engine-2").acquire().await.unwrap();

        assert!(!third.contended);
    }
}
