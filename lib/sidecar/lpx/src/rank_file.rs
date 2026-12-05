// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The rank of this Pod, read from a file that can get its value after the
//! sidecar starts (`--node-rank-file`).

use std::io::ErrorKind;
use std::path::Path;
use std::time::Duration;

use anyhow::Context as _;
use dynamo_sidecar_common::SidecarStartupError;
use tokio_util::sync::CancellationToken;

use crate::args::Args;

/// Time between two reads of the rank file. Kubernetes replaces a downward
/// API volume file with an atomic symlink swap, so a read never sees a partial
/// value and polling needs no file watch.
pub(crate) const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Waits until the file at `path` exists and holds a value, and returns that
/// value as the rank. Returns `None` when `shutdown` is cancelled first.
///
/// A value that is not a rank is a [`SidecarStartupError::Cli`], as for an
/// invalid `--node-rank`.
pub(crate) async fn wait_for_rank(
    path: &Path,
    interval: Duration,
    shutdown: &CancellationToken,
) -> anyhow::Result<Option<u32>> {
    loop {
        if let Some(rank) = read_rank(path).await? {
            return Ok(Some(rank));
        }
        tokio::select! {
            _ = shutdown.cancelled() => return Ok(None),
            _ = tokio::time::sleep(interval) => {}
        }
    }
}

/// Reads the rank, or `None` while the file is absent or holds only white
/// space.
async fn read_rank(path: &Path) -> anyhow::Result<Option<u32>> {
    let contents = match tokio::fs::read(path).await {
        Ok(contents) => contents,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("read the rank file {}", path.display()));
        }
    };
    let contents = String::from_utf8_lossy(&contents);
    let value = contents.trim();
    if value.is_empty() {
        return Ok(None);
    }
    match value.parse() {
        Ok(rank) => Ok(Some(rank)),
        Err(error) => Err(SidecarStartupError::Cli(
            <Args as clap::CommandFactory>::command().error(
                clap::error::ErrorKind::ValueValidation,
                format!(
                    "invalid rank '{value}' in the --node-rank-file file {}: {error}",
                    path.display()
                ),
            ),
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERVAL: Duration = Duration::from_millis(5);

    /// Starts the wait and checks that it does not end while the file has no value.
    async fn waiting(path: &Path) -> tokio::task::JoinHandle<anyhow::Result<Option<u32>>> {
        let path = path.to_path_buf();
        let mut wait =
            tokio::spawn(
                async move { wait_for_rank(&path, INTERVAL, &CancellationToken::new()).await },
            );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut wait)
                .await
                .is_err(),
            "the wait continues while the file has no value"
        );
        wait
    }

    async fn rank(
        wait: tokio::task::JoinHandle<anyhow::Result<Option<u32>>>,
    ) -> anyhow::Result<Option<u32>> {
        tokio::time::timeout(Duration::from_secs(5), wait)
            .await
            .expect("the wait ends when the file has a value")
            .expect("the wait task")
    }

    #[tokio::test]
    async fn an_absent_file_is_read_after_it_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rank");
        let wait = waiting(&path).await;
        std::fs::write(&path, "2").unwrap();
        assert_eq!(rank(wait).await.unwrap(), Some(2));
    }

    #[tokio::test]
    async fn an_empty_file_is_read_after_it_gets_a_value() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rank");
        std::fs::write(&path, " \n").unwrap();
        let wait = waiting(&path).await;
        std::fs::write(&path, "0").unwrap();
        assert_eq!(rank(wait).await.unwrap(), Some(0));
    }

    #[tokio::test]
    async fn surrounding_white_space_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rank");
        std::fs::write(&path, " 3\n").unwrap();
        let rank = wait_for_rank(&path, INTERVAL, &CancellationToken::new()).await;
        assert_eq!(rank.unwrap(), Some(3));
    }

    #[tokio::test]
    async fn a_value_that_is_not_a_rank_is_a_command_line_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rank");
        for value in ["first", "-1", "1.5", "4294967296"] {
            std::fs::write(&path, value).unwrap();
            let error = wait_for_rank(&path, INTERVAL, &CancellationToken::new())
                .await
                .unwrap_err();
            let Some(SidecarStartupError::Cli(cli)) = error.downcast_ref() else {
                panic!("{value}: not a command-line error: {error:#}");
            };
            assert_eq!(cli.exit_code(), 2, "{value}");
            let message = cli.to_string();
            assert!(message.contains("--node-rank-file"), "{message}");
            assert!(message.contains(value), "{message}");
        }
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_read_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let error = wait_for_rank(dir.path(), INTERVAL, &CancellationToken::new())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("read the rank file"), "{error}");
    }

    #[tokio::test]
    async fn shutdown_stops_the_wait() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rank");
        let shutdown = CancellationToken::new();
        shutdown.cancel();
        let rank = wait_for_rank(&path, Duration::from_secs(3600), &shutdown).await;
        assert_eq!(rank.unwrap(), None);
    }
}
