// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded JSON frames compatible with the Python engine adapter, over private local sockets.

use super::{DuruError, Result, events::Event};
use parking_lot::RwLock;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread::JoinHandle;
use std::time::Duration;

pub const MAX_FRAME: usize = 2 * 1024 * 1024;
pub const CAPACITY: usize = 16 * 1024 * 1024;

pub fn channel_path(directory: &Path, logical: &Path) -> Result<PathBuf> {
    let meta = directory.metadata().map_err(io_error)?;
    // SAFETY: geteuid has no arguments and does not mutate memory.
    if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 || !meta.is_dir() {
        return Err(DuruError(
            "IPC directory must be private to its owner".into(),
        ));
    }
    let absolute = if logical.is_absolute() {
        logical.to_path_buf()
    } else {
        std::env::current_dir().map_err(io_error)?.join(logical)
    };
    let digest = format!(
        "{:x}",
        Sha256::digest(absolute.as_os_str().as_encoded_bytes())
    );
    let path = directory.join(format!("{}.sock", &digest[..32]));
    if path.as_os_str().as_encoded_bytes().len() >= 108 {
        return Err(DuruError("IPC socket path too long".into()));
    }
    Ok(path)
}

pub(crate) fn io_error(error: impl std::fmt::Display) -> DuruError {
    DuruError(error.to_string())
}

pub struct Receiver {
    stream: UnixStream,
    buffer: Vec<u8>,
    eof: bool,
    failure: Option<DuruError>,
}
impl Receiver {
    pub fn connect(path: &Path) -> std::io::Result<Self> {
        let stream = UnixStream::connect(path)?;
        stream.set_nonblocking(true)?;
        Ok(Self {
            stream,
            buffer: Vec::new(),
            eof: false,
            failure: None,
        })
    }
    pub fn read(&mut self) -> Result<Vec<Event>> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        let mut block = [0u8; 65536];
        let mut read = 0;
        while read < 4 * 1024 * 1024 && !self.eof {
            match self.stream.read(&mut block) {
                Ok(0) => self.eof = true,
                Ok(n) => {
                    self.buffer.extend_from_slice(&block[..n]);
                    read += n;
                    if self.buffer.len() > CAPACITY {
                        return Err(DuruError("event buffer overflow".into()));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(io_error(e)),
            }
        }
        let mut offset = 0;
        let mut events = Vec::new();
        while self.buffer.len() - offset >= 4 {
            let size = u32::from_be_bytes(
                self.buffer[offset..offset + 4]
                    .try_into()
                    .expect("four-byte header"),
            ) as usize;
            if size > MAX_FRAME {
                self.failure = Some(DuruError("event frame too large".into()));
                break;
            }
            if self.buffer.len() - offset < 4 + size {
                break;
            }
            match serde_json::from_slice(&self.buffer[offset + 4..offset + 4 + size]) {
                Ok(event) => events.push(event),
                Err(error) => {
                    self.failure = Some(io_error(error));
                    break;
                }
            }
            offset += 4 + size;
        }
        self.buffer.drain(..offset);
        if self.eof && !self.buffer.is_empty() {
            self.failure
                .get_or_insert_with(|| DuruError("truncated event frame".into()));
        }
        if events.is_empty()
            && let Some(error) = &self.failure
        {
            return Err(error.clone());
        }
        Ok(events)
    }
    pub fn is_eof(&self) -> bool {
        self.eof
    }
}

struct BoundSocketPath(PathBuf);

impl Drop for BoundSocketPath {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.0) {
            tracing::warn!(%error, "cannot remove Duru score socket");
        }
    }
}

pub struct ScorePublisher {
    frame: Arc<RwLock<Arc<[u8]>>>,
    error: Arc<RwLock<Option<String>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    _path: BoundSocketPath,
}
impl ScorePublisher {
    pub fn bind(path: PathBuf) -> Result<Self> {
        let listener = UnixListener::bind(&path).map_err(io_error)?;
        let path = BoundSocketPath(path);
        listener.set_nonblocking(true).map_err(io_error)?;
        let frame = Arc::new(RwLock::new(Arc::<[u8]>::from(b"{}".as_slice())));
        let stop = Arc::new(AtomicBool::new(false));
        let error = Arc::new(RwLock::new(None));
        let (f, s, e) = (Arc::clone(&frame), Arc::clone(&stop), Arc::clone(&error));
        let thread = std::thread::Builder::new()
            .name("duru-scores".into())
            .spawn(move || {
                while !s.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut peer, _)) => {
                            let bytes = f.read().clone();
                            if peer
                                .set_write_timeout(Some(Duration::from_millis(200)))
                                .is_err()
                            {
                                continue;
                            }
                            // A reader disconnecting is harmless: it reconnects for the latest value.
                            let _ = peer
                                .write_all(&(bytes.len() as u32).to_be_bytes())
                                .and_then(|_| peer.write_all(&bytes));
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::park_timeout(Duration::from_millis(5))
                        }
                        Err(err) => {
                            *e.write() = Some(err.to_string());
                            break;
                        }
                    }
                }
            })
            .map_err(io_error)?;
        Ok(Self {
            frame,
            stop,
            error,
            thread: Some(thread),
            _path: path,
        })
    }
    pub fn publish<T: serde::Serialize>(&self, snapshot: &T) -> Result<()> {
        if let Some(error) = self.error.read().as_ref() {
            return Err(DuruError(error.clone()));
        }
        let frame = serde_json::to_vec(snapshot).map_err(io_error)?;
        if frame.len() > MAX_FRAME {
            return Err(DuruError("score frame too large".into()));
        }
        *self.frame.write() = frame.into();
        Ok(())
    }
}
impl Drop for ScorePublisher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socket_path_is_released_when_setup_fails() {
        fn failed_setup(path: PathBuf) -> Result<()> {
            let _listener = UnixListener::bind(&path).map_err(io_error)?;
            let _path = BoundSocketPath(path);
            Err(DuruError("setup failed after bind".into()))
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("scores.sock");
        assert!(failed_setup(path.clone()).is_err());
        assert!(!path.exists());
        let publisher = ScorePublisher::bind(path.clone()).unwrap();
        assert!(ScorePublisher::bind(path.clone()).is_err());
        assert!(
            path.exists(),
            "failed bind must preserve the existing publisher"
        );
        drop(publisher);
        assert!(!path.exists());
        drop(ScorePublisher::bind(path).unwrap());
    }
}
