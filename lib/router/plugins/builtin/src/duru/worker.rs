// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker event publication and immutable score snapshots. No engine or Python dependencies.

use super::{
    DuruError, Result,
    events::{Event, EventData, monotonic_seconds},
    transport::{CAPACITY, MAX_FRAME, channel_path, io_error},
};
use parking_lot::{Mutex, RwLock};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{Read, Write},
    os::unix::{
        fs::DirBuilderExt,
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Deserialize)]
pub struct Score {
    #[serde(deserialize_with = "required_score")]
    pub score: Option<f64>,
}
fn required_score<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<f64>, D::Error> {
    Option::<f64>::deserialize(d)
}
#[derive(Clone, Debug, Deserialize)]
pub struct Scores {
    pub observation_time: f64,
    pub requests: HashMap<String, Score>,
}
impl Scores {
    pub fn fresh(&self, now: f64) -> bool {
        self.observation_time.is_finite() && (0.0..=2.0).contains(&(now - self.observation_time))
    }
    fn valid(&self) -> bool {
        self.observation_time.is_finite()
            && self
                .requests
                .iter()
                .all(|(id, r)| !id.is_empty() && r.score.is_none_or(|s| s.is_finite() && s >= 0.0))
    }
}

pub fn ipc_directory() -> Result<PathBuf> {
    // SAFETY: geteuid has no arguments or memory effects.
    let path = std::env::var_os("DURU_IPC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("/tmp/duru-{}", unsafe { libc::geteuid() })));
    match std::fs::DirBuilder::new().mode(0o700).create(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(io_error(e)),
    }
    Ok(path)
}

fn read_deadline(
    peer: &mut UnixStream,
    bytes: &mut [u8],
    deadline: Instant,
    stop: &AtomicBool,
) -> Result<()> {
    let mut offset = 0;
    while offset < bytes.len() {
        if stop.load(Ordering::Acquire) {
            return Err(DuruError("score reader stopped".into()));
        }
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|v| !v.is_zero())
            .ok_or_else(|| DuruError("score frame deadline exceeded".into()))?;
        peer.set_read_timeout(Some(remaining)).map_err(io_error)?;
        let n = peer.read(&mut bytes[offset..]).map_err(io_error)?;
        if n == 0 {
            return Err(DuruError("truncated score frame".into()));
        }
        offset += n;
    }
    Ok(())
}
fn connect_deadline(path: &Path, deadline: Instant, stop: &AtomicBool) -> Result<UnixStream> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    // SAFETY: socket has no pointer arguments; the returned descriptor is owned below.
    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    if fd < 0 {
        return Err(io_error(std::io::Error::last_os_error()));
    }
    // SAFETY: fd is a newly created, uniquely owned descriptor.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: all-zero sockaddr_un is valid before setting its family and pathname.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() >= address.sun_path.len() || bytes.contains(&0) {
        return Err(DuruError("invalid score socket pathname".into()));
    }
    for (out, input) in address.sun_path.iter_mut().zip(bytes) {
        *out = *input as libc::c_char;
    }
    // SAFETY: address points to an initialized sockaddr_un of the supplied size.
    let rc = unsafe {
        libc::connect(
            owned.as_raw_fd(),
            (&address as *const libc::sockaddr_un).cast(),
            std::mem::size_of_val(&address) as libc::socklen_t,
        )
    };
    if rc != 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EINPROGRESS) {
            return Err(io_error(error));
        }
        loop {
            if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
                return Err(DuruError("score connection deadline exceeded".into()));
            }
            let mut poll = libc::pollfd {
                fd: owned.as_raw_fd(),
                events: libc::POLLOUT,
                revents: 0,
            };
            // SAFETY: poll points to one writable pollfd and is valid for the call.
            let ready = unsafe { libc::poll(&mut poll, 1, 10) };
            if ready < 0 {
                return Err(io_error(std::io::Error::last_os_error()));
            }
            if ready > 0 {
                break;
            }
        }
    }
    let peer = UnixStream::from(owned);
    if let Some(error) = peer.take_error().map_err(io_error)? {
        return Err(io_error(error));
    }
    peer.set_nonblocking(false).map_err(io_error)?;
    Ok(peer)
}
fn write_deadline(
    peer: &mut UnixStream,
    bytes: &[u8],
    deadline: Instant,
    shared: &Shared,
) -> Result<()> {
    let mut offset = 0;
    while offset < bytes.len() {
        if shared.state.lock().closed {
            return Err(DuruError("worker feed closing".into()));
        }
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|v| !v.is_zero())
            .ok_or_else(|| DuruError("worker frame deadline exceeded".into()))?;
        peer.set_write_timeout(Some(remaining)).map_err(io_error)?;
        let count = peer.write(&bytes[offset..]).map_err(io_error)?;
        if count == 0 {
            return Err(DuruError("worker socket closed".into()));
        }
        offset += count;
    }
    Ok(())
}
fn read_scores(path: &Path, stop: &AtomicBool) -> Result<Scores> {
    let deadline = Instant::now() + Duration::from_millis(200);
    let mut peer = connect_deadline(path, deadline, stop)?;
    use std::os::fd::AsRawFd;
    let mut credentials = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut size = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: both pointers refer to live, correctly sized writable objects.
    let rc = unsafe {
        libc::getsockopt(
            peer.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut credentials as *mut libc::ucred).cast(),
            &mut size,
        )
    };
    // SAFETY: geteuid has no arguments or memory effects.
    if rc != 0 || credentials.uid != unsafe { libc::geteuid() } {
        return Err(DuruError("score publisher ownership mismatch".into()));
    }
    let mut header = [0; 4];
    read_deadline(&mut peer, &mut header, deadline, stop)?;
    let n = u32::from_be_bytes(header) as usize;
    if n > MAX_FRAME {
        return Err(DuruError("score frame too large".into()));
    }
    let mut bytes = vec![0; n];
    read_deadline(&mut peer, &mut bytes, deadline, stop)?;
    let scores: Scores = serde_json::from_slice(&bytes).map_err(io_error)?;
    if !scores.valid() {
        return Err(DuruError("invalid score snapshot".into()));
    }
    Ok(scores)
}

pub struct ScoreReader {
    latest: Arc<RwLock<Option<Arc<Scores>>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}
impl ScoreReader {
    pub fn start(path: PathBuf) -> Result<Self> {
        let latest = Arc::new(RwLock::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (values, stopping) = (latest.clone(), stop.clone());
        let thread = std::thread::Builder::new()
            .name("duru-score-reader".into())
            .spawn(move || {
                while !stopping.load(Ordering::Acquire) {
                    *values.write() = read_scores(&path, &stopping).ok().map(Arc::new);
                    std::thread::park_timeout(Duration::from_millis(20));
                }
            })
            .map_err(io_error)?;
        Ok(Self {
            latest,
            stop,
            thread: Some(thread),
        })
    }
    pub fn snapshot(&self) -> Option<Arc<Scores>> {
        self.latest
            .read()
            .as_ref()
            .filter(|s| s.fresh(monotonic_seconds()))
            .cloned()
    }
    pub fn close(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}
impl Drop for ScoreReader {
    fn drop(&mut self) {
        self.close();
    }
}

enum Message {
    Event(Event, usize),
    Flush(mpsc::SyncSender<Result<()>>),
    Stop,
}
struct State {
    sequence: u64,
    bytes: usize,
    depth: usize,
    closing: bool,
    closed: bool,
    failure: Option<DuruError>,
}
struct Shared {
    state: Mutex<State>,
    tx: mpsc::SyncSender<Message>,
}
impl Shared {
    fn emit(&self, data: EventData) -> Result<()> {
        let mut state = self.state.lock();
        self.emit_locked(&mut state, data)
    }
    fn emit_locked(&self, state: &mut State, data: EventData) -> Result<()> {
        if let Some(e) = &state.failure {
            return Err(e.clone());
        }
        if state.closing || state.closed {
            return Err(DuruError("worker feed closed".into()));
        }
        let bytes = data.retained_bytes();
        if state.bytes.saturating_add(bytes) > CAPACITY {
            let e = DuruError("worker event buffer overflow".into());
            state.failure = Some(e.clone());
            return Err(e);
        }
        let event = Event {
            sequence: state.sequence + 1,
            time: monotonic_seconds(),
            data,
        };
        if let Err(error) = self.tx.try_send(Message::Event(event, bytes)) {
            let e = io_error(error);
            state.failure = Some(e.clone());
            return Err(e);
        }
        state.sequence += 1;
        state.bytes += bytes;
        Ok(())
    }
}

struct SetupSocket(Option<PathBuf>);
impl Drop for SetupSocket {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub struct Feed {
    shared: Arc<Shared>,
    stop_clock: Arc<AtomicBool>,
    clock: Option<JoinHandle<()>>,
    writer: Option<JoinHandle<()>>,
}
impl Feed {
    pub fn open(directory: &Path, ipc: &Path, journal: bool, record: bool) -> Result<Self> {
        std::fs::create_dir_all(directory).map_err(io_error)?;
        let logical = directory.join("compact-work.jsonl");
        let file = if journal || record {
            Some(
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&logical)
                    .map_err(io_error)?,
            )
        } else {
            None
        };
        let mut setup = SetupSocket(None);
        let listener = if journal {
            None
        } else {
            let path = channel_path(ipc, &logical)?;
            let l = UnixListener::bind(&path).map_err(io_error)?;
            setup.0 = Some(path);
            l.set_nonblocking(true).map_err(io_error)?;
            Some(l)
        };
        let (tx, rx) = mpsc::sync_channel(8192);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                sequence: 0,
                bytes: 0,
                depth: 0,
                closing: false,
                closed: false,
                failure: None,
            }),
            tx,
        });
        let output = shared.clone();
        let writer = std::thread::Builder::new()
            .name("duru-event-writer".into())
            .spawn(move || {
                if let Err(e) = write_events(rx, listener, file, &output) {
                    output.state.lock().failure = Some(e);
                }
            })
            .map_err(io_error)?;
        let mut feed = Self {
            shared,
            stop_clock: Arc::new(AtomicBool::new(false)),
            clock: None,
            writer: Some(writer),
        };
        feed.shared.emit(EventData::Header { schema: 1 })?;
        let (shared, stop) = (feed.shared.clone(), feed.stop_clock.clone());
        feed.clock = Some(
            std::thread::Builder::new()
                .name("duru-worker-clock".into())
                .spawn(move || {
                    loop {
                        std::thread::park_timeout(Duration::from_millis(100));
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let mut state = shared.state.lock();
                        if state.depth == 0
                            && shared
                                .emit_locked(&mut state, EventData::Watermark)
                                .is_err()
                        {
                            break;
                        }
                    }
                })
                .map_err(io_error)?,
        );
        // Keep the event pathname after successful startup: a stream cannot restart its sequence.
        setup.0 = None;
        Ok(feed)
    }
    /// Suppress watermarks across engine callbacks without holding a lock through Python.
    pub fn check(&self) -> Result<()> {
        self.shared.state.lock().failure.clone().map_or(Ok(()), Err)
    }
    pub fn begin(&self) -> Result<()> {
        let mut state = self.shared.state.lock();
        if let Some(e) = &state.failure {
            return Err(e.clone());
        }
        if state.closing || state.closed {
            return Err(DuruError("worker feed closed".into()));
        }
        state.depth += 1;
        Ok(())
    }
    pub fn end(&self, success: bool) {
        let mut state = self.shared.state.lock();
        if !success {
            state.failure.get_or_insert_with(|| {
                DuruError("worker callback failed; accepted work may be incomplete".into())
            });
        }
        state.depth = state.depth.saturating_sub(1);
    }
    pub fn emit(&self, data: EventData) -> Result<()> {
        self.shared.emit(data)
    }
    pub fn flush(&self) -> Result<()> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.shared
            .tx
            .try_send(Message::Flush(tx))
            .map_err(io_error)?;
        rx.recv_timeout(Duration::from_secs(5)).map_err(io_error)?
    }
    pub fn close(&mut self) -> Result<()> {
        self.stop_clock.store(true, Ordering::Release);
        if let Some(t) = self.clock.take() {
            t.thread().unpark();
            let _ = t.join();
        }
        if self.writer.is_none() {
            return Ok(());
        }
        let terminal = {
            let mut state = self.shared.state.lock();
            let result = self.shared.emit_locked(&mut state, EventData::StreamEnd);
            state.closing = true;
            result
        };
        let result = terminal.and_then(|()| self.flush());
        self.shared.state.lock().closed = true;
        // The writer checks closed while awaiting a consumer, so shutdown remains bounded.
        let _ = self.shared.tx.try_send(Message::Stop);
        if let Some(t) = self.writer.take() {
            t.thread().unpark();
            let _ = t.join();
        }
        result
    }
}
impl Drop for Feed {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
fn write_events(
    rx: mpsc::Receiver<Message>,
    listener: Option<UnixListener>,
    mut file: Option<File>,
    shared: &Shared,
) -> Result<()> {
    let mut peer = None;
    loop {
        let message = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if shared.state.lock().closed {
                    break;
                }
                continue;
            }
            Err(_) => break,
        };
        match message {
            Message::Stop => break,
            Message::Flush(ack) => {
                let result = if let Some(f) = &mut file {
                    f.flush().map_err(io_error)
                } else {
                    Ok(())
                };
                let _ = ack.send(result.clone());
                result?;
            }
            Message::Event(event, retained) => {
                let bytes = serde_json::to_vec(&event).map_err(io_error)?;
                if bytes.len() > MAX_FRAME {
                    return Err(DuruError("worker event frame too large".into()));
                }
                if let Some(f) = &mut file {
                    f.write_all(&bytes)
                        .and_then(|()| f.write_all(b"\n"))
                        .map_err(io_error)?;
                }
                if let Some(l) = &listener {
                    while peer.is_none() {
                        match l.accept() {
                            Ok((s, _)) => {
                                s.set_write_timeout(Some(Duration::from_millis(200)))
                                    .map_err(io_error)?;
                                peer = Some(s);
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                if shared.state.lock().closed {
                                    return Err(DuruError(
                                        "worker feed closed before consumer connected".into(),
                                    ));
                                }
                                std::thread::park_timeout(Duration::from_millis(10));
                            }
                            Err(e) => return Err(io_error(e)),
                        }
                    }
                    if let Some(s) = &mut peer {
                        let deadline = Instant::now() + Duration::from_millis(200);
                        write_deadline(s, &(bytes.len() as u32).to_be_bytes(), deadline, shared)?;
                        write_deadline(s, &bytes, deadline, shared)?;
                    }
                }
                shared.state.lock().bytes -= retained;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn journal_suppresses_clock_and_drains_in_order() {
        let d = tempfile::tempdir().unwrap();
        let mut feed = Feed::open(d.path(), d.path(), true, false).unwrap();
        feed.begin().unwrap();
        std::thread::sleep(Duration::from_millis(130));
        feed.emit(EventData::AcceptedOutput { steps: vec![] })
            .unwrap();
        feed.end(true);
        feed.close().unwrap();
        let events: Vec<Event> = std::fs::read_to_string(d.path().join("compact-work.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(events.len(), 3);
        let mut progress = super::super::events::StreamProgress::default();
        for event in &events {
            progress.observe(event).unwrap();
        }
        assert!(progress.closed);
    }
    #[test]
    fn failed_callback_prevents_watermarks() {
        let d = tempfile::tempdir().unwrap();
        let mut feed = Feed::open(d.path(), d.path(), true, false).unwrap();
        feed.begin().unwrap();
        feed.end(false);
        assert!(feed.emit(EventData::Watermark).is_err());
        assert!(feed.close().is_err());
    }
    #[test]
    fn deadline_is_shared_by_header_and_body() {
        let (mut writer, mut reader) = UnixStream::pair().unwrap();
        writer.write_all(&[0, 0, 0, 1]).unwrap();
        let deadline = Instant::now() + Duration::from_millis(30);
        read_deadline(&mut reader, &mut [0; 4], deadline, &AtomicBool::new(false)).unwrap();
        assert!(
            read_deadline(&mut reader, &mut [0; 1], deadline, &AtomicBool::new(false)).is_err()
        );
    }
    #[test]
    fn malformed_scores_are_unavailable() {
        assert!(
            serde_json::from_str::<Scores>(r#"{"observation_time":1,"requests":{"a":{}}}"#)
                .is_err()
        );
        let scores: Scores =
            serde_json::from_str(r#"{"observation_time":1,"requests":{"":{"score":null}}}"#)
                .unwrap();
        assert!(!scores.valid());
    }

    #[test]
    fn full_connection_backlog_does_not_block_reader_shutdown() {
        use std::os::fd::AsRawFd;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("scores.sock");
        let listener = UnixListener::bind(&path).unwrap();
        // SAFETY: listener owns a live socket; listen has no pointer arguments.
        assert_eq!(unsafe { libc::listen(listener.as_raw_fd(), 0) }, 0);
        let stop = AtomicBool::new(false);
        let _queued =
            connect_deadline(&path, Instant::now() + Duration::from_millis(200), &stop).unwrap();
        let started = Instant::now();
        assert!(connect_deadline(&path, started + Duration::from_millis(200), &stop).is_err());
        let mut reader = ScoreReader::start(path).unwrap();
        reader.close();
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn writes_obey_one_frame_deadline() {
        let (mut writer, _reader) = UnixStream::pair().unwrap();
        let (tx, _rx) = mpsc::sync_channel(1);
        let shared = Shared {
            state: Mutex::new(State {
                sequence: 0,
                bytes: 0,
                depth: 0,
                closing: false,
                closed: false,
                failure: None,
            }),
            tx,
        };
        let started = Instant::now();
        assert!(
            write_deadline(
                &mut writer,
                &vec![0; MAX_FRAME],
                started + Duration::from_millis(30),
                &shared
            )
            .is_err()
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
