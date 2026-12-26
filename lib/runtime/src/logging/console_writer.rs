// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Non-blocking console writer.
//!
//! A pipe holds about 64 KiB, so a synchronous `write(2)` to stderr blocks as
//! soon as whatever reads stderr (a container runtime, a log agent, a batch
//! system writing to a shared filesystem) falls behind. Log calls sit on the
//! request path, so a slow reader would cap request throughput at the reader's
//! speed and turn every reader pause into request latency.
//!
//! Instead, the calling thread formats the line and hands it to a bounded queue
//! drained by a dedicated thread. When nothing is queued and stderr is a pipe with
//! room, the calling thread writes the line itself, so an idle process's lines do not
//! wait for the writer thread. When the queue is full the line is dropped and
//! counted. The writer thread reports the count by writing a notice straight to
//! stderr, since a notice sent through the full queue would be dropped too.
//! Lines still queued at process exit, or when a thread panics, are flushed
//! with a timeout.

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError, sync_channel,
};
use std::sync::{Arc, Once, OnceLock};
use std::time::{Duration, Instant};

use crossbeam_queue::ArrayQueue;
use tracing_subscriber::fmt::MakeWriter;

/// Lines held while the stderr reader is behind; tens of MiB at typical line sizes.
const DEFAULT_CONSOLE_QUEUE_LINES: usize = 65_536;
const DROP_REPORT_INTERVAL: Duration = Duration::from_secs(10);
const EXIT_FLUSH_TIMEOUT: Duration = Duration::from_secs(2);
const PANIC_FLUSH_TIMEOUT: Duration = Duration::from_secs(1);
const WRITER_THREAD_NAME: &str = "dynamo-console-log";
/// How long the writer thread lets lines collect after a line wakes it. Waking
/// it costs the logging thread a syscall, so a steady stream of lines pays that
/// once per batch instead of once per line.
const BATCH_DELAY: Duration = Duration::from_millis(1);
/// Line buffers the writer thread hands back for reuse, so a queued line costs no
/// allocation on the logging thread and no cross-thread free on the writer thread.
const POOLED_LINES: usize = 4096;
/// A buffer that grew past this for one long line is freed, not kept in the pool.
const MAX_POOLED_LINE_BYTES: usize = 4096;

/// The longest line written directly by a logging thread: a pipe takes a write of up
/// to `PIPE_BUF` bytes whole once it has that much room.
#[cfg(target_os = "linux")]
const DIRECT_WRITE_MAX_BYTES: usize = 4096;
#[cfg(not(target_os = "linux"))]
const DIRECT_WRITE_MAX_BYTES: usize = 512;

/// Incremented in the child of every fork(), so a writer can tell that its
/// thread stayed in the parent without a getpid() syscall per line.
static FORK_GENERATION: AtomicU64 = AtomicU64::new(0);

extern "C" fn count_fork_in_child() {
    FORK_GENERATION.fetch_add(1, Ordering::Relaxed);
}

fn fork_generation() -> u64 {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        // SAFETY: registers a plain `extern "C"` function with no captured state;
        // it only touches an atomic, which is safe in a forked child.
        unsafe {
            libc::pthread_atfork(None, None, Some(count_fork_in_child));
        }
    });
    FORK_GENERATION.load(Ordering::Relaxed)
}

/// Writes to fd 2 without taking the std stderr lock. A forked child inherits
/// that lock still held if another thread, such as the writer thread, held it
/// at fork(), and no thread in the child would ever release it.
fn write_stderr_unlocked(mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        // SAFETY: `buf` is a live slice of `buf.len()` bytes.
        let written = unsafe { libc::write(libc::STDERR_FILENO, buf.as_ptr().cast(), buf.len()) };
        match written {
            n if n > 0 => buf = &buf[n as usize..],
            0 => return Err(io::ErrorKind::WriteZero.into()),
            _ => {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
    }
    Ok(())
}

/// Set while a logging thread is between `poll()` and `write(2)` on the direct path.
static DIRECT_WRITE_BUSY: AtomicBool = AtomicBool::new(false);

/// Writes `buf` to fd 2 only if that cannot block: `POLLOUT` on a pipe means a free
/// page, which a write of up to `PIPE_BUF` bytes fits in whole. Returns false, having
/// written nothing, otherwise.
///
/// One logging thread at a time takes this path. Two threads that both saw the same
/// free page could otherwise both write, and the second would block once the page
/// is full.
fn write_stderr_if_ready(buf: &[u8]) -> bool {
    if buf.len() > DIRECT_WRITE_MAX_BYTES
        || DIRECT_WRITE_BUSY
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
    {
        return false;
    }
    let mut fd = libc::pollfd {
        fd: libc::STDERR_FILENO,
        events: libc::POLLOUT,
        revents: 0,
    };
    // SAFETY: one valid `pollfd` and a zero timeout.
    let ready = unsafe { libc::poll(&mut fd, 1, 0) };
    let written =
        ready == 1 && fd.revents & libc::POLLOUT != 0 && write_stderr_unlocked(buf).is_ok();
    DIRECT_WRITE_BUSY.store(false, Ordering::Release);
    written
}

/// Whether `fd` is a pipe, the one kind of file for which `POLLOUT` means a write of
/// up to `PIPE_BUF` bytes will not block. `poll()` reports a regular file writable at
/// all times, even while a write to it waits on a slow or stalled filesystem, such as
/// a network filesystem that another client is reading.
fn is_pipe(fd: libc::c_int) -> bool {
    // SAFETY: all zeroes is a valid `libc::stat`, and `fstat` only writes to it.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `stat` is a valid, writable `libc::stat`.
    if unsafe { libc::fstat(fd, &mut stat) } != 0 {
        return false;
    }
    stat.st_mode & libc::S_IFMT == libc::S_IFIFO
}

type DirectWrite = Box<dyn Fn(&[u8]) -> bool + Send + Sync>;

enum Message {
    Line(Vec<u8>),
    Flush(SyncSender<()>),
}

struct Inner {
    tx: SyncSender<Message>,
    pool: Arc<ArrayQueue<Vec<u8>>>,
    // Queue depth is `sent - written`. Each counter is in its own allocation, so
    // logging threads bumping `sent` do not contend with the fields they read.
    sent: Arc<AtomicU64>,
    written: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
    // The writer thread does not survive fork(); a forked child writes directly.
    fork_generation: u64,
    // Writes a line without the queue when nothing is queued; returns false to
    // queue it instead.
    direct: Option<DirectWrite>,
}

#[derive(Clone)]
pub struct NonBlockingWriter {
    inner: Arc<Inner>,
}

impl NonBlockingWriter {
    /// Starts the writer thread. When lines have been dropped, `notice` formats
    /// a line reporting how many since the previous notice, and the writer
    /// thread writes it to `sink` directly: at the first drop it sees, then at
    /// most once per `report_interval`.
    #[doc(hidden)]
    pub fn spawn<W, N>(sink: W, capacity: usize, report_interval: Duration, notice: N) -> Self
    where
        W: Write + Send + 'static,
        N: Fn(u64) -> Vec<u8> + Send + 'static,
    {
        Self::spawn_with_direct(sink, capacity, report_interval, notice, None)
    }

    fn spawn_with_direct<W, N>(
        mut sink: W,
        capacity: usize,
        report_interval: Duration,
        notice: N,
        direct: Option<DirectWrite>,
    ) -> Self
    where
        W: Write + Send + 'static,
        N: Fn(u64) -> Vec<u8> + Send + 'static,
    {
        let (tx, rx) = sync_channel(capacity);
        let pool = Arc::new(ArrayQueue::new(POOLED_LINES));
        let written = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let thread_pool = pool.clone();
        let thread_written = written.clone();
        let thread_dropped = dropped.clone();
        // If the thread cannot start, `rx` is dropped and every write falls back
        // to a direct write.
        let _ = std::thread::Builder::new()
            .name(WRITER_THREAD_NAME.to_string())
            .spawn(move || {
                drain(
                    &mut sink,
                    rx,
                    &thread_pool,
                    &thread_written,
                    &thread_dropped,
                    report_interval,
                    notice,
                )
            });
        Self {
            inner: Arc::new(Inner {
                tx,
                pool,
                sent: Arc::new(AtomicU64::new(0)),
                written,
                dropped,
                fork_generation: fork_generation(),
                direct,
            }),
        }
    }

    fn forked(&self) -> bool {
        FORK_GENERATION.load(Ordering::Relaxed) != self.inner.fork_generation
    }

    fn enqueue(&self, buf: &[u8]) -> io::Result<()> {
        if self.forked() {
            return write_stderr_unlocked(buf);
        }
        // With no line queued or being written, writing here keeps the order of lines.
        // A stale `written` reads as busy, so a thread never writes ahead of its own
        // queued line.
        if let Some(direct) = &self.inner.direct
            && self.inner.sent.load(Ordering::Relaxed) == self.inner.written.load(Ordering::Relaxed)
            && direct(buf)
        {
            return Ok(());
        }
        let mut line = self.inner.pool.pop().unwrap_or_default();
        line.extend_from_slice(buf);
        match self.inner.tx.try_send(Message::Line(line)) {
            Ok(()) => {
                self.inner.sent.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            // The dropped line's buffer is freed, not pooled: with the queue full,
            // every logging thread would otherwise contend on the pool for each line.
            Err(TrySendError::Full(_)) => {
                self.inner.dropped.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(TrySendError::Disconnected(_)) => io::stderr().write_all(buf),
        }
    }

    /// Waits until every line queued before this call has been written.
    /// Returns false if that did not happen within `timeout`.
    pub(crate) fn flush(&self, timeout: Duration) -> bool {
        if self.forked() {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let (ack_tx, ack_rx) = sync_channel(1);
        let mut message = Message::Flush(ack_tx);
        loop {
            match self.inner.tx.try_send(message) {
                Ok(()) => break,
                Err(TrySendError::Full(m)) if Instant::now() < deadline => {
                    message = m;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(_) => return false,
            }
        }
        ack_rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .is_ok()
    }

    /// Lines queued and not yet written. Lines in flight while this runs may
    /// or may not be counted.
    fn queue_depth(&self) -> u64 {
        let written = self.inner.written.load(Ordering::Relaxed);
        self.inner
            .sent
            .load(Ordering::Relaxed)
            .saturating_sub(written)
    }

    #[cfg(test)]
    fn dropped(&self) -> u64 {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

fn recycle(pool: &ArrayQueue<Vec<u8>>, mut line: Vec<u8>) {
    if line.capacity() <= MAX_POOLED_LINE_BYTES {
        line.clear();
        // A full pool frees the buffer instead.
        let _ = pool.push(line);
    }
}

fn drain<W: Write, N: Fn(u64) -> Vec<u8>>(
    sink: &mut W,
    rx: Receiver<Message>,
    pool: &ArrayQueue<Vec<u8>>,
    written: &AtomicU64,
    dropped: &AtomicU64,
    report_interval: Duration,
    notice: N,
) {
    let mut reported = 0;
    let mut last_report: Option<Instant> = None;
    loop {
        let message = match rx.try_recv() {
            Ok(message) => Some(message),
            Err(TryRecvError::Disconnected) => return,
            Err(TryRecvError::Empty) => match rx.recv_timeout(report_interval) {
                Ok(message) => {
                    std::thread::sleep(BATCH_DELAY);
                    Some(message)
                }
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            },
        };
        match message {
            // Nothing useful can be done if stderr itself fails.
            Some(Message::Line(line)) => {
                let _ = sink.write_all(&line);
                written.fetch_add(1, Ordering::Relaxed);
                recycle(pool, line);
            }
            Some(Message::Flush(ack)) => {
                // A flush runs at exit and on panic, so it reports drops the
                // interval has not yet reported.
                let total = dropped.load(Ordering::Relaxed);
                if total > reported {
                    let _ = sink.write_all(&notice(total - reported));
                    reported = total;
                    last_report = Some(Instant::now());
                }
                let _ = sink.flush();
                let _ = ack.try_send(());
                continue;
            }
            None => {}
        }
        let total = dropped.load(Ordering::Relaxed);
        if total > reported && last_report.is_none_or(|at| at.elapsed() >= report_interval) {
            let _ = sink.write_all(&notice(total - reported));
            reported = total;
            last_report = Some(Instant::now());
        }
    }
}

impl Write for &NonBlockingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.enqueue(buf)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for NonBlockingWriter {
    type Writer = &'a NonBlockingWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self
    }
}

static CONSOLE: OnceLock<NonBlockingWriter> = OnceLock::new();

/// Queue size from `DYN_LOGGING_CONSOLE_QUEUE_LINES`. 0 turns the writer
/// thread off: console lines are then written synchronously, as before.
pub(crate) fn console_queue_lines() -> usize {
    std::env::var(crate::config::environment_names::logging::DYN_LOGGING_CONSOLE_QUEUE_LINES)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(DEFAULT_CONSOLE_QUEUE_LINES)
}

/// The process-wide stderr writer used by the console log layer. `queue_lines`
/// and `notice` are used only by the first call, which starts the writer thread.
pub(crate) fn console<N>(queue_lines: usize, notice: N) -> &'static NonBlockingWriter
where
    N: Fn(u64) -> Vec<u8> + Send + 'static,
{
    CONSOLE.get_or_init(|| {
        // Checked once: what fd 2 refers to does not change after logging starts.
        let direct =
            is_pipe(libc::STDERR_FILENO).then(|| Box::new(write_stderr_if_ready) as DirectWrite);
        let writer = NonBlockingWriter::spawn_with_direct(
            io::stderr(),
            queue_lines.max(1),
            DROP_REPORT_INTERVAL,
            notice,
            direct,
        );
        // SAFETY: registers a plain `extern "C"` function with no captured state.
        unsafe {
            libc::atexit(flush_console_at_exit);
        }
        flush_console_on_panic();
        writer
    })
}

/// Console lines dropped so far because the stderr writer's queue was full.
pub fn console_dropped_lines() -> u64 {
    CONSOLE
        .get()
        .map_or(0, |writer| writer.inner.dropped.load(Ordering::Relaxed))
}

/// Console lines queued for the stderr writer thread and not yet written.
pub fn console_queue_depth() -> u64 {
    CONSOLE.get().map_or(0, NonBlockingWriter::queue_depth)
}

/// Waits for queued console lines to reach stderr.
pub(crate) fn flush_console(timeout: Duration) -> bool {
    CONSOLE.get().is_none_or(|writer| writer.flush(timeout))
}

extern "C" fn flush_console_at_exit() {
    flush_console(EXIT_FLUSH_TIMEOUT);
}

/// A panic is often followed by an exit that skips `atexit`: `panic = "abort"`,
/// a supervisor killing the process, or a crash while unwinding. Writing the
/// queued lines before the panic message keeps what led up to it in the log.
fn flush_console_on_panic() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // The writer thread cannot wait for itself.
        if std::thread::current().name() != Some(WRITER_THREAD_NAME) {
            flush_console(PANIC_FLUSH_TIMEOUT);
        }
        previous(info);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::mpsc::Receiver as StdReceiver;

    #[derive(Clone, Default)]
    struct SharedSink(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A sink that blocks every write until the test releases it, like a pipe
    /// whose reader has stopped.
    struct BlockedSink {
        release: StdReceiver<()>,
        out: SharedSink,
    }

    impl Write for BlockedSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let _ = self.release.recv();
            self.out.write(buf)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn write_line(writer: &NonBlockingWriter, line: &str) {
        let mut w: &NonBlockingWriter = writer;
        w.write_all(line.as_bytes()).unwrap();
    }

    #[test]
    fn queue_size_comes_from_the_environment() {
        let var = crate::config::environment_names::logging::DYN_LOGGING_CONSOLE_QUEUE_LINES;
        temp_env::with_var_unset(var, || {
            assert_eq!(console_queue_lines(), DEFAULT_CONSOLE_QUEUE_LINES)
        });
        temp_env::with_var(var, Some(" 0 "), || assert_eq!(console_queue_lines(), 0));
        temp_env::with_var(var, Some("1024"), || {
            assert_eq!(console_queue_lines(), 1024)
        });
        temp_env::with_var(var, Some("many"), || {
            assert_eq!(console_queue_lines(), DEFAULT_CONSOLE_QUEUE_LINES)
        });
    }

    #[test]
    fn lines_reach_the_sink_in_order() {
        let sink = SharedSink::default();
        let writer =
            NonBlockingWriter::spawn(sink.clone(), 1024, Duration::from_secs(60), |_| Vec::new());
        let expected: String = (0..500).map(|i| format!("line {i}\n")).collect();
        for i in 0..500 {
            write_line(&writer, &format!("line {i}\n"));
        }
        assert!(writer.flush(Duration::from_secs(5)));
        assert_eq!(
            String::from_utf8(sink.0.lock().unwrap().clone()).unwrap(),
            expected
        );
        assert_eq!(writer.dropped(), 0);
    }

    #[test]
    fn line_buffers_are_reused_and_long_ones_freed() {
        let sink = SharedSink::default();
        let writer =
            NonBlockingWriter::spawn(sink.clone(), 1024, Duration::from_secs(60), |_| Vec::new());
        write_line(&writer, "short\n");
        assert!(writer.flush(Duration::from_secs(5)));
        assert_eq!(writer.inner.pool.len(), 1);
        // The next line takes the pooled buffer, so the pool does not grow.
        write_line(&writer, "again\n");
        assert!(writer.flush(Duration::from_secs(5)));
        assert_eq!(writer.inner.pool.len(), 1);
        // A buffer grown past the cap for one long line is freed, not kept.
        let long = format!("{}\n", "x".repeat(MAX_POOLED_LINE_BYTES));
        write_line(&writer, &long);
        assert!(writer.flush(Duration::from_secs(5)));
        assert_eq!(writer.inner.pool.len(), 0);
        assert_eq!(
            String::from_utf8(sink.0.lock().unwrap().clone()).unwrap(),
            format!("short\nagain\n{long}")
        );
    }

    #[test]
    fn stalled_reader_does_not_block_writers_and_drops_are_counted() {
        let (release_tx, release_rx) = sync_channel::<()>(0);
        let out = SharedSink::default();
        let reports = Arc::new(AtomicU64::new(0));
        let reported = reports.clone();
        let capacity = 8;
        let writer = NonBlockingWriter::spawn(
            BlockedSink {
                release: release_rx,
                out: out.clone(),
            },
            capacity,
            Duration::from_millis(10),
            move |n| {
                reported.fetch_add(n, Ordering::Relaxed);
                format!("dropped {n}\n").into_bytes()
            },
        );

        let total = 1_000;
        let started = Instant::now();
        for i in 0..total {
            write_line(&writer, &format!("line {i}\n"));
        }
        // With a synchronous writer the first write would block forever.
        assert!(started.elapsed() < Duration::from_secs(2));
        // At most the queue plus the line the writer thread holds survive.
        assert!(writer.dropped() >= (total - capacity - 1) as u64);
        // Every line that was not dropped is still queued or held by the thread.
        let depth = writer.queue_depth();
        assert!(
            (capacity as u64..=capacity as u64 + 1).contains(&depth),
            "depth {depth}"
        );
        assert!(!writer.flush(Duration::from_millis(50)));

        std::thread::spawn(move || while release_tx.send(()).is_ok() {});
        assert!(writer.flush(Duration::from_secs(5)));
        assert_eq!(reports.load(Ordering::Relaxed), writer.dropped());
        assert_eq!(writer.queue_depth(), 0);

        // The notice reaches the sink even though the queue was full when lines
        // were being dropped.
        let written = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        let kept = written.lines().filter(|l| l.starts_with("line ")).count() as u64;
        assert_eq!(kept + writer.dropped(), total as u64);
        assert!(written.starts_with("line 0\n"));
        let noticed: u64 = written
            .lines()
            .filter_map(|l| l.strip_prefix("dropped "))
            .map(|n| n.parse::<u64>().unwrap())
            .sum();
        assert_eq!(noticed, writer.dropped());
    }

    #[test]
    fn idle_writer_takes_the_direct_path_and_a_busy_one_keeps_order() {
        let (release_tx, release_rx) = sync_channel::<()>(0);
        let out = SharedSink::default();
        let direct_lines = Arc::new(Mutex::new(Vec::new()));
        let recorded = direct_lines.clone();
        let writer = NonBlockingWriter::spawn_with_direct(
            BlockedSink {
                release: release_rx,
                out: out.clone(),
            },
            8,
            Duration::from_secs(60),
            |_| Vec::new(),
            Some(Box::new(move |buf: &[u8]| {
                if buf.starts_with(b"refused") {
                    return false;
                }
                recorded.lock().unwrap().extend_from_slice(buf);
                true
            })),
        );

        write_line(&writer, "first\n");
        // Refused, so it is queued, and the writer thread blocks writing it.
        write_line(&writer, "refused\n");
        // A line is queued or being written, so this one follows it through the queue.
        write_line(&writer, "after\n");
        assert_eq!(*direct_lines.lock().unwrap(), b"first\n");

        std::thread::spawn(move || while release_tx.send(()).is_ok() {});
        assert!(writer.flush(Duration::from_secs(5)));
        assert_eq!(*out.0.lock().unwrap(), b"refused\nafter\n");

        // Idle again: the next line takes the direct path.
        write_line(&writer, "idle\n");
        assert_eq!(*direct_lines.lock().unwrap(), b"first\nidle\n");
        assert_eq!(writer.dropped(), 0);
    }

    #[test]
    fn flush_reports_drops_the_interval_has_not_reported() {
        let out = SharedSink::default();
        let (tx, rx) = sync_channel(4);
        let pool = Arc::new(ArrayQueue::new(1));
        let written = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let drain_thread = {
            let (mut sink, pool, written, dropped) =
                (out.clone(), pool.clone(), written.clone(), dropped.clone());
            std::thread::spawn(move || {
                drain(
                    &mut sink,
                    rx,
                    &pool,
                    &written,
                    &dropped,
                    Duration::from_secs(3600),
                    |n| format!("dropped {n}\n").into_bytes(),
                )
            })
        };
        let flush = || {
            let (ack_tx, ack_rx) = sync_channel(1);
            tx.send(Message::Flush(ack_tx)).unwrap();
            ack_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        };

        dropped.store(3, Ordering::Relaxed);
        tx.send(Message::Line(b"line\n".to_vec())).unwrap();
        flush();
        // Within the report interval of the first notice.
        dropped.store(5, Ordering::Relaxed);
        flush();
        assert_eq!(
            String::from_utf8(out.0.lock().unwrap().clone()).unwrap(),
            "line\ndropped 3\ndropped 2\n"
        );

        drop(tx);
        drain_thread.join().unwrap();
    }

    #[test]
    fn direct_stderr_write_takes_only_lines_a_pipe_writes_whole() {
        // The check writes to the real stderr, so it runs in a child process whose
        // stderr this test reads.
        const CHILD_ENV: &str = "DYN_TEST_DIRECT_STDERR_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            assert!(write_stderr_if_ready(b"direct marker\n"));
            let long = vec![b'x'; DIRECT_WRITE_MAX_BYTES + 1];
            assert!(!write_stderr_if_ready(&long));
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::console_writer::tests::direct_stderr_write_takes_only_lines_a_pipe_writes_whole",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "child failed: {stderr}");
        assert!(stderr.contains("direct marker\n"), "{stderr}");
        assert!(!stderr.contains("xxxx"), "{stderr}");
    }

    #[test]
    fn pipes_are_told_apart_from_files_and_sockets() {
        use std::os::fd::AsRawFd;
        let (reader, writer) = io::pipe().unwrap();
        assert!(is_pipe(reader.as_raw_fd()));
        assert!(is_pipe(writer.as_raw_fd()));
        let file = tempfile::tempfile().unwrap();
        assert!(!is_pipe(file.as_raw_fd()));
        let (socket, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
        assert!(!is_pipe(socket.as_raw_fd()));
        assert!(!is_pipe(-1));
    }

    #[test]
    fn a_regular_file_stderr_is_written_by_the_writer_thread() {
        // poll() reports a regular file ready for writing even while a write to it
        // waits on a slow or stalled filesystem, so a logging thread must not write
        // one itself. The check needs the real stderr to be a regular file, so it
        // runs in a child process whose stderr is one.
        const CHILD_ENV: &str = "DYN_TEST_CONSOLE_REGULAR_FILE_CHILD";
        const MARKER: &str = "regular file marker";
        if std::env::var_os(CHILD_ENV).is_some() {
            let writer = console(1024, |_| Vec::new());
            write_line(writer, &format!("{MARKER}\n"));
            assert!(writer.flush(Duration::from_secs(5)));
            assert_eq!(
                writer.inner.written.load(Ordering::Relaxed),
                1,
                "the logging thread wrote the line to the regular file itself"
            );
            return;
        }
        let stderr = tempfile::NamedTempFile::new().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::console_writer::tests::a_regular_file_stderr_is_written_by_the_writer_thread",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, "1")
            .stdout(std::process::Stdio::null())
            .stderr(stderr.reopen().unwrap())
            .status()
            .unwrap();
        let written = std::fs::read_to_string(stderr.path()).unwrap();
        assert!(status.success(), "child failed: {written}");
        assert!(written.contains(MARKER), "{written}");
    }

    #[test]
    fn writes_fall_back_to_stderr_when_the_thread_is_gone() {
        // The fallback writes to the real stderr, so the check runs in a child
        // process whose stderr this test reads.
        const CHILD_ENV: &str = "DYN_TEST_CONSOLE_FALLBACK_CHILD";
        const MARKER: &str = "console fallback marker";
        if std::env::var_os(CHILD_ENV).is_some() {
            let writer =
                NonBlockingWriter::spawn(SharedSink::default(), 4, Duration::from_secs(60), |_| {
                    Vec::new()
                });
            let (tx, rx) = sync_channel(1);
            drop(rx);
            let orphan = NonBlockingWriter {
                inner: Arc::new(Inner {
                    tx,
                    pool: Arc::new(ArrayQueue::new(1)),
                    sent: Arc::new(AtomicU64::new(0)),
                    written: Arc::new(AtomicU64::new(0)),
                    dropped: writer.inner.dropped.clone(),
                    fork_generation: fork_generation(),
                    direct: None,
                }),
            };
            let mut w: &NonBlockingWriter = &orphan;
            assert!(w.write_all(format!("{MARKER}\n").as_bytes()).is_ok());
            assert_eq!(orphan.dropped(), 0);
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::console_writer::tests::writes_fall_back_to_stderr_when_the_thread_is_gone",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "child failed: {stderr}");
        assert!(
            stderr.contains(MARKER),
            "marker missing from stderr: {stderr}"
        );
    }

    #[test]
    fn queued_lines_are_written_before_a_panic_message() {
        // The child queues a line, panics, and exits without running exit
        // handlers, as a process killed right after a panic would.
        const CHILD_ENV: &str = "DYN_TEST_CONSOLE_PANIC_CHILD";
        const MARKER: &str = "queued before the panic";
        if std::env::var_os(CHILD_ENV).is_some() {
            let writer = console(1024, |_| Vec::new());
            // A process's first panic is slow enough that the writer thread
            // could write the line before it even without the panic flush.
            let _ = std::panic::catch_unwind(|| panic!("warm-up panic"));
            write_line(writer, &format!("{MARKER}\n"));
            let _ = std::panic::catch_unwind(|| panic!("test panic"));
            // SAFETY: ends the child at once, skipping `atexit` handlers.
            unsafe { libc::_exit(0) };
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::console_writer::tests::queued_lines_are_written_before_a_panic_message",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "child failed: {stderr}");
        let marker = stderr.find(MARKER);
        let panic = stderr.find("test panic");
        assert!(
            marker.is_some() && panic.is_some() && marker < panic,
            "queued line missing or after the panic message: {stderr}"
        );
    }

    #[test]
    fn a_forked_child_writes_directly_even_with_stderr_locked() {
        use std::io::{Read, Seek, SeekFrom};
        use std::os::fd::AsRawFd;

        let sink = SharedSink::default();
        let writer =
            NonBlockingWriter::spawn(sink.clone(), 4, Duration::from_secs(60), |_| Vec::new());
        let mut child_stderr = tempfile::tempfile().unwrap();

        // Fork while another thread holds the std stderr lock, as the writer
        // thread does while it writes a line.
        let (locked_tx, locked_rx) = sync_channel(0);
        let (release_tx, release_rx) = sync_channel::<()>(0);
        let holder = std::thread::spawn(move || {
            let _stderr = io::stderr().lock();
            locked_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        locked_rx.recv().unwrap();
        // SAFETY: the child calls only async-signal-safe functions, then `_exit`.
        let child = unsafe { libc::fork() };
        if child == 0 {
            let mut w: &NonBlockingWriter = &writer;
            let ok = unsafe { libc::dup2(child_stderr.as_raw_fd(), libc::STDERR_FILENO) } >= 0
                && writer.forked()
                && w.write_all(b"from the child\n").is_ok();
            unsafe { libc::_exit(if ok { 0 } else { 1 }) };
        }
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        assert!(child > 0, "fork failed: {}", io::Error::last_os_error());

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut status = 0;
        // SAFETY: waits for, and if it hangs kills, the child forked above.
        while unsafe { libc::waitpid(child, &mut status, libc::WNOHANG) } != child {
            if Instant::now() > deadline {
                unsafe {
                    libc::kill(child, libc::SIGKILL);
                    libc::waitpid(child, &mut status, 0);
                }
                panic!("the forked child hung writing a log line");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "child status {status}"
        );

        let mut written = String::new();
        child_stderr.seek(SeekFrom::Start(0)).unwrap();
        child_stderr.read_to_string(&mut written).unwrap();
        assert_eq!(written, "from the child\n");
        assert!(!writer.forked());
        assert!(writer.flush(Duration::from_secs(5)));
        assert!(sink.0.lock().unwrap().is_empty());
    }
}
