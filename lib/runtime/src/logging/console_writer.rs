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
//! drained by a dedicated thread. When the queue is full the line is dropped and
//! counted. The writer thread reports the count by writing a notice straight to
//! stderr, since a notice sent through the full queue would be dropped too.
//! Lines still queued at process exit are flushed with a timeout.

use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use tracing_subscriber::fmt::MakeWriter;

/// Lines held while the stderr reader is behind; tens of MiB at typical line sizes.
const DEFAULT_CONSOLE_QUEUE_LINES: usize = 65_536;
const DROP_REPORT_INTERVAL: Duration = Duration::from_secs(10);
const EXIT_FLUSH_TIMEOUT: Duration = Duration::from_secs(2);

enum Message {
    Line(Vec<u8>),
    Flush(SyncSender<()>),
}

struct Inner {
    tx: SyncSender<Message>,
    dropped: Arc<AtomicU64>,
    // The writer thread does not survive fork(); a forked child writes directly.
    owner_pid: u32,
}

#[derive(Clone)]
pub(crate) struct NonBlockingWriter {
    inner: Arc<Inner>,
}

impl NonBlockingWriter {
    /// Starts the writer thread. When lines have been dropped, `notice` formats
    /// a line reporting how many since the previous notice, and the writer
    /// thread writes it to `sink` directly: at the first drop it sees, then at
    /// most once per `report_interval`.
    fn spawn<W, N>(mut sink: W, capacity: usize, report_interval: Duration, notice: N) -> Self
    where
        W: Write + Send + 'static,
        N: Fn(u64) -> Vec<u8> + Send + 'static,
    {
        let (tx, rx) = sync_channel(capacity);
        let dropped = Arc::new(AtomicU64::new(0));
        let thread_dropped = dropped.clone();
        // If the thread cannot start, `rx` is dropped and every write falls back
        // to a direct write.
        let _ = std::thread::Builder::new()
            .name("dynamo-console-log".to_string())
            .spawn(move || drain(&mut sink, rx, &thread_dropped, report_interval, notice));
        Self {
            inner: Arc::new(Inner {
                tx,
                dropped,
                owner_pid: std::process::id(),
            }),
        }
    }

    fn enqueue(&self, buf: &[u8]) -> io::Result<()> {
        if std::process::id() != self.inner.owner_pid {
            return io::stderr().write_all(buf);
        }
        match self.inner.tx.try_send(Message::Line(buf.to_vec())) {
            Ok(()) => Ok(()),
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
        if std::process::id() != self.inner.owner_pid {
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

    #[cfg(test)]
    fn dropped(&self) -> u64 {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

fn drain<W: Write, N: Fn(u64) -> Vec<u8>>(
    sink: &mut W,
    rx: Receiver<Message>,
    dropped: &AtomicU64,
    report_interval: Duration,
    notice: N,
) {
    let mut reported = 0;
    let mut last_report: Option<Instant> = None;
    loop {
        match rx.recv_timeout(report_interval) {
            // Nothing useful can be done if stderr itself fails.
            Ok(Message::Line(line)) => {
                let _ = sink.write_all(&line);
            }
            Ok(Message::Flush(ack)) => {
                let _ = sink.flush();
                let _ = ack.try_send(());
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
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
        let writer = NonBlockingWriter::spawn(
            io::stderr(),
            queue_lines.max(1),
            DROP_REPORT_INTERVAL,
            notice,
        );
        // SAFETY: registers a plain `extern "C"` function with no captured state.
        unsafe {
            libc::atexit(flush_console_at_exit);
        }
        writer
    })
}

/// Console lines dropped so far because the stderr writer's queue was full.
pub fn console_dropped_lines() -> u64 {
    CONSOLE
        .get()
        .map_or(0, |writer| writer.inner.dropped.load(Ordering::Relaxed))
}

/// Waits for queued console lines to reach stderr.
pub(crate) fn flush_console(timeout: Duration) -> bool {
    CONSOLE.get().is_none_or(|writer| writer.flush(timeout))
}

extern "C" fn flush_console_at_exit() {
    flush_console(EXIT_FLUSH_TIMEOUT);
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
        assert!(!writer.flush(Duration::from_millis(50)));

        // Let the reader catch up.
        std::thread::spawn(move || while release_tx.send(()).is_ok() {});
        assert!(writer.flush(Duration::from_secs(5)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while reports.load(Ordering::Relaxed) < writer.dropped() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(reports.load(Ordering::Relaxed), writer.dropped());
        assert!(writer.flush(Duration::from_secs(5)));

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
    fn writes_fall_back_to_stderr_when_the_thread_is_gone() {
        let writer =
            NonBlockingWriter::spawn(SharedSink::default(), 4, Duration::from_secs(60), |_| {
                Vec::new()
            });
        let (tx, rx) = sync_channel(1);
        drop(rx);
        let orphan = NonBlockingWriter {
            inner: Arc::new(Inner {
                tx,
                dropped: writer.inner.dropped.clone(),
                owner_pid: std::process::id(),
            }),
        };
        let mut w: &NonBlockingWriter = &orphan;
        assert!(w.write_all(b"").is_ok());
        assert_eq!(orphan.dropped(), 0);
    }
}
