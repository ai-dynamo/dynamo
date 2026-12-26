// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost to the logging thread of emitting one console log line, before and
//! after the console writer queue:
//!
//! - `before_sync`: the synchronous writer, which is what `main` does and what
//!   `DYN_LOGGING_CONSOLE_QUEUE_LINES=0` restores. The logging thread waits for
//!   the sink.
//! - `after_queued`: the queued writer. The logging thread hands the line to a
//!   bounded queue, and drops it when the queue is full.
//!
//! The fast sink discards lines. The pipe sink is the write end of an OS pipe
//! whose reader keeps up, so `before_sync` pays one `write(2)` per line, as
//! stderr does when nothing is behind. The slow sink sleeps on every write, like
//! a stderr reader that has fallen behind. The pausing sink takes writes
//! instantly but stalls after every 64 KiB, like a pipe that fills while its
//! reader is busy. The threads group logs from several threads at once, as Tokio
//! workers do, and reports wall time per line across all of them.
//!
//! Before it is measured, each queued writer is sent twice its queue size in
//! lines. The slow and pausing sinks are therefore measured with a full queue,
//! which is the steady state while the reader is behind: new lines are dropped.
//!
//! Both writers format with tracing-subscriber's default formatter. The bench
//! uses the system allocator. The queued writer reuses its line buffers, so in
//! steady state it allocates nothing per line under either allocator.
//!
//! Run with: cargo bench -p dynamo-runtime --features testing --bench console_log_writer

use std::io::{self, Read, Write};
use std::sync::{Barrier, Mutex};
use std::time::{Duration, Instant};

use criterion::{Bencher, Criterion, Throughput, criterion_group, criterion_main};
use dynamo_runtime::logging::NonBlockingWriter;
use tracing::Dispatch;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;

const QUEUE_LINES: usize = 65_536;
const SLOW_WRITE: Duration = Duration::from_micros(100);
const PAUSE_EVERY_BYTES: usize = 64 * 1024;
const PAUSE: Duration = Duration::from_millis(5);
const THREADS: u64 = 8;

struct SlowSink;

impl Write for SlowSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        std::thread::sleep(SLOW_WRITE);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Write end of a pipe with a reader thread that drains it as fast as it can.
fn pipe_sink() -> io::PipeWriter {
    let (mut reader, writer) = io::pipe().expect("pipe");
    std::thread::spawn(move || {
        let mut buf = vec![0; 1 << 16];
        while matches!(reader.read(&mut buf), Ok(n) if n > 0) {}
    });
    writer
}

#[derive(Default)]
struct PausingSink {
    since_pause: usize,
}

impl Write for PausingSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.since_pause += buf.len();
        if self.since_pause >= PAUSE_EVERY_BYTES {
            self.since_pause = 0;
            std::thread::sleep(PAUSE);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn log_line(request_id: u64) {
    tracing::info!(
        request_id,
        endpoint = "dynamo.backend.generate",
        input_tokens = 1024,
        output_tokens = 256,
        "request completed"
    );
}

fn dispatch<M>(make_writer: M) -> Dispatch
where
    M: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    Dispatch::new(
        tracing_subscriber::registry().with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_writer(make_writer),
        ),
    )
}

fn before_sync<W: Write + Send + 'static>(sink: W) -> Dispatch {
    dispatch(Mutex::new(sink))
}

fn after_queued<W: Write + Send + 'static>(sink: W) -> Dispatch {
    let writer =
        NonBlockingWriter::spawn(sink, QUEUE_LINES, Duration::from_secs(3600), |_| Vec::new());
    let dispatch = dispatch(writer);
    tracing::dispatcher::with_default(&dispatch, || {
        for request_id in 0..2 * QUEUE_LINES as u64 {
            log_line(request_id);
        }
    });
    dispatch
}

fn one_thread(b: &mut Bencher, dispatch: &Dispatch) {
    tracing::dispatcher::with_default(dispatch, || {
        let mut request_id = 0;
        b.iter(|| {
            request_id += 1;
            log_line(request_id);
        });
    });
}

fn many_threads(b: &mut Bencher, dispatch: &Dispatch) {
    b.iter_custom(|lines| {
        let start = Barrier::new(THREADS as usize + 1);
        std::thread::scope(|s| {
            let threads: Vec<_> = (0..THREADS)
                .map(|t| {
                    let share = lines / THREADS + u64::from(t < lines % THREADS);
                    let start = &start;
                    s.spawn(move || {
                        tracing::dispatcher::with_default(dispatch, || {
                            start.wait();
                            for request_id in 0..share {
                                log_line(request_id);
                            }
                        })
                    })
                })
                .collect();
            start.wait();
            let began = Instant::now();
            for thread in threads {
                thread.join().unwrap();
            }
            began.elapsed()
        })
    });
}

fn compare<W, S>(c: &mut Criterion, group: &str, new_sink: S, run: fn(&mut Bencher, &Dispatch))
where
    W: Write + Send + 'static,
    S: Fn() -> W,
{
    let mut group = c.benchmark_group(group);
    group.throughput(Throughput::Elements(1));
    let before = before_sync(new_sink());
    group.bench_function("before_sync", |b| run(b, &before));
    let after = after_queued(new_sink());
    group.bench_function("after_queued", |b| run(b, &after));
    group.finish();
}

fn bench_console_log(c: &mut Criterion) {
    compare(c, "console_log_fast_sink", io::sink, one_thread);
    compare(c, "console_log_pipe_sink", pipe_sink, one_thread);
    compare(
        c,
        "console_log_pausing_sink",
        PausingSink::default,
        one_thread,
    );
    compare(
        c,
        &format!("console_log_{THREADS}_threads_pausing_sink"),
        PausingSink::default,
        many_threads,
    );
    // Last, because its queued writer takes a while to drain after the bench.
    compare(c, "console_log_slow_sink", || SlowSink, one_thread);
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = bench_console_log
}
criterion_main!(benches);
