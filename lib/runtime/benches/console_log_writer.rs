// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Calling-thread cost of emitting one console log line, with the synchronous
//! writer (`DYN_LOGGING_CONSOLE_QUEUE_LINES=0`) and with the queued writer.
//!
//! The fast sink discards lines. The slow sink sleeps on every write, like a
//! stderr reader that has fallen behind: the synchronous writer waits for it on
//! every line, while the queued writer fills its queue and then drops lines.
//! Both writers format with tracing-subscriber's default formatter.
//!
//! The bench uses the system allocator. The Python bindings and the sidecars
//! use jemalloc, which is cheaper for the queued writer's line buffers: they are
//! allocated on the logging thread and freed on the writer thread.
//!
//! Run with: cargo bench -p dynamo-runtime --features testing --bench console_log_writer

use std::io::{self, Write};
use std::sync::Mutex;
use std::time::Duration;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, criterion_group, criterion_main};
use dynamo_runtime::logging::NonBlockingWriter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;

const QUEUE_LINES: usize = 65_536;
const SLOW_WRITE: Duration = Duration::from_micros(100);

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

fn queued<W: Write + Send + 'static>(sink: W) -> NonBlockingWriter {
    NonBlockingWriter::spawn(sink, QUEUE_LINES, Duration::from_secs(3600), |_| Vec::new())
}

fn bench_line<M>(group: &mut BenchmarkGroup<'_, WallTime>, name: &str, make_writer: M)
where
    M: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(make_writer),
    );
    tracing::subscriber::with_default(subscriber, || {
        let mut request_id = 0u64;
        group.bench_function(name, |b| {
            b.iter(|| {
                request_id += 1;
                tracing::info!(
                    request_id,
                    endpoint = "dynamo.backend.generate",
                    input_tokens = 1024,
                    output_tokens = 256,
                    "request completed"
                );
            })
        });
    });
}

fn bench_fast_sink(c: &mut Criterion) {
    let mut group = c.benchmark_group("console_log_fast_sink");
    bench_line(&mut group, "sync", Mutex::new(io::sink()));
    bench_line(&mut group, "queued", queued(io::sink()));
    group.finish();
}

fn bench_slow_sink(c: &mut Criterion) {
    let mut group = c.benchmark_group("console_log_slow_sink");
    bench_line(&mut group, "sync", Mutex::new(SlowSink));
    bench_line(&mut group, "queued", queued(SlowSink));
    group.finish();
}

criterion_group!(benches, bench_fast_sink, bench_slow_sink);
criterion_main!(benches);
