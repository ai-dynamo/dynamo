# Preprocessor Benchmarks

## request_trace_finish_metadata

Measures request finish metadata overhead with tracing disabled/enabled, plus
tool-call metadata recording across increasing numbers of calls.

```bash
cargo bench --bench request_trace_finish_metadata -p dynamo-preprocessor --features request-trace-bench
```

This command builds with the root workspace's release profile (thin LTO, one codegen unit), which inlines across crates. The Python wheel (`lib/bindings/python`) builds without LTO, so a helper that the preprocessor calls in `dynamo-telemetry` is a real call there unless it is `#[inline]`. To measure what the wheel pays, build the bench with the wheel's profile:

```bash
cargo bench --bench request_trace_finish_metadata -p dynamo-preprocessor --features request-trace-bench \
  --config 'profile.bench.lto=false' --config 'profile.bench.codegen-units=16'
```

## tokenizer_simple

Uses Criterion with local test data. Runs automatically via `cargo bench`.

```bash
cargo bench --bench tokenizer_simple -p dynamo-preprocessor
```

## tokenizer_dataset

Downloads a real dataset from HuggingFace Hub (LongBench-v2, ~500 samples) and
measures encode throughput, comparing `HuggingFaceTokenizer` against `FastTokenizer`.

This benchmark is **opt-in**: it exits immediately unless `RUN_BENCH=1` is set.
This prevents it from running during `cargo test --all-targets` in CI, since it
takes several minutes to complete.

### Basic run (default: Qwen/Qwen3-0.6B, LongBench-v2, 503 samples)

```bash
RUN_BENCH=1 cargo bench --bench tokenizer_dataset -p dynamo-preprocessor
```

### Override tokenizer

```bash
RUN_BENCH=1 TOKENIZER_PATH=deepseek-ai/DeepSeek-V3 \
  cargo bench --bench tokenizer_dataset -p dynamo-preprocessor
```

Use a local `tokenizer.json` file:

```bash
RUN_BENCH=1 TOKENIZER_PATH=/path/to/tokenizer.json \
  cargo bench --bench tokenizer_dataset -p dynamo-preprocessor
```

### Override dataset and sample count

```bash
RUN_BENCH=1 DATASET=RyokoAI/ShareGPT52K MAX_SAMPLES=50 \
  cargo bench --bench tokenizer_dataset -p dynamo-preprocessor
```

### Batched mode

```bash
RUN_BENCH=1 BATCH_SIZE=64 cargo bench --bench tokenizer_dataset -p dynamo-preprocessor
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `RUN_BENCH` | unset | Must be set to any value to run the benchmark |
| `TOKENIZER_PATH` | `Qwen/Qwen3-0.6B` | HuggingFace model name or local path to `tokenizer.json` |
| `DATASET` | `zai-org/LongBench-v2` | HuggingFace dataset name (`zai-org/LongBench-v2` or `RyokoAI/ShareGPT52K`) |
| `MAX_SAMPLES` | `503` | Maximum number of samples to process |
| `BATCH_SIZE` | unset | If set, runs batched mode instead of sequential |

## image_decode

Compares Rust `image::ImageReader` with the default libjpeg-turbo path for JPEG
decoding. The benchmark measures a synthetic 2400x1080 RGB JPEG:

```bash
cargo bench --bench image_decode -p dynamo-preprocessor
```

For the reproducible 3840x2160, 100-image concurrency sweep at C1, C8, and C32,
use the [media decode benchmark runner](../../../../benchmarks/multimodal/media_decode/README.md).
The sweep is opt-in so `cargo test --all-targets` does not execute the workload
in CI.

## video_decode

Measures the `video-rs` decoder. The default benchmark uses the checked-in
320x240 H.264 fixture and samples 30 of its 100 frames:

```bash
cargo bench -p dynamo-preprocessor --features media-ffmpeg --bench video_decode -- \
  video_decode_h264_320x240_100_to_30
```

The C1, C8, and C32 sweep is opt-in so `cargo test --all-targets` executes only
the small benchmark. Generate or provide a larger input, then run:

```bash
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i testsrc2=size=1280x720:rate=24:duration=10 \
  -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -g 48 -an \
  /tmp/dynamo-video-720p24-10s.mp4

RUN_VIDEO_DECODE_SWEEP=1 \
VIDEO_DECODE_BENCH_INPUT=/tmp/dynamo-video-720p24-10s.mp4 \
VIDEO_DECODE_BENCH_NUM_FRAMES=30 \
  cargo bench -p dynamo-preprocessor --features media-ffmpeg --bench video_decode -- \
    video_decode_concurrent
```

Each concurrent iteration decodes one video per worker. Override
`VIDEO_DECODE_BENCH_NUM_FRAMES` to change the number of uniformly sampled output
frames. If `VIDEO_DECODE_BENCH_INPUT` is unset, the sweep uses the small
checked-in fixture.
