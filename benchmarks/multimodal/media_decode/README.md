# Media Decode Benchmarks

Reproducible entry points for benchmarking frontend media decoding. The Rust
Criterion implementations remain with their owning crates; these scripts set
the comparison environment and invoke the relevant benchmark target.

## Image

`run_image.sh` measures the frontend's JPEG decoder, libjpeg-turbo. It runs:

- A synthetic 2400x1080 RGB JPEG latency benchmark.
- A 3840x2160 RGB JPEG sweep with 100 images at C1, C8, and C32.

The decoder is compiled into the benchmark, so no `libturbojpeg` package is
needed. On x86-64, a build host without `nasm` or `yasm` builds libjpeg-turbo
without its SIMD code, which decodes more slowly. Run from any directory:

```bash
./benchmarks/multimodal/media_decode/run_image.sh
```

Criterion arguments can be passed through to select a benchmark or save a
baseline:

```bash
./benchmarks/multimodal/media_decode/run_image.sh \
  image_decode_jpeg_3840x2160_batch_100

./benchmarks/multimodal/media_decode/run_image.sh --save-baseline before
```

Results are written under `target/criterion/`.

The implementation is in
[`lib/frontend/preprocessor/benches/image_decode.rs`](../../../lib/frontend/preprocessor/benches/image_decode.rs).
The 4K sweep remains opt-in at the Cargo benchmark level, so
`cargo test --all-targets` does not execute it in CI.
