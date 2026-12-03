# lib/jsonl-gz

`dynamo-jsonl-gz` is the rotating gzip JSONL file writer (`JsonlGzipWriter`) that the request trace in `dynamo-telemetry` and the forward-pass metrics trace in `dynamo-fpm` write through.

## Rules

- **Stay a leaf.** The crate depends on no other Dynamo crate, so a light crate such as `dynamo-fpm` can write trace files without linking `dynamo-telemetry`. Record types and sink configuration belong with the caller.
- **Segment names and gzip framing are read by offline tools** (`benchmarks/request_trace`, `lib/data-gen`, planner retune). Each flush appends one gzip member, and segments are numbered by `segment_path`; keep both.
- **Keep file I/O off the caller's task.** `send` hands the record to a channel; the writer task does the compression and the blocking writes.

## Test

```bash
cargo test -p dynamo-jsonl-gz
```
