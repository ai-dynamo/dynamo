<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Duru calibration

This package measures isolated prefill and decode work for Duru. It records raw observations,
uses the median of repeated measurements, and rejects malformed data or mismatched
runtime contracts. The measurement command includes an adapter for vLLM.

## Point selection

Prefill cost is indexed by new tokens `P` and already cached tokens `D`. Supply the
resolved CUDA graph capture sizes from the engine that will serve requests. If its
mode supports prefill/mixed graphs, the planner samples `c-1`, `c`, and `c+1` around
each capture size `c` within the prefill budget, including the transition beyond
the largest captured size. Sparse geometric points cover the remaining range.
Prefix depths are sparse and aligned to the actual cache block alignment.

A capture size is not automatically a prefill boundary. Leave `--prefill-graphs`
off for eager or decode-only graph modes. Backend support and the resolved graph
mode determine which capture sizes are usable; the CLI does not discover these
from an unconfigured engine. Do not infer boundaries from a maximum graph size
alone or reuse another model's graph sizes.

Decode cost is indexed by context length `K`. A normal solo decode step schedules
one new token regardless of `K`, so graph capture sizes are not decode-context
boundaries. Decode contexts use a separate sparse grid.

For example, **only if these are your engine's resolved settings**:

```bash
PYTHONPATH=components/src python3 -m dynamo.duru.calibration plan \
  --cap 131072 --alignment 64 --max-prefill 8192 \
  --prefill-graphs --capture-sizes 1 2 4 8 16 32 64 128 256 512 \
  --out /path/to/run/plan.json
```

The command prints the point count before any measurement. `--prefix-points`,
`--decode-points`, `--repeats`, and `--warmups` control measurement cost. Defaults
are 10 measured repetitions and 3 warmups per point. Every request must actually
execute the planned prefill shape; backend chunk alignment can require adjusting
the plan. A shape mismatch is an error, not a measurement of a different point.

## Measure with vLLM

Run `measure` on a GPU with the Dynamo bindings and vLLM installed. By default
it starts one isolated vLLM replica, submits the probes from the plan, and
flushes the worker journal after each request. It enables Duru observations
with fairness scoring disabled. Rust uses the recorded engine timings to build
the table.

Put the vLLM `EngineArgs` for the replica in the contract’s `engine_args` object.
Use the same model revision, precision, parallel layout, cache settings and
graph mode as serving. Record hardware and runtime versions in the contract so
tables from different environments remain distinguishable. For a small eager-mode
example, save this as `contract.json`:

```json
{
  "timing_metric": "engine_service_time_v1",
  "engine_args": {
    "model": "Qwen/Qwen3-0.6B",
    "dtype": "bfloat16",
    "max_model_len": 256,
    "max_num_batched_tokens": 128,
    "max_num_seqs": 4,
    "block_size": 64,
    "enable_prefix_caching": true,
    "enable_chunked_prefill": true,
    "async_scheduling": true,
    "enforce_eager": true
  }
}
```

Generate a matching plan and measure it:

```bash
python3 -m dynamo.duru.calibration plan \
  --cap 256 --alignment 64 --max-prefill 128 --prefix-points 2 --decode-points 2 \
  --out plan.json
python3 -m dynamo.duru.calibration measure \
  --plan plan.json --contract contract.json --out calibration
```

The contract must include `timing_metric: "engine_service_time_v1"` and the actual
model/runtime/hardware settings. Each completed point is checkpointed. Resume
with `--resume`; the plan, vocabulary and contract must match. Raw samples are
retained. The output is `calibration.json`.
Existing calibration artifacts remain loadable. Resuming a checkpoint requires
the same prompt-sampling method as well as the saved plan, vocabulary, and runtime
contract. Changing these requires a new measurement directory.

## Using a custom worker

To connect an existing isolated vLLM worker, start it with `DURU_ENABLE_SCORING=0`
and `DURU_ACCOUNTING_TRANSPORT=journal`. Pass `--adapter module:factory` to `measure`.
The CLI calls `factory(contract)` and enters the returned context manager.
The adapter supplies:

- `submit(prompt_ids, output_count, request_id, cache_salt)`, returning
  `output_tokens` and `cached_tokens`. Set
  `sampling_params.extra_args["duru_request_id"]` on vLLM requests.
- `drain()`, which flushes accepted steps to the JSONL worker journal, and
  `reset()`, which clears the idle worker’s prefix cache.
- `ledger`, the journal path, and `vocab_size`, the size of the model vocabulary.

Prefill timing runs from scheduling to accepted output. Decode timing excludes
the first output after warmup and the final event, counts overlapping async
intervals once, and excludes idle gaps.

## Runtime use

In the live-score config, set `calibration` to the resulting JSON and
`runtime_contract` to the serving worker's actual contract object. The loader
checks equality with the calibration contract and the table shape.

The Rust predictor interpolates within graph regimes. Outside the measured range they use
edge-slope extrapolation. Invalid extrapolation falls back to calibrated boundary
costs; decode below the first point scales that cost toward the origin. If the
result is still nonpositive or nonfinite, its score remains unavailable.
