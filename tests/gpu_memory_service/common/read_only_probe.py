# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One vLLM engine for test_read_only_support: load through GMS, generate, report.

Runs as a subprocess so that each engine owns its CUDA context. Generates the
probe prompts one at a time from an empty prefix cache, greedy, and writes the
token ids and top-5 logprobs as JSON. A writer then signals on --ready-fd and
holds the published weights until its stdin closes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from vllm import LLM, SamplingParams

# One short prompt, one code prompt, one ~1.5k-token prompt: a long prefill
# moves the logprobs when MoE routing is slightly off, a short one may not.
_ITEMS = " ".join(
    f"Item {i}: the warehouse in city {i % 17} shipped {i * 37 % 101} crates of "
    f"{('apples', 'bolts', 'cables', 'dyes', 'eggs')[i % 5]} on day {i % 28 + 1}."
    for i in range(60)
)
PROMPTS = (
    ("short", "The capital of France is"),
    ("code", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'),
    ("long", _ITEMS + "\n\nHow many crates did the record numbered Item 42 ship?"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("default", "load_diff"), required=True)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--engine-args", default="{}", help="JSON")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ready-fd", type=int, default=None)
    args = parser.parse_args()

    loader_config = {}
    if args.mode == "load_diff":
        loader_config["gms_reconstruction_mode"] = "load_diff"
    if args.read_only:
        loader_config["gms_read_only"] = True
    engine_args = dict(
        model=args.model,
        load_format="gms",
        worker_cls="gpu_memory_service.integrations.vllm.worker.GMSWorker",
        model_loader_extra_config=loader_config,
        gpu_memory_utilization=0.3,
        max_model_len=2048,
        max_num_seqs=8,
        seed=0,
    )
    engine_args.update(json.loads(args.engine_args))
    llm = LLM(**engine_args)

    results = []
    for name, prompt in PROMPTS:
        llm.reset_prefix_cache()
        params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)
        output = llm.generate([prompt], [params], use_tqdm=False)[0].outputs[0]
        results.append(
            {
                "name": name,
                "token_ids": list(output.token_ids),
                "logprobs": [
                    sorted([token, entry.logprob] for token, entry in step.items())
                    for step in output.logprobs
                ],
            }
        )
    with open(args.out, "w") as f:
        json.dump(results, f)

    if args.ready_fd is not None:
        os.write(args.ready_fd, b"ready\n")
        os.close(args.ready_fd)
        sys.stdin.read()  # hold the weights until the test closes stdin
    # The engine core is a child process: stop it explicitly, or it outlives
    # this one and keeps its GPU memory. Then skip the rest of vLLM's teardown.
    llm.llm_engine.engine_core.shutdown()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
