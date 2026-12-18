# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start one isolated four-frontend deployment, verify discovery, record, stop."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Thinking-2507/snapshots/144afc2f379b542fdd4e85a1fcd5e1f79112d95d"
)


def get(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return response.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("base", "redis"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--hop", type=int, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--port", type=int, default=18101)
    parser.add_argument(
        "--capacity", type=int, default=32768, help="KV blocks per worker"
    )
    parser.add_argument(
        "--budget", type=float, default=0.9, help="Fraction available to book"
    )
    parser.add_argument("--speedup", type=float, default=5)
    parser.add_argument("--timing", choices=["ais", "polynomial"], default="ais")
    parser.add_argument("--shard-by-fe", action="store_true")
    parser.add_argument("--rate", type=float, default=64)
    parser.add_argument("--lead-in-rate", type=float)
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--lead-in", type=int, default=60)
    parser.add_argument("--grace", type=int, default=245)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:16379")
    parser.add_argument(
        "--driver-python", type=Path, default=ROOT / ".hack/driver-venv/bin/python"
    )
    parser.add_argument("--trace", type=Path)
    parser.add_argument(
        "--etcd", help="Local etcd endpoint for running both arms in parallel"
    )
    args = parser.parse_args()
    args.blocks = int(args.capacity * args.budget)
    if not (4000 <= args.blocks <= args.capacity) or args.speedup <= 0:
        parser.error(
            "Use a positive speedup and a budget of at least 4,000 blocks within capacity"
        )
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ns = "act1-" + uuid.uuid4().hex[:10]
    (out / "discovery").mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("DYN_")}
    env.update(
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
        DYN_FILE_KV=str(out / "discovery"),
        DYN_NAMESPACE=ns,
        DYN_DISCOVERY_BACKEND="etcd" if args.etcd else "file",
        DYN_REQUEST_PLANE="tcp",
        DYN_RESPONSE_PLANE="tcp",
        DYN_EVENT_PLANE="zmq",
        DYN_TCP_RPC_HOST="127.0.0.1",
        DYN_TCP_RESPONSE_STREAM_HOST="127.0.0.1",
        DYN_EVENT_PLANE_HOST="127.0.0.1",
        DYN_LOG="warn,dynamo_scheduler::redis_admission=info",
        DYN_RUNTIME_NUM_WORKER_THREADS="4",
        DYN_COMPUTE_THREADS="0",
        DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS="0",
        RAYON_NUM_THREADS="2",
    )
    if args.etcd:
        env["ETCD_ENDPOINTS"] = args.etcd
    conf = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "redis_url"
    }
    (out / "config.json").write_text(
        json.dumps(
            dict(
                conf,
                namespace=ns,
                admission="projected-active-blocks",
                max_age_refresh_s=0,
            ),
            indent=2,
        )
    )
    engine = {
        "backend": "vllm",
        "worker_type": "aggregated",
        "block_size": 64,
        "num_gpu_blocks": args.capacity,
        "max_model_len": 262144,
        "max_num_batched_tokens": 32768,
        "max_num_seqs": 256,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "speedup_ratio": args.speedup,
        "decode_speedup_ratio": 1.0,
    }
    if args.timing == "ais":
        from hardware import configure_ais

        evidence = configure_ais(engine, args.model_path)
        (out / "hardware.json").write_text(json.dumps(evidence, indent=2))
    (out / "mocker.json").write_text(
        json.dumps(
            {"engine": engine, "dynamo": {"enable_local_indexer": True}}, indent=2
        )
    )
    (out / "policy.yaml").write_text(
        f"""worker_selection:
  aggregated: dynamo-two-tier-cost-fn
policy_classes:
  - name: default
    quantum: 1
    queue_policy: fcfs
    decode_busy_threshold_frac: {args.blocks / args.capacity}
"""
    )
    urls = [f"http://127.0.0.1:{args.port + i}" for i in range(4)]
    procs = {}

    def launch(name, cmd, **extra):
        with (out / f"{name}.log").open("wb") as log:
            procs[name] = subprocess.Popen(
                cmd, env=env | extra, stdout=log, stderr=subprocess.STDOUT
            )
        print(name, procs[name].pid, flush=True)

    def healthy():
        for name, p in procs.items():
            if p.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with {p.returncode}. See {out / name}.log"
                )

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        launch(
            "mocker",
            [
                sys.executable,
                "-m",
                "dynamo.mocker",
                "--model-path",
                args.model_path,
                "--model-name",
                "demo",
                "--num-workers",
                str(args.workers),
                "--extra-engine-args",
                out / "mocker.json",
            ],
            DYN_RUNTIME_NUM_WORKER_THREADS="6",
            DYN_DEMO_WORKER_TRACE=str(out / "worker.jsonl"),
        )
        for i in range(4):
            overrides = dict(
                DYN_DEMO_FE=str(i),
                DYN_DEMO_HOP_MS=str(args.hop),
                DYN_DEMO_TRACE=str(out / f"fe{i}.jsonl"),
                DYN_REQUEST_TRACE_RECORDS="request_end",
                DYN_REQUEST_TRACE="1",
                DYN_REQUEST_TRACE_SINKS="file",
                DYN_REQUEST_TRACE_FILE_FORMAT="jsonl",
                DYN_REQUEST_TRACE_FILE_PATH=str(out / f"trace{i}.jsonl"),
            )
            if args.arm == "redis":
                overrides.update(
                    DYN_ROUTER_REDIS_URL=args.redis_url,
                    DYN_ROUTER_REDIS_NAMESPACE=ns,
                    DYN_ROUTER_REDIS_BLOCKS=str(args.blocks),
                )
            else:
                # Stock checks held KV only. Apply the same prospective cap to
                # eligible ranks in each local queue as in the global queue.
                overrides["DYN_DEMO_PROJECTED_BLOCKS"] = str(args.blocks)
            launch(
                f"fe{i}",
                [
                    sys.executable,
                    "-m",
                    "dynamo.frontend",
                    "--http-host",
                    "127.0.0.1",
                    "--http-port",
                    str(args.port + i),
                    "--router-mode",
                    "kv",
                    "--router-policy-config",
                    out / "policy.yaml",
                    "--router-min-initial-workers",
                    str(args.workers),
                    "--migration-limit",
                    "0",
                    "--router-replica-sync"
                    if args.arm == "base"
                    else "--no-router-replica-sync",
                ],
                **overrides,
            )
        for i, url in enumerate(urls):
            until = time.monotonic() + 120
            while True:
                healthy()
                try:
                    if "demo" in get(url + "/v1/models"):
                        get(url + "/v1/models/demo/ready")
                        break
                except OSError:
                    pass
                if time.monotonic() > until:
                    raise TimeoutError(f"Not ready: {url}")
                time.sleep(0.5)
            print("Ready", url, flush=True)
        time.sleep(2)
        for i, url in enumerate(urls):
            metrics = get(url + "/metrics")
            (out / f"start{i}.prom").write_text(metrics)
            registered = [
                line
                for line in metrics.splitlines()
                if line.startswith("dynamo_frontend_router_workers{")
                and 'state="available"' in line
            ]
            if not registered or int(registered[0].split()[-1]) != args.workers:
                raise RuntimeError(f"{url}: incomplete registration: {registered}")
            body = {
                "model": "demo",
                "prompt": [100 + i] * 128,
                "max_tokens": 256,
                "nvext": {"extra_fields": ["worker_id"]},
            }
            req = urllib.request.Request(
                url + "/v1/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with ThreadPoolExecutor(1) as pool:
                response = pool.submit(get, req)
                if args.arm == "base":
                    # A fresh frontend must see peer requests before this is a valid baseline.
                    pending = set(urls)
                    while pending and not response.done():
                        time.sleep(0.04)
                        for peer in list(pending):
                            if any(
                                row.startswith(
                                    "dynamo_frontend_worker_active_requests{"
                                )
                                and row.endswith(" 1")
                                for row in get(peer + "/metrics").splitlines()
                            ):
                                pending.remove(peer)
                    if pending:
                        raise RuntimeError(
                            f"Missing replicated canary from FE{i} on {pending}"
                        )
                print("Canary", i, json.loads(response.result())["id"], flush=True)
            time.sleep(0.15)
        time.sleep(1)
        if not any(out.glob("fe*.jsonl")):
            raise RuntimeError(
                "The bindings must be built with --features redis-admission"
            )
        if args.arm == "redis" and not any(
            '"event":"visible"' in f.read_text() for f in out.glob("fe*.jsonl")
        ):
            raise RuntimeError("Missing Redis commits in canary trace")
        cmd = [
            args.driver_python,
            HERE / "drive.py",
            "--urls",
            ",".join(urls),
            "--rate",
            str(args.rate),
            "--duration",
            str(args.duration),
            "--lead-in",
            str(args.lead_in),
            "--grace",
            str(args.grace),
            "--out",
            out,
            "--model",
            "demo",
        ]
        if not (out / "worker.jsonl").is_file():
            raise RuntimeError("Missing native worker occupancy samples")
        if args.lead_in_rate is not None:
            cmd.extend(["--lead-in-rate", str(args.lead_in_rate)])
        if args.shard_by_fe:
            cmd.append("--shard-by-fe")
        if args.trace:
            cmd.extend(["--trace", args.trace])
        launch("client", cmd)
        while procs["client"].poll() is None:
            time.sleep(1)
            if any(p.poll() is not None for k, p in procs.items() if k != "client"):
                healthy()
        if procs["client"].returncode:
            healthy()
        time.sleep(2)
        for i, url in enumerate(urls):
            (out / f"end{i}.prom").write_text(get(url + "/metrics"))
        data = json.loads((out / "driver.json").read_text())
        print(
            {k: data[k] for k in ("offered", "completed", "errors", "pending_at_end")}
        )
        if data["errors"]:
            raise RuntimeError(f"Request errors in {out}")
    finally:
        for p in reversed(list(procs.values())):
            if p.poll() is None:
                p.terminate()
        until = time.monotonic() + 8
        for p in procs.values():
            try:
                p.wait(timeout=max(0, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == "__main__":
    main()
