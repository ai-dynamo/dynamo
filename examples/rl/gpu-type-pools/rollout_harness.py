# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Drive GRPO-style rollouts across Dynamo pools, one pool per GPU type.

The harness:

1. Lists every worker of every pool through the pool's /v1/rl/workers listener
   and checks that no worker belongs to two pools and that every worker serves
   the same weight version.
2. Round 1: sends each group to one pool, as one request with n = group size,
   and records the pool, the serving worker and the weight version of every
   sample.
3. Moves every worker of every pool to a new checkpoint in one cycle: pause
   (mode "wait", clear the cache), update from disk, check the version on every
   worker, resume. It then checks that every worker gives the same greedy
   answer as the other workers of its pool, and a different answer than
   before the update.
4. Round 2: like round 1, on the new weights.

Before and after each round, and while the workers are paused, it checks that
each pool still has the same workers and that every worker reports the
expected version. A worker whose container restarts keeps its instance id and
URL but loses its declared version, so the version checks are what catch it.
It stops at the first failed check.

It uses only the Python standard library. Run it where it can reach the
frontends and the workers' system URLs, for example as a Job in the cluster.
Samples go to --output as one JSON line each; progress and the summary go to
standard error.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TextIO

PROMPTS = [
    "Question: What is 17 multiplied by 23?\nAnswer:",
    "Question: A train travels 300 km in 2.5 hours. What is its average speed?\nAnswer:",
    "Question: How many prime numbers are smaller than 30?\nAnswer:",
    "Question: What is the sum of the interior angles of a hexagon?\nAnswer:",
]
PROBE_PROMPT = "The capital of France is"
REQUIRED_ROUTES = {
    "pause_generation",
    "resume_generation",
    "update_weights_from_disk",
    "get_weight_version",
    "set_weight_version",
}


@dataclass
class Pool:
    name: str
    frontend_url: str
    rl_url: str
    # Discovered system URL -> URL the harness calls, for port-forwards.
    url_map: dict[str, str] = field(default_factory=dict)
    # Worker instance id -> URL of its control routes.
    workers: dict[int, str] = field(default_factory=dict)


def http_json(method: str, url: str, body: dict | None, timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"{method} {url}: HTTP {error.code}: {detail}") from error


def engine_call(url: str, route: str, body: dict, timeout: float) -> dict:
    """Call a worker control route. Route errors return HTTP 200, so check status."""
    result = http_json("POST", f"{url}/engine/{route}", body, timeout)
    if result["status"] != "ok":
        raise RuntimeError(f"{url}/engine/{route} failed: {result}")
    return result


def fan_out(
    urls: list[str], route: str, body: dict, timeout: float
) -> tuple[dict[str, dict], dict[str, BaseException]]:
    """Call one route on every worker in parallel; return successes and failures."""
    if not urls:
        return {}, {}
    with ThreadPoolExecutor(max_workers=len(urls)) as executor:
        futures = {
            url: executor.submit(engine_call, url, route, body, timeout) for url in urls
        }
    done = {u: f.result() for u, f in futures.items() if f.exception() is None}
    failed = {u: f.exception() for u, f in futures.items() if f.exception()}
    return done, failed


def describe(failed: dict[str, BaseException]) -> str:
    return "; ".join(f"{url}: {error}" for url, error in failed.items())


def fan_out_or_fail(
    urls: list[str], route: str, body: dict, timeout: float, state: str
) -> dict[str, dict]:
    """Like fan_out, but raise if any worker fails. state says what was left."""
    done, failed = fan_out(urls, route, body, timeout)
    if failed:
        raise RuntimeError(
            f"{route} failed on {len(failed)} of {len(urls)} workers: "
            f"{describe(failed)}. {state}"
        )
    return done


def list_workers(pool: Pool, timeout: float) -> dict[int, str]:
    listing = http_json("GET", f"{pool.rl_url}/v1/rl/workers", None, timeout)
    if listing["protocol_version"] != 1:
        raise RuntimeError(f"pool {pool.name}: unknown protocol {listing}")
    workers = {}
    for worker in listing["workers"]:
        # The listener leaves out error and system_url when they have no value.
        if "error" in worker:
            raise RuntimeError(f"pool {pool.name}: worker probe failed: {worker}")
        missing = REQUIRED_ROUTES - set(worker["routes"])
        if missing or "system_url" not in worker:
            raise RuntimeError(
                f"pool {pool.name}: worker {worker['instance_id']} lacks routes "
                f"{sorted(missing)} or a system URL; run the Python vLLM worker "
                "with --enable-rl"
            )
        system_url = worker["system_url"].rstrip("/")
        if pool.url_map and system_url not in pool.url_map:
            raise RuntimeError(
                f"pool {pool.name}: no --system-url-map entry for {system_url}"
            )
        workers[worker["instance_id"]] = pool.url_map.get(system_url, system_url)
    if not workers:
        raise RuntimeError(f"pool {pool.name} has no RL workers at {pool.rl_url}")
    return workers


def discover(pools: list[Pool], model: str, timeout: float) -> None:
    owner: dict[int | str, str] = {}
    for pool in pools:
        models = http_json("GET", f"{pool.frontend_url}/v1/models", None, timeout)
        served = {entry["id"] for entry in models["data"]}
        if model not in served:
            raise RuntimeError(f"pool {pool.name} does not serve {model}: {served}")
        pool.workers = list_workers(pool, timeout)
        for key in [*pool.workers, *pool.workers.values()]:
            if key in owner:
                raise RuntimeError(
                    f"worker {key} is in pools {owner[key]} and {pool.name}. Each "
                    "pool needs its own deployment, and each worker its own URL."
                )
            owner[key] = pool.name


def check_workers_unchanged(pools: list[Pool], timeout: float, state: str) -> None:
    """Fail if a worker joined or left, or its Pod was replaced, since discovery.

    On Kubernetes the instance id comes from the Pod name, so a container
    restart inside the same Pod does not change this list; check_versions
    catches that case.
    """
    for pool in pools:
        # On any failure, add what the caller left behind, such as paused workers.
        try:
            now = list_workers(pool, timeout)
        except RuntimeError as error:
            raise RuntimeError(f"{error}. {state}") from error
        except (OSError, ValueError, KeyError) as error:
            raise RuntimeError(
                f"pool {pool.name}: listing the workers failed: {error!r}. {state}"
            ) from error
        if now != pool.workers:
            raise RuntimeError(
                f"pool {pool.name} changed workers: {sorted(pool.workers)} -> "
                f"{sorted(now)}. A new worker serves its startup checkpoint. "
                f"{state}"
            )


def worker_urls(pools: list[Pool]) -> list[str]:
    return [url for pool in pools for url in pool.workers.values()]


def read_versions(
    pools: list[Pool], timeout: float, state: str
) -> dict[str, str | None]:
    """Each worker's declared version, or None if it never declared one."""
    found = fan_out_or_fail(
        worker_urls(pools), "get_weight_version", {}, timeout, state
    )
    return {
        url: result["version"] if result["version_declared"] else None
        for url, result in found.items()
    }


def check_versions(pools: list[Pool], version: str, timeout: float, state: str) -> None:
    versions = read_versions(pools, timeout, state)
    wrong = {url: found for url, found in versions.items() if found != version}
    if wrong:
        raise RuntimeError(f"workers do not report {version}: {wrong}. {state}")


def settle_start_version(
    pools: list[Pool], startup_version: str, timeout: float
) -> str:
    """Return the one version every worker serves.

    A worker that never declared a version serves its startup checkpoint (the
    --model in pool.yaml), so declare startup_version on it.
    """
    versions = read_versions(pools, timeout, "Nothing changed.")
    fresh = [url for url, version in versions.items() if version is None]
    fan_out_or_fail(
        fresh,
        "set_weight_version",
        {"weight_version": startup_version},
        timeout,
        "Only version labels changed.",
    )
    versions.update({url: startup_version for url in fresh})
    served = set(versions.values())
    if len(served) != 1:
        raise RuntimeError(
            f"workers serve different versions: {versions}. Update every worker "
            "to one checkpoint before you start."
        )
    return served.pop()


def complete(pool: Pool, body: dict, timeout: float) -> dict:
    return http_json("POST", f"{pool.frontend_url}/v1/completions", body, timeout)


def probe_workers(pools: list[Pool], model: str, timeout: float) -> dict[int, str]:
    """Greedy answer of every worker to one fixed prompt, pinned to that worker."""

    def probe(pool: Pool, instance_id: int) -> str:
        body = {
            "model": model,
            "prompt": PROBE_PROMPT,
            "max_tokens": 16,
            "temperature": 0,
            "nvext": {
                "backend_instance_id": instance_id,
                "extra_fields": ["worker_id"],
            },
        }
        response = complete(pool, body, timeout)
        served_by = response["nvext"]["worker_id"]["decode_worker_id"]
        if served_by != instance_id:
            raise RuntimeError(f"probe for worker {instance_id} ran on {served_by}")
        return response["choices"][0]["text"]

    targets = [(pool, instance_id) for pool in pools for instance_id in pool.workers]
    with ThreadPoolExecutor(max_workers=len(targets)) as executor:
        futures = {target[1]: executor.submit(probe, *target) for target in targets}
    return {instance_id: future.result() for instance_id, future in futures.items()}


def check_probes(
    pools: list[Pool],
    before: dict[int, str],
    after: dict[int, str],
    allow_unchanged: bool,
    state: str,
) -> None:
    for pool in pools:
        answers = {instance_id: after[instance_id] for instance_id in pool.workers}
        if len(set(answers.values())) != 1:
            raise RuntimeError(
                f"pool {pool.name} workers give different greedy answers on the "
                f"same version: {answers}. {state}"
            )
    unchanged = [
        instance_id
        for instance_id in after
        if after[instance_id] == before[instance_id]
    ]
    if unchanged and not allow_unchanged:
        raise RuntimeError(
            f"workers {unchanged} give the same greedy answer as before the "
            "update. If your checkpoints differ only a little, such as after "
            f"one training step, pass --allow-unchanged-answers. {state}"
        )


def run_group(
    pool: Pool, group: int, round_index: int, version: str, args: argparse.Namespace
) -> list[dict]:
    body = {
        "model": args.model,
        "prompt": PROMPTS[group % len(PROMPTS)],
        "n": args.group_size,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "nvext": {"extra_fields": ["worker_id"]},
    }
    started = time.monotonic()
    response = complete(pool, body, args.request_timeout)
    seconds = time.monotonic() - started
    worker_id = response["nvext"]["worker_id"]["decode_worker_id"]
    return [
        {
            "round": round_index,
            "group": f"{round_index}-{group}",
            "pool": pool.name,
            "worker_id": worker_id,
            "weight_version": version,
            "index": choice["index"],
            "finish_reason": choice["finish_reason"],
            "text": choice["text"],
            "group_seconds": round(seconds, 3),
        }
        for choice in response["choices"]
    ]


def run_round(
    pools: list[Pool], round_index: int, version: str, args: argparse.Namespace
) -> list[dict]:
    """Run one round. Check the workers and their version before and after it."""
    state = "No weights changed in this round."
    check_workers_unchanged(pools, args.request_timeout, state)
    check_versions(pools, version, args.control_timeout, state)
    with ThreadPoolExecutor(max_workers=args.groups) as executor:
        futures = [
            executor.submit(
                run_group, pools[group % len(pools)], group, round_index, version, args
            )
            for group in range(args.groups)
        ]
    records = [sample for future in futures for sample in future.result()]
    check_workers_unchanged(pools, args.request_timeout, state)
    check_versions(pools, version, args.control_timeout, state)
    return records


def update_all_pools(pools: list[Pool], args: argparse.Namespace) -> float:
    """Pause, update, check and resume every worker of every pool."""
    urls = worker_urls(pools)
    timeout = args.control_timeout
    started = time.monotonic()
    # "wait" lets in-flight requests finish first. "keep" would freeze them and
    # finish them after resume, on the new weights.
    paused, failed = fan_out(
        urls, "pause_generation", {"mode": "wait", "clear_cache": True}, timeout
    )
    if failed:
        # No weights changed yet, so put the paused workers back into service.
        pause_failure = (
            f"pause_generation failed on {describe(failed)}. No weights changed. "
            "A worker whose pause call timed out may still be paused; POST {} to "
            "its /engine/resume_generation."
        )
        fan_out_or_fail(
            list(paused),
            "resume_generation",
            {},
            timeout,
            f"Those workers stay paused; resume them by hand. {pause_failure}",
        )
        raise RuntimeError(f"{pause_failure} Resumed the other workers.")
    check_workers_unchanged(
        pools,
        args.request_timeout,
        "No weights changed. Every worker stays paused, except a new worker, "
        "which serves its startup checkpoint. Resume every worker by hand.",
    )
    update = {"model_path": args.new_checkpoint, "weight_version": args.new_version}
    retry = (
        "Every worker that answered stays paused. A worker whose call failed with "
        "a dropped connection, or that reports version None, restarted: it serves "
        "its startup checkpoint and is not paused. Pause the restarted workers, "
        "update every worker to one checkpoint, this one or the previous one, "
        "then resume every worker."
    )
    fan_out_or_fail(urls, "update_weights_from_disk", update, timeout, retry)
    check_versions(pools, args.new_version, timeout, retry)
    fan_out_or_fail(
        urls,
        "resume_generation",
        {},
        timeout,
        f"The other workers already serve {args.new_version}; resume these by hand.",
    )
    return time.monotonic() - started


def write_records(records: list[dict], output: TextIO) -> None:
    for record in records:
        output.write(json.dumps(record) + "\n")
    output.flush()


def parse_pool(value: str) -> Pool:
    name, _, urls = value.partition("=")
    frontend_url, _, rl_url = urls.partition(",")
    if not (name and frontend_url and rl_url):
        raise argparse.ArgumentTypeError("use NAME=FRONTEND_URL,RL_URL")
    return Pool(name, frontend_url.rstrip("/"), rl_url.rstrip("/"))


def parse_url_map(value: str) -> tuple[str, str, str]:
    name, _, urls = value.partition("=")
    source, _, target = urls.partition(",")
    if not (name and source and target):
        raise argparse.ArgumentTypeError("use POOL=SYSTEM_URL,LOCAL_URL")
    return name, source.rstrip("/"), target.rstrip("/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pool",
        type=parse_pool,
        action="append",
        required=True,
        help="NAME=FRONTEND_URL,RL_URL; repeat once per pool",
    )
    parser.add_argument("--model", default="policy")
    parser.add_argument(
        "--startup-version",
        default="v1",
        help="version label of the checkpoint the workers start from",
    )
    parser.add_argument(
        "--new-checkpoint",
        default="/checkpoints/v2",
        help="checkpoint directory, as every worker sees it",
    )
    parser.add_argument("--new-version", default="v2")
    parser.add_argument("--groups", type=int, default=8, help="groups per round")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--allow-unchanged-answers",
        action="store_true",
        help="do not require a new greedy answer after the update",
    )
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--control-timeout", type=float, default=1800.0)
    parser.add_argument(
        "--system-url-map",
        type=parse_url_map,
        action="append",
        default=[],
        help="POOL=SYSTEM_URL,LOCAL_URL; map every worker of a pool, for port-forwards",
    )
    parser.add_argument(
        "--output", default="-", help="file for the samples, or - for standard output"
    )
    args = parser.parse_args()

    names = [pool.name for pool in args.pool]
    if len(set(names)) != len(names):
        parser.error(f"pool names must be unique: {names}")
    if args.groups < 1 or args.group_size < 1:
        parser.error("--groups and --group-size must be at least 1")
    if args.group_size > 1 and args.temperature <= 0:
        parser.error("a group of more than one sample needs --temperature above 0")
    pools = {pool.name: pool for pool in args.pool}
    for name, source, target in args.system_url_map:
        if name not in pools:
            parser.error(f"--system-url-map names unknown pool {name}")
        pools[name].url_map[source] = target
    return args


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main() -> int:
    args = parse_args()
    pools: list[Pool] = args.pool
    discover(pools, args.model, args.request_timeout)
    for pool in pools:
        log(f"pool {pool.name}: {len(pool.workers)} workers")
    version = settle_start_version(pools, args.startup_version, args.control_timeout)
    if version == args.new_version:
        raise RuntimeError(f"every worker already serves {version}")

    output_file = (
        contextlib.nullcontext(sys.stdout)
        if args.output == "-"
        else open(args.output, "w")
    )
    with output_file as output:
        probes_before = probe_workers(pools, args.model, args.request_timeout)
        records = run_round(pools, 1, version, args)
        write_records(records, output)
        log(f"round 1: {len(records)} samples on {version}")

        update_seconds = update_all_pools(pools, args)
        log(f"updated every worker to {args.new_version} in {update_seconds:.1f} s")
        probes_after = probe_workers(pools, args.model, args.request_timeout)
        check_probes(
            pools,
            probes_before,
            probes_after,
            args.allow_unchanged_answers,
            f"Every worker was updated to {args.new_version} and resumed.",
        )

        round_two = run_round(pools, 2, args.new_version, args)
        write_records(round_two, output)
        log(f"round 2: {len(round_two)} samples on {args.new_version}")
    records += round_two

    workers_by_pool = {pool.name: set(pool.workers) for pool in pools}
    outside = sum(
        1
        for record in records
        if record["worker_id"] not in workers_by_pool[record["pool"]]
    )
    summary = {
        "workers": {pool.name: len(pool.workers) for pool in pools},
        "groups": len({record["group"] for record in records}),
        "samples": len(records),
        "samples_from_workers_outside_their_pool": outside,
        "versions": [version, args.new_version],
        "update_seconds": round(update_seconds, 1),
        "greedy_answers": {
            pool.name: {
                "before": probes_before[next(iter(pool.workers))],
                "after": probes_after[next(iter(pool.workers))],
            }
            for pool in pools
        },
    }
    log(json.dumps({"summary": summary}, indent=2))
    if outside:
        log(f"FAILED: {outside} samples came from workers outside their pool")
        return 1
    log("every check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
