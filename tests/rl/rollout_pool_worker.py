# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU stand-in for a Python vLLM worker started with --enable-rl.

It serves <namespace>.backend.generate and <namespace>.backend.rl. It registers
the RL routes that register_engine_routes in
components/src/dynamo/vllm/worker_factory.py registers without LoRA, with the
body checks, defaults, response fields and error strings of
components/src/dynamo/vllm/handlers.py.
components/src/dynamo/vllm/tests/test_vllm_rollout_pool_contract.py compares the
two, and test_rollout_pool_worker.py covers the pause modes.

Its "weights" are a token offset read from <checkpoint>/weights.json, so every
generated token id shows which checkpoint produced it. Pauses behave as in the
pinned vLLM (0.35.0):

- keep: running requests stop at their next token and continue after resume,
  under the weights loaded by then. New requests wait for the resume.
- wait: new requests fail from the start of the pause until resume. The pause
  returns once every running request has finished.
- abort: new requests fail in the same way. Running requests end at their next
  token with finish reason "cancelled".

Not modeled:

- There is no scheduler queue, so "wait" drains every admitted request. vLLM
  drains only running requests and those that hold KV blocks; requests still
  queued run after resume, under the new weights.
- There is no KV or prefix cache: clear_cache is only echoed, and flush_cache
  does nothing.
- abort_request, update_weights_from_distributed, init_weights_update_group and
  destroy_weights_update_group check the body and then return an error,
  because they need a vLLM engine or NCCL.
- liveness_probe always reports alive. LoRA is not modeled.
- A failed load returns Python's exception text, not vLLM's.
- Every choice of a request gets the same tokens.
"""

import argparse
import asyncio
import json
import logging
from functools import wraps
from pathlib import Path

from dynamo.common.rl import RLRouteRegistry, register_rl_routes
from dynamo.common.utils.namespace import get_worker_namespace
from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime

logger = logging.getLogger(__name__)

NOT_PAUSED = (
    "Worker must be paused via pause_generation() before "
    "updating weights. Call pause_generation() first, then "
    "update, then resume_generation()."
)
# vLLM's error for a request that arrives during a "wait" or "abort" pause.
PAUSED_REJECTION = "Generation is paused. Please retry after it resumes."
# An object sentinel cannot collide with a caller-supplied version.
UNDECLARED = object()


def load_token_offset(checkpoint: str) -> int:
    """Read a checkpoint's "weights": the offset added to every token id."""
    weights = json.loads((Path(checkpoint) / "weights.json").read_text())
    return weights["token_offset"]


def error(message: str) -> dict:
    """Build a handler error, which the system server returns with HTTP 200."""
    return {"status": "error", "message": message}


def not_modeled(route: str) -> dict:
    return error(f"{route} needs a vLLM engine; the CPU stand-in does not model it")


def json_body(route):
    """Apply the body check every vLLM RL handler starts with."""

    @wraps(route)
    async def checked(self, body):
        if body is None:
            body = {}
        elif not isinstance(body, dict):
            return error("request body must be a JSON object")
        return await route(self, body)

    return checked


class RolloutWorker:
    """One engine rank: token generation and the RL admin routes."""

    def __init__(self, checkpoint: str, token_delay: float):
        self.token_offset = load_token_offset(checkpoint)
        self.token_delay = token_delay
        self.version = UNDECLARED
        self.paused = False
        # Set by a "wait" or "abort" pause until resume.
        self.rejecting = False
        self.aborting = False
        self.lock = asyncio.Lock()
        # Cleared by a "keep" pause: requests wait here before each token.
        self.running = asyncio.Event()
        self.running.set()
        # Set while no request is in flight.
        self.idle = asyncio.Event()
        self.idle.set()
        self.in_flight = 0
        self.waiting = 0
        self.generated = 0

    def counters(self) -> dict:
        """State the tests read: pause flags, request counts and tokens made."""
        return {
            "paused": self.paused,
            "rejecting": self.rejecting,
            "in_flight": self.in_flight,
            "waiting": self.waiting,
            "generated": self.generated,
        }

    async def generate(self, request):
        """Yield max_tokens tokens for each of the request's n choices."""
        if self.rejecting:
            raise RuntimeError(PAUSED_REJECTION)
        choices = range(request["sampling_options"].get("n") or 1)
        max_tokens = request["stop_conditions"]["max_tokens"]
        self.in_flight += 1
        self.idle.clear()
        try:
            for position in range(max_tokens):
                await asyncio.sleep(self.token_delay)
                await self._wait_while_kept()
                if self.aborting:
                    for index in choices:
                        # vLLM's "abort" finish reason, as the vLLM worker reports it.
                        yield {
                            "index": index,
                            "token_ids": [],
                            "finish_reason": "cancelled",
                        }
                    return
                # Read the weights per token, as a refit under "keep" would.
                token = self.token_offset + position
                self.generated += 1
                for index in choices:
                    chunk = {"index": index, "token_ids": [token]}
                    if position == max_tokens - 1:
                        chunk["finish_reason"] = "length"
                    yield chunk
        finally:
            self.in_flight -= 1
            if not self.in_flight:
                self.idle.set()

    async def _wait_while_kept(self) -> None:
        if self.running.is_set():
            return
        self.waiting += 1
        try:
            # Check again after each wake-up: a new pause may clear the event
            # before this task runs.
            while not self.running.is_set():
                await self.running.wait()
        finally:
            self.waiting -= 1

    def routes(self) -> dict:
        """The RL routes, named as the vLLM worker registers them without LoRA."""
        return {
            "liveness_probe": self.liveness_probe,
            "pause_generation": self.pause_generation,
            "resume_generation": self.resume_generation,
            "flush_cache": self.flush_cache,
            "abort_request": self.abort_request,
            "update_weights_from_disk": self.update_weights_from_disk,
            "update_weights_from_distributed": self.update_weights_from_distributed,
            "update_weights_from_tensor": self.update_weights_from_tensor,
            "init_weights_update_group": self.init_weights_update_group,
            "destroy_weights_update_group": self.destroy_weights_update_group,
            "get_weight_version": self.get_weight_version,
            "set_weight_version": self.set_weight_version,
        }

    @json_body
    async def liveness_probe(self, body):
        return {"status": "ok", "alive": True}

    @json_body
    async def pause_generation(self, body):
        mode = body.get("mode", "keep")
        clear_cache = bool(body.get("clear_cache", False))
        if mode not in ("keep", "wait", "abort"):
            return error(f"Invalid mode '{mode}'; expected keep|wait|abort")
        async with self.lock:
            # vLLM rejects new requests from the start of a "wait" or "abort"
            # pause, so the rejection also covers the drain.
            self.rejecting = mode != "keep"
            self.aborting = mode == "abort"
            if mode == "keep":
                self.running.clear()
            else:
                # Requests stopped by an earlier "keep" pause run again, to
                # finish or to be aborted.
                self.running.set()
                await self.idle.wait()
            self.paused = True
            logger.info("Paused (mode=%s, clear_cache=%s)", mode, clear_cache)
            return {
                "status": "ok",
                "message": "Engine paused",
                "mode": mode,
                "clear_cache": clear_cache,
            }

    @json_body
    async def resume_generation(self, body):
        async with self.lock:
            self.paused = self.rejecting = self.aborting = False
            self.running.set()
            logger.info("Resumed")
            return {"status": "ok", "message": "Engine resumed"}

    @json_body
    async def flush_cache(self, body):
        async with self.lock:
            return {"status": "ok", "message": "Cache flushed"}

    @json_body
    async def abort_request(self, body):
        if not body.get("request_id"):
            return error("Missing 'request_id' in body")
        return not_modeled("abort_request")

    @json_body
    async def update_weights_from_disk(self, body):
        async with self.lock:
            if not self.paused:
                return error(NOT_PAUSED)
            path = body.get("model_path")
            if not path:
                return error("Missing 'model_path' in body")
            version = body.get("weight_version", "unknown")
            # One loader stands in for every engine RPC vLLM could run.
            rpc = body.get("engine_rpc", "reload_weights")
            try:
                self.token_offset = load_token_offset(path)
            except (OSError, ValueError, KeyError, TypeError) as load_error:
                # vLLM's handler returns every load failure as a handler error.
                return error(str(load_error))
            if "weight_version" in body:
                self.version = version
            logger.info(
                "Weights loaded from %s (version=%s, rpc=%s)", path, version, rpc
            )
            return {
                "status": "ok",
                "version": version,
                "version_declared": "weight_version" in body,
            }

    @json_body
    async def update_weights_from_distributed(self, body):
        return not_modeled("update_weights_from_distributed")

    @json_body
    async def update_weights_from_tensor(self, body):
        return error("update_weights_from_tensor is not implemented")

    @json_body
    async def init_weights_update_group(self, body):
        return not_modeled("init_weights_update_group")

    @json_body
    async def destroy_weights_update_group(self, body):
        return not_modeled("destroy_weights_update_group")

    @json_body
    async def get_weight_version(self, body):
        declared = self.version is not UNDECLARED
        return {
            "status": "ok",
            "version": self.version if declared else None,
            "version_declared": declared,
        }

    @json_body
    async def set_weight_version(self, body):
        if "weight_version" not in body:
            return error("Missing 'weight_version' in body")
        self.version = body["weight_version"]
        return {"status": "ok", "version": self.version}


async def main() -> None:
    """Serve one stand-in worker until the process is stopped."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--namespace",
        required=True,
        help="Dynamo namespace; DYN_NAMESPACE_WORKER_SUFFIX is appended as in "
        "the vLLM worker",
    )
    parser.add_argument(
        "--model-path", required=True, help="checkpoint directory with weights.json"
    )
    parser.add_argument(
        "--tokenizer", required=True, help="model directory the frontend loads"
    )
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument(
        "--token-delay", type=float, required=True, help="seconds per token"
    )
    args = parser.parse_args()

    namespace = get_worker_namespace(args.namespace)
    runtime = DistributedRuntime(
        asyncio.get_running_loop(),
        "file",
        "tcp",
        event_plane="zmq",
        response_plane="tcp",
    )
    generate = runtime.endpoint(f"{namespace}.backend.generate")
    rl = runtime.endpoint(f"{namespace}.backend.rl")
    worker = RolloutWorker(args.model_path, args.token_delay)
    # Registered as worker_factory.py does for --enable-rl, for one engine rank.
    registry = RLRouteRegistry(runtime, logger_=logger, world_size=1)
    register_rl_routes(runtime, registry, worker.routes(), enable_dispatch=True)

    async def state(body: dict) -> dict:
        return {"instance_id": generate.connection_id(), **worker.counters()}

    # Not in the RL registry, so /v1/rl/workers does not list it.
    runtime.register_engine_route("test/state", state)
    # No router_config, like a vLLM worker without --router-mode: the
    # frontend's router mode applies.
    await register_model(
        ModelInput.Tokens,
        ModelType.Completions,
        generate,
        args.tokenizer,
        model_name=args.served_model_name,
        worker_type=WorkerType.Aggregated,
        ignore_weights=True,
    )
    await asyncio.gather(
        generate.serve_endpoint(worker.generate),
        rl.serve_endpoint(registry.dispatch_stream),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
