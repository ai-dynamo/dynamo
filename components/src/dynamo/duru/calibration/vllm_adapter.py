# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run serial calibration probes on one isolated vLLM engine."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import tokens_input
from vllm.sampling_params import RequestOutputKind
from vllm.utils.system_utils import set_env_var
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.executor import Executor

from dynamo.duru.worker import DuruScheduler


class VllmAdapter:
    def __init__(self, engine: LLMEngine, directory: Path):
        self.engine = engine
        self.ledger = directory / "compact-work.jsonl"
        self.vocab_size = engine.model_config.get_vocab_size()

    def submit(self, prompt_ids, output_count, request_id, cache_salt):
        params = SamplingParams(
            temperature=0,
            min_tokens=output_count,
            max_tokens=output_count,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            extra_args={"duru_request_id": request_id},
        )
        self.engine.add_request(
            request_id,
            tokens_input(prompt_ids, cache_salt=cache_salt),
            params,
        )
        while self.engine.has_unfinished_requests():
            for result in self.engine.step():
                if result.request_id == request_id and result.finished:
                    return {
                        "output_tokens": len(result.outputs[0].token_ids),
                        "cached_tokens": result.num_cached_tokens,
                    }
        raise RuntimeError(
            f"vLLM finished without returning calibration request {request_id}"
        )

    def drain(self):
        self.engine.engine_core.engine_core.scheduler.duru.flush()

    def reset(self):
        if not self.engine.reset_prefix_cache():
            raise RuntimeError(
                "vLLM could not reset the calibration worker's prefix cache"
            )


@contextmanager
def open_worker(contract):
    options = contract.get("engine_args")
    if not isinstance(options, dict) or not options.get("model"):
        raise ValueError("The vLLM calibration contract requires engine_args.model")
    options = options.copy()
    if isinstance(options.get("kv_transfer_config"), dict):
        options["kv_transfer_config"] = KVTransferConfig(
            **options["kv_transfer_config"]
        )
    options.setdefault("scheduler_cls", "dynamo.duru.worker.DuruScheduler")
    config = EngineArgs(**options).create_engine_config()
    if config.parallel_config.data_parallel_size != 1:
        raise ValueError("Calibrate one data-parallel replica at a time")
    if not issubclass(config.scheduler_config.get_scheduler_cls(), DuruScheduler):
        raise ValueError("Calibration requires a DuruScheduler to record engine work")
    if not config.cache_config.enable_prefix_caching:
        raise ValueError(
            "Calibration of cached prefixes requires enable_prefix_caching"
        )

    with (
        TemporaryDirectory(prefix="duru-calibration-") as directory,
        set_env_var("DURU_WORK_DIR", directory),
        set_env_var("DURU_IPC_DIR", directory),
        set_env_var("DURU_ENABLE_SCORING", "0"),
        set_env_var("DURU_ACCOUNTING_TRANSPORT", "journal"),
    ):
        # Keep the scheduler in this process so drain() can flush its journal
        # after each request. The engine still uses its configured async schedule.
        engine = LLMEngine(
            vllm_config=config,
            executor_class=Executor.get_class(config),
            log_stats=False,
            multiprocess_mode=False,
        )
        try:
            yield VllmAdapter(engine, Path(directory))
        finally:
            engine.engine_core.shutdown()
            engine.renderer.shutdown()
