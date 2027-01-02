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

"""
Entry point for the Dynamo profiler.

Usage::

    python -m dynamo.profiler --config <json string or path to json/yaml>
    python -m dynamo.profiler --config '{"model": "Qwen/Qwen3-32B", ...}'
    python -m dynamo.profiler --config /path/to/dgdr_spec.yaml
"""

import argparse
import asyncio
import errno
import json
import logging
import os
import sys
from pathlib import Path

import yaml

from dynamo.common.ais_perf_model import AIS_OLD_INPUTS_REMOVE_IN
from dynamo.common.configuration.utils import Deprecated
from dynamo.planner.config.planner_config import (
    AIS_PERF_MODEL_NEW_FORM,
    ais_perf_model_old_form_names,
)
from dynamo.profiler.utils.dgdr_v1beta1_types import DynamoGraphDeploymentRequestSpec

from .profile_sla import run_profile
from .utils.profile_common import (
    DEFAULT_DECODE_INTERPOLATION_GRANULARITY,
    DEFAULT_DEPLOYMENT_TIMEOUT,
    DEFAULT_DRY_RUN,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PREFILL_INTERPOLATION_GRANULARITY,
    ProfilerOperationalConfig,
)
from .utils.profiler_status import ProfilerStatus, write_profiler_status

logger = logging.getLogger(__name__)


def _resolve_output_dir() -> str:
    """Best-effort extraction of ``--output-dir`` from ``sys.argv``.

    Falls back to :data:`DEFAULT_OUTPUT_DIR` when the flag is absent or
    unparseable.  This is intentionally independent of full argument parsing so
    it can be called even when ``_parse_args()`` itself has failed.
    """
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg == "--output-dir" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--output-dir="):
            return arg.split("=", 1)[1]
    return DEFAULT_OUTPUT_DIR


def _parse_dgdr_spec(config_arg: str) -> DynamoGraphDeploymentRequestSpec:
    """Parse a DGDR spec from a CLI ``--config`` argument.

    Accepts a file path (JSON/YAML) or an inline JSON string.
    """
    # Inline JSON can be very large (for example full DGDR specs marshaled by
    # the operator). Parse obvious JSON first so we avoid probing it as a path.
    stripped_arg = config_arg.lstrip()
    if stripped_arg.startswith("{") or stripped_arg.startswith("["):
        try:
            data = json.loads(config_arg)
            return DynamoGraphDeploymentRequestSpec.model_validate(data)
        except json.JSONDecodeError:
            # Fall through to file-path and generic JSON parsing below so the
            # caller gets the existing consolidated validation error.
            pass

    path = Path(config_arg)
    try:
        is_file = path.is_file()
    except OSError as e:
        # Very long inline JSON strings can exceed path-length limits.
        if e.errno == errno.ENAMETOOLONG:
            is_file = False
        else:
            raise

    if is_file:
        text = path.read_text()
        suffix = path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = yaml.safe_load(text)
        return DynamoGraphDeploymentRequestSpec.model_validate(data)

    try:
        data = json.loads(config_arg)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"--config value is neither a valid file path nor valid JSON. "
            f"File not found: '{config_arg}'. JSON parse error: {e}"
        ) from e

    return DynamoGraphDeploymentRequestSpec.model_validate(data)


def _parse_args() -> tuple[DynamoGraphDeploymentRequestSpec, ProfilerOperationalConfig]:
    parser = argparse.ArgumentParser(description="Dynamo Profiler")
    parser.add_argument(
        "--config",
        required=True,
        help="DynamoGraphDeploymentRequestSpec as JSON string or path to JSON/YAML file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Path to the output results directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--deployment-timeout",
        type=int,
        default=DEFAULT_DEPLOYMENT_TIMEOUT,
        help=f"Max seconds to wait for deployment readiness (default: {DEFAULT_DEPLOYMENT_TIMEOUT})",
    )
    parser.add_argument(
        "--prefill-interpolation-granularity",
        type=int,
        default=DEFAULT_PREFILL_INTERPOLATION_GRANULARITY,
        help=f"Number of ISL samples for prefill interpolation (default: {DEFAULT_PREFILL_INTERPOLATION_GRANULARITY})",
    )
    parser.add_argument(
        "--decode-interpolation-granularity",
        type=int,
        default=DEFAULT_DECODE_INTERPOLATION_GRANULARITY,
        help=f"Number of samples for decode interpolation (default: {DEFAULT_DECODE_INTERPOLATION_GRANULARITY})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=DEFAULT_DRY_RUN,
        help="Skip deployments and benchmarking (dev mode)",
    )
    args = parser.parse_args()
    if args.prefill_interpolation_granularity <= 0:
        parser.error(
            "--prefill-interpolation-granularity must be a positive integer, "
            f"got {args.prefill_interpolation_granularity}"
        )
    if args.decode_interpolation_granularity <= 0:
        parser.error(
            "--decode-interpolation-granularity must be a positive integer, "
            f"got {args.decode_interpolation_granularity}"
        )

    dgdr = _parse_dgdr_spec(args.config)
    ops = ProfilerOperationalConfig(
        output_dir=args.output_dir,
        deployment_timeout=args.deployment_timeout,
        prefill_interpolation_granularity=args.prefill_interpolation_granularity,
        decode_interpolation_granularity=args.decode_interpolation_granularity,
        dry_run=args.dry_run,
    )

    return dgdr, ops


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        dgdr, ops = _parse_args()
    except SystemExit as e:
        # argparse calls sys.exit(2) on invalid arguments; catch it so we
        # can write a status file before the container terminates.
        if e.code != 0:
            output_dir = _resolve_output_dir()
            os.makedirs(output_dir, exist_ok=True)
            write_profiler_status(
                output_dir,
                ProfilerStatus.FAILED,
                message="Config validation failed",
                error=f"Argument parsing failed (exit code {e.code})",
            )
        raise
    except (ValueError, Exception) as e:
        logger.error("Failed to parse profiler config: %s", e)
        # Resolve output dir so the sidecar can find profiler_status.yaml
        # immediately instead of waiting for the profiler container to
        # time out (~8-9 minutes).
        output_dir = _resolve_output_dir()
        os.makedirs(output_dir, exist_ok=True)
        write_profiler_status(
            output_dir,
            ProfilerStatus.FAILED,
            message="Config validation failed",
            error=str(e),
        )
        raise SystemExit(1) from e

    os.makedirs(ops.output_dir, exist_ok=True)
    log_file_handler = logging.FileHandler(f"{ops.output_dir}/profile_sla.log")
    log_file_handler.setLevel(logging.INFO)
    log_file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(log_file_handler)

    planner = dgdr.features.planner if dgdr.features is not None else None
    old = ais_perf_model_old_form_names(
        planner.ais_perf_model if planner is not None else None
    )
    if old:
        Deprecated(AIS_PERF_MODEL_NEW_FORM, remove_in=AIS_OLD_INPUTS_REMOVE_IN).warn(
            old, stacklevel=1
        )
    asyncio.run(run_profile(dgdr, ops))


if __name__ == "__main__":
    main()
