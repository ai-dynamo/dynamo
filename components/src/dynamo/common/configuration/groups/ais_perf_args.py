# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AISimulate configuration input; the upstream SDK owns the estimator schema."""

import argparse
import os

from dynamo._internal.ais import _pad_nextn_accept_rates
from dynamo.common.ais_perf_model import (
    AIS_PERF_MODEL_ENV,
    ROUTER_WORKER_TYPE_ENV,
    ROUTER_WORKER_TYPES,
    env_value,
    router_perf_config,
)
from dynamo.common.configuration.arg_group import ArgGroup
from dynamo.common.configuration.config_base import ConfigBase

# The MTP flags, which are not part of the AIS perf model: type and default.
_FIELDS = {
    "nextn_accept_rates": (str, None),
    "mtp_seed": (int, 42),
}


class _UniqueAlias(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        marker = "_seen_" + self.dest
        seen = getattr(namespace, marker, None)
        if seen is not None and seen != option_string:
            raise argparse.ArgumentError(
                self, "new and legacy spellings cannot be combined"
            )
        setattr(namespace, marker, option_string)
        setattr(namespace, self.dest, values)


class _RemovedNextn(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        raise argparse.ArgumentError(
            self, "no longer a flag; set nextn in the AIS perf model config"
        )


def _env(name, convert, default):
    value = os.environ.get("DYN_AIS_" + name.upper())
    return default if value is None else convert(value)


class AisPerfConfigBase(ConfigBase):
    ais_perf_model = None
    router_prefill_load_worker_type = None

    def ais_perf_input(self) -> tuple[str | None, str | None]:
        """Return the AIS perf model value and the name of the input that gave it.

        A typed ``--ais-perf-model`` wins over ``DYN_AIS_PERF_MODEL``. Both
        items are ``None`` when neither is set.
        """
        if self.ais_perf_model is not None:
            return self.ais_perf_model, "--ais-perf-model"
        value = env_value(AIS_PERF_MODEL_ENV)
        if value is not None:
            return value, AIS_PERF_MODEL_ENV
        return None, None

    def router_worker_type(self) -> str | None:
        """Return the worker type chosen for the AIS perf model, or ``None``.

        A typed ``--router-prefill-load-worker-type`` wins over
        ``DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE``.
        """
        if self.router_prefill_load_worker_type is not None:
            return self.router_prefill_load_worker_type
        value = env_value(ROUTER_WORKER_TYPE_ENV)
        if value is not None and value not in ROUTER_WORKER_TYPES:
            raise ValueError(
                f"{ROUTER_WORKER_TYPE_ENV} is {value!r}; use prefill or aggregated"
            )
        return value

    def validate_ais_perf_inputs(self) -> None:
        """Check the AIS perf model inputs against the load model.

        The value of the AIS perf model is not read here.
        """
        if getattr(self, "router_prefill_load_model", None) == "ais":
            if self.ais_perf_input()[0] is not None:
                self.router_worker_type()
            return
        if self.ais_perf_model is not None:
            raise ValueError(
                "--ais-perf-model requires --router-prefill-load-model=ais"
            )
        if self.router_prefill_load_worker_type is not None:
            raise ValueError(
                "--router-prefill-load-worker-type requires "
                "--router-prefill-load-model=ais"
            )
        # The two environment variables are ignored here, so that processes
        # with and without the AIS load model can share one environment.

    def _check_nextn_accept_rates(self, config) -> None:
        rates = getattr(self, "ais_nextn_accept_rates", None)
        if config.get("nextn", 0) and rates is not None:
            _pad_nextn_accept_rates(rates)

    def check_renamed_env_vars(self) -> None:
        """Reject a ``DYN_AIC_*`` variable: it was renamed to ``DYN_AIS_*``."""
        legacy = [
            "DYN_AIC_" + name.upper()
            for name in _FIELDS
            if "DYN_AIC_" + name.upper() in os.environ
        ]
        if legacy:
            raise ValueError(
                "renamed environment variables are no longer read: "
                f"{', '.join(legacy)}; use the DYN_AIS_* names"
            )

    def ais_perf_kwargs(self) -> dict:
        """Return the ``AisPerfConfig`` arguments for the AIS perf model.

        A relative path in the value starts at the working directory.
        """
        self.check_renamed_env_vars()
        value, _ = self.ais_perf_input()
        if value is None:
            raise ValueError(
                "--router-prefill-load-model=ais requires an AIS perf model: "
                f"set --ais-perf-model or {AIS_PERF_MODEL_ENV}"
            )
        config = router_perf_config(value, self.router_worker_type())
        self._check_nextn_accept_rates(config)
        return {"config": config}


class AisPerfArgGroup(ArgGroup):
    def __init__(self, *, replacement: str | None = None) -> None:
        """``replacement`` is for a component that does not read
        ``--ais-perf-model``: what it reads instead. The help texts then
        point to it.
        """
        self.replacement = replacement

    def add_arguments(self, parser) -> None:
        group = parser.add_argument_group("AISimulate Perf Model Options")
        if self.replacement is None:
            perf_model = "--ais-perf-model"
            perf_model_help = (
                "AIS perf model for --router-prefill-load-model=ais: a file path "
                "or inline JSON, holding one perf model config or a list of "
                f"configs with one worker_type each; {AIS_PERF_MODEL_ENV}."
            )
        else:
            perf_model = self.replacement
            perf_model_help = f"Not read here; write {perf_model}."
        # The two environment variables are read when the config is validated.
        group.add_argument(
            "--ais-perf-model",
            dest="ais_perf_model",
            default=None,
            metavar="VALUE",
            help=perf_model_help,
        )
        group.add_argument(
            "--router-prefill-load-worker-type",
            dest="router_prefill_load_worker_type",
            choices=ROUTER_WORKER_TYPES,
            default=None,
            help=(
                f"Worker type whose config the router takes from {perf_model}; "
                "needed when the value has both or names none; "
                f"{ROUTER_WORKER_TYPE_ENV}."
            ),
        )
        # Without this entry argparse reads the removed flag as an abbreviation
        # of --ais-nextn-accept-rates and takes its value as the rates.
        group.add_argument(
            "--ais-nextn",
            "--aic-nextn",
            nargs="?",
            action=_RemovedNextn,
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
        for name, (convert, default) in _FIELDS.items():
            flag = name.replace("_", "-")
            group.add_argument(
                "--ais-" + flag,
                "--aic-" + flag,
                dest="ais_" + name,
                type=convert,
                default=_env(name, convert, default),
                action=_UniqueAlias,
                help=(
                    "Comma-separated conditional acceptance rates: entry i is P(draft i accepted | all earlier drafts were accepted)."
                    if name == "nextn_accept_rates"
                    else f"AISimulate {flag}; DYN_AIS_{name.upper()}. Legacy aic spelling accepted."
                ),
            )
