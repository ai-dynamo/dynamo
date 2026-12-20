# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entry point for the Topology B adapter; see :mod:`dynamo.spec_decode_adapter.engine`. A
node rank other than 0 runs as a standby; see :mod:`dynamo.spec_decode_adapter.standby`."""

from typing import Optional

from dynamo.common.backend.run import run
from dynamo.common.backend.worker import WorkerConfig
from dynamo.spec_decode_adapter.engine import SessionAdapterEngine, parse_args
from dynamo.spec_decode_adapter.standby import run_standby


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.node_rank != 0:
        run_standby(args.node_rank)
        return

    async def from_args(
        _: Optional[list[str]],
    ) -> tuple[SessionAdapterEngine, WorkerConfig]:
        return SessionAdapterEngine.from_parsed(args)

    run(SessionAdapterEngine, argv, engine_factory=from_args)


if __name__ == "__main__":
    main()
