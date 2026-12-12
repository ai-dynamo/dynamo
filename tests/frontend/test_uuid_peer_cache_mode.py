# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

import pytest

from dynamo.frontend.frontend_args import FrontendArgGroup, FrontendConfig

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


@pytest.mark.parametrize(
    ("peer_cache", "migration_limit", "allowed"),
    [("1", "1", False), ("1", "0", True), ("0", "1", True)],
)
def test_uuid_peer_cache_and_request_migration(
    monkeypatch: pytest.MonkeyPatch,
    peer_cache: str,
    migration_limit: str,
    allowed: bool,
) -> None:
    monkeypatch.setenv("DYN_UUID_PEER_CACHE", peer_cache)
    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    config = FrontendConfig.from_cli_args(
        parser.parse_args(["--router-mode", "kv", "--migration-limit", migration_limit])
    )

    if allowed:
        config.validate()
    else:
        with pytest.raises(ValueError, match=r"--migration-limit.*DYN_UUID_PEER_CACHE"):
            config.validate()
