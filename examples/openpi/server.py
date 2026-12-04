# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve a deterministic CPU policy with Physical Intelligence's OpenPI server."""

import argparse

import numpy as np
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi_client.base_policy import BasePolicy


class DemoPolicy(BasePolicy):
    def infer(self, obs: dict) -> dict:
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        return {"actions": state[:7].reshape(1, 7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    WebsocketPolicyServer(
        DemoPolicy(),
        host="127.0.0.1",
        port=args.port,
        metadata={"policy": "demo", "action_dim": 7},
    ).serve_forever()
