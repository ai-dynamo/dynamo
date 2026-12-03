# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Send one synthetic LIBERO observation to the Dynamo frontend."""

import argparse

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime/robot/openpi")
    args = parser.parse_args()

    client = WebsocketClientPolicy(host=args.url)
    print("Server metadata:", client.get_server_metadata())
    observation = {
        "observation/state": np.arange(8, dtype=np.float32) / 10,
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "prompt": "pick up the block",
    }
    actions = client.infer(observation)["actions"]
    print(f"Actions {actions.shape} {actions.dtype}")
    print(actions[0])
