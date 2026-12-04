<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Serve an OpenPI policy through NVIDIA Dynamo

Run a client, a Dynamo frontend and a Physical Intelligence OpenPI server in three
processes. The client connects to Dynamo on port 8000. Dynamo opens a WebSocket
to the policy on port 8091 and relays the metadata, observations and actions. The
included CPU policy returns the first seven state values as one action.

## Set up the two environments

Start each terminal in the Dynamo repository root. For the frontend, use a Dynamo
environment with both the Python components and the Rust binding built from this
branch. See [Building from Source](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md).

For the policy and client, create a sibling OpenPI checkout with its own `.venv`.
These commands install the dependencies used by the CPU example. If you already
have a fully synced OpenPI checkout, use its path in the commands below.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git ../openpi
git -C ../openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
(
    cd ../openpi
    uv sync --frozen --package openpi-client --no-dev --python 3.11
    uv pip install --python .venv/bin/python --no-deps -e . 'typing-extensions>=4.12'
)
```

## Start the OpenPI server

In the first terminal, run the CPU policy in OpenPI's environment.

```bash
uv run --project ../openpi --no-sync python examples/openpi/server.py
```

To serve OpenPI's trained LIBERO checkpoint instead, use a fully synced OpenPI
environment and run the following command on a GPU host. The same client sends
the image, wrist image, state and prompt used by that policy.

```bash
cd ../openpi
GIT_LFS_SKIP_SMUDGE=1 uv run scripts/serve_policy.py --env LIBERO --port 8091
```

## Start the Dynamo frontend

In the second terminal, activate the Dynamo environment and start the HTTP frontend.
The engine URL includes the policy server's path. Stock OpenPI serves at `/`.
For vLLM-Omni, use `ws://127.0.0.1:8091/v1/realtime/robot/openpi`.

```bash
source .venv/bin/activate
python -m dynamo.frontend --http-host 127.0.0.1 --http-port 8000 \
    --direct --direct-backend openpi --engine-url ws://127.0.0.1:8091/ --model-name libero
```

## Send an observation through Dynamo

In the third terminal, use the OpenPI client to call the **frontend**. The client
reads the server's metadata before sending a MessagePack observation containing
NumPy arrays.

```bash
uv run --project ../openpi --no-sync python examples/openpi/client.py \
    --url 'ws://127.0.0.1:8000/v1/realtime/robot/openpi?model=libero'
```

The CPU policy produces the following output.

```text
Server metadata: {'policy': 'demo', 'action_dim': 7}
Actions (1, 7) float32
[0.  0.1 0.2 0.3 0.4 0.5 0.6]
```

The frontend accepts client messages up to 16 MiB. Repeat `--engine-url` to
serve replicas of the same policy. Dynamo selects one replica per client session.
If Dynamo cannot connect to the selected replica, the session closes with code 1011.
Dynamo probes each replica over WebSocket. A replica that fails a probe stays out of
rotation until it sends valid OpenPI metadata again.
