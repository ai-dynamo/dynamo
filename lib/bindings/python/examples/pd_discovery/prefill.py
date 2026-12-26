# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mock prefill worker that finds decode workers in discovery and connects.

While it serves `prefill.generate`, it watches the runtime configs of the
decode workers. Each decode worker publishes its side-channel address in its
runtime config, so this worker reads it from discovery instead of asking the
decode worker. It connects to each new decode worker and drops the ones that
leave.
"""

import asyncio

import uvloop

from dynamo.runtime import DistributedRuntime, dynamo_worker

NAMESPACE = "pd-discovery"
SIDE_CHANNEL_KEY = "side_channel"
# Seconds for one connection attempt, so a stuck decode worker can't hang it.
CONNECT_TIMEOUT = 5.0
RETRY_INTERVAL = 2.0  # seconds between attempts

uvloop.install()


async def connect(decode_id: int, address: dict, my_id: int):
    """The operation to run against a new decode worker: connect to its server.

    Retries until the decode worker answers; the watch cancels it if the
    decode worker leaves first.
    """
    host, port = address["host"], address["port"]
    while True:
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                reader, writer = await asyncio.open_connection(host, port)
                try:
                    writer.write(f"hello from prefill {my_id:x}\n".encode())
                    await writer.drain()
                    reply = (await reader.readline()).decode().strip()
                finally:
                    writer.close()
            break
        except OSError as e:  # TimeoutError is an OSError
            print(f"prefill {my_id:x}: decode {decode_id:x} failed: {e!r}")
            await asyncio.sleep(RETRY_INTERVAL)
    print(f"prefill {my_id:x}: decode {decode_id:x} at {host}:{port} -> {reply!r}")


async def watch_decode_workers(runtime: DistributedRuntime, my_id: int):
    client = await runtime.endpoint(f"{NAMESPACE}.decode.generate").client()
    connections = {}  # decode instance ID -> (address, task connecting to it)
    async for configs in client.watch_runtime_configs():
        # Read the address each decode worker published in its runtime config.
        current = {}
        for decode_id, config in configs.items():
            if address := config.get_engine_specific(SIDE_CHANNEL_KEY):
                current[decode_id] = address

        for decode_id in connections.keys() - current.keys():
            address, task = connections.pop(decode_id)
            task.cancel()
            print(
                f"prefill {my_id:x}: decode {decode_id:x} at "
                f"{address['host']}:{address['port']} left"
            )

        # Connect in the background, so a slow decode worker holds up neither
        # the others nor the watch.
        for decode_id in current.keys() - connections.keys():
            address = current[decode_id]
            task = asyncio.create_task(connect(decode_id, address, my_id))
            connections[decode_id] = (address, task)


@dynamo_worker()
async def worker(runtime: DistributedRuntime):
    endpoint = runtime.endpoint(f"{NAMESPACE}.prefill.generate")
    my_id = endpoint.connection_id()

    async def generate_handler(request):
        yield f"prefilled by {my_id:x}: {request}"

    # Watch decode workers while serving prefill requests.
    await asyncio.gather(
        watch_decode_workers(runtime, my_id),
        endpoint.serve_endpoint(generate_handler),
    )


asyncio.run(worker())
