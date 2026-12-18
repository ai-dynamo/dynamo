# Global Priority Scheduling with Redis

Both deployments ran 64 AgentX requests per second for 120 seconds after 60 seconds of warmup at 96 requests per second. Each had 4 Dynamo frontends and 16 CPU Mocker workers. Each worker had 2,097,152 KV tokens and a 90% active prompt budget. The run used 5× AIS (GB300 TP2 model, no GPU) and added 10 ms per coordination hop.

| VIP latency | Local queues | Redis | Change |
|---|---:|---:|---:|
| p95 TTFT | 2,675.180 ms | 1,550.276 ms | -42.05% |
| p95 ITL | 20.340 ms | 18.838 ms | -7.38% |

TTFT runs from client submission to first text. ITL uses the mean time between tokens for each multi-token VIP request. Each percentile covers the full measured workload, including responses that finished after arrivals stopped.

## Recorded example

- Local used VIP `agentx:4e687509d3c9c0afa7cc8b884d120eeb0d79:19:-` on frontend 4 and standard request `agentx:5cbd632dae8626a5743d4a3ce38bd74ff9dc:47:-` on frontend 1.
- Redis used VIP `agentx:4e687509d3c9c0afa7cc8b884d120eeb0d79:19:-` on frontend 4 and standard request `agentx:5cbd632dae8626a5743d4a3ce38bd74ff9dc:47:-` on frontend 1.

The illustration prefers a reversal for the same VIP and standard request, then the same VIP, then separate examples. Ties use proximity to the midpoint of the local booking timeline.
Across the measured window, 796 of 796 VIPs were booked before at least one earlier standard request from another frontend. This count excludes warmup requests and ties in Redis commit order.
The local check reconstructs the active prompt blocks immediately before the standard booking. The Redis check uses the shared queue order at the time of the VIP booking. Counts include requests still waiting from warmup.

## Comparison checks

| Metric | Local queues | Redis |
|---|---:|---:|
| Completed requests | 7680 | 7680 |
| Errors | 0 | 0 |
| VIP requests | 796 | 796 |
| VIP requests with multiple tokens | 796 | 796 |
| Prompt cache hits by token (%) | 85.451 | 88.134 |
| Standard p95 TTFT (ms) | 64121.72 | 29737.939 |
| Completed requests/s during arrivals | 43.608 | 47.292 |
| Total seconds including drain | 195.7639 | 194.0699 |
| Peak booked prompt blocks on one worker | 38235 | 29491 |
| Budget per worker in blocks | 29491 | 29491 |

## KV overbooking

During the 120-second measurement, 16 of 16 workers exceeded their booking limit with replica sync. With Redis, 0 exceeded it. The limit was 29,491 unique active prompt blocks per worker. These counts measure reservations. Physical KV usage is measured separately.

At 23.839506 seconds, local worker 8 had 1,607 blocks left in its budget. Frontends 1 and 3 made bookings 6 µs apart. Together they exceeded the budget by 1,380 blocks.

- `agentx:a8fdbf3a66dd9a5c616d189bf04fc7f60b47:2:19` requested 1,495 blocks. Redis booked worker 15.
- `agentx:457a7bf22f9e6961870d5b356ab2bd780fff:15:-` requested 1,492 blocks. Redis booked worker 10.

Both runs used schedule fingerprint `16ba70fc7376cf6cd2f72122a198c31eac90b5fbb52832fc0244e72da7a39ac9`.
