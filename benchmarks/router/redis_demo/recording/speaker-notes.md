# Global Priority Scheduling with Redis

1. **Local queues.** Same AgentX traffic. Each deployment has four frontends and 16 CPU mock workers. Frontend 1 books a standard request while frontend 4 has a VIP waiting.
2. **Shared queue.** Rust ranks workers. Redis checks priority and capacity in one call. The same VIP jumps ahead of 1,381 standard requests.
3. **Replay.** Point to 1:53.6. A different VIP waited 4.46 seconds locally and 0.79 seconds with Redis.
4. **Results.** Across 796 VIPs, p95 time to first token fell 42%. P95 time between tokens fell 7.4%. Median time to first token rose from 118 to 253 ms.
5. **KV overbooking.** Worker 8 had room for one request. Two frontends booked it 6 microseconds apart. All 16 workers exceeded the 90% booking limit at least once. With Redis, zero did.
