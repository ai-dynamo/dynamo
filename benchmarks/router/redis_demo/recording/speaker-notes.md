# Global Priority Scheduling with Redis

*Aim for 90 seconds. Press Space between screens. Skip the optional views.*

### 1 · Local queues

**What good is VIP priority if only one frontend knows you’re waiting?**

Four Dynamo frontends share 16 CPU mock workers. Each frontend has its own queue. Frontend 1 can’t see the VIP on frontend 4, so a standard request goes first.

### 2 · Shared queue

We replayed the same AgentX traffic through one shared queue. Rust ranks workers. Redis checks priority and reserves KV space atomically. **Now the VIP goes first.**

### 3 · Replay

*Point to the last spike on the left.*

One VIP waited **4.5 seconds** for a worker. With Redis, the same request waited **under a second**.

### 4 · VIP latency

Across 796 VIPs, p95 time to first token fell **42%**. The median rose, so the gain is in the tail.

### 5 · Fairness

What about standard requests? We pinned sessions to frontends. Local p95 ranged from **6 to 77 seconds**. With Redis, all four were around **30 seconds**.

### 6 · KV overbooking

One last race. Worker 8 had room for one request. Two frontends booked it six microseconds apart.

How many workers exceeded their KV booking limit? **All 16 with local queues. Zero with Redis.**
