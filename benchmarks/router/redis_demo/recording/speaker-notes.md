# Global Priority Scheduling with Redis

### Slide 1 · Priority

Why did the VIP lose? Frontend 1 couldn’t see frontend 4’s queue.

I gave all four frontends one Redis queue. **Now the VIP goes first.**

### Slide 2 · Replay

*Point to the last spike.* Same AgentX traffic, same 16 mock workers. VIP queue wait fell **47%** at p95.

### Slide 3 · Results

P95 time to first token fell **42%** for VIPs and **54%** for standard requests. The VIP median rose.

### Slide 4 · KV overbooking

Two frontends booked the same space six microseconds apart. Redis checks and reserves capacity atomically.

**Workers over the KV booking limit? All 16 locally. Zero with Redis.**
