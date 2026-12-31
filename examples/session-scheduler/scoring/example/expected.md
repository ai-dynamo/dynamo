# Score, minutes 1-7.4

## On-time shares

| Tier | Goal | Met | Admitted turns | Offered turns | Admitted users | Offered users | Users | Turns sent | Unfinished |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gold | 0.90 | NO | 0.667 | 0.667 | 0.000 | 0.000 | 1 | 3 | 0 |
| silver | 0.70 | yes | 0.833 | 0.429 | 0.667 | 0.000 | 4 | 7 | 0 |
| bronze | - | - | 0.000 | 0.000 | - | - | 1 | 2 | 0 |

The goal is judged on admitted turns. The user columns are the share of users who got the goal.

## Output

| Tier | On-time tokens a second | All tokens a second |
| --- | --- | --- |
| gold | 5 | 8 |
| silver | 8 | 16 |
| bronze | 0 | 0 |
| All | 13 | 24 |
| Weighted: gold 2, silver 1, bronze 0.5 | 18 | 31 |

Tokens of the turns sent in the window. On time is judged as for offered turns.

## Speed

| Tier | First token s, p50 / p90 / p99 | Token ms, p50 / p90 / p99 |
| --- | --- | --- |
| gold | 0.80 / 0.80 / 0.80 | 15.0 / 15.0 / 15.0 |
| silver | 0.70 / 200.80 / 200.80 | 15.0 / 15.0 / 15.0 |
| bronze | 230.00 / 230.00 / 230.00 | 250.0 / 250.0 / 250.0 |

## Promises

| Check | gold | silver | bronze |
| --- | --- | --- | --- |
| Wait limit s | 180 | 180 | 3,600 |
| New users | 1 | 4 | 1 |
| Refused before a first seat | 0 | 2 | 0 |
| Never let in | 0 | 1 | 0 |
| First try to seat s, p50 / p90 / longest | 0 / 0 / 0 | 150 / 150 / 200 | 229 / 229 / 229 |
| Accepted into the line | 1 | 3 | 1 |
| Accepted, but no seat within the limit | 0 (0.000) | 1 (0.333) | 0 (0.000) |
| Late or never from the first try, refusals included | 0.000 | 0.500 | 0.000 |
| Turns after being let in, over the limit | 0 of 3 | 1 of 4 | 0 of 0 |
| Longest wait for such a turn s | 4 | 305 | - |
| Such turns still waiting over the limit | 0 | 0 | 0 |
| Gave the seat to a waiting user | 0 | 1 | 0 |
| Whole run: longest time in line s | 0 | 304 | 229 |
| Whole run: the same, times the limit | 0.00 | 1.69 | 0.06 |
| Whole run: seated after 1.1 x the limit | 0 | 2 | 0 |
| Whole run: refused after being served | 0 | 0 | 0 |
| Turns owed | 0 | 2 | 0 |
| On-time share of turns offered and owed | 0.667 | 0.333 | 0.000 |

## Users with a bad experience, whole run

| What happened | Times | gold users | silver users | bronze users |
| --- | --- | --- | --- | --- |
| First seat after the wait limit, or never | 2 | 0 (0.000) | 2 (0.500) | 0 (0.000) |
| One turn refused 3 times or more | 1 | 0 (0.000) | 1 (0.250) | 0 (0.000) |
| Refused at the door after being served | 0 | 0 (0.000) | 0 (0.000) | 0 (0.000) |
| Gave its seat to another user, then waited 300 s or more | 1 | 0 (0.000) | 1 (0.250) | 0 (0.000) |
| Lost its seat and got it back within 5 s | 0 | 0 (0.000) | 0 (0.000) | 0 (0.000) |
| A sub-agent waited 60 s or more after its parent ended | 0 | 0 (0.000) | 0 (0.000) | 0 (0.000) |
| Came back and had to recompute more than half of its context | 1 | 0 (0.000) | 1 (0.250) | 0 (0.000) |
| A turn took over 2 times the target per token | 1 | 0 (0.000) | 0 (0.000) | 1 (1.000) |
| A request ended without a 200 | 1 | 0 (0.000) | 0 (0.000) | 1 (1.000) |
| Most turns in a row that were not on time | 6 | 1 (1.000) | 4 (1.000) | 1 (1.000) |

First seat after the wait limit, or never, worst:

- minute 1.8, silver: never let in, 335 s (`cp000003000000:made-up:session:root`)
- minute 3.3, silver: let in after 200 s in line (`cp000004000000:made-up:session:root`)

One turn refused 3 times or more, worst:

- minute 1.8, silver: refused 4 times (`cp000003000000:made-up:session:root`)

Gave its seat to another user, then waited 300 s or more, worst:

- minute 2.1, silver: 305 s to first token (`cp000001000000:made-up:session:root`)

Came back and had to recompute more than half of its context, worst:

- minute 2.1, silver: reused 1,000 of 9,000 tokens (`cp000001000000:made-up:session:root`)

A turn took over 2 times the target per token, worst:

- minute 1.2, bronze: 250 ms a token (`cp000005000000:made-up:session:root`)

A request ended without a 200, worst:

- minute 5.7, bronze: status 500 (`cp000005000000:made-up:session:root`)

Most turns in a row that were not on time, worst:

- minute 5.7, bronze: 2 turns (`cp000005000000:made-up:session:root`)
- minute 3.3, silver: 1 turns (`cp000004000000:made-up:session:root`)
- minute 1.8, silver: 1 turns (`cp000003000000:made-up:session:root`)
- minute 1.7, silver: 1 turns (`cp000002000000:made-up:session:root`)
- minute 2.1, silver: 1 turns (`cp000001000000:made-up:session:root`)
