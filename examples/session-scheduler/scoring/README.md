<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Score a run

`score.py` checks one run, simulated or live, against the promises in its own policy file. Tier names,
goals, targets and wait limits all come from that file. It needs Python 3.9 or later and PyYAML.

## Try it

`example/` is a small made-up run with six users. From this folder:

```bash
python3 score.py --policy example/policy.yaml --requests example/requests.jsonl \
  --refusals example/refusals.jsonl --scheduler-logs example/scheduler \
  --schedule example/schedule.json --minutes 1-8 \
  --weights gold=2,silver=1,bronze=0.5 --out /tmp/score
diff /tmp/score/score.md example/expected.md
```

`diff` prints nothing when the report is the expected one. `python3 -m unittest test_score.py` checks
the same, and more.

What happens in the example, and where it shows:

| User | What happens | In the report |
|---|---|---|
| Gold | Three turns. A sub-agent's first token takes 4 s | Gold gets 0.667 of its turns on time and misses 0.90 |
| Silver 1 | Gives its seat to another user, then waits 305 s for a limit of 180 s | One turn over the limit |
| Silver 2 | Refused twice, then seated after 60 s in line | On time once let in, late as offered |
| Silver 3 | Refused four times and never let in | Never let in: 1. It owes two turns |
| Silver 4 | Waits 200 s in line | Accepted, but no seat within the limit |
| Bronze | 250 ms a token for a target of 100 ms. Its second turn fails | No turn on time |

## Options

| Option | Meaning |
|---|---|
| `--policy` | The policy file the run used |
| `--requests` | One record per turn |
| `--refusals` | Every offer, refusal and retry. Without it, refused turns are missing |
| `--scheduler-logs` | Folder with `scheduler.seat.jsonl` and `scheduler.refuse.jsonl`. The scheduler writes them when `DYN_SESSION_SCHEDULER_LOG_DIR` names a folder. Without them, the admitted columns and the checks of the wait limit are not recorded |
| `--schedule` | The users schedule, with its templates beside it. Adds the turns owed |
| `--minutes` | The minutes to score, 15-75 unless given. Leave out the start, while seats fill |
| `--weights` | What a token of each tier is worth, to add up the output |
| `--out` | Folder for `score.md` and `score.json` |

## Read the report

A user is a session with its sub-agents. A turn is one request. A refused turn and its retries are one
turn.

| Figure | Meaning |
|---|---|
| Admitted turns | On-time share of turns of users who have been let in, timed from when they were let in or later. **The goal is judged on this** |
| Offered turns | On-time share of all turns, timed from when they were first sent. Refused turns are in it |
| Admitted users, offered users | Share of users whose own turns met the goal |
| Unfinished | Turns with no first token when the run ended, and not late yet |
| Output | Tokens of the turns sent in the scored minutes: those on time, and all of them |
| Accepted, but no seat within the limit | Of the new users let into the line, those who did not get a seat in time |
| Late or never from the first try | The same for all new users, with the time they were being refused |
| Turns after being let in, over the limit | Waits that broke the promise to users who already had a seat |
| Longest time in line, times the limit | 1.00 is the promise. It covers the whole run, and users waiting to get a seat back |
| Turns owed | Turns users would have sent by now on a system without waits |

Read these together:

- Admitted high with offered low means that more users came than fit.
- "Accepted, but no seat within the limit" counts new users only. Users who lose their seat and wait to
  get it back show in the longest time in line.
- A user can be on time and still have a bad session. The last part lists the worst ones.

Compare two runs only over the same minutes, with the same users.

## Live runs

The command is the same. A live client records less than the simulator, so `score.py` fills it in:

| Missing in a live record | Taken from |
|---|---|
| Tier and parent session | The scheduler's logs. A user who never reached them needs `--schedule` |
| Why a turn was refused | The scheduler's refusal log. Refusals that are not in it were at the wait limit |
| One clock | The scheduler's clock is shifted by the time between a first try and the scheduler seeing it. The report prints the shift |

A live run cannot show how much of a context was recomputed: the client does not see it.

## What each user got

`score.py` needs promises, and most of its report needs the session scheduler's logs. `experience.py`
does not. It works from the request and refusal records that every scheduler writes, so it can compare
them. Tier names and targets come from the run's `promises.yaml`, or else its policy file.

```bash
python3 experience.py run example --minutes 1-8          # a table per tier, and the worst users
python3 experience.py compare RUN OTHER --minutes 15-75  # the same users on two or more runs
python3 experience.py user example cp000001              # everything that happened to one user
```

It takes the folder of a run. Refused users and users who were never served are in every figure, and
their wait runs to the end of the run, also when `--minutes` ends earlier. If the folder has no `schedule/`, users whose turns
never got through can be missing, and the report says so.

[Compare schedulers](../docs/compare-schedulers.md) explains the figures and shows a timeline.

## Not covered

- Why a turn was held. The dashboard in [`observability`](../observability/README.md) shows that.
- Runs of policies without the session scheduler's `tiers` section. Use `experience.py`, or give
  `score.py` the `promises.yaml` that the suite runner writes for the cell.
- Live records from any other client than the one that made the checked run. It writes the fields that
  `example/requests.jsonl` has, except `metadata` and `first_admission_reused_input_tokens`.
