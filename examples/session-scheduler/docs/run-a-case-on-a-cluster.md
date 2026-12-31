<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run a case on a cluster

This page plays one of our test cases against real GPUs, scores it, and compares it with the simulated cell of the same name. The users, their turns and their hints are the same in both.

**We followed these steps once, for case A on GB200, with [wheels installed at start](deployment.md#for-development-install-wheels-at-start).** We had to adapt them to a shared cluster: [What has been tested](#what-has-been-tested) says how, and what has not run. The results are in [Live runs on GPUs](how-it-works.md#case-a).

It is written for any Kubernetes cluster with GB200 nodes that can run [the manifests](deployment.md#deploy-on-kubernetes). A run takes about 2 hours. Run all commands from `examples/session-scheduler`, with `kubectl` set to the namespace of the deployment.

Fill in what depends on your cluster:

| What | Where | Value |
| --- | --- | --- |
| Namespace | `kubectl config set-context --current --namespace=<namespace>` | One that has no other deployment of the scheduler, and no other Dynamo frontend. The manifests use fixed names, and a kustomize `namePrefix` does not rename all of them |
| Image | `images` in the overlay's `kustomization.yaml` | `<registry>/<repository>` and `<tag>` of [your image](deployment.md#build-the-image) |
| Model volume | `model-cache` in `kubernetes/base/deploy.yaml` | The claim that holds the model, if yours has another name |
| Nodes | `nodeSelector` and `tolerations` in `kubernetes/base/deploy.yaml` | The labels and taints of your GB200 nodes |
| RDMA networks | `kubernetes/components/gke-rdma`, and the device names in `kubernetes/base/deploy.yaml` and `mooncake.json` | Your network names. The component is for GKE: replace it on another platform |
| Node of the load client | `kubernetes/load-client.yaml` | Any node with 4 free CPUs and 16 GiB of memory. The pod tolerates the usual taints of GB200 nodes. Add yours if they differ |
| Volume of the load client | `storageClassName` in `kubernetes/load-client.yaml` | `<storage-class>`. Leave it out only if `kubectl get storageclass` marks a default, or the volume stays `Pending` |

## 1. Choose a case

| Case | What it asks | Overlay | Shared KV pool | Schedule | Simulated cell |
| --- | --- | --- | --- | --- | --- |
| A | Gold and silver fit, many bronze users fill the rest | `2p2d` | About 860 GB | `a-1663-s59` | `a-s59` |
| B | More silver users than fit, so they take turns | `2p2d` | About 860 GB | `b-1200-s59` | `b-s59` |
| C | Case A with little room for KV | `2p2d-small-pool` | About 170 GB | `a-1663-s59` | `c-s59` |
| A, twice the size | Does it scale? | `4p4d` | About 1.7 TB | `a-3326-s59` | `a-4p4d-s59` |

`2p2d` is 16 GPUs, and `4p4d` is 32. The policy in each overlay has the promises that the simulated cell has: 180 seconds of wait for `gold` and `silver`. For a cell with other promises, such as `b-wait600`, change `policy.yaml` as its entry under `policies` in [`suites.yaml`](../simulation/suites.yaml) says.

**The simulated pool holds what the policy says:** 610M tokens for A and B, 150M for C and 1,220M for the large one. The deployed pools of A, B and the large one hold about a third more, and that of C about a tenth: see [Size of the pool in tokens](deployment.md#size-of-the-pool-in-tokens).

`s59` is the seed. Seed 53 has expected results for these cases too, apart from the large one.

## 2. Make the schedule

Do this on your own machine. [Make the schedules](../simulation/README.md#make-the-schedules) shows how to download the traces.

```bash
RUN=runs/b-s59-cluster
mkdir -p $RUN/schedule
(cd simulation && python3 make_schedules.py --traces traces --inputs inputs b-1200-s59)
cp simulation/inputs/schedules/b-1200-s59/* $RUN/schedule/
```

The load client reads these files as they are. No conversion is needed.

The schedule is 2 hours long, and the score below reads minutes 15 to 75. To stop after 75 minutes with all users, change its end. Minutes 15 to 75 score the same:

```bash
python3 - $RUN/schedule/schedule.json <<'EOF'
import json, sys
schedule = json.load(open(sys.argv[1]))
schedule["horizon_s"] = 4500
json.dump(schedule, open(sys.argv[1], "w"))
EOF
```

For a shorter first try, cut the users too. This keeps one user in ten and stops after 10 minutes. It does not fill the pool, so use it to check the steps and not to judge the scheduler. The cut also gives the users other names, so do not compare it with a simulated cell:

```bash
python3 - $RUN/schedule/schedule.json <<'EOF'
import json, sys
schedule = json.load(open(sys.argv[1]))
schedule["horizon_s"] = 600
schedule["plan"] = schedule["plan"][::10]
json.dump(schedule, open(sys.argv[1], "w"))
EOF
```

## 3. Deploy with the scheduler's logs on

The scorer needs the scheduler's logs, and they are off by default. Add the last line below to the `components` list that the overlay's `kustomization.yaml` already has. **Do not add a second `components` list**: it replaces the first one without an error, and the workers then start without RDMA networks. The whole list is then:

```yaml
components:
- ../../../../../recipes/kustomize/components/dynamo-openapi
- ../../components/gke-rdma
- ../../components/scheduler-logs
```

Check the result before you deploy. This counts the RDMA networks of the workers, and should print 8 with the `gke-rdma` component:

```bash
kubectl kustomize --load-restrictor LoadRestrictionsNone kubernetes/overlays/2p2d |
  grep -c 'networking.gke.io.networks/rdma-'
```

Then [deploy the overlay](deployment.md#deploy-on-kubernetes), and send one turn as shown there. **Do all its steps.** Without step 3, the speed table, `kubectl kustomize` fails. If you install wheels at start, `requirements.vllm.txt` must be in the wheel folder too, or no container starts. That turn ends its own session, so it keeps no seat.

**Start each run from a fresh deployment.** KV and seats of an earlier run change the result. Delete the deployment, wait until all its pods are gone, and apply it again. That also empties the pool, because the prefill workers lend it their memory:

```bash
kubectl kustomize --load-restrictor LoadRestrictionsNone kubernetes/overlays/2p2d | kubectl delete -f -
kubectl get pods -w
```

Take the policy file from the cluster, so that the run is scored on what it really used:

```bash
kubectl get configmap session-scheduler-policy -o jsonpath='{.data.policy\.yaml}' > $RUN/policy.yaml
```

## 4. Start the load client

The client is `aiperf session-replay`, from the `session-scheduler` branch of [a fork of AIPerf](https://github.com/callanjfox/aiperf/tree/session-scheduler). [`load-client.yaml`](../kubernetes/load-client.yaml) runs it inside the cluster, at commit `c6bf23d7a`. It makes a volume and one pod. The pod installs the client and then waits for you:

```bash
kubectl apply -f kubernetes/load-client.yaml
kubectl wait --for=condition=Ready pod/load-client --timeout=10m
kubectl logs -f load-client          # until it says "waiting for /data/start"
```

Copy the schedule and the policy, and start:

```bash
kubectl cp $RUN/schedule load-client:/data/schedule
kubectl cp $RUN/policy.yaml load-client:/data/policy.yaml
kubectl exec load-client -- touch /data/start
```

The first turn goes out 3 minutes later, when every process has read the schedule. What the manifest sets:

| Setting | Why |
| --- | --- |
| `--shard 0/4` to `3/4` | Four processes share the users. Together they send what one would. For more, change the loop and the two places with a 4 |
| `--start-at` | One start time for all of them |
| `--hint-noise 0` | Exact hints, as in the simulated cell. **The client's default is 0.2**, which makes each hint up to 20% wrong |
| `--read-timeout-seconds 7200` | The client fails a request when the server sends nothing for this long. **Its default, 1,800 seconds, is too short.** `bronze` may wait 3,600 seconds here, ThunderAgent holds a turn for up to 1,800, and Duru has no limit |
| `--metrics-port` | Live metrics on ports 9400 to 9403, for the **Load client** row of the [dashboard](../observability/README.md#what-prometheus-must-scrape). Its panel **What agents are doing** needs `--metrics-per-agent`, which the manifest also sets |

A turn that gets a 429 is sent again after 2 seconds, then 4, up to every 30. [The client's guide](https://github.com/callanjfox/aiperf/blob/c6bf23d7a3cfd38a5f331de17d82db382840a918/docs/tutorials/session-replay.md) has all options, the headers it sends and the format of its records.

Watch the run on the dashboard, or count the finished turns:

```bash
kubectl exec load-client -- sh -c 'cat client/run.?.jsonl | wc -l'
```

## 5. Collect the records

The run is over when `/data/done` exists. It should say that 0 of 4 processes failed. If not, read `/data/client/run.<n>.log`.

```bash
kubectl exec load-client -- cat /data/done
kubectl cp load-client:/data/client $RUN/client
cat $RUN/client/run.[0-3].jsonl > $RUN/requests.jsonl
cat $RUN/client/run.[0-3].refusals.jsonl > $RUN/refusals.jsonl

FRONTEND=$(kubectl get pods -o name -l nvidia.com/dynamo-component-type=frontend)
kubectl logs $FRONTEND > $RUN/frontend.log
kubectl cp ${FRONTEND#pod/}:/scheduler-logs $RUN/scheduler
```

**Copy the scheduler's logs before you delete the deployment.** They are gone with the pod, also when it restarts on another node. For a run you cannot repeat, change the `scheduler-logs` volume in `kubernetes/components/scheduler-logs/patch-dgd.yaml` to one of your own claims. In a simulated run of case B they were about 280 MB, and in 75 live minutes of case A over 600 MB. If a copy breaks off, compress the files in the pod first.

The folder now has the names that a simulated cell has: `policy.yaml`, `schedule/`, `requests.jsonl`, `refusals.jsonl` and `scheduler/`.

Before the next run, remove the client and its volume with `kubectl delete -f kubernetes/load-client.yaml`. This deletes the records in the cluster. If you keep the volume, the next client finds the old `start` file and begins at once.

## 6. Check the run before you believe it

| Check | How | What you want |
| --- | --- | --- |
| The client kept up | The script below | Turns go out within a fraction of a second of when they were due. If not, use more processes |
| No turns failed | The script below | Only status 200, and 429 for turns that were still refused at the end |
| The engines run what the policy says | Compare `engine_and_cache` in `$RUN/policy.yaml` with the prefill worker's flags, as in [Engine flags](deployment.md#engine-flags) | The same three values. A difference gives wrong forecasts |
| The scheduler was on | `grep 'session scheduler enabled' $RUN/frontend.log` | One line. It lists all settings. Look right after you deploy, because Kubernetes drops the start of a long log |
| Nothing restarted | `kubectl get pods` | No restarts during the run. A frontend that restarts forgets all seats |
| The pool was clean | You made the deployment for this run | No other load before or during it |

```bash
python3 - $RUN/requests.jsonl <<'EOF'
import json, sys
from collections import Counter
rows = [json.loads(line) for line in open(sys.argv[1])]
late = sorted((row["arrival_time_ms"] - row["ready_at_ms"]) / 1000 for row in rows)
print("status:", dict(Counter(row["status"] for row in rows)))
print(f"sent late by: p50 {late[len(late) // 2]:.3f} s, p99 {late[len(late) * 99 // 100]:.3f} s, longest {late[-1]:.3f} s")
EOF
```

## 7. Score it, and compare it with the simulation

Score minutes 15 to 75, as for the simulated cells A, B and C. **For the 10 minute cut, use `--minutes 2-10` in all commands below.** It has no turns after that, so 15-75 gives an empty report:

```bash
python3 scoring/score.py --policy $RUN/policy.yaml --requests $RUN/requests.jsonl \
  --refusals $RUN/refusals.jsonl --scheduler-logs $RUN/scheduler \
  --schedule $RUN/schedule/schedule.json --minutes 15-75 \
  --weights gold=2,silver=1,bronze=0.5 --out $RUN/score
```

Then look at single users: a table per tier with the worst ones, and all that happened to one of them:

```bash
python3 scoring/experience.py run $RUN --minutes 15-75
python3 scoring/experience.py user $RUN <user>     # the start of a name in the first report, such as cp000154
```

[The scorer's guide](../scoring/README.md) explains both reports.

[`expected.json`](../simulation/expected.json) has the figures of the simulated cell, with the names that `$RUN/score/score.json` has. If you [ran the cell yourself](../simulation/README.md#run), compare the two user by user. The users have the same names in both, unless you cut the schedule:

```bash
python3 scoring/experience.py compare simulation/out/b-s59 $RUN --minutes 15-75
```

**Do not expect the same numbers.** The simulated engines use measured step times, not your hardware, and a live router asks about waiting sessions in a random order. Check the goals first, then the longest wait against the limit, then output. [Live runs on GPUs](how-it-works.md#live-runs-on-gpus) is an example of what a live run gave. If a tier misses its goal live but not in the simulation, start with the checks above, and then with [Troubleshooting](troubleshooting.md).

## What has been tested

With no GPU, on mock workers (`dynamo.mocker`):

- `make_schedules.py` made the schedules of cases A and B, and the client at this commit read both without a conversion.
- The client played the 10 minute cut of case B: 2,073 turns, all with status 200, sent at most 0.22 seconds late.
- The check in step 6, `score.py` and all three `experience.py` commands worked on its records.
- The script in `load-client.yaml` ran with its four processes and the full schedule of case B, stopped after 90 seconds. All four read the schedule in time, used 3.6 GB together, and served their metrics.

On GB200, once, with the published version: case A for 75 minutes, four client processes, 116,882 turns. The scores are from `score.py`.

Not tested:

- Cases B and C by these steps, and case A for more than its first 75 minutes.
- The manifests without changes. Our cluster is shared, so we renamed the objects, selected the frontend by the name of our deployment, wrote the scheduler's logs to our own volume, and ran the policy classes from a file with the latency targets added.
- An image built from this branch. The run installed the wheels at start.
- How many processes the full load of each case needs.
- The scrape of the client's metrics from inside a cluster.
