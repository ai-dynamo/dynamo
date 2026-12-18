// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frontend ranks candidates from the latest observed counts. Redis owns
//! eligibility under the block cap, order across frontends and booking leases.
//! The common path is one EVALSHA on a multiplexed connection.

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use futures_util::StreamExt;
use parking_lot::Mutex;
use redis::{
    Script,
    aio::{ConnectionManager, ConnectionManagerConfig},
};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
    time::{Instant, sleep, timeout},
};
use uuid::Uuid;

const RPC_TIMEOUT: Duration = Duration::from_secs(5);
const LEASE_MS: u64 = 300_000;
const RENEW: Duration = Duration::from_millis(LEASE_MS / 2);

#[derive(Clone, Debug)]
pub struct RedisCandidate {
    pub worker: WorkerWithDpRank,
    pub active_requests: usize,
    pub device_blocks: usize,
    pub host_blocks: usize,
}

pub type RedisPicker = Arc<dyn Fn(&[RedisCandidate], usize) -> Option<usize> + Send + Sync>;
type Wake = (String, Instant);
type Waiters = Arc<Mutex<FxHashMap<String, oneshot::Sender<Wake>>>>;

#[derive(Clone)]
pub struct RedisAdmission(Arc<Partition>);

struct Partition {
    conn: ConnectionManager,
    script: Script,
    key: String,
    fe: u32,
    delay: Duration,
    cap: usize,
    picker: RedisPicker,
    counts: Mutex<(u64, FxHashMap<u64, usize>)>,
    waiters: Waiters,
    listener: JoinHandle<()>,
    inflight: AtomicUsize,
}

impl Drop for Partition {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

struct Ticket {
    id: String,
    request: String,
    priority: u32,
    blocks: usize,
}

#[derive(Deserialize)]
struct Reply {
    status: String,
    worker: Option<String>,
    revision: u64,
    pending: usize,
    ts_us: String,
    #[serde(default)]
    counts: FxHashMap<u64, usize>,
    #[serde(default)]
    events: Vec<Event>,
}

#[derive(Deserialize)]
struct Event {
    event: String,
    request: String,
    worker: Option<String>,
    fe: u32,
    priority: u32,
    blocks: usize,
}

enum Command {
    Prefill,
    Finish,
}

/// The only sender lives in the lease or the waiting caller. Dropping either
/// closes the channel and causes the per-request task to release its attempt.
pub struct RedisLease {
    pub worker: WorkerWithDpRank,
    pub attempt: String,
    tx: mpsc::UnboundedSender<Command>,
}

impl RedisLease {
    pub fn mark_prefill(&self) {
        let _ = self.tx.send(Command::Prefill);
    }

    pub fn finish(&self) {
        let _ = self.tx.send(Command::Finish);
    }
}

impl RedisAdmission {
    pub async fn new(
        url: &str,
        namespace: &str,
        delay_ms: u64,
        max_blocks: usize,
        picker: RedisPicker,
    ) -> Result<Self> {
        ensure!(
            !namespace.is_empty() && max_blocks > 0,
            "empty Redis partition or booking capacity"
        );
        let client = redis::Client::open(url)?;
        let config = ConnectionManagerConfig::new()
            .set_connection_timeout(Some(RPC_TIMEOUT))
            .set_response_timeout(Some(RPC_TIMEOUT));
        let mut conn = client.get_connection_manager_with_config(config).await?;
        let script = Script::new(include_str!("redis_admission.lua"));
        script.load_async(&mut conn).await?;
        let key = format!("dynamo:{{{namespace}}}");
        let waiters = Waiters::default();
        let listener = subscribe(client, format!("{key}:wake"), waiters.clone()).await?;
        Ok(Self(Arc::new(Partition {
            conn,
            script,
            key,
            fe: std::env::var("DYN_DEMO_FE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            delay: Duration::from_millis(delay_ms),
            cap: max_blocks,
            picker,
            counts: Mutex::default(),
            waiters,
            listener,
            inflight: AtomicUsize::new(0),
        })))
    }

    pub async fn admit(
        &self,
        request_id: &str,
        strict_priority: u32,
        block_count: usize,
        sequence_hashes: &[u64],
        mut candidates: Vec<RedisCandidate>,
    ) -> Result<RedisLease> {
        ensure!(!candidates.is_empty(), "no eligible workers");
        ensure!(
            candidates.iter().all(|r| r.worker.dp_rank == 0),
            "Redis demo requires DP=1 with rank zero"
        );
        ensure!(
            block_count <= self.0.cap && sequence_hashes.len() <= block_count,
            "invalid Redis request size"
        );
        let attempt = Uuid::new_v4().to_string();
        let ticket = Ticket {
            id: attempt.clone(),
            request: request_id.to_owned(),
            priority: strict_priority,
            blocks: block_count,
        };
        let ordered = self.0.rank(&mut candidates, block_count)?;
        let bytes: Vec<u8> = sequence_hashes
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let (tx, mut lifecycle) = mpsc::unbounded_channel();
        let (mut grant, rx) = oneshot::channel();
        let p = self.0.clone();
        // Register before sending. The channel retains a grant arriving before the
        // initial reply. The request task also survives a cancelled client RPC,
        // so a late admission cannot race a release on another connection.
        let (notify, wake) = oneshot::channel();
        p.waiters.lock().insert(attempt.clone(), notify);
        crate::demo::record("queue", request_id, None, strict_priority, block_count);
        tokio::spawn(async move {
            let result = p.select(&ticket, bytes, ordered, wake, &mut grant).await;
            p.waiters.lock().remove(&ticket.id);
            let booked = result.is_ok();
            if grant.send(result).is_ok() && booked {
                p.serve(&ticket, &mut lifecycle).await;
            }
            // One ordered release after finish, cancellation or failed delivery.
            if let Err(err) = p.rpc("release", &ticket, None).await {
                tracing::warn!(%err, request_id=%ticket.request, "retrying Redis release");
                if let Err(error) = p.rpc("release", &ticket, None).await {
                    tracing::error!(%error, request_id=%ticket.request, "Redis release failed, awaiting lease expiry");
                }
            }
        });
        let worker = rx.await.context("Redis admission task stopped")??;
        Ok(RedisLease {
            worker,
            attempt,
            tx,
        })
    }
}

async fn subscribe(
    client: redis::Client,
    channel: String,
    waiters: Waiters,
) -> Result<JoinHandle<()>> {
    let connect = || async {
        let mut sub = client.get_async_pubsub().await?;
        sub.subscribe(&channel).await?;
        Ok::<_, redis::RedisError>(sub)
    };
    let mut sub = timeout(RPC_TIMEOUT, connect()).await??;
    Ok(tokio::spawn(async move {
        loop {
            while let Some(message) = sub.on_message().next().await {
                if let Ok(payload) = message.get_payload::<String>()
                    && let Some((id, worker)) = payload.split_once(':')
                    && let Some(waiter) = waiters.lock().remove(id)
                {
                    let _ = waiter.send((worker.to_owned(), Instant::now()));
                }
            }
            loop {
                sleep(Duration::from_millis(500)).await;
                if let Ok(Ok(next)) = timeout(RPC_TIMEOUT, client.get_async_pubsub()).await {
                    sub = next;
                    if sub.subscribe(&channel).await.is_ok() {
                        break;
                    }
                }
            }
        }
    }))
}

impl Partition {
    fn rank(&self, candidates: &mut Vec<RedisCandidate>, blocks: usize) -> Result<Vec<String>> {
        {
            let counts = self.counts.lock();
            for row in candidates.iter_mut() {
                row.active_requests = counts
                    .1
                    .get(&row.worker.worker_id)
                    .copied()
                    .unwrap_or_default();
            }
        }
        let mut ordered = Vec::with_capacity(candidates.len());
        while !candidates.is_empty() {
            let i = (self.picker)(candidates, blocks)
                .filter(|i| *i < candidates.len())
                .context("invalid Redis picker result")?;
            ordered.push(candidates.remove(i).worker.worker_id.to_string());
        }
        Ok(ordered)
    }

    async fn select(
        &self,
        t: &Ticket,
        bytes: Vec<u8>,
        order: Vec<String>,
        mut wake: oneshot::Receiver<Wake>,
        grant: &mut oneshot::Sender<Result<WorkerWithDpRank>>,
    ) -> Result<WorkerWithDpRank> {
        let mut reply = self
            .rpc("admit", t, Some((bytes, serde_json::to_string(&order)?)))
            .await?;
        let mut renew_at = Instant::now() + RENEW;
        loop {
            match reply.status.as_str() {
                "booked" => {
                    let id = reply.worker.context("missing Redis worker")?;
                    ensure!(order.contains(&id), "ineligible Redis worker");
                    return Ok(WorkerWithDpRank::from_worker_id(id.parse()?));
                }
                "waiting" => {}
                "gone" => bail!("Redis booking expired"),
                other => bail!("unexpected Redis admission status: {other}"),
            }
            // Pub/sub handles normal grants. Jitter a slow safety check only
            // for lost notifications (e.g. a temporarily disconnected socket).
            let fallback = Duration::from_secs(15 + fastrand::u64(0..15));
            tokio::select! {
                _ = grant.closed() => bail!("Redis waiter cancelled"),
                notice = &mut wake => {
                    let (id,at)=notice.context("Redis grant listener stopped")?;
                    ensure!(order.contains(&id), "ineligible Redis grant");
                    if !self.delay.is_zero() {tokio::time::sleep_until(at+self.delay).await;}
                    return Ok(WorkerWithDpRank::from_worker_id(id.parse()?));
                },
                _ = sleep(fallback) => {}
            }
            if Instant::now() >= renew_at {
                let r = self.rpc("renew", t, None).await?;
                ensure!(r.status != "gone", "Redis waiter expired");
                renew_at = Instant::now() + RENEW;
            }
            reply = self.rpc("check", t, None).await?;
        }
    }

    async fn serve(&self, t: &Ticket, lifecycle: &mut mpsc::UnboundedReceiver<Command>) {
        let mut prefilled = false;
        loop {
            let op = match timeout(RENEW, lifecycle.recv()).await {
                Ok(Some(Command::Prefill)) if !prefilled => {
                    prefilled = true;
                    "prefill"
                }
                Ok(Some(Command::Prefill)) => continue,
                Ok(Some(Command::Finish) | None) => break,
                Err(_) => "renew",
            };
            match self.rpc(op, t, None).await {
                Ok(r) if r.status == "gone" => {
                    tracing::warn!(request_id=%t.request, "Redis lease already gone");
                    break;
                }
                Err(err) => {
                    tracing::error!(%err,op,request_id=%t.request,"Redis lifecycle update failed")
                }
                _ => {}
            }
        }
    }

    async fn hop(&self) {
        if !self.delay.is_zero() {
            sleep(self.delay).await;
        }
    }

    async fn rpc(&self, op: &str, t: &Ticket, submit: Option<(Vec<u8>, String)>) -> Result<Reply> {
        let (hashes, order) = submit.unwrap_or_else(|| (Vec::new(), "[]".into()));
        let mut command = self.script.key(&self.key);
        command
            .arg(op)
            .arg(&t.id)
            .arg(&t.request)
            .arg(self.fe)
            .arg(t.priority)
            .arg(t.blocks)
            .arg(hashes)
            .arg(order)
            .arg(self.cap)
            .arg(LEASE_MS);
        let mut conn = self.conn.clone();
        let inflight = if op == "admit" {
            self.inflight.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            0
        };
        let start = Instant::now();
        self.hop().await;
        let result = timeout(RPC_TIMEOUT, command.invoke_async::<Vec<u8>>(&mut conn)).await;
        self.hop().await;
        if op == "admit" {
            self.inflight.fetch_sub(1, Ordering::Relaxed);
        }
        let data = result??;
        let elapsed_us = start.elapsed().as_micros() as u64;
        let mut reply: Reply =
            serde_json::from_slice(&data).context("invalid Redis admission reply")?;
        let ts = reply.ts_us.parse::<u64>()?;
        if !reply.counts.is_empty() {
            let mut counts = self.counts.lock();
            if reply.revision >= counts.0 {
                *counts = (reply.revision, std::mem::take(&mut reply.counts));
            }
        }
        let mut grants = 0;
        for e in &reply.events {
            grants += usize::from(e.event == "book");
            let worker = e
                .worker
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(str::parse)
                .transpose()?;
            crate::demo::record_for(
                ts,
                e.fe,
                &e.event,
                &e.request,
                worker,
                e.priority,
                e.blocks,
                Some(reply.revision),
            );
        }
        tracing::info!(op,revision=reply.revision,elapsed_us,grants,inflight,pending=reply.pending,status=%reply.status,waiting=reply.status=="waiting","Redis admission rpc");
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn candidate(id: u64) -> RedisCandidate {
        RedisCandidate {
            worker: WorkerWithDpRank::from_worker_id(id),
            active_requests: 0,
            device_blocks: 0,
            host_blocks: 0,
        }
    }
    async fn pair(url: &str, cap: usize) -> Result<(RedisAdmission, RedisAdmission)> {
        let namespace = format!("scheduler-test-{}", Uuid::new_v4());
        let picker: RedisPicker = Arc::new(|rows, _| {
            rows.iter()
                .enumerate()
                .min_by_key(|(_, r)| r.active_requests)
                .map(|(i, _)| i)
        });
        let a = RedisAdmission::new(url, &namespace, 1, cap, picker.clone()).await?;
        let b = RedisAdmission::new(url, &namespace, 1, cap, picker).await?;
        Ok((a, b))
    }

    // Observe authoritative state before testing a race or a cancellation.
    async fn wait(fe: &RedisAdmission, queued: usize, active: usize) {
        let mut conn = fe.0.conn.clone();
        let root = &fe.0.key;
        timeout(Duration::from_secs(3), async {
            loop {
                let n: (usize, usize, usize) = redis::pipe()
                    .cmd("ZCARD")
                    .arg(format!("{root}:queue"))
                    .cmd("HLEN")
                    .arg(format!("{root}:owner"))
                    .cmd("HLEN")
                    .arg(format!("{root}:requests"))
                    .query_async(&mut conn)
                    .await
                    .unwrap();
                if n == (queued, active, queued + active) {
                    break;
                }
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn redis_two_frontends_priority_and_cancel() -> Result<()> {
        let Ok(url) = std::env::var("DYN_TEST_REDIS_URL") else {
            return Ok(());
        };
        let (a, b) = pair(&url, 1).await?;
        let submit = |fe: RedisAdmission, n: u64, priority| {
            tokio::spawn(async move {
                timeout(
                    Duration::from_secs(5),
                    fe.admit(&n.to_string(), priority, 1, &[n], vec![candidate(u64::MAX)]),
                )
                .await
                .unwrap()
                .unwrap()
            })
        };
        let mut left = submit(a.clone(), 1, 0);
        let mut right = submit(b.clone(), 2, 0);
        let (first, regular) = tokio::select! {
            lease=&mut left=>(lease.unwrap(),right),
            lease=&mut right=>(lease.unwrap(),left),
        };
        assert_eq!(first.worker.worker_id, u64::MAX);
        first.mark_prefill();
        wait(&a, 1, 1).await;
        let vip = submit(b.clone(), 3, 1);
        let cancelled = submit(a.clone(), 4, 2);
        wait(&a, 3, 1).await;
        cancelled.abort();
        let _ = cancelled.await;
        wait(&a, 2, 1).await;
        first.finish();
        first.finish();
        let vip = vip.await?;
        assert!(!regular.is_finished());
        drop(vip);
        drop(regular.await?);
        wait(&a, 0, 0).await;
        Ok(())
    }

    #[tokio::test]
    async fn redis_shared_prefix_releases_only_exclusive_blocks() -> Result<()> {
        let Ok(url) = std::env::var("DYN_TEST_REDIS_URL") else {
            return Ok(());
        };
        let (a, b) = pair(&url, 3).await?;
        let first = a.admit("a", 0, 2, &[0, 1], vec![candidate(3)]).await?;
        let sibling = timeout(
            Duration::from_secs(2),
            b.admit("b", 0, 2, &[0, 2], vec![candidate(3)]),
        )
        .await??;
        let other = a
            .admit("other", 0, 1, &[3], vec![candidate(3), candidate(4)])
            .await?;
        assert_eq!(other.worker.worker_id, 4);
        let used = |fe: RedisAdmission| async move {
            redis::cmd("HGET")
                .arg(format!("{}:used", fe.0.key))
                .arg("3")
                .query_async::<usize>(&mut fe.0.conn.clone())
                .await
                .unwrap()
        };
        assert_eq!(used(a.clone()).await, 3);
        drop(first);
        wait(&a, 0, 2).await;
        assert_eq!(used(a.clone()).await, 2);
        drop(sibling);
        drop(other);
        wait(&a, 0, 0).await;
        assert_eq!(used(a).await, 0);
        Ok(())
    }
}
