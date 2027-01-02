// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional vLLM FT capacity restoration. The supervisor owns placement,
//! fencing and routes. Only the controller sends FT orders.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, ValueEnum};
use futures::future::join_all;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::task::JoinSet;
use tracing::{debug, info, warn};

use crate::cli::{Cli, Member};
use crate::controller::{MAX_DURATION, Rank};
use crate::decision::Observation;
use crate::engine::{EngineFt, HttpEngine};
use crate::protocol::{EngineReport, EngineStatus, FtState, growth_request};
use crate::round::{RoundRecord, RoundStore, request_id};

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Mode {
    Off,
    Standby,
}

#[derive(Clone, Debug, Args)]
pub struct Options {
    /// Restore missing DP slots after a confirmed shrink (experimental).
    #[arg(long, value_enum, default_value = "off")]
    restore_capacity: Mode,
    /// Supervisor-owned atomic JSON inventory.
    #[arg(long)]
    standby_inventory: Option<PathBuf>,
    /// Bearer token for the standby launchers.
    #[arg(long)]
    launcher_token_file: Option<PathBuf>,
    /// Report a capacity deficit after this wait, but keep serving.
    #[arg(long, default_value = "15m", value_parser = humantime::parse_duration)]
    capacity_wait_timeout: Duration,
    #[arg(long, default_value = "8m", value_parser = humantime::parse_duration)]
    growth_timeout: Duration,
    #[arg(long, default_value = "30s", value_parser = humantime::parse_duration)]
    verify_timeout: Duration,
}

impl Options {
    pub fn enabled(&self) -> bool {
        self.restore_capacity == Mode::Standby
    }

    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.standby_inventory.is_some() == self.enabled()
                && self.launcher_token_file.is_some() == self.enabled(),
            "standby mode requires --standby-inventory and --launcher-token-file together"
        );
        for d in [
            self.capacity_wait_timeout,
            self.growth_timeout,
            self.verify_timeout,
        ] {
            ensure!(
                !d.is_zero() && d <= MAX_DURATION,
                "standby timeouts must be positive and at most one day"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Instance {
    uid: String,
    api: String,
    host: IpAddr,
    device: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    instance: Instance,
    launcher: String,
    fenced_uid: String,
    generation: u64,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Slot {
    instance: Instance,
    eligible: bool,
    #[serde(default)]
    candidate: Option<Candidate>,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Inventory {
    world: String,
    incarnation: String,
    revision: u64,
    valid_until: String,
    vllm_build: String,
    ft_scale_up: bool,
    rpc_port: u16,
    slots: Vec<Slot>,
    published_request_id: Option<String>,
}

fn endpoint(raw: &str) -> Result<Url> {
    let u = Url::parse(raw)?;
    ensure!(
        matches!(u.scheme(), "http" | "https")
            && u.host().is_some()
            && u.username().is_empty()
            && u.password().is_none()
            && u.query().is_none()
            && u.fragment().is_none()
            && u.path() == "/",
        "expected a direct endpoint without credentials, query or path"
    );
    Ok(u)
}

impl Inventory {
    fn read(options: &Options) -> Result<Self> {
        let path = options
            .standby_inventory
            .as_ref()
            .context("missing standby inventory")?;
        let inv: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(
            inv.ft_scale_up
                && !inv.vllm_build.trim().is_empty()
                && !inv.incarnation.trim().is_empty()
                && inv.rpc_port != 0
                && inv.slots.len() >= 2,
            "expected a qualified FT scale-up deployment"
        );
        ensure!(
            humantime::parse_rfc3339(&inv.valid_until)? > SystemTime::now(),
            "expired inventory"
        );
        let current: BTreeSet<_> = inv.slots.iter().map(|s| &s.instance.uid).collect();
        ensure!(
            current.len() == inv.slots.len(),
            "duplicate current identity"
        );
        let mut ids = BTreeSet::new();
        let mut endpoints = BTreeSet::new();
        let mut devices = BTreeSet::new();
        for slot in &inv.slots {
            let member = slot
                .candidate
                .as_ref()
                .map_or(&slot.instance, |c| &c.instance);
            ensure!(
                !member.uid.is_empty()
                    && ids.insert(&member.uid)
                    && !member.device.is_empty()
                    && devices.insert(&member.device)
                    && !member.host.is_unspecified()
                    && endpoints.insert(endpoint(&member.api)?.to_string()),
                "invalid or duplicate slot identity"
            );
            if let Some(c) = &slot.candidate {
                let url = endpoint(&c.launcher)?;
                ensure!(
                    url.scheme() == "https"
                        || url.host_str().is_some_and(|host| host
                            .trim_matches(['[', ']'])
                            .parse::<IpAddr>()
                            .is_ok_and(|ip| ip.is_loopback())),
                    "launcher requires HTTPS outside loopback"
                );
                ensure!(
                    c.fenced_uid == slot.instance.uid && !current.contains(&c.instance.uid),
                    "invalid replacement fence"
                );
            }
        }
        Ok(inv)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Growth {
    id: String,
    deadline: SystemTime,
    candidates: BTreeMap<u32, Candidate>,
    accepted: BTreeSet<u32>,
    started: BTreeSet<u32>,
    publishing: bool,
}

impl Growth {
    // No decision until every survivor is reachable and has acknowledged.
    fn observe(
        &mut self,
        survivors: &[u32],
        observations: &BTreeMap<u32, Observation>,
    ) -> Result<Option<bool>> {
        let mut completed = true;
        let mut observed = true;
        for &id in survivors {
            let Some(Observation::Report(report)) = observations.get(&id) else {
                observed = false;
                continue;
            };
            ensure!(
                report.id == Some(u64::from(id)) && report.status == EngineStatus::Healthy,
                "survivor {id} faulted during growth"
            );
            let ours = report.last_ft_request_id.as_deref() == Some(&self.id);
            match (&report.ft_state, ours) {
                (Some(FtState::Recovering), false) => bail!("concurrent recovery on rank {id}"),
                (Some(FtState::Failed), _) => {
                    bail!("rank {id} failed growth: {:?}", report.ft_error)
                }
                (Some(FtState::Completed), true) => {
                    self.accepted.insert(id);
                }
                (Some(FtState::Recovering), true) => {
                    self.accepted.insert(id);
                    completed = false;
                }
                _ => completed = false,
            }
        }
        if !observed || !survivors.iter().all(|id| self.accepted.contains(id)) {
            return Ok(None);
        }
        Ok(Some(completed))
    }
}

/// The full slot vector retains displaced instances across later shrinks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Capacity {
    version: u8,
    incarnation: String,
    build: String,
    rpc_port: u16,
    revision: u64,
    generation: u64,
    slots: Vec<Instance>,
    growth: Option<Growth>,
    verify_by: Option<SystemTime>,
    serving_restored_at: Option<SystemTime>,
    capacity_restored_at: Option<SystemTime>,
}

#[derive(Deserialize)]
struct Launcher {
    rank: u32,
    size: usize,
    pod_uid: String,
    state: String,
    request_id: Option<String>,
}

impl Launcher {
    fn idle(&self) -> bool {
        self.state == "standby" && self.request_id.as_deref().unwrap_or_default().is_empty()
    }
}

pub struct Standby {
    options: Options,
    world: String,
    client: Client,
    token: String,
    call_timeout: Duration,
    wake_timeout: Duration,
    state: Capacity,
    deficit_reported: bool,
    alerted: BTreeSet<u32>,
    bootstrap_matches: bool,
}

type Members = BTreeMap<u32, Rank>;

impl Standby {
    fn bootstrap(cli: &Cli, members: &BTreeMap<u32, Member>) -> Result<(Capacity, bool)> {
        let inv = Inventory::read(&cli.standby)?;
        ensure!(
            inv.world == cli.world && members.keys().copied().eq(0..inv.slots.len() as u32),
            "standby requires the complete contiguous baseline for this world"
        );
        // After a successful replacement the initial CLI endpoints are obsolete.
        let bootstrap_matches = members.iter().all(|(&id, member)| {
            let slot = &inv.slots[id as usize];
            slot.candidate.is_none()
                && endpoint(&slot.instance.api).is_ok_and(|url| url == member.url)
                && member.store_host == slot.instance.host.to_string()
        });
        let state = Capacity {
            version: 1,
            incarnation: inv.incarnation,
            build: inv.vllm_build,
            rpc_port: inv.rpc_port,
            revision: inv.revision,
            generation: 0,
            slots: inv.slots.into_iter().map(|s| s.instance).collect(),
            growth: None,
            verify_by: None,
            serving_restored_at: None,
            capacity_restored_at: None,
        };
        Ok((state, bootstrap_matches))
    }

    pub fn new(
        cli: &Cli,
        members: &BTreeMap<u32, Member>,
        last: Option<&RoundRecord>,
    ) -> Result<Self> {
        let options = cli.standby.clone();
        // A stale inventory must not hide a pending operation or reset its deadline.
        let pending = last
            .filter(|r| !r.escalated)
            .and_then(|r| r.capacity.as_deref())
            .filter(|c| c.growth.is_some());
        let (state, bootstrap_matches) = if let Some(saved) = pending {
            ensure!(
                members.keys().copied().eq(0..saved.slots.len() as u32),
                "incomplete baseline"
            );
            (saved.clone(), false)
        } else {
            Self::bootstrap(cli, members)?
        };
        let token = std::fs::read_to_string(
            options
                .launcher_token_file
                .as_ref()
                .context("missing token file")?,
        )?;
        ensure!(!token.trim().is_empty(), "empty launcher token");
        Ok(Self {
            bootstrap_matches,
            options,
            world: cli.world.clone(),
            client: crate::engine::direct_client()
                .retry(reqwest::retry::never())
                .build()?,
            token: token.trim().to_owned(),
            call_timeout: cli.call_timeout,
            wake_timeout: cli.wake_timeout,
            state,
            deficit_reported: false,
            alerted: BTreeSet::new(),
        })
    }

    fn engine(&self, slot: &Instance) -> Result<HttpEngine> {
        HttpEngine::new(
            self.client.clone(),
            &endpoint(&slot.api)?,
            self.call_timeout,
            self.wake_timeout,
        )
    }

    fn ranks(&self, ids: &[u32]) -> Result<Members> {
        ids.iter()
            .map(|&id| {
                let slot = self
                    .state
                    .slots
                    .get(id as usize)
                    .context("invalid journal rank")?;
                Ok((
                    id,
                    Rank {
                        engine: Arc::new(self.engine(slot)?),
                        store_host: slot.host.to_string(),
                    },
                ))
            })
            .collect()
    }

    pub(crate) fn initialize(&mut self, last: Option<&RoundRecord>) -> Result<Members> {
        if last.is_none_or(|r| r.escalated) {
            ensure!(
                self.bootstrap_matches,
                "initial ranks do not match inventory"
            );
        }
        let Some(record) = last else {
            return self.ranks(&(0..self.state.slots.len() as u32).collect::<Vec<_>>());
        };
        ensure!(record.world == self.world, "wrong world");
        if record.escalated {
            ensure!(
                record
                    .capacity
                    .as_ref()
                    .is_none_or(|c| c.incarnation != self.state.incarnation),
                "supervisor must restart the escalated world"
            );
            return self.ranks(&(0..self.state.slots.len() as u32).collect::<Vec<_>>());
        }
        let saved = record
            .capacity
            .as_deref()
            .context("cannot infer baseline from legacy round")?;
        ensure!(
            saved.version == 1
                && saved.incarnation == self.state.incarnation
                && saved.build == self.state.build
                && saved.rpc_port == self.state.rpc_port
                && saved.slots.len() == self.state.slots.len()
                && saved.revision <= self.state.revision,
            "incompatible journal or stale inventory"
        );
        ensure!(
            !record.survivors.is_empty() && record.survivors.windows(2).all(|w| w[0] < w[1]),
            "invalid survivor set"
        );
        if let Some(g) = &saved.growth {
            let missing = (0..saved.slots.len() as u32)
                .filter(|id| record.survivors.binary_search(id).is_err());
            ensure!(
                record.recovered
                    && !g.id.is_empty()
                    && !g.candidates.is_empty()
                    && g.candidates.keys().copied().eq(missing)
                    && g.candidates
                        .iter()
                        .all(|(&i, c)| c.fenced_uid == saved.slots[i as usize].uid
                            && c.generation == saved.generation)
                    && g.started.iter().all(|i| g.candidates.contains_key(i))
                    && g.accepted
                        .iter()
                        .all(|i| record.survivors.binary_search(i).is_ok()),
                "inconsistent growth journal"
            );
        }
        self.state = saved.clone();
        let ranks = self.ranks(&record.survivors)?;
        if !self.busy() {
            self.validate_round(&ranks)?;
        }
        Ok(ranks)
    }

    pub(crate) fn busy(&self) -> bool {
        self.state.growth.is_some()
    }

    pub(crate) fn snapshot(&self, shrinking: bool) -> Box<Capacity> {
        let mut state = self.state.clone();
        if shrinking {
            state.generation += 1;
            state.serving_restored_at = None;
            state.capacity_restored_at = None;
            state.verify_by = None;
        }
        Box::new(state)
    }

    pub(crate) fn committed(&mut self, state: &Capacity) {
        self.state = state.clone();
        self.deficit_reported = false;
    }

    fn inventory(&self) -> Result<Inventory> {
        let inv = Inventory::read(&self.options)?;
        ensure!(
            inv.world == self.world
                && inv.incarnation == self.state.incarnation
                && inv.revision >= self.state.revision
                && inv.rpc_port == self.state.rpc_port
                && inv.vllm_build == self.state.build
                && inv.slots.len() == self.state.slots.len(),
            "inventory changed world, profile or revision"
        );
        Ok(inv)
    }

    pub(crate) fn validate_round(&self, members: &Members) -> Result<()> {
        self.check_members(&self.inventory()?, members)
    }

    fn still_current(&self, previous: &Inventory) -> bool {
        self.inventory().is_ok_and(|next| {
            next.revision >= previous.revision
                && next.slots == previous.slots
                && next.published_request_id == previous.published_request_id
        })
    }

    fn check_members(&self, inv: &Inventory, members: &Members) -> Result<()> {
        for &id in members.keys() {
            let s = &inv.slots[id as usize];
            ensure!(
                s.instance == self.state.slots[id as usize] && s.candidate.is_none(),
                "active identity changed for rank {id}"
            );
        }
        Ok(())
    }

    fn save(&self, rounds: &dyn RoundStore, record: &mut RoundRecord) -> Result<()> {
        record.capacity = Some(Box::new(self.state.clone()));
        rounds.save(record)
    }

    async fn launcher(&self, id: u32, c: &Candidate) -> Result<Launcher> {
        let target = endpoint(&c.launcher)?.join(&format!("ranks/{id}"))?;
        let response = self
            .client
            .get(target)
            .bearer_auth(&self.token)
            .timeout(self.call_timeout)
            .send()
            .await?
            .error_for_status()?;
        ensure!(
            response.status().is_success(),
            "unexpected launcher response"
        );
        let reply: Launcher = response.json().await?;
        ensure!(
            reply.rank == id
                && reply.pod_uid == c.instance.uid
                && reply.size == self.state.slots.len(),
            "launcher identity mismatch for slot {id}"
        );
        Ok(reply)
    }

    fn ready(id: u32, report: &EngineReport) -> bool {
        report.id == Some(u64::from(id))
            && report.status == EngineStatus::Healthy
            && matches!(report.ft_state, None | Some(FtState::Completed))
    }

    async fn verify(
        &self,
        slots: &[(u32, &Instance)],
        survivors: &[u32],
        deadline: SystemTime,
    ) -> Result<bool> {
        let checks = slots.iter().map(|&(id, slot)| async move {
            let engine = self.engine(slot)?;
            let report = engine.status().await?;
            ensure!(Self::ready(id, &report), "rank {id} not ready");
            if let Some(g) = &self.state.growth
                && survivors.binary_search(&id).is_ok()
            {
                ensure!(
                    report.ft_state == Some(FtState::Completed)
                        && report.last_ft_request_id.as_ref() == Some(&g.id),
                    "lost growth receipt"
                );
            }
            engine.verify().await
        });
        let remaining = deadline
            .duration_since(SystemTime::now())
            .context("verification expired")?;
        let results = tokio::time::timeout(remaining, join_all(checks))
            .await
            .context("verification timed out")?;
        for ((id, _), result) in slots.iter().zip(results) {
            if let Err(err) = result {
                debug!(rank = id, error = %format!("{err:#}"), "rank verification pending");
                return Ok(false);
            }
        }
        Ok(true)
    }

    async fn verify_survivors(
        &mut self,
        members: &Members,
        rounds: &dyn RoundStore,
        record: &mut RoundRecord,
        now: SystemTime,
    ) -> Result<Option<Members>> {
        if self.state.verify_by.is_none() {
            self.state.verify_by = Some(now + self.options.verify_timeout);
            self.save(rounds, record)?;
        }
        let deadline = self
            .state
            .verify_by
            .context("missing verification deadline")?;
        let slots: Vec<_> = members
            .keys()
            .map(|&id| (id, &self.state.slots[id as usize]))
            .collect();
        if self.verify(&slots, &record.survivors, deadline).await? {
            ensure!(SystemTime::now() < deadline, "late survivor verification");
            self.state.serving_restored_at = Some(SystemTime::now());
            self.state.verify_by = None;
            self.save(rounds, record)?;
            info!(active = members.len(), "verified reduced service");
        }
        Ok(None)
    }

    pub(crate) async fn tick(
        &mut self,
        members: &Members,
        observations: &BTreeMap<u32, Observation>,
        rounds: &dyn RoundStore,
        epoch: u64,
        seq: &mut u64,
        wakes: &mut JoinSet<()>,
    ) -> Result<Option<Members>> {
        let now = SystemTime::now();
        if let Some(g) = &self.state.growth {
            ensure!(now < g.deadline, "growth {} timed out", g.id);
            ensure!(
                g.publishing || self.state.verify_by.is_none_or(|t| now < t),
                "growth verification timed out"
            );
        }
        let reduced = members.len() < self.state.slots.len();
        let mut record = if reduced {
            let mut record = rounds.last()?.context("missing shrink record")?;
            // An interrupted retry did not change the already-confirmed topology.
            if !record.recovered && record.removed.is_empty() && !self.busy() {
                record.recovered = true;
                self.save(rounds, &mut record)?;
            }
            ensure!(record.recovered && !record.escalated, "unconfirmed shrink");
            if !self.busy() && self.state.serving_restored_at.is_none() {
                return self
                    .verify_survivors(members, rounds, &mut record, now)
                    .await;
            }
            Some(record)
        } else {
            None
        };
        let progress = if let (Some(g), Some(r)) = (&mut self.state.growth, &mut record) {
            let count = g.accepted.len();
            let progress = g.observe(&r.survivors, observations)?;
            if g.accepted.len() != count {
                self.save(rounds, r)?;
            }
            progress
        } else {
            None
        };
        let inv = match self.inventory() {
            Ok(inv) => inv,
            Err(err) => {
                if !self.deficit_reported {
                    warn!(%err, "cannot use standby inventory");
                    self.deficit_reported = true;
                }
                return Ok(None);
            }
        };
        self.check_members(&inv, members)?;
        if self.state.revision != inv.revision {
            self.state.revision = inv.revision;
            if let Some(r) = &mut record {
                self.save(rounds, r)?;
            }
        }
        if !self.busy() {
            for (&id, rank) in members {
                if inv.slots[id as usize].eligible {
                    self.alerted.remove(&id);
                } else if self.alerted.insert(id) {
                    warn!(rank = id, "device alert; checking for engine fault");
                    rank.spawn_wake(id, wakes);
                }
            }
        }
        let Some(mut record) = record else {
            return Ok(None);
        };
        if self.busy() {
            ensure!(
                inv.slots.iter().all(|s| s.eligible),
                "placement quarantined during growth"
            );
            let Some(completed) = progress else {
                return Ok(None);
            };
            return self.advance(&inv, completed, rounds, &mut record).await;
        }

        if !self.deficit_reported
            && self
                .state
                .serving_restored_at
                .context("missing survivor verification")?
                .elapsed()
                .unwrap_or_default()
                >= self.options.capacity_wait_timeout
        {
            warn!(
                active = members.len(),
                "still waiting for replacement capacity"
            );
            self.deficit_reported = true;
        }
        if inv.slots.iter().any(|s| !s.eligible) {
            return Ok(None);
        }
        let mut candidates = BTreeMap::new();
        for (idx, slot) in inv.slots.iter().enumerate() {
            let id = idx as u32;
            if members.contains_key(&id) {
                continue;
            }
            let Some(c) = &slot.candidate else {
                return Ok(None);
            };
            ensure!(
                slot.instance == self.state.slots[idx],
                "wrong displaced instance"
            );
            if c.generation != self.state.generation {
                return Ok(None);
            }
            candidates.insert(id, c.clone());
        }
        let inspections = candidates.iter().map(|(&id, c)| self.launcher(id, c));
        for reply in join_all(inspections).await {
            let Ok(reply) = reply else { return Ok(None) };
            if !reply.idle() {
                return Ok(None);
            }
        }
        // Preparation can take several polls' worth of time. Recheck before
        // crossing the point after which the survivors may have an order.
        let ready = join_all(members.iter().map(|(&id, r)| async move {
            r.engine.status().await.is_ok_and(|s| Self::ready(id, &s))
        }))
        .await;
        if !ready.into_iter().all(|v| v) || !self.still_current(&inv) {
            return Ok(None);
        }
        *seq += 1;
        let id = request_id(&self.world, epoch, *seq);
        let deadline = SystemTime::now() + self.options.growth_timeout;
        self.state.growth = Some(Growth {
            id: id.clone(),
            deadline,
            candidates,
            accepted: BTreeSet::new(),
            started: BTreeSet::new(),
            publishing: false,
        });
        self.save(rounds, &mut record)?;
        ensure!(
            SystemTime::now() < deadline,
            "deadline elapsed before growth dispatch"
        );
        let body = growth_request(&id, self.state.slots.len());
        let sends = members.keys().map(|&rank| {
            let body = &body;
            let engine = self.engine(&self.state.slots[rank as usize]);
            async move {
                let accepted = engine?.send_growth(body).await?;
                Ok::<_, anyhow::Error>(accepted.then_some(rank))
            }
        });
        let receipts = join_all(sends).await;
        let growth = self.state.growth.as_mut().context("missing growth")?;
        for receipt in receipts {
            if let Some(rank) = receipt? {
                growth.accepted.insert(rank);
            }
        }
        info!(%id, accepted = ?growth.accepted, "growth dispatched");
        self.save(rounds, &mut record)?;
        Ok(None)
    }

    async fn advance(
        &mut self,
        inv: &Inventory,
        completed: bool,
        rounds: &dyn RoundStore,
        record: &mut RoundRecord,
    ) -> Result<Option<Members>> {
        let mut g = self.state.growth.clone().context("missing growth")?;
        let master = self.state.slots[record.survivors[0] as usize].host;
        let mut target = self.state.slots.clone();
        let mut pending = Vec::new();
        for (&id, c) in &g.candidates {
            let slot = &inv.slots[id as usize];
            let published = g.publishing && slot.instance == c.instance && slot.candidate.is_none();
            ensure!(
                published
                    || (slot.instance == self.state.slots[id as usize]
                        && slot.candidate.as_ref() == Some(c)),
                "replacement lost or quarantined for slot {id}"
            );
            target[id as usize] = c.instance.clone();
        }
        let inspections = g.candidates.iter().map(|(&id, c)| self.launcher(id, c));
        let statuses = join_all(inspections).await;
        for ((&id, c), status) in g.candidates.iter().zip(statuses) {
            let launcher = match status {
                Ok(status) => status,
                Err(err) if err.is::<reqwest::Error>() => return Ok(None),
                Err(err) => return Err(err),
            };
            if launcher.idle() && !g.publishing && !g.started.contains(&id) {
                pending.push((id, c));
            } else if launcher.state == "started" && launcher.request_id.as_ref() == Some(&g.id) {
                g.started.insert(id);
            } else {
                bail!("replacement {id} exited or belongs to a different launch");
            }
        }
        if self.state.growth.as_ref() != Some(&g) {
            self.state.growth = Some(g.clone());
            self.save(rounds, record)?;
        }
        if !pending.is_empty() {
            ensure!(
                SystemTime::now() < g.deadline,
                "growth deadline before launch"
            );
            if !self.still_current(inv) {
                return Ok(None);
            }
            let launches = pending.into_iter().map(|(id, c)| {
                let payload = json!({
                    "pod_uid": c.instance.uid, "request_id": g.id,
                    "master_ip": master, "rpc_port": self.state.rpc_port
                });
                let this = &*self;
                async move {
                    let url = endpoint(&c.launcher)?.join(&format!("ranks/{id}"))?;
                    let response = this
                        .client
                        .post(url)
                        .timeout(this.call_timeout)
                        .bearer_auth(&this.token)
                        .json(&payload)
                        .send()
                        .await;
                    if let Ok(reply) = response {
                        ensure!(
                            !reply.status().is_client_error(),
                            "launcher refused slot {id}"
                        );
                    }
                    Ok::<_, anyhow::Error>(())
                }
            });
            for result in join_all(launches).await {
                result?;
            }
            return Ok(None);
        }
        if !completed {
            return Ok(None);
        }
        let slots: Vec<_> = target
            .iter()
            .enumerate()
            .map(|(id, s)| (id as u32, s))
            .collect();
        if !g.publishing {
            if self.state.verify_by.is_none() {
                self.state.verify_by = Some(SystemTime::now() + self.options.verify_timeout);
                self.save(rounds, record)?;
            }
            let deadline = self
                .state
                .verify_by
                .context("missing verification deadline")?
                .min(g.deadline);
            ensure!(
                SystemTime::now() < deadline,
                "growth verification timed out"
            );
            if !self.verify(&slots, &record.survivors, deadline).await? {
                return Ok(None);
            }
            ensure!(SystemTime::now() < deadline, "late growth verification");
            if !self.still_current(inv) {
                return Ok(None);
            }
            g.publishing = true;
            info!(request_id = %g.id, "verified all ranks; waiting for supervisor route publication");
            self.state.growth = Some(g);
            self.save(rounds, record)?;
            return Ok(None);
        }
        if inv.published_request_id.as_deref() != Some(&g.id) {
            return Ok(None);
        }
        ensure!(
            inv.slots
                .iter()
                .zip(&target)
                .all(|(s, t)| s.instance == *t && s.candidate.is_none()),
            "published topology does not match growth"
        );
        // A launcher may stay alive after its engine fails during publication.
        ensure!(
            self.verify(&slots, &record.survivors, g.deadline).await?,
            "published membership failed verification"
        );
        ensure!(SystemTime::now() < g.deadline, "late publication");
        if !self.still_current(inv) {
            return Ok(None);
        }
        self.alerted.clear();
        self.state.slots = target;
        self.state.generation += 1;
        self.state.growth = None;
        self.state.verify_by = None;
        self.state.capacity_restored_at = Some(SystemTime::now());
        record.survivors = (0..self.state.slots.len() as u32).collect();
        self.save(rounds, record)?;
        info!(request_id = %g.id, active = record.survivors.len(), "full capacity restored");
        Ok(Some(self.ranks(&record.survivors)?))
    }
}
