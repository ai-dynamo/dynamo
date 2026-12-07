// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered entitlement and standalone service accounting from logical output progress.

use super::{DuruError, Result, calibration::Calibration, events::*};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

#[derive(Default)]
struct Group {
    entitlement: f64,
    work: f64,
    invalid: bool,
    agents: HashMap<String, usize>,
    member_agents: HashSet<String>,
    programs: HashSet<String>,
    closing: bool,
    workers: usize,
}
struct Request {
    root: String,
    agent: String,
    program: String,
    arrival: f64,
    active: bool,
    worker: bool,
    prompt: usize,
    returned_tokens: usize,
    // Solo context frontier after the last credited forward pass.
    solo_context: usize,
    lookahead: Option<f64>,
}
impl Request {
    fn check_identity(&self, id: &Identity) -> Result<()> {
        if id.root.as_ref().is_some_and(|root| root != &self.root)
            || id.agent.as_ref().is_some_and(|agent| agent != &self.agent)
        {
            return Err(DuruError("worker identity mismatch".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct RequestScore {
    pub root: String,
    pub agent: String,
    pub program_id: String,
    pub arrival: f64,
    #[serde(rename = "U")]
    pub measured: Option<f64>,
    pub score: Option<f64>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct Snapshot {
    pub schema: u32,
    pub sequence: u64,
    pub observation_time: f64,
    pub requests: HashMap<String, RequestScore>,
    pub programs: HashMap<String, Option<f64>>,
    #[serde(skip)]
    pub program_priorities: HashMap<String, (f64, f64)>,
    #[serde(skip)]
    pub(crate) admission_alpha: Option<f64>,
    #[serde(rename = "E")]
    pub entitlement: HashMap<String, f64>,
    #[serde(rename = "W")]
    pub work: HashMap<String, f64>,
    /// Raw accepted worker steps, including recomputation.
    pub accepted_steps: usize,
    /// Outputs produced by workers, including attempts discarded before delivery.
    pub output_tokens: usize,
}
impl Snapshot {
    pub fn fresh(&self, now: f64) -> bool {
        self.sequence > 0 && now >= self.observation_time && now - self.observation_time <= 2.0
    }
}

pub struct Book {
    capacity: usize,
    calibration: Calibration,
    groups: HashMap<String, Group>,
    active_roots: HashSet<String>,
    requests: HashMap<String, Request>,
    active_requests: HashSet<String>,
    programs: HashMap<String, (String, String)>,
    program_active: HashMap<String, usize>,
    agent_roots: HashMap<String, String>,
    costs: HashMap<(Phase, usize, usize, usize), Option<f64>>,
    last: Option<f64>,
    accepted_steps: usize,
    output_tokens: usize,
}
impl Book {
    pub fn new(capacity: usize, calibration: Calibration) -> Result<Self> {
        if capacity == 0 {
            return Err(DuruError("capacity must be positive".into()));
        }
        calibration.validate(&calibration.runtime_contract)?;
        Ok(Self {
            capacity,
            calibration,
            groups: HashMap::new(),
            active_roots: HashSet::new(),
            requests: HashMap::new(),
            active_requests: HashSet::new(),
            programs: HashMap::new(),
            program_active: HashMap::new(),
            agent_roots: HashMap::new(),
            costs: HashMap::new(),
            last: None,
            accepted_steps: 0,
            output_tokens: 0,
        })
    }
    pub fn advance(&mut self, now: f64) -> Result<()> {
        if !now.is_finite() || self.last.is_some_and(|last| now < last) {
            return Err(DuruError("accounting time regressed".into()));
        }
        if let Some(last) = self.last {
            let roots = self.active_roots.len();
            if roots > 0 {
                let share = self.capacity as f64 / roots as f64;
                for root in &self.active_roots {
                    let g = self.groups.get_mut(root).unwrap();
                    g.entitlement += (now - last) * (g.agents.len() as f64).min(share);
                }
            }
        }
        self.last = Some(now);
        Ok(())
    }
    pub fn apply(&mut self, at: f64, event: EventData) -> Result<()> {
        if self.last.is_some_and(|last| at < last) {
            return Err(DuruError("late accounting event".into()));
        }
        match event {
            EventData::RequestArrived {
                request_id,
                program_id,
                root,
                agent,
                prompt_tokens,
                standalone_cached_tokens,
            } => {
                if standalone_cached_tokens > prompt_tokens {
                    return Err(DuruError(
                        "standalone cached prefix exceeds prompt length".into(),
                    ));
                }
                if request_id.is_empty()
                    || root.is_empty()
                    || agent.is_empty()
                    || program_id.is_empty()
                    || prompt_tokens == 0
                    || self.requests.contains_key(&request_id)
                    || self.requests.len() >= MAX_IDENTITIES
                    || self.agent_roots.get(&agent).is_some_and(|r| r != &root)
                    || self
                        .programs
                        .get(&program_id)
                        .is_some_and(|id| id != &(root.clone(), agent.clone()))
                    || self.groups.get(&root).is_some_and(|g| g.closing)
                {
                    return Err(DuruError(
                        "invalid, reused or inconsistent request identity".into(),
                    ));
                }
                self.advance(at)?;
                self.active_roots.insert(root.clone());
                self.active_requests.insert(request_id.clone());
                let g = self.groups.entry(root.clone()).or_default();
                *g.agents.entry(agent.clone()).or_default() += 1;
                g.member_agents.insert(agent.clone());
                g.programs.insert(program_id.clone());
                self.agent_roots.insert(agent.clone(), root.clone());
                self.programs
                    .insert(program_id.clone(), (root.clone(), agent.clone()));
                *self.program_active.entry(program_id.clone()).or_default() += 1;
                self.requests.insert(
                    request_id,
                    Request {
                        root,
                        agent,
                        program: program_id,
                        arrival: at,
                        active: true,
                        worker: false,
                        prompt: prompt_tokens,
                        returned_tokens: 0,
                        // Even a fully matching prompt needs the last token's logits.
                        solo_context: standalone_cached_tokens.min(prompt_tokens - 1),
                        lookahead: self
                            .calibration
                            .next_five_from(prompt_tokens, standalone_cached_tokens),
                    },
                );
            }
            EventData::RequestDispatched { request_id } => {
                let r = self
                    .requests
                    .get_mut(&request_id)
                    .ok_or_else(|| DuruError("dispatch without arrival".into()))?;
                if !r.worker {
                    r.worker = true;
                    self.groups.get_mut(&r.root).unwrap().workers += 1;
                }
            }
            EventData::RequestDispatchRejected { request_id } => self.acknowledge(
                &Identity {
                    client_request_id: request_id,
                    root: None,
                    agent: None,
                },
                at,
            )?,
            EventData::RequestCompleted { request_id }
            | EventData::RequestCancelled { request_id }
            | EventData::RequestFailed { request_id } => {
                self.advance(at)?;
                if let Some(r) = self.requests.get_mut(&request_id)
                    && r.active
                {
                    r.active = false;
                    self.active_requests.remove(&request_id);
                    let active = self.program_active.get_mut(&r.program).unwrap();
                    *active -= 1;
                    if *active == 0 {
                        self.program_active.remove(&r.program);
                    }
                    let g = self.groups.get_mut(&r.root).unwrap();
                    let n = g.agents.get_mut(&r.agent).unwrap();
                    *n -= 1;
                    if *n == 0 {
                        g.agents.remove(&r.agent);
                    }
                    if g.agents.is_empty() {
                        self.active_roots.remove(&r.root);
                    }
                    if !r.worker {
                        self.requests.remove(&request_id);
                    }
                }
            }
            EventData::AgentEnd { program_id } => {
                if let Some((root, _)) = self.programs.get(&program_id) {
                    if self.program_active.contains_key(&program_id) {
                        return Err(DuruError("program ended with active requests".into()));
                    }
                    self.groups
                        .get_mut(root)
                        .unwrap()
                        .programs
                        .remove(&program_id);
                    self.programs.remove(&program_id);
                }
            }
            EventData::AgentGroupEnd { root } => {
                self.advance(at)?;
                if let Some(g) = self.groups.get_mut(&root) {
                    if !g.agents.is_empty() {
                        return Err(DuruError("group ended with active requests".into()));
                    }
                    g.closing = true;
                }
                self.release(&root);
            }
            EventData::OutputProgress {
                request_id,
                output_tokens,
            } => {
                self.returned(&request_id, output_tokens)?;
            }
            EventData::AcceptedOutput { steps } => {
                for step in steps {
                    self.accepted(step)?;
                }
            }
            EventData::WorkerRequestFinished { requests } => {
                for id in requests {
                    self.acknowledge(&id, at)?;
                }
            }
            EventData::Header { .. } | EventData::StreamEnd | EventData::Watermark => {}
        }
        Ok(())
    }
    fn accepted(&mut self, step: Work) -> Result<()> {
        if !step.accepted {
            return Ok(());
        }
        let Some(request) = self.requests.get(&step.identity.client_request_id) else {
            // Direct worker traffic is outside the router's accounting domain.
            return Ok(());
        };
        request.check_identity(&step.identity)?;
        self.accepted_steps += 1;
        self.output_tokens += step.generated_tokens;
        Ok(())
    }
    fn returned(&mut self, id: &str, total: usize) -> Result<()> {
        let request = self
            .requests
            .get_mut(id)
            .ok_or_else(|| DuruError(format!("unjoined output progress for {id}")))?;
        if total <= request.returned_tokens {
            return Ok(());
        }
        if !request.active {
            return Err(DuruError(format!(
                "new output after terminal callback for {id}"
            )));
        }
        let group = self.groups.get_mut(&request.root).unwrap();
        // A failed attempt can generate output that never reaches the logical
        // stream. Only the observed response frontier earns standalone service.
        for _ in request.returned_tokens..total {
            loop {
                let shape = self
                    .calibration
                    .solo_iteration(request.prompt, request.solo_context)
                    .ok_or_else(|| DuruError("standalone context overflow".into()))?;
                if self.costs.len() >= 32768 {
                    self.costs.clear();
                }
                let (phase, p, d, k) = shape;
                match self
                    .costs
                    .entry(shape)
                    .or_insert_with(|| self.calibration.cost(phase, p, d, k))
                {
                    Some(cost) => group.work += *cost,
                    None => group.invalid = true,
                }
                request.solo_context = k;
                if k >= request.prompt {
                    break;
                }
            }
        }
        request.returned_tokens = total;
        Ok(())
    }
    fn acknowledge(&mut self, id: &Identity, at: f64) -> Result<()> {
        // A terminal acknowledgement is idempotent, including after group cleanup.
        let Some(r) = self.requests.get_mut(&id.client_request_id) else {
            return Ok(());
        };
        r.check_identity(id)?;
        let root = r.root.clone();
        if r.worker {
            r.worker = false;
            self.groups.get_mut(&root).unwrap().workers -= 1;
        }
        if !r.active {
            self.requests.remove(&id.client_request_id);
        }
        if self.groups[&root].closing {
            self.advance(at)?;
            self.release(&root);
        }
        Ok(())
    }
    fn release(&mut self, root: &str) {
        if !self
            .groups
            .get(root)
            .is_some_and(|g| g.closing && g.workers == 0 && g.agents.is_empty())
        {
            return;
        }
        let g = self.groups.remove(root).unwrap();
        for agent in g.member_agents {
            self.agent_roots.remove(&agent);
        }
        for program in g.programs {
            self.programs.remove(&program);
        }
    }
    pub fn snapshot(&mut self, at: f64, sequence: u64) -> Result<Snapshot> {
        self.advance(at)?;
        let measured = |g: &Group| {
            if !g.invalid && g.work > 0.0 {
                let value = g.entitlement / g.work;
                value.is_finite().then_some(value)
            } else {
                None
            }
        };
        let requests: HashMap<String, RequestScore> = self
            .active_requests
            .iter()
            .map(|id| {
                let r = &self.requests[id];
                let g = &self.groups[&r.root];
                let u = measured(g);
                let score = if g.work > 0.0 || g.invalid {
                    u
                } else {
                    r.lookahead
                        .map(|cost| g.entitlement / cost)
                        .filter(|value| value.is_finite())
                };
                (
                    id.clone(),
                    RequestScore {
                        root: r.root.clone(),
                        agent: r.agent.clone(),
                        program_id: r.program.clone(),
                        arrival: r.arrival,
                        measured: u,
                        score,
                    },
                )
            })
            .collect();
        let mut program_priorities: HashMap<String, (f64, f64)> = HashMap::new();
        for row in requests.values() {
            if let Some(score) = row.score {
                let entry = program_priorities
                    .entry(row.program_id.clone())
                    .or_insert((score, row.arrival));
                if score > entry.0 || (score == entry.0 && row.arrival < entry.1) {
                    *entry = (score, row.arrival);
                }
            }
        }
        for (program, (root, _)) in &self.programs {
            if let Some(value) = measured(&self.groups[root]) {
                program_priorities
                    .entry(program.clone())
                    .or_insert((value, 0.0));
            }
        }
        Ok(Snapshot {
            schema: 2, // W uses the host-visible output frontier and session history.
            sequence,
            observation_time: at,
            requests,
            program_priorities,
            admission_alpha: None,
            programs: self
                .programs
                .iter()
                .map(|(p, (root, _))| (p.clone(), measured(&self.groups[root])))
                .collect(),
            entitlement: self
                .groups
                .iter()
                .map(|(r, g)| (r.clone(), g.entitlement))
                .collect(),
            work: self
                .groups
                .iter()
                .map(|(r, g)| (r.clone(), g.work))
                .collect(),
            accepted_steps: self.accepted_steps,
            output_tokens: self.output_tokens,
        })
    }
}

enum PendingData {
    Event(EventData),
    Work(Work),
}
struct Pending {
    at: f64,
    serial: u64,
    data: PendingData,
}
impl PartialEq for Pending {
    fn eq(&self, o: &Self) -> bool {
        self.at == o.at && self.serial == o.serial
    }
}
impl Eq for Pending {}
impl PartialOrd for Pending {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Pending {
    fn cmp(&self, o: &Self) -> Ordering {
        o.at.total_cmp(&self.at)
            .then_with(|| o.serial.cmp(&self.serial))
    }
}

pub struct OrderedAccounting {
    pub book: Book,
    pub sources: Vec<StreamProgress>,
    pending: BinaryHeap<Pending>,
    serial: u64,
}
impl OrderedAccounting {
    pub fn new(book: Book, sources: usize) -> Self {
        Self {
            book,
            sources: (0..sources).map(|_| StreamProgress::default()).collect(),
            pending: BinaryHeap::new(),
            serial: 0,
        }
    }
    pub fn receive(&mut self, source: usize, event: Event) -> Result<()> {
        if source != 0 && matches!(event.data, EventData::OutputProgress { .. }) {
            return Err(DuruError(
                "only router ingress can report logical output progress".into(),
            ));
        }
        self.sources
            .get_mut(source)
            .ok_or_else(|| DuruError("unknown event producer".into()))?
            .observe(&event)?;
        match event.data {
            EventData::AcceptedOutput { steps } => {
                for step in steps {
                    self.push(step.end, PendingData::Work(step))?;
                }
            }
            EventData::Header { .. } | EventData::StreamEnd | EventData::Watermark => {}
            data => self.push(event.time, PendingData::Event(data))?,
        }
        Ok(())
    }
    fn push(&mut self, at: f64, data: PendingData) -> Result<()> {
        if self.pending.len() >= MAX_PENDING_EVENTS {
            return Err(DuruError("pending event limit exceeded".into()));
        }
        self.serial += 1;
        self.pending.push(Pending {
            at,
            serial: self.serial,
            data,
        });
        Ok(())
    }
    pub fn publish(&mut self, sequence: u64) -> Result<Option<Snapshot>> {
        let cutoff = self
            .sources
            .iter()
            .filter(|s| !s.closed)
            .map(|s| s.received_through)
            .reduce(f64::min)
            .unwrap_or_else(|| {
                self.sources
                    .iter()
                    .map(|s| s.received_through)
                    .fold(0.0, f64::max)
            });
        if cutoff == 0.0 {
            return Ok(None);
        }
        while self.pending.peek().is_some_and(|p| p.at <= cutoff) {
            let p = self.pending.pop().unwrap();
            match p.data {
                PendingData::Event(data) => self.book.apply(p.at, data)?,
                PendingData::Work(work) => {
                    if self.book.last.is_some_and(|last| p.at < last) {
                        return Err(DuruError("late accepted work".into()));
                    }
                    self.book.accepted(work)?;
                }
            }
        }
        self.book.snapshot(cutoff, sequence).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn book(capacity: usize) -> Book {
        Book::new(
            capacity,
            serde_json::from_str(include_str!("../../tests/fixtures/duru-calibration.json"))
                .unwrap(),
        )
        .unwrap()
    }
    fn arrive(id: &str, root: &str, agent: &str) -> EventData {
        EventData::RequestArrived {
            request_id: id.into(),
            program_id: agent.into(),
            root: root.into(),
            agent: agent.into(),
            prompt_tokens: 8,
            standalone_cached_tokens: 0,
        }
    }
    #[test]
    fn direct_worker_output_contributes_no_accounted_work() {
        let mut b = book(1);
        let work = Work {
            identity: Identity {
                client_request_id: "canary".into(),
                root: None,
                agent: None,
            },
            scheduled_at: 0.0,
            end: 1.0,
            phase: Phase::Prefill,
            p: 1,
            d: 0,
            k: 1,
            generated_tokens: 1,
            accepted: true,
        };
        b.apply(1.0, EventData::AcceptedOutput { steps: vec![work] })
            .unwrap();
        let snap = b.snapshot(1.0, 1).unwrap();
        assert_eq!((snap.accepted_steps, snap.output_tokens), (0, 0));
        assert!(snap.work.is_empty());
    }

    #[test]
    fn work_before_arrival_publication_reconciles_when_idle_worker_catches_up() {
        let mut accounting = OrderedAccounting::new(book(2), 3);
        for source in 0..3 {
            accounting
                .receive(
                    source,
                    Event {
                        sequence: 1,
                        time: 1.0,
                        data: EventData::Header { schema: 1 },
                    },
                )
                .unwrap();
        }
        assert!(
            accounting
                .receive(
                    1,
                    Event {
                        sequence: 2,
                        time: 1.5,
                        data: EventData::OutputProgress {
                            request_id: "request".into(),
                            output_tokens: 1
                        },
                    }
                )
                .is_err()
        );
        let arrival = arrive("request", "root", "agent");
        let dispatch = EventData::RequestDispatched {
            request_id: "request".into(),
        };
        let work = EventData::AcceptedOutput {
            steps: vec![Work {
                identity: Identity {
                    client_request_id: "request".into(),
                    root: None,
                    agent: None,
                },
                scheduled_at: 2.2,
                end: 2.3,
                phase: Phase::Prefill,
                p: 8,
                d: 0,
                k: 8,
                generated_tokens: 1,
                accepted: true,
            }],
        };
        // A capacity-admitted request has already produced work, while an idle
        // worker still holds the shared accounting cutoff before its arrival.
        for (source, sequence, time, data) in [
            (0, 2, 2.0, arrival.clone()),
            (0, 3, 2.1, dispatch.clone()),
            (1, 2, 2.4, work.clone()),
            (
                0,
                4,
                2.5,
                EventData::OutputProgress {
                    request_id: "request".into(),
                    output_tokens: 1,
                },
            ),
            (0, 5, 3.0, EventData::Watermark),
            (1, 3, 3.0, EventData::Watermark),
        ] {
            accounting
                .receive(
                    source,
                    Event {
                        sequence,
                        time,
                        data,
                    },
                )
                .unwrap();
        }
        let held = accounting.publish(1).unwrap().unwrap();
        assert_eq!(held.observation_time, 1.0);
        assert!(held.requests.is_empty());
        assert_eq!(held.accepted_steps, 0);
        accounting
            .receive(
                2,
                Event {
                    sequence: 2,
                    time: 3.0,
                    data: EventData::Watermark,
                },
            )
            .unwrap();
        let snapshot = accounting.publish(2).unwrap().unwrap();

        let mut reference = book(2);
        reference.apply(2.0, arrival).unwrap();
        reference.apply(2.1, dispatch).unwrap();
        reference.apply(2.3, work).unwrap();
        reference
            .apply(
                2.5,
                EventData::OutputProgress {
                    request_id: "request".into(),
                    output_tokens: 1,
                },
            )
            .unwrap();
        let expected = reference.snapshot(3.0, 2).unwrap();
        assert_eq!(snapshot.entitlement, expected.entitlement);
        assert_eq!(snapshot.work, expected.work);
        assert_eq!(
            snapshot.requests["request"].score,
            expected.requests["request"].score
        );
        assert_eq!(snapshot.accepted_steps, 1);
        assert_eq!(snapshot.output_tokens, 1);
    }
    #[test]
    fn standalone_work_depends_only_on_history_and_committed_outputs() {
        let mut book = book(2);
        let prefill = |p, d| book.calibration.cost(Phase::Prefill, p, d, p + d).unwrap();
        // Use a prompt spanning several solo chunks (max_prefill=8).
        let cold = prefill(8, 0) + prefill(8, 8) + prefill(1, 16);
        let warm = prefill(5, 12);
        let full_match = prefill(1, 16);
        let decode = |k| book.calibration.cost(Phase::Decode, 1, k - 1, k).unwrap();
        let two_more = decode(18) + decode(19);
        for (id, cached) in [("hit", 12), ("evicted", 12), ("cold", 0), ("identical", 17)] {
            book.apply(
                0.0,
                EventData::RequestArrived {
                    request_id: id.into(),
                    root: id.into(),
                    agent: id.into(),
                    program_id: id.into(),
                    prompt_tokens: 17,
                    standalone_cached_tokens: cached,
                },
            )
            .unwrap();
        }
        let initial = book.snapshot(1.0, 1).unwrap();
        let warm_lookahead = book.calibration.next_five_from(17, 12).unwrap();
        assert_eq!(
            initial.requests["hit"].score,
            initial.requests["evicted"].score
        );
        assert!(
            (initial.requests["hit"].score.unwrap() * warm_lookahead - initial.entitlement["hit"])
                .abs()
                < 1e-12
        );
        assert_ne!(
            initial.requests["hit"].score,
            initial.requests["cold"].score
        );
        let work = |id: &str, phase, p, d, generated_tokens, accepted| Work {
            identity: Identity {
                client_request_id: id.into(),
                root: None,
                agent: None,
            },
            scheduled_at: 0.0,
            end: 1.0,
            phase,
            p,
            d,
            k: p + d,
            generated_tokens,
            accepted,
        };
        for (p, d) in [(4, 0), (8, 4), (4, 0), (8, 4), (3, 12)] {
            book.accepted(work("evicted", Phase::Prefill, p, d, 0, true))
                .unwrap();
        }
        book.accepted(work("evicted", Phase::Prefill, 2, 15, 1, false))
            .unwrap();
        assert_eq!(book.snapshot(1.0, 1).unwrap().work["evicted"], 0.0);
        for id in ["hit", "cold", "identical"] {
            book.accepted(work(id, Phase::Prefill, 1, 16, 1, true))
                .unwrap();
        }
        // A shared hit on a first turn still pays the full cold solo cost.
        book.accepted(work("evicted", Phase::Prefill, 2, 15, 1, true))
            .unwrap();
        // First attempt generated a token that the host never observed. The retry
        // generated it again. Both attempts must still yield a single prefill.
        book.accepted(work("evicted", Phase::Prefill, 1, 16, 1, true))
            .unwrap();
        assert_eq!(book.snapshot(1.0, 2).unwrap().work["evicted"], 0.0);
        for id in ["hit", "cold", "identical", "evicted"] {
            book.returned(id, 1).unwrap();
        }
        let first = book.snapshot(1.0, 2).unwrap();
        for (id, expected) in [
            ("hit", warm),
            ("evicted", warm),
            ("cold", cold),
            ("identical", full_match),
        ] {
            assert!((first.work[id] - expected).abs() < 1e-12, "{id}");
        }
        // Replay a preempted request's prompt and prior output, then report its
        // two new committed tokens together. A different batching gives identical W.
        book.accepted(work("evicted", Phase::Prefill, 18, 0, 0, true))
            .unwrap();
        book.accepted(work("evicted", Phase::Decode, 1, 18, 2, true))
            .unwrap();
        for d in [17, 18] {
            book.accepted(work("hit", Phase::Decode, 1, d, 1, true))
                .unwrap();
        }
        for total in [2, 3] {
            book.returned("hit", total).unwrap();
        }
        for total in [3, 3, 2] {
            book.returned("evicted", total).unwrap();
        }
        let complete = book.snapshot(1.0, 3).unwrap();
        assert!((complete.work["evicted"] - (warm + two_more)).abs() < 1e-12);
        assert_eq!(complete.work["hit"], complete.work["evicted"]);
        assert_eq!(complete.output_tokens, 9); // Raw worker diagnostics include the lost token.
    }

    #[test]
    fn distinct_agents_share_entitlement_and_tool_gaps_stop_accrual() {
        let mut b = book(1);
        b.apply(0.0, arrive("a", "root", "a")).unwrap();
        b.apply(0.0, arrive("b", "root", "b")).unwrap();
        b.apply(0.0, arrive("c", "other", "c")).unwrap();
        b.apply(
            2.0,
            EventData::RequestCompleted {
                request_id: "a".into(),
            },
        )
        .unwrap();
        b.apply(
            4.0,
            EventData::RequestCompleted {
                request_id: "b".into(),
            },
        )
        .unwrap();
        b.apply(
            6.0,
            EventData::RequestCompleted {
                request_id: "c".into(),
            },
        )
        .unwrap();
        let s = b.snapshot(10.0, 1).unwrap();
        assert!((s.entitlement["root"] - 2.0).abs() < 1e-12);
        assert!((s.entitlement["other"] - 4.0).abs() < 1e-12);
    }
    #[test]
    fn finished_requests_are_reclaimed_while_the_group_is_open() {
        let mut b = book(1);
        for ack_first in [true, false] {
            let id = if ack_first { "first" } else { "second" };
            b.apply(0.0, arrive(id, "root", "agent")).unwrap();
            b.apply(
                0.0,
                EventData::RequestDispatched {
                    request_id: id.into(),
                },
            )
            .unwrap();
            let terminal = EventData::RequestCompleted {
                request_id: id.into(),
            };
            let ack = EventData::WorkerRequestFinished {
                requests: vec![Identity {
                    client_request_id: id.into(),
                    root: None,
                    agent: None,
                }],
            };
            let events = if ack_first {
                [ack, terminal]
            } else {
                [terminal, ack]
            };
            let [first, last] = events;
            b.apply(0.0, first).unwrap();
            assert!(b.requests.contains_key(id));
            b.apply(0.0, last).unwrap();
            assert!(b.requests.is_empty());
        }
        assert!(b.groups.contains_key("root"));
        b.apply(
            0.0,
            EventData::AgentGroupEnd {
                root: "root".into(),
            },
        )
        .unwrap();
        assert!(b.agent_roots.is_empty());
    }

    #[test]
    fn completion_retains_late_work_until_worker_acknowledges() {
        let mut b = book(1);
        b.apply(0.0, arrive("a", "root", "a")).unwrap();
        b.apply(
            0.1,
            EventData::RequestDispatched {
                request_id: "a".into(),
            },
        )
        .unwrap();
        b.apply(
            1.0,
            EventData::RequestCompleted {
                request_id: "a".into(),
            },
        )
        .unwrap();
        b.apply(
            1.0,
            EventData::AgentGroupEnd {
                root: "root".into(),
            },
        )
        .unwrap();
        let id = Identity {
            client_request_id: "a".into(),
            root: None,
            agent: None,
        };
        b.apply(
            1.1,
            EventData::AcceptedOutput {
                steps: vec![Work {
                    identity: id.clone(),
                    scheduled_at: 0.5,
                    end: 1.1,
                    phase: Phase::Prefill,
                    p: 8,
                    d: 0,
                    k: 8,
                    generated_tokens: 1,
                    accepted: true,
                }],
            },
        )
        .unwrap();
        assert_eq!(b.snapshot(1.2, 1).unwrap().work["root"], 0.0);
        b.apply(1.3, EventData::WorkerRequestFinished { requests: vec![id] })
            .unwrap();
        assert!(b.snapshot(2.0, 2).unwrap().work.is_empty());
    }

    #[test]
    fn reused_program_can_coexist_with_old_work_and_worker_ack() {
        let mut b = book(1);
        let arrival = |id: &str, root: &str, agent: &str| EventData::RequestArrived {
            request_id: id.into(),
            program_id: "reused-session".into(),
            root: root.into(),
            agent: agent.into(),
            prompt_tokens: 8,
            standalone_cached_tokens: 0,
        };
        b.apply(1.0, arrival("old", "old-root", "old-agent"))
            .unwrap();
        b.apply(
            1.1,
            EventData::RequestDispatched {
                request_id: "old".into(),
            },
        )
        .unwrap();
        b.apply(
            2.0,
            EventData::RequestFailed {
                request_id: "old".into(),
            },
        )
        .unwrap();
        b.apply(
            2.0,
            EventData::AgentEnd {
                program_id: "reused-session".into(),
            },
        )
        .unwrap();
        b.apply(
            2.0,
            EventData::AgentGroupEnd {
                root: "old-root".into(),
            },
        )
        .unwrap();
        b.apply(3.0, arrival("new", "new-root", "new-agent"))
            .unwrap();
        let identity = Identity {
            client_request_id: "old".into(),
            root: None,
            agent: None,
        };
        b.apply(
            3.1,
            EventData::AcceptedOutput {
                steps: vec![Work {
                    identity: identity.clone(),
                    scheduled_at: 1.5,
                    end: 3.1,
                    phase: Phase::Prefill,
                    p: 8,
                    d: 0,
                    k: 8,
                    generated_tokens: 1,
                    accepted: true,
                }],
            },
        )
        .unwrap();
        let snapshot = b.snapshot(3.2, 1).unwrap();
        assert_eq!(snapshot.work["old-root"], 0.0);
        assert_eq!(snapshot.work["new-root"], 0.0);
        b.apply(
            4.0,
            EventData::WorkerRequestFinished {
                requests: vec![identity],
            },
        )
        .unwrap();
        let snapshot = b.snapshot(4.0, 2).unwrap();
        assert!(!snapshot.work.contains_key("old-root"));
        assert_eq!(snapshot.requests["new"].root, "new-root");
        assert_eq!(snapshot.entitlement["new-root"], 1.0);
        assert!(snapshot.programs.contains_key("reused-session"));
    }
}
