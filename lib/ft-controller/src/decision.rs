// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The decision core. It turns what the controller last observed about each
//! rank into one [`Decision`] ([`decide`]), and judges a round already sent
//! ([`judge_round`]). It does no I/O and never reads the clock: the caller
//! passes `now`, so any host (this binary, Engine Group, a Kubernetes world
//! controller) can drive it and tests can replay any timeline.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::protocol::{EngineReport, EngineStatus, FtState};

/// Knobs of the decision core.
#[derive(Clone, Debug)]
pub struct Policy {
    /// While vLLM reports a fault, how long a rank may stay unreachable (its
    /// status polls fail) before the controller escalates: nothing proves
    /// such a rank dead, so no round can recover the world without it. A
    /// survivor of a sent round gets the same time. Without a fault report,
    /// an unreachable rank never makes the controller escalate. A recovery
    /// in flight that no round of this incident started is waited for first,
    /// up to the recovery deadline. A failed status poll counts from when it
    /// was sent, so keep this longer than a status call's timeout plus the
    /// poll interval: the binary's command line checks that, and a host with
    /// its own `EngineFt` must check it too.
    pub unreachable_grace: Duration,
    /// Survivors that still report healthy this long after the fault was
    /// suspected get woken with one tiny request. Must be positive: the gap
    /// between wakes doubles from it. It is also the gap between two pauses
    /// of one rank (see `pause_survivors`).
    pub wake_after: Duration,
    /// Longest gap between two wakes of one rank. The gap after the n-th wake
    /// is `wake_after * 2^n`, capped at this, so wakes go on at a bounded rate
    /// for as long as the fault lasts.
    pub wake_max_gap: Duration,
    /// Recovery rounds per incident. Must be at least 1. Once they are spent
    /// the controller escalates at once, whatever the survivors report: once
    /// a round was sent, `decide` never clears the incident, so with no round
    /// left only an escalation can end it.
    pub max_rounds: u32,
    /// Time from the first survivor fault to giving up. A survivor is a rank
    /// that has not reported `dead`: a rank that reports `diagnosing` or
    /// `unhealthy` on its way to `dead` does not start the time. vLLM's own
    /// recovery clock (`engine_recovery_timeout_sec`, 120 s by default)
    /// starts when a survivor reports `unhealthy`, so keep this under it.
    /// The time starts a little earlier, at the survivor's first report that
    /// is not `healthy`. A survivor a pause may have stopped in this incident
    /// is the exception (see [`Incident::paused`]): its `diagnosing` can come
    /// from the pause and last a whole stuck step, so it counts only from its
    /// `unhealthy`; `pause_deadline` bounds that wait. If the fault clears
    /// (every survivor that reported it answers `healthy` again) before any
    /// round is sent and while no rank reported `dead`, the time stops; the
    /// next fault starts it again.
    pub recovery_deadline: Duration,
    /// Send vLLM's `pause` order (vllm#65200) instead of a wake to survivors
    /// still healthy, at once, while the pause trigger holds
    /// (see [`decide`]). A paused idle survivor reports `unhealthy` within
    /// about a second, instead of after the collective timeout that a wake
    /// leads to. Two rules belong to the host. Once any front end refuses a
    /// pause with HTTP 400 (it does not know `pause`), turn this off for
    /// the rest of the run: a round waits for every survivor, so pausing
    /// only some of them starts the recovery clocks early and gains nothing.
    /// And turn it off while no round can follow, as when a restarted host
    /// has not confirmed its last removal.
    pub pause_survivors: bool,
    /// How long a survivor that a pause may have stopped (see
    /// [`Incident::paused`]) may go on reporting `diagnosing`, or stay silent
    /// after it did, counted from the poll that sent its last pause that may
    /// have reached it; then [`decide`] escalates. vLLM sets no timer on
    /// `diagnosing`: a busy engine leaves it only when its current step ends
    /// (about 30 s to 60 s with vLLM's `--cpu-distributed-timeout-seconds`
    /// 30, up to about 1920 s without it, never in a frozen engine), and a
    /// round needs every survivor `unhealthy`. It never holds a survivor
    /// whose own fault report started the recovery deadline, so it cannot
    /// fire after a round. Pauses already sent keep it when the host turns
    /// `pause_survivors` off. Must be positive. Keep it longer than two
    /// status call timeouts plus the poll interval, and shorter than
    /// `recovery_deadline`: the binary's command line checks both, and a
    /// host with its own `EngineFt` must check them too.
    pub pause_deadline: Duration,
}

/// The latest evidence about one rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Observation {
    /// The front end answered the last status poll.
    Report(EngineReport),
    /// Status polls have failed since `since`: no connection, a timeout, any
    /// non-2xx answer (such as vLLM's 503 while an elastic-EP resize runs, or
    /// a 401) or a body this controller cannot read. That is no fault report
    /// from vLLM, and never proof that the rank is dead.
    Unreachable { since: Instant, error: String },
}

impl Observation {
    pub fn is_settled_healthy(&self) -> bool {
        matches!(self, Self::Report(report) if report.is_settled_healthy())
    }
}

/// True when every rank is healthy and none is recovering.
pub fn all_healthy<'a>(observations: impl IntoIterator<Item = &'a Observation>) -> bool {
    observations
        .into_iter()
        .all(Observation::is_settled_healthy)
}

/// Address of the coordination store, as a round's `dp_master_ip` and
/// `dp_store_port`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreAddr {
    pub host: String,
    pub port: u16,
}

/// How rounds must address the coordination store. vLLM 0.34.0 hosts the
/// store on the lowest live rank: the lowest member of the world, and after a
/// round that removes it, the lowest survivor.
#[derive(Clone, Debug)]
pub struct StoreState {
    /// Set once a round has carried a store address. From then on every
    /// round carries one, on a new port: survivors of a failed store round
    /// may point at different stores.
    pub rebuilt: bool,
    /// Port of the next rebuild. Wider than `u16` so running out is an
    /// escalation, not an overflow.
    pub next_port: u32,
    /// Address each member would host the store on.
    pub hosts: BTreeMap<u32, String>,
}

/// One decision for the current poll.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Nothing to do yet; the text says what the controller waits for.
    Wait(String),
    /// Send one tiny request to each of these idle survivors, so they run a
    /// step and notice the dead peer.
    Wake(Vec<u32>),
    /// Send vLLM's `pause` order to each of these healthy survivors, so it
    /// stops and reports `unhealthy` now instead of after a collective
    /// timeout. A pause is no round. Once the pauses' answers are in, and
    /// before it decides again, the host calls [`Incident::record_pauses`]
    /// with that instant and the ranks they certainly missed; a dry run calls
    /// it too, with every rank missed. The pause deadline of each rank this
    /// pause may reach counts from this poll.
    Pause(Vec<u32>),
    /// Every rank is healthy again and no round was sent: the fault cleared
    /// by itself, for example a rank the controller could not reach answers
    /// again.
    Cleared,
    /// Every rank is alive but unhealthy: retry on all of them.
    Retry { store: Option<StoreAddr> },
    /// Remove the dead ranks; the survivors carry on.
    ScaleDown {
        removed: Vec<u32>,
        store: Option<StoreAddr>,
    },
    /// Recovery through the FT API is impossible or unsafe.
    Escalate(String),
}

/// Why a rank counts as dead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeadCause {
    /// Its front end reports `dead`: vLLM itself gave the engine up. Until
    /// fencing (phase 3), this is the only proof of death: an unreachable
    /// rank may be alive behind a network fault.
    Reported,
}

/// What the core remembers about one fault, from first suspicion to recovery
/// or escalation.
#[derive(Clone, Debug)]
pub struct Incident {
    started: Instant,
    /// When each survivor first reported a fault (anything but `healthy`) in
    /// the current fault. A survivor a pause may have stopped counts only
    /// from its `unhealthy`: its `diagnosing` can come from the pause and
    /// last a whole stuck step. A rank that reports `dead` leaves it. The
    /// fault has cleared only once each of them answers `healthy` again; one
    /// that only went silent has not.
    fault_since: BTreeMap<u32, Instant>,
    rounds_sent: u32,
    /// Ranks that reported `dead`. The mark lasts for the whole incident: a
    /// rank that then becomes unreachable stays dead, and one that answers
    /// anything but `dead` again is conflicting evidence.
    dead: BTreeMap<u32, DeadCause>,
    /// Every rank a round of this incident was sent to.
    sent_to: BTreeSet<u32>,
    wakes: BTreeMap<u32, SendLog>,
    /// Pauses are no rounds: they stay out of `rounds_sent` and `sent_to`.
    /// This log bounds the pauses per rank, dry runs included.
    pauses: BTreeMap<u32, SendLog>,
    /// Survivors a pause may have stopped (see [`Incident::paused`]), each
    /// with its pause deadline's start.
    maybe_paused: BTreeMap<u32, PauseMark>,
    /// Survivors with a pause of this incident that got no usable answer
    /// (none, a timeout or a 5xx). That pause may still be on its way, held
    /// by something in between, and arrive after the round has recovered the
    /// engine. vLLM's `pause` checks neither the request id nor the engine's
    /// recoveries, so it would stop the recovered engine. Such a rank gets
    /// no further pause in this incident, only wakes, which do no harm when
    /// they arrive late.
    unanswered_pauses: BTreeSet<u32>,
    /// When the poll that [`decide`] last judged was sent. The host records
    /// the pauses that decision returned before it decides again, so this is
    /// the poll that sent them.
    polled_at: Option<Instant>,
}

/// The wakes, or the pauses, that went to one rank in this incident.
#[derive(Clone, Copy, Debug)]
struct SendLog {
    attempts: u32,
    last: Instant,
}

/// A pause that may have stopped one survivor.
#[derive(Clone, Copy, Debug)]
struct PauseMark {
    /// The poll that sent the rank's last pause that may have reached it.
    /// The pause deadline counts from here.
    sent: Instant,
    /// The rank has answered `diagnosing` since that pause, and not
    /// `healthy` since. One that then stops answering stays marked: inside
    /// vLLM it still waits, as `fault_since` assumes.
    showed: bool,
}

/// Pauses per survivor and incident. vLLM shows an accepted pause a moment
/// after its 202 (it reports `diagnosing` before the engine even stops), so
/// a rank still healthy `wake_after` after a pause most likely did not get
/// it. After the last one the rank is woken instead, as it is at once after
/// a pause that got no answer.
const PAUSES_PER_RANK: u32 = 3;

/// What one healthy survivor gets on this poll.
enum Nudge {
    Pause,
    Wake,
    Nothing,
}

impl Incident {
    pub fn new(started: Instant) -> Self {
        Self {
            started,
            fault_since: BTreeMap::new(),
            rounds_sent: 0,
            dead: BTreeMap::new(),
            sent_to: BTreeSet::new(),
            wakes: BTreeMap::new(),
            pauses: BTreeMap::new(),
            maybe_paused: BTreeMap::new(),
            unanswered_pauses: BTreeSet::new(),
            polled_at: None,
        }
    }

    /// The first evidence of the fault.
    pub fn started(&self) -> Instant {
        self.started
    }

    /// When a survivor first reported anything but `healthy` in the current
    /// fault. The recovery deadline runs from here, a little before vLLM's
    /// own recovery clock, which starts at the survivor's `unhealthy`. A rank
    /// that reports `dead` is no survivor, even if it reported a fault first
    /// (vLLM's dying rank can report `diagnosing` on the way). A survivor a
    /// pause may have stopped counts only from its `unhealthy`: its
    /// `diagnosing` can come from the pause and last a whole stuck step.
    /// `None` until then, and `None` again once that fault clears
    /// (every survivor that reported it answers `healthy` again) before any
    /// round is sent while no rank reported `dead`; the next survivor fault
    /// sets it again. An unreachable rank never sets it.
    pub fn faulted_at(&self) -> Option<Instant> {
        self.fault_since.values().min().copied()
    }

    pub fn rounds_sent(&self) -> u32 {
        self.rounds_sent
    }

    pub fn dead(&self) -> &BTreeMap<u32, DeadCause> {
        &self.dead
    }

    /// Wakes were sent to `ranks` at `now`.
    pub fn record_wakes(&mut self, ranks: &[u32], now: Instant) {
        record_sends(&mut self.wakes, ranks, now);
    }

    /// Pauses went to `ranks`, and their answers were in by `now`. A dry run
    /// records the pauses it would have sent, so its log is bounded the same
    /// way. `missed` lists the ranks among them that this pause certainly did
    /// not reach: every rank in a dry run, and each rank whose front end
    /// declined it (HTTP 4xx). A pause that got no answer may have arrived,
    /// so it counts as one that did. A declined pause leaves the rank as it
    /// was: an earlier pause of this incident may still have stopped it (a
    /// front end can decline a second pause because the first one took).
    /// Only a `healthy` answer ends that (see [`Incident::paused`]).
    /// `unanswered` lists the ranks among them whose pause got no usable
    /// answer: they get no further pause in this incident. Each rank the
    /// pause may have reached starts its pause deadline again, from the poll
    /// that returned [`Decision::Pause`].
    pub fn record_pauses(
        &mut self,
        ranks: &[u32],
        missed: &[u32],
        unanswered: &[u32],
        now: Instant,
    ) {
        record_sends(&mut self.pauses, ranks, now);
        let sent = self.polled_at.unwrap_or(now);
        for &rank in ranks.iter().filter(|rank| !missed.contains(rank)) {
            self.maybe_paused.insert(
                rank,
                PauseMark {
                    sent,
                    showed: false,
                },
            );
        }
        self.unanswered_pauses.extend(unanswered);
    }

    /// A round was sent to `survivors`.
    pub fn record_round(&mut self, survivors: impl IntoIterator<Item = u32>) {
        self.rounds_sent += 1;
        self.sent_to.extend(survivors);
    }

    fn mark_dead(&mut self, rank: u32, cause: DeadCause) {
        self.dead.insert(rank, cause);
        // A fault it reported on its way to `dead` does not start the
        // survivors' clock.
        self.fault_since.remove(&rank);
    }

    fn wake_due(&self, rank: u32, policy: &Policy, now: Instant) -> bool {
        if now.saturating_duration_since(self.started) < policy.wake_after {
            return false;
        }
        match self.wakes.get(&rank) {
            None => true,
            Some(log) => {
                let gap = policy
                    .wake_after
                    .saturating_mul(2u32.saturating_pow(log.attempts))
                    .min(policy.wake_max_gap);
                now.saturating_duration_since(log.last) >= gap
            }
        }
    }

    /// Whether a pause may have stopped `rank` in this incident: a pause went
    /// out to it (a dry run sends none) that its front end did not decline
    /// (HTTP 4xx), and the rank has not since answered `healthy` on a status
    /// poll sent `wake_after` or more after its last pause's answer, which
    /// would show that the pauses missed it. Such a rank's `diagnosing` can
    /// come from the pause, so it starts no recovery deadline.
    /// [`Policy::pause_deadline`] bounds that.
    pub fn paused(&self, rank: u32) -> bool {
        self.maybe_paused.contains_key(&rank)
    }

    /// Whether the pause deadline holds survivor `rank`: it answered
    /// `diagnosing` since its last pause that may have reached it (and at
    /// most stopped answering after that), and no fault report of its own
    /// started the recovery deadline. A survivor that stopped answering after
    /// `diagnosing` is held too, so it can escalate the world.
    pub fn pause_deadline_holds(&self, rank: u32) -> bool {
        self.maybe_paused.get(&rank).is_some_and(|mark| mark.showed)
            && !self.fault_since.contains_key(&rank)
    }

    /// How long the pause deadline has held survivor `rank`: since the poll
    /// that sent its last pause that may have reached it, if
    /// [`Incident::pause_deadline_holds`] it. Every survivor of a sent round
    /// has a fault report of its own, so this is `None` after the first
    /// round.
    fn held_by_pause(&self, rank: u32, now: Instant) -> Option<Duration> {
        let mark = self.maybe_paused.get(&rank)?;
        self.pause_deadline_holds(rank)
            .then(|| now.saturating_duration_since(mark.sent))
    }

    /// Survivor `rank` answers `healthy` on a poll sent at `polled_at`.
    /// A poll sent `wake_after` or more after its last pause's answer shows
    /// that its pauses missed it (see [`PAUSES_PER_RANK`]), whatever its
    /// front end answered them: from then on its `diagnosing` is its own
    /// fault report again.
    /// An earlier poll shows nothing: the front end answers `healthy` until
    /// its engine tells it about the pause, a moment after the 202. Any
    /// `healthy` answer ends the hold of the pause deadline, until the rank
    /// answers `diagnosing` again.
    fn answered_healthy(&mut self, rank: u32, policy: &Policy, polled_at: Instant) {
        let missed = self
            .pauses
            .get(&rank)
            .is_some_and(|log| polled_at.saturating_duration_since(log.last) >= policy.wake_after);
        if missed {
            self.maybe_paused.remove(&rank);
        } else if let Some(mark) = self.maybe_paused.get_mut(&rank) {
            mark.showed = false;
        }
    }

    /// What healthy survivor `rank` gets on this poll. While `pausing`: a
    /// pause, then another one `wake_after` after the last while fewer than
    /// [`PAUSES_PER_RANK`] went to it and each of them got an answer; the
    /// first wake comes `wake_after` after the last of them. Otherwise a
    /// wake, when one is due. Wakes keep
    /// their own log, so once pausing is off (after a refusal, or while a
    /// rank is a suspect) the first wake is due `wake_after` after the
    /// incident started, however recent the last pause.
    fn nudge(&self, rank: u32, pausing: bool, policy: &Policy, now: Instant) -> Nudge {
        if pausing {
            let Some(log) = self.pauses.get(&rank) else {
                return Nudge::Pause;
            };
            if now.saturating_duration_since(log.last) < policy.wake_after {
                return Nudge::Nothing;
            }
            if log.attempts < PAUSES_PER_RANK && !self.unanswered_pauses.contains(&rank) {
                return Nudge::Pause;
            }
        }
        if self.wake_due(rank, policy, now) {
            Nudge::Wake
        } else {
            Nudge::Nothing
        }
    }
}

fn record_sends(logs: &mut BTreeMap<u32, SendLog>, ranks: &[u32], now: Instant) {
    for &rank in ranks {
        let log = logs.entry(rank).or_insert(SendLog {
            attempts: 0,
            last: now,
        });
        log.attempts = log.attempts.saturating_add(1);
        log.last = now;
    }
}

/// How the core classifies one rank for this poll.
enum Class {
    Dead {
        why: String,
        cause: DeadCause,
    },
    /// Unreachable since `since`: no fault report, and never proof of death.
    Suspect {
        since: Instant,
    },
    Healthy,
    Unhealthy,
    Diagnosing,
    /// Taking part in a recovery already in flight.
    Recovering,
    /// A status this controller does not know.
    NotReady(String),
}

fn classify(observation: &Observation) -> Class {
    match observation {
        Observation::Unreachable { since, .. } => Class::Suspect { since: *since },
        Observation::Report(report) => match &report.status {
            EngineStatus::Dead => Class::Dead {
                why: match &report.ft_error {
                    Some(error) => format!("reports dead: {error:?}"),
                    None => "reports dead".to_string(),
                },
                cause: DeadCause::Reported,
            },
            _ if report.ft_state == Some(FtState::Recovering) => Class::Recovering,
            EngineStatus::Healthy => Class::Healthy,
            EngineStatus::Unhealthy => Class::Unhealthy,
            EngineStatus::Diagnosing => Class::Diagnosing,
            other => Class::NotReady(other.to_string()),
        },
    }
}

/// Decides what to do about a suspected fault.
///
/// `observations` holds every member of the world. Only a rank that reports
/// `dead` counts as dead; an unreachable rank (its status polls fail) is no
/// fault report and never proof of death. Until vLLM reports a fault (say
/// the controller only lost contact with some ranks), nothing escalates and
/// only idle survivors are woken. Once vLLM reports a fault, a rank that has
/// been unreachable for `unreachable_grace` escalates: nothing proves it
/// dead. A recovery in flight that no round of this incident started is
/// waited for first, up to the recovery deadline. Otherwise a round goes out
/// once every survivor reports `unhealthy` (vLLM accepts orders from no
/// other state): a retry when no rank reported `dead`, otherwise a
/// scale-down of exactly the ranks that did. Once the round budget is spent
/// it escalates at once, whatever the survivors report: once a round was
/// sent it never clears the incident, so with no round left only an
/// escalation can end it. The recovery deadline runs from the first
/// survivor that reports anything but `healthy`, never from an unreachable
/// rank nor from a rank that reports `dead` later, and stops if that fault
/// clears (every survivor that reported it answers `healthy` again) before
/// a round is sent while no rank reported `dead`.
///
/// With `pause_survivors`, survivors still healthy get vLLM's `pause` order
/// instead of a wake while the pause trigger holds: a rank answered `dead`
/// in this incident, or a survivor answers `diagnosing` or `unhealthy`
/// (vLLM's own reports, unlike lost contact or an unknown status); and every
/// survivor answers its status polls, and none works on a recovery. The
/// first pause goes out at once. A rank still healthy `wake_after` after a
/// pause gets another one, up to 3 per incident, and is then woken; after a
/// pause that got no answer it is only woken (see
/// [`Incident::record_pauses`]). Every
/// escalation still comes before any pause, a round that could not get a
/// store address included. A survivor a pause may have stopped starts the
/// recovery deadline only when it reports `unhealthy` (see
/// [`Incident::paused`]). One that still reports `diagnosing`, or stopped
/// answering after it did, `pause_deadline` after the poll that sent its
/// last pause that may have reached it escalates, unless a fault report of
/// its own started the recovery deadline. That check comes right after the
/// recovery deadline's.
///
/// Call it once per status poll, after the poll. `polled_at` is when that
/// poll was sent, and `now` is no earlier than its last answer.
pub fn decide(
    observations: &BTreeMap<u32, Observation>,
    store: &StoreState,
    incident: &mut Incident,
    policy: &Policy,
    polled_at: Instant,
    now: Instant,
) -> Decision {
    incident.polled_at = Some(polled_at);
    let mut survivors = Vec::new();
    let mut healthy = Vec::new();
    let mut recovering = Vec::new();
    let mut suspects = Vec::new();
    // Suspects unreachable for the whole grace, and why.
    let mut lost = Vec::new();
    let mut lost_why = Vec::new();
    let mut not_ready = Vec::new();
    let mut faulted = false;
    // A survivor answers `diagnosing` or `unhealthy`: vLLM's own report of a
    // fault that only a round ends.
    let mut reported = false;

    for (&rank, observation) in observations {
        let class = classify(observation);
        if let Class::Dead { why, cause } = &class {
            if incident.sent_to.contains(&rank) {
                return Decision::Escalate(format!(
                    "rank {rank} died after a recovery round was sent to it ({why})"
                ));
            }
            incident.mark_dead(rank, *cause);
            continue;
        }
        if incident.dead.contains_key(&rank) {
            if matches!(class, Class::Suspect { .. }) {
                // Reported dead, then unreachable: still dead.
                continue;
            }
            return Decision::Escalate(format!(
                "conflicting evidence: rank {rank} was declared dead but answers again ({})",
                describe(observation)
            ));
        }
        survivors.push(rank);
        match class {
            Class::Healthy => {
                incident.answered_healthy(rank, policy, polled_at);
                healthy.push(rank);
            }
            Class::Unhealthy => {
                faulted = true;
                reported = true;
                incident.fault_since.entry(rank).or_insert(now);
            }
            Class::Diagnosing => {
                faulted = true;
                reported = true;
                // A paused survivor reports `diagnosing` as soon as the pause
                // arrives, but vLLM's own recovery clock starts only after
                // its `unhealthy`: a busy engine gets there only when its
                // current step ends. So the deadline waits for that too, up
                // to the pause deadline.
                if let Some(mark) = incident.maybe_paused.get_mut(&rank) {
                    mark.showed = true;
                } else {
                    incident.fault_since.entry(rank).or_insert(now);
                }
                not_ready.push(format!("{rank} (diagnosing)"));
            }
            Class::Recovering => {
                faulted = true;
                incident.fault_since.entry(rank).or_insert(now);
                recovering.push(rank);
            }
            Class::Suspect { since } => {
                suspects.push(rank);
                let down = now.saturating_duration_since(since);
                if down >= policy.unreachable_grace {
                    lost.push(rank);
                    lost_why.push(format!(
                        "{rank} for {}: {}",
                        secs(down),
                        describe(observation)
                    ));
                }
            }
            Class::NotReady(status) => {
                faulted = true;
                incident.fault_since.entry(rank).or_insert(now);
                not_ready.push(format!("{rank} ({status})"));
            }
            // Handled above.
            Class::Dead { .. } => {}
        }
    }

    if survivors.is_empty() {
        return Decision::Escalate("no survivors: every rank is dead".to_string());
    }
    if incident.rounds_sent == 0 && incident.dead.is_empty() && healthy.len() == survivors.len() {
        return Decision::Cleared;
    }
    // vLLM reports a fault: a survivor reports one, survivors did before a
    // round was sent, or a rank answered `dead` while every survivor is
    // unreachable (then the only report the controller can see).
    let fault_reported = faulted
        || incident.rounds_sent > 0
        || (!incident.dead.is_empty() && suspects.len() == survivors.len());
    // A survivor fault that cleared before any round was sent, with no rank
    // that reported `dead`, is no fault report any more: drop the deadline it
    // started, and the next fault starts it again. Cleared means every
    // survivor that reported it answers `healthy` again. One that only went
    // silent has not cleared: inside vLLM it still waits, and its own
    // recovery clock still runs.
    if !fault_reported
        && incident.dead.is_empty()
        && incident
            .fault_since
            .keys()
            .all(|rank| healthy.contains(rank))
    {
        incident.fault_since.clear();
    }
    // Nothing proves a lost rank dead: it may be alive behind a network
    // fault. No round can recover the world without it, so only a full
    // restart can. A recovery in flight that no round of this incident
    // started is left to the deadline.
    if fault_reported && !lost.is_empty() && (recovering.is_empty() || incident.rounds_sent > 0) {
        return Decision::Escalate(format!(
            "ranks {lost:?} are unreachable during a fault; they cannot be proven dead, so no round can recover the world without them ({})",
            lost_why.join("; ")
        ));
    }

    // Suspects that stopped answering after a pause showed: the pause
    // deadline still bounds them.
    let silent_held: Vec<u32> = suspects
        .iter()
        .copied()
        .filter(|&rank| incident.pause_deadline_holds(rank))
        .collect();
    let blocker = if !recovering.is_empty() {
        Some(format!(
            "ranks {recovering:?} report a recovery already in flight"
        ))
    } else if !suspects.is_empty() && fault_reported {
        Some(format!(
            "ranks {suspects:?} are unreachable; escalating once one has been unreachable for {}",
            secs(policy.unreachable_grace)
        ))
    } else if !suspects.is_empty() && incident.faulted_at().is_some() {
        Some(format!(
            "ranks {suspects:?} are unreachable; no survivor reports a fault now, but the recovery deadline that an earlier survivor fault started still runs"
        ))
    } else if !silent_held.is_empty() {
        Some(format!(
            "ranks {suspects:?} are unreachable, which is no fault report; paused survivors {silent_held:?} stopped answering after diagnosing, and the pause deadline of {} will escalate",
            secs(policy.pause_deadline)
        ))
    } else if !suspects.is_empty() {
        Some(format!(
            "ranks {suspects:?} are unreachable, which is no fault report; waiting for a survivor to report a fault"
        ))
    } else if !healthy.is_empty() || !not_ready.is_empty() {
        let mut waiting = String::new();
        if !healthy.is_empty() {
            let _ = write!(waiting, "healthy {healthy:?}");
        }
        if !not_ready.is_empty() {
            if !waiting.is_empty() {
                waiting.push_str(", ");
            }
            let _ = write!(waiting, "not ready [{}]", not_ready.join(", "));
        }
        Some(format!(
            "waiting for every survivor to report unhealthy: {waiting}"
        ))
    } else {
        None
    };

    // After a round only an escalation can end the incident (`Cleared` needs
    // no round, and only a round's own verdict goes back to watching), so
    // with the budget spent any wait or wake would only use up the
    // survivors' recovery time.
    if incident.rounds_sent >= policy.max_rounds {
        return Decision::Escalate(match &blocker {
            Some(why) => format!("round budget of {} exhausted; {why}", policy.max_rounds),
            None => format!("round budget of {} exhausted", policy.max_rounds),
        });
    }
    if let Some(faulted_at) = incident.faulted_at() {
        let elapsed = now.saturating_duration_since(faulted_at);
        if elapsed >= policy.recovery_deadline {
            return Decision::Escalate(format!(
                "recovery deadline of {} after the first survivor fault exhausted after {} round(s); {}",
                secs(policy.recovery_deadline),
                incident.rounds_sent,
                blocker
                    .as_deref()
                    .unwrap_or("every survivor was ready for a round")
            ));
        }
    }
    let overdue: Vec<(u32, Duration)> = survivors
        .iter()
        .filter_map(|&rank| {
            let held = incident.held_by_pause(rank, now)?;
            (held >= policy.pause_deadline).then_some((rank, held))
        })
        .collect();
    if !overdue.is_empty() {
        let ranks: Vec<u32> = overdue.iter().map(|&(rank, _)| rank).collect();
        let why: Vec<String> = overdue
            .iter()
            .map(|&(rank, held)| {
                format!(
                    "{rank} for {}: {}",
                    secs(held),
                    describe(&observations[&rank])
                )
            })
            .collect();
        return Decision::Escalate(format!(
            "pause deadline of {} exhausted: paused survivors {ranks:?} have not reported unhealthy since their last pause ({}); a round needs every survivor to report unhealthy",
            secs(policy.pause_deadline),
            why.join("; ")
        ));
    }

    // The round that would go out now removes exactly the ranks that
    // reported `dead`, and the lowest member hosts the store. Planning only
    // reads `store`: the host uses up a port only for a round it sends.
    let removed: Vec<u32> = incident.dead.keys().copied().collect();
    let host_rank = observations.keys().next().copied();
    let round_store = plan_store(&removed, &survivors, host_rank, store);

    if recovering.is_empty() {
        // The pause trigger. On suspicion alone (lost contact, an unknown
        // status) a pause could turn a healthy world into an escalation, so
        // then survivors are only woken.
        let pausing = policy.pause_survivors
            && suspects.is_empty()
            && (reported || !incident.dead.is_empty());
        let mut pause = Vec::new();
        let mut wake = Vec::new();
        for &rank in &healthy {
            match incident.nudge(rank, pausing, policy, now) {
                Nudge::Pause => pause.push(rank),
                Nudge::Wake => wake.push(rank),
                Nudge::Nothing => {}
            }
        }
        if !pause.is_empty() {
            // A pause takes a survivor out of service until a round. A round
            // that cannot get a store address now cannot follow, so escalate
            // before pausing anyone, as that round would.
            if let Err(why) = &round_store {
                return Decision::Escalate(why.clone());
            }
            return Decision::Pause(pause);
        }
        if !wake.is_empty() {
            return Decision::Wake(wake);
        }
    }
    if let Some(why) = blocker {
        return Decision::Wait(why);
    }

    let store = match round_store {
        Ok(store) => store,
        Err(why) => return Decision::Escalate(why),
    };
    if removed.is_empty() {
        Decision::Retry { store }
    } else {
        Decision::ScaleDown { removed, store }
    }
}

/// The store address a round must carry, if any. Needed when the round
/// removes the store's host, and on every round after one that carried an
/// address. The new host is the lowest surviving rank.
fn plan_store(
    removed: &[u32],
    survivors: &[u32],
    host_rank: Option<u32>,
    store: &StoreState,
) -> Result<Option<StoreAddr>, String> {
    let host_removed = host_rank.is_some_and(|host| removed.contains(&host));
    if !store.rebuilt && !host_removed {
        return Ok(None);
    }
    let Some(&lowest) = survivors.iter().min() else {
        return Err("no survivor can host the coordination store".to_string());
    };
    let Some(host) = store.hosts.get(&lowest) else {
        return Err(format!("no store address is known for rank {lowest}"));
    };
    let Ok(port) = u16::try_from(store.next_port) else {
        return Err(format!(
            "store port range exhausted (next port {})",
            store.next_port
        ));
    };
    Ok(Some(StoreAddr {
        host: host.clone(),
        port,
    }))
}

/// A round already sent, as [`judge_round`] sees it.
#[derive(Clone, Debug)]
pub struct SentRound<'a> {
    pub request_id: &'a str,
    pub survivors: &'a BTreeSet<u32>,
    /// Survivors whose front end refused the order outright (HTTP 4xx).
    pub refused: &'a BTreeMap<u32, String>,
    /// When the orders went out.
    pub sent_at: Instant,
    /// How long the round may run. A round that has not ended by then is
    /// fatal.
    pub timeout: Duration,
}

/// How a sent round is going.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pending,
    /// Every survivor is healthy again.
    Recovered,
    /// Every survivor's order ended without success: its front end refused
    /// it (HTTP 4xx), or the survivor reports that it failed this round. No
    /// part of the round can still start, so a new round (new request id) may
    /// be tried.
    Failed(String),
    /// The round can neither finish nor be repeated safely, for example
    /// because it has not ended when its time runs out.
    Fatal(String),
}

/// Judges a sent round from the survivors' latest observations.
///
/// vLLM answers an order before its recovery task starts, so a survivor
/// that shows no sign of the order yet may still start it, however long
/// that takes. A new round meanwhile could leave survivors working on
/// different rounds. So a round fails only once every survivor's order has
/// ended without success, and a round that has not ended when its time runs
/// out is fatal, even if no survivor took it up.
pub fn judge_round(
    round: &SentRound<'_>,
    observations: &BTreeMap<u32, Observation>,
    policy: &Policy,
    now: Instant,
) -> Verdict {
    let id = round.request_id;
    let mut recovered = Vec::new();
    // Survivors whose order ended without success, and why.
    let mut failed = Vec::new();
    let mut failed_why = Vec::new();
    let mut in_flight = Vec::new();
    // Survivors that show no sign of the order yet.
    let mut not_taken_up = Vec::new();
    let mut suspects = Vec::new();

    for &rank in round.survivors {
        let Some(observation) = observations.get(&rank) else {
            suspects.push(rank);
            continue;
        };
        let report = match observation {
            Observation::Unreachable { since, error } => {
                let down = now.saturating_duration_since(*since);
                if down >= policy.unreachable_grace {
                    return Verdict::Fatal(format!(
                        "survivor rank {rank} unreachable for {} during round {id}: {error}",
                        secs(down)
                    ));
                }
                suspects.push(rank);
                continue;
            }
            Observation::Report(report) => report,
        };
        let last = report.last_ft_request_id.as_deref();
        let ours = last == Some(id);
        if report.ft_state == Some(FtState::Recovering)
            && let Some(other) = last.filter(|other| *other != id)
        {
            return Verdict::Fatal(format!(
                "conflicting evidence: rank {rank} works on round {other}, not {id}"
            ));
        }
        match &report.status {
            EngineStatus::Dead => {
                return Verdict::Fatal(format!(
                    "survivor rank {rank} died during round {id} ({})",
                    describe(observation)
                ));
            }
            EngineStatus::Healthy => match last {
                Some(other) if other != id => {
                    return Verdict::Fatal(format!(
                        "conflicting evidence: rank {rank} is healthy but its last recovery was {other}, not {id}"
                    ));
                }
                _ if ours && report.ft_state == Some(FtState::Failed) => {
                    return Verdict::Fatal(format!(
                        "conflicting evidence: rank {rank} is healthy but refused round {id} ({})",
                        describe(observation)
                    ));
                }
                // Healthy, but its front end is still finishing the round.
                _ if report.ft_state == Some(FtState::Recovering) => in_flight.push(rank),
                // vLLM 0.34.0 drops the request id once the engine is
                // healthy again, so a healthy survivor has recovered.
                _ => recovered.push(rank),
            },
            _ => {
                if let Some(why) = round.refused.get(&rank) {
                    failed.push(rank);
                    failed_why.push(format!("{rank}: {why}"));
                } else if ours && report.ft_state == Some(FtState::Failed) {
                    failed.push(rank);
                    failed_why.push(format!(
                        "{rank}: {}",
                        report.ft_error.as_deref().unwrap_or("no reason given")
                    ));
                } else if report.ft_state == Some(FtState::Recovering) {
                    in_flight.push(rank);
                } else {
                    // No sign of the order yet (not recovering, no failure of
                    // this round): it may still start.
                    not_taken_up.push(rank);
                }
            }
        }
    }

    if recovered.len() == round.survivors.len() {
        return Verdict::Recovered;
    }
    if !recovered.is_empty() && !failed.is_empty() {
        return Verdict::Fatal(format!(
            "conflicting evidence: round {id} recovered ranks {recovered:?} but failed on [{}]",
            failed_why.join("; ")
        ));
    }
    if failed.len() == round.survivors.len() {
        return Verdict::Failed(format!("round {id} failed on [{}]", failed_why.join("; ")));
    }
    if now.saturating_duration_since(round.sent_at) >= round.timeout {
        let mut why = format!(
            "round {id} did not end within {}: recovered {recovered:?}, failed {failed:?}, in flight {in_flight:?}, not taken up {not_taken_up:?}, unreachable {suspects:?}",
            secs(round.timeout)
        );
        if !not_taken_up.is_empty() {
            why.push_str(
                "; an order not taken up may still start, so no new round can safely follow",
            );
        }
        return Verdict::Fatal(why);
    }
    Verdict::Pending
}

/// Checks that the front end of `--rank rank` serves that rank's engine. In
/// vLLM 0.34.0 the engine id is the global data-parallel rank, so another id
/// means swapped or duplicated `--rank` URLs, and every round would name the
/// wrong ranks. A missing id cannot be checked.
pub fn check_identity(rank: u32, report: &EngineReport) -> Result<(), String> {
    match report.id {
        Some(id) if id != u64::from(rank) => Err(format!(
            "the front end of --rank {rank} reports engine {id}: its URL serves another rank (check for swapped or duplicated --rank values)"
        )),
        _ => Ok(()),
    }
}

/// One-line description of an observation, for logs and escalation reasons.
pub fn describe(observation: &Observation) -> String {
    match observation {
        Observation::Unreachable { error, .. } => {
            format!("unreachable: {}", single_line(error))
        }
        Observation::Report(report) => {
            let mut text = report.status.to_string();
            if let Some(state) = &report.ft_state {
                let _ = write!(text, ", ft_state {state:?}");
            }
            if let Some(id) = &report.last_ft_request_id {
                let _ = write!(text, ", last_ft_request_id {id}");
            }
            if let Some(error) = &report.ft_error {
                let _ = write!(text, ", ft_error {error:?}");
            }
            text
        }
    }
}

/// `text` on one line: line breaks, tabs and other control characters are
/// escaped, so a multi-line error from vLLM cannot split a summary line.
pub fn single_line(text: &str) -> String {
    let mut line = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => line.push_str("\\n"),
            '\r' => line.push_str("\\r"),
            '\t' => line.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(line, "\\u{{{:x}}}", u32::from(c));
            }
            c => line.push(c),
        }
    }
    line
}

/// Seconds with millisecond precision, as logs and reasons print durations.
pub fn secs(duration: Duration) -> String {
    format!("{:.3}s", duration.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: Duration = Duration::from_secs(1);
    const ID: &str = "w-e1-r1-0000beef";

    fn policy() -> Policy {
        Policy {
            unreachable_grace: 10 * S,
            wake_after: 2 * S,
            wake_max_gap: 30 * S,
            max_rounds: 3,
            recovery_deadline: 110 * S,
            pause_survivors: false,
            pause_deadline: 75 * S,
        }
    }

    fn pausing() -> Policy {
        Policy {
            pause_survivors: true,
            ..policy()
        }
    }

    fn store(ranks: u32) -> StoreState {
        StoreState {
            rebuilt: false,
            next_port: 29650,
            hosts: (0..ranks).map(|r| (r, format!("10.0.0.{r}"))).collect(),
        }
    }

    fn report(status: EngineStatus) -> Observation {
        Observation::Report(EngineReport::with_status(status))
    }

    fn healthy() -> Observation {
        report(EngineStatus::Healthy)
    }

    fn unhealthy() -> Observation {
        report(EngineStatus::Unhealthy)
    }

    fn dead() -> Observation {
        report(EngineStatus::Dead)
    }

    fn diagnosing() -> Observation {
        report(EngineStatus::Diagnosing)
    }

    fn unreachable(since: Instant) -> Observation {
        Observation::Unreachable {
            since,
            error: "connection refused".to_string(),
        }
    }

    fn world(observations: Vec<Observation>) -> BTreeMap<u32, Observation> {
        (0u32..).zip(observations).collect()
    }

    /// Decides on a poll sent at `now` that every rank answered at once.
    fn decide_now(
        observations: &BTreeMap<u32, Observation>,
        store: &StoreState,
        incident: &mut Incident,
        policy: &Policy,
        now: Instant,
    ) -> Decision {
        decide(observations, store, incident, policy, now, now)
    }

    fn after_round(
        request_id: &str,
        status: EngineStatus,
        ft_state: Option<FtState>,
    ) -> Observation {
        Observation::Report(EngineReport {
            id: None,
            status,
            ft_state,
            last_ft_request_id: Some(request_id.to_string()),
            ft_error: Some("boom".to_string()),
        })
    }

    #[test]
    fn scale_down_removes_only_the_dead_ranks() {
        let t0 = Instant::now();
        let obs = world(vec![unhealthy(), unhealthy(), dead(), unhealthy()]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &store(4), &mut incident, &policy(), t0 + S);
        assert_eq!(
            decision,
            Decision::ScaleDown {
                removed: vec![2],
                store: None
            }
        );
        assert_eq!(incident.faulted_at(), Some(t0 + S));
    }

    #[test]
    fn losing_the_store_host_moves_the_store_to_the_lowest_survivor() {
        let t0 = Instant::now();
        let obs = world(vec![dead(), dead(), unhealthy(), unhealthy()]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &store(4), &mut incident, &policy(), t0 + S);
        assert_eq!(
            decision,
            Decision::ScaleDown {
                removed: vec![0, 1],
                store: Some(StoreAddr {
                    host: "10.0.0.2".to_string(),
                    port: 29650
                }),
            }
        );
    }

    #[test]
    fn after_a_store_round_every_round_carries_a_store() {
        let t0 = Instant::now();
        let mut state = store(4);
        state.rebuilt = true;
        state.next_port = 29652;
        state.hosts.remove(&0);
        let obs: BTreeMap<u32, Observation> =
            [(1, unhealthy()), (2, unhealthy()), (3, unhealthy())].into();
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &state, &mut incident, &policy(), t0 + S);
        assert_eq!(
            decision,
            Decision::Retry {
                store: Some(StoreAddr {
                    host: "10.0.0.1".to_string(),
                    port: 29652
                })
            }
        );
    }

    #[test]
    fn all_alive_but_unhealthy_retries() {
        let t0 = Instant::now();
        let obs = world(vec![unhealthy(); 4]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &store(4), &mut incident, &policy(), t0);
        assert_eq!(decision, Decision::Retry { store: None });
    }

    #[test]
    fn an_unreachable_rank_during_a_fault_escalates_after_the_grace() {
        let t0 = Instant::now();
        let obs = world(vec![unhealthy(), unreachable(t0), unhealthy()]);
        let mut incident = Incident::new(t0);
        let early = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 9 * S);
        assert!(
            matches!(early, Decision::Wait(ref why) if why.contains("[1]")),
            "{early:?}"
        );
        // From the grace on it escalates, never scales down, and comes before
        // the recovery deadline.
        for at in [10, 1000] {
            let late = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + at * S);
            assert!(
                matches!(late, Decision::Escalate(ref why) if why.contains("ranks [1]") && why.contains("cannot be proven dead") && !why.contains("recovery deadline")),
                "at {at}: {late:?}"
            );
        }
        assert!(incident.dead().is_empty());
        assert_eq!(incident.faulted_at(), Some(t0 + 9 * S));

        // vLLM's 503 is no proof of death either; the reason shows it.
        let gated = Observation::Unreachable {
            since: t0,
            error: "HTTP 503 Service Unavailable".to_string(),
        };
        let obs = world(vec![unhealthy(), gated, unhealthy()]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 10 * S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("cannot be proven dead") && why.contains("HTTP 503")),
            "{decision:?}"
        );
    }

    #[test]
    fn a_dead_rank_and_an_unreachable_rank_escalate_instead_of_scaling_down() {
        let t0 = Instant::now();
        let mixed = world(vec![unhealthy(), dead(), unreachable(t0), unhealthy()]);
        // Inside the grace it waits, and once rank 2 answers again the dead
        // rank alone is scaled down.
        let mut incident = Incident::new(t0);
        let wait = decide_now(&mixed, &store(4), &mut incident, &policy(), t0 + 9 * S);
        assert!(
            matches!(wait, Decision::Wait(ref why) if why.contains("[2]")),
            "{wait:?}"
        );
        let back = world(vec![unhealthy(), dead(), unhealthy(), unhealthy()]);
        assert_eq!(
            decide_now(&back, &store(4), &mut incident, &policy(), t0 + 9 * S),
            Decision::ScaleDown {
                removed: vec![1],
                store: None
            }
        );

        // Past the grace, the unreachable rank cannot be proven dead: no
        // scale-down at all.
        let mut incident = Incident::new(t0);
        let decision = decide_now(&mixed, &store(4), &mut incident, &policy(), t0 + 10 * S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("ranks [2]") && why.contains("cannot be proven dead")),
            "{decision:?}"
        );
        assert_eq!(incident.dead().keys().copied().collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn an_unreachable_rank_that_answers_within_the_grace_is_retried() {
        let t0 = Instant::now();
        let mut incident = Incident::new(t0);
        let blip = world(vec![unhealthy(), unreachable(t0), unhealthy()]);
        let wait = decide_now(&blip, &store(3), &mut incident, &policy(), t0 + 9 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        // It answers again, unhealthy like the others: the usual retry.
        let back = world(vec![unhealthy(); 3]);
        let decision = decide_now(&back, &store(3), &mut incident, &policy(), t0 + 9 * S);
        assert_eq!(decision, Decision::Retry { store: None });
    }

    #[test]
    fn healthy_survivors_are_woken_with_backoff_up_to_the_max_gap() {
        let t0 = Instant::now();
        let p = Policy {
            wake_max_gap: 10 * S,
            ..policy()
        };
        let obs = world(vec![unhealthy(), healthy(), dead(), healthy()]);
        let mut incident = Incident::new(t0);
        let state = store(4);

        let before = decide_now(&obs, &state, &mut incident, &p, t0 + S);
        assert!(matches!(before, Decision::Wait(_)), "{before:?}");
        let expect_wake_at = |at: u32, quiet_before: bool, incident: &mut Incident| {
            if quiet_before {
                let early = decide_now(&obs, &state, incident, &p, t0 + (at - 1) * S);
                assert!(matches!(early, Decision::Wait(_)), "at {at}: {early:?}");
            }
            assert_eq!(
                decide_now(&obs, &state, incident, &p, t0 + at * S),
                Decision::Wake(vec![1, 3]),
                "at {at}"
            );
            incident.record_wakes(&[1, 3], t0 + at * S);
        };
        // The gap doubles after each wake (4 s, 8 s), then stays at the
        // 10 s maximum instead of growing to 16 s.
        expect_wake_at(2, false, &mut incident);
        expect_wake_at(6, true, &mut incident);
        expect_wake_at(14, true, &mut incident);
        expect_wake_at(24, true, &mut incident);
        expect_wake_at(34, true, &mut incident);

        // The deadline runs from rank 0's fault, seen at t0 + 1 s.
        let last_chance = decide_now(&obs, &state, &mut incident, &p, t0 + 110 * S);
        assert_eq!(last_chance, Decision::Wake(vec![1, 3]));
        let gave_up = decide_now(&obs, &state, &mut incident, &p, t0 + 111 * S);
        assert!(
            matches!(gave_up, Decision::Escalate(ref why) if why.contains("deadline") && why.contains("healthy [1, 3]")),
            "{gave_up:?}"
        );
    }

    #[test]
    fn an_unreachable_rank_with_healthy_survivors_never_escalates() {
        let t0 = Instant::now();
        let p = policy();
        let obs = world(vec![healthy(), unreachable(t0), healthy()]);
        let state = store(3);
        let mut incident = Incident::new(t0);
        let mut wakes = Vec::new();
        for second in 0..=1000u64 {
            let now = t0 + Duration::from_secs(second);
            match decide_now(&obs, &state, &mut incident, &p, now) {
                Decision::Wake(ranks) => {
                    assert_eq!(ranks, [0, 2]);
                    incident.record_wakes(&ranks, now);
                    wakes.push(second);
                }
                Decision::Wait(_) => {}
                other => panic!("at {second} s: {other:?}"),
            }
        }
        assert!(incident.dead().is_empty());
        assert_eq!(incident.faulted_at(), None);
        // Wakes go on at a bounded rate: 2, 6, 14, 30 s, then every 30 s.
        assert_eq!(wakes[..5], [2, 6, 14, 30, 60]);
        assert!(wakes.windows(2).all(|gap| gap[1] - gap[0] <= 30));
        assert_eq!(wakes.len(), 36);
    }

    #[test]
    fn an_unreachable_rank_that_answers_before_any_round_is_cleared() {
        let t0 = Instant::now();
        let gone = world(vec![healthy(), unreachable(t0), healthy()]);

        let mut incident = Incident::new(t0);
        decide_now(&gone, &store(3), &mut incident, &policy(), t0 + 10 * S);
        assert!(incident.dead().is_empty());
        let back = world(vec![healthy(); 3]);
        let decision = decide_now(&back, &store(3), &mut incident, &policy(), t0 + 11 * S);
        assert_eq!(decision, Decision::Cleared);
        assert!(incident.dead().is_empty());

        // Back but faulted, like every other rank: a retry, not a
        // scale-down of a live rank.
        let mut incident = Incident::new(t0);
        decide_now(&gone, &store(3), &mut incident, &policy(), t0 + 10 * S);
        let faulted = world(vec![unhealthy(); 3]);
        let decision = decide_now(&faulted, &store(3), &mut incident, &policy(), t0 + 11 * S);
        assert_eq!(decision, Decision::Retry { store: None });
    }

    #[test]
    fn a_scaled_down_rank_that_answers_again_is_conflicting_evidence() {
        let t0 = Instant::now();
        let mut incident = Incident::new(t0);
        let first = world(vec![unhealthy(), dead(), unhealthy()]);
        assert_eq!(
            decide_now(&first, &store(3), &mut incident, &policy(), t0),
            Decision::ScaleDown {
                removed: vec![1],
                store: None
            }
        );
        // The round failed, and the rank it removed answers again.
        incident.record_round([0, 2]);
        let back = world(vec![unhealthy(), healthy(), unhealthy()]);
        let decision = decide_now(&back, &store(3), &mut incident, &policy(), t0 + S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("conflicting")),
            "{decision:?}"
        );
    }

    #[test]
    fn the_deadline_starts_at_the_first_survivor_fault() {
        let t0 = Instant::now();
        let p = policy();
        let state = store(3);
        let mut incident = Incident::new(t0);
        // Rank 1 is out of reach from t0 while the survivors stay healthy.
        let quiet = world(vec![healthy(), unreachable(t0), healthy()]);
        for at in [10, 200, 500] {
            let decision = decide_now(&quiet, &state, &mut incident, &p, t0 + at * S);
            assert!(
                !matches!(decision, Decision::Escalate(_)),
                "at {at}: {decision:?}"
            );
        }
        assert_eq!(incident.faulted_at(), None);
        // Rank 1 answers again, reporting dead, and rank 0 faults at 500 s:
        // vLLM's clock and the deadline start now.
        let faulted = world(vec![unhealthy(), dead(), healthy()]);
        decide_now(&faulted, &state, &mut incident, &p, t0 + 500 * S);
        assert_eq!(incident.faulted_at(), Some(t0 + 500 * S));
        let before = decide_now(&faulted, &state, &mut incident, &p, t0 + 609 * S);
        assert!(!matches!(before, Decision::Escalate(_)), "{before:?}");
        let after = decide_now(&faulted, &state, &mut incident, &p, t0 + 610 * S);
        assert!(
            matches!(after, Decision::Escalate(ref why) if why.contains("deadline")),
            "{after:?}"
        );
    }

    #[test]
    fn a_rank_that_reports_a_fault_and_then_dies_does_not_start_the_deadline() {
        let t0 = Instant::now();
        let p = policy();
        let state = store(3);
        let mut incident = Incident::new(t0);
        // Rank 1 notices its own failure first and goes `diagnosing`, then
        // `dead` (vLLM's on_fault, then on_executor_failed), while the
        // survivors still answer healthy.
        let diagnosing = world(vec![healthy(), report(EngineStatus::Diagnosing), healthy()]);
        decide_now(&diagnosing, &state, &mut incident, &p, t0);
        assert_eq!(incident.faulted_at(), Some(t0));
        let died = world(vec![healthy(), dead(), healthy()]);
        decide_now(&died, &state, &mut incident, &p, t0 + S);
        assert_eq!(incident.faulted_at(), None);
        // The survivors fault 30 s later: their recovery clocks start now.
        let faulted = world(vec![unhealthy(), dead(), unhealthy()]);
        decide_now(&faulted, &state, &mut incident, &p, t0 + 30 * S);
        assert_eq!(incident.faulted_at(), Some(t0 + 30 * S));
        let scale_down = Decision::ScaleDown {
            removed: vec![1],
            store: None,
        };
        assert_eq!(
            decide_now(&faulted, &state, &mut incident, &p, t0 + 110 * S),
            scale_down
        );
        assert_eq!(
            decide_now(&faulted, &state, &mut incident, &p, t0 + 139 * S),
            scale_down
        );
        let after = decide_now(&faulted, &state, &mut incident, &p, t0 + 140 * S);
        assert!(
            matches!(after, Decision::Escalate(ref why) if why.contains("recovery deadline")),
            "{after:?}"
        );
    }

    #[test]
    fn a_survivor_that_faulted_before_a_rank_died_keeps_its_own_time() {
        let t0 = Instant::now();
        let p = policy();
        let state = store(3);
        let mut incident = Incident::new(t0);
        // Rank 1 reports `diagnosing` first, rank 0 faults 5 s later, and
        // then rank 1 reports `dead`.
        let diagnosing = world(vec![healthy(), report(EngineStatus::Diagnosing), healthy()]);
        decide_now(&diagnosing, &state, &mut incident, &p, t0);
        let faulted = world(vec![
            unhealthy(),
            report(EngineStatus::Diagnosing),
            healthy(),
        ]);
        decide_now(&faulted, &state, &mut incident, &p, t0 + 5 * S);
        assert_eq!(incident.faulted_at(), Some(t0));
        let died = world(vec![unhealthy(), dead(), healthy()]);
        decide_now(&died, &state, &mut incident, &p, t0 + 6 * S);
        // The deadline runs from rank 0's fault: neither from rank 1's report
        // nor from its death.
        assert_eq!(incident.faulted_at(), Some(t0 + 5 * S));
        let before = decide_now(&died, &state, &mut incident, &p, t0 + 114 * S);
        assert!(!matches!(before, Decision::Escalate(_)), "{before:?}");
        let after = decide_now(&died, &state, &mut incident, &p, t0 + 115 * S);
        assert!(
            matches!(after, Decision::Escalate(ref why) if why.contains("recovery deadline")),
            "{after:?}"
        );
    }

    #[test]
    fn diagnosing_or_unknown_ranks_hold_the_round() {
        let t0 = Instant::now();
        let obs = world(vec![
            unhealthy(),
            report(EngineStatus::Diagnosing),
            report(EngineStatus::Unknown("paused".to_string())),
        ]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 5 * S);
        assert!(
            matches!(decision, Decision::Wait(ref why) if why.contains("1 (diagnosing)") && why.contains("paused")),
            "{decision:?}"
        );
    }

    #[test]
    fn a_recovery_in_flight_is_left_alone() {
        let t0 = Instant::now();
        let busy = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering));
        let obs = world(vec![busy.clone(), unhealthy(), healthy()]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 5 * S);
        assert!(
            matches!(decision, Decision::Wait(ref why) if why.contains("in flight")),
            "{decision:?}"
        );

        // No round of this incident started it, so a rank unreachable past
        // the grace does not cut it short: the deadline bounds it.
        let partial = world(vec![busy, unhealthy(), unreachable(t0)]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&partial, &store(3), &mut incident, &policy(), t0 + 50 * S);
        assert!(
            matches!(decision, Decision::Wait(ref why) if why.contains("in flight")),
            "{decision:?}"
        );
        // The deadline ends that wait while the recovery is still in flight.
        let late = decide_now(&partial, &store(3), &mut incident, &policy(), t0 + 160 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("recovery deadline") && why.contains("in flight")),
            "{late:?}"
        );
    }

    #[test]
    fn a_fault_that_clears_without_a_round_stops_the_deadline() {
        let t0 = Instant::now();
        let p = policy();
        let state = store(3);
        let mut incident = Incident::new(t0);
        // A recovery that no round of this incident started is in flight
        // while rank 2 is out of reach: the deadline starts at 50 s.
        let busy = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering));
        let partial = world(vec![busy, unhealthy(), unreachable(t0)]);
        let decision = decide_now(&partial, &state, &mut incident, &p, t0 + 50 * S);
        assert!(
            matches!(decision, Decision::Wait(ref why) if why.contains("in flight")),
            "{decision:?}"
        );
        assert_eq!(incident.faulted_at(), Some(t0 + 50 * S));
        // vLLM finishes it and every survivor that answers is healthy again,
        // while rank 2 stays unreachable. That is no fault report: the
        // deadline stops, and nothing escalates long after it would have run
        // out.
        let over = world(vec![healthy(), healthy(), unreachable(t0)]);
        for at in [100, 160, 400] {
            let decision = decide_now(&over, &state, &mut incident, &p, t0 + at * S);
            assert_eq!(decision, Decision::Wake(vec![0, 1]), "at {at}");
            assert_eq!(incident.faulted_at(), None, "at {at}");
        }
        // Between wakes it waits, and says why.
        incident.record_wakes(&[0, 1], t0 + 400 * S);
        let quiet = decide_now(&over, &state, &mut incident, &p, t0 + 401 * S);
        assert!(
            matches!(quiet, Decision::Wait(ref why) if why.contains("which is no fault report")),
            "{quiet:?}"
        );
        // A new fault starts the deadline again, and rank 2, unreachable far
        // past the grace, cannot be proven dead: escalate at once.
        let again = world(vec![unhealthy(), unhealthy(), unreachable(t0)]);
        let decision = decide_now(&again, &state, &mut incident, &p, t0 + 402 * S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("cannot be proven dead") && !why.contains("recovery deadline")),
            "{decision:?}"
        );
        assert_eq!(incident.faulted_at(), Some(t0 + 402 * S));
    }

    #[test]
    fn a_faulted_survivor_that_only_goes_silent_keeps_the_deadline() {
        let t0 = Instant::now();
        let p = policy();
        let state = store(2);
        let mut incident = Incident::new(t0);
        // Rank 0 faults at 30 s while rank 1, hung, still answers healthy.
        decide_now(
            &world(vec![unhealthy(), healthy()]),
            &state,
            &mut incident,
            &p,
            t0 + 30 * S,
        );
        assert_eq!(incident.faulted_at(), Some(t0 + 30 * S));
        // One status poll of rank 0 fails. Its fault has not cleared: inside
        // vLLM it still waits, and its own 120 s clock still runs.
        let blip = world(vec![unreachable(t0 + 100 * S), healthy()]);
        let decision = decide_now(&blip, &state, &mut incident, &p, t0 + 102 * S);
        assert!(!matches!(decision, Decision::Escalate(_)), "{decision:?}");
        assert_eq!(incident.faulted_at(), Some(t0 + 30 * S));
        // Every poll fails for one step: still not cleared.
        let dark = world(vec![unreachable(t0 + 103 * S), unreachable(t0 + 103 * S)]);
        decide_now(&dark, &state, &mut incident, &p, t0 + 104 * S);
        assert_eq!(incident.faulted_at(), Some(t0 + 30 * S));
        // The deadline still ends it 110 s after the fault, before vLLM's own
        // exit at 120 s.
        let late = decide_now(&blip, &state, &mut incident, &p, t0 + 140 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("recovery deadline")),
            "{late:?}"
        );
    }

    #[test]
    fn a_cleared_fault_keeps_the_deadline_once_a_rank_reported_dead() {
        let t0 = Instant::now();
        // No wakes in this window, so the wait shows its reason.
        let p = Policy {
            wake_after: 1000 * S,
            ..policy()
        };
        let state = store(3);
        let mut incident = Incident::new(t0);
        decide_now(
            &world(vec![unhealthy(), dead(), healthy()]),
            &state,
            &mut incident,
            &p,
            t0 + 5 * S,
        );
        assert_eq!(incident.faulted_at(), Some(t0 + 5 * S));
        // Rank 0 answers healthy again while rank 2 is out of reach. Rank 1
        // reported dead, so the deadline keeps running.
        let quiet = world(vec![healthy(), dead(), unreachable(t0 + 6 * S)]);
        let decision = decide_now(&quiet, &state, &mut incident, &p, t0 + 8 * S);
        assert!(
            matches!(decision, Decision::Wait(ref why) if why.contains("earlier survivor fault")),
            "{decision:?}"
        );
        assert_eq!(incident.faulted_at(), Some(t0 + 5 * S));
        let before = decide_now(&quiet, &state, &mut incident, &p, t0 + 114 * S);
        assert!(!matches!(before, Decision::Escalate(_)), "{before:?}");
        let after = decide_now(&quiet, &state, &mut incident, &p, t0 + 115 * S);
        assert!(
            matches!(after, Decision::Escalate(ref why) if why.contains("recovery deadline") && why.contains("earlier survivor fault")),
            "{after:?}"
        );
    }

    #[test]
    fn escalates_without_survivors_deadline_or_budget() {
        let t0 = Instant::now();
        let p = policy();
        let mut incident = Incident::new(t0);
        let none = decide_now(
            &world(vec![dead(), dead()]),
            &store(2),
            &mut incident,
            &p,
            t0,
        );
        assert!(matches!(none, Decision::Escalate(ref why) if why.contains("no survivors")));

        let obs = world(vec![unhealthy(), unhealthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&obs, &store(2), &mut incident, &p, t0),
            Decision::Retry { store: None }
        );
        let late = decide_now(&obs, &store(2), &mut incident, &p, t0 + 110 * S);
        assert!(matches!(late, Decision::Escalate(ref why) if why.contains("deadline")));

        let mut incident = Incident::new(t0);
        for _ in 0..3 {
            incident.record_round([0, 1]);
        }
        let spent = decide_now(&obs, &store(2), &mut incident, &p, t0 + S);
        assert!(matches!(spent, Decision::Escalate(ref why) if why.contains("budget")));
    }

    #[test]
    fn a_spent_round_budget_escalates_at_once_whatever_the_survivors_report() {
        let t0 = Instant::now();
        let p = policy();
        // Rank 2 is not ready for a round: diagnosing, healthy (due a wake),
        // or unreachable within the grace.
        for (label, rank_2) in [
            ("diagnosing", report(EngineStatus::Diagnosing)),
            ("healthy", healthy()),
            ("unreachable", unreachable(t0 + 4 * S)),
        ] {
            let obs = world(vec![unhealthy(), unhealthy(), rank_2]);
            let mut incident = Incident::new(t0);
            for _ in 1..p.max_rounds {
                incident.record_round([0, 1, 2]);
            }
            // With a round left, the controller waits or wakes.
            let waits = decide_now(&obs, &store(3), &mut incident, &p, t0 + 5 * S);
            assert!(
                matches!(waits, Decision::Wait(_) | Decision::Wake(_)),
                "{label}: {waits:?}"
            );
            // With none left, only an escalation can end the incident, so it
            // comes at once instead of at the recovery deadline.
            incident.record_round([0, 1, 2]);
            let spent = decide_now(&obs, &store(3), &mut incident, &p, t0 + 5 * S);
            assert!(
                matches!(spent, Decision::Escalate(ref why) if why.starts_with("round budget of 3 exhausted")),
                "{label}: {spent:?}"
            );
        }
    }

    #[test]
    fn losing_contact_with_every_rank_is_not_a_fault() {
        let t0 = Instant::now();
        let obs = world(vec![unreachable(t0); 3]);
        let mut incident = Incident::new(t0);
        for at in [0, 10, 110, 1000] {
            let decision = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + at * S);
            assert!(
                matches!(decision, Decision::Wait(ref why) if why.contains("[0, 1, 2]")),
                "at {at}: {decision:?}"
            );
        }
        assert!(incident.dead().is_empty());
        assert_eq!(incident.faulted_at(), None);
    }

    #[test]
    fn an_unreachable_round_survivor_escalates_after_the_grace() {
        let t0 = Instant::now();
        // A round sent to ranks 0, 1 and 2 failed; rank 0 got its order late
        // and still works on it, and rank 2 is unreachable.
        let busy = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering));
        let obs = world(vec![busy, unhealthy(), unreachable(t0)]);
        let mut incident = Incident::new(t0);
        incident.record_round([0, 1, 2]);
        let early = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 9 * S);
        assert!(
            matches!(early, Decision::Wait(ref why) if why.contains("in flight")),
            "{early:?}"
        );
        let late = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 10 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("ranks [2]") && why.contains("cannot be proven dead")),
            "{late:?}"
        );

        // So do round survivors that are all unreachable.
        let gone = world(vec![unreachable(t0); 3]);
        let mut incident = Incident::new(t0);
        incident.record_round([0, 1, 2]);
        let decision = decide_now(&gone, &store(3), &mut incident, &policy(), t0 + 10 * S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("ranks [0, 1, 2]")),
            "{decision:?}"
        );
    }

    #[test]
    fn a_dead_round_survivor_escalates() {
        let t0 = Instant::now();
        let mut incident = Incident::new(t0);
        incident.record_round([0, 1, 3]);
        let obs = world(vec![unhealthy(), dead(), dead(), unhealthy()]);
        let decision = decide_now(&obs, &store(4), &mut incident, &policy(), t0 + S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("rank 1")),
            "{decision:?}"
        );
    }

    #[test]
    fn a_rank_reported_dead_that_answers_again_is_conflicting_evidence() {
        let t0 = Instant::now();
        let mut incident = Incident::new(t0);
        let first = world(vec![unhealthy(), dead(), healthy()]);
        assert!(matches!(
            decide_now(&first, &store(3), &mut incident, &policy(), t0),
            Decision::Wait(_)
        ));
        assert_eq!(incident.dead().get(&1), Some(&DeadCause::Reported));
        // Gone for good is consistent...
        let gone = world(vec![unhealthy(), unreachable(t0), healthy()]);
        assert!(matches!(
            decide_now(&gone, &store(3), &mut incident, &policy(), t0 + S),
            Decision::Wait(_)
        ));
        // ...a restarted process is not, even before any round.
        let back = world(vec![unhealthy(), healthy(), healthy()]);
        let decision = decide_now(&back, &store(3), &mut incident, &policy(), t0 + S);
        assert!(
            matches!(decision, Decision::Escalate(ref why) if why.contains("conflicting")),
            "{decision:?}"
        );
    }

    #[test]
    fn a_rank_that_reported_dead_stays_dead_when_it_becomes_unreachable() {
        let t0 = Instant::now();
        let mut incident = Incident::new(t0);
        let reported = world(vec![healthy(), dead(), healthy()]);
        assert!(matches!(
            decide_now(&reported, &store(3), &mut incident, &policy(), t0),
            Decision::Wait(_)
        ));
        // Its front end exits; long after the grace the survivors fault.
        let gone = world(vec![unhealthy(), unreachable(t0 + S), unhealthy()]);
        assert_eq!(
            decide_now(&gone, &store(3), &mut incident, &policy(), t0 + 30 * S),
            Decision::ScaleDown {
                removed: vec![1],
                store: None
            }
        );
        assert_eq!(incident.dead().get(&1), Some(&DeadCause::Reported));
    }

    #[test]
    fn a_dead_rank_with_every_other_rank_unreachable_escalates_after_the_grace() {
        let t0 = Instant::now();
        // Rank 0's `dead` answer is the only fault report the controller can
        // see: no survivor answers.
        let obs = world(vec![dead(), unreachable(t0), unreachable(t0)]);
        let mut incident = Incident::new(t0);
        let early = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 9 * S);
        assert!(
            matches!(early, Decision::Wait(ref why) if why.contains("[1, 2]")),
            "{early:?}"
        );
        let late = decide_now(&obs, &store(3), &mut incident, &policy(), t0 + 10 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("ranks [1, 2]") && why.contains("cannot be proven dead")),
            "{late:?}"
        );
        assert_eq!(incident.dead().keys().copied().collect::<Vec<_>>(), [0]);
        assert_eq!(incident.faulted_at(), None);

        // While another survivor answers, this is the usual start of an
        // incident: wait for the survivors to notice, and wake them.
        let obs = world(vec![healthy(), dead(), unreachable(t0), healthy()]);
        let mut incident = Incident::new(t0);
        for second in 0..=200u64 {
            let now = t0 + Duration::from_secs(second);
            match decide_now(&obs, &store(4), &mut incident, &policy(), now) {
                Decision::Wake(ranks) => incident.record_wakes(&ranks, now),
                Decision::Wait(_) => {}
                other => panic!("at {second} s: {other:?}"),
            }
        }
        assert_eq!(incident.faulted_at(), None);
    }

    #[test]
    fn running_out_of_store_ports_escalates() {
        let t0 = Instant::now();
        let mut state = store(2);
        state.next_port = u32::from(u16::MAX) + 1;
        let obs = world(vec![dead(), unhealthy()]);
        let mut incident = Incident::new(t0);
        let decision = decide_now(&obs, &state, &mut incident, &policy(), t0);
        assert!(matches!(decision, Decision::Escalate(ref why) if why.contains("port range")));
    }

    #[test]
    fn a_pause_trigger_pauses_healthy_survivors_at_once() {
        let t0 = Instant::now();
        // The idle world: rank 2 reports dead while the survivors still
        // answer healthy. They are paused on that very poll, without waiting
        // `wake_after`.
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &store(4), &mut incident, &pausing(), t0),
            Decision::Pause(vec![0, 1, 3])
        );
        // A survivor's own `diagnosing` or `unhealthy` is a trigger too.
        for (label, faulted) in [("diagnosing", diagnosing()), ("unhealthy", unhealthy())] {
            let obs = world(vec![faulted, healthy()]);
            let mut incident = Incident::new(t0);
            assert_eq!(
                decide_now(&obs, &store(2), &mut incident, &pausing(), t0),
                Decision::Pause(vec![1]),
                "{label}"
            );
        }
        // Without the option the idle world waits, then gets the usual wakes.
        let mut incident = Incident::new(t0);
        let early = decide_now(&idle, &store(4), &mut incident, &policy(), t0);
        assert!(matches!(early, Decision::Wait(_)), "{early:?}");
        assert_eq!(
            decide_now(&idle, &store(4), &mut incident, &policy(), t0 + 2 * S),
            Decision::Wake(vec![0, 1, 3])
        );
    }

    #[test]
    fn suspicion_alone_or_a_survivor_out_of_contact_only_wakes() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        // Lost contact with rank 1 is no report from vLLM: the same wakes as
        // without the option, and never a pause.
        let lost = world(vec![healthy(), unreachable(t0), healthy()]);
        let mut incident = Incident::new(t0);
        let mut wakes = Vec::new();
        for second in 0..=1000u64 {
            let now = t0 + Duration::from_secs(second);
            match decide_now(&lost, &state, &mut incident, &p, now) {
                Decision::Wake(ranks) => {
                    assert_eq!(ranks, [0, 2]);
                    incident.record_wakes(&ranks, now);
                    wakes.push(second);
                }
                Decision::Wait(_) => {}
                other => panic!("at {second} s: {other:?}"),
            }
        }
        assert_eq!(wakes[..5], [2, 6, 14, 30, 60]);
        assert_eq!(wakes.len(), 36);

        // Neither is a status this controller does not know.
        let odd = world(vec![
            healthy(),
            report(EngineStatus::Unknown("x".to_string())),
            healthy(),
        ]);
        let mut incident = Incident::new(t0);
        for second in 0..=100u64 {
            let now = t0 + Duration::from_secs(second);
            match decide_now(&odd, &state, &mut incident, &p, now) {
                Decision::Wake(ranks) => incident.record_wakes(&ranks, now),
                Decision::Wait(_) => {}
                other => panic!("at {second} s: {other:?}"),
            }
        }

        // A rank that reported dead is a trigger, but not while a survivor is
        // out of reach: then survivors are only woken. Once every survivor
        // answers again, the pause goes out.
        let mixed = world(vec![healthy(), dead(), unreachable(t0), healthy()]);
        let mut incident = Incident::new(t0);
        let wait = decide_now(&mixed, &store(4), &mut incident, &p, t0);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(
            decide_now(&mixed, &store(4), &mut incident, &p, t0 + 2 * S),
            Decision::Wake(vec![0, 3])
        );
        incident.record_wakes(&[0, 3], t0 + 2 * S);
        let back = world(vec![healthy(), dead(), healthy(), healthy()]);
        assert_eq!(
            decide_now(&back, &store(4), &mut incident, &p, t0 + 3 * S),
            Decision::Pause(vec![0, 2, 3])
        );
    }

    #[test]
    fn with_pauses_turned_off_mid_incident_survivors_get_the_usual_wakes() {
        let t0 = Instant::now();
        let state = store(3);
        let first = world(vec![unhealthy(), healthy(), healthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&first, &state, &mut incident, &pausing(), t0),
            Decision::Pause(vec![1, 2])
        );
        incident.record_pauses(&[1, 2], &[2], &[], t0);
        // Rank 1 took its pause. Rank 2's front end refused it (HTTP 400), so
        // the host turns pauses off for the rest of its run. Rank 2 gets the
        // usual wakes, the first `wake_after` after the incident started, and
        // never another pause.
        let mixed = world(vec![unhealthy(), unhealthy(), healthy()]);
        let mut wakes = Vec::new();
        for second in 1..=60u64 {
            let now = t0 + Duration::from_secs(second);
            match decide_now(&mixed, &state, &mut incident, &policy(), now) {
                Decision::Wake(ranks) => {
                    assert_eq!(ranks, [2]);
                    incident.record_wakes(&ranks, now);
                    wakes.push(second);
                }
                Decision::Wait(_) => {}
                other => panic!("at {second} s: {other:?}"),
            }
        }
        assert_eq!(wakes, [2, 6, 14, 30, 60]);
        // The core keeps no memory across incidents: with pauses on, a new
        // incident pauses rank 2 again.
        let later = t0 + 100 * S;
        let mut incident = Incident::new(later);
        assert_eq!(
            decide_now(&mixed, &state, &mut incident, &pausing(), later),
            Decision::Pause(vec![2])
        );
    }

    #[test]
    fn a_pause_that_does_not_take_is_sent_at_most_three_times_then_the_rank_is_woken() {
        let t0 = Instant::now();
        let p = pausing();
        // Rank 1 stays healthy: none of its pauses takes.
        let obs = world(vec![unhealthy(), healthy()]);
        let state = store(2);
        let mut incident = Incident::new(t0);
        let mut pauses = Vec::new();
        let mut wakes = Vec::new();
        // One poll every 0.5 s for 40 s; `half` counts half seconds.
        for half in 0..=80u32 {
            let now = t0 + half * S / 2;
            match decide_now(&obs, &state, &mut incident, &p, now) {
                Decision::Pause(ranks) => {
                    assert_eq!(ranks, [1]);
                    incident.record_pauses(&ranks, &[], &[], now);
                    pauses.push(half);
                }
                Decision::Wake(ranks) => {
                    assert_eq!(ranks, [1]);
                    incident.record_wakes(&ranks, now);
                    wakes.push(half);
                }
                Decision::Wait(_) => {}
                other => panic!("at {half} half seconds: {other:?}"),
            }
        }
        // Paused at 0 s, 2 s and 4 s, then woken at 6 s, 10 s, 18 s and 34 s.
        assert_eq!(pauses, [0, 4, 8]);
        assert_eq!(wakes, [12, 20, 36, 68]);
    }

    #[test]
    fn paused_survivors_get_the_usual_round_and_pauses_are_no_rounds() {
        let t0 = Instant::now();
        let p = Policy {
            max_rounds: 1,
            ..pausing()
        };
        let state = store(3);
        let idle = world(vec![healthy(), healthy(), dead()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1])
        );
        incident.record_pauses(&[0, 1], &[], &[], t0);
        // The pauses show at once as `diagnosing`. That is no fault yet:
        // vLLM's own clock starts only after the rank reports `unhealthy`,
        // and so does the recovery deadline.
        let stopping = world(vec![diagnosing(), diagnosing(), dead()]);
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + S);
        assert!(
            matches!(wait, Decision::Wait(ref why) if why.contains("0 (diagnosing)")),
            "{wait:?}"
        );
        assert_eq!(incident.faulted_at(), None);
        // Once every survivor is unhealthy, the usual scale-down goes out,
        // and the pauses used none of the round budget.
        let paused = world(vec![unhealthy(), unhealthy(), dead()]);
        let scale_down = Decision::ScaleDown {
            removed: vec![2],
            store: None,
        };
        assert_eq!(
            decide_now(&paused, &state, &mut incident, &p, t0 + 2 * S),
            scale_down
        );
        assert_eq!(incident.faulted_at(), Some(t0 + 2 * S));
        assert_eq!(incident.rounds_sent(), 0);
        // The deadline runs from that `unhealthy`.
        assert_eq!(
            decide_now(&paused, &state, &mut incident, &p, t0 + 111 * S),
            scale_down
        );
        let late = decide_now(&paused, &state, &mut incident, &p, t0 + 112 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("recovery deadline")),
            "{late:?}"
        );

        // A paused rank that then reports dead is scaled down with the
        // others: a pause is no round, so this is no death after a round.
        let mut incident = Incident::new(t0);
        incident.record_pauses(&[0, 1], &[], &[], t0);
        let died = world(vec![unhealthy(), dead(), dead()]);
        assert_eq!(
            decide_now(&died, &state, &mut incident, &p, t0 + S),
            Decision::ScaleDown {
                removed: vec![1, 2],
                store: None
            }
        );
    }

    #[test]
    fn a_rank_lost_while_paused_survivors_report_diagnosing_escalates() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        let mut incident = Incident::new(t0);
        // Rank 1 reports dead while the survivors still answer healthy: both
        // get a pause.
        let idle = world(vec![healthy(), dead(), healthy()]);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 2])
        );
        incident.record_pauses(&[0, 2], &[], &[], t0);
        // Both are busy: the pause cannot end the step that hangs on the dead
        // peer, so they report `diagnosing` until it ends. Then rank 2's
        // front end stops answering. Rank 0's `diagnosing` is still vLLM's
        // report of a fault, so the lost rank escalates after the grace, as
        // with any other fault report, although no deadline runs yet.
        let lost_at = t0 + S;
        let lost = world(vec![diagnosing(), dead(), unreachable(lost_at)]);
        let wait = decide_now(&lost, &state, &mut incident, &p, lost_at + 9 * S);
        assert!(
            matches!(wait, Decision::Wait(ref why) if why.contains("ranks [2] are unreachable; escalating")),
            "{wait:?}"
        );
        let gone = decide_now(&lost, &state, &mut incident, &p, lost_at + 10 * S);
        assert!(
            matches!(gone, Decision::Escalate(ref why) if why.contains("cannot be proven dead")),
            "{gone:?}"
        );
        // The lost-rank rule ended the wait, not the deadline: the paused
        // survivor's `diagnosing` started none.
        assert_eq!(incident.faulted_at(), None);
    }

    #[test]
    fn only_a_pause_that_may_have_stopped_a_survivor_delays_its_deadline() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(4);
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let stopping = world(vec![diagnosing(), diagnosing(), dead(), diagnosing()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        // Rank 0's front end accepted its pause, and rank 3's pause got no
        // answer: either pause may have stopped its rank. Rank 1's front end
        // declined its pause (HTTP 4xx).
        incident.record_pauses(&[0, 1, 3], &[1], &[3], t0);
        assert!(incident.paused(0) && !incident.paused(1) && incident.paused(3));
        // All three report `diagnosing`. Only rank 1's is surely its own
        // fault report, and it starts the deadline.
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(incident.faulted_at(), Some(t0 + S));

        // A dry run sends no pause, so every `diagnosing` is the survivor's
        // own fault report.
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        incident.record_pauses(&[0, 1, 3], &[0, 1, 3], &[], t0);
        assert!([0, 1, 3].iter().all(|&rank| !incident.paused(rank)));
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(incident.faulted_at(), Some(t0 + S));
    }

    #[test]
    fn a_declined_second_pause_leaves_the_first_one_in_force() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        let mut incident = Incident::new(t0);
        let idle = world(vec![healthy(), dead(), healthy()]);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 2])
        );
        // Both front ends accept their pause (HTTP 202).
        incident.record_pauses(&[0, 2], &[], &[], t0);
        // Rank 0's front end still answers `healthy`, on polls sent too soon
        // to show the pause, so rank 0 gets a second pause. Its front end
        // declines that one (HTTP 4xx, such as a 429 from a gateway).
        let stale = world(vec![healthy(), dead(), diagnosing()]);
        let wait = decide_now(&stale, &state, &mut incident, &p, t0 + 3 * S / 2);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(
            decide(
                &stale,
                &state,
                &mut incident,
                &p,
                t0 + 3 * S / 2,
                t0 + 2 * S
            ),
            Decision::Pause(vec![0])
        );
        incident.record_pauses(&[0], &[0], &[], t0 + 2 * S);
        assert!(incident.paused(0));
        // The first pause took. Rank 0's `diagnosing` comes from it, so it
        // starts no deadline.
        let stopping = world(vec![diagnosing(), dead(), diagnosing()]);
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + 5 * S / 2);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(incident.faulted_at(), None);
    }

    #[test]
    fn a_pause_counts_as_missed_only_from_a_poll_sent_wake_after_later() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(4);
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        // The next poll, sent at 0.5 s, ends late: rank 3's front end stopped
        // answering, and its status call timed out. Rank 0 answered at once,
        // before its engine told its front end about the pause, so its
        // `healthy` shows nothing, although the poll ended `wake_after` (2 s)
        // after the pause. With a rank unreachable, rank 0 gets a wake, not a
        // pause.
        let late = world(vec![
            healthy(),
            diagnosing(),
            dead(),
            unreachable(t0 + S / 2),
        ]);
        let at = t0 + 5 * S / 2;
        assert_eq!(
            decide(&late, &state, &mut incident, &p, t0 + S / 2, at),
            Decision::Wake(vec![0])
        );
        incident.record_wakes(&[0], at);
        assert!(incident.paused(0));

        // The pause took: the next poll shows it, and it starts no deadline.
        let mut took = incident.clone();
        let stopping = world(vec![
            diagnosing(),
            diagnosing(),
            dead(),
            unreachable(t0 + S / 2),
        ]);
        let wait = decide_now(&stopping, &state, &mut took, &p, at + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(took.faulted_at(), None);

        // The pause missed: the next poll, sent `wake_after` after the pause,
        // still finds rank 0 healthy. From then on its `diagnosing` is its
        // own fault report and starts the deadline.
        let wait = decide_now(&late, &state, &mut incident, &p, at + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert!(!incident.paused(0));
        let wait = decide_now(&stopping, &state, &mut incident, &p, at + 2 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(incident.faulted_at(), Some(at + 2 * S));
    }

    #[test]
    fn a_slow_poll_counts_from_when_it_was_sent_not_from_the_last_decision() {
        // Polls every 3 s. Rank 0's front end answers its pause with 202 at
        // 0.1 s, but its engine never pauses.
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        let mut incident = Incident::new(t0);
        let idle = world(vec![healthy(), dead(), healthy()]);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 2])
        );
        incident.record_pauses(&[0, 2], &[], &[], t0 + S / 10);
        assert!(incident.paused(0));
        // The next poll goes out at 3 s, `wake_after` (2 s) and more after
        // that answer, and rank 0 still answers `healthy`: the pause missed
        // it, although the last decision came at 0 s.
        let missed = world(vec![healthy(), dead(), diagnosing()]);
        assert_eq!(
            decide(
                &missed,
                &state,
                &mut incident,
                &p,
                t0 + 3 * S,
                t0 + 3 * S + S / 10
            ),
            Decision::Pause(vec![0])
        );
        assert!(!incident.paused(0));
        // Its front end declines the second pause (HTTP 4xx). That leaves
        // no pause in force, so rank 0's later `diagnosing` is its own fault
        // report and starts the deadline.
        incident.record_pauses(&[0], &[0], &[], t0 + 3 * S + S / 5);
        assert!(!incident.paused(0));
        let faulted = world(vec![diagnosing(), dead(), diagnosing()]);
        let wait = decide_now(&faulted, &state, &mut incident, &p, t0 + 6 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(incident.faulted_at(), Some(t0 + 6 * S));
    }

    #[test]
    fn a_pause_that_got_no_answer_is_not_sent_again_and_the_rank_is_woken() {
        // Rank 0's pause gets no answer (a timeout, or a 503 from a gateway
        // that may still deliver it). Rank 2's is answered with 202 and its
        // engine never pauses.
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        let mut incident = Incident::new(t0);
        let idle = world(vec![healthy(), dead(), healthy()]);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 2])
        );
        incident.record_pauses(&[0, 2], &[], &[0], t0);
        // The unanswered pause may have arrived, so it delays rank 0's
        // deadline as any pause does.
        assert!(incident.paused(0) && incident.paused(2));
        let wait = decide_now(&idle, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        // Both are still healthy `wake_after` later. A second pause to rank 0
        // could reach its engine after the first one, which may arrive after
        // the round has recovered it, so rank 0 gets a wake. Rank 2's pause
        // was answered, so it gets another.
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0 + 2 * S),
            Decision::Pause(vec![2])
        );
        incident.record_pauses(&[2], &[], &[], t0 + 2 * S);
        let woken = decide_now(&idle, &state, &mut incident, &p, t0 + 5 * S / 2);
        assert_eq!(woken, Decision::Wake(vec![0]));
    }

    #[test]
    fn the_round_after_pauses_carries_the_store_address_planned_for_them() {
        let t0 = Instant::now();
        let p = pausing();
        // After a store round every round carries the store on a new port.
        let mut state = store(4);
        state.rebuilt = true;
        state.next_port = 29652;
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let mut incident = Incident::new(t0);
        // The pauses' poll planned this round too: had no port been left,
        // it would have escalated instead (see below).
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        let paused = world(vec![unhealthy(), unhealthy(), dead(), unhealthy()]);
        assert_eq!(
            decide_now(&paused, &state, &mut incident, &p, t0 + S),
            Decision::ScaleDown {
                removed: vec![2],
                store: Some(StoreAddr {
                    host: "10.0.0.0".to_string(),
                    port: 29652,
                }),
            }
        );
    }

    #[test]
    fn no_pause_on_escalation_paths_or_during_a_recovery_in_flight() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        // Each world below has a pause trigger and a healthy survivor, and
        // each escalates instead of pausing.
        let escalates = |decision: Decision, why: &str| {
            assert!(
                matches!(decision, Decision::Escalate(ref reason) if reason.contains(why)),
                "{why}: {decision:?}"
            );
        };

        // The round budget is spent.
        let mut incident = Incident::new(t0);
        for _ in 0..p.max_rounds {
            incident.record_round([0, 1, 2]);
        }
        let obs = world(vec![unhealthy(), healthy(), unhealthy()]);
        escalates(
            decide_now(&obs, &state, &mut incident, &p, t0),
            "round budget",
        );

        // The deadline has passed. Rank 1 was diagnosing until then, so no
        // pause was due before.
        let mut incident = Incident::new(t0);
        let before = world(vec![unhealthy(), diagnosing(), unhealthy()]);
        let wait = decide_now(&before, &state, &mut incident, &p, t0);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let healed = world(vec![unhealthy(), healthy(), unhealthy()]);
        escalates(
            decide_now(&healed, &state, &mut incident, &p, t0 + 110 * S),
            "recovery deadline",
        );

        // A rank is lost during a fault. Within the grace the healthy
        // survivor is only woken: no pause while a rank is out of reach.
        let mut incident = Incident::new(t0);
        let lost = world(vec![unhealthy(), unreachable(t0), healthy()]);
        assert_eq!(
            decide_now(&lost, &state, &mut incident, &p, t0 + 9 * S),
            Decision::Wake(vec![2])
        );
        escalates(
            decide_now(&lost, &state, &mut incident, &p, t0 + 10 * S),
            "cannot be proven dead",
        );

        // A survivor of a sent round reports dead.
        let mut incident = Incident::new(t0);
        incident.record_round([0, 1, 2]);
        let died = world(vec![unhealthy(), dead(), healthy()]);
        escalates(
            decide_now(&died, &state, &mut incident, &p, t0),
            "died after a recovery round",
        );

        // A rank reported dead answers again. The poll before pauses, as a
        // `dead` answer is a trigger.
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&died, &state, &mut incident, &p, t0),
            Decision::Pause(vec![2])
        );
        let back = world(vec![unhealthy(), healthy(), healthy()]);
        escalates(
            decide_now(&back, &state, &mut incident, &p, t0 + S),
            "conflicting evidence",
        );

        // The round would need a new store port, and none is left: after an
        // earlier store round every round needs one, and so does a round
        // that removes the store's host, rank 0. No round can follow, so no
        // survivor is paused for one.
        let mut used_up = store(3);
        used_up.next_port = u32::from(u16::MAX) + 1;
        let mut incident = Incident::new(t0);
        let host_died = world(vec![dead(), healthy(), unhealthy()]);
        escalates(
            decide_now(&host_died, &used_up, &mut incident, &p, t0),
            "port range",
        );
        used_up.rebuilt = true;
        let mut incident = Incident::new(t0);
        escalates(
            decide_now(&died, &used_up, &mut incident, &p, t0),
            "port range",
        );

        // A recovery in flight is waited for, never paused.
        let busy = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering));
        let in_flight = world(vec![busy, healthy(), dead()]);
        let mut incident = Incident::new(t0);
        let wait = decide_now(&in_flight, &state, &mut incident, &p, t0 + 5 * S);
        assert!(
            matches!(wait, Decision::Wait(ref why) if why.contains("in flight")),
            "{wait:?}"
        );
    }

    #[test]
    fn the_pause_deadline_runs_from_the_poll_that_sent_the_pause() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(4);
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        // The pauses' answers came in 1 s late. The pause deadline still
        // counts from the poll that sent them.
        incident.record_pauses(&[0, 1, 3], &[], &[], t0 + S);
        // Busy survivors: each pause shows at once, but the steps stuck on
        // the dead peer go on. Their `diagnosing` starts no recovery
        // deadline.
        let stopping = world(vec![diagnosing(), diagnosing(), dead(), diagnosing()]);
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + 2 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let mut joined = incident.clone();
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + 74 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(incident.faulted_at(), None);

        let paused = world(vec![unhealthy(), unhealthy(), dead(), unhealthy()]);
        let scale_down = Decision::ScaleDown {
            removed: vec![2],
            store: None,
        };
        assert_eq!(
            decide_now(&paused, &state, &mut joined, &p, t0 + 74 * S),
            scale_down
        );
        assert_eq!(joined.faulted_at(), Some(t0 + 74 * S));
        assert_eq!(
            decide_now(&paused, &state, &mut joined, &p, t0 + 80 * S),
            scale_down
        );

        let expected = "pause deadline of 75.000s exhausted: paused survivors [0, 1, 3] have not reported unhealthy since their last pause (0 for 75.000s: diagnosing; 1 for 75.000s: diagnosing; 3 for 75.000s: diagnosing); a round needs every survivor to report unhealthy";
        assert_eq!(
            decide_now(&stopping, &state, &mut incident, &p, t0 + 75 * S),
            Decision::Escalate(expected.to_string())
        );
    }

    #[test]
    fn the_pause_deadline_runs_from_each_survivors_last_pause_beside_the_recovery_deadline() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(4);
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        // Rank 3 does not show its pause in time, so it gets another one,
        // which restarts its pause deadline.
        let one_late = world(vec![diagnosing(), diagnosing(), dead(), healthy()]);
        let wait = decide_now(&one_late, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(
            decide_now(&one_late, &state, &mut incident, &p, t0 + 2 * S),
            Decision::Pause(vec![3])
        );
        incident.record_pauses(&[3], &[], &[], t0 + 2 * S);
        let stopping = world(vec![diagnosing(), diagnosing(), dead(), diagnosing()]);
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + 3 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let mut straggler = incident.clone();

        // Ranks 0 and 1 run out first; rank 3 has 2 s left.
        let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + 74 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let late = decide_now(&stopping, &state, &mut incident, &p, t0 + 75 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("paused survivors [0, 1]") && why.contains("0 for 75.000s: diagnosing") && !why.contains("3 for")),
            "{late:?}"
        );

        // Ranks 0 and 1 report `unhealthy` and start the recovery deadline.
        // Rank 3 is still held by its own pause deadline, which runs out
        // first.
        let one_stuck = world(vec![unhealthy(), unhealthy(), dead(), diagnosing()]);
        let wait = decide_now(&one_stuck, &state, &mut straggler, &p, t0 + 70 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(straggler.faulted_at(), Some(t0 + 70 * S));
        let wait = decide_now(&one_stuck, &state, &mut straggler, &p, t0 + 76 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let late = decide_now(&one_stuck, &state, &mut straggler, &p, t0 + 77 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("paused survivors [3]") && !why.contains("recovery deadline")),
            "{late:?}"
        );
    }

    #[test]
    fn a_paused_survivor_silent_after_diagnosing_is_still_held() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(4);
        let mut incident = Incident::new(t0);
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1, 3])
        );
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        // Rank 0 shows its pause, then stops answering. Ranks 1 and 3 stay
        // healthy.
        let shown = world(vec![diagnosing(), healthy(), dead(), healthy()]);
        let wait = decide_now(&shown, &state, &mut incident, &p, t0 + S / 4);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert!(incident.pause_deadline_holds(0));
        let silent = world(vec![unreachable(t0 + S / 2), healthy(), dead(), healthy()]);
        let Decision::Wait(why) = decide_now(&silent, &state, &mut incident, &p, t0 + S / 2) else {
            panic!("expected a wait");
        };
        assert!(
            why.contains("paused survivors [0] stopped answering after diagnosing")
                && why.contains("pause deadline of 75.000s will escalate"),
            "{why}"
        );
        assert!(incident.pause_deadline_holds(0));
        // Held, so the pause deadline escalates it without another report.
        let late = decide_now(&silent, &state, &mut incident, &p, t0 + 75 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("paused survivors [0]")),
            "{late:?}"
        );
    }

    #[test]
    fn the_pause_deadline_ignores_pausing_turned_off() {
        let t0 = Instant::now();
        let state = store(3);
        let first = world(vec![diagnosing(), healthy(), healthy()]);
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&first, &state, &mut incident, &pausing(), t0),
            Decision::Pause(vec![1, 2])
        );
        assert_eq!(incident.faulted_at(), Some(t0));
        // Rank 1 took its pause. Rank 2's front end refused it (HTTP 400), so
        // the host turns pauses off for the rest of its run. Rank 2's own
        // `diagnosing` is its fault report; rank 1's still comes from the
        // pause, and the pause deadline still bounds it.
        incident.record_pauses(&[1, 2], &[2], &[], t0);
        let stopping = world(vec![unhealthy(), diagnosing(), diagnosing()]);
        for at in [S, 74 * S] {
            let wait = decide_now(&stopping, &state, &mut incident, &policy(), t0 + at);
            assert!(matches!(wait, Decision::Wait(_)), "at {at:?}: {wait:?}");
        }
        let late = decide_now(&stopping, &state, &mut incident, &policy(), t0 + 75 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("pause deadline") && why.contains("paused survivors [1]") && !why.contains("recovery deadline")),
            "{late:?}"
        );
    }

    #[test]
    fn a_survivor_whose_own_fault_counts_is_never_held() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(4);
        let idle = world(vec![healthy(), healthy(), dead(), healthy()]);
        let stopping = world(vec![diagnosing(), diagnosing(), dead(), diagnosing()]);
        let paused_at_t0 = || {
            let mut incident = Incident::new(t0);
            assert_eq!(
                decide_now(&idle, &state, &mut incident, &p, t0),
                Decision::Pause(vec![0, 1, 3])
            );
            incident
        };

        // A dry run sends no pause: every `diagnosing` is the survivor's own
        // fault report, and only the recovery deadline runs.
        let mut incident = paused_at_t0();
        incident.record_pauses(&[0, 1, 3], &[0, 1, 3], &[], t0);
        for at in [S, 80 * S] {
            let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + at);
            assert!(matches!(wait, Decision::Wait(_)), "at {at:?}: {wait:?}");
        }
        let late = decide_now(&stopping, &state, &mut incident, &p, t0 + 111 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("recovery deadline") && !why.contains("pause deadline")),
            "{late:?}"
        );

        // After a round every survivor is in the recovery deadline's count,
        // so a paused survivor that reports `diagnosing` again is not held.
        let mut incident = paused_at_t0();
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        let ready = world(vec![unhealthy(), unhealthy(), dead(), unhealthy()]);
        assert_eq!(
            decide_now(&ready, &state, &mut incident, &p, t0 + S),
            Decision::ScaleDown {
                removed: vec![2],
                store: None
            }
        );
        incident.record_round([0, 1, 3]);
        let one_stuck = world(vec![unhealthy(), unhealthy(), dead(), diagnosing()]);
        let wait = decide_now(&one_stuck, &state, &mut incident, &p, t0 + 80 * S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let late = decide_now(&one_stuck, &state, &mut incident, &p, t0 + 111 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("recovery deadline") && !why.contains("pause deadline")),
            "{late:?}"
        );

        // A paused survivor that reports `dead` is no survivor: it is scaled
        // down with the other dead rank, not held.
        let mut incident = paused_at_t0();
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        let one_diagnosing = world(vec![unhealthy(), diagnosing(), dead(), unhealthy()]);
        let wait = decide_now(&one_diagnosing, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let died = world(vec![unhealthy(), dead(), dead(), unhealthy()]);
        for at in [70 * S, 80 * S] {
            assert_eq!(
                decide_now(&died, &state, &mut incident, &p, t0 + at),
                Decision::ScaleDown {
                    removed: vec![1, 2],
                    store: None
                },
                "at {at:?}"
            );
        }

        // A status this controller does not know is a fault report of its
        // own: the recovery deadline counts it, and the pause deadline does
        // not hold the rank.
        let mut incident = paused_at_t0();
        incident.record_pauses(&[0, 1, 3], &[], &[], t0);
        let wait = decide_now(&one_diagnosing, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let odd = world(vec![
            unhealthy(),
            report(EngineStatus::Unknown("x".to_string())),
            dead(),
            unhealthy(),
        ]);
        for at in [70 * S, 80 * S] {
            let wait = decide_now(&odd, &state, &mut incident, &p, t0 + at);
            assert!(matches!(wait, Decision::Wait(_)), "at {at:?}: {wait:?}");
        }
        assert_eq!(incident.faulted_at(), Some(t0 + S));
    }

    #[test]
    fn a_paused_survivor_that_stops_answering_after_diagnosing_stays_held() {
        /// Decides once a second over `seconds`, recording pauses and wakes
        /// as the host does. Returns the seconds that paused and those that
        /// woke; anything but a pause, a wake or a wait fails the test.
        fn each_second(
            observations: &BTreeMap<u32, Observation>,
            state: &StoreState,
            incident: &mut Incident,
            policy: &Policy,
            t0: Instant,
            seconds: std::ops::RangeInclusive<u64>,
        ) -> (Vec<u64>, Vec<u64>) {
            let mut pauses = Vec::new();
            let mut wakes = Vec::new();
            for second in seconds {
                let now = t0 + Duration::from_secs(second);
                match decide_now(observations, state, incident, policy, now) {
                    Decision::Pause(ranks) => {
                        incident.record_pauses(&ranks, &[], &[], now);
                        pauses.push(second);
                    }
                    Decision::Wake(ranks) => {
                        incident.record_wakes(&ranks, now);
                        wakes.push(second);
                    }
                    Decision::Wait(_) => {}
                    other => panic!("at {second} s: {other:?}"),
                }
            }
            (pauses, wakes)
        }

        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        let idle = world(vec![healthy(), healthy(), dead()]);

        // Rank 0 shows its pause, then its front end stops answering. Inside
        // vLLM it still waits, so it stays held. No survivor reports a fault,
        // so the lost-rank rule (10 s) does not apply: only the pause
        // deadline ends the wait.
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1])
        );
        incident.record_pauses(&[0, 1], &[], &[], t0);
        let showed = world(vec![diagnosing(), healthy(), dead()]);
        let wait = decide_now(&showed, &state, &mut incident, &p, t0 + S);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        let silent = world(vec![unreachable(t0 + 3 * S / 2), healthy(), dead()]);
        each_second(&silent, &state, &mut incident, &p, t0, 2..=74);
        let late = decide_now(&silent, &state, &mut incident, &p, t0 + 75 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("paused survivors [0]") && why.contains("0 for 75.000s: unreachable: connection refused")),
            "{late:?}"
        );

        // Rank 0 never answers after its pause: nothing shows it stuck, so
        // it is not held. Lost contact alone never escalates.
        let mut incident = Incident::new(t0);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 1])
        );
        incident.record_pauses(&[0, 1], &[], &[], t0);
        let never = world(vec![unreachable(t0 + S / 2), healthy(), dead()]);
        each_second(&never, &state, &mut incident, &p, t0, 1..=300);
        assert_eq!(incident.faulted_at(), None);

        let mut incident = Incident::new(t0);
        let (pauses, wakes) = each_second(&idle, &state, &mut incident, &p, t0, 0..=300);
        assert_eq!(pauses, [0, 2, 4]);
        assert_eq!(wakes.first(), Some(&6));
        assert_eq!(incident.faulted_at(), None);
    }

    #[test]
    fn a_declined_later_pause_keeps_the_clock_of_the_one_that_counts() {
        let t0 = Instant::now();
        let p = pausing();
        let state = store(3);
        let mut incident = Incident::new(t0);
        let idle = world(vec![healthy(), dead(), healthy()]);
        assert_eq!(
            decide_now(&idle, &state, &mut incident, &p, t0),
            Decision::Pause(vec![0, 2])
        );
        incident.record_pauses(&[0, 2], &[], &[], t0);
        let stale = world(vec![healthy(), dead(), diagnosing()]);
        let wait = decide_now(&stale, &state, &mut incident, &p, t0 + 3 * S / 2);
        assert!(matches!(wait, Decision::Wait(_)), "{wait:?}");
        assert_eq!(
            decide(
                &stale,
                &state,
                &mut incident,
                &p,
                t0 + 3 * S / 2,
                t0 + 2 * S
            ),
            Decision::Pause(vec![0])
        );
        let mut accepted = incident.clone();
        let stopping = world(vec![diagnosing(), dead(), diagnosing()]);

        // Its front end declines the second pause (HTTP 4xx). The first one
        // took, so rank 0's pause deadline still counts from t0.
        incident.record_pauses(&[0], &[0], &[], t0 + 2 * S);
        for at in [5 * S / 2, 74 * S] {
            let wait = decide_now(&stopping, &state, &mut incident, &p, t0 + at);
            assert!(matches!(wait, Decision::Wait(_)), "at {at:?}: {wait:?}");
        }
        let late = decide_now(&stopping, &state, &mut incident, &p, t0 + 75 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("paused survivors [0, 2]")),
            "{late:?}"
        );

        // Its front end accepts the second pause, which restarts rank 0's
        // pause deadline from the poll that sent it, 1.5 s later.
        accepted.record_pauses(&[0], &[], &[], t0 + 2 * S);
        for at in [5 * S / 2, 74 * S] {
            let wait = decide_now(&stopping, &state, &mut accepted, &p, t0 + at);
            assert!(matches!(wait, Decision::Wait(_)), "at {at:?}: {wait:?}");
        }
        let late = decide_now(&stopping, &state, &mut accepted, &p, t0 + 75 * S);
        assert!(
            matches!(late, Decision::Escalate(ref why) if why.contains("paused survivors [2]") && !why.contains("0 for")),
            "{late:?}"
        );
        let later = decide_now(&stopping, &state, &mut accepted, &p, t0 + 77 * S);
        assert!(
            matches!(later, Decision::Escalate(ref why) if why.contains("paused survivors [0, 2]") && why.contains("0 for 75.500s")),
            "{later:?}"
        );
    }

    /// Judges round [`ID`] (survivors 0, 1, 2; sent at `t0`; may run 60 s)
    /// at `t0 + at`.
    fn judge_at(
        t0: Instant,
        observations: &BTreeMap<u32, Observation>,
        refused: &BTreeMap<u32, String>,
        at: Duration,
    ) -> Verdict {
        let survivors: BTreeSet<u32> = [0, 1, 2].into();
        let round = SentRound {
            request_id: ID,
            survivors: &survivors,
            refused,
            sent_at: t0,
            timeout: 60 * S,
        };
        judge_round(&round, observations, &policy(), t0 + at)
    }

    fn judge(
        observations: &BTreeMap<u32, Observation>,
        refused: &BTreeMap<u32, String>,
        at: Duration,
    ) -> Verdict {
        judge_at(Instant::now(), observations, refused, at)
    }

    #[test]
    fn a_round_recovers_when_every_survivor_is_healthy() {
        let none = BTreeMap::new();
        let recovering = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering));
        // vLLM 0.34.0 drops the request id once healthy; a front end that
        // keeps it is fine too.
        let kept = after_round(ID, EngineStatus::Healthy, None);
        let mut obs: BTreeMap<u32, Observation> =
            [(0, healthy()), (1, recovering), (2, kept)].into();
        assert_eq!(judge(&obs, &none, S), Verdict::Pending);
        // Healthy while the front end still reports the round in flight is
        // not recovered yet.
        let finishing = after_round(ID, EngineStatus::Healthy, Some(FtState::Recovering));
        obs.insert(1, finishing);
        assert_eq!(judge(&obs, &none, S), Verdict::Pending);
        obs.insert(1, healthy());
        assert_eq!(judge(&obs, &none, S), Verdict::Recovered);
    }

    #[test]
    fn a_round_fails_only_once_every_survivor_reports_its_failure() {
        let none = BTreeMap::new();
        let failed = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Failed));
        let recovering = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering));
        // Rank 2 shows no sign of the order yet: unhealthy and idle.
        let mut obs: BTreeMap<u32, Observation> =
            [(0, failed.clone()), (1, recovering), (2, unhealthy())].into();
        assert_eq!(judge(&obs, &none, S), Verdict::Pending);
        // Ranks 0 and 1 failed, but vLLM may still start rank 2's order: a
        // new round now could leave rank 2 on this one.
        obs.insert(1, failed.clone());
        assert_eq!(judge(&obs, &none, S), Verdict::Pending);
        assert_eq!(judge(&obs, &none, 30 * S), Verdict::Pending);
        // Once rank 2 reports that it failed this round too, no part of the
        // round can still start.
        obs.insert(2, failed);
        assert!(
            matches!(judge(&obs, &none, 30 * S), Verdict::Failed(ref why) if why.contains("boom"))
        );
    }

    #[test]
    fn a_round_refused_or_failed_by_every_survivor_fails_at_once() {
        let idle: BTreeMap<u32, Observation> =
            [(0, unhealthy()), (1, unhealthy()), (2, unhealthy())].into();
        // A front end that refused the order (HTTP 4xx) never runs it, but
        // the others may still start theirs.
        let some: BTreeMap<u32, String> = [(2, "HTTP 400".to_string())].into();
        assert_eq!(judge(&idle, &some, S), Verdict::Pending);
        let every: BTreeMap<u32, String> =
            (0..3).map(|rank| (rank, "HTTP 400".to_string())).collect();
        assert!(
            matches!(judge(&idle, &every, S), Verdict::Failed(ref why) if why.contains("HTTP 400"))
        );
        // Failed with this round's id on some survivors, refused on the rest.
        let failed = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Failed));
        let mixed: BTreeMap<u32, Observation> =
            [(0, failed.clone()), (1, failed), (2, unhealthy())].into();
        assert!(
            matches!(judge(&mixed, &some, S), Verdict::Failed(ref why) if why.contains("boom") && why.contains("HTTP 400"))
        );
    }

    #[test]
    fn a_round_nobody_took_up_is_fatal_once_its_time_runs_out() {
        let t0 = Instant::now();
        let none = BTreeMap::new();
        // An earlier round's failure is not this round's.
        let stale = after_round(
            "w-e1-r0-00000000",
            EngineStatus::Unhealthy,
            Some(FtState::Failed),
        );
        let idle: BTreeMap<u32, Observation> =
            [(0, unhealthy()), (1, stale), (2, unhealthy())].into();
        // vLLM answers an order before its recovery task starts, so long
        // after its 10 s check-in the orders may still start.
        for at in [9, 10, 30, 59] {
            assert_eq!(
                judge_at(t0, &idle, &none, at * S),
                Verdict::Pending,
                "at {at} s"
            );
        }
        // No new round can safely follow: escalate.
        let late = judge_at(t0, &idle, &none, 60 * S);
        assert!(
            matches!(late, Verdict::Fatal(ref why) if why.contains("not taken up [0, 1, 2]") && why.contains("may still start")),
            "{late:?}"
        );
    }

    #[test]
    fn deaths_splits_and_foreign_rounds_are_fatal() {
        let none = BTreeMap::new();
        let healthy_after = after_round(ID, EngineStatus::Healthy, None);
        let failed = after_round(ID, EngineStatus::Unhealthy, Some(FtState::Failed));

        let died: BTreeMap<u32, Observation> =
            [(0, healthy_after.clone()), (1, dead()), (2, unhealthy())].into();
        assert!(
            matches!(judge(&died, &none, S), Verdict::Fatal(ref why) if why.contains("rank 1 died"))
        );

        let t0 = Instant::now();
        let gone: BTreeMap<u32, Observation> =
            [(0, unhealthy()), (1, unreachable(t0)), (2, unhealthy())].into();
        assert_eq!(judge_at(t0, &gone, &none, 9 * S), Verdict::Pending);
        assert!(
            matches!(judge_at(t0, &gone, &none, 10 * S), Verdict::Fatal(ref why) if why.contains("unreachable"))
        );

        let split: BTreeMap<u32, Observation> =
            [(0, healthy_after), (1, failed), (2, unhealthy())].into();
        assert!(
            matches!(judge(&split, &none, S), Verdict::Fatal(ref why) if why.contains("conflicting"))
        );

        let foreign = after_round("w-e1-r9-00000000", EngineStatus::Healthy, None);
        let stale: BTreeMap<u32, Observation> =
            [(0, foreign), (1, unhealthy()), (2, unhealthy())].into();
        assert!(
            matches!(judge(&stale, &none, S), Verdict::Fatal(ref why) if why.contains("w-e1-r9"))
        );

        let elsewhere = after_round(
            "w-e1-r9-00000000",
            EngineStatus::Unhealthy,
            Some(FtState::Recovering),
        );
        let busy: BTreeMap<u32, Observation> =
            [(0, unhealthy()), (1, elsewhere), (2, unhealthy())].into();
        assert!(
            matches!(judge(&busy, &none, S), Verdict::Fatal(ref why) if why.contains("works on round w-e1-r9"))
        );
    }

    #[test]
    fn a_round_past_its_timeout_is_fatal_while_a_survivor_works_on_it() {
        let none = BTreeMap::new();
        let busy: BTreeMap<u32, Observation> = [
            (0, unhealthy()),
            (
                1,
                after_round(ID, EngineStatus::Unhealthy, Some(FtState::Recovering)),
            ),
            (2, unhealthy()),
        ]
        .into();
        assert_eq!(judge(&busy, &none, 59 * S), Verdict::Pending);
        assert!(
            matches!(judge(&busy, &none, 60 * S), Verdict::Fatal(ref why) if why.contains("in flight [1]"))
        );
    }

    #[test]
    fn a_front_end_must_serve_its_own_rank() {
        let mut report = EngineReport::healthy();
        assert_eq!(
            check_identity(2, &report),
            Ok(()),
            "no id: nothing to check"
        );
        report.id = Some(2);
        assert_eq!(check_identity(2, &report), Ok(()));
        report.id = Some(1);
        let error = check_identity(2, &report).unwrap_err();
        assert!(error.contains("--rank 2 reports engine 1"), "{error}");
    }

    #[test]
    fn single_line_escapes_line_breaks_and_controls() {
        assert_eq!(single_line("plain text"), "plain text");
        assert_eq!(
            single_line("Traceback:\n  File \"x\"\r\n\tboom\u{7}"),
            "Traceback:\\n  File \"x\"\\r\\n\\tboom\\u{7}"
        );
    }
}
