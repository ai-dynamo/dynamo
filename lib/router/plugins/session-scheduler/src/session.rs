// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session table: every session the router has seen, where it is in its life, what KV it
//! books, and the lobby (the sessions waiting for a seat) in service order.
//!
//! The running totals
//! (seats and booked KV per tier, seats per tenant) are kept incrementally: every change goes
//! through [`SessionTable::update`], which takes the session's contribution out, applies the
//! change, and adds it back, so no gate check scans the table.
//!
//! Lifecycle: a session starts in the lobby. Seating it (the gate's `Go` for its turn) makes it
//! `Seated`; it stays seated between turns until it ends (session-final marker, idle end) or the
//! fairness layer rotates it out (`Paused`, waiting in the lobby to resume). A turn of an
//! idle-ended session that returns is seated again at once (ending it was a
//! guess that proved wrong). Time is always passed in, never read here.
//!
//! **Families**: a parent and its subagents are
//! one unit, a family, and hold one seat, the root's. A subagent rides a family seat through
//! its up link ([`Session::up`]): to its named parent while the table has that parent in play
//! (an idle-ended parent counts: its return re-seats it); else, an orphan, to the first in-play
//! sibling naming the same absent parent ([`SessionTable::orphan_head`]), which holds the seat
//! and is judged as a top-level session. When the absent parent arrives it adopts that head
//! ([`SessionTable::orphans_of`]). When a member ends for good or is evicted its riders move to
//! its own up link; when a root does, one member is promoted to root and keeps the seat
//! ([`SessionTable::take_promotions`]). A member riding holds no seat or lobby place of its
//! own; a member of a seated family waiting to ride keeps its KV free from new sessions of its
//! tier and lower ones ([`TierLoad::riders_waiting_tokens`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use crate::IdMap;
use std::time::Duration;

use tokio::time::Instant;

use crate::config::SessionSchedulerConfig;
use crate::fairness::StopBy;
use crate::inputs::Hints;

/// The deepest parent chain followed (subagents of subagents).
pub const MAX_CHAIN: usize = 16;

/// A member promoted to family root when its root left play.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Promotion {
    /// The new root.
    pub heir: String,
    /// The root that left play.
    pub from: String,
}

/// A family's seat that ended with a last request, no member being left on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndedSeat {
    pub ended: Instant,
    /// What the seat had run by then: a sub-agent that goes on with it does not start it anew.
    pub seated_at: Option<Instant>,
    pub stops_since_seat: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatState {
    /// Waiting for a seat.
    Lobby,
    /// Holds a seat, with or without a turn in flight.
    Seated,
    /// Rotated out by the fairness layer: not live and not in the lobby. Its next turn
    /// re-enters the lobby to resume, and is never refused. It books no
    /// KV until it is seated again.
    Paused,
    /// Finished (session-final), idle-ended, or evicted.
    Ended,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Session {
    pub id: String,
    /// The session that spawned it, as its requests name it (`x-dynamo-parent-session-id`).
    pub parent: Option<String>,
    /// The family member whose seat it rides (its *up* link), when it is on its family's seat:
    /// its named parent while that is in play; else (an orphan) the first in-play sibling that
    /// names the same absent parent; after a root ends, the promoted member. It holds no seat
    /// and no lobby place of its own; it is seated while its root is and waits while it waits.
    /// `None`: a top-level session (a family's root, or a session with no family).
    pub up: Option<String>,
    pub tenant: String,
    pub tier: String,
    pub class: String,
    pub state: SeatState,
    /// Turns sent to a worker and not finished.
    pub in_flight: u32,
    /// Turns that have arrived and are not sent yet: held by the gate or in the router's queue.
    pub waiting_turns: u32,
    /// The session's first offer to the router. Never reset.
    pub first_offer: Instant,
    /// The latest attempt's arrival: the wait limit runs from here.
    pub arrived: Instant,
    /// Since when it waits for its current seat. Kept when the wait limit refuses it and the
    /// client retries (retry keeps place), cleared when seated.
    pub queued_since: Option<Instant>,
    pub seated_at: Option<Instant>,
    /// When the gate let its family in, kept on the family's root: the decision that led to the
    /// family's first seat, not the dispatch that followed. A rotation or an idle end does not
    /// clear it. Metrics and the seat log only.
    pub let_in_at: Option<Instant>,
    /// Context the session leaves in KV after its latest finished turn (or its first input).
    pub context_tokens: u64,
    /// Input tokens of the turn waiting or in flight.
    pub pending_isl: u64,
    /// Of those, the most any worker had cached at classify (the turn's prefill skips them).
    pub pending_cached: u64,
    pub turns_served: u32,
    /// Stopping points since the latest seating (the cycle preset's slice), not requests
    /// (kept on a family's root, for the family).
    pub stops_since_seat: u32,
    /// Whether the family is at a stopping point (kept on its root).
    pub at_stop: bool,
    /// Which rule made its latest stopping point (stats; read only while `at_stop`).
    pub stop_by: Option<StopBy>,
    /// It has sent the stopping-point hint at least once (then only that hint makes one).
    pub sends_stop_hint: bool,
    /// Back from a rotation, waiting in the lobby to resume: never refused.
    pub resumed: bool,
    pub last_request_end: Option<Instant>,
    /// The family's requests finished since its last stopping point (kept on its root).
    pub requests_since_stop: u32,
    /// On a family's root: when the family's last open request ended
    /// (family idle, for `idle_s`).
    pub family_last_end: Option<Instant>,
    pub hints: Hints,
    /// Its seat ended on a long think and it is not back yet: its next judged turn tells
    /// whether such seats come back on time.
    pub long_think_ended: bool,
    /// Since when its last gate verdict was a KV hold (the hold log names it).
    pub kv_blocked_since: Option<Instant>,
    /// Since when the gate's latest verdicts on its own waiting turn have let it go
    /// while it is not dispatched: it waits on router room only (a long-prefill slot, a busy
    /// limit), not on the plugin. From [`ROUTER_WAIT_PASS`] after that it holds no place in the
    /// service order ([`PassRule`]), so the sessions behind it are judged on their own checks.
    /// A later hold on that turn clears it, as do its seat, dispatch, refusal, cancel and next
    /// offer.
    pub gate_passed: Option<Instant>,
    /// Refused at its wait limit; its client's retry continues the wait.
    pub away: bool,
    /// Waiting, with no request of its family in the queue: each was refused at its wait limit.
    /// It keeps its place for when it is back, and holds nobody up until then.
    pub absent: bool,
    /// Ended by the idle sweep; a returning turn re-seats it.
    pub idle_ended: bool,
    /// The turn the wait limit refused: its first offer, inherited by the retry (the
    /// attainment clock counts from a turn's first offer), and when that attempt arrived.
    pub refused_turn_offer: Option<crate::classify::RefusedTurn>,
    /// Its latest wait ended in a retry that kept its place (metrics).
    pub retried: bool,
    /// At its latest offer, most of its cached prefix was on some worker's device tier (HBM),
    /// not host or disk ([`HBM_PREFERENCE`]).
    pub hbm_resident: bool,
    /// A one-request session of a request with no session id (see [`crate::classify`]).
    pub sessionless: bool,
    /// Its family's attained service, on the family's root: engine seconds (dispatch to
    /// finish) of every completed turn of the family: the least-served family goes first.
    pub served_s: f64,
    /// `rotation_admission`, on a family's root: its lease ran out while it was idle,
    /// so it is no longer a member of its tier's rotation; its next request is judged by the
    /// gate as a returning family.
    pub lapsed: bool,
    /// When the scheduler took its seat: for another family, also on the guess that its user had
    /// gone, or to free KV while it sat idle. `None` once it is seated again, and for one that
    /// ended or idled out by itself. Its place is kept from then
    /// ([`crate::config::RotationTier::keep_place_s`]).
    pub seat_taken: Option<Instant>,
    /// It came back and was refused at the door before it was let in again: when it first was.
    /// Its wait for a seat started then (metrics).
    pub refused_since: Option<Instant>,
    /// `rotation_admission`, on a family's root: it came back from idle and waits to
    /// be seated: `Some(true)` after its lease ran out, `Some(false)` within it (metrics).
    pub back_after_lease: Option<bool>,
    /// On a session that has ended: its family's seat, which ended with it. On a waiting
    /// sub-agent that came soon after: that seat, which it goes on with.
    pub ended_seat: Option<EndedSeat>,
}

impl Session {
    /// Counts as a session of its own: not a subagent riding its family's seat.
    pub fn is_top(&self) -> bool {
        self.up.is_none()
    }

    /// It rides its family's seat (see [`Session::up`]).
    pub fn on_parent(&self) -> bool {
        self.up.is_some()
    }

    /// Still in play: not ended, or idle-ended (its return re-seats it).
    pub fn in_play(&self) -> bool {
        self.state != SeatState::Ended || self.idle_ended
    }

    pub fn is_seated(&self) -> bool {
        self.state == SeatState::Seated
    }

    /// Whether its next turn brings it back to the line: a rotation parked it, or it was let in
    /// again after its idle seat ended and its lease ran out.
    pub fn joins_line(&self) -> bool {
        self.state == SeatState::Paused
            || (self.state == SeatState::Ended
                && self.idle_ended
                && self.back_after_lease == Some(true))
    }

    /// Waiting for a seat in the lobby: new, resumed after a rotation, or away after a refusal.
    /// A paused session is not waiting until its next turn arrives.
    pub fn is_waiting(&self) -> bool {
        self.state == SeatState::Lobby
    }

    /// A turn of it is waiting to be sent or in flight.
    pub fn has_open_turn(&self) -> bool {
        self.in_flight > 0 || self.waiting_turns > 0
    }

    /// Seated with no turn open. Only such a seat may be ended or rotated out: a turn that has
    /// arrived and waits to be sent needs the seat it was judged on.
    pub fn is_idle(&self) -> bool {
        self.is_seated() && !self.has_open_turn()
    }

    /// The order the lobby serves it in: the start of its current wait, which a client's retry
    /// keeps.
    pub fn order_at(&self) -> Instant {
        self.queued_since.unwrap_or(self.arrived)
    }

    /// KV the session's next turn needs: its context plus the turn's input, plus the hinted
    /// output when there is one.
    pub fn turn_tokens(&self) -> u64 {
        self.context_tokens
            .max(self.pending_isl)
            .saturating_add(self.hints.osl_tokens.unwrap_or(0))
    }
}

/// A waiting session's place: ordering key, then id (unique, stable).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LobbyKey {
    pub order_at: Instant,
    pub session: String,
}

/// How far ahead the place of a waiter whose session KV is in HBM moves (HBM
/// residency is only a small ordering preference).
pub const HBM_PREFERENCE: Duration = Duration::from_secs(2);

/// How long a waiter the gate let go, not dispatched since, keeps its place before the
/// sessions behind it may pass it. The router asks the gate about every ready head in one pass
/// and then dispatches the earliest that also has room, so within a pass a head the gate let go
/// is not yet waiting on router room; a head still undispatched this long after is.
pub const ROUTER_WAIT_PASS: Duration = Duration::from_secs(1);

/// When a waiting session may be passed by the sessions behind it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassRule {
    /// Wait limits per tier, and the largest for a tier not listed.
    pub wait_limits: BTreeMap<String, Duration>,
    pub default_wait_limit: Duration,
    /// The tiers `rotation_admission` gates. Each is one line by time waited, new families and
    /// those back from a rotation alike: every family let in is promised a turn within the limit.
    pub gated: BTreeSet<String>,
}

impl PassRule {
    pub fn from_config(config: &SessionSchedulerConfig) -> Self {
        let f = &config.admission.fairness;
        Self {
            wait_limits: f
                .wait_limit_s
                .keys()
                .map(|t| (t.clone(), config.wait_limit(t)))
                .collect(),
            default_wait_limit: config.wait_limit(""),
            gated: config
                .admission
                .rotation_admission
                .tiers
                .keys()
                .cloned()
                .collect(),
        }
    }

    /// How much later than its wait start a waiter with family service `served_s` is placed:
    /// that service in seconds, at most its tier's wait limit (so none starves). None in a
    /// gated tier.
    fn service_delay(&self, tier: &str, served_s: f64) -> Duration {
        if self.gated.contains(tier) || !(served_s.is_finite() && served_s > 0.0) {
            return Duration::ZERO;
        }
        Duration::from_secs_f64(served_s).min(self.wait_limit(tier))
    }

    fn wait_limit(&self, tier: &str) -> Duration {
        self.wait_limits
            .get(tier)
            .copied()
            .unwrap_or(self.default_wait_limit)
    }

    /// Whether waiting session `s` may be passed at `now`.
    #[cfg(test)]
    pub fn passable(&self, s: &Session, now: Instant) -> bool {
        let (holds, flip) = self.status(s);
        holds == flip.is_some_and(|at| now >= at)
    }

    /// Whether `s` holds its place before its flip time, and the flip time (when it starts to be
    /// passable, or to hold its place again), if any. Each waiter flips at most once.
    fn status(&self, s: &Session) -> (bool, Option<Instant>) {
        // Passed by the gate and waiting on router room only: the plugin holds it for
        // nothing, so after `ROUTER_WAIT_PASS` it holds no one up (one long cold prompt waiting
        // for a long-prefill slot stalled a whole tier live). Back to holding its place as soon
        // as the gate holds it.
        if let Some(at) = s.gate_passed {
            return (true, Some(at + ROUTER_WAIT_PASS));
        }
        // Refused and not back yet: there is nothing of it to seat.
        (!s.absent, None)
    }
}

/// One tenant's waiters of one class, split by whether they hold their place, so the order
/// check finds the first that does without walking the ones it may pass.
#[derive(Debug, Default)]
pub struct OrderIndex {
    /// Waiters that hold their place, as of the table's last [`SessionTable::advance`].
    hold: BTreeSet<LobbyKey>,
    /// Waiters the sessions behind them may pass, as of then.
    pass: BTreeSet<LobbyKey>,
    /// Pending flips between the two.
    flips: BTreeSet<(Instant, LobbyKey)>,
}

impl OrderIndex {
    fn is_empty(&self) -> bool {
        self.hold.is_empty() && self.pass.is_empty()
    }

    /// The first waiter before `below` (all, if `None`) that holds its place at `now`. Costs
    /// O(log n) plus the flips due since the last advance (at most one sweep's worth).
    pub fn first_holding(&self, below: Option<&LobbyKey>, now: Instant) -> Option<&LobbyKey> {
        let before = |k: &LobbyKey| below.is_none_or(|b| k < b);
        let flipped: Vec<&LobbyKey> = self
            .flips
            .iter()
            .take_while(|(at, _)| *at <= now)
            .map(|(_, k)| k)
            .collect();
        let held = self
            .hold
            .iter()
            .take_while(|k| before(k))
            .find(|k| !flipped.contains(k));
        let now_holding = flipped
            .iter()
            .copied()
            .filter(|k| self.pass.contains(*k) && before(k))
            .min();
        match (held, now_holding) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

/// What one session adds to the running totals.
#[derive(Clone, Debug, Default, PartialEq)]
struct Contribution {
    tier: String,
    class: String,
    tenant: String,
    seated_top: bool,
    /// Seated on its family's seat (a member riding its root's seat).
    seated_rider: bool,
    hot: u64,
    total: u64,
    /// Its turns in flight, when seated (every member's turns count: a family fans out).
    in_flight: u64,
    lobby: Option<LobbyKey>,
    /// A member of a seated family waiting to ride: its next-turn KV, which no new session of
    /// its tier or a lower one may take ([`TierLoad::riders_waiting_tokens`]).
    rider_wait: Option<u64>,
    /// A top-level waiter's next-turn KV (floor reserves).
    waiting_top: Option<u64>,
    /// A member waiting with its waiting root: its next-turn KV (floor reserves count a
    /// waiting family's whole KV, [`TierLoad::waiting_member_tokens`]).
    member_wait: Option<u64>,
    /// Its family's root id (the family's in-flight totals, [`FamilyLoad`]).
    family: String,
    /// The session's next-turn KV.
    need: u64,
    /// A top-level waiter whose next turn can be admitted, so a lower class keeps room for
    /// it ([`ClassLoad::waiting_tokens`]): not away (a refused session waiting for its
    /// client's retry has no request; its retry counts again when it comes).
    class_wait: bool,
    /// For a waiter: whether it holds its place before its flip, and the flip time.
    pass: (bool, Option<Instant>),
}

/// Running totals per policy class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassLoad {
    /// Seated top-level sessions (family seats).
    pub seats: u64,
    /// Turns in flight of seated sessions, every family member's included.
    pub in_flight: u64,
    /// The next-turn KV of every session waiting in the lobby with a request to admit.
    /// An away session (refused at its wait limit, its client's retry not
    /// yet here) is in the lobby but not counted: its request is gone.
    pub waiting_tokens: u64,
}

/// Running totals per tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierLoad {
    /// Seated top-level sessions (subagents ride their family's seat): family seats.
    pub seats: u64,
    /// Seated members riding a family seat (not counted in `seats`).
    pub riders: u64,
    /// Turns in flight of seated sessions, every family member's included.
    pub in_flight: u64,
    /// HOT KV booked.
    pub hot: u64,
    /// KV of the turns in flight (their mean context feeds the decode forecast).
    pub in_flight_tokens: u64,
    /// TOTAL KV booked.
    pub total: u64,
    /// Sessions waiting in the lobby.
    pub waiting: u64,
    /// Top-level waiters and the KV their next turns need.
    pub waiting_top: u64,
    /// Of `waiting_top`, those away after a wait-limit refusal: no request until their client's
    /// retry.
    pub waiting_away_top: u64,
    pub waiting_tokens: u64,
    /// The next-turn KV of members of seated families waiting to ride (their TOTAL rider fit).
    /// New sessions of this tier or a lower one keep it free (a stalled
    /// subagent stalls its parent, so a family is served together).
    pub riders_waiting_tokens: u64,
    /// The next-turn KV of members waiting with their waiting root: with `waiting_tokens`,
    /// the waiting families' whole KV.
    pub waiting_member_tokens: u64,
    /// Families of this tier with a turn in flight (the in-flight cap's share divides by it).
    pub active_families: u64,
}

/// One family's turns in flight and the HOT KV they book (keyed by its root).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FamilyLoad {
    pub in_flight: u64,
    pub hot: u64,
}

impl TierLoad {
    fn add(&mut self, c: &Contribution) {
        self.hot += c.hot;
        self.total += c.total;
        self.seats += u64::from(c.seated_top);
        self.riders += u64::from(c.seated_rider);
        self.in_flight += c.in_flight;
        self.in_flight_tokens += c.need * c.in_flight;
        self.waiting += u64::from(c.lobby.is_some());
        self.waiting_away_top += u64::from(c.waiting_top.is_some() && !c.class_wait);
        if let Some(need) = c.waiting_top {
            self.waiting_top += 1;
            self.waiting_tokens += need;
        }
        self.riders_waiting_tokens += c.rider_wait.unwrap_or(0);
        self.waiting_member_tokens += c.member_wait.unwrap_or(0);
    }

    fn take(&mut self, c: &Contribution) {
        self.hot -= c.hot;
        self.total -= c.total;
        self.seats -= u64::from(c.seated_top);
        self.riders -= u64::from(c.seated_rider);
        self.in_flight -= c.in_flight;
        self.in_flight_tokens -= c.need * c.in_flight;
        self.waiting -= u64::from(c.lobby.is_some());
        self.waiting_away_top -= u64::from(c.waiting_top.is_some() && !c.class_wait);
        if let Some(need) = c.waiting_top {
            self.waiting_top -= 1;
            self.waiting_tokens -= need;
        }
        self.riders_waiting_tokens -= c.rider_wait.unwrap_or(0);
        self.waiting_member_tokens -= c.member_wait.unwrap_or(0);
    }
}

/// Bounded session table.
#[derive(Debug)]
pub struct SessionTable {
    capacity: usize,
    sessions: IdMap<String, Session>,
    /// Least recently touched first, for eviction.
    recency: BTreeMap<u64, String>,
    touched: IdMap<String, u64>,
    seq: u64,
    tiers: BTreeMap<String, TierLoad>,
    /// [`TierLoad`] per (class, tier): reserves and floors are counted within the
    /// session's class.
    pairs: BTreeMap<(String, String), TierLoad>,
    classes: BTreeMap<String, ClassLoad>,
    /// Turns in flight and HOT KV per family root (only families with either).
    families: IdMap<String, FamilyLoad>,
    tenant_seats: IdMap<String, u64>,
    /// The lobby, per tenant, in arrival order.
    lobby: IdMap<String, BTreeSet<LobbyKey>>,
    /// The lobby per class and tenant, by whether each waiter holds its place.
    order: IdMap<String, IdMap<String, OrderIndex>>,
    pass_rule: PassRule,
    /// The time the order index was last advanced to.
    as_of: Option<Instant>,
    /// Sessions not ended: what the sweeps scan.
    live: BTreeSet<String>,
    /// Sessions by the parent their requests name (on it or not).
    children: IdMap<String, BTreeSet<String>>,
    /// Members by the session whose seat they ride ([`Session::up`]).
    riders: IdMap<String, BTreeSet<String>>,
    /// Promotions since the scheduler last took them ([`Self::take_promotions`]), for the
    /// seat log.
    promotions: Vec<Promotion>,
    /// Ended sessions' ids in end order, so eviction finds them first: those that left play,
    /// then those idle-ended and still in play (a live session is not
    /// forgotten while the table has another to drop).
    ended: VecDeque<String>,
    idle_ended: VecDeque<String>,
    evicted: u64,
}

impl SessionTable {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            sessions: IdMap::default(),
            recency: BTreeMap::new(),
            touched: IdMap::default(),
            seq: 0,
            tiers: BTreeMap::new(),
            pairs: BTreeMap::new(),
            classes: BTreeMap::new(),
            families: IdMap::default(),
            tenant_seats: IdMap::default(),
            lobby: IdMap::default(),
            order: IdMap::default(),
            pass_rule: PassRule::default(),
            as_of: None,
            live: BTreeSet::new(),
            children: IdMap::default(),
            riders: IdMap::default(),
            promotions: Vec::new(),
            ended: VecDeque::new(),
            idle_ended: VecDeque::new(),
            evicted: 0,
        }
    }

    pub fn get(&self, id: &str) -> Option<&Session> {
        self.sessions.get(id)
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// Whether any session has not ended.
    pub fn has_live(&self) -> bool {
        !self.live.is_empty()
    }

    pub fn evicted(&self) -> u64 {
        self.evicted
    }

    /// Sessions not ended (ended ones stay only for an idle-ended return and for eviction).
    pub fn iter(&self) -> impl Iterator<Item = &Session> {
        self.live.iter().filter_map(|id| self.sessions.get(id))
    }

    /// Set the rule for passing waiters, and re-index the lobby under it.
    pub fn set_pass_rule(&mut self, rule: PassRule) {
        self.reindex(|t| t.pass_rule = rule);
    }

    fn reindex(&mut self, change: impl FnOnce(&mut Self)) {
        let ids: Vec<String> = self.live.iter().cloned().collect();
        let before: Vec<Contribution> = ids
            .iter()
            .map(|id| self.contribution(&self.sessions[id]))
            .collect();
        for c in &before {
            self.take(c);
        }
        change(self);
        for id in &ids {
            let c = self.contribution(&self.sessions[id]);
            self.add(&c);
        }
    }

    pub fn pass_rule(&self) -> &PassRule {
        &self.pass_rule
    }

    /// Apply the pass flips due by `now` (the sweep calls it), so later order checks only look
    /// at flips since. Returns whether a waiter the gate let go (`gate_passed`) became passable:
    /// the sessions held behind it may go now.
    pub fn advance(&mut self, now: Instant) -> bool {
        if self.as_of.is_some_and(|t| t >= now) {
            return false;
        }
        self.as_of = Some(now);
        let mut released = false;
        for idx in self.order.values_mut().flat_map(HashMap::values_mut) {
            while let Some((at, key)) = idx.flips.first().cloned() {
                if at > now {
                    break;
                }
                idx.flips.pop_first();
                if idx.pass.remove(&key) {
                    idx.hold.insert(key);
                } else if idx.hold.remove(&key) {
                    released |= self
                        .sessions
                        .get(&key.session)
                        .is_some_and(|s| s.gate_passed.is_some());
                    idx.pass.insert(key);
                }
            }
        }
        released
    }

    /// Whether waiter `s` waits behind a waiter of its own tenant and class that holds its
    /// place: [`fairness::earlier`]'s own-tenant term, which alone makes `s` wait.
    ///
    /// [`fairness::earlier`]: crate::fairness::earlier
    pub fn held_by_own_tenant(&self, s: &Session, now: Instant) -> bool {
        let Some(key) = self.key_of(s) else {
            return false;
        };
        self.order
            .get(&s.class)
            .and_then(|by_tenant| by_tenant.get(&s.tenant))
            .is_some_and(|idx| idx.first_holding(Some(&key), now).is_some())
    }

    pub fn order_index(&self, class: &str) -> impl Iterator<Item = (&String, &OrderIndex)> {
        self.order.get(class).into_iter().flat_map(|m| m.iter())
    }

    pub fn tier_load(&self, tier: &str) -> TierLoad {
        self.tiers.get(tier).copied().unwrap_or_default()
    }

    /// The load of `tier`'s sessions of `class` alone.
    pub fn pair_load(&self, class: &str, tier: &str) -> TierLoad {
        self.pairs
            .get(&(class.to_owned(), tier.to_owned()))
            .copied()
            .unwrap_or_default()
    }

    pub fn class_load(&self, class: &str) -> ClassLoad {
        self.classes.get(class).copied().unwrap_or_default()
    }

    pub fn class_loads(&self) -> &BTreeMap<String, ClassLoad> {
        &self.classes
    }

    pub fn tier_loads(&self) -> &BTreeMap<String, TierLoad> {
        &self.tiers
    }

    /// HOT and TOTAL booked across tiers.
    pub fn booked(&self) -> (u64, u64) {
        self.tiers
            .values()
            .fold((0, 0), |(h, t), l| (h + l.hot, t + l.total))
    }

    /// The turns in flight and HOT KV of the family whose root is `root`.
    pub fn family_load(&self, root: &str) -> FamilyLoad {
        self.families.get(root).copied().unwrap_or_default()
    }

    /// Families with a turn in flight, every tier.
    pub fn active_families(&self) -> u64 {
        self.tiers.values().map(|l| l.active_families).sum()
    }

    /// `f(s)` summed over `s` and the members riding it that are seated or waiting (a family's
    /// whole KV, when `s` is its root).
    pub fn family_sum(&self, s: &Session, f: impl Fn(&Session) -> u64) -> u64 {
        self.riders_of(&s.id)
            .iter()
            .filter_map(|m| self.sessions.get(m))
            .filter(|m| m.is_seated() || m.is_waiting())
            .map(&f)
            .fold(f(s), u64::saturating_add)
    }

    pub fn tenant_seats(&self, tenant: &str) -> u64 {
        self.tenant_seats.get(tenant).copied().unwrap_or(0)
    }

    /// The lobby: per tenant, waiting sessions in service order.
    pub fn lobby(&self) -> &IdMap<String, BTreeSet<LobbyKey>> {
        &self.lobby
    }

    pub fn lobby_len(&self) -> usize {
        self.lobby.values().map(BTreeSet::len).sum()
    }

    pub fn lobby_key(&self, id: &str) -> Option<LobbyKey> {
        let s = self.sessions.get(id)?;
        self.key_of(s)
    }

    /// A waiter's place. An HBM-resident waiter's place is moved [`HBM_PREFERENCE`] earlier, so
    /// it goes ahead of waiters that started up to that long before it. The key orders only
    /// waiters that tie on floor, tier and tenant seats (the service order compares those first),
    /// so the move never crosses any of them.
    fn key_of(&self, s: &Session) -> Option<LobbyKey> {
        // A subagent on its parent waits in its root's place, not one of its own.
        (s.is_waiting() && s.is_top()).then(|| {
            let at = s.order_at() + self.pass_rule.service_delay(&s.tier, s.served_s);
            let order_at = if s.hbm_resident {
                at.checked_sub(HBM_PREFERENCE).unwrap_or(at)
            } else {
                at
            };
            LobbyKey {
                order_at,
                session: s.id.clone(),
            }
        })
    }

    /// What `s` books in the HOT budget: a seated session's turn in flight, nothing else. An
    /// idle seat's context books TOTAL only ([`Self::total_of`]); HBM gates the turns in flight
    /// (booking seated context against HBM is a trap).
    pub fn hot_of(&self, s: &Session) -> u64 {
        if s.is_seated() && s.in_flight > 0 {
            s.turn_tokens()
        } else {
            0
        }
    }

    /// What `s` books in the TOTAL budget: a seated session's context. A session rotated out of
    /// its seat books nothing until it is seated again.
    pub fn total_of(&self, s: &Session) -> u64 {
        match s.state {
            SeatState::Seated => s.context_tokens.max(s.pending_isl),
            SeatState::Paused | SeatState::Lobby | SeatState::Ended => 0,
        }
    }

    fn contribution(&self, s: &Session) -> Contribution {
        Contribution {
            tier: s.tier.clone(),
            class: s.class.clone(),
            tenant: s.tenant.clone(),
            seated_top: s.is_seated() && s.is_top(),
            seated_rider: s.is_seated() && s.on_parent(),
            hot: self.hot_of(s),
            total: self.total_of(s),
            in_flight: if s.is_seated() {
                u64::from(s.in_flight)
            } else {
                0
            },
            lobby: self.key_of(s),
            rider_wait: (s.on_parent() && s.is_waiting() && self.root_of(s).is_seated())
                .then(|| s.turn_tokens()),
            waiting_top: (s.is_waiting() && s.is_top()).then(|| s.turn_tokens()),
            member_wait: (s.on_parent() && s.is_waiting() && self.root_of(s).is_waiting())
                .then(|| s.turn_tokens()),
            family: self.root_of(s).id.clone(),
            need: s.turn_tokens(),
            class_wait: s.is_waiting() && s.is_top() && !s.away && !s.absent,
            pass: self.pass_rule.status(s),
        }
    }

    fn add(&mut self, c: &Contribution) {
        self.tiers.entry(c.tier.clone()).or_default().add(c);
        if c.in_flight > 0 || c.hot > 0 {
            let f = self.families.entry(c.family.clone()).or_default();
            let was = f.in_flight;
            f.in_flight += c.in_flight;
            f.hot += c.hot;
            if was == 0 && f.in_flight > 0 {
                self.tiers
                    .entry(c.tier.clone())
                    .or_default()
                    .active_families += 1;
            }
        }
        self.pairs
            .entry((c.class.clone(), c.tier.clone()))
            .or_default()
            .add(c);
        let k = self.classes.entry(c.class.clone()).or_default();
        k.seats += u64::from(c.seated_top);
        k.in_flight += c.in_flight;
        if c.class_wait {
            k.waiting_tokens += c.need;
        }
        if c.seated_top {
            *self.tenant_seats.entry(c.tenant.clone()).or_default() += 1;
        }
        if let Some(key) = &c.lobby {
            self.lobby
                .entry(c.tenant.clone())
                .or_default()
                .insert(key.clone());
            let (holds, flip) = c.pass;
            let flipped = flip.is_some_and(|at| self.as_of.is_some_and(|t| at <= t));
            let idx = self
                .order
                .entry(c.class.clone())
                .or_default()
                .entry(c.tenant.clone())
                .or_default();
            if holds != flipped {
                idx.hold.insert(key.clone());
            } else {
                idx.pass.insert(key.clone());
            }
            if let Some(at) = flip
                && !flipped
            {
                idx.flips.insert((at, key.clone()));
            }
        }
    }

    fn take(&mut self, c: &Contribution) {
        if let Some(t) = self.tiers.get_mut(&c.tier) {
            t.take(c);
        }
        if (c.in_flight > 0 || c.hot > 0)
            && let Some(f) = self.families.get_mut(&c.family)
        {
            let was = f.in_flight;
            f.in_flight -= c.in_flight;
            f.hot -= c.hot;
            if was > 0
                && f.in_flight == 0
                && let Some(t) = self.tiers.get_mut(&c.tier)
            {
                t.active_families -= 1;
            }
            if *f == FamilyLoad::default() {
                self.families.remove(&c.family);
            }
        }
        let pair = (c.class.clone(), c.tier.clone());
        if let Some(t) = self.pairs.get_mut(&pair) {
            t.take(c);
            if *t == TierLoad::default() {
                self.pairs.remove(&pair);
            }
        }
        if let Some(k) = self.classes.get_mut(&c.class) {
            k.seats -= u64::from(c.seated_top);
            k.in_flight -= c.in_flight;
            if c.class_wait {
                k.waiting_tokens -= c.need;
            }
        }
        if c.seated_top
            && let Some(n) = self.tenant_seats.get_mut(&c.tenant)
        {
            *n -= 1;
            if *n == 0 {
                self.tenant_seats.remove(&c.tenant);
            }
        }
        if let Some(key) = &c.lobby
            && let Some(set) = self.lobby.get_mut(&c.tenant)
        {
            set.remove(key);
            if set.is_empty() {
                self.lobby.remove(&c.tenant);
            }
        }
        if let Some(key) = &c.lobby
            && let Some(by_tenant) = self.order.get_mut(&c.class)
            && let Some(idx) = by_tenant.get_mut(&c.tenant)
        {
            idx.hold.remove(key);
            idx.pass.remove(key);
            if let (_, Some(at)) = c.pass {
                idx.flips.remove(&(at, key.clone()));
            }
            if idx.is_empty() {
                by_tenant.remove(&c.tenant);
                if by_tenant.is_empty() {
                    self.order.remove(&c.class);
                }
            }
        }
    }

    fn set_live(&mut self, id: &str) {
        if self
            .sessions
            .get(id)
            .is_some_and(|s| s.state != SeatState::Ended)
        {
            self.live.insert(id.to_owned());
        } else {
            self.live.remove(id);
        }
    }

    fn touch(&mut self, id: &str) {
        self.seq += 1;
        if let Some(old) = self.touched.insert(id.to_owned(), self.seq) {
            self.recency.remove(&old);
        }
        self.recency.insert(self.seq, id.to_owned());
    }

    /// Note that session `id` was let in at `at`, unless it already was. Returns when it was. Not
    /// an [`Self::update`]: no booking or order reads it.
    pub fn note_let_in(&mut self, id: &str, at: Instant) -> Option<Instant> {
        let s = self.sessions.get_mut(id)?;
        Some(*s.let_in_at.get_or_insert(at))
    }

    /// Apply `f` to session `id`, keeping the running totals in step.
    pub fn update<R>(&mut self, id: &str, f: impl FnOnce(&mut Session) -> R) -> Option<R> {
        let before = self.contribution(self.sessions.get(id)?);
        // Its members' totals read its state (a waiting member of a seated family keeps its
        // KV free): take them out and add them back around the change.
        let members = self.riders_of(id);
        let prior = (!members.is_empty()).then(|| self.sessions[id].clone());
        self.take(&before);
        let member_before: Vec<Contribution> = members
            .iter()
            .map(|m| self.contribution(&self.sessions[m]))
            .collect();
        for c in &member_before {
            self.take(c);
        }
        let session = self.sessions.get_mut(id).expect("present above");
        let was_ended = session.state == SeatState::Ended;
        let up_before = session.up.clone();
        let out = f(session);
        let ended_now = !was_ended && session.state == SeatState::Ended;
        let left_play = ended_now && !session.idle_ended;
        let up_after = session.up.clone();
        if up_before != up_after {
            self.unindex_up(id, up_before.as_deref());
            self.index_up(id, up_after.as_deref());
        }
        let after = self.contribution(self.sessions.get(id).expect("present"));
        self.add(&after);
        for m in &members {
            let c = self.contribution(&self.sessions[m]);
            self.add(&c);
        }
        self.set_live(id);
        if ended_now {
            if left_play {
                self.ended.push_back(id.to_owned());
            } else {
                self.idle_ended.push_back(id.to_owned());
            }
        }
        self.touch(id);
        if left_play && let Some(prior) = prior {
            self.hand_on(id, &prior);
        }
        Some(out)
    }

    /// `id` left play (ended for good, or evicted); `prior` is how it was just before. Its
    /// family keeps one seat: its members re-point to its own up link when it
    /// had one in play; a root's members get one of them promoted to root, the others re-point
    /// to it. The heir is the oldest seated member (else the oldest waiting, else idle-ended):
    /// a seated heir keeps the seat `id` gave up, a waiting one waits top-level from its own
    /// wait (or `id`'s, if earlier). Members already ended lose their link.
    fn hand_on(&mut self, id: &str, prior: &Session) {
        let all: Vec<String> = self.riders.get(id).into_iter().flatten().cloned().collect();
        let (live, gone): (Vec<String>, Vec<String>) = all
            .into_iter()
            .partition(|m| self.sessions.get(m).is_some_and(Session::in_play));
        for m in &gone {
            self.update(m, |m| m.up = None);
        }
        if live.is_empty() {
            return;
        }
        let up = prior
            .up
            .clone()
            .filter(|u| u != id && self.sessions.get(u).is_some_and(Session::in_play));
        if let Some(u) = up {
            for m in &live {
                self.update(m, |m| m.up = Some(u.clone()));
            }
            return;
        }
        let heir = live
            .iter()
            .filter_map(|m| self.sessions.get(m))
            .min_by_key(|m| {
                (
                    !m.is_seated(),
                    m.state == SeatState::Ended,
                    m.first_offer,
                    m.id.clone(),
                )
            })
            .map(|m| m.id.clone())
            .expect("live is not empty");
        let waited = prior.is_waiting().then_some(prior);
        let (served, let_in_at) = (prior.served_s, prior.let_in_at);
        let seat_taken = prior.seat_taken;
        self.update(&heir, |h| {
            h.up = None;
            h.let_in_at = let_in_at.or(h.let_in_at);
            h.seat_taken = seat_taken.or(h.seat_taken);
            h.served_s += served;
            if h.is_waiting() {
                let own = h.queued_since.unwrap_or(h.arrived);
                h.queued_since = Some(match waited.and_then(|p| p.queued_since) {
                    Some(q) => own.min(q),
                    None => own,
                });
                h.resumed |= waited.is_some_and(|p| p.resumed);
            }
        });
        for m in live.iter().filter(|m| **m != heir) {
            self.update(m, |m| m.up = Some(heir.clone()));
        }
        self.promotions.push(Promotion {
            heir,
            from: id.to_owned(),
        });
    }

    /// The promotions since the last call (the scheduler logs them).
    pub fn take_promotions(&mut self) -> Vec<Promotion> {
        std::mem::take(&mut self.promotions)
    }

    fn index_up(&mut self, id: &str, up: Option<&str>) {
        if let Some(u) = up {
            self.riders
                .entry(u.to_owned())
                .or_default()
                .insert(id.to_owned());
        }
    }

    fn unindex_up(&mut self, id: &str, up: Option<&str>) {
        if let Some(u) = up
            && let Some(set) = self.riders.get_mut(u)
        {
            set.remove(id);
            if set.is_empty() {
                self.riders.remove(u);
            }
        }
    }

    /// The head of the orphan family of absent parent `parent` for (`tier`, `class`): the
    /// in-play top-level session of that pair (other than `except`) that names it, the
    /// earliest first. A later sibling rides its seat
    /// (siblings naming the same absent parent are one family).
    pub fn orphan_head(
        &self,
        parent: &str,
        except: &str,
        tier: &str,
        class: &str,
    ) -> Option<&Session> {
        self.children
            .get(parent)
            .into_iter()
            .flatten()
            .filter(|c| *c != except && *c != parent)
            .filter_map(|c| self.sessions.get(c))
            .filter(|c| c.is_top() && c.in_play() && c.tier == tier && c.class == class)
            .min_by_key(|c| (c.first_offer, c.id.clone()))
    }

    /// The latest member of the family of sub-agent `s` to have ended with the family's seat:
    /// its parent, or another session naming that parent.
    pub fn last_to_leave(&self, s: &Session) -> Option<(&Session, EndedSeat)> {
        let parent = s.parent.as_deref()?;
        std::iter::once(parent)
            .chain(
                self.children
                    .get(parent)
                    .into_iter()
                    .flatten()
                    .map(String::as_str),
            )
            .filter(|id| *id != s.id)
            .filter_map(|id| self.sessions.get(id))
            .filter(|o| !o.in_play() && o.tier == s.tier && o.class == s.class)
            .filter_map(|o| Some((o, o.ended_seat?)))
            .max_by_key(|(_, seat)| seat.ended)
    }

    /// The family `s` belongs to as the fairness unit sees it: the topmost parent its requests'
    /// parent chain names (followed through the table while it has the named sessions, at most
    /// [`MAX_CHAIN`] levels), else its own id. Unlike the root, it does not change when a
    /// family's root ends or its absent parent arrives.
    pub fn family_key(&self, s: &Session) -> String {
        let mut key = s.id.as_str();
        let mut at = Some(s);
        for _ in 0..MAX_CHAIN {
            let Some(p) = at.and_then(|a| a.parent.as_deref()) else {
                break;
            };
            if p == key {
                break;
            }
            key = p;
            at = self.sessions.get(p);
        }
        key.to_owned()
    }

    /// The parent `parent` names, when the table has it in play: a subagent of it rides its
    /// seat.
    pub fn parent_in_play(&self, parent: Option<&str>) -> Option<&Session> {
        parent
            .and_then(|p| self.sessions.get(p))
            .filter(|p| p.in_play())
    }

    /// A late member: `s` names a parent that has left play (its session-final turn is
    /// done and it was not idle-ended) - a sub-agent sent after its parent finished. It is refused
    /// at its wait limit like any newcomer, whatever its family's head does.
    pub fn is_late_member(&self, s: &Session) -> bool {
        s.parent
            .as_deref()
            .filter(|p| *p != s.id)
            .and_then(|p| self.sessions.get(p))
            .is_some_and(|p| !p.in_play())
    }

    /// The root of `s`'s group: `s` itself unless it is on its parent, else the root of its
    /// parent chain.
    pub fn root_of<'a>(&'a self, mut s: &'a Session) -> &'a Session {
        // The chain is acyclic (a session joins only a session already in the table, an orphan
        // joins only the session just inserted, and a hand-on re-points up the chain); the
        // bound guards a malformed one.
        for _ in 0..MAX_CHAIN {
            match s.up.as_deref().and_then(|p| self.sessions.get(p)) {
                Some(parent) => s = parent,
                None => break,
            }
        }
        s
    }

    /// `s`'s parent chain while it is on its parent: its parent, its parent's parent, up to
    /// the root.
    pub fn ancestors(&self, s: &Session) -> Vec<String> {
        let mut out = Vec::new();
        let mut at = s;
        for _ in 0..MAX_CHAIN {
            let Some(p) = at.up.as_deref().and_then(|p| self.sessions.get(p)) else {
                break;
            };
            out.push(p.id.clone());
            at = p;
        }
        out
    }

    /// Whether `s` is on its parent and its group's root holds a seat (it rides it).
    #[cfg(test)]
    pub fn rides_seat(&self, s: &Session) -> bool {
        s.on_parent() && self.root_of(s).is_seated()
    }

    /// Whether the table has seen the family a request naming parent `parent` belongs to: the
    /// parent itself, in any state, or another session naming it (a worker started after
    /// its root's session ended continues that family; it does not start one).
    pub fn knows_family(&self, parent: &str) -> bool {
        self.sessions.contains_key(parent)
            || self.children.get(parent).is_some_and(|c| !c.is_empty())
    }

    /// Subagents of `id` that are sessions of their own and in play (they arrived before it,
    /// or it ended and came back): they join it when it arrives.
    pub fn orphans_of(&self, id: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .children
            .get(id)
            .into_iter()
            .flatten()
            .filter(|c| *c != id)
            .filter(|c| {
                self.sessions
                    .get(*c)
                    .is_some_and(|c| c.is_top() && c.in_play())
            })
            .cloned()
            .collect();
        out.sort();
        out
    }

    /// The members riding on `id` (and on them), at most [`MAX_CHAIN`] levels down.
    pub fn riders_of(&self, id: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut level = vec![id.to_owned()];
        for _ in 0..MAX_CHAIN {
            let mut next = Vec::new();
            for p in &level {
                for c in self.riders.get(p).into_iter().flatten() {
                    if c != id && !out.contains(c) && !next.contains(c) {
                        next.push(c.clone());
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort();
            out.extend(next.iter().cloned());
            level = next;
        }
        out
    }

    fn index_child(&mut self, s: &Session) {
        if let Some(p) = &s.parent {
            self.children
                .entry(p.clone())
                .or_default()
                .insert(s.id.clone());
        }
    }

    fn unindex_child(&mut self, s: &Session) {
        if let Some(p) = &s.parent
            && let Some(set) = self.children.get_mut(p)
        {
            set.remove(&s.id);
            if set.is_empty() {
                self.children.remove(p);
            }
        }
    }

    /// Insert a new session (in the lobby unless `state` says otherwise).
    pub fn insert(&mut self, session: Session) {
        if self.sessions.len() >= self.capacity {
            self.make_room();
        }
        let id = session.id.clone();
        if let Some(old) = self.sessions.remove(&id) {
            let c = self.contribution(&old);
            self.take(&c);
            self.unindex_child(&old);
            self.unindex_up(&id, old.up.as_deref());
        }
        let c = self.contribution(&session);
        self.add(&c);
        self.index_child(&session);
        self.index_up(&id, session.up.as_deref());
        if session.state == SeatState::Ended {
            if session.idle_ended {
                self.idle_ended.push_back(id.clone());
            } else {
                self.ended.push_back(id.clone());
            }
        }
        self.sessions.insert(id.clone(), session);
        self.set_live(&id);
        self.touch(&id);
    }

    /// Evict to make room: sessions that left play first (ended for good), then idle-ended
    /// ones (still in play: their return re-seats them), then the least recently
    /// touched session with no turn open. A session with a turn open is never evicted.
    fn make_room(&mut self) {
        while let Some(id) = self.ended.pop_front() {
            if self
                .sessions
                .get(&id)
                .is_some_and(|s| s.state == SeatState::Ended && !s.idle_ended)
            {
                self.remove(&id);
                return;
            }
        }
        while let Some(id) = self.idle_ended.pop_front() {
            if self
                .sessions
                .get(&id)
                .is_some_and(|s| s.state == SeatState::Ended)
            {
                self.remove(&id);
                return;
            }
        }
        let victim = self
            .recency
            .values()
            .find(|id| self.sessions.get(*id).is_some_and(|s| !s.has_open_turn()))
            .cloned();
        if let Some(id) = victim {
            self.remove(&id);
        }
    }

    fn remove(&mut self, id: &str) {
        self.live.remove(id);
        let members = self.riders_of(id);
        let member_before: Vec<Contribution> = members
            .iter()
            .map(|m| self.contribution(&self.sessions[m]))
            .collect();
        let removed = self.sessions.get(id).map(|s| self.contribution(s));
        if let Some(c) = &removed {
            self.take(c);
        }
        for c in &member_before {
            self.take(c);
        }
        let prior = self.sessions.remove(id);
        if let Some(s) = &prior {
            self.unindex_child(s);
            self.unindex_up(id, s.up.as_deref());
            self.evicted += 1;
        }
        for m in &members {
            let c = self.contribution(&self.sessions[m]);
            self.add(&c);
        }
        if let Some(seq) = self.touched.remove(id) {
            self.recency.remove(&seq);
        }
        if let Some(prior) = prior
            && prior.in_play()
        {
            self.hand_on(id, &prior);
        }
    }

    /// Seated or parked sessions with no turn open whose last request ended more than `idle` ago. A
    /// parent with a live subagent, or a family member a live member rides, is never idle: it
    /// waits while they work.
    pub fn idle_past(&self, now: Instant, idle: Duration) -> Vec<String> {
        // The sweep asks on every tick and the answer is almost always none: find the idle
        // sessions first, and name the parents only when there is one to rule out.
        let idle_long: Vec<&Session> = self
            .iter()
            .filter(|s| s.is_idle() || (s.state == SeatState::Paused && !s.has_open_turn()))
            .filter(|s| {
                s.last_request_end
                    .or(s.seated_at)
                    .is_some_and(|end| now.saturating_duration_since(end) > idle)
            })
            .collect();
        if idle_long.is_empty() {
            return Vec::new();
        }
        let busy_parents: BTreeSet<&str> = self
            .iter()
            .flat_map(|s| [s.parent.as_deref(), s.up.as_deref()])
            .flatten()
            .collect();
        let mut out: Vec<String> = idle_long
            .into_iter()
            .filter(|s| !busy_parents.contains(s.id.as_str()))
            .map(|s| s.id.clone())
            .collect();
        out.sort();
        out
    }

    /// Sessions with a live subagent (they must not be rotated out): the parent of each
    /// subagent with a turn open or waiting for a seat, and the root of its group.
    pub fn busy_parents(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for s in self.iter().filter(|s| s.has_open_turn() || s.is_waiting()) {
            if let Some(p) = &s.parent {
                out.insert(p.clone());
            }
            if s.on_parent() {
                out.insert(self.root_of(s).id.clone());
            }
        }
        out
    }

    /// Recount every total from scratch, per tier and per (class, tier), with the lobby's length.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub fn recount_pairs(
        &self,
    ) -> (
        BTreeMap<String, TierLoad>,
        BTreeMap<(String, String), TierLoad>,
        usize,
    ) {
        let mut fresh = Self::new(self.capacity);
        for s in self.sessions.values() {
            // A member's totals read its root's state, so this table computes them.
            let c = self.contribution(s);
            fresh.add(&c);
        }
        let lobby = fresh.lobby_len();
        fresh.tiers.retain(|_, l| *l != TierLoad::default());
        fresh.pairs.retain(|_, l| *l != TierLoad::default());
        (fresh.tiers, fresh.pairs, lobby)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn session(id: &str, tier: &str, at: Instant, isl: u64) -> Session {
        Session {
            id: id.to_owned(),
            parent: None,
            up: None,
            tenant: tier.to_owned(),
            tier: tier.to_owned(),
            class: "standard".to_owned(),
            state: SeatState::Lobby,
            in_flight: 0,
            waiting_turns: 0,
            first_offer: at,
            arrived: at,
            queued_since: Some(at),
            seated_at: None,
            let_in_at: None,
            context_tokens: isl,
            pending_isl: isl,
            pending_cached: 0,
            turns_served: 0,
            stops_since_seat: 0,
            at_stop: false,
            stop_by: None,
            sends_stop_hint: false,
            resumed: false,
            last_request_end: None,
            requests_since_stop: 0,
            family_last_end: None,
            hints: Hints::default(),
            long_think_ended: false,
            kv_blocked_since: None,
            gate_passed: None,
            away: false,
            absent: false,
            ended_seat: None,
            idle_ended: false,
            refused_turn_offer: None,
            retried: false,
            hbm_resident: false,
            sessionless: false,
            served_s: 0.0,
            lapsed: false,
            seat_taken: None,
            refused_since: None,
            back_after_lease: None,
        }
    }

    pub(crate) fn check(table: &SessionTable) {
        let (fresh, fresh_pairs, lobby) = table.recount_pairs();
        let mut kept = table.tier_loads().clone();
        kept.retain(|_, l| *l != TierLoad::default());
        assert_eq!(kept, fresh);
        let mut pairs = table.pairs.clone();
        pairs.retain(|_, l| *l != TierLoad::default());
        assert_eq!(pairs, fresh_pairs);
        assert_eq!(table.lobby_len(), lobby);
        let indexed: usize = table
            .order
            .values()
            .flat_map(HashMap::values)
            .map(|i| i.hold.len() + i.pass.len())
            .sum();
        assert_eq!(indexed, lobby);
        let live = table
            .sessions
            .values()
            .filter(|s| s.state != SeatState::Ended)
            .count();
        assert_eq!(table.live.len(), live);
        let mut fresh = SessionTable::new(table.capacity);
        for s in table.sessions.values() {
            let c = table.contribution(s);
            fresh.add(&c);
        }
        assert_eq!(table.families, fresh.families, "family in-flight totals");
    }

    /// Least-served first: a waiter's place moves later by its family's attained
    /// service, at most its tier's wait limit, so of waiters that arrived close together the
    /// least-served goes first and none waits behind later arrivals for more than a wait limit.
    #[test]
    fn the_least_served_family_waits_first_and_none_starves() {
        let t0 = Instant::now();
        let rule = || PassRule {
            wait_limits: [("silver".to_owned(), Duration::from_secs(100))].into(),
            default_wait_limit: Duration::from_secs(100),
            ..PassRule::default()
        };
        let first = |table: &SessionTable| {
            table.lobby()["silver"]
                .iter()
                .next()
                .unwrap()
                .session
                .clone()
        };
        let mut table = SessionTable::new(64);
        table.set_pass_rule(rule());
        let mut served = session("served", "silver", t0, 10);
        served.served_s = 30.0;
        table.insert(served);
        table.insert(session("new", "silver", t0 + Duration::from_secs(10), 10));
        assert_eq!(first(&table), "new");
        check(&table);
        // Capped at the wait limit: a heavily served family goes before a waiter that arrived
        // more than a wait limit after it.
        let mut table = SessionTable::new(64);
        table.set_pass_rule(rule());
        let mut heavy = session("heavy", "silver", t0, 10);
        heavy.served_s = 10_000.0;
        table.insert(heavy);
        table.insert(session("late", "silver", t0 + Duration::from_secs(101), 10));
        assert_eq!(first(&table), "heavy");
        // A change of service moves the place (through `update`, the index kept in step).
        table.insert(session("mid", "silver", t0 + Duration::from_secs(50), 10));
        assert_eq!(first(&table), "mid");
        table.update("mid", |s| s.served_s = 60.0);
        assert_eq!(first(&table), "heavy");
        check(&table);
    }

    /// The order index gives the same first holding waiter as walking the lobby with the pass
    /// rule, whether or not the sweep has advanced it past the flips.
    #[test]
    fn the_order_index_matches_a_walk_of_the_lobby_at_any_time() {
        let t0 = Instant::now();
        let rule = PassRule {
            wait_limits: [("silver".to_owned(), Duration::from_secs(100))].into(),
            default_wait_limit: Duration::from_secs(100),
            gated: BTreeSet::new(),
        };
        let mut table = SessionTable::new(256);
        table.set_pass_rule(rule.clone());
        // A small deterministic mix: plain, let go by the gate and away waiters, two tenants.
        let mut x: u64 = 7;
        let mut next = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            x >> 33
        };
        for i in 0..120u64 {
            let mut s = session(
                &format!("s{i:03}"),
                "silver",
                t0 + Duration::from_secs(i),
                10,
            );
            s.tenant = format!("t{:02}", i % 24);
            // Flip times out of lobby order: arrival (the bound's start) apart from the place.
            s.arrived = t0 + Duration::from_secs(next() % 300);
            // Mostly marked, so the first holding waiter moves as marks flip.
            match next() % 12 {
                0..=4 => s.gate_passed = Some(s.arrived + Duration::from_secs(i)),
                5..=10 => s.absent = true,
                _ => {}
            }
            table.insert(s);
        }
        check(&table);
        let walk = |table: &SessionTable, tenant: &str, below: Option<&LobbyKey>, now: Instant| {
            table.lobby()[tenant]
                .iter()
                .take_while(|k| below.is_none_or(|b| *k < b))
                .find(|k| !rule.passable(table.get(&k.session).unwrap(), now))
                .cloned()
        };
        let mut advanced = 0;
        // Per tenant: its first holding waiter at the previous step, and how often it changed.
        let mut last: HashMap<String, Option<LobbyKey>> = HashMap::new();
        let mut changes = 0;
        for step in 0..60u64 {
            let now = t0 + Duration::from_secs(step * 7);
            let tenants: Vec<String> = table.lobby().keys().cloned().collect();
            for tenant in &tenants {
                let idx = table
                    .order_index("standard")
                    .find(|(t, _)| *t == tenant)
                    .unwrap()
                    .1;
                let first = idx.first_holding(None, now).cloned();
                if last
                    .insert(tenant.clone(), first.clone())
                    .is_some_and(|f| f != first)
                {
                    changes += 1;
                }
                let keys: Vec<LobbyKey> = table.lobby()[tenant].iter().cloned().collect();
                for below in std::iter::once(None).chain(keys.iter().step_by(5).map(Some)) {
                    assert_eq!(
                        idx.first_holding(below, now).cloned(),
                        walk(&table, tenant, below, now),
                        "{now:?}"
                    );
                }
            }
            // The sweep advances only now and then, and re-marks some waiters.
            if step % 5 == 4 {
                table.advance(now);
                advanced += 1;
                for _ in 0..10 {
                    let id = format!("s{:03}", next() % 120);
                    let mark = next() % 3;
                    table.update(&id, |s| match mark {
                        0 => s.gate_passed = None,
                        1 => s.gate_passed = Some(now),
                        _ => s.absent = !s.absent,
                    });
                }
            }
        }
        assert!(advanced > 0);
        // The first holding waiters change many times over the run.
        assert!(
            changes >= 20,
            "the first holding waiter should move: {changes}"
        );
        check(&table);
    }

    #[test]
    fn new_sessions_wait_and_seated_sessions_book_kv() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(16);
        table.insert(session("a", "gold", t0, 1000));
        table.insert(session("b", "silver", t0 + Duration::from_secs(1), 500));
        assert_eq!(table.lobby_len(), 2);
        assert_eq!(table.tier_load("gold").waiting, 1);
        assert_eq!(table.booked(), (0, 0));

        table.update("a", |s| {
            s.state = SeatState::Seated;
            s.in_flight = 1;
        });
        assert_eq!(table.tier_load("gold").seats, 1);
        assert_eq!(table.booked(), (1000, 1000));
        assert_eq!(table.tenant_seats("gold"), 1);
        check(&table);

        // The stopping points: HOT (in-flight booking) frees, TOTAL keeps the context.
        table.update("a", |s| {
            s.in_flight = 0;
            s.context_tokens = 1500;
        });
        assert_eq!(table.booked(), (0, 1500));
        check(&table);
    }

    #[test]
    fn idle_seated_context_books_total_only_and_a_turn_in_flight_books_hot() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(16);
        let mut s = session("a", "silver", t0, 800);
        s.state = SeatState::Seated;
        table.insert(s);
        assert_eq!(
            table.booked(),
            (0, 800),
            "an idle seat's context is in TOTAL, not HBM"
        );
        table.update("a", |s| {
            s.in_flight = 1;
            s.pending_isl = 900;
        });
        assert_eq!(table.booked(), (900, 900), "its turn in flight books HBM");
        table.update("a", |s| {
            s.in_flight = 0;
            s.state = SeatState::Paused;
        });
        assert_eq!(table.booked(), (0, 0), "a paused session books nothing");
        assert_eq!(
            table.tier_load("silver").waiting,
            0,
            "nor waits in the lobby"
        );
        check(&table);
    }

    #[test]
    fn retry_keeps_its_place_by_wait_start() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(16);
        table.insert(session("early", "silver", t0, 10));
        table.insert(session("late", "silver", t0 + Duration::from_secs(5), 10));
        // `early` is refused and retries later: it keeps the place of its first wait.
        table.update("early", |s| s.arrived = t0 + Duration::from_secs(60));
        let order: Vec<_> = table.lobby()["silver"]
            .iter()
            .map(|k| k.session.clone())
            .collect();
        assert_eq!(order, ["early", "late"]);
    }

    #[test]
    fn idle_sessions_end_after_the_idle_limit_unless_a_subagent_works() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(16);
        for id in ["root", "lone"] {
            let mut s = session(id, "gold", t0, 10);
            s.state = SeatState::Seated;
            s.last_request_end = Some(t0);
            table.insert(s);
        }
        let mut child = session("child", "gold", t0, 10);
        child.parent = Some("root".into());
        child.up = Some("root".into());
        child.state = SeatState::Seated;
        child.in_flight = 1;
        table.insert(child);
        let later = t0 + Duration::from_secs(4000);
        assert_eq!(table.idle_past(later, Duration::from_secs(3600)), ["lone"]);
        assert!(table.rides_seat(table.get("child").unwrap()));
        // A subagent rides its parent's seat: one seat for the pair.
        assert_eq!(table.tier_load("gold").seats, 2);
    }

    /// The family's root, riders, orphans and hand-on: a subagent on its parent holds no seat
    /// or lobby place; when the root ends (not idle-ended) or is evicted, a member is promoted
    /// to root and keeps the family's one seat (or its wait), the others re-point to it.
    #[test]
    fn subagents_on_a_parent_follow_its_root_and_a_member_is_promoted_when_it_ends() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(16);
        let mut root = session("r", "gold", t0, 10);
        root.state = SeatState::Seated;
        table.insert(root);
        let on = |id: &str, parent: &str, state: SeatState| {
            let mut s = session(id, "gold", t0, 10);
            s.parent = Some(parent.into());
            s.up = Some(parent.into());
            s.state = state;
            s
        };
        table.insert(on("r:a", "r", SeatState::Seated));
        table.insert(on("r:a:b", "r:a", SeatState::Lobby));
        let mut orphan = session("q:a", "gold", t0, 10);
        orphan.parent = Some("q".into());
        table.insert(orphan);
        check(&table);
        let b = table.get("r:a:b").unwrap();
        assert_eq!(table.root_of(b).id, "r");
        assert_eq!(table.ancestors(b), ["r:a", "r"]);
        assert!(table.rides_seat(b));
        assert_eq!(table.riders_of("r"), ["r:a", "r:a:b"]);
        assert_eq!(table.lobby_key("r:a:b"), None);
        assert_eq!(table.tier_load("gold").seats, 1);
        assert_eq!(table.orphans_of("q"), ["q:a"]);
        assert!(table.orphans_of("r").is_empty());
        // A waiting subagent makes its parent and root busy (never rotated out).
        let busy = table.busy_parents();
        assert!(busy.contains("r:a") && busy.contains("r"));
        // Idle-ended: still in play, the subagents stay on it.
        table.update("r", |s| {
            s.state = SeatState::Ended;
            s.idle_ended = true;
        });
        assert!(table.get("r:a").unwrap().on_parent());
        assert!(table.parent_in_play(Some("r")).is_some());
        table.update("r", |s| s.idle_ended = false);
        table.update("r", |s| s.state = SeatState::Seated);
        assert!(table.take_promotions().is_empty());
        // Ended for good: its seated member is promoted (the family's one seat), and the one
        // below it stays on it.
        table.update("r", |s| s.state = SeatState::Ended);
        assert!(!table.get("r:a").unwrap().on_parent());
        assert!(table.get("r:a:b").unwrap().on_parent());
        assert_eq!(table.root_of(table.get("r:a:b").unwrap()).id, "r:a");
        assert_eq!(table.tier_load("gold").seats, 1);
        assert_eq!(
            table.take_promotions(),
            [Promotion {
                heir: "r:a".into(),
                from: "r".into()
            }]
        );
        check(&table);
        // Evicted: its waiting member is promoted and waits top-level, in the lobby.
        table.remove("r:a");
        let b = table.get("r:a:b").unwrap();
        assert!(!b.on_parent() && b.is_waiting());
        assert!(table.lobby_key("r:a:b").is_some());
        assert_eq!(table.tier_load("gold").seats, 0);
        assert_eq!(table.take_promotions().len(), 1);
        check(&table);
    }

    /// The family key is the topmost parent the chain names, stable when the
    /// root ends or an absent parent arrives.
    #[test]
    fn the_family_key_is_the_topmost_named_parent() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(16);
        let mut a = session("r:a", "gold", t0, 10);
        a.parent = Some("r".into());
        table.insert(a);
        let mut b = session("r:a:b", "gold", t0, 10);
        b.parent = Some("r:a".into());
        b.up = Some("r:a".into());
        table.insert(b);
        let key = |t: &SessionTable, id: &str| t.family_key(t.get(id).unwrap());
        // r absent: the key is the name r all the same.
        assert_eq!(key(&table, "r:a:b"), "r");
        assert_eq!(key(&table, "r:a"), "r");
        table.insert(session("r", "gold", t0, 10));
        assert_eq!(key(&table, "r"), "r");
        assert_eq!(key(&table, "r:a:b"), "r");
        // A self-named parent is no chain.
        let mut s = session("x", "gold", t0, 10);
        s.parent = Some("x".into());
        table.insert(s);
        assert_eq!(key(&table, "x"), "x");
    }

    /// With the table full, a session
    /// that left play goes before an idle-ended one that ended earlier; the idle-ended one goes
    /// next, before the least recently touched session; and a session that left play, came
    /// back as a new session and was then idle-ended is not dropped by its old end.
    #[test]
    fn eviction_drops_sessions_out_of_play_before_idle_ended_ones() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(3);
        for id in ["idle", "gone"] {
            let mut s = session(id, "gold", t0, 10);
            s.state = SeatState::Seated;
            table.insert(s);
        }
        table.update("idle", |s| {
            s.state = SeatState::Ended;
            s.idle_ended = true;
        });
        table.update("gone", |s| s.state = SeatState::Ended);
        table.insert(session("w1", "bronze", t0, 10));
        table.insert(session("w2", "bronze", t0, 10));
        assert!(table.get("gone").is_none(), "out of play goes first");
        assert!(
            table.get("idle").is_some(),
            "the idle-ended session is kept"
        );
        // Touched last, the idle-ended session still goes before w1, touched least recently.
        table.update("idle", |_| ());
        table.insert(session("w3", "bronze", t0, 10));
        assert!(table.get("idle").is_none(), "then the idle-ended one");
        assert!(table.get("w1").is_some() && table.get("w2").is_some());
        assert_eq!(table.evicted(), 2);
        check(&table);

        // "x" left play, came back as a new session and is now idle-ended: its old end does
        // not make it go before "y", which left play after it.
        let mut table = SessionTable::new(3);
        let mut x = session("x", "gold", t0, 10);
        x.state = SeatState::Seated;
        table.insert(x.clone());
        table.update("x", |s| s.state = SeatState::Ended);
        table.insert(x);
        table.update("x", |s| {
            s.state = SeatState::Ended;
            s.idle_ended = true;
        });
        let mut y = session("y", "gold", t0, 10);
        y.state = SeatState::Seated;
        table.insert(y);
        table.update("y", |s| s.state = SeatState::Ended);
        table.insert(session("w1", "bronze", t0, 10));
        table.insert(session("w2", "bronze", t0, 10));
        assert!(table.get("y").is_none(), "y left play");
        assert!(table.get("x").is_some(), "x is idle-ended, still in play");
        check(&table);
    }

    #[test]
    fn eviction_is_bounded_and_spares_turns_in_flight() {
        let t0 = Instant::now();
        let mut table = SessionTable::new(3);
        let mut busy = session("busy", "gold", t0, 10);
        busy.state = SeatState::Seated;
        busy.in_flight = 1;
        table.insert(busy);
        table.insert(session("w1", "bronze", t0, 10));
        let mut done = session("done", "bronze", t0, 10);
        done.state = SeatState::Ended;
        table.insert(done);
        table.insert(session("w2", "bronze", t0, 10));
        assert_eq!(table.len(), 3);
        assert!(table.get("done").is_none(), "ended sessions go first");
        table.insert(session("w3", "bronze", t0, 10));
        assert!(table.get("busy").is_some());
        assert!(table.get("w1").is_none(), "then the least recently touched");
        assert_eq!(table.evicted(), 2);
        check(&table);
        // An ended session stays for eviction but leaves the scans.
        table.update("w2", |s| s.state = SeatState::Ended);
        assert!(table.get("w2").is_some());
        assert!(table.iter().all(|s| s.id != "w2"));
        assert_eq!(table.iter().count(), 2);
        check(&table);
    }

    #[test]
    fn turn_tokens_add_the_hinted_output() {
        let t0 = Instant::now();
        let mut s = session("a", "gold", t0, 100);
        s.context_tokens = 400;
        assert_eq!(s.turn_tokens(), 400);
        s.hints.osl_tokens = Some(50);
        assert_eq!(s.turn_tokens(), 450);
    }
}
